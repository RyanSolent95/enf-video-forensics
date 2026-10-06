"""Post-pilot analysis: the clean synthetic before/after + a per-clip real reading
that accounts for the tro=None (survey) vs tro=0.0197 (detector) reconstruction
mismatch. Run after pilot_comb.py has saved outputs/enf_optical_comb_pilot.pt.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical_dataset import generate_optical_example, DEFAULT_TRO
from src.dataset import spectrogram_features, trace_features
from src.optical_features import mh_spectrogram_features, mh_trace_features
from src.optical_inject import ALL_CLASSES
from src.optical import build_carrier, to_1k
from src.enf_extraction import extract_enf
from src.enf_survey import band_prominence
from src.model import ENFDetector

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OLD_CLASSES = ALL_CLASSES[:6]
CLS_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}
SCRATCH = Path(os.environ["ENF_SCRATCH"])
ROWMAT_CACHE = SCRATCH / "evenfd_pilot_rowmats"

TAG = sys.argv[1] if len(sys.argv) > 1 else "comb_pilot"          # which new model to analyse
# gen_kw matching the retrain being analysed (so the synthetic before/after uses the same distribution)
GEN_KW = dict(genuine_grids=(50, 60), low_drift_p=0.4, add_comb_p=0.6, carrier_hz=60.0)

old = ENFDetector(n_classes=6).to(DEVICE)
old.load_state_dict(torch.load(config.OUTPUTS / "enf_optical_detector_best.pt", map_location=DEVICE)); old.eval()
new = ENFDetector(n_classes=7, n_trace=8).to(DEVICE)
new.load_state_dict(torch.load(config.OUTPUTS / f"enf_optical_{TAG}.pt", map_location=DEVICE)); new.eval()
print(f"analysing model: enf_optical_{TAG}.pt")


@torch.no_grad()
def label(model, spec_fn, trace_fn, sig, classes):
    spec = torch.from_numpy(spec_fn(sig, 1000)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    tr = torch.from_numpy(trace_fn(sig, 1000)).unsqueeze(0).to(DEVICE)
    p = torch.softmax(model(spec, tr), 1).cpu().numpy()[0]
    return classes[int(p.argmax())], float(p.max())


# ---- 1. CLEAN synthetic before/after (controlled: pure comb vs genuine) ----
print("=" * 74)
print("CONTROLLED SYNTHETIC before/after  (N=40 each; the core hypothesis test)")
params = pd.read_csv(config.OUTPUTS / "ou_parameters.csv").set_index("grid")
cached = {p.stem for p in Path(r"C:\Dissertation_Datasets\cache\ravdess_rowmats").glob("*.npy")}
import glob
pool = [c for c in sorted(glob.glob(str(config.RAVDESS_ROOT / "**" / "*.mp4"), recursive=True))
        if Path(c).stem in cached][:200]
rng = np.random.default_rng(7)
tests = [
    ("pure comb",              "comb",    GEN_KW),
    ("genuine (50/60 + comb)", "genuine", GEN_KW),
    ("genuine 50 Hz + comb",   "genuine", {**GEN_KW, "genuine_grids": (50,)}),  # the real EV-ENFD case
]
for name, kind, gk in tests:
    old_ct, new_ct = {}, {}
    for _ in range(40):
        sig, _, _ = generate_optical_example(rng, pool, params, kind=kind, tro=DEFAULT_TRO,
                                              target_s=60.0, jitter=1.4, **gk)
        ol, _ = label(old, spectrogram_features, trace_features, sig, OLD_CLASSES)
        nl, _ = label(new, mh_spectrogram_features, mh_trace_features, sig, ALL_CLASSES)
        old_ct[ol] = old_ct.get(ol, 0) + 1
        new_ct[nl] = new_ct.get(nl, 0) + 1
    print(f"\n  input = {name}:")
    print(f"    OLD 6-class labels: {dict(sorted(old_ct.items(), key=lambda x:-x[1]))}")
    print(f"    NEW 7-class labels: {dict(sorted(new_ct.items(), key=lambda x:-x[1]))}")


# ---- 2. Per real clip: what the DETECTOR reconstruction (tro=0.0197) contains ----
print("\n" + "=" * 74)
print("REAL EV-ENFD per-clip (detector reconstruction tro=0.0197)")
print("  drift = std(Hz) of the 100 Hz line (genuine ENF ~0.01-0.05 smooth; comb ~0 flat; noise high)")
print(f"\n  {'clip':26s} {'100prom':>8s} {'120prom':>8s} {'drift100':>8s} | {'OLD':>14s} | {'NEW':>12s}")
for npz in sorted(ROWMAT_CACHE.glob("*.npz")):
    d = np.load(npz); M = d["M"]; fps = float(d["fps"])
    sig, fs = to_1k(*build_carrier(M, fps, tro=0.0197)); sig = sig[:60000]
    p100 = band_prominence(sig, 1000, 100); p120 = band_prominence(sig, 1000, 120)
    try:
        _, enf = extract_enf(sig, 1000, 50.0, frame_sec=8, hop_sec=2, harmonic=2)
        drift = float(np.std(enf))
    except Exception:
        drift = float("nan")
    ol, op = label(old, spectrogram_features, trace_features, sig, OLD_CLASSES)
    nl, np_ = label(new, mh_spectrogram_features, mh_trace_features, sig, ALL_CLASSES)
    print(f"  {npz.stem[:24]:26s} {p100:8.0f} {p120:8.0f} {drift:8.4f} | "
          f"{ol:10s}{op:4.2f} | {nl:8s}{np_:4.2f}")
