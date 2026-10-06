"""Stage 1 pilot: does a synthetic COMB class + multi-harmonic features teach the
optical ENF detector to REJECT the frame-rate comb it currently reads as genuine?

Pre-registered question (decide go/no-go for the full retrain):
  * On real EV-ENFD clips that currently MISREAD 60 Hz via the 120 Hz comb tooth
    (4*30 fps), does the retrained detector now label them `comb` (not genuine)?
  * On real EV-ENFD clips that correctly read 50 Hz (a genuine 100 Hz line, which
    is off-comb at 30 fps), does it AVOID calling them `comb` (no regression)?

This trains a small 7-class model on synthetic data (comb added), then runs BOTH
the deployed 6-class model and the new one on a handful of real EV-ENFD clips.
Nothing here touches the deployed detector or the dissertation. Run in `base`:

    python pilot_comb.py                 # full pilot (~15-20 min, backgroundable)
    python pilot_comb.py --smoke         # ~2 min sanity pass, catches bugs first
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # run from any cwd

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from src.optical_dataset import (generate_optical_example, choi_optical_windows,
                                 RAVDESS_CACHE, DEFAULT_TRO)
from src.dataset import spectrogram_features, trace_features   # deployed (6-class) features
from src.optical_features import mh_spectrogram_features, mh_trace_features   # new multi-harmonic features
from src.optical_inject import ALL_CLASSES                      # now 7 classes (comb appended)
from src.optical import decode_row_matrix, build_carrier, to_1k
from src.model import ENFDetector

CLS_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}
OLD_CLASSES = ALL_CLASSES[:6]                                   # deployed order; comb is appended last
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EVENFD_CACHE = config.OUTPUTS / "consistency_evenfd_cache.json"
PILOT_MODEL = config.OUTPUTS / "enf_optical_comb_pilot.pt"
SCRATCH = Path(os.environ.get("ENF_SCRATCH", str(Path.home() / "pilot_scratch")))
ROWMAT_CACHE = SCRATCH / "evenfd_pilot_rowmats"


# ---------------------------------------------------------------------------
# Streaming dataset with the multi-harmonic feature (workers load cached rowmats)
# ---------------------------------------------------------------------------
class PilotStream(torch.utils.data.Dataset):
    def __init__(self, clip_paths, params, length, tro, target_s, jitter,
                 cache_dir, real_genuine, p_real, gen_kw):
        self.clip_paths = clip_paths
        self.params = params
        self.length = length
        self.tro = tro
        self.target_s = target_s
        self.jitter = jitter
        self.cache_dir = cache_dir
        self.real_genuine = real_genuine
        self.p_real = p_real
        self.gen_kw = gen_kw                    # genuine_grids / low_drift_p / add_comb_p / carrier_hz

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        sig, fs, kind = generate_optical_example(
            rng, self.clip_paths, self.params, kind=None, tro=self.tro,
            target_s=self.target_s, jitter=self.jitter, cache_dir=self.cache_dir,
            real_genuine=self.real_genuine, p_real=self.p_real, **self.gen_kw)
        spec = torch.from_numpy(mh_spectrogram_features(sig, fs)).unsqueeze(0)
        tr = torch.from_numpy(mh_trace_features(sig, fs))
        return spec, tr, CLS_IDX[kind]


def build_frozen_eval(pool, params, n_per_class, tro, target_s, jitter, gen_kw, seed=12345):
    """Balanced, seeded synthetic eval set, features = multi-harmonic spectrogram + trace."""
    rng = np.random.default_rng(seed)
    specs, traces, labels = [], [], []
    for kind in ALL_CLASSES:
        for _ in range(n_per_class):
            sig, fs, _ = generate_optical_example(rng, pool, params, kind=kind, tro=tro,
                                                  target_s=target_s, jitter=jitter, **gen_kw)
            specs.append(mh_spectrogram_features(sig, fs))
            traces.append(mh_trace_features(sig, fs))
            labels.append(kind)
    return np.stack(specs), np.stack(traces), np.array(labels)


# ---------------------------------------------------------------------------
# Real EV-ENFD clips
# ---------------------------------------------------------------------------
def _prep(sig, fs, window_s=60.0, min_s=30.0):
    """First `window_s` s (matches training target_s); tile-pad very short sigs."""
    n_win = int(window_s * fs)
    if len(sig) >= n_win:
        return sig[:n_win]
    if len(sig) < int(min_s * fs):
        reps = int(np.ceil(min_s * fs / max(len(sig), 1)))
        return np.tile(sig, reps)[:int(min_s * fs)]
    return sig


def pick_evenfd(n_each, min_dur=200.0):
    """From the cached 91-clip measurement, take the longest clips that currently
    misread 60 Hz (comb targets) and that correctly read 50 Hz (must not regress)."""
    cache = json.load(open(EVENFD_CACHE))
    wrong = [(f, m) for f, m in cache.items() if m["grid"] == 60 and m["present"] and m["dur"] > min_dur]
    right = [(f, m) for f, m in cache.items() if m["grid"] == 50 and m["present"] and m["dur"] > min_dur]
    wrong.sort(key=lambda x: -x[1]["dur"]); right.sort(key=lambda x: -x[1]["dur"])
    return wrong[:n_each], right[:n_each]


def evenfd_signal(path, fps_hint, tro, buffer_s=68.0):
    """Decode (capped + cached), reconstruct the carrier exactly as OpticalENF does,
    return the first 60 s at 1 kHz."""
    stem = Path(path).stem
    fp = ROWMAT_CACHE / (stem + ".npz")
    if fp.exists():
        d = np.load(fp); M, fps = d["M"], float(d["fps"])
    else:
        maxf = int(round(buffer_s * fps_hint)) if fps_hint > 0 else None
        M, fps = decode_row_matrix(path, max_frames=maxf)
        ROWMAT_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(fp, M=M, fps=fps)
    sig, fs = to_1k(*build_carrier(M, fps, tro=tro))
    return _prep(sig, fs)


@torch.no_grad()
def classify(model, spec_fn, trace_fn, sig, fs, classes):
    spec = torch.from_numpy(spec_fn(sig, fs)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    tr = torch.from_numpy(trace_fn(sig, fs)).unsqueeze(0).to(DEVICE)
    p = torch.softmax(model(spec, tr), dim=1).cpu().numpy()[0]
    return classes[int(p.argmax())], p


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pool", type=int, default=400)
    ap.add_argument("--target-s", type=float, default=60.0)
    ap.add_argument("--tro", type=float, default=DEFAULT_TRO)
    ap.add_argument("--jitter", type=float, default=1.4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--p-real", type=float, default=0.3)
    ap.add_argument("--eval-per-class", type=int, default=40)
    ap.add_argument("--n-evenfd", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=3000)
    ap.add_argument("--genuine-grids", type=str, default="60", help="comma list, e.g. 50,60")
    ap.add_argument("--low-drift-p", type=float, default=0.0)
    ap.add_argument("--add-comb-p", type=float, default=0.0)
    ap.add_argument("--carrier-hz", type=float, default=-1.0, help="suppression notch grid; -1 = injected grid")
    ap.add_argument("--tag", type=str, default="comb_pilot", help="model filename suffix")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.examples, args.workers, args.pool = 200, 0, 40
        args.eval_per_class, args.n_evenfd, args.ckpt_every = 6, 2, 100

    gen_kw = dict(genuine_grids=tuple(int(g) for g in args.genuine_grids.split(",")),
                  low_drift_p=args.low_drift_p, add_comb_p=args.add_comb_p,
                  carrier_hz=(None if args.carrier_hz < 0 else args.carrier_hz))
    global PILOT_MODEL
    PILOT_MODEL = config.OUTPUTS / f"enf_optical_{args.tag}.pt"
    print(f"device: {DEVICE} | classes ({len(ALL_CLASSES)}): {ALL_CLASSES}")
    print(f"gen_kw: {gen_kw} | model -> {PILOT_MODEL.name}")
    params = pd.read_csv(config.OUTPUTS / "ou_parameters.csv").set_index("grid")

    # RAVDESS carrier pool restricted to already-cached row matrices (no video decode).
    cached = {p.stem for p in RAVDESS_CACHE.glob("*.npy")}
    all_clips = sorted(glob.glob(str(config.RAVDESS_ROOT / "**" / "*.mp4"), recursive=True))
    pool = [c for c in all_clips if Path(c).stem in cached][:args.pool]
    print(f"{len(cached)} cached RAVDESS row matrices; using {len(pool)} as carriers")

    held_in, held_out = choi_optical_windows(seg_s=args.target_s, held_in_frac=0.6, seed=0)
    print(f"real Choi anchor: {len(held_in)} held-in, {len(held_out)} held-out (60 Hz)")

    print("building frozen multi-harmonic eval set ...", flush=True)
    specs, traces, labels = build_frozen_eval(pool, params, args.eval_per_class,
                                              args.tro, args.target_s, args.jitter, gen_kw)
    Xs = torch.from_numpy(specs).unsqueeze(1).to(DEVICE)
    Xt = torch.from_numpy(traces).to(DEVICE)
    yt = torch.tensor([CLS_IDX[l] for l in labels]).to(DEVICE)
    print(f"  eval set: {len(labels)} examples, spec shape {specs.shape[1:]}")

    model = ENFDetector(n_classes=len(ALL_CLASSES), n_trace=8, dropout=args.dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        PilotStream(pool, params, args.examples, args.tro, args.target_s, args.jitter,
                    RAVDESS_CACHE, held_in, args.p_real, gen_kw),
        batch_size=args.batch, num_workers=args.workers,
        pin_memory=(DEVICE == "cuda"), persistent_workers=(args.workers > 0))

    print("training ...", flush=True)
    seen, last, t0 = 0, 0, time.time()
    for spec, tr, y in loader:
        model.train()
        spec, tr, y = spec.to(DEVICE), tr.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(); loss = lossf(model(spec, tr), y); loss.backward(); opt.step()
        seen += len(y)
        if seen - last >= args.ckpt_every:
            model.eval()
            with torch.no_grad():
                acc = (model(Xs, Xt).argmax(1) == yt).float().mean().item()
            print(f"  {seen:6d} ex | loss {loss.item():.3f} | eval {acc*100:.1f}% "
                  f"| {seen/(time.time()-t0):.0f}/s", flush=True)
            last = seen
    torch.save(model.state_dict(), PILOT_MODEL)
    print(f"saved pilot model -> {PILOT_MODEL} ({(time.time()-t0)/60:.1f} min)")

    # ---- synthetic held-out per-class (does comb separate from genuine at all?) ----
    model.eval()
    with torch.no_grad():
        pred = model(Xs, Xt).argmax(1).cpu().numpy()
    yt_np = yt.cpu().numpy()
    print("\n" + "=" * 70 + "\nSYNTHETIC held-out per-class recall (multi-harmonic model):")
    for i, c in enumerate(ALL_CLASSES):
        mask = yt_np == i
        rec = (pred[mask] == i).mean() if mask.any() else float("nan")
        print(f"  {c:20s} {rec*100:5.1f}%")
    # comb <-> genuine confusion specifically
    gi, ci = CLS_IDX["genuine"], CLS_IDX["comb"]
    g_as_c = (pred[yt_np == gi] == ci).mean() * 100
    c_as_g = (pred[yt_np == ci] == gi).mean() * 100
    print(f"  genuine wrongly called comb: {g_as_c:.1f}%   comb wrongly called genuine: {c_as_g:.1f}%")

    # ---- real EV-ENFD: deployed 6-class vs new 7-class ----
    old = ENFDetector(n_classes=6).to(DEVICE)
    old.load_state_dict(torch.load(config.OUTPUTS / "enf_optical_detector_best.pt", map_location=DEVICE))
    old.eval()
    wrong, right = pick_evenfd(args.n_evenfd)
    print("\n" + "=" * 70)
    print(f"REAL EV-ENFD  ({len(wrong)} comb-misread + {len(right)} correct-50 clips; "
          f"all China 50 Hz)\n")
    print(f"{'clip':30s} {'fps':>5s} {'survey':>6s} | {'OLD 6-cls':>16s} | {'NEW 7-cls':>16s}")
    stats = {"wrong": {"comb": 0, "genuine": 0, "n": 0}, "right": {"comb": 0, "genuine": 0, "n": 0}}
    for group, clips in (("wrong", wrong), ("right", right)):
        survey = 60 if group == "wrong" else 50
        for path, m in clips:
            try:
                sig = evenfd_signal(path, m["fps"], args.tro)
            except Exception as exc:
                print(f"  {Path(path).stem[:28]:30s} decode error: {exc}")
                continue
            ol, op = classify(old, spectrogram_features, trace_features, sig, 1000, OLD_CLASSES)
            nl, npv = classify(model, mh_spectrogram_features, mh_trace_features, sig, 1000, ALL_CLASSES)
            stats[group]["n"] += 1
            stats[group]["comb"] += (nl == "comb")
            stats[group]["genuine"] += (nl == "genuine")
            print(f"  {Path(path).stem[:28]:30s} {m['fps']:5.1f} {survey:6d} | "
                  f"{ol:12s} {op[OLD_CLASSES.index(ol)]:.2f} | {nl:12s} {npv[CLS_IDX[nl]]:.2f}")

    w, r = stats["wrong"], stats["right"]
    print("\n" + "-" * 70 + "\nSUMMARY (new multi-harmonic + comb model):")
    if w["n"]:
        print(f"  comb-misread clips:  {w['comb']}/{w['n']} now labelled COMB "
              f"(reject the artefact)   [{w['genuine']}/{w['n']} still 'genuine']")
    if r["n"]:
        print(f"  correct-50 clips:    {r['comb']}/{r['n']} wrongly labelled comb "
              f"(regression)   [{r['genuine']}/{r['n']} 'genuine']")
    print("\nGo/no-go: want HIGH comb-rejection on misreads AND LOW comb on correct-50.")


if __name__ == "__main__":
    main()
