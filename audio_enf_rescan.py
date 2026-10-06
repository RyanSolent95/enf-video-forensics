"""Thorough audio-ENF re-scan (run this and wait).

The earlier survey only looked at harmonics 2 to 3 with STFT peak-picking; this
re-checks every audio-bearing dataset with the Hilbert extractor across harmonics
1 to 8, and uses a coherence test (line drift + temporal autocorrelation) to tell a
real drifting grid line from a fixed tone or noise. Cached and resumable per
dataset, so I can stop and restart it; a second run is instant.

  python audio_enf_rescan.py            # default 40 clips per dataset
  set AUDIO_RESCAN_N=100 & python audio_enf_rescan.py
"""
import os, glob, json, time
import numpy as np
from scipy.signal import welch

import config
from src.enf_survey import audio_segment
from src.grid_match import hilbert_enf

CACHE = config.OUTPUTS / "audio_rescan_cache"; CACHE.mkdir(exist_ok=True)
N_PER = int(os.environ.get("AUDIO_RESCAN_N", "40"))
DUR = 120
DR = config.DATA_ROOT

# (name, glob under DATA_ROOT, note). MAST is the known-ENF control.
DATASETS = [
    ("MAST",           "MAST/**/Audio_recordings/*.wav", "control (known ENF)"),
    ("VoxCeleb2",      "VoxCeleb2/**/*.m4a",             "web talking-head"),
    ("RAVDESS",        "RAVDESS/Audio_*/**/*.wav",       "studio speech/song"),
    ("CombinedDS-real","CombinedDataset/Real/*.mp4",     "web real"),
    ("CombinedDS-fake","CombinedDataset/Fake/*.mp4",     "web face-swap"),
    ("MIT-lecture",    "MIT_Test_Lectures/**/*.mp4",     "lecture hall"),
    ("TalkVid",        "TalkVid/**/*.mp4",               "web talking-head"),
    ("lombardgrid",    "lombardgrid/**/*.wav",           "studio"),
    ("Veo3-AI",        "Forensic_Video_Pool/Veo3/**/*.mp4", "AI-generated audio"),
]


def lag1(e):
    e = np.asarray(e, float) - np.mean(e)
    if e.std() < 1e-9 or len(e) < 3:
        return 0.0
    return float(np.corrcoef(e[:-1], e[1:])[0, 1])


def analyse(path):
    try:
        sig, fs = audio_segment(path, dur=DUR, target_sr=2000)
    except Exception:
        return None
    if sig is None or len(sig) < fs:
        return None
    f, p = welch(sig - sig.mean(), fs, nperseg=int(min(len(sig), fs * 16)))
    noise = np.median(p[(f >= 40) & (f <= 900)]) + 1e-20
    best = (0.0, 0, 0)                                   # prominence, grid, harmonic
    for grid in (50, 60):
        for k in range(1, 9):
            c = grid * k
            if c > fs / 2 - 1:
                break
            b = (f >= c - 1) & (f <= c + 1)
            if b.any():
                pr = float(p[b].max() / noise)
                if pr > best[0]:
                    best = (pr, grid, k)
    prom, grid, k = best
    drift, ac, line = np.nan, np.nan, np.nan
    if prom > 5:
        try:
            e = hilbert_enf(sig, fs, k, f0=float(grid), smooth_s=8.0, out_hz=2.0)
            drift, ac, line = float(np.std(e)), lag1(e), float(np.mean(e))
        except Exception:
            pass
    # a real drifting grid line: prominent, sits ON the nominal grid, drifts a
    # little (not flat, not wild), and is temporally structured
    coherent = bool(prom > 20 and abs((line if line == line else 0) - grid) < 0.3
                    and 0.005 < (drift if drift == drift else 0) < 0.09
                    and (ac if ac == ac else 0) > 0.5)
    return dict(prom=prom, grid=int(grid), k=int(k),
                drift=None if drift != drift else drift,
                ac=None if ac != ac else ac,
                line=None if line != line else line, coherent=coherent)


def scan(name, pattern, n):
    cpath = CACHE / f"{name}.json"
    rec = json.loads(cpath.read_text()) if cpath.exists() else {}
    paths = sorted(glob.glob(str(DR / pattern), recursive=True))
    if not paths:
        print(f"  {name}: (no files found at {pattern})"); return rec
    if len(paths) > n:
        idx = np.random.default_rng(0).choice(len(paths), n, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    t0 = time.time()
    for i, pth in enumerate(paths):
        key = os.path.basename(pth)
        if key in rec:
            continue
        rec[key] = analyse(pth)
        if (i + 1) % 10 == 0:
            cpath.write_text(json.dumps(rec))
            print(f"  {name}: {i+1}/{len(paths)} ({(i+1)/(time.time()-t0):.1f}/s)", flush=True)
    cpath.write_text(json.dumps(rec))
    return rec


def summarise(results):
    print("\n" + "=" * 78)
    print(f"{'dataset':16s} {'n':>4s} {'coherent grid-ENF':>18s} {'med prom':>9s} {'grids':>10s}")
    print("-" * 78)
    rows = []
    for name, _, note in DATASETS:
        recs = [r for r in results.get(name, {}).values() if r]
        if not recs:
            print(f"{name:16s}  (none)"); continue
        coh = [r for r in recs if r.get("coherent")]
        proms = [r["prom"] for r in recs]
        grids = {}
        for r in coh:
            grids[r["grid"]] = grids.get(r["grid"], 0) + 1
        gstr = ", ".join(f"{g}Hz:{c}" for g, c in grids.items()) if grids else "-"
        print(f"{name:16s} {len(recs):4d} {len(coh):6d}/{len(recs):<4d} ({100*len(coh)/len(recs):3.0f}%) "
              f"{np.median(proms):9.0f} {gstr:>10s}   [{note}]")
        rows.append((name, len(recs), len(coh), float(np.median(proms))))
    return rows


if __name__ == "__main__":
    results = {}
    for name, pattern, note in DATASETS:
        print(f"== {name} ({note}) ==", flush=True)
        results[name] = scan(name, pattern, N_PER)
    rows = summarise(results)
    print("\nRead: 'coherent grid-ENF' = a real drifting mains line (Hilbert, any harmonic 1-8).")
    print("This flag is a SCREEN, not a verdict. To read it accurately:")
    print("  * calibrate against MAST (the known-ENF control): datasets near its % have real ENF;")
    print("  * a grid that disagrees with the known recording region is a FALSE POSITIVE")
    print("    (e.g. RAVDESS is Toronto = 60 Hz, so any '50 Hz' flag there is spurious);")
    print("  * low median prominence (< a few hundred x) makes the flag unreliable;")
    print("  * confirm any borderline dataset with the narrowband spectrogram (nb18).")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        names = [r[0] for r in rows]; proms = [max(r[3], 1) for r in rows]; frac = [100*r[2]/r[1] for r in rows]
        colours = ["#228833" if n == "MAST" else ("#ee7733" if n == "lombardgrid" else "#4477aa") for n in names]
        plt.figure(figsize=(11, 4.5)); plt.bar(names, proms, color=colours)
        plt.yscale("log"); plt.ylabel("median ENF-line prominence (x noise, log)")
        for i, f in enumerate(frac):
            plt.text(i, proms[i] * 1.15, f"{f:.0f}%", ha="center", fontsize=7)
        plt.xticks(rotation=30, ha="right")
        plt.title("Audio ENF by prominence: only MAST (green) is real ENF; lombardgrid (orange) = "
                  "clean-studio false-positive floor. Flag percent shown above bars.")
        plt.tight_layout(); plt.savefig(config.FIGURES / "audio_enf_rescan.png", dpi=130)
        print("figure:", config.FIGURES / "audio_enf_rescan.png")
    except Exception as e:
        print("figure skipped:", e)
