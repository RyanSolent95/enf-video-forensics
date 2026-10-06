"""Compare the prominence rule against harmonic selection on the ground-truth clips.

Both rules see exactly the same carrier. Thresholds are whatever
`src.harmonic_selection` ships with; nothing is tuned here.
"""
from __future__ import annotations
import os, sys, json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.enf_survey import video_rowmatrix, band_prominence
from src.optical import build_carrier, to_1k
from src.harmonic_selection import select_grid

ROOT = "C:/Dissertation_Datasets/Datasets/"
TRUE = {"Choi REAL 60Hz": 60, "RAVDESS REAL 60": 60, "MIT lecture REAL": 60,
        "EV-ENFD REAL 50Hz": 50, "Parliament REAL 50Hz": 50}
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0

df = pd.read_csv("outputs/confound/results.csv")
d = df[df.source.isin(TRUE) & df.fps_pts.notna()].copy()
print(f"{len(d)} ground-truth clips, dur={DUR:.0f}s\n", flush=True)

rows = []
for i, (_, r) in enumerate(d.iterrows(), 1):
    src = r["source"]; truth = TRUE[src]
    path = os.path.join(ROOT, str(r["clip"]).replace("\\", "/"))
    if not os.path.exists(path):
        print(f"  [{i:2d}/{len(d)}] MISSING {path[-60:]}", flush=True); continue
    try:
        M, fps = video_rowmatrix(path, dur=DUR)
        if M is None or fps < 20:
            print(f"  [{i:2d}/{len(d)}] below envelope {os.path.basename(path)[:30]}", flush=True); continue
        sig, fs = to_1k(*build_carrier(M, fps, tro=None))
        old = 60 if band_prominence(sig, fs, 120) >= band_prominence(sig, fs, 100) else 50
        sel = select_grid(sig, fs)
        new = sel["grid"]
        rows.append({"source": src, "clip": os.path.basename(path), "truth": truth,
                     "old": old, "new": new,
                     "smooth50": sel["scored"][0]["smooth"], "smooth60": sel["scored"][1]["smooth"]})
        mark = lambda p: "ok " if p == truth else ("abs" if p is None else "ERR")
        print(f"  [{i:2d}/{len(d)}] {src[:18]:18s} truth={truth} old={old} {mark(old)}  "
              f"new={str(new):>4s} {mark(new)}", flush=True)
    except Exception as e:
        print(f"  [{i:2d}/{len(d)}] {type(e).__name__}: {e}", flush=True)

if rows:
    R = pd.DataFrame(rows)
    R.to_csv("outputs/harmonic_selection_eval.csv", index=False)
    n = len(R)
    o_ok = (R.old == R.truth).sum()
    n_ok = (R.new == R.truth).sum()
    n_ab = R.new.isna().sum()
    n_err = n - n_ok - n_ab
    print("\n" + "=" * 62)
    print(f"n = {n}")
    print(f"  OLD prominence      correct {o_ok:3d}/{n}  ({o_ok/n:5.1%})  wrong {n-o_ok:3d}  abstain   0")
    print(f"  NEW harmonic sel.   correct {n_ok:3d}/{n}  ({n_ok/n:5.1%})  wrong {n_err:3d}  abstain {n_ab:3d}")
    print("\nper source:")
    for s, g in R.groupby("source"):
        print(f"  {s:22s} n={len(g):3d}  old {(g.old==g.truth).mean():6.1%}   "
              f"new {(g.new==g.truth).mean():6.1%}   abstain {g.new.isna().sum():2d}")
    print("\nwritten: outputs/harmonic_selection_eval.csv")
