"""Optuna hyperparameter search for the optical ENF detector.

Short, *pruned* trials on the warm RAVDESS cache (optical-only - the audio
channel is already trained). Searches lr, p_real, genuine drift `jitter`, and
dropout, maximising macro-F1 on a FIXED frozen eval set (jitter=1.4, the
validated realistic distribution), with held-out Choi transfer reported per
trial for monitoring. Pick the best config, then run ONE final full
``train_optical.py`` with it.

Run from the project root (base):
    python tune_optical.py --trials 20 --examples 20000 --workers 6

All work is under ``if __name__ == '__main__'`` so Windows spawn-workers can
re-import this module safely.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
from optuna.pruners import MedianPruner
from sklearn.metrics import f1_score

import config
from src.optical_dataset import (cache_ravdess, choi_optical_windows, build_optical_eval_set,
                                 spectrogram_features, trace_features)
from src.optical_inject import ALL_CLASSES
from src.model import ENFDetector
from train_optical import CachedOpticalStream, CLS_IDX

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def choi_genuine_rate(model, windows):
    """Fraction of held-out real Choi windows classified genuine (transfer monitor)."""
    if not windows:
        return float("nan")
    model.eval()
    g = 0
    for w in windows:
        spec = torch.from_numpy(spectrogram_features(w, 1000)).unsqueeze(0).unsqueeze(0).to(DEVICE)
        tr = torch.from_numpy(trace_features(w, 1000)).unsqueeze(0).to(DEVICE)
        g += ALL_CLASSES[model(spec, tr).argmax(1).item()] == "genuine"
    return g / len(windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--examples", type=int, default=20000, help="examples per trial (short, for ranking)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pool", type=int, default=1500)
    ap.add_argument("--eval-per-class", type=int, default=30)
    ap.add_argument("--report-every", type=int, default=5000, help="examples between prune checks")
    ap.add_argument("--final-examples", type=int, default=0,
                    help="if >0, auto-launch the final full train_optical.py with the best config")
    ap.add_argument("--out", type=str, default="",
                    help="checkpoint path for the auto-launched final run (default: train_optical's default, which overwrites _best.pt)")
    args = ap.parse_args()

    print("device:", DEVICE)
    params = pd.read_csv(config.OUTPUTS / "ou_parameters.csv").set_index("grid")
    allc = sorted(glob.glob(str(config.RAVDESS_ROOT / "**" / "*.mp4"), recursive=True))
    np.random.default_rng(0).shuffle(allc)
    pool = allc[:args.pool]
    print(f"caching {len(pool)} RAVDESS carriers ..."); cache_ravdess(pool)
    held_in, held_out = choi_optical_windows(seg_s=60.0, held_in_frac=0.6, seed=0)
    print(f"Choi anchor: {len(held_in)} held-in, {len(held_out)} held-out")

    # FIXED frozen eval set (realistic jitter=1.4) - the yardstick for every trial.
    specs, traces, labels = build_optical_eval_set(pool, params, n_per_class=args.eval_per_class,
                                                   seed=12345, jitter=1.4)
    Xs = torch.from_numpy(specs).unsqueeze(1).to(DEVICE)
    Xt = torch.from_numpy(traces).to(DEVICE)
    y = np.array([CLS_IDX[l] for l in labels])

    @torch.no_grad()
    def macro_f1(model):
        model.eval()
        return f1_score(y, model(Xs, Xt).argmax(1).cpu().numpy(), average="macro")

    def objective(trial):
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        p_real = trial.suggest_float("p_real", 0.3, 0.7)
        jitter = trial.suggest_float("jitter", 1.0, 1.6)
        dropout = trial.suggest_float("dropout", 0.2, 0.5)
        model = ENFDetector(n_classes=len(ALL_CLASSES), dropout=dropout).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        lossf = nn.CrossEntropyLoss()
        loader = torch.utils.data.DataLoader(
            CachedOpticalStream(pool, params, args.examples, jitter=jitter,
                                real_genuine=held_in, p_real=p_real),
            batch_size=args.batch, num_workers=args.workers,
            pin_memory=(DEVICE == "cuda"), persistent_workers=(args.workers > 0))
        seen, last = 0, 0
        for spec, tr, t in loader:
            model.train()
            spec, tr, t = spec.to(DEVICE), tr.to(DEVICE), t.to(DEVICE)
            opt.zero_grad(); lossf(model(spec, tr), t).backward(); opt.step()
            seen += len(t)
            if seen - last >= args.report_every:
                trial.report(macro_f1(model), seen); last = seen
                if trial.should_prune():
                    raise optuna.TrialPruned()
        f1 = macro_f1(model)
        trial.set_user_attr("choi_genuine", round(choi_genuine_rate(model, held_out), 3))
        print(f"  trial {trial.number}: F1={f1:.3f} choi={trial.user_attrs['choi_genuine']:.2f} "
              f"params={ {k: round(v, 4) for k, v in trial.params.items()} }", flush=True)
        return f1

    study = optuna.create_study(direction="maximize",
                                pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=1))
    t0 = time.time()
    study.optimize(objective, n_trials=args.trials)
    print(f"\ndone {len(study.trials)} trials in {(time.time()-t0)/60:.0f} min")
    print("best macro-F1:", round(study.best_value, 4))
    print("best params:", study.best_params)
    print("best trial choi-genuine:", study.best_trial.user_attrs.get("choi_genuine"))
    study.trials_dataframe().to_csv(config.OUTPUTS / "optuna_optical.csv", index=False)
    print("saved study -> outputs/optuna_optical.csv")
    bp = study.best_params
    final_cmd = [sys.executable, str(config.PROJECT_ROOT / "train_optical.py"),
                 "--examples", str(args.final_examples or 200000),
                 "--workers", str(args.workers), "--pool", str(args.pool),
                 "--lr", f"{bp['lr']:.6f}", "--p-real", f"{bp['p_real']:.3f}",
                 "--jitter", f"{bp['jitter']:.3f}", "--dropout", f"{bp['dropout']:.3f}"]
    if args.out:
        final_cmd += ["--out", args.out]
    print("\n-> final run command:")
    print(" ", " ".join(final_cmd))
    if args.final_examples > 0:
        print(f"\n>>> auto-launching the final retrain ({args.final_examples} examples) ...", flush=True)
        subprocess.run(final_cmd)


if __name__ == "__main__":
    main()
