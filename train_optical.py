"""Long-run training script for the optical ENF detector.

The direct mirror of ``train.py`` (audio), reusing the *same* ``ENFDetector`` and
the anchored-stream + held-out-transfer recipe that took the audio channel to
93% on real MAST. The three long-run essentials carry over:

* **Parallel data generation** via DataLoader workers. Optical generation is the
  bottleneck (it rebuilds and resamples a rolling-shutter signal), so RAVDESS
  clips are pre-decoded once to a ``.npy`` row-matrix cache; workers then load
  arrays instead of decoding video.
* **Checkpointing** every N examples (resumable).
* **A real-data transfer test** at the end: the trained model is run on held-out
  real Choi rolling-shutter videos (real, not injected, ENF) - the optical
  analogue of the held-out MAST test.

Data mapping: RAVDESS = injection carrier (VoxCeleb2 analogue), Choi videos =
real-ENF anchor (MAST analogue). Run from the project root in the ``base`` env:

    python train_optical.py --examples 100000 --workers 6 --pool 800

All work is inside ``if __name__ == '__main__'`` so Windows ``spawn`` workers can
re-import this module safely.
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from src.optical_dataset import (cache_ravdess, generate_optical_example,
                                  choi_optical_windows, build_optical_eval_set,
                                  spectrogram_features, trace_features,
                                  RAVDESS_CACHE, DEFAULT_TRO)
from src.optical_inject import ALL_CLASSES
from src.model import ENFDetector

CLS_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}


# ---------------------------------------------------------------------------
# Streaming dataset (workers load cached row matrices; no video decode)
# ---------------------------------------------------------------------------
class CachedOpticalStream(torch.utils.data.Dataset):
    def __init__(self, clip_paths, params, length, tro=DEFAULT_TRO, target_s=60.0,
                 jitter=1.4, cache_dir=RAVDESS_CACHE, real_genuine=None, p_real=0.0):
        self.clip_paths = clip_paths
        self.params = params
        self.length = length
        self.tro = tro
        self.target_s = target_s
        self.jitter = jitter
        self.cache_dir = cache_dir
        self.real_genuine = real_genuine          # real held-in Choi windows (the anchor)
        self.p_real = p_real

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng()             # fresh example every call
        sig, fs, kind = generate_optical_example(
            rng, self.clip_paths, self.params, kind=None, tro=self.tro,
            target_s=self.target_s, jitter=self.jitter, cache_dir=self.cache_dir,
            real_genuine=self.real_genuine, p_real=self.p_real)
        spec = torch.from_numpy(spectrogram_features(sig, fs)).unsqueeze(0)
        tr = torch.from_numpy(trace_features(sig, fs))
        return spec, tr, CLS_IDX[kind]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_accuracy(model, Xs, Xt, yt):
    model.eval()
    return (model(Xs, Xt).argmax(1) == yt).float().mean().item()


@torch.no_grad()
def eval_real_choi(model, device, windows):
    """Classify held-out real Choi 60 s windows (all genuine) and report results."""
    if not windows:
        print('  (no held-out Choi windows)')
        return
    model.eval()
    counts = {c: 0 for c in ALL_CLASSES}
    for w in windows:
        spec = torch.from_numpy(spectrogram_features(w, 1000)).unsqueeze(0).unsqueeze(0).to(device)
        tr = torch.from_numpy(trace_features(w, 1000)).unsqueeze(0).to(device)
        counts[ALL_CLASSES[model(spec, tr).argmax(1).item()]] += 1
    total = sum(counts.values())
    print(f'  held-out real Choi ({total} x 60s windows) -> genuine: '
          f'{100*counts["genuine"]/total:.0f}%')
    for c, k in counts.items():
        print(f'    {c:20s} {k:3d}  ({100*k/total:.0f}%)')


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', type=int, default=100_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--pool', type=int, default=800, help='RAVDESS clips to decode into the cache')
    ap.add_argument('--target-s', type=float, default=60.0)
    ap.add_argument('--tro', type=float, default=DEFAULT_TRO)
    ap.add_argument('--jitter', type=float, default=1.4, help='genuine OU drift jitter (1.4 reproduces real Choi tail)')
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--ckpt-every', type=int, default=10_000)
    ap.add_argument('--eval-per-class', type=int, default=30)
    ap.add_argument('--p-real', type=float, default=0.5,
                    help='fraction of genuine examples drawn from real Choi windows (the anchor)')
    ap.add_argument('--out', type=str, default=str(config.OUTPUTS / 'enf_optical_detector.pt'))
    ap.add_argument('--resume', type=str, default='')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)
    params = pd.read_csv(config.OUTPUTS / 'ou_parameters.csv').set_index('grid')
    all_clips = sorted(glob.glob(str(config.RAVDESS_ROOT / '**' / '*.mp4'), recursive=True))
    rng0 = np.random.default_rng(0)
    rng0.shuffle(all_clips)
    pool = all_clips[:args.pool]
    print(f'{len(all_clips)} RAVDESS clips found; using a pool of {len(pool)} as carriers')

    # Real-data anchor: held-in Choi windows mixed into the genuine class; held-out
    # kept for the final transfer test (16 fps videos excluded).
    held_in, held_out = choi_optical_windows(seg_s=args.target_s, held_in_frac=0.6, seed=0)
    print(f'real Choi anchor: {len(held_in)} held-in windows, {len(held_out)} held-out')

    # Disk cache for fast parallel generation.
    print(f'caching {len(pool)} RAVDESS row matrices ...')
    t0 = time.time()
    n_new = cache_ravdess(pool)
    print(f'  cache ready in {time.time()-t0:.0f}s ({n_new} newly decoded)')

    # Frozen eval set (built once, seeded).
    specs, traces, labels = build_optical_eval_set(pool, params, n_per_class=args.eval_per_class,
                                                   seed=12345, tro=args.tro, jitter=args.jitter)
    Xs = torch.from_numpy(specs).unsqueeze(1).to(device)
    Xt = torch.from_numpy(traces).to(device)
    yt = torch.tensor([CLS_IDX[l] for l in labels]).to(device)
    print(f'frozen eval set: {len(labels)} examples')

    model = ENFDetector(n_classes=len(ALL_CLASSES), dropout=args.dropout).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print('resumed from', args.resume)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()

    loader = torch.utils.data.DataLoader(
        CachedOpticalStream(pool, params, args.examples, tro=args.tro, target_s=args.target_s,
                            jitter=args.jitter, real_genuine=held_in, p_real=args.p_real),
        batch_size=args.batch, num_workers=args.workers,
        pin_memory=(device == 'cuda'), persistent_workers=(args.workers > 0))

    history, seen, last_ckpt, best = [], 0, 0, 0.0
    t0 = time.time()
    for spec, tr, y in loader:
        model.train()
        spec, tr, y = spec.to(device), tr.to(device), y.to(device)
        opt.zero_grad(); loss = lossf(model(spec, tr), y); loss.backward(); opt.step()
        seen += len(y)
        if seen - last_ckpt >= args.ckpt_every:
            acc = eval_accuracy(model, Xs, Xt, yt)
            rate = seen / (time.time() - t0)
            history.append((seen, loss.item(), acc))
            print(f'{seen:7d} ex | loss {loss.item():.3f} | eval {acc*100:.1f}% | {rate:.0f}/s')
            torch.save(model.state_dict(), args.out)
            if acc > best:
                best = acc
                torch.save(model.state_dict(), args.out.replace('.pt', '_best.pt'))
            last_ckpt = seen

    torch.save(model.state_dict(), args.out)
    final = eval_accuracy(model, Xs, Xt, yt)
    print(f'done: {seen} examples in {(time.time()-t0)/60:.1f} min | '
          f'final eval {final*100:.1f}% | best {best*100:.1f}%')
    np.savez(config.OUTPUTS / 'train_optical_history.npz', history=np.array(history))

    print('\nreal-data transfer test (held-out Choi videos, unseen in training):')
    eval_real_choi(model, device, held_out)


if __name__ == '__main__':
    main()
