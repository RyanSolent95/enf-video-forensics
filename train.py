"""Long-run training script for the audio ENF detector.

Designed for the overnight, high-accuracy run, with three things the notebook
cannot give:

* **Parallel data generation** via DataLoader workers. Generation (not the GPU)
  is the bottleneck, so workers are the main speed lever. To make workers cheap
  on Windows, clips are pre-decoded once to a `.npy` disk cache; workers then
  load arrays instead of decoding AAC.
* **Checkpointing** every N examples, so a long run is safe and resumable.
* **A real-data sanity check** at the end: the trained model is run on real MAST
  audio recordings (real, not injected, ENF) to get an early read on the
  synthetic-to-real gap before the full FakeAVCeleb evaluation.

Usage (from the project root, in the `enf` env):
    python train.py --examples 100000 --workers 4 --pool 2000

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
from scipy.io import wavfile

import config
from src.dataset import (sample_grid_params, spectrogram_features, trace_features,
                         cache_clips, build_eval_set, mast_audio_windows)
from src.enf_audio import make_example, ALL_CLASSES, load_audio, downsample_for_enf
from src.model import ENFDetector

CLS_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}
SR = 16000


# ---------------------------------------------------------------------------
# Disk cache of decoded carriers
# ---------------------------------------------------------------------------
def build_disk_cache(clips, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, c in enumerate(clips):
        out = cache_dir / f"clip_{i:06d}.npy"
        if not out.exists():
            audio, _ = load_audio(c, SR)
            np.save(out, audio.astype(np.float32))
        paths.append(str(out))
    return paths


# ---------------------------------------------------------------------------
# Streaming dataset that reads cached .npy carriers (worker-friendly)
# ---------------------------------------------------------------------------
class CachedENFStream(torch.utils.data.Dataset):
    def __init__(self, npy_paths, params, length, target_s=60, real_genuine=None, p_real=0.0):
        self.paths = npy_paths
        self.params = params
        self.length = length
        self.target_s = target_s
        self.real_genuine = real_genuine          # real MAST windows (the anchor)
        self.p_real = p_real

    def __len__(self):
        return self.length

    def _carrier(self, rng):
        target_n = int(self.target_s * SR)
        segs, total = [], 0
        while total < target_n:
            a = np.load(self.paths[int(rng.integers(len(self.paths)))])
            segs.append(a)
            total += len(a)
        return np.concatenate(segs)[:target_n]

    def __getitem__(self, idx):
        rng = np.random.default_rng()                 # fresh example every call
        kind = ALL_CLASSES[int(rng.integers(len(ALL_CLASSES)))]
        # Realism anchor: a fraction of genuine examples come from real MAST audio.
        if (kind == 'genuine' and self.real_genuine is not None
                and len(self.real_genuine) and rng.random() < self.p_real):
            sig, fs = self.real_genuine[int(rng.integers(len(self.real_genuine)))], 1000
        else:
            audio = self._carrier(rng)
            grow = sample_grid_params(rng, self.params, 50)
            crow = sample_grid_params(rng, self.params, 60)
            snr = float(rng.uniform(-35, -15))
            ex = make_example(kind, None, grow, snr_db=snr, seed=int(rng.integers(1_000_000_000)),
                              cross_grid_row=crow, audio_sr=(audio, SR))
            sig, fs = ex['signal'], ex['fs']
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
def eval_real_windows(model, device, windows):
    """Classify a list of real MAST 60 s windows (all genuine) and report results."""
    if not windows:
        print('  (no held-out MAST windows)')
        return
    model.eval()
    counts = {c: 0 for c in ALL_CLASSES}
    for w in windows:
        spec = torch.from_numpy(spectrogram_features(w, 1000)).unsqueeze(0).unsqueeze(0).to(device)
        tr = torch.from_numpy(trace_features(w, 1000)).unsqueeze(0).to(device)
        counts[ALL_CLASSES[model(spec, tr).argmax(1).item()]] += 1
    total = sum(counts.values())
    print(f'  held-out real MAST ({total} x 60s windows) -> genuine: '
          f'{100*counts["genuine"]/total:.0f}%')
    for c, k in counts.items():
        print(f'    {c:20s} {k:3d}  ({100*k/total:.0f}%)')


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', type=int, default=100_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--pool', type=int, default=2000, help='clips to decode into the cache')
    ap.add_argument('--target-s', type=float, default=60.0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--ckpt-every', type=int, default=10_000)
    ap.add_argument('--eval-per-class', type=int, default=30)
    ap.add_argument('--p-real', type=float, default=0.5,
                    help='fraction of genuine examples drawn from real MAST audio (the anchor)')
    ap.add_argument('--out', type=str, default=str(config.OUTPUTS / 'enf_audio_detector.pt'))
    ap.add_argument('--resume', type=str, default='')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)
    params = pd.read_csv(config.OUTPUTS / 'ou_parameters.csv').set_index('grid')
    all_clips = sorted(glob.glob(str(config.VOXCELEB2_ROOT / 'dev/aac/**/*.m4a'), recursive=True))

    # Real-data anchor: held-in MAST audio mixed into the genuine class; held-out
    # kept for the final transfer test.
    held_in, held_out = mast_audio_windows(seg_s=args.target_s, held_in_frac=0.6, seed=0)
    print(f'real MAST anchor: {len(held_in)} held-in windows, {len(held_out)} held-out')

    # Disk cache for fast parallel generation.
    print(f'building disk cache of {args.pool} clips ...')
    t0 = time.time()
    npy_paths = build_disk_cache(all_clips[:args.pool], config.PROJECT_ROOT / 'cache' / 'carriers')
    print(f'  cache ready in {time.time()-t0:.0f}s')

    # Frozen eval set (small in-memory PyAV cache, built once).
    eval_cache = cache_clips(all_clips[:300])
    specs, traces, labels = build_eval_set(all_clips[:300], params, n_per_class=args.eval_per_class,
                                           seed=12345, target_s=args.target_s, cache=eval_cache)
    Xs = torch.from_numpy(specs).unsqueeze(1).to(device)
    Xt = torch.from_numpy(traces).to(device)
    yt = torch.tensor([CLS_IDX[l] for l in labels]).to(device)
    print(f'frozen eval set: {len(labels)} examples')

    model = ENFDetector(n_classes=len(ALL_CLASSES)).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print('resumed from', args.resume)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()

    loader = torch.utils.data.DataLoader(
        CachedENFStream(npy_paths, params, args.examples, args.target_s,
                        real_genuine=held_in, p_real=args.p_real),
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
    print(f'done: {seen} examples in {(time.time()-t0)/60:.1f} min | final eval {final*100:.1f}% | best {best*100:.1f}%')
    np.savez(config.OUTPUTS / 'train_history.npz', history=np.array(history))

    print('\nreal-data transfer test (held-out MAST, unseen in training):')
    eval_real_windows(model, device, held_out)


if __name__ == '__main__':
    main()
