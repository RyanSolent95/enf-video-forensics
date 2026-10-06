# -*- coding: utf-8 -*-
"""Simultaneous-recording cross-correlation.  TEMPORARY SCRIPT, safe to delete.

THE decisive test, because it does not care about the frame-rate degeneracy.

Parliament gives two recordings made in DIFFERENT ROOMS, on DIFFERENT CAMERAS, at
the SAME INSTANT on the same UK grid:
    House_of_Commons_12_01_26_18_45_00  +  House_of_Lords_12_01_26_18_45_00
    House_of_Lords_25_06_26_15_00_00    +  Westminster_Hall_25_06_26_15_00_00

  REAL ENF          -> both track the same grid wander -> traces CORRELATE
  frame comb / 50 Hz interlace -> each locked to its own encoder at a constant
                       100.000 Hz -> traces are flat -> correlation ~ 0

A frame-rate artefact cannot produce correlated *fluctuation* across two
independently encoded streams, so this separates the two hypotheses even though
both recordings sit at the degenerate 25 fps.

Guards against the obvious ways to fool yourself:
  * LAG SEARCH.  Filename timestamps, encoder buffering and logger clocks never
    align to the millisecond; a raw Pearson at zero lag would read ~0 even for a
    perfect match.  We take max correlation over +/- MAXLAG seconds.
  * MISMATCHED-PAIR NULL.  The same test across DIFFERENT dates, where no shared
    grid signal can exist.  A "high" correlation means nothing without this.
  * Narrow band-pass around the grid line before tracking, so residual comb and
    motion energy do not dominate the estimate.

Run:
    python confound_pairs.py --dur 300
"""
from __future__ import annotations
import argparse, glob, itertools, json, os, re, sys
import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical import build_carrier, to_1k
from src.enf_extraction import extract_enf
from src.enf_survey import video_rowmatrix

OUT = config.OUTPUTS / 'confound'
MAXLAG = 20          # seconds of lag to search
TS = re.compile(r'(\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})')


def trace(path, dur, grid=50.0):
    """Video -> ENF trace at 1 Hz, band-passed tightly around the grid line."""
    M, fps = video_rowmatrix(path, dur=dur)
    if M is None or fps < 20:
        return None, None
    sig, fs = to_1k(*build_carrier(M, fps, tro=None, remove_background=True))
    # tight band-pass around the 2nd harmonic before tracking
    lo, hi = (2 * grid - 1.0) / (fs / 2), (2 * grid + 1.0) / (fs / 2)
    try:
        b, a = butter(4, [lo, hi], btype='band')
        sig = filtfilt(b, a, sig)
    except Exception:
        pass
    t, enf = extract_enf(sig, fs, grid, harmonic=2, frame_sec=16.0, hop_sec=1.0)
    return enf, float(fps)


def z(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    s = a.std()
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)


def lagged_corr(x, y, maxlag=MAXLAG):
    """max Pearson over +/- maxlag samples (traces are 1 Hz, so samples == seconds).
    Returns (best_r, best_lag, background_r) where background is the median |r|
    outside a guard band, i.e. what a non-matching alignment scores."""
    x, y = z(x), z(y)
    n = min(len(x), len(y))
    if n < 30:
        return None, None, None
    x, y = x[:n], y[:n]
    rs = {}
    for L in range(-maxlag, maxlag + 1):
        a = x[max(0, L):n + min(0, L)]
        b = y[max(0, -L):n + min(0, -L)]
        if len(a) < 25:
            continue
        with np.errstate(invalid='ignore'):
            r = float(np.corrcoef(a, b)[0, 1])
        if np.isfinite(r):
            rs[L] = r
    if not rs:
        return None, None, None
    best_lag = max(rs, key=lambda k: rs[k])
    far = [abs(v) for k, v in rs.items() if abs(k - best_lag) > 5]
    return rs[best_lag], best_lag, (float(np.median(far)) if far else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dur', type=float, default=300.0)
    ap.add_argument('--grid', type=float, default=50.0)
    a = ap.parse_args()

    vids = sorted(glob.glob(str(config.DATA_ROOT / 'Parliament & ENF Data' / '*.mp4')))
    if not vids:
        print('no Parliament videos found'); return
    print(f'{len(vids)} recordings, analysing {a.dur:.0f}s of each at {a.grid:.0f} Hz\n')

    traces = {}
    for v in vids:
        name = os.path.basename(v)
        print(f'  extracting {name[:52]} ...', flush=True)
        tr, fps = trace(v, a.dur, a.grid)
        if tr is None or len(tr) < 30:
            print('     skipped (no usable trace)'); continue
        traces[name] = tr
        print(f'     {len(tr)} samples, fps {fps:.3f}, drift range '
              f'{np.nanmax(tr) - np.nanmin(tr):.4f} Hz, sd {np.nanstd(tr):.4f}')
    np.savez(OUT / 'pair_traces.npz', **traces)

    def stamp(n):
        m = TS.search(n)
        return m.group(1) if m else None

    print('\n' + '=' * 96)
    print('SIMULTANEOUS PAIRS  (same timestamp -> should correlate if the signal is real ENF)')
    print('=' * 96)
    print(f'{"pair":58s} {"best r":>8s} {"lag s":>6s} {"bg r":>7s}  verdict')
    print('-' * 96)
    same, diff = [], []
    for x, y in itertools.combinations(traces, 2):
        r, L, bg = lagged_corr(traces[x], traces[y])
        if r is None:
            continue
        rec = (x, y, r, L, bg)
        (same if stamp(x) == stamp(y) and stamp(x) else diff).append(rec)
    for x, y, r, L, bg in same:
        v = 'REAL ENF (shared grid)' if (r > 0.5 and bg is not None and r > 3 * bg) else 'no shared signal'
        print(f'{x[:27]:28s}/{y[:27]:28s} {r:8.3f} {L:6d} {bg if bg else 0:7.3f}  {v}')
    if not same:
        print('  (no same-timestamp pairs found)')

    print('\n' + '=' * 96)
    print('MISMATCHED-PAIR NULL  (different dates -> no shared grid signal can exist)')
    print('=' * 96)
    for x, y, r, L, bg in diff:
        print(f'{x[:27]:28s}/{y[:27]:28s} {r:8.3f} {L:6d} {bg if bg else 0:7.3f}')
    if diff:
        nr = [abs(d[2]) for d in diff]
        print(f'\n  null |r|: median {np.median(nr):.3f}  max {np.max(nr):.3f}')
        print(f'  => a simultaneous pair must clearly exceed {np.max(nr):.3f} to mean anything')

    print(f'\ntraces saved to {OUT / "pair_traces.npz"}')


if __name__ == '__main__':
    main()
