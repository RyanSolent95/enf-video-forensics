# -*- coding: utf-8 -*-
"""T_ro SWEEP: a reconstruction-geometry test for real rolling-shutter ENF.
TEMPORARY SCRIPT, safe to delete.

WHY.  A CMOS sensor reads its H rows across the readout time T_ro, then idles
until the next frame.  Concatenating rows at rows*fps ("dirConcat") therefore
places every row at the wrong instant and smears the ENF line.  Reconstructing on
the true timeline -- rows at H/T_ro with the idle gap zero-padded -- removes that
error.  In notebook 08 this took the correlation against the simultaneously
recorded power reference from 0.52 to 0.977.  Choi and Wong (2019) call it
periodic zero-padding; Vatansever et al. (2019) model the same idle period.

THE TEST.  T_ro is unknown for arbitrary video, so sweep it.

    real rolling-shutter ENF -> the line is SHARPEST at the true T_ro and blurs
                                either side, giving a clear peak in the sweep
    frame-rate comb tooth    -> sits at k*fps under EVERY reconstruction, because
                                it is genuinely periodic per frame, so the sweep
                                is FLAT

CONTRAST = max(quality) / median(quality) over the sweep is therefore a
discriminator that does not care about the degenerate frame rates, since it tests
reconstruction geometry rather than frequency.

Choi ships the true T_ro in its .mat paras, so the sweep can be validated: it
should recover that value.

Run:
    python confound_tro.py --n 6 --dur 60
"""
from __future__ import annotations
import argparse, glob, os, sys, warnings
import numpy as np
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical import build_carrier, to_1k, readout_params
from src.enf_survey import video_rowmatrix

warnings.filterwarnings('ignore')


def line_quality(sig, fs, centre, bw=1.0):
    """Sharpness of the line: peak power over the median of the surrounding band.
    Deliberately local, so it measures a LINE rather than broadband energy."""
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), int(fs * 16)))
    b = (f >= centre - bw) & (f <= centre + bw)
    near = (f >= centre - 12) & (f <= centre + 12) & ~b
    if not b.any() or not near.any():
        return 0.0
    return float(p[b].max() / (np.median(p[near]) + 1e-30))


def sweep(M, fps, centre, n_steps=40):
    """Quality vs T_ro over a plausible readout range (30%..95% of the frame)."""
    period = 1.0 / fps
    tros = np.linspace(0.30 * period, 0.95 * period, n_steps)
    out = []
    for tro in tros:
        try:
            sig, fs = to_1k(*build_carrier(M, fps, tro=float(tro), remove_background=True))
            out.append(line_quality(sig, fs, centre))
        except Exception:
            out.append(0.0)
    return tros, np.asarray(out)


def choi_true_tro():
    """Ground-truth T_ro per Choi video, from the shipped .mat paras."""
    truth = {}
    try:
        from scipy.io import loadmat
    except Exception:
        return truth
    for m in glob.glob(str(config.DATA_ROOT / 'rolling-shutter videos for ENF extraction'
                           / '**' / '*.mat'), recursive=True):
        try:
            d = loadmat(m, simplify_cells=True)
            for k, v in d.items():
                if isinstance(v, dict) and 'Tro' in v:
                    truth[os.path.basename(m)] = float(v['Tro'])
        except Exception:
            pass
    return truth


SOURCES = {
    'Choi (REAL 60Hz)':  (str(config.DATA_ROOT / 'rolling-shutter videos for ENF extraction'
                              / '**' / '*.MOV'), 120.0),
    'EV-ENFD (REAL 50)': (str(config.DATA_ROOT / 'EV-ENFD' / '**' / '*.mp4'), 100.0),
    'RAVDESS (REAL 60)': (str(config.DATA_ROOT / 'RAVDESS/**/01-*.mp4'), 120.0),
    'Sora':              (str(config.DATA_ROOT / 'Forensic_Video_Pool/Sora/**/*.mp4'), 120.0),
    'Kling':             (str(config.DATA_ROOT / 'Forensic_Video_Pool/Kling/**/*.mp4'), 120.0),
    'StepVideo':         (str(config.DATA_ROOT / 'Forensic_Video_Pool/StepVideo/**/*.mp4'), 100.0),
    'HunyuanVideo':      (str(config.DATA_ROOT / 'Forensic_Video_Pool/HunyuanVideo/**/*.mp4'), 120.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--dur', type=float, default=60.0)
    a = ap.parse_args()

    truth = choi_true_tro()
    if truth:
        print(f'Choi ground-truth T_ro values found: '
              f'{sorted(set(round(v, 5) for v in truth.values()))}\n')

    print('CONTRAST = max(line quality over the T_ro sweep) / median(quality).')
    print('  high contrast + a defined peak  -> real rolling-shutter ENF')
    print('  contrast ~ 1 (flat sweep)       -> frame-locked comb, no ENF\n')
    hdr = (f'{"source":19s} {"fps":>7s} {"line":>5s} {"qual@best":>10s} {"qual@med":>9s} '
           f'{"CONTRAST":>9s} {"best T_ro":>10s} {"frac of frame":>13s}')
    print(hdr); print('-' * len(hdr))

    summary = {}
    for name, (pat, centre) in SOURCES.items():
        paths = sorted(glob.glob(pat, recursive=True))
        np.random.default_rng(0).shuffle(paths)
        got = 0
        contrasts = []
        for p in paths:
            try:
                M, fps = video_rowmatrix(p, dur=a.dur)
            except Exception:
                continue
            if M is None or fps < 20 or M.shape[0] < 60:
                continue
            tros, q = sweep(M, fps, centre)
            if not np.isfinite(q).any() or np.median(q) <= 0:
                continue
            i = int(np.argmax(q))
            contrast = float(q[i] / (np.median(q) + 1e-30))
            contrasts.append(contrast)
            print(f'{name[:19]:19s} {fps:7.3f} {centre:5.0f} {q[i]:10.1f} '
                  f'{np.median(q):9.1f} {contrast:9.2f} {tros[i]:10.5f} '
                  f'{tros[i] * fps:13.3f}')
            got += 1
            if got >= a.n:
                break
        if contrasts:
            summary[name] = (float(np.median(contrasts)), len(contrasts))
        print()

    print('=' * 78)
    print('MEDIAN CONTRAST BY SOURCE  (the discriminator)')
    print('=' * 78)
    for k, (v, n) in sorted(summary.items(), key=lambda x: -x[1][0]):
        print(f'   {k:22s} n={n:2d}   contrast {v:7.2f}')
    print('\nA real ENF should peak at one T_ro.  A comb tooth is reconstruction-'
          '\ninvariant, so its sweep is flat and contrast approaches 1.')


if __name__ == '__main__':
    main()
