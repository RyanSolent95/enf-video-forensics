# -*- coding: utf-8 -*-
"""Two tests built on the VALIDATED T_ro estimator.  TEMPORARY SCRIPT.

The estimator (see confound_tro_validate.py) recovers Choi's true readout time to
within 0.024 of a frame period with no reference.  That gives two further tests:

TEST A -- WITHIN-SOURCE T_ro CONSISTENCY
  A real camera has ONE readout time (Choi: videos 0/1 both 0.0198, videos
  11/12/14/15 all 0.0126).  A generator has no sensor, so any "best T_ro" is
  arbitrary and should scatter.
  CAVEAT, stated up front: for a source whose target line is ON-comb, the sweep
  may be tracking the padding-induced comb rather than flicker, and that comb is
  a deterministic function of (fps, height) -- so it could cluster TIGHTLY for the
  wrong reason.  Read Test A only alongside Test B and the on_comb column.

TEST B -- IS THE RECOVERED TRACE GRID-LIKE?
  Reconstruct at the estimated T_ro, extract the ENF trace, and ask whether it
  behaves like a power grid.  From the project's own earlier finding: real ENF is
  temporally AUTOCORRELATED (lag-1 ~ +0.6 on non-overlapping windows) while a flat
  or noise-driven line is WHITE (~0).  A real grid also stays inside a narrow band
  (~+/-0.05 Hz) rather than wandering freely.
  This does not care where the carrier came from, only whether it behaves like
  mains, so it is independent of the frame-rate confound.

Run:  python confound_consistency.py --n 12 --dur 60
"""
from __future__ import annotations
import argparse, glob, os, sys, warnings
import numpy as np
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical import build_carrier, to_1k
from src.enf_extraction import extract_enf
from src.enf_survey import video_rowmatrix

warnings.filterwarnings('ignore')


def line_quality(sig, fs, centre, bw=1.0):
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), int(fs * 16)))
    b = (f >= centre - bw) & (f <= centre + bw)
    near = (f >= centre - 12) & (f <= centre + 12) & ~b
    if not b.any() or not near.any():
        return 0.0
    return float(p[b].max() / (np.median(p[near]) + 1e-30))


def estimate_tro(M, fps, centre, steps=28):
    """The validated reference-free estimator: argmax of line sharpness over T_ro."""
    period = 1.0 / fps
    tros = np.linspace(0.25 * period, 0.98 * period, steps)
    q = []
    for tro in tros:
        try:
            sig, fs = to_1k(*build_carrier(M, fps, tro=float(tro), remove_background=True))
            q.append(line_quality(sig, fs, centre))
        except Exception:
            q.append(0.0)
    q = np.asarray(q)
    i = int(np.argmax(q))
    return float(tros[i]), float(tros[i] * fps), float(q[i] / (np.median(q) + 1e-30))


def lag1(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan
    x = x - x.mean()
    d = np.dot(x, x)
    return float(np.dot(x[:-1], x[1:]) / d) if d > 0 else np.nan


SOURCES = {
    'Choi (REAL 60Hz)':  (str(config.DATA_ROOT / 'rolling-shutter videos for ENF extraction'
                              / '**' / '*.MOV'), 60.0),
    'EV-ENFD (REAL 50)': (str(config.DATA_ROOT / 'EV-ENFD' / '**' / '*.mp4'), 50.0),
    'RAVDESS (REAL 60)': (str(config.DATA_ROOT / 'RAVDESS/**/01-*.mp4'), 60.0),
    'Parliament (R 50)': (str(config.DATA_ROOT / 'Parliament & ENF Data' / '*.mp4'), 50.0),
    'Sora':              (str(config.DATA_ROOT / 'Forensic_Video_Pool/Sora/**/*.mp4'), 60.0),
    'Kling':             (str(config.DATA_ROOT / 'Forensic_Video_Pool/Kling/**/*.mp4'), 60.0),
    'StepVideo':         (str(config.DATA_ROOT / 'Forensic_Video_Pool/StepVideo/**/*.mp4'), 50.0),
    'HunyuanVideo':      (str(config.DATA_ROOT / 'Forensic_Video_Pool/HunyuanVideo/**/*.mp4'), 60.0),
    'Veo3':              (str(config.DATA_ROOT / 'Forensic_Video_Pool/Veo3/**/*.mp4'), 60.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--dur', type=float, default=60.0)
    a = ap.parse_args()

    print('TEST A: spread of the estimated T_ro within a source (MAD, frame fractions)')
    print('        real camera -> tight;  no sensor -> scattered')
    print('TEST B: is the recovered trace grid-like?  lag-1 autocorrelation and drift band')
    print('        real mains -> lag1 ~ +0.6 and drift within ~0.05 Hz;  noise -> lag1 ~ 0\n')
    hdr = (f'{"source":19s} {"n":>3s} {"fps":>7s} {"onComb":>7s} | {"T_ro med":>9s} '
           f'{"T_ro MAD":>9s} | {"lag1":>7s} {"drift Hz":>9s} {"sd Hz":>8s} {"contrast":>9s}')
    print(hdr); print('-' * len(hdr))

    for name, (pat, grid) in SOURCES.items():
        paths = sorted(glob.glob(pat, recursive=True))
        np.random.default_rng(0).shuffle(paths)
        fr, l1, dr, sd, ct, fpss, oncomb = [], [], [], [], [], [], None
        got = 0
        for p in paths:
            try:
                M, fps = video_rowmatrix(p, dur=a.dur)
            except Exception:
                continue
            if M is None or fps < 20 or M.shape[0] < 60:
                continue
            centre = 2 * grid
            if oncomb is None:
                k = round(centre / fps)
                oncomb = abs(k * fps - centre) <= 2.0
            try:
                tro, frac, contrast = estimate_tro(M, fps, centre)
                sig, fs = to_1k(*build_carrier(M, fps, tro=tro, remove_background=True))
                # NON-OVERLAPPING windows: overlap manufactures autocorrelation
                enf = extract_enf(sig, fs, grid, harmonic=2, frame_sec=8.0, hop_sec=8.0)[1]
            except Exception:
                continue
            if len(enf) < 6:
                continue
            fr.append(frac); ct.append(contrast); fpss.append(fps)
            l1.append(lag1(enf))
            dr.append(float(np.nanmax(enf) - np.nanmin(enf)))
            sd.append(float(np.nanstd(enf)))
            got += 1
            if got >= a.n:
                break
        if not fr:
            print(f'{name[:19]:19s}  no usable clips'); continue
        fr = np.asarray(fr)
        mad = float(np.median(np.abs(fr - np.median(fr))))
        print(f'{name[:19]:19s} {len(fr):3d} {np.median(fpss):7.3f} {str(oncomb):>7s} | '
              f'{np.median(fr):9.3f} {mad:9.3f} | {np.nanmedian(l1):7.3f} '
              f'{np.nanmedian(dr):9.4f} {np.nanmedian(sd):8.4f} {np.median(ct):9.2f}')

    print('\nRead TEST A only together with the onComb column: where the target line is')
    print('on-comb the sweep may be tracking the padding artefact, which is deterministic')
    print('in (fps, height) and would cluster tightly for the WRONG reason.')


if __name__ == '__main__':
    main()
