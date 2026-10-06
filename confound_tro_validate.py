# -*- coding: utf-8 -*-
"""Validate the T_ro sweep against Choi's GROUND TRUTH.  TEMPORARY SCRIPT.

Choi ships, per video:
  * the true readout time T_ro in rowSig_*.mat -> paras.Tro
  * a simultaneously recorded mains waveform  power_iPhoneVideoN.wav

So we can ask the only question that matters before trusting the sweep on
unknown footage:

  1. TRUTH CURVE      sweep T_ro, extract the optical ENF at each value, and
                      correlate it with the power reference.  Does it peak at
                      the true T_ro?  (If not, the sweep is not an estimator.)
  2. PROXY CURVE      at the same T_ro values compute the REFERENCE-FREE line
                      quality used by confound_tro.py.  Does IT peak in the
                      same place?

Only if the proxy tracks the truth can the sweep be used on video where no
reference exists, which is the whole point.

Run:  python confound_tro_validate.py --dur 60
"""
from __future__ import annotations
import argparse, glob, os, re, sys, warnings
import numpy as np
from scipy.io import loadmat, wavfile
from scipy.signal import welch, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical import build_carrier, to_1k
from src.enf_extraction import extract_enf
from src.enf_survey import video_rowmatrix

warnings.filterwarnings('ignore')
BASE = config.DATA_ROOT / 'rolling-shutter videos for ENF extraction'


def truth_table():
    """video stem -> (Tro, fps, height, nominal)"""
    out = {}
    for m in sorted(glob.glob(str(BASE / '**' / '*.mat'), recursive=True)):
        stem = re.sub(r'^rowSig_', '', os.path.splitext(os.path.basename(m))[0])
        try:
            p = loadmat(m, simplify_cells=True)['paras']
            out[stem] = (float(p['Tro']), float(p['frameRate']),
                         int(p['height']), float(p['nominalFreq']))
        except Exception:
            pass
    return out


def ref_enf(stem, nominal):
    """ENF trace from the simultaneously recorded mains waveform."""
    hits = glob.glob(str(BASE / '**' / f'power_{stem}.wav'), recursive=True)
    if not hits:
        return None
    fs, x = wavfile.read(hits[0])
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != 1000:
        x = resample_poly(x, 1000, fs); fs = 1000
    return extract_enf(x - x.mean(), fs, nominal, harmonic=1)[1]


def line_quality(sig, fs, centre, bw=1.0):
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), int(fs * 16)))
    b = (f >= centre - bw) & (f <= centre + bw)
    near = (f >= centre - 12) & (f <= centre + 12) & ~b
    if not b.any() or not near.any():
        return 0.0
    return float(p[b].max() / (np.median(p[near]) + 1e-30))


def z(a):
    a = np.asarray(a, float); s = a.std()
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)


def corr_lag(a, b, maxlag=30):
    a, b = z(a), z(b)
    n = min(len(a), len(b))
    if n < 30:
        return np.nan
    a, b = a[:n], b[:n]
    best = -1.0
    for L in range(-maxlag, maxlag + 1):
        x = a[max(0, L):n + min(0, L)]
        y = b[max(0, -L):n + min(0, -L)]
        if len(x) < 25:
            continue
        r = np.corrcoef(x, y)[0, 1]
        if np.isfinite(r):
            best = max(best, float(r))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dur', type=float, default=60.0)
    ap.add_argument('--steps', type=int, default=32)
    a = ap.parse_args()

    truth = truth_table()
    print(f'ground truth loaded for {len(truth)} videos\n')
    vids = sorted(glob.glob(str(BASE / '**' / '*.MOV'), recursive=True))

    hdr = (f'{"video":18s} {"fps":>6s} {"true Tro":>9s} {"true frac":>9s} | '
           f'{"corr@true":>10s} {"best corr":>10s} {"corr frac":>9s} | '
           f'{"proxy frac":>10s} {"proxy err":>9s}')
    print(hdr); print('-' * len(hdr))

    rows = []
    for v in vids:
        stem = os.path.splitext(os.path.basename(v))[0]
        if stem not in truth:
            continue
        tro_true, fps_hdr, H, nominal = truth[stem]
        ref = ref_enf(stem, nominal)
        if ref is None:
            print(f'{stem:18s}  no power reference, skipped'); continue
        try:
            M, fps = video_rowmatrix(v, dur=a.dur)
        except Exception:
            continue
        if M is None or fps < 20:
            print(f'{stem:18s}  below fps envelope, skipped'); continue

        period = 1.0 / fps
        tros = np.linspace(0.25 * period, 0.98 * period, a.steps)
        corrs, quals = [], []
        for tro in tros:
            try:
                sig, fsx = to_1k(*build_carrier(M, fps, tro=float(tro),
                                                remove_background=True))
                enf = extract_enf(sig, fsx, nominal, harmonic=2)[1]
                corrs.append(corr_lag(enf, ref))
                quals.append(line_quality(sig, fsx, 2 * nominal))
            except Exception:
                corrs.append(np.nan); quals.append(0.0)
        corrs = np.asarray(corrs, float); quals = np.asarray(quals, float)
        if not np.isfinite(corrs).any():
            continue
        i_c = int(np.nanargmax(corrs)); i_q = int(np.argmax(quals))
        # correlation at the TRUE Tro
        i_t = int(np.argmin(np.abs(tros - tro_true)))
        rows.append((stem, fps, tro_true, tro_true * fps, corrs[i_t],
                     corrs[i_c], tros[i_c] * fps, tros[i_q] * fps,
                     abs(tros[i_q] - tro_true) * fps))
        print(f'{stem:18s} {fps:6.2f} {tro_true:9.5f} {tro_true*fps:9.3f} | '
              f'{corrs[i_t]:10.3f} {corrs[i_c]:10.3f} {tros[i_c]*fps:9.3f} | '
              f'{tros[i_q]*fps:10.3f} {abs(tros[i_q]-tro_true)*fps:9.3f}')

    if not rows:
        print('\nnothing validated'); return
    ct = np.array([r[4] for r in rows], float)
    cb = np.array([r[5] for r in rows], float)
    perr = np.array([r[8] for r in rows], float)
    cerr = np.array([abs(r[6] - r[3]) for r in rows], float)
    print('\n' + '=' * 78)
    print('VERDICT')
    print('=' * 78)
    print(f'  correlation with the power reference AT THE TRUE T_ro : median {np.nanmedian(ct):.3f}')
    print(f'  best correlation anywhere in the sweep                : median {np.nanmedian(cb):.3f}')
    print(f'  |argmax(corr) - true|  in frame fractions             : median {np.nanmedian(cerr):.3f}')
    print(f'  |argmax(proxy) - true| in frame fractions             : median {np.nanmedian(perr):.3f}')
    print('\n  The sweep is a usable ESTIMATOR only if argmax(corr) lands near the true')
    print('  T_ro.  It is usable WITHOUT a reference only if argmax(proxy) does too.')


if __name__ == '__main__':
    main()
