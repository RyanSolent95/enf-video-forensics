# -*- coding: utf-8 -*-
"""ENF PRESENCE DETECTION by spatial consistency.

Implements Vatansever, Dirik and Memon (2017), "Detecting the Presence of ENF
Signal in Digital Videos: A Superpixel-Based Approach", IEEE Signal Processing
Letters 24(10), pp. 1463-1467.

PRINCIPLE.  Mains illumination is global, so every steady region of the frame
sees the SAME grid fluctuation.  Estimate an ENF trace independently from each
region, take the element-wise median as a consensus, and correlate each region
against it.  Agreement means a real shared illumination signal; disagreement
means each region is tracking its own noise.

Why this beats the spectral tests: a frame-rate comb tooth sits at exactly
k*fps, so its trace is FLAT in every region, and flat-versus-flat has no
correlation to find.  Only a genuinely shared fluctuation produces consensus.
No reference recording and no second camera are required.

TWO EXTRACTION ROUTES per region:
  alias  the paper's own route.  One intensity sample per FRAME, so the 100/120
         Hz flicker is undersampled and appears at the alias
             f_alias = | 2*f_grid - round(2*f_grid/fps)*fps |
         (their videos alias to 10.09 Hz: 100 - 3*29.97).  NOTE this is exactly
         where Vatansever et al. (2019) warn the method dies: when fps divides
         the flicker frequency the alias falls at DC.  Flagged, not hidden.
  rows   rolling-shutter route.  Horizontal bands, each giving its own row
         signal at band_rows*fps, extracted at 2*f_grid directly.  No aliasing,
         and it is the adaptation that suits Choi-style footage.

Paper settings reproduced: ~48 regions, 20 s STFT windows with 19 s overlap
(1 s ENF resolution), median-based representative trace, decision metrics taken
as the mean / median / max of the per-region correlations.

REGIONS: SLIC superpixels on the median frame (scikit-image), as in the paper,
with a regular-grid fallback if scikit-image is unavailable.  The method used is
recorded per clip in `region_method`.

Run:
    python enf_presence_superpixel.py --dur 150 --grid 50
    python enf_presence_superpixel.py --dur 150 --only "Choi (REAL 60Hz)"
"""
from __future__ import annotations
import argparse, glob, json, os, sys, warnings
import numpy as np
import av
from scipy.signal import stft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

warnings.filterwarnings('ignore')
OUT = config.OUTPUTS / 'presence'
N_REGIONS = 48           # paper: ~48 superpixels
WIN_S, HOP_S = 20.0, 1.0  # paper: 20 s window, 19 s overlap
STEADY_PCT = 60          # keep the calmest 60% of pixels as "steady"
MIN_STEADY_FRAC = 0.25   # a region needs this fraction steady to be used


# --------------------------------------------------------------------- decode
def decode(path, dur, max_w=480, max_h=540):
    """Decode to a uint8 stack, capped in both dimensions.

    MEMORY: a 150 s 1080p clip at 30 fps is 4500 x 1080 x 480 floats = 9.3 GB.
    Storing uint8 (the native depth) and halving tall frames brings that to about
    1.1 GB.  Row subsampling is safe here because ENF is a GLOBAL illumination
    effect, so neighbouring rows carry the same signal; it costs a little SNR and
    halves the rolling-shutter sample rate, which stays far above what is needed.
    """
    c = av.open(str(path))
    v = c.streams.video[0]
    fps_hdr = float(v.average_rate or 30)
    frames, pts, t0 = [], [], None
    for fr in c.decode(video=0):
        t = float(fr.pts * v.time_base) if fr.pts is not None else len(pts) / fps_hdr
        if t0 is None:
            t0 = t
        if t - t0 > dur:
            break
        img = fr.to_ndarray(format='gray')
        sx = max(1, img.shape[1] // max_w)
        sy = max(1, img.shape[0] // max_h)
        frames.append(img[::sy, ::sx])            # keep uint8
        pts.append(t - t0)
    c.close()
    if len(frames) < 60:
        return None, None, fps_hdr
    H = min(f.shape[0] for f in frames); W = min(f.shape[1] for f in frames)
    stack = np.stack([f[:H, :W] for f in frames])
    gb = stack.nbytes / 1e9
    if gb > 3.0:                                   # last-resort guard
        keep = max(1, int(np.ceil(gb / 3.0)))
        stack = stack[:, ::keep, :]
    return stack, np.asarray(pts), fps_hdr


def exact_fps(pts, fallback):
    if len(pts) < 3:
        return fallback
    n = np.arange(len(pts), dtype=float)
    A = np.vstack([n, np.ones(len(n))]).T
    slope = np.linalg.lstsq(A, pts.astype(float), rcond=None)[0][0]
    return float(1.0 / slope) if slope > 0 else fallback


# ------------------------------------------------------------------- tracking
def track(sig, fs, centre, win_s=WIN_S, hop_s=HOP_S, band=1.0):
    """STFT peak with quadratic interpolation -> instantaneous frequency trace."""
    nper = int(win_s * fs)
    if nper < 8 or len(sig) < nper * 2:
        return None
    novl = max(0, nper - int(hop_s * fs))
    f, _, Z = stft(sig - np.mean(sig), fs, nperseg=nper, noverlap=novl,
                   boundary=None, padded=False)
    S = np.abs(Z)
    keep = (f >= centre - band) & (f <= centre + band)
    if keep.sum() < 3:
        return None
    fb, Sb = f[keep], S[keep]
    df = fb[1] - fb[0]
    out = np.empty(Sb.shape[1])
    for i in range(Sb.shape[1]):
        k = int(np.argmax(Sb[:, i]))
        if 0 < k < len(fb) - 1:
            a, b, c = Sb[k - 1, i], Sb[k, i], Sb[k + 1, i]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            out[i] = fb[k] + d * df
        else:
            out[i] = fb[k]
    return out


try:
    from skimage.segmentation import slic as _slic
    REGION_METHOD = 'slic'
except Exception:
    REGION_METHOD = 'grid'


def region_map(stack, n_regions):
    """Return (labels[H,W], region_ids). SLIC superpixels on the median frame, as in
    Vatansever et al. (2017); falls back to a regular grid if scikit-image is absent."""
    N, H, W = stack.shape
    if REGION_METHOD == 'slic':
        med = np.median(stack[::max(1, N // 60)], axis=0).astype(np.float32)
        med = (med - med.min()) / (np.ptp(med) + 1e-6)
        labels = _slic(med, n_segments=n_regions, compactness=0.1,
                       channel_axis=None, start_label=0)
        return labels, np.unique(labels)
    # fallback: regular grid
    rows_n = max(2, min(int(round(np.sqrt(n_regions * H / max(W, 1)))), 12))
    cols_n = max(2, int(round(n_regions / rows_n)))
    ry = np.linspace(0, H, rows_n + 1).astype(int)
    cx = np.linspace(0, W, cols_n + 1).astype(int)
    labels = np.zeros((H, W), int)
    rid = 0
    for i in range(rows_n):
        for j in range(cols_n):
            labels[ry[i]:ry[i+1], cx[j]:cx[j+1]] = rid; rid += 1
    return labels, np.unique(labels)


def z(a):
    a = np.asarray(a, float); s = np.nanstd(a)
    return (a - np.nanmean(a)) / s if s > 1e-12 else np.zeros_like(a)


def consensus_rho(traces):
    """Median consensus trace, then Pearson of each region against it."""
    M = np.vstack(traces)
    Er = np.nanmedian(M, axis=0)
    if np.nanstd(Er) < 1e-12:
        return None, Er, np.zeros(len(traces))   # flat consensus -> nothing shared
    rho = []
    for row in M:
        if np.nanstd(row) < 1e-12:
            rho.append(0.0); continue
        r = np.corrcoef(z(row), z(Er))[0, 1]
        rho.append(float(r) if np.isfinite(r) else 0.0)
    return np.asarray(rho), Er, np.asarray(rho)


def analyse(path, dur, grid_hz):
    stack, pts, fps_hdr = decode(path, dur)
    if stack is None:
        return {'ok': False, 'why': 'too few frames'}
    fps = exact_fps(pts, fps_hdr)
    N, H, W = stack.shape
    flick = 2.0 * grid_hz
    k = round(flick / fps)
    f_alias = abs(flick - k * fps)

    rec = {'ok': True, 'fps': round(fps, 5), 'frames': N, 'dur_s': round(float(pts[-1]), 1),
           'f_alias': round(float(f_alias), 4),
           'alias_degenerate': bool(f_alias < 0.25)}

    # ---- steady-pixel mask (the paper's "pixels that do not change with time") ----
    if stack.nbytes < 8e8:
        var = stack.astype(np.float32).var(axis=0)
    else:
        # large stacks: compute the variance map row-band by row-band to stay in RAM
        var = np.empty((H, W), np.float32)
        for r0 in range(0, H, 64):
            var[r0:r0 + 64] = stack[:, r0:r0 + 64, :].astype(np.float32).var(axis=0)
    steady = var <= np.percentile(var, STEADY_PCT)
    rec['steady_frac'] = round(float(steady.mean()), 3)

    # ---- regions: SLIC superpixels (paper) with a regular-grid fallback ----
    # The paper segments a representative frame into content-aware superpixels of
    # uniform colour/brightness/texture; a regular grid is only an approximation.
    labels, region_ids = region_map(stack, N_REGIONS)
    rec['regions'] = len(region_ids)
    rec['region_method'] = REGION_METHOD

    # ================= ROUTE 1: alias (the paper's own) =================
    tr_alias = []
    if not rec['alias_degenerate']:
        for rid in region_ids:
            region = (labels == rid)
            sel = region & steady
            # need enough steady pixels, both in absolute terms and as a fraction
            # of this superpixel (a region that is mostly moving is not usable)
            if sel.sum() < 25 or sel.sum() < MIN_STEADY_FRAC * region.sum():
                continue
            # mean over the steady pixels of this superpixel, per frame
            idx = np.where(sel.ravel())[0]
            y = stack.reshape(N, -1)[:, idx].astype(np.float32).mean(axis=1)
            t = track(y - y.mean(), fps, f_alias, band=min(1.0, f_alias * 0.5 + 0.2))
            if t is not None and len(t) >= 8:
                tr_alias.append(t)
    if len(tr_alias) >= 4:
        L = min(len(t) for t in tr_alias)
        rho, Er, _ = consensus_rho([t[:L] for t in tr_alias])
        rec['alias_n'] = len(tr_alias)
        rec['alias_rho_mean'] = None if rho is None else round(float(np.mean(rho)), 3)
        rec['alias_rho_med'] = None if rho is None else round(float(np.median(rho)), 3)
        rec['alias_rho_max'] = None if rho is None else round(float(np.max(rho)), 3)
        rec['alias_consensus_sd'] = round(float(np.nanstd(Er)), 5)
    else:
        rec['alias_n'] = len(tr_alias)

    # ================= ROUTE 2: rolling-shutter horizontal bands =================
    # Each band gives its own row signal; a real flicker is shared across bands.
    tr_rows, nb = [], 8
    by = np.linspace(0, H, nb + 1).astype(int)
    for i in range(nb):
        m = steady[by[i]:by[i+1], :]
        if m.mean() < MIN_STEADY_FRAC:
            continue
        blk = stack[:, by[i]:by[i+1], :].astype(np.float32)
        rows = (blk * m[None]).sum(axis=2) / np.maximum(m.sum(axis=1), 1)[None]
        rows = rows - rows.mean(axis=0, keepdims=True)
        fs_rows = rows.shape[1] * fps
        sig = rows.ravel()
        # resample to 1 kHz for a common timebase
        n_out = int(round(len(sig) * 1000.0 / fs_rows))
        if n_out < 4000:
            continue
        sig = np.interp(np.linspace(0, len(sig) - 1, n_out), np.arange(len(sig)), sig)
        t = track(sig - sig.mean(), 1000.0, flick, band=1.0)
        if t is not None and len(t) >= 8:
            tr_rows.append(t)
    if len(tr_rows) >= 4:
        L = min(len(t) for t in tr_rows)
        rho, Er, _ = consensus_rho([t[:L] for t in tr_rows])
        rec['rows_n'] = len(tr_rows)
        rec['rows_rho_mean'] = None if rho is None else round(float(np.mean(rho)), 3)
        rec['rows_rho_med'] = None if rho is None else round(float(np.median(rho)), 3)
        rec['rows_rho_max'] = None if rho is None else round(float(np.max(rho)), 3)
        rec['rows_consensus_sd'] = round(float(np.nanstd(Er)), 5)
    else:
        rec['rows_n'] = len(tr_rows)
    return rec


SOURCES = {
    'Choi (REAL 60Hz)':      (str(config.DATA_ROOT / 'rolling-shutter videos for ENF extraction'
                                  / '**' / '*.MOV'), 60.0),
    'EV-ENFD (REAL 50Hz)':   (str(config.DATA_ROOT / 'EV-ENFD' / '**' / '*.mp4'), 50.0),
    'Parliament (REAL 50Hz)': (str(config.DATA_ROOT / 'Parliament & ENF Data' / '*.mp4'), 50.0),
    'MIT lecture (REAL 60)': (str(config.DATA_ROOT / 'MIT_Test_Lectures' / '*.mp4'), 60.0),
    'CombinedDS-real':       (str(config.DATA_ROOT / 'CombinedDataset/Real/*.mp4'), 50.0),
    'Sora':                  (str(config.DATA_ROOT / 'Forensic_Video_Pool/Sora/**/*.mp4'), 60.0),
    'Kling':                 (str(config.DATA_ROOT / 'Forensic_Video_Pool/Kling/**/*.mp4'), 60.0),
    'StepVideo':             (str(config.DATA_ROOT / 'Forensic_Video_Pool/StepVideo/**/*.mp4'), 50.0),
    'HunyuanVideo':          (str(config.DATA_ROOT / 'Forensic_Video_Pool/HunyuanVideo/**/*.mp4'), 60.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--dur', type=float, default=150.0,
                    help='paper needs >=2 min; shorter is reported but flagged')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    srcs = {k: v for k, v in SOURCES.items() if (a.only is None or k == a.only)}
    print(f'Vatansever et al. (2017) superpixel ENF-presence detection')
    print(f'{N_REGIONS} regions, {WIN_S:.0f}s windows, median consensus, '
          f'dur={a.dur:.0f}s (paper minimum 120s)\n')
    print(f'{"source":21s} {"clip":26s} {"fps":>7s} {"alias":>7s} {"deg":>4s} | '
          f'{"aRho_med":>8s} {"aRho_max":>8s} | {"rRho_med":>8s} {"rRho_max":>8s}')
    print('-' * 108)

    allrec = {}
    for name, (pat, grid) in srcs.items():
        paths = sorted(glob.glob(pat, recursive=True))
        np.random.default_rng(0).shuffle(paths)
        got, rows = 0, []
        for p in paths:
            try:
                r = analyse(p, a.dur, grid)
            except Exception as e:
                print(f'{name[:21]:21s} {os.path.basename(p)[:26]:26s}  ERROR {type(e).__name__}: {str(e)[:40]}')
                continue
            if not r.get('ok'):
                continue
            rows.append(r)
            print(f'{name[:21]:21s} {os.path.basename(p)[:26]:26s} {r["fps"]:7.3f} '
                  f'{r["f_alias"]:7.3f} {"YES" if r["alias_degenerate"] else "no":>4s} | '
                  f'{str(r.get("alias_rho_med","-")):>8s} {str(r.get("alias_rho_max","-")):>8s} | '
                  f'{str(r.get("rows_rho_med","-")):>8s} {str(r.get("rows_rho_max","-")):>8s}')
            got += 1
            if got >= a.n:
                break
        allrec[name] = rows
        print()

    json.dump(allrec, open(OUT / 'presence.json', 'w'), indent=1)
    print('=' * 78)
    print('MEDIAN CONSENSUS CORRELATION BY SOURCE')
    print('=' * 78)
    print(f'{"source":22s} {"n":>3s} {"alias rho":>10s} {"rows rho":>9s}  note')
    for name, rows in allrec.items():
        if not rows:
            continue
        ar = [r['alias_rho_med'] for r in rows if r.get('alias_rho_med') is not None]
        rr = [r['rows_rho_med'] for r in rows if r.get('rows_rho_med') is not None]
        deg = sum(1 for r in rows if r['alias_degenerate'])
        note = f'{deg}/{len(rows)} alias-degenerate' if deg else ''
        print(f'{name[:22]:22s} {len(rows):3d} '
              f'{(np.median(ar) if ar else float("nan")):10.3f} '
              f'{(np.median(rr) if rr else float("nan")):9.3f}  {note}')
    print(f'\nwrote {OUT / "presence.json"}')
    print('High consensus correlation = every region sees the same fluctuation = real ENF.')


if __name__ == '__main__':
    main()
