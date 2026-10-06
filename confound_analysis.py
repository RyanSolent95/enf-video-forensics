# -*- coding: utf-8 -*-
"""Standalone confound analysis for the optical ENF grid read.  TEMPORARY SCRIPT.

Written 2026-07-21 to settle whether the "regional grid fingerprint" is real ENF
or an artefact of the frame-rate comb.  Safe to delete once the finding is settled;
nothing else in the project imports it.

Run:
    python confound_analysis.py --n 40 --dur 30
    python confound_analysis.py --n 40 --dur 120 --only "Choi (REAL 60Hz)"

Resumable: every clip is cached to outputs/confound/<source>.json, so it can be
stopped and restarted.  Writes outputs/confound/results.csv at the end.

ONE DECODE PER CLIP, MANY METRICS.  Per clip it computes:
  * exact per-frame PTS -> detects variable frame rate, resamples onto a uniform grid
  * a motion mask from the per-pixel temporal variance -> masked and unmasked row signals
  * prominence at 100/120 (the CURRENT method, for comparison)
  * comb-excess against a SPLINE/POLYNOMIAL envelope fitted to >=6 neighbouring teeth
  * off-comb excess against the local noise floor (the metric that suits Choi)
  * STFT phase-drift slope and variance at the candidate line (camera-locked vs grid)
  * the same excess at NULL-CONTROL frequencies (neither grid line nor comb tooth)
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time, warnings
import numpy as np
import av
from scipy.signal import welch, stft
from numpy.polynomial import polynomial as Poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

warnings.filterwarnings('ignore')
OUT = config.OUTPUTS / 'confound'
GRID_LINES = (100.0, 120.0)
FS1K = 1000
MAX_COLS = 320          # column subsample for the variance map (ENF is global illumination)
GUARD_LINE = 3.0        # a comb tooth this close to a grid line is unusable as a neighbour
NULL_CONTROLS = (110.0, 133.0, 157.0)   # neither 100/120 nor (usually) a tooth


# --------------------------------------------------------------------------- decode
def decode(path, dur):
    """-> (stack[n,H,Wsub] float32, pts[n] seconds, nominal_fps).  One pass."""
    c = av.open(str(path))
    v = c.streams.video[0]
    nominal = float(v.average_rate or 30)
    frames, pts, t0, ikeys = [], [], None, []
    for fr in c.decode(video=0):
        if getattr(fr, 'pict_type', None) is not None and str(fr.pict_type) == 'I':
            ikeys.append(len(pts))
        t = float(fr.pts * v.time_base) if fr.pts is not None else (len(pts) / nominal)
        if t0 is None:
            t0 = t
        if t - t0 > dur:
            break
        img = fr.to_ndarray(format='gray')
        step = max(1, img.shape[1] // MAX_COLS)
        frames.append(img[:, ::step].astype(np.float32))
        pts.append(t - t0)
    c.close()
    if len(frames) < 30:
        return None, None, nominal, []
    H = min(f.shape[0] for f in frames)
    W = min(f.shape[1] for f in frames)
    return np.stack([f[:H, :W] for f in frames]), np.asarray(pts), nominal, ikeys


def timing(pts, nominal):
    """Exact fps from PTS, VFR flag, jitter, dropped-frame count.

    fps comes from a LEAST-SQUARES fit of pts against frame index, not from the
    median of diffs: it averages out jitter and keeps enough precision for the
    fractional NTSC rates (30000/1001 = 29.9700299...), where rounding to 29.97
    would shift the 4th harmonic by ~0.0005 Hz and corrupt phase tracking.
    """
    if len(pts) < 3:
        return nominal, False, 0.0, 0
    n = np.arange(len(pts), dtype=np.float64)
    A = np.vstack([n, np.ones(len(n))]).T
    slope, _ = np.linalg.lstsq(A, pts.astype(np.float64), rcond=None)[0]
    fps = 1.0 / slope if slope > 0 else nominal
    dt = np.diff(pts)
    dt = dt[dt > 0]
    med = float(np.median(dt)) if len(dt) else 0.0
    jitter = float(np.std(dt) / med) if med > 0 else 0.0
    dropped = int(np.sum(dt > 1.5 * med)) if med > 0 else 0
    return float(fps), bool(jitter > 1e-3), jitter, dropped


def row_signals(stack, pts, fps_exact, mask_motion):
    """Row-luminance carrier resampled onto a uniform 1 kHz grid using TRUE frame times.

    Row r of frame n is exposed at  pts[n] + r*(frame_period/H)  under the dirConcat
    assumption.  Building the time axis from real PTS makes this correct for variable
    frame rates, where assuming a constant fps smears the comb teeth.
    """
    N, H, W = stack.shape
    # --- crop letterbox / static borders BEFORE anything else ---
    # A black bar is constant in time, so row-centring drives it to exactly zero.
    # A block of zeros repeating every frame is a periodic rectangular envelope,
    # which injects energy straight into the k*fps comb we are measuring against.
    rsd = stack.std(axis=(0, 2))
    live = rsd > (0.02 * max(rsd.max(), 1e-9))
    if live.any():
        top, bot = int(np.argmax(live)), int(H - np.argmax(live[::-1]))
        if bot - top >= 32:
            stack = stack[:, top:bot, :]
    N, H, W = stack.shape
    if mask_motion:
        var = stack.var(axis=0)                       # per-pixel temporal variance
        thr = np.percentile(var, 70)                  # keep the calmest 70% of pixels
        keep = var <= thr
        cnt = keep.sum(axis=1).astype(np.float32)
        cnt[cnt < 1] = np.nan
        rows = (stack * keep[None]).sum(axis=2) / cnt[None]
        if not np.isfinite(rows).all():
            rows = np.where(np.isfinite(rows), rows, np.nanmean(rows))
        frac = float(keep.mean())
    else:
        rows = stack.mean(axis=2)
        frac = 1.0

    rows = rows - rows.mean(axis=0, keepdims=True)     # remove the static scene
    period = 1.0 / fps_exact
    t = (pts[:, None] + (np.arange(H)[None, :] * (period / H))).ravel()
    v = rows.ravel()
    order = np.argsort(t)
    t, v = t[order], v[order]
    grid = np.arange(t[0], t[-1], 1.0 / FS1K)
    sig = np.interp(grid, t, v)                       # uniform-time resample
    return sig - sig.mean(), frac, H


# --------------------------------------------------------------------------- metrics
def psd(sig):
    f, p = welch(sig, FS1K, nperseg=min(len(sig), FS1K * 16))
    return f, p


def peak(f, p, c, bw=1.5):
    b = (f >= c - bw) & (f <= c + bw)
    return float(p[b].max()) if b.any() else np.nan


def teeth(fps, lo=40.0, hi=400.0):
    k = np.arange(1, int(hi / fps) + 2)
    fh = k * fps
    m = (fh >= lo) & (fh <= hi)
    return k[m], fh[m]


def comb_excess(f, p, fps, line, deg=2, min_teeth=6):
    """Excess of the grid line over a polynomial envelope fitted through neighbouring
    comb teeth, in log space.  Quantisation makes the comb decay non-linearly, so a
    straight line through it biases the centre point; a low-order polynomial in log-k
    tracks the curvature.

    Also returns a LEAVE-ONE-OUT NULL: for each non-grid tooth, refit the envelope
    without it and score it the same way.  That distribution is what "a tooth landing
    off the envelope by chance" looks like, and it is the only defensible threshold
    for calling an excess real.

    Returns (excess, n_teeth, on_comb, loo_null_list).
    """
    k, fh = teeth(fps)
    usable = [(kk, ff) for kk, ff in zip(k, fh)
              if all(abs(ff - gl) > GUARD_LINE for gl in GRID_LINES)]
    if len(usable) < min_teeth:
        return None, len(usable), None, []
    kk = np.array([u[0] for u in usable], float)
    pv = np.array([peak(f, p, u[1]) for u in usable])
    ok = np.isfinite(pv) & (pv > 0)
    kk, pv = kk[ok], pv[ok]
    if len(kk) < min_teeth:
        return None, len(kk), None, []
    x, y = np.log(kk), np.log(pv)
    d = min(deg, max(1, len(kk) - 2))

    def fit_predict(xs, ys, xq):
        dd = min(d, max(1, len(xs) - 2))
        return float(np.exp(Poly.polyval(xq, Poly.polyfit(xs, ys, dd))))

    # leave-one-out null over the teeth
    loo = []
    for i in range(len(kk)):
        m = np.ones(len(kk), bool); m[i] = False
        env_i = fit_predict(x[m], y[m], x[i])
        if env_i > 0:
            loo.append(float(pv[i] / env_i))

    k_line = line / fps
    env = fit_predict(x, y, np.log(k_line))
    pk = peak(f, p, line)
    on_comb = bool(abs(round(k_line) * fps - line) <= 2.0)
    if not np.isfinite(pk) or env <= 0:
        return None, len(kk), on_comb, loo
    return float(pk / env), len(kk), on_comb, loo


def floor_excess(f, p, line, bw=1.5):
    """Peak over the LOCAL median noise floor, excluding the line itself.
    This is the right statistic when the line is OFF the comb (Choi at 23/28 fps)."""
    near = (f >= line - 12) & (f <= line + 12) & (np.abs(f - line) > bw)
    if not near.any():
        return None
    return float(peak(f, p, line, bw) / (np.median(p[near]) + 1e-30))


def phase_drift(sig, line, fps_exact, win_s=None):
    """STFT phase at the candidate line, unwrapped over time.

    A camera-locked comb tooth sits at EXACTLY k*fps, so its phase is stationary
    relative to the frame clock: slope ~ 0.  Real mains flicker is locked to the grid,
    never exactly k*fps, so the phase drifts, and it WANDERS as the grid drifts.
    Returns (df_hz, resid_sd, coherence, n_windows).
    """
    # adapt the window to the clip: aim for >=6 windows at 75% overlap, floor 1 s.
    if win_s is None:
        win_s = max(1.0, min(4.0, (len(sig) / FS1K) / 4.0))
    nper = int(win_s * FS1K)
    if len(sig) < nper * 2:
        return None
    f, t, Z = stft(sig, FS1K, nperseg=nper, noverlap=int(nper * 0.75))
    i = int(np.argmin(np.abs(f - line)))
    z = Z[i]
    if len(z) < 4:
        return None
    ph = np.unwrap(np.angle(z))
    A = np.vstack([t, np.ones(len(t))]).T
    slope, _ = np.linalg.lstsq(A, ph, rcond=None)[0]
    resid = ph - (A @ np.linalg.lstsq(A, ph, rcond=None)[0])
    return (float(slope / (2 * np.pi)),          # Hz offset from the bin centre
            float(resid.std()),
            float(np.abs(np.mean(np.exp(1j * resid)))),
            int(len(z)))


def analyse(path, dur):
    stack, pts, nominal, ikeys = decode(path, dur)
    if stack is None:
        return {'ok': False, 'why': 'too few frames'}
    fps_exact, vfr, jitter, dropped = timing(pts, nominal)
    if fps_exact < 20:
        return {'ok': False, 'why': 'below fps envelope', 'fps': round(fps_exact, 3)}

    rec = {'ok': True, 'fps_hdr': round(nominal, 3), 'fps_pts': round(fps_exact, 7),
           'vfr': vfr, 'jitter': round(jitter, 5), 'dropped': dropped, 'frames': int(stack.shape[0]),
           'rows': int(stack.shape[1]), 'dur_s': round(float(pts[-1]), 2)}
    # GOP cadence: an I-frame every G frames reinforces the comb at fps/G and its
    # harmonics.  If a spectral line sits at fps/G, compression made it, not physics.
    if len(ikeys) > 1:
        g = np.diff(np.asarray(ikeys))
        rec['gop'] = int(np.median(g))
        rec['gop_hz'] = round(float(fps_exact / max(np.median(g), 1)), 4)
    else:
        rec['gop'] = None; rec['gop_hz'] = None

    for tag, masked in (('raw', False), ('msk', True)):
        sig, frac, nrows = row_signals(stack, pts, fps_exact, masked)
        f, p = psd(sig)
        rec[f'{tag}_maskfrac'] = round(frac, 3)
        rec[f'{tag}_rows_used'] = nrows
        loo_all = []
        for line in GRID_LINES:
            L = int(line)
            ex, nt, on_comb, loo = comb_excess(f, p, fps_exact, line)
            loo_all += loo
            rec[f'{tag}_{L}_prom'] = round(peak(f, p, line) /
                                           (np.median(p[(f >= 40) & (f <= 400)]) + 1e-30), 2)
            rec[f'{tag}_{L}_excess'] = None if ex is None else round(ex, 3)
            rec[f'{tag}_{L}_teeth'] = nt
            rec[f'{tag}_{L}_oncomb'] = on_comb
            rec[f'{tag}_{L}_floor'] = None if (fe := floor_excess(f, p, line)) is None else round(fe, 2)
            pd_ = phase_drift(sig, line, fps_exact)
            if pd_:
                rec[f'{tag}_{L}_df'] = round(pd_[0], 5)
                rec[f'{tag}_{L}_phsd'] = round(pd_[1], 3)
                rec[f'{tag}_{L}_coh'] = round(pd_[2], 3)
                rec[f'{tag}_{L}_nwin'] = pd_[3]
        # ---- multi-harmonic test ----
        # ENF harmonics sit at m*2f_grid; comb teeth at k*fps.  Where fps is a
        # FRACTIONAL broadcast rate (29.97, 23.976) the small offset accumulates
        # with m and the two separate by the 3rd-4th harmonic.  Where fps is an
        # EXACT rate (24/25/30) they never separate at any m.  Higher harmonics
        # also help because compression decays the comb faster than the flicker.
        for grid in (50, 60):
            for m in (1, 2, 3, 4):
                fh = m * 2 * grid
                if fh > 450:
                    continue
                k = round(fh / fps_exact)
                sep = abs(fh - k * fps_exact)
                ex, _, _, _ = comb_excess(f, p, fps_exact, fh)
                # TIGHT-BAND SEPARATION: at fractional NTSC rates the offset grows
                # with m (0.12, 0.24, 0.36, 0.48 Hz).  Once sep exceeds the Welch
                # resolution we can measure the ENF line and the comb tooth as two
                # SEPARATE peaks and take their ratio, which no envelope fit needs.
                df_res = float(f[1] - f[0])
                if sep > 3 * df_res and sep < 2.0:
                    bwt = max(df_res, sep / 3.0)
                    p_enf = peak(f, p, fh, bwt)
                    p_tooth = peak(f, p, k * fps_exact, bwt)
                    if np.isfinite(p_enf) and np.isfinite(p_tooth) and p_tooth > 0:
                        rec[f'{tag}_g{grid}_m{m}_enf_over_tooth'] = round(float(p_enf / p_tooth), 3)
                rec[f'{tag}_g{grid}_m{m}_sep'] = round(float(sep), 3)
                rec[f'{tag}_g{grid}_m{m}_excess'] = None if ex is None else round(ex, 3)
                rec[f'{tag}_g{grid}_m{m}_floor'] = (None if (v := floor_excess(f, p, fh)) is None
                                                    else round(v, 2))

        # leave-one-out null over the comb teeth: what a tooth scores by chance
        if loo_all:
            rec[f'{tag}_loo_med'] = round(float(np.median(loo_all)), 3)
            rec[f'{tag}_loo_p95'] = round(float(np.percentile(loo_all, 95)), 3)
            rec[f'{tag}_loo_max'] = round(float(np.max(loo_all)), 3)
            rec[f'{tag}_loo_n'] = len(loo_all)
        for c in NULL_CONTROLS:                      # off-tooth sanity check only
            rec[f'{tag}_null{int(c)}_floor'] = None if (v := floor_excess(f, p, c)) is None else round(v, 2)
    return rec


# --------------------------------------------------------------------------- sources
def sources():
    D = config.DATA_ROOT
    return {
        # long-duration REAL positive controls: the only footage where the
        # multi-harmonic tight-band separation has the resolution to fire.
        'Parliament (REAL 50Hz)': str(D / 'Parliament & ENF Data' / '*.mp4'),
        'MIT lecture (REAL)':     str(D / 'MIT_Test_Lectures' / '*.mp4'),
        # EV-ENFD ships simultaneous grid-voltage references, so it is a second
        # ground-truthed control alongside Choi, and it is a 50 Hz grid (Wuhan).
        'EV-ENFD (REAL 50Hz)': str(D / 'EV-ENFD' / '**' / '*.mp4'),
        'Choi (REAL 60Hz)':  str(D / 'rolling-shutter videos for ENF extraction' / '**' / '*.MOV'),
        'RAVDESS (REAL 60)': str(D / 'RAVDESS/**/01-*.mp4'),
        'CombinedDS-real':   str(D / 'CombinedDataset/Real/*.mp4'),
        'realai-real':       str(D / 'realai-video-dataset/real/*.mp4'),
        'realai-ai':         str(D / 'realai-video-dataset/ai/*.mp4'),
        'StepVideo':         str(D / 'Forensic_Video_Pool/StepVideo/**/*.mp4'),
        'Kling':             str(D / 'Forensic_Video_Pool/Kling/**/*.mp4'),
        'Sora':              str(D / 'Forensic_Video_Pool/Sora/**/*.mp4'),
        'HunyuanVideo':      str(D / 'Forensic_Video_Pool/HunyuanVideo/**/*.mp4'),
        'Veo3':              str(D / 'Forensic_Video_Pool/Veo3/**/*.mp4'),
        'CogVideo':          str(D / 'Forensic_Video_Pool/CogVideo/**/*.mp4'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40, help='clips per source')
    ap.add_argument('--dur', type=float, default=30.0, help='seconds analysed per clip')
    ap.add_argument('--only', default=None, help='restrict to one source name')
    ap.add_argument('--fresh', action='store_true', help='ignore the cache')
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    srcs = sources()
    if a.only:
        srcs = {k: v for k, v in srcs.items() if k == a.only}
        if not srcs:
            print('no such source; choose from:', list(sources())); return

    for name, pat in srcs.items():
        cpath = OUT / f'{name.replace(" ", "_").replace("(", "").replace(")", "")}.json'
        rec = {} if a.fresh or not cpath.exists() else json.load(open(cpath))
        paths = sorted(glob.glob(pat, recursive=True))
        np.random.default_rng(0).shuffle(paths)
        paths = paths[:a.n]
        todo = [p for p in paths if os.path.relpath(p, str(config.DATA_ROOT)) not in rec]
        print(f'== {name}: {len(paths)} clips, {len(todo)} to do ==', flush=True)
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            key = os.path.relpath(p, str(config.DATA_ROOT))
            try:
                rec[key] = analyse(p, a.dur)
            except Exception as e:
                rec[key] = {'ok': False, 'why': type(e).__name__ + ': ' + str(e)[:90]}
            if i % 5 == 0 or i == len(todo):
                json.dump(rec, open(cpath, 'w'), indent=0)
                el = time.time() - t0
                print(f'   {i}/{len(todo)}  {el/i:.1f}s/clip  eta {(len(todo)-i)*el/i/60:.1f}min',
                      flush=True)
        json.dump(rec, open(cpath, 'w'), indent=0)

    # ---- flatten to CSV ----
    import csv
    rows = []
    for jf in sorted(OUT.glob('*.json')):
        src = jf.stem.replace('_', ' ')
        for clip, r in json.load(open(jf)).items():
            if not isinstance(r, dict):
                continue
            rows.append({'source': src, 'clip': clip, **r})
    if rows:
        keys = sorted({k for r in rows for k in r})
        keys = ['source', 'clip'] + [k for k in keys if k not in ('source', 'clip')]
        with open(OUT / 'results.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
        print(f'\nwrote {OUT / "results.csv"}  ({len(rows)} clips)')
        print('Next: python confound_report.py')


if __name__ == '__main__':
    main()
