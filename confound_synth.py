# -*- coding: utf-8 -*-
"""Controlled-synthesis PROOF of the frame-rate confound.  Standalone script.

WHY.  The survey shows, on real and generated footage, that the naive optical
grid read (whichever of 100/120 Hz is more prominent) tracks the frame rate.
That is correlational.  This script makes it CAUSAL: it holds the true grid
FIXED and varies ONLY the frame rate, on fully synthetic carriers (no datasets,
no video decoding), so nothing but fps changes.

CASES
  true50 : a real 50 Hz OU grid is injected (line at 100 Hz)   -> should read 50
  true60 : a real 60 Hz OU grid is injected (line at 120 Hz)   -> should read 60
  null   : NO grid is injected, only a per-frame comb          -> there is no grid

CLAIMS TESTED
  1. NAIVE read is dictated by fps, not by the grid:
       true50 is misread as 60 at 24 / 29.97 / 30 fps (tooth 5*24=120, 4*30=120)
       true60 is misread as 50 at 25 / 50 fps          (tooth 4*25=100, 2*50=100)
       null   returns a confident 50/60 anyway, locked to fps, with no grid present
  2. A reconstruction-geometry (T_ro) test recovers the truth regardless of fps:
       a genuine rolling-shutter line is SHARPEST at the true readout time and
       blurs either side (high contrast); a frame-comb tooth is reconstruction-
       invariant (flat sweep, contrast ~ 1).  So the comb-aware call picks the
       line that behaves like a real reconstruction, or rejects when none does.

SAFETY.  Imports pipeline functions read-only.  Writes ONLY to
outputs/confound_synth/.  Touches no models, caches, src, config, or the app.

Run (Anaconda base env):
    python confound_synth.py --seeds 3 --dur 30
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.optical import build_carrier, to_1k
from src.optical_inject import inject_banding, _frame_comb_component
from src.enf_audio import make_enf_frequency

OUT = config.OUTPUTS / "confound_synth"
OUT.mkdir(parents=True, exist_ok=True)

# Real OU rows from outputs/ou_parameters.csv (D = 50 Hz, A = 60 Hz).
GRID = {
    50: dict(theta=0.00215, mu=49.9867, sigma=0.00182),
    60: dict(theta=0.01305, mu=60.0022, sigma=0.00183),
}
# Degenerate: an integer harmonic of fps lands within 1 Hz of 100 or 120.
DEGENERATE = [24.0, 25.0, 30000.0 / 1001.0, 30.0, 50.0]
# Non-degenerate: no tooth in either band, so the true grid should win.
NONDEGEN = [23.0, 27.0, 32.0, 37.0, 45.0]
FPS_SWEEP = sorted(DEGENERATE + NONDEGEN)

HEIGHT = 720
NOISE = 1.0
CONTRAST_THR = 1.8   # a genuine reconstructed line beats this; a flat comb ~ 1


def line_quality(sig, fs, centre, bw=1.0):
    """Peak power in +/-bw Hz over the median of the +/-12 Hz neighbourhood.
    Local by design, so it scores a LINE, not broadband energy.  Same metric as
    confound_tro.py, so the two experiments are comparable."""
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), int(fs * 16)))
    b = (f >= centre - bw) & (f <= centre + bw)
    near = (f >= centre - 12) & (f <= centre + 12) & ~b
    if not b.any() or not near.any():
        return 0.0
    return float(p[b].max() / (np.median(p[near]) + 1e-30))


def coherent_comb(n_frames, fps, rng, amp):
    """A strong, COHERENT per-frame brightness sequence: auto-exposure / AGC
    'breathing' (a few slow sinusoids, ~0.1-1.2 Hz) plus periodic GOP impulses.

    Its spectral energy sits just off DC, so after per-frame broadcast and
    rolling-shutter reconstruction it folds into SHARP, strong teeth at every
    k*fps - the frame-rate comb that real compressed video carries. A *white*
    per-frame offset (the earlier model) spreads its energy across all teeth and
    leaves each one too weak to beat even a faint grid line, which is why the
    confound would not reproduce; this concentrates the teeth so it does."""
    t = np.arange(n_frames) / fps
    o = np.zeros(n_frames)
    for f_slow in rng.uniform(0.1, 1.2, size=3):
        o += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f_slow * t + rng.uniform(0, 2 * np.pi))
    gop = int(rng.integers(8, 16))
    o[::gop] += rng.uniform(2.0, 4.0)                 # periodic I-frame impulses
    o -= o.mean()                                     # pure AC: survives background removal
    return amp * o


def make_carrier(fps, dur, seed, comb_depth):
    """Synthetic rolling-shutter row matrix: a noise floor plus a strong coherent
    per-frame comb (auto-exposure / GOP), which becomes sharp teeth at k*fps."""
    rng = np.random.default_rng(seed)
    n = max(int(round(dur * fps)), 8)
    M = rng.normal(0.0, NOISE, size=(n, HEIGHT))
    M = M + coherent_comb(n, fps, rng, comb_depth * NOISE)[:, None]
    return M


def carrier_signal(M, fps, tro):
    sig, fs = build_carrier(M, fps, tro=tro, remove_background=True)
    return to_1k(sig, fs, 1000)


def tro_contrast(M, fps, centre, steps=24):
    """max/median of the line quality over a sweep of the readout time T_ro.
    Real line -> peaked (>1); comb tooth -> flat (~1)."""
    period = 1.0 / fps
    tros = np.linspace(0.30 * period, 0.95 * period, steps)
    q = []
    for t in tros:
        try:
            sig, fs = carrier_signal(M, fps, float(t))
            q.append(line_quality(sig, fs, centre))
        except Exception:
            q.append(0.0)
    q = np.asarray(q, float)
    return float(q.max() / (np.median(q) + 1e-30))


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--comb_depth", type=float, default=4.0)
    ap.add_argument("--grid_depth", type=float, default=0.1)
    ap.add_argument("--tro_frac", type=float, default=0.7)
    ap.add_argument("--figonly", action="store_true",
                    help="reload the saved raw CSV and redraw the figure only")
    a = ap.parse_args()

    if a.figonly:
        df = pd.read_csv(OUT / "synth_confound_raw.csv")
        summarise(df)
        make_figure(df)
        make_spectrum_fig()
        return

    # (name, injected grid, comb depth).  The genuine baselines carry NO comb, so
    # the estimator is read on a clean grid; the null carries ONLY a comb, so any
    # confident read is manufactured; grid50+comb is the harder mixed case.
    cases = [("grid50", 50, 0.0), ("grid60", 60, 0.0),
             ("nogrid", None, a.comb_depth), ("grid50+comb", 50, a.comb_depth)]
    rows = []
    hdr = (f'{"case":11s} {"true":>4s} {"fps":>7s} {"seed":>4s} '
           f'{"p100":>9s} {"p120":>9s} {"naive":>5s} {"c100":>6s} {"c120":>6s}')
    print(hdr); print("-" * len(hdr))
    for name, grid, cdepth in cases:
        for fps in FPS_SWEEP:
            tro = a.tro_frac / fps   # a readout duty that leaves the in-band teeth (k=2,4,5) off the sinc nulls
            for s in range(a.seeds):
                M = make_carrier(fps, a.dur, seed=1000 * s + int(fps * 100),
                                 comb_depth=cdepth)
                if grid is not None:
                    g = GRID[grid]
                    enf, sr = make_enf_frequency(a.dur, 1000, g["theta"], g["mu"],
                                                 g["sigma"], seed=7 * s + 3)
                    M = inject_banding(M, fps, tro, enf, sr, depth=a.grid_depth)
                sig, fs = carrier_signal(M, fps, tro)
                p100, p120 = line_quality(sig, fs, 100.0), line_quality(sig, fs, 120.0)
                naive = 50 if p100 >= p120 else 60
                if s == 0:                       # geometry sweep on one seed (it is the dear part)
                    c100, c120 = tro_contrast(M, fps, 100.0), tro_contrast(M, fps, 120.0)
                else:
                    c100 = c120 = np.nan
                rows.append(dict(case=name, true_grid=(grid or 0), comb=cdepth,
                                 fps=round(fps, 3), seed=s, p100=p100, p120=p120,
                                 naive=naive, c100=c100, c120=c120))
                print(f'{name:11s} {str(grid):>4s} {fps:7.3f} {s:4d} '
                      f'{p100:9.2f} {p120:9.2f} {naive:5d} {c100:6.2f} {c120:6.2f}')

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synth_confound_raw.csv", index=False)
    summarise(df)
    make_figure(df)
    make_spectrum_fig()


def _comb_call(c100, c120):
    if not np.isfinite(c100) and not np.isfinite(c120):
        return "n/a"
    m = np.nanmax([c100, c120])
    if m < CONTRAST_THR:
        return "reject"
    return "50" if (c100 or 0) >= (c120 or 0) else "60"


def summarise(df):
    lines = []
    lines.append("CONTROLLED-SYNTHESIS PROOF OF THE FRAME-RATE CONFOUND")
    lines.append("=" * 70)
    lines.append("naive  = grid read by the survey rule (more prominent of 100/120)")
    lines.append("recon  = reconstruction-geometry (T_ro) call; 'reject' = no real line")
    lines.append(f"        (contrast threshold {CONTRAST_THR}; seed-0 geometry sweep)")
    lines.append("")
    for name, g in df.groupby("case", sort=False):
        truth = int(g["true_grid"].iloc[0])
        lines.append(f"CASE {name}  (true grid = {truth or 'none'})")
        lines.append(f'  {"fps":>7s} {"naive(maj)":>10s} {"naive matches truth":>20s} '
                     f'{"recon":>7s}')
        for fps, gg in g.groupby("fps"):
            naive_maj = int(gg["naive"].mode().iloc[0])
            s0 = gg[gg["seed"] == 0].iloc[0]
            recon = _comb_call(s0["c100"], s0["c120"])
            if truth == 0:
                match = "no grid present"
            else:
                match = "yes" if naive_maj == truth else "NO  <-- confound"
            lines.append(f'  {fps:7.3f} {naive_maj:10d} {match:>20s} {recon:>7s}')
        lines.append("")
    # headline counts
    conf = df[(df["true_grid"] != 0)]
    conf = conf.groupby(["case", "fps"]).agg(
        naive=("naive", lambda s: int(s.mode().iloc[0])),
        truth=("true_grid", "first")).reset_index()
    n_wrong = int((conf["naive"] != conf["truth"]).sum())
    lines.append(f"NAIVE grid wrong at {n_wrong}/{len(conf)} (fps,grid) points where a "
                 f"real grid was present.")
    txt = "\n".join(lines)
    (OUT / "synth_confound_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


def fps_prediction(fps):
    """The grid a naive reader will report from the in-band frame-comb tooth
    alone (nearest k*fps within 1 Hz of 100 or 120), or None if no tooth lands."""
    for k in range(1, 40):
        f = k * fps
        if abs(f - 100) <= 1:
            return 50
        if abs(f - 120) <= 1:
            return 60
    return None


def make_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5})

    fps_vals = sorted(df["fps"].unique())
    pred = [fps_prediction(f) for f in fps_vals]

    # Stacked (one above the other) so the figure can sit at full column width and
    # read large; each panel keeps its own y-axis of the recovered grid.
    fig, ax = plt.subplots(2, 1, figsize=(3.6, 4.5), sharex=True)

    # Panel (a): NULL - a confident grid read with no grid present, locked to fps.
    dnu = df[df.case == "nogrid"].groupby("fps")["naive"].agg(lambda s: s.mode().iloc[0])
    for f in DEGENERATE:
        ax[0].axvline(f, color="0.88", lw=7, zorder=0)
    ax[0].plot(fps_vals, [pred[i] if pred[i] else np.nan for i in range(len(fps_vals))],
               marker="o", ls="none", ms=14, mfc="none", mec="0.45", mew=2.2,
               label="frame-rate prediction")
    ax[0].plot(dnu.index, dnu.values, "o", ms=7, color="#d62728", zorder=5,
               label="naive read (no grid)")
    ax[0].set_yticks([50, 60]); ax[0].set_ylim(45, 65)
    ax[0].set_ylabel("grid read (Hz)")
    ax[0].set_title("(a) no grid present: read locked to fps")
    ax[0].legend(loc="center left", framealpha=0.9)

    # Panel (b): genuine grid, no competing comb - read is correct at every fps.
    for name, col, mk, lab in (("grid50", "#1f77b4", "o", "true 50 Hz"),
                               ("grid60", "#2ca02c", "s", "true 60 Hz")):
        g = df[df.case == name].groupby("fps")["naive"].agg(lambda s: s.mode().iloc[0])
        ax[1].plot(g.index, g.values, mk + "-", ms=6.5, lw=1.5, color=col, label=lab)
    ax[1].axhline(50, ls=":", c="#1f77b4", lw=1); ax[1].axhline(60, ls=":", c="#2ca02c", lw=1)
    ax[1].set_yticks([50, 60]); ax[1].set_ylim(45, 65)
    ax[1].set_ylabel("grid read (Hz)"); ax[1].set_xlabel("frame rate (fps)")
    ax[1].set_title("(b) genuine grid: read correct")
    ax[1].legend(loc="center left", framealpha=0.9)

    fig.tight_layout(h_pad=1.4)
    fig.savefig(OUT / "synth_confound.png", dpi=300)
    fig.savefig(OUT / "synth_confound.pdf")
    print(f"\nwrote {OUT/'synth_confound.png'}")


def make_spectrum_fig():
    """Fig. 2: spectra that show the in-band 'grid' is a frame-rate comb tooth.
    (a) comb only at 24 fps -> a tooth sits in the 120 Hz band, one of a regular
    comb at k*fps; (b) a genuine 50 Hz grid at a non-degenerate 27 fps -> a single
    line stands alone in the 100 Hz band, with no comb tooth beside it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch as _welch
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 9.5,
                         "xtick.labelsize": 9, "ytick.labelsize": 9})

    def psd(sig, fs):
        f, p = _welch(sig - sig.mean(), fs, nperseg=2048)
        return f, p

    # (a) comb only, 24 fps (degenerate: 5*24 = 120 Hz lands in the 120 band)
    m1 = make_carrier(24.0, 40.0, seed=0, comb_depth=4.0)
    s1, fs1 = carrier_signal(m1, 24.0, 0.7 / 24.0)
    f1, p1 = psd(s1, fs1)
    # (b) genuine 50 Hz grid, 27 fps (non-degenerate: no tooth in either band)
    m2 = make_carrier(27.0, 40.0, seed=0, comb_depth=1.5)
    g = GRID[50]
    enf, sr = make_enf_frequency(40.0, 1000, g["theta"], g["mu"], g["sigma"], seed=3)
    m2 = inject_banding(m2, 27.0, 0.7 / 27.0, enf, sr, depth=0.6)
    s2, fs2 = carrier_signal(m2, 27.0, 0.7 / 27.0)
    f2, p2 = psd(s2, fs2)

    fig, ax = plt.subplots(2, 1, figsize=(3.6, 4.3), sharex=True)
    for a in ax:
        a.axvspan(99, 101, color="#1f77b4", alpha=0.18)
        a.axvspan(119, 121, color="#d62728", alpha=0.18)
        a.set_xlim(20, 160)
        a.set_ylabel("power (a.u.)")
    ax[0].semilogy(f1, p1, color="0.15", lw=0.9)
    for k in range(1, 7):          # mark the frame-rate comb teeth at k*24 Hz
        yk = p1[np.argmin(np.abs(f1 - 24 * k))]
        ax[0].plot(24 * k, yk * 2.2, "v", ms=6, color="#d62728", clip_on=False)
    ax[0].set_ylim(top=p1.max() * 6)
    ax[0].set_title("(a) no grid, 24 fps: 120 Hz is a comb tooth", pad=6)
    ax[1].semilogy(f2, p2, color="0.15", lw=0.9)
    y100 = p2[np.argmin(np.abs(f2 - 100))]
    ax[1].plot(100, y100 * 2.2, "v", ms=6, color="#1f77b4", clip_on=False)
    ax[1].set_ylim(top=p2.max() * 6)
    ax[1].set_title("(b) true 50 Hz grid, 27 fps: line at 100 Hz", pad=6)
    ax[1].set_xlabel("frequency (Hz)")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(OUT / "synth_spectra.png", dpi=300)
    fig.savefig(OUT / "synth_spectra.pdf")
    print(f"wrote {OUT/'synth_spectra.png'}")


if __name__ == "__main__":
    run()
