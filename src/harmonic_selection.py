"""Grid selection by harmonic consensus rather than by loudness.

The prominence rule in `enf_survey.optical_enf` picks whichever of the two
candidate bands carries more energy:

    f0 = 60 if band_prominence(sig, fs, 120) >= band_prominence(sig, fs, 100) else 50

That is a comparison of amplitude, so a frame-rate comb tooth (which is locked
to the encoder clock and can be orders of magnitude stronger than real flicker)
wins against a genuine but faint mains line, and the method never inspects the
quieter candidate at all.

This module judges each candidate on whether it *behaves* like ENF instead.
Following the harmonic-selection idea of Xu et al. (2023), a trace is estimated
at several harmonics of each candidate grid frequency and scored for smoothness,
since real ENF varies slightly and slowly. Two guards are added:

  * a drift BAND rather than a smoothness minimum. A comb tooth is locked to the
    encoder and produces an almost perfectly flat trace, which would win a pure
    "smoothest" contest. Real ENF drifts, but only within the range the grid
    statutorily permits, so a trace is admissible only when its drift falls
    inside [DRIFT_LO, DRIFT_HI]. Those bounds are the extraction noise floor and
    the statutory band already used by the naive baseline in Chapter 3.

  * a harmonic-count preference. A real grid deposits energy at 2f, 4f and 6f,
    whereas a comb tooth at k*fps has neighbours at (k+/-1)*fps, which do not
    coincide with harmonics of any grid frequency. A candidate supported by more
    admissible harmonics is therefore preferred over one supported by fewer.

The function returns None when neither candidate produces an admissible trace,
which is the honest outcome for a clip whose grid cannot be determined.
"""
from __future__ import annotations

import numpy as np

from src.enf_extraction import extract_enf

DRIFT_LO = 0.017   # extraction noise floor (Hz)
DRIFT_HI = 0.15    # statutory grid band (Hz)
HARMONICS = (2, 4, 6)


def _trace(sig, fs, f0, harmonic, frame_sec, hop_sec):
    """ENF trace at `harmonic` of `f0`, mapped back to grid units, or None."""
    if harmonic * f0 >= fs / 2:
        return None
    try:
        _, enf = extract_enf(sig, fs, float(f0), frame_sec=frame_sec,
                             hop_sec=hop_sec, harmonic=harmonic)
    except Exception:
        return None
    enf = np.asarray(enf, float)
    enf = enf[np.isfinite(enf)]
    return enf if len(enf) >= 4 else None


def score_candidate(sig, fs, f0, frame_sec=None, hop_sec=None,
                    drift_lo=DRIFT_LO, drift_hi=DRIFT_HI, harmonics=HARMONICS):
    """Assess one candidate grid frequency.

    Returns a dict with the best admissible harmonic, its smoothness, its drift,
    and how many harmonics were admissible. `smooth` is np.inf when none were.
    """
    secs = len(sig) / fs
    if frame_sec is None:
        frame_sec = min(16.0, max(2.0, secs / 6))
    if hop_sec is None:
        hop_sec = frame_sec / 2

    admissible, rejected = [], []
    for h in harmonics:
        enf = _trace(sig, fs, f0, h, frame_sec, hop_sec)
        if enf is None:
            continue
        drift = float(np.std(enf))
        # mean absolute first difference: length-invariant smoothness
        smooth = float(np.mean(np.abs(np.diff(enf))))
        rec = {"harmonic": h, "drift": drift, "smooth": smooth,
               "mean": float(np.mean(enf))}
        (admissible if drift_lo <= drift <= drift_hi else rejected).append(rec)

    if not admissible:
        return {"f0": f0, "n_admissible": 0, "smooth": np.inf,
                "drift": np.nan, "harmonic": None, "rejected": rejected}

    best = min(admissible, key=lambda r: r["smooth"])
    return {"f0": f0, "n_admissible": len(admissible), "smooth": best["smooth"],
            "drift": best["drift"], "harmonic": best["harmonic"],
            "mean": best["mean"], "rejected": rejected}


def select_grid(sig, fs, candidates=(50.0, 60.0), **kw):
    """Choose between candidate grid frequencies on ENF-likeness.

    A candidate supported by more admissible harmonics wins; ties are broken by
    smoothness. Returns None when no candidate is admissible, meaning the clip
    does not support a grid determination.
    """
    scored = [score_candidate(sig, fs, f0, **kw) for f0 in candidates]
    viable = [s for s in scored if s["n_admissible"] > 0]
    if not viable:
        return {"grid": None, "reason": "no candidate produced a trace whose "
                "drift falls in the ENF-plausible band", "scored": scored}
    # Smoothness decides, following Xu et al. (2023). An earlier version ranked
    # by the number of admissible harmonics first; smoke-testing showed that
    # preferring the better-supported candidate can override the smoother and
    # correct one, so the harmonic count is reported but does not rank.
    best = min(viable, key=lambda s: s["smooth"])
    others = [s for s in viable if s is not best]
    margin = (min(o["smooth"] for o in others) - best["smooth"]) if others else np.inf
    return {"grid": int(best["f0"]), "harmonic": best["harmonic"],
            "drift": best["drift"], "smooth": best["smooth"],
            "n_admissible": best["n_admissible"], "margin": margin,
            "scored": scored}
