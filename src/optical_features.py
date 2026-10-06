"""Multi-harmonic optical features for the comb-aware detector.

The shared ``dataset.spectrogram_features`` is band-limited to 40-130 Hz, which
sees only the fundamental and the 2nd harmonic. That is enough to read a single
grid line, but it cannot tell a genuine grid harmonic from a frame-rate comb
tooth, because the two coincide at the standard capture rates (see the frame-rate
confound). The distinguishing structure lives in the *wider* spectrum:

* a genuine grid line has energy at 2f / 4f / 6f only - harmonics spaced by
  ``2*f0`` (100 or 120 Hz apart) - and every one of them *drifts* together;
* a frame-rate comb has a tooth at every ``k*fps`` - spaced by ``fps`` (24-30 Hz
  apart, so far denser) - and every tooth is dead flat.

Widening the band to include 2f, 4f and 6f therefore exposes both discriminators
at once: harmonic *spacing* (sparse vs dense) and, across the time axis, *drift*
(wavy line vs straight tooth). This module is optical-only and deliberately does
not touch the audio channel's feature functions.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

from src.enf_extraction import extract_enf


def mh_spectrogram_features(sig: np.ndarray, fs: int, fmin: float = 40.0,
                            fmax: float = 370.0, nperseg: int = 2048,
                            noverlap: int = 1536) -> np.ndarray:
    """Wideband, per-example normalised log-power spectrogram (2-D, float32).

    Identical in construction to the shared audio feature (per-frequency median
    removal so the carrier's static spectral shape drops out, then a global
    normalise), but spanning 40-370 Hz so it covers the 2nd, 4th and 6th
    harmonics of both grids (100/200/300 and 120/240/360) and the dense teeth of
    a frame-rate comb. The detector's ``AdaptiveAvgPool2d`` absorbs the larger
    frequency axis with no architecture change.
    """
    f, _, Sxx = sp_signal.spectrogram(sig, fs, nperseg=nperseg, noverlap=noverlap)
    band = (f >= fmin) & (f <= fmax)
    S = 10.0 * np.log10(Sxx[band] + 1e-12)
    S = S - np.median(S, axis=1, keepdims=True)      # carrier-invariant baseline
    S = (S - S.mean()) / (S.std() + 1e-8)
    return S.astype(np.float32)


def mh_trace_features(sig: np.ndarray, fs: int) -> np.ndarray:
    """Per-band drift + prominence at BOTH candidate grids (50 and 60 Hz).

    The shared single-peak trace locks onto whichever 2nd-harmonic band is louder,
    which is often the frame-rate comb tooth (120 Hz at ~30 fps) rather than a
    genuine 100 Hz line. That is precisely why the detector cannot tell a genuine
    50 Hz recording (which carries an OFF-comb, drifting 100 Hz line) from a pure
    comb (a flat 120 Hz tooth, no 100 Hz line): it never examines the 100 Hz band
    when the comb tooth dominates.

    This examines each band explicitly and returns, for f0 in (50, 60),
    ``[drift_Hz, std_Hz, log1p(prominence)]``, plus the relative prominence ratio
    R = prom100/(prom100+prom120) and a compressed 100 Hz jitter - so the model
    can see a drifting line at 100 Hz even when the 120 Hz comb tooth is stronger.
    Eight features.
    """
    f, P = sp_signal.welch(sig - sig.mean(), fs, nperseg=min(len(sig), 8192))
    floor = float(np.median(P[(f >= 40) & (f <= 400)]) + 1e-20)
    feats, proms, jit100 = [], {}, 0.0
    for f0 in (50.0, 60.0):
        band = (f >= 2 * f0 - 2) & (f <= 2 * f0 + 2)
        prom = float(P[band].max() / floor) if band.any() else 0.0
        proms[f0] = prom
        try:
            _, enf = extract_enf(sig, fs, f0, frame_sec=8, hop_sec=2, harmonic=2)
            drift, std = float(enf.max() - enf.min()), float(enf.std())
            if f0 == 50.0 and len(enf) > 2:
                jit100 = float(np.var(np.diff(enf)))     # trajectory smoothness of the 100 Hz line
        except Exception:
            drift, std = 0.0, 0.0
        feats += [drift, std, float(np.log1p(prom))]
    # Relative prominence ratio: ~0 for a pure comb (no 100 Hz line), >>0 whenever
    # a genuine 100 Hz line is present even under a stronger 120 Hz comb tooth.
    # The single most separating feature on the real clips; handed to the model
    # explicitly because the small trace branch does not synthesise the ratio.
    # Plus a compressed 100 Hz jitter (real ENF wanders smoothly; noise jitters).
    R = proms[50.0] / (proms[50.0] + proms[60.0] + 1e-9)
    feats += [R, float(np.log1p(jit100 * 1e6))]
    return np.array(feats, dtype=np.float32)             # 8 features
