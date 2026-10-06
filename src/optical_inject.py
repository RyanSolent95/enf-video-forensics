"""Synthetic rolling-shutter ENF injection for the optical channel.

The audio channel injects a synthetic hum into a hum-free speech carrier
(``enf_audio.inject_enf``). The optical channel is the mirror image: a video's
per-row luminance already carries the scene and - for studio footage like
RAVDESS - a real mains flicker too. To build *controlled* training examples we
(1) remove each clip's static scene, (2) suppress any real flicker line, then
(3) inject a synthetic flicker whose instantaneous frequency is twice a chosen
OU ENF, placed at each row's true rolling-shutter exposure time. Extraction then
reuses the same ``enf_extraction.extract_enf`` engine, so a round-trip recovers
the injected ENF - exactly as in the audio channel.

RAVDESS clips are ~4 s, too short to resolve drift alone, so several are
concatenated into a longer carrier and one *continuous* ENF is injected across
the whole thing (the scene has joins; the injected ENF does not). Real clips,
by contrast, should be used individually as genuine examples - concatenating
independent real recordings splices their ENFs and fabricates a staircase
"drift" that is not a single grid's signal.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.optical import decode_row_matrix, build_carrier, to_1k
from src.enf_audio import make_enf_frequency


# ---------------------------------------------------------------------------
# Synthetic frame-rate comb (the new negative class for the confound retrain).
# ---------------------------------------------------------------------------
# The standard capture rates in the corpus. Each lands a comb tooth (k*fps) in a
# measurement band, so a detector that reads comb energy as a genuine line is
# fooled at exactly these rates: 25 -> 4*25=100 (50 Hz band); 50 -> 2*50=100;
# 24 -> 5*24=120 (60 Hz band); 29.97 -> 4*29.97=119.88; 30 -> 4*30=120.
COMB_FPS = (24.0, 25.0, 30000.0 / 1001.0, 30.0, 50.0)


def _frame_comb_component(n_frames: int, rng, amp: float,
                          gop_range=(6, 16)) -> np.ndarray:
    """A per-frame broadband offset (flat, no drift): one scalar per frame that,
    broadcast across a frame's rows, becomes a comb at every ``k*fps``. Sharp
    I-frame spikes on a short GOP cadence strengthen the lower teeth, as in real
    encoded video. Returned as a length-``n_frames`` vector, to be added as a
    column broadcast onto a row matrix."""
    c = rng.standard_normal(n_frames)
    gop = int(rng.integers(*gop_range))
    c[::gop] += rng.uniform(1.5, 4.0) * rng.choice([-1.0, 1.0])
    return amp * c


def synth_comb_signal(rng, fps: float, tro: float, dur_s: float,
                      enf_fs: int = 1000, height: int = 1080,
                      noise_std: float = 1.0, depth: float = 2.0) -> np.ndarray:
    """Synthesise a 1 kHz carrier that carries ONLY a frame-rate comb - flat
    teeth at every ``k*fps`` and no drifting grid line - on a realistic noise
    floor. This is the artefact the confound mistakes for genuine ENF.

    Physical model: a per-frame brightness offset (auto-exposure / GOP-driven
    compression) is constant across the rows of a frame but varies frame to
    frame. Broadcasting one scalar per frame across all rows and reconstructing
    on the same rolling-shutter timeline as a real carrier (:func:`build_carrier`)
    places a comb at ``k*fps`` - dead flat, because it is locked to the camera
    clock, not the grid. Crucially the in-band tooth is left intact (unlike the
    ``absent`` class, whose suppression notch removes exactly that tooth), so the
    detector can finally see a flat in-band comb labelled not-genuine.

    ``depth`` scales the comb amplitude relative to ``noise_std`` (the SNR
    analogue, matched to the injected classes).
    """
    n_frames = max(int(round(dur_s * fps)), 8)
    M = rng.normal(0.0, noise_std, size=(n_frames, height))       # per-(frame,row) noise floor
    M = M + _frame_comb_component(n_frames, rng, depth * noise_std)[:, None]
    sig, fs = build_carrier(M, fps, tro=tro)                      # ravel -> comb at k*fps; bg-removal only centres it
    sig1k, _ = to_1k(sig, fs, enf_fs)
    return sig1k


def load_carrier(clip_paths, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Decode clips, remove each clip's own static scene, and concatenate.

    Per-clip background removal is essential: subtracting a *global* temporal
    mean across several different scenes leaves each clip's scene structure
    behind, and that residual swamps the flicker. Returns ``(M, fps)``.
    """
    mats, fps = [], None
    for p in clip_paths:
        M, fps = decode_row_matrix(p, max_frames=max_frames)
        mats.append(M - M.mean(axis=0, keepdims=True))   # per-clip scene removal
    return np.concatenate(mats, axis=0), fps


def suppress_flicker(M: np.ndarray, fps: float, f0: float, hbw: float = 2.0) -> np.ndarray:
    """Notch out a real ``2*f0`` flicker line so a controlled ENF can be injected.

    Band-stops ``2*f0 +/- hbw`` Hz on the row signal (in the ``rows*fps``
    timeline, where the real line sits) and returns the cleaned row matrix. A
    no-op in practice on a genuinely flicker-free carrier.
    """
    N, H = M.shape
    nyq = (H * fps) / 2.0
    sos = butter(4, [(2 * f0 - hbw) / nyq, (2 * f0 + hbw) / nyq],
                 btype="bandstop", output="sos")
    flat = sosfiltfilt(sos, (M - M.mean(axis=0, keepdims=True)).ravel())
    return flat.reshape(N, H)


def inject_banding(M: np.ndarray, fps: float, tro: float,
                   enf: np.ndarray, sr_enf: int, depth: float = 2.0,
                   phase_jump_at: float | None = None,
                   phase_jump_rad: float = 0.0) -> np.ndarray:
    """Add synthetic rolling-shutter banding to a (cleaned) row matrix.

    The injected flicker oscillates at twice the ENF and is sampled at each
    row's true exposure time ``t(f, r) = f/fps + r*tro/H``, so the
    rolling-shutter geometry matches what extraction assumes. ``depth`` scales
    the banding amplitude relative to the carrier residual std (the SNR
    analogue; recovery saturates by ~2-3x). ``phase_jump_at`` (fraction 0-1)
    optionally inserts a sharp phase discontinuity at that point - the
    edit/splice signature. Returns the injected row matrix.
    """
    N, H = M.shape
    t_enf = np.arange(len(enf)) / sr_enf
    # running phase integral of the instantaneous frequency (trapezoidal)
    cumphase = np.concatenate([[0.0], np.cumsum((enf[:-1] + enf[1:]) / 2.0) / sr_enf])
    t_mat = (np.arange(N)[:, None] / fps) + (np.arange(H)[None, :] * (tro / H))
    phase = 2 * np.pi * 2 * np.interp(t_mat.ravel(), t_enf, cumphase).reshape(N, H)
    if phase_jump_at is not None:
        phase[int(phase_jump_at * N):, :] += phase_jump_rad   # discontinuity from this frame on
    return M + depth * M.std() * np.sin(phase)


# ---------------------------------------------------------------------------
# Labelled example generation (genuine + five fake classes) - optical mirror of
# enf_audio.make_example, sharing the class names so both channels are aligned.
# ---------------------------------------------------------------------------
FAKE_CLASSES = ("absent", "flat", "phase_discontinuity", "cross_regional", "splice", "comb")
ALL_CLASSES = ("genuine",) + FAKE_CLASSES


def make_optical_example(kind: str, clip_paths, grid_row, tro: float,
                         depth: float = 2.0, seed: int | None = None,
                         enf_fs: int = 1000, cross_grid_row=None,
                         suppress: bool = True, carrier=None,
                         carrier_hz: float | None = None, add_comb: bool = False,
                         comb_amp_frac: float = 0.6) -> dict:
    """Build one labelled optical example of the given class from RAVDESS clips.

    ``kind`` is one of ``ALL_CLASSES``. The carrier is concatenated from
    ``clip_paths`` (per-clip background removed) and, by default, has its real
    flicker suppressed so the injected ENF is the only coherent line. ``grid_row``
    is the claimed grid's OU parameter row; ``cross_grid_row`` (a different grid
    standard) is required only for the cross-regional class. All classes share
    the audio examples' return format - a 1 kHz ENF-carrier ``signal`` plus the
    ground-truth ENF - so they drop straight into the existing feature
    extractors and dataset.

    ``carrier`` optionally supplies a pre-loaded ``(M, fps)`` row matrix (e.g.
    from a cache); when given, ``clip_paths`` is ignored and no decoding happens.

    ``carrier_hz`` sets the flicker frequency the suppression notch removes; it
    should be the *carrier's own* grid (60 Hz for RAVDESS), decoupled from the
    injected grid, so a 50 Hz line can be injected without leaving the carrier's
    real 60 Hz flicker behind. Defaults to the injected grid (original behaviour).
    ``add_comb`` adds a realistic frame comb (at the carrier's fps) on top of the
    injected line, so genuine examples carry both a drifting line AND a comb tooth,
    exactly as real rolling-shutter footage does. Not applied to ``absent``/``comb``.
    """
    M, fps = carrier if carrier is not None else load_carrier(clip_paths)
    if suppress:
        notch_hz = carrier_hz if carrier_hz is not None else float(grid_row["nominal_Hz"])
        M = suppress_flicker(M, fps, notch_hz)
    dur = M.shape[0] / fps
    th, mu, sg = float(grid_row["theta"]), float(grid_row["mu_Hz"]), float(grid_row["sigma"])
    gt = None

    if kind == "genuine":
        gt, sr = make_enf_frequency(dur, enf_fs, th, mu, sg, seed)
        M = inject_banding(M, fps, tro, gt, sr, depth)

    elif kind == "absent":
        pass                                            # suppressed carrier, no flicker injected

    elif kind == "flat":
        sr = enf_fs
        gt = np.full(int(round(dur * sr)), mu)          # dead-constant nominal, no drift
        M = inject_banding(M, fps, tro, gt, sr, depth)

    elif kind == "phase_discontinuity":
        gt, sr = make_enf_frequency(dur, enf_fs, th, mu, sg, seed)
        M = inject_banding(M, fps, tro, gt, sr, depth, phase_jump_at=0.5, phase_jump_rad=np.pi)

    elif kind == "cross_regional":
        if cross_grid_row is None:
            raise ValueError("cross_regional requires cross_grid_row (a different grid standard)")
        gt, sr = make_enf_frequency(dur, enf_fs, float(cross_grid_row["theta"]),
                                    float(cross_grid_row["mu_Hz"]), float(cross_grid_row["sigma"]), seed)
        M = inject_banding(M, fps, tro, gt, sr, depth)

    elif kind == "splice":
        seed2 = (seed + 1) if seed is not None else None
        e1, sr = make_enf_frequency(dur / 2.0, enf_fs, th, mu, sg, seed)
        e2, _ = make_enf_frequency(dur - dur / 2.0, enf_fs, th, mu + 0.05, sg, seed2)
        gt = np.concatenate([e1, e2])
        M = inject_banding(M, fps, tro, gt, sr, depth)

    elif kind == "comb":
        # A frame-rate comb only, at a varied capture rate (not the carrier's own
        # fps), so the detector learns to reject the artefact rather than a rate.
        # No grid line is injected; the carrier supplies only realistic scale. A
        # wider, stronger depth spread covers the huge in-band teeth of real video.
        rng_c = np.random.default_rng(seed)
        fps_c = float(rng_c.choice(COMB_FPS))
        comb_depth = depth * float(rng_c.uniform(1.0, 3.0))
        sig = synth_comb_signal(rng_c, fps_c, tro, dur, enf_fs=enf_fs,
                                height=M.shape[1], noise_std=float(M.std()) or 1.0,
                                depth=comb_depth)
        return {"signal": sig, "fs": enf_fs, "gt_enf": None, "label": "comb",
                "grid": f"comb@{fps_c:.2f}fps", "tro": tro, "depth": depth}

    else:
        raise ValueError(f"unknown kind: {kind!r}")

    if add_comb and kind != "absent":
        # A genuine recording carries the drifting line AND a frame comb; adding
        # one teaches the model that a comb tooth is not by itself disqualifying.
        rng_ac = np.random.default_rng((seed or 0) + 20260728)
        amp = comb_amp_frac * (float(M.std()) or 1.0)
        M = M + _frame_comb_component(M.shape[0], rng_ac, amp)[:, None]

    sig, fs = to_1k(*build_carrier(M, fps, tro=tro), enf_fs)
    return {"signal": sig, "fs": fs, "gt_enf": gt, "label": kind,
            "grid": grid_row.name, "tro": tro, "depth": depth}


def make_optical_genuine(clip_paths, grid_row, tro: float, depth: float = 2.0,
                         seed: int | None = None, enf_fs: int = 1000,
                         suppress: bool = True) -> dict:
    """Convenience wrapper for the genuine class (used in notebook 09)."""
    return make_optical_example("genuine", clip_paths, grid_row, tro, depth=depth,
                                seed=seed, enf_fs=enf_fs, suppress=suppress)
