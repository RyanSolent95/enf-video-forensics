"""Optical ENF front-end: rolling-shutter row-luminance extraction from video.

A CMOS rolling-shutter sensor reads an image one row at a time, so under
mains-powered lighting each row samples a slightly later phase of the light's
flicker (which oscillates at twice the mains frequency: 100 Hz on 50 Hz grids,
120 Hz on 60 Hz grids). Taking the mean luminance of each row, in readout order
and concatenated across frames, yields a 1-D signal that carries the ENF -
exactly analogous to the audio hum. Frames are decoded with PyAV (already a
dependency; no OpenCV needed), and once the signal is downsampled to 1 kHz it is
identical in form to the audio channel, so ``enf_extraction.extract_enf`` (with
``harmonic=2``) recovers the ENF the same way. This is what unifies the two
channels.

Two effects must be handled or the recovered "ENF" is an artefact rather than
the grid signal (both verified against the simultaneously recorded power
reference, which is the electrical ground truth):

1. **Static scene -> false frame-rate harmonic.** Each row is consistently
   brighter or darker than its neighbours because of *what is in the frame*.
   Concatenated frame-by-frame that static pattern is periodic at the frame
   rate, and its harmonics land on exact multiples of the frame rate - including
   one at twice the *nominal* grid frequency for typical rates (4 x 30 fps =
   120 Hz). That false line is dead flat (locked to the camera clock, not the
   grid) and swamps the real flicker, so the extracted ENF pins to exactly the
   nominal frequency with no drift. Subtracting each row's temporal mean across
   frames removes the static scene and reveals the true drifting flicker. This
   single step takes the correlation with the power reference from ~0 to ~0.94.

2. **Inter-frame blanking -> phase error.** The rows are not read across the
   whole frame period; they are read across the (shorter) readout time ``Tro``,
   after which the sensor is idle until the next frame. Concatenating rows at
   ``rows * fps`` ("dirConcat") therefore places them at the wrong instants
   within each frame, injecting a periodic phase error. Reconstructing on the
   physically correct timeline - rows at the true readout rate ``height / Tro``
   with the idle gap zero-padded ("blanking-aware" / ``zeroingOut``) - removes
   it and lifts the correlation with the power reference to ~0.99.
"""

from __future__ import annotations

import numpy as np
import av
from scipy.signal import resample

from src.enf_extraction import extract_enf


def decode_row_matrix(video_path, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Decode a video into a ``(n_frames, rows)`` matrix of per-row mean luminance.

    Returns ``(M, fps)``. ``M[i]`` is the mean luminance of each row of frame
    ``i`` in readout order. Keeping the matrix (rather than a pre-flattened
    signal) lets callers cache the expensive decode once and then try different
    reconstructions cheaply.
    """
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate)
    rows = []
    for i, frame in enumerate(container.decode(video=0)):
        if max_frames is not None and i >= max_frames:
            break
        img = frame.to_ndarray(format="gray").astype(np.float64)
        rows.append(img.mean(axis=1))          # mean luminance per row
    container.close()
    return np.asarray(rows), fps


def readout_params(height: int, fps: float, tro: float) -> tuple[int, int]:
    """Rolling-shutter geometry from the readout time ``tro`` (seconds).

    Returns ``(fs_rows, n_blank)``: the true inter-row sample rate (the
    ``height`` rows are read across ``tro`` seconds, not the whole frame period)
    and the number of blank samples that pad the inter-frame idle interval.
    Reproduces the Choi dataset's ``paras`` (``fs_rounded``, ``numOfZeros``)
    exactly.
    """
    fs_rows = int(round(height / tro))
    frame_period = int(round(fs_rows / fps))
    n_blank = frame_period - height
    return fs_rows, n_blank


def build_carrier(M: np.ndarray, fps: float, tro: float | None = None,
                  remove_background: bool = True) -> tuple[np.ndarray, float]:
    """Turn a row matrix into a 1-D ENF carrier, returning ``(signal, fs)``.

    Parameters
    ----------
    M : (n_frames, rows) per-row mean luminance from :func:`decode_row_matrix`.
    fps : frame rate.
    remove_background : subtract each row's temporal mean across frames to
        remove the static scene (see module docstring, effect 1). Essential;
        leave it on unless you specifically want the raw signal for diagnostics.
    tro : rolling-shutter readout time (s). If given, the carrier is rebuilt on
        the physically correct timeline (blanking-aware / ``zeroingOut``,
        effect 2) at ``fs = height / tro``. If ``None``, rows are simply
        concatenated at ``fs = rows * fps`` (the ``dirConcat`` approximation):
        enough to track the drift, but with a small periodic phase error.
    """
    n_frames, rows = M.shape
    if remove_background:
        M = M - M.mean(axis=0, keepdims=True)
    if tro is None:
        return M.ravel(), rows * fps
    fs_rows, n_blank = readout_params(rows, fps, tro)
    blank = np.zeros((n_frames, max(n_blank, 0)))
    return np.concatenate([M, blank], axis=1).ravel(), float(fs_rows)


def to_1k(sig: np.ndarray, fs: float, fs_out: int = 1000) -> tuple[np.ndarray, int]:
    """Resample the carrier to 1 kHz (FFT-based; handles non-integer fs)."""
    n_out = int(round(len(sig) * fs_out / fs))
    return resample(sig - sig.mean(), n_out), fs_out


def extract_optical_enf(video_path, f0: float = 60.0, tro: float | None = None,
                        max_frames: int | None = None,
                        remove_background: bool = True,
                        **enf_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """End-to-end: video -> ENF time series, via the shared :func:`extract_enf`.

    Decodes the row matrix, builds the carrier (background-removed, optionally
    blanking-aware), downsamples to 1 kHz, and tracks the 2nd harmonic - the
    light flicker sits at ``2 * f0``, exactly as the audio hum does. Returns
    ``(t, enf)``.
    """
    M, fps = decode_row_matrix(video_path, max_frames=max_frames)
    sig, fs = build_carrier(M, fps, tro=tro, remove_background=remove_background)
    sig1k, fs1k = to_1k(sig, fs)
    return extract_enf(sig1k, fs1k, f0, harmonic=2, **enf_kwargs)
