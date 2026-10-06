"""ENF grid-match authentication channel (notebook 19 / the 3rd ENF pathway).

The idea: a genuine recording's ENF is the real grid's frequency at the moment it
was recorded, so it MATCHES the published grid-frequency history at its claimed
time. An AI-generated or ENF-free clip, or one with a falsified timestamp, matches
nothing. This turns ENF from "is there a signal?" into "does the signal correspond
to a real grid signature?" - authentication rather than detection.

Front-end: **Hilbert instantaneous frequency**. A tight band-pass around the
recording's dominant mains harmonic, then the analytic-signal phase derivative,
gives a continuous frequency estimate with none of the STFT-bin or pYIN-semitone
resolution limits. On the WHU benchmark this lifted clean-extraction coverage from
~16% (STFT peak-picking) to ~55%.

Matching:
  * verify(): correlate at a CLAIMED time (small +/- lag search for clock error)
    -> an authentication score. The realistic deployment case.
  * search(): blind normalised cross-correlation across a long reference (e.g. a
    24 h grid record) -> a recovered timestamp. Harder; needs a long clean trace.

Reference sources: WHU's own clean carrier, NESO 1 s GB frequency, or the
power-grid-frequency.org multi-region data.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch, butter, filtfilt, hilbert, resample_poly, fftconvolve
from scipy.ndimage import uniform_filter1d, median_filter

from src.detectors import DetectorResult


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def dominant_harmonic(x: np.ndarray, fs: float, f0: float = 50.0, kmax: int = 8):
    """Strongest mains harmonic (1..kmax) by band prominence, and its prominence.

    The ENF often survives at a harmonic (e.g. 200 Hz) even when the mic/preamp
    high-passes the fundamental away, so the right harmonic is recording-specific.
    """
    f, p = welch(x, fs, nperseg=int(min(len(x), fs * 8)))
    hi = min(480.0, fs / 2 - 1)
    noise = np.median(p[(f >= 40) & (f <= hi)]) + 1e-20
    best_k, best = 1, 0.0
    for k in range(1, kmax + 1):
        c = f0 * k
        if c > fs / 2 - 2:
            break
        b = (f >= c - 1) & (f <= c + 1)
        if b.any() and p[b].max() / noise > best:
            best, best_k = p[b].max() / noise, k
    return best_k, float(best)


def hilbert_enf(x: np.ndarray, fs: float, harmonic: int, f0: float = 50.0,
                bw: float = 1.0, smooth_s: float = 32.0, out_hz: float = 1.0) -> np.ndarray:
    """Fundamental-Hz ENF via the analytic signal of a tight band-pass around
    ``harmonic*f0``. Phase-derivative -> instantaneous frequency, spikes clipped
    and median-filtered, smoothed to the slow grid drift, decimated to ``out_hz``."""
    c = f0 * harmonic
    b, a = butter(4, [(c - bw) / (fs / 2), (c + bw) / (fs / 2)], btype="band")
    inst = np.diff(np.unwrap(np.angle(hilbert(filtfilt(b, a, x)))))
    inst = inst * fs / (2 * np.pi) / harmonic                 # -> fundamental Hz
    inst = np.clip(inst, f0 - 3.0, f0 + 3.0)                   # kill unwrap spikes
    inst = median_filter(inst, size=min(len(inst), int(0.5 * fs) | 1))
    e = uniform_filter1d(inst, int(smooth_s * fs))[:: int(fs / out_hz)]
    return e[1:-1] if len(e) > 4 else e                       # trim filter edges


def _read_wav(path):
    """Read a mono waveform from a .wav, or fall back to decoding the audio track
    of a video container (mp4/mov/...) when the file is not a RIFF wav. The video
    path is needed because the authentication pathway is handed the clip itself,
    not a pre-extracted wav."""
    from scipy.io import wavfile
    try:
        fs, x = wavfile.read(str(path))
    except ValueError:
        # not a wav: pull the audio stream out of the video via the same decoder
        # the trained AudioENF detector uses.
        from src.enf_survey import audio_segment
        sig, sr = audio_segment(str(path), dur=600, start=0, target_sr=2000)
        if sig is None:
            raise
        x, fs = sig.astype(float), sr
    else:
        x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(1)
    return fs, x - x.mean()


def extract_audio_enf(path, target: int = 1000, **kw):
    """Recording -> (ENF trace, meta{harmonic, prominence, fs}). Picks the
    dominant harmonic automatically, then Hilbert-tracks it."""
    fs, x = _read_wav(path)
    if fs != target:
        x = resample_poly(x, target, fs); fs = target
    k, prom = dominant_harmonic(x, fs)
    return hilbert_enf(x, fs, k, **kw), {"harmonic": k, "prominence": prom, "fs": fs}


def extract_ref_enf(path, harmonic: int = 1, **kw):
    """Clean grid-reference carrier (e.g. WHU 400 Hz) -> ENF trace (fundamental)."""
    fs, x = _read_wav(path)
    return hilbert_enf(x, fs, harmonic, **kw)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def _z(a):
    a = np.asarray(a, float); s = a.std()
    return (a - a.mean()) / s if s > 1e-9 else np.zeros_like(a)


def verify(rec_enf, ref_enf, lag: int = 15) -> float:
    """Match score at a claimed time: max Pearson over a small +/- lag search
    (absorbs clock error). Genuine ~0.9; false timestamp / no-ENF ~0."""
    a, b = _z(rec_enf), _z(ref_enf)
    n = min(len(a), len(b))
    if n < 10:
        return 0.0
    return float(max(np.corrcoef(a[max(0, l):n + min(0, l)], b[max(0, -l):n + min(0, -l)])[0, 1]
                     for l in range(-lag, lag + 1)))


def ncc(query, ref) -> np.ndarray:
    """Per-offset normalised cross-correlation of a short query across a long ref."""
    q = _z(query); q = q / (np.linalg.norm(q) + 1e-12); nq = len(q)
    cross = fftconvolve(ref, q[::-1], mode="valid")
    c1 = np.cumsum(np.insert(ref, 0, 0)); c2 = np.cumsum(np.insert(ref ** 2, 0, 0))
    wsum = c1[nq:] - c1[:-nq]; wsq = c2[nq:] - c2[:-nq]
    return cross / np.sqrt(np.maximum(wsq - wsum ** 2 / nq, 1e-20))


def search(rec_enf, long_ref, guard: int = 150):
    """Blind timestamp recovery. Returns (peak_corr, offset_samples,
    far_background_max) - a unique lock has peak >> background."""
    c = ncc(_z(rec_enf), _z(long_ref))
    j = int(np.argmax(c))
    m = np.abs(np.arange(len(c)) - j) > guard
    return float(c[j]), j, (float(c[m].max()) if m.any() else float("nan"))


# ---------------------------------------------------------------------------
# Orchestrator channel
# ---------------------------------------------------------------------------
class GridMatchDetector:
    """Authentication channel: extract a clip's ENF and match it to a grid
    reference. Emits a ``DetectorResult(modality='gridmatch')`` so the two-axis
    orchestrator consumes it with zero change.

    Parameters
    ----------
    ref_enf : the grid-reference ENF trace (1 Hz), e.g. from ``extract_ref_enf``
        or NESO/power-grid-frequency data.
    claimed_offset : index into ``ref_enf`` of the clip's claimed start time. If
        given, verify() there; else blind search() the whole reference.
    min_prominence : below this the clip has no usable ENF -> abstain ('absent').
    match_thr, scale : map the match correlation to p_genuine via a logistic.
    """
    modality = "gridmatch"

    def __init__(self, ref_enf, claimed_offset=None, min_prominence: float = 8.0,
                 match_thr: float = 0.6, scale: float = 0.12):
        self.ref_enf = np.asarray(ref_enf, float)
        self.claimed_offset = claimed_offset
        self.min_prominence = min_prominence
        self.match_thr = match_thr
        self.scale = scale

    def __call__(self, path) -> DetectorResult:
        try:
            enf, meta = extract_audio_enf(path)
        except Exception:
            return DetectorResult(self.modality, 0.5, 0.0, 0.0, "absent", ok=False)
        if meta["prominence"] < self.min_prominence or len(enf) < 10:
            # no coherent ENF to match -> abstain (weak evidence, not a match failure)
            return DetectorResult(self.modality, 0.5, 0.0, 0.0, "absent", ok=True)
        if self.claimed_offset is not None:
            seg = self.ref_enf[self.claimed_offset: self.claimed_offset + len(enf)]
            m = verify(enf, seg)
        else:
            m, _, bg = search(enf, self.ref_enf)
            m = m - max(bg, 0.0)                       # unique-lock margin for a blind search
        p_gen = 1.0 / (1.0 + np.exp(-(m - self.match_thr) / self.scale))
        label = "authenticated" if m >= self.match_thr else "unmatched"
        return DetectorResult(self.modality, float(p_gen), float(abs(m)), 1.0, label, ok=True,
                              probs={"match": float(m), "harmonic": meta["harmonic"],
                                     "prominence": meta["prominence"]})
