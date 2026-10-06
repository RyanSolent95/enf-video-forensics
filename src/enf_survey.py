"""Cross-dataset ENF-presence survey utilities (notebook 18).

The scientific question: *where does ENF actually exist in our data, on each
pathway, and how do we tell real ENF from a coincidental tone?*

Three tests, because a scalar peak is not enough (a loud content tone can beat a
real hum):
  1. **Narrowband spectrogram** - a real ENF is a *visible drifting line* (the
     forensic test the National Grid analysts use).
  2. **Harmonic prominence** - peak vs band-noise around k*f0 (k = 2, 3 ... since
     the fundamental is often filtered/masked and the harmonic survives).
  3. **Line drift (coherence)** - real ENF = a concentrated line with small, smooth
     drift; content/AI = erratic; absence = noise floor.

MAST is the known-ENF reference. Segment decoders are used so the same code runs on
5 s web clips and 80-minute lectures.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import av
from scipy.signal import welch, resample_poly, spectrogram

import config
from src.enf_extraction import extract_enf
from src.optical import build_carrier, to_1k

DSR = config.DATA_ROOT


# ---------------------------------------------------------------------------
# Segment decoders (safe on both short clips and long recordings)
# ---------------------------------------------------------------------------
def _decode_audio(path, dur, start):
    c = av.open(str(path))
    if not c.streams.audio:
        c.close(); return None, None
    a = c.streams.audio[0]; sr = a.codec_context.sample_rate
    if start > 0:
        try: c.seek(int(start / a.time_base), stream=a)
        except Exception: pass
    ch, t0 = [], None
    for fr in c.decode(audio=0):
        t = float(fr.pts * a.time_base) if fr.pts is not None else 0
        if t0 is None: t0 = t
        if t - t0 > dur: break
        x = fr.to_ndarray(); x = x.mean(0) if x.ndim == 2 else x; ch.append(x.reshape(-1))
    c.close()
    return (np.concatenate(ch).astype(float), sr) if ch else (None, sr)


def audio_segment(path, dur=120, start=5, target_sr=2000):
    """Mono audio segment resampled to ``target_sr`` (2 kHz keeps harmonics to ~1 kHz).
    Falls back to start=0 if the seek overshoots a short clip."""
    sig, sr = _decode_audio(path, dur, start)
    if sig is None and sr is not None:
        sig, sr = _decode_audio(path, dur, 0)
    if sig is None:
        return None, None
    return (resample_poly(sig, target_sr, sr) if sr != target_sr else sig), target_sr


def _decode_rows(path, dur, start):
    c = av.open(str(path)); v = c.streams.video[0]; fps = float(v.average_rate or 30)
    if start > 0:
        try: c.seek(int(start / v.time_base), stream=v)
        except Exception: pass
    rows, t0 = [], None
    for fr in c.decode(video=0):
        t = float(fr.pts * v.time_base) if fr.pts is not None else 0
        if t0 is None: t0 = t
        if t - t0 > dur: break
        rows.append(fr.to_ndarray(format="gray").mean(axis=1))
    c.close()
    return (np.array(rows), fps) if rows else (None, fps)


def video_rowmatrix(path, dur=120, start=5):
    """Row-luminance matrix over a segment (for optical ENF). Returns (M, fps).
    Falls back to start=0 if the seek overshoots a short clip (<~1 s decoded)."""
    M, fps = _decode_rows(path, dur, start)
    if (M is None or len(M) < 30) and start > 0:
        M, fps = _decode_rows(path, dur, 0)
    return M, fps


# ---------------------------------------------------------------------------
# ENF measures
# ---------------------------------------------------------------------------
def band_prominence(sig, fs, center, bw=2.0):
    """Peak power in [center±bw] over the median power in 40-400 Hz."""
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), fs * 16))
    band = (f >= center - bw) & (f <= center + bw)
    if not band.any():
        return 0.0
    return float(p[band].max() / (np.median(p[(f >= 40) & (f <= 400)]) + 1e-20))


def line_drift(sig, fs, f0, harmonic):
    """Std (Hz) of the recovered ENF line at k*f0 - small & smooth for real ENF.
    Returns (nan, n) when the segment is too short to extract a trace."""
    secs = len(sig) / fs
    if secs < 4:                              # too short for even two windows
        return np.nan, 0
    fr = min(8.0, max(2.0, secs / 6))
    try:
        _, enf = extract_enf(sig, fs, float(f0), frame_sec=fr, hop_sec=fr / 2, harmonic=harmonic)
    except Exception:
        return np.nan, 0
    return (float(np.std(enf)), len(enf)) if len(enf) >= 2 else (np.nan, len(enf))


def audio_enf(path, dur=120):
    """Best 2nd/3rd-harmonic prominence + that line's drift, over both 50/60 Hz grids."""
    sig, fs = audio_segment(path, dur=dur)
    if sig is None or len(sig) < fs:
        return None
    best = {"prom": -1}
    for f0 in (50, 60):
        for k in (2, 3):
            pr = band_prominence(sig, fs, f0 * k)
            if pr > best["prom"]:
                dr, n = line_drift(sig, fs, f0, k)
                best = {"prom": pr, "grid": f0, "harmonic": k, "drift": dr, "n": n}
    return best


def optical_enf(path, dur=120):
    """Optical flicker prominence (2nd-harmonic band) + line drift.

    Also returns the relative prominence ratio ``R = prom100 / (prom100 + prom120)``,
    a purely measured quantity used downstream (with the frame-rate metadata) to
    tell a genuine mains line from a frame-rate comb tooth. When the assigned grid
    sits in a band the frame rate contaminates, R quantifies how completely the
    reading rests on that single band: R near 0 means the 60 Hz assignment is
    carried entirely by energy at 120 Hz with nothing at 100 Hz, the signature of
    a comb tooth rather than a mains supply. This is a measured confirmation of the
    confound that does not depend on the (sometimes unreliable) frame-rate header.
    """
    M, fps = video_rowmatrix(path, dur=dur)
    if M is None or fps < 20:
        return None
    sig, fs = to_1k(*build_carrier(M, fps, tro=None))
    p120, p100 = band_prominence(sig, fs, 120), band_prominence(sig, fs, 100)
    f0 = 60 if p120 >= p100 else 50
    dr, n = line_drift(sig, fs, f0, 2)
    return {"prom": max(p120, p100), "grid": f0, "drift": dr, "n": n,
            "R": p100 / (p100 + p120 + 1e-9)}


def narrowband_spectrogram(sig, fs, center, halfband=1.5, win_s=16, hop_s=1):
    """(f, t, S_dB) restricted to [center±halfband] - plot to *see* an ENF line."""
    f, t, S = spectrogram(sig - sig.mean(), fs, nperseg=int(win_s * fs),
                          noverlap=int((win_s - hop_s) * fs))
    m = (f >= center - halfband) & (f <= center + halfband)
    return f[m], t, 10 * np.log10(S[m] + 1e-12)


# ---------------------------------------------------------------------------
# Dataset registry (what to scan)
# ---------------------------------------------------------------------------
def _g(pat, n=8):
    return sorted(glob.glob(str(DSR / pat), recursive=True))[:n]


def registry(n=8):
    """name -> dict(paths, modality, kind). modality: 'audio'|'video'|'both'."""
    R = {
        "MAST (ref)":      dict(paths=_g("MAST/*/Grid_*/Audio_recordings/*.wav", n), modality="audio", kind="real"),
        "VoxCeleb2":       dict(paths=_g("VoxCeleb2/dev/aac/*/*/*.m4a", n), modality="audio", kind="real"),
        "RAVDESS":         dict(paths=_g("RAVDESS/**/01-*.mp4", n), modality="both", kind="real"),
        "CombinedDS-real": dict(paths=_g("CombinedDataset/Real/*.mp4", n), modality="both", kind="real"),
        "CombinedDS-fake": dict(paths=_g("CombinedDataset/Fake/*.mp4", n), modality="both", kind="faceswap"),
        "TalkVid":         dict(paths=_g("TalkVid/TalkVid-bench/*/videos/*.mp4", n), modality="video", kind="real"),
        "TalkVid-audio":   dict(paths=_g("TalkVid/TalkVid-bench/*/audios/*.m4a", n), modality="audio", kind="real"),
        "lombardgrid":     dict(paths=_g("lombardgrid/audio/*.wav", n), modality="audio", kind="real"),
        "VCD":             dict(paths=_g("VCD/mp4/*/*.mp4", n), modality="video", kind="real"),
        "SDFVD-real":      dict(paths=_g("SDFVD/videos_real/*.mp4", n), modality="video", kind="real"),
        "SDFVD-fake":      dict(paths=_g("SDFVD/videos_fake/*.mp4", n), modality="video", kind="faceswap"),
        "realai-real":     dict(paths=_g("realai-video-dataset/real/*.mp4", n), modality="both", kind="real"),
        "realai-ai":       dict(paths=_g("realai-video-dataset/ai/*.mp4", n), modality="both", kind="aigen"),
    }
    R["TubePull-ai"] = dict(paths=sorted(glob.glob(str(DSR / "*TubePull*.mp4")))[:n],
                            modality="both", kind="aigen")
    return {k: v for k, v in R.items() if v["paths"]}
