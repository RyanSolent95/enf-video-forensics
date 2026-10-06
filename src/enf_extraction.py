"""Electric Network Frequency (ENF) extraction from power recordings.

The MAST power recordings store the raw mains waveform sampled at 1 kHz.
The instantaneous frequency of that waveform IS the ENF signal: a roughly
50 Hz or 60 Hz sinusoid that drifts slowly over time as the grid balances
supply and demand.

This module turns a raw waveform into an ENF time series. That ENF series
is the quantity the Ornstein-Uhlenbeck model is later fitted to, so this is
the foundation of the whole calibration pipeline. The same extraction is
reused for validation, which is why it lives in a module rather than a
notebook.

Method: short-time Fourier transform (STFT) with quadratic (parabolic)
interpolation of the spectral peak in a narrow band around the nominal
frequency. This is the standard, stable approach in the ENF literature and
gives sub-bin frequency resolution.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.io import wavfile


def read_power_wav(path) -> tuple[int, np.ndarray]:
    """Load a MAST power WAV and return (sample_rate, demeaned float signal)."""
    fs, x = wavfile.read(str(path))
    x = x.astype(np.float64)
    if x.ndim > 1:           # collapse to mono if ever stereo
        x = x.mean(axis=1)
    x = x - x.mean()         # remove DC offset before any spectral analysis
    return fs, x


def estimate_nominal(x: np.ndarray, fs: int) -> float:
    """Return 50.0 or 60.0 Hz, whichever dominates the 45-65 Hz band.

    Lets us auto-label each grid rather than assuming a standard.
    """
    nperseg = min(len(x), fs * 8)
    f, pxx = signal.welch(x, fs, nperseg=nperseg)
    band = (f >= 45) & (f <= 65)
    peak = f[band][np.argmax(pxx[band])]
    return 50.0 if abs(peak - 50) < abs(peak - 60) else 60.0


def extract_enf(
    x: np.ndarray,
    fs: int,
    f0: float,
    band_hz: float = 1.0,
    frame_sec: float = 16.0,
    hop_sec: float = 1.0,
    harmonic: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the ENF time series from a waveform.

    Parameters
    ----------
    x : raw (demeaned) waveform
    fs : sample rate (Hz)
    f0 : nominal fundamental frequency (50.0 or 60.0)
    band_hz : half-width of the band kept for peak picking (scaled by harmonic)
    frame_sec : STFT window length in seconds (longer -> finer frequency bins)
    hop_sec : STFT hop in seconds (the ENF series sample period)
    harmonic : which harmonic to track. Mains hum in real audio is strongest at
        the 2nd harmonic (100/120 Hz), not the fundamental, so ``harmonic=2``
        tracks that band and divides the result by 2 to return the fundamental
        ENF. ``harmonic=1`` (default) tracks the fundamental, as for the clean
        MAST power recordings.

    Returns
    -------
    t : time stamps (seconds) of each ENF estimate
    enf : instantaneous fundamental-frequency estimate (Hz) at each time stamp
    """
    # Track around the chosen harmonic; the band widens with the harmonic order.
    fc = f0 * harmonic
    hbw = band_hz * harmonic

    # 1. Band-pass around the harmonic so other components do not distract the
    #    peak picker.
    nyq = fs / 2.0
    low = (fc - hbw) / nyq
    high = (fc + hbw) / nyq
    b, a = signal.butter(4, [low, high], btype="band")
    xf = signal.filtfilt(b, a, x)

    # 2. STFT.
    nperseg = int(frame_sec * fs)
    noverlap = nperseg - int(hop_sec * fs)
    f, t, Z = signal.stft(xf, fs, nperseg=nperseg, noverlap=noverlap,
                          boundary=None, padded=False)
    mag = np.abs(Z)

    # 3. Restrict to the band around the harmonic and pick the peak per frame,
    #    refining it with parabolic interpolation for sub-bin resolution.
    keep = (f >= fc - hbw) & (f <= fc + hbw)
    fb = f[keep]
    magb = mag[keep, :]
    df = fb[1] - fb[0]

    enf = np.empty(magb.shape[1])
    for i in range(magb.shape[1]):
        k = int(np.argmax(magb[:, i]))
        if 0 < k < len(fb) - 1:
            alpha, beta, gamma = magb[k - 1, i], magb[k, i], magb[k + 1, i]
            denom = (alpha - 2 * beta + gamma)
            p = 0.5 * (alpha - gamma) / denom if denom != 0 else 0.0
            enf[i] = fb[k] + p * df
        else:
            enf[i] = fb[k]
    # Map the harmonic frequency back to the fundamental.
    return t, enf / harmonic


def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalised autocorrelation of a 1-D series for lags 0..max_lag.

    The ENF drift of a real grid decays smoothly; the Ornstein-Uhlenbeck
    model has a known exponential ACF, so comparing the two is a core
    validation check later on.
    """
    s = series - series.mean()
    var = np.dot(s, s)
    acf = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        acf[lag] = np.dot(s[: len(s) - lag], s[lag:]) / var
    return acf
