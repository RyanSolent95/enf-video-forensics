"""Audio loading and synthetic ENF injection for the audio channel.

VoxCeleb2 clips are AAC (.m4a). They are decoded with PyAV (which bundles its
own ffmpeg, sidestepping the conda ffmpeg DLL issues on Windows). The decoded
speech is then used as a *carrier* into which a synthetic ENF hum is injected.

Since the ENF is generated how it is needed, it is controlled completely: its grid
statistics (via the fitted Ornstein-Uhlenbeck parameters), its strength (via a
signal-to-noise ratio), and its continuity. Continuity is what lets it build
long training segments by concatenating several short clips and injecting one
*continuous* ENF trace across the whole thing - the speech has joins but the
injected ENF does not, so the natural drift remains resolvable.

ENF extraction reuses ``enf_extraction.extract_enf``: the injected audio is
first downsampled to 1 kHz (the ENF lives at 50/60 Hz, far below that Nyquist),
which both matches the MAST extraction pipeline and keeps the narrow band-pass
numerically stable.
"""

from __future__ import annotations

import numpy as np
import av
from scipy.signal import resample_poly
from math import gcd

from src.ou_model import simulate_ou


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_audio(path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode an audio file (e.g. VoxCeleb2 .m4a) to a mono float64 array.

    Returns (audio, sample_rate). If ``target_sr`` is given and differs from the
    file's rate, the audio is anti-alias resampled to it.
    """
    container = av.open(str(path))
    stream = container.streams.audio[0]
    sr = stream.codec_context.sample_rate

    chunks = []
    for frame in container.decode(audio=0):
        arr = frame.to_ndarray()
        if arr.ndim == 2:          # (channels, samples) -> downmix to mono
            arr = arr.mean(axis=0)
        chunks.append(arr.reshape(-1))
    container.close()

    audio = np.concatenate(chunks).astype(np.float64) if chunks else np.zeros(0)

    if target_sr and target_sr != sr:
        audio = _resample(audio, sr, target_sr)
        sr = target_sr
    return audio, sr


def load_and_concat(paths, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load several clips and concatenate into one longer carrier segment."""
    segments, sr = [], None
    for p in paths:
        a, sr = load_audio(p, target_sr)
        segments.append(a)
    return np.concatenate(segments), sr


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g)


# ---------------------------------------------------------------------------
# Synthetic ENF generation and injection
# ---------------------------------------------------------------------------
def make_enf_frequency(duration_s: float, sr_enf: int,
                       theta: float, mu: float, sigma: float,
                       seed: int | None = None) -> tuple[np.ndarray, int]:
    """Generate a continuous ENF instantaneous-frequency trace via the OU model.

    Returns (frequency_hz, sr_enf). ``mu`` is the grid's nominal (50 or 60 Hz);
    theta and sigma are the fitted OU parameters for that grid.
    """
    n = int(round(duration_s * sr_enf))
    dt = 1.0 / sr_enf
    freq = simulate_ou(theta, mu, sigma, n, dt, seed=seed)
    return freq, sr_enf


def inject_enf(audio: np.ndarray, sr: int,
               enf_freq: np.ndarray, sr_enf: int,
               snr_db: float = -25.0,
               harmonics=(0.35, 1.0, 0.2, 0.35),
               phase_jump_at: float | None = None,
               phase_jump_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Inject a drifting ENF hum into ``audio`` at a controlled SNR.

    Parameters
    ----------
    audio    : carrier signal (mono)
    sr       : audio sample rate
    enf_freq : instantaneous ENF frequency trace (Hz), from ``make_enf_frequency``
    sr_enf   : sample rate of ``enf_freq``
    snr_db   : hum power relative to carrier power, in dB (negative = hum quieter)
    harmonics: relative amplitudes of the fundamental and successive harmonics
    phase_jump_at  : optional position (fraction 0-1) at which to insert a phase
                     discontinuity, used to synthesise the phase-discontinuity fake
    phase_jump_rad : size of that phase jump, in radians

    Returns (audio_with_enf, ground_truth_freq) where the ground-truth frequency
    is the instantaneous ENF interpolated to the audio sample rate - the target
    for the round-trip extraction check.
    """
    n = len(audio)
    t_audio = np.arange(n) / sr
    t_enf = np.arange(len(enf_freq)) / sr_enf

    # Instantaneous fundamental frequency at every audio sample.
    f_inst = np.interp(t_audio, t_enf, enf_freq)

    # Phase is the running integral of instantaneous frequency.
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr

    # Optional sharp phase discontinuity (a splice/edit signature).
    if phase_jump_at is not None:
        j = int(phase_jump_at * n)
        phase[j:] += phase_jump_rad

    hum = np.zeros(n)
    for k, amp in enumerate(harmonics, start=1):
        hum += amp * np.sin(k * phase)

    # Scale the hum to the requested SNR relative to the carrier.
    p_audio = np.mean(audio ** 2) + 1e-12
    p_hum = np.mean(hum ** 2) + 1e-12
    target_p_hum = p_audio / (10.0 ** (snr_db / 10.0))
    hum *= np.sqrt(target_p_hum / p_hum)

    return audio + hum, f_inst


def downsample_for_enf(audio: np.ndarray, sr: int, enf_fs: int = 1000) -> tuple[np.ndarray, int]:
    """Anti-alias downsample audio to ``enf_fs`` for stable ENF extraction.

    The ENF (50/60 Hz) sits well below the new Nyquist, so it is preserved while
    the narrow band-pass in ``extract_enf`` becomes numerically well-conditioned.
    """
    if sr == enf_fs:
        return audio, sr
    return _resample(audio, sr, enf_fs), enf_fs


# ---------------------------------------------------------------------------
# Labelled example generation (genuine + five fake classes)
# ---------------------------------------------------------------------------
FAKE_CLASSES = ('absent', 'flat', 'phase_discontinuity', 'cross_regional', 'splice')
ALL_CLASSES = ('genuine',) + FAKE_CLASSES


def make_example(kind: str, clip_paths, grid_row, snr_db: float = -25.0,
                 seed: int | None = None, enf_fs: int = 1000,
                 cross_grid_row=None, audio_sr=None) -> dict:
    """Build one labelled training example of the given class.

    ``kind`` is one of ``ALL_CLASSES``. ``grid_row`` is a row from the fitted OU
    parameter table for a 50 Hz grid; ``cross_grid_row`` is a 60 Hz grid's row,
    required only for the cross-regional class. All classes share the same return
    format, so they drop straight into a balanced dataset.

    ``audio_sr`` optionally supplies a pre-loaded ``(audio, sr)`` carrier (e.g.
    from a cache); when given, ``clip_paths`` is ignored and no decoding happens.
    """
    if audio_sr is None:
        audio, sr = load_and_concat(clip_paths)
    else:
        audio, sr = audio_sr
    dur = len(audio) / sr
    th, mu, sg = float(grid_row['theta']), float(grid_row['mu_Hz']), float(grid_row['sigma'])
    gt = None

    if kind == 'genuine':
        freq, se = make_enf_frequency(dur, 50, th, mu, sg, seed)
        inj, gt = inject_enf(audio, sr, freq, se, snr_db)

    elif kind == 'absent':
        # No coherent ENF injected: the carrier alone, no hum.
        inj = audio.copy()

    elif kind == 'flat':
        # A dead-constant tone at exactly the nominal - no drift (naive fake).
        n_enf = int(round(dur * 50))
        freq = np.full(n_enf, mu)
        inj, gt = inject_enf(audio, sr, freq, 50, snr_db)

    elif kind == 'phase_discontinuity':
        # Continuous ENF but with a sharp phase jump mid-segment (an edit).
        freq, se = make_enf_frequency(dur, 50, th, mu, sg, seed)
        inj, gt = inject_enf(audio, sr, freq, se, snr_db,
                             phase_jump_at=0.5, phase_jump_rad=np.pi)

    elif kind == 'cross_regional':
        # ENF from a different grid standard (60 Hz) than the claimed region.
        if cross_grid_row is None:
            raise ValueError("cross_regional requires cross_grid_row (a 60 Hz grid)")
        cth = float(cross_grid_row['theta'])
        cmu = float(cross_grid_row['mu_Hz'])
        csg = float(cross_grid_row['sigma'])
        freq, se = make_enf_frequency(dur, 60, cth, cmu, csg, seed)
        inj, gt = inject_enf(audio, sr, freq, se, snr_db)

    elif kind == 'splice':
        # Two independent ENF segments joined with a frequency step.
        seed2 = (seed + 1) if seed is not None else None
        f1, se = make_enf_frequency(dur / 2.0, 50, th, mu, sg, seed)
        f2, _ = make_enf_frequency(dur - dur / 2.0, 50, th, mu + 0.05, sg, seed2)
        freq = np.concatenate([f1, f2])
        inj, gt = inject_enf(audio, sr, freq, se, snr_db)

    else:
        raise ValueError(f"unknown kind: {kind!r}")

    sig, fs = downsample_for_enf(inj, sr, enf_fs)
    return {'signal': sig, 'fs': fs, 'gt_enf': gt, 'label': kind,
            'grid': grid_row.name, 'snr_db': snr_db}


def make_genuine_example(clip_paths, grid_row, snr_db: float = -25.0,
                         seed: int | None = None, enf_fs: int = 1000) -> dict:
    """Convenience wrapper for the genuine class (used in notebook 03)."""
    return make_example('genuine', clip_paths, grid_row, snr_db, seed, enf_fs)
