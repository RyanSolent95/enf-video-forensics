"""On-the-fly dataset generation for the audio ENF detector.

The training stream is synthesised on the fly rather than stored: every example
is freshly generated with a new carrier, grid, SNR and seed, so the model never
sees the same example twice. That non-repetition is the strongest regularisation
against overfitting to the injection process itself.

Diversity, not raw count, is the lever that matters. Two mechanisms widen it:

* **Continuous grid sampling** - instead of the nine discrete fitted grids, OU
  parameters are jittered around them, so the model sees a continuum of grid
  behaviours and generalises to grids it never trained on.
* **Randomised carriers, SNR and class** every call.

A carrier cache (decoded audio kept in memory) keeps generation fast so it does
not starve the GPU. A frozen, seeded evaluation set is built separately so that
results stay comparable across training runs.
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.io import wavfile

import config
from src.enf_audio import make_example, load_audio, downsample_for_enf, ALL_CLASSES
from src.enf_extraction import extract_enf

# Grids used for sampling each standard. The stable grids represent typical
# genuine behaviour; B and H (high-variance / offset) are left out by default
# but can be added to widen the realistic tail.
GRIDS_50 = ('D', 'E', 'F', 'G')
GRIDS_60 = ('A', 'C', 'I')


# ---------------------------------------------------------------------------
# Real-data anchor: genuine examples from real MAST audio recordings
# ---------------------------------------------------------------------------
def mast_audio_windows(seg_s: float = 60.0, held_in_frac: float = 0.6,
                       enf_fs: int = 1000, seed: int = 0):
    """Real genuine examples: MAST audio recordings cut into fixed windows.

    These carry real (not injected) ENF and are the realism anchor for the
    genuine class. The split is by *recording* (not window) so held-in and
    held-out never share a source. Returns (held_in, held_out) lists of 1 kHz
    signals.
    """
    files = sorted(glob.glob(str(config.MAST_ROOT / 'Training_dataset_*' / 'Grid_*' /
                                 'Audio_recordings' / '*.wav')))
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    n_in = int(len(files) * held_in_frac)
    splits = {'held_in': files[:n_in], 'held_out': files[n_in:]}
    out = {'held_in': [], 'held_out': []}
    for split, flist in splits.items():
        for f in flist:
            fs, x = wavfile.read(f)
            x = x.astype(np.float64)
            if x.ndim > 1:
                x = x.mean(axis=1)
            sig, sfs = downsample_for_enf(x, fs, enf_fs)
            seg = int(seg_s * sfs)
            for s in range(0, len(sig) - seg + 1, seg):
                out[split].append(sig[s:s + seg].astype(np.float64))
    return out['held_in'], out['held_out']


# ---------------------------------------------------------------------------
# Carrier cache
# ---------------------------------------------------------------------------
def cache_clips(clip_paths, target_sr: int | None = None) -> dict:
    """Decode a list of clips once and keep them in memory as a {path: (audio, sr)} dict."""
    cache = {}
    for p in clip_paths:
        cache[p] = load_audio(p, target_sr)
    return cache


def _get_audio(path, cache):
    if cache is not None and path in cache:
        return cache[path]
    return load_audio(path)


def build_carrier(rng, clip_paths, target_s: float, cache=None, max_clips: int = 40):
    """Concatenate random clips into a carrier of exactly ``target_s`` seconds."""
    segs, total, sr = [], 0.0, None
    while total < target_s and len(segs) < max_clips:
        p = clip_paths[int(rng.integers(len(clip_paths)))]
        a, sr = _get_audio(p, cache)
        segs.append(a)
        total += len(a) / sr
    audio = np.concatenate(segs)[: int(target_s * sr)]
    return audio, sr


# ---------------------------------------------------------------------------
# Continuous grid-parameter sampling
# ---------------------------------------------------------------------------
def sample_grid_params(rng, params_df, nominal: int, jitter: float = 0.3) -> pd.Series:
    """Sample OU parameters by jittering around a randomly chosen fitted grid.

    theta and sigma get multiplicative log-normal jitter (always positive); mu
    gets a small additive jitter. The result is a continuum of grid behaviours.
    """
    grids = GRIDS_50 if nominal == 50 else GRIDS_60
    base = params_df.loc[grids[int(rng.integers(len(grids)))]]
    theta = float(base['theta']) * np.exp(rng.normal(0, jitter))
    sigma = float(base['sigma']) * np.exp(rng.normal(0, jitter))
    mu = float(base['mu_Hz']) + rng.normal(0, 0.01)
    return pd.Series({'theta': theta, 'mu_Hz': mu, 'sigma': sigma},
                     name=f"{base.name}~")


# ---------------------------------------------------------------------------
# Example generation
# ---------------------------------------------------------------------------
def generate_example(rng, clip_paths, params_df, kind: str | None = None,
                     target_s: float = 60.0, snr_range=(-35.0, -15.0),
                     enf_fs: int = 1000, cache=None, real_genuine=None, p_real: float = 0.0):
    """Generate one on-the-fly example. Returns (signal, fs, label).

    If ``real_genuine`` (a list of real MAST windows) is given, a genuine example
    is drawn from it with probability ``p_real`` instead of being synthesised -
    the realism anchor that teaches the model real ENF texture.
    """
    if kind is None:
        kind = ALL_CLASSES[int(rng.integers(len(ALL_CLASSES)))]
    if kind == 'genuine' and real_genuine is not None and len(real_genuine) and rng.random() < p_real:
        return real_genuine[int(rng.integers(len(real_genuine)))], enf_fs, 'genuine'
    audio, sr = build_carrier(rng, clip_paths, target_s, cache)
    grow = sample_grid_params(rng, params_df, 50)
    crow = sample_grid_params(rng, params_df, 60)
    snr = float(rng.uniform(*snr_range))
    ex = make_example(kind, None, grow, snr_db=snr, seed=int(rng.integers(1_000_000_000)),
                      enf_fs=enf_fs, cross_grid_row=crow, audio_sr=(audio, sr))
    return ex['signal'], ex['fs'], kind


# ---------------------------------------------------------------------------
# Feature representations (the detector inputs)
# ---------------------------------------------------------------------------
def spectrogram_features(sig: np.ndarray, fs: int, fmin: float = 40, fmax: float = 130,
                         nperseg: int = 2048, noverlap: int = 1536) -> np.ndarray:
    """Band-limited, per-example normalised log-power spectrogram (2-D, float32).

    Captures the gross structure: presence/absence, nominal, discontinuities. The
    band spans 40-130 Hz so it includes both the fundamental (50/60 Hz) and the
    2nd harmonic (100/120 Hz), where real-audio mains hum is strongest.
    """
    f, _, Sxx = sp_signal.spectrogram(sig, fs, nperseg=nperseg, noverlap=noverlap)
    band = (f >= fmin) & (f <= fmax)
    S = 10.0 * np.log10(Sxx[band] + 1e-12)
    # Per-frequency baseline removal: subtract each bin's temporal median so the
    # carrier's static spectral shape is removed and the (carrier-invariant) ENF
    # structure stands out. Then a global normalise. This makes the spectrogram
    # branch depend on the ENF rather than the recording's spectral signature.
    S = S - np.median(S, axis=1, keepdims=True)
    S = (S - S.mean()) / (S.std() + 1e-8)
    return S.astype(np.float32)


def trace_features(sig: np.ndarray, fs: int) -> np.ndarray:
    """Summary statistics of the extracted ENF: [fundamental_Hz, drift_Hz, std_Hz].

    Tracks the ENF at its strongest harmonic. Mains hum in real audio is dominant
    at the 2nd harmonic (100/120 Hz), locate the peak in the 90-130 Hz band
    and extract there, mapping back to the fundamental. This gives the detector
    the fine drift information a coarse spectrogram cannot resolve - the key to
    the hard genuine-vs-flat distinction - and it works on real audio, not only
    on the clean synthetic injection.
    """
    f, P = sp_signal.welch(sig, fs, nperseg=8192)
    band2 = (f >= 90) & (f <= 130)
    peak2 = float(f[band2][np.argmax(P[band2])])
    f0 = peak2 / 2.0
    _, enf = extract_enf(sig, fs, f0=round(f0), frame_sec=8, hop_sec=2, harmonic=2)
    return np.array([f0, float(enf.max() - enf.min()), float(enf.std())],
                    dtype=np.float32)


# ---------------------------------------------------------------------------
# Frozen evaluation set
# ---------------------------------------------------------------------------
def build_eval_set(clip_paths, params_df, n_per_class: int, seed: int = 12345,
                   target_s: float = 60.0, cache=None):
    """Build a fixed, seeded, balanced evaluation set of spectrogram + trace features.

    Returns (specs, traces, labels) as arrays; labels are class-name strings.
    """
    rng = np.random.default_rng(seed)
    specs, traces, labels = [], [], []
    for kind in ALL_CLASSES:
        for _ in range(n_per_class):
            sig, fs, _ = generate_example(rng, clip_paths, params_df, kind=kind,
                                          target_s=target_s, cache=cache)
            specs.append(spectrogram_features(sig, fs))
            traces.append(trace_features(sig, fs))
            labels.append(kind)
    return np.stack(specs), np.stack(traces), np.array(labels)
