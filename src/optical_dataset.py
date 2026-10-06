"""On-the-fly dataset generation for the optical ENF detector.

The direct mirror of ``dataset.py`` (audio), reusing the same philosophy and -
crucially - the same feature extractors (``spectrogram_features``,
``trace_features``) and continuous grid sampling, since an optical example is a
1 kHz ENF-carrier signal in exactly the same format as an audio one. Both
channels therefore feed one shared ``ENFDetector``.

The two channels map onto their data sources symmetrically:

* **RAVDESS = the injection carrier** (the VoxCeleb2 analogue). Its real flicker
  is suppressed and a controlled ENF is injected. Decoding video is the
  bottleneck, so per-clip row matrices are cached to the local drive.
* **Choi videos = the real-ENF anchor** (the MAST analogue). They are long, carry
  real validated flicker, and split cleanly into fixed windows - unlike RAVDESS's
  ~4 s clips, which are too short to window and would fabricate splice drift if
  concatenated. The 16 fps Choi videos (the aliasing regime, notebook 08) are
  excluded from the anchor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

import config
from src.optical import decode_row_matrix, build_carrier, to_1k
from src.optical_inject import make_optical_example, ALL_CLASSES
# Reuse the audio channel's feature extractors and grid sampling unchanged.
from src.dataset import spectrogram_features, trace_features, sample_grid_params  # noqa: F401

RAVDESS_FPS = 30000.0 / 1001.0          # 29.97003 Hz, constant across RAVDESS
DEFAULT_TRO = 0.0197                     # chosen rolling-shutter readout time for synthesis
RAVDESS_CACHE = Path(r"C:\Dissertation_Datasets\cache\ravdess_rowmats")
CHOI_CACHE = Path(r"C:\Dissertation_Datasets\cache\optical_rowmats")
CHOI_MATS = config.ROLLING_SHUTTER_ROOT / "mats"
CHOI_IDS = (0, 1, 3, 5, 6, 8, 10, 11, 12, 14, 15)


# ---------------------------------------------------------------------------
# Real-data anchor: genuine examples from the real Choi rolling-shutter videos
# ---------------------------------------------------------------------------
def choi_optical_windows(seg_s: float = 60.0, held_in_frac: float = 0.6,
                         enf_fs: int = 1000, seed: int = 0, min_fps: float = 20.0):
    """Real genuine examples: Choi videos' flicker cut into fixed windows.

    These carry real (not injected) ENF - the realism anchor for the genuine
    class. The split is by *video* (not window) so held-in and held-out never
    share a source. Videos below ``min_fps`` (the 16 fps aliasing regime) are
    excluded. Returns (held_in, held_out) lists of 1 kHz signals.
    """
    vids = []
    for i in CHOI_IDS:
        vid = f"iPhoneVideo{i}"
        p = loadmat(CHOI_MATS / f"rowSig_{vid}.mat")["paras"][0, 0]
        fps = float(np.asarray(p["frameRate"]).squeeze())
        if fps < min_fps:
            continue
        vids.append((vid, fps, float(np.asarray(p["Tro"]).squeeze())))
    rng = np.random.default_rng(seed)
    rng.shuffle(vids)
    n_in = int(len(vids) * held_in_frac)
    splits = {"held_in": vids[:n_in], "held_out": vids[n_in:]}
    out = {"held_in": [], "held_out": []}
    for split, vlist in splits.items():
        for vid, fps, tro in vlist:
            M = np.load(CHOI_CACHE / f"{vid}.npy")
            sig, _ = to_1k(*build_carrier(M, fps, tro=tro), enf_fs)
            seg = int(seg_s * enf_fs)
            for s in range(0, len(sig) - seg + 1, seg):
                out[split].append(sig[s:s + seg].astype(np.float64))
    return out["held_in"], out["held_out"]


# ---------------------------------------------------------------------------
# Carrier cache (RAVDESS row matrices on the local drive)
# ---------------------------------------------------------------------------
def cache_ravdess(clip_paths, cache_dir: Path = RAVDESS_CACHE) -> int:
    """Decode each RAVDESS clip's row matrix once and store it as ``<stem>.npy``.

    Returns the number of clips newly decoded (already-cached clips are skipped).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for p in clip_paths:
        fp = cache_dir / (Path(p).stem + ".npy")
        if not fp.exists():
            M, _ = decode_row_matrix(p)
            np.save(fp, M)
            n_new += 1
    return n_new


def _get_matrix(path, cache_dir: Path):
    fp = cache_dir / (Path(path).stem + ".npy")
    if fp.exists():
        return np.load(fp)
    M, _ = decode_row_matrix(path)
    return M


def build_optical_carrier(rng, clip_paths, target_s: float = 60.0,
                          cache_dir: Path = RAVDESS_CACHE, max_clips: int = 40):
    """Concatenate random RAVDESS clips into a carrier of at least ``target_s``
    seconds, each with its own scene removed (per-clip background). Adding clips
    until the duration is reached (rather than a fixed count) guarantees the
    carrier is long enough to truncate to exactly ``target_s``. Returns ``(M, fps)``."""
    need = target_s * RAVDESS_FPS
    mats, total = [], 0
    while total < need and len(mats) < max_clips:
        M = _get_matrix(clip_paths[int(rng.integers(len(clip_paths)))], cache_dir)
        mats.append(M - M.mean(axis=0, keepdims=True))
        total += M.shape[0]
    return np.concatenate(mats, axis=0), RAVDESS_FPS


# ---------------------------------------------------------------------------
# Example generation
# ---------------------------------------------------------------------------
def generate_optical_example(rng, clip_paths, params_df, kind: str | None = None,
                             tro: float = DEFAULT_TRO, target_s: float = 60.0,
                             depth_range=(1.5, 4.0), jitter: float = 1.4,
                             enf_fs: int = 1000, cache_dir: Path = RAVDESS_CACHE,
                             real_genuine=None, p_real: float = 0.0,
                             genuine_grids=(60,), low_drift_p: float = 0.0,
                             add_comb_p: float = 0.0, carrier_hz: float | None = None):
    """Generate one on-the-fly optical example. Returns (signal, fs, label).

    The signal is truncated to exactly ``target_s`` seconds so its feature maps
    match the real Choi windows and the shared detector's fixed input.

    ``jitter`` is the OU-parameter spread for the claimed (genuine) grid. A wider
    jitter widens the *timescale* (theta) and so the drift distribution, growing
    the high-drift tail that real ENF has - the lever that separates genuine from
    the flat class (validated free-check; ~1.0-1.5 reproduces real Choi's tail).

    With probability ``p_real`` a genuine example is drawn from ``real_genuine``
    (real Choi windows) instead of being synthesised - the realism anchor.
    """
    if kind is None:
        kind = ALL_CLASSES[int(rng.integers(len(ALL_CLASSES)))]
    if kind == "genuine" and real_genuine is not None and len(real_genuine) and rng.random() < p_real:
        return real_genuine[int(rng.integers(len(real_genuine)))], enf_fs, "genuine"
    M, fps = build_optical_carrier(rng, clip_paths, target_s, cache_dir)
    g_nom = int(rng.choice(genuine_grids)); c_nom = 50 if g_nom == 60 else 60
    grow = sample_grid_params(rng, params_df, g_nom, jitter=jitter); grow["nominal_Hz"] = float(g_nom)  # claimed
    crow = sample_grid_params(rng, params_df, c_nom, jitter=jitter); crow["nominal_Hz"] = float(c_nom)  # cross-regional
    low_drift = rng.random() < low_drift_p               # a very stable grid (low drift) is still genuine
    if low_drift:
        grow["sigma"] = grow["sigma"] * rng.uniform(0.1, 0.4)
        grow["theta"] = grow["theta"] * rng.uniform(1.5, 4.0)
    depth = float(rng.uniform(*depth_range))
    # A realistic frame comb alongside an OFF-comb 50 Hz line (60 Hz at ~30 fps is
    # near-degenerate, so restrict to the 50 Hz case where the line is separable).
    # ONLY the genuine class - putting combs into flat/cross/splice too blurs the
    # comb boundary and kills comb detection (learned the hard way, 2026-07-28).
    add_comb = (rng.random() < add_comb_p) and (g_nom == 50) and (kind == "genuine")
    # A low-drift genuine line with NO comb is indistinguishable from the flat
    # class; guarantee it a comb so the discriminator is "line+comb=genuine", not
    # "flat=>comb" - which was mislabelling stable real 50 Hz lines as comb.
    if low_drift and g_nom == 50 and kind == "genuine":
        add_comb = True
    ex = make_optical_example(kind, None, grow, tro, depth=depth,
                              seed=int(rng.integers(1_000_000_000)), enf_fs=enf_fs,
                              cross_grid_row=crow, carrier=(M, fps),
                              carrier_hz=carrier_hz, add_comb=add_comb)
    return ex["signal"][:int(target_s * enf_fs)], ex["fs"], kind


# ---------------------------------------------------------------------------
# Frozen evaluation set
# ---------------------------------------------------------------------------
def build_optical_eval_set(clip_paths, params_df, n_per_class: int, seed: int = 12345,
                           tro: float = DEFAULT_TRO, target_s: float = 60.0,
                           jitter: float = 1.4, cache_dir: Path = RAVDESS_CACHE):
    """Fixed, seeded, balanced eval set of spectrogram + trace features.

    Returns (specs, traces, labels); labels are class-name strings.
    """
    rng = np.random.default_rng(seed)
    specs, traces, labels = [], [], []
    for kind in ALL_CLASSES:
        for _ in range(n_per_class):
            sig, fs, _ = generate_optical_example(rng, clip_paths, params_df, kind=kind, tro=tro,
                                                  target_s=target_s, jitter=jitter, cache_dir=cache_dir)
            specs.append(spectrogram_features(sig, fs))
            traces.append(trace_features(sig, fs))
            labels.append(kind)
    return np.stack(specs), np.stack(traces), np.array(labels)
