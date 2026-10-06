"""Pre-built baseline detectors behind the uniform ``DetectorResult`` interface.

These are off-the-shelf, non-ENF cues: a spatial deepfake detector (``SpatialDetector``),
a self-coded classic rPPG / biological-pulse check (``RPPGDetector``), a self-coded
audio-visual lip-sync proxy (``LipSyncDetector``), and a metadata / provenance
credibility check (``MetadataDetector``). They are deliberately decoupled: heavy
dependencies (``transformers`` for spatial, ``cv2`` for the two video cues) are
imported lazily so the ENF-only path never pays for them, and each detector just
emits a ``DetectorResult`` the orchestrator already understands. Adding or swapping
one never touches the orchestrator.
"""

from __future__ import annotations

import numpy as np
import torch
import av
from scipy.signal import butter, filtfilt, periodogram

from src.detectors import DetectorResult


def _sample_frames(path, n: int, max_decode: int = 600):
    """Return up to ``n`` evenly-spaced PIL frames from a video (PyAV)."""
    container = av.open(str(path))
    frames = []
    for f in container.decode(video=0):
        frames.append(f)
        if len(frames) >= max_decode:
            break
    container.close()
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    return [frames[i].to_image() for i in idx]


class SpatialDetector:
    """Frame-level AI-generated-image CNN (HuggingFace). Aggregates per-frame
    P(fake) over sampled frames into one per-video ``DetectorResult``.

    Default = CommunityForensics ViT-Small (MIT, trained on 2.7M images across
    4,800+ generators). ``fake_index`` is the logit index of the 'fake' class
    (LABEL_1 for this model); change it to swap to a model with the opposite
    convention. ``modality='spatial'`` feeds the orchestrator's escalation tier.
    """

    modality = "spatial"

    def __init__(self, model_id: str = "buildborderless/CommunityForensics-DeepfakeDet-ViT",
                 fake_index: int = 1, n_frames: int = 16, img_size: int = 384, device=None):
        from transformers import AutoModelForImageClassification, AutoImageProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # The upstream repo became gated after this work was done, so a plain
        # from_pretrained now returns 401. Resolution order: (1) a copy bundled
        # with this project, which keeps the artifact self-contained on a machine
        # that has never downloaded it, (2) the local HuggingFace cache, and only
        # then (3) the hub.
        from pathlib import Path
        bundled = Path(__file__).resolve().parent.parent / "models" / "spatial_communityforensics"
        source = str(bundled) if (bundled / "model.safetensors").exists() else model_id

        def _load(fn, *args, **kw):
            try:
                return fn(*args, local_files_only=True, **kw)
            except Exception:
                return fn(*args, **kw)
        self.proc = _load(AutoImageProcessor.from_pretrained,
                          source, size={"height": img_size, "width": img_size})
        self.model = _load(AutoModelForImageClassification.from_pretrained,
                           source).to(self.device).eval()
        self.fake_index = fake_index
        self.n_frames = n_frames

    @torch.no_grad()
    def __call__(self, video_path) -> DetectorResult:
        frames = _sample_frames(video_path, self.n_frames)
        if not frames:
            return DetectorResult("spatial", 0.5, 0.0, present=1.0, label="?", ok=False,
                                  probs={"note": "no frames could be decoded from this clip"})
        inp = self.proc(images=frames, return_tensors="pt").to(self.device)
        probs = self.model(**inp).logits.softmax(-1).cpu().numpy()
        p_fake = float(probs[:, self.fake_index].mean())
        p_gen = 1.0 - p_fake
        return DetectorResult("spatial", p_genuine=p_gen, confidence=abs(p_gen - 0.5) * 2,
                              present=1.0, label="real" if p_gen >= 0.5 else "fake",
                              probs={"real": round(p_gen, 4), "fake": round(p_fake, 4)})


# ---------------------------------------------------------------------------
# rPPG (biological / remote-photoplethysmography) baseline - self-coded
# ---------------------------------------------------------------------------
# A genuine recording of a live person carries a faint blood-volume pulse in the
# skin's colour over time; a synthesised or heavily-manipulated face tends not to
# reproduce a coherent one. I recover that pulse with the classic POS algorithm
# and score how clearly it stands out in the plausible heart-rate band.

_POS_PROJ = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])   # plane orthogonal to skin
_HR_LO, _HR_HI = 0.7, 4.0                                    # heart-rate band, 42-240 bpm


def _decode_frames(path, width: int = 640, max_frames: int = 1200):
    """Consecutive RGB frames (H×W×3 uint8) + fps, resized to ``width``. Unlike
    ``_sample_frames`` these keep their temporal order - the pulse lives in it."""
    import cv2
    container = av.open(str(path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate or stream.base_rate or 30)   # falls back if the rate is missing
    frames = []
    for f in container.decode(video=0):
        img = f.to_ndarray(format="rgb24")
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, int(h * width / w)))
        frames.append(img)
        if len(frames) >= max_frames:
            break
    container.close()
    return np.asarray(frames), fps


def _fill_gaps(rgb: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames where no face was found (NaN rows)."""
    rgb = rgb.astype(float).copy()
    for k in range(rgb.shape[1]):
        col = rgb[:, k]
        miss = np.isnan(col)
        if miss.any() and (~miss).any():
            col[miss] = np.interp(np.flatnonzero(miss), np.flatnonzero(~miss), col[~miss])
        elif miss.any():
            col[:] = 0.0
    return rgb


def _pos_pulse(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Plane-Orthogonal-to-Skin pulse (Wang et al., 2017) by sliding overlap-add.
    ``rgb`` is an (N, 3) mean-skin-colour series; returns the (N,) pulse waveform."""
    n = len(rgb)
    win = max(int(1.6 * fps), 8)
    pulse = np.zeros(n)
    C = rgb.T                                        # (3, N)
    for end in range(win - 1, n):
        s = end - win + 1
        block = C[:, s:end + 1]
        block = block / (block.mean(axis=1, keepdims=True) + 1e-9)   # temporal normalise
        proj = _POS_PROJ @ block                     # (2, win)
        h = proj[0] + (proj[0].std() / (proj[1].std() + 1e-9)) * proj[1]
        pulse[s:end + 1] += h - h.mean()             # overlap-add
    return pulse


def _bandpass(x: np.ndarray, fps: float, lo: float = _HR_LO, hi: float = _HR_HI) -> np.ndarray:
    ny = fps / 2.0
    b, a = butter(4, [lo / ny, min(hi, ny * 0.95) / ny], btype="band")
    return filtfilt(b, a, x)


def _pulse_snr(pulse: np.ndarray, fps: float, lo: float = _HR_LO, hi: float = _HR_HI):
    """de Haan-style harmonic SNR (dB) and the peak heart rate (bpm): in-band
    energy at the dominant frequency + its first harmonic, over the rest of the band."""
    f, pxx = periodogram(pulse, fs=fps, window="hann")
    band = (f >= lo) & (f <= hi)
    fb, pb = f[band], pxx[band]
    f_peak = fb[pb.argmax()]
    sig = (np.abs(fb - f_peak) <= 0.1) | (np.abs(fb - 2 * f_peak) <= 0.1)
    snr = 10 * np.log10(pb[sig].sum() / (pb[~sig].sum() + 1e-12))
    return float(snr), float(f_peak * 60.0)


class RPPGDetector:
    """Classic remote-photoplethysmography (biological) baseline, self-coded.

    Pipeline: per frame detect a face (Haar cascade) → mean skin colour of the
    forehead/upper-cheek ROI → POS pulse → band-pass to the heart-rate band →
    harmonic SNR. I then score the pulse *relative to the same clip's own
    frame-shuffled no-pulse null*:

        p_genuine = sigmoid((SNR - SNR_null) / snr_scale)

    so a coherent pulse sits above its null (genuine-leaning) while content with no
    real pulse lands near 0.5 (uninformative). That self-reference avoids hard-coding
    an absolute SNR threshold, and mirrors the project thesis - biological-pulse
    *presence* is strong authenticity evidence, *absence* is weak.

    Decoupled like ``SpatialDetector``: ``cv2`` is imported lazily, and it emits a
    ``DetectorResult(modality='rppg')`` consumed in the orchestrator's escalation
    tier with zero orchestrator change. ``snr_scale`` (and the null count) are the
    calibration knobs for nb 16's validation-split recalibration.

    Caveat: rPPG is sensitive to motion and compression, so on talking/singing
    out-of-distribution video (e.g. RAVDESS) the pulse is weak; its real
    fake-discrimination is measured on FakeAVCeleb (nb 17). On real faces it should
    still recover a plausible pulse and lean genuine - the sanity check here.
    """

    modality = "rppg"

    def __init__(self, n_null: int = 8, snr_scale: float = 2.0, width: int = 640,
                 max_frames: int = 1200, min_face_rate: float = 0.3, seed: int = 0):
        import cv2
        self._cv2 = cv2
        self._face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.n_null = n_null
        self.snr_scale = snr_scale
        self.width = width
        self.max_frames = max_frames
        self.min_face_rate = min_face_rate
        self.seed = seed

    def _skin_rgb_series(self, frames):
        """Per-frame mean skin RGB of the largest face's forehead/upper-cheek ROI;
        also returns the fraction of frames in which a face was found."""
        cv2 = self._cv2
        rgb, det, last = [], 0, None
        for img in frames:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            faces = self._face.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces):
                last = max(faces, key=lambda b: b[2] * b[3])      # largest face
                det += 1
            if last is None:                                      # no face yet
                rgb.append([np.nan, np.nan, np.nan]); continue
            x, y, w, h = last
            x0, x1 = int(x + 0.20 * w), int(x + 0.80 * w)         # forehead + upper cheeks,
            y0, y1 = int(y + 0.15 * h), int(y + 0.55 * h)         # above the mouth (less motion)
            roi = img[max(y0, 0):y1, max(x0, 0):x1]
            if roi.size == 0:
                rgb.append([np.nan, np.nan, np.nan]); continue
            ycc = cv2.cvtColor(roi, cv2.COLOR_RGB2YCrCb)
            Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
            mask = (Y > 80) & (Cr > 133) & (Cr < 173) & (Cb > 77) & (Cb < 127)   # skin
            if mask.sum() < 50:
                mask = np.ones(Y.shape, bool)                     # fallback: whole ROI
            rgb.append(roi[mask].mean(axis=0))
        return np.asarray(rgb, float), det / max(len(frames), 1)

    def _snr(self, rgb, fps):
        return _pulse_snr(_bandpass(_pos_pulse(rgb, fps), fps), fps)

    def __call__(self, video_path) -> DetectorResult:
        frames, fps = _decode_frames(video_path, self.width, self.max_frames)
        if len(frames) < int(2 * fps):                            # need a couple of seconds
            return DetectorResult("rppg", 0.5, 0.0, present=0.0, label="?", ok=False,
                                  probs={"note": "clip too short for a pulse estimate (needs about two seconds)"})
        rgb, face_rate = self._skin_rgb_series(frames)
        if face_rate < self.min_face_rate:                        # no reliable face -> can't run
            return DetectorResult("rppg", 0.5, 0.0, present=face_rate, label="?", ok=False,
                                  probs={"note": f"no face found in enough frames ({face_rate:.0%} of frames, needs {self.min_face_rate:.0%}); a pulse can only be read from visible skin"})
        rgb = _fill_gaps(rgb)
        snr, hr = self._snr(rgb, fps)
        # no-pulse null: shuffle frame order (destroys the pulse, keeps colour stats)
        rng = np.random.default_rng(self.seed)
        null = float(np.mean([self._snr(rgb[rng.permutation(len(rgb))], fps)[0]
                              for _ in range(self.n_null)]))
        excess = snr - null
        p_gen = float(1.0 / (1.0 + np.exp(-excess / self.snr_scale)))
        return DetectorResult(
            "rppg", p_genuine=p_gen, confidence=abs(p_gen - 0.5) * 2,
            present=float(face_rate), label="real" if p_gen >= 0.5 else "fake",
            probs={"real": round(p_gen, 4), "fake": round(1 - p_gen, 4),
                   "hr_bpm": round(hr, 1), "snr_db": round(snr, 2),
                   "snr_excess_db": round(excess, 2)})


# ---------------------------------------------------------------------------
# Lip-sync (audio-visual correspondence) baseline - self-coded
# ---------------------------------------------------------------------------
# In a genuine talking-head the mouth moves in step with the speech; a dubbed or
# desynchronised fake breaks that correspondence. I measure it the SyncNet way
# (Chung & Zisserman, 2016): correlate a visual mouth-motion signal against the
# audio envelope over a small audio-visual offset search, and compare the best
# alignment to a misaligned null.

def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = x - x.mean()
    s = x.std()
    return x / s if s > 1e-9 else x


def _audio_envelope(audio: np.ndarray, sr: int, fps: float, n_frames: int) -> np.ndarray:
    """Per-video-frame audio RMS energy, on the video's frame timeline."""
    env = np.zeros(n_frames)
    for t in range(n_frames):
        seg = audio[int(t * sr / fps):int((t + 1) * sr / fps)]
        env[t] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0.0
    return env


def _best_lag_corr(m: np.ndarray, a: np.ndarray, fps: float, max_lag_s: float,
                   return_lag: bool = False):
    """Best Pearson correlation of ``m`` and ``a`` over offsets within ±max_lag_s."""
    L = int(max_lag_s * fps)
    n = min(len(m), len(a))
    best, best_lag = -1.0, 0
    for tau in range(-L, L + 1):
        x, y = (m[tau:n], a[:n - tau]) if tau >= 0 else (m[:n + tau], a[-tau:n])
        if len(x) > 10:
            c = np.corrcoef(x, y)[0, 1]
            if c > best:
                best, best_lag = c, tau
    return (best, best_lag / fps) if return_lag else best


class LipSyncDetector:
    """Audio-visual lip-sync proxy (biological/behavioural cue), self-coded.

    Per frame I take a face-registered mouth ROI and measure its frame-to-frame
    motion energy (a proxy for articulation); from the audio I take the RMS
    envelope on the same frame timeline. I then score their best-aligned
    correlation against a misaligned null (the audio circularly rolled by a large
    offset, averaged over ``n_null`` rolls), exactly as for rPPG:

        p_genuine = sigmoid((corr_best - corr_null) / corr_scale)

    A genuine clip shows the mouth and audio moving together (correlation above the
    null → genuine); a dubbed/desynced one does not (→ 0.5 or below). Reuses
    ``load_audio`` for the audio and ``cv2`` (lazy) for the mouth ROI, and emits a
    ``DetectorResult(modality='lipsync')`` consumed by the orchestrator's escalation
    tier with zero orchestrator change. ``corr_scale`` is the nb16 recalibration knob.

    Caveat: this is a correspondence proxy, so it is strongest at catching
    audio-video *desync* (dubbing, swapped audio); a fake whose mouth was explicitly
    re-synthesised to match the audio can still correlate. Its real discrimination is
    measured on FakeAVCeleb (nb17). On real in-sync clips it should lean genuine.
    """

    modality = "lipsync"

    def __init__(self, n_null: int = 8, corr_scale: float = 0.2, width: int = 640,
                 max_frames: int = 1200, max_lag_s: float = 0.4, smooth: int = 3,
                 min_face_rate: float = 0.3, seed: int = 0):
        import cv2
        self._cv2 = cv2
        self._face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.n_null = n_null
        self.corr_scale = corr_scale
        self.width = width
        self.max_frames = max_frames
        self.max_lag_s = max_lag_s
        self.smooth = smooth
        self.min_face_rate = min_face_rate
        self.seed = seed
        self._mouth_size = (48, 32)        # fixed ROI so consecutive frames can be differenced

    def _mouth_motion(self, frames):
        """Per-frame motion energy of a face-registered mouth crop + face rate."""
        cv2 = self._cv2
        crops, det, last = [], 0, None
        for img in frames:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            faces = self._face.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces):
                last = max(faces, key=lambda b: b[2] * b[3]); det += 1
            if last is None:
                crops.append(None); continue
            x, y, w, h = last
            x0, x1 = int(x + 0.25 * w), int(x + 0.75 * w)         # mouth: lower-central face
            y0, y1 = int(y + 0.62 * h), int(y + 0.95 * h)
            roi = gray[max(y0, 0):y1, max(x0, 0):x1]
            crops.append(cv2.resize(roi, self._mouth_size) if roi.size else None)
        m = np.zeros(len(frames))
        for t in range(1, len(frames)):
            if crops[t] is not None and crops[t - 1] is not None:
                m[t] = np.mean(np.abs(crops[t].astype(float) - crops[t - 1].astype(float)))
        return m, det / max(len(frames), 1)

    def __call__(self, video_path) -> DetectorResult:
        from src.enf_audio import load_audio
        frames, fps = _decode_frames(video_path, self.width, self.max_frames)
        if len(frames) < int(2 * fps):
            return DetectorResult("lipsync", 0.5, 0.0, present=0.0, label="?", ok=False,
                                  probs={"note": "clip too short for a sync estimate (needs about two seconds)"})
        m, face_rate = self._mouth_motion(frames)
        if face_rate < self.min_face_rate:
            return DetectorResult("lipsync", 0.5, 0.0, present=face_rate, label="?", ok=False,
                                  probs={"note": f"no face found in enough frames ({face_rate:.0%} of frames, needs {self.min_face_rate:.0%}); lip-sync needs a visible mouth"})
        try:
            audio, sr = load_audio(video_path)                    # needs an audio track
        except Exception:
            return DetectorResult("lipsync", 0.5, 0.0, present=face_rate, label="?", ok=False,
                                  probs={"note": "no readable audio track in this clip"})
        if len(audio) < sr or float(np.std(audio)) < 1e-6:       # under 1 s, or a silent track
            return DetectorResult("lipsync", 0.5, 0.0, present=face_rate, label="?", ok=False,
                                  probs={"note": "the audio track is silent or under one second"})
        a = _audio_envelope(audio, sr, fps, len(frames))
        k = np.ones(self.smooth) / self.smooth
        ms, as_ = _z(np.convolve(m, k, "same")), _z(np.convolve(a, k, "same"))
        matched, lag = _best_lag_corr(ms, as_, fps, self.max_lag_s, return_lag=True)
        if not np.isfinite(matched) or matched <= -0.99:          # no valid correlation (still face)
            return DetectorResult("lipsync", 0.5, 0.0, present=face_rate, label="?", ok=False,
                                  probs={"note": "no valid audio-visual correlation could be computed"})
        # misaligned null: roll the audio past the offset search so sync can't re-form
        rng = np.random.default_rng(self.seed)
        n = len(as_)
        lo, hi = int(0.8 * fps), max(n - int(0.8 * fps), int(0.8 * fps) + 1)
        null = float(np.mean([_best_lag_corr(ms, np.roll(as_, int(r)), fps, self.max_lag_s)
                              for r in rng.integers(lo, hi, size=self.n_null)]))
        excess = matched - null
        p_gen = float(1.0 / (1.0 + np.exp(-excess / self.corr_scale)))
        return DetectorResult(
            "lipsync", p_genuine=p_gen, confidence=abs(p_gen - 0.5) * 2,
            present=float(face_rate), label="real" if p_gen >= 0.5 else "fake",
            probs={"real": round(p_gen, 4), "fake": round(1 - p_gen, 4),
                   "av_corr": round(float(matched), 3), "corr_excess": round(float(excess), 3),
                   "sync_offset_s": round(float(lag), 2)})


# ---------------------------------------------------------------------------
# Metadata / provenance credibility check
# ---------------------------------------------------------------------------
# A complementary, non-content cue: does the file's *provenance* hold together?
# Two generalisable signals - (1) original-capture metadata (creation time, camera
# make/model, GPS) that is hard to fabricate, and (2) the ENF-as-geolocation check:
# the recovered grid frequency (50 vs 60 Hz) must be consistent with a *claimed*
# region. This ties the provenance layer back to the ENF contribution.
#
# Deliberately NOT used: handler/encoder strings (e.g. a 'Google Inc.' vs generic
# 'VideoHandler' handler). On benchmark sets those separate real from fake almost
# perfectly - but only because of how the dataset was *built* (reals downloaded,
# fakes re-encoded). That is a construction artifact / shortcut that does not
# generalise to the wild, so it is excluded on principle.

# Region -> nominal grid frequency (Hz). None = the region spans both grids
# (e.g. Japan 50/60 east/west; Brazil mixed) so a mismatch can never be claimed.
_GRID_HZ = {
    "UK": 50, "IRELAND": 50, "EU": 50, "EUROPE": 50, "FRANCE": 50, "GERMANY": 50,
    "SPAIN": 50, "ITALY": 50, "AUSTRALIA": 50, "NEWZEALAND": 50, "INDIA": 50,
    "CHINA": 50, "RUSSIA": 50, "SOUTHAFRICA": 50, "UAE": 50, "EGYPT": 50,
    "US": 60, "USA": 60, "CANADA": 60, "MEXICO": 60, "TAIWAN": 60, "KOREA": 60,
    "SOUTHKOREA": 60, "PHILIPPINES": 60, "COLOMBIA": 60,
    "JAPAN": None, "BRAZIL": None, "SAUDIARABIA": None,   # mixed -> never flag
}


def _detect_grid_hz(video_path):
    """Detect a 50 vs 60 Hz grid from the optical flicker (a 100 vs 120 Hz line).
    Returns 50, 60, or None if no coherent flicker (e.g. AI-generated / outdoor)."""
    from src.optical import decode_row_matrix, build_carrier, to_1k
    try:
        M, fps = decode_row_matrix(video_path)
        if fps < 20:
            return None
        sig, fs = to_1k(*build_carrier(M, fps, tro=None))
        f, pxx = periodogram(sig - sig.mean(), fs=fs, window="hann")
        peak = lambda lo, hi: pxx[(f >= lo) & (f <= hi)].max() if ((f >= lo) & (f <= hi)).any() else 0.0
        p100, p120 = peak(98, 102), peak(118, 122)
        noise = np.median(pxx[(f >= 40) & (f <= 200)]) + 1e-12
        if max(p100, p120) / noise < 50:          # no coherent mains flicker
            return None
        return 50 if p100 >= p120 else 60
    except Exception:
        return None


class MetadataDetector:
    """Provenance / credibility check (a non-content forensic layer).

    Scores how plausible a clip's *provenance* is, from two generalisable signals:
      1. **Original-capture metadata** - ``creation_time``, camera make/model, GPS:
         present in genuine device captures, usually absent in synthesised/re-encoded
         media. Their presence leans genuine; absence is uninformative (abstain).
      2. **ENF region-consistency** (only when a ``claimed_region`` is given): the
         recovered grid frequency (50/60 Hz, from the optical flicker) must match the
         region's grid. A clear mismatch (e.g. 60 Hz on a clip claimed to be UK) is
         strong tamper evidence; regions on both grids (Japan, Brazil) never flag.

    Emits ``DetectorResult(modality='metadata')`` consumed by the orchestrator's
    escalation tier with zero orchestrator change. It is a *credibility layer*, not
    a primary detector: on re-encoded benchmark data (uniform, stripped metadata) it
    correctly **abstains** (≈0.5, ~0 confidence); its value is in deployment on
    original files and the ENF-provenance demonstration. Metadata is also easily
    spoofed, so - like ENF - presence of a strong signal is informative, absence is weak.
    """

    modality = "metadata"

    def __init__(self, claimed_region: str | None = None):
        self.claimed_region = (claimed_region or "").upper().replace(" ", "")

    def __call__(self, video_path) -> DetectorResult:
        container = av.open(str(video_path))
        meta = dict(container.metadata)
        if container.streams.video:
            meta.update(container.streams.video[0].metadata)
        container.close()
        low = {k.lower(): str(v).lower() for k, v in meta.items()}

        has_ctime = "creation_time" in low
        has_device = any(k in low for k in ("make", "model")) or \
            any("quicktime.make" in k or "quicktime.model" in k for k in low)
        has_gps = any(("location" in k) or ("gps" in k) for k in low)
        capture = int(has_ctime) + 2 * int(has_device) + int(has_gps)

        p, conf, notes = 0.5, 0.0, []
        if capture >= 2:
            p, conf = 0.7, 0.4; notes.append("original-capture metadata present (device/GPS)")
        elif has_ctime:
            p, conf = 0.57, 0.15; notes.append("creation_time present (weak genuine signal)")
        else:
            notes.append("no original-capture metadata -> uninformative")

        grid = None
        if self.claimed_region in _GRID_HZ and _GRID_HZ[self.claimed_region] is not None:
            grid = _detect_grid_hz(video_path)
            if grid is not None:
                expected = _GRID_HZ[self.claimed_region]
                if grid == expected:
                    p, conf = max(p, 0.7), max(conf, 0.5)
                    notes.append(f"ENF {grid}Hz consistent with claimed {self.claimed_region}")
                else:
                    p, conf = 0.1, 0.8
                    notes.append(f"ENF {grid}Hz INCONSISTENT with claimed {self.claimed_region} "
                                 f"({expected}Hz) -> provenance mismatch")
            else:
                notes.append(f"no recoverable grid frequency to check against {self.claimed_region}")

        return DetectorResult(
            "metadata", p_genuine=float(p), confidence=float(conf), present=1.0,
            label="real" if p >= 0.5 else "fake",
            probs={"capture_signals": capture, "detected_grid_hz": grid,
                   "notes": "; ".join(notes)})
