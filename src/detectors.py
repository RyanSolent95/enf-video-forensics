"""Uniform detector interface + ENF-channel adapters for the orchestrator.

Every detector - the two ENF channels here, and any pre-built model added later -
exposes the SAME tiny contract: given a video, return a ``DetectorResult`` with a
probability of genuine, a confidence, and which modality it speaks for. The
orchestrator consumes only these results; it never imports a detector's internals.

That decoupling is the whole compatibility strategy: a messy third-party detector
can live in its own conda env (called by subprocess) or run offline to a score
file, and still slot in here unchanged - it just has to emit a ``DetectorResult``.
Adding one is "write an adapter + append to the list", never a rewrite of the
orchestrator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import config
from src.model import ENFDetector
from src.dataset import spectrogram_features, trace_features
from src.enf_audio import load_audio, downsample_for_enf, ALL_CLASSES
from src.optical import decode_row_matrix, build_carrier, to_1k

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GEN = ALL_CLASSES.index("genuine")
ABS = ALL_CLASSES.index("absent")


@dataclass
class DetectorResult:
    """The single currency the orchestrator fuses, regardless of detector type."""
    modality: str                 # 'audio', 'optical', 'spatial', 'rppg', ...
    p_genuine: float              # P(genuine) in [0, 1]
    confidence: float             # how sure the detector is (max class prob)
    present: float = 1.0          # P(an ENF line is present) = 1 - P(absent); 1.0 for non-ENF detectors
    label: str = ""               # argmax class name (ENF) or 'real'/'fake'
    probs: dict = field(default_factory=dict)
    ok: bool = True               # False if the detector could not run (e.g. no audio stream)


def _prep(sig: np.ndarray, fs: int, window_s: float = 60.0, min_s: float = 30.0) -> np.ndarray:
    """Take the first ``window_s`` seconds (matching training); tile-pad if too
    short so the trace extractor's 8 s window still has data to work with. Very
    short clips therefore still run - they just yield a less certain result,
    which the orchestrator is meant to escalate."""
    n_win = int(window_s * fs)
    if len(sig) >= n_win:
        return sig[:n_win]
    if len(sig) < int(min_s * fs):
        reps = int(np.ceil(min_s * fs / max(len(sig), 1)))
        return np.tile(sig, reps)[:int(min_s * fs)]
    return sig


@torch.no_grad()
def _enf_result(modality: str, sig: np.ndarray, fs: int, model) -> DetectorResult:
    spec = torch.from_numpy(spectrogram_features(sig, fs)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    tr = torch.from_numpy(trace_features(sig, fs)).unsqueeze(0).to(DEVICE)
    p = torch.softmax(model(spec, tr), dim=1).cpu().numpy()[0]
    return DetectorResult(
        modality=modality, p_genuine=float(p[GEN]), confidence=float(p.max()),
        present=float(1.0 - p[ABS]), label=ALL_CLASSES[int(p.argmax())],
        probs={c: round(float(p[i]), 4) for i, c in enumerate(ALL_CLASSES)})


class _ENFAdapter:
    """Shared loader for the two ENF channels (same ENFDetector architecture)."""
    modality = "enf"

    def __init__(self, ckpt):
        self.model = ENFDetector(n_classes=len(ALL_CLASSES)).to(DEVICE)
        self.model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        self.model.eval()


class AudioENF(_ENFAdapter):
    """Audio channel: extract the audio track, recover its ENF, classify."""
    modality = "audio"

    def __init__(self, ckpt=None):
        super().__init__(ckpt or config.OUTPUTS / "enf_audio_detector_best.pt")

    def __call__(self, video_path) -> DetectorResult:
        try:
            audio, sr = load_audio(video_path)            # PyAV: works on the mp4 audio stream
        except Exception:
            return DetectorResult("audio", p_genuine=0.0, confidence=0.0,
                                  present=0.0, label="absent", ok=False)
        sig, fs = downsample_for_enf(audio, sr, 1000)
        return _enf_result("audio", _prep(sig, fs), fs, self.model)


class OpticalENF(_ENFAdapter):
    """Optical channel: rolling-shutter row signal -> ENF -> classify."""
    modality = "optical"

    def __init__(self, ckpt=None, tro: float = 0.0197):
        super().__init__(ckpt or config.OUTPUTS / "enf_optical_detector_best.pt")
        self.tro = tro

    def __call__(self, video_path, max_seconds: float | None = None) -> DetectorResult:
        """Classify the optical channel.

        ``max_seconds`` caps how much footage is decoded. The default of None
        reads the whole recording, which is the behaviour the main page relies
        on; the consistency page passes an explicit limit so that the span it
        reports is the span it analysed.
        """
        max_frames = None
        if max_seconds is not None:
            import cv2
            cap = cv2.VideoCapture(video_path)
            fps_hint = cap.get(cv2.CAP_PROP_FPS) or 0.0
            cap.release()
            if fps_hint > 0:
                max_frames = max(1, int(round(max_seconds * fps_hint)))
        M, fps = decode_row_matrix(video_path, max_frames=max_frames)
        sig, fs = to_1k(*build_carrier(M, fps, tro=self.tro))
        return _enf_result("optical", _prep(sig, fs), fs, self.model)


def enf_pair():
    """Convenience: the two ENF adapters as a ready-to-use list."""
    return [AudioENF(), OpticalENF()]
