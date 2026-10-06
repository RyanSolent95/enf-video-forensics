"""Consistency-based forensic assessment of an ENF claim.

The detector in `orchestrator.py` answers "is this recording authentic?" blind.
This module answers a different and more answerable question: given what the
analyst claims about a recording, is the ENF evidence consistent with that claim?

The order matters. The recoverability of an optical ENF signal is predicted from
the stated conditions BEFORE the clip is measured, so the analysis declares what
it is entitled to conclude in advance rather than reading a verdict out of
whatever the measurement happens to return. Absence of a signal is then evidence
only where the stated conditions predicted its presence; everywhere else it is
uninformative, and the report says so.

The thresholds are taken from published work rather than fitted here:

  * a frame rate of at least 20 fps, below which the flicker aliases (Chapter 3)
  * a frame rate not harmonically related to the flicker, since a whole multiple
    of the frame rate lands in the measurement band and is read as a grid
    signature (Vatansever, Dirik and Memon, 2019; Section 4.6)
  * a minimum duration of two minutes for a presence test (Vatansever, Dirik and
    Memon, 2017)
  * a lighting hierarchy in which incandescent and halogen lamps yield the
    highest correlation with a reference, fluorescent and compact fluorescent
    less, and LED least, with all sources degrading as distance and scene
    complexity increase (Ngharamike, 2025, Chapter 3)
"""
from __future__ import annotations

from dataclasses import dataclass, field

MIN_FPS = 20.0
MIN_PRESENCE_SECONDS = 120.0
BAND_HZ = 2.0          # half-width of the measurement band around 100/120 Hz

# Relative ENF encoding strength by lamp type (Ngharamike, 2025, ch. 3).
LIGHTING = {
    "incandescent": 1.0,
    "halogen": 1.0,
    "fluorescent": 0.6,
    "cfl": 0.6,
    "led": 0.3,
    "led_dc": 0.0,      # driven by direct current: no mains flicker at all
    "daylight": 0.0,
    "unknown": 0.5,
}
DISTANCE = {"near": 1.0, "mid": 0.7, "far": 0.4, "unknown": 0.7}
SCENE = {"uniform": 1.0, "objects": 0.7, "motion": 0.4, "unknown": 0.7}

STRONG, MODERATE, WEAK, NONE = "strong", "moderate", "weak", "none"


@dataclass
class Claim:
    """What the analyst asserts about the recording."""
    region: str | None = None          # e.g. "CHINA"; sets the expected grid
    grid_hz: int | None = None         # supplied directly when region is unknown
    indoor: bool = True
    lighting: str = "unknown"          # key of LIGHTING
    distance: str = "unknown"          # key of DISTANCE
    scene: str = "unknown"             # key of SCENE
    device: str | None = None
    claimed_time: str | None = None    # ISO timestamp, for reference matching


@dataclass
class Prediction:
    """What the stated conditions imply, computed before any measurement."""
    expected: str                      # STRONG / MODERATE / WEAK / NONE
    grid_assessable: bool              # can the CLAIMED grid be tested on this clip?
    presence_assessable: bool
    clean_bands: set = field(default_factory=set)   # grids whose band is off-comb
    reasons: list = field(default_factory=list)
    blockers: list = field(default_factory=list)
    score: float = 0.0


def degenerate_frame_rate(fps: float, grid_hz: int, band=BAND_HZ):
    """True when a whole multiple of the frame rate falls in the measurement band.

    Returns (is_degenerate, k, harmonic_hz). The flicker sits at 2*grid_hz, so a
    frame-periodic component at k*fps inside [2*grid - band, 2*grid + band] is
    indistinguishable from it.
    """
    target = 2.0 * grid_hz
    if fps <= 0:
        return False, None, None
    k = max(1, round(target / fps))
    for cand in {k - 1, k, k + 1}:
        if cand < 1:
            continue
        h = cand * fps
        if abs(h - target) <= band:
            return True, cand, h
    return False, None, None


def predict(claim: Claim, fps: float, duration_s: float) -> Prediction:
    """Decide, from the claim and the file's own properties, what is recoverable."""
    reasons, blockers = [], []
    grid = claim.grid_hz
    if grid is None and claim.region:
        from src.baselines import _GRID_HZ
        grid = _GRID_HZ.get(claim.region.upper().replace(" ", ""))

    clean_bands = set()
    if fps >= MIN_FPS:
        for cand in (50, 60):
            if not degenerate_frame_rate(fps, cand)[0]:
                clean_bands.add(cand)

    grid_assessable = True
    if fps < MIN_FPS:
        grid_assessable = False
        blockers.append(f"frame rate {fps:.2f} fps is below the {MIN_FPS:.0f} fps "
                        "minimum, so the flicker aliases below its true frequency")
    elif grid is None:
        reasons.append("no region or grid supplied, so both 50 and 60 Hz remain open")
    else:
        deg, k, h = degenerate_frame_rate(fps, grid)
        if deg:
            grid_assessable = False
            blockers.append(
                f"frame rate {fps:.2f} fps is degenerate with a {grid} Hz grid: "
                f"{k} x {fps:.2f} = {h:.1f} Hz falls inside the measurement band "
                f"around {2*grid} Hz, so any grid frequency reported would restate "
                "the frame rate")

    presence_assessable = duration_s >= MIN_PRESENCE_SECONDS
    if not presence_assessable:
        blockers.append(f"duration {duration_s:.0f} s is below the {MIN_PRESENCE_SECONDS:.0f} s "
                        "minimum for a presence test")

    if not claim.indoor:
        score = 0.0
        reasons.append("an outdoor scene carries no mains illumination")
    else:
        lit = LIGHTING.get(claim.lighting, 0.5)
        score = lit * DISTANCE.get(claim.distance, 0.7) * SCENE.get(claim.scene, 0.7)
        if lit == 0.0:
            reasons.append(f"{claim.lighting} lighting produces no mains flicker")
        elif lit <= 0.3:
            reasons.append(f"{claim.lighting} lighting encodes ENF weakly, since electronic "
                           "drivers distort and suppress the modulation")
        else:
            reasons.append(f"{claim.lighting} lighting encodes ENF well")
        if claim.distance == "far" or claim.scene == "motion":
            reasons.append("distance from the source and scene motion both reduce the "
                           "recoverable signal")

    expected = (NONE if score < 0.15 else WEAK if score < 0.35
                else MODERATE if score < 0.7 else STRONG)
    return Prediction(expected=expected, grid_assessable=grid_assessable,
                      presence_assessable=presence_assessable,
                      clean_bands=clean_bands,
                      reasons=reasons, blockers=blockers, score=score)


def assess(pred: Prediction, found: bool | None, measured_grid: int | None = None,
           claimed_grid: int | None = None, R: float | None = None):
    """Compare a measurement against the prediction.

    `found` is True when a signal was recovered, False when it was not, and None
    when the measurement could not be run. A conclusion is only returned when the
    evidence it would rest on is actually available: a finding in a band that the
    frame rate contaminates is not evidence of anything, and neither presence nor
    absence can be asserted on a clip too short for a presence test.

    `R` is the optional measured band ratio prom100/(prom100+prom120). Where a
    reading falls in a frame-contaminated band, R is used to state, from the
    measurement rather than the frame-rate metadata alone, how completely the
    reading rests on the comb tooth: a near-empty opposite band is the signature
    of a comb rather than a mains supply.
    """
    if found is None:
        return ("cannot assess",
                "The recording does not permit this analysis. " +
                ("; ".join(pred.blockers) or "the optical channel could not run"))

    # A recovered grid contradicts a claim when the band it was found in is itself
    # off-comb, regardless of whether the CLAIMED grid could have been tested. A
    # trustworthy 50 Hz reading refutes a 60 Hz claim even at a frame rate where a
    # 60 Hz reading would have been unusable.
    if (measured_grid and claimed_grid and measured_grid != claimed_grid
            and measured_grid in pred.clean_bands):
        return ("inconsistent",
                f"A {measured_grid} Hz signature was recovered in a band that is free of "
                f"frame-rate contamination at {measured_grid * 2} Hz, where the claimed "
                f"location implies {claimed_grid} Hz. The recording is inconsistent with "
                "its claim.")

    # Anything recovered in a contaminated band restates the frame rate.
    if measured_grid is not None and measured_grid not in pred.clean_bands:
        confirm = ""
        if R is not None:
            minor = R if measured_grid == 60 else (1.0 - R)   # fraction in the opposite band
            confirm = (f" The measurement confirms it: the opposite band holds only "
                       f"{minor:.1%} of the two-band energy, so the reading rests on a single "
                       f"comb tooth rather than a mains signature spread across its harmonics.")
        return ("cannot assess",
                f"A {measured_grid} Hz reading was returned, but that band is contaminated "
                f"by the frame rate on this recording, so it carries no information about "
                "the mains supply." + confirm +
                ((" " + "; ".join(pred.blockers)) if pred.blockers else ""))

    # Presence and absence both require a clip long enough to test presence.
    if not pred.presence_assessable:
        return ("cannot assess",
                "The recording does not permit a presence test. " + "; ".join(pred.blockers))

    if found:
        if pred.expected in (STRONG, MODERATE):
            return ("consistent",
                    "The stated conditions predicted a recoverable signal and one was "
                    "recovered at the expected grid frequency.")
        return ("consistent, weakly predicted",
                "A signal was recovered although the stated conditions predicted little. "
                "This supports the claim but warrants checking the stated lighting.")

    if pred.expected in (STRONG, MODERATE):
        return ("inconsistent",
                "The stated conditions predicted a recoverable signal and none was found. "
                "Absence is evidence here precisely because presence was predicted.")
    return ("uninformative",
            "No signal was recovered, but the stated conditions predicted none, so the "
            "absence says nothing about authenticity either way.")


def match_reference(video_path, ref_wav, grid_hz, max_seconds=150.0, lag=15):
    """Correlate the recording's optical ENF against a grid reference.

    This is the strongest test available: a frame-rate artefact is locked to the
    encoder's own clock and cannot track the wander of a real grid, so agreement
    with an independently recorded reference cannot be produced by the confound.
    Returns (correlation, n_samples) or (None, reason).
    """
    from src.optical import build_carrier, to_1k, decode_row_matrix
    from src.grid_match import extract_ref_enf, hilbert_enf, verify
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps_hint = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    max_frames = int(round(max_seconds * fps_hint)) if fps_hint > 0 else None

    M, fps = decode_row_matrix(video_path, max_frames=max_frames)
    if M is None or fps < MIN_FPS:
        return None, f"frame rate {fps:.2f} fps is below the {MIN_FPS:.0f} fps minimum"
    sig, fs = to_1k(*build_carrier(M, fps, tro=None))
    try:
        rec = hilbert_enf(sig, fs, harmonic=2, f0=float(grid_hz))
        ref = extract_ref_enf(ref_wav)
    except Exception as exc:
        return None, f"extraction failed: {exc}"
    if rec is None or ref is None or len(rec) < 10 or len(ref) < 10:
        return None, "too few samples to match"
    try:
        r = verify(rec, ref, lag=lag)
    except Exception as exc:
        return None, f"matching failed: {exc}"
    r = float(r[0]) if isinstance(r, (tuple, list)) else float(r)
    return r, len(rec)
