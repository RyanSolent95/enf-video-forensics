"""Rule-based agentic orchestrator: fuse detector verdicts into one decision.

The controller is a transparent decision graph over ``DetectorResult`` objects
(from ``detectors.py``). It encodes the principle the data gave us - **ENF
presence is strong evidence, ENF absence is weak** - and *escalates* when the
evidence is thin, which is the agentic behaviour (cheap, certain checks first;
fall through to more checks only when needed).

Per ENF channel, the recovered class resolves to one of three states:
  * present + genuine             -> evidence FOR authenticity
  * present + a fake-class        -> evidence FOR tampering (an ENF is there but wrong)
  * absent / low-confidence       -> uninformative, escalate

Fusion (extensible to any number of detectors):
  1. Any channel showing a present-but-manipulated ENF -> fake.
  2. Else any channel showing a natural, present ENF   -> genuine.
  3. Else (all ENF absent) -> escalate to non-ENF baselines; if none, inconclusive.
A genuine signal in one channel and a tamper signal in another is a conflict and
is escalated rather than forced. Every decision carries the reasons that produced
it - the interpretability a forensic tool needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.detectors import DetectorResult

ENF_MODALITIES = ("audio", "optical")

# --- Calibration parameters (set on the validation split in notebook 16) ------
# Defaults preserve the pre-calibration behaviour. Override per call via the
# matching ``decide(...)`` keyword, or globally by reassigning these module
# constants - the LangGraph mirror reads them too, so both stay in agreement.
PRESENT_THR = 0.5            # an ENF channel counts as "present" at/above this
CONF_THR = 0.6              # ...and only if the detector is at least this confident
FLAT_ESCALATES = False     # treat a 'flat' ENF as ambiguous -> escalate (not a hard fake)
BASELINE_WEIGHTS: dict = {}  # per-modality reliability weights in the fusion ({} = uniform)
BASELINE_FAKE_THR = 0.45    # fused baseline p_genuine below this -> content manipulation (fake)
BASELINE_GENUINE_THR = 0.55  # ...at/above this -> authentic content (genuine)


@dataclass
class Verdict:
    label: str                       # 'genuine' | 'fake' | 'inconclusive'
    confidence: float                # confidence in the label
    score: float                     # continuous authenticity score (1=genuine, 0=fake, 0.5=unsure)
    escalated: bool                  # True if ENF was inconclusive and we fell through
    reasons: list = field(default_factory=list)
    results: list = field(default_factory=list)
    decided_by: str = "none"         # which axis produced the verdict: 'enf' | 'baselines' | 'none'

    def explain(self) -> str:
        head = f"{self.label.upper()}  (confidence {self.confidence:.2f}, score {self.score:.2f}" \
               f"{', escalated' if self.escalated else ''})"
        return head + "\n" + "\n".join(f"  - {r}" for r in self.reasons)


def _enf_state(r: DetectorResult, present_thr: float | None = None,
               conf_thr: float | None = None, flat_escalates: bool | None = None) -> str:
    """Resolve one ENF channel to 'genuine' | 'tamper' | 'absent' for the
    *recording-authenticity* axis.

    Mapping (the nuances that make this hold up out-of-domain):
      * genuine / **cross_regional** -> 'genuine'. cross_regional is a *real* ENF
        at the other grid (50 vs 60 Hz); without a claimed region that is not a
        fake - it just means a 50 Hz country - so the region check belongs to the
        metadata detector, not here. (This stops genuine 50 Hz clips, which our
        60 Hz-trained optical model labels cross_regional, being called fakes.)
      * phase_discontinuity / splice -> 'tamper' (structural, signal-detectable).
      * flat -> 'tamper', or 'absent' under ``flat_escalates`` (ambiguous class).
      * absent / low present / low confidence -> 'absent' (uninformative).
    ``None`` arguments fall back to the module-level calibration constants."""
    present_thr = PRESENT_THR if present_thr is None else present_thr
    conf_thr = CONF_THR if conf_thr is None else conf_thr
    flat_escalates = FLAT_ESCALATES if flat_escalates is None else flat_escalates
    if r.present < present_thr or r.confidence < conf_thr:
        return "absent"
    if r.label in ("genuine", "cross_regional"):
        return "genuine"
    if flat_escalates and r.label == "flat":
        return "absent"
    return "tamper"


def _baseline_p(baselines, weights: dict | None = None, reasons: list | None = None):
    """Reliability-weighted, confidence-weighted fused ``p_genuine`` of the non-ENF
    baselines (``weight[modality] * confidence``). Returns ``None`` if no baseline
    carries any weight (all uninformative). ``weights`` defaults to the module-level
    ``BASELINE_WEIGHTS`` ({} = uniform); an unknown modality weighs 1."""
    weights = BASELINE_WEIGHTS if weights is None else weights
    wt = lambda r: weights.get(r.modality, 1.0) * r.confidence
    total = sum(wt(r) for r in baselines)
    if total <= 0:
        return None
    p = sum(wt(r) * r.p_genuine for r in baselines) / total
    if reasons is not None:
        for r in baselines:
            w = weights.get(r.modality, 1.0)
            reasons.append(f"{r.modality}: p_genuine {r.p_genuine:.2f} (conf {r.confidence:.2f}"
                           + (f", weight {w:g}" if w != 1.0 else "") + ")")
    return p


def decide(results: list[DetectorResult], present_thr: float | None = None,
           conf_thr: float | None = None, weights: dict | None = None,
           flat_escalates: bool | None = None, baseline_fake_thr: float | None = None,
           baseline_genuine_thr: float | None = None) -> Verdict:
    """Fuse detector results into one authenticity verdict via a **two-axis** model.

    * **Axis A - recording authenticity (ENF):** a genuine, drifting ENF means the
      recording is real at the scene level (it rules out full synthesis, e.g. a
      text-to-video clip, which has no ENF). ENF *absence* is weak (most modern
      media has no recoverable ENF).
    * **Axis B - content manipulation (baselines):** the spatial / rPPG / lip-sync /
      metadata cues judge whether the face/content was manipulated.

    The key fusion rule: a real recording can still contain a manipulated face, so a
    confident baseline-fake **overrides** a genuine scene-ENF - ENF-genuine is not
    by itself a certificate of authenticity. All knobs (``weights``,
    ``flat_escalates``, the two baseline thresholds) default to the module-level
    calibration constants set in notebook 16."""
    baseline_fake_thr = BASELINE_FAKE_THR if baseline_fake_thr is None else baseline_fake_thr
    baseline_genuine_thr = BASELINE_GENUINE_THR if baseline_genuine_thr is None else baseline_genuine_thr
    enf = [r for r in results if r.modality in ENF_MODALITIES and r.ok]
    baselines = [r for r in results if r.modality not in ENF_MODALITIES and r.ok]

    # --- Axis A: recording authenticity ---
    enf_genuine, enf_tamper, reasons = [], [], []
    for r in enf:
        s = _enf_state(r, present_thr, conf_thr, flat_escalates)
        if s == "genuine":
            enf_genuine.append(r)
            reasons.append(f"{r.modality}: natural ENF present (conf {r.confidence:.2f}) -> real recording")
        elif s == "tamper":
            enf_tamper.append(r)
            reasons.append(f"{r.modality}: ENF present but '{r.label}' (conf {r.confidence:.2f}) -> manipulated")
        else:
            reasons.append(f"{r.modality}: no recoverable ENF (uninformative)")

    # --- Axis B: content / face manipulation ---
    bp = _baseline_p(baselines, weights, reasons)

    return _two_axis_verdict(enf_genuine, enf_tamper, bp, reasons, results,
                             baseline_fake_thr, baseline_genuine_thr)


def _two_axis_verdict(enf_genuine, enf_tamper, bp, reasons, results,
                      baseline_fake_thr: float | None = None,
                      baseline_genuine_thr: float | None = None) -> Verdict:
    """Apply the two-axis fusion rules to the assessed axes. Shared by ``decide``
    and the LangGraph mirror so the plain-Python and graph paths cannot diverge."""
    baseline_fake_thr = BASELINE_FAKE_THR if baseline_fake_thr is None else baseline_fake_thr
    baseline_genuine_thr = BASELINE_GENUINE_THR if baseline_genuine_thr is None else baseline_genuine_thr

    # 1. the ENF itself is manipulated (structural tamper), no genuine ENF -> fake
    if enf_tamper and not enf_genuine:
        best = max(enf_tamper, key=lambda r: r.confidence)
        return Verdict("fake", best.confidence, round(1 - best.confidence, 3),
                       escalated=False, decided_by="enf", reasons=reasons, results=results)
    # 2. baselines flag content manipulation -> fake (overrides a genuine scene-ENF)
    if bp is not None and bp < baseline_fake_thr:
        if enf_genuine:
            reasons.append("real recording, but baselines flag content manipulation -> fake")
        return Verdict("fake", abs(bp - 0.5) * 2, round(bp, 3),
                       escalated=bool(enf_genuine), decided_by="baselines", reasons=reasons, results=results)
    # 3. ENF establishes a real recording and no baseline objects -> genuine
    if enf_genuine:
        best = max(enf_genuine, key=lambda r: r.confidence)
        return Verdict("genuine", best.confidence, round(best.confidence, 3),
                       escalated=False, decided_by="enf", reasons=reasons, results=results)
    # 4. baselines vouch for authentic content -> genuine
    if bp is not None and bp >= baseline_genuine_thr:
        return Verdict("genuine", abs(bp - 0.5) * 2, round(bp, 3),
                       escalated=True, decided_by="baselines", reasons=reasons, results=results)
    # 5. ENF conflict (genuine + tamper across channels) -> lean on baselines
    if enf_tamper and enf_genuine and bp is not None:
        reasons.append("conflicting ENF channels -> decide on baselines")
        label = "genuine" if bp >= 0.5 else "fake"
        return Verdict(label, abs(bp - 0.5) * 2, round(bp, 3), escalated=True,
                       decided_by="baselines", reasons=reasons, results=results)
    # 6. no decisive evidence either way -> inconclusive
    reasons.append("no decisive ENF or baseline evidence -> inconclusive")
    return Verdict("inconclusive", 0.5 if bp is None else abs(bp - 0.5) * 2,
                   0.5 if bp is None else round(bp, 3), escalated=True,
                   decided_by="none", reasons=reasons, results=results)
