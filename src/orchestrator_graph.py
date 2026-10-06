"""LangGraph wrapper of the orchestrator.

The *same* rule-based decision as ``orchestrator.decide`` (no LLM, fully
deterministic), expressed as an explicit LangGraph state-graph so the agentic
two-axis fusion is visible and reportable:

    assess_enf (recording authenticity) -> assess_baselines (content) -> fuse -> END

It reuses the decision primitives from ``orchestrator.py`` (``_enf_state``,
``_baseline_p``, ``_two_axis_verdict``, ``Verdict``) so the graph and the
plain-Python function always agree - the graph just makes the control flow an
artefact you can draw.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import StateGraph, END

from src.orchestrator import (Verdict, _enf_state, _baseline_p, _two_axis_verdict,
                              ENF_MODALITIES)


class OrchState(TypedDict, total=False):
    results: list          # input DetectorResult list
    reasons: list
    enf_genuine: list      # ENF channels supporting a real recording
    enf_tamper: list       # ENF channels showing structural manipulation
    bp: object             # fused baseline p_genuine, or None
    verdict: Verdict       # set by the fuse node


def assess_enf(state: OrchState) -> dict:
    """Node 1 - Axis A: classify each ENF channel for recording authenticity."""
    reasons, enf_genuine, enf_tamper = [], [], []
    for r in state["results"]:
        if r.modality not in ENF_MODALITIES or not r.ok:
            continue
        s = _enf_state(r)
        if s == "genuine":
            enf_genuine.append(r)
            reasons.append(f"{r.modality}: natural ENF present (conf {r.confidence:.2f}) -> real recording")
        elif s == "tamper":
            enf_tamper.append(r)
            reasons.append(f"{r.modality}: ENF present but '{r.label}' (conf {r.confidence:.2f}) -> manipulated")
        else:
            reasons.append(f"{r.modality}: no recoverable ENF (uninformative)")
    return {"reasons": reasons, "enf_genuine": enf_genuine, "enf_tamper": enf_tamper}


def assess_baselines(state: OrchState) -> dict:
    """Node 2 - Axis B: fuse the non-ENF baselines into one p_genuine."""
    reasons = list(state["reasons"])
    baselines = [r for r in state["results"] if r.modality not in ENF_MODALITIES and r.ok]
    bp = _baseline_p(baselines, reasons=reasons)
    return {"reasons": reasons, "bp": bp}


def fuse(state: OrchState) -> dict:
    """Node 3 - apply the shared two-axis fusion rules -> verdict."""
    return {"verdict": _two_axis_verdict(state["enf_genuine"], state["enf_tamper"],
                                         state.get("bp"), state["reasons"], state["results"])}


def build_orchestrator_graph():
    """Compile the orchestrator state-graph (call once, reuse)."""
    g = StateGraph(OrchState)
    g.add_node("assess_enf", assess_enf)
    g.add_node("assess_baselines", assess_baselines)
    g.add_node("fuse", fuse)
    g.set_entry_point("assess_enf")
    g.add_edge("assess_enf", "assess_baselines")
    g.add_edge("assess_baselines", "fuse")
    g.add_edge("fuse", END)
    return g.compile()


def decide_graph(results, app=None) -> Verdict:
    """Run the LangGraph orchestrator on a DetectorResult list -> Verdict."""
    app = app or build_orchestrator_graph()
    return app.invoke({"results": results})["verdict"]
