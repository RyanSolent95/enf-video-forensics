"""Streamlit H2 demo: ENF-based forensic authentication of video.

This app wraps the system I built in this project behind a single upload-and-run
interface. It runs every detection pathway on an uploaded clip, then fuses them
with the two-axis orchestrator (``src.orchestrator.decide``) and shows a
transparent, per-pathway credibility rating rather than one opaque score.

The two axes, and how to read them:
  * Axis A, recording authenticity (ENF). A genuine, drifting mains signature
    (audio hum, optical light flicker) means the scene was recorded near a real
    power grid. Its presence is strong evidence of a real recording; its absence
    is weak (most modern media has no recoverable ENF). The grid-match channel
    goes further: it checks whether the recovered ENF matches a real grid
    reference at a claimed time, which is the only rigorous ENF test.
  * Axis B, content and face (baselines). Spatial artefacts, pulse (rPPG),
    lip-sync and metadata judge whether the face or content was manipulated.

The key fusion rule: a real recording can still carry a manipulated face, so a
confident baseline-fake overrides a genuine scene-ENF. A polished face-swap on
genuine footage is the acknowledged hard case, and the per-pathway view surfaces
that honestly.

Run from the project root in the ``base`` environment:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
import tempfile
from pathlib import Path

import streamlit as st

# Make sure the project root is importable no matter where Streamlit is launched
# from, so ``import config`` and ``from src... import`` always resolve.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors import DetectorResult          # noqa: E402
from src.orchestrator import (                      # noqa: E402
    decide, Verdict,
    BASELINE_FAKE_THR, BASELINE_GENUINE_THR, PRESENT_THR, CONF_THR,
)
from src.baselines import _GRID_HZ                  # noqa: E402


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="ENF Video Authentication", page_icon="🔎", layout="wide")

AXIS_A = "Axis A · Recording authenticity (ENF)"
AXIS_B = "Axis B · Content / face (baselines)"

# Display metadata per pathway: (friendly name, axis, one-line description).
PATHWAY_INFO = {
    "audio":     ("Audio ENF",            AXIS_A, "Mains hum (ENF) recovered from the audio track and classified."),
    "optical":   ("Optical ENF",          AXIS_A, "Rolling-shutter light flicker (ENF) recovered from the video and classified."),
    "gridmatch": ("Grid-match authentication", AXIS_A, "Matches the recovered ENF against a grid-frequency reference at the claimed time."),
    "spatial":   ("Spatial (deepfake detector)", AXIS_B, "Frame-level AI-image artefacts (CommunityForensics ViT)."),
    "rppg":      ("rPPG (biological pulse)", AXIS_B, "Blood-volume pulse in facial skin colour, scored against the clip's own shuffled null."),
    "lipsync":   ("Lip-sync",             AXIS_B, "Mouth-motion vs audio-envelope correspondence, scored against a misaligned null."),
    "metadata":  ("Metadata / provenance", AXIS_B, "Capture metadata plus ENF region-consistency against a claimed region."),
}


# Pretty display names for region keys that .title() would mangle (acronyms and
# multi-word regions, e.g. UK, US, South Korea). Others fall back to .title().
_REGION_PRETTY = {
    "UK": "UK", "US": "US", "USA": "USA", "EU": "EU", "UAE": "UAE",
    "SOUTHKOREA": "South Korea", "NEWZEALAND": "New Zealand",
    "SAUDIARABIA": "Saudi Arabia", "SOUTHAFRICA": "South Africa",
}


def _pretty_region(key):
    if not key or key == "(not specified)":
        return key or ""
    return _REGION_PRETTY.get(key, key.title())


# ---------------------------------------------------------------------------
# Cached detector loaders (models load once, on first use, not at page boot)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_audio_enf():
    from src.detectors import AudioENF
    return AudioENF()


@st.cache_resource(show_spinner=False)
def load_optical_enf():
    from src.detectors import OpticalENF
    return OpticalENF()


@st.cache_resource(show_spinner=False)
def load_spatial():
    from src.baselines import SpatialDetector
    return SpatialDetector()


@st.cache_resource(show_spinner=False)
def load_rppg():
    from src.baselines import RPPGDetector
    return RPPGDetector()


@st.cache_resource(show_spinner=False)
def load_lipsync():
    from src.baselines import LipSyncDetector
    return LipSyncDetector()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _err_result(modality: str, msg: str) -> DetectorResult:
    """A uniform 'this pathway could not run' result, kept out of the fusion."""
    return DetectorResult(modality, 0.5, 0.0, present=0.0, label="not run",
                          probs={"note": msg}, ok=False)


def run_pathway(modality: str, loader, video_path: str, **kwargs) -> DetectorResult:
    """Build (cached) and run one detector, converting any failure into an
    ok=False result so a single bad pathway never breaks the whole analysis."""
    try:
        det = loader() if loader is not None else None
    except Exception as exc:                       # model download / load failure
        return _err_result(modality, f"could not load detector: {exc}")
    try:
        if det is None:                            # detectors built fresh per run
            return kwargs["build"](video_path)
        return det(video_path)
    except Exception as exc:
        return _err_result(modality, f"error during analysis: {exc}")


def score_colour(score: float) -> str:
    if score >= 0.6:
        return "#1a7f37"      # green
    if score <= 0.4:
        return "#b42318"      # red
    return "#9a6700"          # amber


def render_pathway_card(modality: str, r: DetectorResult, secs: float):
    name, _, desc = PATHWAY_INFO.get(modality, (modality, "", ""))
    with st.container(border=True):
        st.markdown(f"**{name}**")
        st.caption(desc)
        if not r.ok:
            st.warning(f"Did not run: {r.probs.get('note', r.label)}")
            st.caption(f"{secs:.1f}s")
            return
        c1, c2, c3 = st.columns(3)
        if modality in ("audio", "optical"):
            # Recording authenticity is the genuine-recording set the orchestrator
            # fuses on, {genuine, cross_regional}: a real ENF on the other grid is a
            # real recording, not a forgery. The class label below still carries the
            # wrong-grid detail for the provenance check.
            auth = float(r.probs.get("genuine", 0.0)) + float(r.probs.get("cross_regional", 0.0))
            c1.metric("Genuine recording", f"{auth * 100:.0f}%",
                      help="P(genuine) + P(cross-regional). A real recording on the "
                           "opposite grid standard is still a genuine recording; the "
                           "grid mismatch is reported by the provenance check, not here.")
        else:
            c1.metric("P(genuine)", f"{r.p_genuine * 100:.0f}%")
        c2.metric("Confidence", f"{r.confidence * 100:.0f}%")
        # 'present' means different things per pathway; label it honestly.
        if modality in ("audio", "optical"):
            c3.metric("Signal present", f"{r.present * 100:.0f}%")
        elif modality in ("rppg", "lipsync"):
            c3.metric("Face frames", f"{r.present * 100:.0f}%")
        else:
            c3.metric("Applicable", "yes" if r.present else "no")
        st.write(f"Class: **{r.label}**  ·  {secs:.1f}s")
        # Compact, pathway-specific detail line.
        p = r.probs
        if modality in ("audio", "optical"):
            top = sorted(((k, v) for k, v in p.items() if isinstance(v, (int, float))),
                         key=lambda kv: kv[1], reverse=True)[:3]
            st.caption("  ·  ".join(f"{k} {v:.2f}" for k, v in top))
        elif modality == "rppg":
            st.caption(f"HR {p.get('hr_bpm', '?')} bpm  ·  pulse SNR excess {p.get('snr_excess_db', '?')} dB")
        elif modality == "lipsync":
            st.caption(f"A/V corr {p.get('av_corr', '?')}  ·  excess {p.get('corr_excess', '?')}  ·  offset {p.get('sync_offset_s', '?')} s")
        elif modality == "metadata":
            st.caption(p.get("notes", ""))
        elif modality == "spatial":
            st.caption(f"P(fake) {p.get('fake', 0):.2f} averaged over sampled frames")
        elif modality == "gridmatch":
            match = p.get("match")
            if isinstance(match, (int, float)):
                st.caption(f"match {match:.2f}  ·  harmonic {p.get('harmonic', '?')}  ·  "
                           f"prominence {p.get('prominence', 0):.0f}")
            else:
                st.caption("no coherent ENF in the clip to match (abstained)")


def render_axis(axis_title: str, rows):
    st.markdown(f"##### {axis_title}")
    if not rows:
        st.caption("No pathways selected for this axis.")
        return
    cols = st.columns(min(len(rows), 3))
    for i, (modality, r, secs) in enumerate(rows):
        with cols[i % len(cols)]:
            render_pathway_card(modality, r, secs)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
def _reset_calibration():
    """Put the two fusion sliders back to the module defaults (nb16 values)."""
    st.session_state["fake_thr"] = float(BASELINE_FAKE_THR)
    st.session_state["genuine_thr"] = float(BASELINE_GENUINE_THR)


with st.sidebar:
    st.header("Pathways")
    st.caption("Choose which detectors to run. All six run by default.")
    use_audio = st.checkbox("Audio ENF", value=True)
    use_optical = st.checkbox("Optical ENF", value=True)
    use_spatial = st.checkbox("Spatial (deepfake detector)", value=True)
    use_rppg = st.checkbox("rPPG (pulse)", value=True)
    use_lipsync = st.checkbox("Lip-sync", value=True)
    use_metadata = st.checkbox("Metadata / provenance", value=True)

    st.divider()
    st.header("Claimed provenance")
    st.caption("Optional. A claimed region lets the metadata pathway check the "
               "recovered grid frequency (50 vs 60 Hz) for consistency, which is "
               "how a clip whose recovered grid is inconsistent with a claimed region is flagged, where that grid can be read at all.")
    # Hide alias spellings that duplicate a canonical entry (the detector table
    # keeps them for free-text matching, but the dropdown should show each once).
    _REGION_ALIASES = {"USA", "EUROPE", "KOREA"}   # duplicates of US / EU / SOUTHKOREA
    region_opts = ["(not specified)"] + [k for k in sorted(_GRID_HZ) if k not in _REGION_ALIASES]
    claimed_region = st.selectbox("Claimed region", region_opts, index=0,
                                  format_func=_pretty_region)
    claimed_region = None if claimed_region == "(not specified)" else claimed_region

    st.divider()
    with st.expander("Advanced · grid-match authentication"):
        st.caption("Upload a grid-frequency reference (a mains carrier .wav, e.g. a "
                   "NESO/WHU reference) to enable timestamp authentication. The ENF "
                   "pathway earns high confidence only when it can match a reference, "
                   "and low confidence for bare presence.")
        ref_file = st.file_uploader("Grid reference (.wav)", type=["wav"], key="ref")
        claimed_time_s = st.number_input(
            "Claimed start offset into the reference (seconds)", min_value=0,
            value=0, step=1,
            help="Index into the reference where the clip claims to start. "
                 "Leave 0 with no reference to skip. With a reference, this does a "
                 "claimed-time verify; clear it to do a blind timestamp search.")
        use_claimed_time = st.checkbox("Use claimed start time (verify)", value=True)

    st.divider()
    with st.expander("Advanced · fusion calibration"):
        st.caption(
            f"Two-axis baseline thresholds (defaults: fake {float(BASELINE_FAKE_THR):.2f}, "
            f"genuine {float(BASELINE_GENUINE_THR):.2f}). The fused baseline P(genuine) is "
            "read as: below the fake threshold means content manipulated (fake); at or above "
            "the genuine threshold means authentic content (genuine); in between is left "
            "undecided. Notebook 16 calibrates these on a validation split, so leave them at "
            "the defaults unless you are exploring.")
        fake_thr = st.slider("Baseline fake threshold", 0.0, 1.0, float(BASELINE_FAKE_THR), 0.01,
                             key="fake_thr", help=f"Default {float(BASELINE_FAKE_THR):.2f}.")
        genuine_thr = st.slider("Baseline genuine threshold", 0.0, 1.0,
                                float(BASELINE_GENUINE_THR), 0.01, key="genuine_thr",
                                help=f"Default {float(BASELINE_GENUINE_THR):.2f}.")
        st.button("Reset to defaults", on_click=_reset_calibration, use_container_width=True)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🔎 ENF Video Authentication")
st.markdown(
    "A forensic authentication demo for AI-generated and manipulated video. "
    "Every pathway runs on the clip, then a two-axis agentic orchestrator fuses "
    "them. **ENF certifies the recording; the visual baselines certify the face.**"
)

with st.expander("How to use this app (Help)", expanded=False):
    st.markdown(
        "**What it is.** A forensic tool that estimates whether a video is a genuine "
        "recording or AI-generated or manipulated, by combining a physical signal (the "
        "Electric Network Frequency, ENF, left by mains power) with a set of content "
        "detectors.\n\n"
        "**How it works.** It runs several detectors on two axes. Axis A (ENF, from the "
        "audio hum and the optical light flicker) judges whether the scene was really "
        "recorded near a power grid. Axis B (spatial, pulse, lip-sync, metadata) judges "
        "whether the face or content was manipulated. A two-axis orchestrator fuses them "
        "and reports a per-pathway credibility view.\n\n"
        "**How to use it.**\n"
        "1. Upload a video clip below (mp4, mov, avi, mkv, or webm). Short, well-lit clips "
        "work best.\n"
        "2. Optional: in the sidebar, set a **claimed region** to check the recovered grid "
        "frequency (50 vs 60 Hz) against where the clip claims to be from.\n"
        "3. Optional (advanced): upload a **grid reference** .wav to authenticate the clip's "
        "ENF against a real grid at a claimed time.\n"
        "4. Press **Analyse** and wait about 30 to 45 seconds while the pathways run.\n"
        "5. Read the **overall verdict**, then the **per-pathway cards** grouped by axis, and "
        "the reasons.\n"
        "6. Open the **Results and Metrics** page (left sidebar) for the evidence behind the "
        "method."
    )

with st.expander("How to read this, and scope", expanded=False):
    st.markdown(
        "- **Axis A (ENF)** answers *was this scene recorded near a real power grid?* "
        "A coherent, drifting ENF is strong evidence of a real recording and rules "
        "out full text-to-video synthesis. Absence is weak: most web and studio media "
        "carries no recoverable ENF.\n"
        "- **Grid-match** is the rigorous ENF test: it matches the recovered ENF to a "
        "real grid reference at a claimed time. I confirmed this on referenced data "
        "(WHU audio, E-ENF optical); without a reference, clip-alone ENF presence is "
        "not by itself proof.\n"
        "- **Axis B (baselines)** answers *was the face or content manipulated?* A "
        "confident baseline-fake overrides a genuine scene-ENF, which fixes the "
        "face-swap false positive.\n"
        "- **Known hard case:** a polished face-swap on genuine footage keeps the real "
        "recording's ENF and only weakly disturbs the content cues on compressed video. "
        "The per-pathway view is meant to surface that rather than hide it behind one "
        "number.\n"
        "- **The discovery:** modern text-to-video AI reproduces optical flicker, so its "
        "presence alone does not separate AI from real. The grid frequency read from a single "
        "short clip is fixed by the frame rate, not the mains supply, so it is not a reliable "
        "region cue on its own; the Forensic Consistency page states when the reading can be trusted."
    )


# ---------------------------------------------------------------------------
# Upload + run
# ---------------------------------------------------------------------------
uploaded = st.file_uploader("Upload a video clip", type=["mp4", "mov", "avi", "mkv", "webm"])
st.caption("Uploads are capped at 200 MB. For longer recordings, paste the file path "
           "below instead and press Enter, which reads it from disk with no size limit.")
typed_path = st.text_input("or paste a path to a video file on this machine",
                           key="main_path")

source_path = None
if uploaded is None and typed_path:
    if os.path.exists(typed_path):
        source_path = typed_path
        st.caption(f"Using **{os.path.basename(typed_path)}** from disk.")
    else:
        st.error("No file at that path.")

have_clip = uploaded is not None or source_path is not None
col_run, col_hint = st.columns([1, 3])
run = col_run.button("Analyse", type="primary", disabled=not have_clip, use_container_width=True)
col_hint.caption("Short, well-lit clips work best. A full run of all pathways is "
                 "typically ~30s per clip on this machine.")

if uploaded is not None:
    st.video(uploaded)
elif source_path:
    try:
        st.video(source_path)
    except Exception:
        pass


def analyse(video_bytes: bytes | None, suffix: str, existing_path: str | None = None):
    """Run the selected pathways and fuse.

    An upload is written to a temp file; a path already on disk is used in place,
    which avoids holding a large recording in memory.
    """
    if existing_path:
        path = existing_path
    else:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(video_bytes)
        tmp.close()
        path = tmp.name
    # Hand the clip to the Forensic Consistency page so it does not need re-uploading.
    st.session_state["shared_video_path"] = path

    # Build the run plan from the sidebar selection.
    plan = []
    if use_audio:
        plan.append(("audio", load_audio_enf, {}))
    if use_optical:
        gate = _optical_gate(path)
        if gate is None:
            plan.append(("optical", load_optical_enf, {}))
        else:
            plan.append(("optical", None, {"build": lambda p, m=gate: _err_result("optical", m)}))
    if use_spatial:
        plan.append(("spatial", load_spatial, {}))
    if use_rppg:
        plan.append(("rppg", load_rppg, {}))
    if use_lipsync:
        plan.append(("lipsync", load_lipsync, {}))
    if use_metadata:
        plan.append(("metadata", None,
                     {"build": lambda p: _metadata_result(p, claimed_region)}))
    # Optional grid-match, only when a reference was supplied.
    if ref_file is not None:
        plan.append(("gridmatch", None,
                     {"build": lambda p: _gridmatch_result(p, ref_file,
                                                            claimed_time_s, use_claimed_time)}))

    results, timings = [], {}
    with st.status("Running forensic pathways...", expanded=True) as status:
        for modality, loader, kw in plan:
            name = PATHWAY_INFO[modality][0]
            st.write(f"Running {name} ...")
            t0 = time.time()
            r = run_pathway(modality, loader, path, **kw)
            dt = time.time() - t0
            results.append(r)
            timings[modality] = dt
            flag = "ok" if r.ok else "skipped"
            st.write(f"    {name}: {r.label} (p_genuine {r.p_genuine:.2f}, {flag}) in {dt:.1f}s")
        st.write("Fusing pathways (two-axis)...")
        verdict = decide(results, baseline_fake_thr=fake_thr, baseline_genuine_thr=genuine_thr)
        status.update(label="Analysis complete", state="complete", expanded=False)

    try:
        os.unlink(path)
    except OSError:
        pass
    return results, timings, verdict


def _metadata_result(path, region):
    from src.baselines import MetadataDetector
    return MetadataDetector(claimed_region=region)(path)


def _optical_gate(video_path):
    """Return a reason to refuse the optical channel, or None to proceed.

    Optical ENF is only interpretable on a recording whose frame rate and length
    permit it. Without this check the detector reads the frame-rate comb and
    reports a confident class for a clip that carries no assessable mains signal,
    which is the confound described in Chapter 4. The conditions are shared with
    the Forensic Consistency page rather than restated here.
    """
    import cv2
    from src.consistency import MIN_FPS, degenerate_frame_rate

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    dur = frames / fps if fps else 0.0

    if fps and fps < MIN_FPS:
        return (f"frame rate {fps:.2f} fps is below the {MIN_FPS:.0f} fps minimum, so the "
                "flicker aliases below its true frequency and cannot be recovered")

    hits = []
    for grid in (50, 60):
        deg, k, h = degenerate_frame_rate(fps, grid)
        if deg:
            hits.append(f"{k} x {fps:.2f} = {h:.1f} Hz sits in the {grid} Hz band")
    if len(hits) == 2:
        return ("both measurement bands are contaminated by the frame rate on this "
                "recording (" + "; ".join(hits) + "), so no grid frequency can be read")
    # Chapter 5 sets roughly 20 to 30 s as the footage needed for the slow drift to
    # resolve. Below that the trace is noise regardless of which band is clean.
    if dur and dur < 20.0:
        return (f"the clip is {dur:.0f} s, below the roughly 20 s needed for the grid drift "
                "to resolve, so no trace can be read")
    return None


def _gridmatch_result(path, ref_upload, claimed_time_s, use_claimed_time):
    """Build a GridMatchDetector from an uploaded reference wav and run it."""
    from src.grid_match import GridMatchDetector, extract_ref_enf
    ref_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    ref_tmp.write(ref_upload.getvalue())
    ref_tmp.close()
    try:
        ref_enf = extract_ref_enf(ref_tmp.name)          # 1 Hz reference trace
    finally:
        try:
            os.unlink(ref_tmp.name)
        except OSError:
            pass
    offset = int(claimed_time_s) if use_claimed_time else None
    return GridMatchDetector(ref_enf, claimed_offset=offset)(path)


# ---------------------------------------------------------------------------
# Trigger + render
# ---------------------------------------------------------------------------
if run and have_clip:
    if source_path:
        st.session_state["analysis"] = analyse(None, "", existing_path=source_path)
    else:
        suffix = Path(uploaded.name).suffix or ".mp4"
        st.session_state["analysis"] = analyse(uploaded.getvalue(), suffix)
    st.session_state["analysis_name"] = (os.path.basename(source_path) if source_path
                                         else uploaded.name)
    st.session_state["analysis_region"] = claimed_region

if "analysis" in st.session_state:
    results, timings, verdict = st.session_state["analysis"]

    st.divider()
    st.subheader("Overall assessment")
    _region_txt = st.session_state.get("analysis_region")
    _region_line = f" Claimed region: {_pretty_region(_region_txt)}." if _region_txt else " No claimed region."
    st.caption(f"Clip: {st.session_state.get('analysis_name', '')}.{_region_line} This fuses the "
               "pathways below; the per-pathway view is the real story.")

    label = verdict.label
    if label == "genuine":
        st.success(f"### Genuine  ·  credibility {verdict.score * 100:.0f}%")
    elif label == "fake":
        st.error(f"### Fake / manipulated  ·  credibility {verdict.score * 100:.0f}%")
    else:
        st.warning(f"### Inconclusive  ·  credibility {verdict.score * 100:.0f}%")

    # Region-consistency callout: make explicit what a claimed region contributed,
    # so the 50-vs-60 Hz grid check is not buried in the metadata card below.
    _region = st.session_state.get("analysis_region")
    _meta = next((r for r in results if r.modality == "metadata" and r.ok), None)
    _expected = _GRID_HZ.get(_region) if _region else None
    _grid = _meta.probs.get("detected_grid_hz") if _meta else None
    if _region and _expected is not None:
        if _grid and _grid != _expected:
            st.warning(f"Region check: the detected {_grid} Hz grid is inconsistent with the "
                       f"claimed region {_pretty_region(_region)} ({_expected} Hz). This provenance "
                       "mismatch is the main driver of the verdict above.")
        elif _grid == _expected:
            st.info(f"Region check: the detected {_grid} Hz grid is consistent with the claimed "
                    f"region {_pretty_region(_region)} ({_expected} Hz).")
        else:
            st.caption(f"Region check: no coherent grid frequency was recoverable to test against "
                       f"the claimed region {_pretty_region(_region)}.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Verdict confidence", f"{verdict.confidence * 100:.0f}%")
    m2.metric("Credibility score", f"{verdict.score * 100:.0f}%",
              help="1.0 = genuine, 0.0 = fake, 0.5 = unsure.")
    _decider = {"enf": "ENF", "baselines": "Baselines"}.get(verdict.decided_by, "—")
    m3.metric("Decided by", _decider,
              help="Which axis produced the verdict: ENF (recording authenticity) or the content baselines. — = inconclusive.")
    st.progress(float(min(max(verdict.score, 0.0), 1.0)))

    st.markdown("**Why:**")
    _notes = {r.modality: r.probs.get("notes", "") for r in results}
    for reason in verdict.reasons:
        st.markdown(f"- {reason}")
        _mod = reason.split(":", 1)[0].strip()
        if _notes.get(_mod):
            st.caption(f"&nbsp;&nbsp;&nbsp;&nbsp;↳ {_notes[_mod]}")

    st.divider()
    st.subheader("Per-pathway credibility")

    by_mod = {r.modality: r for r in results}
    axis_a = [(m, by_mod[m], timings.get(m, 0.0))
              for m in ("audio", "optical", "gridmatch") if m in by_mod]
    axis_b = [(m, by_mod[m], timings.get(m, 0.0))
              for m in ("spatial", "rppg", "lipsync", "metadata") if m in by_mod]
    render_axis(AXIS_A, axis_a)
    st.write("")
    render_axis(AXIS_B, axis_b)

    with st.expander("Raw detector outputs"):
        st.json({r.modality: {"p_genuine": r.p_genuine, "confidence": r.confidence,
                              "present": r.present, "label": r.label, "ok": r.ok,
                              "probs": r.probs} for r in results})

st.divider()
st.info(
    "**Examining a specific claim?** The Forensic Consistency page asks whether the ENF "
    "evidence is consistent with a stated location, time and lighting, and commits to what "
    "it expects to find before it measures. Absence of a signal counts as evidence there "
    "only where the stated conditions predicted a signal."
)
try:
    st.page_link("pages/1_Forensic_Consistency.py",
                 label="Open the Forensic Consistency page 🟩")
except Exception:
    st.caption("Open **Forensic Consistency** from the sidebar.")

st.caption("COM726 MSc dissertation · Forensic Detection of AI-Generated Video: An "
           "ENF-Based Agentic Approach. ENF authenticates the recording; the visual "
           "baselines certify the face; the orchestrator fuses both on two axes.")
