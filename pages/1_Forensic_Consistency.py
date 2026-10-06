"""Forensic consistency page.

Answers a different question from the main page. Instead of "is this authentic?"
it asks whether the ENF evidence is consistent with what the analyst claims about
the recording, and it commits to what it expects to find BEFORE it measures.
"""
from __future__ import annotations

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.consistency import (Claim, predict, assess, match_reference, LIGHTING,
                             DISTANCE, SCENE, MIN_FPS, MIN_PRESENCE_SECONDS)

st.set_page_config(page_title="Forensic consistency", page_icon="⚖️", layout="wide")

VERDICT_STYLE = {
    "consistent": ("✅", "#1B7F4B"),
    "consistent, weakly predicted": ("🟡", "#B8860B"),
    "inconsistent": ("🔴", "#B3452C"),
    "uninformative": ("⬜", "#6B6B6B"),
    "cannot assess": ("⬜", "#6B6B6B"),
}


def probe(path):
    """Frame rate and duration, without decoding the whole file."""
    import cv2
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS)
    n = c.get(cv2.CAP_PROP_FRAME_COUNT)
    c.release()
    return float(fps or 0), float(n / fps) if fps else 0.0


@st.cache_resource(show_spinner=False)
def load_optical_detector():
    """The trained optical ENF detector, the same model the main page uses."""
    from src.detectors import OpticalENF
    return OpticalENF()


@st.cache_data(show_spinner=False)
def measure(path, dur):
    """Run the trained detector, and the raw survey line alongside it for context.

    Presence is decided by the detector, not by a hand-set drift threshold. The
    survey figures are reported only to explain the verdict.
    """
    from src.enf_survey import optical_enf
    det = load_optical_detector()
    try:
        r = det(path, max_seconds=dur)
    except Exception as exc:
        r = None
        st.warning(f"the trained detector could not run: {exc}")
    survey = optical_enf(path, dur=dur)
    return r, survey


st.title("⚖️ Forensic consistency")
st.caption(
    "The main page asks whether a recording is authentic. This page asks a narrower "
    "and more answerable question: is the ENF evidence consistent with what is being "
    "claimed about the recording? It states what it expects to find before it measures, "
    "so that absence of a signal counts as evidence only where the stated conditions "
    "predicted a signal."
)

with st.expander("How this differs from the main analysis", expanded=False):
    st.markdown(
        f"""
Optical ENF is recoverable only under conditions that can be checked in advance:

* a frame rate of at least **{MIN_FPS:.0f} fps**, below which the flicker aliases;
* a frame rate **not harmonically related** to the flicker, since a whole multiple of
  the frame rate falls inside the measurement band and would be read as a grid
  signature (Vatansever, Dirik and Memon, 2019);
* at least **{MIN_PRESENCE_SECONDS:.0f} seconds** for a presence test
  (Vatansever, Dirik and Memon, 2017);
* mains lighting that actually encodes the fluctuation. Incandescent and halogen
  lamps encode it well, fluorescent less so, and LED weakly or not at all, with all
  sources degrading with distance and scene complexity (Ngharamike, 2025).

Because those conditions are stated first, a null result is interpretable. If the
claim predicted a strong signal and none is found, that is a contradiction. If the
claim predicted nothing, a null result says nothing either way, and this page will
say so rather than implying doubt.
"""
    )

# ---------------------------------------------------------------- the recording
st.subheader("1. The recording")

handover = st.session_state.get("shared_video_path")
if handover and os.path.exists(handover):
    st.success(f"Using the clip analysed on the main page: **{os.path.basename(handover)}**")
    if st.button("Use a different clip"):
        st.session_state.pop("shared_video_path", None)
        st.session_state.pop("cons_pred", None)
        st.session_state.pop("cons_meas", None)
        st.rerun()
    path = handover
else:
    up = st.file_uploader("Browse for a video clip",
                          type=["mp4", "mov", "avi", "mkv", "webm"], key="cons_upload")
    st.caption("Uploads are capped at 200 MB. For longer recordings, paste the file "
               "path below instead and press Enter.")
    typed = st.text_input("or paste a path to a video file on this machine",
                          key="cons_path")
    path = None
    if up is not None:
        import tempfile
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.getbuffer()); tmp.close()
        path = tmp.name
        st.caption(f"Loaded **{up.name}**")
    elif typed:
        path = typed

if not path or not os.path.exists(path):
    st.info("Browse for a clip, or paste a path, to begin.")
    st.stop()

fps, dur = probe(path)
c1, c2, c3 = st.columns(3)
c1.metric("Frame rate", f"{fps:.2f} fps")
c2.metric("Duration", f"{dur:.0f} s")
c3.metric("File", os.path.basename(path)[:26])

# -------------------------------------------------------------------- the claim
# Display label -> region key understood by _GRID_HZ. Dual-grid countries are
# marked so the analyst knows a mismatch can never be claimed there.
REGIONS = {
    "Not stated": None,
    "United Kingdom": "UK", "Ireland": "IRELAND", "France": "FRANCE",
    "Germany": "GERMANY", "Spain": "SPAIN", "Italy": "ITALY", "China": "CHINA",
    "Australia": "AUSTRALIA", "New Zealand": "NEWZEALAND", "India": "INDIA",
    "Russia": "RUSSIA", "South Africa": "SOUTHAFRICA", "UAE": "UAE", "Egypt": "EGYPT",
    "United States": "USA", "Canada": "CANADA", "Mexico": "MEXICO", "Taiwan": "TAIWAN",
    "South Korea": "SOUTHKOREA", "Philippines": "PHILIPPINES", "Colombia": "COLOMBIA",
    "Japan (dual grid)": "JAPAN", "Brazil (dual grid)": "BRAZIL",
    "Saudi Arabia (dual grid)": "SAUDIARABIA",
}
# Device -> whether it uses a rolling shutter (needed for the row-signal optical route).
DEVICES = {
    "Not stated": None,
    "Smartphone (rolling shutter)": "phone",
    "Webcam (often global shutter)": "webcam",
    "DSLR / mirrorless": "dslr",
    "Camcorder": "camcorder",
    "Other / unknown": "other",
}
LIGHT_LABEL = {
    "incandescent": "Incandescent", "halogen": "Halogen",
    "fluorescent": "Fluorescent tube", "cfl": "Compact fluorescent (CFL)",
    "led": "LED", "led_dc": "LED, DC-driven (no flicker)",
    "daylight": "Daylight / outdoor", "unknown": "Unknown",
}

st.subheader("2. The claim")
st.caption("What is asserted about this recording, and what it is claimed to be. The "
           "analysis is judged against this, so it is fixed before the clip is measured.")

claimed_as = st.radio(
    "This recording is claimed to be:",
    ["Not stated", "A genuine recording", "AI-generated / synthetic"],
    horizontal=True,
    help="Frames the final reading. A suspect calling a real clip fake, or a fake clip "
         "real, is exactly what this checks.")

a, b = st.columns(2)
with a:
    region_label = st.selectbox("Claimed location (country)", list(REGIONS),
                                help="Sets the expected grid standard. Dual-grid "
                                     "countries are never flagged for a mismatch.")
    region = REGIONS[region_label]
    indoor = st.radio("Setting", ["Indoor", "Outdoor"], horizontal=True) == "Indoor"
    device_label = st.selectbox("Claimed recording device", list(DEVICES),
                                help="A rolling-shutter sensor (most phones) allows the "
                                     "row-signal optical route; a global-shutter webcam "
                                     "gives only the weaker frame-sampled alias.")
    device = DEVICES[device_label]
with b:
    lighting = st.selectbox("Lighting", list(LIGHTING),
                            index=list(LIGHTING).index("unknown"),
                            format_func=lambda k: LIGHT_LABEL.get(k, k.title()))
    distance = st.selectbox("Distance from the light source", list(DISTANCE),
                            index=list(DISTANCE).index("unknown"),
                            format_func=str.title)
    scene = st.selectbox("Scene content", list(SCENE),
                         index=list(SCENE).index("unknown"), format_func=str.title)

claim = Claim(region=region, indoor=indoor, lighting=lighting,
              distance=distance, scene=scene, device=device)

# grid reference supplied up front, matched later once a grid is recovered
with st.expander("Grid reference for timestamp authentication (optional, supplied now)"):
    st.caption("The strongest test. Supply the mains-frequency reference covering the "
               "claimed recording time; it is matched after the clip is measured. A "
               "frame-rate artefact cannot track a real grid, so a match is something "
               "neither the confound nor a generator can manufacture.")
    ref_up = st.file_uploader("Browse for the grid reference (.wav)", type=["wav"],
                              key="cons_ref_upload")
    ref_typed = st.text_input("or paste a path to the reference (.wav), then press Enter",
                              key="cons_ref")
    if ref_up is not None:
        import tempfile
        _t = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        _t.write(ref_up.getbuffer()); _t.close()
        st.session_state["cons_ref_path"] = _t.name
        st.caption(f"Loaded **{ref_up.name}**")
    elif ref_typed:
        st.session_state["cons_ref_path"] = ref_typed
    if st.session_state.get("cons_ref_path"):
        st.caption(f"Reference set: {os.path.basename(st.session_state['cons_ref_path'])}")

# --------------------------------------------------------------- the prediction
st.subheader("3. What the claim predicts")
if st.button("Commit to a prediction", type="primary"):
    st.session_state["cons_pred"] = predict(claim, fps, dur)
    st.session_state.pop("cons_meas", None)   # a new prediction invalidates any result

pred = st.session_state.get("cons_pred")
if pred is None:
    st.info("Commit to a prediction before measuring. The order is deliberate: the "
            "analysis states what it expects to find before it looks.")
    st.stop()

lab = {"strong": "🟢 a strong signal", "moderate": "🟢 a moderate signal",
       "weak": "🟡 a weak signal at best", "none": "⬜ no signal"}
st.markdown(f"### Expected: {lab[pred.expected]}")
for r in pred.reasons:
    st.markdown(f"- {r}")
for bl in pred.blockers:
    st.warning(bl)
st.markdown(
    f"**Grid identification:** {'available' if pred.grid_assessable else 'unavailable'} "
    f"· **Presence test:** {'available' if pred.presence_assessable else 'unavailable'} "
    f"· **Uncontaminated bands:** {', '.join(f'{g} Hz' for g in sorted(pred.clean_bands)) or 'none'}"
)

# -------------------------------------------------------------- the measurement
st.subheader("4. The measurement")
seconds = st.slider("Seconds of footage to analyse", 20, 300,
                    int(min(150, max(20, dur))), step=10,
                    help="Both the trained detector and the signal-processing front end read "
                         "exactly this much footage. Longer is more reliable but slower, and "
                         "decoding dominates the runtime.")
if st.button("Measure the recording"):
    with st.spinner(f"Decoding and analysing {seconds} s ..."):
        st.session_state["cons_meas"] = measure(path, float(seconds))

if "cons_meas" not in st.session_state:
    st.info("The prediction above is now fixed. Run the measurement to test it.")
    st.stop()

det_res, survey = st.session_state["cons_meas"]
found, measured_grid = None, None

if det_res is None or not getattr(det_res, "ok", False):
    note = ""
    if det_res is not None:
        note = (det_res.probs or {}).get("note", "")
    st.error("The optical channel could not run. " + (note or
             f"{fps:.2f} fps is below the {MIN_FPS:.0f} fps minimum."))
else:
    # Presence comes from the trained detector, which is anchored on held-out real
    # recordings, rather than from a threshold chosen here.
    found = det_res.present >= 0.5
    measured_grid = survey["grid"] if survey else None
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Optical signature present", f"{det_res.present:.0%}")
    m2.metric("Optical class", (det_res.label or "n/a").replace("_", " ").title())
    m3.metric("Recovered grid", f"{measured_grid} Hz" if measured_grid else "n/a")
    drift = (survey or {}).get("drift")
    m4.metric("Line drift", f"{drift:.4f} Hz" if drift == drift else "n/a")
    R = (survey or {}).get("R")
    if R is not None and measured_grid:
        minor = R if measured_grid == 60 else (1.0 - R)     # energy fraction in the OTHER band
        tag = (" — comb-dominated: the reading rests on a single frame-comb tooth"
               if minor < 0.05 else "")
        st.caption(f"Band ratio R = {R:.3f}: the {100 if measured_grid == 60 else 120} Hz band "
                   f"holds {minor:.1%} of the two-band energy{tag}.")
    st.caption(
        f"Presence is the trained detector's own estimate ({det_res.present:.0%}, "
        f"confidence {det_res.confidence:.0%}); the grid and drift figures come from "
        "the signal-processing front end and are shown to explain the verdict. This page "
        "reads the optical (rolling-shutter flicker) channel only."
    )
    if not found:
        st.caption("The detector does not find a coherent ENF signature in this recording.")

# ------------------------------------------------------------------ the verdict
claimed_grid = None
if claim.region:
    from src.baselines import _GRID_HZ
    claimed_grid = _GRID_HZ.get(claim.region.upper().replace(" ", ""))

verdict, why = assess(pred, found, measured_grid, claimed_grid, R=(survey or {}).get("R"))
icon, colour = VERDICT_STYLE.get(verdict, ("⬜", "#6B6B6B"))

st.subheader("5. Verdict")
st.markdown(
    f"<div style='border-left:6px solid {colour};padding:0.6rem 1rem;background:#00000008'>"
    f"<h3 style='margin:0'>{icon} {verdict.title()}</h3>"
    f"<p style='margin:0.4rem 0 0'>{why}</p></div>",
    unsafe_allow_html=True,
)

# Read the verdict against what the recording is claimed to be.
if claimed_as != "Not stated":
    interp = None
    if claimed_as == "A genuine recording":
        if verdict == "consistent":
            interp = ("The ENF evidence is consistent with a genuine recording made under "
                      "the stated conditions, so a claim that this footage is fabricated is "
                      "not supported by the recording physics.")
        elif verdict == "inconsistent":
            interp = ("The ENF evidence contradicts a genuine recording made under the "
                      "stated conditions.")
        else:
            interp = ("The recording cannot be assessed on this channel, so it neither "
                      "supports nor refutes the claim of a genuine recording.")
    else:  # claimed synthetic
        if verdict in ("consistent", "inconsistent") and found:
            interp = ("A coherent ENF signature was recovered, which wholly synthetic "
                      "content does not normally carry, so the claim of synthesis is not "
                      "supported by the recording evidence.")
        else:
            interp = ("No assessable ENF signature was found, which is consistent with "
                      "synthetic content but is equally consistent with genuine footage "
                      "lacking recoverable flicker, so the claim is neither supported nor "
                      "refuted here.")
    st.info(interp, icon="\U0001F9ED")

st.caption(
    "This assessment concerns the consistency of the recording with its claim. It is "
    "not a statement that the content is synthetic or genuine. A mistaken claim, a "
    "re-encode, or lighting that carries no flicker would each produce the same result."
)

# ------------------------------------------------- optional: match a grid reference
st.subheader("6. Grid-reference authentication")
ref = st.session_state.get("cons_ref_path")
if not ref:
    st.caption("No reference supplied. Add one in step 2 to enable timestamp "
               "authentication, the strongest available test.")
elif True:
    if not os.path.exists(ref):
        st.error("Reference file not found.")
    elif measured_grid is None:
        st.warning("No grid was recovered, so there is nothing to match.")
    else:
        if st.button("Match against the reference"):
            with st.spinner("Extracting and correlating ..."):
                st.session_state["cons_ref_r"] = match_reference(
                    path, ref, measured_grid, max_seconds=float(seconds))
        got = st.session_state.get("cons_ref_r")
        if got:
            r, n = got
            if r is None:
                st.error(f"Could not match: {n}")
            else:
                st.metric("Correlation with the grid reference", f"{r:.3f}",
                          help=f"over {n} samples")
                if r >= 0.5:
                    st.success(
                        f"The recovered trace tracks the grid record at r = {r:.3f}. "
                        "This is positive evidence that the recording was made on that "
                        "grid at that time, and it is not reproducible by a frame-rate "
                        "artefact or by a generator with no grid connection."
                    )
                elif r >= 0.2:
                    st.warning(
                        f"Weak agreement (r = {r:.3f}). Treat as inconclusive rather than "
                        "as either confirmation or contradiction."
                    )
                else:
                    st.error(
                        f"The recovered trace does not track the grid record (r = {r:.3f}). "
                        "If the stated conditions predicted a recoverable signal, this "
                        "contradicts the claimed time or place."
                    )
