"""Second page: Results and Metrics.

The evidence layer behind the live demo. It gathers the headline numbers and the
figures I generated across the notebooks into one place, so the whole case can be
read at a glance: the two ENF channels working on real data (H1), the discovery
that modern AI reproduces optical flicker at real-comparable prominence, the two
authentication pillars, and the honest forensic result of the full ensemble.

This page only displays figures that already exist in ``outputs/figures``; any that
are missing are skipped, so it never breaks if a notebook has not been re-run.
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Results and Metrics", page_icon="📊", layout="wide")

FIG = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def show(name: str, caption: str):
    """Display a figure if it exists, otherwise note it quietly."""
    path = FIG / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"({name} not found; re-run its notebook to generate it)")


st.title("📊 Results and Metrics")
st.markdown(
    "The evidence behind the demo. The ENF channels are validated on real recordings "
    "(H1); the full content-cue ensemble has limited discriminative power on compressed, "
    "out-of-distribution deepfakes, where compression and generator shift erode the subtle "
    "pixel and physiological cues it relies on, and that gap is what motivates the "
    "authentication contribution."
)

tabs = st.tabs([
    "Headline", "ENF channels (H1)", "The discovery",
    "Authentication", "Ensemble & orchestrator", "Baselines & Limitations",
])

# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("ENF detector, held-out real recordings (H1)")
    c = st.columns(3)
    c[0].metric("Audio ENF, held-out MAST", "93% genuine", help="Synthetic-to-real gap closed 0 to 62 to 93%.")
    c[1].metric("Optical ENF, held-out Choi", "100% genuine", help="After the jitter data-fix and Optuna retrain.")
    c[2].metric("Audio synthetic eval", "~99% acc", help="Macro-F1 0.993, AUC-ROC 0.9995 on the frozen synthetic set.")

    st.subheader("Authentication (the rigorous ENF test)")
    c = st.columns(3)
    c[0].metric("Audio grid-match (WHU)", "AUC 1.00", help="Genuine 0.90 vs false-timestamp 0.06 vs no-ENF 0.04.")
    c[1].metric("Blind timestamp recovery", "~1 s / 24 h", help="Strong recording located to the second across a 24 h reference.")
    c[2].metric("Cross-modal (E-ENF)", "0.80", help="A real video's optical ENF agrees with its own audio ENF, reference-free.")

    st.subheader("Full ensemble, frozen out-of-distribution test (the motivating gap)")
    c = st.columns(3)
    c[0].metric("Accuracy (Arabic+Hindi)", "0.55")
    c[1].metric("False-accusation rate", "0.07", help="Under a forensic objective that caps false accusations at 10%.")
    c[2].metric("Fake recall", "0.16", help="Face-swaps keep the real scene ENF and only weakly disturb content cues on compressed video.")
    st.info(
        "Read together: ENF authenticates the recording and works on real ENF, but a "
        "content-cue ensemble cannot reliably catch these deepfakes without false "
        "accusations. That is the honest finding that reframed the contribution from "
        "detection to authentication."
    )

# ---------------------------------------------------------------------------
# ENF channels (H1)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown(
        "A single `extract_enf(harmonic=2)` and one `ENFDetector` serve both channels: "
        "audio mains hum and optical light flicker both sit at twice the grid frequency. "
        "The optical front-end needs a blanking-aware rolling-shutter reconstruction to "
        "recover the true signal rather than a scene artefact."
    )
    a, b = st.columns(2)
    with a:
        show("optical_corr_bars.png",
             "Optical round-trip vs the simultaneous power reference: blanking-aware "
             "reconstruction reaches ~0.99 correlation, dirConcat does not.")
        show("optical_eval_confusion.png",
             "Optical detector on synthetic: structural fakes near 100%; all residual "
             "error is the benign genuine-to-flat pair.")
    with b:
        show("eval_confusion.png",
             "Audio detector on the frozen synthetic eval (six classes).")
        show("gridA_real_vs_synth.png",
             "Synthetic ENF drift, calibrated by an Ornstein-Uhlenbeck fit to real MAST "
             "grid data, against the real trace.")

# ---------------------------------------------------------------------------
# The discovery
# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown(
        "Scanned 1,072 clips across six text-to-video generators plus real and face-swap "
        "sources. **Modern AI reproduces optical flicker at real-comparable prominence, "
        "so presence alone does not separate AI from real.** The grid a single short clip appears "
        "to show does not rescue this, because it is fixed by the frame rate rather than the mains "
        "supply (Section 4.6); the rigorous test is whether a recovered trace matches an independent grid reference at a claimed time."
    )
    a, b = st.columns(2)
    with a:
        show("nb18b_prominence.png",
             "Optical flicker prominence: AI and real fully overlap. Presence is not a "
             "discriminator.")
        show("nb18b_spectrograms.png",
             "Narrowband spectrograms: a real 60 Hz clip and an AI 50 Hz clip both show a "
             "flicker line.")
    with b:
        show("nb18b_grid_fingerprint.png",
             "Per-source 50 vs 60 Hz breakdown that tracks the frame rate, not the region: 25 fps "
             "sources read 50 Hz and 24 or 30 fps sources read 60 Hz, real and generated alike (Section 4.6).")
        show("rolling_shutter_grid.png",
             "Row-by-frame view: AI clips reproduce the rolling-shutter banding, a CMOS "
             "hardware artefact they have no physical reason to contain.")

# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown(
        "Authentication reframes the ENF question, from whether a signal is present to whether "
        "it matches a real grid at the claimed time. That is the rigorous test of an ENF trace, "
        "and where this contribution is strongest."
    )
    st.markdown("**Audio (WHU benchmark)**")
    a, b, cc = st.columns(3)
    with a:
        show("nb19_extraction_coverage.png",
             "Hilbert instantaneous-frequency extraction lifts clean-ENF coverage well above "
             "STFT peak-picking.")
    with b:
        show("nb19_authentication.png",
             "Genuine (verify at the claimed time) vs false timestamp vs no-ENF: AUC 1.0.")
    with cc:
        show("nb19_timestamp_recovery.png",
             "Blind 24 h search locks a strong recording to the correct second.")
    st.markdown("**Optical (E-ENF), including the AI recreation**")
    a, b, cc = st.columns(3)
    with a:
        show("nb20_optical_match.png",
             "A real Wuhan video's optical ENF matched against its bundled hourly grid "
             "reference.")
    with b:
        show("nb20_crossmodal.png",
             "The same video's optical and audio ENF agree (0.80), reference-free.")
    with cc:
        show("nb20_ai_region.png",
             "Two AI recreations of the exact scene read 60 Hz at 24 fps, a frame-rate artefact that is "
             "not assessable as a grid; the real recording reads 50 Hz, correct for its location (Section 4.8).")

# ---------------------------------------------------------------------------
# Ensemble & orchestrator
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown(
        "The two-axis orchestrator fuses six detectors. Axis A (ENF) certifies the recording; "
        "Axis B (baselines) certifies the face. A confident baseline-fake overrides a genuine "
        "scene-ENF, which fixes the face-swap false positive. The ensemble was calibrated on a "
        "validation split under a forensic objective that minimises false accusations."
    )
    a, b = st.columns(2)
    with a:
        show("orchestrator_graph.png", "The agentic decision graph (LangGraph mirror of the "
             "plain-Python fusion).")
        show("nb16_baseline_roc.png", "Per-baseline ROC on the validation split. No single "
             "cue is strong, which is why fusion is justified.")
    with b:
        show("nb16_threshold_sweep.png", "Forensic threshold sweep: false-accusation rate and "
             "fake-recall vs the decision threshold, with the 10% cap marked.")
        show("nb16_test_confusion.png", "Frozen-test confusion (Arabic+Hindi): protects "
             "innocents at the cost of recall on these hard deepfakes.")

# ---------------------------------------------------------------------------
# Baselines & honest gaps
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown(
        "The visual baselines are self-referential: each scores its cue against the clip's own "
        "null, so presence is evidence and absence is uninformative."
    )
    a, b = st.columns(2)
    with a:
        show("rppg_pulse_demo.png", "rPPG: a real pulse stands out above the frame-shuffled null.")
    with b:
        show("lipsync_correspondence.png", "Lip-sync: mouth motion and audio envelope correspond "
             "above the misaligned null; a temporal shift collapses it.")
    st.subheader("Limitations")
    st.markdown(
        "- **Face-swap on real footage is the hard case.** It keeps the real recording's ENF, "
        "and content cues are near chance on compressed out-of-distribution video.\n"
        "- **Clip-alone audio ENF is unconfirmable without a reference.** A matched-null test "
        "showed the mean and the drift shape are both confounded at low SNR, so only "
        "reference-matching (MAST, WHU) is rigorous.\n"
        "- **Optical grid-match needs a non-degenerate frame rate.** When the frame harmonic "
        "sits on the grid-flicker frequency (25 fps on 50 Hz, 30 fps on 60 Hz), drift is "
        "unrecoverable.\n"
        "- **Video-to-video inherits the source ENF**, so the region tell targets text-to-video "
        "and image-to-video."
    )

st.divider()
st.caption("COM726 MSc dissertation, Forensic Detection of AI-Generated Video. Every figure and "
           "number here is a result from this project's own experiments: the ENF detectors on "
           "held-out real recordings, the cross-generator survey, and the authentication tests.")
