"""End-to-end check of the forensic consistency page's five demonstration cases.

Runs the same code path the Streamlit page uses, without the UI, so the demo can
be verified before it is presented. Any case whose verdict does not match the
expectation is reported as a failure.
"""
from __future__ import annotations
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.consistency import Claim, predict, assess
from src.baselines import _GRID_HZ

EV = "C:/Dissertation_Datasets/Datasets/EV-ENFD/EV-ENFD/"
VIVA = "../AE3 Viva/Viva Sample Vids/"
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0

CASES = [
    ("real clip, true China claim",
     EV + "Extreme Lighting/phone/VID_20221012_201434.mp4",
     Claim(region="CHINA", lighting="fluorescent", distance="near", scene="objects"),
     "consistent"),
    ("same clip, false USA claim",
     EV + "Extreme Lighting/phone/VID_20221012_201434.mp4",
     Claim(region="USA", lighting="fluorescent", distance="near", scene="objects"),
     "inconsistent"),
    ("5 s generated clip",
     VIVA + "01_synthetic_fake_sora.mp4",
     Claim(region="CHINA", lighting="fluorescent", distance="near", scene="objects"),
     "cannot assess"),
    ("Parliament, 25 fps on a 50 Hz grid",
     "C:/Dissertation_Datasets/Datasets/Parliament & ENF Data/"
     "House_of_Lords_25_06_26_15_00_00.mp4",
     Claim(region="UK", lighting="fluorescent", distance="mid", scene="objects"),
     "cannot assess"),
    ("15 fps real clip, below the envelope",
     EV + "Dynamic Scenes/phone/VID_20221011_200948.mp4",
     Claim(region="CHINA", lighting="fluorescent", distance="near", scene="objects"),
     "cannot assess"),
]


def probe(path):
    import cv2
    c = cv2.VideoCapture(path); fps = c.get(cv2.CAP_PROP_FPS)
    n = c.get(cv2.CAP_PROP_FRAME_COUNT); c.release()
    return float(fps or 0), (float(n / fps) if fps else 0.0)


def main():
    from src.detectors import OpticalENF
    from src.enf_survey import optical_enf
    det = OpticalENF()
    fails = 0
    for name, path, claim, expect in CASES:
        if not os.path.exists(path):
            print(f"  SKIP  {name:38s} file not found"); continue
        fps, dur = probe(path)
        pred = predict(claim, fps, dur)
        found = measured = None
        if fps >= 20.0:   # the detector is meaningless below the envelope
            try:
                r = det(path, max_seconds=min(SECONDS, dur))
                if r.ok:
                    found = r.present >= 0.5
                    s = optical_enf(path, dur=min(SECONDS, dur))
                    measured = s["grid"] if s else None
            except Exception as exc:
                print(f"        detector error: {type(exc).__name__}: {exc}")
        claimed = _GRID_HZ.get((claim.region or "").upper().replace(" ", ""))
        verdict, why = assess(pred, found, measured, claimed)
        ok = verdict == expect
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:38s} {fps:6.2f} fps {dur:6.0f} s  "
              f"expect={pred.expected:8s} -> {verdict}")
        if not ok:
            print(f"        wanted '{expect}'  ::  {why[:100]}")
    print(f"\n{len(CASES) - fails}/{len(CASES)} cases as expected")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
