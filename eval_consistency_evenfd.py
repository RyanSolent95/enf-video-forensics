"""Evaluate the forensic consistency pathway on the full EV-ENFD corpus.

Every EV-ENFD clip is a genuine recording on the Chinese 50 Hz grid. That known
ground truth lets the consistency verdict be scored two ways:

  * under a TRUE claim (China, indoor, the category's lighting), a correct system
    returns "consistent" or an honest "uninformative"/"cannot assess"; returning
    "inconsistent" would be a FALSE ACCUSATION of a genuine recording;

  * under a FALSE claim (the United States, 60 Hz), a correct system returns
    "inconsistent" whenever it recovered a clean 50 Hz signature.

The optical channel is decoded once per clip (capped, cached to JSON so the run
is resumable) and both claims are scored from that single measurement.
"""
from __future__ import annotations
import glob, json, os, sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.consistency import Claim, predict, assess
from src.baselines import _GRID_HZ

ROOT = "C:/Dissertation_Datasets/Datasets/EV-ENFD/EV-ENFD/"
CACHE = "outputs/consistency_evenfd_cache.json"
MAX_SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0

# per-category true conditions (indoor artificial light; extreme = degraded)
CONDS = {
    "Static Scenes":    dict(lighting="fluorescent", distance="near", scene="uniform"),
    "Dynamic Scenes":   dict(lighting="fluorescent", distance="mid",  scene="motion"),
    "Extreme Lighting": dict(lighting="fluorescent", distance="far",  scene="objects"),
}


def probe(p):
    c = cv2.VideoCapture(p); fps = c.get(cv2.CAP_PROP_FPS)
    n = c.get(cv2.CAP_PROP_FRAME_COUNT); c.release()
    return float(fps or 0), (float(n / fps) if fps else 0.0)


def measure(path, det, optical_enf):
    """Return (present: bool|None, grid: int|None, R: float|None). None present = could not run."""
    fps, dur = probe(path)
    if fps < 20:
        return None, None, None
    try:
        r = det(path, max_seconds=min(MAX_SECONDS, dur))
        if not r.ok:
            return None, None, None
        s = optical_enf(path, dur=min(MAX_SECONDS, dur))
        return (r.present >= 0.5), (s["grid"] if s else None), (s.get("R") if s else None)
    except Exception as exc:
        print(f"    measure error: {type(exc).__name__}: {exc}")
        return None, None, None


def main():
    from src.detectors import OpticalENF
    from src.enf_survey import optical_enf
    det = OpticalENF()

    clips = []
    for cat in CONDS:
        for f in sorted(glob.glob(f"{ROOT}{cat}/**/*.mp4", recursive=True)):
            clips.append((cat, f))
    print(f"{len(clips)} EV-ENFD clips; measuring at up to {MAX_SECONDS:.0f}s each\n", flush=True)

    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for i, (cat, f) in enumerate(clips, 1):
        if f in cache:
            continue
        fps, dur = probe(f)
        present, grid, R = measure(f, det, optical_enf)
        cache[f] = {"cat": cat, "fps": fps, "dur": dur, "present": present, "grid": grid, "R": R}
        json.dump(cache, open(CACHE, "w"), indent=0)
        print(f"  [{i:3d}/{len(clips)}] {cat[:8]:8s} {os.path.basename(f)[:26]:28s} "
              f"{fps:5.1f}fps {dur:4.0f}s -> present={present} grid={grid}", flush=True)

    # ---- score both claims from the cached measurements ----
    us_grid = _GRID_HZ["USA"]; cn_grid = _GRID_HZ["CHINA"]
    tallies = {"true": {}, "false": {}}
    for f, m in cache.items():
        cond = CONDS[m["cat"]]
        fps, dur, present, grid = m["fps"], m["dur"], m["present"], m["grid"]
        R = m.get("R")
        # TRUE claim: China
        pt = predict(Claim(region="CHINA", indoor=True, **cond), fps, dur)
        vt, _ = assess(pt, present, grid, cn_grid, R=R)
        tallies["true"][vt] = tallies["true"].get(vt, 0) + 1
        # FALSE claim: USA
        pf = predict(Claim(region="USA", indoor=True, **cond), fps, dur)
        vf, _ = assess(pf, present, grid, us_grid, R=R)
        tallies["false"][vf] = tallies["false"].get(vf, 0) + 1

    n = len(cache)
    print("\n" + "=" * 66)
    print(f"n = {n} clips  (all genuine, China 50 Hz)\n")
    tv = tallies["true"]
    print("TRUE claim (China) — verdict distribution:")
    for k in sorted(tv): print(f"   {k:22s} {tv[k]:3d}")
    fa = tv.get("inconsistent", 0)
    print(f"   -> FALSE-ACCUSATION rate (genuine wrongly 'inconsistent'): {fa}/{n} = {fa/n:.1%}")
    print()
    fv = tallies["false"]
    print("FALSE claim (USA, wrong grid) — verdict distribution:")
    for k in sorted(fv): print(f"   {k:22s} {fv[k]:3d}")
    caught = fv.get("inconsistent", 0)
    # of the clips that recovered a clean grid at all, how many were caught
    assessable = sum(1 for m in cache.values() if m["grid"] is not None and m["fps"] >= 20)
    print(f"   -> WRONG-GRID CATCH: {caught}/{n} overall; {caught}/{assessable} of clips "
          f"that recovered a grid")
    json.dump(tallies, open("outputs/consistency_evenfd_tallies.json", "w"), indent=1)
    print("\nwritten: outputs/consistency_evenfd_cache.json + _tallies.json")


if __name__ == "__main__":
    main()
