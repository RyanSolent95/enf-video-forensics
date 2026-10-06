"""Extended cross-generator ENF survey (notebook 18b).

Scans MANY clips per source for optical rolling-shutter ENF (flicker prominence
at 100/120 Hz + line drift/coherence), with a resumable JSON cache, to test at
scale whether each modern AI video generator reproduces optical ENF - the nb18
discovery, now with distributions rather than n~6 point checks.

Source groups below; the notebook chooses N per source. Reuses the nb18 engine
(`optical_enf` / `audio_enf`) unchanged.
"""
import os, glob, json, time
import numpy as np

import config
from src.enf_survey import optical_enf, audio_enf

CACHE = config.OUTPUTS / "nb18b_cache"

# (name, glob pattern under DATA_ROOT, modality, kind)
GENERATORS = [
    ("CogVideo",      "Forensic_Video_Pool/CogVideo/**/*.mp4",     "video", "aigen"),
    ("HunyuanVideo",  "Forensic_Video_Pool/HunyuanVideo/**/*.mp4", "video", "aigen"),
    ("Kling",         "Forensic_Video_Pool/Kling/**/*.mp4",        "video", "aigen"),
    ("Sora",          "Forensic_Video_Pool/Sora/**/*.mp4",         "video", "aigen"),
    ("StepVideo",     "Forensic_Video_Pool/StepVideo/**/*.mp4",    "video", "aigen"),
    ("Veo3",          "Forensic_Video_Pool/Veo3/**/*.mp4",         "both",  "aigen"),
]
REALS = [
    ("RAVDESS",        "RAVDESS/**/01-*.mp4",             "video", "real"),
    ("realai-real",    "realai-video-dataset/real/*.mp4", "video", "real"),
    ("CombinedDS-real","CombinedDataset/Real/*.mp4",      "both",  "real"),
    ("SDFVD-real",     "SDFVD/videos_real/*.mp4",         "video", "real"),
]
FAKES = [
    ("realai-ai",      "realai-video-dataset/ai/*.mp4",   "video", "aigen"),
    ("CombinedDS-fake","CombinedDataset/Fake/*.mp4",      "both",  "faceswap"),
    ("SDFVD-fake",     "SDFVD/videos_fake/*.mp4",         "video", "faceswap"),
]


def list_paths(pattern, n, seed=0):
    """First n of a reproducibly-shuffled path list (so the sample spans
    categories, not just the first folder). Shuffling the FULL list then taking
    a prefix gives the superset property: the n=4 sample is a subset of n=100,
    so the resumable cache is reused efficiently when N is increased."""
    paths = sorted(p for p in glob.glob(str(config.DATA_ROOT / pattern), recursive=True)
                   if ".cache" not in p)
    if seed is not None:
        np.random.default_rng(seed).shuffle(paths)
    return paths[:n]


def scan_source(name, pattern, modality, kind, n=100, dur=10, resume=True, verbose=True):
    """Scan up to n clips of one source; cache to outputs/nb18b_cache/{name}.json
    (resumable). Returns the cache dict keyed by clip relpath."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cpath = CACHE / f"{name}.json"
    rec = json.load(open(cpath)) if (resume and cpath.exists()) else {}
    paths = list_paths(pattern, n)
    t0 = time.time()
    for i, p in enumerate(paths):
        key = os.path.relpath(p, str(config.DATA_ROOT))
        if key in rec:
            continue
        r = {"kind": kind}
        try:
            if modality in ("video", "both"):
                r["optical"] = optical_enf(p, dur=dur)
            if modality in ("audio", "both"):
                r["audio"] = audio_enf(p, dur=dur)
            r["ok"] = True
        except Exception as e:
            r["ok"] = False; r["err"] = str(e)[:120]
        rec[key] = r
        if verbose and (i + 1) % 20 == 0:
            json.dump(rec, open(cpath, "w"))
            print(f"  {name}: {i+1}/{len(paths)}  ({(i+1)/(time.time()-t0):.1f}/s)", flush=True)
    json.dump(rec, open(cpath, "w"))
    return rec


def scan_all(groups, n=100, dur=10, resume=True):
    out = {}
    for (name, pat, mod, kind) in groups:
        print(f"== {name} ({kind}) ==", flush=True)
        out[name] = scan_source(name, pat, mod, kind, n=n, dur=dur, resume=resume)
    return out


def to_rows(scanned):
    """Flatten cache dicts -> list of row-dicts (for pandas)."""
    rows = []
    for name, recs in scanned.items():
        for key, r in recs.items():
            o = (r or {}).get("optical") or {}
            a = (r or {}).get("audio") or {}
            rows.append(dict(
                source=name, kind=r.get("kind"), clip=key, ok=r.get("ok", False),
                opt_prom=o.get("prom"), opt_grid=o.get("grid"),
                opt_drift=o.get("drift"), opt_n=o.get("n"),
                aud_prom=a.get("prom"), aud_grid=a.get("grid"), aud_drift=a.get("drift")))
    return rows
