"""Helpers for the ensemble calibration / evaluation (notebook 16).

The detectors are slow (the optical ENF channel decodes a row matrix per clip), so
this module runs the full detector set over a list of clips **once** and caches
each clip's scores to disk as JSON (resumable - already-scored clips/detectors are
skipped). The notebook then loads the cache and does the (fast) calibration and
analysis, so it re-runs instantly and survives interruptions.

Roles of the data (notebook 16):
  * CombinedDataset, split **by language** (val = English+German, test = Arabic+Hindi)
    so calibration and the frozen test never share a speaker/source.
  * label convention: 1 = real / genuine, 0 = fake.
"""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np

import config

COMBINED_ROOT = config.DATA_ROOT / "CombinedDataset"
LANGS = ("arabic", "english", "german", "hindi")
VAL_LANGS = ("english", "german")
TEST_LANGS = ("arabic", "hindi")

# FakeAVCeleb (notebook 17): the untouched, out-of-distribution final benchmark.
# Four category folders; RealVideo-RealAudio is the only genuine one.
FAV_ROOT = config.FAKEAVCELEB_ROOT / "FakeAVCeleb_v1.2"
FAV_GENUINE = "RealVideo-RealAudio"
FAV_FAKE = ("FakeVideo-FakeAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio")


def combined_clips(langs, n_per_lang: int, seed: int = 0):
    """Balanced ``(path, label)`` list from CombinedDataset for ``langs``
    (label 1 = real, 0 = fake; ``n_per_lang`` clips per language per class)."""
    rng = np.random.default_rng(seed)
    out = []
    for sub, lab in (("Real", 1), ("Fake", 0)):
        for lang in langs:
            files = sorted(glob.glob(str(COMBINED_ROOT / sub / f"{lang}_*.mp4")))
            rng.shuffle(files)
            out += [(f, lab) for f in files[:n_per_lang]]
    return out


def score_clips(clips, detectors: dict, cache_path, verbose: bool = True, key_fn=None) -> dict:
    """Run each detector on each clip, caching per-clip results to ``cache_path``
    (JSON, resumable). ``detectors`` maps name -> callable(video) -> DetectorResult.

    ``key_fn(path)`` names each clip in the cache. It defaults to the basename, which
    is unique for CombinedDataset; pass a path-preserving key (e.g. the relative path)
    when basenames repeat across folders, as they do in FakeAVCeleb.

    Returns ``{key: {'label': int, <det>: {p_genuine, confidence, present,
    label, ok}, ...}}``."""
    key_fn = key_fn or os.path.basename
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for i, (path, lab) in enumerate(clips):
        rec = cache.setdefault(key_fn(path), {"label": int(lab)})
        changed = False
        for name, det in detectors.items():
            if name in rec:
                continue
            t0 = time.time()
            try:
                r = det(path)
                rec[name] = dict(p_genuine=float(r.p_genuine), confidence=float(r.confidence),
                                 present=float(r.present), label=str(r.label), ok=bool(r.ok),
                                 secs=round(time.time() - t0, 3))
            except Exception as e:                       # a detector failing on one clip must not stop the run
                rec[name] = dict(error=str(e)[:150], ok=False, p_genuine=0.5,
                                 confidence=0.0, present=0.0, label="?", secs=round(time.time() - t0, 3))
            changed = True
        if changed:
            cache_path.write_text(json.dumps(cache))
        if verbose and (i + 1) % 5 == 0:
            print(f"  scored {i + 1}/{len(clips)}", flush=True)
    return cache


def to_results(rec: dict, modalities):
    """Rebuild a ``DetectorResult`` list from a cached record, for ``orchestrator.decide``."""
    from src.detectors import DetectorResult
    out = []
    for m in modalities:
        d = rec.get(m)
        if d is not None:
            out.append(DetectorResult(m, d["p_genuine"], d["confidence"],
                                      d["present"], d["label"], ok=d["ok"]))
    return out


def scores_array(cache: dict, modality: str):
    """Return ``(p_genuine, labels)`` arrays for one detector over a cache (ok-only),
    for ROC/AUC. ``labels`` is 1=real, 0=fake."""
    p, y = [], []
    for rec in cache.values():
        d = rec.get(modality)
        if d is not None and d.get("ok", False):
            p.append(d["p_genuine"]); y.append(rec["label"])
    return np.array(p), np.array(y)


# ---------------------------------------------------------------------------
# FakeAVCeleb (notebook 17)
# ---------------------------------------------------------------------------
def fakeavceleb_clips(n_per_category: int, seed: int = 0):
    """Balanced ``(path, label)`` list from FakeAVCeleb (label 1 = real, 0 = fake):
    ``n_per_category`` clips from the genuine folder (RealVideo-RealAudio) and from
    EACH of the three fake-combination folders (so n real vs 3n fake)."""
    rng = np.random.default_rng(seed)
    out = []
    for cat, lab in [(FAV_GENUINE, 1)] + [(c, 0) for c in FAV_FAKE]:
        files = sorted(glob.glob(str(FAV_ROOT / cat / "**" / "*.mp4"), recursive=True))
        rng.shuffle(files)
        out += [(f, lab) for f in files[:n_per_category]]
    return out


def fav_category(path) -> str:
    """Which FakeAVCeleb category folder a clip came from (for per-category recall)."""
    s = str(path)
    for c in (FAV_GENUINE, *FAV_FAKE):
        if c in s:
            return c
    return "?"


def calibrate_from_val(val_cache: dict, modalities,
                       baselines=("spatial", "rppg", "lipsync", "metadata"),
                       far_cap: float = 0.10):
    """Replicate notebook 16's forensic calibration on a validation cache, so a
    frozen test (nb17) can reuse the *same* weights and threshold without ever
    calibrating on the test data.

    Weight per baseline = ``2 * max(val ROC-AUC - 0.5, 0)`` (abstaining -> 0). The
    baseline decision threshold is swept and chosen to maximise fake-recall subject
    to a false-accusation cap (real graded fake) of ``far_cap``. Returns
    ``(weights, threshold, sweep)``."""
    from sklearn.metrics import roc_auc_score
    from src.orchestrator import decide

    weights = {}
    for m in baselines:
        p, y = scores_array(val_cache, m)
        if len(p) == 0 or len(set(y.tolist())) < 2 or p.std() == 0:
            weights[m] = 0.0
            continue
        weights[m] = float(round(max(roc_auc_score(y, p) - 0.5, 0.0) * 2, 2))

    ts = np.round(np.arange(0.30, 0.66, 0.02), 2)
    far, recall = [], []
    for t in ts:
        rt = rf = ft = fh = 0
        for rec in val_cache.values():
            lab = decide(to_results(rec, modalities), weights=weights,
                         baseline_fake_thr=float(t), baseline_genuine_thr=float(t)).label
            if rec["label"] == 1:
                rt += 1; rf += (lab == "fake")
            else:
                ft += 1; fh += (lab == "fake")
        far.append(rf / max(rt, 1)); recall.append(fh / max(ft, 1))
    far, recall = np.array(far), np.array(recall)
    ok = far <= far_cap
    best_i = int(np.argmax(np.where(ok, recall, -1.0))) if ok.any() else int(np.argmin(far))
    return weights, float(ts[best_i]), {"thr": ts, "far": far, "recall": recall, "best_i": best_i}


# ---------------------------------------------------------------------------
# Mixed realistic corpus for the H2 study (notebook 17)
# ---------------------------------------------------------------------------
# A leakage-safe mix that spans the real deployment cases, so the agentic routing
# can be compared against a flat averaging ensemble where it actually matters:
#   * real  = held-out CombinedDataset test languages (Arabic+Hindi, never used in
#             calibration) + realai-real. NB: NOT Choi/MAST/RAVDESS - the ENF models
#             trained on those, so they would leak.
#   * ai    = fully text-to-video generated (Forensic Video Pool), where ENF often
#             (falsely) reads genuine and a flat average is dragged toward 'real'.
#   * swap  = FakeAVCeleb face-swaps (the promised benchmark), where the real scene
#             ENF is genuine but the face is fake.
FORENSIC_POOL = config.DATA_ROOT / "Forensic_Video_Pool"
REALAI = config.DATA_ROOT / "realai-video-dataset"
H2_AI_GENERATORS = ("Sora", "Kling", "HunyuanVideo", "StepVideo", "Veo3")   # all >= 20 fps


def mixed_h2_clips(n_per_group: int, seed: int = 0):
    """Balanced ``(path, label)`` list for the H2 study: ``n_per_group`` real, plus
    ``n_per_group`` AI-generated and ``n_per_group`` face-swap fakes (label 1 = real,
    0 = fake). All sources are unseen by both the ENF training and the nb16 calibration."""
    rng = np.random.default_rng(seed)

    def take(pattern, k, recursive=False):
        fs = sorted(glob.glob(pattern, recursive=recursive)); rng.shuffle(fs)
        return fs[:k]

    out = []
    # real: ~a third each from CombinedDataset-test, realai-real, and FakeAVCeleb genuine
    # (RealVideo-RealAudio), so FakeAVCeleb contributes both a real and a fake slice.
    third = max(1, n_per_group // 3)
    real = []
    cd = []
    for lang in TEST_LANGS:
        cd += take(str(COMBINED_ROOT / "Real" / f"{lang}_*.mp4"), third)
    rng.shuffle(cd); real += cd[:third]
    real += take(str(REALAI / "real" / "*.mp4"), third)
    real += take(str(FAV_ROOT / FAV_GENUINE / "**" / "*.mp4"), max(0, n_per_group - len(real)), recursive=True)
    rng.shuffle(real)
    out += [(f, 1) for f in real[:n_per_group]]
    # AI-generated fakes: spread across generators
    ai, per = [], max(1, n_per_group // len(H2_AI_GENERATORS))
    for g in H2_AI_GENERATORS:
        ai += take(str(FORENSIC_POOL / g / "**" / "*.mp4"), per, recursive=True)
    rng.shuffle(ai); out += [(f, 0) for f in ai[:n_per_group]]
    # face-swap fakes: FakeAVCeleb fake categories
    swap, per = [], max(1, n_per_group // len(FAV_FAKE))
    for c in FAV_FAKE:
        swap += take(str(FAV_ROOT / c / "**" / "*.mp4"), per, recursive=True)
    rng.shuffle(swap); out += [(f, 0) for f in swap[:n_per_group]]
    return out


def h2_source(path) -> str:
    """Group a mixed-corpus clip: 'real', 'ai' (text-to-video), or 'swap' (face-swap).
    FakeAVCeleb RealVideo-RealAudio is real; its other categories are face-swaps."""
    s = str(path)
    if "FakeAVCeleb" in s:
        return "real" if FAV_GENUINE in s else "swap"
    if "Forensic_Video_Pool" in s:
        return "ai"
    return "real"
