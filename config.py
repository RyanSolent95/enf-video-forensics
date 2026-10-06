"""Central configuration: dataset paths and project constants.

Keeping every path in one place so the notebooks and modules never
hard-code locations. If the data moves, only this file changes.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Dataset root (data lives outside the project, on the local or external drive)
# Override with the ENF_DATA_ROOT environment variable, e.g. point it at the
# external drive: set ENF_DATA_ROOT=D:\Datasets
# ---------------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get("ENF_DATA_ROOT", r"C:\Dissertation_Datasets\Datasets"))

MAST_ROOT = DATA_ROOT / "MAST"
VOXCELEB2_ROOT = DATA_ROOT / "VoxCeleb2"
RAVDESS_ROOT = DATA_ROOT / "RAVDESS"
CHOI_REAL_ROOT = DATA_ROOT / "Images with real ENF traces and related dataset for ENF presence-classification test"
CHOI_SYNTH_ROOT = DATA_ROOT / "Images with synthetic ENF traces and related dataset for ENF presence-classification test"
ROLLING_SHUTTER_ROOT = DATA_ROOT / "rolling-shutter videos for ENF extraction"
FAKEAVCELEB_ROOT = DATA_ROOT / "FakeAVCeleb"
WHU_ROOT = DATA_ROOT / "ENF-WHU-Dataset" / "ENF-WHU-Dataset"   # nested; H0/H1/H1_ref/H1_ref_one_day

# ---------------------------------------------------------------------------
# Project output locations (inside the repo)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

# ---------------------------------------------------------------------------
# Signal constants
# ---------------------------------------------------------------------------
MAST_FS = 1000          # MAST recordings are 1 kHz
NOMINAL_FREQS = (50.0, 60.0)  # grid standards present in the data
DRIFT_BAND_HZ = 0.05    # approximate ENF drift band reported in the literature

# Reproducibility
RANDOM_SEED = 42
