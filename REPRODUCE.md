# Reproduction Guide

**Forensic Detection of AI-Generated Video: An ENF-Based Agentic Approach**
Ryan Wyton, Southampton Solent University.

This document explains what this repository contains and how to run
it. This repository accompanies the two papers as supporting code for the
methodology and results; it does not need to
be run to use the results.

## What this artefact contains

```
ENF_Detection/
  config.py              Central dataset paths and signal constants
  environment.yml        Base scientific environment specification
  REPRODUCE.md           This guide
  ENF_Video_Authentication.py   Streamlit demonstration interface (the artefact)
  run_streamlit.bat      Launcher for the demonstration app
  pages/                 Second page of the app (results and metrics)
  src/                   Reusable modules (the pipeline engine)
  notebooks/             27 notebooks: exploration, validation, and evaluation
  outputs/               Trained models, generated figures, and result tables
  train.py, train_optical.py, tune_optical.py   Training and tuning scripts
  record_enf.py, analyze_enf.py, audio_enf_rescan.py   ENF capture utilities
```

The two trained detectors are included at `outputs/enf_audio_detector_best.pt`
and `outputs/enf_optical_detector_best.pt`. All figures cited in the
dissertation are in `outputs/figures/`.

## Data

The datasets are not part of this artefact. They are large, several are licence
restricted (IEEE DataPort, academic request), and they belong to their original
providers. On my machine they live outside the project at
`C:\Dissertation_Datasets\Datasets`, and every path is resolved through
`config.py`. To reproduce a notebook, I set `DATA_ROOT` in `config.py` to the
location of the datasets and the rest of the paths follow. The datasets and
their roles are listed in the papers (MAST, VoxCeleb2, RAVDESS, the Choi
rolling-shutter set, ENF-WHU, EV-ENFD, CombinedDataset, FakeAVCeleb, and the
generator pools).

## The decode cache is excluded, and regenerates on its own

The `cache/` folder is excluded from this repository. It held roughly 2.6 GB of
decoded clips and rolling-shutter row matrices saved as NumPy arrays. That
content is derived data: it is produced automatically from the source videos the
first time a notebook runs, and it is rebuilt from the datasets whenever it is
missing. Excluding it keeps the repository small without affecting reproducibility,
because nothing in the cache is an original result. The trained models and all
figures, which are not regenerable in a short time, are kept.

## Environment

The project runs on Python 3.11 with the standard scientific stack: NumPy, SciPy,
pandas, Matplotlib, and scikit-learn. On top of that it uses PyAV for video and
audio decoding (chosen so the pipeline does not depend on a separate FFmpeg
install), PyTorch with torchaudio and torchvision for the detector, librosa for
audio feature helpers, a headless build of OpenCV for the face region in the
biological baseline, and Streamlit for the demonstration app. The agentic
orchestrator uses LangGraph, and the tuning study uses Optuna. `environment.yml`
captures the core packages; the remaining ones were added by `pip` during the
later phases (PyAV, PyTorch built for the local CUDA version, opencv-python-
headless, transformers, timm, streamlit, langgraph, and optuna).

## Running the demonstration app

From the project root:

```bash
streamlit run ENF_Video_Authentication.py
```

or double-click `run_streamlit.bat` on Windows. The app accepts a video upload,
an optional claimed region, and an optional grid-reference audio file. It runs
the selected pathways, fuses them through the two-axis orchestrator in
`src/orchestrator.py`, and shows a per-pathway credibility breakdown rather than
a single opaque score. A full run over every pathway takes roughly 30 to 45
seconds per clip on my machine.

## Reproducing the notebooks

The notebooks are numbered in the order they were built and should be read in
that order. Notebooks 01 and 02 calibrate the drift model from the MAST grid
recordings. Notebooks 03 to 07 cover the audio channel, 08 to 12b the optical
channel, 13 the orchestrator, 14 the tuning and calibration, 15 to 16 the
baseline detectors and the ensemble, 17 the ensemble efficiency study, 18 and
18b the cross-generator survey, 19 and 20 the two authentication chapters, 21 the
statistical analysis behind every reported figure, 22 the frame-rate confound
(which revisits and withdraws the earlier grid-fingerprint claim and sets out what
survives it), and 23 the forensic-consistency evaluation on the EV-ENFD corpus.
Each notebook writes its figures to `outputs/figures/`. Where a notebook scores
a large set of clips, it caches results under `outputs/` and is resumable, so a
run can be stopped and restarted.

Notebook 21 has a review switch. With `LOAD_CACHED = True`, its default, it
replays the saved statistics from `outputs/statistical_summary.csv` rather than
repeating the roughly seventy-minute scan, so it reads end to end in seconds;
setting it to `False` recomputes everything from scratch.

## A note on the environment specification

The `environment.yml` in this artefact names the original environment used at
the start of the project. During the later phases I moved to the base Anaconda
environment because it carried a working linear-algebra backend and the CUDA
build of PyTorch. To run the project I select that interpreter in VS Code and
launch the app and scripts from it.
