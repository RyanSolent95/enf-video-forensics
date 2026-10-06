# ENF Video Forensics

Code, trained detectors, and results for a two-paper study on **electric network
frequency (ENF) forensics for video** in the age of generative AI: a dual-channel
(audio hum + optical rolling-shutter flicker) authentication framework, and an
analysis of a **frame-rate confound** in single-clip optical ENF grid identification.

## Papers

This repository accompanies two papers by **Ryan Wyton and Bacha Rehman**
(Southampton Solent University):

- **Paper A: framework.** *An Agentic ENF Framework for Forensic Video
  Authentication Against Generative AI.* In preparation for *IEEE Transactions on
  Information Forensics and Security* (TIFS). arXiv: _to appear_.
- **Paper B: letter.** *Frame Rate, Not the Grid: A Confound in Single-Clip
  Optical ENF Video Forensics.* Submitted to *IEEE Signal Processing Letters*
  (SPL). Preprint: `arXiv:XXXX.XXXXX` _(to be added)_.

> The arXiv IDs and submission status above are placeholders; they are filled in
> once the preprints are live.

## What's here

```
.
├── config.py                      Dataset paths and signal constants (one place)
├── environment.yml                Environment specification
├── REPRODUCE.md                   Full reproduction guide (start here to run anything)
├── RESULTS.md                     Every headline number, and the file that produces it
├── ENF_Video_Authentication.py    Streamlit demonstration app
├── pages/                         Second app page: forensic consistency and results
├── src/                           Pipeline engine: extraction, detectors, orchestrator
├── notebooks/                     Numbered notebooks: build, calibrate, evaluate
├── outputs/                       Trained detectors and the result tables behind the papers
├── confound_*.py                  Frame-rate confound analysis (Paper B)
├── pilot_comb.py, pilot_analyze.py  Comb-aware detector (Paper B mitigation)
└── train.py, train_optical.py, tune_optical.py   Training and tuning
```

Large, derived, or environment-specific files (the 2.6 GB decode cache, raw audio
captures, regenerable figures, caches) are excluded via `.gitignore`; they rebuild
from the source videos on first run.

## Environment

Python 3.11 with the scientific stack (NumPy, SciPy, pandas, Matplotlib,
scikit-learn), plus PyAV for decoding, PyTorch/torchaudio/torchvision for the
detectors, librosa, headless OpenCV, Streamlit for the app, and LangGraph for the
orchestrator. See `environment.yml` and the notes in **REPRODUCE.md**.

## Reproducing the results

See **[REPRODUCE.md](REPRODUCE.md)** for setup and run instructions. **[RESULTS.md](RESULTS.md)**
lists each headline number from the two papers next to the script or notebook that
produces it, so results can be checked without re-running the long experiments.

## Data

The datasets are **not** included: they are large and several are licence
restricted. Paths are resolved through `config.py` (`DATA_ROOT`), which can be
overridden with the `ENF_DATA_ROOT` environment variable. Sources:

| Dataset | Role | Source |
|---|---|---|
| MAST (SP Cup 2016) | drift-model fit; audio-ENF anchor | IEEE DataPort |
| VoxCeleb2 | hum-free audio carrier | official site / Kaggle |
| RAVDESS | optical injection carrier | Zenodo |
| Choi rolling-shutter | optical round-trip ground truth | IEEE DataPort (10.21227/ch9h-s046) |
| ENF-WHU | audio authentication reference | GitHub (ghua-ac) |
| EV-ENFD | optical authentication | public (Xu et al., CVPR 2023) |
| MITFLD | genuine lecture footage | Hugging Face (robotwang/MITFLD) |
| MAVOS-DD | ensemble calibration / frozen test | Hugging Face |
| FakeAVCeleb | out-of-distribution face-swaps | on request |
| VBench-2.0 | cross-generator survey; synthetic class | Hugging Face |
| UK Parliament | genuine 50 Hz footage | parliamentlive.tv |

Each dataset remains under its own licence and is not redistributed here.

## Citation

```bibtex
@article{wyton2026framerate,
  title   = {Frame Rate, Not the Grid: A Confound in Single-Clip Optical ENF Video Forensics},
  author  = {Wyton, Ryan and Rehman, Bacha},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}

@article{wyton2026agentic,
  title   = {An Agentic ENF Framework for Forensic Video Authentication Against Generative AI},
  author  = {Wyton, Ryan and Rehman, Bacha},
  year    = {2026},
  note    = {In preparation}
}
```

## License

The **code** in this repository is released under the Apache License 2.0 (see
[LICENSE](LICENSE)). The **trained model weights** in `outputs/` are provided for
research use. The **datasets** are not included and remain under their own licences.
