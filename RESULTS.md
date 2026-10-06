# Key results and where they come from

This file records the headline numbers reported in the two papers, each paired with the
script or data file that produces it, so a reader can check them without re-running the
long experiments. Raw per-clip data lives in `outputs/`; the consolidated statistics are
in `outputs/statistical_summary.csv`.

---

## Frame-rate confound (SPL letter)

### Survey
- **1,072 clips** assembled, **1,058 decoded**: `notebooks/18b_generator_scan.ipynb`.
- The flicker prominence does **not** separate genuine from generated video:
  **AUC 0.509, 95% CI [0.469, 0.549]** on the **804** clips with a measurable in-band line.
  Source: `outputs/statistical_summary.csv` (row "Flicker prominence separates real vs AI");
  `notebooks/21_statistical_analysis.ipynb`, `notebooks/23_frame_rate_confound.ipynb`.

### Recovered grid is fixed by the frame rate (Table II)
- StepVideo 25 fps **100%** read as 50 Hz; Kling 24 fps **0%**; Sora 30 fps **1%**;
  HunyuanVideo 24 fps **2%**; Veo 3 24 fps **5%** (4/86).
  Fisher exact, 25 fps vs each other generator: **p < 10^-40**.
  Source: `outputs/statistical_summary.csv` (grid-fingerprint rows).
- Deterministic across the focused survey: every clip at 24 / 23.98 / 29.97 / 30 fps -> 60 Hz,
  every clip at 25 / 50 fps -> 50 Hz, **346 clips, no exceptions**; the genuine grid
  re-emerges only at non-degenerate rates (30.045 fps -> 50 Hz, 28 fps -> 60 Hz).
  Source: `outputs/confound/results.csv`; `notebooks/22_frame_rate_confound.ipynb` (cell 4 pivot).

### The confident line is a comb tooth, not a grid (leave-one-out)
- In-band peak floor-excess **2,000-4,400** for the 24/30 fps generators, against an
  off-comb null of **36** (p95 = 36.2); yet the leave-one-out excess is **1.05**, below the
  95th-percentile comb-teeth null of **3.25**, indistinguishable from the surrounding teeth.
  Source: `outputs/confound/results.csv`; `notebooks/23_frame_rate_confound.ipynb`.

### Controlled synthesis, signal level (the confound is causal)
- With no grid present the naive estimator locks to the frame rate at every degenerate rate
  (60 Hz at 24/29.97/30, 50 Hz at 25/50) and never abstains; a genuine grid reads correctly
  at every rate (majority over **5 random seeds** per rate).
  Source: `confound_synth.py` -> `outputs/confound_synth/synth_confound_summary.txt`.

### Comb-aware mitigation, detector level
- On **40 synthetic combs** with no grid line: the deployed detector labels **40/40 genuine**;
  the comb-aware detector labels **40/40 comb**; **no genuine clip is misclassified as a comb**.
  Source: `pilot_comb.py` (training) + `pilot_analyze.py comb_full` (evaluating the saved model
  `outputs/enf_optical_comb_full.pt`) -> `outputs/pilot_comb_full_result.txt`.
- Honest boundary: on real, degraded single clips a weak genuine line and a comb are not
  separable without an external reference, so the comb class does not fire on the real corpus.
  The relative prominence ratio R = prom100 / (prom100 + prom120) is routed into the
  consistency procedure as a measured comb-dominance indicator instead.

### Reconstruction-geometry check (aside; not a comb discriminator)
- On genuine Choi clips the reference-free line-quality proxy locates the true readout time to
  within **0.024 of a frame** (correlation **0.98** with the power reference at the true T_ro).
  This validates readout-time estimation on genuine footage, not comb rejection.
  Source: `confound_tro_validate.py` -> `outputs/tro_validate_log.txt`.

---

## Broader statistics (TIFS paper)

`outputs/statistical_summary.csv` carries, each with a 95% confidence interval: the audio and
optical detector accuracies, held-out genuine-acceptance, the authentication AUC, and the
two-axis routing figures. Timing for the agentic cascade (wall-clock -54%, frames -64%) is in
`outputs/nb17_cache/mixed.json` and `notebooks/17_fakeavceleb.ipynb`.
