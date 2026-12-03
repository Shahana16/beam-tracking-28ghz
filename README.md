# Measurement Cost of Beam Tracking at 28 GHz: A Ray-Tracing Analysis and Benchmark

Code and result files for the paper

> Fathimath Shahana K P and Ajith K K, "Measurement Cost of Beam Tracking at 28 GHz: A Ray-Tracing
> Analysis and Benchmark", *Journal of Telecommunications and Information Technology* (submitted).

The study evaluates beam tracking for a two-panel, 64-beam base station in the ray-traced DeepMIMO
O1_28 street scenario. Every scheme is charged for the OFDM symbols its beam measurements occupy and
for the beam-switching latency. All schemes are tuned at one base-station placement (TX3) and tested
on unseen user lanes and at two unseen placements (TX6, TX12).

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | All scripts (data generation, verification checks, schemes, experiments, figures) |
| `config/` | Link budget (`link_budget.json`) and cost model (`cost_model.json`), with their 3GPP sources |
| `results/` | JSON reports, CSV tables and figures written by the scripts |

Not included: the DeepMIMO scenario files, the generated datasets and trajectories, and the trained
models. The scenario is distributed by DeepMIMO; the datasets and models can be regenerated with the
scripts below and are available from the authors on reasonable request.

## Requirements

Python 3.11 with

```
deepmimo==4.0.5  numpy==2.2.6  scipy==1.17.1  pandas==3.0.6  scikit-learn==1.9.1
torch==2.14.0    matplotlib==3.11.2
```

(`pip install -r requirements.txt`). The original runs used a MacBook Air M1 with 8 GB of memory;
scripts process users in chunks for this reason.

## Data

1. Download the DeepMIMO scenario **O1_28** from <https://www.deepmimo.net> and place its files in
   `deepmimo_scenarios/o1_28/`. Only the transmitter/receiver pairs used here are needed:
   TX set 3, 6 and 12 with RX set 0, and TX set 6 with RX set 2.
2. Run every script from the repository root, for example `python src/generate_beam_dataset.py`.
   Each script's docstring gives its exact command line and options.

Scripts that call `deepmimo.load` block DeepMIMO's automatic download, so a missing scenario stops
with an error instead of starting a multi-gigabyte download.

## Workflow and where each result appears in the paper

**1. Verification of the ray-tracing data and conventions (Section 3)**
`geometry_check.py`, `label_diagnostics.py`, `label_stability.py`, `power_calibration_check.py`,
`native_channel_check.py`, `panel_fov_ofdm_check.py`, `extrapolation_check.py`, `cp_isi_check.py`,
`check_fov_boundary.py`, `check_fov_boundary_effect.py`, `inspect_users.py`

**2. Beam-gain datasets and trajectories (Section 3)**
- `generate_beam_dataset.py --tx-set N --rx-set M`: per-user gains of all 64 beams, with built-in
  validation written to the dataset's JSON file. The TX3 dataset was produced by
  `generate_beam_dataset_old.py` (kept unchanged for traceability).
- `generate_trajectories.py`: pedestrian, slow- and fast-vehicle trajectories (5 ms steps) with
  train/validation/test lane bands at TX3 and test-only sets at TX6 and TX12 (`--test-only`).
  The TX3 trajectories were produced by `generate_trajectories_old.py`.
- `merge_trajectories.py`: combines placements for the two-placement training experiment.
- `gen_ds_lowmem.py`: runs `generate_beam_dataset.py` unchanged on machines with less than about
  7 GB of memory (used only for TX6/RX2).

**3. Link budget and cost model (Section 3)**
`link_budget.py`, `cost_model.py`, `cost_model_sim.py`, `snr_study.py`, `scenario_survey.py`

**4. Analysis of beam changes (Section 5)**
`attribute_paths.py`, `test_h1_h2.py` (share of loss from non-local changes; share of direct–wall
switches), `h2_robustness.py` (robustness to the definitions), `diag_h2_separability.py`.
`test_h3.py` and `diag_h3.py` implement the planned ground-reflection analysis that could not be
evaluated (Section 5); they are included for completeness.

**5. Benchmark (Section 6)**
- Conventional schemes, tuned hierarchical sweep H\*, genie-timed reference: `test_h4_h5.py`;
  sensitivity to the cost model: `benchmark_sensitivity.py`; outage: `outage_check.py`
- Path-pair tracking: `ppt.py` (method), `h6_dev.py` (development on training lanes), `test_h6.py`
  (selection and test), `tradeoff_curves.py`
- Learning-based schemes: `literature_baselines.py` (Lei et al. and 3GPP BM-Case2),
  `literature_seeds.py` (three seeds), `two_stage.py` (two-stage scheme)
- Paper figures and tables: `paper_figures.py`, `paper_comparison.py`, `paper_illustrations.py`

**6. Additional exploratory experiments (Sections 6.3, 6.4 and 6.6)**
`flip_test.py` (beam-index flip at the mirrored placement), `two_stage_diag.py` (causes of the
two-stage scheme's misalignment), `margin_test.py` with `margin_val_shard.py` (PPT with a selection
margin), `partial_los_test.py` (partial line-of-sight test at TX6/RX2; trajectories generated with
`generate_trajectories.py --tx-set 6 --rx-set 2 --test-only --street-axis x`).

## Labels in file names and result files

Some script names and result folders carry short labels from the planning of the study
(for example `test_h4_h5.py` or `results/h6/`), and the result files contain the same labels:

| Label | Paper |
|---|---|
| H1 | Section 5.2: share of the neighbour tracker's loss caused by non-local changes |
| H2 | Sections 5.3–5.4: share of direct–wall switches and its robustness |
| H3 | Section 5.4: planned ground-reflection analysis (not evaluable, not used) |
| H4, H5 | Sections 6.1–6.2: neighbour tracking, tuned hierarchical sweep H\*, genie-timed reference |
| H6 | Section 6.3: path-pair tracking |
| H7 | Section 6.4: two-stage scheme |
| H8 | Section 6.4: training on two placements |

The comparisons, selection rules and criteria of each experiment were fixed and dated before it
was run; analyses added afterwards are described as exploratory in the paper. Result files refer
to these dated entries as "the project log", which is available from the authors on request.

## Notes on this public copy

- For publication, the docstrings and comments of the scripts were rewritten to refer to the
  sections of the paper, and default data paths were made relative. No computation was changed:
  apart from docstrings and comments, every script is identical to the version that produced the
  results. The two `*_old.py` scripts are unchanged. Because the files were edited, the SHA-256
  checksums of `ppt.py` and `two_stage.py` recorded in `results/h6/report.json` and
  `results/h7/report.json` refer to the original files.
- Re-implementations of published methods (Lei et al.; 3GPP BM-Case2) were written by the authors
  from the published descriptions; no code from the original authors was used.

## Citation

If you use this code, please cite the paper above.

## License

MIT License (see `LICENSE`).
