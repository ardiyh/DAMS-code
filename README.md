# DAMS-code

Evaluation code for *Decision-value selection of forecasters for alarms in supervisory control
systems* (IAES International Journal of Robotics and Automation, accepted).

The code scores fixed forecasting configurations as periodic supervisory alarms. It builds the
event labels and the eligible decisions, fits each forecaster's alarm threshold and the reference
on validation data, selects a forecaster by validation alarm cost or by validation mean absolute
error, and scores the frozen policies once on the test period with paired block-bootstrap
intervals. It does not train forecasters. The learned checkpoints come from a companion study
(ST-Chronos, *ICIC Express Letters, Part B: Applications*, in press).

## Release v1.0.0

| Asset | Contents |
|---|---|
| `supplement.zip` | Supplement README (provenance, Table S1, PEMS-BAY reversal, selection without the attention candidates, replay settings, timing), per-ratio results for every dataset and model, `input_manifest.json` with the SHA-256 of every input, and a copy of this repository |
| `evaluation_inputs_<dataset>.zip` | The fixed validation and test forecasts used in scoring (`results/preds/`, `results/preds_val/`), plus `results/decision_cost/<dataset>.json` and `results/quant/latency_b1_m2.json`. Their hashes match `input_manifest.json` |
| `checkpoints.zip` | The 13 reused checkpoints for SDWPF, METR-LA and PEMS-BAY |

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | Events, validity masks, calendar reference, threshold calibration, costs and the block bootstrap |
| `analysis/run_operational.py` | Scores one dataset: thresholds, references, selection, hybrids and per-cycle counts |
| `analysis/revision_evidence.py` | Paired selection and hybrid intervals, chronology, event-definition sensitivity and validation refits |
| `analysis/robustness_pool.py` | Repeats the selection with candidates removed (used without the attention students) |
| `analysis/scada_replay.py`, `analysis/scada_sil.py` | First-day alarm replay and the software-in-the-loop Modbus replay |
| `analysis/make_revision_paper.py`, `analysis/make_selection_table.py` | Article figures, table rows and supplement files, written to `outputs/` |
| `analysis/run_all.py`, `analysis/*_v2.py`, `analysis/make_figures.py` | Earlier potential-value and protocol-v2 analyses. `run_all.py` wrote the `results/decision_cost/` files that the scorer reads for the conventional protocol stage |
| `scripts/preprocessing/` | Builds the SDWPF and Solar-AL inputs from the public raw files |
| `scripts/dump_predictions.py` | Regenerates the forecasts from the checkpoints (needs the companion model code) |
| `docs/data_provenance.md` | Dataset files, preprocessing, graphs and splits |

## Rescoring the published results

1. Install Python 3.10 or later with `requirements.txt`. Use pandas 2.x, because pandas 3 cannot
   read the older METR-LA and PEMS-BAY HDF files.
2. Put the benchmarks under a data root and export it as `STC_ROOT`:
   - `data/MetrLA/metr-la.h5` and `data/PEMS-BAY/pems-bay.h5` from
     https://github.com/liyaguang/DCRNN.
   - `data/SDWPF/sdwpf_245days_v1.csv` and `data/SDWPF/sdwpf_baidukddcup2022_turb_location.csv`
     from the SDWPF release, then run `python scripts/preprocessing/preprocess_sdwpf.py`.
   - `data/SolarAl/solar_AL.txt.gz` from
     https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz,
     then run `python scripts/preprocessing/preprocess_solar.py`.

   `input_manifest.json` in `supplement.zip` lists the SHA-256 values for checking these files.
3. Unzip the `evaluation_inputs_<dataset>.zip` assets at the repository root.
4. Score the principal event definitions and the alternative cutoffs, then summarize:

   ```sh
   export STC_ROOT=/path/to/data-root
   for ds in sdwpf metr-la pems-bay solar-al; do
     python -B -m analysis.run_operational --dataset $ds --output-dir results/revision_b
   done
   for ds in sdwpf solar-al; do for t in 0.10 0.30; do
     python -B -m analysis.run_operational --dataset $ds --event-threshold $t \
       --output-dir results/revision_b/sensitivity/$t
   done; done
   for ds in metr-la pems-bay; do for t in 0.50 0.70; do
     python -B -m analysis.run_operational --dataset $ds --event-threshold $t \
       --output-dir results/revision_b/sensitivity/$t
   done; done
   python -B -m analysis.revision_evidence results/revision_b
   python -B -m analysis.robustness_pool results/revision_b
   ```

5. Run the tests with `python -m pytest`. Tests that need the companion forecasting code are
   skipped without it.

Rescoring needs only the fixed forecasts. Regenerating them from the checkpoints also needs the
companion model definitions. The supplement README lists their architectures and training
settings.

## Citation

A. Y. Hilmi, E. Winarko, M. E. Wibowo and A. Dharmawan, "Decision-value selection of forecasters
for alarms in supervisory control systems," *IAES International Journal of Robotics and
Automation*, accepted, 2026.

## Licence

The code is released under the MIT licence (`LICENSE`). The results, forecasts and checkpoints are
released under CC BY 4.0 (`LICENSE-DATA.md`). The benchmarks remain under their providers' terms.
