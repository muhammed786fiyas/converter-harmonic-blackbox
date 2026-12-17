# Task Log 1: DVC pipeline
_Last updated: 2026-12-15_

## Scope
Version the data, models and pipeline with DVC so dataset variants (load sampling, harmonic orders) can be run and compared from `params.yaml`.

## Completed
**Setup**
- 2026-12-15: DVC 3.67.1 installed in conda env `mtp`; `dvc init`; remote `localstore` at `E:\PROJECTS\MAIN PROJECTS\MTP\CODEBASE\DVC_STORAGE` (outside the repo).

**Pipeline**
- 2026-12-15: `params.yaml` with sections data, sim, split, cv, train.
- 2026-12-15: `dvc.yaml` stages: export_config -> generate (MATLAB) -> build_dataset -> cross_validate, train -> evaluate, plots, current_table.
- 2026-12-15: `python/0-export_config.py` writes `data/config.json` (data + sim sections) for MATLAB.
- 2026-12-15: scripts 1-6 take `--params`; harmonic orders come from the dataset (`d['H']`); tuned model name from `train.tuned_layers` via `tuned_name()` (e.g. [64, 64] -> MLP_2x64).
- 2026-12-15: `4-evaluate.py` also writes `results/metrics.json` (DVC metrics).
- 2026-12-15: MATLAB `generate_dataset(config_file, n_trial)`, `sample_scenario(L_up, cfg)`, `run_scenario(sc, model, cfg)` read `config.json`; window length = round((stop_time - t_discard) / step).
- 2026-12-15: new load option `load_sampling: light_heavy` (fraction `light_fraction` below `light_max_kW`, rest above).
- 2026-12-15: current-table outputs moved to `results/current_table/`.

**Verification**
- 2026-12-15: old vs new Python on the 30 batches: dataset.npz equal (max diff 1e-13), metrics CSVs, current table, spectrum and all 5 figures identical.
- 2026-12-15: MATLAB trial (3 scenarios) matches batch_001 exactly (L_up, R_L, mag_pct, phase_r diff 0.0).
- 2026-12-15: `dvc commit -f`, `dvc status` clean, `dvc push` 40 files; git commit 464ef59.

## Key decisions
- 2026-12-15: MATLAB reads JSON (`jsondecode`), not YAML, so `config.json` is generated from `params.yaml`; git-ignored, never edited by hand.
- 2026-12-15: `cache: false` for small outputs kept in git (config.json, cv_results.csv, metrics CSVs, metrics.json, figures, current_table); raw data, dataset.npz and models go to the remote.
- 2026-12-15: `uniform_G` sampling keeps the exact rand call order (magnitudes loop, phases, G), so old datasets are reproducible; `light_heavy` adds one extra rand.
- 2026-12-15: current table in its own folder: file names depend on model and scenario, and stages cannot share an output folder.

## Data notes & gotchas
- DVC deletes a stage's outputs before re-running it, so the "skip batches already on disk" resume in `generate_dataset.m` does not help under `dvc repro`. To resume a crashed simulation run, run MATLAB directly, then `dvc commit generate`.
- Any change under `data` or `sim` in params.yaml re-runs all 3000 simulations (hours).
- `utils.py` is a dependency of every Python stage: editing it re-runs all of them (not MATLAB).
- `data/raw/trial.mat` sits inside the DVC output `data/raw` (ignored by Python, pattern batch_*.mat).
- Python stages run with `wdir: python`, so params paths are `../params.yaml`.
- `matlab -batch` is on PATH via the MATLAB installer (R2025b); `wdir: matlab` lets MATLAB find the .m files and the model.
- MATLAB IEC 61000-2-2 limit formula 2.27(17/h) - 0.27 is valid up to h = 49.
- 2026-12-15: an old `trial.mat` (3-scenario MATLAB check) had been committed inside `data/raw` (31 files). A new trial overwrites it and deleting it changes the `data/raw` hash, so build_dataset re-runs (dataset unchanged, Python ignores trial.mat). `data/raw` now has the 30 batch files only. Delete trial.mat after every MATLAB check.
- 2026-12-15: `dvc exp run -S key=value` rewrites the whole params.yaml in block style (lists one item per line, null as empty `- `); values stay the same but the file becomes hard to read. Edit params.yaml by hand and run plain `dvc exp run` instead. DVC compares values, so restoring the original layout keeps `dvc status` clean.
- 2026-12-17: WinError 32 (file in use) when DVC caches a freshly written large output: the file is complete; retry with `dvc commit -f <stage>` (no rebuild). Seen with the 450 MB dataset.npz; likely Windows Defender or the VS Code DVC extension. A `dvc dag --md` process from base Anaconda is the VS Code extension; `mlflow ui` runs as mlflow.exe + uvicorn + 4 workers.

## Pending
- Update README with the pipeline commands (dvc repro, dvc exp run -S, dvc metrics diff).

## Ideas / under consideration
