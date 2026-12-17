# Task Log 2: MLflow tracking
_Last updated: 2026-12-15_

## Scope
Log every cross-validation and test-evaluation run (settings, metrics, result files) so tuned models and dataset variants can be compared in `mlflow ui`.

## Completed
- 2026-12-15: new `python/tracking.py`: store at repo root (`mlflow.db` + `mlruns/`), `start_experiment`, `log_settings` (whole params.yaml as flat params), `run_label` (e.g. `uniform_G-h25`).
- 2026-12-15: `2-cross_validate.py` logs to experiment `cross-validation`: parent run `cv-<label>` with params.yaml and cv_results.csv; one child run per candidate with its sklearn settings (`model.*`) and cv_rrmse / cv_mape mean and std, seconds.
- 2026-12-15: `4-evaluate.py` logs to experiment `test-evaluation`: parent run `test-<label>` with truncation floor and the metrics files; one child run per model with sklearn settings and rrmse mean/median, rrmse vs measured, MAPE h>1, MAPE h=1, phase MAE.
- 2026-12-15: tested in the workspace (MLflow 3.18.1): runs, params and artifacts stored correctly; metrics unchanged.
- 2026-12-15: MLflow installed on Windows; `dvc repro evaluate` logged the baseline test run; UI checked and working.
- 2026-12-15: `tracking.py` added as a dependency of the cross_validate and evaluate stages; `mlflow` added to requirements.txt; `mlflow.db` and `mlruns/` git-ignored.

- 2026-12-17: `2-cross_validate.py` logs `cv_train_rrmse_mean_pct` / `_std_pct` per candidate (train vs validation); new experiment `cross-evaluation` from `python/cross_evaluate.py` (one child run per model / training set / test set).

## Key decisions
- 2026-12-15: MLflow for comparing results, DVC for versioning data and pipeline.
- 2026-12-15: helpers in a separate `tracking.py`, not in `utils.py`, so adding MLflow does not force every Python stage to re-run.
- 2026-12-15: absolute store path built from the script location, so runs land in one place whichever folder a script runs from.
- 2026-12-15: child runs also carry the full params.yaml, so each row in the UI describes itself.
- 2026-12-15: `--run_name` option on both scripts to name a run.

## Data notes & gotchas
- Use plain `dvc exp run` (workspace). `dvc exp run --temp` or `--queue` runs in a temporary copy, and the MLflow runs would be written there and lost.
- Open the UI from the repo root: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- 2026-12-15: MLflow 3.18 opens in GenAI mode; switch to Model training to see the runs. Per-model metrics are in the child runs: expand the parent run (+) in the Runs table. The parent test run only holds the truncation floor and the CSV/JSON artifacts.
- 2026-12-15: run names include the inputs since Stage 2, e.g. `cv-uniform_G-h25-G_L_up`, `test-fixed-h25-P_Q_L_up`.

## Pending

## Ideas / under consideration
