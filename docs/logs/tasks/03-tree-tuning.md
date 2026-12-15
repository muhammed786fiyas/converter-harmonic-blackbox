# Task Log 3: Tree model tuning
_Last updated: 2026-12-15_

## Scope
Tune the decision tree and random forest with the same 5-fold CV as the MLPs, log every setting to MLflow, and retrain with the best settings.

## Completed
- 2026-12-15: grids in `params.yaml` (`cv.dt_grid` 30 combos, `cv.rf_grid` 48 combos); `train.rf_trees` replaced by `train.dt` / `train.rf`.
- 2026-12-15: `2-cross_validate.py` expands the grids with `ParameterGrid` (names like `DT_d10_l8`, `RF_n500_d20_f0.5`), logs a `family` param per child run and `best_mlp` / `best_dt` / `best_rf` tags on the parent, and prints the best settings to paste. `3-train_models.py` builds DT/RF from `train.dt` / `train.rf`; model names stay `DT` / `RF`.
- 2026-12-15: tested on a scratch copy (cheap MLP, full tree grids): 80 candidates, about 10 min on 2 cores, peak memory 0.95 GB; old defaults reproduce (LR 24.0, DT 38.2, RF 22.9 %).
- 2026-12-15: best CV RRMSE: DT_d10_l8 32.05 +- 0.62 % (from 38.2); RF_n500_d20_f0.5 22.74 +- 0.49 % (from 22.88). Put into `train.dt` / `train.rf`.
- 2026-12-15: full `dvc exp run` (experiment `ferny-quay`): CV with real MLPs gives the same best settings; MLP CV unchanged (MLP_64x64 2.44 %). Test RRMSE: DT 37.99 -> 31.67 % (median 26.52), RF 22.38 -> 22.22 % (median 17.93); LR and MLPs unchanged (MLP_2x64 2.48 %). MLflow runs 81636d51 (cross-validation) and 41cf06d1 (test-evaluation).
- 2026-12-15: re-run with `mlp_max_fun: 50000` (experiment `blowy-ghat`): no ConvergenceWarnings; MLP 1x32 CV 6.40 -> 6.36 %, test RRMSE 7.21 -> 7.19 % (MAPE h>1 13.50 %, phase MAE 8.97 deg); MLP_2x64 unchanged (2.48 %). So the gap to the paper's ~3 % is not a convergence issue. MLflow runs 7c84eaf9 (cross-validation), f2cb81fd (test-evaluation).

- 2026-12-15: committed and pushed (d1a2290, dvc pushed); tag `v1-midterm` later moved to b591f3a (same results, Stage 2 options added). Task done.

## Key decisions
- 2026-12-15: agreed as Stage 1 (after logs + MLflow), to be done in a new chat.
- 2026-12-15: grid search lives in the existing CV stage (no new script); selection by lowest mean CV RRMSE; best settings copied into params.yaml by hand, like `tuned_layers`, so train does not depend on CV output.

## Data notes & gotchas
- 2026-12-15: CV must fit `clone(model)` per fold; keeping every fitted forest in the candidates dict ran out of memory (killed in the test).
- 2026-12-15: RF gains almost nothing from tuning (all of max_features 1.0/0.5, any depth >= 20, within 0.2 %); sqrt features is clearly worse (26-28 %). DT gains about 6 points from min_samples_leaf 8 (less overfitting); max_depth >= 10 makes no difference.
- 2026-12-15: MLP 1x32 hit the lbfgs evaluation limit (`max_fun`, sklearn default 15000) at about 14,200 iterations on Windows (ConvergenceWarning), so it stopped before converging; on Linux the same fit converges at 12,124 iterations. Added `train.mlp_max_fun: 50000` (passed to every MLP in CV and train) so the paper baseline is trained to convergence. MLP_2x64 converged already (10,498 iterations), so its results should not change.
- 2026-12-15: RF_n200_d20_f0.5 (22.86 %) is within one std of the best and its model file would be 2.5x smaller than 500 trees.
- Current untuned results: test RRMSE DT 37.99 %, RF 22.38 % (200 trees, defaults); CV RRMSE DT 38.2 +- 0.7 %, RF 22.9 +- 0.5 %.
- Trees have no trainable parameters, so Table 3.1 in the report lists parameters only for LR and MLPs.

## Pending
- None.

## Ideas / under consideration
