# Task Log 3: Tree model tuning
_Last updated: 2026-12-15_

## Scope
Tune the decision tree and random forest with the same 5-fold CV as the MLPs, log every setting to MLflow, and retrain with the best settings.

## Completed

## Key decisions
- 2026-12-15: agreed as Stage 1 (after logs + MLflow), to be done in a new chat.

## Data notes & gotchas
- Current untuned results: test RRMSE DT 37.99 %, RF 22.38 % (200 trees, defaults); CV RRMSE DT 38.2 +- 0.7 %, RF 22.9 +- 0.5 %.
- Trees have no trainable parameters, so Table 3.1 in the report lists parameters only for LR and MLPs.

## Pending
- Grid for DT: max_depth, min_samples_leaf.
- Grid for RF: n_estimators, max_depth, max_features.
- Put best settings in params.yaml (train section) and retrain via DVC.

## Ideas / under consideration
