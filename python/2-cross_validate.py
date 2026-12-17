"""5-fold cross-validation on the training set: compare models, pick the MLP size and tune DT and RF."""
import argparse
import os
import time

import mlflow
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, ParameterGrid, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from tracking import flatten, log_settings, run_label, start_experiment
from utils import F0, PARAMS_FILE, build_xy, load_params, phasors_to_time, rrmse, to_complex

DATA_FILE = '../data/processed/dataset.npz'
OUT_FILE = '../results/tables/cv_results.csv'
N_PER_PERIOD = 400
EXPERIMENT = 'cross-validation'


def make_candidates(p):
    # Returns {name: (family, model, grid settings)}. The split seed also seeds the models, as before
    seed = p['split']['seed']
    tr = p['train']
    models = {'LR': ('LR', LinearRegression(), {})}
    for sizes in p['cv']['mlp_sizes']:
        name = 'MLP_' + 'x'.join(str(s) for s in sizes)
        mlp = MLPRegressor(hidden_layer_sizes=tuple(sizes), activation='tanh', solver=tr['mlp_solver'],
                           max_iter=tr['mlp_max_iter'], max_fun=tr['mlp_max_fun'], random_state=seed)
        models[name] = ('MLP', mlp, {})
    for s in ParameterGrid(p['cv']['dt_grid']):
        name = f"DT_d{s['max_depth']}_l{s['min_samples_leaf']}"
        models[name] = ('DT', DecisionTreeRegressor(random_state=seed, **s), s)
    for s in ParameterGrid(p['cv']['rf_grid']):
        name = f"RF_n{s['n_estimators']}_d{s['max_depth']}_f{s['max_features']}"
        models[name] = ('RF', RandomForestRegressor(random_state=seed, n_jobs=-1, **s), s)
    return models


def mean_rrmse(model, sx, sy, X, Y, t, H):
    pred = to_complex(sy.inverse_transform(model.predict(sx.transform(X))))
    true = to_complex(Y)
    return rrmse(phasors_to_time(pred, t, H), phasors_to_time(true, t, H)).mean(), pred, true


def fold_scores(model, X_tr, Y_tr, X_va, Y_va, t, H):
    # Scalers are fitted on the fold's training part only, to avoid leakage.
    # The RRMSE on the fold's own training part is kept too: a low training error
    # with a much higher validation error points to overfitting.
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(Y_tr)
    model.fit(sx.transform(X_tr), sy.transform(Y_tr))
    rr, pred, true = mean_rrmse(model, sx, sy, X_va, Y_va, t, H)
    rr_train = mean_rrmse(model, sx, sy, X_tr, Y_tr, t, H)[0]
    mape = 100 * np.mean(np.abs(np.abs(pred[:, 1:]) - np.abs(true[:, 1:])) / np.abs(true[:, 1:]))
    return rr, mape, rr_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--run_name', default=None, help='MLflow run name (default from params.yaml)')
    args = parser.parse_args()

    p = load_params(args.params)
    seed = p['split']['seed']
    n_folds = p['cv']['folds']
    d = np.load(args.data)
    H = d['H']
    X, Y = build_xy(d, p['features']['extra_inputs'])
    # Same split as 3-train_models.py, so the test set is never touched here
    train_idx, test_idx = train_test_split(np.arange(len(X)), test_size=p['split']['test_size'], random_state=seed)
    X, Y = X[train_idx], Y[train_idx]
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    folds = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X))
    print(f'{len(X)} training scenarios, {n_folds} folds, test set of {len(test_idx)} left untouched')

    run_name = args.run_name
    if run_name is None:
        run_name = 'cv-' + run_label(p)
    start_experiment(EXPERIMENT)
    parent = mlflow.start_run(run_name=run_name)
    log_settings(p)

    rows = []
    print('=== Cross-validation ===')
    candidates = make_candidates(p)
    print(f'{len(candidates)} candidates')
    for name, (family, model, settings) in candidates.items():
        t0 = time.time()
        rr_list = []
        mape_list = []
        train_list = []
        for tr, va in folds:
            # Fresh copy per fold, so fitted models (up to 500 trees each) are not kept in memory
            rr, mape, rr_train = fold_scores(clone(model), X[tr], Y[tr], X[va], Y[va], t, H)
            rr_list.append(rr)
            mape_list.append(mape)
            train_list.append(rr_train)
        rr_arr = np.array(rr_list)
        mape_arr = np.array(mape_list)
        train_arr = np.array(train_list)
        rows.append([name, rr_arr.mean(), rr_arr.std(), mape_arr.mean(), mape_arr.std(), family, settings,
                     train_arr.mean(), train_arr.std()])
        print(f'{name}: RRMSE {rr_arr.mean():.2f} +- {rr_arr.std():.2f} % (train {train_arr.mean():.2f} %), '
              f'MAPE h>1 {mape_arr.mean():.2f} +- {mape_arr.std():.2f} %, {time.time() - t0:.0f} s')

        # One child run per candidate, with its full sklearn settings
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param('model', name)
            mlflow.log_param('family', family)
            log_settings(p)
            mlflow.log_params(flatten(model.get_params(), 'model.'))
            mlflow.log_metrics({'cv_rrmse_mean_pct': rr_arr.mean(), 'cv_rrmse_std_pct': rr_arr.std(),
                                'cv_mape_h_gt1_mean_pct': mape_arr.mean(),
                                'cv_mape_h_gt1_std_pct': mape_arr.std(),
                                'cv_train_rrmse_mean_pct': train_arr.mean(),
                                'cv_train_rrmse_std_pct': train_arr.std(),
                                'seconds': time.time() - t0})

    # Best candidate of each family by mean CV RRMSE
    best = {}
    for r in rows:
        if r[5] not in best or r[1] < best[r[5]][1]:
            best[r[5]] = r
    print('=== Best per family (mean CV RRMSE) ===')
    for family in ['MLP', 'DT', 'RF']:
        print(f'{family}: {best[family][0]} ({best[family][1]:.2f} +- {best[family][2]:.2f} %)')
    print('Copy into params.yaml if they changed (train.tuned_layers for the MLP):')
    for family in ['DT', 'RF']:
        print(f'  {family.lower()}:')
        for k, v in best[family][6].items():
            if v is None:
                v = 'null'
            print(f'    {k}: {v}')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('model,rrmse_mean_pct,rrmse_std_pct,mape_h_gt1_mean_pct,mape_h_gt1_std_pct,'
                'train_rrmse_mean_pct,train_rrmse_std_pct\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]:.3f},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f},{r[7]:.3f},{r[8]:.3f}\n')
    print(f'Saved {args.out}')

    mlflow.log_artifact(args.out)
    mlflow.set_tag('best_mlp', best['MLP'][0])
    mlflow.set_tag('best_dt', best['DT'][0])
    mlflow.set_tag('best_rf', best['RF'][0])
    mlflow.end_run()
    print(f'Logged MLflow run {parent.info.run_id} in experiment {EXPERIMENT}')


if __name__ == '__main__':
    main()
