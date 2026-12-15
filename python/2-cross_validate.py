"""5-fold cross-validation on the training set to compare models and pick the MLP size."""
import argparse
import os
import time

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from utils import F0, build_xy, phasors_to_time, rrmse, to_complex

DATA_FILE = '../data/processed/dataset.npz'
OUT_FILE = '../results/tables/cv_results.csv'
TEST_SIZE = 0.2      # same split as 3-train_models.py, so the test set is never touched here
SEED = 42
N_FOLDS = 5
MLP_SOLVER = 'lbfgs'
MLP_MAX_ITER = 20000
MLP_SIZES = [(32,), (64,), (64, 64), (128, 128)]
N_PER_PERIOD = 400


def make_candidates():
    models = {'LR': LinearRegression()}
    for sizes in MLP_SIZES:
        name = 'MLP_' + 'x'.join(str(s) for s in sizes)
        models[name] = MLPRegressor(hidden_layer_sizes=sizes, activation='tanh', solver=MLP_SOLVER,
                                    max_iter=MLP_MAX_ITER, random_state=SEED)
    models['DT'] = DecisionTreeRegressor(random_state=SEED)
    models['RF'] = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    return models


def fold_scores(model, X_tr, Y_tr, X_va, Y_va, t):
    # Scalers are fitted on the fold's training part only, to avoid leakage
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(Y_tr)
    model.fit(sx.transform(X_tr), sy.transform(Y_tr))
    pred = to_complex(sy.inverse_transform(model.predict(sx.transform(X_va))))
    true = to_complex(Y_va)
    rr = rrmse(phasors_to_time(pred, t), phasors_to_time(true, t)).mean()
    mape = 100 * np.mean(np.abs(np.abs(pred[:, 1:]) - np.abs(true[:, 1:])) / np.abs(true[:, 1:]))
    return rr, mape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    args = parser.parse_args()

    d = np.load(args.data)
    X, Y = build_xy(d)
    train_idx, test_idx = train_test_split(np.arange(len(X)), test_size=TEST_SIZE, random_state=SEED)
    X, Y = X[train_idx], Y[train_idx]
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X))
    print(f'{len(X)} training scenarios, {N_FOLDS} folds, test set of {len(test_idx)} left untouched')

    rows = []
    print('=== Cross-validation ===')
    for name, model in make_candidates().items():
        t0 = time.time()
        rr_list = []
        mape_list = []
        for tr, va in folds:
            rr, mape = fold_scores(model, X[tr], Y[tr], X[va], Y[va], t)
            rr_list.append(rr)
            mape_list.append(mape)
        rr_arr = np.array(rr_list)
        mape_arr = np.array(mape_list)
        rows.append([name, rr_arr.mean(), rr_arr.std(), mape_arr.mean(), mape_arr.std()])
        print(f'{name}: RRMSE {rr_arr.mean():.2f} +- {rr_arr.std():.2f} %, '
              f'MAPE h>1 {mape_arr.mean():.2f} +- {mape_arr.std():.2f} %, {time.time() - t0:.0f} s')

    best = None
    for r in rows:
        if r[0].startswith('MLP') and (best is None or r[1] < best[1]):
            best = r
    print(f'Best MLP by mean RRMSE: {best[0]} ({best[1]:.2f} %). '
          f'Set TUNED_MLP_LAYERS in 3-train_models.py to match if it changes.')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('model,rrmse_mean_pct,rrmse_std_pct,mape_h_gt1_mean_pct,mape_h_gt1_std_pct\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]:.3f},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f}\n')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
