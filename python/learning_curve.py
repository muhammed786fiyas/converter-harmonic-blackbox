"""Learning curve: validation and training RRMSE against the number of training scenarios.

From the training set (same split as 3-train_models.py, test set untouched) a fixed 20 % is kept
for validation; the MLPs are fitted on growing parts of the other 80 % (--fractions). If the
validation error is still falling at the full size, more data should help. Writes
results/tables/learning_curve.csv and logs one MLflow run per model (experiment learning-curve,
metrics against the number of fit scenarios).
"""
import argparse
import os
import time
import warnings

import mlflow
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from tracking import run_label, start_experiment
from utils import F0, PARAMS_FILE, build_xy, load_params, phasors_to_time, rrmse, to_complex

DATA_FILE = '../data/processed/dataset.npz'
OUT_FILE = '../results/tables/learning_curve.csv'
N_PER_PERIOD = 400
EXPERIMENT = 'learning-curve'


def mean_rrmse(model, sx, sy, X, Y, t, H):
    pred = to_complex(sy.inverse_transform(model.predict(sx.transform(X))))
    return rrmse(phasors_to_time(pred, t, H), phasors_to_time(to_complex(Y), t, H)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--models', default='64x64,128x128', help='hidden layer sizes, e.g. 32,64x64,128x128')
    parser.add_argument('--fractions', default='0.25,0.5,0.75,1.0', help='parts of the fit set to train on')
    parser.add_argument('--max_iter', type=int, default=None, help='default train.mlp_max_iter from params.yaml')
    parser.add_argument('--run_name', default=None, help='MLflow run name (default lc-<label>)')
    args = parser.parse_args()

    p = load_params(args.params)
    seed = p['split']['seed']
    max_iter = args.max_iter
    if max_iter is None:
        max_iter = p['train']['mlp_max_iter']
    d = np.load(args.data)
    H = d['H']
    X, Y = build_xy(d, p['features']['extra_inputs'])
    train_idx = train_test_split(np.arange(len(X)), test_size=p['split']['test_size'], random_state=seed)[0]
    fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=seed)
    sizes = [int(round(float(f) * len(fit_idx))) for f in args.fractions.split(',')]
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    print(f'{len(val_idx)} fixed validation scenarios (test set untouched), fit sizes {sizes}, '
          f'{X.shape[1]} inputs, {Y.shape[1]} outputs, max_iter {max_iter}')

    run_name = args.run_name
    if run_name is None:
        run_name = 'lc-' + run_label(p)
    start_experiment(EXPERIMENT)
    parent = mlflow.start_run(run_name=run_name)
    mlflow.log_params({'models': args.models, 'fit_sizes': ','.join(str(n) for n in sizes),
                       'n_val': len(val_idx), 'max_iter': max_iter, 'harmonics': len(H),
                       'extra_inputs': ','.join(p['features']['extra_inputs'])})

    rows = []
    for spec in args.models.split(','):
        name = 'MLP_' + spec
        print(f'=== {name} ===')
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param('hidden_layer_sizes', spec)
            for n in sizes:
                # The fit set is already shuffled, so its first n scenarios are a random subset
                sub = fit_idx[:n]
                sx = StandardScaler().fit(X[sub])
                sy = StandardScaler().fit(Y[sub])
                model = MLPRegressor(hidden_layer_sizes=tuple(int(s) for s in spec.split('x')), activation='tanh',
                                     solver=p['train']['mlp_solver'], max_iter=max_iter,
                                     max_fun=max(p['train']['mlp_max_fun'], 2 * max_iter), random_state=seed)
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    model.fit(sx.transform(X[sub]), sy.transform(Y[sub]))
                seconds = time.time() - t0
                val = mean_rrmse(model, sx, sy, X[val_idx], Y[val_idx], t, H)
                train = mean_rrmse(model, sx, sy, X[sub], Y[sub], t, H)
                print(f'{name}: {n} fit scenarios, validation RRMSE {val:.2f} %, training {train:.2f} %, '
                      f'{model.n_iter_} iterations, {seconds:.0f} s')
                mlflow.log_metrics({'val_rrmse_pct': val, 'train_rrmse_pct': train, 'iterations': model.n_iter_,
                                    'seconds': seconds}, step=n)
                rows.append([name, n, val, train, model.n_iter_, seconds])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('model,n_fit,val_rrmse_pct,train_rrmse_pct,iterations,seconds\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]},{r[5]:.1f}\n')
    print(f'Saved {args.out}')
    mlflow.log_artifact(args.out)
    mlflow.end_run()
    print(f'Logged MLflow run {parent.info.run_id} in experiment {EXPERIMENT}')


if __name__ == '__main__':
    main()
