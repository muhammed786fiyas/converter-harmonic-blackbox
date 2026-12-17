"""How many lbfgs iterations the MLPs need: validation and training RRMSE against iterations.

From the training set (same split as 3-train_models.py, test set untouched) the MLPs are fitted
on 80 % and validated on 20 %. Training continues in chunks of --chunk iterations with
warm_start, up to --max_total, and stops early for a model when lbfgs converges by itself
(a chunk ends before its iteration limit). Writes results/tables/convergence_check.csv and
logs one MLflow run per model (experiment convergence-check, metrics against iterations).
Note: each chunk restarts the lbfgs curvature memory, so the path differs slightly from one
long fit; the curve shows where the error stops improving.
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
OUT_FILE = '../results/tables/convergence_check.csv'
N_PER_PERIOD = 400
EXPERIMENT = 'convergence-check'


def mean_rrmse(model, sx, sy, X, Y, t, H):
    pred = to_complex(sy.inverse_transform(model.predict(sx.transform(X))))
    return rrmse(phasors_to_time(pred, t, H), phasors_to_time(to_complex(Y), t, H)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--models', default='32,64x64', help='hidden layer sizes, e.g. 32,64x64,128x128')
    parser.add_argument('--chunk', type=int, default=10000, help='lbfgs iterations per chunk')
    parser.add_argument('--max_total', type=int, default=200000, help='iteration cap per model')
    parser.add_argument('--run_name', default=None, help='MLflow run name (default conv-<label>)')
    args = parser.parse_args()

    p = load_params(args.params)
    seed = p['split']['seed']
    d = np.load(args.data)
    H = d['H']
    X, Y = build_xy(d, p['features']['extra_inputs'])
    train_idx = train_test_split(np.arange(len(X)), test_size=p['split']['test_size'], random_state=seed)[0]
    fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=seed)
    sx = StandardScaler().fit(X[fit_idx])
    sy = StandardScaler().fit(Y[fit_idx])
    Xf = sx.transform(X[fit_idx])
    Yf = sy.transform(Y[fit_idx])
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    print(f'{len(fit_idx)} fit, {len(val_idx)} validation scenarios (test set untouched), '
          f'{X.shape[1]} inputs, {Y.shape[1]} outputs, chunks of {args.chunk} iterations up to {args.max_total}')

    run_name = args.run_name
    if run_name is None:
        run_name = 'conv-' + run_label(p)
    start_experiment(EXPERIMENT)
    parent = mlflow.start_run(run_name=run_name)
    mlflow.log_params({'models': args.models, 'chunk': args.chunk, 'max_total': args.max_total,
                       'n_fit': len(fit_idx), 'n_val': len(val_idx), 'harmonics': len(H),
                       'extra_inputs': ','.join(p['features']['extra_inputs'])})

    rows = []
    for spec in args.models.split(','):
        sizes = tuple(int(s) for s in spec.split('x'))
        name = 'MLP_' + spec
        # max_fun well above the chunk, so that the iteration limit is what ends a chunk
        model = MLPRegressor(hidden_layer_sizes=sizes, activation='tanh', solver=p['train']['mlp_solver'],
                             max_iter=args.chunk, max_fun=10 * args.chunk, warm_start=True, random_state=seed)
        print(f'=== {name} ===')
        total = 0
        converged = False
        t0 = time.time()
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param('hidden_layer_sizes', spec)
            while total < args.max_total and not converged:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    model.fit(Xf, Yf)
                total += model.n_iter_
                converged = model.n_iter_ < args.chunk
                val = mean_rrmse(model, sx, sy, X[val_idx], Y[val_idx], t, H)
                train = mean_rrmse(model, sx, sy, X[fit_idx], Y[fit_idx], t, H)
                seconds = time.time() - t0
                print(f'{name}: {total} iterations, validation RRMSE {val:.2f} %, training {train:.2f} %, '
                      f'{seconds:.0f} s')
                mlflow.log_metrics({'val_rrmse_pct': val, 'train_rrmse_pct': train, 'seconds': seconds}, step=total)
                rows.append([name, total, val, train, seconds, converged])
            mlflow.log_metric('converged', int(converged))
            mlflow.log_metric('iterations', total)
        if converged:
            print(f'{name}: lbfgs converged by itself after {total} iterations')
        else:
            print(f'{name}: not converged at the cap of {total} iterations')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('model,iterations,val_rrmse_pct,train_rrmse_pct,seconds,converged\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]:.1f},{int(r[5])}\n')
    print(f'Saved {args.out}')
    mlflow.log_artifact(args.out)
    mlflow.end_run()
    print(f'Logged MLflow run {parent.info.run_id} in experiment {EXPERIMENT}')


if __name__ == '__main__':
    main()
