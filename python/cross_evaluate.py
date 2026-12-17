"""Common test set comparison: score the models of two datasets on each other's test sets.

Each model is scored on the test set of its own dataset and on the test set of the other
dataset, per load band, so models trained on different data are compared on the same
scenarios. Neither model saw any scenario of the other dataset (separate simulations).
Default: A = current workspace (light_heavy), B = tag v1-midterm (uniform), fetched with
  dvc get . data/processed/dataset.npz --rev v1-midterm -o ../v1_midterm/dataset.npz
  dvc get . results/models --rev v1-midterm -o ../v1_midterm/models
"""
import argparse
import os
import pickle

import mlflow
import numpy as np
from sklearn.model_selection import train_test_split

from tracking import start_experiment
from utils import F0, PARAMS_FILE, build_xy, load_params, phasors_to_time, rrmse, to_complex

N_PER_PERIOD = 400
LOAD_BANDS_KW = [(0, 1), (1, 2), (2, 4), (4, 9)]
OUT_FILE = '../results/tables/cross_eval.csv'
EXPERIMENT = 'cross-evaluation'


def test_rows(d, p):
    # Same split as 3-train_models.py
    idx = np.arange(len(d['R_L']))
    return train_test_split(idx, test_size=p['split']['test_size'], random_state=p['split']['seed'])[1]


def load_power_kw(d, rows):
    # Three-phase fundamental active power at the PoC, from the peak phasors
    return 1.5 * np.real(d['V'][rows, 0, 0] * np.conj(d['I'][rows, 0, 0])) / 1000


def scenario_rrmse(model_file, d, rows, inputs, t, H):
    # Time-domain RRMSE per test scenario, as in 4-evaluate.py
    with open(model_file, 'rb') as f:
        saved = pickle.load(f)
    X, Y = build_xy(d, inputs)
    pred = saved['scaler_y'].inverse_transform(saved['model'].predict(saved['scaler_x'].transform(X[rows])))
    return rrmse(phasors_to_time(to_complex(pred), t, H), phasors_to_time(to_complex(Y[rows]), t, H))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--a_name', default='light_heavy')
    parser.add_argument('--a_data', default='../data/processed/dataset.npz')
    parser.add_argument('--a_models', default='../results/models')
    parser.add_argument('--a_inputs', default='P_nom,L_up', help='inputs besides Re/Im Vh the A models were trained on')
    parser.add_argument('--b_name', default='uniform')
    parser.add_argument('--b_data', default='../../v1_midterm/dataset.npz')
    parser.add_argument('--b_models', default='../../v1_midterm/models')
    parser.add_argument('--b_inputs', default='G,L_up', help='inputs besides Re/Im Vh the B models were trained on')
    parser.add_argument('--models', default='MLP,MLP_2x64')
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--run_name', default=None, help='MLflow run name (default cross-<a_name>-vs-<b_name>)')
    args = parser.parse_args()

    p = load_params(args.params)
    sets = {args.a_name: (args.a_data, args.a_models, args.a_inputs.split(',')),
            args.b_name: (args.b_data, args.b_models, args.b_inputs.split(','))}
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    band_names = [f'{lo}-{hi} kW' for lo, hi in LOAD_BANDS_KW]

    # One parent run per comparison, one child run per model, training set and test set
    run_name = args.run_name
    if run_name is None:
        run_name = f'cross-{args.a_name}-vs-{args.b_name}'
    start_experiment(EXPERIMENT)
    parent = mlflow.start_run(run_name=run_name)
    for key, name in [('a', args.a_name), ('b', args.b_name)]:
        data, model_dir, inputs = sets[name]
        mlflow.log_params({f'{key}_name': name, f'{key}_data': data, f'{key}_models': model_dir,
                           f'{key}_inputs': ','.join(inputs)})
    mlflow.log_params({'models': args.models, 'split.seed': p['split']['seed'],
                       'split.test_size': p['split']['test_size']})

    out_rows = []
    for test_name, (test_data, _, _) in sets.items():
        d = np.load(test_data)
        H = d['H']
        rows = test_rows(d, p)
        P_kw = load_power_kw(d, rows)
        in_band = [(P_kw >= lo) & (P_kw < hi) for lo, hi in LOAD_BANDS_KW]
        counts = [int(m.sum()) for m in in_band]
        print(f'=== Test set: {test_name} ({len(rows)} scenarios, per band {dict(zip(band_names, counts))}) ===')
        for train_name, (_, model_dir, inputs) in sets.items():
            for model in args.models.split(','):
                err = scenario_rrmse(os.path.join(model_dir, f'{model}.pkl'), d, rows, inputs, t, H)
                bands = [float(err[m].mean()) for m in in_band]
                print(f'{model} trained on {train_name}: RRMSE {err.mean():.2f} % (median {np.median(err):.2f} %), '
                      f'by band {[round(b, 2) for b in bands]}')
                out_rows.append([test_name, train_name, model, err.mean(), np.median(err)] + bands + counts)
                with mlflow.start_run(run_name=f'{model}-{train_name}-on-{test_name}', nested=True):
                    mlflow.log_params({'model': model, 'trained_on': train_name, 'test_set': test_name,
                                       'inputs': ','.join(inputs)})
                    metrics = {'rrmse_mean_pct': float(err.mean()), 'rrmse_median_pct': float(np.median(err))}
                    for (lo, hi), b, n in zip(LOAD_BANDS_KW, bands, counts):
                        metrics[f'rrmse_{lo}_{hi}kW_pct'] = b
                        metrics[f'n_{lo}_{hi}kW'] = n
                    mlflow.log_metrics(metrics)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        header = ['test_set', 'trained_on', 'model', 'rrmse_mean_pct', 'rrmse_median_pct']
        header += [f'rrmse_{lo}_{hi}kW_pct' for lo, hi in LOAD_BANDS_KW]
        header += [f'n_{lo}_{hi}kW' for lo, hi in LOAD_BANDS_KW]
        f.write(','.join(header) + '\n')
        for r in out_rows:
            f.write(','.join(r[:3]) + ',' + ','.join(f'{x:.3f}' for x in r[3:9]) + ','
                    + ','.join(str(x) for x in r[9:]) + '\n')
    print(f'Saved {args.out}')

    mlflow.log_artifact(args.out)
    mlflow.end_run()
    print(f'Logged MLflow run {parent.info.run_id} in experiment {EXPERIMENT}')


if __name__ == '__main__':
    main()
