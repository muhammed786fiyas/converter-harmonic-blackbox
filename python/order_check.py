"""Harmonic-order check: do 17 orders beat 9 orders at the same data size and network?

Uses the 9000-scenario dataset and the same train/test split as 3-train_models.py. For each
--max_orders value the inputs (Re/Im of V_h) and the targets (Re/Im of I_h) are cut to the orders
h <= max_order, and each --models MLP is trained on the 7200 training scenarios and tested on
the 1800. Reports the test RRMSE against the waveform rebuilt from the same orders, and against
the full simulated waveform (the fair comparison across order sets), with the truncation floor.
Writes results/tables/order_check.csv and logs one MLflow run per fit (experiment order-check).
The 17-order results of the pipeline (h <= 49) are in results/tables/metrics_summary.csv.
"""
import argparse
import os
import time

import mlflow
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from tracking import start_experiment
from utils import F0, PARAMS_FILE, build_xy, load_params, phasors_to_time, rotate_phasors, rrmse, to_complex

DATA_FILE = '../data/processed/dataset.npz'
OUT_FILE = '../results/tables/order_check.csv'
N_PER_PERIOD = 400
EXPERIMENT = 'order-check'


def cut_orders(d, max_order):
    # Dataset with only the orders h <= max_order (phasors and H); everything else unchanged
    keep = d['H'] <= max_order
    return {'V': d['V'][:, :, keep], 'I': d['I'][:, :, keep], 'R_L': d['R_L'], 'L_up': d['L_up'],
            'H': d['H'][keep]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--max_orders', default='25', help='comma-separated, e.g. 25 or 25,49')
    parser.add_argument('--models', default='64x64,128x128x128', help='hidden layer sizes, e.g. 64x64,128x128x128')
    args = parser.parse_args()

    p = load_params(args.params)
    tr = p['train']
    d = np.load(args.data)
    data = {k: d[k] for k in ['V', 'I', 'R_L', 'L_up', 'H', 'theta1', 't']}
    measured_all = d['i_time'][:, :, 0].astype(float)
    n = len(data['R_L'])
    idx = np.arange(n)
    train_idx, test_idx = train_test_split(idx, test_size=p['split']['test_size'], random_state=p['split']['seed'])
    print(f'{n} scenarios: {len(train_idx)} train, {len(test_idx)} test')

    t_period = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    t_win = data['t']
    theta1 = data['theta1'][test_idx]
    measured = measured_all[test_idx]

    start_experiment(EXPERIMENT)
    rows = []
    for max_order in [int(h) for h in args.max_orders.split(',')]:
        sub = cut_orders(data, max_order)
        H = sub['H']
        X, Y = build_xy(sub, p['features']['extra_inputs'])
        I_true = to_complex(Y[test_idx])
        floor = rrmse(phasors_to_time(rotate_phasors(I_true, theta1, H), t_win, H), measured).mean()
        print(f'=== h <= {max_order}: {len(H)} orders, {X.shape[1]} inputs, {Y.shape[1]} outputs, '
              f'truncation floor {floor:.2f} % ===')
        sx = StandardScaler().fit(X[train_idx])
        sy = StandardScaler().fit(Y[train_idx])
        for size in args.models.split(','):
            layers = [int(k) for k in size.split('x')]
            name = f'MLP_{size}'
            model = MLPRegressor(hidden_layer_sizes=tuple(layers), activation='tanh', solver=tr['mlp_solver'],
                                 max_iter=tr['mlp_max_iter'], max_fun=tr['mlp_max_fun'],
                                 random_state=p['split']['seed'])
            t0 = time.time()
            model.fit(sx.transform(X[train_idx]), sy.transform(Y[train_idx]))
            fit_s = time.time() - t0
            I_pred = to_complex(sy.inverse_transform(model.predict(sx.transform(X[test_idx]))))
            rr = rrmse(phasors_to_time(I_pred, t_period, H), phasors_to_time(I_true, t_period, H))
            rr_sim = rrmse(phasors_to_time(rotate_phasors(I_pred, theta1, H), t_win, H), measured)
            rows.append([max_order, len(H), name, round(rr.mean(), 3), round(np.median(rr), 3),
                         round(rr_sim.mean(), 3), round(floor, 3), model.n_iter_, round(fit_s, 1)])
            print(f'{name}: RRMSE {rr.mean():.2f} % (median {np.median(rr):.2f} %), vs simulated '
                  f'{rr_sim.mean():.2f} %, {model.n_iter_} iterations, {fit_s:.0f} s')
            with mlflow.start_run(run_name=f'{name}-h{max_order}'):
                mlflow.log_params({'model': name, 'max_order': max_order, 'n_orders': len(H),
                                   'n_train': len(train_idx), 'n_test': len(test_idx),
                                   'extra_inputs': str(p['features']['extra_inputs'])})
                mlflow.log_metrics({'rrmse_mean_pct': rr.mean(), 'rrmse_median_pct': np.median(rr),
                                    'rrmse_vs_simulated_pct': rr_sim.mean(), 'truncation_floor_pct': floor,
                                    'iterations': model.n_iter_, 'fit_seconds': fit_s})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('max_order,n_orders,model,rrmse_mean_pct,rrmse_median_pct,rrmse_vs_simulated_pct,'
                'truncation_floor_pct,iterations,fit_seconds\n')
        for row in rows:
            f.write(','.join(str(x) for x in row) + '\n')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
