"""Paper metrics on the test set: MAPE (magnitude), MAE (phase), time-domain RRMSE."""
import argparse
import json
import os
import pickle

import mlflow
import numpy as np

from tracking import flatten, log_settings, run_label, start_experiment
from utils import F0, PARAMS_FILE, load_params, phasors_to_time, rotate_phasors, rrmse, to_complex

DATA_FILE = '../data/processed/dataset.npz'
PRED_FILE = '../results/models/predictions.npz'
OUT_DIR = '../results/tables'
METRICS_FILE = '../results/metrics.json'
MODEL_DIR = '../results/models'
N_PER_PERIOD = 400
EXPERIMENT = 'test-evaluation'


def write_csv(path, header, rows):
    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join(str(x) for x in row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--pred', default=PRED_FILE)
    parser.add_argument('--out_dir', default=OUT_DIR)
    parser.add_argument('--metrics', default=METRICS_FILE)
    parser.add_argument('--model_dir', default=MODEL_DIR)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--run_name', default=None, help='MLflow run name (default from params.yaml)')
    args = parser.parse_args()

    d = np.load(args.data)
    p = np.load(args.pred)
    H = d['H']
    test_idx = p['test_idx']
    names = [str(n) for n in p['names']]
    I_true = to_complex(p['Y_test'])
    I1_mag = np.abs(I_true[:, :1])

    # One period is enough for the reconstructed waveforms, they are periodic
    t_period = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    true_wave = phasors_to_time(I_true, t_period, H)

    # Measured waveform of the full window, in simulation time (undo the V1 reference)
    t_win = d['t']
    measured = d['i_time'][test_idx, :, 0].astype(float)
    theta1 = d['theta1'][test_idx]
    trunc = rrmse(phasors_to_time(rotate_phasors(I_true, theta1, H), t_win, H), measured)
    print(f'Truncation floor ({len(H)} orders vs measured i_r): RRMSE mean {trunc.mean():.2f} %')

    params = load_params(args.params)
    run_name = args.run_name
    if run_name is None:
        run_name = 'test-' + run_label(params)
    start_experiment(EXPERIMENT)
    parent = mlflow.start_run(run_name=run_name)
    log_settings(params)
    mlflow.log_metric('truncation_floor_rrmse_pct', trunc.mean())

    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    metrics = {'truncation_floor_rrmse_pct': round(float(trunc.mean()), 3)}
    per_h = []
    print('=== Test-set metrics ===')
    for name in names:
        I_pred = to_complex(p[f'pred_{name}'])
        mag_err = np.abs(np.abs(I_pred) - np.abs(I_true))
        mape_h = 100 * np.mean(mag_err / np.abs(I_true), axis=0)
        # Same error as a % of the fundamental, which does not blow up when Ih is tiny
        nmae_h = 100 * np.mean(mag_err / I1_mag, axis=0)
        phase_h = np.degrees(np.mean(np.abs(np.angle(I_pred / I_true)), axis=0))

        rr = rrmse(phasors_to_time(I_pred, t_period, H), true_wave)
        pred_win = phasors_to_time(rotate_phasors(I_pred, theta1, H), t_win, H)
        rr_meas = rrmse(pred_win, measured)

        summary.append([name, round(mape_h[1:].mean(), 3), round(mape_h[0], 3),
                        round(phase_h[1:].mean(), 3), round(nmae_h[1:].mean(), 4),
                        round(rr.mean(), 3), round(np.median(rr), 3), round(rr_meas.mean(), 3)])
        metrics[name] = {'rrmse_mean_pct': round(float(rr.mean()), 3),
                         'rrmse_median_pct': round(float(np.median(rr)), 3),
                         'mape_h_gt1_pct': round(float(mape_h[1:].mean()), 3),
                         'phase_mae_h_gt1_deg': round(float(phase_h[1:].mean()), 3)}
        # One child run per model, with its sklearn settings and test metrics
        with open(os.path.join(args.model_dir, f'{name}.pkl'), 'rb') as f:
            model = pickle.load(f)['model']
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param('model', name)
            log_settings(params)
            mlflow.log_params(flatten(model.get_params(), 'model.'))
            mlflow.log_metrics({'rrmse_mean_pct': rr.mean(), 'rrmse_median_pct': np.median(rr),
                                'rrmse_vs_measured_pct': rr_meas.mean(),
                                'mape_h_gt1_pct': mape_h[1:].mean(), 'mape_h1_pct': mape_h[0],
                                'phase_mae_h_gt1_deg': phase_h[1:].mean()})
        for k, h in enumerate(H):
            per_h.append([name, h, round(mape_h[k], 3), round(nmae_h[k], 4), round(phase_h[k], 3)])
        print(f'{name}: MAPE h>1 {mape_h[1:].mean():.2f} %, MAPE h=1 {mape_h[0]:.2f} %, '
              f'phase MAE h>1 {phase_h[1:].mean():.2f} deg, RRMSE {rr.mean():.2f} % '
              f'(median {np.median(rr):.2f} %), RRMSE vs measured {rr_meas.mean():.2f} %')

    write_csv(os.path.join(args.out_dir, 'metrics_summary.csv'),
              ['model', 'mape_mag_h_gt1_pct', 'mape_mag_h1_pct', 'mae_phase_h_gt1_deg',
               'mag_err_pct_of_I1_h_gt1', 'rrmse_mean_pct', 'rrmse_median_pct',
               'rrmse_vs_measured_pct'], summary)
    write_csv(os.path.join(args.out_dir, 'metrics_per_harmonic.csv'),
              ['model', 'h', 'mape_mag_pct', 'mag_err_pct_of_I1', 'mae_phase_deg'], per_h)
    with open(args.metrics, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'Saved metrics_summary.csv and metrics_per_harmonic.csv in {args.out_dir}, and {args.metrics}')

    mlflow.log_artifact(os.path.join(args.out_dir, 'metrics_summary.csv'))
    mlflow.log_artifact(os.path.join(args.out_dir, 'metrics_per_harmonic.csv'))
    mlflow.log_artifact(args.metrics)
    mlflow.end_run()
    print(f'Logged MLflow run {parent.info.run_id} in experiment {EXPERIMENT}')


if __name__ == '__main__':
    main()
