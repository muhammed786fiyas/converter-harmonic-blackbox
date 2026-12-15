"""Build the t | i_r | i_y | i_b table and the spectrum for one test scenario by inverse DFT."""
import argparse
import os

import numpy as np

from utils import F0, PARAMS_FILE, load_params, phasors_to_time, rotate_phasors, tuned_name

DATA_FILE = '../data/processed/dataset.npz'
PRED_FILE = '../results/models/predictions.npz'
OUT_DIR = '../results/current_table'
TEST_ROW = 0
DT = 1e-4          # 0.1 ms steps, as in the professor's table
N_PERIODS = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--pred', default=PRED_FILE)
    parser.add_argument('--out_dir', default=OUT_DIR)
    parser.add_argument('--model', default=None, help='default: the tuned MLP from params.yaml')
    parser.add_argument('--row', type=int, default=TEST_ROW, help='row in the test set')
    parser.add_argument('--dt', type=float, default=DT)
    parser.add_argument('--periods', type=int, default=N_PERIODS)
    parser.add_argument('--params', default=PARAMS_FILE)
    args = parser.parse_args()

    model = args.model
    if model is None:
        model = tuned_name(load_params(args.params)['train']['tuned_layers'])

    d = np.load(args.data)
    p = np.load(args.pred)
    H = d['H']
    n_h = len(H)
    row = p['test_idx'][args.row]
    sid = int(d['scenario_id'][row])
    Y_pred = p[f'pred_{model}'][args.row]
    I_pred = Y_pred[:n_h] + 1j * Y_pred[n_h:]
    I_true = d['I'][row, 0, :]

    # Back to simulation time: t = 0 is the window start (a whole number of periods)
    theta1 = d['theta1'][row]
    I_r = rotate_phasors(I_pred, theta1, H)
    # Phases Y and B by symmetry: rotate harmonic h by -120*h and -240*h deg
    I_y = rotate_phasors(I_r, -2 * np.pi / 3, H)
    I_b = rotate_phasors(I_r, -4 * np.pi / 3, H)

    t_win = d['t']
    step = int(round(args.dt / (t_win[1] - t_win[0])))
    if abs(step * (t_win[1] - t_win[0]) - args.dt) > 1e-12:
        raise ValueError(f'--dt must be a multiple of the logged step {t_win[1] - t_win[0]:.1e} s')
    n_t = int(round(args.periods / (F0 * args.dt)))
    t = np.arange(n_t) * args.dt
    pred = [phasors_to_time(I, t, H) for I in [I_r, I_y, I_b]]
    meas = d['i_time'][row, ::step, :][:n_t]

    os.makedirs(args.out_dir, exist_ok=True)
    table_file = os.path.join(args.out_dir, f'current_table_{model}_s{sid}.csv')
    with open(table_file, 'w') as f:
        f.write('t_ms,i_r,i_y,i_b,i_r_sim,i_y_sim,i_b_sim\n')
        for k in range(n_t):
            vals = [1e3 * t[k], pred[0][k], pred[1][k], pred[2][k], meas[k, 0], meas[k, 1], meas[k, 2]]
            f.write(','.join(f'{v:.4f}' for v in vals) + '\n')

    spec_file = os.path.join(args.out_dir, f'spectrum_{model}_s{sid}.csv')
    with open(spec_file, 'w') as f:
        f.write('h,mag_pred_A,phase_pred_deg,mag_true_A,phase_true_deg\n')
        for k, h in enumerate(H):
            vals = [abs(I_pred[k]), np.degrees(np.angle(I_pred[k])),
                    abs(I_true[k]), np.degrees(np.angle(I_true[k]))]
            f.write(f'{h},' + ','.join(f'{v:.4f}' for v in vals) + '\n')

    err = np.sqrt(np.mean((pred[0] - meas[:, 0]) ** 2)) / np.sqrt(np.mean(meas[:, 0] ** 2))
    print(f'Scenario {sid} (RL {d["R_L"][row]:.1f} ohm, L_up {1e6 * d["L_up"][row]:.0f} uH), '
          f'model {model}: {n_t} rows, RRMSE vs simulated i_r {100 * err:.2f} %')
    print(f'Saved {table_file} and {spec_file}')


if __name__ == '__main__':
    main()
