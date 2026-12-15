"""Read the raw MATLAB batches, take the DFT of each window, save dataset.npz."""
import argparse
import glob
import os

import numpy as np
from scipy.io import loadmat

from utils import F0, PARAMS_FILE, load_params, window_phasors, rotate_phasors

RAW_DIR = '../data/raw'
OUT_FILE = '../data/processed/dataset.npz'
PATTERN = 'batch_*.mat'


def load_batches(raw_dir, pattern, H):
    files = sorted(glob.glob(os.path.join(raw_dir, pattern)))
    if len(files) == 0:
        raise FileNotFoundError(f'No files matching {pattern} in {raw_dir}')

    parts = {'v': [], 'i': [], 'R_L': [], 'L_up': [], 'thd': [], 'mag_pct': [],
             'phase_r': [], 'scenario_id': []}
    t = None
    n_failed = 0
    for f in files:
        d = loadmat(f)
        ok = d['ok'].ravel().astype(bool)
        n_failed += int((~ok).sum())
        if ok.sum() == 0:
            print(f'{os.path.basename(f)}: no successful runs, skipped')
            continue
        parts['v'].append(d['v'][ok])
        parts['i'].append(d['i_cur'][ok])
        parts['R_L'].append(d['R_L'].ravel()[ok])
        parts['L_up'].append(d['L_up'].ravel()[ok])
        parts['thd'].append(d['thd'].ravel()[ok])
        parts['mag_pct'].append(d['mag_pct'][ok])
        parts['phase_r'].append(d['phase_r'][ok])
        parts['scenario_id'].append(d['scenario_id'].ravel()[ok])
        t = d['t'].ravel()
        if not np.array_equal(d['H'].ravel().astype(int), H):
            raise ValueError(f'{f}: harmonic orders differ from params.yaml')

    data = {k: np.concatenate(v) for k, v in parts.items()}
    print(f'Loaded {len(files)} files, {len(data["R_L"])} scenarios, {n_failed} failed runs dropped')
    return data, t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw_dir', default=RAW_DIR)
    parser.add_argument('--pattern', default=PATTERN)
    parser.add_argument('--out', default=OUT_FILE)
    parser.add_argument('--params', default=PARAMS_FILE)
    args = parser.parse_args()

    H = np.array(load_params(args.params)['data']['harmonics'])
    data, t = load_batches(args.raw_dir, args.pattern, H)

    dt = t[1] - t[0]
    n_samples = data['v'].shape[1]
    n_periods = int(round(n_samples * dt * F0))
    print(f'Window: {n_samples} samples, dt {dt:.2e} s, {n_periods} periods')

    # (n, samples, phase) -> (n, phase, samples) so the DFT runs along the last axis
    v = np.moveaxis(data['v'].astype(float), 1, -1)
    i = np.moveaxis(data['i'].astype(float), 1, -1)
    V_abs = window_phasors(v, n_periods, H)
    I_abs = window_phasors(i, n_periods, H)

    # Reference all phasors to the PoC fundamental of phase R, so the
    # mapping does not depend on where the window happens to start
    theta1 = np.angle(V_abs[:, 0, 0])
    V = rotate_phasors(V_abs, -theta1[:, None], H)
    I = rotate_phasors(I_abs, -theta1[:, None], H)

    # Sanity checks: phase symmetry of the currents, and PoC THDv
    I_y_sym = rotate_phasors(I[:, 0, :], -2 * np.pi / 3, H)
    rel = np.abs(I[:, 1, :] - I_y_sym) / np.abs(I[:, 0, :1])
    thd_poc = 100 * np.sqrt((np.abs(V[:, 0, 1:]) ** 2).sum(axis=1)) / np.abs(V[:, 0, 0])
    print(f'Phase symmetry error (Y vs R rotated): max {100 * rel.max():.3f} % of I1')
    print(f'PoC THDv: mean {thd_poc.mean():.2f} %, max {thd_poc.max():.2f} %')
    print(f'I1 range: {np.abs(I[:, 0, 0]).min():.2f} to {np.abs(I[:, 0, 0]).max():.2f} A')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, V=V, I=I, theta1=theta1, H=H, t=t,
             i_time=data['i'].astype(np.float32),
             R_L=data['R_L'], L_up=data['L_up'], thd_cmd=data['thd'],
             mag_pct_cmd=data['mag_pct'], phase_r_cmd=data['phase_r'],
             scenario_id=data['scenario_id'])
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
