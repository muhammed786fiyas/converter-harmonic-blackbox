"""Figures for the report and slides: waveforms, spectra, error vs order, error vs load, time overlay."""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils import F0, PARAMS_FILE, load_params, phasors_to_time, rotate_phasors, rrmse, to_complex, tuned_name

DATA_FILE = '../data/processed/dataset.npz'
PRED_FILE = '../results/models/predictions.npz'
OUT_DIR = '../results/figures'
OVERLAY_PERIODS = 2
# Waveform figure examples, picked by rule so the two regimes are clear:
# light = 0.4-0.7 kW at 100 uH, the current that is zero for the largest share of the time (narrow pulses);
# heavy = above 7 kW at 800 uH, the smoothest flat top (cleanest 120-degree blocks)
LIGHT_RANGE_W = (400, 700)
LIGHT_L_UH = 100
HEAVY_MIN_W = 7000
HEAVY_L_UH = 800
LOAD_BANDS_KW = [(0, 1), (1, 2), (2, 4), (4, 9)]
N_PER_PERIOD = 400
DPI = 200

# Fixed colour per model (validated categorical palette), neutral ink for the truth.
# Same colours as make_report_figures.py: 2x64 blue, 2x256 green, tuned MLP pink, linear grey.
COLORS = {'LR': '#b5b4ad', 'MLP': '#eda100', 'MLP_2x64': '#2a78d6', 'MLP_2x256': '#1baf7a',
          'MLP_2x128': '#eb6834', 'DT': '#3d3d3a', 'RF': '#77766f'}
LABELS = {'LR': 'Linear', 'MLP': 'MLP 1x32', 'DT': 'DT', 'RF': 'RF'}
TUNED_COLOR = '#e87ba4'
PHASE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
TRUE_COLOR = '#3d3d3a'


def style(ax):
    ax.grid(True, color='#e4e3df', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


def color_of(name, tuned=None):
    if name == tuned:
        return TUNED_COLOR
    return COLORS.get(name, TUNED_COLOR)


def label_of(name):
    # Tuned MLP key 'MLP_2x64' -> label 'MLP 2x64'
    return LABELS.get(name, name.replace('_', ' '))


def fundamental_power(d, rows):
    # Three-phase fundamental active power at the PoC, from the peak phasors
    V1 = d['V'][rows, 0, 0]
    I1 = d['I'][rows, 0, 0]
    return 1.5 * np.real(V1 * np.conj(I1))


def pick_by_power(P1):
    # Light, medium and heavy load = 10th, 50th, 90th percentile of load power
    order = np.argsort(P1)
    picks = [order[int(q * (len(order) - 1))] for q in [0.1, 0.5, 0.9]]
    return picks, ['Light', 'Medium', 'Heavy']


def pick_waveforms(d, P1, n_keep):
    # Rows of the light and heavy load examples (see LIGHT_* and HEAVY_* above)
    L_uH = np.round(d['L_up'] * 1e6)
    i_r = d['i_time'][:, :n_keep, 0].astype(float)
    peak = np.abs(i_r).max(axis=1)
    zero_share = np.mean(np.abs(i_r) < 0.02 * peak[:, None], axis=1)
    light = np.where((P1 > LIGHT_RANGE_W[0]) & (P1 < LIGHT_RANGE_W[1]) & (L_uH == LIGHT_L_UH))[0]
    k_light = light[np.argmax(zero_share[light])]
    heavy = np.where((P1 > HEAVY_MIN_W) & (L_uH == HEAVY_L_UH))[0]
    # Ripple on the flat top: spread of |i_r| above 60 % of its peak, relative to the peak
    ripple = [np.std(np.abs(i_r[k])[np.abs(i_r[k]) > 0.6 * peak[k]]) / peak[k] for k in heavy]
    k_heavy = heavy[int(np.argmin(ripple))]
    return [k_light, k_heavy]


def plot_waveforms(d, out_file):
    P1 = fundamental_power(d, np.arange(len(d['R_L'])))
    t = d['t']
    n_keep = int(round(OVERLAY_PERIODS / (F0 * (t[1] - t[0]))))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, k, label in zip(axes, pick_waveforms(d, P1, n_keep), ['Light load', 'Heavy load']):
        for ph in range(3):
            ax.plot(1e3 * t[:n_keep], d['i_time'][k, :n_keep, ph], color=PHASE_COLORS[ph],
                    linewidth=1.6, label=['i_r', 'i_y', 'i_b'][ph])
        ax.set_title(f'{label}: P1 = {P1[k] / 1e3:.2f} kW, RL = {d["R_L"][k]:.0f} ohm, '
                     f'L_up = {1e6 * d["L_up"][k]:.0f} uH', fontsize=11, loc='left')
        print(f'{label} example: scenario {int(d["scenario_id"][k])}, P1 {P1[k] / 1e3:.2f} kW')
        ax.set_xlabel('t (ms)')
        style(ax)
    axes[0].set_ylabel('current (A)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, ncol=3, loc='lower center')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_spectra(I_true, preds, P1, H, names, tuned, out_file):
    picks, labels = pick_by_power(P1)
    width = 0.8 / (len(names) + 1)
    x = np.arange(len(H) - 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, k, label in zip(axes, picks, labels):
        I1 = np.abs(I_true[k, 0])
        ax.bar(x - 0.4 + width / 2, 100 * np.abs(I_true[k, 1:]) / I1, width, color=TRUE_COLOR, label='true')
        for j, name in enumerate(names):
            ax.bar(x - 0.4 + width * (j + 1.5), 100 * np.abs(preds[name][k, 1:]) / I1, width,
                   color=color_of(name, tuned), label=label_of(name))
        ax.set_title(f'{label} load: P1 = {P1[k] / 1e3:.2f} kW', fontsize=14, loc='left')
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in H[1:]], fontsize=10)
        ax.tick_params(axis='y', labelsize=12)
        ax.set_xlabel('harmonic order h', fontsize=13)
        style(ax)
        ax.grid(False, axis='x')
    axes[0].set_ylabel('|I_h| (% of I1)', fontsize=13)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncol=len(names) + 1, frameon=False, fontsize=13, loc='lower center')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_errors(I_true, preds, names, H, tuned, out_file):
    # Orders evenly spaced so the 17 labels do not crowd; legend below both panels
    x = np.arange(len(H) - 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for name in names:
        I_pred = preds[name]
        mape = 100 * np.mean(np.abs(np.abs(I_pred) - np.abs(I_true)) / np.abs(I_true), axis=0)
        phase = np.degrees(np.mean(np.abs(np.angle(I_pred / I_true)), axis=0))
        width = 1.5
        layer = 2
        if name == tuned:
            width = 2.6
            layer = 3
        # h = 1 is left out: its error is on a different scale (see metrics_per_harmonic.csv)
        axes[0].plot(x, mape[1:], '-o', color=color_of(name, tuned), linewidth=width, markersize=4,
                     label=label_of(name), zorder=layer)
        axes[1].plot(x, phase[1:], '-o', color=color_of(name, tuned), linewidth=width, markersize=4,
                     label=label_of(name), zorder=layer)
    axes[0].set_ylabel('MAPE of |I_h| (%)')
    axes[1].set_ylabel('MAE of phase (deg)')
    for ax in axes:
        ax.set_xlabel('harmonic order h')
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in H[1:]], fontsize=9)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(names), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_error_by_load(I_true, preds, P1, H, names, tuned, out_file):
    t = np.arange(N_PER_PERIOD) / (N_PER_PERIOD * F0)
    true_wave = phasors_to_time(I_true, t, H)
    P_kw = P1 / 1e3
    in_band = [(P_kw >= lo) & (P_kw < hi) for lo, hi in LOAD_BANDS_KW]
    x = np.arange(len(LOAD_BANDS_KW))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for j, name in enumerate(names):
        err = rrmse(phasors_to_time(preds[name], t, H), true_wave)
        vals = [err[m].mean() for m in in_band]
        bars = ax.bar(x - 0.4 + width * (j + 0.5), vals, width * 0.95, color=color_of(name, tuned),
                      label=label_of(name))
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f'{b.get_height():.1f}',
                    ha='center', fontsize=8, color=TRUE_COLOR)
        print(f'{name} RRMSE by load band (%): {[round(float(v), 2) for v in vals]}')
    tick_labels = []
    for (lo, hi), m in zip(LOAD_BANDS_KW, in_band):
        tick_labels.append(f'{lo}-{hi} kW\n(n = {int(m.sum())})')
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel('time-domain RRMSE (%)')
    ax.set_xlabel('load power at PoC (test set)')
    style(ax)
    ax.grid(False, axis='x')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_overlay(d, test_idx, I_true, I_pred, model, P1, H, out_file):
    k = pick_by_power(P1)[0][1]
    row = test_idx[k]
    t = d['t']
    n_keep = int(round(OVERLAY_PERIODS / (F0 * (t[1] - t[0]))))
    t = t[:n_keep]
    theta1 = d['theta1'][row]
    measured = d['i_time'][row, :n_keep, 0]
    true9 = phasors_to_time(rotate_phasors(I_true[k], theta1, H), t, H)
    pred9 = phasors_to_time(rotate_phasors(I_pred[k], theta1, H), t, H)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(1e3 * t, measured, color='#b5b4ad', linewidth=3, label='simulated i_r')
    ax.plot(1e3 * t, true9, color=TRUE_COLOR, linewidth=1.2, label=f'true, {len(H)} orders (IDFT)')
    ax.plot(1e3 * t, pred9, '--', color=color_of(model, model), linewidth=1.5, label=f'{label_of(model)} prediction (IDFT)')
    ax.set_xlabel('t (ms)')
    ax.set_ylabel('i_r (A)')
    ax.set_title(f'Test scenario {int(d["scenario_id"][row])}, RL = {d["R_L"][row]:.1f} ohm, '
                 f'L_up = {1e6 * d["L_up"][row]:.0f} uH', fontsize=10, loc='left')
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--pred', default=PRED_FILE)
    parser.add_argument('--out_dir', default=OUT_DIR)
    parser.add_argument('--model', default=None, help='model for the time overlay (default: the tuned MLP)')
    parser.add_argument('--params', default=PARAMS_FILE)
    args = parser.parse_args()

    params = load_params(args.params)
    tuned = tuned_name(params['train']['tuned_layers'])
    model = args.model
    if model is None:
        model = tuned

    d = np.load(args.data)
    p = np.load(args.pred)
    H = d['H']
    test_idx = p['test_idx']
    names = [str(n) for n in p['names']]
    I_true = to_complex(p['Y_test'])
    preds = {name: to_complex(p[f'pred_{name}']) for name in names}
    P1 = fundamental_power(d, test_idx)

    os.makedirs(args.out_dir, exist_ok=True)
    plot_waveforms(d, os.path.join(args.out_dir, 'waveforms_light_heavy.png'))
    # Models per figure from params.yaml (TUNED = the tuned MLP); names without predictions are skipped
    chosen = {}
    for key in ['order_models', 'load_models', 'spectrum_models']:
        wanted = [m.replace('TUNED', tuned) for m in params['plots'][key]]
        chosen[key] = [n for n in wanted if n in preds]
        missing = [n for n in wanted if n not in preds]
        if missing:
            print(f'{key}: no predictions for {missing}, skipped')
    plot_spectra(I_true, preds, P1, H, chosen['spectrum_models'], tuned,
                 os.path.join(args.out_dir, 'spectrum_samples.png'))
    plot_errors(I_true, preds, chosen['order_models'], H, tuned, os.path.join(args.out_dir, 'error_vs_order.png'))
    plot_error_by_load(I_true, preds, P1, H, chosen['load_models'], tuned,
                       os.path.join(args.out_dir, 'rrmse_by_load.png'))
    plot_overlay(d, test_idx, I_true, preds[model], model, P1, H,
                 os.path.join(args.out_dir, f'time_overlay_{model}.png'))
    print(f'Saved 5 figures in {args.out_dir}')


if __name__ == '__main__':
    main()
