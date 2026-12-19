"""Figures for the report and the slides that are not made by the DVC pipeline.

Reads the result tables in results/tables and writes PNGs to report/figures:
  ccm_boundary.png      dip ratio of i_r against load, per L_up (find_ccm_boundary.m)
  light_load_gain.png   test RRMSE per load band, uniform vs light/heavy training (cross_evaluate.py)
  learning_curve.png    validation RRMSE against training scenarios, 5 MLP sizes (learning_curve.py)
  system_diagram.png    where the models are used: a three-phase grid, each device replaced by its own black-box model
  io_diagram.png        model inputs, parameters and outputs
It also copies the pipeline figures from results/figures, so report/figures holds every figure.
"""
import argparse
import csv
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TABLE_DIR = '../results/tables'
PIPELINE_FIG_DIR = '../results/figures'
OUT_DIR = '../report/figures'
DPI = 200

# Same palette as 5-make_plots.py; the tuned model is pink in every figure
BLUE = '#2a78d6'
ORANGE = '#eb6834'
GREEN = '#1baf7a'
YELLOW = '#eda100'
PINK = '#e87ba4'
NEUTRAL = '#b5b4ad'
INK = '#3d3d3a'
MUTED = '#77766f'
GRID = '#e4e3df'
BOX_FILL = '#ffffff'
HIGHLIGHT_FILL = '#e8f0fb'

L_COLORS = {100: BLUE, 400: ORANGE, 800: GREEN}
LC_MODELS = [('MLP_64x64', '2x64', BLUE), ('MLP_128x128', '2x128', ORANGE), ('MLP_256x256', '2x256', GREEN),
             ('MLP_64x64x64', '3x64', YELLOW), ('MLP_128x128x128', '3x128', PINK)]
BANDS = ['0-1 kW', '1-2 kW', '2-4 kW', '> 4 kW']
BAND_COLS = ['rrmse_0_1kW_pct', 'rrmse_1_2kW_pct', 'rrmse_2_4kW_pct', 'rrmse_4_9kW_pct']
DIP_THRESHOLD_PCT = 1.0


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_color(MUTED)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=10)


def plot_ccm_boundary(rows, out_file):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for L, color in L_COLORS.items():
        sel = [r for r in rows if int(float(r['L_up_uH'])) == L]
        p = [float(r['P_nom_kW']) for r in sel]
        q = [100 * float(r['dip_ratio']) for r in sel]
        ax.plot(p, q, color=color, linewidth=2)
        # Boundary: first point above the threshold, interpolated as in find_ccm_boundary.m
        k = next(i for i, v in enumerate(q) if v > DIP_THRESHOLD_PCT)
        f = (DIP_THRESHOLD_PCT - q[k - 1]) / (q[k] - q[k - 1])
        pb = p[k - 1] + f * (p[k] - p[k - 1])
        ax.plot([pb], [DIP_THRESHOLD_PCT], 'o', color=color, markersize=8, markeredgecolor='white', markeredgewidth=1.5)
        ax.text(p[-1] + 0.1, q[-1], f'{L} µH: boundary {pb:.2f} kW', va='center', fontsize=10, color=INK)
    ax.axhline(DIP_THRESHOLD_PCT, color=MUTED, linewidth=1, linestyle='--')
    ax.text(0.45, DIP_THRESHOLD_PCT + 1.2, 'threshold 1 %', fontsize=9, color=MUTED)
    ax.text(1.2, 22, 'pulsed current\n(touches zero)', fontsize=10, color=MUTED, ha='center')
    ax.text(7.6, 4, 'continuous current', fontsize=10, color=MUTED, ha='center')
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 48)
    ax.set_xlabel('load power P_nom (kW)', color=INK)
    ax.set_ylabel('dip between humps (% of peak)', color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_light_load_gain(rows, out_file):
    panels = [('uniform', 'Test set: loads spread evenly'), ('light_heavy', 'Test set: 70 % light loads')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    width = 0.38
    for ax, (test_set, title) in zip(axes, panels):
        for j, (train, label, color) in enumerate([('uniform', 'trained on even loads', NEUTRAL),
                                                   ('light_heavy', 'trained on 70 % light loads', BLUE)]):
            r = next(x for x in rows if x['test_set'] == test_set and x['trained_on'] == train
                     and x['model'] == 'MLP_2x64')
            vals = [float(r[c]) for c in BAND_COLS]
            xs = [i - width / 2 + j * width for i in range(len(BANDS))]
            bars = ax.bar(xs, vals, width * 0.92, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f'{v:.1f}', ha='center', fontsize=9, color=INK)
        ax.set_xticks(range(len(BANDS)))
        ax.set_xticklabels(BANDS)
        ax.set_title(title, fontsize=11, color=INK, loc='left')
        ax.set_xlabel('load power (test scenarios)', color=INK)
        style(ax)
        ax.grid(False, axis='x')
    axes[0].set_ylabel('time-domain RRMSE (%)', color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_learning_curve(rows, out_file):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    curves = []
    for model, label, color in LC_MODELS:
        sel = [r for r in rows if r['model'] == model]
        n = [int(r['n_fit']) for r in sel]
        val = [float(r['val_rrmse_pct']) for r in sel]
        curves.append((val[-1], n, val, label, color))
    # Legend reads as a ranking: lowest final error first
    for last, n, val, label, color in sorted(curves):
        ax.plot(n, val, '-o', color=color, linewidth=2, markersize=7, markeredgecolor='white',
                markeredgewidth=1.2, label=f'MLP {label}: {last:.1f} %')
    ax.set_xlim(1200, 6000)
    ax.set_ylim(0, 20)
    ax.set_xticks([1440, 2880, 4320, 5760])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel('training scenarios', color=INK)
    ax.set_ylabel('validation RRMSE (%)', color=INK)
    ax.legend(frameon=False, fontsize=10, loc='upper right', title='at 5760 scenarios', title_fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def box(ax, x, y, w, h, title, sub=None, fill=BOX_FILL, edge=MUTED, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', facecolor=fill,
                                edgecolor=edge, linewidth=1.2))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=11, color=INK,
                fontweight='bold' if bold else 'normal')
    else:
        ax.text(x + w / 2, y + h / 2 + 0.13, title, ha='center', va='center', fontsize=11, color=INK,
                fontweight='bold' if bold else 'normal')
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha='center', va='center', fontsize=9, color=MUTED)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color=color, linewidth=1.4, mutation_scale=14))


def plot_system_diagram(out_file):
    # Three-phase view: R, Y, B conductors from the supply through the grid impedance to the devices
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.6, 4.6)
    ax.axis('off')
    phases = [('R', 4.0), ('Y', 3.65), ('B', 3.3)]
    # Supply: three-phase source and transformer
    ax.add_patch(plt.Circle((0.65, 3.65), 0.42, facecolor=BOX_FILL, edgecolor=INK, linewidth=1.3))
    ax.text(0.65, 3.65, '3~', ha='center', va='center', fontsize=12, color=INK)
    ax.text(0.65, 3.0, 'MV grid', ha='center', fontsize=10, color=INK)
    for cx in [1.55, 1.85]:
        ax.add_patch(plt.Circle((cx, 3.65), 0.25, facecolor='none', edgecolor=INK, linewidth=1.3))
    ax.text(1.7, 3.0, '20 kV / 400 V', ha='center', fontsize=10, color=INK)
    ax.plot([1.07, 1.3], [3.65, 3.65], color=INK, linewidth=1.3)
    ax.plot([2.1, 2.3], [3.65, 3.65], color=INK, linewidth=1.3)
    # Fan out to the three conductors, each with its upstream impedance
    for name, y in phases:
        ax.plot([2.3, 2.5, 2.7], [3.65, y, y], color=INK, linewidth=1.3)
        ax.add_patch(FancyBboxPatch((2.75, y - 0.09), 0.6, 0.18, boxstyle='round,pad=0.01,rounding_size=0.03',
                                    facecolor=BOX_FILL, edgecolor=INK, linewidth=1.1))
        ax.plot([2.7, 2.75], [y, y], color=INK, linewidth=1.3)
        ax.plot([3.35, 9.7], [y, y], color=INK, linewidth=1.8)
        ax.text(9.8, y, name, va='center', fontsize=11, color=INK, fontweight='bold')
    ax.text(3.05, 4.25, 'Z_up (R + L)', ha='center', fontsize=10, color=INK)
    # Three-phase devices, each tapping R, Y and B
    devices = [(4.1, 1.2, 'Model 1', 'motor drive', False), (5.6, 1.2, 'Model 2', 'EV charger', False),
               (7.1, 1.2, 'Model 3', 'PV inverter', False), (8.45, 1.2, 'Model 4', 'diode rectifier', True)]
    for x, w, title, sub, ours in devices:
        top = 2.2
        for k, (name, y) in enumerate(phases):
            xd = x + w / 2 + (k - 1) * 0.25
            ax.plot([xd, xd], [top, y], color=BLUE if ours else INK, linewidth=1.3)
            ax.plot([xd], [y], 'o', color=BLUE if ours else INK, markersize=5)
        fill = HIGHLIGHT_FILL if ours else BOX_FILL
        edge = BLUE if ours else MUTED
        box(ax, x, 1.4, w, 0.8, title, sub=sub, fill=fill, edge=edge)
    ax.text(6.2, 1.05, 'each device replaced by its own black-box model', ha='center', fontsize=10, color=MUTED)
    ax.text(9.05, 1.05, 'this work', ha='center', fontsize=10, color=BLUE)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def plot_io_diagram(out_file):
    # Block diagram: input block -> model -> output block, parameters from the top,
    # orders and fixed conditions as a note below
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 4.4)
    ax.axis('off')
    row_y = 2.45
    # Input and output blocks
    for x, head, sym in [(0.3, 'Input', 'V'), (6.9, 'Output', 'I')]:
        box(ax, x, row_y - 0.55, 1.8, 1.1, '')
        ax.text(x + 0.9, row_y + 0.33, head, ha='center', va='center', fontsize=10, color=MUTED)
        ax.text(x + 0.9, row_y + 0.02, 'Re($' + sym + '_h$)', ha='center', va='center', fontsize=14, color=INK)
        ax.text(x + 0.9, row_y - 0.3, 'Im($' + sym + '_h$)', ha='center', va='center', fontsize=14, color=INK)
    # Model block
    box(ax, 3.4, row_y - 0.6, 2.2, 1.2, '', fill=HIGHLIGHT_FILL, edge=BLUE)
    ax.text(4.5, row_y + 0.16, 'Black-box', ha='center', va='center', fontsize=13, color=INK, fontweight='bold')
    ax.text(4.5, row_y - 0.16, 'model', ha='center', va='center', fontsize=13, color=INK, fontweight='bold')
    arrow(ax, 2.15, row_y, 3.35, row_y, color=INK)
    arrow(ax, 5.65, row_y, 6.85, row_y, color=INK)
    # Parameters from the top
    ax.text(4.5, 4.15, 'Parameters', ha='center', va='center', fontsize=10, color=MUTED)
    for x, label in [(4.0, '$P_{nom}$'), (5.0, '$L_{up}$')]:
        ax.text(x, 3.72, label, ha='center', va='center', fontsize=15, color=INK)
        arrow(ax, x, 3.5, x, row_y + 0.65, color=INK)
    # Note below (not an input): harmonic orders and fixed conditions
    ax.add_patch(FancyBboxPatch((1.5, 0.35), 6.0, 0.95, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor='#f7f7f5', edgecolor=GRID, linewidth=1.2))
    ax.text(1.8, 1.01, 'Orders', ha='left', va='center', fontsize=10, color=MUTED)
    ax.text(2.9, 1.01, 'h = 1, 5, 7, 11, 13, ..., 49   (17 orders, same for V and I)', ha='left', va='center',
            fontsize=11, color=INK)
    ax.text(1.8, 0.63, 'Fixed', ha='left', va='center', fontsize=10, color=MUTED)
    ax.text(2.9, 0.63, '50 Hz  \u00b7  balanced supply  \u00b7  $V_1$ = 338 V  \u00b7  converter $L_{dc}$, C',
            ha='left', va='center', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables', default=TABLE_DIR)
    parser.add_argument('--pipeline_figures', default=PIPELINE_FIG_DIR)
    parser.add_argument('--out_dir', default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plot_ccm_boundary(read_csv(os.path.join(args.tables, 'ccm_boundary.csv')),
                      os.path.join(args.out_dir, 'ccm_boundary.png'))
    plot_light_load_gain(read_csv(os.path.join(args.tables, 'cross_eval.csv')),
                         os.path.join(args.out_dir, 'light_load_gain.png'))
    plot_learning_curve(read_csv(os.path.join(args.tables, 'learning_curve.csv')),
                        os.path.join(args.out_dir, 'learning_curve.png'))
    plot_system_diagram(os.path.join(args.out_dir, 'system_diagram.png'))
    plot_io_diagram(os.path.join(args.out_dir, 'io_diagram.png'))
    print(f'Saved 5 figures in {args.out_dir}')

    copied = []
    for name in sorted(os.listdir(args.pipeline_figures)):
        if name.endswith('.png'):
            shutil.copy2(os.path.join(args.pipeline_figures, name), os.path.join(args.out_dir, name))
            copied.append(name)
    print(f'Copied {len(copied)} pipeline figures: {", ".join(copied)}')


if __name__ == '__main__':
    main()
