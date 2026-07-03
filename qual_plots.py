"""
qual_plots.py — progressive qualitative plots for PCS vs conformal.

Outputs two sets of 5 PNG figures in figs/qual/:
  set1_01-05.png  large-n case (n_train=5000, n_calib=5000, n_reps=10)
  set2_01-05.png  small-n case (n_train=100,  n_calib=1000, n_reps=10)

Each set progressively adds one method per figure (slideshow-friendly).
"""
import multiprocessing
import os
import types

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot import METHOD_STYLES, THEORY_STYLES
from simulate import compute_theory, run_simulation

ALPHA = 0.05
P_GRID = [0.1, 0.5, 0.9]
TAU1_RANGE = np.logspace(-2, 2, 11)
# N_REPS = 10
N_TEST = 1000
METHODS = ['pcs', 'conformal', 'studentized', 'studentized-linear', 'cqr']
OUT_DIR = 'figs/qual'


def _make_args(n_train, n_calib, n_reps, seed=0):
    return types.SimpleNamespace(
        methods=','.join(METHODS),
        alphas=[ALPHA],
        p_grid=P_GRID,
        dgp='gaussian',
        n=n_train + n_calib,
        n_reps=n_reps,
        seed=seed,
    )


def load_or_run(cache_path, n_train, n_calib, n_reps):
    if os.path.exists(cache_path):
        print(f'  Loading {cache_path}')
        return pd.read_csv(cache_path)
    args = _make_args(n_train, n_calib, n_reps)
    n_jobs = multiprocessing.cpu_count()
    # n_jobs = 2
    df = run_simulation(args, TAU1_RANGE, n_train, n_calib, N_TEST, n_jobs)
    df.to_csv(cache_path, index=False)
    print(f'  Cached to {cache_path}')
    return df


def draw(theory_df, sim_df, theory_methods, sim_methods, out_path, title=''):
    plt.rcParams['text.usetex'] = True

    fig, axs = plt.subplots(1, len(P_GRID), figsize=(6, 3),
                             sharex=True, sharey=True)

    # Precompute group-1 coverage means from simulation
    sim_mean = pd.DataFrame()
    if sim_df is not None and sim_methods:
        sub = sim_df[(sim_df['metric'] == 'coverage') & (sim_df['group'] == '1')]
        sim_mean = sub.groupby(['p', 'tau1', 'method'])['value'].mean().reset_index()

    # Filter theory to group-1 coverage
    theory_sub = pd.DataFrame()
    if theory_df is not None and theory_methods:
        theory_sub = theory_df[
            (theory_df['metric'] == 'coverage') & (theory_df['group'] == '1')
        ]

    for col, p in enumerate(P_GRID):
        ax = axs[col]

        for method in theory_methods:
            if method not in THEORY_STYLES:
                continue
            t = theory_sub[
                (theory_sub['p'] == p) & (theory_sub['method'] == method)
            ].sort_values('tau1')
            if not t.empty:
                ax.plot(t['tau1'], t['value'], **THEORY_STYLES[method])

        for method in sim_methods:
            m = sim_mean[
                (sim_mean['p'] == p) & (sim_mean['method'] == method)
            ].sort_values('tau1')
            if not m.empty:
                s = METHOD_STYLES.get(method, {'color': 'gray', 'label': method})
                ax.plot(m['tau1'], m['value'], color=s['color'], label=s['label'])

        ax.set_title(rf'$p = {p}$')
        ax.axhline(1 - ALPHA, color='gray', linestyle=':')
        ax.set_xscale('log')
        ax.tick_params(direction='in', top=True, right=True, which='both')
        ax.set_xlabel(r'$\sigma_1/\sigma_0$')
        ax.set_ylim(0.4, 1.02)

    axs[0].set_ylabel('Group 1 coverage')

    handles, labels = [], []
    for ax in axs:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    if handles:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                   ncol=len(handles), frameon=False, labelspacing=0.2, handletextpad=0.4,
                   columnspacing=0.8)

    if title:
        plt.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f'  Saved {out_path}')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('Computing theory...')
    theory_df = compute_theory([ALPHA], P_GRID, TAU1_RANGE)
    print(theory_df[(theory_df['method'] == 'pcs') & (theory_df['metric'] == 'coverage') & (theory_df['p'] == 0.9)])

    print('Running/loading simulations...')
    sim_large = load_or_run(
        os.path.join(OUT_DIR, 'sim_large.csv'), n_train=5000, n_calib=5000, n_reps=10
    )
    sim_small = load_or_run(
        os.path.join(OUT_DIR, 'sim_small.csv'), n_train=100, n_calib=1000, n_reps=20
    )

    # Each set progressively adds one method per plot
    progressive = [
        [],
        ['pcs'],
        ['pcs', 'conformal'],
        ['pcs', 'conformal', 'studentized-linear'],
        ['pcs', 'conformal', 'studentized-linear', 'cqr'],
    ]

    print('\nSet 1: large n (n_train=5000, n_calib=5000)')
    for i, sim_methods in enumerate(progressive, 1):
        draw(
            theory_df, sim_large,
            theory_methods=['pcs'],
            sim_methods=sim_methods,
            out_path=os.path.join(OUT_DIR, f'set1_{i:02d}.png'),
            title=r'Group 1 coverage, $n_{\mathrm{train}}=5000$',
        )

    print('\nSet 2: small n (n_train=100, n_calib=1000)')
    for i, sim_methods in enumerate(progressive, 1):
        draw(
            theory_df, sim_small,
            theory_methods=['pcs'],
            sim_methods=sim_methods,
            out_path=os.path.join(OUT_DIR, f'set2_{i:02d}.png'),
            title=r'Group 1 coverage, $n_{\mathrm{train}}=100$',
        )


if __name__ == '__main__':
    main()
