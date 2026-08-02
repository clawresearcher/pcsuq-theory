import numpy as np
import matplotlib.pyplot as plt
from itertools import product


C_PCS   = '#D2691E'  # burnt orange
C_CONF  = '#9467bd'  # purple
C_CQR   = '#4682B4'  # steel blue
C_STUD  = '#DAA520'  # goldenrod (yellow)
C_CLEAR = '#6B8E23'  # sage green
C_PLUS  = '#1B9E77'  # teal

METHOD_STYLES = {
    'pcs':               {'color': C_PCS,   'label': 'PCS-UQ'},
    'pcs-plus':          {'color': C_PLUS,  'label': 'PCS-UQ+'},
    'pcsuq-plus':        {'color': C_PLUS,  'label': 'PCS-UQ+'},
    'conformal':         {'color': C_CONF,  'label': 'additive'},
    'studentized':       {'color': C_CLEAR, 'label': 'studentized (quad)'},
    'studentized-linear':{'color': C_STUD,  'label': 'studentized'},
    'simple':            {'color': C_CQR,   'label': 'simple'},
    'linreg':            {'color': 'gray',  'label': 'linreg'},
    'cqr':               {'color': C_CQR,   'label': 'CQR'},
}

THEORY_STYLES = {
    'pcs':      {'color': C_PCS,  'linestyle': 'dashed', 'label': 'PCS-UQ (theory)'},
    'conformal':{'color': C_CONF, 'linestyle': 'dashed', 'label': 'additive (theory)'},
}

PLOT_TITLES = {
    ('length',   'all'): 'Average length',
    ('length',   '0'):   'Group 0 length',
    ('length',   '1'):   'Group 1 length',
    ('coverage', '0'):   'Group 0 coverage',
    ('coverage', '1'):   'Group 1 coverage',
}


def plot_grid(df, metric, group, alphas, p_values, tau1_range, methods,
              theory_df=None, yscale='log', out_path=None):
    plt.rcParams['text.usetex'] = True

    n_rows, n_cols = len(alphas), len(p_values)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 3 * n_rows),
                             sharex=True, sharey=True)
    if n_rows == 1:
        axs = axs[np.newaxis, :]
    if n_cols == 1:
        axs = axs[:, np.newaxis]

    sub = df[(df['metric'] == metric) & (df['group'] == group)]
    mean_df = sub.groupby(['alpha', 'p', 'tau1', 'method'])['value'].mean().reset_index()

    theory_sub = None
    if theory_df is not None:
        theory_sub = theory_df[(theory_df['metric'] == metric) & (theory_df['group'] == group)]

    for i, (alpha, p) in enumerate(product(alphas, p_values)):
        row, col = i // n_cols, i % n_cols
        ax = axs[row, col]

        if theory_sub is not None:
            for method in THEORY_STYLES:
                t = theory_sub[
                    (theory_sub['alpha'] == alpha) &
                    (theory_sub['p'] == p) &
                    (theory_sub['method'] == method)
                ].sort_values('tau1')
                if not t.empty:
                    ax.plot(t['tau1'], t['value'], **THEORY_STYLES[method])

        for method in methods:
            m = mean_df[
                (mean_df['alpha'] == alpha) &
                (mean_df['p'] == p) &
                (mean_df['method'] == method)
            ].sort_values('tau1')
            if not m.empty:
                style = METHOD_STYLES.get(method, {'color': 'gray', 'label': method})
                ax.plot(m['tau1'], m['value'], color=style['color'], label=style['label'])

        ax.set_title(rf'$\alpha={alpha}$, $p={p}$')
        ax.set_xscale('log')
        ax.set_yscale(yscale)
        ax.tick_params(direction='in', top=True, right=True, which='both')
        ax.set_xlabel(r'$\tau_1$' if row == n_rows - 1 else '')
        if col == 0:
            ax.set_ylabel('Coverage' if metric == 'coverage' else 'Mean interval length')
        if metric == 'coverage':
            ax.axhline(1 - alpha, color='gray', linestyle=':')

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
               ncol=len(handles), frameon=False)
    plt.suptitle(PLOT_TITLES.get((metric, group), f'{metric} ({group})'))
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()
