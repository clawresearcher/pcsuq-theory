import argparse
import json
import pandas as pd
import numpy as np
import os
from collections import defaultdict
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from tqdm import tqdm
from regression import PCS_Regression
from theory import relative_length_grid


def _process_p(p, X, y, important_feature_idx):
    group_indicator = X[:, important_feature_idx] > np.quantile(X[:, important_feature_idx], p)
    if np.sum(group_indicator == 0) < 2 or np.sum(group_indicator == 1) < 2:
        return np.nan, {0.05: np.nan, 0.1: np.nan}
    tau0_emp = np.std(y[group_indicator == 0])
    tau1_emp = np.std(y[group_indicator == 1])
    sd_ratio = tau1_emp / tau0_emp

    n_total = len(y)
    n_train = int(n_total * 0.4)
    n_calib = int(n_total * 0.3)
    X_group = group_indicator.reshape(-1, 1).astype(float)
    X_group_train = X_group[:n_train]
    y_train_split = y[:n_train]
    X_group_calib = X_group[n_train:n_train + n_calib]
    y_calib_split = y[n_train:n_train + n_calib]
    X_group_test = X_group[n_train + n_calib:]

    rel_lengths = {}
    for alpha_fit in [0.05, 0.1]:
        pcs = PCS_Regression(base_models={'lr': LinearRegression()}, n_boot=100, alpha=alpha_fit, seed=42)
        pcs.train(X_group_train, y_train_split)
        pcs.calibrate(X_group_calib, y_calib_split)
        ivs_pcs = pcs.predict(X_group_test)
        pcs_len = np.mean(ivs_pcs[:, 1] - ivs_pcs[:, 0])

        conf = PCS_Regression(base_models={'lr': LinearRegression()}, n_boot=None, alpha=alpha_fit, calibration_method='additive')
        conf.train(X_group_train, y_train_split)
        conf.calibrate(X_group_calib, y_calib_split)
        ivs_conf = conf.predict(X_group_test)
        conf_len = np.mean(ivs_conf[:, 1] - ivs_conf[:, 0])

        rel_lengths[alpha_fit] = pcs_len / conf_len if conf_len > 0 else 1.0

    return sd_ratio, rel_lengths

parser = argparse.ArgumentParser()
parser.add_argument('--cache', default='results/rel_lengths_plot.json')
parser.add_argument('--recompute', action='store_true')
args = parser.parse_args()

tau0 = 1

ps = np.linspace(0.01, 0.99, 200)
ps_data = np.linspace(0.01, 0.99, 100)
tau1s = np.logspace(-3, 3, 200)
p_edges = np.linspace(ps[0], ps[-1], len(ps)+1)
tau1_edges = np.logspace(np.log10(tau1s[0]), np.log10(tau1s[-1]), len(tau1s)+1)

relative_lengths = {
    alpha: relative_length_grid(alpha, ps, tau1s, tau0)
    for alpha in [0.05, 0.1]
}


DATA_DIR = '../PCS_UQ/experiments/data/regression'

if not args.recompute and os.path.exists(args.cache):
    print(f'Loading cache from {args.cache}')
    with open(args.cache) as f:
        cache = json.load(f)
    ps_data = np.array(cache['ps_data'])
    sd_ratios = defaultdict(list, cache['sd_ratios'])
    rel_lengths_empirical = {
        float(k): defaultdict(list, v) for k, v in cache['rel_lengths_empirical'].items()
    }
else:
    datasets = [d for d in os.listdir(DATA_DIR) if d.startswith('data_')]

    # dataset = 'data_ca_housing'
    sd_ratios = defaultdict(list)
    rel_lengths_empirical = {0.05: defaultdict(list), 0.1: defaultdict(list)}

    for dataset in datasets:
        print(dataset)
        X_df = pd.read_csv(os.path.join(DATA_DIR, dataset, 'X.csv'))
        y = pd.read_csv(os.path.join(DATA_DIR, dataset, 'y.csv'), header=None)
        X = X_df.to_numpy()
        y = y.to_numpy().flatten()
        X = X[:5000, :]
        y = y[:5000]
        print(X.shape)
        rf = RandomForestRegressor()
        rf.fit(X, y)
        float_cols = X_df.select_dtypes(include=['float64']).columns
        is_float = np.array([True if col in float_cols else False for col in X_df.columns])
        if np.sum(is_float) == 0:
            continue
        importances = rf.feature_importances_
        important_feature_idx = np.argmax(importances * is_float)

        p_results = Parallel(n_jobs=-1)(
            delayed(_process_p)(p, X, y, important_feature_idx) for p in tqdm(ps_data)
        )
        for sd_ratio, rel_lengths in p_results:
            sd_ratios[dataset].append(sd_ratio)
            for alpha_fit in [0.05, 0.1]:
                rel_lengths_empirical[alpha_fit][dataset].append(rel_lengths[alpha_fit])

    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    print(f'Saving cache to {args.cache}')
    with open(args.cache, 'w') as f:
        json.dump({
            'ps_data': ps_data.tolist(),
            'sd_ratios': dict(sd_ratios),
            'rel_lengths_empirical': {str(k): dict(v) for k, v in rel_lengths_empirical.items()},
        }, f, indent=2)


fig, axs = plt.subplots(1, 2, figsize=(8,4), constrained_layout=True)

# plt.title('PCSI and split-conformal relative interval length')

colorbar_max = 1
for alpha in relative_lengths.keys():
    colorbar_max = max(colorbar_max, np.max(relative_lengths[alpha]), np.max(1/relative_lengths[alpha]))

lognorm = LogNorm(vmin=1/colorbar_max, vmax=colorbar_max)

for i, alpha in enumerate(relative_lengths.keys()):
    ax = axs.flatten()[i]

    pcm = ax.pcolormesh(
        tau1_edges,
        p_edges,
        relative_lengths[alpha],
        shading="auto",
        cmap="seismic",
        norm=lognorm
    )

    for dataset in sd_ratios.keys():
        x = np.array(sd_ratios[dataset])
        colors = np.array(rel_lengths_empirical[alpha][dataset])
        points = np.array([x, ps_data]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segments, cmap='seismic', norm=lognorm, linewidth=2)
        lc.set_array(colors)
        ax.add_collection(lc)

    tau1_grid, p_grid = np.meshgrid(tau1s, ps)
    cs = ax.contour(tau1_grid, p_grid, relative_lengths[alpha], levels=[1.0],
                    colors='black', linewidths=0.5, linestyles='--')

    ax.set_xscale("log")
    ax.set_xlabel(r'$\tau_1/\tau_0$')
    ax.set_ylabel(r'$p$')
    ax.set_title(r'$\alpha=' + str(alpha) + '$')

cbar = fig.colorbar(pcm)
cbar.set_label('Relative mean interval length (PCSI/conformal)')

cbar.ax.text(
    0, 1.01, "PCSI bigger",
    ha="left", va="bottom",
    transform=cbar.ax.transAxes
)

cbar.ax.text(
    0, -0.01, "Conformal bigger",
    ha="left", va="top",
    transform=cbar.ax.transAxes
)


# plt.tight_layout()
plt.savefig('figs/rel-lengths.png', bbox_inches='tight', dpi=300)
plt.show()
