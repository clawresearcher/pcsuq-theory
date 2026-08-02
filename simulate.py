import argparse
import multiprocessing
import os
import sys
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
from itertools import product

from dgp import DGP_REGISTRY
from methods import METHOD_REGISTRY
from theory import (
    length_pcs, length_conformal,
    length_cov_pcs_subgroups, length_cov_conformal_subgroups,
)
from plot import plot_grid

METHOD_KWARGS = {
    'pcs': {'n_boot': 50},
    'pcs-plus': {'n_boot': 50},
    'pcsuq-plus': {'n_boot': 50},
}

def parse_tau1_grid(s):
    if s.startswith('logspace:'):
        _, start, stop, num = s.split(':')
        return np.logspace(float(start), float(stop), int(num))
    return np.array([float(x) for x in s.split()])


def _worker(task):
    alpha, p, tau1, rep, seed_base, n, n_test, n_train, n_calib, dgp_key, methods_list = task
    tau0 = 1
    dgp_fn = DGP_REGISTRY[dgp_key]
    seed = seed_base + rep
    X, y = dgp_fn(n + n_test, p, tau0, tau1, seed=seed)

    X_train, y_train = X[:n_train], y[:n_train]
    X_calib = X[n_train:n_train + n_calib]
    y_calib = y[n_train:n_train + n_calib]
    X_test, y_test = X[n_train + n_calib:], y[n_train + n_calib:]

    group0 = X_test[:, 1] == 0
    group1 = X_test[:, 1] == 1

    rows = []
    for method_name in methods_list:
        method_fn = METHOD_REGISTRY[method_name]
        method_kwargs = METHOD_KWARGS.get(method_name, {})
        intervals = method_fn(X_train, y_train, X_calib, y_calib, X_test, alpha, **method_kwargs)
        widths = intervals[:, 1] - intervals[:, 0]
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])

        base = {'alpha': alpha, 'p': p, 'tau1': tau1, 'seed': seed, 'method': method_name}
        rows.append({**base, 'group': 'all', 'metric': 'length',   'value': np.mean(widths)})
        if group0.any():
            rows.append({**base, 'group': '0', 'metric': 'length',   'value': np.mean(widths[group0])})
            rows.append({**base, 'group': '0', 'metric': 'coverage', 'value': np.mean(covers[group0])})
        if group1.any():
            rows.append({**base, 'group': '1', 'metric': 'length',   'value': np.mean(widths[group1])})
            rows.append({**base, 'group': '1', 'metric': 'coverage', 'value': np.mean(covers[group1])})
    return rows


def run_simulation(args, tau1_range, n_train, n_calib, n_test, n_jobs):
    methods_list = args.methods.split(',')
    combos = list(product(args.alphas, args.p_grid, tau1_range))
    tasks = [
        (alpha, p, tau1, rep, args.seed, args.n, n_test, n_train, n_calib, args.dgp, methods_list)
        for (alpha, p, tau1), rep in product(combos, range(args.n_reps))
    ]
    n_tasks = len(tasks)
    all_rows = []
    with multiprocessing.Pool(processes=n_jobs) as pool:
        for i, rows in enumerate(pool.imap_unordered(_worker, tasks), 1):
            all_rows.extend(rows)
            print(f'[{i}/{n_tasks}] done', end='\r', flush=True)
    print()
    return pd.DataFrame(all_rows)


def compute_theory(alphas, p_grid, tau1_range):
    tau0 = 1
    rows = []
    for alpha, p, tau1 in product(alphas, p_grid, tau1_range):
        base = {'alpha': alpha, 'p': p, 'tau1': tau1}
        rows.append({**base, 'method': 'pcs',       'group': 'all', 'metric': 'length', 'value': length_pcs(alpha, p, tau0, tau1)})
        rows.append({**base, 'method': 'conformal', 'group': 'all', 'metric': 'length', 'value': length_conformal(alpha, p, tau0, tau1)})

        l0_p, l1_p, c0_p, c1_p = length_cov_pcs_subgroups(alpha, p, tau0, tau1)
        l0_c, l1_c, c0_c, c1_c = length_cov_conformal_subgroups(alpha, p, tau0, tau1)

        for method, l0, l1, c0, c1 in [('pcs', l0_p, l1_p, c0_p, c1_p), ('conformal', l0_c, l1_c, c0_c, c1_c)]:
            rows.append({**base, 'method': method, 'group': '0', 'metric': 'length',   'value': l0})
            rows.append({**base, 'method': method, 'group': '1', 'metric': 'length',   'value': l1})
            rows.append({**base, 'method': method, 'group': '0', 'metric': 'coverage', 'value': c0})
            rows.append({**base, 'method': method, 'group': '1', 'metric': 'coverage', 'value': c1})

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='Unified simulation entry point')
    parser.add_argument('--dgp',        default='gaussian', choices=['gaussian', 'poisson'])
    parser.add_argument('--n',          type=int,   default=1000)
    parser.add_argument('--n-test',     type=int,   default=1000)
    parser.add_argument('--n-reps',     type=int,   default=10)
    parser.add_argument('--train-frac', type=float, default=0.5)
    parser.add_argument('--p-grid',     nargs='+',  type=float, default=[0.05, 0.1, 0.5, 0.9, 0.95])
    parser.add_argument('--tau1-grid',  default='logspace:-2:2:11',
                        help='"logspace:start:stop:num" or space-separated floats')
    parser.add_argument('--alphas',     nargs='+',  type=float, default=[0.05, 0.1])
    parser.add_argument('--methods',    default='pcs,pcs-plus,conformal,studentized,studentized-linear',
                        help='Comma-separated method names')
    parser.add_argument('--no-theory',  action='store_true',
                        help='Suppress theory overlay lines')
    parser.add_argument('--n-jobs',     type=int,   default=-1,
                        help='Parallel workers (-1 = up to 5 CPUs)')
    parser.add_argument('--name',    default=None,
                        help='Output directory (default: results/<timestamp>/)')
    parser.add_argument('--seed',       type=int,   default=0)
    parser.add_argument('--results-file', default=None,
                        help='CSV path for raw results (default: <name>/results.csv)')
    args = parser.parse_args()

    tau1_range = parse_tau1_grid(args.tau1_grid)

    if args.name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.name = os.path.join('results', timestamp)
    else:
        args.name = os.path.join('results', args.name)
    os.makedirs(args.name, exist_ok=True)

    n_train = int(args.n * args.train_frac)
    n_calib = args.n - n_train
    n_test = args.n_test
    methods_list = args.methods.split(',')

    requested_n_jobs = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs
    n_jobs = max(1, min(requested_n_jobs, 5))
    n_combos = len(args.alphas) * len(args.p_grid) * len(tau1_range)
    print('=== simulate.py ===')
    print(f'  DGP:      {args.dgp}')
    print(f'  n={args.n}  train={n_train}  calib={n_calib}  test={n_test}  reps={args.n_reps}')
    print(f'  alphas:   {args.alphas}')
    print(f'  p_grid:   {args.p_grid}')
    print(f'  tau1:     {tau1_range[0]:.4g} … {tau1_range[-1]:.4g}  ({len(tau1_range)} values)')
    print(f'  methods:  {methods_list}')
    print(f'  combos:   {n_combos}  ({n_combos * args.n_reps} total runs)')
    print(f'  n_jobs:   {n_jobs}')
    print(f'  name:     {args.name}')
    print(f'  seed:     {args.seed}')
    print()

    params = {
        'dgp':        args.dgp,
        'n':          args.n,
        'n_test':     args.n_test,
        'n_reps':     args.n_reps,
        'train_frac': args.train_frac,
        'n_train':    n_train,
        'n_calib':    n_calib,
        'alphas':     args.alphas,
        'p_grid':     args.p_grid,
        'tau1_grid':  args.tau1_grid,
        'tau1_range': tau1_range.tolist(),
        'methods':    methods_list,
        'no_theory':  args.no_theory,
        'seed':       args.seed,
        'name':       args.name,
    }
    params_path = os.path.join(args.name, 'params.yaml')
    with open(params_path, 'w') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)
    print(f'Parameters saved to {params_path}')

    cmd_path = os.path.join(args.name, 'run.sh')
    with open(cmd_path, 'w') as f:
        f.write('python ' + ' '.join(sys.argv) + '\n')
    os.chmod(cmd_path, 0o755)
    print(f'Command saved to {cmd_path}')

    results_file = args.results_file or os.path.join(args.name, 'results.csv')
    theory_file = os.path.join(args.name, 'theory.csv')

    if os.path.exists(results_file):
        print(f'Loading existing results from {results_file}')
    else:
        df = run_simulation(args, tau1_range, n_train, n_calib, n_test, n_jobs)
        df.to_csv(results_file, index=False)
        print(f'Results saved to {results_file}')

    df = pd.read_csv(results_file)

    theory_df = None
    if not args.no_theory:
        if os.path.exists(theory_file):
            print(f'Loading existing theory from {theory_file}')
            theory_df = pd.read_csv(theory_file)
        else:
            theory_df = compute_theory(args.alphas, args.p_grid, tau1_range)
            theory_df.to_csv(theory_file, index=False)
            print(f'Theory saved to {theory_file}')

    plot_configs = [
        ('length',   'all', 'log',    'lengths.png'),
        ('length',   '0',   'log',    'lengths0.png'),
        ('length',   '1',   'log',    'lengths1.png'),
        ('coverage', '0',   'linear', 'covs0.png'),
        ('coverage', '1',   'linear', 'covs1.png'),
    ]
    print()
    for metric, group, yscale, fname in plot_configs:
        if df[(df['metric'] == metric) & (df['group'] == group)].empty:
            continue
        out_path = os.path.join(args.name, fname)
        plot_grid(
            df=df,
            metric=metric,
            group=group,
            alphas=args.alphas,
            p_values=args.p_grid,
            tau1_range=tau1_range,
            methods=methods_list,
            theory_df=theory_df,
            yscale=yscale,
            out_path=out_path,
        )
        print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
