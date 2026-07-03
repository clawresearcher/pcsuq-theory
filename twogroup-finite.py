from collections import defaultdict
import numpy as np
from theory import length_pcs, length_conformal, length_lingreg
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KernelDensity
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from itertools import product

FIG_PATH = 'figs/snr'

snr = 1

xspace = np.linspace(-10, 10, 1000)
tau0 = 1
tau1_range = np.logspace(-2, 2, 11)

lengths = defaultdict(lambda: defaultdict(list))
lengths0 = defaultdict(lambda: defaultdict(list))
lengths1 = defaultdict(lambda: defaultdict(list))
covs0 = defaultdict(lambda: defaultdict(list))
covs1 = defaultdict(lambda: defaultdict(list))
for i, (alpha, p, tau1) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99], tau1_range)):
    print(tau1)
    
    q = 1-p
    lengths[(alpha, p, tau1)]['pcs'] = length_pcs(alpha, p, tau0, tau1)
    lengths[(alpha, p, tau1)]['conformal'] = length_conformal(alpha, p, tau0, tau1)
    lengths[(alpha, p, tau1)]['linreg'] = length_linreg(alpha, p, tau0, tau1)

    for method, func in zip(['pcs', 'conformal'], [length_cov_pcs_subgroups, length_cov_conformal_subgroups]):
        l0, l1, cov0, cov1 = func(alpha, p, tau0, tau1)
        lengths0[(alpha, p, tau1)][method]= l0
        lengths1[(alpha, p, tau1)][method]= l1
        covs0[(alpha, p, tau1)][method]= cov0
        covs1[(alpha, p, tau1)][method]= cov1

    for j in range(20):
        
        np.random.seed(j)
        # now simulate
        n = 1000
        X1 = np.ones(n)
        # X2 = np.random.choice([0, 1], size=n, p=[p, 1-p])
        X2 = np.array([0] * np.round(p*n, 0).astype(int) + [1] * np.round((1-p)*n, 0).astype(int))
        # shuffle X2
        np.random.shuffle(X2)
        assert len(X2) == n
        epsilon0 = np.random.normal(0, tau0, size=n)
        epsilon1 = np.random.normal(0, tau1, size=n)
        beta0 = 0
        beta1 = np.sqrt(snr * (p*(tau0**2)+(1-p)*tau1**2)/ (p*(1-p)))
        Y = beta0 + beta1*X2 + np.where(X2 == 1, epsilon1, epsilon0)

        X = np.column_stack((X1, X2))
        
        X_train = X[:100]
        y_train = Y[:100]
        X_calib = X[100:200]
        y_calib = Y[100:200]
        X_test = X[200:]
        y_test = Y[200:]
        group0 = X_test[:, 1] == 0
        group1 = X_test[:, 1] == 1
        # print(np.sum(group1))
        # assert np.sum(group1) > 0

        model = LinearRegression(fit_intercept=False)

        pcs = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=100, alpha=alpha)
        pcs.train(X_train, y_train)
        pcs.calibrate(X_calib, y_calib)
        intervals = pcs.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p, tau1)]['pcs_real'].append(np.mean(widths))
        lengths0[(alpha, p, tau1)]['pcs_real'].append(np.mean(widths[group0]))
        lengths1[(alpha, p, tau1)]['pcs_real'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p, tau1)]['pcs_real'].append(np.mean(covers[group0]))
        covs1[(alpha, p, tau1)]['pcs_real'].append(np.mean(covers[group1]))

        conformal = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=None, calibration_method='additive', alpha=alpha)
        conformal.train(X_train, y_train, loo_idx=None)
        conformal.calibrate(X_calib, y_calib)
        intervals = conformal.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p, tau1)]['conformal_real'].append(np.mean(widths))
        lengths0[(alpha, p, tau1)]['conformal_real'].append(np.mean(widths[group0]))
        lengths1[(alpha, p, tau1)]['conformal_real'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p, tau1)]['conformal_real'].append(np.mean(covers[group0]))
        covs1[(alpha, p, tau1)]['conformal_real'].append(np.mean(covers[group1]))

        # linreg = LinRegMultiplicative(alpha=alpha)
        # linreg.train(X_train, y_train)
        # linreg.calibrate(X_calib, y_calib)
        # intervals = linreg.predict(X_test)
        # lengths[(alpha, p, tau1)]['linreg_real'].append(np.mean(intervals[:,1] - intervals[:,0]))
        sd_estimator = Pipeline([('poly', PolynomialFeatures(degree=2)), ('lr', LinearRegression(fit_intercept=True))])
        conformal = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=None, calibration_method='multiplicative', alpha=alpha, sd_estimator=sd_estimator)
        conformal.train(X_train, y_train, loo_idx=None)
        conformal.calibrate(X_calib, y_calib)
        intervals = conformal.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p, tau1)]['studentized'].append(np.mean(widths))
        lengths0[(alpha, p, tau1)]['studentized'].append(np.mean(widths[group0]))
        lengths1[(alpha, p, tau1)]['studentized'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p, tau1)]['studentized'].append(np.mean(covers[group0]))
        covs1[(alpha, p, tau1)]['studentized'].append(np.mean(covers[group1]))

        sd_estimator = LinearRegression(fit_intercept=True)
        conformal = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=None, calibration_method='multiplicative', alpha=alpha, sd_estimator=sd_estimator)
        conformal.train(X_train, y_train, loo_idx=None)
        conformal.calibrate(X_calib, y_calib)
        intervals = conformal.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p, tau1)]['studentized-linear'].append(np.mean(widths))
        lengths0[(alpha, p, tau1)]['studentized-linear'].append(np.mean(widths[group0]))
        lengths1[(alpha, p, tau1)]['studentized-linear'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p, tau1)]['studentized-linear'].append(np.mean(covers[group0]))
        covs1[(alpha, p, tau1)]['studentized-linear'].append(np.mean(covers[group1]))

dicts = [lengths, lengths0, lengths1, covs0, covs1]

for d in dicts:
    for method, subdict in d.items():
        for k, v in subdict.items():
            subdict[k] = np.mean(v)


fig, axs = plt.subplots(2, 5, figsize=(10, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['pcs'] for tau1 in tau1_range], label='PCSI (theory)', color='red', linestyle='dashed')
    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['conformal'] for tau1 in tau1_range], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['pcs_real'] for tau1 in tau1_range], label='PCSI', color='red')
    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['conformal_real'] for tau1 in tau1_range], label='conformal', color='black')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['studentized'] for tau1 in tau1_range], label='studentized', color='blue')
    ax.plot(tau1_range, [lengths[(alpha, p, tau1)]['studentized-linear'] for tau1 in tau1_range], label='studentized-linear', color='green')
    # ax.plot(tau1_range, lengths[(alpha, p, tau1)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 5 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 5 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

# Create a single legend for all lines and place it below the figure in one row
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.03),
    ncol=len(handles),
    frameon=False,
)
plt.suptitle('Average length')
plt.tight_layout()
plt.savefig(f'{FIG_PATH}/lengths.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 5, figsize=(10, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['pcs'] for tau1 in tau1_range], label='PCSI (theory)', color='red', linestyle='dashed')
    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['conformal'] for tau1 in tau1_range], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['pcs_real'] for tau1 in tau1_range], label='PCSI', color='red')
    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['conformal_real'] for tau1 in tau1_range], label='conformal', color='black')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['studentized'] for tau1 in tau1_range], label='studentized', color='blue')
    ax.plot(tau1_range, [lengths0[(alpha, p, tau1)]['studentized-linear'] for tau1 in tau1_range], label='studentized-linear', color='green')
    # ax.plot(tau1_range, lengths[(alpha, p, tau1)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 5 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 5 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

# Create a single legend for all lines and place it below the figure in one row
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.03),
    ncol=len(handles),
    frameon=False,
)
plt.suptitle('Group 0 length')
plt.tight_layout()
plt.savefig(f'{FIG_PATH}/lengths0.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 5, figsize=(10, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['pcs'] for tau1 in tau1_range], label='PCSI (theory)', color='red', linestyle='dashed')
    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['conformal'] for tau1 in tau1_range], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['pcs_real'] for tau1 in tau1_range], label='PCSI', color='red')
    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['conformal_real'] for tau1 in tau1_range], label='conformal', color='black')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['studentized'] for tau1 in tau1_range], label='studentized', color='blue')
    ax.plot(tau1_range, [lengths1[(alpha, p, tau1)]['studentized-linear'] for tau1 in tau1_range], label='studentized-linear', color='green')

    # ax.plot(tau1_range, lengths[(alpha, p, tau1)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 5 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 5 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

# Create a single legend for all lines and place it below the figure in one row
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.03),
    ncol=len(handles),
    frameon=False,
)
plt.suptitle('Group 1 length')
plt.tight_layout()
plt.savefig(f'{FIG_PATH}/lengths1.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 5, figsize=(10, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['pcs'] for tau1 in tau1_range], label='PCSI (theory)', color='red', linestyle='dashed')
    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['conformal'] for tau1 in tau1_range], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')
    
    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['pcs_real'] for tau1 in tau1_range], label='PCSI', color='red')
    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['conformal_real'] for tau1 in tau1_range], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    # ax.plot(tau1_range, covs0[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')
    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['studentized'] for tau1 in tau1_range], label='studentized', color='blue')
    ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['studentized-linear'] for tau1 in tau1_range], label='studentized-linear', color='green')
    # ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['pcsdensity_real'] for tau1 in tau1_range], label='PCSI (weighted)', color='green')

    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    # ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 5 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 5 == 0:
        ax.set_ylabel(r'Coverage')
    else:
        ax.set_ylabel('')
    ax.axhline(1-alpha, color='gray', linestyle=':')

# Create a single legend for all lines and place it below the figure in one row
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.03),
    ncol=len(handles),
    frameon=False,
)
plt.suptitle('Group 0 coverage')
plt.tight_layout()
plt.savefig(f'{FIG_PATH}/covs0.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 5, figsize=(10, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.01, 0.1, 0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['pcs'] for tau1 in tau1_range], label='PCSI (theory)', color='red', linestyle='dashed')
    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['conformal'] for tau1 in tau1_range], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')
    
    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['pcs_real'] for tau1 in tau1_range], label='PCSI', color='red')
    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['conformal_real'] for tau1 in tau1_range], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    # ax.plot(tau1_range, covs0[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')
    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['studentized'] for tau1 in tau1_range], label='studentized', color='blue')
    ax.plot(tau1_range, [covs1[(alpha, p, tau1)]['studentized-linear'] for tau1 in tau1_range], label='studentized-linear', color='green')

    # ax.plot(tau1_range, [covs0[(alpha, p, tau1)]['pcsdensity_real'] for tau1 in tau1_range], label='PCSI (weighted)', color='green')

    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    # ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 5 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 5 == 0:
        ax.set_ylabel(r'Coverage')
    else:
        ax.set_ylabel('')
    ax.axhline(1-alpha, color='gray', linestyle=':')

# Create a single legend for all lines and place it below the figure in one row
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.03),
    ncol=len(handles),
    frameon=False,
)
plt.suptitle('Group 1 coverage')
plt.tight_layout()
plt.savefig(f'{FIG_PATH}/covs1.png', bbox_inches='tight', dpi=300)
plt.show()
