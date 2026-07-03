import numpy as np
from sklearn.linear_model import LinearRegression
from regression import PCS_Regression
from itertools import product


from collections import defaultdict
# shared x and y

xspace = np.linspace(-10, 10, 1000)
tau0 = 1

lengths = defaultdict(lambda: defaultdict(list))
lengths0 = defaultdict(lambda: defaultdict(list))
lengths1 = defaultdict(lambda: defaultdict(list))
covs0 = defaultdict(lambda: defaultdict(list))
covs1 = defaultdict(lambda: defaultdict(list))
for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):

    tau1_range = np.logspace(-2, 2, 13)
    for tau1 in tau1_range:
        print(tau1)
        q = 1-p

        # lengths[(alpha, p)]['pcs'].append(length_pcs(alpha, p, tau0, tau1))
        # lengths[(alpha, p)]['conformal'].append(length_conformal(alpha, p, tau0, tau1))
        # lengths[(alpha, p)]['linreg'].append(length_linreg(alpha, p, tau0, tau1))

        # for method, func in zip(['pcs', 'conformal'], [length_cov_pcs_subgroups, length_cov_conformal_subgroups]):
        #     l0, l1, cov0, cov1 = func(alpha, p, tau0, tau1)
        #     lengths0[(alpha, p)][method].append(l0)
        #     lengths1[(alpha, p)][method].append(l1)
        #     covs0[(alpha, p)][method].append(cov0)
        #     covs1[(alpha, p)][method].append(cov1)

        # now simulate
        n = 9000
        X1 = np.ones(n)
        # X2 = np.random.choice([0, 1], size=n, p=[p, 1-p])
        X2 = np.array([0] * np.round(p*n, 0).astype(int) + [1] * np.round((1-p)*n, 0).astype(int))
        # shuffle X2
        np.random.shuffle(X2)
        assert len(X2) == n
        epsilon0 = np.random.poisson(np.sqrt(tau0), size=n)
        epsilon1 = np.random.poisson(np.sqrt(tau1), size=n)
        # epsilon0 = np.random.normal(0, tau0, size=n)
        # epsilon1 = np.random.normal(0, tau1, size=n)
        beta0 = 5
        beta1 = 10
        Y = beta0 + beta1*X2 + np.where(X2 == 1, epsilon1, epsilon0)

        X = np.column_stack((X1, X2))

        
        X_train = X[:n//3]
        y_train = Y[:n//3]
        X_calib = X[n//3:2*n//3]
        y_calib = Y[n//3:2*n//3]
        X_test = X[2*n//3:]
        y_test = Y[2*n//3:]
        group0 = X_test[:, 1] == 0
        group1 = X_test[:, 1] == 1

        model = LinearRegression(fit_intercept=False)

        pcs = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=100, alpha=alpha)
        pcs.train(X_train, y_train)
        pcs.calibrate(X_calib, y_calib)
        intervals = pcs.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p)]['pcs_real'].append(np.mean(widths))
        lengths0[(alpha, p)]['pcs_real'].append(np.mean(widths[group0]))
        lengths1[(alpha, p)]['pcs_real'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p)]['pcs_real'].append(np.mean(covers[group0]))
        covs1[(alpha, p)]['pcs_real'].append(np.mean(covers[group1]))

        conformal = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=None, calibration_method='additive', alpha=alpha)
        conformal.train(X_train, y_train, loo_idx=None)
        conformal.calibrate(X_calib, y_calib)
        intervals = conformal.predict(X_test)
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p)]['conformal_real'].append(np.mean(widths))
        lengths0[(alpha, p)]['conformal_real'].append(np.mean(widths[group0]))
        lengths1[(alpha, p)]['conformal_real'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p)]['conformal_real'].append(np.mean(covers[group0]))
        covs1[(alpha, p)]['conformal_real'].append(np.mean(covers[group1]))

        linreg = LinRegMultiplicative(alpha=alpha)
        linreg.train(X_train, y_train)
        linreg.calibrate(X_calib, y_calib)
        intervals = linreg.predict(X_test)
        lengths[(alpha, p)]['linreg_real'].append(np.mean(intervals[:,1] - intervals[:,0]))

        mean0 = np.mean(y_train[X_train[:, 1]==0])
        mean1 = np.mean(y_train[X_train[:, 1]==1])
        std0 = np.std(y_train[X_train[:, 1]==0])
        std1 = np.std(y_train[X_train[:, 1]==1])
        z = norm.ppf(1-alpha/2)

        interval0 = mean0 - z*std0, mean0 + z*std0
        interval1 = mean1 - z*std1, mean1 + z*std1
        intervals = np.array([[interval0, interval1][i] for i in X_test[:, 1].astype(int)])
        widths = intervals[:, 1] - intervals[:, 0]
        lengths[(alpha, p)]['simple_real'].append(np.mean(widths))
        lengths0[(alpha, p)]['simple_real'].append(np.mean(widths[group0]))
        lengths1[(alpha, p)]['simple_real'].append(np.mean(widths[group1]))
        covers = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        covs0[(alpha, p)]['simple_real'].append(np.mean(covers[group0]))
        covs1[(alpha, p)]['simple_real'].append(np.mean(covers[group1]))
        

fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, lengths[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, lengths[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, lengths[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, lengths[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, lengths[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, lengths[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

axs[0, 0].legend(frameon=False)
plt.tight_layout()
plt.savefig('poisson/lengths.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, lengths0[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, lengths0[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, lengths0[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, lengths0[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

axs[0, 0].legend(frameon=False)
plt.suptitle('Group 0 length')
plt.tight_layout()
plt.savefig('poisson/lengths0.png', bbox_inches='tight', dpi=300)
plt.show()

fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, lengths1[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, lengths1[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, lengths1[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, lengths1[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    ax.plot(tau1_range, lengths1[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, lengths1[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Mean interval length')
    else:
        ax.set_ylabel('')

axs[0, 0].legend(frameon=False)
plt.suptitle('Group 1 length')
plt.tight_layout()
plt.savefig('poisson/lengths1.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, covs0[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, covs0[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')
    
    ax.plot(tau1_range, covs0[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, covs0[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    # ax.plot(tau1_range, covs0[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')
    ax.plot(tau1_range, covs0[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, covs0[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')

    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    # ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Coverage')
    else:
        ax.set_ylabel('')
    ax.axhline(1-alpha, color='gray', linestyle=':')

axs[0, 0].legend(frameon=False)
plt.suptitle('Group 0 coverage')
plt.tight_layout()
plt.savefig('poisson/covs0.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, covs1[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, covs1[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, covs1[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, covs1[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    # ax.plot(tau1_range, covs1[(alpha, p)]['pcsdensity_real'], label='PCSI (density)', color='green')
    ax.plot(tau1_range, covs1[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, covs1[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    # ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Coverage')
    else:
        ax.set_ylabel('')
    ax.axhline(1-alpha, color='gray', linestyle=':')

axs[0, 0].legend(frameon=False)
plt.suptitle('Group 1 coverage')
plt.tight_layout()
plt.savefig('poisson/covs1.png', bbox_inches='tight', dpi=300)
plt.show()


fig, axs = plt.subplots(2, 3, figsize=(8, 6), sharex=True, sharey=True)


for i, (alpha, p) in enumerate(product([0.05, 0.2], [0.5, 0.9, 0.99])):
    ax = axs.flatten()[i]

    # ax.plot(tau1_range, covs1[(alpha, p)]['pcs'], label='PCSI (theory)', color='red', linestyle='dashed')
    # ax.plot(tau1_range, covs1[(alpha, p)]['conformal'], label='conformal (theory)', color='black', linestyle='dashed')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg'], label='linreg (theory)', color='blue', linestyle='dashed')

    ax.plot(tau1_range, covs1[(alpha, p)]['pcs_real'], label='PCSI', color='red')
    ax.plot(tau1_range, covs1[(alpha, p)]['conformal_real'], label='conformal', color='black')
    # ax.plot(tau1_range, lengths0[(alpha, p)]['linreg_real'], label='linreg', color='blue')
    # ax.plot(tau1_range, covs1[(alpha, p)]['pcsdensity_real'], label='PCSI (density)', color='green')
    ax.plot(tau1_range, covs1[(alpha, p)]['simple_real'], label='studentized', color='blue')
    # ax.plot(tau1_range, covs1[(alpha, p)]['pcsdensity_real'], label='PCSI (weighted)', color='green')


    ax.set_title(r'$\alpha=' + str(alpha) + '$, $p=' + str(p) + '$')
    ax.set_xscale('log')
    # ax.set_yscale('log')
    # point ticks inwards and add top and right ticks (both minor and major)
    ax.tick_params(direction='in', top=True, right=True, which='both')

    # Add x-axis label only on the bottom row (axes 3, 4, 5)
    if i // 3 == 1:
        ax.set_xlabel(r'$\tau_1$')
    else:
        ax.set_xlabel('')

    # Add y-axis label only on the leftmost column (axes 0, 3)
    if i % 3 == 0:
        ax.set_ylabel(r'Coverage')
    else:
        ax.set_ylabel('')
    ax.axhline(1-alpha, color='gray', linestyle=':')

axs[0, 0].legend(frameon=False)
plt.suptitle('Group 1 coverage')
plt.tight_layout()
plt.savefig('poisson/covs1.png', bbox_inches='tight', dpi=300)
plt.show()
