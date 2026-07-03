import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from regression import PCS_Regression
from methods import _fit_quantile
from methods import run_cqr
from sklearn.base import clone

# use tex
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

np.random.seed(0)

alpha = 0.1

sigma = 10
n_samples = 200
X = np.random.normal(0, 1, size=n_samples)
beta_1 = 0
beta_2 = 10
Ybar = beta_1*X + beta_2*X**2
noise = np.random.normal(0, sigma, size=n_samples)
Y = Ybar + noise
X_calib = np.random.normal(0, 1, size=10000)
Y_calib = beta_1*X_calib + beta_2*X_calib**2 + np.random.normal(0, sigma, size=10000)
X_mat = np.vstack([np.ones(len(X)), X]).T
X_mat_calib = np.vstack([np.ones(len(X_calib)), X_calib]).T
snr = np.var(Ybar)/np.var(noise)
print(snr)

def base_scatter(X, Y):
    fig, ax = plt.subplots(figsize=(3,2))
    plt.xlim(-3, 3)
    plt.ylim(-50, 100)
    plt.scatter(X, Y, s=10, color='grey')
    plt.xticks([])
    plt.yticks([])
    plt.xlabel(r'$x$')
    plt.ylabel(r'$y$')
    return ax



ax = base_scatter(X, Y)
plt.savefig('figs/qual/quadratic-data.png', dpi=500, bbox_inches='tight')

# set seed
np.random.seed(0)

# remove x ticks and y ticks
plt.xticks([])
plt.yticks([])
plt.xlabel(r'$x$')
plt.ylabel(r'$y$')
lr = LinearRegression(fit_intercept=True)
lr.fit(X[:, np.newaxis], Y)
xspace = np.linspace(-5, 5, 100)
Y_hat = lr.predict(xspace[:, np.newaxis])
plt.plot(xspace, Y_hat, color='black', linewidth=2)
plt.savefig('figs/qual/quadratic-lr.png', dpi=500, bbox_inches='tight')
split = PCS_Regression(base_models={'lr': LinearRegression(fit_intercept=True)}, seed=100, n_boot=None, alpha=0.1, calibration_method='additive')
split.train(X[:, np.newaxis], Y)
split.calibrate(X[:, np.newaxis], Y)
intervals = split.predict(xspace[:, np.newaxis])
plt.plot(xspace, intervals[:, 1], color='blue', linewidth=2)
plt.plot(xspace, intervals[:, 0], color='blue', linewidth=2)
plt.fill_between(xspace, intervals[:, 0], intervals[:, 1], color='blue', alpha=0.2)
plt.savefig('figs/qual/quadratic-split.png', dpi=500, bbox_inches='tight')
plt.close()
ax = base_scatter(X, Y)

Y_hats = []
for b in range(100):
    # make bootstrapped dataset
    boot_idx = np.random.choice(np.arange(n_samples), size=n_samples, replace=True)
    X_boot = X[boot_idx]
    Y_boot = Y[boot_idx]
    lr = LinearRegression(fit_intercept=True)
    lr.fit(X_boot[:, np.newaxis], Y_boot)
    Y_hat = lr.predict(xspace[:, np.newaxis])
    Y_hats.append(Y_hat)
    plt.plot(xspace, Y_hat, color='black', linewidth=1, alpha=0.3)
plt.savefig('figs/qual/quadratic-boot.png', dpi=500, bbox_inches='tight')
plt.close()
ax = base_scatter(X, Y)

Y_hats = np.array(Y_hats)
plt.plot(xspace, np.quantile(Y_hats, 0.05, axis=0), color='red', linewidth=2)
plt.plot(xspace, np.quantile(Y_hats, 0.95, axis=0), color='red', linewidth=2)
plt.savefig('figs/qual/quadratic-boot-quantiles.png', dpi=500, bbox_inches='tight')
plt.close()
ax = base_scatter(X, Y)
pcs = PCS_Regression(base_models={'lr': LinearRegression(fit_intercept=True)}, seed=100, n_boot=400, alpha=0.1, calibration_method='multiplicative')
pcs.train(X[:, np.newaxis], Y)
pcs.calibrate(X[:, np.newaxis], Y)
intervals = pcs.predict(xspace[:, np.newaxis])
plt.plot(xspace, intervals[:, 1], color='blue', linewidth=2)
plt.plot(xspace, intervals[:, 0], color='blue', linewidth=2)
plt.fill_between(xspace, intervals[:, 0], intervals[:, 1], color='blue', alpha=0.2)
plt.savefig('figs/qual/quadratic-pcs.png', dpi=500, bbox_inches='tight')
plt.close()
ax = base_scatter(X, Y)
sd_estimator = Pipeline([
    ('poly', PolynomialFeatures(degree=2)),
    ('lr', LinearRegression(fit_intercept=True)),
])
# make a copy of the sd_estimator
mean_estimator = clone(sd_estimator)
studentized = PCS_Regression(
    base_models={'lr': mean_estimator}, seed=100, n_boot=None,
    alpha=alpha, calibration_method='multiplicative', sd_estimator=sd_estimator,
)
studentized.train(X[:, np.newaxis], Y)
studentized.calibrate(X[:, np.newaxis], Y)
intervals = studentized.predict(xspace[:, np.newaxis])
plt.plot(xspace, intervals[:, 1], color='blue', linewidth=2)
plt.plot(xspace, intervals[:, 0], color='blue', linewidth=2)
plt.fill_between(xspace, intervals[:, 0], intervals[:, 1], color='blue', alpha=0.2)
plt.savefig('figs/qual/quadratic-studentized.png', dpi=500, bbox_inches='tight')
plt.close()
ax = base_scatter(X, Y)
X_mat_train = np.column_stack([np.ones_like(X), X])
X_mat_test = np.column_stack([np.ones_like(xspace), xspace])
b_lo = _fit_quantile(X_mat_train, Y, alpha / 2)
b_hi = _fit_quantile(X_mat_train, Y, 1 - alpha / 2)
scores = np.maximum(X_mat_train @ b_lo - Y, Y - X_mat_train @ b_hi)
n_cal = len(Y)
q_hat = np.quantile(scores, np.ceil((1 - alpha) * (n_cal + 1)) / n_cal, method='higher')
plt.plot(xspace, X_mat_test @ b_hi + q_hat, color='blue', linewidth=2)
plt.plot(xspace, X_mat_test @ b_lo - q_hat, color='blue', linewidth=2)
plt.fill_between(xspace, X_mat_test @ b_lo - q_hat, X_mat_test @ b_hi + q_hat, color='blue', alpha=0.2)
plt.savefig('figs/qual/quadratic-cqr.png', dpi=500, bbox_inches='tight')

# asymptotic variance of the predicted mean
def mean_var(X, beta_2, sigma):
    return ((1+X**2)*sigma**2 + 2*beta_2**2 * (1 + 5*X**2)) / n_samples
