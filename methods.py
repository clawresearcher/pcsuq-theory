import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from scipy.optimize import minimize
from scipy.stats import norm
from regression import PCS_Regression
from linregmulti import LinRegMultiplicative
from clear import CLEAR_Regression


def _fit_quantile(X, y, q):
    def pinball_and_grad(b):
        r = y - X @ b
        loss = np.where(r >= 0, q * r, (q - 1) * r).mean()
        grad = -X.T @ np.where(r >= 0, q, q - 1) / len(y)
        return loss, grad
    res = minimize(pinball_and_grad, np.zeros(X.shape[1]), method='L-BFGS-B', jac=True)
    return res.x


def run_pcs(X_train, y_train, X_calib, y_calib, X_test, alpha, n_boot=100):
    model = LinearRegression(fit_intercept=False)
    pcs = PCS_Regression(base_models={'lr': model}, seed=100, n_boot=n_boot, alpha=alpha)
    pcs.train(X_train, y_train)
    pcs.calibrate(X_calib, y_calib)
    return pcs.predict(X_test)


def run_conformal(X_train, y_train, X_calib, y_calib, X_test, alpha):
    model = LinearRegression(fit_intercept=False)
    conformal = PCS_Regression(
        base_models={'lr': model}, seed=100, n_boot=None,
        calibration_method='additive', alpha=alpha,
    )
    conformal.train(X_train, y_train, loo_idx=None)
    conformal.calibrate(X_calib, y_calib)
    return conformal.predict(X_test)


def run_studentized(X_train, y_train, X_calib, y_calib, X_test, alpha):
    model = LinearRegression(fit_intercept=False)
    sd_estimator = Pipeline([
        ('poly', PolynomialFeatures(degree=2)),
        ('lr', LinearRegression(fit_intercept=True)),
    ])
    conformal = PCS_Regression(
        base_models={'lr': model}, seed=100, n_boot=None,
        calibration_method='multiplicative', alpha=alpha, sd_estimator=sd_estimator,
    )
    conformal.train(X_train, y_train, loo_idx=None)
    conformal.calibrate(X_calib, y_calib)
    return conformal.predict(X_test)


def run_studentized_linear(X_train, y_train, X_calib, y_calib, X_test, alpha):
    model = LinearRegression(fit_intercept=False)
    sd_estimator = LinearRegression(fit_intercept=True)
    conformal = PCS_Regression(
        base_models={'lr': model}, seed=100, n_boot=None,
        calibration_method='multiplicative', alpha=alpha, sd_estimator=sd_estimator,
    )
    conformal.train(X_train, y_train, loo_idx=None)
    conformal.calibrate(X_calib, y_calib)
    return conformal.predict(X_test)


def run_simple(X_train, y_train, X_calib, y_calib, X_test, alpha):
    z = norm.ppf(1 - alpha / 2)
    mean0 = np.mean(y_train[X_train[:, 1] == 0])
    mean1 = np.mean(y_train[X_train[:, 1] == 1])
    std0 = np.std(y_train[X_train[:, 1] == 0])
    std1 = np.std(y_train[X_train[:, 1] == 1])
    intervals = np.array([
        [mean0 - z * std0, mean0 + z * std0] if g == 0 else [mean1 - z * std1, mean1 + z * std1]
        for g in X_test[:, 1].astype(int)
    ])
    return intervals


def run_linreg(X_train, y_train, X_calib, y_calib, X_test, alpha):
    linreg = LinRegMultiplicative(alpha=alpha)
    linreg.train(X_train, y_train)
    linreg.calibrate(X_calib, y_calib)
    return linreg.predict(X_test)


def run_clear(X_train, y_train, X_calib, y_calib, X_test, alpha):
    clear = CLEAR_Regression(
        alpha=alpha, n_bootstraps=50, model='poly', degree=1, random_state=100,
    )
    clear.train(X_train, y_train)
    clear.calibrate(X_calib, y_calib)
    return clear.predict(X_test)


def run_cqr(X_train, y_train, X_calib, y_calib, X_test, alpha):
    lo, hi = alpha / 2, 1 - alpha / 2
    b_lo = _fit_quantile(X_train, y_train, lo)
    b_hi = _fit_quantile(X_train, y_train, hi)

    scores = np.maximum(
        X_calib @ b_lo - y_calib,
        y_calib - X_calib @ b_hi,
    )
    n = len(y_calib)
    q_hat = np.quantile(scores, np.ceil((1 - alpha) * (n + 1)) / n, method='higher')

    return np.column_stack([X_test @ b_lo - q_hat, X_test @ b_hi + q_hat])


METHOD_REGISTRY = {
    'pcs': run_pcs,
    'conformal': run_conformal,
    'studentized': run_studentized,
    'studentized-linear': run_studentized_linear,
    'simple': run_simple,
    'linreg': run_linreg,
    'cqr': run_cqr,
    'clear': run_clear,
}
