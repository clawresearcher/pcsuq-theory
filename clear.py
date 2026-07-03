"""
CLEAR: Calibrated Learning for Epistemic and Aleatoric Risk (simplified).

Epistemic uncertainty: bootstrap ensemble (RF or polynomial linear regression).
Aleatoric uncertainty: bootstrap quantile ensemble (QRF or polynomial quantile regression).
Calibration: joint lambda/gamma search minimising pinball loss on a held-out
             calibration set (conformal framing).

API mirrors PCS_Regression: train() → calibrate() → predict().
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from quantile_forest import RandomForestQuantileRegressor


def _ensemble_bounds(preds, lower_q, upper_q):
    """Aggregate (n_models, n_samples) ensemble into (median, lower, upper)."""
    median = np.median(preds, axis=0)
    lower = np.quantile(preds, lower_q, axis=0, method='higher')
    upper = np.quantile(preds, upper_q, axis=0, method='higher')
    return median, np.minimum(lower, median), np.maximum(upper, median)


class CLEAR_Regression:
    """
    Prediction intervals combining epistemic and aleatoric uncertainty with
    joint conformal calibration.

    Parameters
    ----------
    alpha : float
        Target miscoverage rate (two-sided). Default 0.1 → 90 % coverage.
    n_bootstraps : int
        Bootstrap replicates for both epistemic and aleatoric models.
    n_estimators : int
        Trees per RF / QRF (ignored when model='poly').
    model : {'rf', 'poly'}
        Base model family. 'rf' uses RandomForest/QRF; 'poly' uses polynomial
        linear/quantile regression.
    degree : int
        Polynomial degree (only used when model='poly').
    random_state : int or None
    n_jobs : int
        Passed to RF / QRF (per-model parallelism, ignored when model='poly').
    """

    def __init__(self, alpha=0.1, n_bootstraps=30, n_estimators=100,
                 model='rf', degree=6, random_state=None, n_jobs=1):
        self.alpha = alpha
        self.n_bootstraps = n_bootstraps
        self.n_estimators = n_estimators
        self.model = model
        self.degree = degree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.lower_q = alpha / 2
        self.upper_q = 1 - alpha / 2
        self.optimal_lambda = None
        self.gamma = None

    # ── Model factories ───────────────────────────────────────────────────────

    def _make_ep_model(self, seed):
        if self.model == 'poly':
            return Pipeline([
                ('poly', PolynomialFeatures(degree=self.degree, include_bias=True)),
                ('lr',   LinearRegression()),
            ])
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=10,
            n_jobs=self.n_jobs,
            random_state=seed,
        )

    def _make_al_model(self, q, seed):
        if self.model == 'poly':
            return Pipeline([
                ('poly', PolynomialFeatures(degree=self.degree, include_bias=True)),
                ('qr',   QuantileRegressor(quantile=q, alpha=1e-4, solver='highs')),
            ])
        return RandomForestQuantileRegressor(
            n_estimators=self.n_estimators,
            default_quantiles=q,
            min_samples_leaf=10,
            n_jobs=self.n_jobs,
            random_state=seed,
        )

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, X, y):
        """Fit epistemic bootstrap ensemble and aleatoric bootstrap quantile ensemble."""
        X, y = np.asarray(X), np.asarray(y).ravel()
        rng = np.random.default_rng(self.random_state)

        # Epistemic: n_bootstraps point-predictors on bootstrap samples
        self.ep_models_ = []
        for _ in range(self.n_bootstraps):
            seed = int(rng.integers(0, 2**31))
            idx = rng.choice(len(y), size=len(y), replace=True)
            m = self._make_ep_model(seed)
            m.fit(X[idx], y[idx])
            self.ep_models_.append(m)

        # Aleatoric: n_bootstraps quantile-predictors on bootstrap samples
        self.al_lower_models_ = []
        self.al_median_models_ = []
        self.al_upper_models_ = []
        for _ in range(self.n_bootstraps):
            seed = int(rng.integers(0, 2**31))
            idx = rng.choice(len(y), size=len(y), replace=True)
            for store, q in [
                (self.al_lower_models_,  self.lower_q),
                (self.al_median_models_, 0.5),
                (self.al_upper_models_,  self.upper_q),
            ]:
                m = self._make_al_model(q, seed)
                m.fit(X[idx], y[idx])
                store.append(m)

        return self

    # ── Internal prediction helpers ───────────────────────────────────────────

    def _predict_epistemic(self, X):
        """Returns (median, lower, upper) from the bootstrap RF ensemble."""
        preds = np.stack([m.predict(X) for m in self.ep_models_])  # (n_boot, n)
        return _ensemble_bounds(preds, self.lower_q, self.upper_q)

    def _predict_aleatoric(self, X):
        """Returns (median, lower, upper) aggregated from bootstrap QRF models."""
        lowers  = np.stack([m.predict(X) for m in self.al_lower_models_])
        medians = np.stack([m.predict(X) for m in self.al_median_models_])
        uppers  = np.stack([m.predict(X) for m in self.al_upper_models_])
        # enforce monotonicity per model before aggregation
        uppers = np.maximum(uppers, medians)
        lowers = np.minimum(lowers, medians)
        median = np.median(medians, axis=0)
        lower  = np.median(lowers,  axis=0)
        upper  = np.median(uppers,  axis=0)
        return median, lower, upper

    def _combined_devs(self, lam, al_left, al_right, ep_left, ep_right):
        return al_left + lam * ep_left, al_right + lam * ep_right

    def _pinball_loss(self, y, lo, hi):
        tL, tU = self.lower_q, self.upper_q
        loss_lo = np.where(y < lo, (1 - tL) * (lo - y), tL * (y - lo))
        loss_hi = np.where(y < hi, (1 - tU) * (hi - y), tU * (y - hi))
        return np.mean(loss_lo + loss_hi) / 2

    # ── Calibration ───────────────────────────────────────────────────────────

    def calibrate(self, X, y):
        """Find optimal lambda and gamma via pinball-loss minimisation."""
        X, y = np.asarray(X), np.asarray(y).ravel()

        ep_med, ep_lo, ep_hi = self._predict_epistemic(X)
        al_med, al_lo, al_hi = self._predict_aleatoric(X)

        al_left  = al_med - al_lo
        al_right = al_hi  - al_med
        ep_left  = ep_med - ep_lo
        ep_right = ep_hi  - ep_med

        n = len(y)
        conf_level = min((1 - self.alpha) * (1 + 1 / n), 1.0)
        eps = 1e-8

        lambdas = np.concatenate([
            np.linspace(0, 0.09, 10),
            np.logspace(-1, 2, 4001),
        ])
        best_loss = np.inf

        for lam in lambdas:
            left_dev, right_dev = self._combined_devs(
                lam, al_left, al_right, ep_left, ep_right
            )
            scores = np.maximum(
                (ep_med - y) / np.maximum(left_dev,  eps),
                (y - ep_med) / np.maximum(right_dev, eps),
            )
            gamma = np.quantile(scores, conf_level, method='higher')
            lo = ep_med - gamma * left_dev
            hi = ep_med + gamma * right_dev
            loss = self._pinball_loss(y, lo, hi)
            if loss < best_loss:
                best_loss = loss
                self.optimal_lambda = lam
                self.gamma = gamma

        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, X, return_mid=False):
        """Return calibrated prediction intervals (and optionally the epistemic median)."""
        if self.gamma is None:
            raise RuntimeError("Call calibrate() before predict().")
        X = np.asarray(X)

        ep_med, ep_lo, ep_hi = self._predict_epistemic(X)
        al_med, al_lo, al_hi = self._predict_aleatoric(X)

        al_left  = al_med - al_lo
        al_right = al_hi  - al_med
        ep_left  = ep_med - ep_lo
        ep_right = ep_hi  - ep_med

        left_dev, right_dev = self._combined_devs(
            self.optimal_lambda, al_left, al_right, ep_left, ep_right
        )
        lo = ep_med - self.gamma * left_dev
        hi = ep_med + self.gamma * right_dev

        intervals = np.column_stack([lo, hi])
        if return_mid:
            return intervals, ep_med
        return intervals
