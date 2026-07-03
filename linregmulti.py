import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import norm

class LinRegMultiplicative():
    def __init__(self, alpha):
        self.alpha = alpha
    
    def train(self, X, y):
        self.model = LinearRegression(fit_intercept=False)
        self.model.fit(X, y)
        
        self.betahat = self.model.coef_
        self.sigmahat = np.sqrt(np.mean((y - self.model.predict(X))**2))
        # X_mat = np.column_stack((np.ones(X.shape[0]), X))
        X_mat = X
        # print(X_mat.shape)
        self.XtXinv = np.linalg.inv(X_mat.T @ X_mat)

    def get_intervals(self, X):
        # X_mat = np.column_stack((np.ones(X.shape[0]), X))
        X_mat = X
        # print(X_mat.shape)
        # print(self.betahat.shape)
        y_pred = X_mat @ self.betahat
        y_pred_var = self.sigmahat**2 * np.sum(X_mat * (X_mat @ self.XtXinv), axis=1)
        assert y_pred_var.shape == (X.shape[0],)
        y_pred_std = np.sqrt(y_pred_var)
        z = norm.ppf(1-self.alpha/2)
        return y_pred - z * y_pred_std, y_pred + z * y_pred_std
    
    def calibrate(self, X, y):
        # multiplicative calibration
        lower, upper = self.get_intervals(X)
        median = lower + (upper - lower) / 2
        gamma_min = 1
        gamma_max = 1000
        tol = 1e-6

        left, right = gamma_min, gamma_max
        best_gamma = gamma_max
        target = 1 - self.alpha

        while right - left > tol:
            gamma = (left + right) / 2
            lb = median - gamma * (median - lower)
            ub = median + gamma * (upper - median)
            mask = ~np.isnan(lb) & ~np.isnan(ub)
            if mask.sum() == 0:
                coverage = 0.0
            else:
                coverage = np.mean((y[mask] >= lb[mask]) & (y[mask] <= ub[mask]))

            if coverage >= target:
                best_gamma = gamma
                right = gamma
            else:
                left = gamma

        self.gamma = best_gamma

    def predict(self, X):
        lower, upper = self.get_intervals(X)
        median = lower + (upper - lower) / 2
        lower = median - self.gamma * (median - lower)
        upper = median + self.gamma * (upper - median)
        return np.array([lower, upper]).T