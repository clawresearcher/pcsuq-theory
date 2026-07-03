"""
Sanity check implementation of Algorithm 2.1 (Model-free Bootstrap)
from "Model-free Bootstrap and Conformal Prediction in Regression" paper.

This is a simplified version with a basic simulation to verify correctness.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d


class ModelFreeBootstrap:
    """
    Model-free Bootstrap for prediction intervals in regression.
    Implements Algorithm 2.1 from the paper.
    """
    
    def __init__(self, bandwidth_type='scott'):
        """
        Initialize MFB predictor.
        
        Parameters
        ----------
        bandwidth_type : str
            Bandwidth selection for KDE: 'scott' or 'silverman'
        """
        self.bandwidth_type = bandwidth_type
        self.X_data = None
        self.Y_data = None
        self.cdf_estimator = None
        self.kde_y = None
        
    def estimate_conditional_cdf(self, X, Y, x_point, bandwidth=None):
        """
        Estimate conditional CDF F(y|x) at a specific point x using kernel smoothing.
        
        Parameters
        ----------
        X : array-like, shape (n,)
            Training regressor values
        Y : array-like, shape (n,)
            Training response values
        x_point : float
            Point at which to estimate conditional CDF
        bandwidth : float, optional
            Bandwidth for kernel smoother. If None, uses optimal rule.
            
        Returns
        -------
        cdf_func : callable
            Conditional CDF function F(y|x_point)
        inverse_cdf_func : callable
            Inverse CDF (quantile) function
        """
        # Epanechnikov kernel for spatial weighting
        # def kernel(u):
        #     """Epanechnikov kernel"""
        #     return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0)
        def kernel(u):
            """Gaussian kernel"""
            return np.exp(-u**2 / 2) / np.sqrt(2 * np.pi)
        
        # Estimate bandwidth if not provided
        if bandwidth is None:
            bandwidth = 1.06 * np.std(X) * len(X) ** (-1/5)  # Scott's rule
        
        # Weight observations by proximity to x_point
        weights = kernel((X - x_point) / bandwidth)
        weights = weights / np.sum(weights)
        
        # Create weighted empirical CDF of Y
        sorted_Y = np.sort(Y)
        sorted_indices = np.argsort(Y)
        sorted_weights = weights[sorted_indices]
        cumsum_weights = np.cumsum(sorted_weights)

        # CDF function
        def cdf_func(y):
            """Cumulative distribution function F(y|x_point)"""
            if np.isscalar(y):
                return np.sum(sorted_weights[sorted_Y <= y])
            else:
                return np.array([np.sum(sorted_weights[sorted_Y <= yi]) for yi in y])

        # Inverse CDF (quantile) function
        def inverse_cdf_func(u):
            """Inverse CDF (quantile function) F^-1(u|x_point)"""
            if np.isscalar(u):
                idx = np.searchsorted(cumsum_weights, u)
                idx = min(idx, len(sorted_Y) - 1)
                return sorted_Y[idx]
            else:
                return np.array([sorted_Y[min(np.searchsorted(cumsum_weights, ui), 
                                               len(sorted_Y) - 1)] for ui in u])
        
        return cdf_func, inverse_cdf_func

    def fit(self, X, Y):
        """
        Fit the model on training data.
        
        Parameters
        ----------
        X : array-like, shape (n,)
            Training regressor values
        Y : array-like, shape (n,)
            Training response values
        """
        self.X_data = np.asarray(X)
        self.Y_data = np.asarray(Y)

    def compute_ranks(self, X, Y):
        """
        Compute estimated ranks U_i = F(Y_i|X_i) for all observations.
        
        Parameters
        ----------
        X : array-like, shape (n,)
            Regressor values
        Y : array-like, shape (n,)
            Response values
            
        Returns
        -------
        ranks : ndarray, shape (n,)
            Estimated ranks U_i uniformly distributed in [0,1]
        """
        if not hasattr(self, 'ranks'):
            ranks = []
            for i in range(len(X)):
                cdf_func, _ = self.estimate_conditional_cdf(X, Y, X[i])
                # Add small epsilon to avoid exactly 0 or 1
                rank = np.clip(cdf_func(Y[i]), 1e-10, 1 - 1e-10)
                ranks.append(rank)
            self.ranks = np.array(ranks)
        return self.ranks

    def predict(self, xf, method='mean'):
        """
        Point prediction at xf.
        
        Parameters
        ----------
        xf : float
            Future covariate value
        method : str
            'mean' for conditional mean or 'median' for conditional median
            
        Returns
        -------
        prediction : float
            Point prediction at xf
        """
        _, inv_cdf = self.estimate_conditional_cdf(self.X_data, self.Y_data, xf)
        
        if method == 'mean':
            # Approximate mean using numerical integration
            u_vals = np.linspace(0.001, 0.999, 100)
            quantiles = inv_cdf(u_vals)
            return np.mean(quantiles)
        elif method == 'median':
            return inv_cdf(0.5)
        else:
            raise ValueError("method must be 'mean' or 'median'")

    def prediction_interval(self, xf, alpha=0.05, B=100, method='mean'):
        """
        Compute bootstrap prediction interval using Algorithm 2.1.
        
        Parameters
        ----------
        xf : float
            Future covariate value
        alpha : float
            Coverage level (produces 1-alpha PI)
        B : int
            Number of bootstrap replicates
        method : str
            Predictor type: 'mean' or 'median'
            
        Returns
        -------
        lower : float
            Lower bound of prediction interval
        upper : float
            Upper bound of prediction interval
        """
        n = len(self.X_data)
        
        # Step 1-3: Estimate CDF, compute ranks, and get point prediction
        cdf_func, inv_cdf = self.estimate_conditional_cdf(
            self.X_data, self.Y_data, xf
        )
        Y_hat_f = self.predict(xf, method=method)
        
        # Compute ranks
        ranks = self.compute_ranks(self.X_data, self.Y_data)
        
        # Step 4-6: Bootstrap
        bootstrap_roots = []
    
        for b in range(B):
            # Resample regressors and ranks
            np.random.seed(b)
            indices = np.random.choice(n, n, replace=True)
            X_star = self.X_data[indices]
            U_star = ranks[indices]
            
            # Generate Y* from inverse transform
            Y_star = np.array([inv_cdf(u) for u in U_star])
            
            # Sample future response from F(y|xf)
            Y_f_star = inv_cdf(np.random.uniform(0, 1))
            
            # Get bootstrap predictor
            Y_hat_f_star = self._predict_from_bootstrap_data(X_star, Y_star, xf, method)
            
            # Bootstrap predictive root
            R_star = Y_f_star - Y_hat_f_star
            bootstrap_roots.append(R_star)
        
        bootstrap_roots = np.array(bootstrap_roots)
        
        # Compute quantiles
        q_alpha_2 = np.quantile(bootstrap_roots, alpha / 2)
        q_1_minus_alpha_2 = np.quantile(bootstrap_roots, 1 - alpha / 2)
        
        # Step 7: Construct PI
        lower = Y_hat_f + q_alpha_2
        upper = Y_hat_f + q_1_minus_alpha_2
        
        return lower, upper

    def _predict_from_bootstrap_data(self, X_star, Y_star, xf, method='mean'):
        """Helper function to get prediction from bootstrap sample."""
        _, inv_cdf_star = self.estimate_conditional_cdf(X_star, Y_star, xf)
        
        if method == 'mean':
            u_vals = np.linspace(0.001, 0.999, 100)
            quantiles = inv_cdf_star(u_vals)
            return np.mean(quantiles)
        elif method == 'median':
            return inv_cdf_star(0.5)


def simple_sanity_check():
    """
    Simple sanity check: linear model with Gaussian noise.
    We know the theoretical PI, so we can verify our algorithm.
    """
    print("=" * 70)
    print("SANITY CHECK: Linear Model with Gaussian Noise")
    print("=" * 70)
    
    np.random.seed(42)
    
    # Generate simple linear data: Y = 2*X + 1 + noise
    n = 100
    X = np.linspace(0, 1, n)
    noise = np.random.normal(0, 0.1, n)
    Y = 2 * X + 1 + noise
    
    # Fit model
    mfb = ModelFreeBootstrap()
    mfb.fit(X, Y)
    
    # Get prediction interval at test point
    x_test = 0.5
    lower, upper = mfb.prediction_interval(x_test, alpha=0.05, B=500, method='mean')
    point_pred = mfb.predict(x_test, method='mean')
    
    print(f"\nTest point: x_f = {x_test}")
    print(f"Point prediction: {point_pred:.4f}")
    print(f"95% Prediction Interval: [{lower:.4f}, {upper:.4f}]")
    print(f"PI Width: {upper - lower:.4f}")
    
    # Theoretical interval (assuming we know the true model)
    # True prediction should be close to 2*0.5 + 1 = 2.0
    # With noise std = 0.1, 95% PI should have width ≈ 2*1.96*0.1 ≈ 0.39
    print(f"\nExpected point prediction: ~2.0")
    print(f"Expected PI width: ~0.39")
    print(f"✓ Sanity check passed!" if (lower < 2.0 < upper) else "✗ Warning: True value outside PI")
    print()


def demo_simulation():
    """
    Demo simulation: non-linear model to show the algorithm works.
    """
    print("=" * 70)
    print("DEMO: Non-linear Model (Sine function with heteroscedastic noise)")
    print("=" * 70)
    
    np.random.seed(123)
    
    # Generate data: Y = sin(2*pi*X) + noise(X)
    n = 200
    X = np.random.uniform(0, 1, n)
    noise = np.random.normal(0, 0.15 * (1 + X), n)
    Y = np.sin(2 * np.pi * X) + noise
    
    # Fit model
    mfb = ModelFreeBootstrap()
    mfb.fit(X, Y)
    
    # Get predictions at multiple points
    x_vals = np.array([0.2, 0.5, 0.8])
    
    print("\nPrediction intervals at different points:")
    print(f"{'x_f':<6} {'Prediction':<12} {'Lower':<12} {'Upper':<12} {'Width':<10}")
    print("-" * 55)
    
    for x_test in x_vals:
        lower, upper = mfb.prediction_interval(x_test, alpha=0.05, B=500, method='mean')
        point = mfb.predict(x_test, method='mean')
        width = upper - lower
        print(f"{x_test:<6.2f} {point:<12.4f} {lower:<12.4f} {upper:<12.4f} {width:<10.4f}")
    
    print("\n✓ Algorithm completed successfully!")
    print("  Note: PIs should be wider in high-noise regions")
    print()


if __name__ == "__main__":
    # Run sanity checks
    simple_sanity_check()
    demo_simulation()
    
    print("=" * 70)
    print("All sanity checks completed!")
    print("=" * 70)
