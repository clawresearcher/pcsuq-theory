import numpy as np


def make_gaussian(n, p, tau0, tau1, snr=1, seed=0):
    np.random.seed(seed)
    n1 = round(p * n)
    n0 = n - n1
    X2 = np.array([0] * n0 + [1] * n1)
    np.random.shuffle(X2)
    epsilon0 = np.random.normal(0, tau0, size=n)
    epsilon1 = np.random.normal(0, tau1, size=n)
    beta0 = 0
    beta1 = np.sqrt(snr * (p * tau0**2 + (1 - p) * tau1**2) / (p * (1 - p)))
    Y = beta0 + beta1 * X2 + np.where(X2 == 1, epsilon1, epsilon0)
    X = np.column_stack((np.ones(n), X2))
    return X, Y


def make_poisson(n, p, tau0, tau1, seed=0):
    np.random.seed(seed)
    n1 = round(p * n)
    n0 = n - n1
    X2 = np.array([0] * n0 + [1] * n1)
    np.random.shuffle(X2)
    epsilon0 = np.random.poisson(np.sqrt(tau0), size=n)
    epsilon1 = np.random.poisson(np.sqrt(tau1), size=n)
    beta0 = 5
    beta1 = 10
    Y = beta0 + beta1 * X2 + np.where(X2 == 1, epsilon1, epsilon0)
    X = np.column_stack((np.ones(n), X2))
    return X, Y


DGP_REGISTRY = {'gaussian': make_gaussian, 'poisson': make_poisson}
