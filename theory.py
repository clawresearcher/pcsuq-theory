import numpy as np
from scipy.stats import Mixture, Normal, t, norm


def _bisect_gauss_mix(q, p, sigma0, sigma1, n_iter=60):
    """Vectorized bisection for a 2-component Gaussian mixture quantile.

    Finds x such that p*Phi(x/sigma0) + (1-p)*Phi(x/sigma1) = q.
    All inputs broadcast freely; returns an array of the same shape.
    """
    bound = 10 * np.maximum(np.asarray(sigma0, dtype=float),
                            np.asarray(sigma1, dtype=float))
    lo = -bound
    hi =  bound
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        cdf = p * norm.cdf(mid / sigma0) + (1 - p) * norm.cdf(mid / sigma1)
        lo = np.where(cdf < q, mid, lo)
        hi = np.where(cdf >= q, mid, hi)
    return (lo + hi) / 2

def length_pcs(alpha, p, tau0, tau1):
    q = 1-p
    dist = Mixture([Normal(mu=0, sigma=tau0), Normal(mu=0, sigma=tau0*np.sqrt(p/(1-p)))], weights=[1-p, p])
    return 2*(1-p+np.sqrt(p*q)*tau1/tau0)*np.abs(dist.icdf(alpha/2))

def length_cov_pcs_subgroups(alpha, p, tau0, tau1):
    q = 1-p
    dist = Mixture([Normal(mu=0, sigma=1), Normal(mu=0, sigma=np.sqrt(p/(1-p)))], weights=[1-p, p])
    l0 = 2 * tau0 * dist.icdf(1-alpha/2)
    l1 = 2 * tau1 * np.sqrt(q/p) * dist.icdf(1-alpha/2)

    cov0 = 1 - 2*norm.cdf(-dist.icdf(1-alpha/2))
    cov1 = 1 - 2*norm.cdf(-np.sqrt(q/p)*dist.icdf(1-alpha/2))

    return l0, l1, cov0, cov1

def length_linreg(alpha, p, tau0, tau1):
    q = 1-p
    dist = Mixture([Normal(mu=0, sigma=tau0), Normal(mu=0, sigma=tau1*np.sqrt(q/p))], weights=[1-p, p])
    return (q+np.sqrt(p*q)) * 2 * dist.icdf(1-alpha/2)

def length_conformal(alpha, p, tau0, tau1):

    dist = Mixture([Normal(mu=0, sigma=tau0), Normal(mu=0, sigma=tau1)], weights=[1-p, p])
    return 2*np.abs(dist.icdf(alpha/2))

def length_cov_conformal_subgroups(alpha, p, tau0, tau1):

    dist0 = Mixture([Normal(mu=0, sigma=1), Normal(mu=0, sigma=tau1/tau0)], weights=[1-p, p])
    dist1 = Mixture([Normal(mu=0, sigma=tau0/tau1), Normal(mu=0, sigma=1)], weights=[1-p, p])
    l0 = 2 * tau0 * dist0.icdf(1-alpha/2)
    l1 = 2 * tau1 * dist1.icdf(1-alpha/2)

    cov0 = 1 - 2*norm.cdf(-dist0.icdf(1-alpha/2))
    cov1 = 1 - 2*norm.cdf(-dist1.icdf(1-alpha/2))
    return l0, l1, cov0, cov1

def relative_length(alpha, p, tau0, tau1):
    return length_pcs(alpha, p, tau0, tau1)/length_conformal(alpha, p, tau0, tau1)

def length_conformal_general(alpha, p, dist0, dist1):
    dist = Mixture([dist0, dist1], weights=[1-p, p])
    return 2*np.abs(dist.icdf(alpha/2))

def length_pcs_general(alpha, p, dist0, dist1):
    sigma0 = np.sqrt(dist0.moment(2))
    sigma1 = np.sqrt(dist1.moment(2))
    # print(sigma0, sigma1)
    # print((1-p)*np.sqrt(1-p)*sigma0/(np.sqrt(p)*sigma1))
    dist = Mixture([dist0, (1-p)*np.sqrt(1-p)*sigma0/(np.sqrt(p)*sigma1)*dist1], weights=[1-p, p])
    return 2*(1-p+np.sqrt(p*(1-p))*sigma1/sigma0)*np.abs(dist.icdf(alpha/2))

def relative_length_general(alpha, p, dist0, dist1):
    return length_pcs_general(alpha, p, dist0, dist1)/length_conformal_general(alpha, p, dist0, dist1)


def relative_length_grid(alpha, ps, tau1s, tau0=1.0):
    """Vectorized relative_length over a (ps × tau1s) grid.

    Returns array of shape (len(ps), len(tau1s)).
    Avoids per-element Mixture objects; uses numpy bisection throughout.
    """
    ps_col   = np.asarray(ps,   dtype=float)[:, None]   # (P, 1)
    tau1s_row = np.asarray(tau1s, dtype=float)[None, :]  # (1, T)
    qs_col   = 1 - ps_col                                # (P, 1)

    # PCS mixture sigmas depend only on p, not tau1 → broadcast over T
    pcs_icdf = _bisect_gauss_mix(
        alpha / 2,
        ps_col, tau0,
        tau0 * np.sqrt(qs_col / ps_col),
    )  # (P, 1)
    pcs_scale = 2 * (ps_col + np.sqrt(ps_col * qs_col) * tau1s_row / tau0)  # (P, T)
    pcs_len   = pcs_scale * np.abs(pcs_icdf)                                 # (P, T)

    # Conformal mixture sigmas depend on both p and tau1
    conf_icdf = _bisect_gauss_mix(alpha / 2, ps_col, tau0, tau1s_row)  # (P, T)
    conf_len  = 2 * np.abs(conf_icdf)                                   # (P, T)

    return pcs_len / conf_len

