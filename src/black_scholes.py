"""Black-Scholes call prices and implied-volatility inversion (zero rates, no dividends)."""

import numpy as np
from scipy.stats import norm
from scipy.special import ndtr
from scipy.optimize import brentq

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _fast_pdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def bs_call_price(S0: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes price of a European call."""
    if sigma <= 0 or T <= 0:
        return max(S0 - K, 0.0)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def implied_vol(price: float, S0: float, K: float, T: float, r: float = 0.0,
                lo: float = 1e-4, hi: float = 3.0) -> float:
    """Implied vol of one price (Brent's method); NaN outside the no-arbitrage bounds."""
    intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-12 or price >= S0 - 1e-12:
        return np.nan

    def objective(sigma):
        return bs_call_price(S0, K, T, sigma, r) - price

    try:
        return brentq(objective, lo, hi, xtol=1e-8, maxiter=200)
    except ValueError:
        return np.nan


def implied_vol_vec(prices: np.ndarray, S0: float, K: np.ndarray, T: float,
                    n_iter: int = 20, sigma0: float = 0.3) -> np.ndarray:
    """Implied vols of a vector of strikes at one maturity (vectorised Newton-Raphson)."""
    sigma = np.full_like(prices, sigma0, dtype=float)
    sqrtT = np.sqrt(T)
    for _ in range(n_iter):
        d1 = (np.log(S0 / K) + 0.5 * sigma ** 2 * T) / (sigma * sqrtT)
        d2 = d1 - sigma * sqrtT
        model_price = S0 * ndtr(d1) - K * ndtr(d2)
        vega = S0 * _fast_pdf(d1) * sqrtT
        diff = model_price - prices
        step = diff / np.maximum(vega, 1e-8)
        sigma = np.clip(sigma - step, 1e-4, 3.0)
    return sigma
