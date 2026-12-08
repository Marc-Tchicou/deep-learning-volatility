"""
Heston (1993) model priced by Fourier integration: Lewis (2001) formula with the
"little Heston trap" characteristic function (Albrecher et al., 2007). S0 = 1, zero rates.
"""

import numpy as np
from black_scholes import implied_vol_vec
from rough_bergomi import MATURITIES, STRIKES

PARAM_NAMES = ["v0", "theta", "kappa", "sigma", "rho"]
PARAM_RANGES = {
    "v0": (0.01, 0.16),
    "theta": (0.01, 0.16),
    "kappa": (0.5, 5.0),
    "sigma": (0.1, 1.0),
    "rho": (-0.95, -0.1),
}

# Gauss-Legendre quadrature on [0, 500] for the Fourier integral
_U_MAX, _N_NODES = 500.0, 400
_x, _w = np.polynomial.legendre.leggauss(_N_NODES)
_U = 0.5 * _U_MAX * (_x + 1.0)
_W = 0.5 * _U_MAX * _w


def char_func(u, T, v0, theta, kappa, sigma, rho):
    """Characteristic function of log(S_T / S_0)."""
    iu = 1j * u
    d = np.sqrt((rho * sigma * iu - kappa) ** 2 + sigma ** 2 * (iu + u ** 2))
    g = (kappa - rho * sigma * iu - d) / (kappa - rho * sigma * iu + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma ** 2 * ((kappa - rho * sigma * iu - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (kappa - rho * sigma * iu - d) / sigma ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def call_prices(T, strikes, v0, theta, kappa, sigma, rho):
    """Call prices by the Lewis formula: C = 1 - sqrt(K)/pi * int Re[e^{iuk} phi(u - i/2)] / (u^2 + 1/4) du."""
    k = np.log(1.0 / np.asarray(strikes))[:, None]
    phi = char_func(_U - 0.5j, T, v0, theta, kappa, sigma, rho)[None, :]
    integrand = np.real(np.exp(1j * _U[None, :] * k) * phi) / (_U[None, :] ** 2 + 0.25)
    return 1.0 - np.sqrt(np.asarray(strikes)) / np.pi * (integrand @ _W)


def iv_surface(v0, theta, kappa, sigma, rho, maturities=MATURITIES, strikes=STRIKES) -> np.ndarray:
    """Implied-vol surface (maturities x strikes); NaN where the price is too small to invert."""
    surface = np.full((len(maturities), len(strikes)), np.nan)
    intrinsic = np.maximum(1.0 - strikes, 0.0)
    for i, T in enumerate(maturities):
        prices = call_prices(T, strikes, v0, theta, kappa, sigma, rho)
        ok = (prices > intrinsic + 1e-10) & (prices < 1.0 - 1e-10)
        iv = implied_vol_vec(np.clip(prices, intrinsic + 1e-10, 1 - 1e-10), S0=1.0, K=strikes, T=T, n_iter=40)
        surface[i] = np.where(ok, iv, np.nan)
    return surface


def simulate_mc(v0, theta, kappa, sigma, rho, T, n_steps=400, n_paths=200_000, seed=0):
    """Euler Monte Carlo (full truncation), used to check the Fourier pricer."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    log_s = np.zeros(n_paths)
    v = np.full(n_paths, v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        log_s += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        v = v + kappa * (theta - vp) * dt + sigma * np.sqrt(vp * dt) * z2
    return np.exp(log_s)
