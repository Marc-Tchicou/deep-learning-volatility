"""
Monte Carlo pricing of the rough Bergomi model (Bayer, Friz & Gatheral, 2016) with a piecewise-constant
forward variance curve on 8 pillars, as in Horvath, Muguruza & Tomas (2021):

    V_t = xi0(t) exp(eta Y_t - eta^2 t^(2H) / 2),   Y_t = sqrt(2H) int_0^t (t-s)^(H-1/2) dW_s
"""

import numpy as np
from black_scholes import implied_vol_vec

# Grid of the paper: 8 maturities (also the xi0 pillars) x 11 strikes K/S0
MATURITIES = np.array([0.1, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0])
STRIKES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])


def piecewise_xi0(xi_pillars: np.ndarray, t_grid: np.ndarray, maturities: np.ndarray) -> np.ndarray:
    """xi0(t) = xi_pillars[i] for t in (maturities[i-1], maturities[i]]."""
    xi_t = np.empty_like(t_grid)
    edges = np.concatenate([[0.0], maturities])
    for i in range(len(xi_pillars)):
        mask = (t_grid > edges[i]) & (t_grid <= edges[i + 1])
        xi_t[mask] = xi_pillars[i]
    xi_t[t_grid == 0.0] = xi_pillars[0]
    return xi_t


def simulate_paths(xi_pillars: np.ndarray, eta: float, rho: float, H: float,
                   n_steps: int, n_paths: int, T_max: float,
                   rng: np.random.Generator):
    """Simulates (S, V) on n_steps steps up to T_max with antithetic variates; S0 = 1."""
    dt = T_max / n_steps
    t_grid = np.linspace(0.0, T_max, n_steps + 1)

    half = n_paths // 2
    dW_half = rng.normal(0.0, np.sqrt(dt), size=(n_steps, half))
    dZ_half = rng.normal(0.0, np.sqrt(dt), size=(n_steps, half))
    dW = np.concatenate([dW_half, -dW_half], axis=1)
    dZ = np.concatenate([dZ_half, -dZ_half], axis=1)
    n_paths = dW.shape[1]

    # Riemann-sum approximation of the Volterra integral
    kernel = np.zeros((n_steps, n_steps))
    for k in range(1, n_steps + 1):
        j = np.arange(0, k)
        kernel[k - 1, j] = (t_grid[k] - t_grid[j]) ** (H - 0.5)

    Y = np.sqrt(2 * H) * (kernel @ dW)
    Y = np.vstack([np.zeros((1, n_paths)), Y])

    var_scale = t_grid[:, None] ** (2 * H)
    xi_t = piecewise_xi0(xi_pillars, t_grid, MATURITIES)[:, None]
    V = xi_t * np.exp(eta * Y - 0.5 * eta ** 2 * var_scale)

    dWS = rho * dW + np.sqrt(1 - rho ** 2) * dZ

    log_S = np.zeros((n_steps + 1, n_paths))
    for k in range(n_steps):
        log_S[k + 1] = log_S[k] - 0.5 * V[k] * dt + np.sqrt(np.maximum(V[k], 0.0)) * dWS[k]

    return np.exp(log_S), V, t_grid


def iv_surface(xi_pillars: np.ndarray, eta: float, rho: float, H: float,
               maturities: np.ndarray = MATURITIES, strikes: np.ndarray = STRIKES,
               n_steps: int = 100, n_paths: int = 8000, seed=None, min_itm_paths: int = 20) -> np.ndarray:
    """
    Monte Carlo implied-vol surface (maturities x strikes). Points where fewer than
    `min_itm_paths` paths end in the money are below the simulation's resolution: NaN.
    """
    rng = np.random.default_rng(seed)
    T_max = float(np.max(maturities))
    S, V, t_grid = simulate_paths(xi_pillars, eta, rho, H, n_steps, n_paths, T_max, rng)

    surface = np.full((len(maturities), len(strikes)), np.nan)
    for i, T in enumerate(maturities):
        step_idx = int(round(T / T_max * n_steps))
        S_T = S[step_idx]
        # price the out-of-the-money option (less noisy), then C = P + 1 - K by put-call parity
        otm_put = strikes < 1.0
        call_pay = np.maximum(S_T[:, None] - strikes[None, :], 0.0)
        put_pay = np.maximum(strikes[None, :] - S_T[:, None], 0.0)
        prices = np.where(otm_put, put_pay.mean(axis=0) + 1.0 - strikes, call_pay.mean(axis=0))
        n_itm = np.where(otm_put, (put_pay > 0).sum(axis=0), (call_pay > 0).sum(axis=0))
        intrinsic = np.maximum(1.0 - strikes, 0.0)
        prices = np.clip(prices, intrinsic + 1e-8, 1.0 - 1e-8)
        iv = implied_vol_vec(prices, S0=1.0, K=strikes, T=T)
        surface[i] = np.where(n_itm >= min_itm_paths, iv, np.nan)
    return surface
