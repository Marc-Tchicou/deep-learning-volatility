"""
Calibration through the trained network: bounded Trust-Region least squares (Levenberg-Marquardt type)
or projected Adam. Missing target points (NaN) are ignored.

    python src/calibrate.py --model heston
"""

import numpy as np
import torch
from scipy.optimize import least_squares

from model import VolSurfaceNet
from pricing_models import MODELS, N_XI

def load_model(path: str = MODELS["rbergomi"]["checkpoint"]):
    ckpt = torch.load(path, weights_only=False)
    model = VolSurfaceNet(n_params=ckpt["n_params"], n_outputs=ckpt["n_outputs"],
                          hidden=ckpt["hidden"], n_hidden_layers=ckpt["n_hidden_layers"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def predict_surface(model, ckpt, theta_phys: np.ndarray) -> np.ndarray:
    """Parameters (n, d) or (d,) -> implied-vol surfaces (n, 88) or (88,)."""
    theta = np.atleast_2d(theta_phys)
    lows, highs = ckpt["param_lows"], ckpt["param_highs"]
    x = torch.tensor(2 * (theta - lows) / (highs - lows) - 1, dtype=torch.float32)
    with torch.no_grad():
        out = model(x).numpy() * ckpt["s_std"] + ckpt["s_mean"]
    return out[0] if np.ndim(theta_phys) == 1 else out


def _setup(target_surface, ckpt_path):
    model, ckpt = load_model(ckpt_path)
    target_n = (target_surface - ckpt["s_mean"]) / ckpt["s_std"]
    mask = ~np.isnan(target_n)
    return model, ckpt, target_n, mask


def _result(model, ckpt, theta_hat, target_surface):
    fitted = predict_surface(model, ckpt, theta_hat)
    ok = ~np.isnan(target_surface)
    result = dict(zip(ckpt["param_names"], theta_hat))
    result["rmse_vol"] = float(np.sqrt(np.mean((fitted[ok] - target_surface[ok]) ** 2)))
    result["fitted_surface"] = fitted
    return result


def calibrate_lm(target_surface: np.ndarray, ckpt_path: str = MODELS["rbergomi"]["checkpoint"],
                 n_starts: int = 6, seed: int = 0) -> dict:
    """Trust-Region least squares with random restarts."""
    model, ckpt, target_n, mask = _setup(target_surface, ckpt_path)
    lows, highs = ckpt["param_lows"], ckpt["param_highs"]

    # solved in the normalised space [-1, 1]^d, much better conditioned than raw units
    def residuals(theta_n):
        with torch.no_grad():
            return model(torch.tensor(theta_n[None, :], dtype=torch.float32)).numpy()[0][mask] - target_n[mask]

    def jacobian(theta_n):
        x = torch.tensor(theta_n, dtype=torch.float32)
        J = torch.autograd.functional.jacobian(lambda z: model(z.unsqueeze(0)).squeeze(0), x).numpy()
        return J[mask].astype(float)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = rng.uniform(-1.0, 1.0, size=len(lows))
        res = least_squares(residuals, x0, jac=jacobian, bounds=(-1.0, 1.0), method="trf",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
        cost = np.sum(res.fun ** 2)
        if best is None or cost < best[0]:
            best = (cost, res.x)

    theta_hat = (best[1] + 1) / 2 * (highs - lows) + lows
    return _result(model, ckpt, theta_hat, target_surface)


def calibrate_adam(target_surface: np.ndarray, ckpt_path: str = MODELS["rbergomi"]["checkpoint"],
                   n_starts: int = 6, steps: int = 400, lr: float = 0.05, seed: int = 0) -> dict:
    """Adam with projection onto the bounds, with random restarts."""
    model, ckpt, target_n, mask = _setup(target_surface, ckpt_path)
    lows_np, highs_np = ckpt["param_lows"], ckpt["param_highs"]
    lows = torch.tensor(lows_np, dtype=torch.float32)
    highs = torch.tensor(highs_np, dtype=torch.float32)
    target = torch.tensor(np.nan_to_num(target_n), dtype=torch.float32)
    m = torch.tensor(mask)

    rng = np.random.default_rng(seed)
    best_loss, best_theta = float("inf"), None
    for _ in range(n_starts):
        theta = torch.tensor(rng.uniform(lows_np, highs_np), dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([theta], lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            theta_n = 2 * (theta - lows) / (highs - lows) - 1
            loss = torch.mean((model(theta_n.unsqueeze(0)).squeeze(0)[m] - target[m]) ** 2)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                theta.clamp_(lows, highs)
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_theta = theta.detach().numpy().astype(float)

    return _result(model, ckpt, best_theta, target_surface)


def demo_target(model: str = "rbergomi", seed: int = 7):
    """True parameters and target surface of the calibration demo."""
    if model == "rbergomi":
        rng = np.random.default_rng(seed)
        true_theta = np.concatenate([
            rng.uniform(0.03, 0.07, size=N_XI),
            [1.8, -0.65, 0.12],                   # eta, rho, H
        ])
        target = MODELS["rbergomi"]["surface"](true_theta, seed=123, n_steps=100, n_paths=40000)
    else:
        true_theta = np.array([0.04, 0.06, 1.5, 0.6, -0.7])   # v0, theta, kappa, sigma, rho
        target = MODELS["heston"]["surface"](true_theta)
    return true_theta, target


if __name__ == "__main__":
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="rbergomi")
    a = parser.parse_args()
    ckpt_path = MODELS[a.model]["checkpoint"]

    print(f"Computing the target {MODELS[a.model]['label']} surface...")
    true_theta, target = demo_target(a.model)
    for name, fn in [("Trust-Region (bounded LM)", calibrate_lm), ("Adam", calibrate_adam)]:
        t0 = time.time()
        res = fn(target, ckpt_path=ckpt_path, n_starts=6)
        print(f"\n--- {name}: {time.time() - t0:.2f}s ---")
        for p, true_val in zip(MODELS[a.model]["param_names"], true_theta):
            print(f"  {p:5s}  true={true_val:+.4f}   calibrated={res[p]:+.4f}")
        print(f"  Surface RMSE: {100 * res['rmse_vol']:.2f} vol points")
