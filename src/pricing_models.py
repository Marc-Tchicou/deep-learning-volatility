"""Models handled by the pipeline: parameter names, sampling box, pricer and file paths."""
from pathlib import Path
import numpy as np
import rough_bergomi
import heston

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, MODELS_DIR, FIGURES_DIR = ROOT / "data", ROOT / "models", ROOT / "figures"

N_XI = 8


def _rbergomi_surface(theta, seed=None, n_steps=60, n_paths=4000):
    return rough_bergomi.iv_surface(theta[:N_XI], theta[N_XI], theta[N_XI + 1], theta[N_XI + 2],
                                    n_steps=n_steps, n_paths=n_paths, seed=seed).flatten()


def _heston_surface(theta, seed=None, **_):
    return heston.iv_surface(*theta).flatten()


MODELS = {
    "rbergomi": {
        "label": "rough Bergomi",
        "param_names": [f"xi{i+1}" for i in range(N_XI)] + ["eta", "rho", "H"],
        "lows": np.array([0.01] * N_XI + [0.5, -0.95, 0.025]),
        "highs": np.array([0.16] * N_XI + [4.0, -0.10, 0.5]),
        "surface": _rbergomi_surface,
        "dataset": str(DATA_DIR / "dataset.npz"),
        "checkpoint": str(MODELS_DIR / "vol_net.pt"),
    },
    "heston": {
        "label": "Heston",
        "param_names": heston.PARAM_NAMES,
        "lows": np.array([heston.PARAM_RANGES[p][0] for p in heston.PARAM_NAMES]),
        "highs": np.array([heston.PARAM_RANGES[p][1] for p in heston.PARAM_NAMES]),
        "surface": _heston_surface,
        "dataset": str(DATA_DIR / "dataset_heston.npz"),
        "checkpoint": str(MODELS_DIR / "vol_net_heston.pt"),
    },
}
