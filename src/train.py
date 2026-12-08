"""
Trains the network on a dataset (parameters scaled to [-1, 1], implied vols standardised per grid point),
with early stopping on a validation set. Missing implied vols are masked in the loss.

    python src/train.py --model heston
"""

import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from model import VolSurfaceNet
from pricing_models import MODELS

PARAM_LOWS = MODELS["rbergomi"]["lows"]
PARAM_HIGHS = MODELS["rbergomi"]["highs"]


def load_dataset(path: str):
    data = np.load(path, allow_pickle=True)
    return data["params"], data["surfaces"], data["maturities"], data["strikes"]


def normalize_params(params: np.ndarray, lows=PARAM_LOWS, highs=PARAM_HIGHS) -> np.ndarray:
    return 2 * (params - lows) / (highs - lows) - 1


def split_indices(n: int, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 0):
    """Train / validation / test indices; the test set is only used by evaluate.py."""
    idx = np.random.default_rng(seed).permutation(n)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    return idx[n_val + n_test:], idx[:n_val], idx[n_val:n_val + n_test]


def train(model_name: str = "rbergomi", dataset_path: str = None, out_path: str = None,
          epochs: int = 200, batch_size: int = 32, lr: float = 1e-3,
          val_frac: float = 0.15, patience: int = 25, seed: int = 0, min_coverage: float = 0.01):
    spec = MODELS[model_name]
    dataset_path = dataset_path or spec["dataset"]
    out_path = out_path or spec["checkpoint"]
    lows, highs = spec["lows"], spec["highs"]
    torch.manual_seed(seed)
    params, surfaces, maturities, strikes = load_dataset(dataset_path)
    n = len(params)
    print(f"{spec['label']} dataset: {n} samples, {len(maturities)}x{len(strikes)} grid")

    params_n = normalize_params(params, lows, highs)
    # grid points with almost no data are excluded (the network returns NaN there)
    coverage = 1 - np.isnan(surfaces).mean(0)
    excluded = coverage < min_coverage
    surfaces = surfaces.copy()
    surfaces[:, excluded] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_mean, s_std = np.nanmean(surfaces, 0), np.nanstd(surfaces, 0)
    print(f"Excluded grid points (coverage < {min_coverage:.0%}): {np.where(excluded)[0].tolist()}")
    surfaces_n = (surfaces - s_mean) / s_std

    train_idx, val_idx, _ = split_indices(n, val_frac)

    def to_loader(idx_set, shuffle):
        X = torch.tensor(params_n[idx_set], dtype=torch.float32)
        Y = torch.tensor(surfaces_n[idx_set], dtype=torch.float32)
        return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(train_idx, True)
    val_loader = to_loader(val_idx, False)

    model = VolSurfaceNet(n_params=params.shape[1], n_outputs=surfaces.shape[1], hidden=30, n_hidden_layers=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def loss_fn(pred, target):
        mask = ~torch.isnan(target)
        return ((pred - torch.nan_to_num(target)) ** 2)[mask].mean()

    best_val = float("inf")
    epochs_since_improve = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_idx)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += loss_fn(model(xb), yb).item() * len(xb)
        val_loss /= len(val_idx)

        if val_loss < best_val:
            best_val = val_loss
            epochs_since_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "n_params": params.shape[1],
                "n_outputs": surfaces.shape[1],
                "hidden": 30, "n_hidden_layers": 4,
                "model": model_name, "param_names": spec["param_names"],
                "param_lows": lows, "param_highs": highs,
                "s_mean": s_mean, "s_std": s_std,
                "maturities": maturities, "strikes": strikes,
            }, out_path)
        else:
            epochs_since_improve += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch+1:4d}/{epochs}  train_mse={train_loss:.6f}  val_mse={val_loss:.6f}  "
                  f"(best={best_val:.6f})")

        if epochs_since_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    print(f"Best model saved to {out_path} (val_mse={best_val:.6f})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="rbergomi")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    train(args.model, args.dataset, args.out, epochs=args.epochs)
