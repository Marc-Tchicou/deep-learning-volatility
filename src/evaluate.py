"""
Test-set accuracy, calibration demo and parameter recovery; writes models/results*.json and figures/.

    python src/evaluate.py --model heston
"""

import argparse
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import load_dataset, split_indices
from calibrate import load_model, predict_surface, calibrate_lm, calibrate_adam, demo_target
from pricing_models import MODELS, N_XI, FIGURES_DIR, MODELS_DIR
from rough_bergomi import MATURITIES, STRIKES

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=list(MODELS), default="rbergomi")
parser.add_argument("--n_calib", type=int, default=200)
args = parser.parse_args()
spec = MODELS[args.model]
names = spec["param_names"]
suffix = "" if args.model == "rbergomi" else f"_{args.model}"
ref_label = "Monte Carlo" if args.model == "rbergomi" else "Fourier pricer"


def reprice(theta):
    """Reference pricer (40,000 Monte Carlo paths for rough Bergomi)."""
    return spec["surface"](theta, seed=123, n_steps=100, n_paths=40000)


plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
nT, nK = len(MATURITIES), len(STRIKES)
results = {"model": spec["label"]}

# 1. surrogate accuracy on the test set
params, surfaces, _, _ = load_dataset(spec["dataset"])
model, ckpt = load_model(spec["checkpoint"])
_, _, test_idx = split_indices(len(params))
pred = predict_surface(model, ckpt, params[test_idx])
true = surfaces[test_idx]
err = pred - true
pred_n, true_n = (pred - ckpt["s_mean"]) / ckpt["s_std"], (true - ckpt["s_mean"]) / ckpt["s_std"]
rel = np.abs(err) / true
results["test_samples"] = int(len(test_idx))
results["test_missing_points_pct"] = round(float(100 * np.isnan(true).mean()), 2)
results["test_r2_standardised"] = float(1 - np.nanmean((pred_n - true_n) ** 2) / np.nanmean(true_n ** 2))
results["test_rmse_vol_points"] = float(100 * np.sqrt(np.nanmean(err ** 2)))
results["test_median_rel_error_pct"] = float(100 * np.nanmedian(rel))

t0 = time.perf_counter()
for i in range(5):
    spec["surface"](params[i], seed=i)
results["reference_time_per_surface_ms"] = float(1e3 * (time.perf_counter() - t0) / 5)
x = torch.tensor(2 * (params[:10000] - ckpt["param_lows"]) / (ckpt["param_highs"] - ckpt["param_lows"]) - 1,
                 dtype=torch.float32)
with torch.no_grad():
    model(x)
    t0 = time.perf_counter()
    model(x)
    results["surrogate_time_per_surface_us"] = float(1e6 * (time.perf_counter() - t0) / len(x))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, mat, title, cmap in [
    (axes[0], 100 * np.sqrt(np.nanmean(err ** 2, 0)).reshape(nT, nK), "RMSE (vol points)", "viridis"),
    (axes[1], 100 * np.nanmedian(rel, 0).reshape(nT, nK), "Median relative error (%)", "magma"),
]:
    im = ax.imshow(mat, aspect="auto", cmap=cmap, origin="lower")
    ax.set_xticks(range(nK)); ax.set_xticklabels(STRIKES)
    ax.set_yticks(range(nT)); ax.set_yticklabels(MATURITIES)
    ax.set_xlabel("Strike (moneyness K/S0)"); ax.set_ylabel("Maturity (years)")
    ax.set_title(title)
    for i in range(nT):
        for j in range(nK):
            ax.text(j, i, f"{mat[i, j]:.1f}" if mat[i, j] >= 0.1 else f"{mat[i, j]:.2f}",
                    ha="center", va="center", fontsize=6.5, color="white")
    fig.colorbar(im, ax=ax)
fig.suptitle(f"{spec['label']} surrogate accuracy on {len(test_idx)} held-out test surfaces")
fig.tight_layout(); fig.savefig(FIGURES_DIR / f"surrogate_error_heatmap{suffix}.png"); plt.close(fig)

# 2. smiles of a median-error test sample
k = int(np.argsort(np.nanmean(np.abs(err), 1))[len(test_idx) // 2])
fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(STRIKES, 100 * true[k].reshape(nT, nK)[i], "o", ms=4, label=ref_label)
    ax.plot(STRIKES, 100 * pred[k].reshape(nT, nK)[i], "-", lw=1.6, label="Neural network")
    ax.set_title(f"T = {MATURITIES[i]}"); ax.grid(alpha=0.3)
    if i % 4 == 0: ax.set_ylabel("Implied vol (%)")
    if i >= 4: ax.set_xlabel("K/S0")
axes[0, 0].legend(fontsize=8)
p = params[test_idx][k]
fig.suptitle(f"{spec['label']}, held-out sample with median error: "
             + ", ".join(f"{n}={v:.3g}" for n, v in zip(names, p) if not n.startswith("xi")))
fig.tight_layout(); fig.savefig(FIGURES_DIR / f"example_smiles{suffix}.png"); plt.close(fig)

# 3. calibration demo, fitted parameters re-priced by the reference pricer
true_theta, target = demo_target(args.model)
calib = {}
for name, fn in [("trust_region", calibrate_lm), ("adam", calibrate_adam)]:
    t0 = time.time()
    res = fn(target, ckpt_path=spec["checkpoint"], n_starts=6)
    elapsed = time.time() - t0
    theta = np.array([res[p] for p in names])
    repriced = reprice(theta)
    ok = ~np.isnan(target) & ~np.isnan(repriced)
    calib[name] = {
        "time_s": round(elapsed, 2),
        "params": {p: round(float(v), 4) for p, v in zip(names, theta)},
        "rmse_vs_surrogate_vol_points": round(100 * res["rmse_vol"], 2),
        "rmse_repriced_vol_points": round(100 * float(np.sqrt(np.mean((repriced[ok] - target[ok]) ** 2))), 2),
        "repriced": repriced,
    }
results["calibration_true_params"] = {p: round(float(v), 4) for p, v in zip(names, true_theta)}
results["calibration"] = {k: {kk: vv for kk, vv in v.items() if kk != "repriced"} for k, v in calib.items()}

fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(STRIKES, 100 * target.reshape(nT, nK)[i], "ko", ms=4, label=f"Target ({ref_label})")
    ax.plot(STRIKES, 100 * calib["trust_region"]["repriced"].reshape(nT, nK)[i], "-", lw=1.5,
            label="Trust-Region fit, re-priced")
    ax.plot(STRIKES, 100 * calib["adam"]["repriced"].reshape(nT, nK)[i], "--", lw=1.5, label="Adam fit, re-priced")
    ax.set_title(f"T = {MATURITIES[i]}"); ax.grid(alpha=0.3)
    if i % 4 == 0: ax.set_ylabel("Implied vol (%)")
    if i >= 4: ax.set_xlabel("K/S0")
axes[0, 0].legend(fontsize=7)
fig.suptitle(f"Calibration to a synthetic {spec['label']} surface ("
             + ", ".join(f"{n}={v:g}" for n, v in zip(names, true_theta) if not n.startswith("xi")) + ")")
fig.tight_layout(); fig.savefig(FIGURES_DIR / f"calibration_fit{suffix}.png"); plt.close(fig)

# 4. parameter recovery on held-out surfaces
cal_idx = test_idx[:args.n_calib]
est, rmse = [], []
t0 = time.time()
for i in cal_idx:
    res = calibrate_lm(surfaces[i], ckpt_path=spec["checkpoint"], n_starts=3)
    est.append([res[p] for p in names])
    rmse.append(res["rmse_vol"])
est, truth = np.array(est), params[cal_idx]
abs_err = np.abs(est - truth)
results["batch_calibration"] = {
    "n_surfaces": len(cal_idx),
    "mean_time_s": round((time.time() - t0) / len(cal_idx), 3),
    "median_fit_rmse_vol_points": round(100 * float(np.median(rmse)), 2),
    "median_abs_error": {p: round(float(np.median(abs_err[:, j])), 4) for j, p in enumerate(names)},
}
shown = ["eta", "rho", "H"] if args.model == "rbergomi" else names
fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 3.8))
for ax, name in zip(axes, shown):
    j = names.index(name)
    ax.scatter(truth[:, j], est[:, j], s=10, alpha=0.6)
    lo, hi = truth[:, j].min(), truth[:, j].max()
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel(f"true {name}"); ax.set_ylabel(f"calibrated {name}")
    ax.set_title(f"{name}: median |error| = {np.median(abs_err[:, j]):.3f}"); ax.grid(alpha=0.3)
fig.suptitle(f"{spec['label']}: parameter recovery on {len(cal_idx)} held-out surfaces")
fig.tight_layout(); fig.savefig(FIGURES_DIR / f"parameter_recovery{suffix}.png"); plt.close(fig)

with open(MODELS_DIR / f"results{suffix}.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
