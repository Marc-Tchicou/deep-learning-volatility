"""
Training set: parameters drawn uniformly in a box, each priced on the 8 x 11 grid.

    python src/generate_dataset.py --model heston
"""

import time
from pathlib import Path
import numpy as np
from pricing_models import MODELS, N_XI
from rough_bergomi import MATURITIES, STRIKES

def sample_params(model: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    m = MODELS[model]
    if model == "rbergomi":   # draw order of the original script, to reproduce the published dataset
        lo, hi = m["lows"], m["highs"]
        xi = rng.uniform(lo[0], hi[0], size=(n_samples, N_XI))
        rest = [rng.uniform(lo[j], hi[j], size=(n_samples, 1)) for j in range(N_XI, N_XI + 3)]
        return np.concatenate([xi] + rest, axis=1)
    return rng.uniform(m["lows"], m["highs"], size=(n_samples, len(m["lows"])))


def generate(model: str = "rbergomi", n_samples: int = 50000, n_steps: int = 60, n_paths: int = 4000,
             seed: int = 42, out_path: str = None) -> None:
    m = MODELS[model]
    out_path = out_path or m["dataset"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    params = sample_params(model, n_samples, rng)

    surfaces = np.full((n_samples, len(MATURITIES) * len(STRIKES)), np.nan)
    t0, kept = time.time(), 0
    for i in range(n_samples):
        surf = m["surface"](params[i], seed=int(rng.integers(1e9)), n_steps=n_steps, n_paths=n_paths)
        if np.isnan(surf).mean() > 0.5:
            continue
        surfaces[kept] = surf
        params[kept] = params[i]
        kept += 1
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{n_samples} processed ({kept} valid) - {time.time() - t0:.1f}s")

    np.savez_compressed(out_path, params=params[:kept], surfaces=surfaces[:kept],
                        maturities=MATURITIES, strikes=STRIKES, model=model,
                        param_names=np.array(m["param_names"]), lows=m["lows"], highs=m["highs"])
    print(f"Dataset saved to {out_path} - {kept}/{n_samples} valid samples")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="rbergomi")
    parser.add_argument("--n_samples", type=int, default=50000)
    parser.add_argument("--n_steps", type=int, default=60, help="Monte Carlo time steps (rough Bergomi)")
    parser.add_argument("--n_paths", type=int, default=4000, help="Monte Carlo paths (rough Bergomi)")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    generate(a.model, a.n_samples, a.n_steps, a.n_paths, seed=a.seed, out_path=a.out)
