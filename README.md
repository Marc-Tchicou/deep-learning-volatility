# Deep Learning Volatility

Numerical study and implementation of Horvath, Muguruza & Tomas (2021), *Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models*, Quantitative Finance 21(1), arXiv:1901.09647.

Supervised research project carried out under the supervision of Prof. Sergio Pulido (LPSM, Université Paris Cité), on neural-network approximation of pricing maps and fast calibration of stochastic and rough volatility models.

Author: Marc-Antony Tchicou (ENSIIE).

## Problem

Calibrating a volatility model means finding the parameters θ whose implied-volatility surface best matches the market:

$$\hat\theta = \arg\min_\theta \sum_{i,j} \big(\sigma^{\text{model}}(\theta; T_i, K_j) - \sigma^{\text{market}}(T_i, K_j)\big)^2 .$$

An optimiser needs thousands of evaluations of the pricing map θ ↦ σ^model(θ). This is cheap when prices have a closed form (Black-Scholes) or a semi-closed form (Heston). Rough volatility models reproduce the power-law explosion of the short-maturity at-the-money skew observed on equity markets, but they are not Markovian: they have no PDE and no characteristic function, and can only be priced by Monte Carlo. Each surface then costs a full simulation, and a calibration takes minutes to hours.

## Method

The paper splits the problem in two steps, which this implementation follows:

- **Off-line learning of the pricing map (Section 3).** A feed-forward network learns the map from model parameters to the whole implied-volatility surface on a fixed grid of 8 maturities × 11 strikes (the grid-based approach). Training data are generated once with the slow reference pricer: Monte Carlo for rough Bergomi, Fourier integration for Heston. Architecture as in Section 3.2.1: 4 hidden layers of 30 ELU units, linear output, parameters scaled to [−1, 1], outputs standardised per grid point.
- **On-line calibration through the network (Section 4).** The network is a deterministic, differentiable replacement of the pricer, so calibration becomes a small least-squares problem, solved with a bounded Levenberg-Marquardt-type (Trust-Region) algorithm and exact gradients from automatic differentiation.

Two models are studied, with Black-Scholes as the reference point:

- **Heston**, priced by the Lewis (2001) Fourier formula with the "little Heston trap" characteristic function, validated against the Black-Scholes limit, adaptive quadrature and Monte Carlo. Its training targets are exact, which isolates the approximation error of the network.
- **Rough Bergomi** (Bayer, Friz & Gatheral, 2016) with a piecewise-constant forward variance curve on 8 pillars, simulated by a Riemann-sum discretisation of the Volterra integral (4,000 antithetic paths per surface). Out-of-the-money options are priced to reduce noise, and implied vols whose price is below the simulation's resolution are masked rather than clipped.

## Experiments

All figures below are computed on held-out test surfaces (15% of 50,000 parameter draws per model), never seen during training.

| Experiment | Heston | Rough Bergomi |
|---|---|---|
| Surrogate R² on the test set | 0.9997 | 0.976 |
| Surrogate RMSE (vol points) | 0.11 | 0.72 |
| Median relative error | 0.14% | 1.7% |
| Pricing one surface: reference pricer → network | 7 ms → 0.3 µs | 13-25 ms (4k paths), ~260 ms (60k paths) → 0.3 µs |
| Calibration time per surface (CPU) | 0.26 s | 0.36 s |
| Median calibration fit, 200 test surfaces (vol points) | 0.04 | 0.3 |
| Median absolute parameter error, 200 test surfaces | v₀ 0.0002 · θ 0.0003 · κ 0.025 · σ 0.003 · ρ 0.003 | η 0.075 · ρ 0.030 · H 0.040 |

Two remarks, consistent with the paper's findings:

- the same small network is almost exact on Heston and limited by Monte Carlo noise on rough Bergomi: the off-line simulation budget sets the on-line accuracy (the paper uses 60,000 paths per surface, against 4,000 here);
- the Hurst exponent H is well identified in the rough regime (H < 0.2), the relevant one for equity indices, and only weakly above H ≈ 0.25, where surfaces with different H become almost indistinguishable on the 8 × 11 grid.

<p align="center"><img src="figures/parameter_recovery.png" width="95%"></p>

Sample sizes are chosen to run on a laptop CPU (about 25 minutes for rough Bergomi, 10 minutes for Heston), which accounts for the remaining gap with the paper's accuracy on rough Bergomi.

## Repository contents

```
deep_learning_volatility.ipynb   # walkthrough of the paper and all experiments
src/                             # pricers, dataset generation, network, training, calibration, evaluation
models/                          # trained networks and their metrics
figures/
README.md
```

The notebook is organised as: Black-Scholes and Monte Carlo convergence → Heston and its Fourier pricer → rough volatility (rough paths, power-law skew, why Monte Carlo pricing is slow) → the learned pricing map → accuracy on Heston and rough Bergomi → speed → calibration → identifiability of H through calibration loss landscapes. It only needs the trained networks in `models/`.

## Installation

```bash
pip install -r requirements.txt
jupyter notebook deep_learning_volatility.ipynb
```

To regenerate the datasets and retrain the networks:

```bash
python src/generate_dataset.py --model heston     # or --model rbergomi
python src/train.py --model heston
python src/evaluate.py --model heston
```

## References

- B. Horvath, A. Muguruza, M. Tomas (2021). Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models. Quantitative Finance, 21(1), 11-27. arXiv:1901.09647.
- C. Bayer, P. Friz, J. Gatheral (2016). Pricing under rough volatility. Quantitative Finance, 16(6), 887-904.
- J. Gatheral, T. Jaisson, M. Rosenbaum (2018). Volatility is rough. Quantitative Finance, 18(6), 933-949.
- S. Heston (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. Review of Financial Studies, 6(2), 327-343.
- H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert (2007). The little Heston trap. Wilmott Magazine, January, 83-92.
- A. Lewis (2001). A simple option formula for general jump-diffusion and other exponential Lévy processes. Working paper.

## Acknowledgments

I thank Prof. Sergio Pulido for his supervision and guidance throughout the project.
