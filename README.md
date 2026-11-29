# Lazy constraint generation with quantum samplers

Code accompanying the paper *Making Quantum Sampling Practicable for Complex Integer Programs: A Lazy Constraint Generation Scheme* (V. H. Nguyen, submitted to ACM Transactions on Quantum Computing).

The code implements an exact cutting-plane loop driven by a sampler. At every round, the sampler proposes integer points of the embedded set (cycle covers for the routing problems, one-hot assignments for the generalized assignment problem). Every infeasible sample is separated by a violated inequality of the integer formulation, which then enters the sampled objective as a penalty, and every feasible sample updates the incumbent. No branching and no fractional separation are involved. Variational quantum circuits are simulated exactly (statevector), together with their interference-free classical analogues and idealized reference samplers.

## Installation

Python 3.10 or later with `numpy`, `scipy` (the LP master uses HiGHS through `scipy.optimize`) and `matplotlib` (for the figures). The code was tested with Python 3.12, numpy 2.4 and scipy 1.17.

```bash
pip install -r requirements.txt
python test_lazy_cut_vqe.py        # every test should print "ok"
```

## Files

| File | Content |
|---|---|
| `lazy_cut_vqe.py` | Main module: state spaces (derangements, assignments), problems (ATSP, ATSP with time windows, generalized assignment), samplers, LP master, Birkhoff–von Neumann decomposition, and the lazy-cut loop with the diagnostics of the convergence theorem. |
| `run_experiments.py` | Experiment driver: selection of hard instances, parallel runs, resumable campaigns, CSV outputs and summary tables (Markdown and LaTeX). |
| `analyze.py` | Statistical analysis of a results folder: paired tests, effect sizes with bootstrap intervals, improvement-probability statistics, cut relevance and effective temperature. |
| `sensitivity.py` | Compares two methods across several optimizer configurations, on the instances common to all of them. |
| `compare_configs.py` | Absolute performance of each method across configurations (ratio of samples to the optimum, paired by instance). |
| `plot_temperature.py` | Figure of the exact Boltzmann samplers as a function of temperature, with other methods as horizontal lines. |
| `resources.py` | Resource estimate (qubits, CNOT counts) of the circuits for the three problems. |
| `test_lazy_cut_vqe.py` | Unit tests: state spaces, involutions, adjoint gradients against finite differences (including the CVaR objective), validity of the cuts by brute force, Boltzmann limits, and the exact oracle. |

## Quick start

```bash
# ATSP, 8 cities, 15 hard instances, two-layer alternating ansatz and its classical analogue
python run_experiments.py --ns 8 --instances hard --trials 15 --seed 2000 --layers 2 \
    --methods rand+qaoa rand+stoch exact uniform \
    --objective-cut --objective cvar --explore 0.1 --no-certify --stop at-optimum \
    --shots 20 --max-rounds 60 --restarts 2 --maxiter 80 --jobs 4 --out demo
python analyze.py demo             # writes demo/analysis.md
```

## Reproducing the experiments of the paper

Instances are deterministic functions of their seed, and each results folder records the exact command-line arguments in `config.json`. The results folders of the paper, available on Zenodo together with this code, can therefore be regenerated from their `config.json`. For example, the two halves of the second confirmation experiment were obtained with:

```bash
for prob in atsp atsptw; do
  python run_experiments.py --problem $prob --tw-width 400 --ns 8 --instances hard \
      --trials 50 --seed 2000 --layers 2 \
      --methods rand+qaoa rand+vqe rand+stoch exact \
      --objective-cut --explore 0.1 --no-certify --stop at-optimum \
      --shots 20 --max-rounds 60 --restarts 2 --maxiter 80 --jobs 4 \
      --out conf2_${prob}_n8
done
```

The sensitivity study varies `--restarts`, `--maxiter` and `--objective` on the first fifteen of these instances (`--trials 15 --seed 2000`, methods `rand+qaoa rand+stoch`), and is analyzed with:

```bash
python sensitivity.py "default:conf2_atsp_n8,conf2_tw_n8" \
    "CVaR:sens_cvar_atsp,sens_cvar_atsptw" --out sensitivity
python compare_configs.py "default:conf2_atsp_n8,conf2_tw_n8" \
    "CVaR:sens_cvar_atsp,sens_cvar_atsptw"
```

### Replication of the CVaR effect (Section 6.2)

The folder `data/cvar_replication_n7/` contains the replication on fifteen fresh hard ATSP instances with seven cities (seeds from 3000), comparing the expected-energy objective with the CVaR objective at α = 0.1 and α = 0.25. It was obtained with:

```bash
common="--ns 7 --instances hard --trials 15 --seed 3000 --layers 2 \
  --methods rand+qaoa rand+stoch --objective-cut --explore 0.1 --no-certify \
  --stop at-optimum --shots 5 --max-rounds 30 --restarts 2 --maxiter 80"
python run_experiments.py $common --out rep_mean
python run_experiments.py $common --objective cvar --cvar-alpha 0.1 --out rep_cvar10
python run_experiments.py $common --objective cvar --cvar-alpha 0.25 --out rep_cvar25
```

and analyzed with:

```bash
python compare_configs.py "mean:rep_mean" "CVaR 0.1:rep_cvar10" "CVaR 0.25:rep_cvar25"
python sensitivity.py "mean:rep_mean" "CVaR 0.1:rep_cvar10" "CVaR 0.25:rep_cvar25" --out replication
```

## Problems (`--problem`)

- **`atsp`** (default): asymmetric traveling salesman problem. Embedded constraints: cycle covers (derangements). Lazy constraints: subtour-elimination constraints (SECs) in canonical form, the representative that does not contain city 0. Integer separation computes the cycle decomposition.
- **`atsptw`**: ATSP with time windows. City 0 is the depot, left at time 0; the travel time of an arc equals its cost; service at city j starts at max(arrival, a_j) and must start no later than b_j, waiting being allowed; the return to the depot has no deadline. Lazy constraints: SECs and **infeasible-path inequalities**. If a path P = (v_0, …, v_m) cannot respect the windows even when service at v_0 starts at a_{v_0}, then x(v_0 v_1) + … + x(v_{m−1} v_m) ≤ m − 1. Integer separation simulates the route from the depot, and the infeasible path found is shortened to its shortest infeasible suffix, which gives a stronger cut. Instances are built around a hidden random tour, so that they are always feasible: if that tour reaches city i at time s_i, then a_i = max(0, s_i − U[0, w/2]) and b_i = s_i + U[0, w/2], with w = `--tw-width` (400 in the paper).
- **`gap`**: generalized assignment problem. `--ns` gives the number of items m and `--gap-bins` the number of bins k; the state space has k^m states. Embedded constraints: each item in exactly one bin (one-hot register per item; the mixers move an item between two bins). Lazy constraints: **cover inequalities**. If the items S assigned to bin b overload it, then Σ_{i∈S} x_ib ≤ |S| − 1; integer separation reduces the overloading set to a minimal cover. Capacities are thus handled without slack variables. Instances: weights uniform in {1, …, 100}, costs c_ib = 111 − w_ib + U{−10, …, 10}, capacities C_b = ⌊0.8 Σ_i w_ib / k⌋.

## Methods (`--methods`)

A variational method is written `<init>+<sampler>`. The initial basis states are `rand` (uniform on the embedded set), `lp` (derived from the LP solution of the current master: Birkhoff–von Neumann components for the routing problems, independent rounding for the generalized assignment problem), `mix` (a fraction `--mix-frac` uniform, the rest from the LP) or `inc` (a fraction `--inc-frac` starting from the incumbent). They are redrawn at every round.

| Method | Description |
|---|---|
| `<init>+vqe` | Swap ansatz: layers of partial mixers cos θ I − i sin θ S, one parameter per mixer. |
| `<init>+qaoa` | Alternating ansatz: with L layers, W_L e^{−iγ_{L−1}φ} … e^{−iγ_1φ} W_1, where W_l is a layer of the swap ansatz and φ the penalized objective of the round. With `--layers 1` it reduces to `vqe`; use `--layers 2` or more. |
| `<init>+stoch` | Interference-free analogue: the same mixers, parameters and optimizer acting on probabilities, p ↦ cos²θ p + sin²θ Sp. Phase layers do not change probabilities, so `rand+stoch` with the same `--layers` is the exact classical control of both `rand+vqe` and `rand+qaoa`. |
| `<init>+bvn` | Samples drawn directly from the LP-derived distribution, without circuit. |
| `exact` | Exact oracle: returns a minimizer of the penalized objective by enumeration (improvement probability δ = 1). Idealized reference. |
| `boltz:<T>` | Exact Boltzmann distribution P(x) ∝ exp(−H(x)/T), computed by enumeration. Idealized reference; several temperatures can be run together, e.g. `boltz:10 boltz:100`. |
| `uniform` | Uniform sampling on the embedded set. |
| `grover` | Idealized amplitude amplification from the uniform superposition: the marked states are the improving points; the number of iterations follows the Boyer–Brassard–Høyer–Tapp schedule, and a measurement with k iterations costs k + 1 oracle queries. Computed analytically. |
| `<init>+vqeaa` | Idealized amplitude amplification applied to the optimized variational state, which keeps the circuit's distribution within the improving points. Computed analytically. |

## Main options

- `--objective-cut`: once an incumbent of cost u exists, adds the penalty of the cut c(x) ≤ u − 1 to the sampled objective, so that the unpenalized points are exactly the improving points. Recommended.
- `--objective {mean,cvar}` and `--cvar-alpha α`: the variational objective, the expected energy (default) or its CVaR at level α (mean energy of the lowest fraction α of the measurement distribution), with exact gradients. The CVaR objective is recommended.
- `--layers`, `--restarts`, `--maxiter`, `--ensemble-size`: circuit depth and optimizer settings (L-BFGS-B with exact adjoint gradients). The first restart reuses the previous round's parameters (`--no-warm-params` disables this); the others start from random parameters. At least two restarts are needed, since zero parameters are a stationary point of the objective.
- `--explore η`: mixes a fraction η of uniform sampling into every measurement, which guarantees a positive improvement probability whenever an improving point exists.
- `--shots`, `--max-rounds`: samples per round and round limit.
- `--instances hard`: keeps only instances on which the exact-oracle loop ends with a rounded LP bound strictly below the optimum; seeds are scanned upwards from `--seed` until `--trials` instances per size are found. The list is saved in `instances.csv`.
- `--stop`: stopping rule. `theorem --R k` stops after k consecutive non-productive rounds (convergence theorem); `calibrated` sets R from the theorem for an error `--epsilon`; `at-optimum` stops as soon as the incumbent reaches the known optimum, for evaluating samplers only; `nonew` stops when no new cut appears.
- `--no-certify`: disables stopping when the incumbent matches the rounded LP bound.
- `--penalty`: the penalty M (default n(c_max − c_min) + 1 for the routing problems, above the cost range).
- `--jobs`: number of parallel processes.

## Outputs (`--out`)

- `runs.csv`: one row per (instance, method): incumbent, optimality, gap, rounds, cuts, stopping reason, and time-to-optimum metrics (`first_opt_round`, `samples_at_opt`, `cuts_at_opt`, `queries_at_opt`), which do not depend on the stopping rule and are the preferred measures for comparing samplers.
- `rounds.csv`: one row per round, computed exactly from the sampling distribution: `delta_t` (probability that the round is productive), `delta_sampler` (the same for the sampler alone, without exploration; a round is *stalled* when it is below 10⁻³), `p_ground`, the number of relevant cuts, the separation rank and the effective temperature `T_eff`.
- `instances.csv`, `summary.md`, `summary.tex`, `config.json` (arguments and software versions), `errors.log`.

## Resuming a campaign

Results are written run by run. If a campaign is interrupted, rerunning **exactly the same command** skips the completed runs and redoes the interrupted ones. If the arguments that affect the results differ from those recorded in `config.json`, the driver refuses to mix results; use another `--out`, or `--fresh` to start over. `--summary-only` rebuilds the summary tables from the CSV files at any time, and `analyze.py` also works on partial results.

## A note on the number of samples

If `--shots` is comparable to the size of the state space (265 derangements at n = 6, 1 854 at n = 7, 14 833 at n = 8), any diffuse sampler nearly enumerates the space in a single round. Use n = 8 or a number of samples well below the size of the space, as in the paper (20 samples per round, at most 1 200 per run).

## Computing time

On one core, a run of a two-layer circuit at n = 8 takes a few minutes; at n = 9 the space has 133 496 states and runs are about ten times longer. `--jobs` parallelizes over instances and methods.

## Citation

If you use this code, please cite the paper above and the Zenodo record of the code and data: https://doi.org/10.5281/zenodo.XXXXXXX
