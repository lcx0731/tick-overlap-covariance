"""Fixed-clock experiment. All observations are generated locally."""

import argparse
from dataclasses import asdict
import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import GaussianMarket, hayashi_yoshida, moments, previous_tick

SEED = 20261225
HORIZON = 600
STEPS = (1, 2, 5, 10, 15, 20, 30, 60, 120)
PATHS = 16_384
BATCH = 512


def clocks():
    rng = np.random.default_rng(SEED)

    def draw(p):
        hits = np.flatnonzero(rng.random(HORIZON - 1) < p) + 1
        return (0, *hits.tolist(), HORIZON)

    return draw(0.32), draw(0.15)


def sign_example():
    x, y = (0, 2, 4), (0, 1, 3, 4)
    market = GaussianMarket((0.6, 0.6, 0.6, -0.6))
    grid = previous_tick(x, y, 1)
    return {
        "x": x, "y": y, "rho": market.rho, "target": market.target,
        "coverage": grid.coverage, "previous_mean": moments(grid, market).mean,
        "rescaled_mean": moments(grid.rescaled(), market).mean,
        "hy_mean": moments(hayashi_yoshida(x, y), market).mean,
    }


def scenario(x, y, noise_sd):
    market = GaussianMarket((0.6,) * HORIZON, noise_sd)
    hy = hayashi_yoshida(x, y)
    grids = [previous_tick(x, y, step) for step in STEPS]
    plans = [hy, *grids]
    estimates = np.empty((len(plans), PATHS))
    # Restarting this stream for each noise setting pairs the latent paths.
    rng = np.random.default_rng(SEED + 1)
    for start in range(0, PATHS, BATCH):
        quotes = market.sample(hy, BATCH, rng)
        for i, plan in enumerate(plans):
            estimates[i, start:start + BATCH] = plan.estimate(*quotes)

    def compare(plan, samples):
        theory = moments(plan, market)
        mean = float(samples.mean())
        mean_se = sqrt(theory.variance / PATHS)
        z = (mean - theory.mean) / mean_se
        sd = float(samples.std(ddof=1))
        if not abs(z) < 6 or not 0.9 < sd / sqrt(theory.variance) < 1.1:
            raise ArithmeticError("simulation and conditional moments disagree")
        return {
            **asdict(theory), "simulation_mean": mean, "simulation_sd": sd,
            "simulation_rmse": float(np.sqrt(np.mean((samples - market.target)**2))),
            "mean_se": mean_se, "mean_z": z,
        }

    return {
        "noise_sd": noise_sd, "target": market.target,
        "hy": {"terms": len(hy.terms), "coverage": hy.coverage, **compare(hy, estimates[0])},
        "grids": [
            {"seconds": step, "terms": len(plan.terms), "coverage": plan.coverage,
             "previous": compare(plan, sample),
             "rescaled": compare(plan.rescaled(), sample / plan.coverage)}
            for step, plan, sample in zip(STEPS, grids, estimates[1:], strict=True)
        ],
    }


def run():
    x, y = clocks()
    return {
        "data": "Synthetic Gaussian log prices with fixed exogenous observation clocks",
        "seed": SEED, "path_seed": SEED + 1, "paths": PATHS, "batch": BATCH,
        "seconds": HORIZON, "x_times": x, "y_times": y,
        "scenarios": [scenario(x, y, noise) for noise in (0.0, 0.15)],
        "changing_correlation": sign_example(),
    }


def main():
    from .plot import draw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    draw(report, args.output / "covariance.png")
    for result in report["scenarios"]:
        print(f"Quote noise SD {result['noise_sd']:.2f}, HY RMSE {result['hy']['rmse']:.4f}")
        print("  seconds   overlap   expected sum   grid RMSE   rescaled RMSE")
        for g in result["grids"]:
            print(f"  {g['seconds']:7}  {g['coverage']:8.1%}  {g['previous']['mean']:13.4f}"
                  f"  {g['previous']['rmse']:10.4f}  {g['rescaled']['rmse']:14.4f}")


if __name__ == "__main__":
    main()
