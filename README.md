# Covariance when the quotes arrive at different times

Two synthetic assets have an integrated covariance of **0.600**. On the fixed
observation clocks below, sampling the latest quotes every second gives an
expected covariance estimate of just **0.049**. The two sets of returns
capture only 49 of the 600 seconds of shared price movement.

This small Python project compares previous-tick sampling with the
Hayashi–Yoshida (HY) estimator. It calculates conditional means and variances
for the actual timestamps, then checks them against 16,384 simulated paths.
All prices and clocks are synthetic.

![Expected covariance rises with grid spacing. Under quote noise, a biased grid estimate can have lower RMSE than HY.](results/covariance.png)

## What changed when we added noise?

The table gives theoretical moments conditional on the two simulated clocks.
Root mean squared error (RMSE) uses 0.600 as the target. Independent quote
noise changes the variance while leaving each expectation unchanged.

| Method | Time covered | Expected value | Clean RMSE | Noisy RMSE |
| --- | ---: | ---: | ---: | ---: |
| Previous tick, 1 s | 8.2% | 0.049 | 0.5525 | 0.6108 |
| Previous tick, 20 s | 77.0% | 0.462 | 0.2448 | 0.4842 |
| Previous tick, 30 s | 84.0% | 0.504 | 0.2673 | 0.4703 |
| Previous tick, 120 s | 95.8% | 0.575 | 0.5166 | 0.6091 |
| Hayashi–Yoshida | 100.0% | 0.600 | 0.1985 | 0.5313 |

HY had the lowest clean RMSE among the estimators examined. Under the
chosen noise level, the 30-second grid had the lowest RMSE among the nine
raw grids and outperformed HY despite its downward bias. This comparison
uses a known simulation model and one fixed pair of clocks. It gives no
universal sampling rule.

The [numerical report](results/metrics.json) includes both clocks, every grid,
the rescaled variants, sampling errors of the means and Monte Carlo RMSEs.
For example, the noisy 30-second grid and HY had simulated RMSEs of 0.4688
and 0.5322, respectively.

## Run locally

The example runs offline after dependency installation. CI checks Python
3.11 and 3.13. From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
tick-covariance --output reproduced
```

The last command creates `metrics.json` and `covariance.png` in the selected
directory. Rendering and the last few digits of floating-point calculations
can vary by platform.

## Inspect a four-tick example

Supply log-price **levels** at strictly increasing integer timestamps. Both
clocks must include zero and the same final time. The estimator accepts one
path or batches with shape `(paths, quotes)` for each asset.

```python
from math import isclose
from tickcov import GaussianMarket, hayashi_yoshida, moments, previous_tick

x, y = (0, 2, 4), (0, 1, 3, 4)
px, py = (0, 2, 5), (0, 7, 18, 31)
grid = previous_tick(x, y, step=1)
hy = hayashi_yoshida(x, y)

assert grid.estimate(px, py) == 39
assert hy.estimate(px, py) == 108
assert grid.coverage == 0.25

market = GaussianMarket((0.6, 0.6, 0.6, -0.6))
assert isclose(moments(hy, market).mean, 0.30)
assert isclose(moments(grid, market).mean, -0.15)
assert isclose(moments(grid.rescaled(), market).mean, -0.60)
```

The first two assertions use hand-picked levels for arithmetic. The other
expectations use a separate Gaussian model on the same clocks. On the
one-tick grid only the last bin contains updates for both assets. Its returns
span (2, 4] and (3, 4], so their shared movement comes entirely from the
last tick, when correlation is negative. Dividing by the coverage fraction
magnifies the sign error. Even with constant correlation, the one-second
rescaling in the noisy 600-second experiment raises RMSE to 3.2267.

## How the estimates work

**Previous tick.** At each grid boundary, use the latest observation at or
before that time. Take differences along this grid and sum contemporaneous
return products. A reused quote gives a zero return. The final bin can be
shorter than the requested step.

**Hayashi–Yoshida.** Sweep the two sequences of adjacent returns. For each
pair whose intervals intersect for a strictly positive duration, add the
full return product once. Advance the clock whose interval ends first,
advancing both at a tie. Intervals that only touch at a boundary contribute
nothing. The sweep takes linear time in the number of observations.

**Coverage.** Sum the intersection lengths of all selected return pairs and
divide by the horizon. If covariance accrues at a constant rate, multiplying
the target by this fraction gives the raw estimator's conditional expectation.
HY partitions the whole common horizon into intersections. A grid can miss
parts of it. The optional `rescaled()` divides the raw estimate by coverage.

## Conditional benchmark

The model has T independent, zero-mean Gaussian pairs of latent increments.
Each asset's variance per tick is 1/T, and the cross-covariance at tick t is
ρₜ/T. The target is the sum of those cross-covariances. Unit horizon variances
make the target numerically equal to the average latent correlation. The
estimators compute covariance directly and do not normalize by sample variances.

The simulation adds independent, zero-mean Gaussian errors to observed
log-price levels, including the two endpoints. Each quote gets one draw.
Reusing a quote reuses that same error. Adjacent returns sharing a quote
therefore have a negative noise covariance.

For the paired returns indexed by i, write A and B for the within-asset
covariance matrices and C for the cross-covariance matrix. Entry Cᵢⱼ sums
ρₜ/T over the intersection of X interval i and Y interval j. A and B use
the within-asset overlap divided by T, plus the noise variance times the dot
product of the signed endpoint indicators. For a common multiplier s,
Gaussian fourth moments give

```text
estimate = s × sum_i X_i Y_i
mean     = s × trace(C)
variance = s² × sum_ij (A_ij B_ij + C_ij C_ji)
RMSE     = sqrt(variance + (mean − target)²)
```

This calculation retains dependence from repeated returns and shared noisy
endpoints. The dense moment calculation uses quadratic memory in the number
of paired terms. It is intended for small diagnostic examples. The estimator
itself operates on the list of return pairs.

## Reproducibility and checks

- The clock generator uses seed 20261225. Each interior second independently
  receives an X quote with probability 0.32 and a Y quote with probability
  0.15. Including forced endpoints gives 183 and 89 observations. The two
  clocks remain fixed throughout the experiment.
- Each scenario uses path seed 20261226, batches of 512 and 16,384 paths.
  The same latent paths drive both scenarios. The correlation is 0.6 and
  the quote error standard deviation is either 0 or 0.15 in normalized
  log-price units. The larger value is a deliberate stress case.
- Tests compare the sweep with explicit interval intersections for all
  1,024 pairs of clocks on six ticks. A separate calculation reconstructs
  the estimator as a quadratic form in independent shocks and checks its
  mean and variance against the overlap formulas.
- The demo checks simulated means against six theoretical Monte Carlo
  standard errors and simulated standard deviations against a 10% tolerance.
  These are regression checks on seeded draws. CI additionally compares
  the regenerated numerical report with the committed results.

## Scope and reading

The model assumes exogenous clocks, independent quote errors, zero drift,
and synchronized endpoints. It omits jumps, endogenous trading, correlated
noise and lead–lag dynamics. The experiment isolates one mechanism behind
sampling-related covariance attenuation. Financial applications would need
separate validation on observed data. This project is for educational use
only and does not constitute investment advice.

The overlap estimator follows Hayashi and Yoshida,
[On covariance estimation of non-synchronously observed diffusion processes](https://doi.org/10.3150/BJ/1116340299).
For previous-tick bias and market noise, see Zhang,
[Estimating covariation](https://galton.uchicago.edu/~mykland/paperlinks/Zhang_Epps_JoE_2011.pdf).
The code and synthetic examples are original. Released under the [MIT License](LICENSE).
