"""Finite-sample benchmarks conditional on exogenous clocks."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real

import numpy as np

from .pairing import Pairing


@dataclass(frozen=True)
class GaussianMarket:
    """Unit horizon variance per asset with one correlation per elementary tick."""

    rho: tuple[float, ...]
    noise_sd: float = 0.0

    def __post_init__(self):
        values = tuple(self.rho)
        if not values or any(isinstance(r, bool) or not isinstance(r, Real)
                             or not -1 <= r <= 1 for r in values):
            raise ValueError("supply a correlation in [-1, 1] for every tick")
        if (isinstance(self.noise_sd, bool) or not isinstance(self.noise_sd, Real)
                or not isfinite(self.noise_sd) or self.noise_sd < 0):
            raise ValueError("quote noise must have finite nonnegative standard deviation")
        object.__setattr__(self, "rho", tuple(map(float, values)))
        object.__setattr__(self, "noise_sd", float(self.noise_sd))

    @property
    def target(self):
        return float(np.mean(self.rho))

    def sample(self, plan: Pairing, paths: int, rng: np.random.Generator):
        """Simulate once on the underlying time axis, then read both clocks."""
        horizon = len(self.rho)
        if plan.x[-1] != horizon:
            raise ValueError("market and observation horizons differ")
        if type(paths) is not int or paths < 1:
            raise ValueError("paths must be a positive integer")
        rho = np.asarray(self.rho)
        first, other = rng.standard_normal((2, paths, horizon))
        second = rho * first + np.sqrt(1 - rho**2) * other

        def observe(shocks, timestamps):
            levels = np.cumsum(shocks, axis=1) / sqrt(horizon)
            quotes = np.column_stack((np.zeros(paths), levels))[:, timestamps]
            # Each quote gets one noise draw, even when several bins use it.
            return quotes + self.noise_sd * rng.standard_normal(quotes.shape)

        return observe(first, plan.x), observe(second, plan.y)


@dataclass(frozen=True)
class Moments:
    mean: float
    variance: float
    bias: float
    rmse: float


def _within(start, end, horizon, noise_var):
    """Return covariance includes the signs of both shared noise endpoints."""
    left = np.maximum.outer(start, start)
    right = np.minimum.outer(end, end)
    cov = np.maximum(right - left, 0) / horizon
    for u, v, sign in [(end, end, 1), (start, start, 1), (start, end, -1), (end, start, -1)]:
        cov += sign * noise_var * np.equal.outer(u, v)
    return cov


def moments(plan: Pairing, market: GaussianMarket) -> Moments:
    """Compute mean and variance by Gaussian fourth moments on the paired terms."""
    horizon = len(market.rho)
    if plan.x[-1] != horizon:
        raise ValueError("market and observation horizons differ")
    a, b, c, d = np.asarray(plan.terms, dtype=np.intp).reshape(-1, 4).T
    x, y = np.asarray(plan.x), np.asarray(plan.y)
    xx = _within(x[a], x[b], horizon, market.noise_sd**2)
    yy = _within(y[c], y[d], horizon, market.noise_sd**2)

    # xy[i,j] integrates the covariance rate over X_i intersect Y_j.
    left = np.maximum.outer(x[a], y[c])
    right = np.minimum.outer(x[b], y[d])
    cumulative = np.r_[0.0, np.cumsum(market.rho)] / horizon
    xy = cumulative[np.maximum(left, right)] - cumulative[left]
    mean = plan.scale * float(np.trace(xy))
    variance = plan.scale**2 * float(np.sum(xx * yy + xy * xy.T))
    bias = mean - market.target
    return Moments(mean, variance, bias, sqrt(variance + bias**2))
