from math import sqrt

import numpy as np
import pytest

from tickcov import GaussianMarket, hayashi_yoshida, moments, previous_tick


def quadratic_reference(plan, market):
    """Recover the quadratic form by sending basis shocks through the estimator."""
    n = len(market.rho)
    size = 2 * n + len(plan.x) + len(plan.y)
    basis = np.eye(size)
    rho = np.array(market.rho)
    x = basis[:, :n]
    y = x * rho + basis[:, n:2*n] * np.sqrt(1 - rho**2)
    split = 2*n + len(plan.x)
    px = np.array([x[:, :t].sum(axis=1) for t in plan.x]).T / sqrt(n)
    py = np.array([y[:, :t].sum(axis=1) for t in plan.y]).T / sqrt(n)
    px += market.noise_sd * basis[:, 2*n:split]
    py += market.noise_sd * basis[:, split:]
    # q(e_i+e_j) - q(e_i) - q(e_j) = 2 Q_ij for symmetric Q.
    diagonal = plan.estimate(px, py)
    i, j = np.indices((size, size)).reshape(2, -1)
    both = plan.estimate(px[i] + px[j], py[i] + py[j])
    matrix = (both - diagonal[i] - diagonal[j]).reshape(size, size) / 2
    return np.trace(matrix), 2 * np.sum(matrix**2)


@pytest.mark.parametrize("noise", [0.0, 0.12])
@pytest.mark.parametrize("rho", [(0.65,) * 7, (1, -1, 0, 0.2, -0.6, 0.7, -0.2)])
def test_gaussian_moments_against_basis_probe(noise, rho):
    market = GaussianMarket(rho, noise)
    x, y = (0, 2, 3, 6, 7), (0, 1, 4, 5, 7)
    plans = [hayashi_yoshida(x, y), *(previous_tick(x, y, s) for s in (1, 2, 3, 8))]
    for plan in plans + [p.rescaled() for p in plans]:
        theory = moments(plan, market)
        expected = quadratic_reference(plan, market)
        np.testing.assert_allclose([theory.mean, theory.variance], expected, atol=1e-12, rtol=1e-12)


def test_synchronous_analytic_variance_and_signed_mean():
    times = range(11)
    for rho in (-1, -0.2, 0, 0.6, 1):
        result = moments(hayashi_yoshida(times, times), GaussianMarket((rho,) * 10))
        assert result.mean == pytest.approx(rho)
        assert result.variance == pytest.approx((1 + rho**2) / 10)


def test_reused_quote_noise_telescopes_across_short_returns():
    # The same Y return appears in every term. All internal X noise cancels.
    plan = hayashi_yoshida(range(8), (0, 7))
    market = GaussianMarket((0.4,) * 7, noise_sd=0.3)
    result = moments(plan, market)
    assert result.variance == pytest.approx((1 + 2 * 0.3**2)**2 + 0.4**2)


def test_time_varying_rate_reverses_sign_after_rescaling():
    market = GaussianMarket((0.6, 0.6, 0.6, -0.6))
    x, y = (0, 2, 4), (0, 1, 3, 4)
    plan = previous_tick(x, y, 1)
    assert market.target == pytest.approx(0.3)
    assert moments(hayashi_yoshida(x, y), market).mean == pytest.approx(0.3)
    assert moments(plan, market).mean == pytest.approx(-0.15)
    assert moments(plan.rescaled(), market).mean == pytest.approx(-0.6)


def test_sample_uses_the_same_latent_path_on_both_clocks_at_unit_correlation():
    plan = hayashi_yoshida((0, 1, 3, 5), (0, 2, 3, 5))
    market = GaussianMarket((1,) * 5)
    x, y = market.sample(plan, 20, np.random.default_rng(12))
    np.testing.assert_array_equal(x[:, [0, 2, 3]], y[:, [0, 2, 3]])


def test_incompatible_market_parameters():
    for rho, noise in [([], 0), ([1.01], 0), ([np.nan], 0), ([0], -1), ([0], np.inf)]:
        with pytest.raises(ValueError):
            GaussianMarket(rho, noise)
    with pytest.raises(ValueError, match="horizons"):
        moments(hayashi_yoshida([0, 1], [0, 1]), GaussianMarket((0, 1)))
