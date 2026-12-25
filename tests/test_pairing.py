from itertools import product

import numpy as np
import pytest

from tickcov import hayashi_yoshida, previous_tick


def test_hand_calculated_returns_and_endpoint_convention():
    x, y = (0, 2, 4), (0, 1, 3, 4)
    px, py = (0, 2, 5), (0, 7, 18, 31)
    hy = hayashi_yoshida(x, y)
    assert hy.estimate(px, py) == 2 * 7 + 2 * 11 + 3 * 11 + 3 * 13
    fine = previous_tick(x, y, 1)
    assert fine.terms == ((1, 2, 2, 3),)
    assert fine.estimate(px, py) == 3 * 13
    assert fine.coverage == 1 / 4
    assert previous_tick(x, y, 2).estimate(px, py) == 2 * 7 + 3 * (11 + 13)


def test_shared_clock_only_uses_matching_returns():
    clock = (0, 2, 4, 6)
    plan = hayashi_yoshida(clock, clock)
    assert plan.terms == ((0, 1, 0, 1), (1, 2, 1, 2), (2, 3, 2, 3))
    assert plan.terms == previous_tick(clock, clock, 2).terms
    assert plan.estimate([4, 6, 5, 7], [2, 3, 0, 1]) == 7


def test_all_clock_pairs_on_six_ticks_against_slow_references():
    clocks = [(0, *(j + 1 for j in range(5) if bits & (1 << j)), 6) for bits in range(32)]
    for x, y in product(clocks, repeat=2):
        px = np.asarray([t**2 - 3*t for t in x])
        py = np.asarray([(-1)**t * (t + 1) for t in y])
        hy = hayashi_yoshida(x, y)
        pairs = [
            (i, i + 1, j, j + 1)
            for i in range(len(x) - 1) for j in range(len(y) - 1)
            if set(range(x[i], x[i + 1])) & set(range(y[j], y[j + 1]))
        ]
        assert list(hy.terms) == pairs
        assert hy.coverage == 1
        assert hy.estimate(px, py) == hayashi_yoshida(y, x).estimate(py, px)
        for step in (1, 2, 4, 9):
            grid = [*range(0, 6, step), 6]

            def sampled_returns(times, prices):
                asof = [max(i for i, t in enumerate(times) if t <= point) for point in grid]
                return np.diff(prices[asof])

            plan = previous_tick(x, y, step)
            assert plan.estimate(px, py) == sampled_returns(x, px) @ sampled_returns(y, py)
            assert 0 < plan.coverage <= 1


def test_batch_translation_and_irregular_last_bin():
    plan = previous_tick([0, 1, 3, 7], [0, 2, 4, 7], 4)
    x, y = np.arange(8).reshape(2, 4), np.array([[0, 1, 3, 7], [0, 3, 9, 8]])
    assert plan.terms == ((0, 2, 0, 2), (2, 3, 2, 3))
    np.testing.assert_array_equal(plan.estimate(x + 100, y - 24), [10, 17])


@pytest.mark.parametrize("bad", [[0], [1, 3], [0, 2, 2, 3], [0, 2, 1, 3],
                                 [0, 1.0, 3], [0, True, 3], [0, 2]])
def test_clocks_reject_ambiguity_or_different_endpoints(bad):
    with pytest.raises(ValueError):
        hayashi_yoshida(bad, [0, 3])


def test_bad_steps_and_quotes():
    clock = [0, 1, 3]
    for step in (True, 0, -1, 1.1):
        with pytest.raises(ValueError):
            previous_tick(clock, clock, step)
    plan = hayashi_yoshida(clock, clock)
    for bad in ([1, 2], [0, 1, np.nan], [2, 1, np.inf], [[1, 2, 3]], [0j, 1, 2]):
        with pytest.raises(ValueError):
            plan.estimate(bad, [0, 1, 2])
