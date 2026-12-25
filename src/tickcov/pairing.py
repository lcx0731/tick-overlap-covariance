"""Compile observation clocks into pairs of returns. All times are integer ticks."""

from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np


def _clock(times):
    values = tuple(times)
    if len(values) < 2 or any(
        isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in values
    ):
        raise ValueError("each clock requires at least two integer timestamps")
    ticks = tuple(map(int, values))
    if ticks[0] != 0 or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("clocks must start at zero and increase strictly")
    return ticks


def _clocks(x, y):
    x, y = _clock(x), _clock(y)
    if x[-1] != y[-1]:
        raise ValueError("both assets must be observed at the common horizon")
    return x, y


def _levels(values, length):
    raw = np.asarray(values)
    if raw.ndim not in (1, 2) or raw.shape[-1] != length or raw.dtype.kind not in "iuf":
        raise ValueError("expected real log prices, one per timestamp, optionally batched")
    levels = raw.astype(np.float64, copy=False)
    if not np.isfinite(levels).all():
        raise ValueError("log prices must be finite")
    return levels


@dataclass(frozen=True)
class Pairing:
    """Each term holds the start/end indices of one X return and one Y return."""

    x: tuple[int, ...]
    y: tuple[int, ...]
    terms: tuple[tuple[int, int, int, int], ...]
    scale: float = 1.0

    @property
    def coverage(self):
        seconds = sum(
            max(0, min(self.x[b], self.y[d]) - max(self.x[a], self.y[c]))
            for a, b, c, d in self.terms
        )
        return seconds / self.x[-1]

    def rescaled(self):
        """Divide the raw sum by its time coverage, assuming constant covariance rate."""
        if not self.coverage:
            raise ValueError("cannot rescale zero overlap")
        return replace(self, scale=1.0 / self.coverage)

    def estimate(self, x_levels, y_levels):
        """Sum products of log returns for a path or a matrix of paths."""
        x = _levels(x_levels, len(self.x))
        y = _levels(y_levels, len(self.y))
        if x.shape[:-1] != y.shape[:-1]:
            raise ValueError("the path counts must agree")
        a, b, c, d = np.asarray(self.terms, dtype=np.intp).reshape(-1, 4).T
        with np.errstate(over="raise", invalid="raise"):
            dx = x[..., b] - x[..., a]
            dy = y[..., d] - y[..., c]
            return self.scale * np.sum(dx * dy, axis=-1)


def hayashi_yoshida(x_times, y_times):
    """Match each pair of adjacent returns with strictly positive overlap."""
    x, y = _clocks(x_times, y_times)
    pairs = []
    i = j = 0
    while i + 1 < len(x) and j + 1 < len(y):
        end_x, end_y = x[i + 1], y[j + 1]
        if max(x[i], y[j]) < min(end_x, end_y):
            pairs.append((i, i + 1, j, j + 1))
        # On a tie both intervals end here. Neither overlaps the next one.
        if end_x <= end_y:
            i += 1
        if end_y <= end_x:
            j += 1
    return Pairing(x, y, tuple(pairs))


def previous_tick(x_times, y_times, step):
    """Use the latest quote at or before each grid point, including a short last bin."""
    x, y = _clocks(x_times, y_times)
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step <= 0:
        raise ValueError("step must be a positive integer")
    step = int(step)
    pairs = []
    a = c = 0
    for start in range(0, x[-1], step):
        stop = min(start + step, x[-1])
        b = bisect_right(x, stop) - 1
        d = bisect_right(y, stop) - 1
        if a != b and c != d:
            pairs.append((a, b, c, d))
        # Advance even if only one asset updated in the bin.
        a, c = b, d
    return Pairing(x, y, tuple(pairs))
