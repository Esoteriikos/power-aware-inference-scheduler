"""Power and speed at any batch size and clock, read off a measured grid.

Between two measured batch sizes, power is interpolated over the logarithm of the
batch and the time between tokens over the batch itself. A fitted formula was the
first choice and was replaced: on published H100 and B200 measurements it misses
held-out batch sizes by more (`scripts/check_published_curves.py`).

The error is measured the same way: each interior batch size is predicted from the
others. The controller uses it as headroom.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

MIN_BATCHES = 3


@dataclass(frozen=True)
class Point:
    """One measured setting, held steady."""

    batch: int
    clock: int
    watts: float
    watts_std: float
    tokens_per_s: float
    seconds: float
    samples: int

    @property
    def token_interval_s(self) -> float:
        return self.batch / self.tokens_per_s


def _rms(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


@dataclass(frozen=True)
class PowerModel:
    batches: tuple[int, ...]
    clocks: tuple[int, ...]
    # One row per clock, one column per batch.
    watts: tuple[tuple[float, ...], ...]
    intervals: tuple[tuple[float, ...], ...]
    power_error_w: float
    power_error_max_w: float
    interval_error: float  # as a fraction

    @property
    def batch_max(self) -> int:
        return self.batches[-1]

    @property
    def clock_max(self) -> int:
        return self.clocks[-1]

    @property
    def clock_min(self) -> int:
        return self.clocks[0]

    def _between_clocks(self, by_clock: list[float], clock: int) -> float:
        return float(np.interp(clock, self.clocks, by_clock))

    def interval(self, batch: float, clock: int) -> float:
        """Seconds between two tokens of one request."""
        rows = [float(np.interp(batch, self.batches, row)) for row in self.intervals]
        return self._between_clocks(rows, clock)

    def tokens_per_s(self, batch: float, clock: int) -> float:
        return batch / self.interval(batch, clock)

    def power(self, batch: float, clock: int) -> float:
        log_b = np.log(max(batch, self.batches[0]))
        rows = [float(np.interp(log_b, np.log(self.batches), row)) for row in self.watts]
        return self._between_clocks(rows, clock)

    def worst_power(self, limit: int, clock: int) -> float:
        """Highest power at any batch up to `limit`. A smaller batch can draw more."""
        return max(self.power(b, clock) for b in [*(b for b in self.batches if b < limit), limit])

    def running_batch(self, tokens_per_s: float, limit: int, clock: int) -> float:
        """Batch at which the GPU keeps up with the demand, at most `limit`.

        Little's law: requests in flight = tokens/s * seconds between tokens. The
        interval grows with the batch, so this is the fixed point of the two.
        """
        if tokens_per_s >= self.tokens_per_s(limit, clock):
            return float(limit)
        low, high = 0.0, float(limit)
        for _ in range(40):
            mid = 0.5 * (low + high)
            if self.tokens_per_s(mid, clock) < tokens_per_s:
                low = mid
            else:
                high = mid
        return high

    @classmethod
    def fit(cls, points: list[Point]) -> Self:
        batches = sorted({p.batch for p in points})
        clocks = sorted({p.clock for p in points})
        if len(batches) < MIN_BATCHES:
            raise ValueError(f"need at least {MIN_BATCHES} batch sizes, got {len(batches)}")
        at = {(p.clock, p.batch): p for p in points}
        missing = [(c, b) for c in clocks for b in batches if (c, b) not in at]
        if missing:
            raise ValueError(f"no measurement for clock and batch {missing}")
        watts = [[at[c, b].watts for b in batches] for c in clocks]
        intervals = [[at[c, b].token_interval_s for b in batches] for c in clocks]

        power_errors, interval_errors = [], []
        log_b = np.log(batches)
        for w, t in zip(watts, intervals, strict=True):
            for i in range(1, len(batches) - 1):
                keep = np.arange(len(batches)) != i
                guess = np.interp(log_b[i], log_b[keep], np.asarray(w)[keep])
                power_errors.append(float(guess - w[i]))
                guess = np.interp(batches[i], np.asarray(batches)[keep], np.asarray(t)[keep])
                interval_errors.append(float(guess / t[i] - 1))
        return cls(
            batches=tuple(batches),
            clocks=tuple(clocks),
            watts=tuple(map(tuple, watts)),
            intervals=tuple(map(tuple, intervals)),
            power_error_w=_rms(power_errors),
            power_error_max_w=max(map(abs, power_errors)),
            interval_error=_rms(interval_errors),
        )


@dataclass(frozen=True)
class Calibration:
    """Measured points, the model, and the conditions both hold for."""

    points: list[Point]
    model: PowerModel
    meta: dict[str, Any]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text(encoding="utf-8"))
        points = [Point(**p) for p in data["points"]]
        # Rebuilt from the points, so the file cannot hold a model that disagrees with them.
        return cls(points=points, model=PowerModel.fit(points), meta=data["meta"])
