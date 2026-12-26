"""Power and speed as functions of batch size and clock, fitted to measured points.

With phi = clock / highest clock and tps = output tokens per second:

    watts = w0 + w1*phi^k + w2*log(1+b) + w3*phi^k*log(1+b) + w4*b + w5*tps/1000
    seconds between a request's tokens = a0 + a1*b + a2/phi + a3*b/phi

Power rises with the clock faster than linearly once voltage rises with it, and
where that starts differs between GPUs. The exponent k is therefore chosen from
the data, by leave-one-out error. That error is what the controller uses as its
headroom, because it asks about settings between the measured ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

EXPONENTS = (1.0, 2.0, 3.0)
MIN_POINTS = 8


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


def _power_features(phi: np.ndarray, b: np.ndarray, tps: np.ndarray, k: float) -> np.ndarray:
    log_b = np.log1p(b)
    clock = phi**k
    return np.column_stack([np.ones_like(phi), clock, log_b, clock * log_b, b, tps / 1000.0])


def _interval_features(phi: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(phi), b, 1.0 / phi, b / phi])


def _solve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _leave_one_out(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Error at each point from a fit that did not see it."""
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        errors.append(y[i] - x[i] @ _solve(x[keep], y[keep]))
    return np.asarray(errors)


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


@dataclass(frozen=True)
class PowerModel:
    clock_max: int
    clock_min: int
    batch_max: int
    exponent: float
    power_coef: tuple[float, ...]
    interval_coef: tuple[float, ...]
    power_rmse_w: float
    power_loo_rmse_w: float
    power_loo_max_w: float
    interval_rmse_s: float
    interval_loo_rmse_s: float
    points: int

    def interval(self, batch: float, clock: int) -> float:
        """Seconds between two tokens of one request."""
        phi = clock / self.clock_max
        a = self.interval_coef
        return max(1e-4, a[0] + a[1] * batch + a[2] / phi + a[3] * batch / phi)

    def tokens_per_s(self, batch: float, clock: int) -> float:
        return batch / self.interval(batch, clock)

    def power(self, batch: float, clock: int) -> float:
        features = _power_features(
            np.asarray([clock / self.clock_max]),
            np.asarray([float(batch)]),
            np.asarray([self.tokens_per_s(batch, clock)]),
            self.exponent,
        )
        return float(features[0] @ np.asarray(self.power_coef))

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
        if len(points) < MIN_POINTS:
            raise ValueError(f"need at least {MIN_POINTS} calibration points, got {len(points)}")
        clock_max = max(p.clock for p in points)
        phi = np.asarray([p.clock / clock_max for p in points])
        b = np.asarray([float(p.batch) for p in points])
        tps = np.asarray([p.tokens_per_s for p in points])
        watts = np.asarray([p.watts for p in points])
        interval = np.asarray([p.token_interval_s for p in points])

        def loo(k: float) -> np.ndarray:
            return _leave_one_out(_power_features(phi, b, tps, k), watts)

        k = min(EXPONENTS, key=lambda e: _rms(loo(e)))
        x, xi = _power_features(phi, b, tps, k), _interval_features(phi, b)
        coef, interval_coef = _solve(x, watts), _solve(xi, interval)
        held_out = loo(k)
        return cls(
            clock_max=clock_max,
            clock_min=min(p.clock for p in points),
            batch_max=max(p.batch for p in points),
            exponent=k,
            power_coef=tuple(float(v) for v in coef),
            interval_coef=tuple(float(v) for v in interval_coef),
            power_rmse_w=_rms(watts - x @ coef),
            power_loo_rmse_w=_rms(held_out),
            power_loo_max_w=float(np.max(np.abs(held_out))),
            interval_rmse_s=_rms(interval - xi @ interval_coef),
            interval_loo_rmse_s=_rms(_leave_one_out(xi, interval)),
            points=len(points),
        )


@dataclass(frozen=True)
class Calibration:
    """Measured points, the fit, and the conditions both hold for."""

    points: list[Point]
    model: PowerModel
    meta: dict[str, Any]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text(encoding="utf-8"))
        tuples: Callable[[Any], Any] = lambda v: tuple(v) if isinstance(v, list) else v  # noqa: E731
        return cls(
            points=[Point(**p) for p in data["points"]],
            model=PowerModel(**{k: tuples(v) for k, v in data["model"].items()}),
            meta=data["meta"],
        )
