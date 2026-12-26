"""Calibration sweep and least-squares power model.

Power is fitted as a linear function of features of the normalized clock
(phi = clock / max clock), the batch size and tokens per second:

    P = w0 + w1*phi + w2*log(1+b) + w3*phi*log(1+b) + w4*b + w5*tps/1000

Decode step time is fitted as

    t = a0 + a1*b + a2/phi + a3*b/phi

so the controller can predict tokens per second for a setting it has not run.
The fit stores its in-sample RMSE and a leave-one-out RMSE; the latter is the
honest number, since the controller asks about points between grid points.
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backends.base import Backend
from .clock import Clock
from .sampler import PowerSampler


@dataclass
class CalPoint:
    batch: int
    clock: float
    watts_mean: float | None
    watts_std: float | None
    step_s: float
    tps: float
    n_samples: int
    steps: int


def calibrate(
    backend: Backend,
    clock: Clock,
    sampler: PowerSampler,
    batches: list[int],
    clocks: list[float],
    steps: int = 40,
    warm_steps: int = 5,
    min_seconds: float = 1.0,
    prompt_len: int = 128,
) -> list[CalPoint]:
    points: list[CalPoint] = []
    for c in clocks:
        if backend.caps.has_clock:
            backend.set_clock(c)
        for b in batches:
            ids = list(range(b))
            dt = backend.prefill(ids, [prompt_len] * b)
            clock.advance(dt)
            for _ in range(warm_steps):
                clock.advance(backend.decode())
            t0 = clock.now()
            n = 0
            while n < steps or clock.now() - t0 < min_seconds:
                clock.advance(backend.decode())
                n += 1
            t1 = clock.now()
            backend.remove(ids)
            watts = [s.watts for s in sampler.samples(t0, t1) if s.watts is not None]
            step_s = (t1 - t0) / n
            points.append(
                CalPoint(
                    batch=b,
                    clock=backend.clock() if backend.caps.has_clock else c,
                    watts_mean=float(np.mean(watts)) if watts else None,
                    watts_std=float(np.std(watts)) if watts else None,
                    step_s=step_s,
                    tps=b / step_s,
                    n_samples=len(watts),
                    steps=n,
                )
            )
    return points


def _power_features(phi: np.ndarray, b: np.ndarray, tps: np.ndarray) -> np.ndarray:
    lb = np.log1p(b)
    return np.column_stack([np.ones_like(phi), phi, lb, phi * lb, b, tps / 1000.0])


def _time_features(phi: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(phi), b, 1.0 / phi, b / phi])


@dataclass
class PowerModel:
    clock_max: float
    power_coef: list[float]
    time_coef: list[float]
    power_rmse_w: float
    power_max_abs_w: float
    power_loo_rmse_w: float
    time_rmse_s: float
    time_loo_rmse_s: float
    n_points: int
    mean_power_w: float
    backend: str
    simulated: bool
    hardware: str

    def predict_step_time(self, batch: int, clock: float) -> float:
        phi = np.asarray([clock / self.clock_max])
        f = _time_features(phi, np.asarray([float(batch)]))
        return float(max(1e-4, f @ np.asarray(self.time_coef)))

    def predict_power(self, batch: int, clock: float, tps: float | None = None) -> float:
        if tps is None:
            tps = batch / self.predict_step_time(batch, clock)
        phi = np.asarray([clock / self.clock_max])
        f = _power_features(phi, np.asarray([float(batch)]), np.asarray([tps]))
        return float(f @ np.asarray(self.power_coef))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PowerModel:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    def save(self, path: str | Path, points: list[CalPoint] | None = None) -> None:
        payload: dict[str, Any] = {"model": self.to_dict()}
        if points is not None:
            payload["calibration"] = [asdict(p) for p in points]
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PowerModel:
        d = json.loads(Path(path).read_text())
        return cls.from_dict(d["model"] if "model" in d else d)


def _lstsq_loo(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    rmse = float(np.sqrt(np.mean(resid**2)))
    max_abs = float(np.max(np.abs(resid)))
    loo = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        c, *_ = np.linalg.lstsq(x[mask], y[mask], rcond=None)
        loo.append(float(y[i] - x[i] @ c))
    loo_rmse = float(np.sqrt(np.mean(np.square(loo)))) if loo else math.nan
    return coef, rmse, max_abs, loo_rmse


def fit(points: list[CalPoint], clock_max: float, backend: str, simulated: bool) -> PowerModel:
    pts = [p for p in points if p.watts_mean is not None]
    if len(pts) < 7:
        raise ValueError(f"need at least 7 calibration points with measured power, got {len(pts)}")
    phi = np.asarray([p.clock / clock_max for p in pts])
    b = np.asarray([float(p.batch) for p in pts])
    tps = np.asarray([p.tps for p in pts])
    watts = np.asarray([p.watts_mean for p in pts], dtype=float)
    step = np.asarray([p.step_s for p in pts])
    pc, p_rmse, p_max, p_loo = _lstsq_loo(_power_features(phi, b, tps), watts)
    tc, t_rmse, _t_max, t_loo = _lstsq_loo(_time_features(phi, b), step)
    return PowerModel(
        clock_max=clock_max,
        power_coef=[float(v) for v in pc],
        time_coef=[float(v) for v in tc],
        power_rmse_w=p_rmse,
        power_max_abs_w=p_max,
        power_loo_rmse_w=p_loo,
        time_rmse_s=t_rmse,
        time_loo_rmse_s=t_loo,
        n_points=len(pts),
        mean_power_w=float(np.mean(watts)),
        backend=backend,
        simulated=simulated,
        hardware=f"{platform.node()} {platform.machine()} {platform.system()} {platform.release()}",
    )
