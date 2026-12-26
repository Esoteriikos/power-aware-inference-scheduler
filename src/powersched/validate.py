"""Check a calibration on the GPU, at settings it did not use and at some it did."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .powermodel import Point, PowerModel


@dataclass(frozen=True)
class Check:
    batch: int
    clock: int
    held_out: bool
    predicted_w: float
    measured_w: float
    predicted_interval_s: float
    measured_interval_s: float
    within_headroom: bool

    @property
    def power_error(self) -> float:
        return self.predicted_w / self.measured_w - 1

    @property
    def interval_error(self) -> float:
        return self.predicted_interval_s / self.measured_interval_s - 1


def held_out_batches(model: PowerModel) -> list[int]:
    """The middle, on a log scale, of each gap between measured batch sizes."""
    pairs = zip(model.batches, model.batches[1:], strict=False)
    middles = [round((a * b) ** 0.5) for a, b in pairs if b - a > 1]
    return [m for m in middles if m not in model.batches]


def settings(model: PowerModel) -> list[tuple[int, int]]:
    """Held-out batches, and every other measured one again, at three clocks."""
    clocks = sorted({model.clocks[0], model.clocks[len(model.clocks) // 2], model.clocks[-1]})
    batches = held_out_batches(model) + list(model.batches[::2])
    return [(b, c) for b in batches for c in clocks]


def check(model: PowerModel, points: list[Point]) -> list[Check]:
    return [
        Check(
            batch=p.batch,
            clock=p.clock,
            held_out=p.batch not in model.batches,
            predicted_w=model.power(p.batch, p.clock),
            measured_w=p.watts,
            predicted_interval_s=model.interval(p.batch, p.clock),
            measured_interval_s=p.token_interval_s,
            within_headroom=p.watts <= model.power(p.batch, p.clock) + 2 * model.power_error_w,
        )
        for p in points
    ]


def summarize(checks: list[Check]) -> dict[str, dict[str, float]]:
    """Repeats show how far a second measurement of the same setting drifts. Held-out
    errors well above that are the model's own."""

    def rms(values: list[float]) -> float:
        return float(np.sqrt(np.mean(np.square(values))))

    groups = {
        "held_out": [c for c in checks if c.held_out],
        "repeated": [c for c in checks if not c.held_out],
    }
    return {
        name: {
            "settings": len(group),
            "power_rms_error": rms([c.power_error for c in group]),
            "power_worst_underestimate": max(0.0, -min(c.power_error for c in group)),
            "interval_rms_error": rms([c.interval_error for c in group]),
            "within_headroom": sum(c.within_headroom for c in group) / len(group),
        }
        for name, group in groups.items()
        if group
    }
