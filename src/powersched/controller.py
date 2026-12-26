"""Policies that pick a batch target and a clock level under a power cap.

- `static`: fixed batch and clock. With the maximum batch and the default
  clock this is the baseline: what a serving engine does when it does not know
  about the cap.
- `pid`: feedback on measured power. One scalar position on a ladder of
  (batch, clock) settings ordered from lowest to highest power; the ladder
  raises the batch first (cheap in latency, big in throughput) and the clock
  last.
- `lookup`: picks the (batch, clock) with the lowest predicted joules per token
  whose predicted power fits under the cap and whose predicted latency fits
  under the p95 target, using the fitted power model. A small feedback trim
  widens the margin when measured power still exceeds the setpoint, because
  the model has error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .backends.base import Capabilities
from .powermodel import PowerModel


@dataclass
class ControlInput:
    now: float
    power_w: float | None
    cap_w: float
    queue_len: int
    active: int
    arrival_rate_rps: float
    mean_output_len: float
    mean_prompt_len: float
    recent_p95_s: float | None
    interval_s: float


@dataclass
class Decision:
    batch: int
    clock: float | None = None


class Policy(Protocol):
    name: str

    def reset(self) -> None: ...

    def decide(self, inp: ControlInput) -> Decision: ...


def batch_levels(max_batch: int) -> list[int]:
    levels = [1]
    while levels[-1] * 2 < max_batch:
        levels.append(levels[-1] * 2)
    if levels[-1] != max_batch:
        levels.append(max_batch)
    return levels


class StaticPolicy:
    def __init__(self, caps: Capabilities, batch: int | None = None, clock: float | None = None):
        self.name = "static"
        self.batch = batch or caps.max_batch
        self.clock = (
            clock if clock is not None else (max(caps.clock_levels) if caps.clock_levels else None)
        )

    def reset(self) -> None:
        pass

    def decide(self, inp: ControlInput) -> Decision:
        return Decision(self.batch, self.clock)


class PIDPolicy:
    def __init__(
        self,
        caps: Capabilities,
        kp: float = 2.0,
        ki: float = 1.0,
        kd: float = 0.0,
        margin: float = 0.03,
    ) -> None:
        self.name = "pid"
        self.kp, self.ki, self.kd, self.margin = kp, ki, kd, margin
        clocks = sorted(caps.clock_levels) or [1.0]
        batches = batch_levels(caps.max_batch)
        ladder: list[tuple[int, float | None]] = [
            (b, clocks[0] if caps.clock_levels else None) for b in batches
        ]
        if caps.clock_levels:
            ladder += [(caps.max_batch, c) for c in clocks[1:]]
        self.ladder = ladder
        self.reset()

    def reset(self) -> None:
        self.u = 1.0
        self.integral = 0.0
        self.prev_error: float | None = None

    def decide(self, inp: ControlInput) -> Decision:
        if inp.power_w is not None:
            setpoint = inp.cap_w * (1.0 - self.margin)
            e = (setpoint - inp.power_w) / inp.cap_w
            dt = max(inp.interval_s, 1e-3)
            # anti-windup: do not integrate further into a saturated side
            if not ((self.u >= 1.0 and e > 0) or (self.u <= 0.0 and e < 0)):
                self.integral = max(-1.0, min(1.0, self.integral + e * dt))
            d = 0.0 if self.prev_error is None else (e - self.prev_error) / dt
            self.prev_error = e
            self.u = max(
                0.0, min(1.0, self.u + self.kp * e + self.ki * self.integral * dt + self.kd * d)
            )
        idx = int(round(self.u * (len(self.ladder) - 1)))
        b, c = self.ladder[idx]
        return Decision(b, c)


class LookupPolicy:
    def __init__(
        self,
        caps: Capabilities,
        model: PowerModel,
        p95_target_s: float,
        margin: float = 0.03,
        trim: bool = True,
        max_utilization: float = 0.9,
    ) -> None:
        self.name = "lookup"
        self.caps = caps
        self.model = model
        self.p95_target = p95_target_s
        self.base_margin = margin
        self.trim = trim
        self.max_util = max_utilization
        self.clocks = sorted(caps.clock_levels) or [model.clock_max]
        self.batches = batch_levels(caps.max_batch)
        self.reset()

    def reset(self) -> None:
        self.margin = self.base_margin
        self.last: Decision | None = None

    def decide(self, inp: ControlInput) -> Decision:
        if self.trim and inp.power_w is not None:
            setpoint = inp.cap_w * (1.0 - self.margin)
            if inp.power_w > setpoint:
                self.margin = min(0.5, self.margin + 0.02)
            elif inp.power_w < setpoint * 0.9:
                self.margin = max(self.base_margin, self.margin - 0.005)
        limit = inp.cap_w * (1.0 - self.margin)
        need_tok_s = inp.arrival_rate_rps * inp.mean_output_len * 1.1
        need_tok_s += inp.queue_len * inp.mean_output_len / max(self.p95_target, 0.1)

        best: tuple[float, int, float] | None = None
        fallback: tuple[float, int, float] | None = None  # (−tps, b, c) under cap
        coolest: tuple[float, int, float] | None = None
        for b in self.batches:
            for c in self.clocks:
                t_step = self.model.predict_step_time(b, c)
                tps = b / t_step
                p = self.model.predict_power(b, c, tps)
                if coolest is None or p < coolest[0]:
                    coolest = (p, b, c)
                if p > limit:
                    continue
                if fallback is None or tps > -fallback[0]:
                    fallback = (-tps, b, c)
                rho = need_tok_s / tps
                if rho >= self.max_util:
                    continue
                latency = inp.mean_output_len * t_step * (1.0 + rho / (2.0 * (1.0 - rho)))
                if latency > self.p95_target:
                    continue
                jpt = p / tps
                if best is None or jpt < best[0]:
                    best = (jpt, b, c)
        pick = best or fallback or coolest
        assert pick is not None
        _, b, c = pick
        self.last = Decision(b, c if self.caps.clock_levels else None)
        return self.last


def make_policy(
    name: str,
    caps: Capabilities,
    model: PowerModel | None = None,
    p95_target_s: float = 2.0,
    margin: float = 0.03,
    static_batch: int | None = None,
    static_clock: float | None = None,
    trim: bool = True,
) -> Policy:
    if name == "static":
        return StaticPolicy(caps, static_batch, static_clock)
    if name == "pid":
        return PIDPolicy(caps, margin=margin)
    if name == "lookup":
        if model is None:
            raise ValueError("lookup policy needs a fitted power model (run `powersched fit`)")
        return LookupPolicy(caps, model, p95_target_s, margin=margin, trim=trim)
    raise ValueError(f"unknown policy {name!r}; choose static, pid or lookup")
