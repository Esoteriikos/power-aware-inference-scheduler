"""What one run cost and how well it served its requests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sampler import PowerSampler
from .serve import RunResult
from .steps import Steps

# Power has settled once it stays under the cap this long.
SETTLED_S = 5.0


@dataclass(frozen=True)
class Response:
    """What followed one change of the cap or of the arrival rate."""

    kind: str
    at_s: float
    value: float
    settle_s: float | None
    peak_over_w: float
    over_cap_j: float
    p95_latency_s: float | None


@dataclass(frozen=True)
class Summary:
    policy: str
    cap: str
    cap_w: float
    rate: str
    joules_per_token: float
    p95_latency_s: float
    p50_latency_s: float
    p95_first_token_s: float
    within_target: float
    tokens_per_s: float
    mean_power_w: float
    peak_power_w: float
    over_cap_share: float
    energy_j: float
    energy_source: str
    duration_s: float
    completed: int
    failed: int
    longest_gap_s: float
    blind_s: float
    responses: list[Response] = field(default_factory=list)


def responses(result: RunResult, sampler: PowerSampler, rate: Steps) -> list[Response]:
    """One entry per change, covering the time until the next change or the end."""
    start, end = result.started, result.ended
    changes = [("cap", t, v) for t, v in result.cap.changes]
    changes += [("rate", t, v) for t, v in rate.changes]
    changes = sorted((c for c in changes if start + c[1] < end), key=lambda c: c[1])
    found = []
    for i, (kind, at, value) in enumerate(changes):
        t0 = start + at
        t1 = start + changes[i + 1][1] if i + 1 < len(changes) else end
        over = [(t, dt, w - result.cap.at(t - start)) for t, dt, w in sampler.segments(t0, t1)]
        settled: float | None = t0
        for t, dt, excess in over:
            if excess > 0:
                settled = t + dt
            elif t + dt - settled >= SETTLED_S:
                break
        if settled >= t1:
            settled = None
        latency = [
            r.finished - r.arrived
            for r in result.records
            if r.finished is not None and t0 <= r.arrived < t1
        ]
        found.append(
            Response(
                kind=kind,
                at_s=at,
                value=value,
                settle_s=None if settled is None else settled - t0,
                peak_over_w=max((max(0.0, x) for _, _, x in over), default=0.0),
                over_cap_j=sum(dt * max(0.0, x) for _, dt, x in over),
                p95_latency_s=float(np.percentile(latency, 95)) if latency else None,
            )
        )
    return found


def _blind_seconds(result: RunResult) -> float:
    """Time the controller held the safest setting for want of a usable reading."""
    times = [d.t for d in result.decisions] + [result.ended - result.started]
    pairs = zip(result.decisions, times[1:], strict=True)
    return sum(until - d.t for d, until in pairs if d.blind)


def summarize(
    result: RunResult, sampler: PowerSampler, p95_target_s: float, rate: float | Steps
) -> Summary:
    """Covers the whole run, from the first arrival's clock to the last token.

    The time to drain the queue counts, so a policy cannot look cheap by falling
    behind. `within_target` is a share of all requests, and a failed one is a miss.
    """
    done = [r for r in result.records if r.finished is not None]
    failed = [r for r in result.records if r.error is not None]
    if not done:
        reason = failed[0].error if failed else "no requests"
        raise RuntimeError(f"no request completed: {reason}")
    t0, t1 = result.started, result.ended
    samples = [w for _, w in sampler.window(t0, t1)]
    if not samples:
        raise RuntimeError("no power samples in the run")
    if result.energy_counter_j is not None:
        energy, source = result.energy_counter_j, "nvmlDeviceGetTotalEnergyConsumption"
    else:
        energy, source = sampler.energy_j(t0, t1), "integrated samples"
    latency = np.asarray([r.finished - r.arrived for r in done])
    first = np.asarray([r.first_token - r.arrived for r in done])
    tokens = sum(r.tokens for r in result.records)
    rate = Steps.of(rate)
    over = sum(dt for t, dt, w in sampler.segments(t0, t1) if w > result.cap.at(t - t0))
    return Summary(
        policy=result.policy,
        cap=str(result.cap),
        cap_w=result.cap.at(0),
        rate=str(rate),
        joules_per_token=energy / tokens,
        p95_latency_s=float(np.percentile(latency, 95)),
        p50_latency_s=float(np.percentile(latency, 50)),
        p95_first_token_s=float(np.percentile(first, 95)),
        within_target=float(np.sum(latency <= p95_target_s)) / len(result.records),
        tokens_per_s=tokens / (t1 - t0),
        mean_power_w=energy / (t1 - t0),
        peak_power_w=max(samples),
        over_cap_share=over / (t1 - t0),
        energy_j=energy,
        energy_source=source,
        duration_s=t1 - t0,
        completed=len(done),
        failed=len(failed),
        longest_gap_s=sampler.longest_gap(t0, t1),
        blind_s=_blind_seconds(result),
        responses=responses(result, sampler, rate),
    )
