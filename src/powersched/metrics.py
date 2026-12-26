"""What one run cost and how well it served its requests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sampler import PowerSampler
from .serve import RunResult


@dataclass(frozen=True)
class Summary:
    policy: str
    cap_w: float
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


def summarize(result: RunResult, sampler: PowerSampler, p95_target_s: float) -> Summary:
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
    return Summary(
        policy=result.policy,
        cap_w=result.cap_w,
        joules_per_token=energy / tokens,
        p95_latency_s=float(np.percentile(latency, 95)),
        p50_latency_s=float(np.percentile(latency, 50)),
        p95_first_token_s=float(np.percentile(first, 95)),
        within_target=float(np.sum(latency <= p95_target_s)) / len(result.records),
        tokens_per_s=tokens / (t1 - t0),
        mean_power_w=energy / (t1 - t0),
        peak_power_w=max(samples),
        over_cap_share=sampler.time_over(result.cap_w, t0, t1) / (t1 - t0),
        energy_j=energy,
        energy_source=source,
        duration_s=t1 - t0,
        completed=len(done),
        failed=len(failed),
    )
