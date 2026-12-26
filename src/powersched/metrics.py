"""Metrics from a run: joules per output token, latency percentiles, throughput,
time over the cap."""

from __future__ import annotations

from typing import Any

import numpy as np

from .scheduler import RunResult


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values), q))


def summarize(result: RunResult) -> dict[str, Any]:
    t0, t1 = result.t_start, result.t_end
    span = max(t1 - t0, 1e-9)
    finished = [r for r in result.records if r.finish is not None]
    tokens_out = sum(r.generated for r in finished)
    tokens_prompt = sum(r.req.prompt_len for r in finished)
    lat = [r.latency for r in finished if r.latency is not None]
    ttft = [r.ttft for r in finished if r.ttft is not None]
    s = result.sampler
    energy = s.energy_j(t0, t1)
    over = s.time_over(result.cfg.cap_w, t0, t1)
    pw = [x.watts for x in s.samples(t0, t1) if x.watts is not None]
    out: dict[str, Any] = {
        "policy": result.policy,
        "backend": result.backend,
        "simulated": result.simulated,
        "cap_w": result.cfg.cap_w,
        "duration_s": span,
        "requests": len(result.records),
        "completed": len(finished),
        "tokens_out": tokens_out,
        "tokens_prompt": tokens_prompt,
        "throughput_tok_s": tokens_out / span,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "latency_p99_s": percentile(lat, 99),
        "ttft_p95_s": percentile(ttft, 95),
        "energy_j": energy,
        "joules_per_token": (energy / tokens_out) if (energy is not None and tokens_out) else None,
        "mean_power_w": float(np.mean(pw)) if pw else None,
        "peak_power_w": float(np.max(pw)) if pw else None,
        "time_over_cap_s": over,
        "time_over_cap_frac": (over / span) if over is not None else None,
        "power_samples": len(pw),
        "decisions": len(result.decisions),
        "final_batch": result.decisions[-1].batch if result.decisions else None,
        "final_clock": result.decisions[-1].clock if result.decisions else None,
    }
    return out


def format_table(rows: list[dict[str, Any]], keys: list[str]) -> str:
    def fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
        return str(v)

    cells = [[fmt(r.get(k)) for k in keys] for r in rows]
    widths = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    head = " | ".join(k.ljust(w) for k, w in zip(keys, widths, strict=True))
    sep = "-+-".join("-" * w for w in widths)
    body = "\n".join(
        " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells
    )
    return f"{head}\n{sep}\n{body}"
