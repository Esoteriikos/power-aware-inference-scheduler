"""Open-loop request generator: Poisson arrivals, variable prompt and output lengths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Request:
    id: int
    arrival: float
    prompt_len: int
    output_len: int


@dataclass
class WorkloadConfig:
    rate_rps: float = 4.0
    duration_s: float = 60.0
    prompt_mean: int = 256
    prompt_spread: float = 0.3  # std as a fraction of the mean
    output_mean: int = 128
    output_spread: float = 0.3
    seed: int = 1


def generate(cfg: WorkloadConfig) -> list[Request]:
    """Arrivals are open loop: they do not wait for the server."""
    rng = np.random.default_rng(cfg.seed)
    reqs: list[Request] = []
    t = 0.0
    i = 0
    while True:
        t += float(rng.exponential(1.0 / cfg.rate_rps))
        if t > cfg.duration_s:
            break
        p = int(max(4, round(rng.normal(cfg.prompt_mean, cfg.prompt_mean * cfg.prompt_spread))))
        o = int(max(1, round(rng.normal(cfg.output_mean, cfg.output_mean * cfg.output_spread))))
        reqs.append(Request(i, t, p, o))
        i += 1
    return reqs
