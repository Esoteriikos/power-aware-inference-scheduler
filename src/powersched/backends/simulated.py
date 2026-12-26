"""Analytic model of an A100-class GPU serving an LLM.

The shape and anchor points come from Patel et al., "Characterizing Power
Management Opportunities for LLMs in the Cloud", ASPLOS 2024
(https://dl.acm.org/doi/10.1145/3620666.3651329), measured with DCGM at
100 ms on A100 GPUs with SM clocks locked between 1.1 and 1.4 GHz:

- idle power is about 20% of TDP (Section 4.1);
- prompt (prefill) phases reach or exceed TDP, decode phases are longer and
  draw less, roughly 0.6 to 0.8 of TDP depending on the model (Figure 6,
  Insight 4);
- locking the SM clock reclaims up to 20% of peak power for up to 7%
  performance loss, and under 2% loss at about 100 MHz below the maximum;
  the power/performance relation is superlinear (Figure 10, Insight 7);
- larger batches lose more performance under the same frequency cut
  (Figure 10b).

The constants below reproduce those anchor points. They are not a fit to any
one model's trace: the paper gives trends and a handful of numbers, and the
exact step times are ours. The backend is deterministic for a given seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .base import Backend, Capabilities


@dataclass
class SimParams:
    tdp_w: float = 400.0
    idle_frac: float = 0.20  # idle power / TDP
    clock_max_mhz: float = 1410.0  # A100 SXM maximum SM clock
    clock_levels: list[float] = field(
        default_factory=lambda: [1095.0, 1140.0, 1185.0, 1230.0, 1275.0, 1320.0, 1365.0, 1410.0]
    )
    max_batch: int = 64
    # dynamic power scales as (f/f_max)^alpha; 1.3 gives ~20% peak power
    # reduction at 1.1 GHz with the utilization terms below
    power_clock_exp: float = 1.3
    # decode utilization of the dynamic power range: saturates with batch
    decode_util_min: float = 0.35
    decode_util_max: float = 0.90
    decode_util_batch_scale: float = 12.0
    # prefill utilization grows with the number of prompt tokens in the step
    prefill_util_base: float = 0.70
    prefill_util_per_token: float = 0.45 / 4096
    prefill_util_cap: float = 1.15
    # decode step time: memory-bound base plus compute term per sequence
    decode_base_s: float = 0.018
    decode_base_clock_frac: float = 0.25  # fraction of base that scales with 1/clock
    decode_per_seq_s: float = 0.00045
    # prefill: per prompt token, compute bound
    prefill_per_token_s: float = 0.0003
    prefill_fixed_s: float = 0.004
    prefill_clock_exp: float = 0.9
    noise_w: float = 3.0
    seed: int = 0


class SimulatedGPU(Backend):
    def __init__(self, params: SimParams | None = None, **overrides: float) -> None:
        self.p = params or SimParams()
        for k, v in overrides.items():
            if not hasattr(self.p, k):
                raise TypeError(f"unknown SimParams field {k!r}")
            setattr(self.p, k, v)
        self.caps = Capabilities(
            name="simulated",
            max_batch=self.p.max_batch,
            clock_levels=list(self.p.clock_levels),
            clock_unit="MHz",
            power_source="analytic model (Patel et al. 2024 anchors)",
            simulated=True,
        )
        self._clock = max(self.p.clock_levels)
        self._active: dict[int, int] = {}  # id -> prompt_len (unused beyond bookkeeping)
        self._power = self._idle_power()
        self._rng = np.random.default_rng(self.p.seed)

    # -- knobs -------------------------------------------------------------
    def set_clock(self, level: float) -> None:
        if level not in self.p.clock_levels:
            raise ValueError(f"clock {level} not in levels {self.p.clock_levels}")
        self._clock = level

    def clock(self) -> float:
        return self._clock

    def _phi(self) -> float:
        return self._clock / self.p.clock_max_mhz

    # -- power -------------------------------------------------------------
    def _idle_power(self) -> float:
        return self.p.tdp_w * self.p.idle_frac

    def _dyn_range(self) -> float:
        return self.p.tdp_w * (1.0 - self.p.idle_frac)

    def decode_power(self, batch: int, clock: float | None = None) -> float:
        phi = (clock or self._clock) / self.p.clock_max_mhz
        u = self.p.decode_util_min + (self.p.decode_util_max - self.p.decode_util_min) * (
            1.0 - math.exp(-batch / self.p.decode_util_batch_scale)
        )
        return self._idle_power() + self._dyn_range() * u * phi**self.p.power_clock_exp

    def prefill_power(self, prompt_tokens: int, clock: float | None = None) -> float:
        phi = (clock or self._clock) / self.p.clock_max_mhz
        u = min(
            self.p.prefill_util_cap,
            self.p.prefill_util_base + self.p.prefill_util_per_token * prompt_tokens,
        )
        return self._idle_power() + self._dyn_range() * u * phi**self.p.power_clock_exp

    def decode_time(self, batch: int, clock: float | None = None) -> float:
        phi = (clock or self._clock) / self.p.clock_max_mhz
        base = self.p.decode_base_s * (
            (1.0 - self.p.decode_base_clock_frac) + self.p.decode_base_clock_frac / phi
        )
        return base + self.p.decode_per_seq_s * batch / phi

    def prefill_time(self, prompt_tokens: int, clock: float | None = None) -> float:
        phi = (clock or self._clock) / self.p.clock_max_mhz
        return self.p.prefill_fixed_s + self.p.prefill_per_token_s * prompt_tokens / (
            phi**self.p.prefill_clock_exp
        )

    def read_power(self) -> float | None:
        noise = float(self._rng.normal(0.0, self.p.noise_w)) if self.p.noise_w > 0 else 0.0
        return max(0.0, self._power + noise)

    # -- steps -------------------------------------------------------------
    def prefill(self, ids: list[int], prompt_lens: list[int]) -> float:
        if len(self._active) + len(ids) > self.p.max_batch:
            raise ValueError("batch exceeds max_batch")
        for i, n in zip(ids, prompt_lens, strict=True):
            self._active[i] = n
        total = sum(prompt_lens)
        self._power = self.prefill_power(total)
        return self.prefill_time(total)

    def decode(self) -> float:
        b = len(self._active)
        if b == 0:
            return 0.0
        self._power = self.decode_power(b)
        return self.decode_time(b)

    def remove(self, ids: list[int]) -> None:
        for i in ids:
            self._active.pop(i, None)

    def active_count(self) -> int:
        return len(self._active)

    def idle(self) -> None:
        self._power = self._idle_power()
