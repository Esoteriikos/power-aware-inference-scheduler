"""Open-loop requests: Poisson arrivals that do not wait for the server."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .steps import Steps

# Token ids every common tokenizer has, clear of the special tokens at the start.
TOKEN_RANGE = (1_000, 20_000)


@dataclass(frozen=True)
class Workload:
    rate: float | Steps = 4.0
    duration_s: float = 120.0
    prompt_tokens: int = 512
    output_tokens: int = 256
    spread: float = 0.3  # standard deviation of both lengths, as a fraction of the mean
    max_total_tokens: int | None = None
    seed: int = 1


@dataclass(frozen=True)
class Request:
    id: int
    arrival_s: float
    prompt: list[int]
    output_tokens: int


class RequestSource:
    """Draws request bodies. Prompts are random tokens, so no two share a cached prefix."""

    def __init__(self, workload: Workload) -> None:
        self.workload = workload
        self._rng = np.random.default_rng(workload.seed)

    def _length(self, mean: int) -> int:
        spread = self.workload.spread
        drawn = self._rng.normal(mean, spread * mean)
        return int(np.clip(round(drawn), 1, round(mean * (1 + 3 * spread))))

    def body(self) -> tuple[list[int], int]:
        w = self.workload
        prompt, output = self._length(w.prompt_tokens), self._length(w.output_tokens)
        if w.max_total_tokens is not None and prompt + output > w.max_total_tokens:
            raise ValueError(
                f"a request of {prompt} + {output} tokens is longer than the server's "
                f"{w.max_total_tokens}; shorten the workload or raise --max-model-len"
            )
        return self._rng.integers(*TOKEN_RANGE, size=prompt).tolist(), output

    def arrivals(self) -> Iterator[Request]:
        rate = Steps.of(self.workload.rate)
        t, i = 0.0, 0
        while True:
            change = rate.next_change(t)
            t += float(self._rng.exponential(1.0 / rate.at(t)))
            if change is not None and t >= change and change < self.workload.duration_s:
                # A Poisson process has no memory, so it can restart at the change.
                t = change
                continue
            if t >= self.workload.duration_s:
                return
            prompt, output = self.body()
            yield Request(i, t, prompt, output)
            i += 1


def generate(workload: Workload) -> list[Request]:
    requests = list(RequestSource(workload).arrivals())
    if not requests:
        raise ValueError("the workload has no requests; raise the rate or the duration")
    return requests
