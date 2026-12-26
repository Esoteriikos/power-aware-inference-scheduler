"""Real and virtual clocks.

The serving loop, the sampler and the backends all read time from one clock.
With the real clock, work takes the time it takes and `advance` is a no-op.
With the virtual clock, backends return how long a step would have taken and
the loop advances the clock by that amount, so a simulated run of minutes
finishes in milliseconds and is deterministic.
"""

from __future__ import annotations

import time
from collections.abc import Callable

AdvanceCallback = Callable[[float, float], None]


class Clock:
    is_real: bool = True

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._callbacks: list[AdvanceCallback] = []

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def sleep(self, dt: float) -> None:
        """Wait while idle."""
        if dt > 0:
            time.sleep(dt)

    def advance(self, dt: float) -> None:
        """Account for work that already took `dt` seconds. Real time has passed."""

    def on_advance(self, cb: AdvanceCallback) -> None:
        self._callbacks.append(cb)


class VirtualClock(Clock):
    is_real = False

    def __init__(self) -> None:
        super().__init__()
        self._t = 0.0

    def now(self) -> float:
        return self._t

    def sleep(self, dt: float) -> None:
        self.advance(dt)

    def advance(self, dt: float) -> None:
        if dt <= 0:
            return
        t_from = self._t
        self._t += dt
        for cb in self._callbacks:
            cb(t_from, self._t)
