"""A GPU and an engine with a known power curve, on an event loop with virtual time."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

from powersched.powermodel import Point

CLOCKS = [705, 845, 990, 1125, 1275, 1410]


def interval(batch: float, clock: int) -> float:
    phi = clock / CLOCKS[-1]
    return 0.012 + 0.004 / phi + 0.0003 * batch / phi


def power(batch: float, clock: int) -> float:
    if batch <= 0:
        return 60.0
    phi = clock / CLOCKS[-1]
    return 80 + phi**2 * (70 + 50 * math.log1p(batch))


def grid(batches=(1, 2, 4, 8, 16, 32, 64), noise: Callable[[], float] = lambda: 0.0) -> list[Point]:
    return [
        Point(b, c, power(b, c) + noise(), 1.0, b / interval(b, c), 5.0, 50)
        for c in CLOCKS
        for b in batches
    ]


class Double:
    """Power device and engine in one, so that power follows the requests in flight."""

    name = "double"
    clock_levels = CLOCKS

    def __init__(self) -> None:
        self.clock = CLOCKS[-1]
        self.running = 0
        self.peak_running = 0
        self.limit: float | None = None
        self.restored = 0
        self.fail_requests: set[int] = set()
        self._seen = 0
        self._reads = 0
        self.fault: Callable[[], float] | None = None

    def read_power(self) -> float:
        if self.fault is not None:
            return self.fault()
        # A real reading is never the same twice in a row while the GPU works.
        self._reads += 1
        return power(self.running, self.clock) + 0.001 * (self._reads % 2)

    def total_energy_j(self) -> float | None:
        return None

    def set_clock(self, mhz: int) -> None:
        assert mhz in CLOCKS
        self.clock = mhz

    def set_power_limit(self, watts: float) -> None:
        self.limit = watts

    def restore(self) -> None:
        self.restored += 1
        self.clock, self.limit = CLOCKS[-1], None

    async def complete(
        self, prompt: list[int], output_tokens: int, on_tokens: Callable[[int], None]
    ) -> None:
        self._seen += 1
        if self._seen in self.fail_requests:
            raise ConnectionError("engine closed the stream")
        self.running += 1
        self.peak_running = max(self.peak_running, self.running)
        try:
            while output_tokens:
                n = min(8, output_tokens)
                await asyncio.sleep(n * interval(self.running, self.clock))
                on_tokens(n)
                output_tokens -= n
        finally:
            self.running -= 1


class VirtualLoop(asyncio.SelectorEventLoop):
    """Jumps to the next timer instead of waiting for it."""

    def __init__(self) -> None:
        super().__init__()
        self._now = 0.0
        # Timers due within this are fired early; Windows sets it to 15.6 ms before 3.13.
        self._clock_resolution = 1e-9
        real_select = self._selector.select

        def select(timeout: float | None = None):
            if timeout is None:
                raise RuntimeError("nothing scheduled: the program under test is stuck")
            self._now += max(0.0, timeout)
            return real_select(0)

        self._selector.select = select

    def time(self) -> float:
        return self._now


def run_virtual(coro):
    with asyncio.Runner(loop_factory=VirtualLoop) as runner:
        return runner.run(coro)
