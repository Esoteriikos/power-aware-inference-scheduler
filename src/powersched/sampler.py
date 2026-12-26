"""Power samples at a fixed rate, on the same monotonic clock as request timestamps."""

from __future__ import annotations

import threading
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from types import TracebackType
from typing import Self

from .gpu import PowerDevice


class PowerSampler:
    def __init__(
        self, gpu: PowerDevice, hz: float = 10.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.gpu = gpu
        self.period = 1.0 / hz
        self.clock = clock
        self._t: list[float] = []
        self._w: list[float] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: Exception | None = None
        self._changed_at: float | None = None
        self._began = clock()

    # -- collection --------------------------------------------------------
    def sample_once(self) -> None:
        before = self.clock()
        watts = self.gpu.read_power()
        # The reading belongs to the middle of the call.
        t = 0.5 * (before + self.clock())
        with self._lock:
            if not self._w or watts != self._w[-1]:
                self._changed_at = t
            self._t.append(t)
            self._w.append(watts)

    def _run(self) -> None:
        due = self.clock()
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception as e:
                # A failed read may be brief. Its absence shows in `age`.
                self.last_error = e
            due += self.period
            delay = due - self.clock()
            if delay > 0:
                self._stop.wait(delay)
            else:
                due = self.clock()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            # A read that hangs in the driver must not hang the exit.
            self._thread.join(timeout=2)
            self._thread = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- health ------------------------------------------------------------
    def age(self, now: float) -> float:
        """Seconds since the last reading."""
        with self._lock:
            return now - (self._t[-1] if self._t else self._began)

    def unchanged_for(self, now: float) -> float:
        """Seconds since a reading differed from the one before it."""
        with self._lock:
            return now - (self._began if self._changed_at is None else self._changed_at)

    def longest_gap(self, t0: float, t1: float) -> float:
        times = [t0, *(t for t, _ in self.window(t0, t1)), t1]
        return max(b - a for a, b in zip(times, times[1:], strict=False))

    # -- queries -----------------------------------------------------------
    def window(self, t0: float, t1: float) -> list[tuple[float, float]]:
        with self._lock:
            i, j = bisect_left(self._t, t0), bisect_right(self._t, t1)
            return list(zip(self._t[i:j], self._w[i:j], strict=True))

    def mean_power(self, t0: float, t1: float) -> float | None:
        watts = [w for _, w in self.window(t0, t1)]
        return sum(watts) / len(watts) if watts else None

    def segments(self, t0: float, t1: float) -> list[tuple[float, float, float]]:
        """(start, seconds, watts) pieces covering [t0, t1], each sample held until the next."""
        pts = self.window(t0, t1)
        if not pts:
            return []
        starts = [t0, *(t for t, _ in pts[1:])]
        ends = [*(t for t, _ in pts[1:]), t1]
        return [(a, b - a, w) for a, b, (_, w) in zip(starts, ends, pts, strict=True)]

    def energy_j(self, t0: float, t1: float) -> float | None:
        segments = self.segments(t0, t1)
        return sum(dt * w for _, dt, w in segments) if segments else None
