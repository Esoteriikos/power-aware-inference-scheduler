"""Power sampling at a fixed rate, aligned with the serving loop's clock.

With a real clock a thread reads the backend's power every 1/hz seconds.
With a virtual clock the sampler is driven by clock advances and emits one
sample for every grid point the advance crossed, reading the backend's power
for the state it is in during that interval.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from .backends.base import Backend
from .clock import Clock


@dataclass(frozen=True)
class Sample:
    t: float
    watts: float | None


class PowerSampler:
    def __init__(self, backend: Backend, clock: Clock, hz: float = 10.0) -> None:
        self.backend = backend
        self.clock = clock
        self.hz = hz
        self.period = 1.0 / hz
        self._samples: list[Sample] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._next_grid_t = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self.clock.is_real:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
            self._thread.start()
        else:
            self.clock.on_advance(self._catch_up)

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        next_t = self.clock.now()
        while not self._stop.is_set():
            w = self.backend.read_power()
            self._append(Sample(self.clock.now(), w))
            next_t += self.period
            delay = next_t - self.clock.now()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_t = self.clock.now()

    def _catch_up(self, t_from: float, t_to: float) -> None:
        while self._next_grid_t <= t_to:
            if self._next_grid_t > t_from or not self._samples:
                self._append(Sample(self._next_grid_t, self.backend.read_power()))
            self._next_grid_t += self.period

    def _append(self, s: Sample) -> None:
        with self._lock:
            self._samples.append(s)

    # -- queries -----------------------------------------------------------
    def samples(self, t0: float = -math.inf, t1: float = math.inf) -> list[Sample]:
        with self._lock:
            return [s for s in self._samples if t0 <= s.t <= t1]

    def mean_power(self, window_s: float, now: float | None = None) -> float | None:
        now = self.clock.now() if now is None else now
        vals = [s.watts for s in self.samples(now - window_s, now) if s.watts is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def energy_j(self, t0: float, t1: float) -> float | None:
        """Trapezoid integral of power over [t0, t1]. None if no power was measured."""
        pts = [(s.t, s.watts) for s in self.samples(t0, t1) if s.watts is not None]
        if len(pts) < 2:
            return None
        e = 0.0
        for (ta, wa), (tb, wb) in zip(pts, pts[1:], strict=False):
            e += 0.5 * (wa + wb) * (tb - ta)
        return e

    def time_over(self, cap: float, t0: float, t1: float) -> float | None:
        """Seconds during which measured power exceeded `cap`."""
        pts = [(s.t, s.watts) for s in self.samples(t0, t1) if s.watts is not None]
        if len(pts) < 2:
            return None
        over = 0.0
        for (ta, wa), (tb, _wb) in zip(pts, pts[1:], strict=False):
            if wa > cap:
                over += tb - ta
        return over

    def peak(self, t0: float, t1: float) -> float | None:
        vals = [s.watts for s in self.samples(t0, t1) if s.watts is not None]
        return max(vals) if vals else None
