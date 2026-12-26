"""The scheduler: holds arrivals in a queue, admits up to the policy's batch limit,
and applies the policy's clock.

vLLM batches whatever is in flight, so limiting requests in flight limits the
running batch without changing the server.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from .engine import Engine
from .gpu import PowerDevice
from .policies import Observation, Policy, Setting
from .sampler import PowerSampler
from .steps import Steps
from .workload import Request


@dataclass
class Record:
    request: Request
    arrived: float
    admitted: float | None = None
    first_token: float | None = None
    finished: float | None = None
    tokens: int = 0
    error: str | None = None


@dataclass(frozen=True)
class DecisionRecord:
    t: float
    batch: int
    clock: int
    power_w: float | None
    queued: int
    running: int
    blind: bool = False


@dataclass(frozen=True)
class ServeConfig:
    cap: Steps
    interval_s: float = 0.5
    rate_window_s: float = 10.0
    # Output lengths assumed until enough requests have finished to measure them.
    expected_output: int = 256
    learn_after: int = 20
    # Without a power reading for this long, or with one that no longer changes while
    # the GPU works, the controller cannot know what it is doing.
    stale_after_s: float = 1.0
    frozen_after_s: float = 5.0
    give_up_after_s: float = 30.0


@dataclass
class RunResult:
    policy: str
    cap: Steps
    started: float
    ended: float
    energy_counter_j: float | None
    records: list[Record]
    decisions: list[DecisionRecord] = field(default_factory=list)


class Scheduler:
    def __init__(
        self,
        engine: Engine,
        gpu: PowerDevice,
        sampler: PowerSampler,
        policy: Policy,
        config: ServeConfig,
    ) -> None:
        self.engine, self.gpu, self.sampler = engine, gpu, sampler
        self.policy, self.config = policy, config
        self._queue: deque[Record] = deque()
        self._running: set[asyncio.Task[None]] = set()
        self._arrivals: deque[float] = deque()
        self._lengths: deque[int] = deque(maxlen=200)
        self._batch = 1
        self._clock: int | None = None
        self._start = 0.0
        self._driver_limit_w: float | None = None
        # Time worked since the power reading last changed.
        self._still_s = 0.0

    async def run(self, requests: list[Request]) -> RunResult:
        loop = asyncio.get_running_loop()
        records: list[Record] = []
        decisions: list[DecisionRecord] = []
        self._limit_driver(self.config.cap.at(0))
        self._apply(self.policy.start())
        energy = self.gpu.total_energy_j()
        self._start = loop.time()
        control = asyncio.create_task(self._control(decisions))
        try:
            for request in requests:
                due = self._start + request.arrival_s
                await self._unless_control_fails(control, asyncio.sleep(due - loop.time()))
                # Latency counts from when the request was due, even if this loop was late.
                record = Record(request, arrived=due)
                records.append(record)
                self._arrivals.append(due)
                self._queue.append(record)
                self._admit()
            while self._running:
                await self._unless_control_fails(
                    control, asyncio.wait(self._running, return_when=asyncio.FIRST_COMPLETED)
                )
            ended = loop.time()
            energy_end = self.gpu.total_energy_j()
        finally:
            tasks = [control, *self._running]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        used = energy_end - energy if energy is not None and energy_end is not None else None
        return RunResult(
            self.policy.name, self.config.cap, self._start, ended, used, records, decisions
        )

    @staticmethod
    async def _unless_control_fails(control: asyncio.Task[None], work) -> None:
        """Wait for `work`, but stop at once if the control loop has died."""
        task = asyncio.ensure_future(work)
        try:
            await asyncio.wait({task, control}, return_when=asyncio.FIRST_COMPLETED)
            if control.done():
                control.result()
        finally:
            if not task.done():
                task.cancel()

    # -- admission ---------------------------------------------------------
    def _admit(self) -> None:
        while self._queue and len(self._running) < self._batch:
            task = asyncio.create_task(self._serve(self._queue.popleft()))
            self._running.add(task)
            task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[None]) -> None:
        self._running.discard(task)
        if not task.cancelled():
            self._admit()

    async def _serve(self, record: Record) -> None:
        loop = asyncio.get_running_loop()
        record.admitted = loop.time()

        def on_tokens(n: int) -> None:
            if record.first_token is None:
                record.first_token = loop.time()
            record.tokens += n

        try:
            await self.engine.complete(
                record.request.prompt, record.request.output_tokens, on_tokens
            )
        except Exception as e:
            record.error = f"{type(e).__name__}: {e}"
            return
        record.finished = loop.time()
        self._lengths.append(record.tokens)

    # -- control -----------------------------------------------------------
    def _limit_driver(self, cap_w: float) -> None:
        if self.policy.driver_limit and cap_w != self._driver_limit_w:
            self.gpu.set_power_limit(cap_w)
            self._driver_limit_w = cap_w

    def _apply(self, setting: Setting) -> None:
        if setting.clock != self._clock:
            self.gpu.set_clock(setting.clock)
            self._clock = setting.clock
        self._batch = setting.batch
        self._admit()

    def _blind(self, now: float, elapsed: float) -> str | None:
        """Why the power readings cannot be used, if they cannot."""
        c = self.config
        age = self.sampler.age(now)
        if age > c.stale_after_s:
            return f"no power reading for {age:.1f} s"
        # An idle GPU can hold one value. Under load the reading is expected to move.
        if self.sampler.unchanged_for(now) < elapsed:
            self._still_s = 0.0
        elif self._running:
            self._still_s += elapsed
        if self._still_s > c.frozen_after_s:
            return f"the same power reading for {self._still_s:.1f} s of work"
        return None

    def _observe(self, now: float, elapsed: float) -> Observation:
        c = self.config
        while self._arrivals and self._arrivals[0] < now - c.rate_window_s:
            self._arrivals.popleft()
        window = min(c.rate_window_s, max(1.0, now - self._start))
        lengths = sorted(self._lengths)
        known = len(lengths) >= c.learn_after
        return Observation(
            power_w=self.sampler.mean_power(now - c.interval_s, now),
            cap_w=c.cap.at(now - self._start),
            interval_s=elapsed,
            queued=len(self._queue),
            running=len(self._running),
            arrivals_per_s=len(self._arrivals) / window,
            output_mean=sum(lengths) / len(lengths) if known else c.expected_output,
            output_p95=lengths[int(0.95 * (len(lengths) - 1))]
            if known
            else 1.5 * c.expected_output,
        )

    async def _control(self, decisions: list[DecisionRecord]) -> None:
        loop = asyncio.get_running_loop()
        now = self._start
        blind_since: float | None = None
        while True:
            last = now
            due = last + self.config.interval_s
            change = self.config.cap.next_change(last - self._start)
            if change is not None:
                # A new cap is acted on when it arrives, not at the next interval.
                due = min(due, self._start + change)
            await asyncio.sleep(due - loop.time())
            now = max(loop.time(), due)
            seen = self._observe(now, now - last)
            self._limit_driver(seen.cap_w)
            problem = self._blind(now, now - last)
            if problem is None:
                blind_since = None
                setting = self.policy.decide(seen)
            else:
                blind_since = last if blind_since is None else blind_since
                if now - blind_since > self.config.give_up_after_s:
                    raise RuntimeError(f"stopped: {problem}") from self.sampler.last_error
                # The first setting is the one that draws least.
                setting = self.policy.start()
            self._apply(setting)
            decisions.append(
                DecisionRecord(
                    now - self._start,
                    setting.batch,
                    setting.clock,
                    seen.power_w,
                    seen.queued,
                    seen.running,
                    blind=problem is not None,
                )
            )
