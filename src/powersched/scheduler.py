"""The serving loop: admits requests up to the controller's batch target,
runs prefill and decode steps on the backend, and records timestamps on the
same clock the power sampler uses."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .backends.base import Backend
from .clock import Clock
from .controller import ControlInput, Decision, Policy
from .sampler import PowerSampler
from .workload import Request


@dataclass
class RequestRecord:
    req: Request
    admit: float | None = None
    first_token: float | None = None
    finish: float | None = None
    generated: int = 0

    @property
    def latency(self) -> float | None:
        return None if self.finish is None else self.finish - self.req.arrival

    @property
    def ttft(self) -> float | None:
        return None if self.first_token is None else self.first_token - self.req.arrival


@dataclass
class DecisionLog:
    t: float
    batch: int
    clock: float
    power: float | None
    queue: int
    active: int


@dataclass
class RunConfig:
    cap_w: float
    control_interval_s: float = 0.5
    power_window_s: float = 0.5
    rate_window_s: float = 10.0
    default_output_len: int = 128
    default_prompt_len: int = 256


@dataclass
class RunResult:
    records: list[RequestRecord]
    decisions: list[DecisionLog]
    t_start: float
    t_end: float
    cfg: RunConfig
    policy: str
    backend: str
    simulated: bool
    sampler: PowerSampler = field(repr=False)


def serve(
    backend: Backend,
    clock: Clock,
    sampler: PowerSampler,
    requests: list[Request],
    policy: Policy,
    cfg: RunConfig,
) -> RunResult:
    pending: deque[Request] = deque(sorted(requests, key=lambda r: r.arrival))
    queue: deque[RequestRecord] = deque()
    active: dict[int, RequestRecord] = {}
    records: list[RequestRecord] = []
    decisions: list[DecisionLog] = []
    arrivals: deque[float] = deque()
    completed_out: list[int] = []
    completed_prompt: list[int] = []
    completed_lat: deque[float] = deque(maxlen=200)

    t_start = clock.now()
    next_control = t_start
    target_batch = backend.caps.max_batch
    policy.reset()

    def estimate_rate(now: float) -> float:
        while arrivals and arrivals[0] < now - cfg.rate_window_s:
            arrivals.popleft()
        span = min(cfg.rate_window_s, max(1.0, now - t_start))
        return len(arrivals) / span

    def control(now: float) -> None:
        nonlocal target_batch, next_control
        power = sampler.mean_power(cfg.power_window_s, now)
        mean_out = (
            sum(completed_out) / len(completed_out) if completed_out else cfg.default_output_len
        )
        mean_prompt = (
            sum(completed_prompt) / len(completed_prompt)
            if completed_prompt
            else cfg.default_prompt_len
        )
        p95 = None
        if completed_lat:
            lat = sorted(completed_lat)
            p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        inp = ControlInput(
            now=now,
            power_w=power,
            cap_w=cfg.cap_w,
            queue_len=len(queue),
            active=len(active),
            arrival_rate_rps=estimate_rate(now),
            mean_output_len=mean_out,
            mean_prompt_len=mean_prompt,
            recent_p95_s=p95,
            interval_s=cfg.control_interval_s,
        )
        d: Decision = policy.decide(inp)
        if backend.caps.has_clock and d.clock is not None and d.clock != backend.clock():
            backend.set_clock(d.clock)
        target_batch = max(1, min(backend.caps.max_batch, d.batch))
        decisions.append(
            DecisionLog(now, target_batch, backend.clock(), power, len(queue), len(active))
        )
        while next_control <= now:
            next_control += cfg.control_interval_s

    while pending or queue or active:
        now = clock.now()
        if now >= next_control:
            control(now)
        while pending and pending[0].arrival <= now:
            r = pending.popleft()
            arrivals.append(r.arrival)
            rec = RequestRecord(r)
            records.append(rec)
            queue.append(rec)
        if not active and not queue:
            if not pending:
                break
            backend.idle()
            clock.sleep(min(pending[0].arrival, next_control) - now + 1e-9)
            continue

        room = target_batch - len(active)
        if room > 0 and queue:
            admit = [queue.popleft() for _ in range(min(room, len(queue)))]
            t_admit = clock.now()
            dt = backend.prefill([a.req.id for a in admit], [a.req.prompt_len for a in admit])
            clock.advance(dt)
            t_first = clock.now()
            done: list[RequestRecord] = []
            for a in admit:
                a.admit = t_admit
                a.first_token = t_first
                a.generated = 1
                if a.generated >= a.req.output_len:
                    a.finish = t_first
                    done.append(a)
                else:
                    active[a.req.id] = a
            if done:
                backend.remove([a.req.id for a in done])
                for a in done:
                    completed_out.append(a.generated)
                    completed_prompt.append(a.req.prompt_len)
                    completed_lat.append(a.latency or 0.0)

        if active:
            dt = backend.decode()
            clock.advance(dt)
            t_tok = clock.now()
            finished: list[RequestRecord] = []
            for rec in active.values():
                rec.generated += 1
                if rec.generated >= rec.req.output_len:
                    rec.finish = t_tok
                    finished.append(rec)
            if finished:
                backend.remove([f.req.id for f in finished])
                for f in finished:
                    del active[f.req.id]
                    completed_out.append(f.generated)
                    completed_prompt.append(f.req.prompt_len)
                    completed_lat.append(f.latency or 0.0)

    t_end = clock.now()
    if clock.is_real:
        # let the sampler record the tail
        clock.sleep(sampler.period)
    return RunResult(
        records=records,
        decisions=decisions,
        t_start=t_start,
        t_end=t_end,
        cfg=cfg,
        policy=policy.name,
        backend=backend.caps.name,
        simulated=backend.caps.simulated,
        sampler=sampler,
    )
