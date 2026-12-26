"""Policies that choose a batch limit and a clock from what the last interval showed.

The two knobs react at different speeds. A lower clock cuts power within
milliseconds. A lower batch limit only stops new admissions, so power falls as
running requests finish, which takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .powermodel import PowerModel


@dataclass(frozen=True)
class Observation:
    power_w: float | None
    cap_w: float
    interval_s: float
    queued: int
    running: int
    arrivals_per_s: float
    output_mean: float
    output_p95: float


@dataclass(frozen=True)
class Setting:
    batch: int
    clock: int


class Policy(Protocol):
    name: str
    #: ask the driver to enforce the cap as well
    driver_limit: bool

    def start(self) -> Setting: ...

    def decide(self, seen: Observation) -> Setting: ...


def batch_levels(limit: int) -> list[int]:
    """Powers of two up to the limit, and the limit itself."""
    if limit < 1:
        raise ValueError("the batch limit must be at least 1")
    levels = []
    b = 1
    while b < limit:
        levels.append(b)
        b *= 2
    return [*levels, limit]


class Static:
    """Fixed batch limit and default clock. With `driver_limit`, the GPU's own power
    limit is set to the cap and the driver throttles the clock when it is reached."""

    def __init__(self, max_batch: int, clocks: list[int], driver_limit: bool = False) -> None:
        self.name = "power-limit" if driver_limit else "static"
        self.driver_limit = driver_limit
        self._setting = Setting(max_batch, max(clocks))

    def start(self) -> Setting:
        return self._setting

    def decide(self, seen: Observation) -> Setting:
        return self._setting


class Pid:
    """Feedback on measured power, moving along a ladder of settings.

    The ladder first raises the batch at the lowest clock, then the clock at the
    full batch. Coming down from the top it therefore lowers the clock first, which
    is the knob that acts quickly. The controller is in velocity form: it changes
    the position by the change in error plus the error over time, so holding at an
    end of the ladder builds up nothing to unwind.

    The rungs are coarse, so the power between two of them may never be reachable,
    and a rung slightly over the cap has too small an error to leave quickly. Being
    over the cap therefore moves down one rung at once and keeps the controller
    below that rung for `hold_s`.
    """

    driver_limit = False

    def __init__(
        self,
        max_batch: int,
        clocks: list[int],
        kp: float = 0.3,
        ki: float = 0.5,
        kd: float = 0.0,
        margin: float = 0.03,
        hold_s: float = 10.0,
        step_down: bool = True,
        name: str = "pid",
    ) -> None:
        self.name, self.step_down = name, step_down
        self.kp, self.ki, self.kd, self.margin, self.hold_s = kp, ki, kd, margin, hold_s
        ordered = sorted(clocks)
        self.ladder = [Setting(b, ordered[0]) for b in batch_levels(max_batch)]
        self.ladder += [Setting(max_batch, c) for c in ordered[1:]]
        self._position = 0.0
        self._index = 0
        self._errors: tuple[float, float] | None = None
        self._ceiling = len(self.ladder) - 1
        self._hold_left = 0.0

    def start(self) -> Setting:
        self._position, self._index, self._errors = 0.0, 0, None
        self._ceiling, self._hold_left = len(self.ladder) - 1, 0.0
        return self.ladder[0]

    def decide(self, seen: Observation) -> Setting:
        if seen.power_w is None:
            return self.ladder[self._index]
        error = 1.0 - self.margin - seen.power_w / seen.cap_w
        last, before = self._errors or (error, error)
        step = (
            self.kp * (error - last)
            + self.ki * error * seen.interval_s
            + self.kd * (error - 2 * last + before) / seen.interval_s
        )
        self._errors = (error, last)
        top = len(self.ladder) - 1
        self._hold_left -= seen.interval_s
        if self._hold_left <= 0:
            self._ceiling = top
        if self.step_down and seen.power_w > seen.cap_w:
            self._ceiling = max(0, self._index - 1)
            self._hold_left = self.hold_s
        self._position = min(self._ceiling / top, max(0.0, self._position + step)) if top else 0.0
        target = self._position * top
        # Half a rung would flip on noise; a little more than half does not.
        if abs(target - self._index) > 0.6:
            self._index = round(target)
        return self.ladder[self._index]


class Lookup:
    """The cheapest setting the fitted model says is safe and fast enough.

    A setting is safe when its power is under the cap less the headroom at every batch
    up to its limit, because the queue can fill the batch at any time and a GPU can draw
    more at a smaller batch than at a larger one. Among safe settings
    that keep up with the demand and meet the latency target, it takes the lowest
    power at the batch the demand produces. The token rate is set by the arrivals,
    so the lowest power is also the fewest joules per token.

    Headroom starts at twice the model's held-out error, or `margin` if larger. It
    widens while measured power is over the cap less `margin`, and relaxes slowly.
    """

    def __init__(
        self,
        max_batch: int,
        clocks: list[int],
        model: PowerModel,
        p95_target_s: float,
        margin: float = 0.03,
        max_load: float = 0.9,
        worst_case: bool = True,
        model_headroom: bool = True,
        feedback: bool = True,
        driver_limit: bool = False,
        name: str = "lookup",
    ) -> None:
        self.name, self.driver_limit = name, driver_limit
        self.worst_case, self.feedback = worst_case, feedback
        self._headroom_w = 2 * model.power_error_w if model_headroom else 0.0
        if max_batch > model.batch_max:
            raise ValueError(
                f"batch limit {max_batch} is above the calibrated {model.batch_max}; "
                "calibrate again or lower --max-batch"
            )
        outside = [c for c in clocks if not model.clock_min <= c <= model.clock_max]
        if outside:
            raise ValueError(f"clocks {outside} are outside the calibrated range")
        self.model, self.target, self.margin, self.max_load = model, p95_target_s, margin, max_load
        self.settings = [Setting(b, c) for b in batch_levels(max_batch) for c in sorted(clocks)]
        self._worst_power = {s: model.worst_power(s.batch, s.clock) for s in self.settings}
        self._extra_w = 0.0

    def start(self) -> Setting:
        self._extra_w = 0.0
        return min(self.settings, key=self._worst_power.__getitem__)

    def latency(self, setting: Setting, demand: float, tokens: float) -> float:
        """Predicted seconds from arrival to last token, for a request of `tokens` tokens."""
        running = max(1.0, self.model.running_batch(demand, setting.batch, setting.clock))
        load = demand / self.model.tokens_per_s(setting.batch, setting.clock)
        service = tokens * self.model.interval(running, setting.clock)
        # Waiting for a free slot: negligible at low load, grows without bound near 1.
        wait = service / setting.batch * load / max(1e-9, 1.0 - load)
        return service + wait

    def decide(self, seen: Observation) -> Setting:
        if self.feedback and seen.power_w is not None:
            if seen.power_w > seen.cap_w * (1.0 - self.margin):
                self._extra_w = min(0.3 * seen.cap_w, self._extra_w + 0.02 * seen.cap_w)
            else:
                self._extra_w = max(0.0, self._extra_w - 0.002 * seen.cap_w)
        # Arrivals plus the queue, to be cleared within one latency target.
        demand = seen.output_mean * (seen.arrivals_per_s + seen.queued / self.target)

        def draw(s: Setting) -> float:
            if self.worst_case:
                return self._worst_power[s]
            return self.model.power(self.model.running_batch(demand, s.batch, s.clock), s.clock)

        headroom = max(self.margin * seen.cap_w, self._headroom_w) + self._extra_w
        safe = [s for s in self.settings if draw(s) <= seen.cap_w - headroom]
        if not safe:
            return min(self.settings, key=self._worst_power.__getitem__)

        def speed(s: Setting) -> float:
            return self.model.tokens_per_s(s.batch, s.clock)

        good = [
            s
            for s in safe
            if demand <= self.max_load * speed(s)
            and self.latency(s, demand, seen.output_p95) <= self.target
        ]
        if not good:
            return max(safe, key=speed)

        def cost(s: Setting) -> tuple[float, int]:
            running = self.model.running_batch(demand, s.batch, s.clock)
            # Equal power: the larger limit absorbs a burst without queueing.
            return round(self.model.power(running, s.clock), 1), -s.batch

        return min(good, key=cost)


BASELINES = ("static", "power-limit")
MAIN = (*BASELINES, "pid", "lookup")
# One part switched off, or one added, to measure what it contributes.
VARIANTS = {
    "pid-no-step-down": {"step_down": False},
    "lookup-running-batch-only": {"worst_case": False},
    "lookup-fixed-headroom": {"model_headroom": False},
    "lookup-no-feedback": {"feedback": False},
    "lookup-with-driver-limit": {"driver_limit": True},
}
NAMES = (*MAIN, *VARIANTS)


def needs_model(name: str) -> bool:
    return name.startswith("lookup")


def needs_power_limit(name: str) -> bool:
    return name in ("power-limit", "lookup-with-driver-limit")


def make_policy(
    name: str,
    max_batch: int,
    clocks: list[int],
    model: PowerModel | None,
    p95_target_s: float,
    margin: float,
) -> Policy:
    options = VARIANTS.get(name, {})
    if name in BASELINES:
        return Static(max_batch, clocks, driver_limit=name == "power-limit")
    if name.startswith("pid"):
        return Pid(max_batch, clocks, margin=margin, name=name, **options)
    if not needs_model(name) or name not in NAMES:
        raise ValueError(f"unknown policy {name!r}; choose from {', '.join(NAMES)}")
    if model is None:
        raise ValueError(f"{name} needs a calibration")
    return Lookup(max_batch, clocks, model, p95_target_s, margin=margin, name=name, **options)
