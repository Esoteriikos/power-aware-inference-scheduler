"""The backend interface the scheduler is written against.

A backend owns the set of active requests (their KV state on a real engine),
runs one prefill or one decode step at a time, reports the power it draws and
exposes its knobs: the batch limit and a list of clock levels. On a GPU the
clock is the SM frequency in MHz; on the CPU backend it is the thread count.
Both change power in the same direction, and the controller only needs an
ordered list of levels.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Capabilities:
    name: str
    max_batch: int
    clock_levels: list[float] = field(default_factory=list)
    clock_unit: str = ""
    power_source: str | None = None
    simulated: bool = False

    @property
    def has_clock(self) -> bool:
        return len(self.clock_levels) > 1


class Backend(ABC):
    caps: Capabilities

    @abstractmethod
    def read_power(self) -> float | None:
        """Instantaneous power in watts, or None when nothing measures it."""

    @abstractmethod
    def set_clock(self, level: float) -> None: ...

    @abstractmethod
    def clock(self) -> float: ...

    @abstractmethod
    def prefill(self, ids: list[int], prompt_lens: list[int]) -> float:
        """Admit requests and process their prompts. Returns seconds taken.

        Each admitted request has produced its first token when this returns.
        """

    @abstractmethod
    def decode(self) -> float:
        """One decode step for every active request. Returns seconds taken."""

    @abstractmethod
    def remove(self, ids: list[int]) -> None: ...

    @abstractmethod
    def active_count(self) -> int: ...

    def idle(self) -> None:  # noqa: B027
        """Called when the loop has nothing to run."""

    def close(self) -> None:  # noqa: B027
        """Release resources."""

    def normalized_clock(self) -> float:
        levels = self.caps.clock_levels
        if not levels:
            return 1.0
        return self.clock() / max(levels)
