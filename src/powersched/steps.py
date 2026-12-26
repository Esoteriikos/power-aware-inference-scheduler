"""A value that changes at given times: `80%/50%@40/80%@80`, or just `80%`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class Steps:
    #: (seconds from the start, value), the first at 0
    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        times = [t for t, _ in self.points]
        if (
            not times
            or times[0] != 0
            or any(b <= a for a, b in zip(times, times[1:], strict=False))
        ):
            raise ValueError("steps start at 0 and their times increase")
        if any(v <= 0 for _, v in self.points):
            raise ValueError("every value must be above 0")

    @classmethod
    def of(cls, value: float | Self) -> Self:
        return value if isinstance(value, cls) else cls(((0.0, float(value)),))

    @classmethod
    def parse(cls, text: str, convert: Callable[[str], float] = float) -> Self:
        points = []
        for i, part in enumerate(text.split("/")):
            value, at, time = part.partition("@")
            if bool(at) != (i > 0):
                raise ValueError(f"{text!r}: write VALUE, then /VALUE@SECONDS for each change")
            points.append((float(time) if at else 0.0, convert(value)))
        return cls(tuple(points))

    def at(self, t: float) -> float:
        return next(v for start, v in reversed(self.points) if t >= start or start == 0)

    def next_change(self, t: float) -> float | None:
        return next((start for start, _ in self.points if start > t), None)

    @property
    def changes(self) -> tuple[tuple[float, float], ...]:
        return self.points[1:]

    @property
    def values(self) -> list[float]:
        return [v for _, v in self.points]

    def __str__(self) -> str:
        first, *rest = self.points
        return "/".join([f"{first[1]:g}", *(f"{v:g}@{t:g}" for t, v in rest)])
