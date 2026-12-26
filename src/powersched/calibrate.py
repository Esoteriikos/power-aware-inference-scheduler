"""Measure power and token rate at each batch and clock, holding the batch steady."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import numpy as np

from .engine import Engine
from .gpu import PowerDevice
from .powermodel import Point
from .sampler import PowerSampler
from .workload import RequestSource, Workload

# A steady setting is not described by its samples if this much of it is missing.
MAX_GAP_S = 1.0


async def measure(
    engine: Engine,
    gpu: PowerDevice,
    sampler: PowerSampler,
    source: RequestSource,
    batch: int,
    clock: int,
    seconds: float,
    settle_s: float,
) -> Point:
    """`batch` clients that each send their next request when the last one ends."""
    loop = asyncio.get_running_loop()
    gpu.set_clock(clock)
    tokens = 0
    started = [asyncio.Event() for _ in range(batch)]

    async def client(i: int) -> None:
        def on_tokens(n: int) -> None:
            nonlocal tokens
            tokens += n
            started[i].set()

        prompt, output = source.body()
        # Stagger the first requests, or all clients would send prompts together.
        output = max(1, round(output * (i + 1) / batch))
        while True:
            await engine.complete(prompt, output, on_tokens)
            prompt, output = source.body()

    clients = [asyncio.create_task(client(i)) for i in range(batch)]

    async def window() -> tuple[float, float, int]:
        for event in started:
            await event.wait()
        await asyncio.sleep(settle_s)
        t0, before = loop.time(), tokens
        await asyncio.sleep(seconds)
        return t0, loop.time(), tokens - before

    timer = asyncio.create_task(window())
    try:
        # A client only ends by failing, so whichever finishes first decides the outcome.
        done, _ = await asyncio.wait({timer, *clients}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        t0, t1, count = timer.result()
    finally:
        for task in (timer, *clients):
            task.cancel()
        await asyncio.gather(timer, *clients, return_exceptions=True)
    gap = sampler.longest_gap(t0, t1)
    if gap > MAX_GAP_S:
        raise RuntimeError(
            f"power readings stopped for {gap:.1f} s at batch {batch}, {clock} MHz"
        ) from sampler.last_error
    watts = [w for _, w in sampler.window(t0, t1)]
    if not watts or not count:
        raise RuntimeError(f"nothing measured at batch {batch}, {clock} MHz; use more --seconds")
    return Point(
        batch=batch,
        clock=clock,
        watts=float(np.mean(watts)),
        watts_std=float(np.std(watts)),
        tokens_per_s=count / (t1 - t0),
        seconds=t1 - t0,
        samples=len(watts),
    )


async def sweep(
    engine: Engine,
    gpu: PowerDevice,
    sampler: PowerSampler,
    workload: Workload,
    settings: list[tuple[int, int]],
    seconds: float = 8.0,
    settle_s: float = 2.0,
    report: Callable[[Point], None] = lambda p: None,
) -> list[Point]:
    """Measure each (batch, clock)."""
    source = RequestSource(workload)
    points = []
    # Shuffled, so that slow warming of the board is not mistaken for a batch effect.
    for i in np.random.default_rng(workload.seed).permutation(len(settings)):
        batch, clock = settings[i]
        point = await measure(engine, gpu, sampler, source, batch, clock, seconds, settle_s)
        report(point)
        points.append(point)
    return sorted(points, key=lambda p: (p.clock, p.batch))
