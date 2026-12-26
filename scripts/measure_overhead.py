"""Measure what the scheduler itself costs: decisions, and reading 128 streams.

    uv run python scripts/measure_overhead.py

Needs no GPU. A second process plays the server and streams in vLLM's format, first as
fast as it can and then at a fixed pace.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from powersched.engine import VllmEngine
from powersched.policies import NAMES, Observation, batch_levels, make_policy
from powersched.powermodel import Point, PowerModel

STREAMS = 128
CLOCKS = [705, 840, 990, 1125, 1275, 1410]


# -- decisions -----------------------------------------------------------------
def example_model() -> PowerModel:
    """A full calibration grid. Decision time depends on its size, not on its values."""
    return PowerModel.fit(
        [
            Point(b, c, 100 + 30 * i + 0.1 * c, 1.0, 60 * b * c / (c + 5 * b), 8.0, 80)
            for i, b in enumerate(batch_levels(STREAMS))
            for c in CLOCKS
        ]
    )


def decision_times(rounds: int) -> dict[str, dict[str, float]]:
    model, times = example_model(), {}
    for name in NAMES:
        policy = make_policy(name, STREAMS, CLOCKS, model, 10.0, 0.03)
        policy.start()
        taken = []
        for i in range(rounds):
            seen = Observation(
                power_w=200 + i % 100,
                cap_w=260,
                interval_s=0.5,
                queued=i % 50,
                running=i % STREAMS,
                arrivals_per_s=i % 20,
                output_mean=256,
                output_p95=400,
            )
            t = time.perf_counter()
            policy.decide(seen)
            taken.append(1000 * (time.perf_counter() - t))
        taken.sort()
        times[name] = {
            "median_ms": round(statistics.median(taken), 4),
            "p99_ms": round(taken[int(0.99 * len(taken))], 4),
        }
    return times


# -- streams -------------------------------------------------------------------
def serve_streams() -> None:
    """The other process: `max_tokens` chunks per request, at the pace that was set."""
    pacing = {"interval": 0.0}

    async def models(_: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "example", "max_model_len": 4096}]})

    async def completions(request: web.Request) -> web.StreamResponse:
        n = (await request.json())["max_tokens"]
        interval = pacing["interval"]
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        loop = asyncio.get_running_loop()
        start = loop.time()
        for i in range(1, n + 1):
            event = {
                "id": "cmpl-0123456789abcdef",
                "object": "text_completion",
                "created": 1,
                "model": "example",
                "choices": [{"index": 0, "text": " token", "logprobs": None}],
                "usage": {"prompt_tokens": 512, "total_tokens": 512 + i, "completion_tokens": i},
            }
            await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            if interval:
                await asyncio.sleep(max(0.0, start + i * interval - loop.time()))
        await response.write(b"data: [DONE]\n\n")
        return response

    async def pace(request: web.Request) -> web.Response:
        pacing["interval"] = float(request.query["interval"])
        return web.Response()

    async def main() -> None:
        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_get("/pace", pace)
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        print(runner.addresses[0][1], flush=True)
        await asyncio.Event().wait()

    asyncio.run(main())


async def read_streams(url: str, tokens: int, interval: float) -> dict[str, float]:
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{url}/pace", params={"interval": str(interval)}) as r:
            r.raise_for_status()
    counted = 0

    def count(n: int) -> None:
        nonlocal counted
        counted += n

    async with VllmEngine(url) as engine:
        wall, cpu = time.perf_counter(), time.process_time()
        await asyncio.gather(*(engine.complete([1] * 512, tokens, count) for _ in range(STREAMS)))
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    return {
        "tokens": counted,
        "tokens_per_s": round(counted / wall),
        "share_of_one_core": round(cpu / wall, 3),
        "cpu_us_per_token": round(1e6 * cpu / counted, 1),
    }


def streams(tokens: int, repeats: int) -> dict[str, list[dict[str, float]]]:
    server = subprocess.Popen(
        [sys.executable, __file__, "--serve"], stdout=subprocess.PIPE, text=True
    )
    try:
        assert server.stdout is not None
        url = f"http://127.0.0.1:{int(server.stdout.readline())}"
        return {
            name: [asyncio.run(read_streams(url, tokens, pace)) for _ in range(repeats)]
            for name, pace in (("as_fast_as_possible", 0.0), ("one_token_every_40_ms", 0.04))
        }
    finally:
        server.kill()
        server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rounds", type=int, default=2000, help="decisions per policy")
    parser.add_argument("--tokens", type=int, default=250, help="tokens per stream")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/overhead.json"))
    args = parser.parse_args()
    if args.serve:
        serve_streams()
        return
    report = {
        "command": "uv run python scripts/measure_overhead.py",
        "machine": {
            "system": platform.system(),
            "processor": _processor(),
            "cores": os.cpu_count(),
            "python": platform.python_version(),
            "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
            "commit": os.environ.get("GITHUB_SHA"),
        },
        "settings": len(batch_levels(STREAMS)) * len(CLOCKS),
        "decision": decision_times(args.rounds),
        "streams": STREAMS,
        "client": streams(args.tokens, args.repeats),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


def _processor() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(x.split(":")[1].strip() for x in lines if x.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


if __name__ == "__main__":
    main()
