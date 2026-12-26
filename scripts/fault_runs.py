"""Break a run on purpose on a GPU, and check what is left behind.

    sudo .venv/bin/python scripts/fault_runs.py

Needs a running `vllm serve`, root, and `results/calibration.json`. Cases:

  sigterm, sigkill   The run is stopped halfway. The power limit must return to its value,
                     and the clock under load to what it reached before.
  failing, hanging,  Power readings raise, block or repeat for a while. The controller must
  frozen             hold its safest setting, then go on, and every request must finish.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from powersched import cli
from powersched.engine import VllmEngine
from powersched.gpu import NvmlGpu

POLICY = "lookup-with-driver-limit"  # uses the clock and the power limit
STOPS = ("sigterm", "sigkill")
FAULTS = ("failing", "hanging", "frozen")


def child(fault: str, start_s: float, length_s: float, argv: list[str]) -> int:
    """`powersched` with power readings that go wrong for a while."""
    read = NvmlGpu.read_power
    began: list[float] = []
    last: list[float] = [0.0]

    def broken(gpu: NvmlGpu) -> float:
        now = time.monotonic()
        began.append(now) if not began else None
        into = now - began[0] - start_s
        if fault in FAULTS and 0 <= into < length_s:
            if fault == "failing":
                raise OSError("reading refused by fault_runs.py")
            if fault == "hanging":
                time.sleep(length_s - into)
            else:
                return last[0]
        last[0] = read(gpu)
        return last[0]

    NvmlGpu.read_power = broken
    return cli.main(argv)


async def clock_under_load(gpu: NvmlGpu, url: str, tokens: int) -> int:
    """Highest clock seen while one request runs."""
    top = 0
    async with VllmEngine(url) as engine:
        request = asyncio.create_task(engine.complete([100] * 64, tokens, lambda n: None))
        while not request.done():
            top = max(top, gpu.current_clock())
            await asyncio.sleep(0.05)
        await request
    return top


def power_limit(args: argparse.Namespace) -> float:
    with NvmlGpu(args.gpu) as gpu:
        return gpu.initial_limit_w


def start(args: argparse.Namespace, case: str, out: str) -> subprocess.Popen:
    fault = [case, str(args.fault_after), str(args.fault_length)]
    run = ["run", "--policy", POLICY, "--cap", args.cap, "--url", args.url, "--out", out]
    run += ["--gpu", str(args.gpu), "--calibration", str(args.calibration)]
    run += ["--duration", str(args.duration), *args.extra]
    return subprocess.Popen([sys.executable, __file__, "child", *fault, *run])


def stop_case(args: argparse.Namespace, case: str) -> dict:
    with NvmlGpu(args.gpu) as gpu:
        limit = gpu.initial_limit_w
        clock = asyncio.run(clock_under_load(gpu, args.url, args.probe_tokens))
    with tempfile.TemporaryDirectory() as out:
        process = start(args, case, out)
        deadline = time.monotonic() + 60
        while (during := power_limit(args)) == limit and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(args.fault_after)
        process.terminate() if case == "sigterm" else process.kill()
        stopped = time.monotonic()
        process.wait()
        while (after := power_limit(args)) != limit and time.monotonic() - stopped < 30:
            time.sleep(0.1)
        took = time.monotonic() - stopped
    time.sleep(args.quiet)  # the server drops the requests of the stopped run
    with NvmlGpu(args.gpu) as gpu:
        clock_after = asyncio.run(clock_under_load(gpu, args.url, args.probe_tokens))
    return {
        "case": case,
        "limit_before_w": limit,
        "limit_during_w": during,
        "limit_after_w": after,
        "restored_after_s": round(took, 2),
        "clock_before_mhz": clock,
        "clock_after_mhz": clock_after,
        "passed": during != limit and after == limit and clock_after >= 0.95 * clock,
    }


def reading_case(args: argparse.Namespace, case: str) -> dict:
    with tempfile.TemporaryDirectory() as out:
        code = start(args, case, out).wait()
        files = list(Path(out).glob("*.json"))
        run = json.loads(files[0].read_text(encoding="utf-8")) if files else None
    if run is None:
        return {"case": case, "exit_code": code, "passed": False}
    s = run["summary"]
    decisions = run["decisions"]
    blind = [d for d in decisions if d["blind"]]
    settings = {(d["batch"], d["clock"]) for d in blind}
    return {
        "case": case,
        "exit_code": code,
        "completed": s["completed"],
        "failed": s["failed"],
        "blind_s": round(s["blind_s"], 2),
        "longest_gap_s": round(s["longest_gap_s"], 2),
        "over_cap_share": s["over_cap_share"],
        "held": [list(x) for x in settings],
        "passed": code == 0
        and s["failed"] == 0
        and len(settings) == 1
        and not decisions[-1]["blind"],
    }


def main() -> int:
    if sys.argv[1:2] == ["child"]:
        return child(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", default=",".join((*STOPS, *FAULTS)))
    parser.add_argument("--cap", default="60%")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--calibration", type=Path, default=Path("results/calibration.json"))
    parser.add_argument("--duration", type=float, default=60.0, help="seconds of arrivals")
    parser.add_argument("--fault-after", type=float, default=20.0)
    parser.add_argument("--fault-length", type=float, default=15.0)
    parser.add_argument("--quiet", type=float, default=10.0, help="seconds after a stopped run")
    parser.add_argument("--probe-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("results/faults.json"))
    args, args.extra = parser.parse_known_args()  # the rest goes to `powersched run`
    results = []
    for case in args.cases.split(","):
        result = stop_case(args, case) if case in STOPS else reading_case(args, case)
        print(json.dumps(result), flush=True)
        results.append(result)
    with NvmlGpu(args.gpu) as gpu:
        meta = {"gpu": gpu.name, "driver": gpu.driver, "cap": args.cap, "policy": POLICY}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"meta": meta, "cases": results}, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
