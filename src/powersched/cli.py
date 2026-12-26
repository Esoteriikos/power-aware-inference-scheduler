"""powersched: serve requests through vLLM under a GPU power cap."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import signal
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pynvml

from . import __version__, validate
from .calibrate import sweep
from .engine import EngineError, VllmEngine
from .gpu import GpuPermissionError, NvmlGpu
from .metrics import Summary, summarize
from .policies import (
    BASELINES,
    MAIN,
    NAMES,
    Policy,
    batch_levels,
    make_policy,
    needs_model,
    needs_power_limit,
)
from .powermodel import MIN_BATCHES, Calibration, Point, PowerModel
from .report import load_runs, losses, response_table, table, write_csv
from .sampler import PowerSampler
from .serve import RunResult, Scheduler, ServeConfig
from .steps import Steps
from .workload import Workload, generate


def parse_cap(text: str, default_limit_w: float) -> Steps:
    return Steps.parse(text, lambda value: parse_watts(value, default_limit_w))


def parse_watts(text: str, default_limit_w: float) -> float:
    """`250` is watts, `75%` is a share of the GPU's default power limit."""
    watts = float(text[:-1]) / 100 * default_limit_w if text.endswith("%") else float(text)
    if watts <= 0:
        raise ValueError(f"the cap must be above 0 W, got {text}")
    return watts


def _commit() -> str | None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "-s") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _meta(gpu: NvmlGpu, engine: VllmEngine) -> dict[str, Any]:
    return {
        "command": "powersched " + " ".join(sys.argv[1:]),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _commit(),
        "gpu": gpu.name,
        "driver": gpu.driver,
        "default_limit_w": gpu.default_limit_w,
        "power_source": gpu.power_source,
        "model": engine.model,
        "vllm": engine.version,
        "powersched": __version__,
        "python": platform.python_version(),
    }


def _workload(args: argparse.Namespace, engine: VllmEngine) -> Workload:
    return Workload(
        rate=Steps.parse(args.rate),
        duration_s=args.duration,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        max_total_tokens=engine.max_model_len,
        seed=args.seed,
    )


def _engine(args: argparse.Namespace) -> VllmEngine:
    return VllmEngine(args.url, args.model, os.environ.get("VLLM_API_KEY"))


def _gpu(args: argparse.Namespace) -> NvmlGpu:
    return NvmlGpu(args.gpu, levels=args.clock_levels, clock_control=not args.no_clock_control)


def require_control(gpu: NvmlGpu, names: list[str]) -> None:
    """Fail before the first run rather than between two of them."""
    moves_clock = len(gpu.clock_levels) > 1 and any(n not in BASELINES for n in names)
    if (moves_clock or any(map(needs_power_limit, names))) and not gpu.can_control():
        raise GpuPermissionError(
            "changing the clock or the power limit needs root; use sudo, "
            "or --no-clock-control without the power-limit policy"
        )


# -- info ------------------------------------------------------------------
def cmd_info(args: argparse.Namespace) -> int:
    with _gpu(args) as gpu:
        low, high = gpu.limit_range_w
        print(f"GPU            {gpu.name}, driver {gpu.driver}")
        print(f"Power now      {gpu.read_power():.0f} W, from {gpu.power_source}")
        print(
            f"Power limit    default {gpu.default_limit_w:.0f} W, range {low:.0f} to {high:.0f} W"
        )
        print(f"Clock levels   {', '.join(map(str, gpu.clock_levels))} MHz")
        print(f"Energy counter {'yes' if gpu.total_energy_j() is not None else 'no'}")
        print(f"Can control    {'yes' if gpu.can_control() else 'no, run with sudo'}")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    with _gpu(args) as gpu:
        gpu.reset()
        print(f"clock unlocked, power limit {gpu.default_limit_w:.0f} W")
    return 0


# -- calibrate -------------------------------------------------------------
def describe_fit(model: PowerModel) -> str:
    return (
        f"{len(model.batches)} batch sizes at {len(model.clocks)} clocks. "
        f"Error at a batch size left out: power {model.power_error_w:.1f} W "
        f"(worst {model.power_error_max_w:.1f} W), token interval {model.interval_error:.1%}"
    )


def _show(p: Point) -> None:
    print(
        f"batch {p.batch:4d}  {p.clock:5d} MHz  {p.watts:6.1f} W  {p.tokens_per_s:7.0f} tok/s",
        flush=True,
    )


async def _calibrate(args: argparse.Namespace, gpu: NvmlGpu) -> Calibration:
    async with _engine(args) as engine:
        workload = _workload(args, engine)
        with PowerSampler(gpu, args.hz) as sampler:
            points = await sweep(
                engine,
                gpu,
                sampler,
                workload,
                [(b, c) for b in batch_levels(args.max_batch) for c in gpu.clock_levels],
                seconds=args.seconds,
                settle_s=args.settle,
                report=_show,
            )
        meta = {**_meta(gpu, engine), "workload": asdict(workload)}
    return Calibration(points, PowerModel.fit(points), meta)


def cmd_calibrate(args: argparse.Namespace) -> int:
    with _gpu(args) as gpu:
        require_control(gpu, ["calibrate"])
        if len(batch_levels(args.max_batch)) < MIN_BATCHES:
            raise ValueError(f"--max-batch {args.max_batch} gives fewer than {MIN_BATCHES} sizes")
        calibration = asyncio.run(_calibrate(args, gpu))
    calibration.save(args.calibration)
    print(describe_fit(calibration.model))
    print(f"wrote {args.calibration}")
    return 0


# -- run and compare -------------------------------------------------------
def check_calibration(meta: dict[str, Any], gpu: str, model: str | None, load: Workload) -> None:
    """A fit describes one GPU, one model and one mix of prompt and output lengths."""
    for key, now in (("gpu", gpu), ("model", model)):
        if meta[key] != now:
            raise ValueError(f"the calibration is for {key} {meta[key]}, this run uses {now}")
    for key in ("prompt_tokens", "output_tokens"):
        measured, now = meta["workload"][key], getattr(load, key)
        if not 0.5 <= now / measured <= 2:
            raise ValueError(f"the calibration used {key}={measured}, this run {now}; recalibrate")


def _load_calibration(path: Path, gpu: NvmlGpu, engine: VllmEngine, load: Workload) -> Calibration:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `powersched calibrate` first")
    calibration = Calibration.load(path)
    check_calibration(calibration.meta, gpu.name, engine.model, load)
    return calibration


# -- validate --------------------------------------------------------------
async def _validate(args: argparse.Namespace, gpu: NvmlGpu) -> dict[str, Any]:
    async with _engine(args) as engine:
        # Another seed than the calibration's, so the requests are new as well.
        workload = replace(_workload(args, engine), seed=args.seed + 1)
        model = _load_calibration(args.calibration, gpu, engine, workload).model
        unknown = set(model.clocks) - set(gpu.clock_levels)
        if unknown:
            raise ValueError(f"the calibration used clocks {sorted(unknown)}; match --clock-levels")
        with PowerSampler(gpu, args.hz) as sampler:
            points = await sweep(
                engine,
                gpu,
                sampler,
                workload,
                validate.settings(model),
                seconds=args.seconds,
                settle_s=args.settle,
                report=_show,
            )
        checks = validate.check(model, points)
        return {
            "meta": {**_meta(gpu, engine), "workload": asdict(workload)},
            "summary": validate.summarize(checks),
            "checks": [asdict(c) for c in checks],
        }


def cmd_validate(args: argparse.Namespace) -> int:
    with _gpu(args) as gpu:
        require_control(gpu, ["calibrate"])
        report = asyncio.run(_validate(args, gpu))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, s in report["summary"].items():
        print(
            f"{name.replace('_', ' '):9s} {s['settings']:3d} settings: "
            f"power rms error {s['power_rms_error']:.1%}, "
            f"worst underestimate {s['power_worst_underestimate']:.1%}, "
            f"token interval rms error {s['interval_rms_error']:.1%}, "
            f"within headroom {s['within_headroom']:.0%}"
        )
    print(f"wrote {args.out}")
    return 0


def _write_run(
    path: Path,
    meta: dict[str, Any],
    workload: Workload,
    result: RunResult,
    summary: Summary,
    sampler: PowerSampler,
) -> None:
    start = result.started

    def since(t: float | None) -> float | None:
        return None if t is None else round(t - start, 4)

    data = {
        "meta": meta,
        "workload": asdict(workload),
        "summary": asdict(summary),
        "decisions": [asdict(d) for d in result.decisions],
        "requests": [
            {
                "arrived": since(r.arrived),
                "admitted": since(r.admitted),
                "first_token": since(r.first_token),
                "finished": since(r.finished),
                "prompt_tokens": len(r.request.prompt),
                "output_tokens": r.tokens,
                "error": r.error,
            }
            for r in result.records
        ],
        "power": [[since(t), round(w, 1)] for t, w in sampler.window(start, result.ended)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


async def _runs(
    args: argparse.Namespace, gpu: NvmlGpu, names: list[str], caps: list[Steps], seeds: list[int]
) -> int:
    failed = 0
    require_control(gpu, names)
    async with _engine(args) as engine:
        base = _workload(args, engine)
        fit = None
        if any(map(needs_model, names)):
            fit = _load_calibration(args.calibration, gpu, engine, base).model
        if any(map(needs_power_limit, names)):
            low, high = gpu.limit_range_w
            outside = [f"{w:.0f}" for cap in caps for w in cap.values if not low <= w <= high]
            if outside:
                raise ValueError(
                    f"the driver cannot enforce {', '.join(outside)} W; "
                    f"this GPU allows {low:.0f} to {high:.0f} W"
                )

        # Built before the first run, so a bad option does not surface an hour in.
        def policy_for(name: str) -> Policy:
            return make_policy(
                name, args.max_batch, gpu.clock_levels, fit, args.p95_target, args.margin
            )

        plan = [(c, s, policy_for(n)) for s in seeds for c in caps for n in names]
        for i, (cap, seed, policy) in enumerate(plan):
            if i:
                await asyncio.sleep(args.cooldown)
            workload = replace(base, seed=seed)
            config = ServeConfig(cap, args.interval, expected_output=args.output_tokens)
            try:
                with PowerSampler(gpu, args.hz) as sampler:
                    await asyncio.sleep(1)
                    scheduler = Scheduler(engine, gpu, sampler, policy, config)
                    result = await scheduler.run(generate(workload))
            finally:
                gpu.restore()
            summary = summarize(result, sampler, args.p95_target, workload.rate)
            name = f"{policy.name}-{cap}w-{workload.rate}rps-seed{seed}.json"
            path = args.out / name.replace("/", "_")
            _write_run(path, _meta(gpu, engine), workload, result, summary, sampler)
            print(
                f"{policy.name:12s} cap {cap} W  {summary.joules_per_token:.3f} J/token  "
                f"p95 {summary.p95_latency_s:.2f} s  over cap {summary.over_cap_share:.1%}  "
                f"{summary.tokens_per_s:.0f} tok/s  failed {summary.failed}  {path}",
                flush=True,
            )
            if summary.blind_s:
                print(f"  power readings were unusable for {summary.blind_s:.1f} s", flush=True)
            failed += summary.failed
    return failed


def cmd_run(args: argparse.Namespace) -> int:
    with _gpu(args) as gpu:
        cap = parse_cap(args.cap, gpu.default_limit_w)
        failed = asyncio.run(_runs(args, gpu, [args.policy], [cap], [args.seed]))
    return 1 if failed else 0


def cmd_compare(args: argparse.Namespace) -> int:
    names = args.policies.split(",")
    unknown = set(names) - set(NAMES)
    if unknown:
        raise ValueError(f"unknown policies {sorted(unknown)}; choose from {', '.join(NAMES)}")
    seeds = [args.seed + i for i in range(args.repeats)]
    with _gpu(args) as gpu:
        caps = [parse_cap(c, gpu.default_limit_w) for c in args.caps.split(",")]
        failed = asyncio.run(_runs(args, gpu, names, caps, seeds))
    print()
    cmd_table(args)
    return 1 if failed else 0


def cmd_table(args: argparse.Namespace) -> int:
    runs = load_runs(args.out)
    print(table(runs))
    steps = response_table(runs)
    if steps:
        print(f"\n{steps}")
    worse = losses(runs)
    if worse:
        print("\nWhere a controller is worse than a fixed setting:")
        print("\n".join(f"- {line}" for line in worse))
    write_csv(runs, args.out / "summary.csv")
    return 0


# -- arguments -------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.ArgumentDefaultsHelpFormatter
    gpu = argparse.ArgumentParser(add_help=False)
    gpu.add_argument("--gpu", type=int, default=0, help="NVML device index")
    gpu.add_argument("--clock-levels", type=int, default=6, help="clock settings to use")
    gpu.add_argument(
        "--no-clock-control", action="store_true", help="change the batch only; needs no root"
    )

    load = argparse.ArgumentParser(add_help=False)
    url = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
    load.add_argument("--url", default=url, help="vLLM server; also VLLM_URL")
    load.add_argument("--model", help="served model name; the server's first model if not given")
    load.add_argument("--max-batch", type=int, default=128, help="at most vLLM's --max-num-seqs")
    load.add_argument(
        "--rate", default="4", help="mean requests per second; 2/8@40 changes it to 8 after 40 s"
    )
    load.add_argument("--duration", type=float, default=120.0, help="seconds of arrivals")
    load.add_argument("--prompt-tokens", type=int, default=512, help="mean prompt length")
    load.add_argument("--output-tokens", type=int, default=256, help="mean output length")
    load.add_argument("--seed", type=int, default=1, help="workload seed")
    load.add_argument("--hz", type=float, default=10.0, help="power samples per second")
    load.add_argument("--calibration", type=Path, default=Path("results/calibration.json"))

    serve = argparse.ArgumentParser(add_help=False)
    serve.add_argument("--p95-target", type=float, default=10.0, help="latency bound in seconds")
    serve.add_argument("--margin", type=float, default=0.03, help="least headroom, share of cap")
    serve.add_argument("--interval", type=float, default=0.5, help="seconds between decisions")
    serve.add_argument("--cooldown", type=float, default=15.0, help="idle seconds between runs")
    serve.add_argument("--out", type=Path, default=Path("results/runs"), help="run directory")

    parser = argparse.ArgumentParser(prog="powersched", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True, metavar="command")

    def add(name: str, fn, parents, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, parents=parents, help=text, description=text, formatter_class=fmt)
        p.set_defaults(fn=fn)
        return p

    add("info", cmd_info, [gpu], "show the GPU's power readings, limits and clocks")
    add("reset", cmd_reset, [gpu], "unlock the clock and set the default power limit")
    p = add(
        "calibrate", cmd_calibrate, [gpu, load], "measure power and speed at each batch and clock"
    )
    p.add_argument("--seconds", type=float, default=8.0, help="measured time per setting")
    p.add_argument("--settle", type=float, default=2.0, help="wait before measuring a setting")
    p = add("validate", cmd_validate, [gpu, load], "check the calibration at settings it left out")
    p.add_argument("--seconds", type=float, default=8.0, help="measured time per setting")
    p.add_argument("--settle", type=float, default=2.0, help="wait before measuring a setting")
    p.add_argument("--out", type=Path, default=Path("results/validation.json"))
    p = add("run", cmd_run, [gpu, load, serve], "serve one workload with one policy")
    p.add_argument("--policy", choices=NAMES, default="lookup")
    p.add_argument(
        "--cap",
        required=True,
        help="watts, or a share of the default limit: 75%%. 80%%/50%%@40 lowers it after 40 s",
    )
    p = add("compare", cmd_compare, [gpu, load, serve], "every policy at every cap, same workload")
    p.add_argument("--caps", default="50%,65%,80%", help="comma list, as for run --cap")
    p.add_argument("--policies", default=",".join(MAIN), help=f"comma list from {', '.join(NAMES)}")
    p.add_argument("--repeats", type=int, default=1, help="workload seeds per setting")
    p = add("table", cmd_table, [], "print the table for a run directory, write summary.csv")
    p.add_argument("out", type=Path, nargs="?", default=Path("results/runs"))
    return parser


def _terminate(signum: int, frame: object) -> None:
    # Raise, so that context managers restore the GPU. The default action would not.
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    signal.signal(signal.SIGTERM, _terminate)
    try:
        return args.fn(args)
    except pynvml.NVMLError as e:
        print(f"powersched: NVML: {e}", file=sys.stderr)
    except (EngineError, OSError, ValueError, RuntimeError) as e:
        print(f"powersched: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
