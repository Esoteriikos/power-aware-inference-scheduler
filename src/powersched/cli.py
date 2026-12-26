"""Command line: probe-power, fetch-model, calibrate, fit, run, compare."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .backends import get_backend
from .backends.base import Backend
from .clock import Clock, VirtualClock
from .controller import make_policy
from .metrics import format_table, summarize
from .powermodel import CalPoint, PowerModel, calibrate, fit
from .sampler import PowerSampler
from .scheduler import RunConfig, serve
from .workload import WorkloadConfig, generate

RUN_KEYS = [
    "policy",
    "cap_w",
    "joules_per_token",
    "latency_p95_s",
    "throughput_tok_s",
    "mean_power_w",
    "peak_power_w",
    "time_over_cap_frac",
    "completed",
    "final_batch",
    "final_clock",
]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _meta(backend: Backend, argv: list[str]) -> dict[str, Any]:
    versions: dict[str, str] = {"python": platform.python_version(), "powersched": __version__}
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except ImportError:
        pass
    if backend.caps.name == "cpu":
        import onnxruntime

        versions["onnxruntime"] = onnxruntime.__version__
    return {
        "command": "powersched " + " ".join(argv),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git_commit(),
        "hardware": {
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "processor": platform.processor(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "versions": versions,
        "backend": asdict(backend.caps),
    }


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _make_backend(args: argparse.Namespace) -> tuple[Backend, Clock]:
    name = args.backend
    if name in ("sim", "simulated"):
        kw: dict[str, Any] = {"seed": args.seed}
        if getattr(args, "sim_noise", None) is not None:
            kw["noise_w"] = args.sim_noise
        be = get_backend("simulated", **kw)
        clock: Clock = Clock() if getattr(args, "realtime", False) else VirtualClock()
    elif name == "cpu":
        be = get_backend(
            "cpu",
            model_path=getattr(args, "model_path", None),
            max_batch=getattr(args, "max_batch", 16),
            provider=getattr(args, "provider", None),
        )
        clock = Clock()
    else:
        raise SystemExit(f"backend {name!r} is not runnable from the CLI here (nvml needs a GPU)")
    return be, clock


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="simulated", help="simulated | cpu")
    p.add_argument("--seed", type=int, default=0, help="seed for the simulated backend")
    p.add_argument("--sim-noise", type=float, default=None, help="power noise std (W), simulated")
    p.add_argument("--realtime", action="store_true", help="run the simulation on the wall clock")
    p.add_argument("--model-path", default=None, help="ONNX model file for the cpu backend")
    p.add_argument("--max-batch", type=int, default=16, help="batch limit for the cpu backend")
    p.add_argument("--provider", default=None, help="cpu power provider: lhm | rapl | battery")


def cmd_probe_power(args: argparse.Namespace) -> int:
    from .backends.cpu_power import all_providers, pick_provider

    for p in all_providers():
        try:
            ok = p.available()
        except Exception as e:  # pragma: no cover
            ok = False
            print(f"{p.name:8s} error: {e}")
            continue
        extra = ""
        if p.name == "battery" and getattr(p, "last_state", None):
            extra = "  " + json.dumps(p.last_state)
        print(f"{p.name:8s} {'available' if ok else 'not available':14s} {p.description}{extra}")
    prov = pick_provider(args.provider)
    if prov is None:
        print("no power provider available: power will be reported as missing")
        return 1
    print(f"sampling {prov.name} for {args.seconds:.0f} s at 10 Hz")
    vals: list[float] = []
    t_end = time.perf_counter() + args.seconds
    while time.perf_counter() < t_end:
        w = prov.read()
        if w is not None:
            vals.append(w)
        time.sleep(0.1)
    if not vals:
        print("no readings (on mains power? LibreHardwareMonitor not running?)")
        return 1
    mean = sum(vals) / len(vals)
    print(f"{len(vals)} readings: mean {mean:.1f} W, min {min(vals):.1f}, max {max(vals):.1f}")
    return 0


def cmd_fetch_model(args: argparse.Namespace) -> int:
    from .backends.cpu import fetch_model

    path = fetch_model(Path(args.dir))
    print(path)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    be, clock = _make_backend(args)
    sampler = PowerSampler(be, clock, hz=args.hz)
    sampler.start()
    batches = _ints(args.batches) if args.batches else _default_batches(be.caps.max_batch)
    clocks = _floats(args.clocks) if args.clocks else be.caps.clock_levels or [1.0]
    try:
        points = calibrate(be, clock, sampler, batches, clocks, steps=args.steps)
    finally:
        sampler.stop()
        be.close()
    out = Path(args.out or f"results/calibration-{be.caps.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"meta": _meta(be, sys.argv[1:]), "points": [asdict(p) for p in points]}, indent=2
        )
    )
    keys = ["batch", "clock", "watts_mean", "watts_std", "step_s", "tps", "n_samples"]
    print(format_table([asdict(p) for p in points], keys))
    print(f"wrote {out}")
    return 0


def _default_batches(max_batch: int) -> list[int]:
    out = [1]
    while out[-1] * 2 <= max_batch:
        out.append(out[-1] * 2)
    if out[-1] != max_batch:
        out.append(max_batch)
    return out


def cmd_fit(args: argparse.Namespace) -> int:
    d = json.loads(Path(args.calibration).read_text())
    points = [CalPoint(**p) for p in d["points"]]
    caps = d["meta"]["backend"]
    clock_max = max(caps["clock_levels"]) if caps["clock_levels"] else 1.0
    model = fit(points, clock_max, caps["name"], caps["simulated"])
    out = Path(args.out or f"results/power-model-{caps['name']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"meta": d["meta"], "model": model.to_dict(), "calibration": d["points"]}, indent=2
        )
    )
    loo_pct = 100 * model.power_loo_rmse_w / model.mean_power_w
    print(
        f"power fit: {model.n_points} points, RMSE {model.power_rmse_w:.2f} W, "
        f"max |err| {model.power_max_abs_w:.2f} W, "
        f"leave-one-out RMSE {model.power_loo_rmse_w:.2f} W "
        f"({loo_pct:.1f}% of mean {model.mean_power_w:.0f} W)"
    )
    print(
        f"step-time fit: RMSE {1000 * model.time_rmse_s:.2f} ms, "
        f"leave-one-out RMSE {1000 * model.time_loo_rmse_s:.2f} ms"
    )
    print(f"wrote {out}")
    return 0


def _run_one(
    be: Backend,
    clock: Clock,
    policy_name: str,
    cap: float,
    args: argparse.Namespace,
    model: PowerModel | None,
) -> dict[str, Any]:
    sampler = PowerSampler(be, clock, hz=args.hz)
    sampler.start()
    wl = WorkloadConfig(
        rate_rps=args.rate,
        duration_s=args.duration,
        prompt_mean=args.prompt_mean,
        output_mean=args.output_mean,
        seed=args.workload_seed,
    )
    reqs = generate(wl)
    policy = make_policy(
        policy_name,
        be.caps,
        model=model,
        p95_target_s=args.p95_target,
        margin=args.margin,
        static_batch=args.static_batch,
        trim=not args.no_trim,
    )
    cfg = RunConfig(cap_w=cap, control_interval_s=args.control_interval)
    try:
        result = serve(be, clock, sampler, reqs, policy, cfg)
    finally:
        sampler.stop()
    summary = summarize(result)
    summary["p95_target_s"] = args.p95_target
    summary["workload"] = asdict(wl)
    summary["decision_log"] = [asdict(d) for d in result.decisions]
    summary["power_trace"] = [
        [round(s.t, 3), None if s.watts is None else round(s.watts, 1)]
        for s in result.sampler.samples(result.t_start, result.t_end)
    ]
    return summary


def _load_model(args: argparse.Namespace, be: Backend) -> PowerModel | None:
    path = Path(args.model or f"results/power-model-{be.caps.name}.json")
    return PowerModel.load(path) if path.exists() else None


def _add_run_args(p: argparse.ArgumentParser) -> None:
    _add_backend_args(p)
    p.add_argument("--rate", type=float, default=4.0, help="mean arrivals per second")
    p.add_argument("--duration", type=float, default=60.0, help="seconds of arrivals")
    p.add_argument("--prompt-mean", type=int, default=256)
    p.add_argument("--output-mean", type=int, default=128)
    p.add_argument("--workload-seed", type=int, default=1)
    p.add_argument("--p95-target", type=float, default=2.0, help="latency bound, seconds")
    p.add_argument("--margin", type=float, default=0.03, help="headroom under the cap, fraction")
    p.add_argument("--control-interval", type=float, default=0.5)
    p.add_argument("--hz", type=float, default=10.0, help="power sampling rate")
    p.add_argument("--model", default=None, help="fitted power model JSON (lookup policy)")
    p.add_argument("--static-batch", type=int, default=None, help="batch for the static policy")
    p.add_argument("--no-trim", action="store_true", help="lookup without feedback trim")
    p.add_argument("--out", default=None, help="write JSON here")


def cmd_run(args: argparse.Namespace) -> int:
    be, clock = _make_backend(args)
    model = _load_model(args, be)
    try:
        summary = _run_one(be, clock, args.policy, args.cap, args, model)
    finally:
        be.close()
    summary["meta"] = _meta(be, sys.argv[1:])
    print(format_table([summary], RUN_KEYS))
    label = (
        "simulated"
        if be.caps.simulated
        else f"measured: {be.caps.power_source or 'no power source'}"
    )
    print(f"power: {label}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1))
        print(f"wrote {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    caps = _floats(args.caps)
    policies = [p.strip() for p in args.policies.split(",")]
    rows: list[dict[str, Any]] = []
    meta = None
    for cap in caps:
        for pol in policies:
            be, clock = _make_backend(args)
            model = _load_model(args, be)
            try:
                s = _run_one(be, clock, pol, cap, args, model)
            finally:
                be.close()
            if meta is None:
                meta = _meta(be, sys.argv[1:])
            rows.append(s)
            print(format_table([s], RUN_KEYS).splitlines()[-1], flush=True)
    print()
    print(format_table(rows, RUN_KEYS))
    out = Path(args.out or f"results/compare-{args.backend}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "runs": rows}, indent=1))
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="powersched", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe-power", help="show which CPU power provider works here")
    p.add_argument("--provider", default=None)
    p.add_argument("--seconds", type=float, default=3.0)
    p.set_defaults(fn=cmd_probe_power)

    p = sub.add_parser("fetch-model", help="download the small ONNX model for the cpu backend")
    p.add_argument("--dir", default="models/smollm2-135m")
    p.set_defaults(fn=cmd_fetch_model)

    p = sub.add_parser("calibrate", help="sweep batch and clock, record power and step time")
    _add_backend_args(p)
    p.add_argument("--batches", default=None, help="comma list, default powers of two")
    p.add_argument("--clocks", default=None, help="comma list, default all backend levels")
    p.add_argument("--steps", type=int, default=40, help="decode steps per point (min 1 s)")
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("fit", help="fit the power model from a calibration file")
    p.add_argument("calibration")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("run", help="serve a Poisson workload under a cap with one policy")
    _add_run_args(p)
    p.add_argument("--policy", default="lookup", help="static | pid | lookup")
    p.add_argument("--cap", type=float, required=True, help="power cap, watts")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("compare", help="all policies at several caps, same workload")
    _add_run_args(p)
    p.add_argument("--caps", required=True, help="comma list of caps in watts")
    p.add_argument("--policies", default="static,pid,lookup")
    p.set_defaults(fn=cmd_compare)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
