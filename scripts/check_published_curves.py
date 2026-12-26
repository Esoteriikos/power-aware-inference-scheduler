"""Test the power model on published GPU measurements.

The ML.ENERGY Benchmark v3 measured vLLM on H100 and B200 GPUs at a range of batch
limits, at the default clock. The dataset, ml-energy/benchmark-v3, is Apache-2.0. The
summary read here is the one in https://github.com/ml-energy/leaderboard.

Each single-GPU curve is a calibration at one clock. Every interior batch size is left
out in turn and predicted from the others, by this project's model and by the formulas
it was chosen over.

    uv run python scripts/check_published_curves.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from powersched.powermodel import Point, PowerModel

REPO = "https://github.com/ml-energy/leaderboard"
COMMIT = "2bdd0070186956688e1f842dc28077980fe64013"
MIN_CURVE = 5
Curve = list[Point]


def download(cache: Path) -> Path:
    data = cache / "public" / "data" / "models"
    if not data.exists():

        def git(*args: str) -> None:
            subprocess.run(["git", "-C", str(cache), *args], check=True)

        cache.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("sparse-checkout", "set", "public/data/models")
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", REPO, COMMIT)
        git("checkout", "-q", COMMIT)
    return data


def load_curves(data: Path) -> dict[str, dict[str, Curve]]:
    """GPU -> model and task -> points, one per batch limit."""
    curves: dict[str, dict[str, Curve]] = {}
    for path in sorted(data.glob("*.json")):
        by_gpu: dict[str, dict[int, Point]] = {}
        for c in json.loads(path.read_text(encoding="utf-8"))["configurations"]:
            if c.get("num_gpus") != 1 or "max_num_seqs" not in c:
                continue
            batch = round(c["avg_batch_size"])
            point = Point(
                batch=batch,
                clock=1,
                watts=c["avg_power_watts"],
                watts_std=0.0,
                tokens_per_s=c["output_throughput_tokens_per_sec"],
                seconds=0.0,
                samples=0,
            )
            by_gpu.setdefault(c["gpu_model"], {}).setdefault(batch, point)
        for gpu, points in by_gpu.items():
            if len(points) >= MIN_CURVE:
                curve = [points[b] for b in sorted(points)]
                curves.setdefault(gpu, {})[path.stem] = curve
    return curves


# -- the model, and the formulas it was chosen over -------------------------
def grid_model(known: Curve, batch: int) -> float:
    return PowerModel.fit(known).power(batch, 1)


def formula(features: Callable[[np.ndarray, np.ndarray], list[np.ndarray]]):
    def predict(known: Curve, batch: int) -> float:
        b = np.asarray([float(p.batch) for p in known])
        tps = np.asarray([p.tokens_per_s for p in known])
        watts = np.asarray([p.watts for p in known])
        # The controller does not know the token rate of an untried setting either.
        new = np.asarray([float(batch)])
        new_tps = np.asarray([PowerModel.fit(known).tokens_per_s(batch, 1)])
        coef = np.linalg.lstsq(np.column_stack(features(b, tps)), watts, rcond=None)[0]
        return float((np.column_stack(features(new, new_tps)) @ coef)[0])

    return predict


MODELS = {
    "interpolated grid (used)": grid_model,
    "a + b log(1+n)": formula(lambda b, t: [b**0, np.log1p(b)]),
    "a + b log(1+n) + c n": formula(lambda b, t: [b**0, np.log1p(b), b]),
    "a + b log(1+n) + c n + d tokens/s": formula(lambda b, t: [b**0, np.log1p(b), b, t]),
}


def held_out_errors(curves: dict[str, Curve], predict) -> np.ndarray:
    """Predicted over measured power, less one, at every interior batch size."""
    return np.asarray(
        [
            predict(curve[:i] + curve[i + 1 :], curve[i].batch) / curve[i].watts - 1
            for curve in curves.values()
            for i in range(1, len(curve) - 1)
        ]
    )


def headroom_coverage(curves: dict[str, Curve]) -> float:
    """Share of held-out points that stay within the prediction plus the controller's
    headroom, both worked out without the held-out point."""
    inside = []
    for curve in curves.values():
        for i in range(1, len(curve) - 1):
            model = PowerModel.fit(curve[:i] + curve[i + 1 :])
            limit = model.power(curve[i].batch, 1) + 2 * model.power_error_w
            inside.append(curve[i].watts <= limit)
    return float(np.mean(inside))


def smaller_batch_draws_more(curves: dict[str, Curve], by: float = 0.05) -> int:
    """Curves where the largest batch is not the one with the highest power."""
    return sum(max(p.watts for p in c) > (1 + by) * c[-1].watts for c in curves.values())


def analyse(all_curves: dict[str, dict[str, Curve]]) -> dict:
    report = {}
    for gpu, curves in sorted(all_curves.items()):
        errors = {name: held_out_errors(curves, f) for name, f in MODELS.items()}
        report[gpu] = {
            "curves": len(curves),
            "held_out_points": len(errors["interpolated grid (used)"]),
            "models": {
                name: {
                    "rms_error": round(float(np.sqrt(np.mean(e**2))), 4),
                    "median_error": round(float(np.median(np.abs(e))), 4),
                    "worst_underestimate": round(float(-min(0.0, e.min())), 4),
                }
                for name, e in errors.items()
            },
            "within_headroom": round(headroom_coverage(curves), 4),
            "curves_where_a_smaller_batch_draws_over_5_percent_more": smaller_batch_draws_more(
                curves
            ),
            "per_curve_rms_error": {
                name: round(float(np.sqrt(np.mean(held_out_errors({name: c}, grid_model) ** 2))), 4)
                for name, c in curves.items()
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/ml-energy"))
    parser.add_argument("--out", type=Path, default=Path("results/published-curves.json"))
    args = parser.parse_args()
    report = analyse(load_curves(download(args.cache)))
    source = {
        "dataset": "ML.ENERGY Benchmark v3 (ml-energy/benchmark-v3, Apache-2.0)",
        "read_from": REPO,
        "commit": COMMIT,
    }
    command = "uv run python scripts/check_published_curves.py"
    args.out.write_text(
        json.dumps({"source": source, "command": command, "gpus": report}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for gpu, r in report.items():
        print(f"{gpu}: {r['curves']} curves, {r['held_out_points']} held-out batch sizes")
        for name, e in r["models"].items():
            print(
                f"  {name:36s} rms {e['rms_error']:6.1%}  median {e['median_error']:6.1%}  "
                f"worst underestimate {e['worst_underestimate']:6.1%}"
            )
        more = r["curves_where_a_smaller_batch_draws_over_5_percent_more"]
        print(f"  within headroom {r['within_headroom']:.1%}, smaller batch draws more: {more}")


if __name__ == "__main__":
    main()
