"""Run files in a directory, as one table and a list of where the controllers lose."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .policies import BASELINES, NAMES

COLUMNS = [
    ("Cap (W)", "cap", "{}"),
    ("Requests/s", "rate", "{}"),
    ("Policy", "policy", "{}"),
    ("J/token", "joules_per_token", "{:.3f}"),
    ("p95 latency (s)", "p95_latency_s", "{:.2f}"),
    ("Time over cap (%)", "over_cap_share", "{:.1%}"),
    ("Tokens/s", "tokens_per_s", "{:.0f}"),
    ("Within target (%)", "within_target", "{:.1%}"),
    ("Failed", "failed", "{}"),
    ("Seed", "seed", "{}"),
]

# Metric, name in a sentence, smallest difference worth reporting.
LOWER_IS_BETTER = [
    ("joules_per_token", "joules per token", 0.01),
    ("p95_latency_s", "p95 latency", 0.02),
]


def load_runs(directory: Path) -> list[dict[str, Any]]:
    runs = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "summary" in data:
            runs.append({**data["summary"], "seed": data["workload"]["seed"]})
    if not runs:
        raise FileNotFoundError(f"no run files in {directory}")
    return sorted(
        runs, key=lambda r: (r["cap_w"], r["cap"], r["rate"], NAMES.index(r["policy"]), r["seed"])
    )


def table(runs: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(title for title, _, _ in COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for r in runs:
        cells = [form.format(r[key]).removesuffix("%") for _, key, form in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def response_table(runs: list[dict[str, Any]]) -> str | None:
    """How each policy handled every change of cap or rate, if there were any."""

    def cell(value: float | None, form: str) -> str:
        return "never" if value is None else form.format(value)

    lines = []
    for r in runs:
        for s in r["responses"]:
            unit = "W" if s["kind"] == "cap" else "requests/s"
            cells = [
                f"{s['kind']} to {s['value']:g} {unit} at {s['at_s']:g} s",
                r["policy"],
                cell(s["settle_s"], "{:.1f}"),
                f"{s['peak_over_w']:.0f}",
                f"{s['over_cap_j']:.0f}",
                "" if s["p95_latency_s"] is None else f"{s['p95_latency_s']:.2f}",
                str(r["seed"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    if not lines:
        return None
    titles = ["Change", "Policy", "Under the cap after (s)", "Peak over (W)", "Over cap (J)"]
    titles += ["p95 latency (s)", "Seed"]
    return "\n".join(["| " + " | ".join(titles) + " |", "|" + "---|" * len(titles), *lines])


def losses(runs: list[dict[str, Any]]) -> list[str]:
    """Every case where a controller is worse than a fixed setting on the same load."""
    by_key = {(r["cap"], r["rate"], r["seed"], r["policy"]): r for r in runs}
    found = []
    for r in runs:
        if r["policy"] in BASELINES:
            continue
        for baseline in BASELINES:
            other = by_key.get((r["cap"], r["rate"], r["seed"], baseline))
            if other is None:
                continue
            where = f"{r['policy']} at {r['cap']} W, {r['rate']} requests/s, seed {r['seed']}"
            for key, name, least in LOWER_IS_BETTER:
                change = r[key] / other[key] - 1
                if change > least:
                    found.append(f"{where}: {name} {change:.0%} higher than {baseline}")
            if r["over_cap_share"] > other["over_cap_share"] + 0.005:
                extra = r["over_cap_share"] - other["over_cap_share"]
                found.append(f"{where}: over the cap {extra:.1%} of the time more than {baseline}")
    return found


def write_csv(runs: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({**r, "responses": json.dumps(r["responses"])} for r in runs)
