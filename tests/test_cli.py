import json

import pytest
from double import CLOCKS, Double, grid

from powersched import cli
from powersched.cli import check_calibration, main, parse_cap
from powersched.policies import MAIN
from powersched.powermodel import Calibration, PowerModel
from powersched.report import losses, table
from powersched.workload import Workload


class Machine(Double):
    """The double with what the CLI reads from the GPU and the server."""

    name = "GPU"
    driver = "570"
    power_source = "test"
    default_limit_w = 400.0
    limit_range_w = (100.0, 400.0)
    model = "qwen"
    version = "0.36.0"
    max_model_len = 4096

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    permitted = True

    def can_control(self):
        return self.permitted


@pytest.fixture
def machine(monkeypatch, tmp_path):
    m = Machine()
    monkeypatch.setattr(cli, "NvmlGpu", lambda *a, **k: m)
    monkeypatch.setattr(cli, "VllmEngine", lambda *a, **k: m)
    monkeypatch.chdir(tmp_path)
    points = grid()
    meta = {"gpu": "GPU", "model": "qwen", "workload": {"prompt_tokens": 8, "output_tokens": 4}}
    Calibration(points, PowerModel.fit(points), meta).save(tmp_path / "results/calibration.json")
    return m


SHORT = ["--rate", "20", "--duration", "1", "--prompt-tokens", "8", "--output-tokens", "4"]
SHORT += ["--max-batch", "64", "--cooldown", "0"]


def test_caps_are_watts_or_a_share_of_the_default_limit():
    assert str(parse_cap("250", 400)) == "250"
    assert parse_cap("75%/200@40", 400).points == ((0, 300), (40, 200))
    with pytest.raises(ValueError, match="above 0"):
        parse_cap("0", 400)


def test_compare_writes_every_run_and_restores_the_gpu(machine, tmp_path, capsys):
    assert main(["compare", "--caps", "60%", *SHORT]) == 0
    names = {p.name for p in (tmp_path / "results/runs").glob("*.json")}
    assert names == {f"{p}-240w-20rps-seed1.json" for p in MAIN}
    assert (tmp_path / "results/runs/summary.csv").read_text().count("\n") == 5
    assert (machine.clock, machine.limit) == (CLOCKS[-1], None)
    run = json.loads((tmp_path / "results/runs/lookup-240w-20rps-seed1.json").read_text())
    assert run["meta"]["vllm"] == "0.36.0"
    assert len(run["requests"]) == run["summary"]["completed"]
    assert "| 240 | 20 | lookup |" in capsys.readouterr().out


def test_steps_of_cap_and_rate_are_reported(machine, tmp_path, capsys):
    args = [*SHORT, "--rate", "10/20@0.5", "--cap", "300/200@0.7", "--policy", "power-limit"]
    assert main(["run", *args]) == 0
    (path,) = (tmp_path / "results/runs").glob("*.json")
    assert path.name == "power-limit-300_200@0.7w-10_20@0.5rps-seed1.json"
    capsys.readouterr()
    assert main(["table"]) == 0
    out = capsys.readouterr().out
    assert "| cap to 200 W at 0.7 s | power-limit |" in out
    assert "| rate to 20 requests/s at 0.5 s | power-limit |" in out


def test_run_reports_failed_requests_in_its_exit_code(machine):
    machine.fail_requests = {2}
    assert main(["run", "--policy", "static", "--cap", "250", *SHORT]) == 1


def test_calibrate_writes_a_fit(machine, tmp_path, capsys):
    machine.clock_levels = CLOCKS[::2]
    args = [*SHORT[:-2], "--seconds", "0.3", "--settle", "0.1", "--calibration", "new.json"]
    args[args.index("64")] = "4"
    assert main(["calibrate", *args]) == 0
    assert Calibration.load(tmp_path / "new.json").model.batches == (1, 2, 4)
    assert "left out: power" in capsys.readouterr().out


def test_validate_separates_held_out_settings_from_repeats(machine, tmp_path, capsys):
    machine.clock_levels = CLOCKS[-1:]
    points = [p for p in grid(batches=(1, 2, 4)) if p.clock == CLOCKS[-1]]
    calibration = Calibration.load(tmp_path / "results/calibration.json")
    Calibration(points, PowerModel.fit(points), calibration.meta).save(tmp_path / "small.json")
    args = ["--seconds", "0.5", "--settle", "0.1", "--calibration", "small.json"]
    assert main(["validate", *SHORT[:-4], *args]) == 0
    report = json.loads((tmp_path / "results/validation.json").read_text())
    assert {(c["batch"], c["held_out"]) for c in report["checks"]} == {
        (3, True),
        (1, False),
        (4, False),
    }
    assert report["summary"]["held_out"]["settings"] == 1
    assert "held out" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run", "--cap", "250", "--calibration", "none.json"], "powersched calibrate"),
        (["run", "--cap", "50", "--policy", "power-limit"], "allows 100 to 400 W"),
        (["compare", "--policies", "magic"], "unknown policies"),
        (["table", "nowhere"], "no run files"),
    ],
)
def test_mistakes_are_explained_in_one_line(machine, capsys, argv, message):
    assert main(argv if argv[0] == "table" else [*argv, *SHORT]) == 1
    err = capsys.readouterr().err
    assert message in err
    assert err.count("\n") == 1


def test_missing_root_is_reported_before_the_first_run(machine, tmp_path, capsys):
    machine.permitted = False
    assert main(["compare", "--caps", "240", *SHORT]) == 1
    assert "needs root" in capsys.readouterr().err
    assert not (tmp_path / "results/runs").exists()
    machine.clock_levels = CLOCKS[-1:]
    assert main(["run", "--policy", "pid", "--cap", "240", *SHORT]) == 0


def test_too_few_batch_sizes_are_refused_before_measuring(machine, capsys):
    assert main(["calibrate", *SHORT[:-4], "--max-batch", "2"]) == 1
    assert "fewer than 3 sizes" in capsys.readouterr().err
    assert machine.peak_running == 0


def test_a_calibration_for_something_else_is_refused():
    meta = {"gpu": "A", "model": "m", "workload": {"prompt_tokens": 512, "output_tokens": 256}}
    check_calibration(meta, "A", "m", Workload(prompt_tokens=400))
    with pytest.raises(ValueError, match="for gpu A"):
        check_calibration(meta, "B", "m", Workload())
    with pytest.raises(ValueError, match="recalibrate"):
        check_calibration(meta, "A", "m", Workload(output_tokens=2000))


def test_losses_name_what_got_worse():
    def run(policy, jpt, p95, over):
        return {
            "cap": "250",
            "cap_w": 250.0,
            "rate": "4",
            "policy": policy,
            "seed": 1,
            "joules_per_token": jpt,
            "p95_latency_s": p95,
            "over_cap_share": over,
            "tokens_per_s": 100.0,
            "within_target": 1.0,
            "failed": 0,
        }

    runs = [run("static", 1.0, 5.0, 0.4), run("power-limit", 0.8, 6.0, 0.0)]
    runs += [run("lookup", 0.7, 6.5, 0.02)]
    assert losses(runs) == [
        "lookup at 250 W, 4 requests/s, seed 1: p95 latency 30% higher than static",
        "lookup at 250 W, 4 requests/s, seed 1: p95 latency 8% higher than power-limit",
        "lookup at 250 W, 4 requests/s, seed 1: over the cap 2.0% of the time more than power-limit",
    ]
    assert "| 250 | 4 | static | 1.000 | 5.00 | 40.0 | 100 | 100.0 | 0 | 1 |" in table(runs)
