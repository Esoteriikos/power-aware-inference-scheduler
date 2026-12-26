"""Runs on a machine with an NVIDIA GPU: `uv run pytest -m gpu`."""

import json
import os
import time

import pynvml
import pytest

from powersched.cli import main
from powersched.gpu import NvmlGpu
from powersched.sampler import PowerSampler


def _gpu_present() -> bool:
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return False
    return count > 0


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gpu_present(), reason="needs an NVIDIA GPU"),
]


def test_power_is_within_the_board_range():
    with NvmlGpu() as g:
        assert 1 < g.read_power() < g.limit_range_w[1] * 1.5


def test_ten_samples_per_second():
    with NvmlGpu() as g, PowerSampler(g, hz=10) as s:
        t0 = time.monotonic()
        time.sleep(3)
        assert 25 <= len(s.window(t0, t0 + 3)) <= 32


def test_sampled_energy_agrees_with_the_counter():
    with NvmlGpu() as g, PowerSampler(g, hz=10) as s:
        if g.total_energy_j() is None:
            pytest.skip("GPU has no energy counter")
        time.sleep(1)
        t0, e0 = time.monotonic(), g.total_energy_j()
        time.sleep(10)
        t1, e1 = time.monotonic(), g.total_energy_j()
        assert s.energy_j(t0, t1) == pytest.approx(e1 - e0, rel=0.1)


def test_clock_cap_and_restore():
    with NvmlGpu() as g:
        if not g.can_control():
            pytest.skip("needs root")
        g.set_clock(g.clock_levels[0])
        time.sleep(1)
        assert g.current_clock() <= g.clock_levels[0] + 15


@pytest.mark.skipif("VLLM_URL" not in os.environ, reason="needs VLLM_URL")
def test_serves_through_vllm_under_a_cap(tmp_path):
    args = ["--no-clock-control", "--duration", "20", "--rate", "2", "--max-batch", "16"]
    assert main(["run", "--policy", "pid", "--cap", "70%", "--out", str(tmp_path), *args]) == 0
    (run,) = tmp_path.glob("pid-*.json")
    data = json.loads(run.read_text())
    assert data["summary"]["completed"] == len(data["requests"]) > 0
    assert data["summary"]["joules_per_token"] > 0
