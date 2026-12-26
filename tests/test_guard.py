"""The guard as a real process, with a stand-in for the NVML library that logs calls."""

import os
import subprocess
import sys
import time

import pytest

NVML = """
import os
class NVMLError(Exception): pass
def log(*a):
    with open(os.environ["NVML_LOG"], "a") as f: print(*a, file=f)
def nvmlInit(): pass
def nvmlDeviceGetHandleByUUID(uuid): return uuid
def nvmlDeviceResetGpuLockedClocks(h):
    log("unlock", h)
    raise NVMLError
def nvmlDeviceSetPowerManagementLimit(h, mw): log("limit", h, mw)
"""

SCHEDULER = """
import sys, time
from powersched.guard import Guard
guard = Guard("GPU-1", 400000)
print("started", flush=True)
if sys.argv[1] == "ends":
    guard.release(restored=True)
else:
    time.sleep(60)
"""


@pytest.fixture
def scheduler(tmp_path):
    (tmp_path / "pynvml.py").write_text(NVML)
    log = tmp_path / "calls.txt"
    log.touch()
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "NVML_LOG": str(log)}
    started = []

    def start(what):
        process = subprocess.Popen(
            [sys.executable, "-c", SCHEDULER, what], env=env, stdout=subprocess.PIPE, text=True
        )
        started.append(process)
        assert process.stdout.readline().strip() == "started"
        return process, log

    yield start
    for process in started:
        process.kill()
        process.communicate()


def test_restores_after_the_scheduler_is_killed(scheduler):
    process, log = scheduler("sleeps")
    assert log.read_text() == ""
    process.kill()
    process.wait()
    deadline = time.monotonic() + 30
    while "limit" not in log.read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    # The limit is written even though unlocking failed.
    assert log.read_text().splitlines() == ["unlock GPU-1", "limit GPU-1 400000"]


def test_does_nothing_after_a_normal_end(scheduler):
    process, log = scheduler("ends")
    assert process.wait(timeout=60) == 0
    assert log.read_text() == ""
