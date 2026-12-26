"""scripts/fault_runs.py end to end: real processes, a stand-in for the NVML library, and
a local server that streams in vLLM's format."""

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
from double import grid

from powersched.powermodel import Calibration, PowerModel

SCRIPTS = Path(__file__).parents[1] / "scripts"

# The real module with its calls replaced. The state is a file, as several processes use it.
NVML = """
import importlib.util, itertools, json, os, sys
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location("real_pynvml", os.environ["REAL_PYNVML"])
real = importlib.util.module_from_spec(spec)
sys.modules["real_pynvml"] = real
spec.loader.exec_module(real)
globals().update({k: v for k, v in vars(real).items() if not k.startswith("__")})
STATE = os.environ["NVML_STATE"]
def get(key):
    return json.loads(open(os.path.join(STATE, key)).read())
def put(key, value):
    temporary = os.path.join(STATE, f"{key}.{os.getpid()}")
    with open(temporary, "w") as f: f.write(json.dumps(value))
    os.replace(temporary, os.path.join(STATE, key))
ticks = itertools.count()
def nvmlInit(): pass
def nvmlShutdown(): pass
def nvmlSystemGetDriverVersion(): return "570.00"
def nvmlDeviceGetHandleByIndex(i): return "gpu"
def nvmlDeviceGetHandleByUUID(u): return "gpu"
def nvmlDeviceGetName(h): return "NVIDIA A100"
def nvmlDeviceGetUUID(h): return "GPU-1"
def nvmlDeviceGetSupportedMemoryClocks(h): return [1215]
def nvmlDeviceGetSupportedGraphicsClocks(h, m): return list(range(1410, 209, -15))
def nvmlDeviceGetPowerManagementLimit(h): return get("limit")
def nvmlDeviceGetPowerManagementDefaultLimit(h): return 400000
def nvmlDeviceGetPowerManagementLimitConstraints(h): return [100000, 400000]
def nvmlDeviceGetFieldValues(h, ids):
    value = SimpleNamespace(uiVal=150000 + next(ticks) % 7)
    return [SimpleNamespace(nvmlReturn=0, value=value)]
def nvmlDeviceGetTotalEnergyConsumption(h): raise NVMLError(NVML_ERROR_NOT_SUPPORTED)
def nvmlDeviceGetClockInfo(h, kind): return get("clock")
def nvmlDeviceSetGpuLockedClocks(h, low, high): put("clock", high)
def nvmlDeviceResetGpuLockedClocks(h): put("clock", 1410)
def nvmlDeviceSetPowerManagementLimit(h, mw): put("limit", mw)
"""


@pytest.fixture
def server():
    command = [sys.executable, str(SCRIPTS / "measure_overhead.py"), "--serve"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    url = f"http://127.0.0.1:{int(process.stdout.readline())}"
    urllib.request.urlopen(f"{url}/pace?interval=0.005").close()
    yield url
    process.kill()
    process.communicate()


@pytest.mark.parametrize(
    ("case", "duration", "length"),
    [
        ("sigterm", 60, 0),
        ("sigkill", 60, 0),
        ("failing", 7, 3),
        ("hanging", 7, 3),
        ("frozen", 11, 7),
    ],
)
def test_case_passes_and_leaves_the_gpu_as_it_was(case, duration, length, server, tmp_path):
    import pynvml

    stand_in, state = tmp_path / "lib", tmp_path / "state"
    stand_in.mkdir()
    state.mkdir()
    (stand_in / "pynvml.py").write_text(NVML)
    (state / "limit").write_text("350000")
    (state / "clock").write_text("1410")
    env = {
        **os.environ,
        "PYTHONPATH": str(stand_in),
        "REAL_PYNVML": pynvml.__file__,
        "NVML_STATE": str(state),
    }
    points = grid()
    meta = {
        "gpu": "NVIDIA A100",
        "model": "example",
        "workload": {"prompt_tokens": 16, "output_tokens": 128},
    }
    Calibration(points, PowerModel.fit(points), meta).save(tmp_path / "calibration.json")
    command = [sys.executable, str(SCRIPTS / "fault_runs.py"), "--cases", case, "--url", server]
    command += ["--calibration", str(tmp_path / "calibration.json"), "--duration", str(duration)]
    command += ["--fault-after", "2", "--fault-length", str(length), "--quiet", "0.2"]
    command += ["--probe-tokens", "20", "--out", str(tmp_path / "faults.json")]
    command += ["--prompt-tokens", "16", "--output-tokens", "128", "--max-batch", "64"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stdout + done.stderr
    (result,) = json.loads((tmp_path / "faults.json").read_text())["cases"]
    assert result["passed"]
    assert (state / "limit").read_text() == "350000"
    assert (state / "clock").read_text() == "1410"
