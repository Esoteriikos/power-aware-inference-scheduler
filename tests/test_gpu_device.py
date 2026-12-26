"""NvmlGpu against a recording stand-in for the NVML library."""

import inspect
from types import SimpleNamespace

import pynvml
import pytest

from powersched import gpu as gpu_module
from powersched.gpu import GpuPermissionError, NvmlGpu, pick_levels


class NvmlDouble:
    """Keeps pynvml's constants and errors, replaces the calls, records the setters."""

    def __init__(self, instant_mw=251_500, permitted=True, energy=True):
        self.calls = []
        self.limit = 400_000
        self.instant_mw, self.permitted, self.energy = instant_mw, permitted, energy

    def __getattr__(self, name):
        return getattr(pynvml, name)

    def nvmlInit(self):  # noqa: N802
        self.calls.append(("init",))

    def nvmlShutdown(self):  # noqa: N802
        self.calls.append(("shutdown",))

    def nvmlSystemGetDriverVersion(self):  # noqa: N802
        return "570.00"

    def nvmlDeviceGetHandleByIndex(self, index):  # noqa: N802
        return f"gpu{index}"

    def nvmlDeviceGetName(self, h):  # noqa: N802
        return "NVIDIA A100"

    def nvmlDeviceGetUUID(self, h):  # noqa: N802
        return "GPU-1"

    def nvmlDeviceGetSupportedMemoryClocks(self, h):  # noqa: N802
        return [1215, 810]

    def nvmlDeviceGetSupportedGraphicsClocks(self, h, memory_clock):  # noqa: N802
        assert memory_clock == 1215
        return list(range(1410, 209, -15))

    def nvmlDeviceGetPowerManagementLimit(self, h):  # noqa: N802
        return self.limit

    def nvmlDeviceGetPowerManagementDefaultLimit(self, h):  # noqa: N802
        return 400_000

    def nvmlDeviceGetPowerManagementLimitConstraints(self, h):  # noqa: N802
        return [100_000, 400_000]

    def nvmlDeviceGetFieldValues(self, h, ids):  # noqa: N802
        assert ids == [pynvml.NVML_FI_DEV_POWER_INSTANT]
        code = pynvml.NVML_SUCCESS if self.instant_mw else pynvml.NVML_ERROR_NOT_SUPPORTED
        return [SimpleNamespace(nvmlReturn=code, value=SimpleNamespace(uiVal=self.instant_mw or 0))]

    def nvmlDeviceGetPowerUsage(self, h):  # noqa: N802
        return 240_000

    def nvmlDeviceGetTotalEnergyConsumption(self, h):  # noqa: N802
        if not self.energy:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)
        return 5_000

    def _set(self, *call):
        if not self.permitted:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)
        self.calls.append(call)

    def nvmlDeviceSetPowerManagementLimit(self, h, mw):  # noqa: N802
        self._set("limit", mw)
        self.limit = mw

    def nvmlDeviceSetGpuLockedClocks(self, h, low, high):  # noqa: N802
        self._set("lock", low, high)

    def nvmlDeviceResetGpuLockedClocks(self, h):  # noqa: N802
        self._set("unlock")


class GuardDouble:
    log: list = []

    def __init__(self, uuid, limit_mw):
        self.log.append(("guard", uuid, limit_mw))

    def release(self, restored):
        self.log.append(("release", restored))


@pytest.fixture
def nvml(monkeypatch):
    def install(**kwargs):
        double = NvmlDouble(**kwargs)
        monkeypatch.setattr(gpu_module, "pynvml", double)
        monkeypatch.setattr(gpu_module, "Guard", GuardDouble)
        GuardDouble.log = double.calls
        return double

    return install


def test_levels_are_supported_clocks_and_include_the_maximum():
    supported = list(range(210, 1411, 15))
    levels = pick_levels(supported, 6, 0.5)
    assert len(levels) == 6
    assert set(levels) <= set(supported)
    assert levels[-1] == 1410
    assert levels[0] == pytest.approx(705, abs=15)
    assert pick_levels(supported, 1, 0.5) == [1410]


def test_units_are_watts_and_joules(nvml):
    nvml()
    with NvmlGpu() as g:
        assert g.read_power() == 251.5
        assert g.total_energy_j() == 5.0
        assert g.default_limit_w == 400
        assert g.power_source == "NVML_FI_DEV_POWER_INSTANT"


def test_falls_back_when_fields_are_not_supported(nvml):
    nvml(instant_mw=None, energy=False)
    with NvmlGpu() as g:
        assert g.power_source == "nvmlDeviceGetPowerUsage"
        assert g.read_power() == 240
        assert g.total_energy_j() is None


def test_exit_restores_limit_and_clock_after_an_error(nvml):
    double = nvml()
    with pytest.raises(KeyboardInterrupt), NvmlGpu() as g:
        g.set_power_limit(250)
        g.set_clock(g.clock_levels[0])
        raise KeyboardInterrupt
    assert ("limit", 250_000) in double.calls
    assert ("lock", 210, g.clock_levels[0]) in double.calls
    assert double.calls[-4:] == [
        ("unlock",),
        ("limit", 400_000),
        ("release", True),
        ("shutdown",),
    ]


def test_guard_starts_before_the_first_change_and_takes_over_if_restoring_fails(nvml):
    def refuse(handle, milliwatts):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)

    double = nvml()
    with pytest.raises(pynvml.NVMLError), NvmlGpu() as g:
        g.set_power_limit(250)
        double.nvmlDeviceSetPowerManagementLimit = refuse
    calls = double.calls
    assert calls.index(("guard", "GPU-1", 400_000)) < calls.index(("limit", 250_000))
    assert ("release", False) in calls


def test_reset_goes_to_the_board_default(nvml):
    double = nvml()
    double.limit = 200_000
    with NvmlGpu() as g:
        g.reset()
    assert ("limit", 400_000) in double.calls
    assert ("unlock",) in double.calls


def test_exit_leaves_untouched_settings_alone(nvml):
    double = nvml()
    with NvmlGpu() as g:
        g.set_clock(g.clock_levels[-1])
    assert double.calls == [("init",), ("shutdown",)]


def test_rejects_limits_and_clocks_the_gpu_does_not_offer(nvml):
    nvml()
    with NvmlGpu() as g:
        with pytest.raises(ValueError, match="outside 100 to 400"):
            g.set_power_limit(50)
        with pytest.raises(ValueError, match="not one of"):
            g.set_clock(1)


def test_missing_permission_is_reported(nvml):
    nvml(permitted=False)
    with NvmlGpu() as g:
        assert not g.can_control()
        with pytest.raises(GpuPermissionError, match="root"):
            g.set_clock(g.clock_levels[0])


def test_double_matches_the_real_binding():
    for name, fn in vars(NvmlDouble).items():
        if not name.startswith("nvml"):
            continue
        ours = list(inspect.signature(fn).parameters)[1:]
        real = inspect.signature(getattr(pynvml, name))
        real.bind(*ours)
