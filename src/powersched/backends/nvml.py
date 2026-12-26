"""NVML backend interface for a real NVIDIA GPU.

Power comes from `nvmlDeviceGetPowerUsage` (milliwatts, about 100 ms update
on A100/H100). The clock knob locks the SM clock with
`nvmlDeviceSetGpuLockedClocks`, which needs root or a driver that allows it.
The decode and prefill steps need an engine; this class takes any object with
the same `prefill`/`decode`/`remove` methods (for example a wrapper around a
vLLM or llama.cpp instance) and only adds power and clock control.

This machine has no GPU, so this backend has never run here. It is written
against the documented API of `nvidia-ml-py` (the `pynvml` module) and is
imported lazily so the rest of the package does not need it.
"""

from __future__ import annotations

from .base import Backend, Capabilities


class NVMLBackend(Backend):
    def __init__(self, engine: Backend, device_index: int = 0, clock_step_mhz: int = 45) -> None:
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError as e:  # pragma: no cover - needs a GPU machine
            raise RuntimeError("install nvidia-ml-py to use the nvml backend") from e
        self._nvml = pynvml
        pynvml.nvmlInit()
        self._dev = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self._engine = engine
        supported = sorted(
            pynvml.nvmlDeviceGetSupportedGraphicsClocks(self._dev, self._mem_clock())
        )
        levels = [float(c) for c in supported[:: max(1, clock_step_mhz // 15)]] or [
            float(pynvml.nvmlDeviceGetMaxClockInfo(self._dev, pynvml.NVML_CLOCK_SM))
        ]
        self.caps = Capabilities(
            name="nvml",
            max_batch=engine.caps.max_batch,
            clock_levels=levels,
            clock_unit="MHz",
            power_source="NVML nvmlDeviceGetPowerUsage",
        )
        self._clock = max(levels)

    def _mem_clock(self) -> int:
        clocks = self._nvml.nvmlDeviceGetSupportedMemoryClocks(self._dev)
        return int(max(clocks))

    def read_power(self) -> float | None:
        return self._nvml.nvmlDeviceGetPowerUsage(self._dev) / 1000.0

    def set_clock(self, level: float) -> None:
        self._nvml.nvmlDeviceSetGpuLockedClocks(self._dev, int(level), int(level))
        self._clock = level

    def clock(self) -> float:
        return self._clock

    def prefill(self, ids: list[int], prompt_lens: list[int]) -> float:
        return self._engine.prefill(ids, prompt_lens)

    def decode(self) -> float:
        return self._engine.decode()

    def remove(self, ids: list[int]) -> None:
        self._engine.remove(ids)

    def active_count(self) -> int:
        return self._engine.active_count()

    def close(self) -> None:
        try:
            self._nvml.nvmlDeviceResetGpuLockedClocks(self._dev)
        finally:
            self._nvml.nvmlShutdown()
