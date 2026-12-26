"""One NVIDIA GPU through NVML: power, energy, power limit and SM clock.

NVML reports power in milliwatts and energy in millijoules. This module works
in watts and joules.

`nvmlDeviceGetPowerUsage` is a one-second average on Ampere (except GA100) and
newer, which hides short excursions over a cap. The instantaneous field is used
where the GPU supports it.
"""

from __future__ import annotations

from types import TracebackType
from typing import Protocol, Self

import pynvml

from .guard import Guard


class PowerDevice(Protocol):
    """What the sampler and the controller need from a GPU."""

    name: str
    clock_levels: list[int]

    def read_power(self) -> float: ...

    def total_energy_j(self) -> float | None: ...

    def set_clock(self, mhz: int) -> None: ...

    def set_power_limit(self, watts: float) -> None: ...

    def restore(self) -> None: ...


class GpuPermissionError(PermissionError):
    """Changing clocks or the power limit needs root."""


def pick_levels(supported: list[int], count: int, min_fraction: float) -> list[int]:
    """`count` supported clocks, evenly spaced from `min_fraction` of the maximum up to it."""
    if not supported:
        raise ValueError("the GPU reports no supported clocks")
    clocks = sorted(set(supported))
    top = clocks[-1]
    if count < 2:
        return [top]
    low = top * min_fraction
    wanted = [low + i * (top - low) / (count - 1) for i in range(count)]
    return sorted({min(clocks, key=lambda c: abs(c - w)) for w in wanted})


class NvmlGpu:
    """Context manager. Leaving it restores the power limit and unlocks the clock.

    Before the first change it starts a guard process that does the same if this one
    is killed.
    """

    def __init__(
        self,
        index: int = 0,
        uuid: str | None = None,
        levels: int = 6,
        min_clock_fraction: float = 0.5,
        clock_control: bool = True,
    ) -> None:
        pynvml.nvmlInit()
        self._closed = False
        self._clock_locked = False
        self._limit_changed = False
        self._guard: Guard | None = None
        try:
            self._handle = (
                pynvml.nvmlDeviceGetHandleByUUID(uuid)
                if uuid
                else pynvml.nvmlDeviceGetHandleByIndex(index)
            )
            h = self._handle
            self.name: str = pynvml.nvmlDeviceGetName(h)
            self.uuid: str = pynvml.nvmlDeviceGetUUID(h)
            self.driver: str = pynvml.nvmlSystemGetDriverVersion()
            memory_clock = max(pynvml.nvmlDeviceGetSupportedMemoryClocks(h))
            supported = [
                int(c) for c in pynvml.nvmlDeviceGetSupportedGraphicsClocks(h, memory_clock)
            ]
            self._min_clock = min(supported)
            self.clock_levels: list[int] = pick_levels(
                supported, levels if clock_control else 1, min_clock_fraction
            )
            self._initial_limit_mw: int = pynvml.nvmlDeviceGetPowerManagementLimit(h)
            self.default_limit_w = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000.0
            low, high = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(h)
            self.limit_range_w = (low / 1000.0, high / 1000.0)
            self._instant = self._read_instant() is not None
            self._energy_counter = self._read_energy() is not None
        except BaseException:
            pynvml.nvmlShutdown()
            raise

    # -- readings ----------------------------------------------------------
    @property
    def initial_limit_w(self) -> float:
        """The power limit found at start, which `restore` puts back."""
        return self._initial_limit_mw / 1000.0

    @property
    def power_source(self) -> str:
        return "NVML_FI_DEV_POWER_INSTANT" if self._instant else "nvmlDeviceGetPowerUsage"

    def _read_instant(self) -> float | None:
        try:
            field = pynvml.nvmlDeviceGetFieldValues(
                self._handle, [pynvml.NVML_FI_DEV_POWER_INSTANT]
            )[0]
        except pynvml.NVMLError:
            return None
        if field.nvmlReturn != pynvml.NVML_SUCCESS or field.value.uiVal == 0:
            return None
        return field.value.uiVal / 1000.0

    def read_power(self) -> float:
        """Board power in watts."""
        if self._instant:
            watts = self._read_instant()
            if watts is not None:
                return watts
        return pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0

    def _read_energy(self) -> float | None:
        try:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle) / 1000.0
        except pynvml.NVMLError:
            return None

    def total_energy_j(self) -> float | None:
        """Energy since the driver loaded, or None where the GPU has no counter."""
        return self._read_energy() if self._energy_counter else None

    def current_clock(self) -> int:
        return pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM)

    # -- knobs -------------------------------------------------------------
    def set_clock(self, mhz: int) -> None:
        """Cap the SM clock. The top level removes the cap, which is the default behaviour."""
        if mhz not in self.clock_levels:
            raise ValueError(f"{mhz} MHz is not one of {self.clock_levels}")
        if mhz == self.clock_levels[-1]:
            if self._clock_locked:
                self._privileged(pynvml.nvmlDeviceResetGpuLockedClocks, self._handle)
                self._clock_locked = False
            return
        # A range, not a single value, so an idle GPU can still clock down.
        self._privileged(
            pynvml.nvmlDeviceSetGpuLockedClocks, self._handle, min(self._min_clock, mhz), mhz
        )
        self._clock_locked = True

    def set_power_limit(self, watts: float) -> None:
        low, high = self.limit_range_w
        if not low <= watts <= high:
            raise ValueError(f"power limit {watts:.0f} W is outside {low:.0f} to {high:.0f} W")
        self._privileged(
            pynvml.nvmlDeviceSetPowerManagementLimit, self._handle, round(watts * 1000)
        )
        self._limit_changed = True

    def can_control(self) -> bool:
        """True when this process may change settings. Rewrites the current limit to find out."""
        current = pynvml.nvmlDeviceGetPowerManagementLimit(self._handle)
        try:
            pynvml.nvmlDeviceSetPowerManagementLimit(self._handle, current)
        except pynvml.NVMLError:
            return False
        return True

    def _privileged(self, fn, *args) -> None:
        if self._guard is None:
            self._guard = Guard(self.uuid, self._initial_limit_mw)
        try:
            fn(*args)
        except pynvml.NVMLError_NoPermission as e:
            raise GpuPermissionError(
                f"{fn.__name__} needs root; run with sudo, or pass --no-clock-control"
            ) from e

    def reset(self) -> None:
        """Unlock the clock and set the board's default power limit."""
        self._privileged(pynvml.nvmlDeviceResetGpuLockedClocks, self._handle)
        self._privileged(
            pynvml.nvmlDeviceSetPowerManagementLimit,
            self._handle,
            round(self.default_limit_w * 1000),
        )
        self._clock_locked = self._limit_changed = False

    # -- lifecycle ---------------------------------------------------------
    def restore(self) -> None:
        """Put back the power limit found at start and unlock the clock."""
        try:
            if self._clock_locked:
                self._privileged(pynvml.nvmlDeviceResetGpuLockedClocks, self._handle)
                self._clock_locked = False
        finally:
            if self._limit_changed:
                self._privileged(
                    pynvml.nvmlDeviceSetPowerManagementLimit, self._handle, self._initial_limit_mw
                )
                self._limit_changed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        restored = False
        try:
            self.restore()
            restored = True
        finally:
            if self._guard is not None:
                self._guard.release(restored)
            pynvml.nvmlShutdown()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
