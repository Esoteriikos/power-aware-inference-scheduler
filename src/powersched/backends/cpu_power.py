"""CPU power providers. Each returns watts or None, and says where it reads from.

Order of preference: LibreHardwareMonitor's web server (package power from
RAPL MSRs; needs the program running as administrator with "Remote web
server" on), Linux RAPL sysfs, then the Windows battery discharge rate
(whole-system watts; only while unplugged).
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Protocol


class PowerProvider(Protocol):
    name: str
    description: str

    def available(self) -> bool: ...

    def read(self) -> float | None: ...


class LHMProvider:
    """LibreHardwareMonitor remote web server JSON (default http://localhost:8085/data.json)."""

    name = "lhm"
    description = "LibreHardwareMonitor web server, CPU Package power (RAPL)"

    def __init__(self, url: str | None = None, sensor: str = "CPU Package") -> None:
        self.url = url or os.environ.get("POWERSCHED_LHM_URL", "http://localhost:8085/data.json")
        self.sensor = sensor

    def _fetch(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.url, timeout=0.3) as r:  # noqa: S310
                return json.loads(r.read().decode())
        except Exception:
            return None

    def _find(self, node: dict, in_powers: bool = False) -> float | None:
        text = str(node.get("Text", ""))
        if in_powers and text == self.sensor:
            val = str(node.get("Value", "")).split()
            try:
                return float(val[0].replace(",", "."))
            except (ValueError, IndexError):
                return None
        for child in node.get("Children", []):
            found = self._find(child, in_powers or text == "Powers")
            if found is not None:
                return found
        return None

    def available(self) -> bool:
        d = self._fetch()
        return d is not None and self._find(d) is not None

    def read(self) -> float | None:
        d = self._fetch()
        return None if d is None else self._find(d)


class RAPLProvider:
    """Linux powercap: /sys/class/powercap/intel-rapl:0/energy_uj (package 0)."""

    name = "rapl"
    description = "Linux RAPL powercap package energy counter"

    def __init__(self, domain: str = "intel-rapl:0") -> None:
        self.path = Path("/sys/class/powercap") / domain / "energy_uj"
        self.max_path = Path("/sys/class/powercap") / domain / "max_energy_range_uj"
        self._last: tuple[float, int] | None = None

    def available(self) -> bool:
        try:
            self.path.read_text()
            return True
        except OSError:
            return False

    def read(self) -> float | None:
        try:
            e = int(self.path.read_text().strip())
        except (OSError, ValueError):
            return None
        now = time.perf_counter()
        if self._last is None:
            self._last = (now, e)
            return None
        t0, e0 = self._last
        self._last = (now, e)
        de = e - e0
        if de < 0:
            try:
                de += int(self.max_path.read_text().strip())
            except (OSError, ValueError):
                return None
        dt = now - t0
        return (de / 1e6) / dt if dt > 0 else None


if sys.platform == "win32":

    class _SystemBatteryState(ctypes.Structure):
        _fields_ = [
            ("AcOnLine", ctypes.c_ubyte),
            ("BatteryPresent", ctypes.c_ubyte),
            ("Charging", ctypes.c_ubyte),
            ("Discharging", ctypes.c_ubyte),
            ("Spare1", ctypes.c_ubyte * 3),
            ("Tag", ctypes.c_ubyte),
            ("MaxCapacity", ctypes.c_ulong),
            ("RemainingCapacity", ctypes.c_ulong),
            ("Rate", ctypes.c_long),
            ("EstimatedTime", ctypes.c_ulong),
            ("DefaultAlert1", ctypes.c_ulong),
            ("DefaultAlert2", ctypes.c_ulong),
        ]

    _SYSTEM_BATTERY_STATE = 5


class BatteryProvider:
    """Windows battery discharge rate from CallNtPowerInformation(SystemBatteryState).

    Whole-system power, in milliwatts, as the battery controller reports it;
    typically refreshed about once a second. Only meaningful while
    discharging. Returns None when on mains power.
    """

    name = "battery"
    description = "Windows battery discharge rate (whole system, unplugged only)"

    def __init__(self) -> None:
        self._ok = sys.platform == "win32"
        self.last_state: dict[str, float | bool] = {}

    def _query(self) -> dict[str, float | bool] | None:
        if not self._ok:
            return None
        st = _SystemBatteryState()
        rc = ctypes.windll.powrprof.CallNtPowerInformation(  # type: ignore[attr-defined]
            _SYSTEM_BATTERY_STATE, None, 0, ctypes.byref(st), ctypes.sizeof(st)
        )
        if rc != 0:
            return None
        self.last_state = {
            "ac_online": bool(st.AcOnLine),
            "present": bool(st.BatteryPresent),
            "discharging": bool(st.Discharging),
            "rate_mw": float(st.Rate),
            "remaining_mwh": float(st.RemainingCapacity),
        }
        return self.last_state

    def available(self) -> bool:
        s = self._query()
        return bool(s and s["present"])

    def read(self) -> float | None:
        s = self._query()
        if not s or not s["discharging"]:
            return None
        return abs(float(s["rate_mw"])) / 1000.0


def all_providers() -> list[PowerProvider]:
    return [LHMProvider(), RAPLProvider(), BatteryProvider()]


def pick_provider(name: str | None = None) -> PowerProvider | None:
    """The first available provider, or the named one (env POWERSCHED_POWER_PROVIDER)."""
    name = name or os.environ.get("POWERSCHED_POWER_PROVIDER")
    providers = all_providers()
    if name:
        for p in providers:
            if p.name == name:
                return p
        raise ValueError(f"unknown power provider {name!r}")
    for p in providers:
        if p.available():
            return p
    return None
