"""Power backends: simulated GPU, CPU with measured power, NVML interface."""

from __future__ import annotations

from .base import Backend, Capabilities


def get_backend(name: str, **kwargs: object) -> Backend:
    if name in ("sim", "simulated"):
        from .simulated import SimulatedGPU

        return SimulatedGPU(**kwargs)  # type: ignore[arg-type]
    if name == "cpu":
        from .cpu import CPUBackend

        return CPUBackend(**kwargs)  # type: ignore[arg-type]
    if name == "nvml":
        from .nvml import NVMLBackend

        return NVMLBackend(**kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown backend {name!r}; choose simulated, cpu or nvml")


__all__ = ["Backend", "Capabilities", "get_backend"]
