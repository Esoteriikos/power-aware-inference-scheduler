"""Puts the GPU's settings back if the scheduler dies without doing it.

A process killed with SIGKILL, or by the kernel for memory, runs no cleanup. The
guard is a second process that waits on a pipe from the first. The pipe closes when
the scheduler ends for any reason. Unless it said it was done, the guard unlocks the
clock and writes the original power limit back.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys

DONE = "done"


class Guard:
    def __init__(self, uuid: str, limit_mw: int) -> None:
        # Its own session or group, so Ctrl-C in the terminal does not reach it.
        apart = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if sys.platform == "win32"
            else {"start_new_session": True}
        )
        self._process = subprocess.Popen(
            [sys.executable, "-m", "powersched.guard", uuid, str(limit_mw)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            **apart,
        )
        assert self._process.stdout is not None
        if self._process.stdout.readline().strip() != "ready":
            raise RuntimeError("the process that restores GPU settings after a crash did not start")

    def release(self, restored: bool) -> None:
        """End the guard. Without `restored`, it restores the settings itself."""
        self._process.communicate(DONE if restored else "", timeout=30)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uuid")
    parser.add_argument("limit_mw", type=int)
    args = parser.parse_args()
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)

    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(args.uuid)
    print("ready", flush=True)
    if sys.stdin.read().strip() == DONE:
        return 0
    failed = 0
    for restore in (
        lambda: pynvml.nvmlDeviceResetGpuLockedClocks(handle),
        lambda: pynvml.nvmlDeviceSetPowerManagementLimit(handle, args.limit_mw),
    ):
        try:
            restore()
        except pynvml.NVMLError:
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
