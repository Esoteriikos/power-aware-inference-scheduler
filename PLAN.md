# Plan: power-aware-inference-scheduler

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** power caps, delay targets, joules per request.

## Status

**Level 1 code is complete. Level 1 is not closed, because nothing has run on a GPU yet.** (2026-12-26)

- Covered by tests: policies, power model, scheduler loop, metrics, CLI, the vLLM client against a local server that streams in vLLM's format, and the NVML class against a recording stand-in for the library.
- Not yet run: NVML on real hardware, the client against a real `vllm serve`, and any measurement. `results/` is empty.
- Level 2 commands are ready (`calibrate`, `compare`). The README rows wait for them.

To close level 1, on a CUDA machine with vLLM running:

1. `sudo VLLM_URL=http://127.0.0.1:8000 .venv/bin/pytest -m gpu`
2. The README quickstart.
3. Check that `calibrate` reports a held-out error below about 5% of mean power. If not, the features in `powermodel.py` are wrong for that GPU.

To close level 2: commit `results/calibration.json` and `results/runs/`, fill the README table, and add the list of losses that `compare` prints. Use `--repeats 3` before claiming a difference of a few percent.

## The question

Under a power cap, how should requests be batched and clocks set so that a p95 latency target is met with the fewest joules per token?

## Baselines

1. `static`: fixed batch limit, default clocks. What a server does when nobody told it about the cap.
2. `power-limit`: the same, with the driver's power limit set to the cap. This is what an operator would do today, and is the one to beat.

## The hard problem

1. **A power model accurate enough to schedule against.** Power saturates with batch size and rises faster than linearly with the clock. The controller asks about settings between the measured ones, so the error that matters is the held-out one.
2. **A controller that reacts within the cap.** The clock acts in milliseconds. The batch limit acts as requests finish, over seconds.

## Levels

1. **Works.** `calibrate`, `run` and `compare` complete on a GPU with vLLM. Unit tests and CI are green.
2. **Measured.** Joules per token, p95 latency and time over cap for each policy at three caps, against both baselines, with the losses listed.
3. **Hard part.** Fit checked on settings outside the grid. Reaction time to a load step and a cap step measured for each knob. Each design choice (full-batch check, error-based headroom, hold after a violation) switched off in turn to show what it contributes.
4. **Proven.** Faults: sampler stall, stale power, server restart, permission lost during a run. A long run with changing load. Write-up.

## Decisions

- **2026-12-26: NVML and vLLM only.** The first version had an ONNX Runtime backend and an analytic GPU model as product features. Both were removed. A double with a known power curve lives in `tests/double.py`.
- **2026-12-26: vLLM over HTTP.** The batch knob is a limit on requests in flight, so no engine internals are used. The client was written against the source of vLLM 0.36.0. One stream chunk can hold several tokens, so tokens are counted from the server's running usage total.
- **2026-12-26: clock as a range.** The lock runs from the lowest supported clock to the chosen level, so an idle GPU can still slow down. The top level removes the lock, which makes it the same as the baseline.
- **2026-12-26: power source.** The instantaneous NVML field first, `nvmlDeviceGetPowerUsage` otherwise. Each run file records which one was used, because the second is a one-second average on Ampere (except GA100) and newer.
- **2026-12-26: PID steps down at once.** On the test double, a plain PID was over a 180 W cap in 41 of its last 50 readings. The ladder's steps are coarse, and a small excess gives a small error.
- **2026-12-26: `lookup` checks the full batch.** Checking the running batch would be faster at light load, but a burst could cross the cap before the next decision. To be measured at level 3.
- **Background.** Patel et al., "Characterizing Power Management Opportunities for LLMs in the Cloud", ASPLOS 2024 (doi:10.1145/3620666.3651329). On A100, locking the clock saved up to 20% of peak power for up to 7% of performance, and prompt processing reached or passed the board's rated power while token generation drew less. Hence the clock as the fast knob, and the warning about prompt peaks.
