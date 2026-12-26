# Plan: power-aware-inference-scheduler

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

### `power-aware-inference-scheduler` (backlog)

**Key features:** Power caps, delay targets, joules per request

## The question

Under a power cap, how should inference requests be batched and the device
clock (or, on a CPU, the thread count) be set so that a p95 latency target is
met with the fewest joules per token?

Power is the binding constraint in new datacenter builds: racks are provisioned
for a cap, not for peak GPU draw. A serving node that exceeds its cap is
throttled by firmware at the worst time. A node that leaves power unused wastes
the cap it was given. Batching raises tokens per joule but raises per-request
latency; lowering the clock cuts power faster than it cuts throughput for
memory-bound decode steps. The scheduler has to pick both knobs together, inside
the cap, against a latency bound.

## Baseline

Fixed batch size (the largest that fits), default clocks, no awareness of the
cap. This is what a stock serving engine does. Its power is whatever the
workload produces; when it exceeds the cap the device throttles itself and the
scheduler does not know.

The baseline numbers reported are joules per token, p95 latency, throughput and
time over cap, measured with the same sampler and the same workload as every
policy.

## The hard problem

Two pieces:

1. **A power model accurate enough to schedule against.** Power depends on batch
   size, tokens per second and clock, and the dependence is not linear (decode
   is memory-bound, so power saturates with batch size; dynamic power scales
   roughly with frequency times voltage squared). The model is fitted from a
   calibration sweep on the running backend and stored with its error. If the
   fit error is larger than the headroom under the cap, the controller cannot
   use the model and has to fall back to feedback.

2. **A controller that reacts within the cap.** Power is sampled at 10 Hz;
   batch size changes take effect only at the next decode step. A pure feedback
   controller (PID on measured power) oscillates or lags when load changes.
   A pure model lookup is fast but trusts the fit. The design question is how to
   combine them and how much headroom to reserve.

## Backends

There is no GPU on the development machine, so the controller is written
against a pluggable power backend. A backend reports watts, runs one decode
step for a batch, and exposes the knobs it has.

- `simulated`: an analytic GPU power and latency model with parameters taken from
  published A100 measurements of LLM inference under frequency locking and
  power capping (Patel et al., "Characterizing Power Management Opportunities
  for LLMs in the Cloud", ASPLOS 2024). Deterministic, used by the tests and
  for any result that cannot be measured here. Every result from it is
  labelled simulated.
- `cpu`: a small language model (SmolLM2-135M-Instruct, int8 ONNX) run with
  ONNX Runtime on the CPU. The knob is the thread count. Power comes from the
  first available provider:
  - `lhm`: LibreHardwareMonitor's web server JSON (`CPU Package` power from
    RAPL MSRs). Needs LibreHardwareMonitor running as administrator.
  - `battery`: the Windows battery discharge rate from
    `CallNtPowerInformation(SystemBatteryState)`. Whole-system watts, only
    while unplugged, about 1 Hz update.
  - `rapl`: Linux `/sys/class/powercap/intel-rapl:0/energy_uj` (root, or
    readable sysfs).
  - If none is available, the backend still runs the model and reports no
    power; metrics that need power are reported as missing, never estimated.
- `nvml`: interface for a real GPU through NVML (power, SM clock lock, power
  limit). Written against the NVML API, untested here.

## Done means

Level 1 (works): `powersched run --backend simulated --policy lookup --cap 250`
runs a Poisson workload for a fixed duration and prints joules per token, p95
latency, throughput and time over cap. Calibration, fit, controller, metrics and
tests on the simulated backend with known curves; CI green; README in the
STANDARDS layout with real output.

Level 2 (measured): joules per token and p95 latency for each policy (static,
PID, lookup) at several caps against the fixed-batch baseline, in `results/`
with the command, and the README says where the controller loses.

Level 3 (hard part): the fit is validated against held-out operating points;
the controller's headroom and update interval are chosen from measured
reaction time, with tests that show each choice helps.

Level 4 (proven): load steps, cap steps, backend faults (sampler stall, stale
power); limits stated; write-up.

## Decisions

- 2026-12-25: Thread count stands in for clock on the CPU backend. Windows
  needs administrator rights to change processor power states, and this
  session has none; threads change power in the same direction and are
  available to the process itself.
- 2026-12-25: CPU power measurement on this laptop (Intel Core Ultra 7 155U,
  Windows 11, no administrator rights). Tried: Intel Power Gadget (discontinued,
  never supported Meteor Lake); the Windows `Power Meter` performance counter
  set (present, but it has no instances, so no Energy Meter Interface device);
  LibreHardwareMonitor (not installed; needs administrator rights for its
  driver); RAPL in WSL (the only distribution is docker-desktop and WSL2 does
  not expose RAPL). What works without administrator rights is the battery
  discharge rate while unplugged, so that is the default `cpu` provider on
  Windows, with LibreHardwareMonitor's web server as the preferred one when it
  is running.
- 2026-12-25: SmolLM2-135M-Instruct int8 ONNX (137 MB) as the CPU model. Small
  enough to download in CI-like time and to drive the CPU over a range of
  power with batch and thread changes. llama-cpp-python has no Python 3.13
  Windows wheel and there is no C compiler here, so ONNX Runtime.
- 2026-12-25: Power is sampled by a thread at 10 Hz into a ring buffer with
  wall-clock timestamps; request events carry the same clock. Joules are the
  trapezoid integral of the samples over the window.

## Levels follow `STANDARDS.md`

1. **Works**: one command runs the smallest honest version end to end.
2. **Measured**: compared with the obvious existing tool, numbers in README.
3. **Hard part**: own design for the difficult piece, with tests.
4. **Proven**: failure and load tests, limits, write-up.
