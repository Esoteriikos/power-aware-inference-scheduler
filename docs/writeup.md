# Holding a GPU power cap while serving a language model

## The question

Under a power cap, how should requests be batched and clocks set so that a p95 latency target is met with the fewest joules per token?

The obvious answer is to set the driver's power limit to the cap and leave the rest alone. The driver then lowers the clock whenever power is too high. That keeps the cap, but the driver does not know about requests: it runs as fast as the cap allows even when a slower clock would meet the latency target with less energy. This is the baseline to beat.

## Design

The scheduler sits in front of an unmodified `vllm serve`. It has two knobs:

- **The clock**, through NVML. It acts within milliseconds.
- **The number of requests in flight.** vLLM batches whatever is in flight, so this sets the running batch. Lowering it acts only as running requests finish, over seconds.

`calibrate` holds each combination of 8 batch sizes and 6 clocks for a few seconds and records power and token rate. `lookup` then decides twice a second. It drops every setting that could exceed the cap, and among the rest takes the one with the lowest power that keeps up with demand and meets the latency target. `pid` is the comparison without a model: it moves along a ladder of settings by measured power alone.

### Reading power off the grid

Between measured batch sizes, power is interpolated over the logarithm of the batch, and the time between tokens over the batch itself.

The first version fitted a formula with six terms. It was replaced after a test on real measurements. The ML.ENERGY Benchmark v3 measured vLLM on H100 and B200 GPUs at a range of batch limits. Each of its 42 single-GPU curves with at least five batch sizes is a calibration at one clock. Every interior batch size was left out in turn and predicted from the others:

| Model | H100, rms error | H100, worst underestimate | B200, rms error | B200, worst underestimate |
|---|---|---|---|---|
| Interpolated grid (used) | 1.7% | 4.1% | 11.4% | 28.7% |
| a + b log(1+n) | 2.9% | 8.1% | 14.9% | 29.5% |
| a + b log(1+n) + c n | 2.5% | 6.8% | 13.3% | 30.2% |
| a + b log(1+n) + c n + d tokens/s | 2.0% | 5.6% | 13.1% | 57.1% |

H100: 15 curves, 84 held-out points. B200: 27 curves, 139 points. Source: `results/published-curves.json`, written by `scripts/check_published_curves.py`.

All curves were measured at the default clock. On the H100, power rises smoothly with the batch and levels off. On the B200 it is irregular. The grid has the lowest error of the four on both.

### Headroom from the model's own error

`lookup` keeps twice the model's held-out error free under the cap, and at least 3%. The error comes from the calibration itself, by the same leave-one-out test. In the published data, 98.8% of held-out H100 points and 96.4% of B200 points stay within the prediction plus this headroom. While measured power is still too high, the headroom widens.

A fixed percentage was rejected. It is too much where the model is good and too little where it is poor.

### Every batch up to the limit must fit

The queue can fill the batch before the next decision, so checking the current batch is not enough. Checking the full batch is not enough either. In 10 of the 27 B200 curves, some smaller batch draws over 5% more power than the largest. `lookup` therefore checks the highest power at any batch up to the limit.

### Step down first, then regulate

The settings are coarse. Just above the cap, the error is small, so a plain PID controller waits a long time before it moves. On the tests' stand-in for a GPU, it stays over the cap at least half of the time. Here, a reading over the cap moves down one step at once and blocks the step above for ten seconds.

### When power cannot be read

Without readings, a controller that keeps its last setting can hold the GPU over the cap without knowing. Two cases count as blind: no reading for one second, and the same reading through five seconds of work. The controller then holds the setting that draws the least until readings return, and gives up after 30 seconds.

### Leaving the GPU as it was

Clock locks and power limits outlive the process that set them. A normal exit, an error, Ctrl-C and SIGTERM all restore the power limit and unlock the clock. SIGKILL and the kernel's out-of-memory killer run no cleanup, so a second process holds one end of a pipe. When the pipe closes without a goodbye, it restores the settings.

## What was rejected

- **Changing vLLM's scheduler from inside.** It would give finer control over the batch, and tie the project to one release.
- **NVML's usual power call.** It is a one-second average on recent GPUs and hides short peaks. The instantaneous field is used where the GPU has it, and each run records which one was read.
- **A lock to a single clock.** The lock is a range from the lowest clock to the chosen one, so an idle GPU can still slow down.
- **Setting the driver limit under `lookup` by default.** With both active, a run cannot show which of the two held the cap. It is a separate policy, `lookup-with-driver-limit`.

## How each part is tested

Every part has a variant without it, and a test with a situation where the part matters. The tests use a stand-in for the GPU with a known power curve. Step 5 of the [runbook](gpu-runbook.md) runs the same variants on a GPU.

| Part | Variant without it | Situation in the test |
|---|---|---|
| Immediate step down | `pid-no-step-down` | Steady load just above the cap |
| Check of every batch | `lookup-running-batch-only` | Light load, then the batch fills |
| Headroom from the model's error | `lookup-fixed-headroom` | Calibration that scatters by 20 W |
| Feedback | `lookup-no-feedback` | GPU draws 20% more than calibrated |

## Results

The power model's results are under [Reading power off the grid](#reading-power-off-the-grid).

### Cost of the scheduler

Measured on a GitHub Actions runner (4 cores of an AMD EPYC 9V45, Python 3.12, commit `833833d`), against a local process that streams in vLLM's format:

| Measurement | Result |
|---|---|
| One `lookup` decision over 48 settings, made twice a second | 0.02 ms median, 0.8 ms at the 99th percentile |
| One `pid` decision | under 0.001 ms median |
| Reading 128 streams at 25 tokens per second each | 8 to 9% of one core |
| Most tokens read per second, over 128 streams | 98,000 to 123,000 in three runs |

Source: `results/overhead.json`, written by `scripts/measure_overhead.py`. The scheduler and the client share one thread.

## Requirements

- One NVIDIA GPU with one vLLM server.
- Root, to set the power limit and the clock.
- A calibration for the GPU, the model and the mix of request lengths. `lookup` refuses one made for another GPU or model, or for lengths more than twice or less than half as long.
- For a cap that must never be crossed, the driver's power limit has to be set as well. `lookup-with-driver-limit` does that.
- A clock lock made before the run is removed by it. Set it again afterwards.
