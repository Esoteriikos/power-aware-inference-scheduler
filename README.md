# power-aware-inference-scheduler

Serves requests through [vLLM](https://github.com/vllm-project/vllm) under a GPU power cap, and asks which batch size and clock meet a p95 latency target with the fewest joules per token.

It sits in front of an unmodified `vllm serve`. It limits how many requests are in flight, sets the GPU clock through NVML, and samples power ten times a second.

## Quickstart

On a Linux machine with an NVIDIA GPU, start vLLM:

```bash
uv sync --extra vllm
uv run vllm serve Qwen/Qwen3-8B --max-num-seqs 128 --max-model-len 4096
```

In a second terminal:

```bash
.venv/bin/powersched info
sudo .venv/bin/powersched calibrate
sudo .venv/bin/powersched compare --caps 50%,65%,80%
```

- **`info`** prints the GPU's power reading, its limits and the clock levels that will be used.
- **`calibrate`** measures power and token rate at each batch size and clock, which gives the power model. It writes `results/calibration.json` and prints the model's error at batch sizes left out.
- **`compare`** serves the same requests with every policy at every cap. It writes one JSON file per run to `results/runs/`, and prints the table below with every difference to the baselines.

Setting power limits and clocks needs admin rights, hence `sudo`. As a normal user, `--no-clock-control --policies static,pid,lookup` controls the batch size alone. The original power limit and clock are put back when the program exits, also after Ctrl-C, SIGTERM or a crash. `sudo .venv/bin/powersched reset` does it by hand.

A cap is in watts, or a share of the GPU's default limit. The key and value cache for 128 requests of this size takes about 14 GB on top of the model's 16 GB. To fit a smaller GPU, lower `--max-num-seqs` and `--max-batch` together.

## Policies

| Policy | Batch and clock | Reacts to |
|---|---|---|
| `static` | Largest batch, default clock | Nothing |
| `power-limit` | Largest batch, clock throttled by the driver, with its power limit set to the cap | Power, inside the driver |
| `pid` | Moves along a ladder from smallest batch and lowest clock to largest and highest | Measured power |
| `lookup` | Cheapest setting that the power model says fits the cap and the latency target | Demand, queue and measured power |

Variants with one part of a controller switched off, such as `lookup-no-feedback`, are listed by `powersched compare --help`. The cap and the request rate can change during a run: `--cap 80%/50%@40/80%@80` lowers the cap after 40 seconds and raises it after 80, and the report gives the time until power is under the new cap.

## Results

### Power model on published H100 measurements

The ML.ENERGY Benchmark v3 measured vLLM on an H100 at a range of batch limits, across 15 pairs of model and task. Leaving out one batch size at a time and predicting its power from the others gives an rms error of **1.7%** over 84 held-out points:

| Model | rms error | Median error | Worst underestimate |
|---|---|---|---|
| **Interpolated grid (used here)** | **1.7%** | **1.0%** | **4.1%** |
| a + b log(1+n) + c n + d tokens/s | 2.0% | 1.3% | 5.6% |
| a + b log(1+n) + c n | 2.5% | 1.7% | 6.8% |
| a + b log(1+n) | 2.9% | 2.0% | 8.1% |

98.8% of the held-out points stay within the prediction plus the headroom that `lookup` keeps. Command: `uv run python scripts/check_published_curves.py`. The results for both GPUs in the data, H100 and B200, are in [results/published-curves.json](results/published-curves.json) and discussed in the [write-up](docs/writeup.md).

### Cost of the scheduler

Measured on a GitHub Actions runner (4 cores of an AMD EPYC 9V45, Python 3.12, commit `833833d`), against a local process that streams in vLLM's format:

| Measurement | Result |
|---|---|
| One `lookup` decision over 48 settings, made twice a second | 0.02 ms median, 0.8 ms at the 99th percentile |
| One `pid` decision | under 0.001 ms median |
| Reading 128 streams at 25 tokens per second each | 8 to 9% of one core |
| Most tokens read per second, over 128 streams | 98,000 to 123,000 in three runs |

Command: `uv run python scripts/measure_overhead.py`. Raw numbers: [results/overhead.json](results/overhead.json).

### Policies under a cap

`Qwen/Qwen3-8B` on vLLM 0.36.0, 4 requests per second for 120 seconds, 512 prompt and 256 output tokens on average, p95 target 10 seconds. Each row comes from one file in `results/runs/`, written by its command after `sudo .venv/bin/powersched run`. `lookup` reads the calibration.

| Cap | Policy | J/token | p95 latency (s) | Time over cap (%) | Tokens/s | GPU | Commit | Command |
|---|---|---|---|---|---|---|---|---|
| 50% | static (baseline) | | | | | | | `--policy static --cap 50%` |
| 50% | power-limit (baseline) | | | | | | | `--policy power-limit --cap 50%` |
| 50% | pid | | | | | | | `--policy pid --cap 50%` |
| 50% | lookup | | | | | | | `--policy lookup --cap 50%` |
| 65% | static (baseline) | | | | | | | `--policy static --cap 65%` |
| 65% | power-limit (baseline) | | | | | | | `--policy power-limit --cap 65%` |
| 65% | pid | | | | | | | `--policy pid --cap 65%` |
| 65% | lookup | | | | | | | `--policy lookup --cap 65%` |
| 80% | static (baseline) | | | | | | | `--policy static --cap 80%` |
| 80% | power-limit (baseline) | | | | | | | `--policy power-limit --cap 80%` |
| 80% | pid | | | | | | | `--policy pid --cap 80%` |
| 80% | lookup | | | | | | | `--policy lookup --cap 80%` |

How to read it:

- **Joules** come from the GPU's energy counter where it has one, and otherwise from the power samples. They cover the board, not the host.
- **Tokens** are output tokens as counted by the server.
- **Latency** runs from the moment a request was due to its last token, so it includes the queue.
- **A run ends** when the last request finishes. The time to drain the queue counts, so a policy cannot look cheap by falling behind.

`.venv/bin/powersched table results/runs` rebuilds the table and writes `summary.csv`. The [GPU runbook](docs/gpu-runbook.md) lists every measurement in order, with hardware and run times.

## Design

**The hard problem** has two halves. The power model must be accurate enough to choose a setting before trying it. The controller must hold the cap although its two knobs act at different speeds: a lower clock cuts power within milliseconds, while a smaller batch limit only takes effect as running requests finish.

**Limit requests in flight, not the engine.** vLLM batches whatever is in flight, so this sets the running batch without a patch. Changing vLLM's scheduler from inside was rejected, because it ties the project to one release.

**Check the cap at every batch size.** The queue can fill the batch before the next decision, and on some GPUs a smaller batch draws more power than a full one. `lookup` therefore accepts a setting only if it fits the cap at every batch up to its limit. Among those it takes the lowest power at the batch that the arrivals actually produce. This keeps bursts under the cap.

**Let the model's error set the headroom.** Every batch size in the calibration is predicted from the others. Twice that error is kept free under the cap. While measured power is still too high, the headroom widens. A fixed percentage was rejected, because it is too much for a good model and too little for a poor one.

**Interpolate, do not fit a formula.** Power is read off the measured grid, over the logarithm of the batch size. On published measurements this beat every formula tried.

**Step down first, then regulate.** The settings are coarse, so a pure PID controller can circle around the cap and spend much of its time just above it. Here, a reading over the cap moves down one step at once and blocks the step above for ten seconds.

**Read instantaneous power.** NVML's usual power call is a one-second average on recent GPUs, which hides short excursions. The instantaneous field is used where the GPU has it.

**Stay safe without readings.** If power readings stop or freeze, the controller holds the setting that draws the least until they return. A second process puts the GPU's settings back if the scheduler is killed.

The full account, with the choices that were rejected and the trade-offs, is in [docs/writeup.md](docs/writeup.md).

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

`uv run pytest -m gpu` runs the tests that need a GPU. Set `VLLM_URL` to include the one that serves through vLLM.

## Licence

The code is under the licence in [LICENSE](LICENSE). The published measurements come from the [ML.ENERGY Benchmark v3](https://huggingface.co/datasets/ml-energy/benchmark-v3) dataset (Apache-2.0). They are downloaded by the script, not stored here.
