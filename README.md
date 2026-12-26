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
- **`calibrate`** measures power and token rate at each batch size and clock, then fits the power model. It writes `results/calibration.json` and prints the fit's held-out error.
- **`compare`** serves the same requests with every policy at every cap. It writes one JSON file per run to `results/runs/`, prints the table below, and lists each case where a controller did worse than a fixed setting.

Changing clocks and power limits needs root. Without it, `--no-clock-control` with `--policies static,pid,lookup` works on batch size alone. The power limit and clock are put back when the program exits.

A cap is in watts, or a share of the GPU's default limit. The key and value cache for 128 requests of this size takes about 14 GB on top of the model's 16 GB. On a smaller GPU, lower `--max-num-seqs` and `--max-batch` together.

## Policies

| Policy | Batch and clock | Reacts to |
|---|---|---|
| `static` | Largest batch, default clock | Nothing |
| `power-limit` | Largest batch, clock throttled by the driver, with its power limit set to the cap | Power, inside the driver |
| `pid` | Moves along a ladder from smallest batch and lowest clock to largest and highest | Measured power |
| `lookup` | Cheapest setting that the fitted model says fits the cap and the latency target | Demand, queue and measured power |

## Results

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

`sudo .venv/bin/powersched table results/runs` rebuilds the table and writes `summary.csv`.

## Design

**The hard problem** has two halves. The power model must be accurate enough to choose a setting before trying it. The controller must hold the cap although its two knobs act at different speeds: a lower clock cuts power within milliseconds, while a smaller batch limit only takes effect as running requests finish.

**Limit requests in flight, not the engine.** vLLM batches whatever is in flight, so this sets the running batch without a patch. Changing vLLM's scheduler from inside was rejected, because it ties the project to one release.

**Check the cap against a full batch.** The queue can fill the batch before the next decision. `lookup` therefore accepts a setting only if its power at the full batch limit fits. Among those it takes the lowest power at the batch that the arrivals actually produce. This keeps bursts under the cap, and gives up some speed when load is light.

**Let the model's error set the headroom.** Every calibration point is predicted by a fit that did not see it. Twice that error is kept free under the cap. While measured power is still too high, the headroom widens. A fixed percentage was rejected, because it is too much for a good fit and too little for a poor one.

**Fit the shape of the clock curve.** Power rises faster than the clock once voltage rises with it, and that point differs between GPUs. The exponent is chosen from the data.

**Step down first, then regulate.** The settings are coarse, so a pure PID controller can circle around the cap and spend much of its time just above it. Here, a reading over the cap moves down one step at once and blocks the step above for ten seconds.

**Read instantaneous power.** NVML's usual power call is a one-second average on recent GPUs, which hides short excursions. The instantaneous field is used where the GPU has it.

## Limits

- **One GPU and one server.** Models split across GPUs and caps shared by a rack are out of scope.
- **The driver reacts faster.** Its power limit works inside the GPU, while this controller decides twice a second. Prompt processing causes short peaks that only the driver can catch. Where the cap must never be crossed, set the driver limit as well.
- **`lookup` needs a calibration** for each GPU, model and mix of request lengths. It refuses to run with one made for another GPU or model, or for lengths more than twice or less than half as long.
- **`pid` ignores latency.** It uses whatever power the cap allows, so it saves less energy at light load.
- **Clock locks are cleared.** NVML cannot report a clock lock that was already set, so one made before the run is not put back.
- **The workload is generated.** Arrivals are Poisson and prompts are random tokens, so prefix caching gives no benefit.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

`uv run pytest -m gpu` runs the tests that need a GPU. Set `VLLM_URL` to include the one that serves through vLLM.
