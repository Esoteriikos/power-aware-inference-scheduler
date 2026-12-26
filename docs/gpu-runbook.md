# GPU runbook

The commands that produce every GPU measurement, in order. Each writes its raw numbers to `results/`. Times are estimates from the settings, not measurements.

## Machine

- Linux with one NVIDIA GPU of at least 40 GB, for `Qwen/Qwen3-8B` with 128 requests in flight. An A100, H100, L40S or A6000 fits.
- **Admin rights.** Setting the power limit and the clock needs root on nearly every machine, hence `sudo` below. Rented containers often do not allow it even as root. `sudo .venv/bin/powersched info` followed by step 2 shows whether it works.
- Nothing else running on the GPU. The power readings cover the whole board.
- A clean checkout of `main`. Note `git rev-parse --short HEAD` for the README's commit column.

All steps together take about four hours.

## 0. Set up (15 minutes, mostly the model download)

```bash
uv sync --extra vllm
uv run vllm serve Qwen/Qwen3-8B --max-num-seqs 128 --max-model-len 4096
```

Leave vLLM running and use a second terminal for the rest.

```bash
.venv/bin/powersched info
```

If a run is ever interrupted in a way that leaves the GPU limited, `sudo .venv/bin/powersched reset` unlocks the clock and sets the board's default power limit.

## 1. Hardware tests (2 minutes)

```bash
sudo VLLM_URL=http://127.0.0.1:8000 .venv/bin/python -m pytest -m gpu
```

Checks power readings, the sampling rate, sampled energy against the GPU's counter, the clock cap, and one run through vLLM. Go on only if all pass.

## 2. Calibrate (10 minutes)

```bash
sudo .venv/bin/powersched calibrate
```

48 settings: 8 batch sizes at 6 clocks. Writes `results/calibration.json`, which steps 3 to 7 read.

## 3. Check the model at settings it did not see (6 minutes)

```bash
sudo .venv/bin/powersched validate
```

Measures 6 batch sizes between the calibrated ones and repeats 4 calibrated ones, at 3 clocks. Writes `results/validation.json`. Fills "Power model on this GPU" in `docs/writeup.md`.

The model is good enough if at least 95% of the held-out settings are within the headroom. If the repeated settings are off by as much as the held-out ones, the board was still warming up: run steps 2 and 3 again.

## 4. Policies at three caps (90 minutes)

```bash
sudo .venv/bin/powersched compare --caps 50%,65%,80% --repeats 3
```

Joules per token, p95 latency and time over the cap for all four policies. Writes `results/runs/` and `results/runs/summary.csv`. Fills all 12 rows of the README's results table, one per cap and policy. Each README row is the run with seed 1, which is what the row's own command produces. All three seeds go in the write-up, to show the spread. The command also lists every case where a controller is worse than a baseline, which belongs in `docs/writeup.md`.

## 5. Load steps, with each part switched off in turn (70 minutes)

```bash
sudo .venv/bin/powersched compare --caps 65% --rate 2/8@40/2@80 --repeats 3 --out results/load-steps --policies static,power-limit,pid,pid-no-step-down,lookup,lookup-running-batch-only,lookup-fixed-headroom,lookup-no-feedback,lookup-with-driver-limit
```

The rate rises from 2 to 8 requests per second after 40 seconds and falls back after 80. Fills "Load steps" and "What each part contributes" in `docs/writeup.md`.

## 6. Cap steps (40 minutes)

```bash
sudo .venv/bin/powersched compare --caps 80%/50%@40/80%@80 --repeats 3 --out results/cap-steps --policies static,power-limit,pid,lookup,lookup-with-driver-limit
```

The cap drops from 80% to 50% after 40 seconds and returns after 80. The second table printed gives the time until power stays under the new cap. Fills "Cap steps" in `docs/writeup.md`.

## 7. Faults (7 minutes)

```bash
sudo .venv/bin/python scripts/fault_runs.py
```

Stops a run with SIGTERM and with SIGKILL, and makes power readings fail, hang and freeze. Each case checks that the GPU's settings come back or that the controller holds its safest setting and recovers. Writes `results/faults.json` and exits with 1 if a case fails. Fills "Faults" in `docs/writeup.md`.

## 8. Record

```bash
sudo chown -R "$USER" results
git checkout -b docs/gpu-results
git add results
```

Fill the README rows and the write-up's tables from the files, with the GPU name and the commit.

## Without a GPU

These two run anywhere and are already recorded:

```bash
uv run python scripts/check_published_curves.py
uv run python scripts/measure_overhead.py
```

The first downloads published H100 and B200 measurements and tests the power model on them (1 minute). The second times the scheduler itself (1 minute), and the recorded run is from GitHub Actions, workflow `overhead`.
