# Holding a GPU power cap while serving a language model

## The question

Under a power cap, how should requests be batched and clocks set so that a p95 latency target is met with the fewest joules per token?

## Results so far

No GPU measurements are recorded yet. The commands that produce them are in the README.

## Trade-offs

- **One GPU and one server.** Models split across GPUs and caps shared by a rack are out of scope.
- **The driver reacts faster.** Its power limit works inside the GPU, while this controller decides twice a second. Prompt processing causes short peaks that only the driver can catch. Where the cap must never be crossed, set the driver limit as well.
- **`lookup` is cautious at light load.** It accepts a setting only if a full batch would fit under the cap, so it can run slower than a light load needs.
- **`lookup` needs a calibration** for each GPU, model and mix of request lengths. It refuses to run with one made for another GPU or model, or for lengths more than twice or less than half as long.
- **`pid` ignores latency.** It uses whatever power the cap allows, so it saves less energy at light load.
- **Clock locks are cleared.** NVML cannot report a clock lock that was already set, so one made before the run is not put back.
- **The workload is generated.** Arrivals are Poisson and prompts are random tokens, so prefix caching gives no benefit.
