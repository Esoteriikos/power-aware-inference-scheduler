"""The whole loop on the double: arrivals, admission, control, metrics."""

import asyncio
import contextlib

import pytest
from double import CLOCKS, Double, grid, interval, power, run_virtual

from powersched.calibrate import sweep
from powersched.metrics import summarize
from powersched.policies import Lookup, Pid, Setting, Static, make_policy
from powersched.powermodel import PowerModel
from powersched.sampler import PowerSampler
from powersched.serve import Scheduler, ServeConfig
from powersched.steps import Steps
from powersched.workload import Request, Workload, generate

MODEL = PowerModel.fit(grid())
LOAD = Workload(rate=6, duration_s=60, prompt_tokens=8, output_tokens=128)


async def sampling(sampler):
    while True:
        with contextlib.suppress(OSError):
            sampler.sample_once()
        await asyncio.sleep(sampler.period)


def serve(policy, cap, requests=None, gpu=None, target=8.0, load=LOAD):
    gpu = gpu or Double()

    async def go():
        sampler = PowerSampler(gpu, clock=asyncio.get_running_loop().time)
        task = asyncio.create_task(sampling(sampler))
        config = ServeConfig(Steps.of(cap), expected_output=128)
        todo = requests or generate(load)
        result = await Scheduler(gpu, gpu, sampler, policy, config).run(todo)
        task.cancel()
        return result, summarize(result, sampler, target, load.rate)

    return (*run_virtual(go()), gpu)


def test_every_request_is_served_in_full():
    result, summary, _ = serve(Static(64, CLOCKS), 1000)
    assert summary.completed == len(result.records) == len(generate(LOAD))
    assert all(r.tokens == r.request.output_tokens for r in result.records)
    assert summary.failed == 0
    assert summary.over_cap_share == 0


def test_known_energy_and_latency_for_one_request():
    n = 200
    _, s, _ = serve(Static(64, CLOCKS), 1000, [Request(0, 0.0, [1], n)])
    assert s.p95_latency_s == pytest.approx(n * interval(1, CLOCKS[-1]), rel=1e-6)
    assert s.joules_per_token == pytest.approx(power(1, 1410) * interval(1, 1410), rel=0.05)


def test_running_requests_never_exceed_the_batch_limit():
    burst = [Request(i, 0.0, [1], 50) for i in range(40)]
    result, _, gpu = serve(Static(8, CLOCKS), 1000, burst)
    assert gpu.peak_running == 8
    order = [r.request.id for r in sorted(result.records, key=lambda r: r.admitted)]
    assert order == list(range(40))


def test_latency_includes_time_in_the_queue():
    burst = [Request(i, 0.0, [1], 50) for i in range(2)]
    result, _, _ = serve(Static(1, CLOCKS), 1000, burst)
    first, second = result.records
    assert second.admitted == pytest.approx(first.finished)
    assert second.finished - second.arrived == pytest.approx(2 * (first.finished - first.arrived))


@pytest.mark.parametrize("cap", [200, 260])
def test_controllers_hold_a_cap_that_the_fixed_setting_breaks(cap):
    _, static, _ = serve(Static(64, CLOCKS), cap)
    _, pid, _ = serve(Pid(64, CLOCKS), cap)
    _, lookup, _ = serve(Lookup(64, CLOCKS, MODEL, 8.0), cap)
    assert static.over_cap_share > 0.5
    assert pid.over_cap_share < 0.1
    assert lookup.over_cap_share == 0


def test_lookup_uses_fewer_joules_than_the_fixed_setting_within_the_target():
    _, static, _ = serve(Static(64, CLOCKS), 400)
    _, lookup, _ = serve(Lookup(64, CLOCKS, MODEL, 8.0), 400)
    assert lookup.joules_per_token < 0.9 * static.joules_per_token
    assert lookup.p95_latency_s <= 8.0


def test_driver_limit_is_set_only_by_the_policy_that_asks():
    assert serve(Static(64, CLOCKS), 250)[2].limit is None
    assert serve(Static(64, CLOCKS, driver_limit=True), 250)[2].limit == 250


def test_one_failed_request_is_counted_and_the_rest_continue():
    gpu = Double()
    gpu.fail_requests = {3}
    result, s, _ = serve(Static(64, CLOCKS), 1000, gpu=gpu)
    assert (s.failed, s.completed) == (1, len(result.records) - 1)
    assert s.within_target < 1
    assert "closed the stream" in next(r.error for r in result.records if r.error)


def test_run_stops_when_no_request_completes():
    gpu = Double()
    gpu.fail_requests = {1}
    with pytest.raises(RuntimeError, match="no request completed: ConnectionError"):
        serve(Static(64, CLOCKS), 1000, [Request(0, 0.0, [1], 5)], gpu)


def test_a_failing_policy_stops_the_run():
    class Broken(Static):
        def decide(self, seen):
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        serve(Broken(64, CLOCKS), 250)


def test_decisions_are_recorded_with_what_they_saw():
    result, _, _ = serve(Lookup(64, CLOCKS, MODEL, 8.0), 260)
    d = result.decisions[10]
    assert d.power_w is not None
    assert Setting(d.batch, d.clock).clock in CLOCKS
    assert result.decisions[1].t - result.decisions[0].t == pytest.approx(0.5)


def test_calibration_sweep_recovers_the_curve():
    gpu = Double()

    async def go():
        sampler = PowerSampler(gpu, clock=asyncio.get_running_loop().time)
        task = asyncio.create_task(sampling(sampler))
        points = await sweep(
            gpu,
            gpu,
            sampler,
            LOAD,
            [(b, c) for b in (1, 8, 32) for c in (705, 1125, 1410)],
            seconds=5,
        )
        task.cancel()
        return points

    points = run_virtual(go())
    assert [(p.clock, p.batch) for p in points] == [
        (c, b) for c in (705, 1125, 1410) for b in (1, 8, 32)
    ]
    for p in points:
        assert p.watts == pytest.approx(power(p.batch, p.clock), rel=0.02)
        assert p.token_interval_s == pytest.approx(interval(p.batch, p.clock), rel=0.05)
    assert gpu.running == 0


def test_calibration_reports_an_engine_failure():
    gpu = Double()
    gpu.fail_requests = {2}

    async def go():
        sampler = PowerSampler(gpu, clock=asyncio.get_running_loop().time)
        await sweep(gpu, gpu, sampler, LOAD, [(4, 1410)])

    with pytest.raises(ConnectionError):
        run_virtual(go())


# -- changes during a run ------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "within"),
    [(lambda: Pid(64, CLOCKS), 6.0), (lambda: Lookup(64, CLOCKS, MODEL, 8.0), 0.2)],
)
def test_a_lower_cap_is_met_soon(policy, within):
    cap = Steps(((0, 340), (30, 200), (45, 340)))
    busy = Workload(rate=20, duration_s=60, prompt_tokens=8, output_tokens=128)
    result, s, _ = serve(policy(), cap, load=busy)
    down, up = s.responses
    assert (down.kind, down.at_s, down.value) == ("cap", 30, 200)
    assert down.settle_s <= within
    # PID has to try a setting to learn that it is too much.
    assert up.over_cap_j == 0 or s.policy == "pid"
    # The new cap is acted on when it arrives.
    assert any(d.t == pytest.approx(30) for d in result.decisions)


def test_a_driver_limit_follows_the_cap():
    gpu = Double()
    limits = []
    gpu.set_power_limit = limits.append
    cap = Steps(((0, 300), (10, 200), (20, 300)))
    serve(Static(64, CLOCKS, driver_limit=True), cap, gpu=gpu)
    assert limits == [300, 200, 300]


def test_a_burst_does_not_break_the_cap_under_lookup():
    load = Workload(rate=Steps(((0, 1), (20, 25), (40, 1))), duration_s=60, output_tokens=128)
    _, lookup, _ = serve(Lookup(64, CLOCKS, MODEL, 8.0), 240, load=load)
    _, static, _ = serve(Static(64, CLOCKS), 240, load=load)
    assert lookup.responses[0].over_cap_j == 0
    assert static.responses[0].over_cap_j > 0
    assert static.responses[0].settle_s is None


# -- power readings that stop or freeze ------------------------------------------


def raises() -> float:
    raise OSError("driver busy")


def run_with(disturb, policy, gpu, cap=260):
    async def go():
        sampler = PowerSampler(gpu, clock=asyncio.get_running_loop().time)
        tasks = [asyncio.create_task(sampling(sampler)), asyncio.create_task(disturb())]
        config = ServeConfig(Steps.of(cap), expected_output=128)
        try:
            result = await Scheduler(gpu, gpu, sampler, policy, config).run(generate(LOAD))
        finally:
            for t in tasks:
                t.cancel()
        return result, summarize(result, sampler, 8.0, LOAD.rate)

    return run_virtual(go())


@pytest.mark.parametrize(
    ("fault", "notice"), [(raises, 1.0), (lambda: 150.0, 5.0)], ids=["no reading", "frozen"]
)
@pytest.mark.parametrize("name", ["pid", "lookup"])
def test_unusable_readings_lead_to_the_safest_setting_and_back(name, fault, notice):
    gpu = Double()

    async def break_for_a_while():
        await asyncio.sleep(20)
        gpu.fault = fault
        await asyncio.sleep(15)
        gpu.fault = None

    policy = make_policy(name, 64, CLOCKS, MODEL, 8.0, 0.03)
    result, s = run_with(break_for_a_while, policy, gpu)
    coolest = policy.start()
    during = [d for d in result.decisions if 20 + notice + 1 <= d.t < 35]
    assert during
    assert all(d.blind for d in during)
    assert {Setting(d.batch, d.clock) for d in during} == {coolest}
    after = [d for d in result.decisions if d.t > 36]
    assert not any(d.blind for d in after)
    assert any(d.batch > coolest.batch for d in after)
    assert s.blind_s == pytest.approx(15 - notice, abs=1.1)


def test_a_run_ends_when_readings_do_not_come_back():
    gpu = Double()

    async def break_for_good():
        await asyncio.sleep(10)
        gpu.fault = raises

    with pytest.raises(RuntimeError, match="stopped: no power reading"):
        run_with(break_for_good, Pid(64, CLOCKS), gpu)
    assert gpu.running == 0


def test_an_idle_gpu_with_a_constant_reading_is_not_a_fault():
    gpu = Double()
    gpu.fault = lambda: 60.0
    # Long idle, then a request shorter than the time that counts as frozen.
    result, _, _ = serve(Pid(64, CLOCKS), 260, [Request(0, 20.0, [1], 128)], gpu)
    assert any(d.running for d in result.decisions)
    assert not any(d.blind for d in result.decisions)


def test_calibration_refuses_a_setting_with_missing_power():
    gpu = Double()

    async def go():
        sampler = PowerSampler(gpu, clock=asyncio.get_running_loop().time)
        task = asyncio.create_task(sampling(sampler))
        asyncio.get_running_loop().call_later(5, setattr, gpu, "fault", raises)
        try:
            await sweep(gpu, gpu, sampler, LOAD, [(4, 1410)])
        finally:
            task.cancel()

    with pytest.raises(RuntimeError, match="power readings stopped for"):
        run_virtual(go())
