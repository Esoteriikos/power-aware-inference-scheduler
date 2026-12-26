import dataclasses

import pytest
from double import CLOCKS, grid, power

from powersched.policies import (
    NAMES,
    Lookup,
    Observation,
    Pid,
    Setting,
    Static,
    batch_levels,
    make_policy,
)
from powersched.powermodel import PowerModel

MODEL = PowerModel.fit(grid())


def seen(**changes) -> Observation:
    base = Observation(
        power_w=150,
        cap_w=250,
        interval_s=0.5,
        queued=0,
        running=8,
        arrivals_per_s=4,
        output_mean=128,
        output_p95=200,
    )
    return dataclasses.replace(base, **changes)


def lookup(**kwargs) -> Lookup:
    return Lookup(64, CLOCKS, MODEL, **{"p95_target_s": 8.0, **kwargs})


def test_batch_levels():
    assert batch_levels(1) == [1]
    assert batch_levels(48) == [1, 2, 4, 8, 16, 32, 48]
    assert batch_levels(64)[-2:] == [32, 64]


def test_static_never_moves():
    p = Static(64, CLOCKS)
    assert p.start() == p.decide(seen(power_w=900)) == Setting(64, 1410)
    assert not p.driver_limit
    assert Static(64, CLOCKS, driver_limit=True).name == "power-limit"


def settle(pid: Pid, cap: float, steps: int, load: int = 64) -> list[float]:
    """Close the loop on the known curve with a full queue."""
    s, trace = pid.start(), []
    for _ in range(steps):
        watts = power(min(load, s.batch), s.clock)
        trace.append(watts)
        s = pid.decide(seen(power_w=watts, cap_w=cap))
    return trace


@pytest.mark.parametrize("cap", [180, 220, 260, 300])
def test_pid_settles_under_the_cap_and_uses_most_of_it(cap):
    tail = settle(Pid(64, CLOCKS), cap, 200)[-50:]
    assert sum(w > cap for w in tail) <= 5
    assert max(tail) > 0.8 * cap


def test_pid_does_not_wind_up_while_idle():
    pid = Pid(64, CLOCKS)
    settle(pid, 250, 1000, load=1)
    hot = settle_from(pid, 250, 20)
    assert hot[10] <= 250


def settle_from(pid: Pid, cap: float, steps: int) -> list[float]:
    s, trace = pid.ladder[pid._index], []
    for _ in range(steps):
        watts = power(s.batch, s.clock)
        trace.append(watts)
        s = pid.decide(seen(power_w=watts, cap_w=cap))
    return trace


def test_pid_lowers_the_clock_before_the_batch():
    ladder = Pid(64, CLOCKS).ladder
    assert ladder[-2] == Setting(64, CLOCKS[-2])
    assert [power(s.batch, s.clock) for s in ladder] == sorted(
        power(s.batch, s.clock) for s in ladder
    )


def test_lookup_checks_smaller_batches_too():
    """On some GPUs a half-full batch draws more than a full one."""
    points = [dataclasses.replace(p, watts=p.watts + (150 if p.batch == 8 else 0)) for p in grid()]
    model = PowerModel.fit(points)
    s = Lookup(64, CLOCKS, dataclasses.replace(model, power_error_w=0.0), 8.0).decide(
        seen(cap_w=260, queued=1000)
    )
    assert max(model.power(b, s.clock) for b in range(1, s.batch + 1)) <= 260


@pytest.mark.parametrize("cap", [180, 220, 260, 300, 400])
def test_lookup_is_safe_even_when_the_batch_fills(cap):
    p = lookup()
    for queued in (0, 10, 1000):
        s = p.decide(seen(cap_w=cap, queued=queued))
        assert power(s.batch, s.clock) <= cap


def test_lookup_matches_an_exhaustive_search_on_the_true_curve():
    p = lookup()
    chosen = p.decide(seen(cap_w=300))
    demand = 4 * 128

    def true_cost(s):
        return power(MODEL.running_batch(demand, s.batch, s.clock), s.clock)

    allowed = [
        s
        for s in p.settings
        if power(s.batch, s.clock) <= 300 * 0.97
        and demand <= 0.9 * MODEL.tokens_per_s(s.batch, s.clock)
        and p.latency(s, demand, 200) <= 8.0
    ]
    assert true_cost(chosen) == pytest.approx(min(map(true_cost, allowed)), abs=1.0)


def test_lookup_speeds_up_for_a_tight_latency_target():
    # At 4 requests/s the slowest clock needs about 4.4 s for 200 tokens, the fastest 3.8 s.
    relaxed = lookup(p95_target_s=20).decide(seen(cap_w=400))
    tight = lookup(p95_target_s=4.0).decide(seen(cap_w=400))
    assert tight.clock > relaxed.clock


def test_lookup_takes_the_fastest_safe_setting_when_it_cannot_keep_up():
    p = lookup()
    s = p.decide(seen(cap_w=250, arrivals_per_s=1000))
    safe = [x for x in p.settings if MODEL.power(x.batch, x.clock) <= 250 * 0.97]
    assert s == max(safe, key=lambda x: MODEL.tokens_per_s(x.batch, x.clock))


def test_lookup_falls_to_the_coolest_setting_when_nothing_fits():
    s = lookup().decide(seen(cap_w=50))
    assert s == Setting(1, CLOCKS[0])


def test_lookup_backs_off_when_the_model_is_too_low():
    """The real GPU draws 20% more than the model says."""
    p = lookup()
    s = p.start()
    trace = []
    for _ in range(100):
        watts = 1.2 * power(s.batch, s.clock)
        trace.append(watts)
        s = p.decide(seen(power_w=watts, cap_w=250, queued=1000))
    assert sum(w > 250 for w in trace[-50:]) <= 5


def test_lookup_keeps_more_headroom_for_a_worse_model():
    rough = dataclasses.replace(MODEL, power_error_w=30.0)
    s = Lookup(64, CLOCKS, rough, 8.0).decide(seen(cap_w=300, queued=1000))
    assert MODEL.power(s.batch, s.clock) <= 240


def test_lookup_refuses_to_extrapolate():
    with pytest.raises(ValueError, match="above the calibrated"):
        Lookup(128, CLOCKS, MODEL, 8.0)
    with pytest.raises(ValueError, match="outside the calibrated"):
        Lookup(64, [210], MODEL, 8.0)


# -- each part on its own: the same situation with the part on and off ---------


def variant(name: str, model=MODEL, target=8.0):
    return make_policy(name, 64, CLOCKS, model, target, margin=0.03)


def share_over(watts: list[float], cap: float) -> float:
    return sum(w > cap for w in watts) / len(watts)


def test_every_name_makes_a_policy_with_that_name():
    assert [variant(n).name for n in NAMES] == list(NAMES)
    with pytest.raises(ValueError, match="unknown policy"):
        variant("lookup-magic")
    with pytest.raises(ValueError, match="needs a calibration"):
        variant("lookup", model=None)


@pytest.mark.parametrize("cap", [180, 300])
def test_step_down_keeps_pid_from_hovering_above_the_cap(cap):
    with_part = settle(variant("pid"), cap, 200)[-100:]
    without = settle(variant("pid-no-step-down"), cap, 200)[-100:]
    assert share_over(with_part, cap) <= 0.1
    assert share_over(without, cap) >= 0.5


def test_checking_every_batch_protects_against_a_burst():
    """A tight target asks for a high clock at light load. Then the batch fills."""
    light = seen(cap_w=260, arrivals_per_s=1)
    with_part = variant("lookup", target=3.5).decide(light)
    without = variant("lookup-running-batch-only", target=3.5).decide(light)
    assert power(with_part.batch, with_part.clock) <= 260
    assert power(without.batch, without.clock) > 260


def test_model_error_sets_the_headroom():
    """Measurements that scatter by 20 W: the fixed 3% is too little."""
    rough = dataclasses.replace(MODEL, power_error_w=20.0)
    busy = seen(cap_w=320, queued=1000)
    with_part = variant("lookup", rough).decide(busy)
    without = variant("lookup-fixed-headroom", rough).decide(busy)
    assert MODEL.power(with_part.batch, with_part.clock) <= 320 - 40
    assert MODEL.power(without.batch, without.clock) > 320 - 40


def test_feedback_corrects_a_model_that_reads_low():
    def run(name):
        p = variant(name)
        s, trace = p.start(), []
        for _ in range(100):
            watts = 1.2 * power(s.batch, s.clock)
            trace.append(watts)
            s = p.decide(seen(power_w=watts, cap_w=250, queued=1000))
        return share_over(trace[-50:], 250)

    assert run("lookup") <= 0.1
    assert run("lookup-no-feedback") == 1.0


def test_driver_limit_variant_differs_only_in_asking_the_driver():
    plain, backed = variant("lookup"), variant("lookup-with-driver-limit")
    assert (plain.driver_limit, backed.driver_limit) == (False, True)
    assert plain.decide(seen()) == backed.decide(seen())
