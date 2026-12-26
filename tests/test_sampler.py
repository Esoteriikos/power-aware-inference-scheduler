import time

import pytest

from powersched.sampler import PowerSampler


class Meter:
    def __init__(self, watts):
        self.watts = iter(watts)

    def read_power(self):
        return next(self.watts)


def sampled(watts, period=0.1):
    now = [0.0]
    s = PowerSampler(Meter(watts), clock=lambda: now[0])
    for i in range(len(watts)):
        now[0] = i * period
        s.sample_once()
    return s


def test_energy_of_constant_power():
    assert sampled([200.0] * 11).energy_j(0.0, 1.0) == pytest.approx(200.0)


def test_energy_covers_the_whole_window_between_samples():
    assert sampled([100.0] * 10, period=1.0).energy_j(0.5, 7.5) == pytest.approx(700.0)


def test_time_over_counts_only_samples_above_the_cap():
    s = sampled([100, 300, 300, 100, 250, 100], period=1.0)
    assert s.time_over(250, 0.0, 5.0) == pytest.approx(2.0)


def test_empty_window_is_none():
    s = sampled([100.0])
    assert s.energy_j(5, 6) is None
    assert s.mean_power(5, 6) is None


def test_thread_samples_near_the_requested_rate():
    with PowerSampler(Meter([1.0] * 10_000), hz=50) as s:
        t0 = time.monotonic()
        time.sleep(0.5)
        t1 = time.monotonic()
    s.raise_if_failed()
    # An upper bound only: a busy machine can always run slower.
    assert 1 <= len(s.window(t0, t1)) <= 50 * (t1 - t0) + 2


def test_a_failed_read_is_raised_not_hidden():
    s = PowerSampler(Meter([1.0]), hz=1000)
    s.start()
    s._thread.join(timeout=10)
    with pytest.raises(RuntimeError, match="power sampling stopped"):
        s.raise_if_failed()
