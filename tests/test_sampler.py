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


def test_segments_cover_the_window_without_gaps():
    s = sampled([100, 300, 200], period=1.0)
    assert s.segments(0.5, 2.5) == [(0.5, 1.5, 300), (2.0, 0.5, 200)]


def test_empty_window_is_none():
    s = sampled([100.0])
    assert s.energy_j(5, 6) is None
    assert s.mean_power(5, 6) is None


def test_thread_samples_near_the_requested_rate():
    with PowerSampler(Meter([1.0] * 10_000), hz=50) as s:
        t0 = time.monotonic()
        time.sleep(0.5)
        t1 = time.monotonic()
    assert s.last_error is None
    # An upper bound only: a busy machine can always run slower.
    assert 1 <= len(s.window(t0, t1)) <= 50 * (t1 - t0) + 2


def test_sampling_goes_on_after_a_failed_read():
    class Flaky:
        reads = 0

        def read_power(self):
            self.reads += 1
            if self.reads == 2:
                raise OSError("driver busy")
            return 100.0

    meter = Flaky()
    with PowerSampler(meter, hz=200) as s:
        deadline = time.monotonic() + 10
        while meter.reads < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert isinstance(s.last_error, OSError)
    assert len(s.window(0, float("inf"))) >= 2


def test_age_and_unchanged_time():
    s = sampled([100, 100, 200, 200, 200], period=1.0)
    assert s.age(6.0) == pytest.approx(2.0)
    assert s.unchanged_for(6.0) == pytest.approx(4.0)
    assert s.longest_gap(0.0, 7.0) == pytest.approx(3.0)
