import dataclasses
import random

import pytest
from double import CLOCKS, grid, interval, power

from powersched.powermodel import Calibration, PowerModel


def test_exact_at_measured_points_and_close_between_them():
    model = PowerModel.fit(grid())
    for clock in CLOCKS:
        assert model.power(16, clock) == pytest.approx(power(16, clock))
        assert model.interval(16, clock) == pytest.approx(interval(16, clock))
        for batch in (3, 12, 24, 48):
            assert model.power(batch, clock) == pytest.approx(power(batch, clock), rel=0.01)
            assert model.interval(batch, clock) == pytest.approx(interval(batch, clock), rel=0.01)


def test_error_grows_with_measurement_noise():
    rng = random.Random(0)
    clean = PowerModel.fit(grid())
    noisy = PowerModel.fit(grid(noise=lambda: rng.gauss(0, 10)))
    assert clean.power_error_w < 3
    assert 7 < noisy.power_error_w < 20
    assert noisy.power_error_max_w > noisy.power_error_w


def test_worst_power_looks_below_the_limit():
    points = [dataclasses.replace(p, watts=500.0) if p.batch == 4 else p for p in grid()]
    model = PowerModel.fit(points)
    assert model.worst_power(64, CLOCKS[-1]) == 500
    assert model.worst_power(2, CLOCKS[-1]) == pytest.approx(power(2, CLOCKS[-1]))


def test_running_batch_matches_the_demand():
    model = PowerModel.fit(grid())
    n = model.running_batch(1000, 64, CLOCKS[-1])
    assert n / interval(n, CLOCKS[-1]) == pytest.approx(1000, rel=0.01)
    assert model.running_batch(1e9, 64, CLOCKS[-1]) == 64
    assert model.running_batch(0, 64, CLOCKS[-1]) == pytest.approx(0, abs=1e-6)


def test_refuses_an_incomplete_grid():
    with pytest.raises(ValueError, match="at least 3 batch sizes"):
        PowerModel.fit(grid(batches=(1, 2)))
    with pytest.raises(ValueError, match="no measurement for clock and batch"):
        PowerModel.fit(grid()[:-1])


def test_calibration_survives_a_round_trip(tmp_path):
    points = grid()
    saved = Calibration(points, PowerModel.fit(points), {"gpu": "A100"})
    saved.save(tmp_path / "deep" / "calibration.json")
    assert Calibration.load(tmp_path / "deep" / "calibration.json") == saved
