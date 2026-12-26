import random

import pytest
from double import CLOCKS, grid, interval, power

from powersched.powermodel import Calibration, PowerModel


def test_recovers_a_known_curve_between_the_measured_points():
    model = PowerModel.fit(grid())
    assert model.exponent == 2.0
    for batch in (2, 8, 24, 48):
        for clock in (775, 1050, 1350):
            assert model.power(batch, clock) == pytest.approx(power(batch, clock), rel=0.01)
            assert model.interval(batch, clock) == pytest.approx(interval(batch, clock), rel=0.01)


def test_held_out_error_reports_the_measurement_noise():
    rng = random.Random(0)
    model = PowerModel.fit(grid(noise=lambda: rng.gauss(0, 5)))
    assert 3 < model.power_loo_rmse_w < 10
    assert model.power_loo_rmse_w > model.power_rmse_w


def test_running_batch_matches_the_demand():
    model = PowerModel.fit(grid())
    n = model.running_batch(1000, 64, CLOCKS[-1])
    assert n / interval(n, CLOCKS[-1]) == pytest.approx(1000, rel=0.01)
    assert model.running_batch(1e9, 64, CLOCKS[-1]) == 64
    assert model.running_batch(0, 64, CLOCKS[-1]) == pytest.approx(0, abs=1e-6)


def test_refuses_too_few_points():
    with pytest.raises(ValueError, match="at least 8"):
        PowerModel.fit(grid()[:5])


def test_calibration_survives_a_round_trip(tmp_path):
    points = grid()
    saved = Calibration(points, PowerModel.fit(points), {"gpu": "A100"})
    saved.save(tmp_path / "deep" / "calibration.json")
    assert Calibration.load(tmp_path / "deep" / "calibration.json") == saved
