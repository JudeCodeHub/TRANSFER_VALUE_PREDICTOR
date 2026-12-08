import numpy as np
import pytest

from tvp.uncertainty import ConformalInterval


def test_conformal_interval_calibration_and_bounds(tmp_path) -> None:
    interval = ConformalInterval(coverage=0.8).calibrate(
        np.array([10, 20, 30, 40, 50]), np.array([9, 18, 32, 36, 55])
    )
    output = interval.predict_interval(np.array([-10, 20, 100]))
    assert (output["lower"] <= output["prediction"]).all()
    assert (output["prediction"] <= output["upper"]).all()
    assert interval.coverage_score(np.array([10, 20, 30]), np.array([10, 20, 30])) >= 0
    assert interval.mean_width(np.array([10, 20])) >= 0
    assert interval.save(tmp_path / "interval.json").exists()


def test_interval_requires_calibration() -> None:
    interval = ConformalInterval()
    with pytest.raises(RuntimeError):
        interval.predict_interval(np.array([1]))
    with pytest.raises(ValueError):
        ConformalInterval(1.0)
