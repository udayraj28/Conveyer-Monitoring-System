"""Object speed estimation from synthetic positions with known ground-truth velocity."""
from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from src.calibration.homography import Homography
from src.detection.tracker import TrackedObject, TrackState
from src.speed.object_speed import ObjectSpeedEstimator
from src.speed.velocity_estimator import fit_velocity

FPS = 30.0


def track(tid: int, cx: float, cy: float, state=TrackState.ACTIVE, confirmed=True) -> TrackedObject:
    return TrackedObject(tid, (cx - 5, cy - 5, cx + 5, cy + 5), 0.9, 0, "thing", state, 10, confirmed,
                         0.0, 0.0, 0, deque(maxlen=10))


def feed(est: ObjectSpeedEstimator, tid: int, vx: float, vy: float = 0.0, frames: int = 40,
         start=(100.0, 100.0), t0: float = 0.0):
    out = None
    for i in range(frames):
        t = t0 + i / FPS
        out = est.update([track(tid, start[0] + vx * (i / FPS), start[1] + vy * (i / FPS))], t)[tid]
    return out


@pytest.mark.parametrize("method", ["theil_sen", "ols"])
def test_constant_velocity_is_recovered(method):
    est = ObjectSpeedEstimator(1.0, 5, method, smoothing_alpha=1.0)
    s = feed(est, 1, vx=90.0, vy=-30.0)
    assert s.valid
    assert s.speed_px_s == pytest.approx(np.hypot(90, 30), rel=1e-6)
    assert s.vx_px_s == pytest.approx(90.0, rel=1e-6) and s.vy_px_s == pytest.approx(-30.0, rel=1e-6)
    assert s.direction == "right"


def test_direction_labels():
    for vx, vy, label in [(-80, 0, "left"), (0, 80, "down"), (0, -80, "up")]:
        est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0)
        assert feed(est, 1, vx, vy).direction == label


def test_theil_sen_resists_outlier_positions():
    est = ObjectSpeedEstimator(1.0, 5, "theil_sen", smoothing_alpha=1.0)
    out = None
    for i in range(30):
        x = 100 + 60 * i / FPS + (400 if i == 25 else 0)  # one wild box position
        out = est.update([track(1, x, 50)], i / FPS)[1]
    assert out.speed_px_s == pytest.approx(60.0, rel=0.05)


def test_not_enough_samples_is_invalid_not_zero():
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0)
    s = feed(est, 1, 90.0, frames=3)
    assert not s.valid and s.speed_px_s is None and s.reason == "too_few_samples"


def test_unconfirmed_track_has_no_speed():
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0)
    out = None
    for i in range(20):
        out = est.update([track(1, 100 + 3 * i, 50, confirmed=False)], i / FPS)[1]
    assert not out.valid and out.reason == "unconfirmed_track"


def test_lost_track_is_never_extrapolated():
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0)
    feed(est, 1, 90.0, frames=20)
    s = est.update([track(1, 500, 100, state=TrackState.LOST)], 1.0)[1]
    assert not s.valid and s.reason == "track_lost"


def test_stale_history_is_discarded_after_gap():
    est = ObjectSpeedEstimator(1.0, 5, stale_seconds=0.5, smoothing_alpha=1.0)
    feed(est, 1, 90.0, frames=20)                      # t = 0 .. 0.63
    # track reappears 3 s later at a very different place: must NOT yield a huge fake speed
    s = est.update([track(1, 900, 100)], 3.6)[1]
    assert not s.valid and s.n_samples == 1


def test_stationary_object_reports_zero_with_stationary_direction():
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0, stationary_px_s=5.0)
    s = feed(est, 1, 0.0)
    assert s.valid and s.speed_px_s == pytest.approx(0.0, abs=1e-9) and s.direction == "stationary"


def test_smoothing_blends_estimates():
    est = ObjectSpeedEstimator(1.0, 5, "ols", smoothing_alpha=0.5)
    feed(est, 1, 100.0, frames=30)
    # speed changes abruptly; the smoothed value must lie between old and new regimes
    s = None
    for i in range(30, 36):
        x = 100 + 100 * (29 / FPS) + 300 * ((i - 29) / FPS)
        s = est.update([track(1, x, 100)], i / FPS)[1]
    assert 100.0 < s.speed_px_s < 300.0


def test_metres_per_second_with_calibration():
    # 100 px = 1 m horizontally -> 0.01 m/px; object moves 90 px/s => 0.9 m/s
    hom = Homography([(0, 0), (100, 0), (100, 50), (0, 50)], [(0, 0), (1, 0), (1, 0.5), (0, 0.5)])
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0, homography=hom)
    s = feed(est, 1, 90.0)
    assert s.speed_m_s == pytest.approx(0.9, rel=1e-6) and s.speed_px_s == pytest.approx(90.0, rel=1e-6)
    assert est.update([track(2, 0, 0)], 5.0)[2].speed_m_s is None   # no value without data


def test_uncalibrated_has_no_metric_speed():
    est = ObjectSpeedEstimator(1.0, 5, smoothing_alpha=1.0)
    assert feed(est, 1, 90.0).speed_m_s is None


def test_fit_velocity_edge_cases():
    assert fit_velocity(np.array([1.0]), np.array([0.0]), np.array([0.0])) is None
    assert fit_velocity(np.array([1.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])) is None
    with pytest.raises(ValueError):
        fit_velocity(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]), "magic")
