"""Homography calibration on synthetic reference points."""
from __future__ import annotations

import numpy as np
import pytest

from src.calibration.homography import CalibrationError, Homography

IMG = [(0, 0), (100, 0), (100, 50), (0, 50)]
WLD = [(0, 0), (1.0, 0), (1.0, 0.5), (0, 0.5)]          # 0.01 m per pixel


def test_known_points_convert_exactly():
    h = Homography(IMG, WLD)
    assert h.image_to_world((50, 25)) == pytest.approx([0.5, 0.25])
    assert h.image_to_world(np.array(IMG)) == pytest.approx(np.array(WLD), abs=1e-9)
    assert h.reprojection_rmse < 1e-9


def test_round_trip_world_to_image():
    h = Homography(IMG, WLD)
    pts = np.array([[10.0, 5.0], [77.0, 40.0]])
    assert h.world_to_image(h.image_to_world(pts)) == pytest.approx(pts)


def test_perspective_homography_is_recovered():
    """Generate 'image' corners from a known perspective map; interior points must match it."""
    true_h = np.array([[1.2, 0.1, 30.0], [0.05, 0.9, 20.0], [0.0004, 0.0008, 1.0]])
    world = np.array([(0, 0), (2.0, 0), (2.0, 1.0), (0, 1.0), (1.0, 0.5)])
    homog = np.hstack([world, np.ones((5, 1))]) @ true_h.T
    image = homog[:, :2] / homog[:, 2:3]
    h = Homography(image, world)                          # 5 pairs: least squares
    probe_world = np.array([[0.3, 0.7], [1.7, 0.2]])
    ph = np.hstack([probe_world, np.ones((2, 1))]) @ true_h.T
    probe_img = ph[:, :2] / ph[:, 2:3]
    assert h.image_to_world(probe_img) == pytest.approx(probe_world, abs=1e-6)


def test_velocity_from_transformed_coordinates():
    h = Homography(IMG, WLD)
    t = np.linspace(0, 1, 11)
    px = np.stack([10 + 80 * t, np.full_like(t, 20.0)], axis=1)     # 80 px/s -> 0.8 m/s
    fit = h.physical_velocity(t, px)
    assert fit.vx == pytest.approx(0.8) and fit.vy == pytest.approx(0.0, abs=1e-9)


def test_perspective_velocity_differs_from_naive_scale():
    """Under perspective, equal pixel steps are unequal metre steps: no single px->m ratio exists."""
    true_h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.002, 1.0]])
    world = np.array([(0, 0), (1.0, 0), (1.0, 1.0), (0, 1.0)])
    homog = np.hstack([world, np.ones((4, 1))]) @ np.linalg.inv(true_h).T
    image = homog[:, :2] / homog[:, 2:3]
    h = Homography(image, world)
    a, b = h.image_to_world([[0.0, 0.1], [0.5, 0.1]])
    c, d = h.image_to_world([[0.0, 0.9], [0.5, 0.9]])
    assert abs((b - a)[0]) != pytest.approx(abs((d - c)[0]), rel=1e-3)


@pytest.mark.parametrize("img, wld, text", [
    (IMG[:3], WLD[:3], "at least 4"),
    (IMG, WLD[:3], "same number"),
    ([(0, 0), (1, 1), (2, 2), (3, 3)], WLD, "collinear"),
    ([(0, 0), (0, 0), (100, 50), (0, 50)], WLD, "duplicate"),
    ([(0, 0), (np.nan, 0), (100, 50), (0, 50)], WLD, "NaN"),
    ([(0, 0), (100, 50), (100, 0), (0, 50)], WLD, "order"),            # bow-tie ordering
    ([[0, 0, 0]] * 4, WLD, "shape"),
])
def test_invalid_calibration_is_rejected(img, wld, text):
    with pytest.raises(CalibrationError, match=text):
        Homography(img, wld)


def test_world_direction_is_unit_and_aligned():
    h = Homography(IMG, WLD)
    d = h.world_direction((50, 25), (1, 0))
    assert d == pytest.approx([1.0, 0.0])
