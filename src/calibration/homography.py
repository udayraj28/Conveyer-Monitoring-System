"""Planar homography calibration: image pixels -> conveyor-plane coordinates.

A homography maps points on ONE plane (the belt surface) between the image and the
real world. It is exact only for points that lie on that plane. Positions of things
*above* the plane (e.g. the centre of a tall box's bounding box) are not on the plane;
their image position is displaced by parallax, so converted speeds of such objects
are approximate - biased by roughly the ratio of object height to camera height for
a camera looking down obliquely. Belt-texture features lie on the plane, so belt speed
is the more trustworthy physical measurement. There is no default pixel/metre ratio:
without valid reference points no calibration exists.
"""
from __future__ import annotations

import itertools
import logging
from typing import Sequence

import cv2
import numpy as np

from src.speed.velocity_estimator import VelocityFit, fit_velocity

logger = logging.getLogger(__name__)

_COLLINEAR_TOL = 1e-3         # normalised triangle area below which 3 points count as collinear
_MAX_REPROJ_RATIO = 0.05      # reprojection RMSE allowed as a fraction of world-point extent


class CalibrationError(ValueError):
    """Raised when calibration points are invalid or degenerate."""


class Homography:
    """Planar homography between image pixels and world (conveyor-plane) coordinates.

    Args:
        image_points: >= 4 ``(x, y)`` pixel coordinates of reference markers.
        world_points: the same markers in conveyor-plane coordinates (e.g. metres),
            in the same order.
    """

    def __init__(self, image_points: Sequence[Sequence[float]],
                 world_points: Sequence[Sequence[float]]) -> None:
        img = self._as_points(image_points, "image_points")
        wld = self._as_points(world_points, "world_points")
        if len(img) != len(wld):
            raise CalibrationError(f"image_points ({len(img)}) and world_points ({len(wld)}) "
                                   "must have the same number of points")
        if len(img) < 4:
            raise CalibrationError(f"at least 4 point pairs are required (got {len(img)})")
        self._check_geometry(img, "image_points")
        self._check_geometry(wld, "world_points")
        if len(img) == 4:
            self._check_same_winding(img, wld)

        matrix, _ = cv2.findHomography(img, wld, method=0)  # least squares over all pairs
        if matrix is None or not np.all(np.isfinite(matrix)):
            raise CalibrationError("cv2.findHomography failed to produce a valid matrix")
        matrix = matrix / matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else matrix
        if abs(np.linalg.det(matrix)) < 1e-12:
            raise CalibrationError("computed homography is singular")
        denom = (np.hstack([img, np.ones((len(img), 1))]) @ matrix.T)[:, 2]
        if not (np.all(denom > 0) or np.all(denom < 0)):
            raise CalibrationError("reference points straddle the horizon line of the homography "
                                   "(inconsistent point order or wrong correspondences)")

        self.image_points, self.world_points = img, wld
        self.matrix: np.ndarray = matrix
        self._inverse = np.linalg.inv(matrix)
        err = np.linalg.norm(self.image_to_world(img) - wld, axis=1)
        self.reprojection_rmse = float(np.sqrt(np.mean(err ** 2)))
        extent = float(np.linalg.norm(np.ptp(wld, axis=0)))
        if self.reprojection_rmse > _MAX_REPROJ_RATIO * extent:
            raise CalibrationError(
                f"reference points are inconsistent with a single plane: reprojection RMSE "
                f"{self.reprojection_rmse:.4g} exceeds {_MAX_REPROJ_RATIO:.0%} of the world extent")

    # -- transforms ---------------------------------------------------------
    def image_to_world(self, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Map ``(N, 2)`` (or a single ``(2,)``) pixel points to world coordinates."""
        return self._apply(self.matrix, points)

    def world_to_image(self, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Inverse mapping, world -> pixels."""
        return self._apply(self._inverse, points)

    def world_direction(self, origin_px: Sequence[float], direction_px: Sequence[float],
                        step_px: float = 10.0) -> np.ndarray:
        """Unit world-plane direction corresponding to an image direction at ``origin_px``.

        Perspective makes this position dependent, so it is evaluated locally.
        """
        d = np.asarray(direction_px, dtype=float)
        d = d / np.linalg.norm(d)
        o = np.asarray(origin_px, dtype=float)
        a, b = self.image_to_world(np.stack([o - d * step_px / 2, o + d * step_px / 2]))
        vec = b - a
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            raise CalibrationError("image direction collapses to a point in the world plane")
        return vec / norm

    def physical_velocity(self, timestamps: np.ndarray, pixel_points: np.ndarray,
                          method: str = "theil_sen") -> VelocityFit | None:
        """Velocity in world units/second from timestamped *pixel* positions.

        Positions are transformed to the plane first, then a line is fitted, so
        perspective foreshortening is handled correctly (unlike a single px->m ratio).
        """
        pts = np.asarray(pixel_points, dtype=float).reshape(-1, 2)
        world = self.image_to_world(pts)
        return fit_velocity(np.asarray(timestamps, dtype=float), world[:, 0], world[:, 1], method)

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _apply(matrix: np.ndarray, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(points, dtype=np.float64)
        single = arr.ndim == 1
        arr = arr.reshape(-1, 2)
        homog = np.hstack([arr, np.ones((len(arr), 1))]) @ matrix.T
        out = homog[:, :2] / homog[:, 2:3]
        return out[0] if single else out

    @staticmethod
    def _as_points(points: Sequence[Sequence[float]], name: str) -> np.ndarray:
        try:
            arr = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"{name} must be numeric (x, y) pairs") from exc
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise CalibrationError(f"{name} must have shape (N, 2), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise CalibrationError(f"{name} contains NaN or infinite values")
        return arr

    @staticmethod
    def _check_geometry(pts: np.ndarray, name: str) -> None:
        diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
        if diag <= 0:
            raise CalibrationError(f"{name} are all identical")
        for i, j in itertools.combinations(range(len(pts)), 2):
            if np.linalg.norm(pts[i] - pts[j]) < 1e-9 * max(diag, 1.0):
                raise CalibrationError(f"{name} contains duplicate points (#{i} and #{j})")
        if len(pts) == 4:  # every triple must span a real triangle
            for tri in itertools.combinations(range(4), 3):
                a, b, c = pts[list(tri)]
                area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if area2 / diag ** 2 < _COLLINEAR_TOL:
                    raise CalibrationError(f"{name}: points {tri} are (nearly) collinear")
        else:
            hull = cv2.convexHull(pts.astype(np.float32))
            if cv2.contourArea(hull) / diag ** 2 < _COLLINEAR_TOL:
                raise CalibrationError(f"{name} are (nearly) collinear")

    @staticmethod
    def _check_same_winding(img: np.ndarray, wld: np.ndarray) -> None:
        """For 4 points, the quadrilaterals must be convex in the given order in both spaces."""
        def signs(p: np.ndarray) -> set[float]:
            out = set()
            for k in range(4):
                a, b, c = p[k], p[(k + 1) % 4], p[(k + 2) % 4]
                out.add(float(np.sign((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))))
            return out
        if len(signs(img)) != 1 or len(signs(wld)) != 1:
            raise CalibrationError("the 4 points must be listed in order around the quadrilateral "
                                   "(no crossing edges) in BOTH image and world coordinates")
