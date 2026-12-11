"""Lucas-Kanade optical flow restricted to the belt ROI.

Per frame pair: take feature points inside the ROI (minus object boxes), track them
with pyramidal LK, discard bad tracks (LK failure, high error, forward-backward
inconsistency, implausibly long vectors, statistical outliers), and report the median
displacement along the configured belt direction. If too few trustworthy features
remain the result is *invalid* - it is never turned into a zero displacement.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

from src.belt.roi_manager import BeltROI, Box
from src.calibration.homography import Homography
from src.config_loader import OpticalFlowConfig

logger = logging.getLogger(__name__)

_EMPTY = np.zeros((0, 2), dtype=np.float32)


@dataclass
class FlowResult:
    """Outcome of one frame-pair measurement."""
    valid: bool
    reason: str                         # "ok" or why the measurement is invalid
    displacement_px: float | None = None        # median shift along belt direction (px / frame pair)
    displacement_world: float | None = None     # same, in world units (calibrated only)
    lateral_px: float | None = None             # median shift perpendicular to belt direction
    n_tracked: int = 0                  # points LK followed successfully
    n_inliers: int = 0
    confidence: float = 0.0             # 0..1: inlier ratio x feature-count sufficiency
    points_prev: np.ndarray = field(default_factory=lambda: _EMPTY)   # inlier points, previous frame
    points_curr: np.ndarray = field(default_factory=lambda: _EMPTY)   # inlier points, current frame
    rejected_curr: np.ndarray = field(default_factory=lambda: _EMPTY)


class BeltOpticalFlow:
    """Stateful optical-flow tracker; call :meth:`update` once per frame, in order."""

    def __init__(self, roi: BeltROI, direction: tuple[float, float], params: OpticalFlowConfig,
                 homography: Homography | None = None) -> None:
        d = np.asarray(direction, dtype=np.float64)
        norm = np.linalg.norm(d)
        if norm < 1e-9:
            raise ValueError("belt direction must be a non-zero vector")
        self.roi, self.params, self.homography = roi, params, homography
        self.direction = d / norm
        self._perp = np.array([-self.direction[1], self.direction[0]])
        self._world_dir = (homography.world_direction(roi.centroid, self.direction)
                           if homography is not None else None)
        self._criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        self.reset()

    def reset(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._points: np.ndarray = _EMPTY.reshape(-1, 1, 2)
        self._frames_since_init = 0

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray, exclusion_boxes: Iterable[Box] = ()) -> FlowResult:
        """Measure belt displacement between the previous and this frame."""
        p = self.params
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.shape != (self.roi.height, self.roi.width):
            raise ValueError(f"frame size {gray.shape[::-1]} does not match ROI frame size "
                             f"{(self.roi.width, self.roi.height)}")
        mask = self.roi.mask(exclusion_boxes, p.object_mask_margin_px)

        if self._prev_gray is not None and len(self._points) > 0:
            result, survivors = self._track(gray, mask)
        else:
            result, survivors = FlowResult(False, "no_features_to_track"), _EMPTY.reshape(-1, 1, 2)

        self._frames_since_init += 1
        if len(survivors) < p.reinit_min_points or self._frames_since_init >= p.reinit_interval_frames:
            fresh = cv2.goodFeaturesToTrack(
                gray, maxCorners=p.max_corners, qualityLevel=p.quality_level,
                minDistance=p.min_distance, blockSize=p.block_size, mask=mask)
            if fresh is not None and len(fresh) >= len(survivors):
                survivors = fresh.astype(np.float32)
                self._frames_since_init = 0
            elif fresh is None and len(survivors) == 0 and not result.valid:
                result.reason = "low_texture_no_features"   # nothing trackable in the ROI at all
        self._points = survivors.reshape(-1, 1, 2).astype(np.float32)
        self._prev_gray = gray
        return result

    # ------------------------------------------------------------------
    def _track(self, gray: np.ndarray, mask: np.ndarray) -> tuple[FlowResult, np.ndarray]:
        p = self.params
        prev_pts = self._points
        win = (p.win_size, p.win_size)
        nxt, status, err = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, prev_pts, None,
                                                    winSize=win, maxLevel=p.max_level,
                                                    criteria=self._criteria)
        ok = (status.ravel() == 1) & (err.ravel() < p.max_lk_error) & np.isfinite(nxt).all(axis=2).ravel()
        if p.fb_max_error_px > 0 and ok.any():
            back, bstat, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, nxt, None, winSize=win,
                                                      maxLevel=p.max_level, criteria=self._criteria)
            fb = np.linalg.norm(back.reshape(-1, 2) - prev_pts.reshape(-1, 2), axis=1)
            ok &= (bstat.ravel() == 1) & (fb < p.fb_max_error_px)

        p0 = prev_pts.reshape(-1, 2)[ok]
        p1 = nxt.reshape(-1, 2)[ok]
        # keep only points that are still on usable belt (inside ROI, not on an object)
        h, w = mask.shape
        xi, yi = np.round(p1[:, 0]).astype(int), np.round(p1[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        on_belt = np.zeros(len(p1), dtype=bool)
        on_belt[inside] = mask[yi[inside], xi[inside]] > 0
        p0, p1 = p0[on_belt], p1[on_belt]
        n_tracked = len(p1)

        disp = p1 - p0
        plausible = np.linalg.norm(disp, axis=1) <= p.max_displacement_px
        p0, p1, disp = p0[plausible], p1[plausible], disp[plausible]

        if len(disp) < p.min_valid_features:
            return (FlowResult(False, "too_few_features", n_tracked=n_tracked, n_inliers=len(disp)),
                    p1.reshape(-1, 1, 2).astype(np.float32))

        # Outlier rejection around the median vector (robust scale = 1.4826 * MAD).
        median = np.median(disp, axis=0)
        dist = np.linalg.norm(disp - median, axis=1)
        scale = 1.4826 * np.median(dist)
        tol = max(p.outlier_mad_k * scale, p.outlier_min_tolerance_px)
        inl = dist <= tol
        p0i, p1i, di = p0[inl], p1[inl], disp[inl]
        rejected = p1[~inl]
        survivors = p1i.reshape(-1, 1, 2).astype(np.float32)

        ratio = len(di) / max(n_tracked, 1)
        if len(di) < p.min_valid_features:
            return (FlowResult(False, "too_few_features", n_tracked=n_tracked, n_inliers=len(di),
                               rejected_curr=rejected.astype(np.float32)), survivors)
        if ratio < p.min_inlier_ratio:
            return (FlowResult(False, "low_inlier_ratio", n_tracked=n_tracked, n_inliers=len(di),
                               rejected_curr=rejected.astype(np.float32)), survivors)

        along = di @ self.direction
        lateral = di @ self._perp
        world_disp: float | None = None
        if self.homography is not None and self._world_dir is not None:
            dw = self.homography.image_to_world(p1i) - self.homography.image_to_world(p0i)
            world_disp = float(np.median(dw @ self._world_dir))
        confidence = float(ratio * min(1.0, len(di) / (2.0 * p.min_valid_features)))
        result = FlowResult(True, "ok", float(np.median(along)), world_disp, float(np.median(lateral)),
                            n_tracked, len(di), confidence, p0i.astype(np.float32),
                            p1i.astype(np.float32), rejected.astype(np.float32))
        return result, survivors
