"""Belt region of interest: where belt motion may be measured."""
from __future__ import annotations

import logging
from typing import Iterable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]


class ROIError(ValueError):
    """Raised for degenerate or out-of-frame ROI definitions."""


class BeltROI:
    """Polygon ROI with per-frame exclusion of object bounding boxes.

    Belt features are only ever taken from inside this polygon and never from inside
    (padded) object boxes, so a moving object cannot be mistaken for belt texture.
    """

    def __init__(self, polygon_px: Sequence[Sequence[float]], frame_width: int, frame_height: int
                 ) -> None:
        poly = np.asarray(polygon_px, dtype=np.float32)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise ROIError("ROI polygon needs at least 3 (x, y) points")
        if not np.all(np.isfinite(poly)):
            raise ROIError("ROI polygon contains NaN or infinite values")
        clipped = poly.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0, frame_width - 1)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, frame_height - 1)
        if not np.allclose(clipped, poly):
            logger.warning("ROI polygon extends outside the %dx%d frame and was clipped.",
                           frame_width, frame_height)
        if cv2.contourArea(clipped) < 100:
            raise ROIError("ROI polygon area is under 100 px^2 after clipping to the frame")
        self.polygon = clipped
        self.width, self.height = frame_width, frame_height
        self._base_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        cv2.fillPoly(self._base_mask, [np.round(clipped).astype(np.int32)], 255)
        self.area_px = int(np.count_nonzero(self._base_mask))
        m = cv2.moments(clipped)
        self.centroid = ((m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else tuple(clipped.mean(axis=0)))

    def mask(self, exclusion_boxes: Iterable[Box] = (), margin_px: int = 0) -> np.ndarray:
        """Return a uint8 mask (255 = usable belt pixel) with object boxes removed."""
        mask = self._base_mask.copy()
        for x1, y1, x2, y2 in exclusion_boxes:
            xa = max(int(np.floor(x1)) - margin_px, 0)
            ya = max(int(np.floor(y1)) - margin_px, 0)
            xb = min(int(np.ceil(x2)) + margin_px, self.width)
            yb = min(int(np.ceil(y2)) + margin_px, self.height)
            if xb > xa and yb > ya:
                mask[ya:yb, xa:xb] = 0
        return mask

    def usable_fraction(self, mask: np.ndarray) -> float:
        """Fraction of the ROI left after excluding objects."""
        return float(np.count_nonzero(mask)) / max(self.area_px, 1)
