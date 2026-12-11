"""Robust 2-D velocity estimation from timestamped positions."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import theilslopes

METHODS = ("theil_sen", "ols")


@dataclass(frozen=True)
class VelocityFit:
    """Result of fitting ``position = p0 + v * t`` independently on x and y."""
    vx: float
    vy: float
    n: int
    span_s: float
    rmse: float          # RMS residual of the fitted lines, in position units

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


def fit_velocity(timestamps: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 method: str = "theil_sen") -> VelocityFit | None:
    """Fit a constant-velocity model to positions over time.

    ``theil_sen`` takes the median of all pairwise slopes, so a few mis-detected
    box positions (jitter, ID-switch glitches) barely move the estimate; ``ols`` is
    ordinary least squares. Returns ``None`` if fewer than 2 distinct timestamps.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    t = np.asarray(timestamps, dtype=float)
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if not (len(t) == len(x) == len(y)):
        raise ValueError("timestamps, xs and ys must have the same length")
    if len(t) < 2 or np.ptp(t) <= 0 or len(np.unique(t)) < 2:
        return None
    t0 = t - t[0]  # numerically better conditioned

    if method == "ols":
        vx, ix = np.polyfit(t0, x, 1)
        vy, iy = np.polyfit(t0, y, 1)
    else:
        vx, ix = theilslopes(x, t0)[:2]
        vy, iy = theilslopes(y, t0)[:2]
    residuals = np.concatenate([x - (vx * t0 + ix), y - (vy * t0 + iy)])
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return VelocityFit(float(vx), float(vy), int(len(t)), float(np.ptp(t)), rmse)


def direction_label(vx: float, vy: float, speed: float, stationary_below: float) -> str:
    """Coarse image-space direction: right/left/down/up (dominant axis) or ``stationary``.

    Image convention: x grows to the right, y grows *downwards*.
    """
    if speed < stationary_below:
        return "stationary"
    if abs(vx) >= abs(vy):
        return "right" if vx > 0 else "left"
    return "down" if vy > 0 else "up"
