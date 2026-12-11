"""Runtime and evaluation metrics.

``FpsMeter`` measures processing throughput. The ``*_error`` helpers compare the
system's output with ground truth *that you supply* (e.g. a manual count or a
known belt speed); they never produce numbers on their own.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Sequence


class FpsMeter:
    """Rolling processing-FPS estimate based on wall-clock time."""

    def __init__(self, window: int = 30) -> None:
        self._stamps: deque[float] = deque(maxlen=window + 1)

    def tick(self) -> float:
        """Register one processed frame and return the current FPS (0.0 until 2 ticks)."""
        self._stamps.append(time.perf_counter())
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._stamps) < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        self._stamps.clear()


def counting_error(predicted: int, ground_truth: int) -> dict[str, float]:
    """Absolute and relative counting error versus a manual count."""
    if ground_truth < 0 or predicted < 0:
        raise ValueError("counts must be non-negative")
    absolute = abs(predicted - ground_truth)
    relative = absolute / ground_truth if ground_truth > 0 else float("nan")
    return {"signed_error": float(predicted - ground_truth), "absolute_error": float(absolute),
            "relative_error": relative}


def speed_error(measured: Sequence[float], reference: float) -> dict[str, float]:
    """Mean/median absolute error and bias of speed samples versus a known reference speed."""
    values = [float(v) for v in measured]
    if not values:
        raise ValueError("no measurements supplied")
    if reference == 0:
        raise ValueError("reference speed must be non-zero for relative error")
    errors = [v - reference for v in values]
    abs_errors = sorted(abs(e) for e in errors)
    mid = len(abs_errors) // 2
    median = abs_errors[mid] if len(abs_errors) % 2 else 0.5 * (abs_errors[mid - 1] + abs_errors[mid])
    return {"n": float(len(values)), "bias": sum(errors) / len(errors),
            "mean_abs_error": sum(abs_errors) / len(abs_errors), "median_abs_error": median,
            "mean_abs_percent_error": 100.0 * sum(abs_errors) / len(abs_errors) / abs(reference)}
