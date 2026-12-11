"""YOLO object detector wrapper (Ultralytics).

Only the classes the loaded weights were trained on can be detected. The default
``yolo11n.pt`` is trained on COCO (80 classes) which has **no cardboard-box class**;
use ``allowed_class_ids`` to restrict the output, or point ``model_path`` at custom
weights trained for your objects. This module never relabels or invents classes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class DetectorError(RuntimeError):
    """Raised when model weights cannot be found or loaded."""


@dataclass(frozen=True)
class Detection:
    """One detected object. ``track_id`` is set only by the tracker."""
    bbox: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)


def resolve_device(requested: str) -> str:
    """Map ``auto`` to ``cuda:0`` when CUDA is available, else ``cpu``.

    An explicit CUDA request on a machine without CUDA falls back to CPU with a warning.
    """
    import torch

    requested = requested.lower()
    cuda_ok = torch.cuda.is_available()
    if requested == "auto":
        return "cuda:0" if cuda_ok else "cpu"
    if requested.startswith("cuda") and not cuda_ok:
        logger.warning("Device '%s' requested but CUDA is not available; falling back to CPU.", requested)
        return "cpu"
    return "cuda:0" if requested == "cuda" else requested


class Detector:
    """Loads YOLO weights and exposes inference settings that can be changed at run time."""

    def __init__(self, model_path: Path | str, device: str = "auto", confidence: float = 0.35,
                 iou: float = 0.5, imgsz: int = 640,
                 allowed_class_ids: Sequence[int] | None = None) -> None:
        from ultralytics import YOLO  # imported lazily: heavy, and not needed by unit tests

        self.model_path = Path(model_path)
        self.device = resolve_device(device)
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        self.allowed_class_ids: list[int] | None = (
            list(allowed_class_ids) if allowed_class_ids is not None else None)

        weights = self._locate_weights(self.model_path)
        try:
            self.model = YOLO(str(weights))
        except Exception as exc:  # ultralytics raises many exception types
            raise DetectorError(f"Could not load model weights '{weights}': {exc}") from exc
        names = self.model.names
        self.class_names: dict[int, str] = dict(names) if isinstance(names, dict) else dict(enumerate(names))
        if self.allowed_class_ids is not None:
            unknown = [c for c in self.allowed_class_ids if c not in self.class_names]
            if unknown:
                raise DetectorError(f"allowed_class_ids {unknown} do not exist in this model "
                                    f"(valid ids: 0..{max(self.class_names)})")
        logger.info("Loaded %s on %s (%d classes)", weights, self.device, len(self.class_names))

    @staticmethod
    def _locate_weights(path: Path) -> Path:
        """Use ``path`` if it exists; auto-download only official Ultralytics asset names."""
        if path.is_file():
            return path
        official = path.name.startswith(("yolo11", "yolov8", "yolo12")) and path.suffix == ".pt"
        if not official:
            raise DetectorError(f"Model weights not found: {path}. Put your custom .pt file there or "
                                "fix 'model_path' in config.yaml.")
        try:
            from ultralytics.utils.downloads import attempt_download_asset
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading %s to %s ...", path.name, path.parent)
            downloaded = Path(attempt_download_asset(str(path)))
        except Exception as exc:
            raise DetectorError(f"Weights {path} are missing and automatic download failed: {exc}. "
                                "Download yolo11n.pt manually into models/.") from exc
        if not downloaded.is_file():
            raise DetectorError(f"Automatic download of {path.name} did not produce {path}.")
        return downloaded

    def inference_kwargs(self, apply_class_filter: bool = True) -> dict[str, Any]:
        """Keyword arguments shared by ``predict`` and ``track`` calls.

        ``apply_class_filter=False`` makes the model report every class it knows (the tracker
        uses this so objects outside ``allowed_class_ids`` can still be masked out of the belt ROI).
        """
        return {"conf": self.confidence, "iou": self.iou, "imgsz": self.imgsz, "device": self.device,
                "classes": self.allowed_class_ids if apply_class_filter else None, "verbose": False}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run plain detection (no tracking) on one BGR frame."""
        results = self.model.predict(frame, **self.inference_kwargs())
        return self.parse_results(results[0]) if results else []

    def parse_results(self, result: Any) -> list[Detection]:
        """Convert an Ultralytics ``Results`` object into :class:`Detection` objects.

        Handles empty results and results without track IDs.
        """
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        return [
            Detection(tuple(float(v) for v in box), float(c), int(k),  # type: ignore[arg-type]
                      self.class_names.get(int(k), str(int(k))),
                      int(i) if i is not None else None)
            for box, c, k, i in zip(xyxy, conf, cls, ids)
        ]
