"""Detector adapters for the evaluation scripts.

An adapter hides the choice of detector behind a single
``run(sample, seed=None) -> List[DetectedObject]`` interface, so the
calibration, evaluation and latency scripts never special-case the
detector backbone.

Two backends are provided:

* ``RealDetectorAdapter`` wraps :class:`detectors.ObjectDetector` and
  accepts ``ssd300``, ``yolov8n`` to ``yolov8l`` (and their ``-seg``
  variants), ``faster_rcnn`` and ``mask_rcnn``.  Heavyweight; downloads
  weights on first use.
* ``GTBoxDetectorAdapter`` returns the annotated boxes as detections
  (detector name ``gt_boxes``).  The threshold calibration runs on it.

A detector that cannot be built or loaded raises; no adapter ever
substitutes annotated boxes for a detector's output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from detectors import DetectedObject, ObjectDetector


@dataclass
class GTBoxDetectorAdapter:
    """Adapter that returns the annotated boxes as detections.

    Each box is rounded to whole pixels; degenerate boxes are skipped.
    The output does not depend on ``seed``, which is accepted for the
    common adapter interface.

    Parameters
    ----------
    confidence
        Confidence value to attach to every emitted detection.  Defaults
        to ``0.99`` (the annotation is, by construction, "correct").
    """

    confidence: float = 0.99

    def name(self) -> str:
        return "gt_boxes"

    def run(self, sample, seed: Optional[int] = None) -> List[DetectedObject]:
        detections: List[DetectedObject] = []
        gt_objects = getattr(sample, "gt_objects", None) or []
        for idx, obj in enumerate(gt_objects, start=1):
            bbox = obj.get("bbox_2d")
            if bbox is None or len(bbox) != 4:
                continue
            x_min, y_min, x_max, y_max = (float(v) for v in bbox)
            x_min_i = int(round(x_min))
            y_min_i = int(round(y_min))
            x_max_i = int(round(x_max))
            y_max_i = int(round(y_max))
            if x_max_i <= x_min_i or y_max_i <= y_min_i:
                continue
            detections.append(
                DetectedObject(
                    class_name=str(obj.get("class_name", "object")),
                    confidence=float(self.confidence),
                    bbox=(x_min_i, y_min_i, x_max_i, y_max_i),
                    centroid_x=0.5 * (x_min_i + x_max_i),
                    centroid_y=0.5 * (y_min_i + y_max_i),
                    width=int(x_max_i - x_min_i),
                    height=int(y_max_i - y_min_i),
                    object_id=idx,
                )
            )
        return detections


class RealDetectorAdapter:
    """Adapter over the evaluation's detection front end.

    The model weights are not loaded until :meth:`run` is invoked for the
    first time, so constructing an adapter costs nothing.
    """

    def __init__(self, model_name: str, confidence_threshold: float = 0.5,
                 device: str = "auto"):
        self.cli_model_name = model_name
        self.model_name = _canonical_model_name(model_name)
        self.confidence_threshold = confidence_threshold
        self.device = device
        self._module = None

    def name(self) -> str:
        # The long-form name, so JSON outputs align with the command line.
        return self.cli_model_name

    def _ensure_module(self):
        if self._module is None:
            self._module = ObjectDetector(
                model_name=self.model_name,
                confidence_threshold=self.confidence_threshold,
                device=self.device,
            )
        return self._module

    def run(self, sample, seed: Optional[int] = None) -> List[DetectedObject]:
        module = self._ensure_module()
        rgb = getattr(sample, "rgb", None)
        if rgb is None:
            raise ValueError("sample must expose an `rgb` attribute.")
        return module.detect(rgb)


# The detector accepts ``yolov8{n,s,m,l}``, ``fasterrcnn``, ``maskrcnn`` and
# ``ssd``, while the experiment scripts and the paper use the longer forms
# ``ssd300``, ``faster_rcnn`` and ``mask_rcnn``.  Translating here keeps both
# spellings valid and keeps the JSON outputs aligned with the command line.
_MODEL_NAME_ALIASES: dict = {
    "ssd300": "ssd",
    "faster_rcnn": "fasterrcnn",
    "fasterrcnn": "fasterrcnn",
    "mask_rcnn": "maskrcnn",
    "maskrcnn": "maskrcnn",
    "ssd": "ssd",
}


def _canonical_model_name(name: str) -> str:
    name_lower = (name or "").strip().lower()
    return _MODEL_NAME_ALIASES.get(name_lower, name_lower)


def make_detector_adapter(
    name: str,
    confidence_threshold: float = 0.5,
):
    """Construct the detector adapter named ``name``.

    Parameters
    ----------
    name
        ``gt_boxes`` (also ``gt``, ``gtbox``, ``ground_truth``) for the
        annotated boxes; ``ssd300``, ``yolov8n`` and the other YOLOv8
        sizes, ``faster_rcnn`` or ``mask_rcnn`` for a real model.  The
        long-form names are translated to the detector's short forms
        (``ssd``, ``fasterrcnn``, ``maskrcnn``).  An unsupported name
        raises ``ValueError`` when the model is first loaded.
    confidence_threshold
        Forwarded to :class:`RealDetectorAdapter`.
    """
    name_lower = (name or "").strip().lower()
    if name_lower in ("gt", "gt_boxes", "gtbox", "ground_truth"):
        return GTBoxDetectorAdapter()
    # The long-form name is kept for ``name()``; the adapter resolves the
    # detector's short form internally.
    return RealDetectorAdapter(
        name_lower,
        confidence_threshold=confidence_threshold,
    )


__all__ = [
    "CachedDetectorAdapter",
    "cache_path",
    "GTBoxDetectorAdapter",
    "RealDetectorAdapter",
    "make_detector_adapter",
]
