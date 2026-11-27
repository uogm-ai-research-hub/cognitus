"""Detection front end of the evaluation: a frame of pixels in, a list of boxes out.

This is the only stage of the evaluation that runs a neural network, and it is
deliberately thin.  Nothing downstream depends on which detector produced a
box, so the module's whole job is to normalise the off-the-shelf detectors
onto one small record type.

YOLOv8 (and its instance-segmentation variant, e.g. ``yolov8s-seg``) runs
through ``ultralytics``; Faster R-CNN, Mask R-CNN and SSD300 run through
``torchvision``.  The segmentation variants also return, for every object, the
pixels it covers (its instance mask), which the depth stage reads instead of
the whole box.  All of them are used with their published COCO weights and are
not fine-tuned, so the detections carry whatever error those models make on
indoor scenes; that is the input the relation layer is measured on.

The geometric descriptors attached to every detection (width, height and
centroid) are computed once here so that no later stage has to recompute
them, and are the quantities the image-plane predicates read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class DetectedObject:
    """One detection, with the geometry the reasoning stage needs.

    The box is stored in pixel coordinates as ``(x_min, y_min, x_max, y_max)``
    with the origin at the top-left of the image, so ``y`` grows downward and
    ``y_max`` is the *bottom* edge of the object as it appears on screen.  The
    contact predicate depends on that convention.
    """

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    centroid_x: float
    centroid_y: float
    width: int
    height: int
    object_id: int = 0
    # Full-image boolean mask of the object's pixels, from a segmentation
    # detector; None for box-only detectors.
    mask: Optional[np.ndarray] = None

    @property
    def x_min(self) -> int:
        return self.bbox[0]

    @property
    def y_min(self) -> int:
        return self.bbox[1]

    @property
    def x_max(self) -> int:
        return self.bbox[2]

    @property
    def y_max(self) -> int:
        return self.bbox[3]

    @property
    def area(self) -> int:
        return self.width * self.height

    def __repr__(self) -> str:
        return (f"DetectedObject(id={self.object_id}, "
                f"class='{self.class_name}', conf={self.confidence:.2f}, "
                f"centroid=({self.centroid_x:.1f}, {self.centroid_y:.1f}), "
                f"size={self.width}x{self.height})")


def make_object(class_name: str, confidence: float, x_min: int, y_min: int,
                x_max: int, y_max: int, object_id: int,
                mask: Optional[np.ndarray] = None) -> DetectedObject:
    """Attach the derived geometry to a raw box.

    Centroids are kept as floats and extents as integers: the centroid feeds
    the directional comparisons, where sub-pixel precision costs nothing, while
    the extents index into the depth frame and must be whole pixels.
    """
    return DetectedObject(
        class_name=class_name,
        confidence=float(confidence),
        bbox=(int(x_min), int(y_min), int(x_max), int(y_max)),
        centroid_x=(x_min + x_max) / 2.0,
        centroid_y=(y_min + y_max) / 2.0,
        width=int(x_max - x_min),
        height=int(y_max - y_min),
        object_id=object_id,
        mask=mask,
    )


_YOLO_PREFIX = "yolov8"
_TORCHVISION_MODELS = ("fasterrcnn", "maskrcnn", "ssd")


class ObjectDetector:
    """Wraps a COCO-pretrained detector behind a single call.

    Weights are loaded lazily, on the first :meth:`detect`, so that
    constructing a detector in a test costs nothing.
    """

    def __init__(self, model_name: str = "yolov8n",
                 confidence_threshold: float = 0.5,
                 device: str = "auto"):
        if not (model_name.startswith(_YOLO_PREFIX)
                or model_name in _TORCHVISION_MODELS):
            raise ValueError(
                f"Unsupported detector {model_name!r}. Supported: "
                f"yolov8n/s/m/l (and -seg), fasterrcnn, maskrcnn, ssd."
            )
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.device = self._resolve_device(device)
        self.model = None
        self._model_type: Optional[str] = None
        self._coco_names: Optional[List[str]] = None
        self.last_inference_time = 0.0

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        if self.model_name.startswith(_YOLO_PREFIX):
            from ultralytics import YOLO
            self.model = YOLO(f"{self.model_name}.pt")
            self._model_type = "yolo"
            return
        import torch  # noqa: F401  (imported for its side effect on threads)
        if self.model_name == "maskrcnn":
            from torchvision.models.detection import (
                MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
            )
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            model = maskrcnn_resnet50_fpn(weights=weights)
        elif self.model_name == "fasterrcnn":
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn,
            )
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn(weights=weights)
        else:
            from torchvision.models.detection import (
                SSD300_VGG16_Weights, ssd300_vgg16,
            )
            weights = SSD300_VGG16_Weights.DEFAULT
            model = ssd300_vgg16(weights=weights)
        model.to(self.device)
        model.eval()
        self.model = model
        self._model_type = "torchvision"
        self._coco_names = weights.meta["categories"]

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """Detect objects in one RGB frame."""
        self._ensure_model()
        started = time.perf_counter()
        if self._model_type == "yolo":
            objects = self._detect_yolo(frame)
        else:
            objects = self._detect_torchvision(frame)
        self.last_inference_time = (time.perf_counter() - started) * 1000.0
        return objects

    def _detect_yolo(self, frame: np.ndarray) -> List[DetectedObject]:
        # ``ultralytics`` reads a NumPy image as BGR, the OpenCV convention, and
        # flips it to RGB internally; the frames here are RGB, so they are handed
        # over in BGR order.  Passed as RGB, they would reach the network with
        # red and blue swapped.
        bgr = np.ascontiguousarray(frame[..., ::-1])
        # ``retina_masks`` returns segmentation masks at the input resolution.
        results = self.model(bgr, conf=self.confidence_threshold,
                             verbose=False, retina_masks=True)
        objects: List[DetectedObject] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            masks = result.masks.data.cpu().numpy() > 0.5 if result.masks is not None else None
            for idx, box in enumerate(boxes):
                x_min, y_min, x_max, y_max = (
                    box.xyxy[0].cpu().numpy().astype(int))
                objects.append(make_object(
                    result.names[int(box.cls[0].cpu().numpy())],
                    float(box.conf[0].cpu().numpy()),
                    x_min, y_min, x_max, y_max, idx,
                    mask=masks[idx] if masks is not None else None,
                ))
        return objects

    def _detect_torchvision(self, frame: np.ndarray) -> List[DetectedObject]:
        import torch
        import torchvision.transforms.functional as F

        tensor = F.to_tensor(frame).to(self.device)
        with torch.no_grad():
            predictions = self.model([tensor])
        pred = predictions[0]

        objects: List[DetectedObject] = []
        names = self._coco_names or []
        # The identifier is the index in the model's own output, before the
        # confidence filter, so a detection keeps the same id whatever
        # threshold it is read at.
        for idx in range(len(pred["boxes"])):
            confidence = float(pred["scores"][idx].cpu().numpy())
            if confidence < self.confidence_threshold:
                continue
            x_min, y_min, x_max, y_max = (
                pred["boxes"][idx].cpu().numpy().astype(int))
            class_id = int(pred["labels"][idx].cpu().numpy())
            class_name = (names[class_id] if class_id < len(names)
                          else f"class_{class_id}")
            mask = (pred["masks"][idx, 0].cpu().numpy() > 0.5) if "masks" in pred else None
            objects.append(make_object(class_name, confidence,
                                       x_min, y_min, x_max, y_max, idx, mask=mask))
        return objects

    def model_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_type": self._model_type,
            "confidence_threshold": self.confidence_threshold,
            "device": self.device,
        }


__all__ = ["DetectedObject", "ObjectDetector", "make_object"]
