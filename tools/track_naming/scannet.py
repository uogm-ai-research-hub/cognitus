"""ScanNet v2 scenes as they are distributed, read for the oracle tracks of E1
(``papers/05-hierarchical-object-naming``).

Checked against the official repository github.com/ScanNet/ScanNet (master, read 2026-11-15) and the ScanNet paper
(Dai et al., CVPR 2017, arXiv 1702.04405):

* ``<scene>.aggregation.json`` (README, "Data Organization"): ``segGroups``, each with ``id``, ``objectId``,
  ``segments`` and ``label`` (the annotator's raw category).  The over-segmentation
  ``<scene>_vh_clean_2.0.010000.segs.json`` maps mesh vertices to those segments; it serves 3D masks, so the 2D oracle
  tracks do not read it;
* the 2D projection ``<scene>_2d-instance-filt.zip`` (README: "filtered 2d projections of aggregated annotation
  instances as 8-bit pngs"), one image per frame named ``<frame>.png`` with the frame index unpadded, rendered at the colour camera's size
  (``AnnotationTools/ProjectAnnotations/Visualizer.cpp``: the render target is ``m_colorWidth x m_colorHeight``, the
  files ``std::to_string(frame) + ".png"``).  An instance image's value is the aggregation's ``objectId + 1``, 0 for
  no object (``Visualizer.cpp``: ``objectId + 1``; ``AnnotationTools/Filter2dAnnotations/Filter2dAnnotations.cpp``:
  ``objectIdsToLabel[a.first + 1]``).  The folder inside the zip is taken as ``instance-filt`` (the name the
  distributed archives use; the projection tool itself writes ``instance/``, so it is a parameter of :class:`Scene`).
  An instance's category comes from the aggregation, so the label projection is not read;
* the label file ``scannetv2-labels.combined.tsv`` (distributed with the data, not in the repository; its header read
  from the copy in github.com/facebookresearch/votenet, ``scannet/meta_data``): ``id``, ``raw_category``,
  ``category``, ``count``, ``nyu40id``, ``eigen13id``, ``nyuClass``, ``nyu40class``, ``eigen13class``,
  ``ModelNet40``, ``ModelNet10``, ``ShapeNetCore55``, ``synsetoffset``, ``wnsynsetid``, ``wnsynsetkey``,
  ``mpcat40``, ``mpcat40index``, lines ending in CR LF.  ``BenchmarkScripts/util.py`` maps ``raw_category`` to
  ``nyu40id``; ScanNet200 uses the ``id`` column (``BenchmarkScripts/ScanNet200/utils.py``);
* colour and depth were captured at 30 Hz, depth at 640 x 480 and colour at 1296 x 968 (ScanNet paper, Section 3):
  a frame's time is its index over 30 Hz (:func:`stamp`).

**The truth of an instance.**  ScanNet gives a WordNet key per category, chosen by its authors; on the label file it
differs for common words from the sense the detector's reviewed vocabulary gives the same word ("books" is
``book.n.11``, a "cup" ``mug.n.04``, an "office chair" ``swivel_chair.n.01``; counted 2026-11-15), so the same word
said by the robot and by the annotator would count as wrong.  The truth is therefore the sense of the annotator's own
word (``raw_category``, else ``category``) where the detector's vocabulary has a trusted sense for it (LVIS or
reviewed: the robot would say that word for that thing), and ScanNet's ``wnsynsetkey`` otherwise
(:func:`truth`); ``scannet_senses`` takes ScanNet's keys alone, for the sensitivity of the yardstick.

**Oracle tracks.**  Each ground-truth instance is one track (E1 measures the naming decision alone).  A detection
goes to the instance its mask overlaps best when their intersection over union reaches ``min_iou`` (0.5, the
PASCAL VOC / AP50 criterion); one instance may take several detections in a frame, since the detector's per-class
suppression can leave two boxes with different labels on one object and both are evidence about it
(:func:`match_instances`).  Detection masks come as polygons (the product's ``SceneObject.contour``: x0, y0, x1, y1
... in pixels) or as COCO run-length encodings, plain or compressed (:func:`decode_mask`).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cognitus_spatial.track_naming import Tree

FPS = 30.0                  # ScanNet's RGB-D capture rate (paper, Section 3)
MIN_IOU = 0.5


def stamp(frame: int) -> float:
    """Seconds from the start of the recording to ``frame``."""
    return frame / FPS


@dataclass(frozen=True)
class LabelRow:
    id: int
    raw_category: str
    category: str
    nyu40id: int
    sense: str                  # ScanNet's WordNet key ('' when none)


def read_labels(path: Path) -> Dict[str, LabelRow]:
    """The label file, by raw category."""
    out: Dict[str, LabelRow] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            out[row["raw_category"]] = LabelRow(int(row["id"]), row["raw_category"], row["category"],
                                                int(row["nyu40id"] or 0), row["wnsynsetkey"])
    return out


def truth(raw_category: str, row: Optional[LabelRow], tree: Tree, scannet_senses: bool = False) -> Tuple[str, str]:
    """``(sense, source)`` of an instance annotated ``raw_category``: source ``word``, ``scannet`` or ``none``."""
    if not scannet_senses:
        for word in (raw_category, row.category if row else ""):
            label = word.strip().lower()
            if label and tree.trusted.get(label):
                return tree.senses[label], "word"
    if row is not None and row.sense:
        return row.sense, "scannet"
    return "", "none"


@dataclass(frozen=True)
class Scene:
    """One extracted scene folder: the aggregation and the unpacked 2D projections."""

    folder: Path
    instance_dir: str = "instance-filt"

    @property
    def name(self) -> str:
        return self.folder.name

    def objects(self) -> Dict[int, str]:
        """``objectId -> raw category`` from the aggregation."""
        data = json.loads((self.folder / f"{self.name}.aggregation.json").read_text())
        return {int(g["objectId"]): str(g["label"]) for g in data["segGroups"]}

    def frames(self) -> List[int]:
        """The frames with an instance image, in order."""
        return sorted(int(p.stem) for p in (self.folder / self.instance_dir).glob("*.png") if p.stem.isdigit())

    def instances(self, frame: int) -> np.ndarray:
        """The frame's instance image as stored: 8-bit, the aggregation's ``objectId + 1``, 0 for no object."""
        path = self.folder / self.instance_dir / f"{frame}.png"
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        return image


def rle_counts(text: str) -> List[int]:
    """The run lengths of a compressed COCO RLE string (pycocotools' ``rleFrString``: 5 bits per character offset by
    48, a continuation bit 0x20, a sign bit 0x10 on the last character, and each count from the fourth on stored as
    the difference to the count two before)."""
    counts: List[int] = []
    p = 0
    while p < len(text):
        x, k, more = 0, 0, True
        while more:
            c = ord(text[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_mask(spec: dict, shape: Tuple[int, int]) -> np.ndarray:
    """A detection's mask (``{"polygon": [...]}`` or ``{"size": [h, w], "counts": ...}``) as a boolean image."""
    h, w = shape
    if "polygon" in spec:
        parts = spec["polygon"]
        parts = parts if parts and isinstance(parts[0], (list, tuple)) else [parts]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(p, dtype=float).reshape(-1, 2)).astype(np.int32) for p in parts], 1)
        return mask.astype(bool)
    if tuple(spec["size"]) != (h, w):
        raise ValueError(f"mask of size {spec['size']} for an image of {h} x {w}")
    counts = spec["counts"]
    counts = rle_counts(counts) if isinstance(counts, str) else [int(c) for c in counts]
    if sum(counts) != h * w:
        raise ValueError("run lengths do not cover the image")
    flat = np.repeat(np.arange(len(counts)) % 2 == 1, counts)
    return flat.reshape(w, h).T                            # COCO runs go down the columns


def match_instances(masks: Sequence[np.ndarray], instances: np.ndarray,
                    min_iou: float = MIN_IOU) -> List[Tuple[int, int]]:
    """``(objectId, pixels in common)`` of the instance each mask overlaps best, ``(-1, 0)`` below ``min_iou``."""
    ids = instances.astype(np.int64).ravel()
    areas = np.bincount(ids, minlength=256)
    out = []
    for mask in masks:
        inter = np.bincount(ids[mask.ravel()], minlength=areas.size)
        union = mask.sum() + areas - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        iou[0] = 0.0
        best = int(iou.argmax())
        out.append((best - 1, int(inter[best])) if iou[best] >= min_iou else (-1, 0))
    return out
