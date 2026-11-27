"""ScanNet v2 recordings (``<scene>.sens``) as :class:`rgbd.RGBDFrame`: the frames that the abstention and naming papers
run the product's perception chain over (``tools/answerability``, ``tools/track_naming``).

The file format is ScanNet's own (github.com/ScanNet/ScanNet, ``SensReader/python/SensorData.py`` and
``SensReader/c++/sensorData.h``, read 2026-11-16), all little-endian:

* header: ``version`` (uint32, 4), the sensor's name (uint64 length, then the bytes), four 4 x 4 float32 matrices
  (colour intrinsics, colour extrinsics, depth intrinsics, depth extrinsics), the colour and depth compression
  (int32 each: colour 2 is JPEG, depth 1 is zlib over uint16), colour width and height, depth width and height
  (uint32 each), the depth shift (float32: raw units per metre, 1000) and the number of frames (uint64);
* per frame: ``camera_to_world`` (4 x 4 float32), the colour and depth time stamps (uint64 each), the sizes of the
  colour and depth data (uint64 each), then the two blobs.  A frame whose tracking was lost carries a non-finite
  ``camera_to_world``.

**Frames.**  Colour and depth were captured at 30 Hz (ScanNet paper, Dai et al., CVPR 2017, Section 3), so a frame's
time is its index over 30 Hz, as in ``tools/track_naming/scannet.py``.  Frames that are not read are skipped by their
sizes without decoding.

**Depth registered to colour.**  The depth camera's image is calibrated to the colour camera's viewpoint (both
extrinsics are the identity in the files), so a colour pixel's depth is read at the depth pixel the depth intrinsics
give for the colour pixel's ray: ``K_depth @ inv(K_colour) @ (u, v, 1)``, nearest pixel, never interpolated across an
edge.  The depth image comes out at the colour image's size, in metres, NaN where nothing was measured.

**Pose.**  ``camera_to_world`` maps the camera's optical frame (x right, y down, z forward) into the reconstruction's
world, whose z axis points up.  It is converted to the translation and quaternion of :class:`rgbd.RGBDFrame`; a frame
without a finite pose is still read, with ``pose`` None.

**Annotated instances** (:func:`instances`), in the same map as the frames.  The files and their use are ScanNet's
(README, "Data Organization"; ``BenchmarkScripts``) and those of the 3D-detection reference loader
(github.com/facebookresearch/votenet, ``scannet/load_scannet_data.py``, read 2026-11-16):

* the mesh ``<scene>_vh_clean_2.ply``, a binary little-endian PLY whose vertices come first (x, y, z as float32,
  then colour), lies in the map of the recording's poses, z up.  Measured on validation scans scene0015_00,
  scene0046_02 and scene0050_00 (every 150th frame, depth within 0.3 to 3.5 m carried into the map by the frame's
  pose): the nearest mesh vertex lies a median 1.1 to 1.5 cm from a depth point (the vertices are about 1 to 2 cm
  apart), 90 to 98 % within 5 cm, against 2.1 to 2.8 m for the axis-aligned mesh; on the first two the mesh's floor
  (0.5th percentile of z) lies at 0.03 m and the camera a median 1.35 and 1.42 m above it;
* ``<scene>_vh_clean_2.0.010000.segs.json`` gives each vertex its segment (``segIndices``), and
  ``<scene>.aggregation.json`` an object per group of segments (``segGroups``: ``objectId``, ``segments``, ``label``,
  the annotator's raw category);
* the label file ``scannetv2-labels.combined.tsv`` maps a raw category to its NYU40 id
  (``BenchmarkScripts/util.py``, ``read_label_mapping``), and the 20-class benchmark keeps the NYU40 ids of
  :data:`BENCHMARK`;
* ``<scene>.txt`` holds ``axisAlignment``, a 4 x 4 transform (row-major) that turns the mesh about the vertical and
  moves it so that its walls lie along x and y (a turn about z within 1.3e-6 in all 138 annotated scans read on
  2026-11-16; the test split's files have none); the reference loader applies it to the vertices and takes each
  instance's box as the extent of its vertices in that aligned frame.  The box here is that box carried back into the
  map (:class:`arkitscenes.Box`, its axes the aligned frame's).
"""

from __future__ import annotations

import csv
import json
import math
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Collection, Dict, Iterator, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from arkitscenes import Box
from rgbd import RGBDFrame

FPS = 30.0
VERSION = 4
JPEG = 2
ZLIB_USHORT = 1
# ScanNet's 20-class benchmark, NYU40 id -> class (``BenchmarkScripts/3d_evaluation/evaluate_semantic_label.py``,
# ``CLASS_LABELS`` and ``VALID_CLASS_IDS``; its instance benchmark keeps the same less wall and floor)
BENCHMARK = dict(zip((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39),
                     ("wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
                      "picture", "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink",
                      "bathtub", "otherfurniture")))
PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
             "float": "<f4", "double": "<f8"}


@dataclass(frozen=True)
class Header:
    sensor: str
    colour_intrinsics: np.ndarray       # 4 x 4
    depth_intrinsics: np.ndarray        # 4 x 4
    colour_codec: int
    depth_codec: int
    colour_size: Tuple[int, int]        # width, height
    depth_size: Tuple[int, int]         # width, height
    depth_shift: float                  # raw units per metre
    frames: int


def _read(f: BinaryIO, fmt: str):
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise EOFError(f"{getattr(f, 'name', 'sens')}: file ends inside a record")
    return struct.unpack(fmt, data)


def read_header(f: BinaryIO) -> Header:
    """The header, leaving ``f`` at the first frame."""
    (version,) = _read(f, "<I")
    if version != VERSION:
        raise ValueError(f"{getattr(f, 'name', 'sens')}: version {version}, expected {VERSION}")
    (length,) = _read(f, "<Q")
    sensor = f.read(length).decode("utf-8", "replace")
    matrices = [np.asarray(_read(f, "<16f"), dtype=np.float64).reshape(4, 4) for _ in range(4)]
    colour_codec, depth_codec = _read(f, "<2i")
    cw, ch, dw, dh = _read(f, "<4I")
    (shift,) = _read(f, "<f")
    (count,) = _read(f, "<Q")
    return Header(sensor, matrices[0], matrices[2], colour_codec, depth_codec, (cw, ch), (dw, dh), float(shift),
                  int(count))


def header(path: Path) -> Header:
    with open(path, "rb") as f:
        return read_header(f)


def camera_matrix(k: np.ndarray) -> Tuple[float, ...]:
    """The 3 x 3 camera matrix (9 values, row-major) of a 4 x 4 intrinsics matrix."""
    return tuple(float(v) for v in k[:3, :3].ravel())


def depth_lookup(h: Header) -> Tuple[np.ndarray, np.ndarray]:
    """For every colour pixel, the depth pixel on its ray (``cv2.remap`` maps, nearest pixel)."""
    cw, ch = h.colour_size
    u, v = np.meshgrid(np.arange(cw, dtype=np.float64), np.arange(ch, dtype=np.float64))
    rays = np.linalg.inv(h.colour_intrinsics[:3, :3]) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    pixels = h.depth_intrinsics[:3, :3] @ rays
    x = (pixels[0] / pixels[2]).reshape(ch, cw).astype(np.float32)
    y = (pixels[1] / pixels[2]).reshape(ch, cw).astype(np.float32)
    return x, y


def pose_of(camera_to_world: np.ndarray) -> Optional[Tuple[float, ...]]:
    """``x y z qx qy qz qw`` of the optical frame in the world, or None when tracking was lost."""
    if not np.all(np.isfinite(camera_to_world)):
        return None
    q = Rotation.from_matrix(camera_to_world[:3, :3]).as_quat()
    return tuple(float(v) for v in camera_to_world[:3, 3]) + tuple(float(v) for v in q)


def wanted(index: int, stride: int, keep: Collection[int]) -> bool:
    return index % stride == 0 or index in keep


def stride_for(every_s: float) -> int:
    """The frame step that reads at most one frame every ``every_s`` seconds (0: every frame)."""
    return max(1, math.ceil(every_s * FPS - 1e-9))


def frames(path: Path, every_s: float = 0.0, stride: Optional[int] = None,
           keep: Collection[int] = ()) -> Iterator[RGBDFrame]:
    """The recording's frames numbered 0, ``stride``, 2 ``stride`` ... (``stride`` from ``every_s`` when not given),
    the frames numbered in ``keep`` always among them; depth registered to colour, conventions in the module
    docstring."""
    step = stride if stride is not None else stride_for(every_s)
    if step < 1:
        raise ValueError(f"stride {step}")
    with open(path, "rb") as f:
        h = read_header(f)
        if h.colour_codec != JPEG or h.depth_codec != ZLIB_USHORT:
            raise ValueError(f"{path}: colour codec {h.colour_codec}, depth codec {h.depth_codec}")
        camera = camera_matrix(h.colour_intrinsics)
        map_x, map_y = depth_lookup(h)
        dw, dh = h.depth_size
        for index in range(h.frames):
            pose = np.asarray(_read(f, "<16f"), dtype=np.float64).reshape(4, 4)
            _read(f, "<2Q")                                        # time stamps: the index over 30 Hz is used
            colour_bytes, depth_bytes = _read(f, "<2Q")
            if not wanted(index, step, keep):
                f.seek(colour_bytes + depth_bytes, 1)
                continue
            bgr = cv2.imdecode(np.frombuffer(f.read(colour_bytes), np.uint8), cv2.IMREAD_COLOR)
            raw = np.frombuffer(zlib.decompress(f.read(depth_bytes)), dtype=np.uint16).reshape(dh, dw)
            if bgr is None or bgr.shape[1::-1] != h.colour_size:
                raise ValueError(f"{path}: frame {index} colour does not decode to {h.colour_size}")
            depth = raw.astype(np.float32) / h.depth_shift
            depth[raw == 0] = np.nan
            depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=float("nan"))
            yield RGBDFrame(index / FPS, index, bgr, depth, camera, pose_of(pose))


@dataclass(frozen=True)
class Instance:
    """An annotated object: the aggregation's ``object_id``, the annotator's ``raw_category``, its NYU40 id
    (``nyu40``, 0 when the label file names none) and ``box``, the extent of its mesh vertices in the scan's aligned
    frame, in the map (its ``label`` the raw category)."""

    object_id: int
    raw_category: str
    nyu40: int
    box: Box

    @property
    def benchmark(self) -> str:
        """Its class of the 20-class benchmark ('' outside it)."""
        return BENCHMARK.get(self.nyu40, "")


def nyu40_ids(path: Path) -> Dict[str, int]:
    """The label file: raw category -> NYU40 id (0 where the column is empty), as ``read_label_mapping`` reads it."""
    with open(path, newline="") as f:
        return {row["raw_category"].strip(): int(row["nyu40id"].strip() or 0)
                for row in csv.DictReader(f, delimiter="\t")}


def axis_alignment(path: Path) -> np.ndarray:
    """The ``axisAlignment`` of a scan's ``<scene>.txt`` as a 4 x 4 matrix."""
    match = re.search(r"^axisAlignment\s*=\s*(.+)$", Path(path).read_text(), re.MULTILINE)
    if match is None:
        raise ValueError(f"{path}: no axisAlignment")
    return np.asarray([float(v) for v in match.group(1).split()], dtype=np.float64).reshape(4, 4)


def mesh_vertices(path: Path) -> np.ndarray:
    """The vertex positions (N x 3, float64) of a binary little-endian PLY file whose first element is ``vertex``
    with scalar properties (the header names each property's type, :data:`PLY_TYPES`)."""
    with open(path, "rb") as f:
        header = []
        for line in f:
            header.append(line.decode("ascii").split())
            if header[-1][:1] == ["end_header"]:
                break
        elements = [words for words in header if words[:1] == ["element"]]
        if header[0] != ["ply"] or ["format", "binary_little_endian", "1.0"] not in header or \
                not elements or elements[0][1] != "vertex":
            raise ValueError(f"{path}: not a binary little-endian PLY file with its vertices first")
        first = header.index(elements[0])
        fields = []
        for words in header[first + 1:]:
            if words[0] != "property":
                break
            if words[1] == "list":
                raise ValueError(f"{path}: a list property among the vertices")
            fields.append((words[2], PLY_TYPES[words[1]]))
        count = int(elements[0][2])
        dtype = np.dtype(fields)
        data = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


def annotated_mesh(scene_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """The mesh's vertices in the map (N x 3), each vertex's segment and the aggregation's groups (objects)."""
    scene_dir = Path(scene_dir)
    name = scene_dir.name
    vertices = mesh_vertices(scene_dir / f"{name}_vh_clean_2.ply")
    segments = np.asarray(json.loads((scene_dir / f"{name}_vh_clean_2.0.010000.segs.json").read_text())["segIndices"])
    if len(segments) != len(vertices):
        raise ValueError(f"{name}: {len(segments)} segment indices for {len(vertices)} vertices")
    return vertices, segments, json.loads((scene_dir / f"{name}.aggregation.json").read_text())["segGroups"]


def vertex_objects(scene_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """The mesh's vertices in the map and the ``objectId`` of the annotated object each belongs to (-1: none)."""
    vertices, segments, groups = annotated_mesh(scene_dir)
    owner = np.full(len(vertices), -1, dtype=np.int64)
    for group in groups:
        owner[np.isin(segments, group["segments"])] = int(group["objectId"])
    return vertices, owner


def instances(scene_dir: Path, nyu40: Mapping[str, int]) -> List[Instance]:
    """The scan's annotated objects in the map of :func:`frames` (module docstring), every group of the aggregation
    with at least one vertex; ``nyu40``: :func:`nyu40_ids`."""
    scene_dir = Path(scene_dir)
    vertices, segments, groups = annotated_mesh(scene_dir)
    align = axis_alignment(scene_dir / f"{scene_dir.name}.txt")
    rotation, shift = align[:3, :3], align[:3, 3]
    aligned = vertices @ rotation.T + shift
    out = []
    for group in groups:
        points = aligned[np.isin(segments, group["segments"])]
        if not len(points):
            continue
        lo, hi = points.min(axis=0), points.max(axis=0)
        centre = rotation.T @ ((lo + hi) / 2 - shift)                    # back into the map
        raw = str(group["label"])
        out.append(Instance(int(group["objectId"]), raw, nyu40.get(raw, 0), Box(raw, centre, hi - lo, rotation.T)))
    return out


def instance_rows(found: Collection[Instance]) -> List[dict]:
    """Instances as plain data (JSON): their ids, words, classes and boxes (centre, size, axes as columns)."""
    return [{"object_id": i.object_id, "raw_category": i.raw_category, "nyu40": i.nyu40, "benchmark": i.benchmark,
             "centre": [round(float(v), 4) for v in i.box.centre], "size": [round(float(v), 4) for v in i.box.size],
             "rotation": [[round(float(v), 6) for v in row] for row in i.box.rotation]} for i in found]


def main(argv=None) -> None:
    """Each scan's annotated instances written as ``<out>/<scene>.json``, so that whatever is decided over the
    annotation can be computed again without the dataset's files."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("scenes", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, required=True, help="scannetv2-labels.combined.tsv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    nyu40 = nyu40_ids(args.labels)
    args.out.mkdir(parents=True, exist_ok=True)
    for scene_dir in args.scenes:
        found = instances(scene_dir, nyu40)
        align = axis_alignment(scene_dir / f"{scene_dir.name}.txt")
        record = {"scene": scene_dir.name, "axis_alignment": align.tolist(), "instances": instance_rows(found)}
        (args.out / f"{scene_dir.name}.json").write_text(json.dumps(record) + "\n")
        print(f"{scene_dir.name}: {len(found)} instances", flush=True)


if __name__ == "__main__":
    main()
