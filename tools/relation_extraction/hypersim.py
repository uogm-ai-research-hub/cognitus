"""The Hypersim frames the external benchmarks use (E2), fetched from Apple's official archives without downloading
whole scenes: each scene is one zip of several GB on the official server, and only the members a question needs
(the tone-mapped image and the depth in metres) are read through HTTP range requests.

    python tools/relation_extraction/hypersim.py fetch --data <dir>

``fetch`` reads the benchmarks' Hypersim paths from ``<dir>`` and writes the frames to ``<dir>/hypersim/``.

Also the camera model: Hypersim's per-scene camera (``metadata_camera_parameters.csv`` of the official repository,
``M_cam_from_uv``) as a pinhole matrix K, and its depth (distance from the camera centre) as planar depth along the
optical axis, which is what the relation engines take.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SCENES = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip"
CAMERAS = ("https://raw.githubusercontent.com/apple/ml-hypersim/main/contrib/mikeroberts3000/"
           "metadata_camera_parameters.csv")


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a file on an HTTP server that answers range requests."""

    def __init__(self, url: str):
        import requests
        self.url, self.session, self.pos = url, requests.Session(), 0
        r = self.session.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def members(image: str) -> Tuple[str, str, str]:
    """(scene, image member, depth member) of a benchmark path ``hypersim/<scene>/images/scene_cam_XX_final_preview/
    frame.NNNN.tonemap.jpg``."""
    parts = image.split("/")
    scene, cam, frame = parts[1], parts[3].replace("_final_preview", ""), parts[4].split(".")[1]
    return (scene, "/".join(parts[1:]),
            f"{scene}/images/{cam}_geometry_hdf5/frame.{frame}.depth_meters.hdf5")


def fetch(data: Path) -> None:
    import requests
    images = set()
    for x in json.loads((data / "SpatialRGPT-Bench_v1.json").read_text()):
        if x["image_info"]["dataset"] == "hypersim":
            images.add(x["image_info"]["file_path"])
    for line in (data / "test_3d.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["source_dataset"] == "Omni3D_Hypersim":
            images.add(x["source_filename"])
    by_scene: Dict[str, list] = {}
    for image in sorted(images):
        by_scene.setdefault(members(image)[0], []).append(image)
    out = data / "hypersim"
    out.mkdir(parents=True, exist_ok=True)
    cams = out / "metadata_camera_parameters.csv"
    if not cams.exists():
        cams.write_bytes(requests.get(CAMERAS, timeout=60).content)
    for n, (scene, imgs) in enumerate(sorted(by_scene.items())):
        todo = [(m, out / m) for image in imgs for m in members(image)[1:] if not (out / m).exists()]
        if not todo:
            continue
        with zipfile.ZipFile(RemoteFile(SCENES.format(scene=scene))) as z:
            for member, target in todo:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
        print(f"{n + 1}/{len(by_scene)} {scene}: {len(todo)} files", flush=True)


def camera(data: Path, scene: str, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """(K, ray norms): the pinhole matrix of the scene's camera in pixels (x right, y down) and, per pixel, the
    length of the ray with unit depth along the optical axis (distance = planar depth x norm)."""
    with open(data / "hypersim/metadata_camera_parameters.csv") as f:
        row = next(r for r in csv.DictReader(f) if r["scene_name"] == scene)
    M = np.array([[float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
    H, W = shape
    # uv in [-1, 1] (v up) from pixels; Hypersim's camera looks along -z with y up: flip to x right, y down, z ahead
    A = np.array([[2.0 / W, 0.0, -1.0], [0.0, -2.0 / H, 1.0], [0.0, 0.0, 1.0]])
    Kinv = np.diag([1.0, -1.0, -1.0]) @ M @ A
    Kinv = Kinv / Kinv[2, 2]
    K = np.linalg.inv(Kinv)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    rays = np.stack([u, v, np.ones_like(u)], -1) @ Kinv.T
    return K / K[2, 2], np.linalg.norm(rays / rays[..., 2:3], axis=-1)


def frame(data: Path, image: str) -> dict:
    """A benchmark's Hypersim frame: planar depth (m, NaN where none) and K, as :func:`benchmarks.sun_frame`."""
    import h5py
    scene, _, depth_member = members(image)
    with h5py.File(data / "hypersim" / depth_member, "r") as f:
        distance = np.array(f["dataset"], np.float64)
    K, norm = camera(data, scene, distance.shape)
    depth = (distance / norm).astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return {"measured": depth, "filled": None, "K": K}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("fetch",))
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    fetch(a.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
