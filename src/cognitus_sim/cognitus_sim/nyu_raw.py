"""Convert NYU Depth V2 *raw* Kinect captures into registered RGB-D sequences.

The raw release stores, per scene, unsynchronised colour frames
(``r-<t>-<id>.ppm``), raw Kinect disparity frames (``d-<t>-<id>.pgm``) and
accelerometer dumps.  This module is a NumPy/OpenCV transcription of the
official MATLAB toolbox (``get_synched_frames.m``, ``project_depth_map.m``,
``camera_params.m``) so that a sequence replayed by :mod:`cognitus_sim.player_node`
looks like the aligned colour + depth streams an ORBBEC Dabai driver publishes:

* every depth frame is paired with the colour frame nearest in time,
* the colour image is undistorted,
* depth is converted from Kinect disparity to metres, undistorted, and
  re-projected into the colour camera so both share one pixel grid,
* the output depth is ``uint16`` millimetres (0 = no reading), the encoding
  ROS depth drivers use for ``16UC1`` images.

A scene can be read from a local ``.zip`` or, with the optional ``remotezip``
package, straight from the dataset server without downloading the whole
archive.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import cv2
import numpy as np

NYU_RAW_URL = "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/"

# --- camera_params.m (official toolbox), MATLAB 1-based pixel convention ---
FX_RGB, FY_RGB = 5.1885790117450188e02, 5.1946961112127485e02
CX_RGB, CY_RGB = 3.2558244941119034e02, 2.5373616633400465e02
DIST_RGB = np.array([2.0796615318809061e-01, -5.8613825163911781e-01,
                     7.2231363135888329e-04, 1.0479627195765181e-03,
                     4.9856986684705107e-01])
FX_D, FY_D = 5.8262448167737955e02, 5.8269103270988637e02
CX_D, CY_D = 3.1304475870804731e02, 2.3844389626620386e02
DIST_D = np.array([-9.9897236553084481e-02, 3.9065324602765344e-01,
                   1.9290592870229277e-03, -1.9422022475975055e-03,
                   -5.1031725053400578e-01])
# R = inv((-reshape(r, 3, 3))') in the toolbox; reshape is column-major.
_R_RAW = -np.array([9.9997798940829263e-01, 5.0518419386157446e-03,
                    4.3011152014118693e-03, -5.0359919480810989e-03,
                    9.9998051861143999e-01, -3.6879781309514218e-03,
                    -4.3196624923060242e-03, 3.6662365748484798e-03,
                    9.9998394948385538e-01]).reshape(3, 3, order="F")
R_D2RGB = np.linalg.inv(_R_RAW.T)
# The toolbox builds T as [t_x; t_z; t_y]; the ordering is kept verbatim.
T_D2RGB = np.array([2.5031875059141302e-02, -2.9342312935846411e-04,
                    6.6238747008330102e-04])
DEPTH_PARAM_1, DEPTH_PARAM_2 = 351.3, 1092.5
MAX_DEPTH_M = 10.0
RAW_INVALID = 2047
RAW_MIN_VALID = 600
H, W = 480, 640

_FRAME_RE = re.compile(r"^([rda])-(\d+\.\d+)-\d+\.(ppm|pgm|dump)$")


def _k_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """0-based OpenCV intrinsics from the toolbox's 1-based principal point."""
    return np.array([[fx, 0.0, cx - 1.0], [0.0, fy, cy - 1.0], [0.0, 0.0, 1.0]])


K_RGB = _k_matrix(FX_RGB, FY_RGB, CX_RGB, CY_RGB)
K_D = _k_matrix(FX_D, FY_D, CX_D, CY_D)


@dataclass(frozen=True)
class FramePair:
    timestamp: float
    depth_name: str
    rgb_name: str
    rgb_timestamp: float = 0.0


def _read_pnm(buf: bytes, magic: bytes, dtype: str) -> np.ndarray:
    """Parse the toolbox's PGM/PPM files (single-line header)."""
    newline = buf.index(b"\n")
    fields = buf[:newline].split()
    if fields[0] != magic:
        raise ValueError(f"expected {magic!r} header, got {fields[0]!r}")
    width, height = int(fields[1]), int(fields[2])
    channels = 3 if magic == b"P6" else 1
    data = np.frombuffer(buf, dtype=dtype, count=width * height * channels,
                         offset=newline + 1)
    return data.reshape((height, width, channels) if channels == 3 else (height, width))


def read_raw_rgb(buf: bytes) -> np.ndarray:
    """Colour frame as an ``(H, W, 3)`` RGB uint8 array."""
    return _read_pnm(buf, b"P6", "u1")


def read_raw_depth(buf: bytes) -> np.ndarray:
    """Raw Kinect disparity frame.

    The files carry a PGM header but little-endian samples; the MATLAB
    toolbox undoes ``imread``'s big-endian read with ``swapbytes``.
    """
    return _read_pnm(buf, b"P5", "<u2").astype(np.float64)


def synchronise(names: Iterable[str]) -> List[FramePair]:
    """Pair every depth frame with the nearest colour frame in time.

    Mirrors ``get_synched_frames.m``: both lists are sorted by name and a
    single forward-moving colour pointer advances while the time gap shrinks.
    """
    depth, rgb = [], []
    for name in sorted(names):
        m = _FRAME_RE.match(name)
        if not m:
            continue
        if m.group(1) == "d":
            depth.append((float(m.group(2)), name))
        elif m.group(1) == "r":
            rgb.append((float(m.group(2)), name))
    if not depth or not rgb:
        return []
    pairs, j = [], 0
    for t_d, d_name in depth:
        while j + 1 < len(rgb) and abs(t_d - rgb[j + 1][0]) <= abs(t_d - rgb[j][0]):
            j += 1
        pairs.append(FramePair(t_d, d_name, rgb[j][1], rgb[j][0]))
    return pairs


_UNDIST_D = cv2.initUndistortRectifyMap(K_D, DIST_D, None, K_D, (W, H), cv2.CV_32FC1)
_U1, _V1 = np.meshgrid(np.arange(1, W + 1, dtype=np.float64),
                       np.arange(1, H + 1, dtype=np.float64))


def register_depth(raw: np.ndarray) -> np.ndarray:
    """Project a raw disparity frame into the undistorted colour camera.

    Returns metres on the colour pixel grid; ``0`` marks pixels with no
    reading.  Follows ``project_depth_map.m`` step by step, including the
    near-to-far z-buffer so the closest surface wins every pixel.
    """
    noise = (raw >= RAW_INVALID).astype(np.uint8) * 255      # the Kinect's no-reading code, not the frame's max
    noise = cv2.remap(noise, *_UNDIST_D, cv2.INTER_LINEAR) > 0
    disp = cv2.remap(raw.astype(np.float32), *_UNDIST_D, cv2.INTER_NEAREST).astype(np.float64)
    disp[(disp < RAW_MIN_VALID) | noise] = RAW_INVALID

    z = np.clip(DEPTH_PARAM_1 / (DEPTH_PARAM_2 - disp), 0.0, MAX_DEPTH_M)
    pts = np.stack([(_U1 - CX_D) * z / FX_D, (_V1 - CY_D) * z / FY_D, z], axis=-1).reshape(-1, 3)
    pts = pts @ R_D2RGB.T + T_D2RGB
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(pts[:, 0] * FX_RGB / pts[:, 2] + CX_RGB)
        v = np.round(pts[:, 1] * FY_RGB / pts[:, 2] + CY_RGB)
    good = np.isfinite(u) & np.isfinite(v) & (u > 0) & (u < W) & (v > 0) & (v < H)
    u, v, d = u[good].astype(np.int64) - 1, v[good].astype(np.int64) - 1, z.ravel()[good]
    target = v * W + u
    order = np.lexsort((d, target))                # by pixel, nearest first
    first = np.ones(order.size, bool)
    first[1:] = target[order][1:] != target[order][:-1]
    out = np.zeros((H, W), dtype=np.float64)
    out.flat[target[order][first]] = d[order][first]      # the nearest surface of every pixel
    out[out >= MAX_DEPTH_M] = 0.0                   # clipped saturation is not a reading
    return out


def undistort_rgb(rgb: np.ndarray) -> np.ndarray:
    return cv2.undistort(rgb, K_RGB, DIST_RGB)


def open_archive(source: str) -> zipfile.ZipFile:
    """Open a local zip or, for an ``http(s)`` URL, a range-request remote zip."""
    if source.startswith(("http://", "https://")):
        from remotezip import RemoteZip  # optional dependency, only for remote reads
        return RemoteZip(source)
    return zipfile.ZipFile(source)


def list_scenes(archive: zipfile.ZipFile) -> List[str]:
    return sorted({n.split("/")[0] for n in archive.namelist() if "/" in n and n.split("/")[1]})


def _select(pairs: Sequence[FramePair], fps: Optional[float], start_s: float,
            duration_s: Optional[float]) -> List[FramePair]:
    """Resample the depth-clocked pairs to ``fps`` inside a time window."""
    if not pairs:
        return []
    t0 = pairs[0].timestamp + start_s
    t1 = t0 + duration_s if duration_s else float("inf")
    window = [p for p in pairs if t0 <= p.timestamp <= t1]
    if not fps:
        return window
    picked, next_t = [], t0
    for p in window:
        if p.timestamp + 1e-6 >= next_t:
            picked.append(p)
            next_t = p.timestamp + 1.0 / fps
    return picked


def convert_scene(archive: zipfile.ZipFile, scene: str, out_dir: Path, fps: Optional[float] = 15.0,
                  start_s: float = 0.0, duration_s: Optional[float] = None,
                  jpeg_quality: int = 95) -> dict:
    """Write ``rgb/%06d.jpg``, ``depth/%06d.png`` and ``meta.json`` for one scene."""
    names = [n.split("/", 1)[1] for n in archive.namelist() if n.startswith(scene + "/")]
    pairs = _select(synchronise(names), fps, start_s, duration_s)
    if not pairs:
        raise ValueError(f"scene {scene!r} has no synchronised frames")
    (out_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (out_dir / "depth").mkdir(parents=True, exist_ok=True)
    stamps, rgb_dt = [], []
    for k, pair in enumerate(pairs):
        rgb = undistort_rgb(read_raw_rgb(archive.read(f"{scene}/{pair.rgb_name}")))
        depth_m = register_depth(read_raw_depth(archive.read(f"{scene}/{pair.depth_name}")))
        cv2.imwrite(str(out_dir / "rgb" / f"{k:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        cv2.imwrite(str(out_dir / "depth" / f"{k:06d}.png"),
                    np.round(depth_m * 1000.0).astype(np.uint16))
        stamps.append(pair.timestamp - pairs[0].timestamp)
        rgb_dt.append(round(pair.rgb_timestamp - pair.timestamp, 4))
    meta = {
        "source": "NYU Depth V2 raw",
        "scene": scene,
        "width": W,
        "height": H,
        "fps": fps or round((len(pairs) - 1) / max(stamps[-1], 1e-6), 2),
        "num_frames": len(pairs),
        "duration_s": stamps[-1],
        "timestamps_s": stamps,
        "rgb_dt_s": rgb_dt,                 # colour time minus depth time of every frame (no hardware sync)
        "depth_encoding": "uint16 millimetres, 0 = no reading",
        "camera_matrix": K_RGB.tolist(),
        "sensor": "Microsoft Kinect v1",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="local scene-group .zip, or its file name on the NYU server "
                                   "(e.g. living_rooms_part1.zip) to read remotely")
    ap.add_argument("--scene", action="append", help="scene folder(s) to convert; omit to list")
    ap.add_argument("--out", type=Path, default=Path("data/sequences"))
    ap.add_argument("--fps", type=float, default=15.0, help="0 keeps every synchronised frame")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip")
    ap.add_argument("--duration", type=float, default=None, help="seconds to keep")
    args = ap.parse_args(argv)

    src = args.source
    if not Path(src).exists() and not src.startswith("http"):
        src = NYU_RAW_URL + src
    with open_archive(src) as archive:
        if not args.scene:
            print("\n".join(list_scenes(archive)))
            return
        for scene in args.scene:
            meta = convert_scene(archive, scene, args.out / scene, args.fps, args.start, args.duration)
            print(f"{scene}: {meta['num_frames']} frames, {meta['duration_s']:.1f} s -> {args.out / scene}")


if __name__ == "__main__":
    main()
