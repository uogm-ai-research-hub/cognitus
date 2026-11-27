"""Depth registered to the colour camera in software, from the device's factory calibration.

On the LIMO Pro the ORBBEC Dabai DC1 delivers depth from its infrared camera (640 x 400) and colour from a separate
UVC sensor (640 x 480) with its own intrinsics and lens distortion, so the two images do not share pixels.  This
module maps every depth pixel into the colour camera:

1. Each depth pixel is back-projected with the depth intrinsics and the depth camera's lens distortion (the
   driver's ``D``, undone on the pixel's ray), moved into the colour camera with the factory extrinsics
   (``x_colour = R x_depth + t``, the driver's ``depth_to_color``) and projected with the colour intrinsics; its
   value becomes the range along the colour camera's optical axis.
2. A depth pixel covers the colour pixels whose centres fall between the projections of its two opposite corners
   (the footprint idea of librealsense's align), so the slightly larger colour focal length leaves no striped gaps.
   The footprint is widened by ``FOOTPRINT_MARGIN_PX`` on each side: depth noise moves the projections of
   neighbouring pixels by fractions of a pixel (about 0.15 px per centimetre of noise at 1 m over the Dabai's 3 cm
   baseline), and without an overlap those jitters open one-pixel cracks.  Where several depth pixels land on one
   colour pixel the nearest surface wins (z-buffer).  Nothing else is filled in: colour pixels no depth pixel
   reaches (outside the depth field of view, shadows behind near edges, invalid depth) stay 0.
3. The colour image is rectified with the same intrinsics (lens distortion removed), so the colour / depth pair is an
   ideal pinhole pair and the stack's back-projection with ``K`` alone is exact.

Checks of the calibration it relies on: :func:`extrinsics_problems` (a rotation that is no rotation, a baseline
outside what an RGB-D module has) and :func:`edge_alignment` (whether depth edges fall on colour edges, per image
quadrant, in a registered pair).

NumPy / OpenCV and one numba kernel (the footprints and the z-buffer, in single precision), no ROS: the
registration node uses it, the tests check it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit

# Overlap of neighbouring depth-pixel footprints in the colour image, pixels on each side (module docstring, 2.).
FOOTPRINT_MARGIN_PX = 0.25
_NONE = np.uint32(0xFFFFFFFF)       # z-buffer cell no depth pixel reached yet


@njit(cache=True, nogil=True)
def _scatter(depth, rx, ry, rz, sx, sy, sz, fx, fy, cx, cy, half_x, half_y, margin, width, height, zbuf, out):
    """Every valid depth pixel's footprint (the colour pixels whose centres lie in [x - h, x + h) x [y - h, y + h),
    at least one) written into the z-buffer ``zbuf`` (nearest range wins), then ``zbuf`` as millimetres in ``out``
    (0 where nothing landed).  Single precision throughout, as the colour projection is specified."""
    for i in range(depth.size):
        if depth[i] == 0:
            continue
        z = np.float32(depth[i])
        pz = rz[i] * z + sz
        if not pz >= 0.5:                                   # rounds to at least 1 mm; only a nonsensical calibration
            continue
        px = rx[i] * z + sx
        py = ry[i] * z + sy
        inv = np.float32(1.0) / pz
        x = fx * px * inv + cx
        y = fy * py * inv + cy
        scale = z * inv
        hx = half_x * scale + margin
        hy = half_y * scale + margin
        x0 = np.ceil(x - hx)
        y0 = np.ceil(y - hy)
        x1 = max(np.ceil(x + hx), x0 + 1)
        y1 = max(np.ceil(y + hy), y0 + 1)
        c0, c1 = int(min(max(x0, 0.0), width)), int(min(max(x1, 0.0), width))
        r0, r1 = int(min(max(y0, 0.0), height)), int(min(max(y1, 0.0), height))
        value = np.uint32(min(np.rint(pz), 65535.0))
        for r in range(r0, r1):
            for c in range(c0, c1):
                t = r * width + c
                if value < zbuf[t]:
                    zbuf[t] = value
    for t in range(zbuf.size):
        out[t] = 0 if zbuf[t] == 0xFFFFFFFF else zbuf[t]


@dataclass(frozen=True)
class Intrinsics:
    """A pinhole camera: image size in pixels and the focal lengths / principal point of ``K``."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_k(cls, k: Sequence[float], width: int, height: int) -> "Intrinsics":
        """From the row-major 3 x 3 ``K`` of a ``sensor_msgs/CameraInfo``."""
        return cls(int(width), int(height), float(k[0]), float(k[4]), float(k[2]), float(k[5]))

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


class DepthRegistration:
    """Maps 16-bit depth images (millimetres, 0 = no reading) of the depth camera into the colour camera.

    ``rotation`` (3 x 3, row-major or nested) and ``translation_m`` take a point from the depth camera's frame into
    the colour camera's frame.  The registered value of a pixel is the range along the colour camera's optical axis,
    so the colour image, its ``K`` and the registered depth form a pinhole RGB-D pair.  The per-pixel rays are
    computed once; :meth:`register` costs one compiled pass over the depth image.
    """

    def __init__(self, depth: Intrinsics, color: Intrinsics, rotation: Sequence[float],
                 translation_m: Sequence[float], distortion: Sequence[float] = ()):
        self.depth, self.color = depth, color
        self.rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.asarray(translation_m, dtype=np.float64).reshape(3)
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
        # Ray of every depth pixel, already rotated into the colour frame: x_colour = z * (R ray) + t, so only the
        # scale by z and the shift by t remain per frame.  With lens distortion the ray is the undistorted one.
        u, v = np.meshgrid(np.arange(depth.width, dtype=np.float64), np.arange(depth.height, dtype=np.float64))
        if np.any(self.distortion):
            import cv2
            pixels = np.stack([u.ravel(), v.ravel()], axis=-1).reshape(-1, 1, 2)
            xy = cv2.undistortPoints(pixels, depth.matrix, self.distortion).reshape(-1, 2)
            rays = np.column_stack([xy, np.ones(len(xy))])
        else:
            rays = np.stack([(u - depth.cx) / depth.fx, (v - depth.cy) / depth.fy, np.ones_like(u)], axis=-1)
        rays = (rays.reshape(-1, 3) @ self.rotation.T).astype(np.float32)
        self._rays = tuple(np.ascontiguousarray(rays[:, k]) for k in range(3))
        self._shift = tuple(np.float32(v * 1000.0) for v in self.translation)       # millimetres
        # A depth pixel is 1 / f_depth wide at unit range: its footprint in the colour image is
        # f_colour / f_depth * z / Z pixels (the rotation, a few milliradians, changes this by far less than a pixel).
        self._half = (np.float32(0.5 * color.fx / depth.fx), np.float32(0.5 * color.fy / depth.fy))
        self._colour = tuple(np.float32(v) for v in (color.fx, color.fy, color.cx, color.cy))
        self._zbuf = np.empty(color.height * color.width, dtype=np.uint32)

    def register(self, depth_mm: np.ndarray) -> np.ndarray:
        """The depth image (``depth.height`` x ``depth.width``, uint16 mm) seen from the colour camera.

        Returns a ``color.height`` x ``color.width`` uint16 image in millimetres; 0 where no depth pixel lands.
        """
        d, c = self.depth, self.color
        if depth_mm.shape != (d.height, d.width):
            raise ValueError(f"depth image is {depth_mm.shape[1]}x{depth_mm.shape[0]}, the calibration is for "
                             f"{d.width}x{d.height}")
        out = np.empty(c.height * c.width, dtype=np.uint16)
        self._zbuf.fill(_NONE)
        _scatter(np.ascontiguousarray(depth_mm, dtype=np.uint16).reshape(-1), *self._rays, *self._shift,
                 *self._colour, *self._half, np.float32(FOOTPRINT_MARGIN_PX), c.width, c.height, self._zbuf, out)
        return out.reshape(c.height, c.width)


def extrinsics_problems(rotation: Sequence[float], translation_m: Sequence[float]) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of a depth-to-colour calibration: a rotation that is not one (``R Rᵀ ≠ I`` or
    ``det R ≠ 1``) cannot be registered with; a baseline outside 5-100 mm is unusual for an RGB-D module."""
    R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    t = np.asarray(translation_m, dtype=np.float64).reshape(3)
    errors, warnings = [], []
    if not (np.allclose(R @ R.T, np.eye(3), atol=1e-3) and abs(np.linalg.det(R) - 1.0) < 1e-3):
        errors.append(f"the depth-to-colour rotation is not a rotation (det {np.linalg.det(R):.4f})")
    baseline_mm = 1000.0 * float(np.linalg.norm(t))
    if not 5.0 <= baseline_mm <= 100.0:
        warnings.append(f"the depth-to-colour baseline is {baseline_mm:.1f} mm (expected 5-100 mm)")
    return errors, warnings


QUADRANTS = ("top left", "top right", "bottom left", "bottom right")


def edge_alignment(gray: np.ndarray, depth_mm: np.ndarray, max_shift: int = 6, min_edges: int = 200
                   ) -> Dict[str, Optional[Tuple[int, int]]]:
    """Per image quadrant, the shift (dx, dy) in pixels that lays the depth edges of a registered pair best onto
    the colour edges (0, 0 when they agree), or None where it cannot be told: too few depth or colour edges, or a
    best shift on the border of the search (the true one may lie beyond it: no number is claimed).

    Depth edges are jumps of more than 5 % of the range between neighbouring readings; colour edges come from
    Canny.  A shift is scored by the mean distance from the shifted depth edges to the nearest colour edge, each
    distance cut at ``max_shift`` + 1: a depth edge with no colour edge near it (a surface coloured like what is
    behind it) weighs the same at every shift instead of pulling the best one to the border."""
    import cv2
    colour_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150) > 0
    distance = np.minimum(cv2.distanceTransform((~colour_edges).astype(np.uint8), cv2.DIST_L2, 3), max_shift + 1)
    z = depth_mm.astype(np.float32)
    jump = np.zeros(z.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = z[:z.shape[0] - dy, :z.shape[1] - dx], z[dy:, dx:]
        edge = (a > 0) & (b > 0) & (np.abs(a - b) > 0.05 * np.minimum(a, b))
        jump[:z.shape[0] - dy, :z.shape[1] - dx] |= edge
    H, W = z.shape
    result: Dict[str, Optional[Tuple[int, int]]] = {}
    for name, (rows, cols) in zip(QUADRANTS, ((slice(0, H // 2), slice(0, W // 2)),
                                              (slice(0, H // 2), slice(W // 2, W)),
                                              (slice(H // 2, H), slice(0, W // 2)),
                                              (slice(H // 2, H), slice(W // 2, W)))):
        ys, xs = np.nonzero(jump[rows, cols])
        ys, xs = ys + rows.start, xs + cols.start
        inside = (ys >= max_shift) & (ys < H - max_shift) & (xs >= max_shift) & (xs < W - max_shift)
        ys, xs = ys[inside], xs[inside]
        if ys.size < min_edges or int(colour_edges[rows, cols].sum()) < min_edges:
            result[name] = None
            continue
        scores = {(dx, dy): float(distance[ys + dy, xs + dx].mean())
                  for dy in range(-max_shift, max_shift + 1) for dx in range(-max_shift, max_shift + 1)}
        best = min(scores, key=lambda s: (scores[s], abs(s[0]) + abs(s[1])))
        result[name] = None if max(map(abs, best)) == max_shift else best
    return result


class Rectifier:
    """Removes the lens distortion of the colour image, keeping its intrinsics (``K`` stays the published ``K``)."""

    def __init__(self, color: Intrinsics, distortion: Sequence[float]):
        import cv2
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
        self.identity = not np.any(self.distortion)
        self._maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if not self.identity:
            self._maps = cv2.initUndistortRectifyMap(color.matrix, self.distortion, None, color.matrix,
                                                     (color.width, color.height), cv2.CV_16SC2)

    def rectify(self, image: np.ndarray) -> np.ndarray:
        if self.identity:
            return image
        import cv2
        return cv2.remap(image, self._maps[0], self._maps[1], interpolation=cv2.INTER_LINEAR)
