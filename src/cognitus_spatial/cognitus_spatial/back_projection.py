"""Inverse perspective projection for the depth-aware box pipeline (the depth-aware method, srm-v2,
papers/02-depth-aware-spatial-relations, whose own name for it was "V4", not the product's srm-v4).

Implements the back-projection of the depth-aware method (Eq. (3)):

.. math::

   \\pi^{-1}(u, v, d) = \\Big(\\frac{(u - c_x) d}{f_x},\\; \\frac{(v - c_y) d}{f_y},\\; d\\Big),

with the camera intrinsics matrix

.. math::

   K = \\begin{bmatrix}
       f_x & 0 & c_x \\\\
       0 & f_y & c_y \\\\
       0 & 0   & 1
   \\end{bmatrix}.

The forward projection is the standard pinhole model
:math:`\\pi(X, Y, Z) = (f_x X / Z + c_x,\\; f_y Y / Z + c_y)`.  The two
helpers in this module (the inverse at a pixel and at a box centre) are pure NumPy and depend on nothing else.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def make_intrinsics(width: int, height: int, hfov_deg: float = 60.0) -> np.ndarray:
    """Synthesize a square-pixel pinhole intrinsics matrix from image size.

    The returned matrix has

    * ``fx = fy = (width / 2) / tan(hfov / 2)``: square pixels, single
      focal length;
    * ``cx = (width - 1) / 2``;
    * ``cy = (height - 1) / 2``.

    This is appropriate for synthetic data where no calibration is
    available.  For real captures, the ORBBEC Dabai factory calibration
    overrides this default.

    Parameters
    ----------
    width, height
        Image dimensions in pixels.
    hfov_deg
        Horizontal field of view in degrees.  ORBBEC Dabai factory value
        is 67.9 °; the default 60 ° is appropriate for generic synthetic
        scenes.

    Returns
    -------
    np.ndarray
        A ``(3, 3)`` NumPy array (dtype ``float64``).

    Raises
    ------
    ValueError
        If ``width`` or ``height`` is not positive, or ``hfov_deg`` is
        outside ``(0, 180)``.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got ({width}, {height}).")
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError(f"hfov_deg must be in (0, 180), got {hfov_deg}.")
    hfov_rad = math.radians(hfov_deg)
    fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
    fy = fx
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    K = np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return K


def back_project(u: float, v: float, d: float, K: np.ndarray) -> Tuple[float, float, float]:
    """Back-project a single image-plane sample ``(u, v, d)`` to 3D.

    The inverse projection of Eq. (3) at one pixel.

    Parameters
    ----------
    u, v
        Image coordinates in pixels.
    d
        Depth in metres.
    K
        ``(3, 3)`` camera intrinsics matrix.

    Returns
    -------
    tuple of float
        The 3D point ``(X, Y, Z)`` with ``Z == d``.

    Raises
    ------
    ValueError
        If ``K`` is not 3 x 3 or has a zero focal length.
    """
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got shape {K.shape}.")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("Both fx and fy must be non-zero.")
    X = (float(u) - cx) * float(d) / fx
    Y = (float(v) - cy) * float(d) / fy
    Z = float(d)
    return (X, Y, Z)


def back_project_centroid(
    bbox: Tuple[float, float, float, float],
    depth_value: float,
    K: np.ndarray,
) -> np.ndarray:
    """Back-project the centroid of a 2D AABB at a given depth.

    Implements Eq. (3): the back-projected 3D centroid of a detection is
    obtained by inverse-projecting the bbox centroid through ``K`` at the
    detection's median depth ``d_i^{p50}``.

    Parameters
    ----------
    bbox
        ``(x_min, y_min, x_max, y_max)`` in pixels.
    depth_value
        Median (or otherwise representative) depth in metres.
    K
        ``(3, 3)`` intrinsics matrix.

    Returns
    -------
    np.ndarray
        Length-3 NumPy array ``[X, Y, Z]``.
    """
    x_min, y_min, x_max, y_max = bbox
    u = 0.5 * (float(x_min) + float(x_max))
    v = 0.5 * (float(y_min) + float(y_max))
    X, Y, Z = back_project(u, v, depth_value, K)
    return np.array([X, Y, Z], dtype=np.float64)
