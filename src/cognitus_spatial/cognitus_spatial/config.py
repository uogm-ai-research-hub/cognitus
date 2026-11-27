"""Every parameter the spatial reasoning layer reads, in one place.

This module, together with :mod:`depth_features`, :mod:`back_projection` and
:mod:`relations`, is the reference implementation of E. Arslan and N. Islam,
*Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception
and Decision* (papers/02-depth-aware-spatial-relations); the equation, table and
algorithm labels in the docstrings are that paper's.  The image-plane thresholds
are also those of srm-v1 (papers/01-real-time-spatial-relations).

Two groups of thresholds appear here and they are treated differently.  The
six image-plane thresholds act on pixel coordinates and are held fixed across
every experiment in this work, so that no difference the depth channel makes
can be explained by having re-tuned the image plane at the same time.  The six
metric thresholds act on metres and are fitted per corpus, because nobody
knows a priori how many centimetres of separation should count as one object
being in front of another.

A pixel threshold and a metric one are not interchangeable: a pixel subtends a
length that grows with range, so a fixed pixel radius means a different number
of centimetres at every distance, which is the reason the depth-aware
predicates state their thresholds in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SpatialConfig:
    """Thresholds of the box-based engines (srm-v1, srm-v2) and the camera model shared by every engine.

    Notes
    -----
    * The image-plane thresholds (``tau_x``, ``tau_y``, ``lambda_near``,
      ``eta_iou``, ``epsilon_contact``, ``delta_overlap``) are in pixels
      and are never fitted.
    * Metric thresholds are in metres and are fitted per corpus.
    * ``intrinsics`` is ``(fx, fy, cx, cy)``; if ``None``, they are
      computed at use time from the image dimensions assuming the default
      ``hfov_deg`` (60 °, a sane synthetic-data default; ORBBEC Dabai's
      67.9 ° factory intrinsics override this for real captures).
    """

    # --- Image-plane thresholds (pixels; held fixed, never fitted) ---
    tau_x: float = 30.0            # px: centroid separation for left/right
    tau_y: float = 30.0            # px: centroid separation for above/below
    lambda_near: float = 200.0     # px: image-plane proximity radius
    eta_iou: float = 0.1           # --- IoU required for overlap
    epsilon_contact: float = 20.0  # px: vertical gap allowed for contact
    delta_overlap: float = 10.0    # px: horizontal span required for contact

    # --- Metric depth thresholds (paper 02, Table 2, lower block) ---
    tau_d: float = 0.20            # m: depth-ordering tolerance
    lambda_3d: float = 0.50        # m: 3D-Euclidean near threshold
    epsilon_d: float = 0.10        # m: coplanar / same-depth tolerance
    epsilon_on: float = 0.15       # m: `on` co-depth tolerance

    # --- Reliability thresholds (paper 02, Eq. (4)) ---
    rho_min: float = 0.40          # minimum valid-depth ratio
    sigma_max: float = 0.30        # m: maximum dispersion for KNOWN

    # --- Sensor depth range (sensor working envelope; ORBBEC Dabai default) ---
    d_min: float = 0.30            # m
    d_max: float = 3.00            # m

    # --- Camera intrinsics (fx, fy, cx, cy); None => compute from image ---
    intrinsics: Optional[Tuple[float, float, float, float]] = None
    hfov_deg: float = 60.0         # default synthetic HFOV when intrinsics is None

    # --- Two-dimensional configuration: the depth stage is switched off ---
    # Every object is reported with no usable depth, which is the state the
    # framework already handles: the four directional predicates still fire,
    # the refined proximity and contact rules fall back to their image-plane
    # forms, and the six depth-only predicates abstain.  This is the control
    # the evaluation compares against, and running it through the same
    # pipeline, the same oracle and the same scorer as the depth-aware
    # configuration is what makes the comparison a single-factor one.
    depth_disabled: bool = False
