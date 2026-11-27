"""Named configurations: the paper's calibrated thresholds plus a sensor's range and noise.

The four metric relation thresholds and the two quality thresholds are the
values fitted on NYU Depth V2 in the paper's calibration stage.  ``d_min`` /
``d_max`` are not fitted: they are the range over which a sensor's depth is
trusted, so they belong to the camera, not to the method.

The tracking side of a profile is physical as well: the sensor's depth noise
(standard deviation ``a + b * z^2``, the error model of structured-light
depth cameras) and bounds on how fast the camera moves and turns.  Together
they say how far an object can appear to move between two frames.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict

from .config import SpatialConfig
from .gravity import mount_up
from .srm3 import PhysicalConfig
from .tracking import TrackingConfig

CALIBRATED_NYU = SpatialConfig(tau_d=0.15, lambda_3d=0.5, epsilon_d=0.1, epsilon_on=0.15,
                               rho_min=0.6, sigma_max=0.3)

PROFILES: Dict[str, SpatialConfig] = {
    # ORBBEC Dabai on the LIMO Pro: structured-light, reliable 0.3-3 m.
    "limo_dabai": replace(CALIBRATED_NYU, d_min=0.3, d_max=3.0),
    # Kinect v1 recordings of NYU Depth V2 raw: reliable 0.5-5 m.
    "nyu_kinect": replace(CALIBRATED_NYU, d_min=0.5, d_max=5.0),
    # The LiDAR of the iPad Pro in Apple's ARKitScenes, its high-confidence depth only (tools/scenes/arkitscenes.py).
    # Measured on ten Validation scans: that depth starts at 0.32 m (0.5th percentile); beyond 3.5 m the disagreement
    # between frames rises by a third within a quarter metre and a fifth of the points disagree by more than 5 cm
    # (1.7 % of the depth lies there).
    "arkit_lidar": replace(CALIBRATED_NYU, d_min=0.3, d_max=3.5),
    # The Structure Sensor of ScanNet v2 (tools/scenes/scannet_sens.py): structured light like the Kinect v1, its depth
    # trusted from 0.3 to 3.5 m.
    "scannet_structure": replace(CALIBRATED_NYU, d_min=0.3, d_max=3.5),
    # OpenEQA's HM3D episodes rendered with habitat-sim (tools/scenes/hm3d.py): exact depth, trusted over the range
    # the ScanNet episodes are, 0.3 to 3.5 m, so that both sources see as far.
    "hm3d_render": replace(CALIBRATED_NYU, d_min=0.3, d_max=3.5),
}


# Kinect v1 class structured-light noise: about 1.5 mm at 0.5 m, 4 cm at 5 m.  The Dabai uses the same
# principle and the model until perception measures the camera's own law with its mount (mount.py).
STRUCTURED_LIGHT_NOISE = (0.0011, 0.0016)

# ARKit LiDAR (ten ARKitScenes Validation scans, 13.9 million points): depth carried by the recorded poses into the
# frame 0.3 s later and compared with that frame's depth disagrees by a robust std of 3.2 mm at 0.4 m, 8.8 mm at
# 1.1 m and 17 mm at 3.1 m, growing about linearly as time-of-flight error does; per frame that is the std over the
# square root of two (pose error included, so an upper bound).  The quadratic law fitted to it, weighted by where the
# depth lies, stays within a quarter of it from 0.75 to 2.5 m and above it farther out.
LIDAR_NOISE = (0.0032, 0.0014)

# Depth rendered from a mesh is exact up to its storage: 16-bit millimetres (tools/scenes/hm3d_poses.py), whose
# rounding has a std of 1 mm / sqrt(12).  Every tolerance built on the noise keeps its own floor above it.
RENDER_NOISE = (0.001 / 12 ** 0.5, 0.0)

TRACKING: Dict[str, TrackingConfig] = {
    # a small indoor robot; the bounds sit above its top linear and turning speeds
    "limo_dabai": TrackingConfig(depth_noise=STRUCTURED_LIGHT_NOISE, max_speed_mps=1.0, max_turn_rate_rps=2.0),
    # a hand-held camera walked through a room
    "nyu_kinect": TrackingConfig(depth_noise=STRUCTURED_LIGHT_NOISE, max_speed_mps=1.0, max_turn_rate_rps=2.0),
    # an iPad walked through a room: its recorded poses reach 2.19 m/s and 4.1 rad/s between two poses 0.1 s apart
    "arkit_lidar": TrackingConfig(depth_noise=LIDAR_NOISE, max_speed_mps=2.2, max_turn_rate_rps=4.2),
    # a Structure Sensor on an iPad walked through a room
    "scannet_structure": TrackingConfig(depth_noise=STRUCTURED_LIGHT_NOISE, max_speed_mps=1.0, max_turn_rate_rps=2.0),
    # OpenEQA's HM3D agent: between two kept frames 0.3 s apart (hm3d_poses over the 10,086 accepted frames of the 63
    # episodes, 2026-11-16) it moves at most 0.52 m in 3D (1.72 m/s: one 0.25 m step forward that goes down a stair,
    # 0.27 m across and 0.44 m down) and turns at most 15.0 degrees (0.88 rad/s; its action is a 15-degree turn);
    # the bounds sit above both
    "hm3d_render": TrackingConfig(depth_noise=RENDER_NOISE, max_speed_mps=1.8, max_turn_rate_rps=0.9),
}


# What srm-v3 takes from the sensor: the trusted depth range, gravity from the mount (None: estimated from the
# depth), and H0 for the ground root.  H0 sits 5 cm below the camera height: with H0 equal to the camera height
# finding the floor becomes a coin flip.  On the robot these are the assumption until perception has measured the
# mount from the floor (mount.py), which then replaces mount_up and H0.
PHYSICAL: Dict[str, PhysicalConfig] = {
    # assumed: the Dabai looks level (no pitch, no roll) from about 0.2 m above the floor
    "limo_dabai": PhysicalConfig(camera_height_min=0.15, depth_range=(0.3, 3.0), mount_up=tuple(mount_up(0.0))),
    # hand-held Kinect: gravity from the depth, the floor at least 0.85 m below the camera
    "nyu_kinect": PhysicalConfig(camera_height_min=0.85),
    # hand-held iPad: gravity from the depth; the camera is at least 0.82 m above the floor (the scan's mesh) in 95 %
    # of the frames, and H0 sits 5 cm below that
    "arkit_lidar": PhysicalConfig(camera_height_min=0.77, depth_range=(0.3, 3.5), noise=LIDAR_NOISE),
    # hand-held Structure Sensor: gravity from the depth; the camera is at least 1.25 m above the floor (the 0.5th
    # percentile of the scan's depth points in the map) in 95 % of the frames (30 validation scans, every 30th frame,
    # 1,743 frames, 2026-11-16), and H0 sits 5 cm below that
    "scannet_structure": PhysicalConfig(camera_height_min=1.20, depth_range=(0.3, 3.5)),
    # OpenEQA's HM3D agent: gravity from the depth; its camera is 1.00 m above the agent in every frame, and at least
    # 0.87 m above the floor under it in all but four of the 10,086 accepted frames (the 0.5th percentile is 1.00 m;
    # the four, 028 frames 93 to 96, stand on a stair tread 0.67 m below the camera), hm3d_poses' camera_position and
    # floor_y, 2026-11-16; H0 sits 5 cm below 0.87 m, so that a low surface is never taken for the floor in the
    # other frames
    "hm3d_render": PhysicalConfig(camera_height_min=0.82, depth_range=(0.3, 3.5), noise=RENDER_NOISE),
}


def physical(name: str, **overrides) -> PhysicalConfig:
    if name not in PHYSICAL:
        raise KeyError(f"unknown physical profile {name!r}; known: {sorted(PHYSICAL)}")
    return replace(PHYSICAL[name], **overrides)


def profile(name: str, **overrides) -> SpatialConfig:
    if name not in PROFILES:
        raise KeyError(f"unknown spatial profile {name!r}; known: {sorted(PROFILES)}")
    return replace(PROFILES[name], **overrides)


def tracking(name: str, **overrides) -> TrackingConfig:
    if name not in TRACKING:
        raise KeyError(f"unknown tracking profile {name!r}; known: {sorted(TRACKING)}")
    return replace(TRACKING[name], **overrides)
