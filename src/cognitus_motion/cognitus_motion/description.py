"""The robot described as a URDF from its profile, for ``robot_state_publisher``: ``base_link`` with the outline and
height as its shape, the lidar and the camera where the profile places them (the camera with the pitch, roll and
height perception measured from the floor, followed while the robot runs by ``description_node``, so the depth cloud
the costmaps and the collision monitor read sits on the floor the drop detector measures: ``base_link`` is the
robot's footprint on the floor, and the camera driver's frames sit at its link's height), and the frames the
drivers publish in that are fixed on the base.  One standard publisher of every fixed transform, and a model any ROS
tool can draw."""

from __future__ import annotations

import math
from typing import Optional, Tuple
from xml.sax.saxutils import quoteattr

from .robot import RobotProfile


def _joint(child: str, x: float = 0.0, y: float = 0.0, z: float = 0.0, roll: float = 0.0, pitch: float = 0.0,
           yaw: float = 0.0) -> str:
    return (f'  <link name={quoteattr(child)}/>\n'
            f'  <joint name={quoteattr("base_to_" + child)} type="fixed">\n'
            f'    <parent link="base_link"/>\n    <child link={quoteattr(child)}/>\n'
            f'    <origin xyz="{x:.4f} {y:.4f} {z:.4f}" rpy="{roll:.6f} {pitch:.6f} {yaw:.6f}"/>\n'
            f'  </joint>\n')


def camera_tilt(pitch_deg: float, roll_deg: float) -> Tuple[float, float]:
    """``(roll, pitch)`` in radians of the camera link on the base (ROS: pitch + nose down, roll + left side up) from
    the mount perception measures (``pitch_deg`` down, ``roll_deg`` as :func:`cognitus_spatial.gravity.mount_up`
    defines it)."""
    return -math.radians(roll_deg), math.radians(pitch_deg)


def urdf(robot: RobotProfile, camera_roll: float = 0.0, camera_pitch: float = 0.0,
         camera_z: Optional[float] = None) -> str:
    """The URDF of ``robot``; ``camera_roll`` and ``camera_pitch`` (radians, ROS: pitch + nose down) are the camera's
    measured tilt on the base, ``camera_z`` its measured height above the floor (None: the profile's, before it is
    measured)."""
    fp = robot.footprint
    length, width = fp.front + fp.rear, 2 * fp.half_width
    centre = (fp.front - fp.rear) / 2
    body = (f'  <link name="base_link">\n    <visual>\n'
            f'      <origin xyz="{centre:.4f} 0 {robot.height / 2:.4f}"/>\n'
            f'      <geometry><box size="{length:.4f} {width:.4f} {robot.height:.4f}"/></geometry>\n'
            f'    </visual>\n  </link>\n')
    parts = [body]
    if robot.lidar is not None:
        lidar = robot.lidar
        parts.append(_joint(lidar.frame, lidar.x, lidar.y, lidar.z, yaw=lidar.yaw))
    if robot.camera is not None:
        camera = robot.camera
        z = camera.z if camera_z is None else camera_z
        parts.append(_joint(camera.frame, camera.x, camera.y, z, camera_roll, camera_pitch, camera.yaw))
    parts += [_joint(frame) for frame in robot.fixed_frames]
    return f'<?xml version="1.0"?>\n<robot name={quoteattr(robot.name)}>\n' + "".join(parts) + "</robot>\n"
