"""RTAB-Map configured for a robot: the template (``config/rtabmap.yaml``) adapted to the sensors its profile places
on the base, and the database path of this installation.

* a lidar and a depth camera (the reference): the lidar's scans refine the map (ICP) and make the occupancy grid,
  the camera's images let RTAB-Map recognise a place it has mapped before;
* a lidar only: the same map, but a place is not recognised by sight (a new map at every start);
* a depth camera only: the grid from depth (obstacles up to the robot's height), the map refined by the camera's
  features.

The camera RTAB-Map reads is COGNITUS's registered colour and depth (``/camera/...``, the core stack's camera
contract), not a driver's raw topics.  The result is plain data, written to a YAML file the nodes read."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from .navigation import installed_config, load_template
from .robot import RobotProfile

DATABASE = "rtabmap.db"
NAMESPACE = "rtabmap"                   # RTAB-Map's nodes, topics (/rtabmap/info ...) and services; /map is remapped


def rtabmap_params(robot: RobotProfile, data_dir: str, config: Optional[Path] = None) -> Dict:
    """The parameters of ``rgbd_sync`` and ``rtabmap`` for ``robot``, its database in ``<data_dir>/cognitus``
    (``config``: the folder of ``rtabmap.yaml``, the installed package's by default), under their namespace (a
    parameter file names a node in a namespace by both)."""
    params = load_template((config or installed_config().parent) / "rtabmap.yaml")
    lidar, camera = robot.lidar is not None, robot.camera is not None and bool(robot.camera.depth_topic)
    if not (lidar or camera):
        raise ValueError(f"the {robot.name} profile places neither a lidar nor a depth camera: nothing to map with")
    p = params["rtabmap"]["ros__parameters"]
    p["subscribe_scan"], p["subscribe_rgbd"] = lidar, camera
    p["Reg/Strategy"] = "1" if lidar else "0"
    p["RGBD/NeighborLinkRefining"] = "true" if lidar else "false"
    p["Grid/Sensor"] = "0" if lidar else "1"
    p["Grid/MaxObstacleHeight"] = f"{robot.height + 0.05:.2f}"
    fp = robot.footprint                              # the robot's own outline is never an obstacle
    p["Grid/FootprintLength"] = f"{fp.front + fp.rear:.2f}"
    p["Grid/FootprintWidth"] = f"{2 * fp.half_width:.2f}"
    p["Grid/FootprintHeight"] = f"{robot.height:.2f}"
    # the cells the robot's body has covered are free in the map: a circle of its inscribed radius round every pose
    # of its path (RTAB-Map clears it only when it is at least 1.5 cells wide)
    p["GridGlobal/FootprintRadius"] = f"{min(fp.front, fp.rear, fp.half_width):.3f}"
    p["database_path"] = str(Path(data_dir).expanduser() / "cognitus" / DATABASE)
    if not camera:
        del params["rgbd_sync"]
    return {NAMESPACE: params}


def recognises_places(robot: RobotProfile) -> bool:
    """Whether the robot can recognise a place it knows (RTAB-Map does so by sight: it needs the depth camera)."""
    return robot.camera is not None and bool(robot.camera.depth_topic)
