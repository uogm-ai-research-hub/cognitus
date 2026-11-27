"""RTAB-Map configured from a robot profile: the sensors the profile places decide how it maps and whether it can
recognise a place; no pictures in its database; its parameters under its namespace."""

import dataclasses
from pathlib import Path

import pytest

from cognitus_motion.mapping import DATABASE, NAMESPACE, recognises_places, rtabmap_params
from cognitus_motion.robot import load_profile

ROBOT = load_profile(str(Path(__file__).parent / "data" / "test_bot.yaml"))
CONFIG = Path(__file__).resolve().parents[1] / "config"


def rtabmap(robot, data_dir="/data"):
    params = rtabmap_params(robot, data_dir, CONFIG)
    assert list(params) == [NAMESPACE]                  # a node in a namespace is named by both in the file
    return params[NAMESPACE]


def test_a_lidar_and_a_depth_camera_map_with_scans_and_recognise_places_by_sight():
    p = rtabmap(ROBOT)
    r = p["rtabmap"]["ros__parameters"]
    assert r["subscribe_scan"] is True and r["subscribe_rgbd"] is True and "rgbd_sync" in p
    assert r["Reg/Strategy"] == "1" and r["Grid/Sensor"] == "0" and r["RGBD/NeighborLinkRefining"] == "true"
    assert r["database_path"] == f"/data/cognitus/{DATABASE}"
    assert r["Mem/BinDataKept"] == "false"               # no pictures (by design)
    assert r["odom_frame_id"] == "odom" and r["frame_id"] == "base_link" and r["publish_tf"] is True
    assert r["Mem/IncrementalMemory"] == "true" and int(r["Rtabmap/TimeThr"]) > 0
    fp = ROBOT.footprint                                 # its own outline never an obstacle, seen-through space free
    assert float(r["Grid/FootprintLength"]) == pytest.approx(fp.front + fp.rear)
    assert float(r["Grid/FootprintWidth"]) == pytest.approx(2 * fp.half_width)
    assert float(r["Grid/FootprintHeight"]) == pytest.approx(ROBOT.height) and r["Grid/RayTracing"] == "true"
    assert float(r["GridGlobal/FootprintRadius"]) == pytest.approx(min(fp.front, fp.rear, fp.half_width))
    assert float(r["GridGlobal/FootprintRadius"]) >= 1.5 * float(r["Grid/CellSize"])      # wide enough to act
    assert recognises_places(ROBOT)


def test_a_lidar_alone_maps_without_recognising_and_a_camera_alone_maps_from_depth():
    lidar_only = dataclasses.replace(ROBOT, camera=None)
    p = rtabmap(lidar_only)
    assert p["rtabmap"]["ros__parameters"]["subscribe_rgbd"] is False and "rgbd_sync" not in p
    assert not recognises_places(lidar_only)
    camera_only = dataclasses.replace(ROBOT, lidar=None)
    r = rtabmap(camera_only)["rtabmap"]["ros__parameters"]
    assert r["subscribe_scan"] is False and r["Reg/Strategy"] == "0" and r["Grid/Sensor"] == "1"
    assert float(r["Grid/MaxObstacleHeight"]) == pytest.approx(ROBOT.height + 0.05)
    with pytest.raises(ValueError, match="nothing to map with"):
        rtabmap_params(dataclasses.replace(ROBOT, lidar=None, camera=None), "/data", CONFIG)
