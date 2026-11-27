"""The scene graph message: a physical engine's message leaves out the edges its readers rebuild, and every reader
(brain, Console, recorder: all through ``msg_to_frame``) gets the engine's edges back exactly; a box engine's message
carries every edge; the image size, the intrinsics, the camera's pose in the map and the coarse depth view arrive as
sent.  ROS messages are replaced by small stand-ins."""

import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from cognitus_spatial import Detection
from cognitus_spatial.engines import engine


class Message:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class SceneGraph(Message):
    def __init__(self, **fields):
        self.relations, self.support = [], []
        self.width = self.height = self.depth_view_rows = self.depth_view_cols = 0
        self.intrinsics, self.camera_pose, self.depth_view = [], [], []
        super().__init__(**fields)


HEADER = Message(stamp=Message(sec=12, nanosec=500_000_000))


@pytest.fixture
def conversions(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    for name in ("builtin_interfaces", "geometry_msgs", "cognitus_msgs"):
        module(name)
    module("builtin_interfaces.msg", Time=Message)
    module("geometry_msgs.msg", Point=Message)
    module("cognitus_msgs.msg", SceneGraph=SceneGraph,
           **{n: Message for n in ("ContextTag", "ObjectObservation", "SpatialRelation", "SupportEdge")})
    monkeypatch.delitem(sys.modules, "cognitus_perception.conversions", raising=False)
    yield importlib.import_module("cognitus_perception.conversions")
    sys.modules.pop("cognitus_perception.conversions", None)


def scene_frame(name: str, index: int):
    """The perception chain's scene frame of one srm-v3 parity frame (NYU depth, YOLOE masks)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cognitus_spatial" / "test"))
    from test_srm_v3_parity import REFERENCE, frame_inputs
    rec, depth, K, masks = frame_inputs(index)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine(name).pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    return pipeline.process(None, depth, detections=detections)


def received(edges):
    """What a reader can tell of each edge: the pair, the label, unknown or the deciding value."""
    out = []
    for e in edges:
        v = float(e.attributes.get("value", math.nan))
        out.append((e.src_idx, e.dst_idx, e.label, e.attributes.get("state"), None if math.isnan(v) else v))
    return out


@pytest.mark.parametrize("name", ["srm-v3", "srm-v4"])
def test_a_physical_engine_sends_fewer_edges_and_every_reader_gets_them_all_back(conversions, name):
    frame = scene_frame(name, 7)
    msg = conversions.frame_to_msg(frame, HEADER, name)
    assert len(msg.relations) < len(frame.relations)
    again = conversions.msg_to_frame(msg)
    assert received(again.relations) == received(frame.relations)
    assert again.support == frame.support and again.gravity == frame.gravity and again.engine == name


def test_a_box_engine_sends_every_edge(conversions):
    frame = scene_frame("srm-v3", 7)
    msg = conversions.frame_to_msg(frame, HEADER, "srm-v2")
    assert len(msg.relations) == len(frame.relations)
    assert received(conversions.msg_to_frame(msg).relations) == received(frame.relations)


def test_the_camera_s_pose_intrinsics_and_depth_view_reach_the_reader(conversions):
    from cognitus_spatial import SceneFrame
    view = (np.arange(24 * 32, dtype=np.uint16) * 7).reshape(24, 32)
    frame = SceneFrame(3.0, 640, 480, intrinsics=(520.0, 521.0, 319.5, 239.5),
                       camera_pose=(1.0, 2.0, 0.2, 0.0, 0.0, 0.7071, 0.7071), depth_view=view)
    again = conversions.msg_to_frame(conversions.frame_to_msg(frame, HEADER, "srm-v4"))
    assert (again.width, again.height) == (640, 480)
    assert again.intrinsics == pytest.approx(frame.intrinsics) and again.camera_pose == pytest.approx(frame.camera_pose)
    assert again.depth_view.dtype == np.uint16 and np.array_equal(again.depth_view, view)
    bare = conversions.msg_to_frame(conversions.frame_to_msg(SceneFrame(3.0, 640, 480), HEADER, "srm-v4"))
    assert bare.intrinsics is None and bare.camera_pose is None and bare.depth_view is None      # not known: absent
