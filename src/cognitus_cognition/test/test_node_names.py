"""No ROS node of COGNITUS shadows a name rclpy's Node uses itself: the node tests run on stand-ins, which do not have
rclpy's internals, so a method called like one of them (``_context`` once: rclpy keeps its Context there) passed every
test and crashed the brain on the robot at its first turn."""

import ast
import inspect
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]


def rclpy_names():
    node = pytest.importorskip("rclpy.node")
    if not inspect.isclass(getattr(node, "Node", None)) or not hasattr(node.Node, "create_subscription"):
        pytest.skip("rclpy is a stand-in here")
    tree = ast.parse(inspect.getsource(node.Node))
    assigned = {t.attr for a in ast.walk(tree) if isinstance(a, (ast.Assign, ast.AnnAssign))
                for t in (a.targets if isinstance(a, ast.Assign) else [a.target])
                if isinstance(t, ast.Attribute) and getattr(t.value, "id", "") == "self"}
    return assigned | set(dir(node.Node))


def test_no_node_class_reuses_a_name_of_rclpys_node():
    taken = rclpy_names()
    clashes = []
    for path in sorted(SRC.glob("*/*/*.py")):
        tree = ast.parse(path.read_text())
        for cls in (c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)):
            if not any(getattr(b, "id", getattr(b, "attr", "")) in ("Node", "LeanNode") for b in cls.bases):
                continue
            mine = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
            mine |= {t.attr for a in ast.walk(cls) if isinstance(a, ast.Assign) for t in a.targets
                     if isinstance(t, ast.Attribute) and getattr(t.value, "id", "") == "self"}
            clashes += [f"{path.name}:{cls.name}.{name}" for name in sorted(mine & taken)   # public ones are
                        if name.startswith("_") and not name.startswith("__")]          # overridden on purpose
    assert clashes == []
