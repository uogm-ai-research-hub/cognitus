"""Adapters from a robot's own base status message to :class:`~cognitus_motion.robot.BaseState`.

One module per vendor protocol; a robot profile names its adapter (``adapter: <module>``).  Each module defines:

* ``MESSAGE``: the status message type as ``"package.msg:Type"`` (imported only when the adapter runs);
* ``TOPIC``: where the base driver publishes it;
* ``to_state(msg) -> BaseState``.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def adapter(name: str) -> ModuleType:
    """The adapter module ``name`` (``ValueError`` for a name that is not a module of this package)."""
    if not name.isidentifier():
        raise ValueError(f"not an adapter name: {name!r}")
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as e:
        raise ValueError(f"no base adapter {name!r}") from e


def message_type(module: ModuleType):
    """The message class an adapter reads."""
    package, _, kind = module.MESSAGE.partition(":")
    return getattr(importlib.import_module(package), kind)
