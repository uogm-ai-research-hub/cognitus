"""Write the built-in class names of an Ultralytics checkpoint, one per line, without torch or ultralytics.

    python tools/vocabulary/detector_names.py models/yolo/yoloe-26s-seg-pf.pt names.txt

The checkpoint is a zip archive whose ``data.pkl`` holds the model object; it is unpickled with stand-in classes (no
code from the file is run and no tensor is loaded) and the ``names`` dict is taken from it.  The output is the
``--labels`` input of ``build_vocabulary.py``.
"""

from __future__ import annotations

import pickle
import sys
import zipfile
from typing import Any, Dict, Optional

SAFE = {("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
        ("collections", "OrderedDict")}


class _Stub:
    """Stands in for every class the pickle names (modules, tensors, the model)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __setstate__(self, state):
        self.__dict__["_state"] = state


class _Loader(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(module, name) if (module, name) in SAFE else _Stub

    def persistent_load(self, pid):
        return None                           # tensor storages are not read


def _names(obj: Any, depth: int = 0) -> Optional[Dict[int, str]]:
    if depth > 8:
        return None
    if isinstance(obj, dict):
        names = obj.get("names")
        if isinstance(names, dict) and names and all(isinstance(v, str) for v in names.values()):
            return names
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    else:
        state = getattr(obj, "__dict__", {}).get("_state")
        children = [state] if state is not None else []
    for child in children:
        found = _names(child, depth + 1)
        if found:
            return found
    return None


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with zipfile.ZipFile(sys.argv[1]) as archive:
        pickled = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        names = _names(_Loader(archive.open(pickled)).load())
    if not names:
        sys.exit("no class names found in the checkpoint")
    with open(sys.argv[2], "w") as out:
        out.write("".join(names[k] + "\n" for k in sorted(names)))
    print(f"{len(names)} names")


if __name__ == "__main__":
    main()
