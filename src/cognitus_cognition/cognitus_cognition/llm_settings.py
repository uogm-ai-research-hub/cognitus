"""The language model's mode and the cloud's API key, as the robot keeps them (two modes: local Ollama or Google
Gemini in the cloud).

* ``<settings_dir>/llm.json``: ``{"mode": "local" | "cloud"}``; no file, or one that cannot be read, is the
  caller's default: :data:`DEFAULT_MODE`, the cloud (the local model stays in the architecture
  but is not used on the LIMO Pro; a robot with more memory may choose it), or local in the PC simulation.
* ``<settings_dir>/secrets/google_api_key``: the key alone; the folder is private (0700), the file too (0600).
Both are written atomically (a temporary file renamed over the old one), so a reader never sees half of one.  The
settings folder is ``<data_dir>/cognitus``, which git ignores; the key is never logged, published on ROS (the
recorder keeps what is published) nor sent to a browser.  The Console writes them (its settings); the brain reads
them at start and whenever the Console announces a change (``/cognitus/settings/llm``, the mode only).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

MODES = ("local", "cloud")
DEFAULT_MODE = "cloud"
SETTINGS_FILE = "llm.json"
KEY_FILE = Path("secrets") / "google_api_key"


def read_mode(settings_dir, default: str = DEFAULT_MODE) -> str:
    """The mode kept in ``settings_dir`` (``default`` without a readable choice)."""
    try:
        mode = json.loads((Path(settings_dir) / SETTINGS_FILE).read_text()).get("mode")
    except (OSError, ValueError, AttributeError):
        return default
    return mode if mode in MODES else default


def read_key(settings_dir) -> str:
    """The cloud's API key ("" without one)."""
    try:
        return (Path(settings_dir) / KEY_FILE).read_text().strip()
    except OSError:
        return ""


def write(settings_dir, mode: str, key: Optional[str] = None) -> None:
    """Keep ``mode`` and, when given, a new ``key`` (atomically; the key's folder and file private)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    folder = Path(settings_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if key is not None:
        secrets = folder / KEY_FILE.parent
        secrets.mkdir(mode=0o700, exist_ok=True)
        os.chmod(secrets, 0o700)
        _atomic(folder / KEY_FILE, key.strip() + "\n", 0o600)
    _atomic(folder / SETTINGS_FILE, json.dumps({"mode": mode}) + "\n", 0o644)


def _atomic(path: Path, text: str, mode: int) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
