"""The test sessions are part of the repository: pictures boosted while they are served are not kept next to them."""

import pytest

from cognitus_console import server


@pytest.fixture(autouse=True)
def _no_kept_pictures(monkeypatch):
    monkeypatch.setattr(server, "KEEP_ENHANCED", False)
