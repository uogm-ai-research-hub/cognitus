"""The language model's mode and the cloud's key on disk: the cloud without a choice (or the caller's default), the
key kept private and written atomically, a bad mode refused."""

import os
import stat

import pytest

from cognitus_cognition import llm_settings


def test_the_cloud_without_a_choice_and_the_key_kept_private(tmp_path):
    assert llm_settings.read_mode(tmp_path) == "cloud" and llm_settings.read_key(tmp_path) == ""
    assert llm_settings.read_mode(tmp_path, default="local") == "local"         # the PC simulation's default
    (tmp_path / "llm.json").write_text("not json")
    assert llm_settings.read_mode(tmp_path) == "cloud"
    llm_settings.write(tmp_path, "cloud", " AQ.example-key_0123456789 ")
    assert llm_settings.read_mode(tmp_path) == "cloud"
    assert llm_settings.read_key(tmp_path) == "AQ.example-key_0123456789"
    key = tmp_path / "secrets" / "google_api_key"
    assert stat.S_IMODE(os.stat(key).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(key.parent).st_mode) == 0o700
    llm_settings.write(tmp_path, "local")                            # the key stays when only the mode changes
    assert llm_settings.read_mode(tmp_path) == "local" and llm_settings.read_key(tmp_path)
    assert not [p for p in tmp_path.rglob(".*")]                    # no temporary file left
    with pytest.raises(ValueError):
        llm_settings.write(tmp_path, "remote")
