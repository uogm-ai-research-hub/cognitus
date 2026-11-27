"""The voice nodes fall back to the devices the echo canceller wraps once the sound server no longer has it."""

import subprocess
import types

from cognitus_voice import pulse


def test_the_echo_cancelled_device_gives_way_to_its_master_only_when_it_is_gone(monkeypatch):
    listed = {"sources": "1\talsa_input.usb\tmodule-alsa-card.c\n9\tkogi_mic_ec\tmodule-echo-cancel.c\n"}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(stdout=listed.get(cmd[-1], "")))
    monkeypatch.setenv("PULSE_SOURCE", "kogi_mic_ec")
    monkeypatch.setenv("COGNITUS_MIC_MASTER", "alsa_input.usb")
    assert pulse.listed("sources", "kogi_mic_ec") and pulse.fall_back("sources") == ""   # still there: kept
    listed["sources"] = "1\talsa_input.usb\tmodule-alsa-card.c\n"                         # the sound server restarted
    assert pulse.fall_back("sources") == "alsa_input.usb"
    assert pulse.fall_back("sources") == ""                                              # once
    monkeypatch.setenv("PULSE_SINK", "alsa_output.hdmi")                                 # not the canceller's
    monkeypatch.setenv("COGNITUS_SPEAKER_MASTER", "alsa_output.hdmi")
    assert pulse.fall_back("sinks") == ""


def test_the_canceller_is_loaded_again_and_used_once_both_its_devices_are_back(monkeypatch):
    server = {"sources": ["alsa_input.usb"], "sinks": ["alsa_output.hdmi"]}
    loads = []

    def run(cmd, **kw):
        if cmd[1] == "load-module":
            loads.append(cmd)
            server["sources"].append("kogi_mic_ec")
            server["sinks"].append("kogi_speaker_ec")
        return types.SimpleNamespace(stdout="".join(f"{i}\t{n}\tm\n" for i, n in enumerate(server.get(cmd[-1], []))))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("COGNITUS_MIC_MASTER", "alsa_input.usb")
    monkeypatch.setenv("COGNITUS_SPEAKER_MASTER", "alsa_output.hdmi")
    monkeypatch.setenv("PULSE_SOURCE", "kogi_mic_ec")
    monkeypatch.setenv("PULSE_SINK", "kogi_speaker_ec")
    assert pulse.changed("sources") == "gone" and pulse.changed("sinks") == "gone"      # the screen's output went
    assert pulse.changed("sources") == "" and pulse.changed("sinks") == ""              # said once
    assert pulse.changed("sinks") == ""                                   # only the speech node loads it again
    assert loads == []
    assert pulse.changed("sources", reload=True) == "back" and len(loads) == 1
    (cmd,) = loads
    assert "source_master=alsa_input.usb" in cmd and "sink_master=alsa_output.hdmi" in cmd
    assert f'aec_args="{pulse.EC_ARGS}"' in cmd
    assert pulse.changed("sinks") == "back"
    assert (pulse.os.environ["PULSE_SOURCE"], pulse.os.environ["PULSE_SINK"]) == ("kogi_mic_ec", "kogi_speaker_ec")
    assert pulse.load_canceller("alsa_input.usb", "alsa_output.hdmi") and len(loads) == 1   # loaded once


def test_a_canceller_unloaded_while_its_devices_stay_is_loaded_again_at_once(monkeypatch):
    server = {"sources": ["alsa_input.usb"], "sinks": ["alsa_output.hdmi"]}
    loads = []

    def run(cmd, **kw):
        if cmd[1] == "load-module":
            loads.append(cmd)
            server["sources"].append("kogi_mic_ec")
            server["sinks"].append("kogi_speaker_ec")
        return types.SimpleNamespace(stdout="".join(f"{i}\t{n}\tm\n" for i, n in enumerate(server.get(cmd[-1], []))))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("COGNITUS_MIC_MASTER", "alsa_input.usb")
    monkeypatch.setenv("COGNITUS_SPEAKER_MASTER", "alsa_output.hdmi")
    monkeypatch.setenv("PULSE_SOURCE", "kogi_mic_ec")
    # the module's removal came as one burst: the one change the speech node sees falls back and loads it again
    assert pulse.changed("sources", reload=True) == "back" and len(loads) == 1
    assert pulse.os.environ["PULSE_SOURCE"] == "kogi_mic_ec"


def test_without_both_devices_the_canceller_is_not_loaded(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd) or types.SimpleNamespace(
        stdout="1\talsa_input.usb\tm\n" if cmd[-1] == "sources" else ""))
    assert not pulse.load_canceller("alsa_input.usb", "alsa_output.hdmi")
    assert all(c[1] != "load-module" for c in calls)
    assert pulse.main(["load", "alsa_input.usb", "alsa_output.hdmi"]) == 1 and pulse.main([]) == 2
