"""Replay: a recorded session played on its own clock, every overlay on the picture it was computed for."""

import asyncio
import json
import shutil
from pathlib import Path

from cognitus_console.replay import ReplaySource, resolve_sequence

FIXTURE = Path(__file__).parent / "data" / "kitchen_fixture"
ROOT = Path(__file__).resolve().parents[3]


class RecordingHub:
    def __init__(self):
        self.activated = False
        self.messages = []          # the session's messages
        self.selector = []          # library and player
        self.restarts = 0
        self.hellos = 0

    def publish(self, msg):
        (self.selector if msg["type"] in ("library", "player") else self.messages).append(msg)

    def restart(self):
        self.restarts += 1

    def refresh_hello(self):
        self.hellos += 1


def test_sequence_paths_resolve(tmp_path):
    assert resolve_sequence("sequence", tmp_path, ROOT) == tmp_path / "sequence"
    assert resolve_sequence(str(tmp_path), Path("x"), ROOT) == tmp_path
    assert resolve_sequence("/workspace/data/sequences_full/k", tmp_path, ROOT) == ROOT / "data/sequences_full/k"
    assert resolve_sequence(None, tmp_path, ROOT) is None and resolve_sequence("", tmp_path, ROOT) is None


def test_a_live_session_without_a_sequence_replays_without_pictures(tmp_path):
    session = tmp_path / "live-20261006-101500"
    shutil.copytree(FIXTURE, session)
    shutil.rmtree(session / "sequence")
    meta = json.loads((session / "meta.json").read_text())
    meta.update(sequence=None, input="camera", platform=None)
    (session / "meta.json").write_text(json.dumps(meta))
    source = ReplaySource(session, ROOT)
    frames = [m for _, m in source.messages if m["type"] == "frame"]
    assert frames and all(f["image"]["rgb"] is None and f["image"]["depth"] is None for f in frames)
    assert all(h["image"] is None for _, m in source.messages if m["type"] == "search" for h in m["found"])
    assert source.rgb(313) is None and source.depth(313) is None
    assert source.thumbnail(session.name) is None
    assert any(m["type"] == "speech" for _, m in source.messages)


def test_hello_describes_the_session():
    info = ReplaySource(FIXTURE, ROOT).info()
    assert info["mode"] == "replay" and info["title"] == "Kitchen" and info["scene"] == "kitchen_0010"
    assert info["source"] == "fixture · replay 0.5×" and info["engine"] == "srm-v3"
    assert info["sensor"] == "Microsoft Kinect v1" and info["detector"] == "yoloe-11s-seg-pf"
    assert info["camera"]["size"] == [640, 480] and info["camera"]["hfov_half_deg"] == 32.03
    assert info["duration_s"] == 16.1                       # the last answer ends at 15.3 s, + 0.8 s
    assert info["depth_range_m"] == [0.5, 5.0]
    assert info["capabilities"] == {"ask": False, "stop": False, "audio": False, "desktop": False,
                                    "sleep": False}


def test_messages_are_time_ordered_strict_json():
    source = ReplaySource(FIXTURE, ROOT)
    times = [t for t, _ in source.messages]
    assert times == sorted(times)
    for t, msg in source.messages:
        assert msg["t"] == round(t, 3)
        json.dumps(msg, allow_nan=False)
    kinds = {msg["type"] for _, msg in source.messages}
    assert kinds == {"frame", "state", "speech", "question", "search"}


def test_each_graph_is_drawn_on_the_frame_captured_for_it():
    source = ReplaySource(FIXTURE, ROOT)
    frames = [m for _, m in source.messages if m["type"] == "frame"]
    graphs = [json.loads(line) for line in (FIXTURE / "graphs.jsonl").read_text().splitlines()]
    assert len(frames) == len(graphs) == 10
    for g, f in zip(graphs, frames):
        assert f["image"] == {"rgb": f"/media/rgb/{g['frame']}.jpg", "depth": f"/media/depth/{g['frame']}.jpg",
                              "size": [640, 480]}
        assert f["captured"] == g["captured"]
    assert [f["seq"] for f in frames] == list(range(1, 11))


def test_a_search_shows_the_view_it_was_found_in_until_its_answer_ends():
    source = ReplaySource(FIXTURE, ROOT)
    found, missed = [m for _, m in source.messages if m["type"] == "search"]
    assert found["found"][0]["image"] == "/media/rgb/365.jpg" and found["until"] == 10.8   # answer 7.6 + 2.6 + 0.6
    assert missed["found"] == [] and missed["until"] == 15.9
    speech = [m for _, m in source.messages if m["type"] == "speech"]
    assert [s["tone"] for s in speech] == [None, "found", "unsure"]
    assert [s["kind"] for s in speech] == ["greeting", "answer", "answer"]
    assert speech[0]["question"] is None and speech[1]["question"] == "where is the bowl?"
    assert all(s["audio"] is None for s in speech)


def test_audio_is_offered_only_when_asked_for(tmp_path):
    session = tmp_path / "session"
    shutil.copytree(FIXTURE, session, ignore=shutil.ignore_patterns("sequence"))
    meta = json.loads((FIXTURE / "meta.json").read_text())
    meta["sequence"] = str((FIXTURE / "sequence").resolve())
    (session / "meta.json").write_text(json.dumps(meta))
    lines = [json.loads(x) for x in (session / "speech.jsonl").read_text().splitlines()]
    lines[0]["wav"] = "audio/speech_000.wav"
    (session / "speech.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (session / "audio").mkdir()
    (session / "audio" / "speech_000.wav").write_bytes(b"RIFF")
    quiet = ReplaySource(session, ROOT)
    assert quiet.audio("speech_000.wav") is None
    loud = ReplaySource(session, ROOT, audio=True)
    greeting = next(m for _, m in loud.messages if m["type"] == "speech")
    assert greeting["audio"] == "/media/audio/speech_000.wav"
    assert loud.audio("speech_000.wav") == (session / "audio" / "speech_000.wav").resolve()
    assert loud.audio("../meta.json") is None
    assert loud.info()["capabilities"]["audio"] is True
    assert loud.rgb(313).shape == (240, 320, 3)              # the sequence path was absolute


def test_images_come_from_the_sequence():
    source = ReplaySource(FIXTURE, ROOT)
    assert source.rgb(313).shape == (240, 320, 3)
    depth = source.depth(313)
    assert depth.shape == (240, 320) and 0.3 < float(depth.max()) < 10.0     # metres
    assert source.rgb(1) is None and source.depth(1) is None
    assert source.ask() == "ask is not available in replay"


def test_playback_at_speed_20_keeps_session_time():
    async def run():
        source = ReplaySource(FIXTURE, ROOT, speed=20.0, autostart=True)
        hub = RecordingHub()
        loop = asyncio.get_running_loop()
        started = loop.time()
        await source.start(hub)
        assert hub.activated
        await source._task
        return hub, loop.time() - started

    hub, elapsed = asyncio.run(run())
    assert 15.3 / 20 - 0.05 <= elapsed < 15.3 / 20 + 1.0   # the last message is at 15.3 s of session time
    kinds = [m["type"] for m in hub.messages]
    firsts = sorted({k: kinds.index(k) for k in kinds}.items(), key=lambda kv: kv[1])
    assert [k for k, _ in firsts] == ["state", "frame", "speech", "question", "search"]
    times = [m["t"] for m in hub.messages]
    assert times == sorted(times) and hub.restarts == 0


def test_a_looping_replay_restarts_as_a_new_epoch():
    async def run():
        source = ReplaySource(FIXTURE, ROOT, speed=100.0, loop=True)
        hub = RecordingHub()
        await source.start(hub)
        assert source.clock() == 0.0 and source._task is None     # waits for Activate
        source.activate()
        for _ in range(100):
            await asyncio.sleep(0.05)
            if hub.restarts:
                break
        clock = source.clock()
        await source.stop()
        return hub, clock

    hub, clock = asyncio.run(run())
    assert hub.restarts >= 1 and clock < 16.1


def test_the_sessions_next_to_a_replay_are_its_library(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / "b_session")
    shutil.copytree(FIXTURE, tmp_path / "a_session")
    (tmp_path / "not_a_session").mkdir()
    source = ReplaySource(tmp_path / "b_session", ROOT)
    library = source.library()
    assert library["kind"] == "sessions"
    assert [i["id"] for i in library["items"]] == ["a_session", "b_session"]
    item = library["items"][0]
    assert item == {"id": "a_session", "title": "Kitchen", "room": "kitchen", "duration_s": 14.0,
                    "thumbnail": "/media/thumb/a_session.jpg"}
    assert source.thumbnail("a_session").shape == (240, 320, 3)
    assert source.thumbnail("not_a_session") is None
    player = source.player()
    assert (player["source"], player["scene"], player["state"]) == ("replay", "b_session", "stopped")
    assert player["duration_s"] == 16.1


def test_a_finished_replay_stops_at_its_end_and_plays_again_from_the_start():
    async def run():
        source = ReplaySource(FIXTURE, ROOT, speed=50.0, autostart=True)
        hub = RecordingHub()
        await source.start(hub)
        await source._task
        ended = (source.state, source.clock(), source.speed, hub.selector[-1]["state"])
        source.scene("play", None, False)
        restarted = (hub.restarts, source.state, source.clock() < 0.5)
        await source.stop()
        return ended, restarted

    ended, restarted = asyncio.run(run())
    assert ended == ("stopped", 16.1, 0.0, "stopped")
    assert restarted == (1, "playing", True)
