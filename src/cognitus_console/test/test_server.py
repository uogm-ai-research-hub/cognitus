"""The Console server: assets, images as URLs, and the WebSocket protocol, against the fixture replay."""

import asyncio
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from cognitus_console.replay import ReplaySource
from cognitus_console.server import (HUB, Hub, _Client, colourise_depth, enhance_live, enhanced_frame, inside, make_app,
                                     read_credits)
from cognitus_console.state import (camera_message, conversation_message, onboarding_message, platform_message,
                                    recording_message)

FIXTURE = Path(__file__).parent / "data" / "kitchen_fixture"
ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "src" / "cognitus_cognition" / "test" / "data" / "platform_limo_pro.json"


def web_dir(tmp_path: Path) -> Path:
    web = tmp_path / "web"
    (web / "panels").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>COGNITUS Console</title>")
    (web / "app.js").write_text("export const x = 1;")
    (web / "panels" / "radar.js").write_text("export const deps = [];")
    (tmp_path / "secret.txt").write_text("no")
    return web


def serve(source, web: Path, body):
    async def run():
        async with TestClient(TestServer(make_app(source, ROOT, web))) as client:
            return await body(client)
    return asyncio.run(run())


async def receive(ws, timeout: float = 3.0) -> dict:
    return json.loads(await ws.receive_str(timeout=timeout))


def test_front_end_fonts_and_logo_are_served(tmp_path):
    async def body(client):
        r = await client.get("/?layout=robot&view=face")
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/html")
        r = await client.get("/web/app.js")
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/javascript")
        assert (await client.get("/web/panels/radar.js")).status == 200
        assert (await client.get("/web/missing.js")).status == 404
        r = await client.get("/fonts/Inter-SemiBold.ttf")
        assert r.status == 200 and r.headers["Content-Type"] == "font/ttf" and len(await r.read()) > 10000
        assert (await client.get("/fonts/JetBrainsMono-Medium.ttf")).status == 200
        assert (await client.get("/fonts/Nope.ttf")).status == 404
        r = await client.get("/brand/logo.png")
        assert r.status == 200 and r.headers["Content-Type"] == "image/png"
        assert (await client.get("/media/audio/speech_000.wav")).status == 404      # replay without --audio
    serve(ReplaySource(FIXTURE, ROOT), web_dir(tmp_path), body)


def test_files_outside_a_directory_are_never_served(tmp_path):
    web = web_dir(tmp_path)
    assert inside(web, "app.js") == (web / "app.js").resolve()
    assert inside(web, "../secret.txt") is None and inside(web, "/etc/passwd") is None and inside(web, "panels") is None


def test_camera_and_depth_images_are_served_as_urls(tmp_path):
    async def body(client):
        r = await client.get("/media/rgb/313.jpg")
        assert r.status == 200 and r.headers["Content-Type"] == "image/jpeg"
        assert r.headers["Cache-Control"] == "max-age=3600"
        rgb = cv2.imdecode(np.frombuffer(await r.read(), np.uint8), cv2.IMREAD_COLOR)
        assert rgb.shape == (240, 320, 3)                  # original resolution of the (downscaled) fixture
        r = await client.get("/media/depth/313.jpg")
        depth = cv2.imdecode(np.frombuffer(await r.read(), np.uint8), cv2.IMREAD_COLOR)
        assert r.status == 200 and depth.shape == (240, 320, 3)
        again = await client.get("/media/depth/313.jpg")
        assert await again.read() == await r.read()        # cached, encoded once
        assert (await client.get("/media/rgb/1.jpg")).status == 404
        assert (await client.get("/media/rgb/abc.jpg")).status == 404
        r = await client.get("/media/depthbar.png")
        bar = cv2.imdecode(np.frombuffer(await r.read(), np.uint8), cv2.IMREAD_COLOR)
        assert bar.shape == (8, 160, 3)
        assert bar[4, 0, 2] > 100 and bar[4, 0, 0] < 60       # left: near = red (BGR)
        assert bar[4, -1, 0] > 40 and bar[4, -1, 2] < 60      # right: far = blue
    serve(ReplaySource(FIXTURE, ROOT), web_dir(tmp_path), body)


def test_depth_colours_follow_the_studio():
    depth = np.array([[0.5, 5.0, 0.0, np.nan]], np.float32).repeat(4, axis=0)
    col = colourise_depth(depth, (0.5, 5.0), size=(4, 4))
    turbo = cv2.applyColorMap(np.array([[255, 0]], np.uint8), cv2.COLORMAP_TURBO)[0]
    assert (col[0, 0] == turbo[0]).all() and (col[0, 1] == turbo[1]).all()
    assert tuple(col[0, 2]) == (22, 16, 14) and tuple(col[0, 3]) == (22, 16, 14)      # no reading: #0e1016


def test_the_depth_panel_is_shrunk_first_and_averages_only_readings():
    depth = np.array([[1.0, 3.0], [0.0, 2.0]], np.float32)            # three readings, one hole
    col = colourise_depth(depth, (0.0, 4.0), size=(1, 1))
    expected = cv2.applyColorMap(np.array([[int(255 * (1 - 2.0 / 4.0))]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
    assert (col[0, 0] == expected).all()                               # the mean of 1, 3 and 2 m
    sparse = np.array([[1.0, 0.0], [0.0, 0.0]], np.float32)            # one reading in four: none shown
    assert tuple(colourise_depth(sparse, (0.0, 4.0), size=(1, 1))[0, 0]) == (22, 16, 14)


def test_a_recorded_frame_is_boosted_once_and_kept_next_to_its_sequence(tmp_path):
    sequence = tmp_path / "sequence"
    shutil.copytree(FIXTURE / "sequence", sequence)
    frame = int(sorted((sequence / "rgb").iterdir())[0].stem)
    assert enhanced_frame(sequence, frame, keep=False) is not None and not (sequence / "enhanced").exists()
    first = enhanced_frame(sequence, frame)
    kept = sequence / "enhanced" / f"{frame:06d}.jpg"
    assert kept.read_bytes() == first and enhanced_frame(sequence, frame) == first
    assert enhanced_frame(sequence, 999999) is None
    live = enhance_live(np.full((48, 64, 3), 90, np.uint8))
    assert live.shape == (48, 64, 3) and live.dtype == np.uint8


def test_the_source_takes_pictures_only_while_a_browser_shows_them():
    class Source:
        mode, speed = "live", 1.0
        calls = []

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 0.0

        def watch(self, rgb, depth):
            self.calls.append((rgb, depth))

    class Socket:
        closed = False

    source = Source()
    hub = Hub(source, {"authors": "", "affiliation": "", "logo": ""})
    kiosk, capture = _Client(Socket()), _Client(Socket())
    hub.receive(kiosk, json.dumps({"type": "watch", "rgb": False, "depth": False}))
    assert source.calls == []                                          # nothing shown yet: nothing to change
    hub.receive(kiosk, json.dumps({"type": "watch", "rgb": True, "depth": False}))
    hub.receive(capture, json.dumps({"type": "watch", "rgb": True, "depth": True}))
    hub.receive(kiosk, json.dumps({"type": "watch", "rgb": False, "depth": False}))
    assert source.calls == [(True, False), (True, True)]               # the capture still shows both
    hub.leave(capture)
    assert source.calls[-1] == (False, False)


def test_credits_come_from_the_brand():
    credits = read_credits(ROOT)
    assert credits == {"authors": "Erhan Arslan  ·  Naveed Islam", "affiliation": "University of Greater Manchester",
                       "logo": "/brand/logo.png"}


def test_the_websocket_protocol(tmp_path):
    async def body(client):
        ws = await client.ws_connect("/ws")
        hello = await receive(ws)
        assert hello["type"] == "hello" and hello["protocol"] == 1 and hello["mode"] == "replay"
        assert hello["epoch"] == 0 and hello["activated"] is False and hello["view"] == "face"
        assert hello["credits"]["authors"] == "Erhan Arslan  ·  Naveed Islam" and hello["speed"] == 20.0
        library, player = await receive(ws), await receive(ws)               # the selector follows the snapshot
        assert library["type"] == "library" and library["kind"] == "sessions"
        assert [i["id"] for i in library["items"]] == ["kitchen_fixture"]
        assert player["type"] == "player" and player["source"] == "replay" and player["state"] == "stopped"
        assert player["scene"] == "kitchen_fixture" and player["live"]["available"] is False

        for msg, error in (({"type": "ask"}, "ask is not available in replay"),
                           ({"type": "stop"}, "a replay has no motion to stop"),
                           ({"type": "nope"}, "unknown message type 'nope'"),
                           ({"type": "view", "view": "sideways"}, None)):
            await ws.send_str(json.dumps(msg))
            reply = await receive(ws)
            assert reply["type"] == "error" and (error is None or reply["message"] == error)
        await ws.send_str("not json")
        assert (await receive(ws))["type"] == "error"

        await ws.send_json({"type": "view", "view": "panels"})
        view = await receive(ws)
        assert view["type"] == "view" and view["view"] == "panels"

        await ws.send_json({"type": "activate"})
        assert (await receive(ws))["type"] == "activated"
        seen = []
        while not (seen and seen[-1]["type"] == "state" and seen[-1]["t"] >= 15.3):
            seen.append(await receive(ws))
            if len(seen) == 12:
                late = await client.ws_connect("/ws")          # a reloaded kiosk mid-session
                snapshot = [await receive(late) for _ in range(3)]
                assert snapshot[0]["type"] == "hello" and snapshot[0]["activated"] is True
                assert snapshot[0]["view"] == "panels" and snapshot[0]["t"] > 0
                assert [m["type"] for m in snapshot[1:]] == ["frame", "state"]
                await late.close()
        kinds = [m["type"] for m in seen]
        assert {"frame", "state", "speech", "question", "search"} <= set(kinds)
        # the session's own messages come in session time (a player message is stamped when it is sent)
        times = [m["t"] for m in seen if m["type"] in ("frame", "state", "speech", "question", "search")]
        assert times == sorted(times)
        await ws.send_json({"type": "activate"})              # idempotent: acknowledged, playback not restarted
        assert (await receive(ws))["type"] == "activated"
        await ws.close()

    serve(ReplaySource(FIXTURE, ROOT, speed=20.0), web_dir(tmp_path), body)


def test_a_client_that_falls_behind_keeps_only_the_newest_frame():
    class Socket:
        closed = False

    async def run():
        client = _Client(Socket())
        client.push("frame", "f1")
        client.push("state", "s1")
        client.push("speech", "p1")
        client.push("frame", "f2")
        return list(client.pending)

    assert asyncio.run(run()) == [("state", "s1"), ("speech", "p1"), ("frame", "f2")]


def test_a_looping_replay_says_hello_again_with_a_new_epoch(tmp_path):
    async def body(client):
        ws = await client.ws_connect("/ws")
        hello = await receive(ws)
        assert hello["activated"] is True and hello["epoch"] == 0             # --autostart skips the start screen
        while True:
            msg = await receive(ws)
            if msg["type"] == "hello":
                break
        assert msg["epoch"] == 1 and msg["t"] < 1.0
        player = await receive(ws)
        assert player["type"] == "player" and player["state"] == "playing" and player["position_s"] < 1.0
        assert (await receive(ws))["type"] in ("state", "frame")            # the session plays again
        await ws.close()

    serve(ReplaySource(FIXTURE, ROOT, speed=50.0, loop=True, autostart=True), web_dir(tmp_path), body)


async def until(ws, kind: str, **fields) -> dict:
    """The next message of ``kind`` whose fields match."""
    while True:
        msg = await receive(ws)
        if msg["type"] == kind and all(msg.get(k) == v for k, v in fields.items()):
            return msg


def sessions(tmp_path: Path) -> Path:
    """Two recorded sessions side by side: the fixture and a copy with another title (and a run still being
    written, which is never offered)."""
    root = tmp_path / "sessions"
    shutil.copytree(FIXTURE, root / "kitchen_a")
    shutil.copytree(FIXTURE, root / "kitchen_b")
    shutil.copytree(FIXTURE, root / ".kitchen_c.partial")
    meta = json.loads((root / "kitchen_b" / "meta.json").read_text())
    meta.update(title="Kitchen, second visit")
    (root / "kitchen_b" / "meta.json").write_text(json.dumps(meta))
    return root


def test_the_selector_plays_pauses_stops_and_loads_sessions(tmp_path):
    root = sessions(tmp_path)

    async def body(client):
        ws = await client.ws_connect("/ws")
        await until(ws, "player", state="stopped")
        await ws.send_json({"type": "activate"})
        await until(ws, "player", state="playing")
        first = (await until(ws, "frame"))["image"]["rgb"]
        assert (await client.get(first)).status == 200

        await ws.send_json({"type": "scene", "action": "pause"})
        held = await until(ws, "hello")
        assert held["speed"] == 0.0 and held["epoch"] == 0                    # the clock holds, the screen stays
        paused = await until(ws, "player", state="paused")
        await ws.send_json({"type": "scene", "action": "play"})
        assert (await until(ws, "hello"))["speed"] == 10.0
        resumed = await until(ws, "player", state="playing")
        assert resumed["position_s"] == pytest.approx(paused["position_s"], abs=0.05)

        await ws.send_json({"type": "scene", "action": "loop", "on": True})
        assert (await until(ws, "player"))["loop"] is True
        await ws.send_json({"type": "scene", "action": "stop"})
        cleared = await until(ws, "hello")
        assert cleared["epoch"] == 1 and cleared["speed"] == 0.0 and cleared["t"] == 0.0
        assert (await until(ws, "player"))["state"] == "stopped"

        await ws.send_json({"type": "scene", "action": "load", "id": "kitchen_b"})
        loaded = await until(ws, "hello")
        assert loaded["epoch"] == 2 and loaded["title"] == "Kitchen, second visit"
        player = await until(ws, "player", state="playing")
        assert player["scene"] == "kitchen_b" and player["title"] == "Kitchen, second visit"
        library = await until(ws, "library")
        assert [i["id"] for i in library["items"]] == ["kitchen_a", "kitchen_b", "kitchen_z"]
        second = (await until(ws, "frame"))["image"]["rgb"]
        assert second != first and (await client.get(second)).status == 200     # its own keys ...
        assert (await client.get(first)).status in (200, 404)
        assert source.rgb(int(first.split("/")[-1][:-4])) is None                # ... and the first's show nothing

        await ws.send_json({"type": "scene", "action": "load", "id": "kitchen_z"})       # a session it cannot read
        assert "could not be loaded" in (await until(ws, "error"))["message"]
        assert (await until(ws, "player"))["state"] == "paused"                 # the one shown stays, paused
        for msg, error in (({"type": "scene", "action": "load", "id": "nope"}, "no recorded session 'nope'"),
                           ({"type": "scene", "action": "rewind"}, "scene needs action"),
                           ({"type": "scene", "action": "load"}, "scene load needs an id"),
                           ({"type": "scene", "action": "loop"}, "scene loop needs on"),
                           ({"type": "source", "kind": "lidar"}, "source needs kind dataset or camera"),
                           ({"type": "source", "kind": "camera"}, "a replay shows recorded sessions")):
            await ws.send_json(msg)
            assert (await until(ws, "error"))["message"].startswith(error)
        await ws.close()

    shutil.copytree(FIXTURE, root / "kitchen_z")
    (root / "kitchen_z" / "speech.jsonl").write_text('{"kind": "answer"}\n')     # a record without its times
    source = ReplaySource(root / "kitchen_a", ROOT, speed=10.0, sessions_dir=root)
    serve(source, web_dir(tmp_path), body)


def test_library_thumbnails_are_served_small(tmp_path):
    root = sessions(tmp_path)

    async def body(client):
        response = await client.get("/media/thumb/kitchen_b.jpg")
        assert response.status == 200 and response.headers["Content-Type"] == "image/jpeg"
        image = cv2.imdecode(np.frombuffer(await response.read(), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (240, 320, 3)
        assert (await client.get("/media/thumb/nope.jpg")).status == 404
        assert (await client.get("/media/thumb/..%2Fsecret.jpg")).status == 404

    serve(ReplaySource(root / "kitchen_a", ROOT, sessions_dir=root), web_dir(tmp_path), body)


def test_onboarding_answers_are_checked_and_refused_in_replay(tmp_path):
    async def body(client):
        ws = await client.ws_connect("/ws")
        await until(ws, "player")
        for msg, error in (({"type": "answer", "step": "objects", "value": "yes"},
                            "onboarding is not available in replay"),
                           ({"type": "answer", "step": "objects", "value": ["keys"]},
                            "onboarding is not available in replay"),
                           ({"type": "answer", "value": "yes"}, "answer needs a step"),
                           ({"type": "answer", "step": "objects", "value": 3}, "answer needs a value"),
                           ({"type": "answer", "step": "objects", "value": ["keys", None]}, "answer needs a list"),
                           ({"type": "record", "on": True}, "recording is only available on the live robot"),
                           ({"type": "record", "on": False}, "recording is only available on the live robot"),
                           ({"type": "record"}, "record needs on (true or false)"),
                           ({"type": "record", "on": "yes"}, "record needs on (true or false)"),
                           ({"type": "screen", "target": "desktop"},
                            "the desktop switch is only available on the live robot"),
                           ({"type": "screen", "target": "tv"}, "screen needs target desktop")):
            await ws.send_json(msg)
            assert (await until(ws, "error"))["message"].startswith(error)
        await ws.send_json({"type": "view", "view": "system"})              # the System view is a robot view
        assert (await until(ws, "view"))["view"] == "system"
        await ws.close()

    serve(ReplaySource(FIXTURE, ROOT), web_dir(tmp_path), body)


def test_a_replay_shows_the_hardware_report_it_was_recorded_on(tmp_path):
    session = tmp_path / "with_platform"
    shutil.copytree(FIXTURE, session)
    meta = json.loads((session / "meta.json").read_text())
    report = json.loads(REPORT.read_text())
    meta["platform"] = report
    (session / "meta.json").write_text(json.dumps(meta))

    async def body(client):
        ws = await client.ws_connect("/ws")
        kinds = [(await receive(ws))["type"] for _ in range(3)]
        platform = await receive(ws)
        assert kinds == ["hello", "library", "player"]
        assert platform["type"] == "platform" and platform["report"] == report
        await ws.close()

    (tmp_path / "a").mkdir()
    serve(ReplaySource(session, ROOT), web_dir(tmp_path / "a"), body)

    async def without(client):                                           # no report recorded: none sent
        ws = await client.ws_connect("/ws")
        kinds = [(await receive(ws))["type"] for _ in range(3)]
        assert kinds == ["hello", "library", "player"]
        await ws.send_json({"type": "nope"})
        assert (await receive(ws))["type"] == "error"
        await ws.close()

    (tmp_path / "b").mkdir()
    serve(ReplaySource(FIXTURE, ROOT), web_dir(tmp_path / "b"), without)


def test_the_hardware_report_and_onboarding_outlive_a_new_epoch():
    class Source:
        mode, speed = "live", 1.0

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 5.0

        def answer(self, step, value):
            self.answered = (step, value)

        def record(self, on):
            self.recorded = on

        def screen(self, target):
            self.screened = target

        def delete_recordings(self):
            self.deleted = True

        def forget(self):
            return "the brain is not running (nobody takes /cognitus/console/forget)"

        def mount(self, command):
            self.mounted = command

    source = Source()
    hub = Hub(source, {"authors": "", "affiliation": "", "logo": ""})
    report = json.loads(REPORT.read_text())
    state = {"phase": "onboarding", "site": "home",
             "question": {"step": "objects", "input": "multi", "options": ["keys"]}, "profile": {}}
    hub.publish(platform_message(1.0, report))
    hub.publish(onboarding_message(2.0, state))
    hub.publish(recording_message(3.0, {"recording": True, "session": "live-20261006-101500", "since": 1.0}))
    hub.publish(conversation_message(4.0, {"awake": False, "wake_phrase": "Hey Kogi"}))
    hub.publish(camera_message(4.5, {"state": "set", "source": "floor", "pitch_deg": 3.2}, None))
    hub.restart()
    kinds = [m["type"] for m in hub.snapshot()]
    assert kinds == ["hello", "platform", "onboarding", "recording", "conversation", "camera"]
    assert hub.snapshot()[1]["report"] == report

    class Socket:
        closed = False

    client = _Client(Socket())
    hub.receive(client, json.dumps({"type": "answer", "step": "objects", "value": ["keys", "trash can"]}))
    assert source.answered == ("objects", ["keys", "trash can"]) and not client.pending
    hub.receive(client, json.dumps({"type": "record", "on": True}))
    assert source.recorded is True and not client.pending
    hub.receive(client, json.dumps({"type": "screen", "target": "desktop"}))
    assert source.screened == "desktop" and json.loads(client.pending[-1][1]) == {"type": "done", "command": "screen"}
    client.pending.clear()
    hub.receive(client, json.dumps({"type": "delete_recordings"}))
    assert source.deleted and not client.pending
    hub.receive(client, json.dumps({"type": "forget"}))       # a refusal names the command it refuses
    refused = json.loads(client.pending[-1][1])
    assert refused["type"] == "error" and refused["command"] == "forget"
    assert refused["message"].startswith("the brain is not running")
    hub.receive(client, json.dumps({"type": "mount", "action": "set", "pitch_deg": 2.5, "roll_deg": 0,
                                    "height_m": 0.2}))
    assert source.mounted == {"action": "set", "pitch_deg": 2.5, "roll_deg": 0.0, "height_m": 0.2}
    assert json.loads(client.pending[-1][1]) == {"type": "done", "command": "mount"}     # and a confirmed one is done
    hub.receive(client, json.dumps({"type": "mount", "action": "set", "pitch_deg": "2.5"}))
    assert json.loads(client.pending[-1][1])["message"].startswith("mount set needs")
    hub.receive(client, json.dumps({"type": "mount", "action": "measure"}))
    assert source.mounted == {"action": "measure"}
    hub.receive(client, "not json")
    assert "command" not in json.loads(client.pending[-1][1])


def test_a_slow_browser_keeps_only_the_newest_onboarding_card():
    class Socket:
        closed = False

    async def run():
        client = _Client(Socket())
        client.push("onboarding", "o1")
        client.push("speech", "p1")
        client.push("onboarding", "o2")
        client.push("platform", "r1")
        client.push("platform", "r2")
        return list(client.pending)

    assert asyncio.run(run()) == [("speech", "p1"), ("onboarding", "o2"), ("platform", "r2")]


def test_sleep_returns_to_the_start_screen_where_the_source_allows_it():
    class Source:
        mode, speed = "live", 1.0
        error = None
        slept = 0

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 5.0

        def activate(self):
            pass

        def deactivate(self):
            self.slept += 1
            return self.error

    source = Source()
    hub = Hub(source, {"authors": "", "affiliation": "", "logo": ""})
    assert hub._command({"type": "deactivate"}, None) is None and source.slept == 0   # not awake: nothing
    hub._command({"type": "activate"}, None)
    assert hub.activated
    assert hub._command({"type": "deactivate"}, None) is None
    assert not hub.activated and source.slept == 1 and not hub.hello()["activated"]
    hub._command({"type": "activate"}, None)
    source.error = "sleep is only available on the live robot"
    assert hub._command({"type": "deactivate"}, None) == source.error and hub.activated


def test_live_activate_wakes_the_screen_only_when_the_robot_says_it_is_awake():
    class Source:
        mode, speed = "live", 1.0
        confirms_activation = False
        error = "the brain is not running (nobody takes /cognitus/console/activate)"
        asked = 0

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 5.0

        def activate(self):
            self.asked += 1
            return self.error

    source = Source()
    hub = Hub(source, {"authors": "", "affiliation": "", "logo": ""})
    assert hub._command({"type": "activate"}, None) == source.error and not hub.activated   # no brain: refused
    source.error = None
    assert hub._command({"type": "activate"}, None) is None and source.asked == 2
    assert not hub.activated                          # asked; the robot's own latched state wakes the screen


def test_the_start_screen_follows_the_robot_s_own_activation():
    class Source:
        mode, speed = "live", 1.0

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 0.0

    sent = []
    hub = Hub(Source(), {"authors": "", "affiliation": "", "logo": ""})
    hub._broadcast = sent.append
    hub.set_activated(True)                                            # the robot was activated (by any screen)
    assert hub.activated and sent[-1]["type"] == "activated" and hub.hello()["activated"] is True
    hub.set_activated(True)
    assert len(sent) == 1                                              # no change: nothing said
    hub.set_activated(False)                                           # Sleep, or the brain started again
    assert not hub.activated and sent[-1]["type"] == "deactivated"


def test_the_screen_shows_the_panels_when_the_robot_starts_to_move_unless_a_person_chose_another_view():
    class Source:
        mode, speed = "live", 1.0

        def info(self):
            return {"mode": "live"}

        def clock(self):
            return 0.0

    sent = []
    hub = Hub(Source(), {"authors": "", "affiliation": "", "logo": ""})
    hub._broadcast = sent.append
    hub.show_while_moving()
    assert hub.view == "panels" and sent[-1] == {"type": "view", "t": 0.0, "view": "panels"}
    hub.view = "system"                                                # the System view a person opened
    hub.show_while_moving()
    assert hub.view == "system" and len(sent) == 1



def test_screen_state_reports_how_long_the_robot_has_slept(tmp_path):
    async def run():
        app = make_app(ReplaySource(FIXTURE, ROOT), ROOT, web_dir(tmp_path))
        async with TestClient(TestServer(app)) as client:
            hub = app[HUB]
            hub.activated = False
            state = await (await client.get("/api/screen")).json()
            assert state["activated"] is False and state["asleep_s"] >= 0
            hub.activated = True
            assert await (await client.get("/api/screen")).json() == {"activated": True, "asleep_s": None}
            hub.activated = False
            assert (await (await client.get("/api/screen")).json())["asleep_s"] < 1
    asyncio.run(run())


async def stream_part(response) -> tuple:
    """One picture of an MJPEG stream: its part headers and its bytes."""
    line = b""
    while not line.startswith(b"--"):
        line = await asyncio.wait_for(response.content.readline(), 3.0)
    headers = []
    while True:
        line = await response.content.readline()
        if line == b"\r\n":
            break
        headers.append(line.strip())
    length = int(next(h for h in headers if h.lower().startswith(b"content-length")).split(b":")[1])
    return headers, await response.content.readexactly(length)


def test_the_camera_stream_encodes_each_picture_once_for_every_browser_while_one_watches(tmp_path, monkeypatch):
    import cognitus_console.server as server
    monkeypatch.setattr(server, "STREAM_IDLE_S", 0.05)

    class Source:
        mode, speed, cacheable = "live", 1.0, False

        def __init__(self):
            self.offer, self.streams, self.made = None, [], 0

        def info(self):
            return {"mode": "live", "depth_range_m": [0.3, 3.0]}

        def clock(self):
            return 0.0

        async def start(self, hub):
            return None

        async def stop(self):
            return None

        def stream(self, offer):
            self.streams.append(offer is not None)
            self.offer = offer

    source = Source()

    def picture():
        source.made += 1
        return np.full((48, 64, 3), 120, np.uint8)

    async def body(client):
        kiosk = await client.get("/media/camera.mjpg")
        laptop = await client.get("/media/camera.mjpg")
        assert kiosk.headers["Content-Type"] == "multipart/x-mixed-replace; boundary=cognitus-frame"
        assert source.streams == [True]                       # one intake, however many browsers
        source.offer(bgr=picture)
        for response in (kiosk, laptop):
            headers, data = await stream_part(response)
            assert b"Content-Type: image/jpeg" in headers
            assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)
        assert source.made == 1                               # encoded once for both
        kiosk.close()
        laptop.close()
        for _ in range(100):                                  # the last browser left: the source stops
            if source.streams[-1] is False:
                break
            await asyncio.sleep(0.02)
        assert source.streams == [True, False]
        return True

    assert serve(source, web_dir(tmp_path), body)


def test_without_a_stream_the_camera_view_has_no_stream_url(tmp_path):
    source = ReplaySource(FIXTURE, ROOT, autostart=True)

    async def body(client):
        return (await client.get("/media/camera.mjpg")).status
    assert serve(source, web_dir(tmp_path), body) == 404


def test_only_this_machines_names_and_its_own_pages_reach_the_console(tmp_path):
    from cognitus_console.server import trusted_host
    assert trusted_host("127.0.0.1:8080") and trusted_host("192.0.2.10:8080") and trusted_host("[::1]:8080")
    assert trusted_host("localhost:8080") and not trusted_host("robot.attacker.example:8080")   # DNS rebinding
    source = ReplaySource(FIXTURE, ROOT, autostart=True)

    async def body(client):
        own = await client.get("/")
        rebound = await client.get("/", headers={"Host": "robot.attacker.example:8080"})
        host = own.url.host + ":" + str(own.url.port)
        foreign = await client.get("/ws", headers={"Origin": "http://attacker.example", "Connection": "Upgrade",
                                                   "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
                                                   "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="})
        ws = await client.ws_connect("/ws", headers={"Origin": f"http://{host}"})      # the Console's own page
        await ws.close()
        return own.status, rebound.status, foreign.status
    assert serve(source, web_dir(tmp_path), body) == (200, 403, 403)
