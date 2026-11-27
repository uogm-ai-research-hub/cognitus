"""Console messages and robot states: built from the stack's records, measured facts only."""

import json
from pathlib import Path

from cognitus_console.state import (NO_CAMERA, FrameBuilder, LiveSelector, LiveState, camera_info, edge_value,
                                    hello_message, library_message, onboarding_message, parse_answer,
                                    platform_message, player_message, recording_message, replay_states,
                                    conversation_message,
                                    state_timeline)
from cognitus_sim.session import read_session
from cognitus_spatial import frame_from_dict

FIXTURE = Path(__file__).parent / "data" / "kitchen_fixture"
REPORT = Path(__file__).resolve().parents[2] / "cognitus_cognition" / "test" / "data" / "platform_limo_pro.json"


def strict_json(msg) -> str:
    return json.dumps(msg, allow_nan=False)


def fixture_frames():
    data = read_session(FIXTURE)
    builder = FrameBuilder()
    image = {"rgb": "/media/rgb/0.jpg", "depth": "/media/depth/0.jpg", "size": [640, 480]}
    return data, [builder.build(frame_from_dict(g), g["t"], g.get("captured"), image) for g in data["graphs"]]


# ------------------------------------------------------------------ frames
def test_a_frame_lists_confirmed_objects_with_outline_depth_and_support():
    data, frames = fixture_frames()
    first = frames[0]
    assert first["counts"]["objects"] == 6 and len(first["objects"]) == 5       # the unconfirmed towel is not shown
    assert all(o["name"] for o in first["objects"])
    mug = next(o for o in first["objects"] if o["label"] == "travel mug")
    assert len(mug["contour"]) >= 6 and len(mug["contour"]) % 2 == 0
    x0, y0, x1, y1 = mug["bbox"]
    assert all(x0 - 2 <= x <= x1 + 2 for x in mug["contour"][0::2])
    assert all(y0 - 2 <= y <= y1 + 2 for y in mug["contour"][1::2])
    assert mug["has_depth"] and mug["distance_m"] > 0 and len(mug["position_m"]) == 3
    assert mug["support"] == {"holder": "countertop#1", "holder_label": "countertop", "holder_kind": "object",
                              "type": "below", "measured": True, "evidence": "depth"}
    fridge = next(o for o in first["objects"] if o["label"] == "refrigerator")
    assert fridge["support"]["holder"] is None and fridge["support"]["holder_kind"] == "floor"
    for f in frames:
        strict_json(f)                                    # no NaN anywhere


def test_an_object_without_depth_has_no_distance():
    _, frames = fixture_frames()
    bottle = next(o for o in frames[3]["objects"] if o["label"] == "wine bottle")
    assert not bottle["has_depth"] and bottle["distance_m"] is None and bottle["position_m"] is None
    assert bottle["size_m"] == [None, None]


def test_undecided_edges_are_only_counted_and_inferred_support_is_marked():
    data, frames = fixture_frames()
    for g, f in zip(data["graphs"], frames):
        unknown = sum(r["attributes"].get("state") == "unknown" for r in g["relations"])
        assert f["counts"]["undecided"] == unknown
        assert f["counts"]["decided"] == len(g["relations"]) - unknown
        assert len([r for r in f["relations"] if "implied" not in r]) <= f["counts"]["decided"]
    frame = frames[2]
    listed = {(r["src"], r["label"], r["dst"]) for r in frame["relations"]}
    assert ("coffee maker#1", "above", "countertop#1") in listed           # what rests on it is above it
    assert ("canister#1", "on", "countertop#1") not in listed            # inferred support: UNKNOWN, never listed
    assert ("toaster oven#1", "occludes", "paper towel#1") not in listed
    assert ("coffee maker#1", "on", "countertop#1") in listed
    canister = next(o for o in frame["objects"] if o["label"] == "canister")
    assert canister["support"]["measured"] is False and canister["support"]["holder"] == "countertop#1"
    assert {"src": "toaster oven#1", "label": "left_of", "dst": "coffee maker#1", "value": 0.41} in frame["relations"]


def test_stable_relations_pairs_place_and_cost_follow_the_studio():
    _, frames = fixture_frames()
    assert frames[0]["stable"] == [] and frames[0]["place"] is None
    late = frames[6]
    rows = {(s["a_name"], s["label"], s["b_name"]): s for s in late["stable"]}
    on = rows[("coffee maker#1", "on", "countertop#1")]
    assert on["depth"] and on["value_m"] is not None and on["a"] == "coffee maker"
    assert len(late["stable"]) <= 6
    assert late["pairs"]["coffee maker#1|countertop#1"] == "on"
    assert all(set(k.split("|")) and k.split("|") == sorted(k.split("|")) for k in late["pairs"])
    place = late["place"]
    assert place["label"] == "kitchen" and 0.5 < place["certainty"] < 1     # from its fridge, stove, sink ...
    assert set(late["timing_ms"]) == {"detect", "depth", "relations"}      # srm3_* stage keys are not shown


def test_relation_values_follow_the_engine():
    assert edge_value("on", {"value": 0.01234}) == 0.012
    assert edge_value("in_front_of", {"d_p10_j": 2.0, "d_p90_i": 1.5}) == 0.5
    assert edge_value("near_three_d", {"d_3d": 0.3}) == 0.3
    assert edge_value("left_of", {}) is None
    assert edge_value("on", {"value": float("nan")}) is None


def test_hello_carries_the_camera_and_playback():
    cam = camera_info([[518.8579, 0, 324.5824], [0, 519.4696, 252.7362], [0, 0, 1]], (640, 480))
    assert cam == {"size": [640, 480], "fx": 518.86, "fy": 519.47, "cx": 324.58, "cy": 252.74, "hfov_half_deg": 32.03}
    assert camera_info([518.8579, 0, 324.5824, 0, 519.4696, 252.7362, 0, 0, 1], (640, 480)) == cam
    msg = hello_message({"mode": "replay", "title": "Kitchen", "camera": cam}, 2, 1.23456, 0.5, True, "panels")
    assert msg["type"] == "hello" and msg["protocol"] == 1 and msg["epoch"] == 2 and msg["t"] == 1.235
    assert msg["mode"] == "replay" and msg["activated"] and msg["view"] == "panels" and msg["llm"] is None


# ----------------------------------------------------------- replay states
def test_the_fixture_walks_through_every_state():
    data = read_session(FIXTURE)
    segments = replay_states(data["speech"], data["questions"], data["searches"])
    seq = [(s["state"], s["t0"], s["t1"]) for s in segments]
    assert seq == [("thinking", 0.8, 1.9), ("speaking", 1.9, 4.1), ("listening", 4.6, 6.0), ("thinking", 6.0, 6.2),
                   ("searching", 6.2, 6.7), ("found", 6.7, 7.6), ("speaking", 7.6, 10.2),
                   ("listening", 10.6, 12.1), ("thinking", 12.1, 12.2), ("searching", 12.2, 12.6),
                   ("unsure", 12.6, 12.9), ("speaking", 12.9, 15.3)]
    by_start = {s["t0"]: s for s in segments}
    assert by_start[0.8]["refs"] == ["travel mug#1", "cereal box#1"]       # attends before it speaks
    assert by_start[6.2]["detail"] == "searching my last 12 views for 'bowl'"
    assert by_start[6.7]["detail"] == "found bowl" and by_start[12.6]["detail"] == "could not find kettle"
    assert by_start[1.9]["tone"] is None and by_start[7.6]["tone"] == "found" and by_start[12.9]["tone"] == "unsure"
    assert by_start[1.9]["detail"] == "greeting"

    timeline = state_timeline(segments)
    states = [s["state"] for _, s in timeline]
    assert set(states) == {"idle", "listening", "thinking", "searching", "speaking", "unsure", "found"}
    assert timeline[0] == (0.0, {"state": "idle", "detail": "observing", "refs": [], "tone": None})
    assert (4.1, "idle") in [(t, s["state"]) for t, s in timeline] and timeline[-1][0] == 15.3
    assert all(a[0] <= b[0] for a, b in zip(timeline, timeline[1:]))


def test_overlapping_windows_follow_the_priority_and_short_slivers_are_dropped():
    speech = [{"t": 5.0, "duration": 2.0, "kind": "answer", "text": "x", "refs": ["a#1"], "question": "q?",
               "t_request": 3.0}]
    questions = [{"t": 1.0, "duration": 1.0, "text": "q?"}, {"t": 5.5, "duration": 0.5, "text": "other?"}]
    searches = [{"t": 4.0, "queries": ["a"], "frames_searched": 3, "elapsed_s": 0.5, "found": [{"query": "a"}]},
                {"t": 4.98, "queries": ["b"], "frames_searched": 3, "elapsed_s": 0.0, "found": []}]
    seq = [(s["state"], s["t0"], s["t1"]) for s in replay_states(speech, questions, searches)]
    # speaking beats the person talking over it; found beats thinking; the 0.02 s "unsure" sliver is dropped
    assert seq == [("listening", 1.0, 2.0), ("thinking", 2.0, 3.0), ("thinking", 3.0, 3.5), ("searching", 3.5, 4.0),
                   ("found", 4.0, 4.98), ("speaking", 5.0, 7.0)]


# --------------------------------------------------------------- live state
def test_live_state_follows_the_topics():
    s = LiveState()
    assert s.tick(0.0)["state"] == "idle" and s.tick(0.1) is None
    s.person_speaking(True, 1.0)
    assert s.tick(1.0)["state"] == "listening"
    s.person_speaking(False, 2.0)
    assert s.tick(2.0)["state"] == "idle"
    q = s.question("where is the bowl?", 2.5)
    assert q == {"type": "question", "t": 2.5, "duration": 0.0, "text": "where is the bowl?", "audio": None}
    assert s.tick(2.5)["state"] == "thinking"
    found = s.search({"t": 3.0, "queries": ["bowl"], "frames_searched": 9, "elapsed_s": 0.4,
                      "found": [{"query": "bowl", "label": "bowl", "confidence": 0.5, "bbox": [1, 2, 3, 4],
                                 "captured": 1.0, "distance": 1.5, "position": [0.1, 0.0, 1.5],
                                 "bearing_deg": 4.0}]}, 3.0)
    assert found["until"] == 7.0 and found["found"][0]["image"] is None and found["found"][0]["distance_m"] == 1.5
    assert s.tick(3.0)["state"] == "found"
    after = s.tick(4.6)
    assert after["state"] == "thinking" and "bowl" in after["detail"]
    s.utterance("answer", "The bowl is there.", ["bowl#1"], "where is the bowl?", 0.8, "qwen2.5:1.5b", 5.0)
    assert s.tick(5.0)["refs"] == ["bowl#1"]
    s.speaking(True, 5.1)
    msg = s.tick(5.1)
    assert msg["state"] == "speaking" and msg["refs"] == ["bowl#1"] and msg["tone"] == "found"
    speech = s.speech_audio("The bowl is there.", "answer", ["bowl#1"], 1.8, 5.4)
    assert speech["tone"] == "found" and speech["latency_s"] == 0.8 and speech["model"] == "qwen2.5:1.5b"
    assert speech["question"] == "where is the bowl?" and speech["t"] == 5.4
    s.speaking(False, 7.2)
    assert s.tick(7.2)["state"] == "idle"


def test_live_state_timeouts():
    s = LiveState()
    s.question("anything?", 10.0)
    s.tick(10.0)
    assert s.tick(39.9) is None and s.tick(40.0)["state"] == "idle"        # nothing for 30 s while thinking
    s.search({"t": 41.0, "queries": ["kettle"], "frames_searched": 4, "elapsed_s": 0.3, "found": []}, 41.0)
    assert s.tick(41.0)["state"] == "unsure"
    s.speaking(True, 42.0)
    s.person_speaking(True, 42.5)                                            # someone talks over the robot
    s.person_speaking(False, 43.0)
    assert s.tick(43.0)["state"] == "idle"


def test_live_state_gives_every_part_of_a_sentence_its_question_and_model():
    s = LiveState()
    said = "The mug is on the table, about one metre to your left."
    s.utterance("answer", said, ["mug#1"], "where is the mug?", 0.9, "qwen2.5:1.5b", 5.0)
    first = s.speech_audio("The mug is on the table,", "answer", ["mug#1"], 1.2, 5.3, said, False)
    second = s.speech_audio("about one metre to your left.", "answer", ["mug#1"], 1.6, 6.5, said, True)
    assert first["question"] == second["question"] == "where is the mug?"
    assert first["model"] == second["model"] == "qwen2.5:1.5b" and said not in s._utterances


def test_live_state_forgets_utterances_that_were_never_spoken():
    s = LiveState()
    for k in range(LiveState.PENDING_UTTERANCES + 5):     # the TTS node is down: no audio record follows
        s.utterance("narration", f"sentence {k}", [], "", 0.5, "qwen2.5:1.5b", float(k))
    assert len(s._utterances) == LiveState.PENDING_UTTERANCES
    newest = f"sentence {LiveState.PENDING_UTTERANCES + 4}"
    speech = s.speech_audio(newest, "narration", [], 1.0, 20.0)
    assert speech["latency_s"] == 0.5 and newest not in s._utterances


# ------------------------------------------------------------------ the source selector
LIBRARY = {"scenes": [
    {"id": "kitchen_0010", "title": "Home kitchen", "room": "kitchen", "duration_s": 67.147, "frames": 939,
     "thumbnail": "/data/sequences_full/kitchen_0010/rgb/000000.jpg", "sequence": "/data/sequences_full/kitchen_0010"},
    {"id": "study_0002", "title": "Study", "room": "study", "duration_s": 40.0, "frames": 500,
     "thumbnail": "/data/sequences_full/study_0002/rgb/000000.jpg", "sequence": "/data/sequences_full/study_0002"}]}
STATUS = {"scene": "kitchen_0010", "title": "Home kitchen", "room": "kitchen", "source": "NYU Depth V2 raw",
          "sensor": "Microsoft Kinect v1", "playback_rate": 0.5, "state": "playing", "t": 10.0, "duration_s": 67.147,
          "loop": False, "run": 1, "frame": 140, "frames": 939, "stamp": 1000.0}
DATASET = {"input": "dataset", "color_topic": "/cognitus/dataset/color/image_raw", "depth_range_m": [0.5, 5.0]}


def test_library_and_player_messages():
    library = library_message(3.0, "scenes", LIBRARY["scenes"])
    assert library["items"][0] == {"id": "kitchen_0010", "title": "Home kitchen", "room": "kitchen",
                                   "duration_s": 67.1, "thumbnail": "/media/thumb/kitchen_0010.jpg"}
    player = player_message(3.0, "dataset", STATUS, False, NO_CAMERA)
    assert player == {"type": "player", "t": 3.0, "source": "dataset", "scene": "kitchen_0010",
                      "title": "Home kitchen", "room": "kitchen", "state": "playing", "position_s": 10.0,
                      "duration_s": 67.15, "loop": False,
                      "live": {"available": False, "reason": "no live camera on this robot", "state": None}}
    empty = player_message(0.0, None, None, True, NO_CAMERA, "off")
    assert (empty["scene"], empty["state"], empty["position_s"], empty["live"]) == (
        None, "stopped", 0.0, {"available": True, "reason": None, "state": "off"})
    strict_json(library), strict_json(player)


def test_the_live_selector_follows_the_player_the_input_and_the_camera():
    sel = LiveSelector()
    assert sel.dataset_status(STATUS, now=20.0)                               # a scene is loaded
    assert not sel.dataset_status(dict(STATUS, t=10.5), now=20.5)            # same scene, later
    assert sel.input_announced(DATASET) and sel.depth_range == [0.5, 5.0]
    player = sel.player(now=21.5)
    assert player["position_s"] == 11.5 and player["source"] == "dataset"   # carried forward while playing
    assert sel.describe() == {"title": "Home kitchen", "scene": "kitchen_0010",
                              "source": "NYU Depth V2 raw · playback 0.5×", "sensor": "Microsoft Kinect v1"}
    library = sel.library(LIBRARY, now=22.0)
    assert [i["id"] for i in library["items"]] == ["kitchen_0010", "study_0002"]
    assert sel.scenes["study_0002"]["thumbnail"].endswith("study_0002/rgb/000000.jpg")

    assert not sel.camera_available(22.0)
    sel.camera_seen(22.0)                                                   # a camera the host starts: frames
    assert sel.camera_available(23.9) and not sel.camera_available(24.1)
    assert sel.player(23.0)["live"] == {"available": True, "reason": None, "state": "on"}
    sel.input_announced({"input": "camera", "depth_range_m": [0.3, 3.0]})
    assert sel.describe() is None                                           # the node describes the camera


def test_the_live_selector_plans_the_service_calls():
    sel = LiveSelector()
    sel.library(LIBRARY, now=0.0)
    sel.input_announced({"input": "camera", "depth_range_m": [0.3, 3.0]})
    assert sel.plan_scene("play", None, False) == ("choose a scene first", [])
    assert sel.plan_scene("load", "nowhere", False)[0] == "no scene 'nowhere' on this robot"
    # loading a scene while the camera is the input switches perception to the dataset first
    assert sel.plan_scene("load", "study_0002", False) == (
        None, [("select", "dataset"), ("command", "load", "study_0002", False)])
    sel.input_announced(DATASET)
    sel.dataset_status(STATUS, now=1.0)
    assert sel.plan_scene("load", "study_0002", False) == (None, [("command", "load", "study_0002", False)])
    assert sel.plan_scene("pause", None, False) == (None, [("command", "pause", "", False)])
    assert sel.plan_scene("loop", None, True) == (None, [("command", "loop", "", True)])
    # the live camera only while it publishes; going live stops the scene nobody watches
    assert sel.plan_source("camera", now=2.0) == (NO_CAMERA, [])
    sel.camera_seen(2.0)
    assert sel.plan_source("camera", now=2.5) == (None, [("select", "camera"), ("command", "stop", "", False)])
    assert sel.plan_source("dataset", now=2.5) == (None, [])


def test_the_camera_supervisor_decides_whether_the_live_camera_can_be_chosen():
    sel = LiveSelector()
    sel.input_announced(DATASET)
    assert sel.camera_state({"state": "unavailable", "reason": "no depth camera found"})
    assert not sel.camera_state({"state": "unavailable", "reason": "no depth camera found"})      # no change
    assert sel.plan_source("camera", now=1.0) == ("no depth camera found", [])
    assert sel.player(1.0)["live"] == {"available": False, "reason": "no depth camera found", "state": "unavailable"}
    # off while recorded scenes play: no frames, yet it can be chosen (the supervisor starts it)
    sel.camera_state({"state": "off", "reason": "runs only while the live camera is the input"})
    assert sel.plan_source("camera", now=2.0) == (None, [("select", "camera")])
    sel.camera_state({"state": "starting", "reason": None})
    assert sel.player(3.0)["live"] == {"available": True, "reason": None, "state": "starting"}
    sel.camera_state({"state": "failed", "reason": "the camera launch exited (code 1)"})
    assert sel.player(4.0)["live"]["available"] and sel.player(4.0)["live"]["state"] == "failed"


# ------------------------------------------------------- activation, onboarding, hardware report
def onboarding_state(**question):
    """The shape of ``Onboarding.state()`` (cognitus_cognition.onboarding) while a question is pending."""
    q = {"step": "objects", "kind": "confirm", "text": "Keys and laptop, is that right?", "input": "yes_no",
         "options": ["yes", "no"], "candidate": ["keys", "laptop"], "attempt": 1, "max_attempts": 3}
    q.update(question)
    return {"phase": "onboarding", "site": "home", "question": q,
            "profile": {"site": "home", "objects": [], "complete": False}}


def test_platform_message_carries_the_report_unchanged():
    report = json.loads(REPORT.read_text())
    msg = platform_message(3.14159, report)
    assert msg == {"type": "platform", "t": 3.142, "report": report}
    assert msg["report"]["schema"] == "cognitus.platform/1"
    strict_json(msg)


def test_onboarding_message_is_the_question_card():
    state = onboarding_state()
    msg = onboarding_message(7.0, dict(state, extra="ignored"))
    assert msg["type"] == "onboarding" and msg["t"] == 7.0 and "extra" not in msg
    assert {k: msg[k] for k in state} == state
    idle = onboarding_message(0.0, {"phase": "idle", "site": "home", "question": None, "profile": {}})
    assert idle["question"] is None and idle["phase"] == "idle"
    strict_json(msg)


def test_answers_from_the_card_are_checked():
    assert parse_answer({"step": "objects", "value": " yes "}) == (None, {"step": "objects", "value": "yes"})
    assert parse_answer({"step": "objects", "value": ["keys", " trash can"]}) == \
        (None, {"step": "objects", "value": ["keys", "trash can"]})
    assert parse_answer({"step": "objects", "value": []}) == (None, {"step": "objects", "value": []})
    assert parse_answer({"step": "objects", "value": "skip"})[1]["value"] == "skip"
    for bad in ({"value": "x"}, {"step": "", "value": "x"}, {"step": 3, "value": "x"}, {"step": "objects"},
                {"step": "objects", "value": ""}, {"step": "objects", "value": "x" * 121},
                {"step": "objects", "value": 4}, {"step": "objects", "value": ["keys", 2]},
                {"step": "objects", "value": [""]}, {"step": "objects", "value": ["a"] * 41},
                {"step": "objects", "value": {"a": 1}}):
        error, answer = parse_answer(bad)
        assert error and answer is None, bad


def test_introduction_and_onboarding_speech_are_spoken_like_any_other():
    s = LiveState()
    for kind, text in (("introduction", "Hi, I'm Kogi!"),
                       ("onboarding", "Is there anything you'd like me to keep an eye out for?")):
        s.utterance(kind, text, [], "", 0.0, "", 1.0)
        speech = s.speech_audio(text, kind, [], 2.0, 1.2)
        assert speech["kind"] == kind and speech["text"] == text and speech["tone"] is None
        s.speaking(True, 1.2)
        state = s.tick(1.3)
        assert state is None or (state["state"] == "speaking" and state["detail"] == kind)
        assert s.state["state"] == "speaking"
        s.speaking(False, 3.4)
        s.tick(3.5)


def test_recording_follows_the_recorder_and_needs_the_camera():
    msg = recording_message(4.0, {"recording": True, "session": "live-20261006-101500", "since": 1791280500.5,
                                  "kind": "live"})
    assert msg == {"type": "recording", "t": 4.0, "recording": True, "session": "live-20261006-101500",
                   "since": 1791280500.5, "kind": "live", "stopped": None, "space": None}
    off = recording_message(5.0, {"recording": False, "session": None, "since": None, "kind": None,
                                  "stopped": "the 30-minute limit was reached",
                                  "space": {"recordings": 2, "used_bytes": 1.5e9, "free_bytes": 4e9,
                                            "min_free_bytes": 5e9, "extra": 1}})
    assert off["recording"] is False and off["session"] is None and off["since"] is None
    assert off["stopped"] == "the 30-minute limit was reached"
    assert off["space"] == {"recordings": 2, "used_bytes": 1500000000, "free_bytes": 4000000000,
                            "min_free_bytes": 5000000000}
    assert recording_message(1.0, {"since": True})["since"] is None
    selector = LiveSelector()
    assert selector.plan_record(True) == "switch to the live camera to record"
    selector.input_announced({"input": "dataset"})
    assert selector.plan_record(True) == "switch to the live camera to record"
    assert selector.plan_record(False) is None                       # turning it off is always allowed
    selector.input_announced({"input": "camera"})
    assert selector.plan_record(True) is None


def test_the_conversation_message_says_whether_the_robot_listens_and_how_to_wake_it():
    assert conversation_message(2.0, {"awake": True, "wake_phrase": "Hey Kogi"}) == {
        "type": "conversation", "t": 2.0, "awake": True, "wake_phrase": "Hey Kogi"}
    assert conversation_message(3.0, {})["awake"] is False


def test_a_state_timeout_says_when_it_falls_due():
    s = LiveState()
    assert s.next_due(0.0) is None                                     # idle: nothing pending
    s.question("Is there a kettle?", 1.0)
    assert s.next_due(1.0) == LiveState.THINKING_TIMEOUT_S
    s.tick(1.0 + LiveState.THINKING_TIMEOUT_S)
    assert s.state["state"] == "idle" and s.next_due(40.0) is None


def test_the_player_message_goes_out_when_more_than_the_position_moved():
    sel = LiveSelector()
    sel.input_announced({"input": "dataset"})
    sel.dataset_status({"scene": "kitchen_0010", "state": "playing", "t": 1.0, "duration_s": 60.0}, 0.0)
    assert sel.player_update(0.0) is not None
    sel.dataset_status({"scene": "kitchen_0010", "state": "playing", "t": 1.5, "duration_s": 60.0}, 0.5)
    assert sel.player_update(0.5) is None                              # the browsers carried it forward
    sel.dataset_status({"scene": "kitchen_0010", "state": "playing", "t": 9.0, "duration_s": 60.0}, 1.0)
    assert sel.player_update(1.0)["position_s"] == 9.0                 # it jumped
    sel.dataset_status({"scene": "kitchen_0010", "state": "paused", "t": 9.2, "duration_s": 60.0}, 1.2)
    assert sel.player_update(1.2)["state"] == "paused"
    assert sel.player_update(1.3) is None and sel.player_update(1.3, force=True) is not None   # a command's answer


def test_the_language_model_message_is_checked_and_the_key_never_goes_back_to_a_browser():
    from cognitus_console.state import llm_message, parse_llm
    assert parse_llm({"mode": "cloud"}) == (None, {"mode": "cloud", "api_key": None})
    assert parse_llm({"mode": "local", "api_key": " AQ.Fake-test_key.0123456789abcdef "})[1]["api_key"] == \
        "AQ.Fake-test_key.0123456789abcdef"
    assert parse_llm({"mode": "remote"})[0] and parse_llm({})[0]
    assert parse_llm({"mode": "cloud", "api_key": "short"})[0]
    assert parse_llm({"mode": "cloud", "api_key": "has spaces inside the key 0123456789"})[0]
    assert parse_llm({"mode": "cloud", "api_key": 12345})[0]
    msg = llm_message(4.0, {"mode": "cloud", "key_set": True, "model": "gemini-2.5-flash-lite", "ready": True,
                            "api_key": "never sent"})
    assert msg == {"type": "llm", "t": 4.0, "mode": "cloud", "key_set": True, "model": "gemini-2.5-flash-lite",
                   "ready": True, "error": None}
