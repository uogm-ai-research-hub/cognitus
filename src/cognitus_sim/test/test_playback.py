"""The dataset player without ROS: the scene library and the playback state machine."""

import json
import shutil
from pathlib import Path

import pytest

from cognitus_sim.library import load_scene, room_type, scene_library
from cognitus_sim.playback import DatasetPlayer, Playback

REPO = Path(__file__).resolve().parents[3]
FIXTURE_SEQUENCE = REPO / "src" / "cognitus_console" / "test" / "data" / "kitchen_fixture" / "sequence"


def make_sequence(root: Path, name: str, stamps, scene: str) -> Path:
    """A converted sequence with one tiny frame per stamp (the fixture's first picture)."""
    seq = root / "data" / "sequences_full" / name
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    for k in range(len(stamps)):
        shutil.copy(FIXTURE_SEQUENCE / "rgb" / "000000.jpg", seq / "rgb" / f"{k:06d}.jpg")
        shutil.copy(FIXTURE_SEQUENCE / "depth" / "000000.png", seq / "depth" / f"{k:06d}.png")
    meta = json.loads((FIXTURE_SEQUENCE / "meta.json").read_text())
    meta.update(scene=scene, num_frames=len(stamps), timestamps_s=list(stamps), duration_s=stamps[-1])
    (seq / "meta.json").write_text(json.dumps(meta))
    return seq


def make_scenario(scenarios: Path, scene: str, title: str, rate: float = 0.5, **extra) -> Path:
    scenarios.mkdir(exist_ok=True)
    path = scenarios / f"{scene}.yaml"
    lines = [f"scene: {scene}", f"title: {title}", f"sequence: data/sequences_full/{scene}",
             f"playback_rate: {rate}"] + [f"{k}: {v}" for k, v in extra.items()]
    path.write_text("\n".join(lines) + "\nquestions:\n  - {t: 1, text: \"Is there a kettle?\"}\n")
    return path


@pytest.fixture
def library_root(tmp_path):
    scenarios = tmp_path / "scenarios"
    make_sequence(tmp_path, "kitchen_0010", [0.0, 0.5, 1.0, 2.0], "kitchen_0010")
    make_sequence(tmp_path, "office_kitchen_0002", [0.0, 1.0], "office_kitchen_0002")
    make_scenario(scenarios, "kitchen_0010", "Home kitchen")
    make_scenario(scenarios, "office_kitchen_0002", "Office kitchen", rate=1.0, room="staff kitchen")
    make_scenario(scenarios, "study_0002", "Study")                   # no sequence on this machine
    return tmp_path


def test_room_types_come_from_the_scene_id():
    assert room_type("kitchen_0010") == "kitchen"
    assert room_type("office_kitchen_0002") == "office kitchen"
    assert room_type("furniture_store_0001a") == "furniture store"
    assert room_type("study") == "study"


def test_the_library_lists_the_scenes_whose_sequence_is_present(library_root):
    scenes = scene_library(library_root / "scenarios", library_root)
    assert [s.id for s in scenes] == ["kitchen_0010", "office_kitchen_0002"]
    kitchen, office = scenes
    assert (kitchen.title, kitchen.room, kitchen.frames) == ("Home kitchen", "kitchen", 4)
    assert kitchen.duration_s == pytest.approx(4.0)                  # 2 s recorded at half speed
    assert office.room == "staff kitchen"                              # the scenario may name the room
    assert kitchen.thumbnail.is_file()
    assert kitchen.times() == pytest.approx([0.0, 1.0, 2.0, 4.0])
    entry = kitchen.to_dict()
    assert entry["sensor"] == "Microsoft Kinect v1" and entry["source"] == "NYU Depth V2 raw"
    json.dumps(entry)


def test_a_sequence_with_a_missing_last_frame_is_not_listed(library_root):
    (library_root / "data" / "sequences_full" / "kitchen_0010" / "depth" / "000003.png").unlink()
    assert load_scene(library_root / "scenarios" / "kitchen_0010.yaml", library_root) is None
    assert [s.id for s in scene_library(library_root / "scenarios", library_root)] == ["office_kitchen_0002"]


def test_playback_publishes_due_frames_and_skips_late_ones():
    p = Playback()
    p.load([0.0, 1.0, 2.0, 4.0])
    assert p.step(10.0).frame is None                                   # stopped: nothing is due
    assert p.play(10.0) and p.run == 1 and p.state == "playing"
    assert p.step(10.0).frame == 0
    assert p.step(10.5).frame is None
    assert p.step(12.2).frame == 2                                      # frame 1 came too late: skipped
    assert p.position(12.2) == pytest.approx(2.2)
    end = p.step(14.0)
    assert end.frame == 3 and end.finished and p.state == "stopped" and p.position(14.0) == 0.0


def test_every_frame_is_shown_at_the_scenes_rate_while_only_perceptions_frames_are_sent():
    p = Playback(min_period=0.5)                                        # perception at 2 Hz, the scene at 5 Hz
    p.load([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    p.play(10.0)
    assert p.next_due(10.0, every_frame=True) == 0.0
    steps = [p.step(10.001 + t) for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    assert [s.shown for s in steps] == [0, 1, 2, 3, 4, 5]               # the camera view: every frame
    assert [s.frame for s in steps] == [0, None, None, 3, None, None]   # perception: half a second apart at least
    p.play(20.0)
    p.step(20.0)
    assert p.next_due(20.0, every_frame=True) == pytest.approx(0.2)     # woken for the next frame to show ...
    assert p.next_due(20.0) == pytest.approx(0.6)                       # ... not only for the next one to send


def test_the_player_knows_when_its_next_frame_is_due_and_sleeps_while_idle():
    p = Playback()
    p.load([0.0, 1.0, 2.5])
    assert p.next_due(3.0) is None                                      # stopped: nothing to wake for
    p.play(10.0)
    assert p.next_due(10.0) == 0.0
    p.step(10.0)
    assert p.next_due(10.4) == pytest.approx(0.6)
    p.step(11.0)
    p.step(12.5)
    assert p.state == "stopped" and p.next_due(12.5) is None            # the end went out with the last frame
    p.play(20.0)
    p.pause(20.2)
    assert p.next_due(30.0) is None


def test_at_perceptions_rate_only_the_frames_it_will_process_are_sent():
    p = Playback(min_period=0.5)
    times = [round(0.267 * k, 3) for k in range(9)]                    # 15 fps at a quarter of real time
    p.load(times)
    p.play(0.0)
    sent, now = [], 0.0
    while p.state == "playing":
        now += p.next_due(now)
        step = p.step(now)
        if step.frame is not None:
            sent.append(step.frame)
    assert sent == [0, 2, 4, 6, 8]                                      # every frame perception's gate would keep
    assert p.run == 1 and p.state == "stopped"


def test_pause_holds_the_position_and_play_resumes_it():
    p = Playback()
    p.load([0.0, 1.0, 2.0, 4.0])
    p.play(0.0)
    p.step(0.0)
    p.pause(1.5)
    assert p.state == "paused" and p.position(100.0) == pytest.approx(1.5)
    assert p.step(100.0).frame is None
    assert not p.play(100.0)                                            # a resume is not a new run
    assert p.run == 1 and p.position(100.0) == pytest.approx(1.5)
    assert p.step(100.0).frame == 1
    assert p.step(100.6).frame == 2


def test_loop_starts_a_new_run_at_the_end():
    p = Playback()
    p.load([0.0, 1.0])
    p.loop = True
    p.play(0.0)
    p.step(0.0)
    end = p.step(1.0)
    assert end.frame == 1 and end.restarted and not end.finished
    assert p.run == 2 and p.state == "playing"
    assert p.step(1.0).frame == 0


def test_stop_and_play_start_a_new_run():
    p = Playback()
    p.load([0.0, 1.0])
    p.play(0.0)
    p.stop()
    assert p.state == "stopped" and p.last_frame is None
    assert p.play(5.0) and p.run == 2


def test_commands_load_play_pause_stop_and_loop(library_root):
    player = DatasetPlayer(scene_library(library_root / "scenarios", library_root))
    assert not player.command("play", "", False, 0.0).ok                # nothing loaded yet
    refused = player.command("load", "study_0002", False, 0.0)
    assert not refused.ok and "study_0002" in refused.message
    assert not player.command("rewind", "", False, 0.0).ok

    loaded = player.command("load", "kitchen_0010", False, 0.0)
    assert loaded.ok and loaded.restarted
    status = player.status(1.0)
    assert (status["scene"], status["state"], status["t"], status["duration_s"]) == ("kitchen_0010", "playing", 1.0,
                                                                                    4.0)
    assert status["title"] == "Home kitchen" and status["run"] == 1 and status["frames"] == 4

    assert player.command("pause", "", False, 2.0).ok and player.status(9.0)["t"] == 2.0
    resumed = player.command("play", "", False, 9.0)
    assert resumed.ok and not resumed.restarted
    assert player.command("loop", "", True, 9.0).ok and player.status(9.0)["loop"]
    assert player.command("stop", "", False, 10.0).ok and player.status(10.0)["state"] == "stopped"
    again = player.command("play", "", False, 11.0)
    assert again.restarted and player.status(11.0)["run"] == 2

    library = player.library_message()["scenes"]
    assert [s["id"] for s in library] == ["kitchen_0010", "office_kitchen_0002"]
    json.dumps(player.status(12.0))
