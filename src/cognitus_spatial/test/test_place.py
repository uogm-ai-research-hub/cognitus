"""Where the robot is: a room estimate from the kinds of object seen, named slowly and only when likelier than not."""

from cognitus_spatial import SceneFrame, SceneMemory
from cognitus_spatial.language import place_sentence, scene_facts
from cognitus_spatial.place import PlaceConfig, PlaceEstimate, RoomModel, room_model, spoken_room

# Twelve frames per room in two recordings each: a kitchen has a fridge, stove and sink; a bedroom a bed and a
# lamp; chairs are everywhere.
FRAMES = ([(f"kitchen_000{k % 2}", "kitchen", frozenset({"fridge", "stove", "sink", "chair"})) for k in range(12)]
          + [(f"bedroom_000{k % 2}", "bedroom", frozenset({"bed", "lamp", "chair"})) for k in range(12)]
          + [(f"living_room_000{k % 2}", "living_room", frozenset({"couch", "lamp", "chair"})) for k in range(12)]
          + [("cafe_0001", "cafe", frozenset({"cup"})) for _ in range(3)])
MODEL = RoomModel(FRAMES)


def test_the_room_is_told_by_its_objects_and_rooms_with_few_frames_are_not_named():
    p = MODEL.posterior({"fridge", "stove", "chair"})
    assert next(iter(p)) == "kitchen" and p["kitchen"] > 0.5 and abs(sum(p.values()) - 1.0) < 1e-9
    assert "cafe" not in MODEL.posterior({"cup", "chair"})                  # 3 frames: too few to name
    assert MODEL.posterior({"unicorn"}) == {}                               # no kind the data knows


def test_a_kind_seen_everywhere_says_nothing_and_a_small_room_gains_nothing_from_what_it_never_saw():
    p = MODEL.posterior({"chair"})
    assert max(p.values()) - min(p.values()) < 0.05                        # chairs are in every room
    p = MODEL.posterior({"bed", "lamp", "chair"})
    assert next(iter(p)) == "bedroom"


def test_a_recording_is_judged_without_its_own_frames():
    rooms, _, _ = RoomModel(FRAMES, PlaceConfig(min_room_frames=1)).counts(exclude_scene="kitchen_0001")
    assert rooms["kitchen"] == 6 and spoken_room("living_room") == "living room"


def test_another_detectors_names_are_looked_up_in_the_vocabulary():
    assert MODEL.known({"refrigerator", "stove", "sink"}) == ["fridge", "sink", "stove"]


def test_the_room_is_named_slowly_and_only_with_enough_objects():
    est = PlaceEstimate(PlaceConfig(decide_every_s=5.0), MODEL)
    assert not est.update(0.0, {"fridge", "chair"})                         # two kinds: too few
    assert est.update(1.0, {"fridge", "stove", "sink"}) and est.current == "kitchen"
    assert not est.update(2.0, {"bed", "lamp", "chair"})                    # decided at most every 5 s
    assert est.update(7.0, {"bed", "lamp", "chair"}) and est.current == "bedroom"
    assert 0.5 <= est.certainty <= 1.0


def test_a_weak_lead_neither_names_nor_switches_a_room():
    est = PlaceEstimate(PlaceConfig(min_probability=0.99), MODEL)
    assert not est.update(0.0, {"lamp", "chair", "couch", "bed"}) and est.current is None


def test_the_shipped_statistics_know_a_kitchen():
    p = room_model().posterior({"fridge", "stove", "sink", "microwave", "kettle", "toaster"})
    assert next(iter(p)) == "kitchen"


def test_memory_announces_the_place_and_facts_hedge_it():
    from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
    from cognitus_spatial.pipeline import SceneObject
    import numpy as np

    def thing(label, k):
        f = DepthFeatures(d_p10=1.9, d_p50=2.0, d_p90=2.1, sigma=0.05, rho=0.9, p_3d=np.array([0.3 * k, 0, 2.0]),
                          q=QualityFlag.KNOWN, n_valid=500)
        return SceneObject(label, 0.9, (40 * k, 100, 40 * k + 30, 160), f, track_id=k + 1, name=f"{label}#1",
                           confirmed=True)

    memory = SceneMemory()
    memory.place = PlaceEstimate(model=MODEL)
    events = []
    for k in range(8):
        frame = SceneFrame(k * 0.2, 640, 480, [thing(name, i) for i, name in enumerate(("fridge", "stove", "sink"))])
        events += memory.update(frame)
    assert [(e.kind, e.subject) for e in events if e.kind == "place"] == [("place", "kitchen")]
    assert place_sentence(memory).startswith("this looks like a kitchen")
    assert scene_facts(memory).splitlines()[0].startswith("WHERE I AM: this looks like a kitchen")
