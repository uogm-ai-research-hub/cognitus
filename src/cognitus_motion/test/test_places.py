"""The robot's places from RTAB-Map's maps: a first start is a new place, a restart in it is recognised, two places
found to be one merge (the older keeps its id), a carried robot is moved until a new map is recognised again; the
places survive a restart of the node; being lifted is told from the IMU, a bump is not."""

import math

from cognitus_motion.places import KNOWN, MOVED, NEW, RECOGNISING, LiftDetector, PlaceRegistry, PlaceTracker


def nodes(map_id, ids):
    return [(i, map_id) for i in ids]


def test_a_first_start_is_a_new_place_once_nothing_was_recognised_and_stays_that_place(tmp_path):
    tracker = PlaceTracker(PlaceRegistry(tmp_path / "places.json"), recognise_s=10.0)
    assert not tracker.on_graph(0, [1], nodes(0, [1]), now=100.0)            # just started: finding out
    assert tracker.current().state == RECOGNISING and tracker.current().id == ""
    assert not tracker.tick(105.0)
    assert tracker.tick(110.0) and tracker.current().state == NEW
    place = tracker.current().id
    assert not tracker.on_graph(0, [1, 2, 3], nodes(0, [2, 3]), now=112.0)   # it maps on: the same place
    assert tracker.current().state == NEW and tracker.current().id == place
    assert PlaceRegistry(tmp_path / "places.json").places[place].maps == [0]  # written when it became new


def test_a_restart_where_it_was_is_recognised_and_its_map_joins_the_place(tmp_path):
    registry = PlaceRegistry(tmp_path / "places.json")
    first = PlaceTracker(registry)
    first.on_graph(0, [1, 2, 3], nodes(0, [1, 2, 3]), now=0.0)
    first.tick(20.0)
    home = first.current().id
    registry.save()
    second = PlaceTracker(PlaceRegistry(tmp_path / "places.json"))       # the motion stack starts again
    second.on_graph(1, [4], nodes(1, [4]), now=100.0)
    assert second.current().state == RECOGNISING
    assert second.on_graph(1, [2, 3, 4], nodes(1, [5]), now=101.0)        # a loop closure into the first map
    assert second.current().state == KNOWN and second.current().id == home
    assert second.registry.places[home].maps == [0, 1]


def test_a_new_place_found_to_be_a_known_one_merges_into_it_and_keeps_the_older_id(tmp_path):
    registry = PlaceRegistry(tmp_path / "places.json")
    home = registry.create(0, now=0.0)
    registry.note_node(1, 0)
    registry.note_node(3, 0)
    registry.mark_explored(home.id)
    tracker = PlaceTracker(registry, recognise_s=5.0)
    tracker.on_graph(1, [10], nodes(1, [10]), now=100.0)
    tracker.tick(106.0)
    tentative = tracker.current().id
    assert tracker.current().state == NEW and tentative != home.id
    assert tracker.on_graph(1, [2, 10, 11], nodes(1, [11]), now=120.0)    # recognised later, while mapping
    current = tracker.current()
    assert current.state == KNOWN and current.id == home.id and current.place.explored
    assert current.place.aliases == [tentative] and tentative not in registry.places
    assert current.place.maps == [0, 1]


def test_a_known_place_that_takes_in_another_while_the_robot_stays_is_said_again_with_its_alias(tmp_path):
    registry = PlaceRegistry(tmp_path / "places.json")
    home = registry.create(0, now=0.0)
    registry.note_node(1, 0)
    other = registry.create(1, now=1.0)
    registry.note_node(5, 1)
    tracker = PlaceTracker(registry, recognise_s=5.0)
    assert tracker.on_graph(2, [1, 20], nodes(2, [20]), now=10.0)              # a new map joined to home: known
    assert tracker.current().id == home.id and tracker.current().aliases == ()
    assert tracker.on_graph(2, [1, 5, 20, 21], nodes(2, [21]), now=20.0)       # the other place's map joins too
    assert tracker.current().id == home.id and tracker.current().aliases == (other.id,)


def test_a_robot_that_cannot_recognise_places_knows_every_start_as_new(tmp_path):
    tracker = PlaceTracker(PlaceRegistry(tmp_path / "places.json"), can_recognise=False)
    assert tracker.on_graph(0, [1], nodes(0, [1]), now=0.0)
    assert tracker.current().state == NEW


def test_a_carried_robot_is_moved_until_the_new_map_where_it_was_set_down_is_recognised(tmp_path):
    registry = PlaceRegistry(tmp_path / "places.json")
    tracker = PlaceTracker(registry, recognise_s=5.0)
    tracker.on_graph(0, [1, 2], nodes(0, [1, 2]), now=0.0)
    tracker.tick(6.0)
    home = tracker.current().id
    assert tracker.lifted() and tracker.current().state == MOVED and tracker.current().id == ""
    assert not tracker.on_graph(0, [1, 2, 3], nodes(0, [3]), now=8.0)     # the old map goes on: ignored
    assert tracker.set_down() and tracker.current().state == RECOGNISING
    assert not tracker.on_graph(0, [1, 2, 3, 4], nodes(0, [4]), now=12.0) # still the old map: wait for the new one
    assert tracker.current().state == RECOGNISING and tracker.map_id is None
    tracker.on_graph(1, [5], nodes(1, [5]), now=13.0)                    # the new map where it was set down
    assert tracker.current().state == RECOGNISING
    tracker.on_graph(1, [1, 2, 5], nodes(1, [6]), now=14.0)               # recognised
    assert tracker.current().state == KNOWN and tracker.current().id == home
    tracker.lifted()
    tracker.set_down(new_map=False)                                      # RTAB-Map did not answer: its map goes on
    tracker.on_graph(1, [1, 2, 5, 6, 7], nodes(1, [7]), now=20.0)
    assert tracker.current().state == KNOWN and tracker.current().id == home


def test_the_registry_survives_a_restart_and_is_renamed_and_forgotten(tmp_path):
    path = tmp_path / "places.json"
    registry = PlaceRegistry(path)
    place = registry.create(4, now=1.0)
    registry.note_node(40, 4)
    registry.note_node(44, 4)
    assert registry.rename(place.id, "  living   room ") and not registry.rename("place-99", "x")
    registry.save()
    again = PlaceRegistry(path)
    assert again.places[place.id].name == "living room" and again.map_of(42) == 4 and again.map_of(45) is None
    assert not again.dirty
    again.forget_all()
    again.save()
    assert PlaceRegistry(path).places == {} and PlaceRegistry(path).create(0, 0.0).id == "place-2"   # never reused


def test_forgetting_everything_leaves_no_place_explored_once_and_survives_a_restart(tmp_path):
    path = tmp_path / "places.json"
    registry = PlaceRegistry(path)
    home, office = registry.create(0, now=0.0), registry.create(1, now=1.0)
    registry.mark_explored(home.id)
    registry.mark_explored(office.id)
    registry.save()
    assert not registry.forget_explored(0)                     # the brain never forgot: nothing changes
    assert registry.forget_explored(1) and registry.dirty
    assert not any(p.explored for p in registry.places.values())
    registry.save()
    again = PlaceRegistry(path)                                # the motion stack starts again
    again.mark_explored(home.id)                               # explored anew after the forgetting
    assert again.forgotten == 1 and not again.forget_explored(1) and again.places[home.id].explored
    assert again.forget_explored(0) and not again.places[home.id].explored   # a memory file started again


def imu(detector, t0, t1, force, rate=0.0, dt=0.01):
    """Feed ``force`` (a function of time, or a fixed vector) from t0 to t1; the events and when they came."""
    events, t = [], t0
    while t < t1:
        f = force(t) if callable(force) else force
        event = detector.feed(t, f, rate)
        if event:
            events.append((event, round(t, 2)))
        t += dt
    return events


def tilted(deg):
    return (9.81 * math.sin(math.radians(deg)), 0.0, 9.81 * math.cos(math.radians(deg)))


def test_lifted_is_told_from_tilt_or_force_held_and_a_bump_is_not():
    detector = LiftDetector()
    assert imu(detector, 0.0, 2.0, (0.0, 0.0, 9.81)) == []                  # standing on the floor
    bump = lambda t: (0.0, 0.0, 9.81 + (6.0 if 2.5 <= t < 2.6 else 0.0))   # noqa: E731  driving over a sill
    assert imu(detector, 2.0, 3.0, bump) == []
    events = imu(detector, 3.0, 4.0, tilted(35))                           # picked up: the base tilts
    assert [e for e, _ in events] == ["lifted"] and events[0][1] >= 3.3
    assert imu(detector, 4.0, 5.0, (0.0, 0.0, 9.81), rate=0.5) == []        # level but still turning in a hand
    events = imu(detector, 5.0, 8.0, (0.0, 0.0, 9.81))
    assert [e for e, _ in events] == ["set_down"] and events[0][1] >= 7.0  # still for two seconds
