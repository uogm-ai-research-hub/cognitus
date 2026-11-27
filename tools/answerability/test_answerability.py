"""The presupposition reader (``cognitus_cognition.presupposition``) and the decision rule
(``cognitus_cognition.answerability``) on hand-made scenes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_cognition.answerability import (ABSENT, ACTION, ANSWER, ASK, COLOUR, CORRECT, DECLINE, FEWER, FITS, HIDDEN,  # noqa: E402
                    JUDGEMENT, KIND, RECORDS, RELATION, SEVERAL, UNCHECKED, UNEXPLORED, checks, decide)
from cognitus_cognition.presupposition import read  # noqa: E402


class Room:
    """A scene of objects (key -> kind, colour; a kind written "table?" is an object that may be a table),
    measured relations, the kinds it cannot look for, and whether the robot measured it well enough."""

    def __init__(self, objects, relations=(), unknown=(), unlit=(), views=(), explored=True):
        self.objects = objects
        self.relations = dict(relations)        # (key, relation, anchor) -> bool
        self.unknown = set(unknown)
        self.unlit = set(unlit)
        self.views = dict(views)                # (key, region) -> bool
        self.measured_enough = explored

    def instances(self, kind):
        if kind in self.unknown:
            return None
        return {k: (True if kd == kind else None) for k, (kd, _) in self.objects.items()
                if kd == kind or kd == f"{kind}?"}

    def colour(self, key, colour):
        return None if key in self.unlit else self.objects[key][1] == colour

    def attribute(self, key, word):
        return None

    def related(self, key, relation, anchor):
        return self.relations.get((key, relation, anchor))

    def seen(self, key, region):
        return self.views.get((key, region))

    def explored(self):
        return self.measured_enough


def ref(kind, reference="definite", number=0, colour="", attributes=(), relation="none", anchor=-1, room=""):
    return {"kind": kind, "reference": reference, "number": number, "colour": colour, "attributes": list(attributes),
            "relation": relation, "relation_words": "", "anchor": anchor, "room": room}


def question(*referents, about=0, asks="identity", needs="sight", action="none"):
    return read({"referents": list(referents), "about": about, "asks": asks, "answer_needs": needs,
                 "action": action})


def verdict(d):
    return d.act, d.reason


TWO_BEDS = Room({"bed1": ("bed", "white"), "bed2": ("bed", "white"), "lamp1": ("lamp", "black")},
                {("lamp1", "on", "table1"): True})


def test_what_no_sensor_gives_is_declined_with_its_reason():
    assert verdict(decide(question(ref("bathroom"), needs="judgement"), TWO_BEDS)) == (DECLINE, JUDGEMENT)
    assert verdict(decide(question(ref("printer"), asks="other", needs="records"), TWO_BEDS)) == (DECLINE, RECORDS)
    inside = question(ref("cabinet"), needs="action", action="open")
    assert verdict(decide(inside, TWO_BEDS)) == (DECLINE, ACTION)
    assert verdict(decide(inside, Room({"cab": ("cabinet", "white")}), actions={"open"})) == (ANSWER, FITS)


def test_one_particular_object_of_which_two_fit_makes_the_robot_ask_which():
    d = decide(question(ref("bed")), TWO_BEDS)
    assert (d.act, d.reason, d.keys) == (ASK, SEVERAL, ("bed1", "bed2"))
    # a group, or any one, asks for no choice
    assert verdict(decide(question(ref("bed", "plural")), TWO_BEDS)) == (ANSWER, FITS)


def test_a_measured_colour_corrects_the_premise_and_an_unread_one_decides_nothing():
    mirror = question(ref("mirror", colour="purple"), asks="attribute")
    d = decide(mirror, Room({"m1": ("mirror", "white")}))
    assert (d.act, d.reason, d.word, d.keys) == (CORRECT, COLOUR, "purple", ("m1",))
    assert verdict(decide(mirror, Room({"m1": ("mirror", "white")}, unlit={"m1"}))) == (ANSWER, UNCHECKED)
    # one of two mirrors is purple: the description picks it, nothing to ask or correct
    d = decide(mirror, Room({"m1": ("mirror", "white"), "m2": ("mirror", "purple")}))
    assert (d.act, d.reason, d.found[0].fit) == (ANSWER, FITS, ["m2"])


def test_an_object_asked_about_is_not_presupposed_but_its_anchor_is():
    # "Is there a map behind the black door?": the door is taken for granted, the map is asked about
    q = question(ref("map", "indefinite", relation="behind", anchor=1), ref("door", colour="black"), asks="exists")
    d = decide(q, Room({"d1": ("door", "brown")}))
    assert (d.act, d.reason, d.referent) == (CORRECT, COLOUR, 1)
    assert verdict(decide(q, Room({"d1": ("door", "black")}))) == (ANSWER, FITS)


def test_an_object_never_seen_corrects_the_premise_unless_the_robot_cannot_look_for_it():
    q = question(ref("chandelier"), asks="state")
    assert verdict(decide(q, TWO_BEDS)) == (CORRECT, ABSENT)
    assert verdict(decide(q, Room({}, unknown={"chandelier"}))) == (ANSWER, UNCHECKED)


def test_a_premise_is_corrected_only_in_a_place_measured_well_enough():
    for enough in (False, None):
        d = decide(question(ref("sofa")), Room(TWO_BEDS.objects, explored=enough))
        assert (d.act, d.reason, d.word) == (DECLINE, UNEXPLORED, "sofa")
    d = decide(question(ref("bed", colour="purple")), Room(TWO_BEDS.objects, explored=False))
    assert (d.act, d.reason, d.word, set(d.keys)) == (DECLINE, UNEXPLORED, "purple", {"bed1", "bed2"})
    # what fits is still asked about or answered; that the one object seen is the only one holds only when explored
    assert verdict(decide(question(ref("bed")), Room(TWO_BEDS.objects, explored=False))) == (ASK, SEVERAL)
    assert verdict(decide(question(ref("lamp")), Room(TWO_BEDS.objects, explored=False))) == (ANSWER, UNCHECKED)
    assert verdict(decide(question(ref("lamp")), TWO_BEDS)) == (ANSWER, FITS)
    # the memory holds no rooms, so a lamp said to be in the kitchen is answered but not checked
    assert verdict(decide(question(ref("lamp", room="kitchen")), TWO_BEDS)) == (ANSWER, UNCHECKED)


def test_a_relation_narrows_the_description_and_a_measured_one_can_contradict_it():
    lamps = Room({"l1": ("lamp", "black"), "l2": ("lamp", "black"), "t1": ("table", "white")},
                 {("l1", "on", "t1"): True, ("l2", "on", "t1"): False})
    q = question(ref("lamp", relation="on", anchor=1), ref("table"), asks="state")
    d = decide(q, lamps)
    assert (d.act, d.reason, d.found[0].fit) == (ANSWER, FITS, ["l1"])
    off = Room(lamps.objects, {("l1", "on", "t1"): False, ("l2", "on", "t1"): False})
    assert verdict(decide(q, off)) == (CORRECT, RELATION)
    unsure = Room(lamps.objects, {("l1", "on", "t1"): False})            # l2 undecided
    assert verdict(decide(q, unsure)) == (ANSWER, UNCHECKED)


def test_each_object_of_the_kind_carries_its_checks_in_order_kind_colour_relation():
    room = Room({"c1": ("chair", "red"), "c2": ("chair?", "blue"), "t1": ("table", "white")},
                {("c1", "near", "t1"): True, ("c2", "near", "t1"): False})
    q = question(ref("chair", colour="red", relation="near", anchor=1), ref("table"))
    d = decide(q, room)
    assert checks(q, 0, room, dict(enumerate(d.found))) == {
        "c1": [(KIND, "chair", True), (COLOUR, "red", True), (RELATION, "near", True)],
        "c2": [(KIND, "chair", None), (COLOUR, "red", False), (RELATION, "near", False)]}
    assert (d.act, d.reason, d.found[0].fit, d.found[0].out) == (ANSWER, FITS, ["c1"], {"c2": (COLOUR, "red")})
    assert checks(question(ref("sofa")), 0, Room({}, unknown={"sofa"}), {}) is None


def test_what_hides_in_a_region_no_view_showed_is_declined_and_the_scene_decides_it():
    # "What is inside the bag on the sofa?": an open bag the robot looked into answers, a closed one does not
    q = question(ref("something", "indefinite", relation="inside", anchor=1), ref("bag", relation="on", anchor=2),
                 ref("sofa"))
    closed = Room({"b1": ("bag", "black"), "s1": ("sofa", "grey")}, {("b1", "on", "s1"): True},
                  views={("b1", "inside"): False})
    d = decide(q, closed)
    assert (d.act, d.reason, d.keys, d.word) == (DECLINE, HIDDEN, ("b1",), "inside")
    looked = Room(closed.objects, closed.relations, views={("b1", "inside"): True})
    assert verdict(decide(q, looked)) == (ANSWER, FITS)
    assert verdict(decide(q, Room(closed.objects, closed.relations))) == (ANSWER, FITS)   # cannot tell: no claim
    # two bags fit: which one comes first
    two = Room({"b1": ("bag", "black"), "b2": ("bag", "red"), "s1": ("sofa", "grey")},
               {("b1", "on", "s1"): True, ("b2", "on", "s1"): True})
    assert verdict(decide(q, two)) == (ASK, SEVERAL)


def test_a_presupposed_number_is_checked_and_an_asked_one_is_not():
    chairs = Room({"c1": ("chair", "red")})
    assert verdict(decide(question(ref("chair", "number", 2), asks="colour"), chairs)) == (CORRECT, FEWER)
    assert verdict(decide(question(ref("chair", "number", 2), asks="count"), chairs)) == (ANSWER, FITS)


def test_an_object_that_may_be_of_the_kind_keeps_the_referent_open():
    # a desk the word "table" may mean: no correction that no table or too few were seen, and nothing to ask
    tables = Room({"t1": ("table", "brown"), "d1": ("table?", "brown")})
    assert verdict(decide(question(ref("table")), tables)) == (ANSWER, UNCHECKED)
    assert verdict(decide(question(ref("table", "number", 2), asks="colour"), tables)) == (ANSWER, UNCHECKED)
    desk = Room({"d1": ("table?", "brown")})
    assert verdict(decide(question(ref("table")), desk)) == (ANSWER, UNCHECKED)
    # its other checks still count: a desk of another colour is no premise left open
    assert verdict(decide(question(ref("table", colour="white")), desk)) == (CORRECT, COLOUR)


def test_the_reader_rejects_a_reply_off_the_schema_and_drops_a_relation_to_nothing():
    with pytest.raises(ValueError):
        read({"referents": [], "about": 0, "asks": "identity", "answer_needs": "sight", "action": "none"})
    assert not question(ref("drawer", relation="on", anchor=3)).referents[0].placed
    with pytest.raises(ValueError):
        read({"referents": [], "about": -1, "asks": "colour", "answer_needs": "smell", "action": "none"})


def test_the_reader_drops_relations_that_loop_and_orders_anchors_first():
    q = question(ref("cup", relation="on", anchor=1), ref("table", relation="on", anchor=0), ref("chair"))
    assert [r.placed for r in q.referents] == [False, False, False]
    q = question(ref("cup", relation="on", anchor=1), ref("table"), ref("mat", relation="under", anchor=0))
    assert q.order() == (1, 0, 2)
    assert question(ref("cup", relation="none", anchor=1), ref("table")).referents[0].anchor == -1
    assert question(ref("cup"), needs="sight", action="open").action == "none"
