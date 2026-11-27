"""The object vocabulary of the prompt-free detector (the shipped data files): what a person's word names, and what the
robot says for a label."""

from cognitus_spatial.vocabulary import BROADER, KIND, NARROWER, SAME, vocabulary

LABELS = ["cocktail table", "kitchen table", "table", "counter", "table lamp", "bin", "can", "waste container",
          "couch", "fridge", "television", "chair", "electric chair", "professional", "dinning table", "cup"]


def match(word):
    return vocabulary().match(word, LABELS)


def test_a_word_names_its_label_then_the_labels_of_its_kind():
    assert match("table")[:4] == [("table", SAME), ("cocktail table", KIND), ("kitchen table", KIND),
                                  ("dinning table", KIND)]
    assert match("tables") == match("table")                                   # plurals
    assert ("table lamp", KIND) not in match("table")                         # a table lamp is a lamp
    assert ("counter", BROADER) in match("table")                             # WordNet: a counter is a table
    assert match("lamp") == [("table lamp", KIND)]
    assert match("chair") == [("chair", SAME), ("electric chair", KIND)]


def test_synonyms_and_everyday_names():
    assert match("sofa") == [("couch", KIND)]
    assert match("tv") == [("television", KIND)]
    assert match("refrigerator") == [("fridge", KIND)]
    assert match("coffee table")[:2] == [("cocktail table", KIND), ("table", NARROWER)]   # a table may be one


def test_a_modified_name_only_may_be_a_label_said_like_it():
    named = dict(vocabulary().match("office chair", ["office chair", "chair", "folding chair"]))
    assert named == {"office chair": SAME, "chair": NARROWER, "folding chair": NARROWER}
    assert vocabulary().said_alike("office chair", "chair") and not vocabulary().said_alike("office chair", "table")


def test_a_trash_can_is_not_a_can():
    assert match("trash can") == [("waste container", KIND), ("bin", NARROWER)]
    assert match("can") == [("can", SAME)]


def test_a_name_shared_by_two_senses_never_carries_a_word_to_the_other_one():
    labels = ["pot", "tea pot", "sleeping bag", "grocery bag", "brownie", "wine glass", "toilet"]
    named = lambda word: dict(vocabulary().match(word, labels))     # noqa: E731
    assert named("toilet") == {"toilet": SAME}                    # "pot" is a toilet's name too, not a cooking pot
    assert "sleeping bag" not in named("suitcase") and "grocery bag" not in named("purse")
    assert "brownie" not in named("hob")
    assert named("drinking glass")["wine glass"] == KIND          # a kind of it, said by one of its names


def test_broader_words_reach_every_kind_and_unknown_words_are_left_to_meaning():
    furniture = dict(match("furniture"))
    assert furniture["couch"] == furniture["chair"] == furniture["table"] == BROADER and "cup" not in furniture
    assert match("satay") is None and not vocabulary().knows("satay")


def test_what_the_robot_says_for_a_label():
    spoken = vocabulary().spoken
    assert spoken("cocktail table") == spoken("kitchen table") == "table"
    assert spoken("electric chair") == "chair"                               # never said as an execution device
    assert spoken("professional") == "person"                                # a camera does not measure a role
    assert spoken("waste container") == "trash can"
    assert spoken("kitchen island") == "kitchen island"                      # an island alone is land
    assert spoken("satay") == "satay"                                        # unknown: said as it is
    assert vocabulary().same_kind("cocktail table", "kitchen table")
    assert not vocabulary().same_kind("table", "counter")


def test_every_reviewed_label_has_a_spoken_name_and_a_path_that_ends_in_a_physical_object():
    v = vocabulary()
    trusted = [e for e in v.entries.values() if e.trusted]
    assert len(trusted) > 1000
    assert all(e.spoken and e.path and e.path[0] == e.sense for e in trusted)


def test_parts_and_wholes():
    v = vocabulary()
    assert v.part_of("table top", "cocktail table") and v.part_of("lamp shade", "lamp")
    assert not v.part_of("cocktail table", "table top") and not v.part_of("pillow", "couch")
