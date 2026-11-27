"""Name matching by meaning: the embeddings of reference names and labels are computed once and cached."""

import numpy as np

from cognitus_spatial.naming import NameMatcher

CATEGORIES = [["refrigerator", "fridge"], ["coffee maker", "coffee machine"], ["dog"]]
AXES = {"refrigerator": 0, "fridge": 0, "coffee maker": 1, "coffee machine": 1, "dog": 2, "bin": 3}


def embed(texts):
    """A toy encoder: one axis per meaning."""
    rows = np.zeros((len(texts), 4), np.float32)
    for i, t in enumerate(texts):
        rows[i, AXES[t]] = 1.0
    return rows


def test_a_phrase_is_matched_to_the_label_that_means_the_same():
    matcher = NameMatcher(embed, CATEGORIES)
    matcher.prepare()
    matcher.set_labels(["refrigerator", "coffee machine"])
    assert matcher.match("fridge") == "refrigerator"
    assert matcher.match("coffee maker") == "coffee machine"
    assert matcher.match("dog") is None                         # a kind of object the detector has no label for


def test_a_name_stands_for_its_kinds_among_the_labels():
    def by_head(texts):                                         # a phrase means what its last word means
        rows = np.zeros((len(texts), 5), np.float32)
        for i, t in enumerate(texts):
            head = t.split()[-1]
            rows[i, AXES.get(head, AXES.get(t, 4))] = 1.0
        return rows

    matcher = NameMatcher(by_head, CATEGORIES + [["bin"]])
    matcher.prepare()
    matcher.set_labels(["refrigerator", "kitchen refrigerator", "refrigerator magnet", "coffee machine"])
    assert matcher.match_all("fridge") == ["refrigerator", "kitchen refrigerator"]     # not the magnet
    assert matcher.match_all("dog") == []


def test_a_modified_name_may_be_its_head_nouns_label_and_labels_keep_their_spelling():
    matcher = NameMatcher(embed, CATEGORIES)                    # the object vocabulary alone: nothing embedded
    matcher.set_labels(["chair", "office chair", "folding chair", "CD", "table"])
    assert matcher.match_all("office chair") == ["office chair", "chair", "folding chair"]   # searched, may fit
    assert matcher.match_all("Office Chair") == matcher.match_all("office chair")
    assert matcher.match("cd") == "CD" and matcher.match_all("CD") == ["CD"]     # the detector's own spelling


def test_embeddings_come_from_the_cache_and_a_phrase_is_embedded_once(tmp_path):
    first = NameMatcher(embed, CATEGORIES, cache_dir=str(tmp_path), cache_key="toy")
    first.prepare()
    first.set_labels(["refrigerator", "coffee machine"])
    assert sorted(p.name.split("_")[1] for p in tmp_path.iterdir()) == ["labels", "reference"]

    calls = []

    def counting(texts):
        calls.append(list(texts))
        return embed(texts)

    again = NameMatcher(counting, CATEGORIES, cache_dir=str(tmp_path), cache_key="toy")
    again.prepare()
    again.set_labels(["refrigerator", "coffee machine"])
    assert calls == []                                          # everything read from the cache
    assert again.match("refrigerator") == "refrigerator" and calls == []   # a label itself needs no encoder
    assert again.match("fridge") == "refrigerator" and calls == []         # a reference name: its cached vector
    again.match("bin")
    again.match("bin")
    assert calls == [["bin"]]                                   # anything else: embedded once


def test_a_cache_of_another_label_list_is_not_used(tmp_path):
    first = NameMatcher(embed, CATEGORIES, cache_dir=str(tmp_path))
    first.prepare()
    first.set_labels(["refrigerator"])
    calls = []
    other = NameMatcher(lambda texts: calls.append(list(texts)) or embed(texts), CATEGORIES, cache_dir=str(tmp_path))
    other.prepare()
    other.set_labels(["refrigerator", "coffee machine"])
    assert calls == [["refrigerator", "coffee machine"]]       # the reference names came from the cache, the labels not
