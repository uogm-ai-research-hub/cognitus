"""What the robot measured, as the decision rule (:mod:`answerability`) checks a question's premises against it and as
the facts its answer is phrased from (paper 04, ``papers/04-measurement-grounded-abstention``).

**The scene state** is plain data: the objects present (the name said for each, its label and other labels, where it
is, how big, what holds it), their colour names pooled over every lit frame of their tracks, and the kept relations
that hold, ended, or were measured not to hold.  The robot's state is its place's object map while it knows which
place it is in (:func:`map_state`), and its scene memory of the session otherwise (:func:`memory_state`: records of
one kind that never shared a frame taken as one object, :func:`memory_objects`).  A relation is kept as the object
map keeps it (:func:`kept`): only those that hold whoever looks, a mirrored label read the other way.

:class:`MeasuredScene` reads the decision's checks off a state:

* ``instances``: the objects present whose label the question's word names, matched to the detector's labels as the
  robot's named search matches it: by the object vocabulary when it knows the word (``vocabulary().match``),
  otherwise by meaning (the perception's ``NameMatcher.match_all``).  An object is of the kind when its label is the
  word, a kind of it or said by it; it may be of the kind when only one of its other labels, a label close to the word
  ("desk" for "table") or a label matched by meaning alone is.  When no object present is surely of the kind, the
  robot searches its keyframes for the word before it says there is none: the labels ``match_all`` gives the word,
  the newest keyframe with a detection of one of them, its most confident such detection
  (``cognitus_spatial.grounding.newest_hits``).  The hit is one more object of the kind, surely or maybe by its label
  as above, unless its track went into an object present: then it is that object (of the kind when the hit's label
  says so).  A hit's colour is read over its mask in that view, and it stands in a relation to an object present when
  the search may say so; otherwise the relation is undecided.  None when no detector label answers to the word (the
  robot cannot look for it), and when the word names what perception keeps out of the map
  (``detection.non_object_category``: a wall, the floor, a room, a material): the robot never claims such a thing
  absent.  On the robot the search answers before the decision (:func:`search_hits`), for the words a decision
  with no search to hand asked for (``cognitus_cognition.brain.Brain.searches``).
* ``colour``: ``cognitus_spatial.colour_names.check`` on the object's colour names; None when no lit frame read them.
* ``related``: ``on`` from the kept relation and from what the object stands on, as last measured, followed down (a
  cup on a tray on a table is on the table; a chain that reaches the floor without the anchor holds against it);
  ``near``, ``above`` and ``below`` from the viewer-independent relations made stable (held) or measured not to hold
  (failed).  The other relations are undecided: those seen from the asker's side (left, right, in front, behind: the
  asker's place is unknown), and inside, under, between and opposite, which the relation engine does not measure.
* ``attribute`` and ``seen``: undecided (no check of attribute words or of regions).
* ``explored``: whether the floor-plan coverage reaches ``explored_at``; None without a threshold or a floor plan.
  The robot has neither (no threshold is certified for its camera), so it never corrects a premise: it declines as
  unexplored instead.

**The facts** of an answer (:func:`facts_text`) are the state in the robot's own words: every object present under
its name (``object_facts.target_name``) with what holds it; then the objects the question names (those that fit,
may fit or were excluded for each referent, :func:`decision_facts`) with their size, the colour names that hold for
them by the colour check, their other labels and the relations held between them; and an object the named search
found in one keyframe, worded as a search hit, with that view's size, colours and relations.  An object without a
name (the naming rule has not named its track, ``cognitus_spatial.track_naming``) is not spoken about.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from cognitus_spatial.colour_names import NAMES, check
from cognitus_spatial.detection import non_object_category
from cognitus_spatial.language import RELATION_PHRASES
from cognitus_spatial.object_map import kept_relation, relation_key
from cognitus_spatial.physical_relations import MIRROR
from cognitus_spatial.track_naming import word_of
from cognitus_spatial.vocabulary import BROADER, KIND, SAME, vocabulary

from .answerability import Decision
from .object_facts import holder_phrase, target_name
from .onboarding import article
from .presupposition import Presuppositions

Triple = Tuple[int, str, int]
SURE = (SAME, KIND, BROADER)          # how a detector label answers to a word when the object is of the word's kind
# a relation of the question read from a kept label: (label, whether the anchor is the label's first object)
READ = {"near": ("near", False), "above": ("above", False), "below": ("above", True)}
MAX_CHAIN = 8                          # objects followed down a support chain (a loop never ends one)
# a search's hit: key -> (the object of the state its track went into, or None) and what its view measured
Hit = Dict[str, object]


def kept(a: int, label: str, b: int) -> Optional[Triple]:
    """A relation as the object map keeps it (a mirrored label read the other way), or None when it is not kept."""
    if label in MIRROR:
        a, label, b = b, MIRROR[label], a
    return (a, label, b) if kept_relation(label) else None


class ColourPool:
    """The colour names of tracks (:mod:`cognitus_spatial.colour_names`), summed over the lit frames that read them:
    an object's colour is their mean over every frame of its tracks."""

    def __init__(self):
        self._sums: Dict[int, np.ndarray] = {}
        self._counts: Dict[int, int] = {}

    def add(self, track: int, shares: Sequence[float]) -> None:
        shares = np.asarray(shares, dtype=float)
        if track in self._sums:
            self._sums[track] = self._sums[track] + shares
            self._counts[track] += 1
        else:
            self._sums[track], self._counts[track] = shares, 1

    def tracks(self) -> List[int]:
        return list(self._sums)

    def pooled(self, tracks: Iterable[int]) -> Optional[np.ndarray]:
        """The mean colour names over every frame of ``tracks`` (None when no frame read them)."""
        tracks = [t for t in tracks if t in self._sums]
        if not tracks:
            return None
        return sum(self._sums[t] for t in tracks) / sum(self._counts[t] for t in tracks)


def _rounded(value: float) -> Optional[float]:
    return round(float(value), 3) if np.isfinite(value) else None


def _colours(pooled: Mapping[str, np.ndarray]) -> Dict[str, List[float]]:
    return {k: [round(float(v), 4) for v in shares] for k, shares in pooled.items()}


def map_state(m, colours: ColourPool, against: Iterable[Triple]) -> dict:
    """What object map ``m`` (``cognitus_spatial.object_map.ObjectMap``) holds, as plain data (module docstring):
    the objects present by id, their colour names pooled over the frames of the tracks linked to them, the kept
    relations that hold or ended, and those measured not to hold (``against``: kept relations as track triples, by
    :func:`kept`) between two objects present."""
    objects = {o.id: o for o in m.present()}
    linked: Dict[int, List[int]] = {}
    for track in colours.tracks():
        obj = m.linked(track)
        if obj is not None and obj.id in objects:
            linked.setdefault(obj.id, []).append(track)
    refuted = set()
    for a, label, b in against:
        oa, ob = m.linked(a), m.linked(b)
        if oa is not None and ob is not None and oa.id != ob.id:
            refuted.add(relation_key(oa.id, label, ob.id))
    return {
        "objects": {str(o.id): {"name": o.name, "label": o.label, "alternatives": list(o.alternatives),
                                "sightings": o.sightings, "position": [round(float(v), 3) for v in o.position],
                                "size": [_rounded(o.width), _rounded(o.height)], "whole": o.whole,
                                "holder": o.holder, "holder_kind": o.holder_kind}
                    for o in objects.values()},
        "colours": _colours({str(k): colours.pooled(v) for k, v in linked.items()}),
        "held": sorted(list(k) for k, rel in m.relations.items() if rel.ended is None),
        "ended": sorted(list(k) for k, rel in m.relations.items() if rel.ended is not None),
        "against": sorted(list(k) for k in refuted),
    }


def memory_objects(memory) -> Dict[int, int]:
    """The objects of scene memory ``memory``, each record's track -> the track of its object's newest record.  Two
    records of one kind (the word said for their labels) that were in view in the same frames are two objects
    (``ObjectRecord.seen_with``); a record that never shared a frame with an object's records may be that object seen
    again after its track broke, and is taken as it, newest records first (``memory.seen_together``)."""
    spoken = vocabulary().spoken
    kinds: Dict[str, List[List[int]]] = {}
    out: Dict[int, int] = {}
    for rec in sorted(memory.objects.values(), key=lambda r: (-r.last_seen, r.track_id)):
        groups = kinds.setdefault(spoken(rec.label), [])
        group = next((g for g in groups if not rec.seen_with.intersection(g)), None)
        if group is None:
            group = []
            groups.append(group)
        group.append(rec.track_id)
        out[rec.track_id] = group[0]
    return out


def memory_state(memory, colours: ColourPool, against: Iterable[Triple]) -> dict:
    """What scene memory ``memory`` (``cognitus_spatial.memory.SceneMemory``) holds of the session, in the form of
    :func:`map_state`: its objects (:func:`memory_objects`) by their newest record's track, each as that record last
    measured it (what holds it too) with the sightings and the colour names of all its records, the stable relations
    as held, and ``against`` between two of them."""
    records = memory.objects
    of = memory_objects(memory)
    tracks: Dict[int, List[int]] = {}
    for track, key in of.items():
        tracks.setdefault(key, []).append(track)

    def between(triples: Iterable[Optional[Triple]]) -> List[List]:
        out = {relation_key(of[a], label, of[b]) for a, label, b in (t for t in triples if t is not None)
               if a in of and b in of and of[a] != of[b]}
        return sorted(list(k) for k in out)

    def holder(rec) -> Tuple[int, str]:
        """What holds it, as the object map says it: an object (by its key), the floor, a surface, or nothing."""
        s = rec.support or {}
        kind = s.get("holder_kind", "")
        if kind == "object":
            return (of[s["holder"]], kind) if s.get("holder") in of and of[s["holder"]] != of[rec.track_id] \
                else (-1, "")
        return (-1, kind) if kind in ("floor", "surface") else (-1, "")

    objects = {}
    for key, group in tracks.items():
        r = records[key]
        held_by, kind = holder(r)
        objects[str(key)] = {"name": word_of(r.name), "label": r.label, "alternatives": list(r.alternatives),
                             "sightings": sum(records[t].sightings for t in group),
                             "position": None if r.world is None else [round(float(v), 3) for v in r.world],
                             "size": [_rounded(r.width), _rounded(r.height)], "whole": r.whole,
                             "holder": held_by, "holder_kind": kind}
    return {
        "objects": objects,
        "colours": _colours({str(k): shares for k, group in tracks.items() for shares in [colours.pooled(group)]
                             if shares is not None}),
        "held": between(kept(a.track_id, label, b.track_id)
                        for a, label, b, _ in memory.stable_relations(visible_only=False)),
        "ended": [],
        "against": between(against),
    }


def search_hits(result, object_of: Callable[[int], Optional[str]]) -> Dict[str, Tuple[str, Hit]]:
    """The named search's hits (``cognitus_spatial.grounding.SearchResult``) as :class:`MeasuredScene` takes them,
    by the word searched for: ``(key, hit)``, the hit as its view measured it (its track's name, size, colour names,
    relations to the objects present); ``object_of``: the key of the object present a track went into, or None."""
    out: Dict[str, Tuple[str, Hit]] = {}
    for i, f in enumerate(result.found):
        relations = [[label, int(key)] for label, track in f.relations for key in [object_of(track)] if key is not None]
        out[f.query] = (f"s{i}", {
            "label": f.label, "confidence": round(float(f.confidence), 4),
            "object": None if f.track_id is None else object_of(f.track_id), "t": f.stamp, "name": word_of(f.name),
            "position": None, "size": [_rounded(v) for v in f.extent_m], "whole": bool(f.extent_whole),
            "colours": [float(v) for v in f.colour_names] if len(f.colour_names) else None, "relations": relations})
    return out


def _id(key: str) -> Optional[int]:
    """The id of an object of the state from its key (None for a search's hit)."""
    return int(key) if key.isdigit() else None


class MeasuredScene:
    """The decision's view of a scene state (:class:`answerability.Scene`, module docstring); ``labels``: the
    detector's labels; ``by_meaning``: the labels the perception's ``NameMatcher.match_all`` gives a word, which its
    named search looks for and which also match a word the vocabulary does not know; ``hold`` and ``fail``: the
    colour check's thresholds; ``explored_at`` and ``coverage``: the floor-plan coverage at which the place counts as
    explored, and the scene's (None: no floor plan); ``search``: the named search, a word's hit as ``(key, hit)``
    (the hit: its label and confidence, the object of the state its track went into or None, its view's time ``t``,
    position, size, whether seen whole, colour names and relations to objects of the state) or None when no keyframe
    holds one.  ``found``: the hits that are no object of the state, by key; ``searched``: every word searched for,
    with its hit (the key it is taken as, the keyframe's time, its label and confidence), or None."""

    def __init__(self, state: dict, labels: Sequence[str], hold: float, fail: float,
                 by_meaning: Optional[Callable[[str], Sequence[str]]] = None, explored_at: Optional[float] = None,
                 coverage: Optional[float] = None, search: Optional[Callable[[str], Optional[Tuple[str, Hit]]]] = None):
        self.objects = state["objects"]
        self.colours = {k: np.asarray(v, dtype=float) for k, v in state["colours"].items()}
        self.held, self.ended, self.against = ({tuple(t) for t in state[k]} for k in ("held", "ended", "against"))
        self.labels = list(labels)
        self.by_meaning = by_meaning
        self.hold, self.fail = hold, fail
        self.explored_at, self.coverage = explored_at, coverage
        self.search = search
        self.found: Dict[str, Hit] = {}
        self.searched: Dict[str, Optional[dict]] = {}

    def instances(self, kind: str) -> Optional[Mapping[str, Optional[bool]]]:
        sure = self._named(kind)
        if sure is None:
            return None
        out: Dict[str, Optional[bool]] = {}
        for key, o in self.objects.items():
            if sure.get(o["label"]):
                out[key] = True
            elif any(name in sure for name in (o["label"], *o["alternatives"])):
                out[key] = None
        if not any(out.values()):                  # nothing surely of the kind present: the robot searches first
            hit = self._search(kind)
            if hit is not None:
                key, label = hit
                out[key] = True if sure.get(label) else out.get(key)
        return out

    def _named(self, kind: str) -> Optional[Dict[str, bool]]:
        """The detector labels ``kind`` names (label -> whether surely), None when it names none, or names what
        perception keeps out of the map (the word itself, a label it surely names, or the label nearest in meaning)."""
        if non_object_category(kind) is not None:
            return None
        match = vocabulary().match(kind, self.labels)
        if match is None:
            sure = dict.fromkeys(self.by_meaning(kind) if self.by_meaning else (), False)
            named = list(sure)[:1]
        else:
            sure = {label: how in SURE for label, how in match}
            named = [label for label, surely in sure.items() if surely]
        if not sure or any(non_object_category(label) is not None for label in named):
            return None
        return sure

    def _search(self, kind: str) -> Optional[Tuple[str, str]]:
        """The robot's named search for ``kind``: (the hit's key, its label), or None."""
        if self.search is None:
            return None
        hit = self.search(kind)
        if hit is None:
            self.searched[kind] = None
            return None
        return self._take(kind, *hit)

    def _take(self, kind: str, key: str, hit: Hit) -> Tuple[str, str]:
        """A search's hit for ``kind`` taken into the scene: the object present its track went into, else one more
        object under ``key``."""
        if hit["object"] is not None and str(hit["object"]) in self.objects:
            key = str(hit["object"])
        else:
            self.found[key] = hit
            if hit["colours"] is not None:
                self.colours[key] = np.asarray(hit["colours"], dtype=float)
        self.searched[kind] = {"key": key, "t": hit["t"], "label": hit["label"], "confidence": hit["confidence"]}
        return key, hit["label"]

    def colour(self, key: str, colour: str) -> Optional[bool]:
        shares = self.colours.get(key)
        return None if shares is None else check(shares, colour, self.hold, self.fail)

    def attribute(self, key: str, word: str) -> Optional[bool]:
        return None

    def related(self, key: str, relation: str, anchor: str) -> Optional[bool]:
        if key in self.found:                      # a search's hit: what its view may say of it, else undecided
            return True if [relation, _id(anchor)] in self.found[key]["relations"] else None
        if anchor in self.found:
            return None
        if relation == "on":
            return self._on(key, int(anchor))
        if relation not in READ:
            return None
        label, flipped = READ[relation]
        a, b = (int(anchor), int(key)) if flipped else (int(key), int(anchor))
        return self._kept(relation_key(a, label, b))

    def seen(self, key: str, region: str) -> Optional[bool]:
        return None

    def explored(self) -> Optional[bool]:
        if self.explored_at is None or self.coverage is None:
            return None
        return bool(self.coverage >= self.explored_at)          # nothing measured (NaN): not explored

    def _kept(self, triple: Triple) -> Optional[bool]:
        if triple in self.held:
            return True
        if triple in self.ended or triple in self.against:
            return False
        return None

    def _on(self, key: str, anchor: int) -> Optional[bool]:
        """On the anchor, directly or through what holds it up; only a support chain that reaches the floor without
        the anchor holds against it (the engine's direct "on" measured false says nothing of a tray in between)."""
        if relation_key(int(key), "on", anchor) in self.held:
            return True
        obj = self.objects.get(key)
        for _ in range(MAX_CHAIN):
            if obj is None or obj["holder_kind"] != "object":
                break
            if obj["holder"] == anchor:
                return True
            obj = self.objects.get(str(obj["holder"]))
        if obj is not None and obj["holder_kind"] == "floor":
            return False
        return None


def decision_facts(d: Decision, p: Presuppositions, state: Optional[dict], scene: Optional[MeasuredScene]) -> dict:
    """The referents of reading ``p`` with the objects that fit, may fit or were excluded in decision ``d``, and those
    objects as measured (a search's hit, ``scene.found``, as its view measured it): ``referents``, ``objects`` by key
    and ``relations`` (the kept relations held between them, and those a hit's view may say)."""
    referents, named = [], set()
    for i, r in enumerate(p.referents):
        f = d.found[i] if i < len(d.found) else None
        row = {"kind": r.kind, "reference": r.reference, "number": r.number, "colour": r.colour,
               "attributes": list(r.attributes), "relation": r.relation, "anchor": r.anchor,
               "known": f.known if f else None, "fit": list(f.fit) if f else [], "open": list(f.open) if f else [],
               "out": {k: list(v) for k, v in f.out.items()} if f else {}}
        named.update(row["fit"], row["open"], row["out"], d.keys)
        referents.append(row)
    objects, relations = {}, []
    if state is not None:
        found = scene.found if scene is not None else {}
        for key in sorted(named, key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0, k)):
            if key in found:
                o = found[key]
                objects[key] = {"name": o["name"], "label": o["label"], "found_in_view_at_s": o["t"],
                                "position": o["position"], "size": o["size"], "whole": o["whole"],
                                "colours": dict(zip(NAMES, o["colours"])) if o["colours"] is not None else None}
                continue
            o = state["objects"][key]
            shares = state["colours"].get(key)
            objects[key] = {"name": o["name"], "label": o["label"], "alternatives": o["alternatives"],
                            "position": o["position"], "size": o["size"], "whole": o.get("whole"),
                            "holder": o["holder"], "holder_kind": o["holder_kind"], "sightings": o.get("sightings"),
                            "colours": dict(zip(NAMES, shares)) if shares is not None else None}
        ints = {int(k) for k in named if k.isdigit()}
        relations = [list(t) for t in state["held"] if t[0] in ints and t[2] in ints]
        relations += [[key, label, other] for key in sorted(named & set(found))
                      for label, other in found[key]["relations"] if other in ints]
    return {"referents": referents, "objects": objects, "relations": relations}


class StateMap:
    """A scene state's objects as ``object_facts`` reads the robot's object map."""

    def __init__(self, state: dict):
        self.records = {key: SimpleNamespace(id=int(key), **o) for key, o in state["objects"].items()}

    def holds(self, obj) -> Optional[SimpleNamespace]:
        return self.records.get(str(obj.holder)) if obj.holder is not None and obj.holder >= 0 else None


def size_phrase(o) -> Optional[str]:
    width, height = o.size
    if width is None or height is None:
        return None
    text = f"about {width:.1f} m wide and {height:.1f} m tall"
    return text if o.whole else text + " (seen only in part)"


def colour_phrase(shares: Optional[Sequence[float]], hold: float, fail: float) -> Optional[str]:
    if shares is None:
        return None
    held = [name for name in NAMES if check(shares, name, hold, fail)]
    return " and ".join(held) or None


def relation_phrase(label: str) -> str:
    return RELATION_PHRASES.get(label, label.replace("_", " "))


def found_line(o: dict, relations: Sequence[str], hold: float, fail: float) -> str:
    """An object the named search found in one keyframe, worded as a search hit ("<name>: FOUND by searching for it
    ..."), with what that view measured of it."""
    shares = None if o["colours"] is None else [o["colours"][name] for name in NAMES]
    parts = [size_phrase(SimpleNamespace(**o)), colour_phrase(shares, hold, fail)]
    text = f"- {o['name']}: FOUND by searching for it (in one of my views)"
    text += "".join(f", {p}" for p in parts if p)
    return text + (f"; {'; '.join(relations)}" if relations else "")


def facts_text(facts: dict, state: dict, hold: float, fail: float) -> str:
    """The facts of an answer (module docstring) from the :func:`decision_facts` ``facts`` over ``state``; ``hold``
    and ``fail``: the colour check's thresholds.  Objects without a name are left out."""
    spoken = vocabulary().spoken
    m = StateMap(state)
    named = {key: o for key, o in m.records.items() if o.name}
    lines = ["THE OBJECTS OF MY MAP OF THIS PLACE:"]
    for key in sorted(named, key=int):
        o = named[key]
        place = holder_phrase(o, m)
        lines.append(f"- {target_name(o)}" + (f", {place}" if place else ""))
    focus = []
    for key in sorted((k for k in facts["objects"] if k in named), key=int):
        o = named[key]
        others = [article(n) for n in dict.fromkeys(spoken(a) for a in o.alternatives) if n != o.name]
        parts = [holder_phrase(o, m), size_phrase(o), colour_phrase(state["colours"].get(key), hold, fail),
                 f"could also be {' or '.join(others)}" if others else None]
        focus.append(f"- {target_name(o)}: " + ", ".join(p for p in parts if p))
    for a, label, b in facts["relations"]:
        if str(a) in named and str(b) in named:
            focus.append(f"- {target_name(named[str(a)])} {relation_phrase(label)} {target_name(named[str(b)])}")
    for key, o in facts["objects"].items():
        if key in m.records or not o["name"]:
            continue
        said = dict.fromkeys(f"it {relation_phrase(label)} {target_name(named[str(b)])}"
                             for a, label, b in facts["relations"] if a == key and str(b) in named)
        focus.append(found_line(o, list(said), hold, fail))
    text = "\n".join(lines)
    if focus:
        text += "\n\nOBJECTS THE QUESTION IS ABOUT:\n" + "\n".join(focus)
    return text
