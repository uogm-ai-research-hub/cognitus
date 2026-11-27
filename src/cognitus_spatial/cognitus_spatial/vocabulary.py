"""Object names: the common indoor words, and the object vocabulary of the prompt-free detector.

In a module of its own: the voice and platform nodes need the words, not the perception libraries.

The vocabulary (``data/object_vocabulary.tsv``, ``data/vocabulary_words.tsv``, built offline by
``tools/vocabulary/build_vocabulary.py`` from WordNet and LVIS, senses of the labels seen in the demo scenes reviewed
by hand) gives every object label of the detector its category (a WordNet sense) and the chain of categories above
it, and the name the robot says for it.  People and the detector name things at different levels: the detector says
"cocktail table", a person "table" or "coffee table", and the robot should say "table".  One shared vocabulary lets
every layer agree:

* ``spoken(label)``: the name said for a label (basic level: "cocktail table" -> "table"; a person's role -> "person");
  only senses from LVIS or the reviewed list are generalised, any other label is said as it is;
* ``match(word, labels)``: which of ``labels`` a person's ``word`` names, strongest first: the label itself, a label
  of the word's own kind (said as the word, or the word is one of its names: "sofa" is the "couch"), then a label
  the word is broader than ("furniture") or narrower than ("trash can" for a "bin"); ``None`` for a word the
  vocabulary does not know (the matching by meaning takes over);
* ``same_kind(a, b)``: whether two labels are said alike ("kitchen table", "cocktail table");
* ``part_of(part, whole)``: whether one label names a part of the other ("table top", "cocktail table");
* ``kinds(name)``: every category a label or a person's word falls under ("man": a person, an organism, ...).

Loading reads about 0.6 MB of text once per process, on first use.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Common indoor object names: hint words for speech recognition and the word
# list of the YOLO-World baselines (srm-v1 / srm-v2).  Perception itself is not
# limited to it (prompt-free detector).  "table" stands for COCO's "dining
# table" and for desks: prompting both splits one table into two labels.
INDOOR_VOCABULARY = (
    "person", "chair", "couch", "bed", "table", "potted plant", "tv", "laptop", "keyboard",
    "cell phone", "book", "clock", "vase", "cup", "bottle", "bowl", "backpack", "handbag", "microwave", "oven",
    "toaster", "sink", "refrigerator", "toilet", "lamp", "trash can", "paper towel", "kettle", "coffee machine",
    "pillow", "picture frame", "box", "basket", "printer",
)

DATA = Path(__file__).with_name("data")
TRUSTED = ("lvis", "reviewed")       # senses that may be generalised in speech

# How a label stands to a person's word, strongest first.
SAME, KIND, BROADER, NARROWER = "same", "kind", "broader", "narrower"
STRENGTH = {SAME: 0, KIND: 1, BROADER: 2, NARROWER: 3}


@dataclass(frozen=True)
class Entry:
    sense: str                 # WordNet sense ("" for none)
    trusted: bool              # from LVIS or reviewed by hand
    spoken: str                # the name said for the label
    path: Tuple[str, ...]      # the sense and every category above it, nearest first
    wholes: Tuple[str, ...] = ()   # what WordNet makes the sense a part of (a tabletop: a table)


class ObjectVocabulary:
    def __init__(self, entries: Dict[str, Entry], words: Dict[str, Tuple[str, ...]],
                 below: Dict[str, Tuple[str, ...]]):
        self.entries = entries
        self.words = words
        self.below = below                 # a word's sense below every label -> the categories above it
        self.above: Dict[str, Tuple[str, ...]] = {}       # every category on a label's path -> those above it
        for e in entries.values():
            for k, sense in enumerate(e.path):
                self.above.setdefault(sense, e.path[k + 1:])
        lemmas: Dict[str, set] = {}
        for word, senses in words.items():
            for sense in senses:
                lemmas.setdefault(sense, set()).add(word)
        self._lemmas = {sense: frozenset(names) for sense, names in lemmas.items()}

    @classmethod
    def read(cls, folder: Path = DATA) -> "ObjectVocabulary":
        entries: Dict[str, Entry] = {}
        for cols in _rows(folder / "object_vocabulary.tsv"):
            label, sense, source, spoken, path, wholes = (cols + [""] * 6)[:6]
            if sense:
                entries[label.lower()] = Entry(sense, source in TRUSTED, spoken or label.lower(),
                                               tuple(path.split(">")) if path else (sense,), tuple(wholes.split()))
        words = {cols[0]: tuple(cols[1].split()) for cols in _rows(folder / "vocabulary_words.tsv") if len(cols) > 1}
        below = {cols[0]: tuple(cols[1].split(">")) for cols in _rows(folder / "vocabulary_below.tsv")
                 if len(cols) > 1}
        return cls(entries, words, below)

    # ------------------------------------------------------------ labels
    def entry(self, label: str) -> Optional[Entry]:
        return self.entries.get(label.strip().lower())

    def spoken(self, label: str) -> str:
        """The name said for ``label``: its basic-level name for a trusted sense, else the label itself."""
        e = self.entry(label)
        return e.spoken if e is not None and e.trusted else label.strip().lower()

    def same_kind(self, a: str, b: str) -> bool:
        """Whether two labels are said alike ("kitchen table" and "cocktail table" are both a table)."""
        return a == b or self.spoken(a) == self.spoken(b)

    def said_alike(self, word: str, label: str) -> bool:
        """Whether a person's ``word`` is itself a label said like ``label`` ("office chair" and "swivel chair",
        both said "chair"): the detector may give either name to one object."""
        return self._alike(_singulars(_clean(word)), label)

    def _alike(self, forms: Sequence[str], label: str) -> bool:
        return any(f in self.entries and self.same_kind(f, label) for f in forms)

    def part_of(self, part: str, whole: str) -> bool:
        """Whether a ``part`` label names a part of what a ``whole`` label names: a "table top" of a "cocktail
        table", a "lamp shade" of a "lamp" (WordNet's part-whole links, for trusted senses only)."""
        p, w = self.entry(part), self.entry(whole)
        return bool(p and w and p.trusted and w.trusted and any(h in w.path for h in p.wholes))

    def kinds(self, name: str) -> Tuple[str, ...]:
        """Every category ``name`` (a label, or a person's word) falls under: its senses and all those above them,
        nearest first; empty for a name the vocabulary does not know."""
        out: List[str] = []
        e = self.entry(name)
        if e is not None:
            out += e.path
        for sense in self.senses(name):
            out += (sense,) + self.above.get(sense, self.below.get(sense, ()))
        return tuple(dict.fromkeys(out))

    # ------------------------------------------------------------ words
    def senses(self, word: str) -> Tuple[str, ...]:
        """The categories a person's ``word`` names, most common first (plural words too); empty if unknown."""
        for form in _singulars(_clean(word)):
            if form in self.words:
                return self.words[form]
        return ()

    def knows(self, word: str) -> bool:
        """Whether ``word`` is a label or a word of the vocabulary (else it is matched by meaning)."""
        return any(form in self.entries or form in self.words for form in _singulars(_clean(word)))

    def match(self, word: str, labels: Sequence[str]) -> Optional[List[Tuple[str, str]]]:
        """``(label, how)`` for each of ``labels`` the ``word`` names, strongest first (``SAME``, ``KIND``,
        ``BROADER``, ``NARROWER``; within one strength in the order of ``labels``).  ``None`` when the vocabulary
        knows neither the word nor a label of that name: the caller falls back to matching by meaning."""
        if not self.knows(word):
            return None
        forms = _singulars(_clean(word))
        senses = self.senses(word)
        hits = []
        for k, label in enumerate(labels):
            how = self._relation(label.strip().lower(), forms, senses)
            if how is not None:
                hits.append((STRENGTH[how], k, label, how))
        return [(label, how) for _, _, label, how in sorted(hits)]

    def _relation(self, label: str, forms: Sequence[str], senses: Sequence[str]) -> Optional[str]:
        if label in forms:
            return SAME
        e = self.entry(label)
        if e is None:
            return None
        if self.spoken(label) in forms:
            return KIND                            # "cocktail table" is said as "table", like "kitchen table"
        # the word's most common sense that relates to this label decides (a "table" is furniture, not a plateau)
        for sense in senses:
            if e.sense == sense:
                return KIND                        # "sofa" names the couch, "tv" the television
            if sense in e.path:
                # a kind of what the word names, said by one of its names ("drinking glass": a wine glass, said
                # "glass"), or, for an unreviewed label, by the head-noun rule ("dinning table" is a table); a name
                # alone never carries a word to another sense ("toilet" is also "pot": a cooking pot is no toilet)
                named = (e.trusted and e.spoken in self._lemmas.get(sense, ())) or label.split()[-1] in forms
                return KIND if named else BROADER
            if e.sense in self.below.get(sense, ()) or e.sense in self.above.get(sense, ()):
                return NARROWER                    # "trash can" may be the "bin", a "desk" the "table"
        if self._alike(forms, label):
            return NARROWER                        # an "office chair" may be the detector's "chair", not surely
        return None


def _rows(path: Path) -> List[List[str]]:
    if not path.exists():
        return []
    return [line.rstrip("\n").split("\t") for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def _clean(word: str) -> str:
    return " ".join(word.strip().lower().split())


def _singulars(word: str) -> Tuple[str, ...]:
    forms = [word]
    if word.endswith("ies"):
        forms.append(word[:-3] + "y")
    if word.endswith("es"):
        forms.append(word[:-2])
    if word.endswith("s") and not word.endswith("ss"):
        forms.append(word[:-1])
    return tuple(dict.fromkeys(forms))


_LOCK = threading.Lock()
_SHARED: Optional[ObjectVocabulary] = None


def vocabulary() -> ObjectVocabulary:
    """The detector's object vocabulary, read once per process."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = ObjectVocabulary.read()
        return _SHARED
