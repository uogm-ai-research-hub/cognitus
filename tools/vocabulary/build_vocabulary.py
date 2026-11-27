"""Build the object vocabulary of the prompt-free detector: one WordNet sense per object label, its category path, the
name the robot speaks for it, and an index of the words people use for those categories.

    python tools/vocabulary/build_vocabulary.py --labels labels.txt --lvis lvis_v1_categories.py \
        --wordnet <nltk_data dir> [--out src/cognitus_spatial/cognitus_spatial/data]

Run offline, once per detector (the output files are committed; the robot needs neither WordNet nor this script):

* ``--labels``: the detector's built-in names, one per line (written by ``tools/vocabulary/detector_names.py``);
* ``--lvis``: LVIS v1's category list with the official WordNet synset of each category (detectron2's
  ``detectron2/data/datasets/lvis_v1_categories.py``; read, never executed);
* ``--wordnet``: an NLTK data folder holding the ``wordnet`` corpus (Princeton WordNet 3.0).

The sense of a label comes, in this order, from the list reviewed by hand (``vocabulary_reviewed.tsv``: the labels
seen in the demo scenes, each checked, corrections with their reason), from LVIS when the label is one of its
category names or synonyms (the annotators' sense), from WordNet's most frequent physical sense of the label (an
object, food, plant, animal or person; written as one word, as in "tabletop", if not found), and from the label's
head noun ("dinning table" is a table).  Labels the non-object table routes elsewhere (places, materials, image terms)
get none.  Only reviewed and LVIS senses are trusted for speech (``vocabulary.py``).

The spoken (basic-level) name is the label's head noun when that noun, said alone, means a category on the label's
path ("cocktail table" -> "table", "paper towel" -> "towel"); otherwise the label itself ("kitchen island": an island
alone is land; "couch").  A label whose path passes through "person" is said as "person" (a camera does not measure
a profession).  The reviewed list can set the name.

Outputs, in ``--out``:

* ``object_vocabulary.tsv``: label, sense, source of the sense, spoken name, the category path (the sense and every
  category above it, nearest first, up to the physical-entity level) and the wholes WordNet makes the sense a part
  of (a tabletop of a table, a lampshade of a lamp);
* ``vocabulary_words.tsv``: every lemma (in its spoken form) of every category on a label's path or up to two levels
  below a label's sense ("trash can" is a kind of the label "bin"; not below a label with more than BELOW_MAX such
  kinds), with its senses among those categories in
  WordNet's order (rare senses dropped when a common one exists); this is how a person's word finds its categories.
  A word for anything else is left to the matching by meaning;
* ``vocabulary_below.tsv``: for each word sense below the labels, the categories above it up to a label's path
  (how "trash can" reaches "bin").
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

OBJECT_LEXNAMES = {"noun.artifact", "noun.food", "noun.plant", "noun.animal", "noun.object", "noun.person"}
BELOW_MAX = 40                         # most kinds two levels below a label that are indexed (see main)
ROOT = "physical_entity.n.01"          # the path stops below this (everything on it is a physical entity)
DATA = Path(__file__).resolve().parents[2] / "src" / "cognitus_spatial" / "cognitus_spatial" / "data"


def first_path(synset) -> list:
    """The shortest hypernym path from the root to ``synset``, ties broken by the names along it: the same path on
    every machine (NLTK does not promise an order for ``hypernym_paths``)."""
    return min(synset.hypernym_paths(), key=lambda p: (len(p), [s.name() for s in p]))


def read_lvis(path: Path) -> Dict[str, List[str]]:
    """LVIS name or synonym (spoken form) -> the synsets of the categories that list it (the file is parsed, not
    executed)."""
    tree = ast.parse(path.read_text())
    cats = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "LVIS_CATEGORIES")
    names: Dict[str, List[str]] = collections.defaultdict(list)
    for c in cats:
        for n in [c["name"], *c["synonyms"]]:
            n = n.split("_(")[0].replace("_", " ").strip().lower()
            if c["synset"] not in names[n]:
                names[n].append(c["synset"])
    return names


def read_table(path: Path) -> Dict[str, List[str]]:
    """A TSV with comment lines: first column -> the other columns."""
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                cols = line.split("\t")
                rows[cols[0].strip().lower()] = [c.strip() for c in cols[1:]]
    return rows


class Builder:
    def __init__(self, wn, lvis: Dict[str, List[str]], overrides: Dict[str, List[str]], non_objects: Dict[str, list]):
        self.wn, self.lvis, self.overrides, self.non_objects = wn, lvis, overrides, non_objects
        self.synsets = {s.name() for s in wn.all_synsets(pos="n")}

    def physical(self, synset) -> bool:
        return synset.lexname() in OBJECT_LEXNAMES

    def sense(self, label: str) -> Tuple[Optional[object], str]:
        """(synset or None, where it came from)."""
        wn = self.wn
        if label in self.overrides:
            name = self.overrides[label][0] if self.overrides[label] else ""
            return (wn.synset(name) if name and name != "-" else None), "reviewed"
        if label in self.non_objects:
            return None, "not an object"
        if len(self.lvis.get(label, [])) == 1 and self.lvis[label][0] in self.synsets:
            return wn.synset(self.lvis[label][0]), "lvis"   # LVIS added a few synsets of its own ("stop_sign.n.01")
        for form, source in ((label.replace(" ", "_"), "wordnet"), (label.replace(" ", ""), "wordnet")):
            senses = [s for s in wn.synsets(form, pos="n") if self.physical(s)]
            if senses:
                return senses[0], source
        if " " in label:
            synset, _ = self.sense(label.split()[-1])
            if synset is not None:
                return synset, "head noun"
        return None, "none"

    def ancestors(self, synset) -> List[Tuple[object, int]]:
        """``(category, steps up)`` for the synset and every category above it (all its hypernyms: a billiard table
        is a table and game equipment), nearest first, ties by name, below ROOT: the same list on every machine."""
        depth = {synset: 0}
        frontier = [synset]
        while frontier:
            nxt = []
            for s in frontier:
                for h in s.hypernyms() + s.instance_hypernyms():
                    if h not in depth:
                        depth[h] = depth[s] + 1
                        nxt.append(h)
            frontier = nxt
        above = set(first_path(self.wn.synset(ROOT)))           # physical_entity and entity
        return sorted(((s, d) for s, d in depth.items() if s not in above), key=lambda p: (p[1], p[0].name()))

    def path(self, synset) -> List[object]:
        return [s for s, _ in self.ancestors(synset)]

    def spoken(self, label: str, path: List[object]) -> str:
        """The label's head noun when, said alone, it means a category on the label's path ("cocktail table" ->
        "table"); otherwise the label ("kitchen island": an island alone is land)."""
        if label in self.overrides and len(self.overrides[label]) > 1 and self.overrides[label][1]:
            return self.overrides[label][1]
        if any(s.name() == "person.n.01" for s in path):
            return "person"           # "professional", "nurse", "folk artist": a camera does not measure a role
        head = label.split()[-1]
        alone = next((s for s in self.wn.synsets(head, pos="n") if self.physical(s)), None)
        return head if head != label and alone is not None and alone in path else label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--lvis", required=True, type=Path)
    ap.add_argument("--wordnet", required=True, help="NLTK data folder with the wordnet corpus")
    ap.add_argument("--out", type=Path, default=DATA)
    a = ap.parse_args()

    import nltk
    nltk.data.path.insert(0, a.wordnet)
    from nltk.corpus import wordnet as wn

    labels = list(dict.fromkeys(l.strip() for l in a.labels.read_text().splitlines() if l.strip()))
    b = Builder(wn, read_lvis(a.lvis), read_table(a.out / "vocabulary_reviewed.tsv"),
                read_table(a.out / "non_object_names.tsv"))
    rows, closure, below = [], set(), set()
    for label in labels:
        key = label.lower()
        synset, source = b.sense(key)
        if synset is None:
            rows.append((label, "", source, "", "", ""))
            continue
        path = b.path(synset)
        closure.update(path)
        kinds = [h for child in synset.hyponyms() for h in [child, *child.hyponyms()]]
        if len(kinds) <= BELOW_MAX:       # a broad label ("person", "food") would bring thousands of rare words
            below.update(kinds)
        wholes = sorted({h for h in synset.part_holonyms()}, key=lambda h: h.name())
        rows.append((label, synset.name(), source, b.spoken(key, path), ">".join(s.name() for s in path),
                     " ".join(h.name() for h in wholes)))

    below -= closure
    known = closure | below
    words: Dict[str, List[str]] = {}
    for synset in sorted(known, key=lambda s: s.name()):
        for lemma in synset.lemmas():
            word = lemma.name().replace("_", " ").lower()
            if word in words:
                continue
            senses = wn.synsets(lemma.name(), pos="n")
            # the senses on a label's path first ("mug" the drinking vessel before "mug" the dupe), then the more
            # specific ones; a rare sense (never seen in WordNet's tagged texts) is dropped when a common one exists:
            # "can" is a tin can, not slang for a toilet
            ranked = [s for s in senses if s in closure] + [s for s in senses if s in below]
            common = [s for s in ranked if sum(l.count() for l in s.lemmas() if l.name().lower() == lemma.name().lower())]
            words[word] = [s.name() for s in (common or ranked[:1])]
    chains = {}
    for synset in below:          # a word's sense below the labels: the categories up to the nearest on a label's path
        up = b.ancestors(synset)[1:]
        reach = min((d for s, d in up if s in closure), default=None)
        chains[synset.name()] = [s.name() for s, d in up if reach is not None and d <= reach]
    digest = hashlib.sha1("\n".join(labels).encode()).hexdigest()[:12]
    header = (f"# Generated by tools/vocabulary/build_vocabulary.py from {len(labels)} detector labels (sha1 {digest}),\n"
              f"# LVIS v1 categories and WordNet {wn.get_version()}; do not edit: change vocabulary_reviewed.tsv.\n")
    (a.out / "object_vocabulary.tsv").write_text(
        header + "# label\tsense\tsource\tspoken\tpath\twholes it is a part of\n"
        + "".join("\t".join(r) + "\n" for r in rows))
    (a.out / "vocabulary_words.tsv").write_text(
        header + "# word\tsenses (WordNet order)\n"
        + "".join(f"{w}\t{' '.join(s)}\n" for w, s in sorted(words.items())))
    used = {name for senses in words.values() for name in senses}
    (a.out / "vocabulary_below.tsv").write_text(
        header + "# sense below every label\tthe categories above it, up to the first on a label's path\n"
        + "".join(f"{name}\t{'>'.join(chain)}\n" for name, chain in sorted(chains.items()) if name in used))
    sources = collections.Counter(r[2] for r in rows)
    print(f"{len(rows)} labels: {dict(sources)}; {len(words)} words over {len(known)} categories")


if __name__ == "__main__":
    main()
