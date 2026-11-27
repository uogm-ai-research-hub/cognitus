"""Matches the name a person uses for an object to the label the detector uses for it.

People and detectors name the same object differently: "fridge" and
"refrigerator", "coffee maker" and "coffee machine", "bin" and "trash can".
A word the object vocabulary knows (``vocabulary.py``: WordNet categories of
every label, reviewed) is matched there, with no model at all.  Any other
phrase is matched by meaning: by the nearest neighbour of its CLIP text embedding among
the detector's labels and the names of a broad reference taxonomy, the 1,203
LVIS object categories with their synonyms:

* each label is linked to the reference category that lists it, or else to
  the category of its nearest reference name;
* a phrase nearest to a label, or to a name of a linked category, is that
  label;
* a phrase nearest to a category no label is linked to is a different kind
  of object, and is left to the open-vocabulary search.

The decision is relative, so no similarity threshold is involved: "dog" lies
close to "person" in embedding space, but its nearest name is "dog", so it is
not taken for a person.

The text encoder is the one the YOLOE detector family was trained with
(MobileCLIP-B(LT), ``mobileclip_blt.ts``), so the robot carries one text
model.  It is loaded only while new phrases are embedded and released
afterwards; the embeddings of the reference names and of the detector's labels
are computed once (``python -m cognitus_spatial.naming``, run by the
installer) and read from a cache folder, so matching a phrase needs one
encoder call for that phrase only, and none for a phrase seen before.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .vocabulary import KIND, NARROWER, SAME, vocabulary

TEMPLATE = "a photo of a {}"     # the prompt CLIP is commonly evaluated with for object names


def reference_categories() -> List[List[str]]:
    """The LVIS object categories, each as its list of names (shipped with the ultralytics package)."""
    import ultralytics
    import yaml

    path = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "lvis.yaml"
    names = yaml.safe_load(path.read_text())["names"]
    return [[n.replace("_", " ").strip().lower() for n in str(v).split("/")] for v in names.values()]


class TextEncoder:
    """YOLOE's MobileCLIP text encoder (TorchScript), loaded on demand and released after use.

    ``preload`` starts loading it in the background (when a question arrives, while the language model is still
    working out which objects it is about); ``encode`` waits for it; ``release`` frees it and hands the memory back.
    """

    def __init__(self, weights: str, device: str = "auto", template: str = TEMPLATE):
        self.weights = str(weights)
        self.device = device
        self.template = template
        self._model = None
        self._lock = threading.RLock()

    @property
    def key(self) -> str:
        """What determines the embeddings: model and prompt."""
        return f"{Path(self.weights).name}|{self.template}"

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                import torch
                from ultralytics.nn.text_model import MobileCLIPTS

                device = self.device
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = MobileCLIPTS(torch.device(device), weight=self.weights)
            return self._model

    def preload(self) -> None:
        """Start loading the encoder in the background (no-op while it is loaded)."""
        if self._model is None:
            threading.Thread(target=lambda: self.model, name="text-encoder-load", daemon=True).start()

    def encode(self, texts: Sequence[str], batch: int = 256) -> np.ndarray:
        """Unit-length embeddings of ``texts`` in the prompt template, one row per text."""
        import torch

        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with self._lock:
            model = self.model
            rows = []
            with torch.no_grad():
                for i in range(0, len(texts), batch):
                    tokens = model.tokenize([self.template.format(t) for t in texts[i:i + batch]]).to(model.device)
                    f = model.encode_text(tokens).float()
                    rows.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
            return np.concatenate(rows)

    def release(self) -> None:
        """Free the encoder's memory until it is needed again."""
        with self._lock:
            if self._model is None:
                return
            self._model = None
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        from .detection import _return_freed_heap

        _return_freed_heap()


Embed = Callable[[Sequence[str]], np.ndarray]


class NameMatcher:
    """Nearest-neighbour matching of phrases to the detector's labels against a reference taxonomy."""

    def __init__(self, embed: Embed, categories: Sequence[Sequence[str]], cache_dir: Optional[str] = None,
                 cache_key: str = ""):
        self.embed = embed
        self.names = [n for c in categories for n in c]
        self._name_index = {n: i for i, n in reversed(list(enumerate(self.names)))}
        self.categories = [list(c) for c in categories]
        self._owner = np.array([k for k, c in enumerate(categories) for _ in c], dtype=int)
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._cache_key = cache_key
        self._reference: Optional[np.ndarray] = None
        self._label_vectors: Dict[str, np.ndarray] = {}
        self._phrase_vectors: Dict[str, np.ndarray] = {}   # phrases matched before: no second encoder call
        self._labels: List[str] = []                       # in lower case, as every name is matched
        self._spelling: Dict[str, str] = {}                # each label as the detector writes it
        self._label_set: frozenset = frozenset()
        self._usable: List[str] = []                       # the labels with a vector, in label order
        self._matrix: Optional[np.ndarray] = None          # their vectors stacked (the dict holds views of its rows)
        self._links: Dict[int, str] = {}
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._reference is not None

    def prepare(self) -> None:
        """Embed the reference names once; read them from the cache file when it exists."""
        path = self._cache_path("reference", self.names)
        if path is not None and path.exists():
            reference = np.load(path).astype(np.float32)
        else:
            reference = np.asarray(self.embed(self.names), dtype=np.float32)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, reference.astype(np.float16))
        with self._lock:
            self._reference = reference
        self.set_labels(list(self._spelling.values()))   # labels given before the reference was ready

    def set_labels(self, labels: Sequence[str]) -> None:
        """The labels the detector currently uses (its vocabulary, including learned phrases); their embeddings come
        from the cache when it holds this label list."""
        spelling = {}
        for label in labels:
            spelling.setdefault(label.strip().lower(), label.strip())
        labels = list(spelling)
        path = self._cache_path("labels", labels)
        if path is not None and path.exists() and not self._label_vectors:
            cached = np.load(path).astype(np.float32)
            if len(cached) == len(labels):
                self._label_vectors.update(zip(labels, cached))
        new = [label for label in labels if label not in self._label_vectors]
        vectors = np.asarray(self.embed(new), dtype=np.float32) if new and self.ready else None
        if vectors is not None and path is not None and not self._label_vectors:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors.astype(np.float16))
        with self._lock:
            if vectors is not None:
                self._label_vectors.update(zip(new, vectors))
            self._labels, self._label_set, self._spelling = labels, frozenset(labels), spelling
            self._usable = [label for label in labels if label in self._label_vectors]
            if self._usable:                     # stacked once here, not for every phrase matched
                self._matrix = np.stack([self._label_vectors[label] for label in self._usable])
                self._label_vectors.update(zip(self._usable, self._matrix))
            else:
                self._matrix = None
            self._relink()

    def match(self, phrase: str) -> Optional[str]:
        """The detector label ``phrase`` names, or ``None`` for a kind of object it has no label for."""
        phrase = phrase.strip().lower()
        if phrase in self._label_set:
            return self._spelt(phrase)
        known = self._known(phrase)
        best = known[0] if known else self._nearest(phrase)
        return None if best is None else self._spelt(best)

    def _known(self, phrase: str) -> List[str]:
        """The labels the object vocabulary says ``phrase`` names: the label and its kinds, then the labels said like
        it (an "office chair" may be the detector's "chair"); else (none of those) the labels it is broader or
        narrower than; empty when the vocabulary has none (matching by meaning decides)."""
        v = vocabulary()
        hits = v.match(phrase, self._labels) or []
        strong = [label for label, how in hits if how in (SAME, KIND)]
        if not strong:
            return [label for label, _ in hits]
        return strong + [label for label, how in hits if how == NARROWER and v.said_alike(phrase, label)]

    def _nearest(self, phrase: str) -> Optional[str]:
        """The label nearest to ``phrase`` by meaning (see the module docstring)."""
        if not self.ready or not self._usable:
            return None
        vector = self._phrase_vectors.get(phrase)
        if vector is None and phrase in self._name_index:  # a reference name ("trash can"): its cached vector
            vector = self._reference[self._name_index[phrase]]
        if vector is None:                                  # anything else needs the encoder, once per phrase
            vector = self._phrase_vectors[phrase] = np.asarray(self.embed([phrase]), dtype=np.float32)[0]
        with self._lock:
            labels = self._usable
            to_labels = self._matrix @ vector
            to_names = self._reference @ vector
            best_label, best_name = int(np.argmax(to_labels)), int(np.argmax(to_names))
            if to_labels[best_label] >= to_names[best_name]:
                return labels[best_label]
            return self._links.get(int(self._owner[best_name]))

    def match_all(self, phrase: str) -> List[str]:
        """The labels ``phrase`` names, best first.  The prompt-free detector names things finely ("kitchen table",
        "cocktail table", "wall clock"): the object vocabulary gives "table" every label that is a table (but not
        "table lamp", a lamp, and a "counter" only when no table label exists).  A phrase the vocabulary does not
        know is matched by meaning, with the labels whose head noun it is.  Empty when nothing matches."""
        phrase = phrase.strip().lower()
        known = self._known(phrase)
        if known:
            return [self._spelt(label) for label in known]
        best = phrase if phrase in self._label_set else self._nearest(phrase)
        if best is None:
            return []
        heads = {best, phrase}
        kinds = [label for label in self._labels
                 if label != best and any(label.endswith(" " + head) for head in heads)]
        return [self._spelt(label) for label in [best] + kinds]

    def _spelt(self, label: str) -> str:
        """A label as the detector writes it ("CD"): the matching itself reads every name in lower case."""
        return self._spelling.get(label, label)

    def _relink(self) -> None:
        """Link every label to its reference category; a category keeps the label that fits it best."""
        if self._reference is None:
            return
        best: Dict[int, tuple] = {}
        for label in self._usable:
            listed = [k for k, c in enumerate(self.categories) if label in c]
            if listed:
                category, score = listed[0], np.inf
            else:
                sims = self._reference @ self._label_vectors[label]
                nearest = int(np.argmax(sims))
                category, score = int(self._owner[nearest]), float(sims[nearest])
            if category not in best or score > best[category][0]:
                best[category] = (score, label)
        self._links = {category: label for category, (_, label) in best.items()}

    def _cache_path(self, kind: str, names: Sequence[str]) -> Optional[Path]:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha1((self._cache_key + "\n" + "\n".join(names)).encode()).hexdigest()[:12]
        return self._cache_dir / f"text_{kind}_{digest}.npy"


def build_index(detector_weights: str, encoder_weights: str, cache_dir: str) -> NameMatcher:
    """A matcher for the labels of ``detector_weights`` (read from the checkpoint, no inference), with every
    embedding cached in ``cache_dir``; the encoder is released afterwards."""
    from ultralytics import YOLO

    labels = list(YOLO(detector_weights).names.values())
    encoder = TextEncoder(encoder_weights)
    matcher = NameMatcher(encoder.encode, reference_categories(), cache_dir=cache_dir, cache_key=encoder.key)
    matcher.prepare()
    matcher.set_labels(labels)
    encoder.release()
    return matcher


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Embed the reference names and the detector's labels once (cache).")
    ap.add_argument("--detector", required=True, help="weights of the prompt-free detector (labels)")
    ap.add_argument("--encoder", required=True, help="MobileCLIP text encoder, mobileclip_blt.ts")
    ap.add_argument("--cache", required=True, help="folder of the cached embeddings")
    a = ap.parse_args()
    matcher = build_index(a.detector, a.encoder, a.cache)
    print(f"name index: {len(matcher.names)} reference names, {len(matcher._labels)} labels in {a.cache}")


if __name__ == "__main__":
    main()
