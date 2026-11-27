"""The judge model's check of the names said (``name_judge``): the items, the blind batches, collecting and scoring."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from name_judge import (COARSE, FINE, OWNER, PASSES, SHEET, collect, export, kappa, outputs, plan,  # noqa: E402
                        read_jsonl, said_word, score)
from cognitus_spatial.track_naming import Tree  # noqa: E402
from cognitus_spatial.vocabulary import vocabulary  # noqa: E402

# (objectId, annotated label, truth, the rule's first name): fine names are label senses, coarse ones categories only
OBJECTS = [(1, "office chair", "chair.n.01", "chair.n.01"), (2, "table", "table.n.02", "table.n.02"),
           (3, "armchair", "armchair.n.01", "chair.n.01"), (4, "couch", "sofa.n.01", "sofa.n.01"),
           (5, "trash can", "ashcan.n.01", "instrumentality.n.03"), (6, "kitchen cabinets", "cabinet.n.01",
                                                                     "instrumentality.n.03"),
           (7, "chair", "chair.n.01", "structure.n.01"), (8, "desk", "desk.n.01", "chair.n.01")]


@pytest.fixture(scope="module")
def tree():
    return Tree.from_vocabulary()


def write_run(tmp: Path, homes: int = 4) -> Path:
    """A names file of ``homes`` homes with the objects above, and their aggregations; one track silent."""
    names, scenes = tmp / "names.jsonl", tmp / "scenes"
    lines = []
    for h in range(homes):
        scene = f"scene{h:04d}_00"
        (scenes / scene).mkdir(parents=True)
        groups = [{"id": k, "objectId": oid, "label": label} for k, (oid, label, _, _) in enumerate(OBJECTS)]
        (scenes / scene / f"{scene}.aggregation.json").write_text(json.dumps({"segGroups": groups}))
        for oid, _, truth, said in OBJECTS:
            lines.append({"method": "ours", "track": f"{scene}/{oid}", "truth": truth, "frames": [0, 10, 20],
                          "names": [None, said, said]})
            lines.append({"method": "track_vote", "track": f"{scene}/{oid}", "truth": truth, "frames": [0],
                          "names": ["table.n.02"]})
        lines.append({"method": "ours", "track": f"{scene}/99", "truth": "chair.n.01", "frames": [0],
                      "names": [None]})
    names.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return names


def test_the_word_said_is_the_detectors_own_word_for_the_sense_or_its_head_word(tree):
    vocab = vocabulary()
    assert said_word("chair.n.01", tree, vocab) == "chair"
    assert said_word("sofa.n.01", tree, vocab) == "couch"                # no reviewed label is called "sofa"
    assert said_word("instrumentality.n.03", tree, vocab) == "instrumentality"
    assert said_word("coffee_table.n.01", tree, vocab) == "cocktail table"   # LVIS's label, not the spoken "table"
    assert said_word("refrigerator.n.01", tree, vocab) == "refrigerator"      # WordNet does not list "fridge" for it


def test_kappa_is_cohens():
    a = [True] * 6 + [False] * 4
    b = [True] * 5 + [False] * 3 + [True] * 2
    observed, chance = 0.7, 0.6 * 0.7 + 0.4 * 0.3
    assert kappa(a, b) == pytest.approx((observed - chance) / (1 - chance))
    assert kappa(a, a) == pytest.approx(1.0)
    assert kappa([True] * 3, [True] * 3) is None


def test_a_pass_asks_every_item_once_and_repeats_a_share_in_another_batch():
    items = [f"e{k:03d}" for k in range(1, 301)]
    batches = plan(items, 1, 0.1, 100)
    assert len(batches) == 4 and max(map(len, batches)) <= 100 and min(map(len, batches)) >= 80
    mains = [i for b in batches for i, role in b if role == "main"]
    assert sorted(mains) == items
    where = {i: k for k, b in enumerate(batches) for i, role in b if role == "main"}
    repeats = [(k, i) for k, b in enumerate(batches) for i, role in b if role == "repeat"]
    assert len(repeats) == 30 and all(where[i] != k for k, i in repeats)
    assert plan(items, 2, 0.1, 100) != batches


def test_export_samples_both_strata_and_shows_no_verdict(tmp_path, tree):
    names = write_run(tmp_path)
    out = tmp_path / "e5"
    export(names, tmp_path / "scenes", out, n=10, seed=0, repeat_share=0.2, batch_size=6)
    items = read_jsonl(out / "items.jsonl")
    assert len(items) == len({i["track"] for i in items}) == 10
    assert {i["stratum"] for i in items} == {FINE, COARSE} and sum(i["stratum"] == COARSE for i in items) == 5
    labels = {oid: label for oid, label, _, _ in OBJECTS}
    assert all(i["label"] == labels[int(i["track"].split("/")[1])] for i in items)
    key = {k["item"]: k for k in read_jsonl(out / "wordnet_key.jsonl")}
    assert {key[i["item"]]["relation"] for i in items} <= {"same", "coarser", "finer", "wrong"}
    calls = read_jsonl(out / "calls.jsonl")
    for p in PASSES:
        mine = [c for c in calls if c["pass"] == p]
        assert sorted(c["item"] for c in mine if c["role"] == "main") == sorted(i["item"] for i in items)
        assert sum(c["role"] == "repeat" for c in mine) == 2
    text = "".join(p.read_text() for p in (out / "batches").glob("judge_*.txt"))
    assert text.count("### n") == len(calls)
    for word in ("right", "wrong", "finer", "coarser", ".n.0", "scene0"):
        assert word not in text
    assert (out / "batches" / "instructions.txt").read_text().count("\n") == 1
    assert json.loads((out / "batches.json").read_text())[0][0] == "judge_a_000"


def answer_all(out: Path, flip: dict) -> None:
    """Answers that follow WordNet's verdict (useful when the name is fine), each pass flipping the items given."""
    items = {i["item"]: i for i in read_jsonl(out / "items.jsonl")}
    key = {k["item"]: k for k in read_jsonl(out / "wordnet_key.jsonl")}
    lines = {}
    for c in read_jsonl(out / "calls.jsonl"):
        right = key[c["item"]]["relation"] in ("same", "coarser")
        if c["item"] in flip.get(c["pass"], ()) and c["role"] == "main":
            right = not right
        useful = items[c["item"]]["stratum"] == FINE
        lines.setdefault(c["batch"], []).append(f"{c['cid']} {'Yes' if right else 'No'} {'Yes' if useful else 'no.'}")
    for batch, rows in lines.items():
        (out / "outputs" / f"{batch}.txt").write_text("\n".join(rows) + "\n")


def test_collect_writes_the_owners_sheet_and_score_measures_both_passes_and_the_owner(tmp_path):
    names = write_run(tmp_path, homes=6)
    out = tmp_path / "e5"
    export(names, tmp_path / "scenes", out, n=24, seed=0, repeat_share=0.25, batch_size=10)
    first = read_jsonl(out / "items.jsonl")[0]["item"]
    answer_all(out, {"judge_b": {first}})
    collect(out)
    raw = (out / "owner_review.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    assert tuple(rows[0]) == SHEET and [r["item"] for r in rows] == [i["item"] for i in read_jsonl(out / "items.jsonl")]
    assert rows[0]["passes_disagree"] == "Yes" and all(r["passes_disagree"] == "No" for r in rows[1:])
    assert all(r[c] == "" for r in rows for c in OWNER) and "relation" not in raw.decode("utf-8-sig")
    score(out, None)
    s = json.loads((out / "score.json").read_text())
    a, b = s["passes"]["judge_a"], s["passes"]["judge_b"]
    assert a["correct"]["all"]["share"] == 1.0 and a["correct"]["all"]["kappa"] == pytest.approx(1.0)
    assert b["correct"]["all"]["share"] == pytest.approx(23 / 24, abs=1e-4)
    assert a["useful"][FINE]["share"] == 1.0 and a["useful"][COARSE]["share"] == 0.0
    assert a["self_agreement"]["correct"] == {"pairs": 6, "same": 1.0}
    assert s["between_passes"]["correct"]["share"] == pytest.approx(23 / 24, abs=1e-4)
    # a human reviewer fills in the sheet in Excel, which may save it with semicolons; collect then keeps it
    for r in rows:
        r.update(owner_correct="yes", owner_useful="No")
    with (out / "owner_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit):
        collect(out)
    score(out, out / "owner_review.csv")
    owner = json.loads((out / "score.json").read_text())["owner"]
    assert owner["items"] == 24 and owner["useful"][FINE]["share"] == 0.0
    assert owner["against_judge_a"]["useful"]["n"] == 24


def test_an_answer_line_is_read_with_its_id_and_two_answers(tmp_path):
    path = tmp_path / "out.txt"
    path.write_text("n001 Yes No\n### n002: no yes\n\nn003 maybe Yes\nn004 Yes\n")
    found, bad = outputs(path)
    assert found == {"n001": (True, False), "n002": (False, True)}
    assert bad == ["n003 maybe Yes", "n004 Yes"]
