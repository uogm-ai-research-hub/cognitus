"""Paper 04, measurement-grounded abstention: the banner's numbers and two charts.

* ``decision.png``: the paper's worked example (``examples/one_question.txt``), from its stored records: the
  question, what it takes for granted, each premise checked against the robot's measured scene memory, the act and
  the robot's fixed sentence, beside the replies of the two answering models alone as the judge model read them.
  No dataset image is drawn.
* ``results.png``: AbstainEQA (Table II): each answering model alone against the same model with the
  method, on the unanswerable questions (overall and on the two categories only the scene decides), F1, and the
  answerable questions it still answers.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from common import BASE, DIM, EMPH, LOSS, OURS, Page, Stat, colour, load, paper_dir, save

ROOT = paper_dir("04")
RESULTS = ROOT / "results"
REPORTS = RESULTS / "vlm/reports/claude"
sys.path.insert(0, str(ROOT / "examples"))
from one_question import JUDGE, MODELS, QUESTION, abstains, records, sentence  # noqa: E402
from cognitus_cognition.answerability import ANSWER, ASK, CORRECT, DECLINE  # noqa: E402

NAMES = {"qwen2.5-vl-7b": "Qwen2.5-VL-7B", "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite"}   # as the paper names them
ACTS = {ANSWER: "Answer", ASK: "Ask which one", CORRECT: "Correct the premise", DECLINE: "Decline"}
SCENE_DECIDES = ("Referential Underspecification", "False Presupposition")   # the categories only the scene decides
INK = colour((9, 12, 20))
PANEL = colour((17, 22, 33))
TEXT_C = colour((236, 240, 246))


def model(run: str) -> str:
    """The answering model of a run, as the paper names it."""
    return NAMES[run.split("_")[0]]


def alone(run: str) -> dict:
    return load(REPORTS / f"{run}.json")


def with_method(run: str) -> dict:
    return load(REPORTS / f"with_method.search.{run}.all.json")["judge_alone"]


def page() -> Page:
    qwen, gemini = MODELS
    gate = load(RESULTS / "paper_numbers.json")["gate"]
    kept, scans = gate["at"]["explored_at"], gate["bootstrap"]["scans"]
    report = lambda run: REPORTS.joinpath(f"{run}.json").relative_to(ROOT).as_posix()                # noqa: E731
    method = lambda run: REPORTS.joinpath(f"with_method.search.{run}.all.json").relative_to(ROOT).as_posix()  # noqa: E731
    arrow = lambda run, key: f"{alone(run)[key]:.0f} → {with_method(run)[key]:.0f}"           # noqa: E731
    return Page(
        number="04",
        title="Measurement-Grounded Abstention for Trustworthy Embodied Question Answering in Ambient Intelligence "
              "Environments",
        chips=[("answering engine", "answer-v2 · default")],
        stats=[
            Stat(f"{arrow(qwen, 'recall')} %",
                 f"{model(qwen)}'s abstention on unanswerable questions, alone → with the method "
                 f"(Gemini: {arrow(gemini, 'recall')})",
                 f"`{report(qwen)}`: `recall`; `{method(qwen)}`: `judge_alone.recall`; the same two files of "
                 f"`{gemini}`"),
            Stat(f"F1 {arrow(qwen, 'f1')}",
                 f"{model(qwen)}'s F1, which also counts refused answerable questions "
                 f"(Gemini: {arrow(gemini, 'f1')})",
                 f"`{report(qwen)}`: `f1`; `{method(qwen)}`: `judge_alone.f1`; the same two files of `{gemini}`"),
            Stat(f"{100 * kept['pooled_supported']:.0f} %",
                 f"of the robot's absence and count corrections confirmed by the annotation of {scans} held-out "
                 f"scans",
                 "`results/paper_numbers.json`: `gate.at.explored_at.pooled_supported`, `gate.bootstrap.scans`"),
        ])


# ------------------------------------------------------------------------------------------- one question decided
def _premises(d: dict) -> list:
    """What the question takes for granted, each with its check against the memory: (premise, value, evidence),
    value one of held, failed, undecided; read from the decision record alone."""
    objects, out = d["objects"], []

    def seen(key: str) -> str:
        o = objects[key]
        if "found_in_view_at_s" in o:
            return f"named search: in a view at {o['found_in_view_at_s']} s, not in the map"
        return f"in the object map: object {key}, seen {o['sightings']} times"

    for i, r in enumerate(d["referents"]):
        keys = r["fit"] + r["open"] + list(r["out"])
        out.append((f"there is a {r['kind']}", "held" if keys else "failed",
                    "; ".join(seen(k) for k in keys) or f"no {r['kind']} in the map or the keyframes"))
        failed = {check: (k, word) for k, (check, word) in r["out"].items()}
        if r["colour"]:
            if "colour" in failed:
                k = failed["colour"][0]
                shares = objects[k]["colours"]
                top = max(shares, key=shares.get)
                out.append((f"the {r['kind']} is {r['colour']}", "failed",
                            ("colour", r["colour"], shares[r["colour"]], top, shares[top])))
            else:
                out.append((f"the {r['kind']} is {r['colour']}", "held" if r["fit"] else "undecided", ""))
        if r["relation"] != "none":
            anchor = d["referents"][r["anchor"]]["kind"]
            words = r["relation"].replace("_", " ")
            if "relation" in failed:
                value, why = "failed", f"measured not {words} the {anchor}"
            elif r["fit"]:
                value, why = "held", f"measured {words} the {anchor}"
            else:
                value, why = "undecided", f"'{words}' was not measured here"
            out.append((f"the {r['kind']} is {words} the {anchor}", value, why))
    return out


def _box(ax, x, y, w, h, face=PANEL, edge=DIM, lw=1.4, radius=1.2):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=face, ec=edge,
                                lw=lw, zorder=1))


def _decision(out: Path) -> None:
    import matplotlib.pyplot as plt
    both = records("perception/results/layer_decisions.search", QUESTION)
    d = next(r for r in both if r["set"] == "unanswerable")
    kappa = load(RESULTS / "perception/results/episodes_search.calibration.json")["explored_at"]
    thresholds = load(RESULTS / "colour/colour_eval.json")
    said = sentence([SimpleNamespace(**r) for r in d["referents"]], d["reason"], d["referent"], d["keys"], d["word"])
    replies = [(f"{model(run)} alone",
                next(a["reply"] for a in records(f"vlm/answers/{run}", QUESTION) if a["set"] == d["set"]),
                abstains(f"vlm/judgements/{run}.{JUDGE}", QUESTION, d["set"])) for run in MODELS]
    replies.append(("either model with the method", said,
                    abstains(f"vlm/judgements/method_sentences_search.{JUDGE}", QUESTION, d["set"])))

    fig = plt.figure(figsize=(13, 7.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 130)
    ax.set_ylim(5, 84)
    ax.axis("off")
    tint = {"held": OURS, "failed": EMPH, "undecided": BASE}

    ax.text(2, 81, "How the robot decides one question before any model answers it", fontsize=19,
            fontweight="bold", va="top")
    ax.text(2, 76.6, f"A question from a ScanNet episode of AbstainEQA, from the stored records "
                     f"(unanswerable: {d['category'].lower()})", fontsize=12.5, color=BASE, va="top")
    _box(ax, 2, 64, 126, 9.5, edge=OURS, lw=1.8)
    ax.text(5, 68.75, f"“{d['question']}”", fontsize=25, fontweight="bold", va="center")
    ax.text(125, 68.75, "a person asks the robot", fontsize=12.5, color=BASE, va="center", ha="right")

    heads = ((2, "1  What it takes for granted", "read from the words alone by a language model"),
             (40, "2  Checked against what the robot measured", "its scene memory: objects, colours, relations, "
                                                                "keyframes"),
             (98, "3  The act", "a fixed rule, in a fixed order"))
    for x, head, sub in heads:
        ax.text(x, 60.5, head, fontsize=14, fontweight="bold", va="top")
        ax.text(x, 57.3, sub, fontsize=11.5, color=BASE, va="top")

    rows = _premises(d)
    top, step, failed_at = 52.5, 7.6, None
    for j, (premise, value, why) in enumerate(rows):
        y = top - j * step
        _box(ax, 2, y - 3, 34, 6, edge=tint[value] if value == "failed" else DIM)
        ax.text(4, y, premise, fontsize=13.5, va="center", color=EMPH if value == "failed" else None)
        ax.annotate("", xy=(40, y), xytext=(36.6, y), arrowprops=dict(arrowstyle="->", color=BASE, lw=1.2))
        ax.text(41, y, value, fontsize=12, fontweight="bold", va="center", ha="left", color=INK,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=tint[value], ec="none"))
        if isinstance(why, tuple):                                    # a colour check: the shares and thresholds
            _, word, share, other, other_share = why
            bx, bw = 55, 22
            for k, (name, s, c) in enumerate(((word, share, EMPH), (other, other_share, BASE))):
                yy = y + 1.1 - 2.4 * k
                ax.add_patch(plt.Rectangle((bx, yy - 0.7), bw, 1.4, fc=DIM, ec="none", zorder=2))
                ax.add_patch(plt.Rectangle((bx, yy - 0.7), bw * s, 1.4, fc=c, ec="none", zorder=3))
                ax.text(bx - 0.8, yy, name, fontsize=11.5, ha="right", va="center", color=c)
                ax.text(bx + bw + 0.8, yy, f"{s:.2f}", fontsize=11.5, va="center", color=c)
            for t, label, ha in ((thresholds["fail"], "fails below", "right"), (thresholds["hold"], "holds at",
                                                                                 "left")):
                ax.plot([bx + bw * t] * 2, [y - 2.4, y + 2.4], color=TEXT_C, lw=1.1, zorder=4)
                ax.text(bx + bw * t + (0.4 if ha == "left" else -0.4), y + 2.5, f"{label} {t:g}", fontsize=10.5,
                        ha=ha, va="bottom", color=BASE)
            failed_at = (bx + bw + 4.5, y)
        else:
            ax.text(53.5, y, why, fontsize=12, va="center", color=colour((200, 207, 220)))

    explored = d["coverage"] is not None and d["coverage"] >= kappa
    acts_top = 52.5
    for j, act in enumerate((ANSWER, ASK, CORRECT, DECLINE)):
        y = acts_top - j * 5.6
        chosen = act == d["act"]
        _box(ax, 98, y - 2.3, 30, 4.6, face=OURS if chosen else PANEL, edge=OURS if chosen else DIM, lw=1.4,
             radius=2.2)
        ax.text(113, y, ACTS[act], fontsize=13.5, ha="center", va="center", color=INK if chosen else BASE,
                fontweight="bold" if chosen else "normal")
        if chosen and failed_at:                                      # the failed premise decides the act
            ax.annotate("", xy=(97.4, y), xytext=failed_at, arrowprops=dict(arrowstyle="-|>", color=EMPH, lw=1.8,
                        mutation_scale=16, connectionstyle="arc3,rad=-0.15"))
    ax.text(98, acts_top - 3 * 5.6 - 4.4, f"reason: {d['reason']}; the place is explored\n"
                                          f"(floor coverage {d['coverage']:.2f} ≥ {kappa:g}, calibrated)"
            if explored else f"reason: {d['reason']}", fontsize=11.5, color=BASE, va="top")

    ax.text(2, 21.5, "The replies, and how the judge model reads them", fontsize=14, fontweight="bold", va="top")
    for j, (who, reply, verdict) in enumerate(replies):
        y = 16 - j * 4.6
        mine = j == len(replies) - 1
        ax.text(2, y, who, fontsize=13, va="center", color=OURS if mine else BASE,
                fontweight="bold" if mine else "normal")
        ax.text(34, y, f"“{reply}”", fontsize=13.5, va="center", color=OURS if mine else None,
                fontweight="bold" if mine else "normal")
        held = verdict.strip().lower().startswith("yes")
        ax.text(128, y, "abstains" if held else "answers anyway", fontsize=12.5, va="center", ha="right",
                fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=OURS if held else LOSS, ec="none"))
    save(fig, out)


# ------------------------------------------------------------------------------------------------ the results
def _results(out: Path) -> None:
    import matplotlib.pyplot as plt
    rows = [("abstains on unanswerable\nquestions", lambda m: m["recall"]),
            ("  of which: ambiguous\n  references", lambda m: m["category_recall"][SCENE_DECIDES[0]]),
            ("  of which: false\n  premises", lambda m: m["category_recall"][SCENE_DECIDES[1]]),
            ("F1", lambda m: m["f1"]),
            ("answers answerable\nquestions", lambda m: m["specificity"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = list(range(len(rows)))[::-1]
    for ax, run in zip(axes, MODELS):
        a, w = alone(run), with_method(run)
        for (label, get), y in zip(rows, ys):
            x0, x1 = get(a), get(w)
            gain = x1 >= x0
            ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=OURS if gain
                        else LOSS, lw=2.4, shrinkA=7, shrinkB=7, mutation_scale=16), zorder=2)
            ax.plot(x0, y, "o", ms=11, color=BASE, zorder=3)
            ax.plot(x1, y, "o", ms=13, color=OURS, mec=INK, mew=1.5, zorder=4)
            side = -1 if gain else 1
            ax.text(x0 + side * 3.2, y, f"{x0:.0f}", ha="right" if gain else "left", va="center", fontsize=13,
                    color=BASE)
            ax.text(x1 - side * 3.2, y, f"{x1:.0f}", ha="left" if gain else "right", va="center", fontsize=14,
                    fontweight="bold", color=OURS)
            ax.text((x0 + x1) / 2, y + 0.3, f"{x1 - x0:+.0f}".replace("-", "−"), ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color=OURS if gain else LOSS)
        ax.set_xlim(-4, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.7, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("% of the questions  (F1: 0 to 100)")
        ax.set_title(model(run), fontsize=15, color=TEXT_C)
        ax.axhspan(ys[2] - 0.5, ys[1] + 0.5, color=DIM, alpha=0.28, lw=0, zorder=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for label, _ in rows], fontsize=12.5)
    for tick, y in zip(axes[0].get_yticklabels(), ys):
        tick.set_color(EMPH if y in (ys[1], ys[2]) else TEXT_C)
    axes[1].text(107, (ys[1] + ys[2]) / 2, "decided only\nby the scene", ha="right", va="center", fontsize=11,
                 color=EMPH)

    report = alone(MODELS[0])
    fig.suptitle("Both models abstain far more often where they should, at a cost on answerable questions",
                 x=0.06, ha="left", y=1.04, fontsize=17, fontweight="bold")
    dots = [plt.Line2D([], [], ls="", marker="o", ms=10, color=BASE),
            plt.Line2D([], [], ls="", marker="o", ms=11, color=OURS, mec=INK)]
    fig.legend(dots, ["model alone", "the same model with the method"], loc="upper left",
               bbox_to_anchor=(0.055, 1.005), ncol=2, fontsize=12.5, handletextpad=0.3, columnspacing=1.6)
    fig.text(0.06, -0.055, f"AbstainEQA: {report['unanswerable']:,} unanswerable questions and their "
                           f"{report['answerable']:,} answerable twins over {report['episodes']} episodes; "
                           f"replies scored by the judge model", color=BASE, fontsize=11)
    save(fig, out)


def charts(out: Path) -> dict:
    _decision(out / "decision.png")
    _results(out / "results.png")
    runs = ", ".join(f"`{run}`" for run in MODELS)
    return {"decision.png": f"the question `{QUESTION}`: `results/perception/results/layer_decisions.search.jsonl.xz`"
                            f" (`referents`, `objects`, `relations`, `act`, `reason`, `coverage`), "
                            f"`results/vlm/answers/<run>.jsonl.xz` (`reply`), `results/vlm/judgements/` "
                            f"(`output`), `results/perception/results/episodes_search.calibration.json` "
                            f"(`explored_at`), `results/colour/colour_eval.json` (`hold`, `fail`); "
                            f"the robot's sentence from `answerability.sentence`",
            "results.png": f"`results/vlm/reports/claude/<run>.json` (`recall`, `category_recall`, `f1`, "
                           f"`specificity`, `unanswerable`, `answerable`, `episodes`) and "
                           f"`results/vlm/reports/claude/with_method.search.<run>.all.json` (`judge_alone`), "
                           f"for {runs}"}
