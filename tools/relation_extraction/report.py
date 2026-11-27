"""The paper's tables from the stored results: one Markdown file a writer reads the numbers from.

    python tools/relation_extraction/report.py <results dir> --out <tables.md>

Reads the result files ``results/README.md`` lists (E1 support, E2 benchmarks, E3 occlusion, E4 ablation, E7
latency) and writes,
for each, the table the text will carry: rates in percent with their 95 % intervals, n, and the setting.  Nothing
is computed here that the result files do not hold; missing files are skipped and named.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# the order of the support tests, measured ones first (the a-priori order of the abstention analysis, E5)
TESTS = ("ground", "ground_contact", "contact", "attached", "surrounded", "large", "beneath", "floor", "cycle_broken")
MEASURED = {"ground", "ground_contact", "contact", "attached", "surrounded"}


def pct(v) -> str:
    return "–" if v is None or v[0] is None else f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"


def e1(d: dict) -> list:
    out = [f"## E1 Support (NYU human labels; {d['frames']} index-verified test frames; commit {d['commit']})", "",
           "| regions / depth | engine | holder accuracy | type-aware | measured: coverage | measured: precision | "
           "measured: accuracy |", "|---|---|---|---|---|---|---|"]
    r = d["rates"]
    for key in sorted(k for k in r if k.endswith("/all")):
        setting, engine = key.rsplit("/", 2)[0], key.rsplit("/", 2)[1]
        m = r.get(f"{setting}/{engine}/measured")
        out.append(f"| {setting} | {engine} | {pct(r[key]['accuracy'])} | {pct(r[key]['accuracy_type'])} | "
                   f"{pct(m['coverage']) if m else '–'} | {pct(m['precision']) if m else '–'} | "
                   f"{pct(m['accuracy']) if m else '–'} |")
    out += ["", "Paired differences (srm-v4 minus other, same frames; one-sided p for srm-v4 > other; the scope "
            "\"measured\" compares the share of labelled regions given the right holder by a measured test):", "",
            "| setting / scope | difference | p |", "|---|---|---|"]
    for key, v in sorted(d.get("paired", {}).items()):
        a = v["accuracy"]
        out.append(f"| {key} | {100 * a[0]:+.1f} [{100 * a[1]:+.1f}, {100 * a[2]:+.1f}] | {a[3]:.3f} |")
    if d.get("paths"):
        out += ["", "### E5 Holder accuracy by deciding test, measured tests first (cumulative)", ""]
        for key, tests in sorted(d["paths"].items()):
            if "/srm-v" not in key:
                continue
            rows = sum(t["rows"] for t in tests.values())
            out += [f"**{key}** ({rows} labelled regions)", "",
                    "| test | measured | regions | precision | cumulative coverage | cumulative precision |",
                    "|---|---|---|---|---|---|"]
            cr = cn = 0
            for t in TESTS + tuple(sorted(set(tests) - set(TESTS))):
                if t not in tests:
                    continue
                c = tests[t]
                cr += c["rows"]
                cn += c["right"]
                out.append(f"| {t} | {'yes' if t in MEASURED else 'no'} | {c['rows']} | "
                           f"{100 * c['right'] / c['rows']:.1f} | {100 * cr / rows:.1f} | {100 * cn / cr:.1f} |")
            out.append("")
    return out + [""]


def e2(d: dict) -> list:
    out = [f"## E2 External benchmarks (commit {d['commit']}; forced = the medians of the measured quantities compared on "
           "every question, selective = the relation states, among the decided questions; the detector setting falls "
           "back to the given region where no detection matches, so its own number is the forced score on the matched "
           "questions)", "", "| benchmark / source / regions / depth / engine / family | n | forced | selective | "
           "coverage | detector matched | forced on matched |", "|---|---|---|---|---|---|---|"]
    for key, v in sorted(d["rates"].items()):
        matched = (f"{v['detector_covered']} | {pct(v['forced_on_covered'])}" if "/detector/" in key else "– | –")
        out.append(f"| {key} | {v['n']} | {pct(v['forced'])} | {pct(v['selective'])} | {pct(v['coverage'])} | "
                   f"{matched} |")
    return out + [""]


def e4(d: dict) -> list:
    out = [f"## E4 Ablation of srm-v4's changes on support ({d['frames']} test frames)", "",
           "| setting | change off | holder accuracy | measured: coverage | measured: precision | srm-v4 minus "
           "this (measured) |", "|---|---|---|---|---|---|"]
    r, p = d["rates"], d["paired"]
    for key in sorted(k for k in r if k.endswith("/all") and "/srm-v4-" in k):
        setting, engine = key.rsplit("/", 2)[0], key.rsplit("/", 2)[1]
        m = r[f"{setting}/{engine}/measured"]
        diff = p.get(f"{setting}/srm-v4-minus-{engine}/measured", {}).get("accuracy")
        out.append(f"| {setting} | {engine[len('srm-v4-'):]} | {pct(r[key]['accuracy'])} | {pct(m['coverage'])} | "
                   f"{pct(m['precision'])} | "
                   f"{'–' if diff is None else f'{100 * diff[0]:+.1f} [{100 * diff[1]:+.1f}, {100 * diff[2]:+.1f}]'} |")
    return out + [""]


def e7(d: dict) -> list:
    out = [f"## E7 Latency on the robot ({d['frames']} NYU frames; {d['power_mode'].splitlines()[0]}; ms)", "",
           "| engine | end to end p50 / p95 | detector p50 | depth-only stages p50 | relation stages p50 | "
           "objects p50 | end to end, <= 15 objects p50 |", "|---|---|---|---|---|---|---|"]
    for name, v in d["engines"].items():
        a, s = v["all"], v["at_most_15_objects"]
        g = lambda k, src=a: f"{src[k]['p50']:.0f}" if src.get(k) else "–"      # noqa: E731
        out.append(f"| {name} | {a['wall']['p50']:.0f} / {a['wall']['p95']:.0f} | {g('detect')} | {g('depth')} | "
                   f"{g('relations')} | {v['objects']['p50']:.0f} | {g('wall', s)} |")
    out += ["", "Per stage (p50, ms):", ""]
    for name, v in d["engines"].items():
        stages = {k: round(x["p50"], 1) for k, x in v["all"].items() if k not in ("wall", "detect", "depth",
                                                                                  "relations")}
        out.append(f"- {name}: {stages}")
    return out + [""]


def e3(d: dict) -> list:
    out = [f"## E3 Occlusion order (NYUv2-OR human contours, {d['frames']} test frames; UNKNOWN counts as not stated)",
           "", "| regions / depth / engine | F1 | precision | recall | positives | UNKNOWN on positives | coverage |",
           "|---|---|---|---|---|---|---|"]
    for key, v in sorted(d["rates"].items()):
        out.append(f"| {key} | {pct(v['f1'])} | {pct(v['precision'])} | {pct(v['recall'])} | {v['positives']} | "
                   f"{100 * v['unknown_on_positives']:.1f} | {100 * v['coverage']:.1f} |")
    return out + [""]


FILES = {"e1_support_final_test454.json": e1, "e2_benchmarks_all.json": e2, "e3_occlusion_test654.json": e3,
         "e4_support_ablation_test454.json": e4, "e7_latency_nyu.json": e7}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lines = ["# papers/03-selective-relation-extraction: tables from the results "
             "(generated by tools/relation_extraction/report.py; do not edit by hand)", ""]
    for name, make in FILES.items():
        path = a.results / name
        lines += make(json.loads(path.read_text())) if path.exists() else [f"## {name}: not there yet", ""]
    a.out.write_text("\n".join(lines))
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
