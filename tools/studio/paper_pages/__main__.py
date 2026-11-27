"""Draw the images of the papers' READMEs from their stored results.

    python tools/studio/paper_pages            # every paper
    python tools/studio/paper_pages 03 05      # these papers

Each paper has a page module ``pNN.py`` with ``page()`` (the banner's title, module version and three numbers, read
from the stored results) and ``charts(out)`` (draws its charts into ``out`` and returns {file: the stored files it is
drawn from}).  Everything is written to ``papers/NN-<slug>/media/``: ``banner.png``, the charts, and ``SOURCES.md``
naming the stored file every number and chart comes from.  Runs on any machine with the platform's Python packages,
matplotlib and Pillow; no dataset is read.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import banner, chart_style, media_dir, write_sources  # noqa: E402

PAPERS = ("01", "02", "03", "04", "05")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("papers", nargs="*", default=PAPERS, help="paper numbers (default: all)")
    args = ap.parse_args()
    chart_style()
    for number in args.papers:
        module = importlib.import_module(f"p{number}")
        out = media_dir(number)
        page = module.page()
        page.charts = module.charts(out)
        banner(page, out / "banner.png")
        write_sources(page, out / "SOURCES.md")
        print(f"paper {number}: banner.png, {', '.join(page.charts)} -> {out}")


if __name__ == "__main__":
    main()
