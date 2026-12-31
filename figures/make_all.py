"""Draw every paper figure from the released result files.

python figures/make_all.py --results results --out figures/pdf
python figures/make_all.py fig_real fig_llm        # a subset
"""

from __future__ import annotations

import argparse

import analysis
import diagnosis
import llm
import real
import results
import teaser_real
import write

FIGURES = {m.NAME: m.draw for m in (teaser_real, analysis, diagnosis, results, real, llm, write)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help=f"any of {', '.join(FIGURES)}; default: all")
    p.add_argument("--results", default="results", help="root of the released result files")
    p.add_argument("--out", default="figures/pdf")
    a = p.parse_args()
    unknown = set(a.names) - set(FIGURES)
    if unknown:
        p.error(f"unknown figures {sorted(unknown)}")
    for name in a.names or FIGURES:
        FIGURES[name](a.results, a.out)


if __name__ == "__main__":
    main()
