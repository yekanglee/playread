"""Download the trained checkpoints and the result files of the paper from the Hugging Face Hub.

Files land under ./checkpoints and ./results, where the experiment and figure scripts look for them, and each
file is checked against the sha256 in MANIFEST.tsv.

    python scripts/download.py                         # everything
    python scripts/download.py --only results          # result files only, enough to rebuild tables and figures
    python scripts/download.py --only checkpoints --domain hill
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import os

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "futurefrompast/playread"
DOMAINS = ("hill", "overcooked", "leduc", "ipd")
# files that live outside checkpoints/<domain> and results/<domain>: the prisoner's dilemma library and the recorded
# language-model matches sit at the results root, and Overcooked keeps its agents and readers with its results
EXTRA = {
    ("results", "ipd"): ("results/axelrod_*.npz", "results/llm_ipd/**"),
    ("checkpoints", "overcooked"): (
        "results/overcooked/ppo_*.pt",
        "results/overcooked/p2/bc2_*.pt",
        "results/overcooked/p2/reader_*.pt",
        "results/overcooked/p2/embed_*.pt",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["checkpoints", "results"], default=None)
    p.add_argument("--domain", choices=DOMAINS, action="append", help="repeat for several; default all")
    p.add_argument("--root", default=".", help="folder that receives checkpoints/ and results/")
    p.add_argument("--revision", default=None)
    p.add_argument("--no_verify", action="store_true")
    a = p.parse_args()

    kinds = [a.only] if a.only else ["checkpoints", "results"]
    domains = a.domain or list(DOMAINS)
    patterns = [f"{kind}/{domain}/**" for kind in kinds for domain in domains]
    patterns += [pat for kind in kinds for domain in domains for pat in EXTRA.get((kind, domain), ())]
    snapshot_download(REPO_ID, revision=a.revision, local_dir=a.root, allow_patterns=patterns)
    if a.no_verify:
        return

    manifest = hf_hub_download(REPO_ID, "MANIFEST.tsv", revision=a.revision, local_dir=a.root)
    with open(manifest) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if any(fnmatch.fnmatch(r["path"], p) for p in patterns)]
    bad = [r["path"] for r in rows if sha256(os.path.join(a.root, r["path"])) != r["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(rows)} files fail the checksum, first: {bad[0]}")
    print(f"{len(rows)} files verified")


if __name__ == "__main__":
    main()
