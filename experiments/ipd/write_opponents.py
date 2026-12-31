"""Write opponents against each language model's inferred policy.

Every deterministic memory-one and memory-two table is played against the greedy policy of one fold's
reader by exact enumeration and ranked by margin (table minus policy). Memory one has 32 tables, all of
which are then scored against the sampling policy; for memory two the best enumerated tables are, with
unused entries filled once with C and once with D. The top tables are replayed against every fold's
reader with fresh draws, which is the predicted margin of Table 17.

    python experiments/ipd/write_opponents.py --tag steps8k_ts0
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from playread.data.ipd import LANGUAGE_MODELS, load_library, model_eval_set
from playread.models.ipd import IPDReader
from playread.search.ipd import TablePlayer, enumerate_exploiters, exploit_margins, table_entries, table_text
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="steps8k_ts0", help="reader checkpoints reader_<tag>_fold<f>.pt")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--write_fold", type=int, default=0, help="the reader whose greedy policy is enumerated")
    p.add_argument("--samples", type=int, default=8, help="plays per margin against the sampling policy")
    p.add_argument("--rescore", type=int, default=256, help="memory-two tables scored against the sampling policy")
    p.add_argument("--cap", type=int, default=2048, help="matches enumerated at once")
    p.add_argument("--max_leaves", type=int, default=100000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--tags", default=",".join(LANGUAGE_MODELS))
    p.add_argument("--library", default="results/axelrod_sequences.npz")
    p.add_argument("--models", default="results/llm_ipd")
    p.add_argument("--checkpoints", default="checkpoints/ipd")
    p.add_argument("--out", default="results/ipd")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    dev = a.device
    nets = {}
    for f in map(int, a.folds.split(",")):
        net = IPDReader(d=a.d, enc_layers=a.enc_layers, dec_layers=a.dec_layers).to(dev)
        net.load_state_dict(torch.load(os.path.join(a.checkpoints, f"reader_{a.tag}_fold{f}.pt"), map_location=dev))
        nets[f] = net.eval()
    wf = a.write_fold if a.write_fold in nets else next(iter(nets))
    log.info(
        "tables are the opponent's moves; joint moves are (opponent, model); '-' marks an entry the greedy "
        "policy never reaches"
    )
    es, _, used = model_eval_set(load_library(a.library), a.models, a.tags.split(","))
    saved = {}
    for i, tag in enumerate(used):
        memories = {
            f: net.memory(es.me[i : i + 1].to(dev), es.op[i : i + 1].to(dev), es.mask[i : i + 1].to(dev))
            for f, net in nets.items()
        }
        for n_mem in (1, 2):
            t = time.time()
            E = table_entries(n_mem)
            tabs, sx, sy, truncated = enumerate_exploiters(nets[wf], memories[wf], n_mem, a.cap, a.max_leaves, dev)
            mg = sx - sy
            log.info(
                "%s memory-%d: %d distinct tables against the greedy policy%s (%.0fs)",
                tag,
                n_mem,
                len(tabs),
                " (TRUNCATED)" if truncated else "",
                time.time() - t,
            )
            if n_mem == 1:
                cand = torch.tensor([[(c >> b) & 1 for b in range(E)] for c in range(2**E)])
            else:
                top = tabs[torch.argsort(-mg)[: a.rescore]]
                cand = torch.unique(
                    torch.cat([top.clamp(min=0), torch.where(top < 0, torch.ones_like(top), top)]), dim=0
                )
            ms, _ = exploit_margins(cand, n_mem, nets[wf], memories[wf], False, a.samples, device=dev)
            lists = {
                "greedy": (tabs[torch.argsort(-mg)[:10]], mg[torch.argsort(-mg)[:10]]),
                "sampled": (cand[torch.argsort(-ms)[:10]], ms[torch.argsort(-ms)[:10]]),
            }
            for kind, (tb, m0) in lists.items():
                full = tb.clamp(min=0)
                replay = {
                    f: (
                        exploit_margins(full, n_mem, nets[f], memories[f], True, 1, device=dev)[0],
                        exploit_margins(full, n_mem, nets[f], memories[f], False, a.samples, seed=5077, device=dev)[0],
                    )
                    for f in nets
                }
                for r in range(min(3, len(tb))):
                    per = " ".join(f"f{f}:{replay[f][0][r]:+.2f}/{replay[f][1][r]:+.2f}" for f in nets)
                    log.info(
                        "   [%s] #%d margin %+.3f   every reader greedy/sampled [%s]", kind, r + 1, float(m0[r]), per
                    )
                    log.info("      %s", table_text(tb[r], n_mem))
                key = f"{tag}_m{n_mem}_{kind}"
                saved[key + "_tables"] = full.numpy()
                saved[key + "_raw"] = tb.numpy()
                saved[key + "_margin"] = m0.numpy()
                for f in nets:
                    saved[key + f"_fold{f}_greedy"] = replay[f][0].numpy()
                    saved[key + f"_fold{f}_sampled"] = replay[f][1].numpy()
            saved[f"{tag}_m{n_mem}_n_enumerated"] = len(tabs)
            saved[f"{tag}_m{n_mem}_truncated"] = truncated
    path = os.path.join(a.out, f"written_{a.tag}.npz")
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, write_fold=wf, convention=TablePlayer.__doc__, **saved)
    log.info("saved %s", path)


if __name__ == "__main__":
    main()
