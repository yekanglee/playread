"""An embedding with a pairwise readout trained on outcomes (Grover et al., 2018 style), for a shared score.

The encoder embeds a strategy's recorded games and the readout maps [strategy, partner, layout] to the team
score (playread.models.overcooked.OutcomeEmbedding). It is trained end to end on the outcome labels of
make_data.py: every training strategy with 128 random training partners of its layout, mean of 4 games. At
test time the held-out strategy is embedded from its k-game record (the subsets every reader reads) and each
pool partner from its full record; pool partners are in no label.

    python experiments/overcooked/embedding_baseline.py --seed 0

Writes <out_dir>/embed_s<seed>.pt and preds_embed_s<seed>.pt.
"""

from __future__ import annotations

import argparse
import os

import torch

from playread.data.overcooked import LAYOUTS_USED, load_data, predict_outcome_embedding, train_outcome_embedding
from playread.models.overcooked import OutcomeEmbedding
from playread.utils import setup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layouts", default=",".join(LAYOUTS_USED))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--budgets", default="1,2,8,4")
    p.add_argument("--data_dir", default="results/overcooked/p2")
    p.add_argument("--out_dir", default="", help="default: --data_dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    log = setup(threads=4)
    out_dir = a.out_dir or a.data_dir
    os.makedirs(out_dir, exist_ok=True)
    checkpoint = os.path.join(out_dir, f"embed_s{a.seed}.pt")
    preds_path = os.path.join(out_dir, f"preds_embed_s{a.seed}.pt")
    data = load_data(a.data_dir, a.layouts.split(","), a.device)
    torch.manual_seed(7000 + a.seed)
    model = OutcomeEmbedding().to(a.device)
    n_labels = sum(len(s.label_y) for s in data.splits.values())
    log.info(
        f"embedding + readout: {sum(p.numel() for p in model.parameters()):,} parameters, {n_labels:,} labelled pairs"
    )
    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=a.device))
    else:
        train_outcome_embedding(model, data, a.device, epochs=a.epochs, batch=a.batch_size, seed=a.seed)
        torch.save(model.state_dict(), checkpoint)
    model.eval()
    preds = torch.load(preds_path, weights_only=False) if os.path.exists(preds_path) else {}
    for k in map(int, a.budgets.split(",")):
        for layout in data.layouts:
            if (layout, k) not in preds:
                preds[(layout, k)] = predict_outcome_embedding(model, data, layout, k, a.device).cpu()
                torch.save(preds, preds_path)
        log.info(f"predicted k={k}")
    log.info("done")


if __name__ == "__main__":
    main()
