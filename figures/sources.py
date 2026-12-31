"""Input files of the paper figures, relative to the results root (`--results`, default `results`)."""

from __future__ import annotations

import os

SEEDS = (0, 1, 2)
PLAYREAD = "flat-L1_x4500_d128_l4_ep300_dag2b0.5"

# Result files of training runs hold every scored condition; scoring a run again with other
# `--conditions` adds them to the same file.

# experiments/hill/truth.py; the second file holds conditions 0, 1, 2, 3, 5 and 6, and is not needed when
# the first holds all nine (truth.py --conditions 0,1,2,3,4,5,6,7,8)
TRUTH = "hill/truth32.pt"
TRUTH_OTHER = "hill/truth32_sits.pt"
# experiments/hill/train_playread.py --train_seed <seed>
PLAYREAD_RUNS = [f"hill/playread_{PLAYREAD}_ts{s}.pt" for s in SEEDS]
# experiments/hill/train_bc.py --train_seed <seed>
BC_RUNS = ["hill/bc_seed0.pt"] + [f"hill/bc_seed0_ts{s}.pt" for s in SEEDS[1:]]
# experiments/hill/train_baselines.py --method embedding --train_seed <seed>
EMBEDDING_RUNS = [f"hill/embedding_x4500_ts{s}.pt" for s in SEEDS]
# Figure 3a-c: (reader, training strategies) -> result files, one per training seed. "_no_ii" readers were
# trained without interactive imitation; experiments/hill/train_playread.py and train_baselines.py.
_RUNS = {
    ("playread", 500): ("playread_flat-L1_x0_d128_l4_ep300_dag4b0.5", (0, 1, 2)),
    ("playread", 5000): (f"playread_{PLAYREAD}", (0, 1, 2)),
    ("playread_no_ii", 500): ("playread_flat-L1_x0_d128_l4_ep300", (0, 1, 2, 3, 4)),
    ("playread_no_ii", 1500): ("playread_flat-L1_x1000_d128_l4_ep300", (0,)),
    ("playread_no_ii", 5000): ("playread_flat-L1_x4500_d128_l4_ep300", (0, 1, 2)),
    ("playread_no_ii", 15000): ("playread_flat-L1_x14500_d128_l4_ep300", (0,)),
    ("anp", 5000): ("anp_d256x2_x4500_dag", (0, 1, 2)),
    ("anp_no_ii", 500): ("anp_d256x2_x0", (0, 1, 2)),
    ("anp_no_ii", 1500): ("anp_d256x2_x1000", (0,)),
    ("anp_no_ii", 5000): ("anp_d256x2_x4500", (0, 1, 2)),
    ("anp_no_ii", 15000): ("anp_d256x2_x14500", (0,)),
    ("cnp", 5000): ("cnp_d512x3_x4500_dag", (0, 1, 2)),
    ("cnp_no_ii", 500): ("cnp_d512x3_x0", (0, 1, 2)),
    ("cnp_no_ii", 1500): ("cnp_d512x3_x1000", (0, 1)),
    ("cnp_no_ii", 5000): ("cnp_d512x3_x4500", (0, 1, 2)),
    ("cnp_no_ii", 15000): ("cnp_d512x3_x14500", (0,)),
    ("embedding", 5000): ("embedding_x4500", (0, 1, 2)),
}
ANALYSIS_RUNS = {run: [f"hill/{stem}_ts{s}.pt" for s in seeds] for run, (stem, seeds) in _RUNS.items()}
ANALYSIS_RUNS[("bc", 500)] = BC_RUNS
# action error along the match on the states of the original and of the inferred policy: readers on 500
# strategies without interactive imitation (d128, 4 layers, seeds 0-2), and behavioral cloning
CLOSED_LOOP_ERROR = "hill/diagnosis_errors.pt"
# experiments/hill/opponent_search.py --reader <reader>
OPPONENT_SEARCH = {reader: f"hill/opponent_search_{reader}.pt" for reader in ("playread", "anp", "bc")}
# experiments/hill/weakest_condition.py
WEAKEST_CONDITION = "hill/weakest_condition.pt"
# experiments/hill/round_robin.py (stages truth, playread, analyze)
ROUND_ROBIN = "hill/round_robin.pt"
ROUND_ROBIN_PARTS = [f"hill/round_robin_parts/playread_ts{s}_k18_c8.pt" for s in SEEDS]
# experiments/overcooked/analysis.py
OVERCOOKED = "overcooked/p2/analysis.json"
# experiments/ipd/merge_baselines.py
LLM_BASELINES = "ipd/baselines_merged.json"
# experiments/ipd/llm_analysis.py
LLM_ANALYSIS = "ipd/llm_analysis.json"

FIGURES = {
    "fig_teaser_real": [TRUTH, TRUTH_OTHER, *PLAYREAD_RUNS, *BC_RUNS, *EMBEDDING_RUNS],
    "fig_analysis": [*(f for files in ANALYSIS_RUNS.values() for f in files), CLOSED_LOOP_ERROR],
    "fig_diagnosis": [CLOSED_LOOP_ERROR],
    "fig_write": list(OPPONENT_SEARCH.values()),
    "fig_results": [*OPPONENT_SEARCH.values(), WEAKEST_CONDITION, ROUND_ROBIN, *ROUND_ROBIN_PARTS],
    "fig_real": [OVERCOOKED, LLM_BASELINES],
    "fig_llm": [LLM_ANALYSIS],
}


def at(results: str, release: str) -> str:
    return os.path.join(results, release)


if __name__ == "__main__":
    for name, files in FIGURES.items():
        print(name)
        for f in files:
            print(f"    {f}")
