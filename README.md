<h1 align="center">PlayRead</h1>

<p align="center">
  <b>Zero-Shot Evaluation of Strategies by Playing Imitation Policies</b><br>
  Yekang Lee, Minseok Choi, Junmo Kim<br>
  ICLR 2027
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=V0FTBnDTUv">Paper</a> &nbsp;·&nbsp; arXiv (coming soon) &nbsp;·&nbsp;
  <a href="https://huggingface.co/futurefrompast/playread">Checkpoints and results</a> &nbsp;·&nbsp; <a href="LICENSE">MIT License</a>
</p>

<p align="center"><img src="assets/teaser.png" width="100%" alt="Predicted payoff maps in the hill game"></p>

<sub>From one episode of a held-out strategy in one condition (top row), predict its payoff against 100 opponents it
never faced under all nine conditions of the hill game. ρ is the Spearman correlation over the 900 cells. The readout
takes no condition as input, so its rows repeat.</sub>

## Overview

How does a strategy fare against an opponent it has never met, or in a condition it has never seen? Running it against
the opponents at hand does not settle this, since the one that defeats it need not be among them. The strategies that
most need an answer often cannot be run at will, and what is left is a short record of their past matches.

PlayRead plays the match anyway. It infers a policy from the record and plays it in the simulator in place of the
original strategy. The simulator supplies the opponent, the condition and the dynamics, so the only unknown is how the
strategy responds. PlayRead is an in-context imitation policy with a retrieval memory, trained once on a population of
runnable strategies. A new strategy is evaluated zero-shot by placing its record in the memory, with no outcome labels.

## How it works

<p align="center"><img src="assets/method.png" width="100%" alt="PlayRead overview"></p>

1. **Build a memory.** Every σ steps a moment is cut from the record. The L steps before the anchor, the situation, are
   encoded into a key, and the same steps continued by the H steps after it, the response, into a value.
2. **Act like the strategy.** At each step of a new match, the last L steps query the memory and retrieve how the
   strategy responded in similar situations. A causal transformer over the match in progress combines the retrieved
   response with the current observation and the mean memory value and chooses the action. It keeps what the opponent
   did earlier in the match, which the last L steps alone would forget.
3. **Evaluate by play.** The simulator plays the inferred policy against any opponent under any condition, and the mean
   payoff of M matches fills one cell of the payoff table. The same policy can name the condition in which the strategy
   is weakest, or serve as the target of a search for an opponent that defeats it.

Training pairs the record of one strategy with its actions against an opponent absent from that record. For a new
strategy the memory values can optionally be tuned on its own record while every weight stays fixed.

## Results

**Hill game.** Matchup prediction in a continuous-control game with nine conditions of damping and wind, as the
Spearman correlation across 100 opponents that none of the 200 held-out strategies ever faced. Elo and Blade–Chest read
no episodes and are given 40% of the strategy's results instead. Bold marks the best method that sees no such results.

| Method | 1 episode, seen | 1 episode, unseen | 18 episodes, seen | 18 episodes, unseen |
|:---|:---:|:---:|:---:|:---:|
| Elo, given 40% of its results | 0.519 | 0.533 | 0.519 | 0.533 |
| Blade–Chest, given 40% of its results | 0.939 | 0.801 | 0.939 | 0.801 |
| Embedding with a pairwise readout | 0.832 | 0.729 | 0.952 | 0.805 |
| The same readout given the condition | 0.840 | 0.747 | 0.936 | 0.887 |
| Behavioral cloning, per strategy | 0.484 | 0.531 | 0.906 | 0.845 |
| ANP reader | 0.875 | 0.812 | 0.924 | 0.875 |
| Prompt-DT | 0.855 | 0.834 | 0.888 | 0.852 |
| **PlayRead** | **0.904** | **0.882** | **0.953** | **0.900** |
| Ceiling of the estimator | 0.966 | 0.925 | 0.966 | 0.925 |

**Overcooked.** Read from one game, PlayRead ranks how well each of 100 partners suits a strategy at 0.699, against 0.474
for behavioral cloning. The partner it picks delivers 0.57 soups per game fewer than the best available, against 1.21
for cloning.

**Leduc poker.** A strategy is a table over 936 situations, so payoff and exploitability are exact. From 64 hands of a
mixed set of strategy families, PlayRead ranks payoff at 0.974 and exploitability at 0.886, ahead of a projection on a
population basis (0.960 and 0.843), the strongest baseline we found. The basis is stronger from a single hand.

**Language models in the prisoner's dilemma.** Six open language models that had never played one another were each
read from six matches, and predictions for every pairing were registered before the matches were run. The predictions
erred by 0.17 points per round, against 0.24 for a count table over recent moves, and the predicted exploiter of
GLM-4-9B outscored it by 4.98 of a possible 5 points per round in the live match.

## Installation

Python 3.10 or later and PyTorch 2.1 or later. The results of the paper were produced with Python 3.10, PyTorch 2.6
and NumPy 2.1 on RTX 4080 and 4090 cards.

```bash
git clone https://github.com/yekanglee/playread.git
cd playread
pip install -e .                 # hill game and Overcooked
pip install -e ".[poker]"        # Leduc poker (OpenSpiel)
pip install -e ".[ipd]"          # prisoner's dilemma (Axelrod library)
pip install -e ".[llm]"          # language-model matches (OpenAI-compatible client)
```

## Checkpoints and result files

Trained checkpoints and the result files behind every table and figure are on the
[Hugging Face Hub](https://huggingface.co/futurefrompast/playread). The download script places them under `checkpoints/`
and `results/`, where the scripts look for them, and checks every file against `MANIFEST.tsv`.

```bash
python scripts/download.py                    # everything, about 10 GB (7.7 GB of it Overcooked)
python scripts/download.py --only results     # result files only, enough for every table and figure
python scripts/download.py --only checkpoints --domain hill
```

A training script loads its checkpoint instead of training when the file exists, so with the checkpoints in place
each script below only evaluates.

## Quickstart

Evaluate the released PlayRead reader on the 200 held-out strategies of the hill game, from 1, 6 and 18 recorded
episodes, in the seen condition and in an unseen one:

```bash
python scripts/download.py --domain hill
python experiments/hill/train_playread.py --train_seed 0
```

The log prints the Spearman correlation of each budget and condition, and the predictions are written to
`results/hill/playread_<run name>.pt`. Without the checkpoint the same command trains the reader first (about 9 hours
on one RTX 4080 with interactive imitation, about 2 hours with `--no_interactive`). The ground truth is part of the
downloaded results and is produced by `experiments/hill/truth.py`.

The model itself is a plain `nn.Module`:

```python
import torch
from playread.models.playread import PlayRead

model = PlayRead(keys="flat", window=1, d=128, dk=64, layers=4)
model.load_state_dict(torch.load("checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts0.ckpt"))
```

## Reproducing the paper

Every script prints its usage with `--help`; the docstring at the top of each names the table or figure it produces
and the settings of the paper. Result files are written under `results/<domain>/` with the names used in
`MANIFEST.tsv`, and the figure scripts in `figures/` read them from there. Training is not bitwise reproducible on GPU,
so retrained readers move a cell by about the seed spread the paper reports (at most 0.007 in Table 1); evaluating a
released checkpoint reproduces the released predictions.

**Hill game** (`experiments/hill/`)

| Paper | Scripts |
|---|---|
| Table 1, PlayRead; Tables 2, 6 and 7, its ablations | `train_playread.py`, `tune_memory.py` |
| Table 1, readers trained as published and the fine-tuned pretrained policy; Table 7 | `train_baselines.py`, `train_prompt_dt.py` |
| Table 1, behavioral cloning | `train_bc.py` |
| Table 1, the readout given the condition; Figure 1; Table 20 | `condition_readout.py` |
| Table 1, PlayRead's memory with a readout | `readout_control.py` |
| ground truth and its 2048-start reference | `truth.py`, `reference_truth.py` |
| Table 2, the record of another strategy | `swapped_records.py` |
| Table 7, context window and hybrid readers | `train_context_window.py`, `train_hybrid.py` |
| Table 8 and the Table 1 ceiling | `heldout_conditions.py` |
| Figure 4a and Figure 6, opponent search | `opponent_search.py`, `opponent_search_summary.py` |
| Figure 4b and Table 9, weakest condition | `weakest_condition.py` |
| Figure 4c and Table 10, round robin | `round_robin.py`, `round_robin_reference.py` |
| Tables 11 and 12, PPO agents | `rl_agents.py`, `rl_evaluate.py`, `rl_tune_memory.py`, `rl_coverage.py`, `rl_diversity.py` |
| Figure 7, closed-loop error | `diagnosis.py` |
| Table 18, changed physics | `rule_change.py`, `rule_outcome_predictor.py`, `rule_report.py` |
| Table 21, win-loss agreement | `winloss.py` |
| appendices on records, design and play | `long_record.py`, `probe_choice.py`, `active_read.py`, `design_search.py`, `playtime_choice.py`, `target_pairing.py`, `make_validation.py` |

**Overcooked** (`experiments/overcooked/`), Table 13 and Figure 5a,b. `train_ppo.py` and `train_proxies.py` build the
agents, `make_data.py` the population of each layout, `train_reader.py` the readers, `memory_tuning.py` the tuned
PlayRead, `bc_baseline.py` and `embedding_baseline.py` the per-strategy and outcome baselines, and `analysis.py` the
table. `export_reference.py`, `replay_reference.py` and `verify_port.py` check the torch port against a clone of
overcooked_ai.

**Leduc poker** (`experiments/leduc/`), Tables 3 and 14 to 16. `train_reader.py` and `tune_memory.py` for Tables 3 and
14, `solver_strategies.py` and `read_solver_strategies.py` for Table 15, `coverage.py` for Table 16.

**Prisoner's dilemma and language models** (`experiments/ipd/`), Tables 17 and 19 and Figures 5c and 8.
`train_reader.py`, `baselines.py`, `merge_baselines.py` and `memory_tuning.py` for the library strategies;
`llm_collect.py` records a served model's matches, and `llm_predict.py`, `llm_live.py`, `llm_score.py`,
`write_opponents.py` and `llm_analysis.py` give the frozen predictions, the live matches and their scores.
`rule_change.py` and `rule_report.py` give Table 19.

**Figures.** `python figures/make_all.py` draws every figure of the paper from the downloaded result files.

## Repository layout

```
src/playread/
  games/          hill game, Overcooked (a torch port of overcooked_ai), Leduc poker, prisoner's dilemma
  strategies/     strategy families, probe panels and populations of each domain
  data/           records, targets, splits and matchup tables
  models/         PlayRead and the readers compared with it (context window, hybrid, Prompt-DT, domain readers)
  baselines/      behavioral cloning, CNP and ANP readers, set encoder, embedding with a pairwise readout, ratings
  training/       imitation with interactive matches, memory tuning on the record
  evaluation/     payoff tables by play, metrics, result files, round robin, weakest condition
  search/         opponent search through an inferred policy
  rl/             PPO agents of the hill game and the readers that read them
experiments/      one folder per domain, one script per experiment
figures/          the scripts that draw the paper figures from the result files
scripts/          download of checkpoints and results
tests/            unit tests (pytest, CPU)
```

## Citation

```bibtex
@inproceedings{lee2027playread,
  title     = {Zero-Shot Evaluation of Strategies by Playing Imitation Policies},
  author    = {Lee, Yekang and Choi, Minseok and Kim, Junmo},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=V0FTBnDTUv}
}
```

## License

Released under the [MIT License](LICENSE). The Overcooked port follows
[overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai) (MIT) and is checked against it by
`experiments/overcooked/verify_port.py`.
