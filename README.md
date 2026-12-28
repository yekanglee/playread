<h1 align="center">PlayRead</h1>

<p align="center">
  <b>Zero-Shot Evaluation of Strategies by Playing Imitation Policies</b><br>
  Yekang Lee, Minseok Choi, Junmo Kim<br>
  ICLR 2027
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=V0FTBnDTUv">Paper</a> &nbsp;·&nbsp; arXiv (coming soon) &nbsp;·&nbsp; <a href="LICENSE">MIT License</a>
</p>

> The code, trained checkpoints and result files will be released in this repository soon.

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

## Release

This repository will contain

- the PlayRead model with training and evaluation code for the four domains,
- the baselines,
- trained checkpoints and the result files behind every table and figure of the paper, with the script that produces
  each.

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

Released under the [MIT License](LICENSE).
