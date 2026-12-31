"""Population-trained readers as the evaluation scripts build, load and play them.

Every reader kind turns a record of n strategies into whatever it conditions on (a memory, a prompt,
an embedding or a context) and plays those strategies against scripted opponents. The readers and their
play settings are the ones of Table 1.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from playread.baselines.neural_process import ANP, CNP, ANPPolicy, CNPPolicy, anp_context
from playread.baselines.set_encoder import SetEncoderPolicy, SetEncoderReader, set_encoder_embed
from playread.data.hill import Record
from playread.evaluation.rollout import payoff_table
from playread.games.hill import HillPolicy
from playread.models.context_window import ContextWindowReader
from playread.models.playread import PlayRead, repeat_memory
from playread.models.prompt_dt import PromptDT, PromptDTPlayer
from playread.training.memory_tuning import context_window_prompt

READERS = ("playread", "cnp", "anp", "set_encoder", "context_window", "prompt_dt")
SEEDS = {kind: (0, 1, 2) for kind in READERS} | {"set_encoder": (0,)}
PLAYREAD_VARIANTS = ("", "no_retrieval", "no_live_history", "no_future")
MAX_POINTS = 1024  # context points of the ANP reader and the set encoder
PROMPT_CHUNK = 50  # strategies whose prompts are built at once; each chunk draws its segments anew

# Default checkpoints, {seed} is the training seed. The names are those the hill training scripts write.
CHECKPOINTS = {
    "playread": "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300_dag2b0.5_ts{seed}.ckpt",
    "cnp": "checkpoints/hill/cnp_d512x3_x4500_dag_ts{seed}.ckpt",
    "anp": "checkpoints/hill/anp_d256x2_x4500_dag_ts{seed}.ckpt",
    "set_encoder": "checkpoints/hill/set_encoder_d256x2_x4500_dag_ts{seed}.ckpt",
    "context_window": "checkpoints/hill/context_window_d128_l6_x4500_ep300_dag2b0.5_ts{seed}.ckpt",
    "prompt_dt": "checkpoints/hill/prompt_mt_bc_d128_l6_x4500_ep300_ts{seed}.ckpt",
}
# The ablated readers were trained without interactive imitation, like the intact reader they are compared with.
VARIANT_CHECKPOINT = "checkpoints/hill/playread_flat-L1_x4500_d128_l4_ep300{tag}_ts{{seed}}.ckpt"
VARIANT_TAGS = {"": "", "no_retrieval": "_noret", "no_live_history": "_nohist", "no_future": "_nofut"}


def default_checkpoint(kind: str, variant: str = "") -> str:
    """Checkpoint pattern of a reader; a PlayRead variant names the reader trained with that part removed."""
    if kind == "playread" and variant:
        return VARIANT_CHECKPOINT.format(tag=VARIANT_TAGS[variant])
    return CHECKPOINTS[kind]


def build_reader(
    kind: str, *, variant: str = "", stride: int = 5, live_history: bool = True, returns: bool = False
) -> nn.Module:
    """An untrained reader of the published size.

    Args:
        variant: PlayRead with one part removed, one of PLAYREAD_VARIANTS.
        stride: PlayRead's steps between memory moments (trained at 5; a read-time choice).
        live_history: the context-window reader attends to the live match.
        returns: Prompt-DT with return-to-go tokens (the published comparison drops them).
    """
    if kind == "playread":
        if variant not in PLAYREAD_VARIANTS:
            raise ValueError(f"variant must be one of {PLAYREAD_VARIANTS}")
        return PlayRead(
            keys="flat", window=1, stride=stride, value_future=variant != "no_future", d=128, dk=64, layers=4,
            own_actions=True, retrieval=variant != "no_retrieval", live_history=variant != "no_live_history",
        )  # fmt: skip
    if kind == "cnp":
        return CNP(512, 3)
    if kind == "anp":
        return ANP(256, 2)
    if kind == "set_encoder":
        return SetEncoderReader(256, 2)
    if kind == "context_window":
        return ContextWindowReader(d=128, layers=6, heads=4, max_steps=1024, live_history=live_history)
    if kind == "prompt_dt":
        return PromptDT(d=128, layers=6, heads=4, max_steps=1024, K=20, use_rtg=returns)
    raise ValueError(f"unknown reader {kind!r}")


def load_reader(kind: str, path: str, device: torch.device | str, frozen: bool = True, **build_kw) -> nn.Module:
    """A trained reader in eval mode.

    frozen: turn off the gradients of the weights. Evaluation does not need them, but on a GPU the ANP
    attention reads differently in the last bits when they are off, so each script loads a reader the
    way its published runs did.
    """
    model = build_reader(kind, **build_kw).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    if frozen:
        model.requires_grad_(False)
    return model


def read_record(kind: str, model: nn.Module, record: Record, k: int, device: torch.device | str):
    """What the reader conditions on, from records [n, k, T, ...] of n strategies. Random choices inside
    (prompt segments, context points) are seeded by the budget k."""
    S, A, O = record["state"], record["action"], record["opp_action"]
    with torch.no_grad():
        if kind == "playread":
            return model.memory(S.to(device), A.to(device), O.to(device))
        if kind == "cnp":
            return model.embed(S.flatten(1, 2).to(device), A.flatten(1, 2).to(device))
        if kind == "anp":
            return anp_context(model, S, A, MAX_POINTS, seed=123 + k, device=device)
        if kind == "set_encoder":
            return set_encoder_embed(model, S, A, MAX_POINTS, seed=321 + k, device=device)
        if kind == "context_window":
            return context_window_prompt(model, record, device, 4242 + k, chunk=PROMPT_CHUNK)
        if kind == "prompt_dt":
            parts, targets = [], []
            for c0 in range(0, S.shape[0], PROMPT_CHUNK):
                s, a, o = (x[c0 : c0 + PROMPT_CHUNK].to(device) for x in (S, A, O))
                parts.append(model.memory(s, a, o, generator=torch.Generator().manual_seed(4242 + k)))
                targets.append(model.target_return(s))
            cache = [(torch.cat([p[i][0] for p in parts]), torch.cat([p[i][1] for p in parts]))
                     for i in range(len(parts[0]))]  # fmt: skip
            return cache, torch.cat(targets)
    raise ValueError(f"unknown reader {kind!r}")


def reader_player(
    kind: str, model: nn.Module, read, n_starts: int, deterministic: bool = False
) -> Callable[[], HillPolicy]:
    """A factory of players for n strategies x n_starts matches (row b plays strategy b % n), from the
    output of `read_record`."""
    if kind == "playread":
        memory = repeat_memory(read, n_starts)
        return lambda: model.player(memory, deterministic)
    if kind == "cnp":
        r = read.repeat(n_starts, 1)
        return lambda: CNPPolicy(model, r)
    if kind == "anp":
        return lambda: ANPPolicy(model, read)
    if kind == "set_encoder":
        return lambda: SetEncoderPolicy(model, read)
    if kind == "context_window":
        return lambda: model.player(read, deterministic)
    if kind == "prompt_dt":
        cache, target = read
        return lambda: PromptDTPlayer(model, cache, target)
    raise ValueError(f"unknown reader {kind!r}")


def play_reader(
    kind: str,
    model: nn.Module,
    record: Record,
    k: int,
    opponents: Sequence[dict],
    condition: int,
    n_starts: int,
    device: torch.device | str,
) -> Tensor:
    """Predicted margins [n, len(opponents)] of the n strategies of `record` (k episodes each)."""
    make_player = reader_player(kind, model, read_record(kind, model, record, k, device), n_starts)
    with torch.no_grad():
        return payoff_table(make_player, record["state"].shape[0], opponents, condition, n_starts, device=device)


def record_hash(record: Record, keys: Sequence[str] = ("state", "action", "opp_action")) -> str:
    """sha256 of the record tensors, to show that every method reads the same episodes."""
    h = hashlib.sha256()
    for key in keys:
        h.update(record[key].contiguous().numpy().tobytes())
    return h.hexdigest()
