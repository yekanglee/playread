"""Prompt-DT (Xu et al., ICML 2022) as published, adapted where this setting requires it.

As published: a Decision Transformer with three tokens per step (return-to-go, state, action), learned
embeddings per modality and per step, one causal transformer and a tanh action head read from the state
token, trained offline by mean squared error. The prompt holds segments of the task's demonstrations,
embedded with its own layers, ahead of the last K = 20 steps of the current episode. Play is
deterministic and the return-to-go falls by the rewards received.

Adaptations: a task is a strategy and its demonstrations are its record; the prompt holds up to
`max_steps` recorded steps, one contiguous segment per episode; the reward is the step score of the hill
game, recovered from the recorded states, and the target return in play is the strategy's mean return
over its record; the state token also carries the opponent's previous action. `use_rtg=False` drops the
return tokens (the paper's Prompt-MT-BC variant).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from playread.data.hill import Record
from playread.games.hill import ACTION_DIM, STATE_FEATURES
from playread.models.context_window import PromptBlock, PromptCache, prompt_steps

logger = logging.getLogger(__name__)
OPP_HILL, OWN_HILL = STATE_FEATURES.index("opp_hill_dist"), STATE_FEATURES.index("my_hill_dist")


def step_rewards(state: Tensor) -> Tensor:
    """state [..., T, F] -> reward [..., T]. Step t is scored by who is closer to the hill after it, which
    the state at t + 1 shows; the last step's score is not recorded and repeats the one before."""
    T = state.shape[-2]
    r = torch.where(state[..., 1:, OPP_HILL] > state[..., 1:, OWN_HILL], 1.0, -1.0) / T
    return torch.cat([r, r[..., -1:]], -1)


def returns_to_go(state: Tensor) -> Tensor:
    return step_rewards(state).flip(-1).cumsum(-1).flip(-1)


class PromptDT(nn.Module):
    def __init__(
        self,
        d: int = 128,
        layers: int = 6,
        heads: int = 4,
        max_len: int = 100,
        max_steps: int = 1024,
        K: int = 20,
        use_rtg: bool = True,
        state_dim: int = len(STATE_FEATURES),
    ):
        super().__init__()
        self.d, self.h, self.T, self.max_steps, self.K, self.use_rtg = d, heads, max_len, max_steps, K, use_rtg
        self.ntok = 3 if use_rtg else 2

        def embeddings() -> nn.ModuleDict:
            return nn.ModuleDict(
                dict(
                    r=nn.Linear(1, d), s=nn.Linear(state_dim + ACTION_DIM, d), a=nn.Linear(ACTION_DIM, d),
                    t=nn.Embedding(max_len, d),
                )
            )  # fmt: skip

        self.emb, self.pemb = embeddings(), embeddings()  # the live window's and the prompt's own layers
        self.ln_in = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([PromptBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, ACTION_DIM)

    def embed(self, layers: nn.ModuleDict, s: Tensor, a: Tensor, rtg: Tensor, step: Tensor) -> Tensor:
        """s [.., L, F + 2], a [.., L, 2], rtg [.., L], step [.., L] -> [.., L * ntok, d], ordered (R, s, a)."""
        pe = layers["t"](step)
        toks = ([layers["r"](rtg[..., None]) + pe] if self.use_rtg else []) + [layers["s"](s) + pe, layers["a"](a) + pe]
        return self.ln_in(torch.stack(toks, -2).flatten(-3, -2))

    @staticmethod
    def with_opp(state: Tensor, opp_action: Tensor) -> Tensor:
        """The state token: the state and the opponent's previous action (zero at the first step)."""
        prev = torch.cat([torch.zeros_like(opp_action[..., :1, :]), opp_action[..., :-1, :]], -2)
        return torch.cat([state, prev], -1)

    def memory(
        self, state: Tensor, own_action: Tensor, opp_action: Tensor, generator: torch.Generator | None = None
    ) -> PromptCache:
        """Records [n, R, T, ...] -> per-layer prompt keys and values [n, h, P * ntok, d / h] (causal prompt)."""
        n, R, T, _ = state.shape
        episode, step = prompt_steps(R, T, self.max_steps, generator, state.device)
        x = self.embed(
            self.pemb, self.with_opp(state, opp_action)[:, episode, step], own_action[:, episode, step],
            returns_to_go(state)[:, episode, step], step.expand(n, -1),
        )  # fmt: skip
        cache = []
        for block in self.blocks:
            q, k, v = block.heads(x)
            cache.append((k, v))
            x = block.finish(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))
        return cache

    def target_return(self, state: Tensor) -> Tensor:
        """The return asked for in play: the strategy's mean return over its record [n]."""
        return returns_to_go(state)[..., 0].mean(1)

    def run(self, cache: PromptCache, x: Tensor, n_windows: int, length: int) -> Tensor:
        """x [n, n_windows * length * ntok, d]: windows causal in themselves, each seeing the whole prompt."""
        P, W = cache[0][0].shape[2], length * self.ntok
        live = torch.block_diag(*[torch.ones(W, W, dtype=torch.bool, device=x.device).tril()] * n_windows)
        mask = torch.cat([torch.ones(n_windows * W, P, dtype=torch.bool, device=x.device), live], 1)
        for block, (kp, vp) in zip(self.blocks, cache):
            q, k, v = block.heads(x)
            y = F.scaled_dot_product_attention(q, torch.cat([kp, k], 2), torch.cat([vp, v], 2), attn_mask=mask)
            x = block.finish(x, y)
        return self.ln(x)

    def forward(
        self, cache: PromptCache, state: Tensor, own_action: Tensor, opp_action: Tensor, starts: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Target episodes [n, E, T, ...] and window starts [n, E, W] -> predicted and true actions [n, E W, K, 2]."""
        n, E, T, _ = state.shape
        n_win, K = starts.shape[-1], self.K
        idx = (starts[..., None] + torch.arange(K, device=state.device)).clamp(max=T - 1)  # [n, E, W, K]
        bi = torch.arange(n, device=state.device)[:, None, None, None]
        ei = torch.arange(E, device=state.device)[None, :, None, None]

        def window(x: Tensor) -> Tensor:
            return x[bi, ei, idx].flatten(1, 2)

        s, a, rtg = window(self.with_opp(state, opp_action)), window(own_action), window(returns_to_go(state))
        x = self.embed(self.emb, s, a, rtg, idx.flatten(1, 2)).reshape(n, E * n_win * K * self.ntok, self.d)
        h = self.run(cache, x, E * n_win, K).view(n, E * n_win, K, self.ntok, self.d)[..., self.ntok - 2, :]
        return torch.tanh(self.head(h)), a


class PromptDTPlayer:
    """Plays as published: every step re-encodes the last K steps after the prompt, reads the action from
    the last state token and lowers the return-to-go by the reward received. Batch row b plays copy b // n
    of strategy b % n; the prompt is shared by the copies. On a GPU the transformer runs in bfloat16."""

    def __init__(self, model: PromptDT, cache: PromptCache, target: Tensor):
        self.model, self.cache, self.target, self.n = model, cache, target, cache[0][0].shape[0]

    def reset(self, batch_size: int, device: torch.device | str) -> None:
        if batch_size % self.n:
            raise ValueError("the batch must hold a whole number of copies of every strategy")
        self.copies = batch_size // self.n
        self.states, self.actions, self.returns = [], [], []
        self.prev_opp = torch.zeros(batch_size, ACTION_DIM, device=device)
        self.rtg = self.target.repeat(self.copies).clone()
        self.t = 0
        self.seat = None

    def __call__(self, s: Tensor, seat: int) -> Tensor:
        if s.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self._step(s, seat).float()
        return self._step(s, seat)

    def _step(self, s: Tensor, seat: int) -> Tensor:
        m, n, copies = self.model, self.n, self.copies
        self.seat = seat
        B = s.shape[0]
        if self.t > 0:  # the reward of the previous step shows in this state
            self.rtg = self.rtg - torch.where(s[:, OPP_HILL] > s[:, OWN_HILL], 1.0, -1.0) / m.T
        self.states.append(torch.cat([s, self.prev_opp], -1))
        self.returns.append(self.rtg.clone())
        w0 = max(0, self.t + 1 - m.K)
        L = self.t + 1 - w0
        st, rt = torch.stack(self.states[w0:], 1), torch.stack(self.returns[w0:], 1)
        ac = torch.stack(self.actions[w0:] + [torch.zeros(B, ACTION_DIM, device=s.device)], 1)  # unseen current action
        steps = torch.arange(w0, self.t + 1, device=s.device).expand(B, -1)
        x = m.embed(m.emb, st, ac, rt, steps)
        P, W = self.cache[0][0].shape[2], L * m.ntok
        ones = torch.ones(W, P, dtype=torch.bool, device=s.device)
        mask = torch.cat([ones, torch.ones(W, W, dtype=torch.bool, device=s.device).tril()], 1)
        for block, (kp, vp) in zip(m.blocks, self.cache):
            q, k, v = block.heads(x)
            y = torch.cat(
                [F.scaled_dot_product_attention(
                    q[c * n : (c + 1) * n], torch.cat([kp, k[c * n : (c + 1) * n]], 2),
                    torch.cat([vp, v[c * n : (c + 1) * n]], 2), attn_mask=mask,
                ) for c in range(copies)]
            )  # fmt: skip
            x = block.finish(x, y)
        return torch.tanh(m.head(m.ln(x[:, W - 2])))  # the last state token

    def observe(self, action_a: Tensor, action_b: Tensor, pos_a: Tensor, pos_b: Tensor) -> None:
        if self.seat is None:
            return
        own, opp = (action_a, action_b) if self.seat == 0 else (action_b, action_a)
        self.actions.append(own)
        self.prev_opp = opp
        self.t += 1


def read_records(
    model: PromptDT, records: Record, seed: int, device: torch.device | str, chunk: int = 50
) -> tuple[PromptCache, Tensor]:
    """Prompt caches and target returns of n strategies from their records [n, R, T, ...].

    Strategies are read in chunks; every chunk draws the same prompt steps from a generator seeded with
    `seed`.
    """
    caches, targets = [], []
    with torch.no_grad():
        for c0 in range(0, records["state"].shape[0], chunk):
            state, own, opp = (records[x][c0 : c0 + chunk].to(device) for x in ("state", "action", "opp_action"))
            caches.append(model.memory(state, own, opp, generator=torch.Generator().manual_seed(seed)))
            targets.append(model.target_return(state))
    cache = [
        (torch.cat([c[layer][0] for c in caches]), torch.cat([c[layer][1] for c in caches]))
        for layer in range(len(model.blocks))
    ]
    return cache, torch.cat(targets)


def train_prompt_dt(
    model: PromptDT,
    records: Record,
    targets: Record,
    rows: Sequence[int],
    *,
    epochs: int = 300,
    batch_size: int = 32,
    n_targets: int = 6,
    n_windows: int = 5,
    lr: float = 3e-4,
    seed: int = 0,
    record_sizes: Sequence[int] = (1, 2, 3, 6, 12, 18),
    device: torch.device | str = "cpu",
    name: str = "prompt-dt",
    log: Callable[[str], None] = logger.info,
) -> PromptDT:
    """Offline training as published: a prompt from the strategy's record, K-step windows of its other
    episodes, mean squared error of the actions. Optimizer, schedule, epochs, batch, record sizes and the
    supervised steps per strategy (n_targets * n_windows * K = 600) match the other readers."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(rows) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.05)
    g = torch.Generator().manual_seed(seed)
    rows = torch.tensor(rows)
    Sc, Ac, Oc = records["state"], records["action"], records["opp_action"]
    St, At, Ot = targets["state"], targets["action"], targets["opp_action"]
    n_rec, n_tgt_all, T = Sc.shape[1], St.shape[1], St.shape[2]
    for epoch in range(epochs):
        perm = rows[torch.randperm(len(rows), generator=g)]
        total, n_batches = 0.0, 0
        for b0 in range(0, len(perm), batch_size):
            sel = perm[b0 : b0 + batch_size]
            k = int(record_sizes[int(torch.randint(len(record_sizes), (1,), generator=g))])
            ctx = torch.randperm(n_rec, generator=g)[:k]
            tgt = torch.randperm(n_tgt_all, generator=g)[:n_targets]
            starts = torch.randint(-model.K + 1, T - model.K + 1, (len(sel), n_targets, n_windows), generator=g)
            starts = starts.clamp(min=0).to(device)
            cache = model.memory(
                Sc[sel][:, ctx].to(device), Ac[sel][:, ctx].to(device), Oc[sel][:, ctx].to(device), generator=g
            )
            pred, true = model(
                cache, St[sel][:, tgt].to(device), At[sel][:, tgt].to(device), Ot[sel][:, tgt].to(device), starts
            )
            loss = F.mse_loss(pred, true)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
            n_batches += 1
        if epoch % 20 == 0 or epoch == epochs - 1:
            log(f"{name} epoch {epoch:4d}: action mse {total / n_batches:.5f}")
    model.eval()
    return model
