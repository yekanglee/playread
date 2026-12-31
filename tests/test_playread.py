import pytest
import torch

from playread.models.playread import PlayRead
from playread.rl.readers import build_reader, load_reader

# (keys, window, value_future, own_actions, retrieval, live_history)
VARIANTS = [
    ("split3", 10, True, True, True, True),
    ("split3", 10, False, True, True, True),
    ("flat", 10, True, True, True, True),
    ("relational", 10, True, True, True, True),
    ("relational", 1, True, True, True, True),
    ("flat", 25, True, True, True, True),
    ("flat", 1, True, False, True, True),
    ("relational", 1, True, False, True, True),
    ("flat", 1, True, True, False, True),
    ("flat", 1, True, True, True, False),
]


def small(keys="flat", window=1, value_future=True, own_actions=True, retrieval=True, live_history=True):
    return PlayRead(window=window, keys=keys, value_future=value_future, own_actions=own_actions, retrieval=retrieval,
                    live_history=live_history, d=32, dk=16, layers=2).eval()  # fmt: skip


def split(rec, n_memory=6):
    """Memory from the first episodes of strategy 0, and the next episode as the live match."""
    mem_part = [rec[k][:1, :n_memory] for k in ("state", "action", "opp_action")]
    live = [rec[k][:1, n_memory : n_memory + 1] for k in ("state", "action", "opp_action")]
    return mem_part, live


def stepped(model, memory, S, A, O):
    """Mean actions of the player, fed one step at a time with the recorded moves."""
    player = model.player(memory, deterministic=True)
    player.reset(1, "cpu")
    out = []
    for t in range(S.shape[2]):
        out.append(player(S[:, 0, t], 0))
        player.observe(A[:, 0, t], O[:, 0, t], None, None)
    return torch.stack(out, 1)[0]


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: "-".join(map(str, v)))
def test_player_matches_teacher_forcing(hill_record, variant):
    model = small(*variant)
    mem_part, (S, A, O) = split(hill_record)
    with torch.no_grad():
        memory = model.memory(*mem_part)
        mu, _, _ = model(memory, S, A, O)
        mu_step = stepped(model, memory, S, A, O)
    torch.testing.assert_close(mu_step, mu[0, 0], atol=1e-4, rtol=0)


def test_no_live_history_ignores_the_past(hill_record):
    model = small(live_history=False)
    mem_part, (S, A, O) = split(hill_record)
    S2 = S.clone()
    S2[:, :, :-1] = torch.randn_like(S2[:, :, :-1])
    with torch.no_grad():
        memory = model.memory(*mem_part)
        mu, _, _ = model(memory, S, A, O)
        mu2, _, _ = model(memory, S2, torch.randn_like(A), torch.randn_like(O))
    torch.testing.assert_close(mu2[:, :, -1], mu[:, :, -1], atol=1e-5, rtol=0)


def test_no_own_actions_ignores_own_moves(hill_record):
    model = small(own_actions=False)
    mem_part, (S, A, O) = split(hill_record)
    with torch.no_grad():
        memory = model.memory(*mem_part)
        mu, _, _ = model(memory, S, A, O)
        mu2, _, _ = model(memory, S, torch.randn_like(A), O)
    torch.testing.assert_close(mu2, mu, atol=1e-5, rtol=0)


def predictions(model, rec):
    mem_part, (S, A, O) = split(rec)
    with torch.no_grad():
        return model(model.memory(*mem_part), S, A, O)[0]


def test_ablation_flags_change_the_forward_pass(hill_record):
    """Ablated builds load the intact weights (same shapes), so only the flags tell them apart."""
    intact = small()
    out = predictions(intact, hill_record)
    for flags in ({"retrieval": False}, {"live_history": False}):
        ablated = small(**flags)
        ablated.load_state_dict(intact.state_dict())
        assert (predictions(ablated, hill_record) - out).abs().max() > 1e-3, flags


@pytest.mark.parametrize(("variant", "flag"), [("no_retrieval", "retrieval"), ("no_live_history", "live_history")])
def test_loader_builds_the_named_variant(hill_record, tmp_path, variant, flag):
    path = tmp_path / "playread.ckpt"
    torch.save(build_reader("playread").state_dict(), path)
    intact = load_reader("playread", str(path), "cpu")
    ablated = load_reader("playread", str(path), "cpu", variant=variant)
    assert getattr(intact, flag) and not getattr(ablated, flag)
    assert (predictions(ablated, hill_record) - predictions(intact, hill_record)).abs().max() > 1e-3


def test_playread_checkpoint_round_trip(hill_record, tmp_path):
    model = small(keys="split3", window=10)
    path = tmp_path / "model.ckpt"
    torch.save(model.state_dict(), path)
    torch.manual_seed(1)
    other = small(keys="split3", window=10)
    assert not torch.equal(predictions(other, hill_record), predictions(model, hill_record))
    other.load_state_dict(torch.load(path))
    assert torch.equal(predictions(other, hill_record), predictions(model, hill_record))


@pytest.mark.parametrize("kind", ["playread", "cnp", "anp", "set_encoder", "context_window", "prompt_dt"])
def test_reader_checkpoint_round_trip(tmp_path, kind):
    model = build_reader(kind)
    path = tmp_path / f"{kind}.ckpt"
    torch.save(model.state_dict(), path)
    loaded = load_reader(kind, str(path), "cpu")
    saved = model.state_dict()
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, saved[key]), key
