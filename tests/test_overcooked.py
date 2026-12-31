import torch

from playread.games.overcooked.env import (
    COUNTER,
    FLOOR,
    INTERACT,
    N_ACTIONS,
    N_FEATURES,
    ONION,
    SOUP_REWARD,
    STAY,
    Overcooked,
    rollout,
)

UP, DOWN, RIGHT, LEFT = range(4)


class RandomPolicy:
    def reset(self, n):
        pass

    def act(self, features, state, seat, generator=None):
        return torch.randint(0, N_ACTIONS, (features.shape[0],), generator=generator)

    def observe(self, own_action, partner_action, state):
        pass


def test_random_rollout_keeps_the_state_valid():
    env = Overcooked("cramped_room", horizon=60)
    g = torch.Generator().manual_seed(0)
    score, rec = rollout(env, (RandomPolicy(), RandomPolicy()), 16, generator=g, record=True)
    assert score.shape == (16,)
    assert rec["feat"].shape == (16, 60, 2, N_FEATURES)
    assert rec["action"].shape == (16, 60, 2)
    assert torch.all(rec["reward"] % SOUP_REWARD == 0) and torch.all(rec["reward"] >= 0)


def test_players_move_on_floor_and_never_share_a_cell():
    env = Overcooked("coordination_ring")
    s = env.reset(32)
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        env.step(s, torch.randint(0, N_ACTIONS, (32, 2), generator=g))
        cells = env.layout.cell(s.pos)
        assert torch.all(env.layout.terrain[cells] == FLOOR)
        assert not torch.any((s.pos[:, 0] == s.pos[:, 1]).all(-1))
    assert s.t == 50


def test_walking_into_a_counter_turns_without_moving():
    env = Overcooked("cramped_room")
    s = env.reset(1)
    start = s.pos.clone()  # player 0 at (1, 2), a counter to its left at (0, 2)
    assert int(env.layout.terrain[env.layout.cell(start[0, 0] + torch.tensor([-1, 0]))]) == COUNTER
    env.step(s, torch.tensor([[LEFT, STAY]]))
    assert torch.equal(s.pos, start) and int(s.ori[0, 0]) == LEFT


def test_pick_up_an_onion():
    env = Overcooked("cramped_room")
    s = env.reset(1)
    for a in (UP, LEFT, INTERACT):  # to (1, 1), face the dispenser at (0, 1), take
        env.step(s, torch.tensor([[a, STAY]]))
    assert s.pos[0, 0].tolist() == [1, 1]
    assert int(s.held[0, 0]) == ONION
