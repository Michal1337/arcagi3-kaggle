import pytest
from arcengine import GameAction, GameState

from arcagi3 import ENV_DIR, list_games, load_metadata, make_arcade

pytestmark = pytest.mark.skipif(not ENV_DIR.exists(), reason="competition data not downloaded")


def test_all_public_games_present():
    meta = load_metadata()
    assert len(meta) == 25
    assert all(m["baseline_actions"] for m in meta.values())


@pytest.mark.parametrize("game", ["ls20", "ft09"])
def test_game_loads_and_steps(game):
    arc = make_arcade()
    env = arc.make(game)
    obs = env.observation_space
    assert obs.state == GameState.NOT_FINISHED
    assert obs.frame[-1].shape == (64, 64)
    action = next(a for a in env.action_space if a is not GameAction.RESET)
    data = {"x": 32, "y": 32} if action.is_complex() else {}
    assert env.step(action, data=data) is not None


def test_list_games_matches_metadata():
    assert list_games() == list(load_metadata())
