"""Play every local game with a random agent and print the offline scorecard.

Sanity check for the environment setup; also the floor any real agent must beat.

    uv run python scripts/random_baseline.py --max-actions 200
    uv run python scripts/random_baseline.py --games ls20,ft09 --seed 1
"""

from __future__ import annotations

import argparse
import logging
import random

from arcengine import GameAction, GameState

from arcagi3 import list_games, make_arcade


def play_random(env, max_actions: int, rng: random.Random) -> None:
    obs = env.observation_space
    for _ in range(max_actions):
        if obs is None or obs.state == GameState.WIN:
            return
        if obs.state == GameState.GAME_OVER:
            obs = env.step(GameAction.RESET)
            continue
        actions = [a for a in env.action_space if a is not GameAction.RESET]
        action = rng.choice(actions)
        data = {"x": rng.randint(0, 63), "y": rng.randint(0, 63)} if action.is_complex() else {}
        obs = env.step(action, data=data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", default=None, help="comma-separated short ids (default: all)")
    p.add_argument("--max-actions", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING)
    rng = random.Random(args.seed)
    arc = make_arcade(logger=logging.getLogger("arc_agi"))
    games = args.games.split(",") if args.games else list_games()

    card_id = arc.open_scorecard(tags=["random_baseline"])
    for g in games:
        env = arc.make(g, scorecard_id=card_id)
        if env is None:
            print(f"{g}: failed to load")
            continue
        play_random(env, args.max_actions, rng)

    card = arc.close_scorecard(card_id)
    print(f"{'game':6s} {'levels':>7s} {'actions':>8s} {'score':>7s}")
    for e in card.environments:
        print(
            f"{e.id[:4]:6s} {e.levels_completed:>3d}/{e.level_count:<3d} "
            f"{e.actions:>8d} {e.score:>7.2f}"
        )
    print(f"overall score: {card.score:.3f}")


if __name__ == "__main__":
    main()
