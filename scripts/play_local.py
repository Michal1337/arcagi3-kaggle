"""Run the submission agent (submission/my_agent.py) offline on the public games.

Drives each game with the framework's own ``Agent.main()`` loop, as the Kaggle rerun
does (minus the gateway), and prints the offline scorecard.

    uv run python scripts/play_local.py
    uv run python scripts/play_local.py --games ls20,vc33 --max-actions 200
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from arcagi3 import list_games, make_arcade
from arcagi3.framework import load_agent_class

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", type=Path, default=ROOT / "submission" / "my_agent.py")
    p.add_argument("--games", default=None, help="comma-separated short ids (default: all)")
    p.add_argument("--max-actions", type=int, default=None, help="override MyAgent.MAX_ACTIONS")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    agent_cls = load_agent_class(args.agent)
    if args.max_actions is not None:
        agent_cls.MAX_ACTIONS = args.max_actions

    arc = make_arcade(logger=logging.getLogger("arc_agi"))
    card_id = arc.open_scorecard(tags=["play_local"])
    for g in args.games.split(",") if args.games else list_games():
        env = arc.make(g, scorecard_id=card_id)
        agent = agent_cls(
            card_id=card_id,
            game_id=g,
            agent_name="myagent",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=env,
        )
        agent.main()

    card = arc.close_scorecard(card_id)
    print(f"{'game':6s} {'levels':>7s} {'actions':>8s} {'score':>7s}")
    for e in card.environments:
        print(
            f"{e.id[:4]:6s} {e.levels_completed:>3d}/{e.level_count:<3d} {e.actions:>8d} {e.score:>7.2f}"
        )
    print(f"overall score: {card.score:.3f}")


if __name__ == "__main__":
    main()
