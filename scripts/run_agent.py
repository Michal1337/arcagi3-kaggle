"""Play public games offline with the LLM agent, several in parallel, and score them.

    uv run python scripts/run_agent.py --llm-url http://127.0.0.1:18123 --games ls20,ft09 --concurrency 2

The harness is the submission's (submission/my_agent.py): frame images, objects by name, the notes
tool with a notes rewrite before a context trim that would drop the last one. Writes runs/<name>/<game>.jsonl traces and
runs/<name>/summary.json (per-game results + scorecard).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from arcagi3 import list_games, make_arcade
from arcagi3.agent import LLM, Budget, GameResult, Session, play
from arcagi3.agent.gate import Gate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--llm-url",
        default="http://127.0.0.1:18123",
        help="comma-separated: games are split across servers",
    )
    p.add_argument("--model", default="qwen38")
    p.add_argument(
        "--vision-scale",
        type=int,
        default=15,
        help="image pixels per grid cell (server max_pixels: (64 x it + 64)^2)",
    )
    p.add_argument(
        "--games", default=None, help="comma-separated short ids (default: all public games)"
    )
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=7200, help="wall-clock budget per game")
    p.add_argument(
        "--final-feedback",
        action="store_true",
        help="once a game is over (won or out of budget), one more turn without tools asks the model "
        "what in the harness worked, what hindered it and what to change; outside the budget, "
        "logged as 'feedback' in the trace (analysis/feedback.py collects them)",
    )
    p.add_argument(
        "--no-objects",
        action="store_true",
        help="no objects by name (the level intro's list, the objects: lines, the act tool's sentence)",
    )
    p.add_argument(
        "--gate",
        choices=["share", "priority"],
        default=None,
        help="games share a pool of work tokens (--pool-per-game x games) and --concurrency model "
        "streams: share = fair shares in order (the cluster A/Bs); priority = all open, by expected "
        "value (the submission's policy)",
    )
    p.add_argument(
        "--pool-per-game",
        type=float,
        default=290_000,
        help="(gate) work tokens per game in the pool (a 4,009 s Kaggle-share game on the RTX "
        "PRO 6000 spent ~290k at 14 x 110k)",
    )
    p.add_argument(
        "--max-work-tokens",
        type=float,
        default=0,
        help="(no gate) work tokens per game (0 = off): generated + PREFILL_WEIGHT x uncached "
        "prompt tokens",
    )
    p.add_argument(
        "--level-restart-tokens",
        type=int,
        default=0,
        help="generated tokens on a level after which the attempt starts over from the level's "
        "start at its next context trim - conversation, workspace, game (0 = off; loop.py LEVEL "
        "RESTARTS)",
    )
    p.add_argument("--level-restart-max", type=int, default=2, help="level restarts per level")
    p.add_argument("--max-calls", type=int, default=400, help="LLM calls per game")
    p.add_argument(
        "--max-actions", type=int, default=100_000, help="game actions per game (a safety net only)"
    )
    p.add_argument("--context-tokens", type=int, default=90_000)
    p.add_argument(
        "--temperature", type=float, default=1.0, help="Qwen3.8 thinking mode: 1.0 (was 0.6)"
    )
    p.add_argument(
        "--max-tokens", type=int, default=32768, help="per LLM reply (thinking + answer)"
    )
    p.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()
    logging.disable(logging.CRITICAL)

    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    llms = [
        LLM(url, args.model, max_tokens=args.max_tokens, temperature=args.temperature)
        for url in args.llm_url.split(",")
    ]
    budget = Budget(
        args.max_calls,
        args.max_seconds,
        args.max_actions,
        args.context_tokens,
        max_work_tokens=0 if args.gate else args.max_work_tokens,  # (the gate holds the budget)
        level_restart_tokens=args.level_restart_tokens,
        level_restart_max=args.level_restart_max,
    )
    games = args.games.split(",") if args.games else list_games()
    (out / "config.json").write_text(json.dumps({**vars(args), "games": games}, indent=1))

    arc = make_arcade()
    card = arc.open_scorecard(tags=["agent", args.name])
    envs = {g: arc.make(g, scorecard_id=card) for g in games}
    results = []
    t0 = time.time()
    gate = None
    tickets = {}
    if args.gate:  # (all games start; their model calls wait for the gate's slots)
        gate = Gate(args.concurrency, args.pool_per_game * len(games), args.gate)
        # every game announced up front with its level count, as the competition framework does
        tickets = {g: gate.register(g, envs[g].observation_space.win_levels) for g in games}

    def run_game(i: int, g: str) -> GameResult:
        session = Session(
            envs[g],
            g,
            max_actions=args.max_actions,
            final_feedback=args.final_feedback,
            objects=not args.no_objects,
            vision_scale=args.vision_scale,
            workspace=out / "files" / g,  # the model's notes.md and code, kept with the run
        )
        # (games go round-robin over the servers)
        game = (llms[i % len(llms)], budget, out / f"{g}.jsonl")
        if gate is not None:
            return play(session, *game, gate=gate, ticket=tickets[g])
        return play(session, *game)

    # with the gate every game waits in it (it picks the order), as on Kaggle
    with ThreadPoolExecutor(len(games) if gate else args.concurrency) as pool:
        futs = {pool.submit(run_game, i, g): g for i, g in enumerate(games)}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(
                f"[{time.time() - t0:6.0f}s] {r.game_id}: levels {r.levels}/{r.n_levels}, actions {r.actions}, "
                f"llm calls {r.llm_calls}, tokens {r.prompt_tokens}+{r.completion_tokens}, {r.seconds:.0f}s ({r.stop_reason})",
                flush=True,
            )
    sc = arc.close_scorecard(card)
    scores = {e.id[:4]: round(e.score, 2) for e in sc.environments}
    summary = {
        "score": round(sc.score, 3),
        "scores": scores,
        "results": [asdict(r) for r in results],
        "wall_seconds": round(time.time() - t0, 1),
        "completion_tokens": sum(r.completion_tokens for r in results),
        "work_tokens": round(sum(r.work_tokens for r in results)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    tps = summary["completion_tokens"] / max(1.0, summary["wall_seconds"])
    print(
        f"score {sc.score:.2f} over {len(games)} games | {summary['wall_seconds']:.0f}s | {tps:.0f} generated tok/s | {out}"
    )


if __name__ == "__main__":
    main()
