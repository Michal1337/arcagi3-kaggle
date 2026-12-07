# ARC Prize 2026 — ARC-AGI-3

Agents for the Kaggle competition
[arc-prize-2026-arc-agi-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3).
The agent plays interactive, turn-based grid games it has never seen: there are no
instructions, so it has to explore, infer the goal and rules, and then solve each level
using as few actions as possible.

## Setup

```bash
# Local (Windows / Linux). Python 3.12 is required by arc-agi.
pip install uv                 # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                        # creates .venv with arc-agi 0.9.8 / arcengine 0.9.3
bash scripts/download_data.sh  # kaggle CLI -> data/ (gitignored)
uv run python scripts/random_baseline.py --max-actions 200   # smoke test, all 25 games offline
```

## The agent

An LLM plays each game through tools. Only `act` costs game actions; everything else is free:
- `act`: play actions; each reports the exact cells it changed, and the frame after the call
  comes as an image.
- `look`: exact pixels of a region of this level's frames.
- `python`: analysis code over this level's frames, run in the game's workspace (it can import
  the model's own `.py` files), confined to it, in a killable sandbox process.
- `read_file` / `write_file` / `edit_file`: the game's workspace, kept for the whole game:
  `notes.md` (findings, in sections) and the model's code (parsers, solvers).

When the context is full the model first gets one turn to update `notes.md` / its files, then
the context is cut to the system prompt + a summary (level, current frame, `notes.md`, the file
list) + its last 4 turns.

```bash
# with an OpenAI-compatible server (vLLM) at --llm-url:
uv run python scripts/run_agent.py --games ls20,ft09 --concurrency 2   # -> runs/<name>/{<game>.jsonl, summary.json}
# on stud-3 (serves Qwen3.8-27B-FP8 on one RTX Pro 6000, same GPU as Kaggle):
cd ~/src/arcagi3 && GAMES=ls20,ft09,tr87 CONC=3 sbatch cluster/agent_run.sbatch
```

## Submitting

The agent that gets submitted is [submission/my_agent.py](submission/my_agent.py): a
`MyAgent` subclass of the official framework's `Agent`. It is spliced into a generated
notebook, following the pattern of the official
[ARC-AGI-3-Kaggle-Starter](https://github.com/arcprize/ARC-AGI-3-Kaggle-Starter).

```bash
uv run python scripts/play_local.py                        # 1. offline scorecard on the 25 public games
uv run python scripts/build_notebook.py --accelerator cpu  # 2. -> submission/build/ (cpu|t4|p100|rtx6000)
uv run python scripts/kaggle_submit.py push --wait         # 3. new kernel version + wait for commit run
uv run python scripts/kaggle_submit.py log                 # 4. commit-run log: GATEWAY SCORE on public games
uv run python scripts/kaggle_submit.py submit -m "..."     # 5. (manual, by you) spends the 1 daily submission
kaggle competitions submissions arc-prize-2026-arc-agi-3   # 6. score appears when the rerun finishes
```

Kaggle runs the notebook in two phases, and both run the same client code: the framework's
`main.py --agent myagent` in online mode, talking to a gateway.
- **Competition rerun:** the gateway is Kaggle's sidecar at `http://gateway:8001`, serving
  the hidden games. It produces the real `submission.parquet` itself.
- **Commit ("Save & Run All"):** the notebook starts a stand-in gateway, `arc_agi`'s
  `listen_and_serve` in competition mode on port 18001, serving the 25 public games. A
  commit run therefore exercises the full rerun path on Kaggle's hardware and prints a
  `GATEWAY SCORE` line for the public games, without spending a submission. Read it with
  `kaggle_submit.py log`. The notebook then writes a dummy `submission.parquet`.

For the Eden cluster: use uv, pin `numpy<2.0` if you run
anything on the login node, and ship shell scripts with LF line endings.

## Layout

| path | what |
| --- | --- |
| `src/arcagi3/` | our package (`env.py`: offline `Arcade`; `framework.py`: loads the official framework without its LLM deps) |
| `src/arcagi3/perception/` | game-agnostic perception: frames as text / images, cell-scale detection, components and change descriptions (helpers in the model's python) |
| `src/arcagi3/model/` | actions / events, the recorded game history (`Recorder`), helpers for the model's python (`objects`, `crop`, ...) |
| `src/arcagi3/agent/` | LLM agent: `Session` tools (`act`, `look`, `python`, file tools), the python sandbox, the `play` loop (context trimming with a notes rewrite turn), prompts, the gate (`gate.py`: work-token / deadline scheduling). The harness has no A/B switches since 2026-10-29 (v43 + session tags; the old switches: tags `archive/harness-*`) |
| `cluster/` | Eden SLURM jobs: `lord_serve.sh` (the submission's vLLM runtime), `agent_run.sbatch` (vLLM + agent on public games), `track.py` (run progress), `helios_agent.sbatch` (the same on Helios) |
| `src/arcagi3/groundtruth.py` | engine ground truth for the public games (sprite footprints, true moves), for evaluation only |
| `submission/` | `my_agent.py` (the submitted agent); `build/` = generated notebook (gitignored) |
| `scripts/` | `play_local.py`, `run_agent.py`, `bench_harness.py` (serving tok/s under the harness, comparable with the Kaggle sweeps), `build_notebook.py`, `kaggle_submit.py`, `install_runtime.py` (the serving runtime outside Kaggle), `kv_probe.py` / `record_proxy.py` (teacher-forced quality probe of serving changes), `random_baseline.py`, `trace_summary.py`, `download_data.sh` |
| `analysis/` | offline analysis of runs: scheduler simulator, budget curves, eval comparison, profiles, notes / level-up audits (see its README) |
| `tests/` | pytest |
| `docs/competition/` | Kaggle pages (rules, evaluation, timeline, …) fetched via the CLI |
| `data/` | competition download (gitignored): see below |

`data/` (from `kaggle competitions download -c arc-prize-2026-arc-agi-3`):
- `environment_files/<game>/<version>/{<game>.py, metadata.json}`: the 25 public games.
  Each is an `arcengine.ARCBaseGame` subclass with full Python source. `metadata.json` has
  per-level human `baseline_actions`.
- `ARC-AGI-3-Agents/`: the official agent framework (`Agent.choose_action` / `is_done`, `Swarm`).
  The Kaggle rerun runs this framework's `main.py` against a local gateway.
- `arc_agi_3_wheels/`: offline wheels (cp312, manylinux) for the Kaggle notebook.

## Competition facts (as of 2026-09-25)

**Task.** Each game consists of 64×64 frames with 16 colors, and each game has several
levels. The agent has these actions:
- `RESET`, which restarts the current level.
- `ACTION1`–`ACTION5`, simple actions. ACTION1–4 are usually up/down/left/right, and
  ACTION5 is interact.
- `ACTION6`, a click at (x, y).
- `ACTION7`, undo.

Each game uses only a subset of these actions, listed in `available_actions`. The game
states are `NOT_PLAYED`, `NOT_FINISHED`, `WIN` and `GAME_OVER`.

**Metric (RHAE).** Scoring follows `arc_agi/scorecard.py` in toolkit 0.9.8:
- **Per completed level:** `min((human_baseline / agent_actions)^2, 1.15)`. A level the
  agent does not complete scores 0.
- **Per game:** the average of the level scores, weighted by the 1-indexed level number
  (later levels weigh more). The result is capped at 100% × (weight of the completed
  levels / total weight).
- **Total:** the mean over games.

In the Kaggle rerun, every action counts, including RESETs and the moves you spend
exploring. **Action efficiency matters as much as solving the level.**

**Evaluation.** A private set of 110 games; half feed the public leaderboard, half the
private one. The public games do not correlate well with the leaderboard.

**Submission.** A Kaggle notebook with no internet. CPU and GPU notebooks both get at most
9 hours. The GPU options are T4×2, P100 and RTX 6000 (`g4-standard-48`, available only in
this competition): 1× RTX PRO 6000 Blackwell (96 GB GDDR7), 48 vCPU, 180 GB RAM. A model
therefore has 96 GB of GPU memory, plus whatever it can offload to the 180 GB of host RAM
(e.g. Flash-Next's 51 GB n-gram table). The host RAM is shared with the agent and the games.

How the submission runs:
- The rerun sets `KAGGLE_IS_COMPETITION_RERUN` and starts a gateway at
  `http://gateway:8001`.
- The notebook runs `ARC-AGI-3-Agents/main.py --agent <ours>` in `OPERATION_MODE=online`.
- Competition mode forces the following:
  - one `make` per game;
  - one scorecard;
  - no full-game resets, only level resets.
- `submission.parquet` is generated automatically.
- Reference: [ARC-AGI-3-Kaggle-Starter](https://github.com/arcprize/ARC-AGI-3-Kaggle-Starter).

**Rules.**
- **Submissions:** 1 per day, and you select 2 as final submissions.
- **Team:** at most 8 people.
- **External models:** pretrained, freely available models are allowed, but the system,
  model and weights must all be open source.
- **Winner license:** CC-BY 4.0.
- **Milestone prizes:** only eligible if the notebook is public by the milestone date.
- **Competition data:** must not be redistributed, so keep `data/` out of any public repo.

**Timeline.**

| date | milestone |
| --- | --- |
| 2026-09-30 | Milestone 2 |
| 2026-10-26 | Entry and team-merger deadline |
| **2026-11-02** | **Final submission deadline** |
| 2026-12-04 | Winners announced |

**Prior art.** The Milestone 1 winners all ran open-weight LLMs locally:
- Qwen 3.6 27B FP8, used as a Python-REPL agent;
- Gemma-4-31B, used as a vision-LLM that outputs JSON actions.
