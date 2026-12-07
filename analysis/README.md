# Analysis tools

Offline analysis of agent runs (cluster traces, Kaggle eval logs, vLLM profiles). Run from the repo
root with `uv run python analysis/<tool>.py …`; each file's docstring has its usage and the result it
produced. Outputs and extracted data go to `outputs/` (gitignored).

| tool | input | what it answers |
| --- | --- | --- |
| `extract_traces.py` | a runs directory (cluster) | compact per-call timelines → `outputs/sim/traces.json` (stdlib only: runs on the login node) |
| `sim.py` | `outputs/sim/traces.json` | scheduler simulator: replays traces under share / share_reuse / priority (dfr@trim) with common random traces; `--check` replays each run under share |
| `budget_curve.py` | `outputs/sim/traces.json` | score vs work-token budget per run (the value of compute) |
| `eval_compare.py` | Kaggle notebook logs | per-game levels / generated tokens / score across eval runs, totals |
| `sched_effect.py` | one run's traces (`arc3_traces.tgz` extracted) | what a time policy itself bought: each game cut at a share-like token amount |
| `prof_trace.py` | a vLLM torch profile (`*.pt.trace.json.gz`) | GPU busy share and the top kernels of a decode step |
| `notes_audit.py` | traces | notes tool use: appends vs rewrites, appended corrections, sizes |
| `levelup_audit.py` | traces | are level-ups planned or lucky (expectation, surprise, batch size, samples) |
| `feedback.py` | traces of `--final-feedback` runs | the models' own view of the harness (what worked, what hindered, what to change), one section per game → markdown |
| `check_notebook_harness.py` | a built notebook + commits | which harness commit the notebook embeds, key settings |

Scores computed from traces use the official formula (per level min((baseline / actions)², 1.15),
level-index weighted, capped at the completed levels' weight share); they reproduce the official
scorecard within ~1 point. Runs made with `ONLY_RESET_LEVELS=true` (cluster h7*/h8*, 2026-10-03/04)
print "score 0.00" from the offline scorecard: score those from their traces.
