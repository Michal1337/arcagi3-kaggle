# CLAUDE.md

Kaggle **ARC Prize 2026 — ARC-AGI-3** (interactive-game agents). Read [README.md](README.md)
for the competition facts (metric, submission mechanics, rules, timeline). The official page
text is in `docs/competition/`.

## Environment
- Local: Windows. Use `uv sync` / `uv run ...` (Python 3.12). Run POSIX scripts via Git Bash.
- Cluster: Eden SLURM (uv, `numpy<2` on the
  login node, LF-only shell scripts, don't spam SSH).
- The user's RTX PRO 6000 Max-Q workstation (same GPU memory as Kaggle's, 300 W): setup and
  experiments in [RTX6000_MAXQ.md](RTX6000_MAXQ.md). Analysis tools: [analysis/](analysis/README.md).
- Data lives in `data/` (gitignored, re-fetch with `scripts/download_data.sh`). Never commit
  or publish it, because the rules forbid redistribution.

## Key facts to keep in mind
- Score = per level `min((human_baseline/actions)^2, 1.15)`, level-index-weighted per game,
  mean over games. RESETs and exploration moves count as actions.
- The Kaggle rerun plays 110 hidden games (55 public LB / 55 private). The notebook has no
  internet and a 9h limit (CPU or GPU: T4×2 / P100 / RTX 6000; the RTX 6000 machine is
  `g4-standard-48`: 1× 96 GB RTX PRO 6000, 48 vCPU, 180 GB RAM). Competition mode allows one
  `make` per game and level resets only.
- **1 submission/day. Submit to the leaderboard only when the user asks for a specific version**
  (allowed since 2026-10-17; before that the user submitted everything). Test on
  Kaggle with a commit run instead (`build_notebook.py` → `kaggle_submit.py push --wait` →
  `kaggle_submit.py log`, and look for the `GATEWAY SCORE` line). That run plays the public
  games through a stand-in gateway, using the same code path as the real rerun.
- Only open-source models and weights are allowed. The winner license is CC-BY 4.0.
- Public game source (`data/environment_files/*/*/*.py`) is readable. Use it for analysis and
  debugging, but the hidden games differ, so never hard-code per-game solutions.
