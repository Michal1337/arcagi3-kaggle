"""Helpers for running the public ARC-AGI-3 games locally (offline).

The competition data (``kaggle competitions download -c arc-prize-2026-arc-agi-3``)
is unzipped into ``data/``; ``data/environment_files/<game>/<version>/`` holds the
game source plus ``metadata.json`` (incl. per-level human ``baseline_actions``).
Override the location with the ``ARCAGI3_DATA`` environment variable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from arc_agi import Arcade, OperationMode

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ARCAGI3_DATA", REPO_ROOT / "data"))
ENV_DIR = DATA_DIR / "environment_files"
RECORDINGS_DIR = REPO_ROOT / "recordings"


def make_arcade(
    mode: OperationMode = OperationMode.OFFLINE,
    environments_dir: Path | str = ENV_DIR,
    recordings_dir: Path | str = RECORDINGS_DIR,
    **kwargs,
) -> Arcade:
    """Arcade that loads games from the local competition data (no API key needed)."""
    return Arcade(
        operation_mode=mode,
        environments_dir=str(environments_dir),
        recordings_dir=str(recordings_dir),
        **kwargs,
    )


def load_metadata(environments_dir: Path | str = ENV_DIR) -> dict[str, dict]:
    """Map short game id (e.g. ``ls20``) to its ``metadata.json`` contents."""
    out = {}
    for f in sorted(Path(environments_dir).glob("*/*/metadata.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        out[meta["game_id"].split("-")[0]] = meta
    return out


def list_games(environments_dir: Path | str = ENV_DIR) -> list[str]:
    """Short ids of all locally available games."""
    return list(load_metadata(environments_dir))
