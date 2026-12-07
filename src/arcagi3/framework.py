"""Load the official ARC-AGI-3-Agents framework (shipped in the competition data) locally.

Its ``agents/__init__.py`` eagerly imports LLM templates (langgraph, smolagents, openai, ...).
We register ``agents`` as a bare namespace so ``agents.agent`` imports without those deps,
the same effect as the ``__init__.py`` rewrite the Kaggle notebook does at rerun time.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from arcagi3.env import DATA_DIR

FRAMEWORK_DIR = DATA_DIR / "ARC-AGI-3-Agents"


def load_framework(framework_dir: Path = FRAMEWORK_DIR) -> None:
    if "agents" in sys.modules:
        return
    pkg = types.ModuleType("agents")
    pkg.__path__ = [str(framework_dir / "agents")]
    sys.modules["agents"] = pkg


def load_agent_class(path: Path, class_name: str = "MyAgent") -> type:
    """Import ``class_name`` from a standalone agent file (e.g. submission/my_agent.py)."""
    load_framework()
    spec = importlib.util.spec_from_file_location("submission_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)
