"""Push the built notebook (submission/build) to Kaggle, wait for its commit run, submit it.

    uv run python scripts/kaggle_submit.py push --wait     # new kernel version + poll until done
    uv run python scripts/kaggle_submit.py status
    uv run python scripts/kaggle_submit.py log             # download commit-run log/outputs
    uv run python scripts/kaggle_submit.py submit -m "msg" [-v N]   # spends 1 daily submission (N: the last push)

Submitting runs the notebook again in "competition rerun" mode against the hidden games;
the score shows up in `kaggle competitions submissions arc-prize-2026-arc-agi-3`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "submission" / "build"
COMPETITION = "arc-prize-2026-arc-agi-3"


def kernel_id() -> str:
    return json.loads((BUILD_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]


def kaggle(*args: str) -> str:
    out = subprocess.run(
        ["kaggle", *args], capture_output=True, text=True, encoding="utf-8", check=False
    )
    text = (out.stdout + out.stderr).strip()
    print(text)
    if out.returncode:
        sys.exit(out.returncode)
    return text


def status() -> str:
    text = kaggle("kernels", "status", kernel_id())
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', text)
    return m.group(1).upper() if m else "UNKNOWN"


def wait(poll: int) -> None:
    while (s := status()) in ("QUEUED", "RUNNING", "NEW_SCRIPT", "UNKNOWN"):
        time.sleep(poll)
    if s != "COMPLETE":
        sys.exit(f"commit run ended with {s}; inspect with: kaggle_submit.py log")


def main() -> None:
    global BUILD_DIR
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dir", type=Path, default=BUILD_DIR, help="the built kernel (default: the submission)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    push = sub.add_parser("push")
    push.add_argument("--wait", action="store_true")
    push.add_argument("--poll", type=int, default=30)
    sub.add_parser("status")
    log = sub.add_parser("log")
    log.add_argument("-o", "--out", type=Path, default=ROOT / "outputs" / "kaggle_log")
    submit = sub.add_parser("submit")
    submit.add_argument("-m", "--message", required=True)
    submit.add_argument(
        "-v", "--version", help="kernel version (default: the last push of this build)"
    )
    args = p.parse_args()
    BUILD_DIR = args.dir

    if args.cmd == "push":
        out = kaggle("kernels", "push", "-p", str(BUILD_DIR))
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if not m:  # (the CLI exits 0 on e.g. "Kernel push error: Maximum batch GPU session count of 2
            # reached" - waiting would watch the previous version, 2026-10-31)
            sys.exit("push failed (no new kernel version)")
        # (a code competition's submit needs the version: submit uses this one)
        (BUILD_DIR / "pushed_version").write_text(m.group(1), encoding="utf-8")
        if args.wait:
            wait(args.poll)
    elif args.cmd == "status":
        status()
    elif args.cmd == "log":
        args.out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", kernel_id(), "-p", str(args.out), "-o")
    elif args.cmd == "submit":
        # (a code competition needs both the output file and the kernel version; without -v the
        # one the last push of this build printed)
        pushed = BUILD_DIR / "pushed_version"
        version = args.version or (
            pushed.read_text(encoding="utf-8").strip() if pushed.is_file() else None
        )
        if not version:
            sys.exit("give the kernel version: submit -v N (no pushed_version from a push here)")
        print(f"submitting {kernel_id()} version {version}")
        cmd = ["competitions", "submit", COMPETITION, "-k", kernel_id()]
        cmd += ["-f", "submission.parquet", "-v", str(version), "-m", args.message]
        kaggle(*cmd)


if __name__ == "__main__":
    main()
