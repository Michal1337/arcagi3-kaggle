"""Serving throughput under the real harness, measured the way the Kaggle sweep measures it
(scripts/build_notebook.py --sweep), so the numbers compare one to one with Kaggle's.

The 25 public games in the competition gateway's order, SLOTS at a time, each from its start, for
MINUTES; then the server log's stats lines of that window (the first WARM samples, ~10 s each, left
out: the games' first turns) are averaged. Needs a running server (cluster/lord_serve.sh) and its log.

    uv run python scripts/bench_harness.py --llm-url http://127.0.0.1:18123 \
        --server-log runs/logs/vllm_maxq.log --name maxq_base [--minutes 25]
An A/B screen (the default, 8 min) runs against a control of the same length on the same GPU or
with the GPUs swapped: the cards differ by a few percent under the 300 W cap.

Each game gets the whole window, so all SLOTS stay busy (like the first 25 minutes of a full run).
Kaggle reference (RTX PRO 6000 Server Edition, the submission's config, v4.2 harness): the first 25
minutes of the eval runs a / b (2026-10-02): generation 897.3 / 892.9 tok/s, prompt ~2,400 tok/s,
running 13.75 of 14, prefix hits ~91.5%, MTP acceptance 2.74 tokens per step. (The Kaggle sweeps'
858-887 tok/s at 12.3 running are low: their scheduler gave 25 games 14-minute shares in a 25-minute
window, so 3 slots idled in the second half.)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the competition gateway's game order (the Kaggle sweeps played them in this order)
GATEWAY_ORDER = (
    "cd82,g50t,r11l,lf52,bp35,m0r0,re86,wa30,ar25,sk48,tn36,ka59,sb26,tr87,cn04,sp80,su15,s5i5,"
    "vc33,ft09,ls20,dc22,lp85,sc25,tu93"
)
R_STATS = re.compile(
    r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
    r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%, "
    r"Prefix cache hit rate: ([\d.]+)%"
)
R_ACC = re.compile(r"Mean acceptance length: ([\d.]+)")
KAGGLE_GEN_TPS = 895.1  # the first 25 minutes of the Kaggle eval runs a / b (13.75 running)


def gpu_info() -> str:
    if not shutil.which("nvidia-smi"):
        return ""
    q = "name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.mem"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""


def dmon_means(path: Path, skip_s: int) -> tuple[float, float]:
    head, rows = None, []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("# gpu"):
            head = line[1:].split()
        elif head and line.strip() and not line.startswith("#"):
            rows.append(line.split())
    rows = rows[skip_s // 5 :]

    def col(c: str) -> float:
        vals = [
            float(r[head.index(c)]) for r in rows if head and c in head and r[head.index(c)] != "-"
        ]
        return round(st.mean(vals), 1) if vals else float("nan")

    return col("sm"), col("mem")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm-url", default="http://127.0.0.1:18123")
    p.add_argument("--server-log", required=True, help="the running server's log (its stats lines)")
    # 8 = a screen: 3 min warm-up + 5 measured, within ~1.5% of the 10-min mean (2026-10-04,
    # two servers); 25 = the Kaggle sweep's window, for numbers compared with Kaggle's
    p.add_argument("--minutes", type=float, default=8)
    p.add_argument("--slots", type=int, default=14, help="games played at once")
    p.add_argument("--warm", type=int, default=18, help="stats samples left out at the start")
    p.add_argument("--name", default=f"bench-{time.strftime('%m%d-%H%M')}")
    p.add_argument("--gpu", default="0", help="the server's GPU (nvidia-smi dmon -i): other GPUs stay out")
    a = p.parse_args()

    log = Path(a.server_log)
    offset = log.stat().st_size
    window = int(a.minutes * 60)
    out = ROOT / "runs" / "logs"
    out.mkdir(parents=True, exist_ok=True)
    dmon_path = out / f"dmon_{a.name}.txt"
    dmon = None
    if shutil.which("nvidia-smi"):
        with open(dmon_path, "w") as f:
            dmon = subprocess.Popen(
                ["nvidia-smi", "dmon", "-i", a.gpu, "-s", "um", "-d", "5"], stdout=f, stderr=subprocess.DEVNULL
            )
    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_agent.py"), "--llm-url", a.llm_url,
        "--model", "qwen38", "--games", GATEWAY_ORDER, "--concurrency", str(a.slots),
        "--max-seconds", str(window), "--vision-scale", "15", "--context-tokens", "110000",
        "--temperature", "0.6", "--name", a.name,
    ]  # fmt: skip
    t0 = time.time()
    with open(out / f"agent_{a.name}.out", "w") as f:
        agent = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            agent.wait(timeout=window + 30)
        except (
            subprocess.TimeoutExpired
        ):  # (games that started late still play: the window is over)
            agent.terminate()
            try:
                agent.wait(timeout=60)
            except subprocess.TimeoutExpired:
                agent.kill()
    if dmon:
        dmon.terminate()
    with open(log, "rb") as f:
        f.seek(offset)
        seg = f.read().decode("utf-8", "replace")
    rows = [tuple(map(float, m.groups())) for m in R_STATS.finditer(seg)][a.warm :]
    acc = [float(x) for x in R_ACC.findall(seg)][a.warm :]

    def mean(i: int) -> float:
        return round(st.mean(r[i] for r in rows), 2) if rows else float("nan")

    sm, mem = dmon_means(dmon_path, a.warm * 10) if dmon else (float("nan"), float("nan"))
    res = {
        "name": a.name,
        "gpu": gpu_info(),
        "minutes": a.minutes,
        "slots": a.slots,
        "gen_tps": mean(1),
        "prompt_tps": mean(0),
        "running": mean(2),
        "waiting": mean(3),
        "kv_pct": mean(4),
        "prefix_hit_pct": rows[-1][5] if rows else None,
        "acceptance": round(st.mean(acc), 3) if acc else None,
        "sm_pct": sm,
        "mem_bw_pct": mem,
        "samples": len(rows),
        "play_s": round(time.time() - t0),
        # every ~10 s sample after the warm-up: noise vs window length, shorter re-reads
        "series": {"prompt": [r[0] for r in rows], "gen": [r[1] for r in rows],
                   "running": [r[2] for r in rows], "acceptance": acc},
    }
    (out / f"server_{a.name}.log").write_text(seg)  # the window of the server log, kept
    print("BENCH", json.dumps({k: v for k, v in res.items() if k != "series"}))
    if rows:
        print(
            f"generation {res['gen_tps']} tok/s = {res['gen_tps'] / KAGGLE_GEN_TPS:.0%} of Kaggle's "
            f"base ({KAGGLE_GEN_TPS} tok/s, the same config and workload)"
            + ("" if a.minutes >= 25 else "; a short window reads high (the games' early, "
               "shorter contexts): compare it with a control of the same length, not with Kaggle")
        )
    else:
        print("no stats lines in the server log window (is it the running server's log?)")
    (out / f"bench_{a.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
