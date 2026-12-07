"""test_tools.py: self-test of the analysis tools on synthetic data (CPU, ~1 min) - run with the runtime's python:
    source prune_env.sh && py $PRUNE_DIR/test_tools.py
Builds, in a temp dir: two unpruned 8-row stats runs (+ start snapshots and per-minute snapshots) with a known cold block
(experts 0-199 of every layer get little mass) and one planted SPECIALIST (layer 3, expert 5: rare, but every pick is a
top-1 with weight > 0.4); 6 per-game files; a KL sweep result; two kl_probe outputs. Then runs masks.py (uniform, total,
guard on/off, --prev), compare.py, spikes.py, cv_games.py, allocate.py, kl_compare.py and checks what they must do."""
import json
import os
import random
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "tools")
L, E = 48, 512
fails = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fails.append(what)


def run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r


def make_stats(seed, rows=1e6, games_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    st = {}
    for layer in range(L):
        mass = torch.rand(E, generator=g, dtype=torch.float64) + 1.0
        mass[:200] *= 0.05  # the cold block
        mass = mass / mass.sum() * rows * games_scale
        cnt = mass * 10
        b = torch.zeros(8, E, dtype=torch.float64)
        b[0], b[1] = cnt, mass
        b[2, 0], b[2, 1] = 1000, rows * games_scale
        b[3] = cnt * 0.1
        b[4], b[5], b[6], b[7] = cnt * 0.5, cnt * 0.45, cnt * 0.04, cnt * 0.01
        if layer == 3:  # the specialist: colder than the cold block, but every pick is a top-1 with weight > 0.4
            b[:, 5] = 0
            b[0, 5], b[1, 5], b[3, 5], b[7, 5] = 200, 100, 200, 200
        st[f"language_model.model.layers.{layer}.mlp.experts"] = b
    return st


def save(path, stats, t=0.0):
    torch.save({"t": t, "stats": stats}, path)


d = tempfile.mkdtemp()
for k, seed in (("a", 1), ("b", 2)):
    full = make_stats(seed)
    save(f"{d}/run_{k}.pt", full, 100)
    save(f"{d}/run_{k}.start.pt", {n: b * 0.01 for n, b in full.items()}, 1)
    os.makedirs(f"{d}/run_{k}.pt.snaps")
    for m in range(6):
        save(f"{d}/run_{k}.pt.snaps/{1000 + 60 * m}.pt", {n: b * (m + 1) / 6 for n, b in full.items()}, 1000 + 60 * m)
os.makedirs(f"{d}/games")
for gi in range(6):
    save(f"{d}/games/game_g{gi}.pt", make_stats(10 + gi, rows=1e5), 0)
runs = [f"{d}/run_a", f"{d}/run_b"]

# masks.py: uniform 64, guard on -> the specialist (layer 3 expert 5) is protected; default (guard off) -> it is pruned
r = run(f"{T}/masks.py", "--stats", *runs, "--uniform", "64", "--out", f"{d}/u64.json", "--json-report", f"{d}/u64.rep",
        "--guard-top1-share", "0.3", "--guard-strong-share", "0.1", "--save-guard", f"{d}/guard.json")
m = json.load(open(f"{d}/u64.json"))
check(r.returncode == 0 and all(len(v) == 64 for v in m.values()), "masks.py --uniform 64: 64 per layer")
check(5 not in m["3"], "masks.py guard keeps the planted specialist (layer 3, expert 5)")
check(5 in json.load(open(f"{d}/guard.json"))["3"], "masks.py --save-guard writes the specialist")
check(all(e < 200 for v in m.values() for e in v), "masks.py takes the cold block first")
rep = json.load(open(f"{d}/u64.rep"))
check(rep["guard"]["kept_by_guard"] >= 1 and "cross_run" in rep, "masks.py report: guard effect + cross-run")
r = run(f"{T}/masks.py", "--stats", *runs, "--uniform", "64", "--out", f"{d}/u64_noguard.json")
check(5 in json.load(open(f"{d}/u64_noguard.json"))["3"], "masks.py default (no guard) prunes the specialist")
# total with buckets: multiples of 32, the requested total, keep-min respected
r = run(f"{T}/masks.py", "--stats", *runs, "--total", "4096", "--bucket", "32", "--out", f"{d}/t4096.json",
        "--games", f"{d}/games", "--game-min-rows", "1000")
m = json.load(open(f"{d}/t4096.json"))
ks = [len(v) for v in m.values()]
check(r.returncode == 0 and sum(ks) == 4096 and all(k % 32 == 0 and k <= E - 128 for k in ks),
      f"masks.py --total 4096: sum {sum(ks)}, bucketed, keep-min ({sorted(set(ks))})")
# --prev: stats of the pruned model (columns = kept experts, ascending original id) -> mapped back, prev kept
prev = json.load(open(f"{d}/u64.json"))
pr = {}
for name, b in make_stats(3).items():
    layer = int(name.split("layers.")[1].split(".")[0])
    kept = [e for e in range(E) if e not in set(prev[str(layer)])]
    pr[name] = b[:, kept]
save(f"{d}/pruned.pt", pr, 0)
r = run(f"{T}/masks.py", "--stats", f"{d}/pruned", "--prev", f"{d}/u64.json", "--uniform", "32", "--out", f"{d}/step2.json")
m2 = json.load(open(f"{d}/step2.json"))
check(r.returncode == 0 and all(len(m2[k]) == 96 and set(prev[k]) <= set(m2[k]) for k in m2),
      "masks.py --prev: +32 per layer on top of the previous 64, ids mapped back")
# compare.py
check(run(f"{T}/compare.py", "masks", f"{d}/u64.json", f"{d}/u64_noguard.json").returncode == 0, "compare.py masks")
check(run(f"{T}/compare.py", "cut", f"{d}/u64.json", *runs).returncode == 0, "compare.py cut")
check(run(f"{T}/compare.py", "criteria", *runs, "--k", "64").returncode == 0, "compare.py criteria")
# spikes.py
r = run(f"{T}/spikes.py", f"{d}/run_a.pt.snaps", "--start", f"{d}/run_a.start.pt", "--min-rows", "1000",
        "--out", f"{d}/spikes.json")
check(r.returncode == 0 and os.path.exists(f"{d}/spikes.json") or "0 spiky" in r.stdout, "spikes.py runs")
# cv_games.py
r = run(f"{T}/cv_games.py", "--games", f"{d}/games", "--folds", "3", "--repeats", "2", "--uniform", "64,128",
        "--totals", "4096", "--min-rows", "1000", "--json", f"{d}/cv.json")
cv = json.load(open(f"{d}/cv.json")) if r.returncode == 0 else {}
check(r.returncode == 0 and "uniform 64" in cv["results"] and cv["results"]["uniform 128"]["held_out"] >
      cv["results"]["uniform 64"]["held_out"], "cv_games.py: held-out cut grows with K")
# allocate.py: layers 0-23 sensitive (steep), 24-47 flat -> more experts go to 24-47
sweep = {"floor": [{"kl_t1": 0.1}], "results": []}
for layer in range(L):
    for k in (64, 128):
        slope = 0.002 if layer < 24 else 0.0002
        sweep["results"].append({"name": f"L{layer}_K{k}", "layers": [layer], "k": k, "kl_t1": 0.1 + slope * k / 64})
json.dump(sweep, open(f"{d}/sweep.json", "w"))
r = run(f"{T}/allocate.py", "--sweep", f"{d}/sweep.json", "--stats", *runs, "--total", "4096", "--out", f"{d}/alloc.json")
al = json.load(open(f"{d}/alloc.json")) if r.returncode == 0 else {}
check(r.returncode == 0 and sum(len(al[str(i)]) for i in range(24, 48)) > sum(len(al[str(i)]) for i in range(24)),
      "allocate.py: the flat layers take more experts")
# kl_compare.py: identical -> KL 0, perturbed -> KL > 0
rng = random.Random(0)
rows = []
for f in range(10):
    pos = []
    for _ in range(50):
        ids = rng.sample(range(1000), 20)
        lps = sorted((rng.uniform(-8, -0.1) for _ in ids), reverse=True)
        pos.append([ids[0], lps[0], ids, [round(x, 5) for x in lps]])
    rows.append({"file": f"r{f}", "positions": pos})
open(f"{d}/A.jsonl", "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
pert = [{"file": x["file"], "positions": [[p[0], p[1] - 0.1, p[2], [v + rng.uniform(-0.5, 0.5) for v in p[3]]]
                                          for p in x["positions"]]} for x in rows]
open(f"{d}/B.jsonl", "w").write("\n".join(json.dumps(x) for x in pert) + "\n")
r = run(f"{T}/kl_compare.py", f"{d}/A.jsonl", f"{d}/A.jsonl", "--json", f"{d}/aa.json")
r2 = run(f"{T}/kl_compare.py", f"{d}/A.jsonl", f"{d}/B.jsonl", "--json", f"{d}/ab.json")
aa, ab = json.load(open(f"{d}/aa.json")), json.load(open(f"{d}/ab.json"))
check(abs(aa["kl_t1"]) < 1e-9 and aa["top1"] == 1.0 and ab["kl_t1"] > 0 and ab["kl_t1_se"] > 0,
      f"kl_compare.py: identical KL {aa['kl_t1']:.2g}, perturbed {ab['kl_t1']:.4f} +- {ab['kl_t1_se']:.4f}")
print(f"{'PASS' if not fails else 'FAIL'} ({len(fails)} failed) - data in {d}")
