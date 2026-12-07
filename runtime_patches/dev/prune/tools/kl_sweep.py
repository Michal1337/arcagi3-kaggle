"""kl_sweep.py: per-layer pruning sensitivity - the teacher-forced KL of masking each layer's coldest experts, on one
probe server whose mask is switched live (the dev-expert-mask-live runtime patch; jobs/kl_sweep.sh starts it).

    python3 kl_sweep.py --url http://127.0.0.1:PORT --mask-file LIVE.json --requests REQDIR [REQDIR ...]
                        --stats RUN [RUN ...] --out DIR [--layers 0-47] [--ks 128] [--max 20] [--floor-passes 2]
                        [--guard-top1-share 0] [--guard-strong-share 0] [--games GAMEDIR] [--plan PLAN.json]

Candidates per layer: masks.py's order (coldest by router mass; the specialist guard, off by default) from the
unpruned RUNs (and GAMEDIR's per-game stats for the guard). Passes, in order: --floor-passes base passes (empty mask; the first is the
reference, the others give the base-vs-base floor), then one pass per (layer, K) with only that layer masked (K of its
candidates), or the configurations of --plan ({"name": {"layer": [ids]}, ...}: e.g. allocate.py's masks, to measure
them whole). Each pass: write the mask to LIVE.json, wait for LIVE.json.applied (the server rewrites its router biases in
place), run kl_probe.py on --max recorded requests, compare to the reference (kl_compare.py) -> DIR/sweep.json
({"floor": [...], "results": [{"name", "layers", "k", "kl_t1", "kl_t1_se", ...}]}), updated after every pass; a rerun
skips the passes already in it. Pass time ~ --max x a few seconds (sequential teacher-forced requests): 48 layers at one K
with --max 20 is ~1 h; split the layers over GPUs with --layers (one server each) and merge with allocate.py."""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import masks as M  # noqa: E402
import rstats as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_layers(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def set_mask(path, mask, timeout=120):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({str(k): v for k, v in mask.items()}, f)
    os.replace(tmp, path)
    mt = os.stat(path).st_mtime_ns
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if open(path + ".applied").read().split()[0] == str(mt):
                return
        except (OSError, IndexError):
            pass
        time.sleep(0.3)
    raise TimeoutError(f"{path}.applied did not reach {mt}: is the server running dev-expert-mask-live on {path}?")


def probe(url, reqdirs, out, n):
    if os.path.exists(out):
        os.remove(out)
    for d in reqdirs:  # (kl_probe takes one folder: the first with records; --max caps the count)
        subprocess.run([sys.executable, os.path.join(HERE, "kl_probe.py"), url, out, "--requests", d, "--max", str(n)],
                       check=True, stdout=subprocess.DEVNULL)
        break


def compare(ref, cur, js):
    subprocess.run([sys.executable, os.path.join(HERE, "kl_compare.py"), ref, cur, "--json", js], check=True,
                   stdout=subprocess.DEVNULL)
    return json.load(open(js))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--mask-file", required=True)
    p.add_argument("--requests", nargs="+", required=True)
    p.add_argument("--stats", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", default="0-47")
    p.add_argument("--ks", default="128")
    p.add_argument("--max", type=int, default=20)
    p.add_argument("--floor-passes", type=int, default=2)
    M.add_guard_args(p)
    p.add_argument("--games")
    p.add_argument("--plan")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sweep_path = os.path.join(a.out, "sweep.json")
    sweep = json.load(open(sweep_path)) if os.path.exists(sweep_path) else {"floor": [], "results": []}
    done = {r["name"] for r in sweep["results"]}

    stats = R.pool([R.load_run(s) for s in a.stats])
    guard = M.guard_of(stats, a)
    if a.games:
        import glob
        for f in glob.glob(os.path.join(a.games, "game_*.pt")):
            for i, ids in M.guard_of(R.split_layers(R.load_file(f)["stats"])[0], a).items():
                guard.setdefault(i, set()).update(ids)
    cands = M.candidates(stats, {}, "mass")
    cands = {i: [e for e in c if e not in guard.get(i, set())] for i, c in cands.items()}
    if a.plan:
        configs = [(name, sorted(int(k) for k in m), None, {int(k): v for k, v in m.items()})
                   for name, m in json.load(open(a.plan)).items()]
    else:
        configs = [(f"L{layer}_K{k}", [layer], k, {layer: cands[layer][:k]})
                   for k in [int(v) for v in a.ks.split(",")] for layer in parse_layers(a.layers)]

    ref = os.path.join(a.out, "base0.jsonl")
    for b in range(a.floor_passes):
        out = os.path.join(a.out, f"base{b}.jsonl")
        if os.path.exists(out) and (b == 0 or any(f.get("pass") == b for f in sweep["floor"])):
            continue
        set_mask(a.mask_file, {})
        probe(a.url, a.requests, out, a.max)
        if b > 0:
            r = compare(ref, out, os.path.join(a.out, f"base{b}.cmp.json"))
            sweep["floor"].append({"pass": b, **r})
            json.dump(sweep, open(sweep_path, "w"), indent=1)
            print(f"floor pass {b}: KL(T=1) {r['kl_t1']:.5f} +- {r['kl_t1_se']:.5f}", flush=True)
    for name, layers, k, mask in configs:
        if name in done:
            continue
        t0 = time.time()
        set_mask(a.mask_file, mask)
        out = os.path.join(a.out, f"{name}.jsonl")
        probe(a.url, a.requests, out, a.max)
        r = compare(ref, out, os.path.join(a.out, f"{name}.cmp.json"))
        share = R.summarize_share(R.mass_share({i: stats[i] for i in layers if i in stats}, mask))
        sweep["results"].append({"name": name, "layers": layers, "k": k, "mass_share": share[1], **r,
                                 "seconds": round(time.time() - t0)})
        json.dump(sweep, open(sweep_path, "w"), indent=1)
        print(f"{name}: KL(T=1) {r['kl_t1']:.5f} +- {r['kl_t1_se']:.5f}, top-1 {r['top1']:.4f}, mass cut "
              f"{100 * share[1]:.3f}% ({time.time() - t0:.0f} s)", flush=True)
    set_mask(a.mask_file, {})
    print(f"done: {sweep_path}")


if __name__ == "__main__":
    main()
