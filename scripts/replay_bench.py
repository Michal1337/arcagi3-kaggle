"""Deterministic decode-throughput benchmark: a fixed snapshot of real ARC requests replayed at once.

The 8-min game benchmark (scripts/bench_harness.py) varies by ~5% run to run: the games play out
differently every time (T=0.6), so the context lengths, the prefill mix and the MTP acceptance move.
Here the workload is fixed: 14 recorded requests (real prompts and images, recorded through
record_proxy.py at the same point of the games), sent together with the agents' sampling params, a
fixed seed each, a fixed max_tokens and ignore_eos - every round the same 14 sequences decode the same
number of tokens. Decode tok/s = the slope of vllm:generation_tokens_total over the window in which all
14 are running and no prompt tokens are being processed (from /metrics, polled every 0.2 s).

    python3.12 replay_bench.py snapshot --requests requests/ --out snap.json [--at 360 --slots 14]
    python3.12 replay_bench.py run --url http://127.0.0.1:18123 --snap snap.json --name ctl_g0 \
        [--max-tokens 3072 --rounds 5]
    python3.12 replay_bench.py compare results/a.json results/b.json
Round 0 is a warm-up (prefix cache, lazy compiles) and is not counted.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import statistics as st
import time
from pathlib import Path

import aiohttp

DIR = Path(__file__).resolve().parents[1] / "runs" / "replay"
R_METRIC = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")


def conversation_key(body: dict) -> str:
    """The game: its first two messages (system prompt + the game's first observation)."""
    head = json.dumps(body["messages"][:2], sort_keys=True)[:20000]
    return hashlib.sha1(head.encode()).hexdigest()[:12]


def cmd_snapshot(a: argparse.Namespace) -> None:
    recs = []
    for f in sorted(Path(a.requests).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == 200:
            r["file"] = f.name
            recs.append(r)
    t_start = min(r["t0"] for r in recs)
    latest: dict[str, dict] = {}
    for r in recs:  # the latest request of each game that started before t_start + at
        if r["t0"] - t_start <= a.at:
            latest[conversation_key(r["body"])] = r
    picked = sorted(latest.values(), key=lambda r: -r["t0"])[: a.slots]
    if len(picked) < a.slots:
        raise SystemExit(f"only {len(picked)} games before {a.at} s")
    snap = []
    for r in sorted(picked, key=lambda r: r["file"]):
        u = r.get("usage") or {}
        snap.append({"file": r["file"], "t": round(r["t0"] - t_start, 1), "body": r["body"],
                     "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")})
    Path(a.out).write_text(json.dumps(snap))
    pt = [s["prompt_tokens"] or 0 for s in snap]
    ct = [s["completion_tokens"] or 0 for s in snap]
    print(f"{len(snap)} requests from {len(recs)} recorded; prompt tokens min/median/max "
          f"{min(pt)}/{int(st.median(pt))}/{max(pt)} (sum {sum(pt)}); recorded replies median "
          f"{int(st.median(ct))} tokens (min {min(ct)})")


async def scrape(session: aiohttp.ClientSession, url: str) -> dict[str, float]:
    async with session.get(url + "/metrics") as r:
        text = await r.text()
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = R_METRIC.match(line.strip())
        if m:
            key = m.group(1) + (m.group(2) or "")
            out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


def pick(metrics: dict[str, float], name: str) -> float:
    """Sum over all label sets of one metric name."""
    return sum(v for k, v in metrics.items() if k == name or k.startswith(name + "{"))


async def one_round(a: argparse.Namespace, snap: list[dict], rnd: int) -> dict:
    stop = asyncio.Event()
    samples: list[tuple[float, dict]] = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:

        async def poll() -> None:
            while not stop.is_set():
                samples.append((time.perf_counter(), await scrape(session, a.url)))
                await asyncio.sleep(0.2)

        async def send(i: int, s: dict) -> dict:
            body = dict(s["body"])
            body.update(max_tokens=a.max_tokens, ignore_eos=True, seed=1000 + i)
            async with session.post(a.url + "/v1/chat/completions", json=body) as r:
                data = await r.json()
            ch = data["choices"][0]
            msg = ch["message"]
            text = (msg.get("reasoning_content") or msg.get("reasoning") or "") + "\x00" + (msg.get("content") or "")
            return {"usage": data.get("usage"), "finish": ch.get("finish_reason"),
                    "sha": hashlib.sha1(text.encode()).hexdigest()[:16], "head": text[:200]}

        poller = asyncio.create_task(poll())
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(send(i, s) for i, s in enumerate(snap)))
        t1 = time.perf_counter()
        stop.set()
        await poller

    n = len(snap)
    run_name = "vllm:num_requests_running"
    gen_name = "vllm:generation_tokens_total"
    prompt_name = "vllm:prompt_tokens_total"
    # the steady window: all n running, prompt counter flat from here on
    steady = [i for i, (_, m) in enumerate(samples) if pick(m, run_name) >= n]
    prompt_final = pick(samples[-1][1], prompt_name)
    steady = [i for i in steady if pick(samples[i][1], prompt_name) >= prompt_final]
    res = {"round": rnd, "wall_s": round(t1 - t0, 2), "outputs": outs}
    if len(steady) >= 10:
        i0, i1 = steady[2], steady[-2]  # trim the edges
        (ta, ma), (tb, mb) = samples[i0], samples[i1]
        res["window_s"] = round(tb - ta, 2)
        res["decode_tps"] = round((pick(mb, gen_name) - pick(ma, gen_name)) / (tb - ta), 2)
        spec = {}  # counters only (the *_created series are timestamps)
        for k in mb:
            if k.startswith("vllm:spec_decode") and k.split("{")[0].endswith("_total"):
                spec[k] = mb[k] - ma.get(k, 0.0)
        drafts = sum(v for k, v in spec.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
        acc = sum(v for k, v in spec.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
        if drafts:
            res["acceptance_len"] = round(1 + acc / drafts, 4)
            pos = sorted((k, v) for k, v in spec.items() if "per_pos" in k)
            res["per_pos"] = [round(v / drafts, 4) for _, v in pos]
            # the decode step (n sequences x acceptance_len tokens each): what kernel patches
            # change, free of the acceptance's round-to-round variation
            res["step_ms"] = round(1000 * n * res["acceptance_len"] / res["decode_tps"], 3)
    else:
        res["decode_tps"] = None
        res["note"] = f"no steady window ({len(steady)} samples with all {n} running, prefill done)"
    return res


def cmd_run(a: argparse.Namespace) -> None:
    snap = json.loads(Path(a.snap).read_text())
    rounds = []
    for rnd in range(a.rounds + 1):
        r = asyncio.run(one_round(a, snap, rnd))
        rounds.append(r)
        print(f"round {rnd}{' (warm-up)' if rnd == 0 else ''}: decode {r.get('decode_tps')} tok/s over "
              f"{r.get('window_s')} s, step {r.get('step_ms')} ms, acceptance {r.get('acceptance_len')} "
              f"{r.get('per_pos', '')}, "
              f"wall {r['wall_s']} s, finished early {sum(o['finish'] == 'stop' for o in r['outputs'])}",
              flush=True)
    meas = [r["decode_tps"] for r in rounds[1:] if r.get("decode_tps")]
    steps = [r["step_ms"] for r in rounds[1:] if r.get("step_ms")]
    shas = [[o["sha"] for o in r["outputs"]] for r in rounds]
    summary = {
        "name": a.name, "url": a.url, "snap": str(a.snap), "max_tokens": a.max_tokens,
        "step_ms_mean": round(st.mean(steps), 3) if steps else None,
        "step_ms_sd": round(st.stdev(steps), 3) if len(steps) > 1 else None,
        "step_ms": steps,
        "decode_tps_mean": round(st.mean(meas), 2) if meas else None,
        "decode_tps_sd": round(st.stdev(meas), 2) if len(meas) > 1 else None,
        "decode_tps": meas,
        "acceptance": [r.get("acceptance_len") for r in rounds[1:]],
        "outputs_same_every_round": all(s == shas[0] for s in shas),
        "rounds": rounds,
    }
    out = DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(summary, indent=1))
    print("REPLAY", json.dumps({k: v for k, v in summary.items() if k != "rounds"}))


def step_stats(r: dict) -> tuple[float, float, int]:
    s = r.get("step_ms") or [
        1000 * len(x["outputs"]) * x["acceptance_len"] / x["decode_tps"]
        for x in r["rounds"][1:] if x.get("decode_tps") and x.get("acceptance_len")
    ]
    return st.mean(s), (st.stdev(s) if len(s) > 1 else 0.0), len(s)


def cmd_compare(a: argparse.Namespace) -> None:
    """Step time (the patches' effect, acceptance-free) and its tok/s equivalent vs the first file."""
    res = [json.loads(Path(f).read_text()) for f in a.files]
    m0 = step_stats(res[0])[0]
    for r in res:
        m, sd, n = step_stats(r)
        acc = st.mean(x for x in r["acceptance"] if x)
        print(f"{r['name']:24s} step {m:7.3f} ms (sd {sd:.3f}, n {n}, se {sd / n ** 0.5:.3f})  "
              f"{(m0 / m - 1) * 100:+6.2f}% tok/s at equal acceptance  |  decode {r['decode_tps_mean']:8.2f} "
              f"tok/s, acceptance {acc:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--requests", default=str(DIR / "requests"))
    s.add_argument("--out", default=str(DIR / "snap.json"))
    s.add_argument("--at", type=float, default=360, help="seconds into the recording")
    s.add_argument("--slots", type=int, default=14)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--snap", default=str(DIR / "snap.json"))
    r.add_argument("--name", required=True)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--rounds", type=int, default=6)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = p.parse_args()
    {"snapshot": cmd_snapshot, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
