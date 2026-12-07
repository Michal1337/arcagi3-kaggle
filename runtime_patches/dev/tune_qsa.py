"""Tune the qsa-kv-int read's configs on the GPU that serves - the table of the qsa-tables patch
(VLLM_ARC3_QSA_TABLES). The Kaggle probe runs it before vLLM starts (build_notebook.py --tune-qsa).

Adapted from the L4 probe's intkv_bench.py (itself from runtime_patches/dev/tune_intkv.py) for our serving: one GPU
(TP1: 24 query heads, 2 KV heads), the int config's 2,304-token attention pages (vLLM's hybrid planner, Eden/Kaggle
logs), 2048 selected tokens per row (QSA's top-k: the read does not grow with the context). Cases:
  int56 (K5/V6 rotated, the 12 main QSA layers): decode verify rows of 2-24 games x 4 (MTP3), prefill chunks;
  int74 (K7/V4 rotated, the MTP draft layer): 1 row per game per draft step, prefill chunks.
Per case: the built-in config (qsa-kv-int's table, measured on the RTX PRO 6000 Max-Q at 300 W) and a two-stage
sweep - (block_n, warps, splits, compact) at 1 stage, then 2 / 3 stages for the best three. Every swept config's
output is compared with the built-in's (same cache): one off by more than 2% of the output's scale (or NaN, or
failing to compile) is dropped. CUDA-graph timing (10 calls per replay). A case's table row is its fastest valid
config when it beats the built-in by more than 1%, else the built-in's own.

    python tune_qsa.py OUT.json [--kinds int56,int74] [--phase decode|prefill|all] [--max-seconds S] [--quick]
    python tune_qsa.py --tables TABLES.json OUT.json [OUT.json ...]      (merge -> the VLLM_ARC3_QSA_TABLES file)

Needs a runtime with our qsa-kv-nvfp4 + qsa-kv-int + qsa-tables patches (the table hook routes each config).
OUT.json is rewritten after every case, so a run cut short keeps what it finished.
"""

import itertools
import json
import os
import sys
import time

QUICK = "--quick" in sys.argv
HQ, HKV, D, TOPK, CTX = 24, 2, 256, 2048, 16384
PAGE = int(os.environ.get("PAGE_INT", "2304"))
FORMATS = {"int56": (5, 6, True), "int74": (7, 4, True)}
# decode rows (games x rows per game) per kind; prefill chunks for both
DECODE = {
    "int56": ([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], 4),
    "int74": ([2, 4, 8, 12, 16, 22, 24], 1),
}
PREFILL_ROWS = [256, 1024, 2048]
TOL = 0.02
GAIN = 0.01


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def merge_tables(out_path, shard_paths):
    """{"int_k5v6" | "int_k7v4": {phase: [[max_bp, block_n, warps, splits, stages, compact], ...]}} from the cases
    (bp = rows x KV heads, the kernel's base_programs)."""
    tables, report = {}, []
    for p in shard_paths:
        with open(p) as f:
            res = json.load(f)
        for e in res["rows"]:
            phase = "prefill" if e["prefill"] else "decode"
            for kind in FORMATS:
                if f"{kind}_default_us" not in e:
                    continue
                default_us, default_cfg = e[f"{kind}_default_us"], e[f"{kind}_default_cfg"]
                best = e.get(f"{kind}_best") or []
                use = best[0][1:] if best and best[0][0] < default_us * (1 - GAIN) else default_cfg
                key = f"int_k{FORMATS[kind][0]}v{FORMATS[kind][1]}"
                tables.setdefault(key, {}).setdefault(phase, []).append([e["rows"] * HKV, *use])
                gain = f"{100 * (1 - best[0][0] / default_us):+.1f}%" if best else "-"
                report.append(
                    f"{kind} {phase:7s} rows {e['rows']:5d}: built-in {default_us} us {default_cfg} -> "
                    f"{use} ({best[0][0] if best else '-'} us, {gain})"
                )
    for kind in tables.values():
        for phase in kind:
            kind[phase].sort(key=lambda r: r[0])
    with open(out_path, "w") as f:
        json.dump(tables, f, indent=1)
    print("\n".join(report))
    print(
        f"QSA_TABLES written: {out_path} "
        + json.dumps({k: {p: len(v) for p, v in t.items()} for k, t in tables.items()}),
        flush=True,
    )


if "--tables" in sys.argv:
    i = sys.argv.index("--tables")
    merge_tables(sys.argv[i + 1], [a for a in sys.argv[i + 2 :] if not a.startswith("--")])
    sys.exit(0)

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

OUT = sys.argv[1]
KINDS = arg("--kinds", "int56,int74").split(",")
PHASE = arg("--phase", "all")
DEADLINE = time.time() + float(arg("--max-seconds", 1e9))
dev = "cuda"
if QUICK:
    DECODE = {"int56": ([4, 22], 4), "int74": ([22], 1)}
    PREFILL_ROWS = [2048]
if not hasattr(ops, "_arc3_qsa_table"):
    sys.exit(
        "tune_qsa.py: the runtime has no qsa-tables hook (runtime_patches: qsa-kv-nvfp4,qsa-kv-int,qsa-tables)"
    )


def gt(fn, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * 10)


def setup(rows, prefill, per_req):
    R = 1 if prefill else max(1, rows // per_req)
    ppr = (CTX + PAGE - 1) // PAGE
    nblocks = R * ppr + 4
    bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
    pos = torch.arange(CTX, device=dev)
    slots = torch.stack([bt[r, pos // PAGE].long() * PAGE + pos % PAGE for r in range(R)])
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        idx[i, :TOPK] = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values.to(torch.int32)
        idx[i, TOPK] = TOPK
    t2r = (torch.arange(rows, device=dev, dtype=torch.int32) // max(1, rows // R)).clamp(max=R - 1)
    q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    return R, nblocks, bt, slots, idx, t2r, q, gate, K, V


def force(kind, cfg):
    """Route the next calls to cfg through the qsa-tables hook (None = the built-in choice)."""
    key = f"int_k{FORMATS[kind][0]}v{FORMATS[kind][1]}"
    ops._ARC3_QSA_TABLES = (
        {} if cfg is None else {key: {"decode": [[1 << 30, *cfg]], "prefill": [[1 << 30, *cfg]]}}
    )
    os.environ.pop("ARC3_INTKV_CFG", None)


def sweep(kind, run, out, configs, ref):
    """[(us, *cfg)] fastest first; a config whose output differs from ref (or fails) is dropped."""
    timed = []
    scale = ref.float().abs().max().item() or 1.0
    for cfg in configs:
        if time.time() > DEADLINE:
            break
        force(kind, cfg)
        try:
            out.zero_()
            run()
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs().max().item()
            if not diff <= TOL * scale:  # (NaN fails too)
                BAD.append([kind, list(cfg), round(diff / scale, 4)])
                continue
            timed.append((gt(run), *cfg))
        except Exception as e:  # noqa: BLE001 (shared memory, registers)
            BAD.append([kind, list(cfg), repr(e)[:80]])
    force(kind, None)
    timed.sort()
    return timed


def builtin_cfg(rows, prefill):
    """qsa-kv-int's own choice (its RTX PRO 6000 table) - the reference and the fallback row."""
    bp = rows * HKV
    if not prefill and bp <= 128:
        return [32, 4, 8, 1, 0]
    if not prefill and bp <= 192:
        return [64, 4, 8, 1, 0]
    if not prefill and bp <= 512:
        return [32, 2, 4, 2, 1]
    return [32, 4, 1 if bp >= 1024 else 2 if bp >= 256 else 4, 1, 0]


def tune_case(kind, rows, prefill, per_req):
    """One case: the built-in config's time, the sweep, the print; the entry for OUT.json."""
    kb, vb, rot = FORMATS[kind]
    R, nblocks, bt, slots, idx, t2r, q, gate, K, V = setup(rows, prefill, per_req)
    out = torch.empty_like(q)
    C = ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb)
    cache = torch.zeros(nblocks, HKV, PAGE, C, dtype=torch.uint8, device=dev)
    for r in range(R):
        ops.qsa_write_cache_int(K[r], V[r], cache, slots[r], 1.0, 1.0, kb, vb, rot)

    def run():
        return ops.qsa_sparse_paged_attention_int(
            q, cache, idx, bt, t2r, prefill, out, 1.0, 1.0, kb, vb, rot, output_gate=gate
        )

    force(kind, None)
    run()
    ref = out.clone()
    entry = {"kind": kind, "rows": rows, "prefill": prefill, "requests": R}
    entry[kind + "_default_us"] = round(gt(run), 1)
    entry[kind + "_default_cfg"] = builtin_cfg(rows, prefill)
    splits = (1, 2, 4) if prefill else (1, 2, 4, 8, 16, 32)
    grid = [
        (bn, w, s, 1, c)
        for bn, w, s, c in itertools.product((16, 32, 64), (2, 4, 8), splits, (0, 1))
    ]
    if QUICK:
        grid = [
            (bn, w, s, 1, c) for bn, w, s, c in itertools.product((32, 64), (4,), (4, 8), (0, 1))
        ]
    best = sweep(kind, run, out, grid, ref)
    stage2 = [(bn, w, s, st, c) for _, bn, w, s, _, c in best[:3] for st in (2, 3)]
    best = sorted(best + sweep(kind, run, out, stage2, ref))
    entry[kind + "_best"] = [[round(t, 1), *c] for t, *c in best[:5]]
    b = entry[kind + "_best"][0] if entry[kind + "_best"] else ["-"]
    gain = (
        f"{100 * (1 - b[0] / entry[kind + '_default_us']):+.1f}%" if entry[kind + "_best"] else "-"
    )
    print(
        f"{kind} rows {rows:5d}{' prefill' if prefill else ''} ({R} req): built-in "
        f"{entry[kind + '_default_us']} us {entry[kind + '_default_cfg']} | best {b} ({gain})",
        flush=True,
    )
    return entry


BAD = []


def main():
    torch.manual_seed(0)
    os.environ.pop("VLLM_ARC3_QSA_TABLES", None)
    cap = torch.cuda.get_device_capability()
    res = {
        "gpu": torch.cuda.get_device_name(),
        "capability": list(cap),
        "sms": torch.cuda.get_device_properties(0).multi_processor_count,
        "page": PAGE,
        "geometry": {"HQ": HQ, "HKV": HKV, "D": D, "TOPK": TOPK, "CTX": CTX},
        "kinds": KINDS,
        "phase": PHASE,
        "rows": [],
    }
    print(
        f"{res['gpu']} sm_{cap[0]}{cap[1]} {res['sms']} SMs; kinds {KINDS} phase {PHASE}",
        flush=True,
    )
    cases = []  # (decode first, both kinds: if the time cap cuts the run, prefill keeps its built-in configs)
    if PHASE in ("all", "decode"):
        for kind in KINDS:
            games, per_req = DECODE[kind]
            cases += [(kind, n * per_req, False, per_req) for n in games]
    if PHASE in ("all", "prefill"):
        cases += [(kind, r, True, 1) for kind in KINDS for r in PREFILL_ROWS]
    for kind, rows, prefill, per_req in cases:
        if time.time() > DEADLINE:
            print(
                f"time cap: {kind} rows {rows}{' prefill' if prefill else ''} and later cases not run",
                flush=True,
            )
            break
        entry = tune_case(kind, rows, prefill, per_req)
        res["rows"].append(entry)
        res["rejected"] = BAD
        with open(OUT, "w") as f:
            json.dump(res, f, indent=1)
        torch.cuda.empty_cache()
    print(f"rejected configs: {len(BAD)}", flush=True)
    print("TUNE_QSA_DONE", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s", flush=True)
