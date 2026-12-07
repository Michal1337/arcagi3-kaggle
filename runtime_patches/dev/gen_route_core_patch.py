"""gen_route_core_patch.py APPLY_PY: the route-core patch - batch-aware expert routing for decode-size batches. The MoE
is weight-read bound, so its cost follows the number of distinct experts a step loads (~243 per layer at 84-100 rows,
top-10 of 480). With VLLM_ARC3_ROUTE_CORE=c each token keeps its top c experts and keeps a lower-ranked pick only if
some token in the batch already has that expert in its top c ("core"); a dropped pick is redirected to the token's
own top-1 expert with weight 0 (no new expert is loaded, nothing is added) and the kept weights are renormalized.
Router dumps: c = 6 reads 25% fewer experts while dropping 5.8% of the routing weight (c = 5: -32% / 8.7%).
VLLM_ARC3_ROUTE_CORE_ONLY_E=N applies it only to routers over N experts (512: the MTP draft layer, whose routing does
not change outputs). Decode-size router path only (<= 128 rows); prefill routing is unchanged. Changes outputs (and
makes a token's routing depend on its batch).
VLLM_ARC3_ROUTE_SINGLE=tau (alone or with ROUTE_CORE): singleton pruning (hyperburst-rtxpro6000 section E) - a pick
below the token's protected top VLLM_ARC3_ROUTE_SINGLE_PROTECT (default 1) whose renormalized weight is < tau and
whose expert no other pick of the batch loads is dropped the same way. Router dumps (dev/router_sim2.py): tau 0.12,
protect 3 reads 24.8% fewer experts dropping 4.3% of the weight (core 6: 24.9% / 5.75%); with core 6 and protect 4:
-30.4% / 6.85% (core 5: -32.4% / 8.67%)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_prof0/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
TAG = "arcagi3 runtime_patches route-core"

old1 = (
    "        HAS_PAD: tl.constexpr, EP: tl.constexpr,\n"
    "    ):\n"
    "        row = tl.program_id(0)\n"
)
new1 = (
    "        HAS_PAD: tl.constexpr, EP: tl.constexpr, core_ptr, S, C: tl.constexpr, SINGLE: tl.constexpr = False,\n"
    "    ):\n"
    "        row = tl.program_id(0)\n"
)
old2 = (
    "        tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)\n"
    "        tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)\n"
    "\n"
    "    return kernel\n"
)
new2 = (
    "        tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)\n"
    "        tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)\n"
    "        if C > 0:\n"
    f"            # {TAG}: this token's top C experts are loaded by the batch (by its group of\n"
    "            # rows row % S when a prefill call emulates decode batches)\n"
    "            tl.store(core_ptr + (row % S) * EP + tl.maximum(idxs, 0), 1, mask=(kk < C) & (idxs >= 0))\n"
    "        if SINGLE:\n"
    f"            # {TAG} singleton pruning: how many picks of the batch (group) load each expert\n"
    "            tl.atomic_add(core_ptr + (S + row % S) * EP + tl.maximum(idxs, 0), 1, mask=(kk < K) & (idxs >= 0))\n"
    "\n"
    "    return kernel\n"
    "\n"
    "\n"
    "_ARC3_ROUTE_CORE_KERNEL = None\n"
    "_ARC3_ROUTE_CORE = None\n"
    "\n"
    "\n"
    "def _arc3_route_cfg() -> tuple:\n"
    f"    \"\"\"{TAG}: (core, only_e, tau, prefill group, singleton tau, singleton protect, substitute),\n"
    "    read once.\"\"\"\n"
    "    global _ARC3_ROUTE_CORE\n"
    "    if _ARC3_ROUTE_CORE is None:\n"
    "        import os\n"
    "\n"
    "        _ARC3_ROUTE_CORE = (\n"
    "            int(os.environ.get(\"VLLM_ARC3_ROUTE_CORE\", \"0\") or 0),\n"
    "            int(os.environ.get(\"VLLM_ARC3_ROUTE_CORE_ONLY_E\", \"0\") or 0),\n"
    "            float(os.environ.get(\"VLLM_ARC3_ROUTE_CORE_TAU\", \"0\") or 0),\n"
    "            int(os.environ.get(\"VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP\", \"0\") or 0),\n"
    "            float(os.environ.get(\"VLLM_ARC3_ROUTE_SINGLE\", \"0\") or 0),\n"
    "            int(os.environ.get(\"VLLM_ARC3_ROUTE_SINGLE_PROTECT\", \"1\") or 1),\n"
    "            int(os.environ.get(\"VLLM_ARC3_ROUTE_SUBST\", \"0\") or 0),\n"
    "        )\n"
    "\n"
    "    return _ARC3_ROUTE_CORE\n"
    "\n"
    "\n"
    "def _arc3_route_core(num_experts: int, top_k: int) -> int:\n"
    f"    \"\"\"{TAG}: the core size c for this router (0 = off).\"\"\"\n"
    "    core, only_e = _arc3_route_cfg()[:2]\n"
    "    if core <= 0 or core >= top_k or (only_e and num_experts != only_e):\n"
    "\n"
    "        return 0\n"
    "\n"
    "    return core\n"
    "\n"
    "\n"
    "def _arc3_route_single(num_experts: int, top_k: int) -> float:\n"
    f"    \"\"\"{TAG}: the singleton-pruning weight threshold for this router (0 = off).\"\"\"\n"
    "    cfg = _arc3_route_cfg()\n"
    "    if cfg[4] <= 0 or cfg[5] >= top_k or (cfg[1] and num_experts != cfg[1]):\n"
    "\n"
    "        return 0.0\n"
    "\n"
    "    return cfg[4]\n"
    "\n"
    "\n"
    "def _arc3_route_core_prefill(num_experts: int, top_k: int) -> int:\n"
    f"    \"\"\"{TAG} (quality probes): VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP=G applies the policy to\n"
    "    prefill-size router calls too, per strided group of ~G rows (row % S), as a decode batch mixes requests.\"\"\"\n"
    "    if not (_arc3_route_core(num_experts, top_k) or _arc3_route_single(num_experts, top_k)):\n"
    "\n"
    "        return 0\n"
    "\n"
    "    return _arc3_route_cfg()[3]\n"
    "\n"
    "\n"
    "def _arc3_route_core_kernel():\n"
    "    from vllm.triton_utils import tl, triton\n"
    "\n"
    "    @triton.jit\n"
    "    def kernel(\n"
    "        w_ptr, ids_ptr, core_ptr, S, K: tl.constexpr, KP: tl.constexpr, C: tl.constexpr, RENORM: tl.constexpr,\n"
    "        TAU: tl.constexpr, EP: tl.constexpr, g_ptr, g_stride, E, STAU: tl.constexpr = 0.0,\n"
    "        PROTECT: tl.constexpr = 1, SUBST: tl.constexpr = False,\n"
    "    ):\n"
    f"        # {TAG}: keep the top C, the picks the batch loads anyway and (TAU > 0) the picks\n"
    "        # weighing >= TAU; (STAU > 0) drop a pick below the top PROTECT weighing < STAU whose expert no other pick\n"
    "        # of the batch loads; a dropped pick goes to the token's top-1 expert with weight 0; the kept weights\n"
    "        # renormalized. (SUBST) a dropped pick instead takes the token's best-scored expert among those >= 2 picks\n"
    "        # of the batch load (never a singleton, so loaded anyway) that the token does not use, and the weights\n"
    "        # become the softmax over the final picks' router logits (= the router's renormalized top-k weights)\n"
    "        row = tl.program_id(0)\n"
    "        kk = tl.arange(0, KP)\n"
    "        m = kk < K\n"
    "        ids = tl.load(ids_ptr + row * K + kk, mask=m, other=-1)\n"
    "        w = tl.load(w_ptr + row * K + kk, mask=m, other=0.0)\n"
    "        keep = kk >= 0\n"
    "        if C > 0:\n"
    "            in_core = tl.load(core_ptr + (row % S) * EP + tl.maximum(ids, 0), mask=m & (ids >= 0), other=0) != 0\n"
    "            keep = (kk < C) | in_core | (ids < 0)\n"
    "            if TAU > 0:\n"
    "                keep = keep | (w >= TAU)\n"
    "        if STAU > 0:\n"
    "            picks = tl.load(core_ptr + (S + row % S) * EP + tl.maximum(ids, 0), mask=m & (ids >= 0), other=2)\n"
    "            keep = keep & ~((picks == 1) & (w < STAU) & (kk >= PROTECT) & (ids >= 0))\n"
    "        top1 = tl.sum(tl.where(kk == 0, ids, 0), 0)\n"
    "        if SUBST:\n"
    "            ee = tl.arange(0, EP)\n"
    "            me = ee < E\n"
    "            cnt = tl.load(core_ptr + (S + row % S) * EP + ee, mask=me, other=0)\n"
    "            lg = tl.load(g_ptr + row * g_stride + ee, mask=me, other=-float(\"inf\")).to(tl.float32)\n"
    "            mine = tl.where(keep & m & (ids >= 0), ids, -1)\n"
    "            used = tl.sum((ee[:, None] == mine[None, :]).to(tl.int32), 1) > 0\n"
    "            cand = me & (cnt >= 2) & ~used\n"
    "            for j in tl.static_range(KP):\n"
    "                dj = tl.sum(tl.where((kk == j) & ~keep & m & (ids >= 0), 1, 0), 0) > 0\n"
    "                score = tl.where(cand, lg, -float(\"inf\"))\n"
    "                best = tl.max(score, 0)\n"
    "                pick = tl.min(tl.where(cand & (score == best), ee, EP), 0)\n"
    "                upd = dj & (pick < EP)\n"
    "                ids = tl.where((kk == j) & upd, pick, ids)\n"
    "                keep = keep | ((kk == j) & upd)\n"
    "                cand = cand & ~((ee == pick) & upd)\n"
    "            lk = tl.load(g_ptr + row * g_stride + tl.maximum(ids, 0), mask=keep & m & (ids >= 0),\n"
    "                         other=-float(\"inf\")).to(tl.float32)\n"
    "            ex = tl.exp(lk - tl.max(lk, 0))\n"
    "            w = ex / tl.maximum(tl.sum(ex, 0), 1e-20)\n"
    "        else:\n"
    "            w = tl.where(keep & m, w, 0.0)\n"
    "            if RENORM:\n"
    "                w = w / tl.maximum(tl.sum(w, 0), 1e-20)\n"
    "        tl.store(ids_ptr + row * K + kk, tl.where(keep, ids, top1), mask=m)\n"
    "        tl.store(w_ptr + row * K + kk, w, mask=m)\n"
    "\n"
    "    return kernel\n"
)
old3 = (
    "        rows = gating_output.shape[0]\n"
    "        _ARC3_ROUTER_KERNEL[(rows,)](\n"
    "            gating_output, topk_weights, topk_indices, token_expert_indices,\n"
    "            arc3_padding if arc3_padding is not None else gating_output,\n"
    "            gating_output.stride(0), rows,\n"
    "            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n"
    "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
)
new3 = (
    "        rows = gating_output.shape[0]\n"
    "        arc3_core = _arc3_route_core(gating_output.shape[1], topk_indices.shape[1])  # route-core\n"
    "        arc3_single = _arc3_route_single(gating_output.shape[1], topk_indices.shape[1])\n"
    "        arc3_ep = 1 << (gating_output.shape[1] - 1).bit_length()\n"
    "        arc3_groups = 1\n"
    "        if (arc3_core or arc3_single) and rows > 128:\n"
    "            arc3_group = _arc3_route_core_prefill(gating_output.shape[1], topk_indices.shape[1])\n"
    "            arc3_groups = max(1, (rows + arc3_group - 1) // arc3_group)\n"
    "        arc3_core_bits = (  # [core bits | singleton pick counts] per group\n"
    "            torch.zeros(2 * arc3_groups * arc3_ep, dtype=torch.int32, device=gating_output.device)\n"
    "            if arc3_core or arc3_single\n"
    "            else topk_indices\n"
    "        )\n"
    "        _ARC3_ROUTER_KERNEL[(rows,)](\n"
    "            gating_output, topk_weights, topk_indices, token_expert_indices,\n"
    "            arc3_padding if arc3_padding is not None else gating_output,\n"
    "            gating_output.stride(0), rows,\n"
    "            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n"
    "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
    "            core_ptr=arc3_core_bits, S=arc3_groups, C=arc3_core, SINGLE=arc3_single > 0,\n"
)
old4 = (
    "            num_warps=1,  # arcagi3 runtime_patches decode-retune: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n"
    "        )\n"
    "        return topk_weights, topk_indices\n"
)
new4 = (
    "            num_warps=1,  # arcagi3 runtime_patches decode-retune: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n"
    "        )\n"
    "        if arc3_core or arc3_single:\n"
    "            global _ARC3_ROUTE_CORE_KERNEL\n"
    "            if _ARC3_ROUTE_CORE_KERNEL is None:\n"
    "                _ARC3_ROUTE_CORE_KERNEL = _arc3_route_core_kernel()\n"
    "            _ARC3_ROUTE_CORE_KERNEL[(rows,)](\n"
    "                topk_weights, topk_indices, arc3_core_bits, arc3_groups, K=topk_indices.shape[1], KP=16, C=arc3_core,\n"
    "                RENORM=bool(renormalize), TAU=_ARC3_ROUTE_CORE[2], EP=arc3_ep, STAU=arc3_single,\n"
    "                PROTECT=_ARC3_ROUTE_CORE[5], g_ptr=gating_output, g_stride=gating_output.stride(0),\n"
    "                E=gating_output.shape[1], SUBST=bool(_ARC3_ROUTE_CORE[6] and arc3_single > 0 and renormalize),\n"
    "                num_warps=1,\n"
    "            )\n"
    "        return topk_weights, topk_indices\n"
)
old5 = "        and 0 < gating_output.shape[0] <= 128\n"
new5 = (
    "        and (\n"
    "            0 < gating_output.shape[0] <= 128\n"
    f"            # {TAG}: prefill-size calls only for quality probes (VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP)\n"
    "            or _arc3_route_core_prefill(gating_output.shape[1], topk_indices.shape[1]) > 0\n"
    "        )\n"
)
text = open(SITE + F).read()
for name, old in (("signature", old1), ("mark", old2), ("launch", old3), ("filter", old4), ("applies", old5)):
    assert text.count(old) == 1, f"{name} anchor x{text.count(old)}"
entry = {
    "id": "route-core",
    "default": False,
    "why": (
        "Batch-aware expert routing for decode-size batches: the MoE is weight-read bound, so its cost follows the "
        "distinct experts a step loads (~243 per layer at 84-100 rows, top-10 of 480). VLLM_ARC3_ROUTE_CORE=c keeps "
        "each token's top c experts and a lower pick only if a token of the batch has it in its top c; a dropped pick "
        "goes to the token's top-1 expert with weight 0 and the kept weights are renormalized (router dumps: c=6 "
        "reads 25% fewer experts, dropping 5.8% of the routing weight). VLLM_ARC3_ROUTE_CORE_ONLY_E=N limits it to "
        "routers over N experts (512: the MTP draft layer, output-neutral). Prefill routing unchanged. Changes outputs. "
        "VLLM_ARC3_ROUTE_SINGLE=tau (with VLLM_ARC3_ROUTE_SINGLE_PROTECT=m, default 1; alone or with the core rule): "
        "singleton pruning - a pick below the token's top m weighing < tau whose expert no other pick of the batch "
        "loads is dropped the same way (router dumps: tau 0.12, m 3: -24.8% experts / 4.3% weight; + core 6, m 4: "
        "-30.4% / 6.85%). VLLM_ARC3_ROUTE_SUBST=1 (with ROUTE_SINGLE): a dropped singleton pick is substituted "
        "instead - the token's best-scored expert among those >= 2 picks of the batch load (loaded anyway) and the "
        "token does not use; weights = softmax over the final picks' logits (the eval of the drop rule: -9 points)."
    ),
    "file": F,
    "edits": [(old1, new1), (old2, new2), (old3, new3), (old4, new4), (old5, new5)],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'route-core'.*\},\n")
if old_entry.search(s):  # in place: the list order stays
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"route-core written to {APPLY}")
