"""gen_prefmem_patch.py APPLY_PY: the prefill-mem runtime patch - two buffers that grow with the prefill chunk
(max_num_batched_tokens) and cost KV cache, found with the allocator snapshot of the memory profile:
1. QSA top-k selection buffers: every QSA layer registered its own [max_tokens, 2049] int32 buffer (13 x 16 MiB at
   chunk 2048, 13 x 64 MiB at 8192); the indexer writes it and the same layer's attention reads it within the layer,
   so the 12 target layers share one; the MTP layer keeps its own (its skip_topk draft steps reuse step 0's rows).
2. The MTP layer's pre_fc_norm_hidden (GemmaRMSNorm over the 4-stream [T, 10240] hidden; forward_cuda = the native
   path) made three FP32 [T, 10240] temporaries in prefill (3 x 80 MiB at chunk 2048, 3 x 320 MiB at 8192, the
   memory profile's activation peak); it runs in 512-row chunks (the same per-row math)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
# anchors: a runtime with every patch of the int stack applied (cp -al of lord_runtime_fi071 + apply.py --only ...)
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
QSA = "vllm/models/qwen4_exp/nvidia/qsa.py"
MTP = "vllm/models/qwen4_exp/nvidia/mtp.py"

qsa_edits = [
    (
        "class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n",
        "# arcagi3 runtime_patches prefill-mem: one top-k selection buffer for all target QSA layers\n"
        "_ARC3_SHARED_TOPK_BUFFERS: dict = {}\n"
        "\n"
        "\n"
        "class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n",
    ),
    (
        "        self.register_buffer(\n"
        "            \"topk_indices_buffer\",\n"
        "            torch.empty(\n"
        "                max_tokens,\n"
        "                self.indexer.packed_output_width,\n"
        "                dtype=torch.int32,\n"
        "            ),\n"
        "            persistent=False,\n"
        "        )\n",
        "        # arcagi3 runtime_patches prefill-mem: the target layers share one buffer (written by the layer's\n"
        "        # indexer, read by its attention, within the layer); the MTP layer (layer_id >= num_hidden_layers)\n"
        "        # keeps its own: its skip_topk draft steps reuse the rows of step 0\n"
        "        _arc3_mtp = layer_id >= getattr(config, \"num_hidden_layers\", 1 << 30)\n"
        "        _arc3_key = (max_tokens, self.indexer.packed_output_width)\n"
        "        _arc3_buf = None if _arc3_mtp else _ARC3_SHARED_TOPK_BUFFERS.get(_arc3_key)\n"
        "        if _arc3_buf is None:\n"
        "            _arc3_buf = torch.empty(\n"
        "                max_tokens,\n"
        "                self.indexer.packed_output_width,\n"
        "                dtype=torch.int32,\n"
        "            )\n"
        "            if not _arc3_mtp:\n"
        "                _ARC3_SHARED_TOPK_BUFFERS[_arc3_key] = _arc3_buf\n"
        "        self.register_buffer(\"topk_indices_buffer\", _arc3_buf, persistent=False)\n"
        "        # arcagi3 runtime_patches prefill-mem: the indexer's prefill logits workspace, allocated here so the\n"
        "        # memory profile counts it (its dummy pass has short contexts: the runtime logits, up to\n"
        "        # VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, were never profiled); shared by all QSA layers\n"
        "        from .ops import qsa_indexer as _arc3_qi\n"
        "\n"
        "        if _arc3_qi._ARC3_LOGITS_WS[0] is None:\n"
        "            import os as _arc3_os\n"
        "\n"
        "            _arc3_ratio = max(1, int(getattr(config, \"indexer_compress_ratio\", 1)))\n"
        "            _arc3_cols = -(-vllm_config.model_config.max_model_len // _arc3_ratio)\n"
        "            _arc3_cols = -(-_arc3_cols // 64) * 64\n"
        "            _arc3_cap = int(_arc3_os.environ.get(\"VLLM_SPARSE_INDEXER_MAX_LOGITS_MB\", \"512\")) * 1024 * 1024 // 4\n"
        "            _arc3_qi._ARC3_LOGITS_WS[0] = torch.empty(\n"
        "                min(_arc3_cap, max_tokens * _arc3_cols), dtype=torch.float32\n"
        "            )\n",
    ),
]
QI = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
qi_edits = [
    (
        "def _prefill_logits(\n",
        "# arcagi3 runtime_patches prefill-mem: the prefill logits workspace (allocated by the QSA layer at init)\n"
        "_ARC3_LOGITS_WS: list = [None]\n"
        "\n"
        "\n"
        "def _prefill_logits(\n",
    ),
    (
        "    logits = torch.empty(\n"
        "        (num_queries, logits_width), dtype=torch.float32, device=q.device\n"
        "    )\n",
        "    _arc3_ws = _ARC3_LOGITS_WS[0]\n"
        "    if _arc3_ws is not None and num_queries * logits_width <= _arc3_ws.numel():\n"
        "        logits = _arc3_ws[: num_queries * logits_width].view(num_queries, logits_width)\n"
        "    else:\n"
        "        logits = torch.empty(\n"
        "            (num_queries, logits_width), dtype=torch.float32, device=q.device\n"
        "        )\n",
    ),
    (
        "    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n",
        "    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n"
        "    if _ARC3_LOGITS_WS[0] is not None:  # arcagi3 runtime_patches prefill-mem: chunks fit the workspace\n"
        "        rows_per_chunk = max(1, min(rows_per_chunk, _ARC3_LOGITS_WS[0].numel() // logits_width))\n",
    ),
]
mtp_edits = [
    (
        "            hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(\n",
        "            # arcagi3 runtime_patches prefill-mem: the [T, hc_count * H] norm in 512-row chunks (its native\n"
        "            # path makes three FP32 [T, hc_count * H] temporaries: the memory profile's activation peak)\n"
        "            _arc3_flat = hidden_states.flatten(-2)\n"
        "            if num_tokens > 512:\n"
        "                _arc3_normed = torch.cat(\n"
        "                    [self.pre_fc_norm_hidden(_c) for _c in _arc3_flat.split(512)]\n"
        "                )\n"
        "            else:\n"
        "                _arc3_normed = self.pre_fc_norm_hidden(_arc3_flat)\n"
        "            hidden_states = _arc3_normed.view(\n",
    ),
]
for path, edits in ((QSA, qsa_edits), (MTP, mtp_edits), (QI, qi_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the patched runtime")
# split: qsa-shared-topk = the shared buffer (a pure saving at any chunk); prefill-mem (built on it) = the MTP norm
# chunking + the profiled indexer workspace (for larger prefill chunks)
REG = "        self.register_buffer(\"topk_indices_buffer\", _arc3_buf, persistent=False)\n"
share_old, share_full = qsa_edits[1]
cut = share_full.index(REG) + len(REG)
share_edits = [qsa_edits[0], (share_old, share_full[:cut])]
ws_edits = [(REG, share_full[:cut][-len(REG):] + share_full[cut:])]
entries = [
    {
        "id": "qsa-shared-topk",
        "default": False,
        "why": (
            "The 12 target QSA layers share one top-k selection buffer: each registered its own [max_num_batched_tokens, "
            "2049] int32 (16 MiB per layer at chunk 2048, 64 MiB at 8192), written by the layer's indexer and read by its "
            "attention within the layer; the MTP layer keeps its own (its skip_topk draft steps reuse step 0's rows). "
            "Found with the memory profile's allocator snapshot: +176 MiB KV at chunk 2048. Same results."
        ),
        "files": [{"file": QSA, "edits": share_edits}],
    },
    {
        "id": "prefill-mem",
        "default": False,
        "requires": ["qsa-shared-topk"],
        "why": (
            "For larger prefill chunks (max_num_batched_tokens): the MTP layer's 4-stream pre-FC norm runs in 512-row "
            "chunks (its native path made three FP32 [T, 10240] temporaries: 960 MiB at chunk 8192), and the indexer's "
            "prefill logits (up to VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512), which the memory profile never saw (its dummy "
            "pass has short contexts; those norm temporaries happened to cover them - removing them alone OOMs at 8192), "
            "get one workspace of min(cap, max_tokens x max_model_len / compress_ratio) FP32 allocated at init. Chunk "
            "8192 on the int stack: +12% prefill, KV -6.4% vs chunk 2048 (the MTP layer's other 4-stream FP32 ops remain)."
        ),
        "files": [{"file": QSA, "edits": ws_edits}, {"file": MTP, "edits": mtp_edits}, {"file": QI, "edits": qi_edits}],
    },
]
s = open(APPLY).read()
marker = "\n]\n\n\ndef patch_files("
for entry in entries:
    s = re.sub(r"(?m)^    \{'id': '" + entry["id"] + r"'.*\},\n", "", s)
for entry in entries:
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"qsa-shared-topk, prefill-mem written to {APPLY}")
