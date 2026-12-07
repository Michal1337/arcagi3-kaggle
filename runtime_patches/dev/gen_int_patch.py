"""gen_int_patch.py APPLY_PY: build the qsa-kv-int runtime patch (on top of qsa-kv-nvfp4) as exact old -> new text
edits, check every old text occurs exactly once in a runtime with qsa-kv-nvfp4 applied (lord_runtime_intdev), and
append / replace the entry in APPLY_PY."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_intdev/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
KERNEL = open(f"{HOME}/arc3/fi071/port/intkv_src.py").read()

QSA = "vllm/models/qwen4_exp/nvidia/qsa.py"
OPS = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"

qsa_edits = [
    (
        "def _arc3_nvfp4_attention_spec(spec):\n",
        "import functools\n"
        "\n"
        "\n"
        "def _arc3_int_format(layer=None):\n"
        '    """arcagi3 runtime_patches qsa-kv-int: VLLM_ARC3_QSA_KV_INT="K_BITS,V_BITS,V_ROT" (e.g. 5,6,1) turns the\n'
        "    nvfp4 QSA cache into the group-quantized integer format of ops.qsa.qsa_write_cache_int; None when\n"
        "    unset (plain NVFP4). VLLM_ARC3_QSA_KV_INT_MTP: another format of the same slot size for the MTP\n"
        '    draft layer (its KV errors compound over the draft steps), e.g. 6,5,1 next to 5,6,1."""\n'
        "    import os\n"
        "\n"
        '    is_mtp = layer is not None and "mtp" in getattr(layer, "layer_name", "")\n'
        '    return _arc3_parse_int_format(os.environ.get("VLLM_ARC3_QSA_KV_INT", ""),\n'
        '                                  os.environ.get("VLLM_ARC3_QSA_KV_INT_MTP", "") if is_mtp else "")\n'
        "\n"
        "\n"
        "@functools.lru_cache\n"
        "def _arc3_parse_int_format(value, mtp_value):\n"
        "    if not value:\n"
        "        return None\n"
        "    from .ops.qsa import intkv_part_bytes\n"
        "\n"
        "    fmts = []\n"
        "    for v in (value, mtp_value or value):\n"
        '        k_bits, v_bits, v_rot = (int(x) for x in v.split(","))\n'
        "        if not (4 <= k_bits <= 8 and 4 <= v_bits <= 8):\n"
        '            raise ValueError(f"VLLM_ARC3_QSA_KV_INT(_MTP): bits 4..8, got {v}")\n'
        "        fmts.append((k_bits, v_bits, bool(v_rot)))\n"
        "    size = [intkv_part_bytes(f[0]) + intkv_part_bytes(f[1]) for f in fmts]\n"
        "    if size[0] != size[1]:\n"
        '        raise ValueError(f"VLLM_ARC3_QSA_KV_INT_MTP {mtp_value}: slot {size[1]} B != the main {size[0]} B")\n'
        "    return fmts[1]\n"
        "\n"
        "\n"
        "def _arc3_int_cache(kv_cache, num_kv_heads):\n"
        '    """The qsa-kv-int cache as [blocks, kv heads, page, slot bytes] uint8 (head-major)."""\n'
        "    if kv_cache.shape[1] != num_kv_heads or kv_cache.stride(1) != kv_cache.shape[2] * kv_cache.stride(2):\n"
        "        raise RuntimeError(\n"
        '            f"qsa-kv-int needs a head-major [B, {num_kv_heads}, N, C] cache (VLLM_KV_CACHE_LAYOUT=BLHNC), "\n'
        '            f"got {tuple(kv_cache.shape)} {kv_cache.stride()}"\n'
        "        )\n"
        "    return kv_cache.view(torch.uint8)\n"
        "\n"
        "\n"
        "def _arc3_nvfp4_attention_spec(spec):\n",
    ),
    (
        "    from dataclasses import replace\n"
        "\n"
        "    return replace(\n"
        "        spec,\n"
        "        num_head_slots=2 * spec.num_kv_heads,\n",
        "    from dataclasses import replace\n"
        "\n"
        "    fmt = _arc3_int_format()\n"
        "    if fmt is not None:\n"
        "        # arcagi3 runtime_patches qsa-kv-int: one slot per KV head, [K part | V part]\n"
        "        from .ops.qsa import intkv_part_bytes\n"
        "\n"
        "        return replace(\n"
        "            spec,\n"
        "            num_head_slots=spec.num_kv_heads,\n"
        "            state_content_bytes=intkv_part_bytes(fmt[0]) + intkv_part_bytes(fmt[1]),\n"
        "        )\n"
        "    return replace(\n"
        "        spec,\n"
        "        num_head_slots=2 * spec.num_kv_heads,\n",
    ),
    (
        "        n = self.num_kv_heads\n"
        "        import os\n"
        "\n"
        '        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n',
        "        n = self.num_kv_heads\n"
        "        import os\n"
        "\n"
        "        fmt = _arc3_int_format(layer)\n"
        "        if fmt is not None:\n"
        "            # arcagi3 runtime_patches qsa-kv-int: the group-quantized integer writer\n"
        "            from .ops.qsa import qsa_write_cache_int\n"
        "\n"
        "            qsa_write_cache_int(\n"
        "                key.view(key.shape[0], n, -1),\n"
        "                value.view(value.shape[0], n, -1),\n"
        "                _arc3_int_cache(kv_cache, n),\n"
        "                slot_mapping,\n"
        "                layer._k_scale_float,\n"
        "                layer._v_scale_float,\n"
        "                *fmt,\n"
        "            )\n"
        "            return None\n"
        '        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n',
    ),
    (
        '        if self.kv_cache_dtype == "nvfp4":\n'
        "            # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read (hardware E2M1 decode, split-K)\n",
        '        if self.kv_cache_dtype == "nvfp4" and _arc3_int_format(layer) is not None:\n'
        "            # arcagi3 runtime_patches qsa-kv-int: the integer read (split-K, V rotated back in the merge)\n"
        "            from .ops.qsa import qsa_sparse_paged_attention_int\n"
        "\n"
        "            qsa_sparse_paged_attention_int(\n"
        "                query[:num_tokens],\n"
        "                _arc3_int_cache(kv_cache, self.num_kv_heads),\n"
        "                logical_indices,\n"
        "                attn_metadata.block_table,\n"
        "                token_to_req,\n"
        "                use_prefill_config,\n"
        "                output[:num_tokens],\n"
        "                layer._k_scale_float,\n"
        "                layer._v_scale_float,\n"
        "                *_arc3_int_format(layer),\n"
        "                output_gate=output_gate[:num_tokens],\n"
        "            )\n"
        "            return output\n"
        '        if self.kv_cache_dtype == "nvfp4":\n'
        "            # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read (hardware E2M1 decode, split-K)\n",
    ),
]
ops_edits = [("\n\ndef qsa_store_cache_rows(", KERNEL.rstrip("\n") + "\n\n\ndef qsa_store_cache_rows(")]
PLAT = "vllm/platforms/interface.py"
plat_edits = [
    (
        "            attn_page_size_1_token = aligned_spec.page_size_bytes\n",
        '            if kv_quant_mode.is_nvfp4 and os.environ.get("VLLM_ARC3_QSA_KV_INT"):\n'
        "                # arcagi3 runtime_patches qsa-kv-int: the QSA integer page (one [K | V] slot per KV\n"
        "                # head), not the nvfp4 page of the generic backend above - else the block is sized for\n"
        "                # 576 bytes per token and the mamba pages are padded 22%\n"
        "                from dataclasses import replace\n"
        "\n"
        '                k_bits, v_bits = (int(x) for x in os.environ["VLLM_ARC3_QSA_KV_INT"].split(",")[:2])\n'
        "                part = lambda bits: 256 if bits == 8 else 128 + (bits - 4) * 32 + 16  # noqa: E731\n"
        "                aligned_spec = replace(\n"
        "                    attn_spec,\n"
        "                    num_head_slots=attn_spec.num_kv_heads,\n"
        "                    state_content_bytes=part(k_bits) + part(v_bits),\n"
        "                )\n"
        "                # the hybrid block (a multiple of this) must stay divisible by the prefix match unit\n"
        "                cache_config.block_size = max(cache_config.block_size, 128)\n"
        "            attn_page_size_1_token = aligned_spec.page_size_bytes\n",
    )
]

for path, edits in ((QSA, qsa_edits), (OPS, ops_edits), (PLAT, plat_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:80]!r}")
print("all anchors unique in the qsa-kv-nvfp4 runtime")

entry = {
    "id": "qsa-kv-int",
    "default": False,
    "requires": ["qsa-kv-nvfp4"],
    "why": (
        "The QSA main K/V cache as group-quantized integers with a Hadamard-rotated V - more KV tokens than fp8 "
        "at fp8-like attention error, unlike NVFP4 (6.1% vs 1.8%). Rides on qsa-kv-nvfp4 (serve with "
        "KV_DTYPE=nvfp4, VLLM_KV_CACHE_LAYOUT=BLHNC, without qsa-fused-prepare) and switches with "
        "VLLM_ARC3_QSA_KV_INT=K_BITS,V_BITS,V_ROT: one slot per KV head [K | V], a part = 4-bit plane + extra "
        "bit planes + 16 E4M3 scales per 256 (BITS 8 = fp8 bytes). On real Q/K/V of layers 3 and 27 (gated "
        "attention output vs exact): fp8 1.79%, 5,6,1 1.71% (768 B per token per layer vs 1024, ~1.26x KV "
        "tokens), 4,6,1 2.54% and 5,5,1 2.61% (704 B, ~1.35x). V dominates the error, the rotation helps V only."
    ),
    "files": [
        {"file": QSA, "edits": qsa_edits},
        {"file": OPS, "edits": ops_edits},
        {"file": PLAT, "edits": plat_edits},
    ],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'qsa-kv-int'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"qsa-kv-int written to {APPLY}")
