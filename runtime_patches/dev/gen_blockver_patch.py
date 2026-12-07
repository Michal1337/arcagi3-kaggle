"""gen_blockver_patch.py APPLY_PY: the block-verify runtime patch (on top of mtp-prob-draft-vocab).

VLLM_ARC3_BLOCK_VERIFY=1: block verification (Sun et al. 2024, arXiv 2403.10444, Algorithm 2) in the MRV2
rejection sampler - the stock kernels' "block" mode (_compute_cumulative_log_p_kernel, the residual-mass kernel,
the block branch of _rejection_kernel, the p_tau-scaled residual in _resample_kernel), made lossless under vLLM's
counter-based RNG and cheaper:
  * the acceptance uniform of row i is keyed by (the step's first position, i), not by the row's position: block
    verification reads every row's uniform, also after the accepted block, and the next step's rows sit at those
    positions again (stock: tl.rand(seed, position) reused -> the next step's tests are biased);
  * a draft's Gumbel noise is keyed by (source position, draft step) (gumbel.py, a global constexpr read from the
    env at import): the step's decision depends on all its drafts, and the next step redrafts the same positions;
  * the residual-mass kernel skips vocabulary blocks with no target support (top-k / top-p / LM-head subset left
    them -inf, M_b = 0 there) and reads the draft only where the target is finite.
VLLM_ARC3_RELAXED_ACCEPT=<thr> (LOSSY, token verification only): a draft is also accepted when the processed target
gives it probability >= thr; the rest (residual resample at the first rejection, bonus) is unchanged. Mutually
exclusive with VLLM_ARC3_BLOCK_VERIFY (startup error).
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
# anchors: a runtime with the production set (incl. mtp-prob-draft-vocab) applied, e.g. lord_runtime_blockver
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_blockver/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
RS = "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
RSU = "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
GUMBEL = "vllm/v1/worker/gpu/sample/gumbel.py"

rs_edits = [
    (
        "        elif rejection_sample_method == \"block\":\n"
        "            self.use_block_verification = True\n",
        "        elif rejection_sample_method == \"block\":\n"
        "            self.use_block_verification = True\n"
        "        # arcagi3 runtime_patches block-verify: VLLM_ARC3_BLOCK_VERIFY=1 = block verification (Sun et al.\n"
        "        # 2024) with per-step random keys (lossless); VLLM_ARC3_RELAXED_ACCEPT=<thr> = token verification\n"
        "        # that also accepts a draft the target gives probability >= thr (LOSSY). Mutually exclusive.\n"
        "        import os as _arc3_os\n"
        "\n"
        "        from vllm.logger import init_logger as _arc3_init_logger\n"
        "\n"
        "        _arc3_log = _arc3_init_logger(__name__)\n"
        "        _arc3_block = _arc3_os.environ.get(\"VLLM_ARC3_BLOCK_VERIFY\", \"0\") == \"1\"\n"
        "        _arc3_thr = _arc3_os.environ.get(\"VLLM_ARC3_RELAXED_ACCEPT\", \"\").strip()\n"
        "        if (_arc3_block or _arc3_thr) and self.synthetic_conditional_rates is not None:\n"
        "            raise ValueError(\n"
        "                \"VLLM_ARC3_BLOCK_VERIFY / VLLM_ARC3_RELAXED_ACCEPT: not with synthetic acceptance rates\"\n"
        "            )\n"
        "        if _arc3_block:\n"
        "            self.use_block_verification = True\n"
        "        elif self.use_block_verification:\n"
        "            _arc3_log.warning(\n"
        "                \"rejection_sample_method='block' without VLLM_ARC3_BLOCK_VERIFY=1: the drafts' Gumbel \"\n"
        "                \"noise stays keyed by position only, so block verification is not lossless\"\n"
        "            )\n"
        "        # block verification reads the uniforms of all rows: key them by (step, row)\n"
        "        self.arc3_step_keyed = self.use_block_verification\n"
        "        self.arc3_relaxed_thr: float | None = None\n"
        "        if _arc3_thr:\n"
        "            if self.use_block_verification:\n"
        "                raise ValueError(\n"
        "                    \"VLLM_ARC3_RELAXED_ACCEPT and block verification are mutually exclusive\"\n"
        "                )\n"
        "            self.arc3_relaxed_thr = float(_arc3_thr)\n"
        "            if not 0.0 < self.arc3_relaxed_thr <= 1.0:\n"
        "                raise ValueError(f\"VLLM_ARC3_RELAXED_ACCEPT={_arc3_thr}: needs 0 < thr <= 1\")\n"
        "            _arc3_log.warning(\n"
        "                \"VLLM_ARC3_RELAXED_ACCEPT=%s: drafts with target probability >= %s are accepted \"\n"
        "                \"outright - LOSSY, the output no longer follows the target distribution\",\n"
        "                _arc3_thr,\n"
        "                _arc3_thr,\n"
        "            )\n"
        "        if self.use_block_verification:\n"
        "            _arc3_log.info(\"arcagi3 block verification on (step-keyed uniforms)\")\n",
    ),
    (
        "            use_block_verification=self.use_block_verification,\n",
        "            use_block_verification=self.use_block_verification,\n"
        "            # arcagi3 runtime_patches block-verify\n"
        "            arc3_step_keyed=getattr(self, \"arc3_step_keyed\", False),\n"
        "            arc3_relaxed_thr=getattr(self, \"arc3_relaxed_thr\", None),\n",
    ),
]

rsu_edits = [
    (  # residual mass: skip blocks without target support, read the draft only where the target is finite
        "    block_idx = tl.program_id(1)\n"
        "    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        "    mask = block_offsets < vocab_size\n"
        "    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n"
        "        block_offsets,\n"
        "        mask,\n",
        "    block_idx = tl.program_id(1)\n"
        "    # arcagi3 runtime_patches block-verify: max(p_i * M_b - M_s, 0) is 0 wherever M_b is 0, so a vocabulary\n"
        "    # block the target left all -inf (top-k / top-p / the LM-head subset; its local max says so) adds\n"
        "    # nothing - skip its loads; elsewhere read the draft only where the target is finite\n"
        "    if (\n"
        "        tl.load(target_local_max_ptr + logit_idx * target_local_max_stride + block_idx)\n"
        "        == float(\"-inf\")\n"
        "    ):\n"
        "        tl.store(\n"
        "            local_residual_mass_ptr + logit_idx * local_residual_mass_stride + block_idx,\n"
        "            0.0,\n"
        "        )\n"
        "        return\n"
        "    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        "    mask = block_offsets < vocab_size\n"
        "    mask = mask & (\n"
        "        tl.load(\n"
        "            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,\n"
        "            mask=mask,\n"
        "            other=float(\"-inf\"),\n"
        "        )\n"
        "        > float(\"-inf\")\n"
        "    )\n"
        "    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n"
        "        block_offsets,\n"
        "        mask,\n",
    ),
    (  # _rejection_kernel signature
        "    SYNTHETIC_MODE: tl.constexpr,\n"
        "    USE_BLOCK_VERIFICATION: tl.constexpr,\n"
        "):\n",
        "    SYNTHETIC_MODE: tl.constexpr,\n"
        "    USE_BLOCK_VERIFICATION: tl.constexpr,\n"
        "    # arcagi3 runtime_patches block-verify\n"
        "    arc3_relaxed_log_thr=0.0,\n"
        "    arc3_key_stride=1,\n"
        "    ARC3_RELAXED: tl.constexpr = False,\n"
        "    ARC3_STEP_KEYED: tl.constexpr = False,\n"
        "):\n",
    ),
    (  # the acceptance uniform
        "            pos = tl.load(pos_ptr + logit_idx)\n"
        "            u = tl_rand32(seed, pos, includes_zero=False)\n",
        "            pos = tl.load(pos_ptr + logit_idx)\n"
        "            if ARC3_STEP_KEYED:\n"
        "                # arcagi3 runtime_patches block-verify: block verification reads every row's uniform, also\n"
        "                # after the accepted block, and the next step's rows sit at those positions again: key it\n"
        "                # by (this step's first position, row) - a key no other step of the request uses\n"
        "                pos = tl.load(pos_ptr + start_idx) * arc3_key_stride + i\n"
        "            u = tl_rand32(seed, pos, includes_zero=False)\n",
    ),
    (  # relaxed acceptance (token verification)
        "                    accepted = target_logprob > tl.log(u) + draft_logprob\n",
        "                    accepted = target_logprob > tl.log(u) + draft_logprob\n"
        "                    if ARC3_RELAXED:\n"
        "                        # arcagi3 runtime_patches block-verify: relaxed acceptance (LOSSY) - also\n"
        "                        # accept a draft the processed target gives probability >= thr\n"
        "                        accepted |= target_logprob >= arc3_relaxed_log_thr\n",
    ),
    (  # rejection_sample() parameters (last, keyword use)
        "    watermark_key: int | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n",
        "    watermark_key: int | None = None,\n"
        "    # arcagi3 runtime_patches block-verify: step-keyed uniforms (block) / relaxed threshold (token)\n"
        "    arc3_step_keyed: bool = False,\n"
        "    arc3_relaxed_thr: float | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n",
    ),
    (  # the _rejection_kernel launch
        "        USE_BLOCK_VERIFICATION=use_block_verification,\n"
        "        num_warps=1,\n"
        "    )\n",
        "        USE_BLOCK_VERIFICATION=use_block_verification,\n"
        "        num_warps=1,\n"
        "        # arcagi3 runtime_patches block-verify\n"
        "        arc3_relaxed_log_thr=(\n"
        "            __import__(\"math\").log(arc3_relaxed_thr) if arc3_relaxed_thr is not None else 0.0\n"
        "        ),\n"
        "        arc3_key_stride=num_speculative_steps + 1,\n"
        "        ARC3_RELAXED=arc3_relaxed_thr is not None and not use_block_verification,\n"
        "        ARC3_STEP_KEYED=arc3_step_keyed and use_block_verification,\n"
        "    )\n",
    ),
]

gumbel_edits = [
    (
        "_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)\n",
        "_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)\n"
        "\n"
        "# arcagi3 runtime_patches block-verify: with VLLM_ARC3_BLOCK_VERIFY=1 a draft's noise is keyed by (source\n"
        "# position, draft step), not the source position alone - block verification's decision depends on every\n"
        "# draft of a step, also those after the accepted block, and the next step drafts those positions again\n"
        "# (position-only keys would reuse noise the last verification has looked at: not lossless). Positions\n"
        "# < 2**26 keep the keys apart. A global constexpr: part of Triton's cache key.\n"
        "_ARC3_DRAFT_STEP_KEY = tl.constexpr(\n"
        "    (1 << 26) if __import__(\"os\").environ.get(\"VLLM_ARC3_BLOCK_VERIFY\", \"0\") == \"1\" else 0\n"
        ")\n",
    ),
    (
        "    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)\n"
        "    pos = tl.load(pos_ptr + token_idx)\n"
        "    return gumbel_noised_argmax(\n",
        "    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)\n"
        "    pos = tl.load(pos_ptr + token_idx)\n"
        "    if logits_cache_ptr is not None:\n"
        "        if IS_DRAFTING:\n"
        "            if _ARC3_DRAFT_STEP_KEY != 0:\n"
        "                # arcagi3 runtime_patches block-verify: col = this draft's step\n"
        "                pos = pos + col.to(tl.int64) * _ARC3_DRAFT_STEP_KEY\n"
        "    return gumbel_noised_argmax(\n",
    ),
]

FILES = ((RS, rs_edits), (RSU, rsu_edits), (GUMBEL, gumbel_edits))
for path, edits in FILES:
    text = open(SITE + path).read()
    for old, new in reversed(edits):  # back to the text before this patch, if the site has it
        if new in text and old not in text.replace(new, ""):
            text = text.replace(new, old)
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:80]!r}")
        text = text.replace(old, new)
print("all anchors unique in the production-set runtime")
entry = {
    "id": "block-verify",
    "default": False,
    "requires": ["mtp-prob-draft-vocab"],
    "why": (
        "Opt-in verification modes for probabilistic MTP drafting. VLLM_ARC3_BLOCK_VERIFY=1: block verification "
        "(Sun et al. 2024, arXiv 2403.10444, Alg. 2: w_i = min(w_{i-1} p/q, 1), h_i = S_i / (S_i + 1 - w_i) with "
        "S_i = sum max(w_i p_{i+1} - q_{i+1}, 0), h_G = w_G, tau = the last i with eta_i <= h_i, next token from "
        "max(w_tau p - q, 0)) via the MRV2 sampler's stock block kernels, made LOSSLESS: stock keys the acceptance "
        "uniform by row position and the draft noise by source position, and block verification reads both past "
        "the accepted block while the next step reuses those positions - toy chains: chi-square p ~ 0, TV 1-3% "
        "(fixed: uniforms keyed by (step start, row), draft noise by (source position, draft step)); the "
        "residual-mass kernel skips target-free vocab blocks (14.9 -> 9.1 us). Sampler GPU time at 22 x 4 rows, "
        "V 248320: 51.4 us token, 65.1 us block (stock block 70.2). Lossless, but the estimated gain at our "
        "acceptance is small (+0.1-0.4% tokens/step on synthetic p/q: most rejections are drafts outside the "
        "target's top-k/top-p, which no verifier can keep). VLLM_ARC3_RELAXED_ACCEPT=<thr>: token verification "
        "that also accepts a draft with target probability >= thr - LOSSY. The two are mutually exclusive "
        "(startup error). The env must be set at process start (gumbel.py reads it at import). Tests in "
        "fi071/port/blockver."
    ),
    "files": [{"file": path, "edits": edits} for path, edits in FILES],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'block-verify'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"block-verify written to {APPLY}")
