# runtime_patches/dev: how the 2026-10-14/15 patches were built and measured

Development scripts for the patches added on `perf/qsa-kv-int` (see TOKS_FINDINGS.md, section 2026-10-14/15). They
were run on the RTX PRO 6000 workstation and use its absolute paths (`~/arc3/...`, runtimes `~/arc3/lord_runtime_*`).

- `gen_*_patch.py` (+ `fp8_edits.py`, `probdraft_extra.py`): write the patch entries into `runtime_patches/apply.py`
  (exact old -> new text edits, anchors checked against a runtime): qsa-kv-int (kernel source `intkv_src.py`),
  qsa-fp8-retune, sm120-gemm-m128, lm-head-subset, expert-mask, expert-prune, mtp-prob-draft-vocab, router-topk-any.
- Kernel tests / tuning: `test_intkv.py`, `test_intkv_server.py` (INT read/write vs torch, server geometry),
  `tune_intkv.py`, `tune_fp8_table.py`, `bench_sm120_gemm.py`, `bench_fp8_gemm.py`, `test_m128.py`, `test_router.py`,
  `moe_floor.py`, `kv_formats3.py` / `kv_layers.py` (format search on dumped Q/K/V).
- Drift / throughput: `probe_cmp.py` (kv_probe outputs token by token, -inf tolerant), `prefill_bench.py`,
  `window_stats.py` (server-log stats of a time window), `e2e_ab.sh` (two servers + run_agent), `job.sh`
  (server + replay / probe tasks).
- Expert pruning: `mk_stats_rt.py` (router-statistics runtime), `prune_stats.py`, `make_masks.py`;
  the masks used are in `../expert_masks/` (`target_k32.pt`: 32 coldest experts per target layer, the shipped one).
- 2026-10-16 (TOKS_FINDINGS.md, sections 2026-10-15/16 and 2026-10-16 evening): `gen_defer_patch.py` + `test_defer.py`,
  `bench_defer.py` (gdn-deferred-commit; `wy_kernel.py` / `test_wy.py`: the WY-form verify, too slow on SM120),
  `gen_router_gemm_patch.py`, `gen_sm12x_direct_patch.py`, `gen_moe_add_patch.py` + `test_moe_add.py`,
  `gen_decode_retune_patch.py` (+ `bench_hcgemm.py`, `bench_fp8gemm.py`, `test_topk.py`: the plan sweeps and
  bit-identity checks behind it), `gen_auxprio_patch.py`; dead ends kept for the record: `gen_fp8_quant_patch.py` +
  `test_fp8q.py` (one-pass per-token FP8 quant), `test_normq.py` (fused gated norm + FP8 quant), `pdl_hc.py` (PDL on
  the HyperConnection chain).
- GDN verify limits (2026-10-17): `bench_verify_cold.py` (server-shaped cold-state timing), `test_verify_warps.py`
  (8 / 16 warps: not bit-identical, slower).
- 2026-10-28 (TOKS_FINDINGS.md, section 2026-10-28):
  - **Deferred-commit race and its fix:** `test_defer_race.py`, `test_defer_scale.py` (`gen_defer_patch.py` updated).
  - **Reply reuse:** `gen_decode_ckpt_patch.py` + `test_decode_ckpt_sched.py`.
  - **CUDA GDN verify:** `gen_gdn_mma_patch.py`, `gdn_mma.cu` / `gdn_mma.py`, `test_gdn_mma.py`, `bench_gdn_mma.py`.
  - **Block verification:** `gen_blockver_patch.py`, `blockver_ref.py`, `test_exact.py`.
  - **Sampler pivot fix:** `gen_topk_pivot_patch.py` + `test_correctness.py`.
  - **QSA null-block fix:** `gen_qsa_null_block_patch.py` + `test_qsa_null_block.py`.
  - **M-RoPE cache:** `gen_mrope_patch.py` + `test_mrope.py`.
  - **Mamba partial-tail fix:** `gen_pr62841_patch.py`.
  - **route-core with singleton mode:** `gen_route_core_patch.py`, `router_sim2.py`, `test_route_single.py`.
  - **Live probes and the e2e analysis:** `probe_dc.py` (decode-ckpt correctness), `probe_dist.py` (reply-end hits),
    `roundtrip_live.py`, `prefill_split.py` (prefill by cause per window of a harness run).
