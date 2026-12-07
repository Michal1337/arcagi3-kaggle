# RTX PRO 6000 Max-Q workstation: setup and experiments

Handoff (2026-10-04, updated 2026-10-13 before the tok/s work) for the agent running on the user's
own RTX PRO 6000 machine. Read [CLAUDE.md](CLAUDE.md) and [README.md](README.md) first: the
competition, the metric and the rules. **Never submit to the leaderboard** (the user does that), and
never commit or publish `data/`.

**Where things stand (2026-10-13): throughput is the lever.** At equal work tokens every harness,
context and checkpoint change of the last week scored within noise, while 2x the work budget gave
+7-8 points with every harness (section 5). The cluster has no RTX PRO 6000 anymore (stud-3 is gone),
so the SM120 kernels and the Kaggle-identical memory can be tested only here or on Kaggle.
The output-changing options (NVFP4 KV cache, FP8 LM head) and KV-aware admission were tested on the cluster on
2026-10-14 - results in [TOKS_FINDINGS.md](TOKS_FINDINGS.md) ("Cluster: quality A/B and KV admission").

## 1. Why this machine matters

| | Kaggle (the submission's GPU) | this machine |
| --- | --- | --- |
| GPU | RTX PRO 6000 Blackwell **Server Edition** | RTX PRO 6000 Blackwell **Max-Q Workstation Edition** |
| memory | 97,887 MiB GDDR7, ~1.8 TB/s | same chip (GB202), same memory |
| power | datacenter card | **300 W cap** |
| driver / CUDA | 580.178.04 / 13.0 | 615.71.09 / 13.4 (newer: fine) |
| host | 48 vCPU, 180 GB RAM | check `nproc`, `free -g` |

- **Same memory, same kernels.** At `GPU_UTIL=0.98` the KV cache should come out at Kaggle's
  1,417,125 tokens with the submission's runtime patches (1,415,595 without them; check the server
  log), and the RTX-only GEMM kernels (`SM120_GEMM=1`) run as on
  Kaggle. Our cluster GPUs (H100/H200) had to emulate both. So **harness A/Bs at a work-token budget
  are exactly Kaggle-like here** (the budget counts tokens, not time, so the slower GPU does not
  matter).
- **Less compute.** Decode is about half memory-bound (expert weight reads, same speed here) and half
  compute (slower under 300 W); prompt processing is compute-bound. Expect lower tok/s than Kaggle.
  **Measure the ratio first** (section 3). tok/s trade-offs that depend on compute (MTP depth,
  batch sizes) may come out differently here: confirm any tok/s winner on Kaggle.

## 2. Setup

Needs: Linux x86_64, ≥ ~200 GB RAM (the per-layer embedding table, 95 GB, lives in pinned CPU
memory), ~250 GB of disk (local NVMe: model loading reads ~170 GB and is disk-bound), `uv`, the
user's Kaggle API token (`~/.kaggle/kaggle.json`, competition rules accepted), `pigz` (optional).

```bash
ARC3=$HOME/arc3                  # anything with ~250 GB
# 1. repo, harness venv, the 25 public games (data/ is gitignored, never commit it)
git clone https://github.com/Michal1337/arcagi3-kaggle.git && cd arcagi3-kaggle
uv sync
bash scripts/download_data.sh
# 2. the model the submission serves (~170 GB): Qwen3.8-Flash-Next mixed NVFP4/FP8 + NVFP4 MTP head
kaggle models instances versions download \
  lordhansolo/qwen3-8-flash-next-mixed-nvfp4-fp8/PyTorch/hf-mixed-mtp-nvfp4/1 \
  -p $ARC3/models/hf-mixed-mtp-nvfp4 --untar
#    (the directory must contain config.json, model.safetensors.index.json, chat_template.jinja)
# 3. the serving runtime: vLLM nightly e9757321 image layers + the 2nd-place overlay
kaggle datasets download lordhansolo/vllm-main-e975732-arc3 -p $ARC3/lord_rt_dl --unzip
uv run python scripts/install_runtime.py $ARC3/lord_rt_dl $ARC3/lord_runtime
#    (prints LORD_RUNTIME=... LORD_RT=... - the second is the directory of the overlay's applier)
```

`scripts/install_runtime.py` is a port of the notebook's runtime cell (in `scripts/build_notebook.py`,
the code around `runtime-manifest.json`): it has not run outside Kaggle yet - if the layer layout
surprises it, the notebook code is the reference.

Start the server ([cluster/lord_serve.sh](cluster/lord_serve.sh), host mode; its cluster defaults are
all overridden by these variables):

```bash
uv python install 3.12           # the runtime's interpreter version (if not there yet)
export SERVE_MODE=host FLASHNEXT_MODEL=$ARC3/models MODEL_SUBDIR=hf-mixed-mtp-nvfp4 \
  LORD_RUNTIME=$ARC3/lord_runtime LORD_RT=<the LORD_RT printed above> \
  PYTHON=$(uv python find 3.12) \
  MAX_PIXELS=1048576 MAX_MODEL_LEN=139264 MAX_NUM_SEQS=14 GPU_UTIL=0.98 \
  RUNTIME_PATCHES=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,arc3-sm120-fp8-gemm,qsa-fused-prepare,draft-head-fp8 \
  MTP_INDEX_SHARE=1
mkdir -p runs/logs
cluster/lord_serve.sh 0 18123 > runs/logs/vllm_maxq.log 2>&1 &
until curl -sf http://127.0.0.1:18123/v1/models > /dev/null; do sleep 10; done
grep -E "Loading weights took|GPU KV cache size|init engine" runs/logs/vllm_maxq.log
```

- These are the submission's settings: MTP3 (default), 14 sequences, 110k context + 24k reply,
  15 px frames with their rulers (`MAX_PIXELS=1048576` = 1024 x 1024; less shrinks them), FP8 KV, prefix
  caching, 512 images per prompt, `reasoning_effort` xhigh (`CHAT_KWARGS` overrides).
- **The last two variables matter**: without them `lord_serve.sh` applies only the patches marked
  default in [runtime_patches/apply.py](runtime_patches/apply.py) (b12x-shared-workspace) and no
  index share, while the notebook (`build_notebook.py` `RUNTIME_PATCHES`, `MTP_INDEX_SHARE`) serves
  all nine with index share. That is ~5% of decode tok/s, so a baseline without them is not the
  submission's.
- The runtime is CPython 3.12 site-packages: the server needs a 3.12 interpreter (`PYTHON`). If
  imports fail on the host's glibc, run it in a container with a newer base.
- Startup is ~10-15 min (weights are read from disk). Expect `GPU KV cache size: ~1,417,125 tokens`.

Smoke test (one game, 5 min): `uv run python scripts/run_agent.py --llm-url http://127.0.0.1:18123
--games ls20 --concurrency 1 --max-seconds 300 --vision-scale 15 --context-tokens 110000
--temperature 0.6 --name maxq_smoke`. Runs write
`runs/<name>/` (one `<game>.jsonl` trace per game, `summary.json`, the model's files).

## 3. First experiment: tok/s here vs Kaggle

[scripts/bench_harness.py](scripts/bench_harness.py) runs the Kaggle sweeps' base workload against the
running server - the 25 public games in the competition gateway's order, 14 at a time, each from its
start, 25 minutes - and averages the server log's stats lines of that window exactly like the sweep
(minus the first 3 minutes), plus `nvidia-smi dmon` SM / memory activity:

```bash
uv run python scripts/bench_harness.py --llm-url http://127.0.0.1:18123 \
  --server-log runs/logs/vllm_maxq.log --name maxq_base
# -> BENCH {"gen_tps": ..., "prompt_tps": ..., "running": ..., "prefix_hit_pct": ..., "acceptance": ...}
#    generation ... tok/s = ..% of Kaggle's base
```

Run it twice (run-to-run ~2%). For a server-config comparison, restart `lord_serve.sh` with the
changed variables and run it again on a fresh server.

The default window is now 8 minutes (an A/B screen against a control of the same length on the same
card, or with the cards swapped: the cards differ by a few percent under the 300 W cap); `--minutes
25` for the comparison with Kaggle. Two more tools from the patch work:
[scripts/replay_bench.py](scripts/replay_bench.py) replays a fixed snapshot of 14 recorded requests
(recorded through `scripts/record_proxy.py`) for a deterministic decode tok/s, which is the right
benchmark for a kernel change that should not change the outputs; [scripts/profile_under_load.sh](scripts/profile_under_load.sh)
takes a torch profile of 60 decode steps under the bench workload.

Kaggle reference - the first 25 minutes of the full eval runs a / b (v4.2 harness, 2026-10-02), the
same situation as the benchmark (every slot busy): generation **897.3 / 892.9 tok/s**, prompt ~2,400
tok/s, running 13.75 of 14, prefix hits ~91.5%, MTP acceptance 2.74 tokens per step. The ratio
(Max-Q / 895) is the conversion factor for every later number here. (The Kaggle sweeps' 858-887 tok/s
are lower because of how the sweep scheduled its games - see section 5.) **This reference predates the
runtime patches and the index share** (+5.2% here, acceptance 2.74 -> 2.78). No Kaggle run with all
14 slots busy has been measured since: the commit runs play only 3 games (v29-v36: 377-456 gen tok/s
at 3 games, MTP acceptance 2.7-2.9). A full-load Kaggle number needs an eval kernel (`build_notebook.py
--eval a`, ~2.4 h of the user's GPU quota).

## 4. Harness A/Bs at equal work tokens

Budgets in work tokens (generated + 0.056 x uncached prompt tokens; [gate.py](src/arcagi3/agent/gate.py))
make the GPU's speed irrelevant: a 4,009 s Kaggle-share game spent ~290k at 14 games x FP8 KV (895 gen
tok/s); since 2026-10-15 the budget is **360k**, the share at the `--best int` serving (22 games, 1,189 gen
tok/s in the first 22 min on Kaggle, ~1.24x assumed for a whole run). The cluster's arm setup
([cluster/agent_run.sbatch](cluster/agent_run.sbatch)) as one command:

```bash
uv run python scripts/run_agent.py --llm-url http://127.0.0.1:18123 --concurrency 14 \
  --max-seconds 36000 --vision-scale 15 --context-tokens 110000 --temperature 0.6 \
  --gate share --pool-per-game 360000 \
  --max-work-tokens 360000 --name maxq_ctl_a                        # + the arm's flags
```

A run is 25 games x 360k ≈ 9M work tokens (~7.7M generated): at the measured tok/s, a few hours.
(Every result below is at 290k: compare new arms only with a control at 360k.)

Status 2026-10-13: harness A/Bs run on the cluster (Eden / Helios: H100 / H200 / GH200), so this
machine is free for the tok/s work. The submission's harness is v29 (commit c612f32, an
ancestor of main; the scheduling tweak of kernel v36 is c128cb5 on `sub/v29-sched`). For tok/s
benchmarks the harness version matters little, but run both arms of an A/B from the same checkout. Controls at 290k:
v29 57.5 (n=6), v30 58.1 (n=4); run-to-run SD ~3-6. The 2x-budget runs (580k work a game) scored
66.8 / 67.2 (v29) and 65.5 (v30), +7-8 points with any harness and any context length (110k or 229k).
Neither notes consolidation (-10) nor a world model (-7 to -15), a report hook, long context, the
NVIDIA NVFP4 checkpoint (59.7, equal) or a single-message harness (12) helped.

- Noise: run-to-run SD is ~2.6 points (H200, work tokens) to ~6 (Kaggle, time) on 25 games, and
  single games swing by 30-70 points. Two seeds per arm minimum; compare levels too.
- Scores: `run_agent.py` prints `score X over 25 games` (the official offline scorecard) and writes
  `summary.json`. **Do not set `ONLY_RESET_LEVELS=true`**: the offline scorecard then never
  registers the run (prints 0.00). The harness itself refuses the one RESET that would restart the
  whole game.

## 5. tok/s: what is known, what is left

From the Kaggle sweeps (`build_notebook.py --sweep`, 25-min windows; see `analysis/prof_trace.py`):

- MTP3 is best: MTP0 -35%, MTP2 / MTP4 equal, MTP5 -8%.
- `--max-num-batched-tokens 8192` **hangs** the server (requests never complete); 4096 works, no gain.
- More concurrency looked worse (16-18 games: gen 700-815 vs 886 tok/s, prefix hits down, prompt work
  up 60-170%), **but that comparison is confounded**: the sweep played all 25 games in a 25-minute
  window, so the share scheduler gave each game a 14-minute share (16 / 18 slots: 16 / 18 minutes);
  the second wave had fewer games than slots and new games started mid-window - about 12.3 of 14
  slots ran on average, and the confound differs per slot count. Real runs keep ~13.3-13.9 of 14
  running. **More slots do not fit the KV cache at 110k context**: at 14 games the KV is already
  86-90% full in the steady state (p90 92-95%, max 98-99%, requests waiting in ~5% of samples; the
  first 25 minutes only ~70%), so 16 games would need ~100% - a 25-minute benchmark cannot show it.
  More games need a shorter context or trim keep (full runs: 16 x 110k keep 0.4 = 49.8 / 44.6,
  16 x 96k = 37.5 / 51.4 vs 14 x 110k 54.1 / 54.6 - no gain). Sizing rule: games x ~0.8 x context
  <= ~90% of the KV pool (1,417,125 tokens).
- CUDA graphs are worth 2.2x (eager 385 tok/s).
- A decode step (~34.5 ms at ~44 tokens, MTP3 x ~12.4 sequences in that profile): routed-expert NVFP4 grouped GEMMs
  ~50% (at about the memory bandwidth), split-K + dense FP8 GEMMs ~14%, GDN RecoverSSM ~5%, BF16
  lm_head ~3%, QSA attention ~3%, GPU idle between steps 6.6%.
- Value (2026-10-13): 2x the work budget = **+7-8 points** at 290k (v29 57.5 -> 67.2 / 66.8, v30
  58.1 -> 65.5; the older +11.6 / +13.5 came from older harnesses). The 290k budget is the Kaggle
  share at v4.2's ~895 tok/s (31,500 s x 14 / 110 = 4,009 s a game), so X% more tok/s on Kaggle =
  a budget of 290k x (1 + X): **+10% tok/s ≈ +1 cluster point ≈ +0.7 on the LB** (LB ≈ 0.65 x the 25
  public games). One LB submission has an SD of ~4, so a tok/s gain never shows on the LB: measure tok/s.
- What to speed up: a game's work is ~85% generated tokens (work = generated + 0.056 x uncached
  prompt; ~91% prefix hits), so decode tok/s at ~14 busy slots is what counts.
- **Runtime patches (2026-10-04/05, here)**: [runtime_patches/apply.py](runtime_patches/apply.py), nine
  decode-step patches, the six bit-identical ones +3.6%, all nine with `MTP_INDEX_SHARE` (the draft
  steps reuse step 0's QSA top-k) **+5.2%** (replay A/B on 4 cards; acceptance 2.736 -> 2.783).
  `topk-compact-verify`: no end-to-end gain (opt-in, off). In the notebook since kernel v29: Kaggle
  commit runs show all nine applied and the stress test passes.
- MTP3: acceptance ~2.8 tokens per step, by draft position ~0.77 / 0.57 / 0.40. MTP3 also beat
  MTP4 / MTP5 on Kaggle (2026-10-03).
- **GPU memory headroom is ~0.7 GB**: the commit run's stress test (14 x ~100k-token prompts) peaks at
  96,989-97,171 MiB of 97,887. Memory a change allocates after vLLM sized the KV cache (lazy
  workspaces) runs the card out at 0.98; that is what b12x-shared-workspace fixed. Long contexts need
  more QSA indexer workspace in the prefill (229k on an 80 GB H100 OOMed at 0.98 and ran at 0.92); 110k
  here is fine.

Checkpoints: ours (lordhansolo's Kaggle model, primitive-ai's mixed compressed-tensors: NVFP4 experts,
FP8 attention, BF16 PLE table 102 GB in pinned host memory; 77.5 GB on the GPU) vs NVIDIA's NVFP4
(ModelOpt MIXED_PRECISION: BF16 attention, FP8 MTP, FP8 PLE 51 GB; 81.3 GB on the GPU, so less KV):
equal in games (Eden 2026-10-12: 59.7 vs 58.1). NVIDIA's halves the host RAM and the PLE read at setup,
but it needs a runtime that loads ModelOpt mixed precision and a Kaggle model upload.

**A new vLLM version (the planned work).** vLLM 0.30's release notes list native Qwen3.8-Flash-Next
work (separate prefill / decode QSA indexer kernels, fused PLE kernels, a merged K/V projection, an FP8
indexer cache, b12x FP4 MoE on SM120) and adaptive verification for draft-model speculators (#52228);
none of it has been tried here. What a new runtime has to keep or replace:
- the overlay's pieces (`lord_serve.sh` header): GDN RecoverSSM (MTP verification without
  per-draft state blocks), Mamba align-state retention for multi-turn prefix reuse (our ~91% prefix
  hits), SM120 small BF16 GEMMs, exact C14 / MTP3 CUDA graphs, the input embedding in pinned host
  memory, the 32k draft vocabulary; and the 102 GB PLE table must stay in host memory
  (`--engram-config '{"cpu_offload": true}'`; 180 GB RAM on Kaggle);
- our nine patches are exact-text edits of this runtime: on another version apply.py stops at the
  first file that has neither the old nor the new text, and the notebook then serves stock ("runtime
  patches NOT applied"). Re-port the ones the new version still needs, and compare against the patched old runtime.
  The baseline is not stock.

Kaggle constraints for any runtime the submission serves:
- no internet: the runtime comes from a Kaggle dataset (ours would be new; the user's call);
- the notebook image is pinned to Python 3.12 (Kaggle's default moved to 3.13 on 2026-10-02 and
  broke the runtime);
- **driver 580.178.04 / CUDA 13.0 on Kaggle vs 615.71.09 / 13.4 here**: a build that needs a newer CUDA
  works here and fails there, so check what the wheels were built against;
- setup (unpack + server start) must fit ~10 min: now 445-517 s (runtime unpack ~63 s, weights
  190-260 s through the notebook's shard window, engine init ~72 s);
- a commit run (`build_notebook.py` -> `kaggle_submit.py push --wait` -> `log`) before the user
  submits: the patches line, KV size, stress test, tok/s, `GATEWAY SCORE`.

Also left to try: higher MTP acceptance (temperature 0 accepts 2.95 vs 2.77 tokens per step, quality
equal within noise on 2 runs; a trained or fine-tuned MTP head), fewer tokens per level (`CHAT_KWARGS` with
`reasoning_effort` high instead of xhigh - a quality A/B at equal work tokens, on the cluster), kernel
work (idle gaps, RecoverSSM). Profile with vLLM's torch profiler (`--profiler-config`, see the sweep
cell in `build_notebook.py`, or `scripts/profile_under_load.sh`) and read it with
`analysis/prof_trace.py`. Because of the 300 W cap, confirm compute-sensitive winners on Kaggle (2
Kaggle GPU sessions at a time; the user's weekly GPU quota).

## 6. Gotchas

- The prefix-match unit must divide the KV block size, which depends on MTP: MTP3 128 (default),
  MTP4 112 (the script picks it), MTP0 / MTP2 need `PREFIX_UNIT=16` (block 1648), MTP5 needs
  `--block-size 1920` (not wired into `lord_serve.sh`; `build_notebook.py` has it).
- `DRAFT_VOCAB=1` and `RECOVERSSM=1` are for one GPU (the defaults at TP 1).
- 15 px frames need `MAX_PIXELS=1048576` (1024 x 1024 with the rulers, since 2026-10-05; 10 px: 495616).
- Never set `ONLY_RESET_LEVELS=true` (see section 4).
- `runs/`, `outputs/` and `data/` are gitignored. Keep traces of every run; they feed the analysis
  tools ([analysis/README.md](analysis/README.md)).

## 7. Where things are

- Harness: `src/arcagi3/agent/` (`loop.py` play loop and trims, `session.py` tools and notes,
  `gate.py` share / priority scheduling, `prompts.py`).
- Submission: `submission/my_agent.py` (the priority gate; no harness switches since 2026-10-29),
  `scripts/build_notebook.py` (`--harness`, `--best`, `--kv-fp4`, `--lm-head-fp8`, `--slots`, `--sm12x-moe`,
  `--embed-apply`, `--commit-no-model`, `--eval`, `--sweep`), `scripts/kaggle_submit.py`.
- Current submission state (2026-10-13): kernel v36 = the v29 harness + the priority gate's tail from
  the level weights (`build_notebook.py --harness c128cb5`), public LB 34.03.
  The plain v29 notebook drew 34.59 / 42.66 / 39.50 (mean ~38.9; one submission's SD is ~4), v30
  (kernels v33 / v34) 36.26 / 37.14. All of them serve the runtime of section 2 with the nine patches
  and index share, MTP3, 14 x 110k, T 0.6, 15 px frames, KV 1,417,125; since v34 the notebook's shard
  window also covers the PLE shards (setup ~450 s, was up to ~1,270 s).
- Cluster workflow: `cluster/`.
