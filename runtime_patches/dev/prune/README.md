# Expert pruning: find how many routed experts we can drop for KV without losing score

Qwen3.8-Flash-Next on the arcagi3 Kaggle stack (RTX PRO 6000 Blackwell, the `int` config of
`runtime_patches/BEST_CONFIGS.md`). This directory is the whole toolkit: runtime-patch generators, job scripts and analysis
tools, with what was measured so far. Start with **Goal**, **What pruning buys** and **Pipeline**.

## Goal and constraints

- **Goal: the most free KV.** KV buys sessions and tokens on Kaggle, and pruned experts are where the memory is: the routed
  experts are ~94% of the weights.
- **No score loss, and it has to hold on Kaggle's ~110 hidden games.** We only have the 25 public games, so a mask must not
  overfit them. Prune only what is cold across games, keep a margin, and validate on held-out games (cross-validation
  below). The eval score is noisy; see **Measuring**.
- **Prune iteratively,** about +64 experts per layer per step. Routing shifts after a prune, so the next step's statistics
  must come from the pruned model.
- **Scope:** target layers 0-47 only.
  - The MTP draft layer (48) stays whole: it is worth only ~230 KV tokens per expert, and pruning it only changes draft
    acceptance (user decision).
  - The vision tower is not changed (user decision).
- **Platform:** everything runs on this cluster.
  - Final KV and speed numbers come from the RTX PRO 6000, which is the Kaggle GPU.
  - The share-gate eval compares *quality per token*, so it does not depend on speed.

## What pruning buys (measured)

| quantity | value |
|---|---|
| memory per pruned expert per layer | 2.45 MiB (NVFP4; the pruned vs unpruned weights differ by 3.68 GiB at 32/layer) |
| KV per token at the eval config | 11,320 B (`Available KV cache memory` / `GPU KV cache size` in the server log) |
| KV tokens per GiB freed | ~95k |
| unpruned KV, eval config (18 seqs, 184k len, 1M px) | 1,940,656 tokens |
| K=64 uniform mask, same config | 2,688,529 tokens (**+748k, +38.5%**) |

| pruned per layer (48 layers) | freed | KV tokens | vs unpruned | sessions at ~100k |
|---|---|---|---|---|
| 32 (the shipped `target_k32`) | 3.7 GiB | +350k | +18% | ~22-23 |
| 64 | 7.4 GiB | +700-750k | +36-38% | ~26 |
| 96 | 11.0 GiB | +1.05M | +54% | ~30 |
| 128 | 14.7 GiB | +1.4M | +72% | ~33 |

**Pruning does not speed decode.** About 125 rows × top-10 touch nearly all experts every step, and cold experts are
rarely among them (~1% fewer expert reads at K=64). Speed is a separate lever: route-core singleton mode, +16% replay.

## What we know so far (2026-10-30)

- **Eval scores:** share gate, 18 streams, 360k work tokens/game, 25 games, Kaggle limits, ~2.5 h per run.
  - Unpruned: `rs_g2` 59.37, `rs_g3` 63.95 (mean 61.7).
  - K=64 uniform (mask from unpruned eval stats, by mass; +748k KV tokens): `it1_g0` 58.98, `it1_g1` 62.71 (mean 60.85).
    **-0.8 vs unpruned, inside the run noise: K=64 costs no measurable score.**
  - At equal pool fractions K=64 was 3.7-4.3 points behind at 20-40%, then level from 60%. That is noise: identical
    unpruned runs differ by 4.8 points at 22%.
- **Mass vs frequency** (router weight sum vs pick count): the K-masks overlap 93% (Jaccard 0.93 at K=64 and 128). Mass is
  the default.
- **Routing weight cut on eval traffic** (unpruned stats, 2 runs, interim at 25 min/run; the full runs give the same
  within ~0.01%):

  | K per layer | uniform: mass cut | worst layer | global (same total): mass cut | worst layer |
  |---|---|---|---|---|
  | 32 | 0.10% | 0.31% | - | - |
  | 64 | 0.39-0.41% | 1.0% | 0.24% | 0.6% |
  | 96 | 0.91% | 2.6% | 0.63% | 1.3% |
  | 128 | 1.68% | 4.6% | 1.27% | 2.3% |
  | 160 | 2.8% | 7.0% | 2.2% | 3.3% |
  | 192 | 4.2% | 9.7% | 3.6% | 5.1% |
  | 256 | 8.6% | 16.7% | 7.9% | 10.8% |

  **Allocating per layer cuts 25-40% less routing weight than a uniform K for the same memory, and halves the worst layer.**
- **Stability:**
  - Masks fit on one run and scored on the other run cut ~2% more, and the two runs' masks overlap 0.81-0.95. But both runs
    play the same 25 games, so this is NOT a generalization test.
  - The shipped `target_k32`, fit on older (Oct 14) traffic, cuts 0.15% vs 0.10% on today's traffic, and overlaps the
    eval-fit K=32 mask only 0.61. Expect a mask to cut ~1.5x more on new traffic until cross-validation says otherwise.
- **Specialists exist.** Some cold experts are rare overall but dominant when picked.
  - `spec_check.py` on old prefill router dumps, 18k tokens per layer: the K=64-pruned experts are weight > 0.4 picks in
    0.305% of their picks, vs 0.227% for all experts.
  - Examples: layer 9 expert 144 is top-1 in 66% of its picks (max weight 0.65); layer 11 expert 89 is picked by 31% of the
    tokens of one context, yet both are among the 64 coldest overall.
  - Mass cannot tell a few strong picks from many weak ones of the same total. Hence the top-1 / weight-histogram rows
    of the stats. The specialist guard built on them is OFF (decision below): it changes too little to matter.
- **Decision (10-30): rank by mass, allocate per layer in blocks of 32, no guard, no spikes.** Measured on rs2
  (`~/arc3/prune/check_rs2_1030_0544/`, `masks.py` defaults now do exactly this):

  | pruned (KV) | mass, per layer | mass, uniform | w², per layer | guard on (mass, per layer) |
  |---|---|---|---|---|
  | 3072 (+0.70M) | 0.264% cut, worst layer 0.58% | 0.410%, 1.02% | 0.272%, 0.70% | 5 experts swapped, +0.001 |
  | 6144 (+1.40M) | 1.350%, 2.48% | 1.741%, 4.42% | 1.380%, 2.63% | 9 swapped, +0.003 |
  | 9216 (+2.09M) | 3.774%, 5.36% | 4.362%, 9.62% | 3.853%, 5.45% | 57 swapped, +0.012 |
  | 12288 (+2.79M) | 8.193%, 10.01% | 8.798%, 16.55% | 8.365%, 10.39% | 87 swapped, +0.042 |
  | 15360 (+3.49M) | 15.444%, 21.07% | 15.957%, 26.52% | 15.736%, 21.84% | 159 swapped, +0.140 |

  - **Per layer beats uniform** at every size on every measure, most on the worst layer.
  - **Weight²** (Σ weight², estimated from the histogram bins) gives up 2-3% of mass cut for 2-3% less weight² cut and
    about half the strong picks (weight > 0.25) among the pruned ones. Whether that matters is untested (a KL test of the
    experts where the two masks differ would tell); mass stays, as the first-order measure.
  - **The guard** changes <= 1% of the experts and moves the cut by < 0.15 points at every size, and its thresholds
    (30% top-1, 10% strong, 50 picks) have no data behind them: off. The code stays (`--guard-*-share` > 0 turns it on).
- **Eval noise:** about ±2.5 points per run. Two runs per arm only show large effects, so use the eval as the final
  guardrail and the KL probe as the sensitive measure.

## Pipeline

All commands assume `source $PRUNE_DIR/prune_env.sh`. Defaults: `PRUNE_DIR` = this directory, `PRUNE_OUT=~/arc3/prune`,
`PRUNE_REPO=~/arc3/wt_perf`. `py` runs a tool with the runtime's python (torch); give it absolute paths. Jobs run detached:
`setsid nohup $PRUNE_DIR/jobs/X.sh ... > /dev/null 2>&1 < /dev/null &`. Watch `$PRUNE_OUT/status/*.status`. Stop a job
with `jobs/stop.sh NAME GPU`.

### 0. Patches (once per apply.py)

```bash
cd $PRUNE_REPO/runtime_patches
python3 dev/gen_router_stats_patch.py <site-packages of a runtime with router-topk-triton applied> apply.py  # dev-router-stats
python3 dev/gen_mask_patch.py apply.py                                                                        # expert-mask (if missing)
python3 dev/prune/gen_mask_live_patch.py apply.py                                                             # dev-expert-mask-live
py $PRUNE_DIR/test_router_stats.py $PRUNE_REPO/runtime_patches/dev/gen_router_stats_patch.py   # PASS
py $PRUNE_DIR/test_mask_live.py $PRUNE_REPO/runtime_patches/apply.py                           # PASS
```

Already in `apply.py` on the cluster at handoff: `dev-router-stats` (extended), `route-core`, `expert-mask` and
`dev-expert-mask-live`.

### 1. Collect unpruned statistics (+ recordings)

```bash
RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh k0a 2 > /dev/null 2>&1 < /dev/null &
RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh k0b 3 > /dev/null 2>&1 < /dev/null &
```

Each run gives:
- the score;
- `stats/rstats_NAME.pt` (+ `.start.pt`, `.snaps/`);
- `req/NAME/`: ~350 recorded requests with full contexts, ~1 GB.

### 2. Look at the data (CPU)

```bash
py $PRUNE_DIR/tools/compare.py criteria $PRUNE_OUT/stats/rstats_k0a $PRUNE_OUT/stats/rstats_k0b --k 64,128
py $PRUNE_DIR/tools/masks.py --stats $PRUNE_OUT/stats/rstats_k0a $PRUNE_OUT/stats/rstats_k0b --total 3072 \
   --out $PRUNE_OUT/masks/s1_t3072.json --json-report $PRUNE_OUT/masks/s1_t3072.report.json
```

The masks.py report gives:
- the KV freed;
- the routing / mass cut in sample and across runs.

The specialist guard (`--guard-top1-share 0.3 --guard-strong-share 0.1`: keep experts that are top-1 in >= 30% of their
own picks, or weight > 0.25 in >= 10%, with >= 50 picks; the median expert is 3.6% / < 1%) and `spikes.py` (experts
with a one-minute burst) are off by default - see the decision above. Turn them on only with data showing that the
experts they keep matter (a KL test of exactly those experts).

### 3. Per-game statistics (GPU, ~0.5-1 h)

```bash
setsid nohup $PRUNE_DIR/jobs/game_stats.sh k0 2 $PRUNE_OUT/req/k0a $PRUNE_OUT/req/k0b > /dev/null 2>&1 < /dev/null &
# -> $PRUNE_OUT/games/k0/game_<game>.pt
```

### 4. Leave-games-out cross-validation (CPU) - the hidden-games estimate

```bash
py $PRUNE_DIR/tools/cv_games.py --games $PRUNE_OUT/games/k0 --uniform 64,96,128,160,192 --totals 3072,6144,9216 \
   --json $PRUNE_OUT/masks/cv.json
```

- The **held-out** column is the routing weight a mask fit on other games cuts on unseen games.
- **ratio** = held-out / in-sample.
- **Choose** the largest size whose held-out cut (and worst held-out game) stays small: for example the level of the first
  pruning step that scored neutral, with a margin.
- `masks.py --games $PRUNE_OUT/games/k0` adds the worst single game's cut to the report (no guard unless turned on).

### 5. KL sensitivity per layer (GPU) and allocation

```bash
setsid nohup $PRUNE_DIR/jobs/kl_sweep.sh swA 2 $PRUNE_OUT/req/k0a $PRUNE_OUT/stats/rstats_k0a $PRUNE_OUT/stats/rstats_k0b \
  -- --layers 0-23 --ks 128 --max 20 > /dev/null 2>&1 < /dev/null &
setsid nohup $PRUNE_DIR/jobs/kl_sweep.sh swB 3 $PRUNE_OUT/req/k0a $PRUNE_OUT/stats/rstats_k0a $PRUNE_OUT/stats/rstats_k0b \
  -- --layers 24-47 --ks 128 --max 20 > /dev/null 2>&1 < /dev/null &
# then more K levels (--ks 64,192,256) if time allows; then:
py $PRUNE_DIR/tools/allocate.py --sweep $PRUNE_OUT/kl/swA/sweep.json $PRUNE_OUT/kl/swB/sweep.json \
   --stats $PRUNE_OUT/stats/rstats_k0a $PRUNE_OUT/stats/rstats_k0b --games $PRUNE_OUT/games/k0 --total 6144 \
   --out $PRUNE_OUT/masks/alloc6144.json
# check the additivity assumption: measure the whole mask (plan = {"name": mask}):
echo "{\"alloc6144\": $(cat $PRUNE_OUT/masks/alloc6144.json)}" > $PRUNE_OUT/masks/plan.json
setsid nohup $PRUNE_DIR/jobs/kl_sweep.sh swPlan 2 $PRUNE_OUT/req/k0a $PRUNE_OUT/stats/rstats_k0a -- \
  --plan $PRUNE_OUT/masks/plan.json --max 40 > /dev/null 2>&1 < /dev/null &
```

- **The KL probe** is teacher-forced: recorded requests, cut to the system prompt + the last 6 turns, with the recorded
  reply appended; the KL is taken over the reply's positions.
- **Its floor:** base vs base is ~0.106 at T=1, the stack's run-to-run nondeterminism. The sweep measures it in its floor
  passes.
- **Judge a mask by its excess over the floor and the standard errors** (`kl_compare.py`, bootstrap over replies).
- **Calibration:** route-core 6, which visibly changed routing, measured 0.128 against the 0.106 floor.
- **Use a fresh probe set:** probe requests from the current traffic (`req/`), not the Oct 14 `probe_req`.

### 6. Eval the candidate (GPU, ~2.5 h per run, >= 2 runs per arm)

```bash
setsid nohup $PRUNE_DIR/jobs/eval.sh p6144a 0 $PRUNE_OUT/masks/alloc6144.json > /dev/null 2>&1 < /dev/null &
setsid nohup $PRUNE_DIR/jobs/eval.sh p6144b 1 $PRUNE_OUT/masks/alloc6144.json > /dev/null 2>&1 < /dev/null &
cd $PRUNE_REPO && ARC3_REPO=$PRUNE_REPO python3 $PRUNE_DIR/tools/eval_progress.py p6144a p6144b k0a k0b
cd $PRUNE_REPO && ARC3_REPO=$PRUNE_REPO python3 $PRUNE_DIR/tools/score_at_pool.py 0.2,0.4,0.6,0.8 p6144a p6144b k0a k0b
```

- **Check the KV gain:** the status file's `up` line has `GPU KV cache size`.
- **Accept** if the scores sit within the unpruned runs' spread. Compare means; one run swings ±2.5 points.
- **The eval measures quality per token only.** It runs 18 streams at a fixed token pool, so it does not show the extra
  sessions the KV allows. A last check in Kaggle mode can show the throughput gain: the priority gate, a wall-clock limit,
  and `PRUNE_STREAMS` at what the KV holds.

### 7. Next iteration

The eval's statistics come from the pruned model: its columns are the kept experts, in ascending original id.

```bash
py $PRUNE_DIR/tools/masks.py --prev $PRUNE_OUT/masks/alloc6144.json --stats $PRUNE_OUT/stats/rstats_p6144a \
   $PRUNE_OUT/stats/rstats_p6144b --total 3072 --out $PRUNE_OUT/masks/step2.json
```

`--total` / `--uniform` count only the experts added this step. Repeat steps 4-6 for the new mask (cross-validation needs
per-game stats of the pruned model: record its eval with `RECORD_EVERY=10` and rerun `game_stats.sh` with `PRUNE_MASK` set,
or re-score the old per-game stats). Stop when held-out cuts or scores move.

### 8. Ship

- **Mask:** commit it under `runtime_patches/expert_masks/`.
- **Notebook:** `VLLM_ARC3_EXPERT_PRUNE` takes the JSON inline in the notebook env (`BEST_CONFIGS.md`, "Expert-pruning
  mask in a notebook").
- **Sessions:** set them from the new KV (`build_notebook.py` `BEST_SLOTS`; `MAX_NUM_SEQS`).
- **Speed:** the router GEMM has an SM120 plan only for 512 and 480 experts. Other counts use cuBLAS, a couple of us per
  layer. Add plans for the shipped counts (`pruned-router-gemm` / `sm120-gemm-m128`) if it matters.

## Measuring: what each number is good for

| tool | measures | sensitivity | cost |
|---|---|---|---|
| `masks.py` / `compare.py` / `cv_games.py` | routing weight a mask removes (in sample / held-out games) | proxy only (no output effect) | CPU, seconds |
| `kl_sweep.py` + `kl_compare.py` | change of the next-token distribution on real contexts | KL differences of ~0.01 resolvable | 1 GPU, ~1 min per mask |
| `eval.sh` + `eval_progress.py` / `score_at_pool.py` | game score | +-2.5 points per run | 1 GPU, ~2.5 h per run |

## Data formats

- **Stats file** (`dev-router-stats`, `rstats.py`): `{"t", "stats": {layer name: float64 [8, E]}}`, cumulative since server
  start.
  - Rows:
    - row 0: routings;
    - row 1: router mass (renormalized top-10 weights);
    - row 2: [calls, routed tokens];
    - row 3: top-1 picks;
    - rows 4-7: picks with weight <= 0.1 / <= 0.25 / <= 0.4 / > 0.4.
  - Companion files:
    - `FILE.start.pt`: the first dump after the server came up, to subtract;
    - `FILE.snaps/<epoch>.pt`: every dump, float32.
  - Older files (before 2026-10-30 04:30) have 3 rows.
- **Mask:** JSON `{"layer": [pruned ORIGINAL expert ids]}`, target layers 0-47.
- **Pruned-model numbering:** a server pruned with mask M numbers layer L's experts 0..E-1 = M's kept ids in ascending order.
  Use `rstats.to_original`, or `masks.py --prev`.
- **Recorded request** (`record_proxy.py`): `{"t0", "t1", "status", "body", "usage", "finish_reason", "message"}`.
  `body.vllm_xargs.arc_session` = `"<game>-<run id>"`.
- **Per-game stats** (`replay_games.py`): `game_<game>.pt` = `{"t", "game", "requests", "stats"}` (a delta, same rows).

## Files

| path | what |
|---|---|
| `prune_env.sh` | paths, defaults, `start_server` / `stop_server` / `start_proxy` / `patch_list` / `py` |
| `jobs/eval.sh` | eval run with router stats (+ `RECORD_EVERY`) |
| `jobs/stop.sh` | stop a job |
| `jobs/game_stats.sh` | per-game stats from recordings |
| `jobs/kl_sweep.sh` | KL sweep on a live-mask probe server |
| `tools/rstats.py` | stats / mask I/O, numbering, shares |
| `tools/masks.py` | mask builder: mass (default) / count ranking, per-layer bucketed (default) or uniform allocation, iteration; specialist guard (off by default) |
| `tools/compare.py` | masks vs masks, a mask's cut now, mass vs count |
| `tools/spikes.py` | time-spiky experts from the snapshots (not used: see the decision) |
| `tools/replay_games.py` | replay recordings per game against a stats server |
| `tools/cv_games.py` | leave-games-out cross-validation |
| `tools/kl_probe.py` | teacher-forced top-20 logprobs on recorded requests (from `fi071/tools`, repo-relative) |
| `tools/kl_compare.py` | KL / top-1 / dlogprob with bootstrap SE |
| `tools/kl_sweep.py` | per-layer sensitivity |
| `tools/allocate.py` | greedy per-layer allocation from sensitivity |
| `tools/eval_progress.py`, `tools/score_at_pool.py` | eval progress and equal-pool scores |
| `tools/spec_check.py` | per-pick specialist check on `dev-router-dump` logit dumps |
| `gen_mask_live_patch.py`, `test_mask_live.py`, `test_router_stats.py` | the live-mask patch generator, CPU tests |
| `../gen_router_stats_patch.py` | the `dev-router-stats` generator (extended rows) |

## Pitfalls (all hit at least once)

- **Never overwrite a shell script that a running job executes:** bash reads scripts incrementally. Copy to a new name.
- **Process patterns spelled out on an ssh command line match that ssh command** (`pgrep -f` / `kill`). Build patterns from
  variables (`stop.sh` does), or run a script file.
- **Backgrounding:** `a && b && setsid nohup job &` backgrounds the whole chain and keeps the ssh session open. Put
  `setsid nohup job ... &` on its own.
- **Ports:** the ephemeral port range is 2000-65000. The record proxies listen on 65210+GPU.
- **The record proxy needs aiohttp:** run it with the runtime's python (`start_proxy` does). The harness's uv env lacks it.
- **Stats dumps** come every 60 s from the first router call. The start snapshot is the first dump AFTER the server is up,
  so it can contain < 60 s of traffic.
- **`expert-prune` changes the expert count per layer,** so the SM12x MoE kernels compile per distinct count. Bucket
  per-layer counts (multiples of 32).
- **`dev-expert-mask-live` is for the unpruned model only** (ids are original). With a bias the router leaves the fast GEMM
  plan, so it is for probes, not for serving speed.
- **`apply.py --only` is an exclusive set.** `patch_list` builds the full list from `cluster/serve_best.sh`.
- **The eval's long tail:** the last games run alone, slowly. A run takes ~2.5 h, the last ~20 min are 1-2 games.
- **GPUs 0/1 may run production Gemma.** It is deployment `vllm` in `vllm-prod`, patched to TP2 on GPUs 0,1 with Argo
  auto-sync off. Check `nvidia-smi` before starting servers there.

## At handoff (2026-10-30 ~05:45)

These runs were started by the older job scripts. Their data is in the old locations, not under `$PRUNE_OUT`:

| run | what | data |
|---|---|---|
| `rs_g2`, `rs_g3` | unpruned eval, router stats (3-row format) | done: 59.37 / 63.95; `~/arc3/fi071/rstats/rstats_rs_g{2,3}.pt` (+ `.start.pt`) |
| `it1_g0`, `it1_g1` | K=64 uniform (`~/arc3/fi071/rstats/mask_it1_k64.json`), router stats of the 448-expert model (3-row) | done: 58.98 / 62.71; status `~/arc3/fi071/jobs/eval_it1_g*.status`, stats `~/arc3/fi071/rstats/rstats_it1_g*.pt` (+ `.start.pt`) |
| `rs2_g2` | unpruned eval, extended stats (8 rows + snaps), no recordings (its proxy failed) | until ~07:20; `~/arc3/fi071/rstats/rstats_rs2_g2.pt(.snaps)` |
| `rs2_g3` | unpruned eval, extended stats + every 10th request recorded | until ~07:20; `~/arc3/fi071/rstats/rstats_rs2_g3.pt(.snaps)`, recordings `~/arc3/fi071/probe_req_rs2_g3` |

**GPUs 0/1 run production Gemma again** (TP2, restored 05:40 after it1; the spec from before the patch is
`~/arc3/fi071/gemma_deploy_backup_1030_0539.yaml`). Use only GPUs 2/3 unless told otherwise.

Run dirs (traces, `summary.json`) are in `~/arc3/runs/e2e_<name>` (`$PRUNE_REPO/runs` links there). The next steps with
this data:
1. `game_stats.sh` on `~/arc3/fi071/probe_req_rs2_g3`.
2. `cv_games.py`.
3. `masks.py --total 3072` (mass, per layer, no guard) on `rstats_rs2_g2` + `rstats_rs2_g3`.
4. The KL sweep.
5. The step-1 mask's eval.

### Checks run at handoff (real data, all passed)

`apply.py` in `wt_perf` now has `dev-router-stats` (extended), `route-core`, `expert-mask`, `dev-expert-mask-live` and
`expert-prune`; the copy from before `dev-expert-mask-live` is `~/arc3/fi071/port/apply_before_masklive.py`.
`test_router_stats.py`, `test_mask_live.py` and `test_tools.py` PASS.

The tools were run on the real data (the rs2 stats were partial then: ~25 min, 12.6M routed tokens per layer pooled).
The numbers are a reference for what the full data should give:

| check | result |
|---|---|
| `masks.py --uniform 64` on rs2 | 0.402% mass cut, worst layer 1.03% (matches the table above) |
| `masks.py --total 6144` on rs2, guard on | 1.32% mass cut, worst layer 2.42%, per-layer K 32-224 |
| the guard on rs2 | 576 experts protected. Only 6-9 of them would have been pruned: the guard costs almost nothing |
| the pruned set's top-1 share | 1.87% of its picks with the mass criterion vs 2.52% with the count criterion: mass avoids specialists better |
| `masks.py --prev mask_it1_k64.json` on the full it1 stats (448-expert numbering, 54M routed tokens per layer), `--protect` the rs2 guard + spikes | +64 per layer on top of it1 = 128 in all (+0.70M KV tokens, 1.40M vs unpruned). The new experts carry 1.41% of the K=64 model's mass (worst layer 3.53%; 1.42% fit on one run, scored on the other). The guard: 583 protected, 12 would have been pruned |
| that it2 mask vs an rs2 `--uniform 128` mask | Jaccard 0.908 mean, 0.842 worst layer: the K=64 model's traffic reorders ~12 of the 128 per layer |
| `spikes.py` on the rs2_g3 snapshots | 9 spiky experts |
| `replay_games.py --list` on `probe_req_rs2_g3` | 19 games, 110 requests (partial recording) |
| `kl_compare.py` on the 10-27 probes | reproduces the published floor, 0.10609 +- 0.00497 |
| `eval_progress.py`, `score_at_pool.py` | read all six runs |

**The iteration chain (decided 10-30): step 1 is redone from rs2, for correctness.** Every step is chosen only from
the previous step's eval (mass ranking, per-layer allocation in blocks of 32, no guard):

| step | mask | chosen from |
|---|---|---|
| 0 (`b0`) | none: the unpruned baseline on the current harness | - |
| 1 (`s1`) | +3072 experts allocated per layer (`--total 3072`, +0.70M KV) | b0 (K=0): pooled stats of b0_g0 + b0_g1 |
| 2 (`s2`) | `--prev` s1's mask, +3072 per layer (1.40M KV in all) | s1's eval stats (its recordings: per-game cross-validation) |
| 3, 4, ... | the same, +3072 per step | the previous step's eval |

Stop when a step's score drops beyond the noise (two runs per arm; the KL probe as the sensitive measure).
it1 (uniform 64 from the old rs stats) is not part of the chain; its result (no measurable loss at +748k KV) stands as
a reference.

**Restarted 10-30 12:52 on GPUs 0/1** (Gemma at TP 2 on GPU2/GPU3), on the newest harness: arcagi3 main d5cd09f in
the detached worktree `~/arc3/wt_harness` (`PRUNE_HARNESS`; each eval's status names the commit). rs / it1 / rs2 ran
0478463 (d5cd09f rewrites the notes only when a trim would drop the last rewrite), so the chain starts from a new
unpruned baseline: `b0_g0` / `b0_g1` (every 10th request recorded). `~/arc3/prune/prune_chain.sh` then runs steps
1-3 (user: "K=64, then K=128, then K=192" = 3072 / 6144 / 9216 pruned in all): it waits for the previous step's two
evals (stops on a failed one or one without a score), builds `$PRUNE_OUT/masks/sN_t<total>.json` from their stats
(`--total 3072`, `--prev` the previous mask from step 2 on; the total is checked) and launches `sN_g0` / `sN_g1`;
status `$PRUNE_OUT/status/prune_chain.status`. Dry-run on rs2 (step 2 on rs2's stats cut to s1's kept columns):
6144 in all, s1 nested, per-layer counts 64-224. The per-game stats and the KL smoke test are off the critical path (no guard:
the mask does not use them). Per-layer counts serve fine - KV: b0 1,938,537, s1 2,660,987, s2 3,404,623, s3 4,160,971;
scores (g0 / g1): b0 58.52 / 56.01, s1 56.67 / 60.26, s2 58.63 / 62.31, s3 58.21 / 64.97 (no falloff: the s3 mask is
`runtime_patches/expert_masks/s3_t9216.json`, 96-288 per layer). Then `chain/prune_more.sh` (user: "we are doing next
step if there is no falloff"): s4 / s5 / s6 = 12288 / 15360 / 18432 (s6: every layer at the keep-min 128) while the
previous step's mean stays within 3 points (the run-to-run spread) of b0's 57.27; s4 started 10-30 23:44. Sessions:
`jobs/kvcheck.sh` (one server, MAX_NUM_SEQS N, two harness runs of the 25 games = N sessions; metrics every 15 s,
10-min bins) - kv40_s3 / kv38_s3 10-30 23:39. `chain/` holds the chain scripts as run (`~/arc3/prune/`). **dev-router-stats capture race (fixed 10-30
21:20):** the dump thread (pinned copies + a synchronize every ARC3_ROUTER_STATS_EVERY s, from the first eager call)
invalidated a CUDA graph capture when a dump landed in a capture window: s3_g1's first start failed so
(`logs/vllm_s3_g1.capture_fail.log`; relaunched by hand with PRUNE_STATS_EVERY=300). The patch now counts the captures
in progress (`torch.cuda.CUDAGraph.capture_begin` / `capture_end`) and dumps only between them (CPU test with a fake
graph: `~/arc3/fi071/rstats_fix/`). Step 2 by hand (what the chain does):
```bash
M=$PRUNE_OUT/masks; S=$PRUNE_OUT/stats
# per-game stats on the s1 model (PRUNE_MASK: the replay server is pruned like the eval's)
PRUNE_MASK=$M/s1_t3072.json $PRUNE_DIR/jobs/game_stats.sh s1 0 $PRUNE_OUT/req/s1_g0 $PRUNE_OUT/req/s1_g1
py $PRUNE_DIR/tools/masks.py --prev $M/s1_t3072.json --stats $S/rstats_s1_g0 $S/rstats_s1_g1 --games $PRUNE_OUT/games/s1 \
   --total 3072 --out $M/s2_t3072.json --json-report $M/s2_t3072.rep.json
```

**Why per layer after a uniform start would also have worked** (the alternative that was rejected for correctness:
keep it1 as step 1). Checked on the rs2 data (`~/arc3/prune/check_rs2_1030_0544/`):

  | mask, 6144 pruned in all (1.40M KV) | cumulative cut on unpruned traffic | worst layer |
  |---|---|---|
  | it1 uniform 64 + uniform 64 | 1.78% of mass | 4.55% |
  | it1 uniform 64 + per layer 3072 (`it2_t3072.json`) | 1.37% | 2.07% |
  | per layer 6144 from scratch (rs2) | 1.35% | 2.48% |

  it1's uniform first step costs nothing: the per-layer optimum at 6144 gives every layer >= 64 anyway, and 3043 of
  it1's 3072 experts are in it (the other 29 carry 0.024% of the mass). At 9216 only 6 are outside it.
  After it2 the per-layer counts are 64-224 (6 distinct sizes: a few more kernel compiles at startup).
