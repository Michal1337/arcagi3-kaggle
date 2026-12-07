"""Build the Kaggle submission notebook from submission/my_agent.py + our harness package.

Writes submission/build/{submission.ipynb, kernel-metadata.json}. Based on the official
ARC-AGI-3-Kaggle-Starter / "Stochastic Goose" sample. Both phases run the *same* client
path: the framework's ``main.py --agent myagent`` in online mode against a gateway.

The agent (submission/my_agent.py) runs our LLM harness (src/arcagi3, embedded in the
notebook as a base64 tarball) against a local vLLM server set up like the 2nd-place Milestone-2
notebook (cluster/lord_serve.sh): the 6 layers of the vLLM nightly image e9757321 (Kaggle dataset
lordhansolo/vllm-main-e975732-arc3) are extracted to /tmp, their overlay applied, and the host
python serves primitive-ai's mixed NVFP4/FP8 Qwen3.8-Flash-Next with its NVFP4 MTP head (Kaggle model
lordhansolo/qwen3-8-flash-next-mixed-nvfp4-fp8).

- Competition rerun (KAGGLE_IS_COMPETITION_RERUN set): the gateway is Kaggle's sidecar at
  http://gateway:8001 serving the hidden games; it records every action and emits
  submission.parquet itself.
- Save & Run All (commit): we start a stand-in gateway (``arc_agi`` ``listen_and_serve``
  in competition mode) on 127.0.0.1:18001 serving the 25 public games, so a commit run
  tests the full rerun path and prints the public-game scorecard, without spending a
  submission. Then a dummy submission.parquet is written so the commit is accepted.

    uv run python scripts/build_notebook.py --accelerator cpu
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
AGENT_SRC = ROOT / "submission" / "my_agent.py"
PKG_SRC = ROOT / "src" / "arcagi3"
BUILD_DIR = ROOT / "submission" / "build"
KERNEL_ID = "majkel1337/arcagi3-submission"
COMPETITION = "arc-prize-2026-arc-agi-3"
# The notebook image, pinned: our runtime (the vLLM image's layers) runs on the notebook's Python
# 3.12; Kaggle's default image moved to Python 3.13 on 2026-10-02 (torch's C extensions then fail
# to load and vLLM never starts). This is the image the eval-a/b runs used that day.
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

# The serving runtime: the 2nd-place Milestone-2 vLLM (lordhansolo, public LB 23.84;
# cluster/lord_serve.sh): the nightly image e9757321 (Kaggle dataset lordhansolo/vllm-main-e975732-arc3:
# its 6 layers + their 32-file overlay with its verifying applier - GDN RecoverSSM = MTP without
# per-draft state blocks, multi-turn Mamba prefix reuse, SM120 small GEMMs, embed_tokens in pinned
# host memory) serving primitive-ai's mixed NVFP4/FP8 checkpoint with its NVFP4 MTP head (their
# Kaggle model): MTP3 with their 32k draft vocabulary, 14 sequences, FP8 KV + FP8 indexer, util 0.98.
MODEL_SOURCE = "lordhansolo/qwen3-8-flash-next-mixed-nvfp4-fp8/PyTorch/hf-mixed-mtp-nvfp4/1"
DATASET_SOURCES = ["lordhansolo/vllm-main-e975732-arc3"]
MODEL_CONFIG_SHA = "0c43d958da688a28617e83f12f42b0a0471a17729faecca7a478b4db91b86965"
# Our serving files come from one Kaggle dataset (scripts/serving_dataset.py: SERVING_DATASET): the
# runtime patches (runtime_patches/apply.py), the MTP draft vocabulary (their configs/draft_vocab_32k.json:
# the draft proposes from these 32k token ids, the target still verifies against the full LM head), the
# expert-pruning masks and FlashInfer 0.7.1's wheels. The notebook checks them against the hashes of
# this build (SERVING_MANIFEST) and stops on a mismatch: push the dataset before the notebook.
_spec = importlib.util.spec_from_file_location("serving_dataset", ROOT / "scripts" / "serving_dataset.py")
serving_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serving_dataset)
SERVING_DATASET = serving_dataset.SERVING_DATASET
SERVING_MANIFEST = serving_dataset.manifest()
# --sm12x-moe: the routed experts on FlashInfer 0.7.1's SM12x NVFP4 MoE (runtime_patches sm12x-moe +
# router-topk-triton, VLLM_ARC3_SM12X_MOE=1, --moe-backend flashinfer_b12x). FlashInfer 0.7.1 replaces
# the image's 0.6.18.post1, from the dataset's 5 wheels (pip --target, no deps) - never without the
# SM12x MoE: 0.7.1's CUTLASS MoE path is ~20% slower and its startup autotune runs out of memory at
# GPU_UTIL 0.98.
SM12X_PATCHES = ("sm12x-moe", "router-topk-triton")
MTP_TOKENS = 3
# our decode-step patches on top of the runtime (runtime_patches/apply.py, run after their overlay):
# all nine with MTP_INDEX_SHARE (the draft steps reuse step 0's QSA top-k) ~+5.2% decode tok/s on the
# RTX PRO 6000 Max-Q (replay A/B, 4 cards, 2026-10-04; acceptance 2.736 -> 2.783); the six
# bit-identical ones alone +3.6%. All or nothing: a runtime they do not match stays stock
RUNTIME_PATCHES = (
    "b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,"
    "shared-after-router,arc3-sm120-fp8-gemm,qsa-fused-prepare,draft-head-fp8"
)
MTP_INDEX_SHARE = True
# (A/B, perf/qwen38-toks) the QSA KV cache in NVFP4 (runtime_patches qsa-kv-nvfp4 + kv-copy-chunked,
# qsa-fused-prepare off): 1.57x KV tokens at equal decode speed, MTP acceptance -2% - --kv-fp4
KV_FP4 = False
# (A/B) the target LM head as E4M3 rows (runtime_patches lm-head-fp8, the BF16 head freed): ~+2% decode
# tok/s, +0.63 GB of KV; changes outputs - --lm-head-fp8
LM_HEAD_FP8 = False
# --best fp8|int: the two serving configurations measured on the RTX PRO 6000 (runtime_patches/BEST_CONFIGS.md,
# cluster/serve_best.sh), both on FlashInfer 0.7.1's SM12x MoE (the serving dataset's wheels), MTP3 + index share, the
# LM head restricted to 96k ids (lm-head-subset: ~1 token in 30-70k the model would emit becomes impossible).
# fp8: FP8 KV + the kernel patches, 14 games (replay +1.6% at 14 contexts). int: QSA KV as INT K5/V6 (the MTP
# draft layer K7/V4), 32 experts per layer pruned (since 2026-10-31 the s3 mask), probabilistic MTP drafting, 22 games: +18%
# generated tok/s end-to-end vs the served config at 14 (60 min, 0 preemptions, KV peak ~98.5% of 2.22M);
# Eden H200 games (2026-10-15, INT + pruning, 3 runs each): 58.1 vs control 58.3, work per level x0.90-1.01
BEST_BASE = (
    "b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,"
    "arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton"
)
BEST_PATCHES = {
    "fp8": BEST_BASE + ",qsa-fused-prepare,qsa-fp8-retune,sm120-gemm-m128,lm-head-subset",
    "int": BEST_BASE + ",router-topk-any,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,sm120-gemm-m128,lm-head-subset,"
    "expert-prune,mtp-prob-draft-vocab,qsa-shared-topk,gdn-deferred-commit,pruned-router-gemm,sm12x-direct-graph,"
    "moe-add-combine,decode-retune,aux-stream-priority,qsa-tables,"
    "decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528,"
    "junction-pin,reply-token-pin,tool-call-roundtrip,session-retention",
}
BEST_PATCHES["nvfp4"] = BEST_PATCHES["int"]  # (2026-10-31: int with the QSA K/V cache in plain NVFP4)
# (2026-10-16, perf/qsa-kv-int 252f988) int + gdn-deferred-commit (VLLM_ARC3_GDN_DEFER=8 history entries,
# bit-exact, ~+1.5% steps/s) + qsa-shared-topk (+176 MiB KV) + the LM-head base vocabulary (fewer impossible
# tokens, same speed) + qsa-tables (the INT read's configs tuned on Kaggle's GPU: --tune-qsa / the dataset's table)
# (2026-10-17, perf/qsa-kv-int faebb4a) + the decode bundle (pruned-router-gemm, sm12x-direct-graph, moe-add-combine,
# decode-retune, aux-stream-priority: +1.3% e2e on the 300 W card) and a 2560-token prefill chunk on int: one
# 2304-token hybrid KV block + decode room (align mode splits prefill at block boundaries; +1.3% e2e, -0.46% KV)
# (2026-10-29, perf/qsa-kv-int a4e831e) int = candidate C: + reply reuse (decode-ckpt: a GDN checkpoint at the
# reply's last 128-token boundary, needs the speculative config's disable_eagle_block_drop), the CUDA GDN verify
# (gdn-verify-mma: nvcc builds it at start, else the Triton verify), mrope-headroom, pr-62841, pr-62596-fallback,
# pr-59528 and the shared-prefix GDN checkpoint: +10.9 / +9.1% gen tok/s (22 games, 20 min); the gdn-deferred-commit
# race fix (a4af5cd: 1-2 requests' GDN states corrupted per step at >= 8 rows since 2026-10-16) is in apply.py
# (2026-10-29 evening, perf/qsa-kv-int b0a2c6f) int = PS: + junction-pin (a game's first call resumes at the system
# prompt's end), reply-token-pin (the model's own token ids for its earlier replies: a re-tokenized reply no longer
# stops the hit inside it), tool-call-roundtrip, session-retention (with the harness's session tags a waiting game's
# context is evicted last; the harness must send them: main's since 2026-10-29, 9123a55): +1.3% and +1.65% gen
# tok/s, 0 whole-context re-prefills (22 games, 20 min, both card orders)
BEST_SLOTS = {"fp8": 14, "int": 38, "nvfp4": 45}  # (2026-10-31, s3 mask: the KV capacity at ~107k tokens per game -
# INT 4.12M tokens at GPU memory 0.98, NVFP4 4.91M at 0.96; int was 22 with k32)
BEST_BATCHED_TOKENS = {"int": 2560, "nvfp4": 2560}
GDN_DEFER = 8
LM_HEAD_SUBSET = 96_000  # token ids kept in the LM head (the draft vocabulary's first)
LLM_PORT = 18123
TIME_LIMIT_S = 9 * 3600  # Kaggle notebook limit
# 15 min for setup and closing, 8 h 45 min for the games: the games' hard deadline is CLOSING_S
# before the limit (in-flight replies are cut off there, then the scorecard closes), so setup
# (runtime unpack + vLLM start) must fit in SETUP_TARGET_S - the notebook prints both.
CLOSING_S = 5 * 60
SETUP_TARGET_S = 10 * 60
SLOTS = 14  # games played at once = the server's sequences (its MTP3 CUDA graphs are sized for 14)
# the agent's context budget (submission/my_agent.py CONTEXT_TOKENS). Cluster 2026-10-01 (25 public
# games, Kaggle's share of time per game): 9 x 160k 39.94 / 14 x 110k (M) vs 25 x 56k 36.22 - long
# contexts get a level for ~42k tokens vs ~70k; 14 x 0.8 x 110k fills ~87% of the 1.41M KV pool
CONTEXT_TOKENS = 110_000
REPLY_TOKENS = 32_768  # submission/my_agent.py MAX_REPLY_TOKENS (as on the cluster)
# vLLM rejects a prompt over max-model-len - max_tokens. The trim-notes request (harness
# --trim-notes) carries the context + the reply that overfilled it (up to REPLY_TOKENS) + its tool
# results and the request (8192), and asks for a whole reply: a multiple of 4096, 110k -> 184,320
# (Eden 2026-10-18 at 139,264 with 32k replies: 14% of the notes requests at 110k were rejected)
MAX_MODEL_LEN = -(-(CONTEXT_TOKENS + 2 * REPLY_TOKENS + 8192) // 4096) * 4096
TEMPERATURE = 0.6  # submission/my_agent.py TEMPERATURE (H200 pair: 0.6 51.99 vs 1.0 45.65)
# frame image px per cell (submission/my_agent.py VISION_SCALE). Cluster 2026-10-02 (14 x 110k, T 0.6):
# 10 px 54.08 / 54.60 vs 8 px 47.53. The server's max_pixels = the whole image (perception.image
# FRAME_STYLE: the 64 x 64 grid + 32 px rulers on each side, 704 x 704 at 10 px) - it was the grid
# alone, and vLLM shrank the 662 px image to 640 (cells 9.7 px) until 2026-10-05
# Coordinate reading from the image (scripts/image_bench.py, 150 questions, 2026-10-05): exact box
# 10 px 25%, 12 px 28%, 15 px 39% (p < 0.001 vs 10), 20 px 43% (n.s. vs 15, +64% image tokens)
VISION_SCALE = 15
MAX_PIXELS = (64 * VISION_SCALE + 64) ** 2
MAX_NUM_SEQS = 14
GPU_UTIL = 0.98
MAX_BATCHED_TOKENS = 2048
# a decode step carries MAX_NUM_SEQS x (1 + MTP_TOKENS) tokens: CUDA graphs up to that, a multiple of 8
CUDAGRAPH_CAPTURE = -(-MAX_NUM_SEQS * (1 + MTP_TOKENS) // 8) * 8
# the prefix-cache match unit must divide the hybrid KV block size, which grows with the MTP drafts
# (Kaggle 2026-10-03: MTP4 = 1680-token blocks, 128 rejected; MTP0 and MTP2 = 1648); others: the server
# cell retries (one wasted model load, ~9 min)
PREFIX_MATCH_UNIT = {0: 16, 2: 16, 3: 128, 4: 112}
# and the QSA cache's ring (12) must divide it too: MTP5's 1696 fails an assertion, so a larger block
# (vLLM pads the Mamba state to it): 1920 = the smallest >= 1696 divisible by 12, 16 and 128
BLOCK_SIZE = {5: 1920}
# The harness: src/arcagi3 and submission/my_agent.py are packaged from this commit (--harness;
# "worktree" = the working tree), with CONTEXT_TOKENS, the reply cap, TEMPERATURE, VISION_SCALE and
# the LLM retries substituted. Since the 2026-10-29 consolidation main's harness is v43 (33fd173, LB
# 45) + session tags, without A/B switches; older harnesses (kernels up to v48) need the
# build_notebook.py of their time (agent_source refuses them).
HARNESS_COMMIT = "HEAD"
# The client retries a failed request with 2, 4, 6, ... s sleeps (the game's deadline still applies).
# (No vLLM watchdog / restart since 2026-10-20, at the user's request; the scorecard closes after 15
# min without an action in any game.)
LLM_RETRIES = 40
# Commit runs are a quick pipeline check, not a benchmark: one model load, the stress test, a few
# public games played concurrently for COMMIT_MINUTES (~20 min incl. setup; the user, 2026-10-04).
COMMIT_GAMES = ("ft09", "vc33", "su15")
# --eval NAME: a commit run that evaluates the agent instead (cluster down, 2026-10-02): all 25
# public games, each with the rerun's time per game (31,500 s of games x SLOTS / 110 games =
# 4,009 s at 14 slots, as the cluster runs), the traces in the output
# (arc3_traces.tgz); kernel majkel1337/arcagi3-eval-NAME, so two can run at once.
EVAL: str | None = None
PUBLIC_GAMES = 25
COMMIT_MINUTES = 5
# --commit-no-model: the commit run stops after the runtime and its patches (no vLLM, no games): a few minutes
# instead of ~20; the rerun is unchanged (the user, 2026-10-29: "make the commit run shorter, no model loading")
COMMIT_NO_MODEL = False
# --probe NAME: every slot busy for PROBE_MINUTES, as in the rerun (110 games through the slots): PROBE_COPIES stand-in
# gateways, each serving the 25 public games with its own scorecard, and as many swarms on them with the slots split
# between them - waiting games take the slots that trims and wins free. MON lines, no stress test (the games are the
# load), the traces in the output (2026-10-31: the 25 public games fill only 25 of 38 slots)
PROBE: tuple[int, int] | None = None  # (minutes, copies)
# --replica NAME: the rerun's shape on the stand-in gateway, to see what ends a run early (v51 ~4 h, v53 < 1 h on the
# LB, 2026-10-31): ONE swarm with REPLICA_GAMES games (the 25 public ones + clones under new ids) through the slots,
# no traces, the framework and its recordings in /kaggle/working, no stress test; MON + HEALTH lines a minute
# (memory, the container's OOM kills, processes, games ended), main.py's exit code and every game's end reason
REPLICA: tuple[int, int] | None = None  # (minutes, games)
REPLICA_KILL_LLM: int | None = None  # (--replica-kill-llm) minute of play at which vLLM is killed (the keepalive's case)

# name -> (notebook metadata accelerator, kernel-metadata machine_shape)
ACCELERATORS = {
    "cpu": ("none", None),
    "t4": ("nvidiaTeslaT4", "NvidiaTeslaT4"),
    "p100": ("nvidiaTeslaP100", "NvidiaTeslaP100"),
    "rtx6000": ("nvidiaRtxPro6000", "NvidiaRtxPro6000"),
}

FRAMEWORK_INIT = """\
from typing import Type
from dotenv import load_dotenv
from .agent import Agent, Playback
from .swarm import Swarm
from .templates.my_agent import MyAgent

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {"myagent": MyAgent}
"""

# Stand-in for Kaggle's gateway sidecar (commit runs only). argv: environments_dir, log dir, port.
LOCAL_GATEWAY = """\
import logging, sys
from arc_agi import Arcade, OperationMode

logging.basicConfig(level=logging.WARNING)
arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=sys.argv[1],
             recordings_dir=sys.argv[2] + "/gateway_recording")

def on_close(sc):
    for e in sc.environments:
        print(f"GATEWAY {e.id[:4]} levels {e.levels_completed}/{e.level_count} "
              f"actions {e.actions} score {e.score:.2f}", flush=True)
    print(f"GATEWAY SCORE {sc.score:.3f} over {len(sc.environments)} games", flush=True)

arc.listen_and_serve(host="127.0.0.1", port=int(sys.argv[3]), competition_mode=True,
                     on_scorecard_close=on_close)
"""


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def harness_files() -> dict[str, bytes]:
    """src/arcagi3/**/*.py (path inside the package -> contents), from HARNESS_COMMIT."""
    if HARNESS_COMMIT is None:
        files = [f for f in sorted(PKG_SRC.rglob("*.py")) if "__pycache__" not in f.parts]
        return {f.relative_to(PKG_SRC).as_posix(): f.read_bytes() for f in files}
    names = git("ls-tree", "-r", "--name-only", HARNESS_COMMIT, "src/arcagi3").decode().split()
    return {
        n.removeprefix("src/arcagi3/"): git("show", f"{HARNESS_COMMIT}:{n}")
        for n in names
        if n.endswith(".py")
    }


def agent_source() -> str:
    """submission/my_agent.py (from HARNESS_COMMIT) with this build's context and LLM retries."""
    src = (
        AGENT_SRC.read_text(encoding="utf-8")
        if HARNESS_COMMIT is None
        else git("show", f"{HARNESS_COMMIT}:submission/my_agent.py").decode("utf-8")
    )
    for pattern, new in (
        (r"\nCONTEXT_TOKENS = [0-9_]+", f"\nCONTEXT_TOKENS = {CONTEXT_TOKENS:_}"),
        (r"\nMAX_REPLY_TOKENS = [0-9_]+", f"\nMAX_REPLY_TOKENS = {REPLY_TOKENS:_}"),
        (r"retries=\d+", f"retries={LLM_RETRIES}"),
        (r"\nTEMPERATURE = [0-9.]+", f"\nTEMPERATURE = {TEMPERATURE}"),
        (r"\nVISION_SCALE = \d+", f"\nVISION_SCALE = {VISION_SCALE}"),
    ):
        src, n = re.subn(pattern, new, src)
        assert n == 1, f"my_agent.py: {pattern!r} matched {n} times"
    # (harnesses before the 2026-10-29 consolidation have A/B switches in my_agent.py that this
    # build no longer sets - v43 needed TRIM_NOTES / OBJECTS on, STRIP_REASONING / HARNESS_MEMORY
    # off, TIME_POLICY "priority": build those with their own commit's build_notebook.py)
    old = [n for n in ("TIME_POLICY", "HARNESS_MEMORY", "TRIM_NOTES", "OBJECTS") if f"\n{n} = " in src]
    if old:
        raise SystemExit(
            f"--harness {HARNESS_COMMIT}: my_agent.py has the switches {', '.join(old)} (a harness "
            "from before 2026-10-29) - build it with that time's scripts/build_notebook.py"
        )
    assert "GATE = Gate(" in src, "this harness has no priority gate"
    return src


def package_b64() -> str:
    """src/arcagi3 as a base64 tar.gz (no caches) - embedded in the notebook."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in harness_files().items():
            info = tarfile.TarInfo(f"arcagi3/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def spec_config(k: int, index_share: bool) -> str:
    spec = {"method": "mtp", "num_speculative_tokens": k, "use_local_argmax_reduction": True}
    if index_share:
        spec["index_share_for_mtp_iteration"] = True
    return json.dumps(spec)


SPEC_CONFIG = spec_config(MTP_TOKENS, MTP_INDEX_SHARE)

LLM_SERVER = f"""\
# Qwen3.8-Flash-Next (mixed NVFP4/FP8, MTP3) on the 2nd-place Milestone-2 vLLM runtime (cluster/lord_serve.sh)
import glob, hashlib, json, re, shlex, signal, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


t0 = time.time()
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; "
                     "free -g | head -2; ulimit -l; echo CUDA_MODULE_LOADING=$CUDA_MODULE_LOADING",
                     shell=True, capture_output=True, text=True).stdout, flush=True)
MODEL = next(str(Path(p).parent) for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
             if sha256(p) == {MODEL_CONFIG_SHA!r})
# The input disk is slow per read stream but fast in parallel (Kaggle v5: 8 readers ~500 MB/s,
# a single tar stream 40-65 MB/s). So: read the layer blobs (7.9 GB) into the page cache with 16
# streams each, in layer order, while tar unpacks the ones already read (from RAM). The model's GPU
# shards: see shard_window. Clean page cache is reclaimable, so this costs no RAM.
def warm(path, streams=16, block=8 << 20):
    size = os.path.getsize(path)
    part = -(-size // streams)

    def read_range(i):
        buf = memoryview(bytearray(block))
        with open(path, "rb", buffering=0) as f:
            f.seek(i * part)
            left = max(0, min(part, size - i * part))
            while left > 0:
                n = f.readinto(buf[:min(block, left)])
                if not n:
                    break
                left -= n

    with ThreadPoolExecutor(streams) as pool:
        list(pool.map(read_range, range(streams)))


t_read = []  # when all layer blobs were read
RT = Path("/tmp/fn-runtime")
manifest_path = find("/kaggle/input/**/runtime-manifest.json")
layers = sorted(json.load(open(manifest_path))["selected_layers"], key=lambda r: r["index"])
blobs = []
for layer in layers:
    src = Path(manifest_path).parent / layer["file"]
    blobs.append(src if src.exists() else src.with_name(src.name + ".blob"))
reader = ThreadPoolExecutor(1)
read = [reader.submit(warm, str(b)) for b in blobs]
read[-1].add_done_callback(lambda _: t_read.append(time.time() - t0))
RT.mkdir(parents=True, exist_ok=True)
unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
for src, done in zip(blobs, read):
    done.result()
    names = subprocess.run(["tar", *unzip, "-xvf", str(src), "-C", str(RT), "--no-same-owner",
                            "--exclude=*/__pycache__", "--exclude=*/__pycache__/*",
                            "--exclude=*.pyc", "--exclude=*.pyo"],
                           check=True, capture_output=True, text=True, errors="surrogateescape").stdout.splitlines()
    whiteouts = [RT / n for n in names if Path(n).name.startswith(".wh.")]
    for wh in sorted(whiteouts, key=lambda p: -len(p.parts)):  # files this layer deleted
        target = wh.with_name(wh.name[4:])
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
        wh.unlink(missing_ok=True)
reader.shutdown(wait=True)
t_unpack = time.time() - t0
SITE = RT / "usr/local/lib/python3.12/dist-packages"
# their overlay (verifies every stock file before writing) and the MTP draft vocabulary
subprocess.run([sys.executable, "-B", find("/kaggle/input/**/apply_vllm_main_e975732_arc3.py"), str(SITE)],
               check=True)
# our serving files (dataset {SERVING_DATASET}, scripts/serving_dataset.py): the runtime patches, the MTP draft
# vocabulary, the expert-pruning masks, FlashInfer 0.7.1's wheels - exactly the versions this notebook was built with
SERVING = Path(find("/kaggle/input/**/{serving_dataset.MANIFEST}")).parent
serving = json.load(open(SERVING / "{serving_dataset.MANIFEST}"))
want = {SERVING_MANIFEST!r}
small = lambda n: (SERVING / n).stat().st_size < (64 << 20)  # (the big ones: their manifest entry)
stale = [n for n, d in want["files"].items()
         if not (SERVING / n).exists() or (sha256(SERVING / n) if small(n) else serving["files"].get(n)) != d]
stale += [w for w, sd in want["wheels"].items() if serving["wheels"].get(w) != sd]
if stale:
    raise RuntimeError(f"dataset {SERVING_DATASET} (commit {{serving.get('commit')}}) is not the one this notebook "
                       f"was built for: {{stale}} differ - push it (scripts/serving_dataset.py --push)")
print(f"serving files from {{SERVING}} (commit {{serving.get('commit')}})", flush=True)
for name in want["files"]:
    if small(name):
        shutil.copyfile(SERVING / name, f"/tmp/{{name}}")
APPLY_PY = None  # (--embed-apply: runtime_patches/apply.py from this build, not the dataset's)
if APPLY_PY is not None:
    open("/tmp/apply.py", "w").write(APPLY_PY)
if "{serving_dataset.CACHE}" in want["files"]:  # compile caches of an earlier run of this server configuration
    cache_t = time.time()
    warm(str(SERVING / "{serving_dataset.CACHE}"))  # (parallel streams: one tar stream read it in 9-25 s)
    subprocess.run(["tar", *unzip, "-xf", str(SERVING / "{serving_dataset.CACHE}"), "-C", "/tmp"], check=True)
    print(f"compile caches unpacked into /tmp/fn-cache in {{time.time() - cache_t:.0f}}s", flush=True)
# ours on top (runtime_patches/apply.py): all or nothing - on a mismatch it writes no file, the runtime stays stock
RUNTIME_PATCHES = {RUNTIME_PATCHES!r}
if RUNTIME_PATCHES:
    r = subprocess.run([sys.executable, "-B", "/tmp/apply.py", str(SITE), "--only", RUNTIME_PATCHES],
                       capture_output=True, text=True)
    print("runtime patches", "applied" if r.returncode == 0 else f"NOT applied (exit {{r.returncode}}): stock runtime",
          (r.stdout + r.stderr).strip()[-2000:], sep="\\n", flush=True)
print(f"runtime ready in {{time.time() - t0:.0f}}s (layers read {{t_read[0]:.0f}}s, unpacked {{t_unpack:.0f}}s, "
      f"pigz: {{unzip[0] == '-I'}}), "
      f"model {{MODEL}}", flush=True)

CUDA = RT / "usr/local/cuda-13.0"


def cuda_driver_dir():
    # the real (non-stub) libcuda.so.1: on Kaggle it is not in the ld cache but in the
    # container's LD_LIBRARY_PATH / /usr/local/nvidia/lib64
    ld_cache = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
    hits = [l.split("=>", 1)[1].strip() for l in ld_cache.splitlines() if "libcuda.so.1" in l and "=>" in l]
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    hits += [f"{{d}}/libcuda.so.1" for d in dirs + ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]]
    hits = [h for h in hits if os.path.isfile(h) and "stubs" not in os.path.realpath(h)]
    if not hits:
        raise RuntimeError("no libcuda.so.1 found")
    return os.path.dirname(max(hits, key=lambda h: os.path.getsize(os.path.realpath(h))))


driver_dir = cuda_driver_dir()
print("CUDA driver:", driver_dir, "| LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"), flush=True)
lib_dirs = [str(CUDA / "targets/x86_64-linux/lib"), str(CUDA / "lib64"), str(SITE / "torch/lib"),
            *glob.glob(f"{{SITE}}/nvidia/*/lib"), driver_dir, "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]
cache = Path("/tmp/fn-cache")
llm_env = {{**os.environ,
    "PYTHONPATH": f"{{SITE}}/nvidia_cutlass_dsl/dsl_packages:{{SITE}}", "PYTHONNOUSERSITE": "1",
    "PATH": f"{{CUDA}}/bin:{{RT}}/usr/local/bin:{{os.environ['PATH']}}",
    "CUDA_HOME": str(CUDA), "CUDACXX": str(CUDA / "bin/nvcc"), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "LD_LIBRARY_PATH": ":".join([d for d in lib_dirs if os.path.isdir(d)]
                                + [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]),
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "VLLM_ARC3_GDN_RECOVERSSM": "1", "VLLM_GDN_DECODE_KERNEL": "triton",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1", "VLLM_QWEN4_EXP_DRAFT_VOCAB": "/tmp/draft_vocab_32k.json",
    "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TORCH_CUDA_ARCH_LIST": "12.0", "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
    "HF_HOME": str(cache / "hf"), "XDG_CACHE_HOME": str(cache), "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
    "TRITON_CACHE_DIR": str(cache / "triton"), "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer"),
    # every compile / tuning cache under /tmp/fn-cache (saved by a first run, restored from the serving dataset):
    # Triton's autotune winners (off by default), CuTe-DSL, TileLang and TVM-FFI (default ~/.*), the driver's
    # PTX JIT cache, CuPy, and the bytecode of the runtime's modules (its layers are unpacked without .pyc)
    "TRITON_CACHE_AUTOTUNING": "1", "CUTE_DSL_CACHE_DIR": str(cache / "cute-dsl"),
    "TILELANG_CACHE_DIR": str(cache / "tilelang"), "TVM_FFI_CACHE_DIR": str(cache / "tvm-ffi"),
    "CUDA_CACHE_PATH": str(cache / "nv"), "CUDA_CACHE_MAXSIZE": str(4 << 30), "CUPY_CACHE_DIR": str(cache / "cupy"),
    "PYTHONPYCACHEPREFIX": str(cache / "pyc"),
    "VLLM_CACHE_ROOT": str(cache / "vllm"), "CUDA_VISIBLE_DEVICES": "0"}}
for k in ("PYTORCH_ALLOC_CONF", "VLLM_PLE_CPU_OFFLOAD", "VLLM_PLE_OFFLOAD_READY_TIMEOUT"):
    llm_env.pop(k, None)
LLM_CMD = [sys.executable, "-s", "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
    "--served-model-name", "qwen38", "--host", "127.0.0.1", "--port", "{LLM_PORT}",
    "--load-format", "safetensors", "--dtype", "bfloat16", "--quantization", "compressed-tensors",
    "--tensor-parallel-size", "1", "--distributed-executor-backend", "mp",
    "--gpu-memory-utilization", "{GPU_UTIL}", "--max-model-len", "{MAX_MODEL_LEN}",
    "--max-num-seqs", "{MAX_NUM_SEQS}", "--max-num-batched-tokens", "{MAX_BATCHED_TOKENS}",
    "--async-scheduling", "--enable-chunked-prefill", "--max-cudagraph-capture-size", "{CUDAGRAPH_CAPTURE}",
    "--enable-prefix-caching", "--prefix-match-unit", "{PREFIX_MATCH_UNIT[MTP_TOKENS]}", "--prefix-cache-retention-interval", "0",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
    "--generation-config", "vllm", "--engram-config", '{{"cpu_offload": true}}',
    "--cpu-offload-params", "embed_tokens", "--mm-processor-kwargs", '{{"max_pixels": {MAX_PIXELS}}}',
    "--limit-mm-per-prompt", '{{"image": 512, "video": 0}}',
    "--default-chat-template-kwargs", '{{"preserve_thinking": true, "reasoning_effort": "xhigh"}}',
    "--speculative-config", {SPEC_CONFIG!r}, "--kv-cache-dtype", "fp8_e4m3",
    "--attention-config", '{{"indexer_kv_dtype": "fp8"}}', "--mamba-ssm-cache-dtype", "bfloat16",
    "--chat-template", f"{{MODEL}}/chat_template.jinja", "--no-enable-log-requests"]
llm_log = open("/tmp/vllm_server.log", "w")
LLM_URL = "http://127.0.0.1:{LLM_PORT}"

# vLLM's loader reads each shard through ONE stream of the input disk (safe_open, in order): Kaggle
# 2026-10-01 ~10 s per 1.4 GB GPU shard; the ple-* table (43 x 2.4 GB, into pinned host memory) ~6 s
# per shard on fast days, 18-24 s on slow ones (10-09/10-10: 580-820 s of 890-960 s of weight
# loading) while parallel streams read 250-670 MB/s. Reading all GPU shards ahead (8 readers, 87 s)
# did not help: the pinned PLE table leaves ~12 GB of RAM (vLLM's "Available RAM"; ~5 GB at the end
# of the load), so they were evicted before vLLM got there (setup 1081 s; the 2nd-place notebook
# loads in 240 s with a bounded window). So: the next shards are read in its load order (natural
# sort = sorted: the names are zero-padded) with parallel streams - at most SHARD_WINDOW bytes ahead,
# leaving WINDOW_SPARE of MemAvailable - and the shards it has passed are dropped from the page cache.
# From the server's start on; at vLLM's first progress line (after the PLE allocation, which may evict
# them) the window's shards are read again. On every server start.
try:
    SHARDS = [f"{{MODEL}}/{{s}}" for s in
              sorted(set(json.load(open(f"{{MODEL}}/model.safetensors.index.json"))["weight_map"].values()))]
except (OSError, ValueError, KeyError):
    SHARDS = sorted(glob.glob(f"{{MODEL}}/*.safetensors"))
SHARD_WINDOW = 10 << 30
WINDOW_SPARE = 3 << 30  # (MemAvailable counts the window's own pages: clean page cache)
# shards read at once x streams each: 2 x 8 read 360-410 MB/s and vLLM waited on every shard (2026-10-31 LOAD lines;
# MemAvailable 40 GB, but the container at ~178 of its 188 GB with the page cache: the window stays 10 GB), while
# 12 x 8 streams read the runtime's parts at ~800 MB/s
SHARD_READERS, SHARD_STREAMS = 4, 12
PROGRESS = re.compile(r"Loading safetensors checkpoint shards:\\s+\\d+% Completed \\| (\\d+)/(\\d+)")
WINDOW_STATS = []  # per server start: shards read, GB, seconds from vLLM's first progress line,
# the smallest window (GB)


def mem_available():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) << 10
    return SHARD_WINDOW + WINDOW_SPARE


def cgroup_mem():  # the container's memory use and limit (GB; None: no cgroup v2 file)
    out = []
    for name in ("memory.current", "memory.max"):
        try:
            v = open(f"/sys/fs/cgroup/{{name}}").read().strip()
            out.append(None if v == "max" else round(int(v) / 1e9, 1))
        except (OSError, ValueError):
            out.append(None)
    return out


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def shard_window(offset):
    try:
        window(offset)
    except Exception as e:  # (only a speed-up: vLLM loads without it)
        print(f"shard window failed: {{e!r}}", flush=True)


def window(offset, timeout=1800):
    t_end, passed, first, tail, low = time.time() + timeout, -1, None, "", SHARD_WINDOW
    t_start = time.time()
    size = [os.path.getsize(s) for s in SHARDS]
    reads, dropped = {{}}, set()
    # per shard (LOAD lines): the window's read start / end and vLLM done with it (s from the server's start),
    # MemAvailable and the container's memory use then (GB) - a read ending after vLLM passed the shard means
    # vLLM read it itself, through one stream
    times = {{}}
    pool = ThreadPoolExecutor(SHARD_READERS)

    def read_one(i):
        times.setdefault(i, [None] * 5)[0] = round(time.time() - t_start, 1)
        warm(SHARDS[i], SHARD_STREAMS)
        times[i][1] = round(time.time() - t_start, 1)

    def read(i):
        reads[i] = pool.submit(read_one, i)

    with open("/tmp/vllm_server.log", "rb") as log:
        log.seek(offset)
        while time.time() < t_end and passed < len(SHARDS):
            tail = (tail + log.read().decode("utf-8", "replace"))[-4000:]
            before = passed
            for m in PROGRESS.finditer(tail):
                if int(m.group(2)) == len(SHARDS):  # (not the MTP draft's own pass)
                    passed = max(passed, int(m.group(1)))  # shards done: vLLM reads SHARDS[passed]
            if passed >= 0 and first is None:
                # vLLM's first progress line (its pinned PLE table is allocated by now): what the window read
                # while vLLM started is read again - from the page cache, or from the disk where the allocation
                # evicted it (until 2026-10-31 the window started here: the first 5.6 GB, ~40 s, went through
                # vLLM's one stream)
                first = time.time()
                for i in [i for i in reads if i >= passed]:
                    read(i)
            for i in range(max(before, 0), passed):
                times.setdefault(i, [None] * 5)[2:] = [round(time.time() - t_start, 1),
                                                       round(mem_available() / 1e9, 1), cgroup_mem()[0]]
            at = max(passed, 0)  # (before vLLM's first progress line: from the first shard)
            for i, f in list(reads.items()):
                if i < passed and f.done() and i not in dropped:
                    drop_cache(SHARDS[i])
                    dropped.add(i)
            ahead = sum(size[i] for i in reads if i >= at)
            room = min(SHARD_WINDOW, mem_available() - WINDOW_SPARE)
            low = min(low, room)
            for i in range(at, len(SHARDS)):
                if i in reads:
                    continue
                if ahead and ahead + size[i] > room:
                    break
                read(i)
                ahead += size[i]
            time.sleep(0.5)
    pool.shutdown(wait=False, cancel_futures=True)
    WINDOW_STATS.append((len(reads), round(sum(size[i] for i in reads) / 1e9, 1),
                         round(time.time() - (first or time.time())), round(low / 1e9, 1)))
    print(f"LOAD shard GB [read start, read end, vLLM done, MemAvailable GB, container GB]; vLLM's first progress "
          f"line at {{round((first or t_start) - t_start)}}s; container limit {{cgroup_mem()[1]}} GB", flush=True)
    for i, t in sorted(times.items()):
        print(f"LOAD {{os.path.basename(SHARDS[i])}} {{size[i] / 1e9:.2f}} {{t}}", flush=True)


def start_llm():
    global llm_server  # its own process group: a restart can kill the engine and its workers
    offset = os.path.getsize("/tmp/vllm_server.log")
    llm_server = subprocess.Popen(LLM_CMD, env=llm_env, stdout=llm_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    threading.Thread(target=shard_window, args=(offset,), daemon=True).start()


def llm_ready(timeout):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(f"{{LLM_URL}}/v1/models", timeout=5).ok:
                return True
        except requests.RequestException:
            pass
        if llm_server.poll() is not None:
            return False
        time.sleep(2)
    return False


def print_server_failure(last=60):
    # the root cause (the engine core's traceback) comes well before the API server's last lines
    lines = open("/tmp/vllm_server.log", errors="replace").readlines()
    first = next((i for i, l in enumerate(lines) if re.search(r"Traceback|failed to start|Error:", l)), None)
    if first is not None and first < len(lines) - last:
        print("".join(lines[max(0, first - 10):first + 80]) + "...", flush=True)
    print("".join(lines[-last:]), flush=True)
    try:
        __import__("shutil").copy("/tmp/vllm_server.log", "/kaggle/working/vllm_server.log")
    except OSError:
        pass


def retry_prefix_unit():
    # vLLM rejects a prefix match unit that does not divide the KV block size (it depends on the MTP
    # drafts): restart once with the largest multiple of 16 that divides it
    m = re.search(r"Invalid prefix_match_unit=(\\d+);.*prefix-cacheable=\\[([\\d, ]+)\\]",
                  open("/tmp/vllm_server.log", errors="replace").read())
    if not m:
        return False
    block = __import__("math").gcd(*(int(x) for x in m.group(2).split(",")))
    unit = max([d for d in range(16, int(m.group(1)) + 1, 16) if block % d == 0] or [8])
    LLM_CMD[LLM_CMD.index("--prefix-match-unit") + 1] = str(unit)
    print(f"KV block size {{block}}: prefix match unit {{m.group(1)}} -> {{unit}}, restarting vLLM", flush=True)
    try:  # (any engine / worker processes left of the failed start)
        os.killpg(llm_server.pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(5)
    start_llm()
    return True


def cache_counts():  # files per compile / tuning cache in /tmp/fn-cache
    return {{p.name: sum(len(f) for _, _, f in os.walk(p)) for p in sorted(cache.glob("*")) if p.is_dir()}}


def cache_new(since):  # what had to be built since `since` (0 everywhere = all from the restored caches)
    now = cache_counts()
    return {{k: v - since.get(k, 0) for k, v in now.items() if v != since.get(k, 0)}}


CACHE_AT_START = cache_counts()
start_llm()
up = llm_ready(3600 - (time.time() - t0))
if not up and retry_prefix_unit():
    up = llm_ready(3600 - (time.time() - t0))
if not up:
    print_server_failure()
    raise RuntimeError("the vLLM server did not come up")
SETUP_S = time.time() - T_START
print(f"vLLM up after {{SETUP_S:.0f}}s of the notebook (target {SETUP_TARGET_S}s); shard window "
      f"(shards, GB, s, min GB): {{WINDOW_STATS[-1] if WINDOW_STATS else 'still running'}}", flush=True)
print("".join(l for l in open("/tmp/vllm_server.log") if " took " in l or "KV cache" in l), flush=True)
print(f"compile caches: {{sum(CACHE_AT_START.values())}} files restored, new during startup: "
      f"{{cache_new(CACHE_AT_START)}}", flush=True)
CACHE_AT_UP = cache_counts()


def stress_llm(n={MAX_NUM_SEQS}, groups={int(CONTEXT_TOKENS * 0.9 / 6)}, max_tokens=256):
    # n concurrent distinct prompts of about the context size (a hex group is ~6 tokens): more than
    # the KV cache holds, so vLLM preempts and re-prefills many at once - nr16's crash. The server
    # must survive - commit runs call this to prove the memory settings on this machine
    peak, done = [0], threading.Event()

    def sample():
        while not done.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            peak[0] = max([peak[0]] + [int(x) for x in out.split()])
            time.sleep(1)

    def one(text):
        try:
            r = requests.post("http://127.0.0.1:{LLM_PORT}/v1/chat/completions", timeout=900, json={{
                "model": "qwen38", "max_tokens": max_tokens,
                "messages": [{{"role": "user", "content": text + " How many groups are above?"}}]}})
        except requests.RequestException:
            return 0, 0
        return r.status_code, (r.json().get("usage") or {{}}).get("prompt_tokens", 0) if r.ok else 0

    rng = __import__("random").Random(0)
    texts = [f"{{i}} " + " ".join(f"{{rng.randrange(1 << 24):06x}}" for _ in range(groups)) for i in range(n)]
    threading.Thread(target=sample, daemon=True).start()
    t = time.time()
    with ThreadPoolExecutor(n) as pool:
        res = list(pool.map(one, texts))
    done.set()
    ok = all(c == 200 for c, _ in res) and llm_server.poll() is None
    print(f"STRESS {{'ok' if ok else 'FAILED'}}: {{n}} x ~{{max(p for _, p in res)}} prompt tokens in "
          f"{{time.time() - t:.0f}}s, HTTP {{[c for c, _ in res]}}, peak GPU memory {{peak[0]}} MiB", flush=True)
    if not ok:
        print_server_failure(40)
        raise RuntimeError("the vLLM server failed under peak load")
"""


TUNE_QSA_SNIPPET = '# (qsa-tables) the INT read\'s configs tuned on this GPU: tuned now (--tune-qsa, before vLLM takes the GPU) or the\n# serving dataset\'s table (copied to /tmp above); the server reads VLLM_ARC3_QSA_TABLES\nQSA_TABLES = "/tmp/qsa_tables.json"\nTUNE_QSA_S = __TUNE_QSA_S__\nif TUNE_QSA_S:\n    tune_t, tune_out = time.time(), "/kaggle/working/tune_qsa.json"\n    try:\n        r = subprocess.run([sys.executable, "-s", "/tmp/tune_qsa.py", tune_out, "--max-seconds", str(TUNE_QSA_S)],\n                           env=llm_env, capture_output=True, text=True, timeout=TUNE_QSA_S + 300)\n        print(r.stdout[-8000:], r.stderr[-3000:], sep="\\n", flush=True)\n    except subprocess.TimeoutExpired:\n        print("tune_qsa: killed at its hard cap - the cases it finished count", flush=True)\n    if os.path.exists(tune_out):\n        r = subprocess.run([sys.executable, "/tmp/tune_qsa.py", "--tables", QSA_TABLES, tune_out],\n                           capture_output=True, text=True)\n        print(r.stdout[-8000:], r.stderr[-2000:], sep="\\n", flush=True)\n        if r.returncode == 0:\n            shutil.copy(QSA_TABLES, "/kaggle/working/qsa_tables.json")\n    print(f"QSA tuning: {time.time() - tune_t:.0f}s", flush=True)\nif os.path.exists(QSA_TABLES) and "qsa-tables" in RUNTIME_PATCHES.split(","):\n    llm_env["VLLM_ARC3_QSA_TABLES"] = QSA_TABLES\n    print("QSA tables:", QSA_TABLES, open(QSA_TABLES).read()[:600], flush=True)\n'


# FlashInfer 0.7.1's SM12x W4A4 MoE compiles one CuTe-DSL kernel per (token count, expert count) and keeps it in
# memory only (a plain cute.compile), so every start compiled them all again: with sm12x-direct-graph one per CUDA
# graph size, and per-layer pruning masks multiply that by their distinct expert counts (s3: 7 x 23 sizes at 38
# slots). This routes it through FlashInfer's own on-disk CuTe-DSL cache (build_and_load_cute_dsl_kernel, as its b12x
# MoE kernels use it): FLASHINFER_WORKSPACE_BASE is under /tmp/fn-cache, so fn-cache.tgz carries the exported
# kernels and a start loads them; any failure of the cache compiles in memory as before. (In the notebook, not
# runtime_patches/apply.py: apply.py reads every patch's file, and only the notebook installs FlashInfer 0.7.1.)
W4A4_DISK_CACHE = (
    '        compiled = cute.compile(prog, *fake, stream, options="--enable-tvm-ffi")\n',
    """\
        compile_fn = lambda: cute.compile(prog, *fake, stream, options="--enable-tvm-ffi")  # noqa: E731
        try:  # (arcagi3: FlashInfer's on-disk CuTe-DSL cache, as its b12x MoE kernels use it)
            from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

            compiled = build_and_load_cute_dsl_kernel(
                "arc3_sm12x_w4a4", f"w4a4_t{T}_h{H}_i{I}_n{N13}_e{E}_k{TOPK}", compile_fn,
                extra_key_files=(__file__,),
            )
        except Exception as e:  # noqa: BLE001
            print(f"arc3 w4a4 disk cache: {e!r}, compiling in memory", flush=True)
            compiled = compile_fn()
""",
)
W4A4_CACHE_STEP = dedent(
    """\
    # the SM12x W4A4 MoE's kernels through FlashInfer's on-disk CuTe-DSL cache (build_notebook.py W4A4_DISK_CACHE)
    w4a4 = SITE / "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_nvfp4_w4a4.py"
    w4a4_old, w4a4_new = __EDIT__
    assert w4a4.read_text().count(w4a4_old) == 1, "FlashInfer's W4A4 MoE changed: W4A4_DISK_CACHE does not apply"
    w4a4.write_text(w4a4.read_text().replace(w4a4_old, w4a4_new))
    """
)


# FlashInfer 0.7.1 for the SM12x MoE: in the server cell (--layers-runtime) or once in the prebuilt runtime
SM12X_INSTALL = dedent(
    """\
    # FlashInfer 0.7.1 (the serving dataset's wheels, linked back under their pip names) in place of the
    # image's 0.6.18.post1, for the SM12x MoE (pip --target skips the wheels' nccl/, nccl4py's is there:
    # FlashInfer imports nccl_extensions only for expert parallelism)
    fi_dir = Path("/tmp/fi-wheels")
    fi_dir.mkdir(exist_ok=True)
    fi_wheels = []
    for wheel, (stored, _) in want["wheels"].items():
        if not (fi_dir / wheel).exists():
            os.symlink(SERVING / stored, fi_dir / wheel)
        warm(str(SERVING / stored))
        fi_wheels.append(str(fi_dir / wheel))
    for old in SITE.glob("flashinfer*"):
        shutil.rmtree(old)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", "--no-compile",
                    "--target", str(SITE), *fi_wheels], check=True)
    """
) + W4A4_CACHE_STEP.replace("__EDIT__", repr(W4A4_DISK_CACHE))


def sm12x_server_cell(server: str, install: bool = True) -> str:
    """The server cell with FlashInfer 0.7.1 swapped in (the serving dataset's wheels; install False: the
    prebuilt runtime has it) and the SM12x MoE switched on (its env and --moe-backend)."""
    anchor = '\nprint(f"runtime ready in '
    env, flag = '"VLLM_GDN_DECODE_KERNEL": "triton",', '"--quantization", "compressed-tensors",'
    assert server.count(anchor) == 1 and server.count(env) == 1 and server.count(flag) == 1
    if install:
        server = server.replace(anchor, "\n" + SM12X_INSTALL + anchor[1:])
    server = server.replace(env, env + ' "VLLM_ARC3_SM12X_MOE": "1",')
    return server.replace(flag, flag + ' "--moe-backend", "flashinfer_b12x",')


# --best int / nvfp4 serve from a prebuilt runtime (2026-10-31): RUNTIME_KERNEL's output (build_notebook.py --runtime,
# a CPU kernel) is what the server cell built on every start - the vLLM image's 6 layers + their overlay, our runtime
# patches, FlashInfer 0.7.1 and the W4A4 disk cache - built once and packed in RUNTIME_PARTS tar.gz parts that the
# notebook reads and unpacks in parallel. Left out: the image's FlashInfer 0.6.18 (its 1 GB jit-cache layer was read
# and deleted on every start) and FlashInfer 0.7.1's cubins (6.6 GB, all for sm100/103/107/110: none loads on SM120;
# the flashinfer_cubin package stays - FlashInfer reads its version at import). The runtime records what it was built
# from (runtime_identity) and the notebook stops on another. --layers-runtime: the layers path as before.
RUNTIME_KERNEL = "majkel1337/arcagi3-runtime"
RUNTIME_MANIFEST = "arcagi3-runtime.json"
RUNTIME_PARTS = 12
PREBUILT_BEST = ("int", "nvfp4")  # (the same runtime patches)
RUNTIME_TRIM = "flashinfer_cubin/cubins/**/*.cubin"


def runtime_identity(patches: str) -> tuple[dict, str]:
    """What a prebuilt runtime is built from, and its hash: a notebook serves only from one built from the same."""
    identity = {
        "format": 1,
        "layers": DATASET_SOURCES[0],
        "apply.py": serving_dataset.sha256(ROOT / "runtime_patches" / "apply.py"),
        "patches": patches,
        "wheels": {w: digest for w, (_, digest) in serving_dataset.WHEELS.items()},
        "install": hashlib.sha256(SM12X_INSTALL.encode()).hexdigest(),
        "trim": RUNTIME_TRIM,
    }
    return identity, hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


# the server cell's runtime setup that the prebuilt runtime replaces: the layers + their overlay, and our patches
LAYERS_SETUP = ("t_read = []  # when all layer blobs were read\n", 'apply_vllm_main_e975732_arc3.py"), str(SITE)],\n'
                "               check=True)\n")
PATCHES_SETUP = ("if RUNTIME_PATCHES:\n    r = subprocess.run(", "sep=\"\\n\", flush=True)\n")
PREBUILT_SETUP = r'''# our prebuilt runtime (build_notebook.py --runtime: the output of __KERNEL__): the vLLM image's layers + their overlay,
# our runtime patches, FlashInfer 0.7.1 - in parts, each read with parallel streams, all unpacked at once
t_read = []
RT = Path("/tmp/fn-runtime")
runtime_path = find("/kaggle/input/**/__MANIFEST__")
runtime = json.load(open(runtime_path))
RUNTIME_IDENTITY = __IDENTITY__
if runtime["identity_sha"] != __SHA__:
    raise RuntimeError(f"the prebuilt runtime {runtime_path} was built from {runtime['identity']}, this notebook needs "
                       f"{RUNTIME_IDENTITY}: rebuild it (build_notebook.py --runtime, push), then push this notebook")
RT.mkdir(parents=True, exist_ok=True)
unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]


def unpack_part(part):
    path = str(Path(runtime_path).parent / part["file"])
    warm(path, 8)
    return subprocess.run(["tar", *unzip, "-xf", path, "-C", str(RT), "--no-same-owner"]).returncode


# the first part holds every directory: unpacked first, so the others only add files to the tree (all 12 at once raced
# on a directory: "torchaudio/datasets/speechcommands.py: Cannot open: No such file or directory", v55 commit run,
# 2026-10-31); a part that fails anyway is unpacked again on its own
first, rest = runtime["parts"][0], runtime["parts"][1:]
failed = [first] if unpack_part(first) else []
with ThreadPoolExecutor(max(1, len(rest))) as pool:
    failed += [p for p, code in zip(rest, pool.map(unpack_part, rest)) if code]
for part in failed:
    print(f"runtime part {part['file']}: unpacked again on its own", flush=True)
    if unpack_part(part):
        raise RuntimeError(f"cannot unpack {part['file']} of the prebuilt runtime")
t_read.append(time.time() - t0)
t_unpack = time.time() - t0
SITE = RT / "usr/local/lib/python3.12/dist-packages"
'''


def prebuilt_server_cell(server: str, patches: str) -> str:
    """The server cell on the prebuilt runtime: its parts unpacked instead of the layers, no overlay, no patching,
    no FlashInfer install (sm12x_server_cell(install=False)); the serving dataset's apply.py and wheels unused."""
    identity, sha = runtime_identity(patches)
    setup = (PREBUILT_SETUP.replace("__KERNEL__", RUNTIME_KERNEL).replace("__MANIFEST__", RUNTIME_MANIFEST)
             .replace("__IDENTITY__", repr(identity)).replace("__SHA__", repr(sha)))
    for (start, end), new in ((LAYERS_SETUP, setup),
                              (PATCHES_SETUP, 'print("runtime patches: prebuilt", RUNTIME_PATCHES, flush=True)\n')):
        assert server.count(start) == 1, start
        i = server.index(start)
        j = server.index(end, i) + len(end)
        server = server[:i] + new + server[j:]
    want = {"files": {k: v for k, v in SERVING_MANIFEST["files"].items() if k != "apply.py"}, "wheels": {}}
    old = f"want = {SERVING_MANIFEST!r}"
    assert server.count(old) == 1
    return server.replace(old, f"want = {want!r}")


# build_notebook.py --runtime: the kernel that builds the prebuilt runtime (CPU; RUNTIME_KERNEL, its output is the
# runtime). The layers' unpacking and the FlashInfer install are the server cell's own code (LLM_SERVER, SM12X_INSTALL)
RUNTIME_BUILD = r'''# The prebuilt runtime (build_notebook.py --runtime): what the submission's server cell built on every start - the vLLM
# image's layers + their overlay, our runtime patches, FlashInfer 0.7.1 + the W4A4 disk cache - built once, packed in
# parts of about equal size for the notebook to unpack in parallel
import glob, hashlib, json, os, shutil, stat, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout, flush=True)


t0 = time.time()
sh("nproc; free -g | head -2; df -h /tmp /kaggle/working; which pigz")
IDENTITY = __IDENTITY__
OUT = Path("/kaggle/working")
__LAYERS__
t_unpack = time.time() - t0
SITE = RT / "usr/local/lib/python3.12/dist-packages"
# their overlay, then our runtime patches (runtime_patches/apply.py) - as the server cell ran them
subprocess.run([sys.executable, "-B", find("/kaggle/input/**/apply_vllm_main_e975732_arc3.py"), str(SITE)], check=True)
open("/tmp/apply.py", "w").write(__APPLY_PY__)
assert sha256("/tmp/apply.py") == IDENTITY["apply.py"], "apply.py is not the one in IDENTITY"
r = subprocess.run([sys.executable, "-B", "/tmp/apply.py", str(SITE), "--only", IDENTITY["patches"]],
                   capture_output=True, text=True)
print((r.stdout + r.stderr).strip()[-6000:], flush=True)
if r.returncode:
    raise RuntimeError(f"runtime patches NOT applied (exit {r.returncode})")
SERVING = Path(find("/kaggle/input/**/__SERVING_MANIFEST__")).parent
want = {"wheels": __WHEELS__}
for wheel, (stored, digest) in want["wheels"].items():
    assert sha256(SERVING / stored) == digest, f"{stored} is not the pinned wheel"
__INSTALL__
trimmed = list(SITE.glob(IDENTITY["trim"]))
freed = sum(p.stat().st_size for p in trimmed)
for p in trimmed:
    p.unlink()
print(f"trimmed {len(trimmed)} files ({freed / 1e9:.2f} GB, {IDENTITY['trim']}); runtime ready in "
      f"{time.time() - t0:.0f}s (unpacked {t_unpack:.0f}s)", flush=True)
sh(f"du -xh -d 3 {RT} | sort -h | tail -40; du -xh -d 1 {SITE} | sort -h | tail -30")
# the parts: files spread by size (+ 4 KB an entry), every directory in the first; hard links stored as files
entries, dirs = [], []
for root, dnames, fnames in os.walk(RT):
    for name in dnames + fnames:
        p = os.path.join(root, name)
        st = os.lstat(p)
        if stat.S_ISDIR(st.st_mode):
            dirs.append(os.path.relpath(p, RT))
        else:
            entries.append((st.st_size if stat.S_ISREG(st.st_mode) else 0, os.path.relpath(p, RT)))
loads, lists = [0] * __PARTS__, [sorted(dirs)] + [[] for _ in range(__PARTS__ - 1)]
for size, rel in sorted(entries, reverse=True):
    i = loads.index(min(loads))
    loads[i] += size + 4096
    lists[i].append(rel)
gz = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
parts = []
for i, names in enumerate(lists):
    lst, name = f"/tmp/part{i:02d}.lst", f"runtime-{i:02d}.tar.gz"
    with open(lst, "wb") as f:
        f.write(b"\0".join(os.fsencode(n) for n in names) + b"\0")
    subprocess.run(["tar", "-C", str(RT), "--no-recursion", "--hard-dereference", "--null", "-T", lst, *gz,
                    "-cf", str(OUT / name)], check=True)  # (-C before -T: the list's names are under RT)
    parts.append({"file": name, "bytes": os.path.getsize(OUT / name), "entries": len(names)})
    print(f"{name}: {len(names)} entries, {loads[i] / 1e9:.2f} GB -> {parts[-1]['bytes'] / 1e9:.2f} GB "
          f"({time.time() - t0:.0f}s)", flush=True)
layers = json.load(open(find("/kaggle/input/**/runtime-manifest.json")))["selected_layers"]
manifest = {"identity": IDENTITY, "identity_sha": __SHA__, "rt": str(RT), "parts": parts,
            "unpacked_bytes": sum(s for s, _ in entries), "entries": len(entries) + len(dirs),
            "layers": [layer["digest"] for layer in layers], "built_s": round(time.time() - t0)}
(OUT / "__MANIFEST__").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: v for k, v in manifest.items() if k != "identity"}, indent=1), flush=True)
'''


def runtime_build_cell(patches: str) -> str:
    """The --runtime kernel's cell: LLM_SERVER's own layer unpacking and SM12X_INSTALL, then the trim and the parts."""
    identity, sha = runtime_identity(patches)
    layers = LLM_SERVER[LLM_SERVER.index("def warm("):LLM_SERVER.index("t_unpack = time.time() - t0")]
    apply_src = (ROOT / "runtime_patches" / "apply.py").read_text(encoding="utf-8")
    cell = RUNTIME_BUILD
    for key, value in (("__LAYERS__", layers), ("__INSTALL__", SM12X_INSTALL), ("__IDENTITY__", repr(identity)),
                       ("__SHA__", repr(sha)), ("__PARTS__", str(RUNTIME_PARTS)),
                       ("__WHEELS__", repr(SERVING_MANIFEST["wheels"])), ("__SERVING_MANIFEST__", serving_dataset.MANIFEST),
                       ("__MANIFEST__", RUNTIME_MANIFEST), ("__APPLY_PY__", repr(apply_src))):  # (apply.py last)
        assert key in cell, key
        cell = cell.replace(key, value)
    return cell


def write_runtime_kernel(patches: str) -> None:
    """submission/build/runtime: the --runtime kernel (CPU, no internet: the layers' and the serving datasets)."""
    identity, sha = runtime_identity(patches)
    notebook = {
        "metadata": {
            "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "none", "isInternetEnabled": False, "isGpuEnabled": False,
                       "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": [
            {"cell_type": "markdown", "metadata": {},
             "source": "# ARC-AGI-3 prebuilt runtime\n\nGenerated by `scripts/build_notebook.py --runtime`; its output "
             "is the submission notebook's runtime. Do not edit by hand."},
            code(runtime_build_cell(patches)),
        ],
    }
    meta = {
        "id": RUNTIME_KERNEL,
        "title": RUNTIME_KERNEL.split("/")[1],
        "code_file": "submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": DATASET_SOURCES + [SERVING_DATASET],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "docker_image_pinning_type": "original",
        "docker_image": DOCKER_IMAGE,
    }
    out = BUILD_DIR / "runtime"
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"built {out.relative_to(ROOT)} (kernel {RUNTIME_KERNEL}, CPU): runtime {sha[:12]} = apply.py "
          f"{identity['apply.py'][:12]}, patches: {patches}")


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {"trusted": True},
        "outputs": [],
        "execution_count": None,
        "source": src,
    }


# commit / eval runs (not the rerun): a status line a minute (MON) and /kaggle/working/monitor.csv -
# the server's throughput, queue, KV use, preemptions, prefix hits and MTP acceptance (its /metrics,
# per minute), the GPU (nvidia-smi), the PS pins (the server log's ARC3PIN) and the games (their traces)
MONITOR = r'''
import csv, glob, json, re, threading

MON_FIELDS = ["min", "gen_tps", "prompt_tps", "running", "waiting", "kv_pct", "preempt", "preempt_total",
              "prefix_hit_pct", "accept_len", "reqs_done", "gpu_mib", "power_w", "temp_c", "sm_mhz", "util_pct",
              "calls", "gen_k", "uncached_k", "levels", "games_done", "pin"]
R_MON_TOOL = re.compile(r'"actions": (\d+), "level": (\d+)\}\s*$')
R_MON_PIN = re.compile(r"ARC3PIN (\{[^}]*\})")


def server_metrics():
    # the Prometheus text: each metric's samples summed over their labels
    out = {}
    for line in requests.get("http://127.0.0.1:__PORT__/metrics", timeout=10).text.splitlines():
        if line.startswith("vllm:"):
            name, _, value = line.rpartition(" ")
            try:
                out[name.split("{")[0]] = out.get(name.split("{")[0], 0.0) + float(value)
            except ValueError:
                pass
    return out


def gpu_stats():
    q = "memory.used,power.draw,temperature.gpu,clocks.sm,utilization.gpu"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20)
    return [x.strip() for x in r.stdout.splitlines()[0].split(",")]


class TraceTail:
    # the games' traces read incrementally: calls, generated / uncached prompt tokens, levels, ended games
    def __init__(self, root):
        self.root, self.offsets, self.levels, self.done = root, {}, {}, set()

    def step(self):
        calls = gen = uncached = 0
        for path in glob.glob(f"{self.root}/**/*.jsonl", recursive=True):
            if "/files/" in path:  # (the games' workspaces: the model's own files)
                continue
            with open(path, "rb") as f:
                f.seek(self.offsets.get(path, 0))
                data = f.read()
            end = data.rfind(b"\n") + 1  # (a line still being written waits for the next minute)
            self.offsets[path] = self.offsets.get(path, 0) + end
            for raw in data[:end].splitlines():
                line = raw.decode("utf-8", "replace")
                head = line[:80]
                if '"type": "llm"' in head:
                    rec = json.loads(line)
                    calls += 1
                    gen += int((rec.get("usage") or {}).get("completion_tokens") or 0)
                    uncached += int(rec.get("uncached") or 0)
                elif '"type": "tool"' in head and (m := R_MON_TOOL.search(line)):
                    self.levels[path] = max(self.levels.get(path, 0), int(m.group(2)))
                elif '"type": "end"' in head:
                    self.done.add(path)
        return calls, gen, uncached, sum(self.levels.values()), len(self.done)


def monitor(every=60):
    t0 = time.time()
    prev, prev_t = server_metrics(), t0
    traces = TraceTail("/tmp/arc3_traces")
    log_at = os.path.getsize("/tmp/vllm_server.log")
    pin = ""
    with open("/kaggle/working/monitor.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(MON_FIELDS)
        while True:
            time.sleep(every)
            try:
                cur, now = server_metrics(), time.time()
                d = lambda k: cur.get(k, 0.0) - prev.get(k, 0.0)
                dt = max(1.0, now - prev_t)
                kv = cur.get("vllm:kv_cache_usage_perc", cur.get("vllm:gpu_cache_usage_perc", 0.0))
                queries, drafts = d("vllm:prefix_cache_queries_total"), d("vllm:spec_decode_num_drafts_total")
                with open("/tmp/vllm_server.log", "rb") as lf:
                    lf.seek(log_at)
                    new = lf.read().decode("utf-8", "replace")
                    log_at = lf.tell()
                pins = R_MON_PIN.findall(new)
                pin = pins[-1].replace(" ", "") if pins else pin
                calls, gen, uncached, levels, done = traces.step()
                row = [round((now - t0) / 60), round(d("vllm:generation_tokens_total") / dt),
                       round(d("vllm:prompt_tokens_total") / dt), int(cur.get("vllm:num_requests_running", 0)),
                       int(cur.get("vllm:num_requests_waiting", 0)), round(100 * kv, 1),
                       int(d("vllm:num_preemptions_total")), int(cur.get("vllm:num_preemptions_total", 0)),
                       round(100 * d("vllm:prefix_cache_hits_total") / queries, 1) if queries else "",
                       round(1 + d("vllm:spec_decode_num_accepted_tokens_total") / drafts, 2) if drafts else "",
                       int(d("vllm:request_success_total")), *gpu_stats(),
                       calls, round(gen / 1000), round(uncached / 1000), levels, done, pin]
                out.writerow(row)
                f.flush()
                r = dict(zip(MON_FIELDS, row))
                print(f"MON {r['min']:3d} min | gen {r['gen_tps']:5d} tok/s prompt {r['prompt_tps']:6d} | "
                      f"run {r['running']:2d} wait {r['waiting']:2d} | KV {r['kv_pct']:5.1f}% | "
                      f"preempt {r['preempt']} ({r['preempt_total']}) | prefix {r['prefix_hit_pct']}% | "
                      f"accept {r['accept_len']} | done reqs {r['reqs_done']} | GPU {r['gpu_mib']} MiB "
                      f"{r['power_w']} W {r['temp_c']} C {r['sm_mhz']} MHz {r['util_pct']}% | calls {calls} "
                      f"gen {r['gen_k']}k uncached {r['uncached_k']}k | levels {levels} ended {done} | {pin}",
                      flush=True)
                prev, prev_t = cur, now
            except Exception as e:  # noqa: BLE001 - the monitor never stops the run
                print(f"MON error {type(e).__name__}: {e}", flush=True)


def start_monitor():
    threading.Thread(target=monitor, daemon=True).start()
    print("monitor: a MON line a minute, /kaggle/working/monitor.csv", flush=True)
'''


PROBE_PLAY = """\
    # --probe: COPIES stand-in gateways (each its own scorecard) and a swarm on each, the slots split between them
    COPIES = __COPIES__
    gws = []
    for k in range(COPIES):
        os.makedirs(f"/tmp/gw{k}", exist_ok=True)
        log = open(f"/tmp/local_gateway_{k}.log", "w")
        gws.append((subprocess.Popen([sys.executable, "/tmp/local_gateway.py", ENVS, f"/tmp/gw{k}", str(LOCAL_PORT + k)],
                                     stdout=log, stderr=subprocess.STDOUT, text=True), log))
        if k:
            shutil.copytree(FW, f"{FW}-{k}", dirs_exist_ok=True)
    try:
        for k in range(COPIES):
            wait_for(f"http://127.0.0.1:{LOCAL_PORT + k}/api/healthcheck", timeout=120)
        swarms = [threading.Thread(target=play, args=("127.0.0.1", LOCAL_PORT + k, f"/tmp/client_recording_{k}"),
                                   kwargs={"fw": FW if k == 0 else f"{FW}-{k}",
                                           "env": {"ARC3_SLOTS": str(__SLOTS__ // COPIES + (k < __SLOTS__ % COPIES)),
                                                   "ARC3_TRACE_DIR": f"/tmp/arc3_traces/{k}"}})
                  for k in range(COPIES)]
        for t in swarms:
            t.start()
        for t in swarms:
            t.join()
        time.sleep(2)
    finally:
        for gw, log in gws:
            gw.terminate()
            log.close()
    for k in range(COPIES):
        print("".join(line for line in open(f"/tmp/local_gateway_{k}.log") if line.startswith("GATEWAY")))
"""


def probe_main(main: str, minutes: int, copies: int) -> str:
    """The commit run's last cell as the --probe: no stress test, COPIES gateways and swarms (PROBE_PLAY)."""
    start = '    gw_log = open("/tmp/local_gateway.log", "w")\n'
    end = '    print("".join(l for l in open("/tmp/local_gateway.log") if l.startswith("GATEWAY")))\n'
    stress = "    start_monitor()\n    stress_llm()\n"
    assert main.count(start) == 1 and main.count(end) == 1 and main.count(stress) == 1
    i, j = main.index(start), main.index(end) + len(end)
    play = PROBE_PLAY.replace("__COPIES__", str(copies)).replace("__SLOTS__", str(SLOTS))
    main = main[:i] + play + main[j:]
    return main.replace(stress, "    start_monitor()  # (--probe: no stress test - the games are the load)\n")


REPLICA_PLAY = r"""
    # --replica: one swarm, __GAMES__ games (the public ones + clones under new ids: the game's class, the gateway's id
    # on its frames) through the __SLOTS__ slots, as in the rerun: no traces, the framework and its recordings in
    # /kaggle/working, main.py's exit code ignored. HEALTH a minute: memory, OOM kills, processes, games ended
    import collections
    originals = sorted(os.listdir(ENVS))
    for k in range(1, 6):
        for g in originals:
            if len(os.listdir(ENVS)) >= __GAMES__:
                break
            new = g[:3] + "vwxyz"[k - 1]
            for ver in os.listdir(f"{ENVS}/{g}"):
                dst = f"{ENVS}/{new}/{ver}"
                shutil.copytree(f"{ENVS}/{g}/{ver}", dst)
                meta = json.load(open(f"{dst}/metadata.json"))
                meta.update(game_id=f"{new}-{ver}", class_name=g[0].upper() + g[1:], local_dir=dst)
                json.dump(meta, open(f"{dst}/metadata.json", "w"))
    print(f"replica: {len(os.listdir(ENVS))} games ({len(originals)} public + clones), {__SLOTS__} slots", flush=True)
    RFW, REC = "/kaggle/working/ARC-AGI-3-Agents", "/kaggle/working/server_recording"  # (the rerun's places)
    shutil.copytree(FW, RFW, dirs_exist_ok=True)
    R_END = re.compile(r"^ARC3 (\S+): levels .*? \d+/\d+s \((.*)\)\s*$")
    R_ERR = re.compile(r"^ARC3 (\S+): error (.*)$")
    ended = []  # (seconds into play, game, end reason)
    main_proc, t_play = None, time.time()

    def cg_stat():  # the container's memory.events (oom, oom_kill) and memory.stat (anon, file, shmem), bytes
        out = {}
        for name in ("memory.events", "memory.stat"):
            try:
                for line in open(f"/sys/fs/cgroup/{name}"):
                    key, value = line.split()[:2]
                    out[key] = int(value)
            except (OSError, ValueError):
                pass
        return out

    def proc_table():  # processes and RSS (GiB) by role
        roles, rss = collections.Counter(), collections.Counter()
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                status = open(f"/proc/{pid}/status").read()
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
                m = re.search(r"VmRSS:\s+(\d+)", status)
                pgid = os.getpgid(int(pid))
            except OSError:
                continue
            role = ("main" if main_proc and int(pid) == main_proc.pid else "vllm" if pgid == llm_server.pid
                    else "sandbox" if "forkserver" in cmd else "gateway" if "local_gateway" in cmd else "other")
            roles[role] += 1
            rss[role] += int(m.group(1)) / 2**20 if m else 0
        return roles, rss

    H_FIELDS = ["min", "mem_avail_gb", "cg_gb", "cg_max_gb", "anon_gb", "file_gb", "shmem_gb", "oom", "oom_kill",
                "main_alive", "vllm_alive", "main_rss_gb", "main_threads", "main_fds", "sandboxes", "sandbox_rss_gb",
                "vllm_rss_gb", "gateway_rss_gb", "other_rss_gb", "games_ended", "early_ends", "scorecard_closed"]

    def health(every=60):
        with open("/kaggle/working/health.csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(H_FIELDS)
            while True:
                time.sleep(every)
                try:
                    cg, (cur, mx), (roles, rss) = cg_stat(), cgroup_mem(), proc_table()
                    alive = main_proc is not None and main_proc.poll() is None
                    threads = fds = ""
                    if alive:
                        try:
                            status = open(f"/proc/{main_proc.pid}/status").read()
                            threads = int(re.search(r"Threads:\s+(\d+)", status).group(1))
                            fds = len(os.listdir(f"/proc/{main_proc.pid}/fd"))
                        except (OSError, AttributeError):
                            pass
                    closed = int("GATEWAY SCORE" in open("/tmp/local_gateway.log", errors="replace").read())
                    row = [round((time.time() - t_play) / 60), round(mem_available() / 2**30, 1), cur, mx,
                           round(cg.get("anon", 0) / 1e9, 1), round(cg.get("file", 0) / 1e9, 1),
                           round(cg.get("shmem", 0) / 1e9, 1), cg.get("oom", ""), cg.get("oom_kill", ""),
                           int(alive), int(llm_server.poll() is None), round(rss["main"], 1), threads, fds,
                           roles["sandbox"], round(rss["sandbox"], 1), round(rss["vllm"], 1), round(rss["gateway"], 1),
                           round(rss["other"], 1), len(ended),
                           sum(1 for e in ended if not e[2].startswith(("won", "budget"))), closed]
                    out.writerow(row)
                    f.flush()
                    print("HEALTH " + " | ".join(f"{k} {v}" for k, v in zip(H_FIELDS, row)), flush=True)
                except Exception as e:  # noqa: BLE001 - the health line never stops the run
                    print(f"HEALTH error {type(e).__name__}: {e}", flush=True)

    gw_log = open("/tmp/local_gateway.log", "w")
    gw = subprocess.Popen([sys.executable, "/tmp/local_gateway.py", ENVS, "/tmp", str(LOCAL_PORT)],
                          stdout=gw_log, stderr=subprocess.STDOUT, text=True)
    try:
        wait_for(f"http://127.0.0.1:{LOCAL_PORT}/api/healthcheck", timeout=300)
        with open(f"{RFW}/.env", "w") as f:
            f.write(f"SCHEME=http\nHOST=127.0.0.1\nPORT={LOCAL_PORT}\nARC_API_KEY=test-key-123\n"
                    f"ARC_BASE_URL=http://127.0.0.1:{LOCAL_PORT}/\nOPERATION_MODE=online\n"
                    f"ENVIRONMENTS_DIR=\nRECORDINGS_DIR={REC}\n")
        cg0, t_play = cg_stat(), time.time()
        main_proc = subprocess.Popen([sys.executable, "main.py", "--agent", "myagent"], cwd=RFW,
                                     env={**os.environ, "MPLBACKEND": "agg", "ARC3_TRACE_DIR": ""},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=health, daemon=True).start()
        KILL_AT = __KILL__
        if KILL_AT is not None:  # (--replica-kill-llm) the model server dies: every slot goes silent

            def kill_llm():
                time.sleep(KILL_AT * 60)
                os.killpg(llm_server.pid, signal.SIGKILL)
                print(f"REPLICA killed vLLM at minute {KILL_AT} of play", flush=True)

            threading.Thread(target=kill_llm, daemon=True).start()
        for line in main_proc.stdout:
            print(line, end="")
            if m := R_END.match(line):
                ended.append((round(time.time() - t_play), m.group(1), m.group(2)))
            elif m := R_ERR.match(line):
                ended.append((round(time.time() - t_play), m.group(1), "agent error: " + m.group(2)))
        code = main_proc.wait()
        print(f"REPLICA main.py exit code {code} after {time.time() - t_play:.0f}s of play (the deadline "
              f"{deadline - time.time():+.0f}s from now); {len(ended)} games ended", flush=True)
        for reason, n in collections.Counter(re.sub(r"\d+", "N", e[2])[:100] for e in ended).most_common():
            print(f"REPLICA end reason {n:3d} x {reason}", flush=True)
        for t, g, reason in ended:
            if not reason.startswith(("won", "budget")):
                print(f"REPLICA early end at {t}s: {g}: {reason[:400]}", flush=True)
        time.sleep(2)
    finally:
        if main_proc is not None and main_proc.poll() is None:
            main_proc.kill()
        gw.terminate()
        gw_log.close()
    gateway = "".join(line for line in open("/tmp/local_gateway.log") if line.startswith("GATEWAY"))
    print(gateway or "REPLICA no GATEWAY lines: main.py did not close the scorecard", flush=True)
    cg = cg_stat()
    print(f"REPLICA container OOM events: oom {cg0.get('oom')} -> {cg.get('oom')}, "
          f"oom_kill {cg0.get('oom_kill')} -> {cg.get('oom_kill')}", flush=True)
    r = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, check=False)
    kills = [line for line in r.stdout.splitlines() if re.search(r"oom|killed process|out of memory", line, re.I)]
    print("REPLICA dmesg: " + ("\n".join(kills[-30:]) or f"nothing ({r.stderr.strip()[:120]})"), flush=True)
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(REC) for x in fs)
    print(f"REPLICA recordings {size / 1e9:.2f} GB in {REC} (removed)", flush=True)
    shutil.rmtree(REC, ignore_errors=True)
    shutil.rmtree(RFW, ignore_errors=True)
"""


def replica_main(main: str, games: int) -> str:
    """The commit run's last cell as the --replica: no stress test, one gateway with `games` games (REPLICA_PLAY)."""
    start = '    gw_log = open("/tmp/local_gateway.log", "w")\n'
    end = '    print("".join(l for l in open("/tmp/local_gateway.log") if l.startswith("GATEWAY")))\n'
    stress = "    start_monitor()\n    stress_llm()\n"
    assert main.count(start) == 1 and main.count(end) == 1 and main.count(stress) == 1
    i, j = main.index(start), main.index(end) + len(end)
    play = REPLICA_PLAY.lstrip("\n").replace("__GAMES__", str(games)).replace("__SLOTS__", str(SLOTS))
    play = play.replace("__KILL__", repr(REPLICA_KILL_LLM))
    main = main[:i] + play + main[j:]
    return main.replace(stress, "    start_monitor()  # (--replica: no stress test, as in the rerun)\n")


def build_cells() -> list[dict]:
    setup = dedent(
        f"""\
        import os, shutil, subprocess, sys, time
        import requests

        RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
        COMP = next(p for p in ["/kaggle/input/competitions/{COMPETITION}",
                                "/kaggle/input/{COMPETITION}"] if os.path.exists(p))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                        "--find-links", f"{{COMP}}/arc_agi_3_wheels", "arc-agi", "python-dotenv"],
                       check=True)

        # Framework copy with MyAgent registered. /tmp keeps it out of the notebook outputs
        # during commit; the rerun uses /kaggle/working like the official starter.
        FW = "/kaggle/working/ARC-AGI-3-Agents" if RERUN else "/tmp/ARC-AGI-3-Agents"
        shutil.copytree(f"{{COMP}}/ARC-AGI-3-Agents", FW, dirs_exist_ok=True)
        shutil.copy("/tmp/my_agent.py", f"{{FW}}/agents/templates/my_agent.py")
        with open(f"{{FW}}/agents/__init__.py", "w") as f:
            f.write({FRAMEWORK_INIT!r})
        print("rerun:", RERUN, "| data:", COMP, "| framework:", FW)


        def run(cmd, **kw):
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, **kw)
            for line in p.stdout:
                print(line, end="")
            # Never fail the rerun on main.py's exit code (the gateway owns the submission).
            # main.py ends via os.kill(SIGINT), which is exit code 2 on Windows (local tests).
            if p.wait() and not RERUN and not (os.name == "nt" and p.returncode == 2):
                raise RuntimeError(f"{{cmd}} exited with {{p.returncode}}")


        def wait_for(url, timeout):
            t0 = time.time()
            while True:
                try:
                    if requests.get(url, timeout=5).ok:
                        return
                except requests.RequestException:
                    pass
                if time.time() - t0 > timeout:
                    raise TimeoutError(url)
                time.sleep(2)


        def play(host, port, recordings_dir, fw=None, env=None):
            fw = fw or FW
            with open(f"{{fw}}/.env", "w") as f:
                f.write(f"SCHEME=http\\nHOST={{host}}\\nPORT={{port}}\\nARC_API_KEY=test-key-123\\n"
                        f"ARC_BASE_URL=http://{{host}}:{{port}}/\\nOPERATION_MODE=online\\n"
                        f"ENVIRONMENTS_DIR=\\nRECORDINGS_DIR={{recordings_dir}}\\n")
            t0 = time.time()
            run([sys.executable, "main.py", "--agent", "myagent"], cwd=fw,
                env={{**os.environ, "MPLBACKEND": "agg", **(env or {{}})}})
            print(f"main.py finished in {{time.time() - t0:.0f}}s")
        """
    )
    minutes = COMMIT_MINUTES
    if EVAL:
        game_s = 31_500 * SLOTS // 110
        games_s = -(-PUBLIC_GAMES * game_s // SLOTS)  # (one budget: the 25 games' share of the rerun's)
        games_expr = 'sorted(os.listdir(f"{COMP}/environment_files"))'
        save = (
            'subprocess.run(["tar", "czf", "/kaggle/working/arc3_traces.tgz", "-C", "/tmp", '
            '"arc3_traces"], check=False)'
        )
    else:
        games_s, games_expr = minutes * 60, repr(list(COMMIT_GAMES))
        save = "pass"
    if REPLICA:
        games_s, games_expr, save = REPLICA[0] * 60, 'sorted(os.listdir(f"{COMP}/environment_files"))', "pass"
    if PROBE:
        games_s, games_expr = PROBE[0] * 60, 'sorted(os.listdir(f"{COMP}/environment_files"))'
        save = (
            'subprocess.run(["tar", "czf", "/kaggle/working/arc3_traces.tgz", "-C", "/tmp", '
            '"arc3_traces"], check=False)'
        )
    main = MONITOR.replace("__PORT__", str(LLM_PORT)).lstrip() + "\n\n" + dedent(
        f"""\
        # the agent's settings (read by submission/my_agent.py inside main.py). Rerun: the games'
        # hard deadline is {CLOSING_S}s before the notebook's {TIME_LIMIT_S}s limit. Commit run: a quick
        # pipeline check - {len(COMMIT_GAMES)} public games, {minutes} min each, concurrently.
        NO_MODEL = {COMMIT_NO_MODEL!r}  # (--commit-no-model) a commit run without the model and games
        if not RERUN and not NO_MODEL:  # commit runs: the MON lines, and the server's memory settings under peak load
            start_monitor()
            stress_llm()
        deadline = (T_START + {TIME_LIMIT_S} - {CLOSING_S} if RERUN
                    else time.time() + {games_s})
        print(f"setup {{SETUP_S:.0f}}s; the games get {{deadline - time.time():.0f}}s "
              f"(rerun: {TIME_LIMIT_S} - {CLOSING_S} - setup)", flush=True)
        os.environ.update({{
            "PYTHONPATH": PKG, "ARC3_LLM_URL": "http://127.0.0.1:{LLM_PORT}", "ARC3_SLOTS": "{SLOTS}",
            "ARC3_DEADLINE": str(deadline), "ARC3_TRACE_DIR": "" if RERUN else "/tmp/arc3_traces"}})
        LOCAL_PORT = 18001  # stand-in gateway; not 8001 so it can't clash with local services
        if RERUN:
            wait_for("http://gateway:8001/api/games", timeout=1800)
            play("gateway", 8001, "/kaggle/working/server_recording")
        elif NO_MODEL:
            print("commit run without the model (--commit-no-model): no games", flush=True)
            import pandas as pd
            pd.DataFrame([["1_0", "1", True, 1]],
                         columns=["row_id", "game_id", "end_of_game", "score"]
                         ).to_parquet("/kaggle/working/submission.parquet", index=False)
        else:
            with open("/tmp/local_gateway.py", "w") as f:
                f.write({LOCAL_GATEWAY!r})
            ENVS = "/tmp/commit_envs"  # the stand-in gateway serves only the commit games
            for g in {games_expr}:
                shutil.copytree(f"{{COMP}}/environment_files/{{g}}", f"{{ENVS}}/{{g}}", dirs_exist_ok=True)
            gw_log = open("/tmp/local_gateway.log", "w")
            gw = subprocess.Popen([sys.executable, "/tmp/local_gateway.py",
                                   ENVS, "/tmp", str(LOCAL_PORT)],
                                  stdout=gw_log, stderr=subprocess.STDOUT, text=True)
            try:
                wait_for(f"http://127.0.0.1:{{LOCAL_PORT}}/api/healthcheck", timeout=120)
                play("127.0.0.1", LOCAL_PORT, "/tmp/client_recording")
                time.sleep(2)
            finally:
                gw.terminate()
                gw_log.close()
            print("".join(l for l in open("/tmp/local_gateway.log") if l.startswith("GATEWAY")))
            print(f"compile caches: new while playing {{cache_new(CACHE_AT_UP)}}", flush=True)
            print(f"notebook time {{time.time() - T_START:.0f}}s")
            {save}
            shutil.copy("/tmp/vllm_server.log", "/kaggle/working/vllm_server.log")  # diagnostics

            import pandas as pd
            pd.DataFrame([["1_0", "1", True, 1]],
                         columns=["row_id", "game_id", "end_of_game", "score"]
                         ).to_parquet("/kaggle/working/submission.parquet", index=False)
        """
    )
    if PROBE:
        main = probe_main(main, *PROBE)
    if REPLICA:
        main = replica_main(main, REPLICA[1])
    package = dedent(
        f"""\
        # our harness package (src/arcagi3), embedded
        import base64, io, tarfile, time
        T_START = time.time()  # the notebook's time limit counts from here (roughly)
        PKG = "/tmp/arc3pkg"
        ARC3_PKG_B64 = {package_b64()!r}
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARC3_PKG_B64))).extractall(PKG)
        print("harness package ->", PKG)
        """
    )
    return [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": "# ARC-AGI-3 submission\n\nGenerated by `scripts/build_notebook.py` "
            "from `submission/my_agent.py` and `src/arcagi3`; do not edit by hand.",
        },
        code(package),
        code("%%writefile /tmp/my_agent.py\n" + agent_source()),
        code(setup),
        code(LLM_SERVER),
        code(main),
    ]


# --sweep: server configs compared under the real harness - per config vLLM restarts with its flags
# and the 25 public games play from their start for SWEEP_MINUTES with SLOTS at once (the rerun's
# load); vLLM's 10 s metrics, spec-decode acceptance and nvidia-smi dmon (SM / memory-bandwidth
# utilisation) are summarised per config (SWEEP lines, sweep.json), and a torch profile (with the
# per-kernel CUDA time table) is captured where asked. Config names: base, mtp<k>, batch<n>,
# seqs<n> (more slots), eager; "+prof" adds a profile, "@<min>" another window length.
SWEEP_CELL = r"""
# sweep: per server config, the public games from their start (the real harness) - throughput,
# acceptance, GPU utilisation; profiles in /kaggle/working/prof_<config>
import json, re, signal, statistics as st, threading
SWEEP = __SWEEP__
PROFILER = __PROFILER__  # (+prof windows: vLLM's torch profiler, recording between /start_profile and /stop_profile)
BASE_CMD, BASE_ENV = list(LLM_CMD), dict(llm_env)
UNIT = {0: 16, 2: 16, 3: 128, 4: 112}  # the prefix match unit must divide the KV block (it grows with MTP)
RESULTS = []


def set_flag(cmd, name, value=None, drop=False):
    if name in cmd:
        i = cmd.index(name)
        if drop:
            del cmd[i:i + 2]
        else:
            cmd[i + 1] = str(value)
    elif not drop:
        cmd += [name, str(value)]


def build(name, edits, prof_at):
    cmd, env = list(BASE_CMD), dict(BASE_ENV)
    seqs = edits.get("seqs", __SEQS__)
    k = edits.get("mtp", __MTP__)
    if k == 0:  # (RecoverSSM verifies drafts: without MTP it must be off)
        set_flag(cmd, "--speculative-config", drop=True)
        env["VLLM_ARC3_GDN_RECOVERSSM"] = "0"
        env.pop("VLLM_QWEN4_EXP_DRAFT_VOCAB", None)
    else:
        i = cmd.index("--speculative-config")
        spec = json.loads(cmd[i + 1])
        spec["num_speculative_tokens"] = k
        cmd[i + 1] = json.dumps(spec)
    set_flag(cmd, "--max-cudagraph-capture-size", -(-seqs * (1 + k) // 8) * 8)
    set_flag(cmd, "--prefix-match-unit", UNIT.get(k, 128))
    set_flag(cmd, "--max-num-seqs", seqs)
    if "batch" in edits:
        set_flag(cmd, "--max-num-batched-tokens", edits["batch"])
    if edits.get("eager"):
        cmd.append("--enforce-eager")
    if prof_at:  # (only here: the profiler config is part of vLLM's compile-cache key)
        cmd += ["--profiler-config", json.dumps(PROFILER | {"torch_profiler_dir": f"/kaggle/working/prof_{name}"})]
    return cmd, env


def cache_files():
    return sum(len(files) for _, _, files in os.walk("/tmp/fn-cache"))


def save_cache():
    # the compile / tuning caches so far (/tmp/fn-cache) for the serving dataset: save as
    # submission/build/fn-cache.tgz, then scripts/serving_dataset.py --push; the listing shows anything compiled
    # outside /tmp/fn-cache
    print(subprocess.run("du -sh /tmp/fn-cache/* /tmp/*/ ~/.cache/* ~/.[a-z]* 2>/dev/null | sort -h | tail -30",
                         shell=True, capture_output=True, text=True).stdout, flush=True)
    subprocess.run(["tar", "-I", "pigz" if shutil.which("pigz") else "gzip", "-cf", "/kaggle/working/fn-cache.tgz",
                    "-C", "/tmp", "fn-cache"], check=True)
    print(f"fn-cache.tgz: {os.path.getsize('/kaggle/working/fn-cache.tgz') >> 20} MB, {cache_files()} files", flush=True)


def rewarm():
    # a new server process on exactly the saved caches (as the submission will start): stop vLLM, replace
    # /tmp/fn-cache by the tarball; the next window restarts vLLM - its startup, JIT-monitor events and new
    # cache files show what the saved caches miss
    try:
        os.killpg(llm_server.pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(15)
    shutil.rmtree("/tmp/fn-cache", ignore_errors=True)
    subprocess.run(["tar", "-I", "pigz" if shutil.which("pigz") else "gzip", "-xf", "/kaggle/working/fn-cache.tgz",
                    "-C", "/tmp"], check=True)
    print(f"rewarm: /tmp/fn-cache restored from fn-cache.tgz ({cache_files()} files)", flush=True)


def restart(cmd, env):
    global LLM_CMD, llm_env
    try:
        os.killpg(llm_server.pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(15)  # (the GPU memory is freed)
    LLM_CMD, llm_env = cmd, env
    t = time.time()
    start_llm()
    up = llm_ready(2400)
    if not up and retry_prefix_unit():
        up = llm_ready(2400)
    if not up:
        print_server_failure(40)
        raise RuntimeError("vLLM did not come up")
    return time.time() - t


def capture_profile(name):
    try:
        requests.post(f"http://127.0.0.1:__PORT__/start_profile", timeout=120)
        time.sleep(30)
        requests.post(f"http://127.0.0.1:__PORT__/stop_profile", timeout=1200)
        print(f"profile {name}: captured", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"profile {name}: failed: {e}", flush=True)


R_STATS = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) "
                     r"tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%, "
                     r"Prefix cache hit rate: ([\d.]+)%")
R_ACC = re.compile(r"Mean acceptance length: ([\d.]+)")
R_INIT = re.compile(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+)")


def dmon_means(path, skip_s):
    head, rows = None, []
    for line in open(path, errors="replace"):
        if line.startswith("# gpu"):
            head = line[1:].split()
        elif head and line.strip() and not line.startswith("#"):
            rows.append(line.split())
    rows = rows[skip_s // 5:]
    col = lambda c: st.mean(float(r[head.index(c)]) for r in rows if r[head.index(c)] not in ("-",)) if rows and c in head else float("nan")
    return col("sm"), col("mem")


# the competition gateway's game order
GAME_ORDER = ("cd82,g50t,r11l,lf52,bp35,m0r0,re86,wa30,ar25,sk48,tn36,ka59,sb26,tr87,cn04,sp80,su15,"
              "s5i5,vc33,ft09,ls20,dc22,lp85,sc25,tu93").split(",")


def envs_for(n):
    # the first n games, one per slot, each for the whole window. (Until 2026-10-04 the sweeps played
    # all 25: the scheduler's fair share was then 14 min of a 25-min window, the second wave left 3 of
    # 14 slots idle - 12.3 running instead of ~13.8 - and that differed with the slot count.)
    d = f"/tmp/sweep_envs_{n}"
    games = [g for g in GAME_ORDER if os.path.isdir(f"{COMP}/environment_files/{g}")][:n]
    for g in games:
        shutil.copytree(f"{COMP}/environment_files/{g}", f"{d}/{g}", dirs_exist_ok=True)
    return d


with open("/tmp/local_gateway.py", "w") as f:
    f.write(__GATEWAY__)
saved = False
JOB_END = T_START + __JOB_S__ if __JOB_S__ else float("inf")  # (--sweep-job-minutes: windows shrink to fit)
RESTART_S = 9 * 60  # (a restart reloads the weights: ~7 min on Kaggle)
for n, (name, edits, minutes, prof_at) in enumerate(SWEEP):
    if name in ("cache", "rewarm"):  # (steps, not configs: save the caches / restart on the saved ones)
        print(f"\n===== SWEEP STEP {name}", flush=True)
        if name == "rewarm" and JOB_END - time.time() < RESTART_S + 5 * 60:
            print("skipped: not enough job time left for a restart and a window", flush=True)
            continue
        save_cache() if name == "cache" else rewarm()
        saved = saved or name == "cache"
        continue
    try:
        cmd, env = build(name, edits, prof_at)
        startup = 0.0
        restarting = bool(n) or cmd != LLM_CMD or env != llm_env
        left_min = (JOB_END - time.time() - (RESTART_S if restarting else 0) - 180) / 60
        if left_min < 3:
            raise RuntimeError(f"skipped: {left_min:.0f} min of job time left")
        minutes = int(min(minutes, left_min))  # (no --sweep-job-minutes: left_min is inf)
        prof_at = min(prof_at, max(1, minutes - 2)) if prof_at else 0
        print(f"\n===== SWEEP CONFIG {name}: {edits}, {minutes} min", flush=True)
        with open("/tmp/vllm_server.log", "rb") as f:
            init_offset = f.seek(0, 2)
        files0 = cache_files()
        if restarting:
            startup = restart(cmd, env)
        port = 18001 + n  # (a fresh gateway: the games start over)
        envs = envs_for(edits.get("slots", edits.get("seqs", __SEQS__)))
        gw = subprocess.Popen([sys.executable, "/tmp/local_gateway.py", envs, f"/tmp/gw_{name}", str(port)],
                              stdout=open(f"/tmp/gw_{name}.log", "w"), stderr=subprocess.STDOUT)
        wait_for(f"http://127.0.0.1:{port}/api/healthcheck", timeout=120)
        dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "um", "-d", "5"],
                                stdout=open(f"/kaggle/working/dmon_{name}.txt", "w"), stderr=subprocess.DEVNULL)
        with open("/tmp/vllm_server.log", "rb") as f:
            offset = f.seek(0, 2)
        os.environ.update({"PYTHONPATH": PKG, "ARC3_LLM_URL": "http://127.0.0.1:__PORT__",
                           "ARC3_SLOTS": str(edits.get("slots", edits.get("seqs", __SEQS__))),
                           "ARC3_DEADLINE": str(time.time() + minutes * 60 + 30),
                           "ARC3_TRACE_DIR": ""})
        if prof_at:
            threading.Timer(prof_at * 60, capture_profile, args=(name,)).start()
        t0 = time.time()
        play("127.0.0.1", port, f"/tmp/rec_{name}")
        dmon.terminate()
        gw.terminate()
        with open("/tmp/vllm_server.log", "rb") as f:
            start = 0 if n == 0 else init_offset  # (the first window plays on the server cell's server)
            f.seek(start)
            boot = f.read(offset - start).decode("utf-8", "replace")
            seg = f.read().decode("utf-8", "replace")
        init = [float(x) for x in R_INIT.findall(boot)]
        rows = [tuple(map(float, m.groups())) for m in R_STATS.finditer(seg)][__WARM__:]
        acc = [float(a) for a in R_ACC.findall(seg)][__WARM__:]
        sm, mem = dmon_means(f"/kaggle/working/dmon_{name}.txt", __WARM__ * 10)
        mean = lambda i: st.mean(r[i] for r in rows) if rows else float("nan")
        res = {"name": name, "edits": edits, "minutes": minutes, "startup_s": round(startup),
               "gen_tps": round(mean(1), 1), "prompt_tps": round(mean(0), 1), "running": round(mean(2), 2),
               "waiting": round(mean(3), 2), "kv_pct": round(mean(4), 1), "prefix_hit_pct": rows[-1][5] if rows else None,
               "acceptance": round(st.mean(acc), 3) if acc else None, "sm_pct": round(sm, 1), "mem_bw_pct": round(mem, 1),
               "samples": len(rows), "play_s": round(time.time() - t0),
               # compiles / tunings this window needed: the JIT monitor's events after warmup, new cache files
               "engine_init_s": init[-1] if init else None, "jit_events": seg.count("jit_monitor.py"),
               "cache_new_files": cache_files() - files0}
    except Exception as e:  # noqa: BLE001 - a config that fails is reported, the sweep goes on
        res = {"name": name, "edits": edits, "error": f"{type(e).__name__}: {e}"}
    RESULTS.append(res)
    print("SWEEP", json.dumps(res), flush=True)
    json.dump(RESULTS, open("/kaggle/working/sweep.json", "w"), indent=1)

print("\nSWEEP SUMMARY")
for r in RESULTS:
    if "error" in r:
        print(f"  {r['name']:14s} ERROR {r['error'][:150]}")
    else:
        print(f"  {r['name']:14s} gen {r['gen_tps']:6.1f} tok/s  prompt {r['prompt_tps']:7.1f}  running {r['running']:5.2f}  "
              f"KV {r['kv_pct']:5.1f}%  prefix {r['prefix_hit_pct']}%  accept {r['acceptance']}  SM {r['sm_pct']}%  "
              f"mem-bw {r['mem_bw_pct']}%  startup {r['startup_s']}s  engine init {r['engine_init_s']}s  "
              f"JIT events {r['jit_events']}  new cache files {r['cache_new_files']}")
if not saved:  # (no explicit cache step: the caches at the end)
    save_cache()
shutil.copy("/tmp/vllm_server.log", "/kaggle/working/vllm_server.log")
import pandas as pd
pd.DataFrame([["1_0", "1", True, 1]], columns=["row_id", "game_id", "end_of_game", "score"]
             ).to_parquet("/kaggle/working/submission.parquet", index=False)
"""
SWEEP_WARM = 18  # 10 s samples left out at the start of a window (3 min: the games' first turns)


def parse_sweep(spec: str, minutes: int) -> list:
    """'base+prof,mtp2,batch8192,eager+prof@12' -> [name, edits, minutes, profile_at_minute]."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if item in ("cache", "rewarm"):  # steps: save the caches / restart on the saved caches
            out.append([item, {}, 0, 0])
            continue
        mins = int(item.split("@")[1]) if "@" in item else minutes
        name = item.split("@")[0]
        prof = name.endswith("+prof")
        base = name.removesuffix("+prof")
        edits: dict = {}
        for part in filter(None, base.split("_")):
            if m := re.fullmatch(r"mtp(\d)", part):
                edits["mtp"] = int(m.group(1))
            elif m := re.fullmatch(r"batch(\d+)", part):
                edits["batch"] = int(m.group(1))
            elif m := re.fullmatch(r"seqs(\d+)", part):
                edits["seqs"] = int(m.group(1))
            elif m := re.fullmatch(r"slots(\d+)", part):  # games played at once (default: seqs)
                edits["slots"] = int(m.group(1))
            elif part == "eager":
                edits["eager"] = True
            elif part != "base":
                raise SystemExit(f"unknown sweep config part {part!r} in {item!r}")
        tag = f"{base}{len([o for o in out if o[0].startswith(base)]) or ''}"
        out.append([tag, edits, mins, round(mins * 0.6) if prof else 0])
    return out


def build_sweep_cells(spec: list, job_minutes: int = 0) -> list[dict]:
    # the server cell's server is the submission's, byte for byte (its compile caches are the ones a
    # submission finds); a +prof window restarts it with the profiler config added
    prof = {
        "profiler": "torch",
        "torch_profiler_with_stack": False,
        "torch_profiler_dump_cuda_time_total": True,
        "warmup_iterations": 5,
        "active_iterations": 60,
    }
    server = LLM_SERVER
    sweep = (
        SWEEP_CELL.replace("__SWEEP__", repr(spec))
        .replace("__PROFILER__", repr(prof))
        .replace("__GATEWAY__", repr(LOCAL_GATEWAY))
        .replace("__PORT__", str(LLM_PORT))
        .replace("__SEQS__", str(MAX_NUM_SEQS))
        .replace("__MTP__", str(MTP_TOKENS))
        .replace("__WARM__", str(SWEEP_WARM))
        .replace("__JOB_S__", str(job_minutes * 60))
    )
    cells = build_cells()
    # the submission's cells up to the server (package, agent, setup), the server with the profiler
    # configured (it records only between /start_profile and /stop_profile), then the sweep
    head = cells[:4]
    return [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": "# ARC-AGI-3 serving sweep\n\nGenerated by `scripts/build_notebook.py --sweep`: "
            f"configs {[s[0] for s in spec]}.",
        },
        *head[1:],
        code(server),
        code(sweep),
    ]


def main() -> None:
    global HARNESS_COMMIT, EVAL, LLM_SERVER, COMMIT_NO_MODEL, PROBE, REPLICA, REPLICA_KILL_LLM
    global KV_FP4, LM_HEAD_FP8, SLOTS, MAX_NUM_SEQS
    p = argparse.ArgumentParser()
    p.add_argument("--accelerator", choices=ACCELERATORS, default="rtx6000")
    p.add_argument("--public", action="store_true", help="make the kernel public")
    p.add_argument("--dataset", action="append", default=[], help="extra dataset source")
    p.add_argument("--model", action="append", default=[], help="extra model source")
    p.add_argument(
        "--harness",
        default=HARNESS_COMMIT,
        help="commit to package the harness from (worktree: the working tree)",
    )
    p.add_argument(
        "--mtp",
        type=int,
        default=MTP_TOKENS,
        help="MTP draft tokens (speculative decoding; CUDA graphs sized to match)",
    )
    p.add_argument(
        "--runtime-patches",
        default=RUNTIME_PATCHES,
        help="our runtime patches (runtime_patches/apply.py ids, comma-separated; none = the stock runtime)",
    )
    p.add_argument(
        "--mtp-index-share",
        action=argparse.BooleanOptionalAction,
        default=MTP_INDEX_SHARE,
        help="MTP draft steps reuse step 0's QSA top-k indices",
    )
    p.add_argument(
        "--eval",
        metavar="NAME",
        help="an evaluation kernel (arcagi3-eval-NAME): all 25 public games, the rerun's time per game",
    )
    p.add_argument(
        "--sweep",
        metavar="NAME",
        help="a server-config sweep kernel (arcagi3-sweep-NAME) under the real harness",
    )
    p.add_argument(
        "--sweep-configs",
        default="base+prof,mtp2,mtp0,batch8192,eager+prof@12,base",
        help="comma list: base, mtp<k>, batch<n>, seqs<n>, eager (joined with _), +prof, @<minutes>",
    )
    p.add_argument("--sweep-minutes", type=int, default=25, help="play time per config")
    p.add_argument(
        "--sweep-job-minutes",
        type=int,
        default=0,
        help="the whole job (from the first cell) ends within this: windows shrink or are skipped (0 = no limit)",
    )
    p.add_argument(
        "--kv-fp4",
        action="store_true",
        help="the QSA KV cache in NVFP4 (1.57x KV tokens; runtime_patches qsa-kv-nvfp4)",
    )
    p.add_argument(
        "--lm-head-fp8",
        action="store_true",
        help="the target LM head in FP8 (runtime_patches lm-head-fp8; changes outputs)",
    )
    p.add_argument(
        "--slots",
        type=int,
        default=SLOTS,
        help="games at once = the server's max-num-seqs (CUDA graphs sized to match)",
    )
    p.add_argument(
        "--sm12x-moe",
        action="store_true",
        help="FlashInfer 0.7.1 (the serving dataset's wheels) and its SM12x NVFP4 MoE for the routed experts",
    )
    p.add_argument(
        "--best",
        choices=sorted(BEST_PATCHES),
        help="a measured serving configuration (runtime_patches/BEST_CONFIGS.md): its runtime patches, KV cache, "
        "environment and game count (--slots overrides); implies --sm12x-moe",
    )
    p.add_argument(
        "--commit-no-model",
        action="store_true",
        help="the commit run stops after the runtime and its patches: no vLLM, no games (the rerun is unchanged)",
    )
    p.add_argument(
        "--embed-apply",
        action="store_true",
        help="(always on since 2026-10-31, kept for old command lines) runtime_patches/apply.py in the notebook",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="start without the serving dataset's compile caches (a cache sweep: --sweep NAME --sweep-configs "
        "base@30,cache,rewarm,base@5 --no-cache builds them for exactly this configuration)",
    )
    p.add_argument(
        "--tune-qsa",
        type=int,
        default=0,
        metavar="MINUTES",
        help="(with the qsa-tables patch) tune the QSA INT read on Kaggle's GPU for up to MINUTES before vLLM "
        "starts (runtime_patches/dev/tune_qsa.py) and serve with the table; /kaggle/working/qsa_tables.json",
    )
    p.add_argument(
        "--expert-mask",
        metavar="JSON",
        help="(--best int; default since 2026-10-31: runtime_patches/expert_masks/s3_t9216.json) serve with this expert-pruning mask ({layer: [pruned expert ids]}, e.g. "
        "runtime_patches/expert_masks/s3_t9216.json: a different count per layer), inlined in the server's "
        "environment",
    )
    p.add_argument(
        "--runtime",
        action="store_true",
        help=f"(with --best int / nvfp4) build the kernel that builds their prebuilt runtime ({RUNTIME_KERNEL}, CPU) "
        "into submission/build/runtime instead of a notebook: push it after a change to apply.py, the patches or "
        "FlashInfer, before the notebook",
    )
    p.add_argument(
        "--test",
        metavar="NAME",
        help="the submission notebook as kernel arcagi3-test-NAME (submission/build/test-NAME): its commit run checks "
        "a build without a new version of the submission kernel",
    )
    p.add_argument(
        "--probe",
        metavar="NAME",
        help="every slot busy for --probe-minutes (kernel arcagi3-probe-NAME): --probe-copies gateways with the 25 "
        "public games each and a swarm on each, the slots split between them; MON lines, no stress test, traces",
    )
    p.add_argument("--probe-minutes", type=int, default=60, help="(--probe) play time")
    p.add_argument("--probe-copies", type=int, default=2, help="(--probe) gateways x 25 games (2: 50 games)")
    p.add_argument(
        "--replica",
        metavar="NAME",
        help="the rerun's shape for --replica-minutes (kernel arcagi3-replica-NAME): one swarm with --replica-games "
        "games (public + clones), no traces, HEALTH lines (memory, OOM kills, processes), every game's end reason",
    )
    p.add_argument("--replica-minutes", type=int, default=60, help="(--replica) play time")
    p.add_argument("--replica-games", type=int, default=110, help="(--replica) games (the rerun: 110)")
    p.add_argument("--replica-kill-llm", type=int, metavar="MIN", help="(--replica) kill vLLM at this minute of play")
    p.add_argument(
        "--layers-runtime",
        action="store_true",
        help="(--best int / nvfp4) set the runtime up from the vLLM image's layers on every start, as before the "
        "prebuilt runtime (its overlay, our patches, the FlashInfer install)",
    )
    args = p.parse_args()
    if args.best in ("int", "nvfp4") and not args.expert_mask:  # (2026-10-31: the s3 mask is the default)
        args.expert_mask = str(ROOT / "runtime_patches" / "expert_masks" / "s3_t9216.json")
    if args.best:
        if args.kv_fp4 or args.lm_head_fp8 or args.runtime_patches != RUNTIME_PATCHES:
            p.error("--best sets the runtime patches and the KV cache: no --kv-fp4 / --lm-head-fp8 / --runtime-patches")
        args.runtime_patches, args.sm12x_moe = BEST_PATCHES[args.best], True
        if args.slots == SLOTS:
            args.slots = BEST_SLOTS[args.best]
    if args.expert_mask and args.best not in ("int", "nvfp4"):
        p.error("--expert-mask needs --best int (the configuration that prunes experts)")
    HARNESS_COMMIT = None if args.harness == "worktree" else args.harness
    if args.best in ("int", "nvfp4") and b"arc_session" not in harness_files().get("agent/loop.py", b""):
        print("WARNING: --best int's session-retention needs the harness's session tags, which this harness does "
              "not send (main's harness since 2026-10-29 does): the rest of PS still applies")
    kernel_id, out_dir = KERNEL_ID, BUILD_DIR
    EVAL = args.eval
    KV_FP4, LM_HEAD_FP8 = args.kv_fp4, args.lm_head_fp8
    patches = "" if args.runtime_patches == "none" else args.runtime_patches
    if KV_FP4:  # (qsa-fused-prepare writes the FP8 cache itself: off under NVFP4)
        keep = [x for x in patches.split(",") if x and x != "qsa-fused-prepare"]
        patches = ",".join(keep + ["kv-copy-chunked", "qsa-kv-nvfp4"])
    if LM_HEAD_FP8:
        patches = ",".join([x for x in patches.split(",") if x] + ["lm-head-fp8"])
    if args.sm12x_moe:
        have = [x for x in patches.split(",") if x]
        patches = ",".join(have + [x for x in SM12X_PATCHES if x not in have])
    found = importlib.util.spec_from_file_location(
        "runtime_apply", ROOT / "runtime_patches" / "apply.py"
    )
    apply = importlib.util.module_from_spec(found)
    found.loader.exec_module(apply)
    wanted = {x for x in patches.split(",") if x}
    for patch in apply.PATCHES:  # (here, not as a stock runtime on Kaggle)
        missing = set(patch.get("requires", ())) - wanted
        assert patch["id"] not in wanted or not missing, f"{patch['id']} requires {sorted(missing)}"
    unknown = wanted - {patch["id"] for patch in apply.PATCHES}
    assert not unknown, f"unknown runtime patches: {sorted(unknown)}"
    prebuilt = args.best in PREBUILT_BEST and not args.layers_runtime
    if args.runtime:  # (the kernel that builds the prebuilt runtime, not a serving notebook)
        if args.best not in PREBUILT_BEST:
            p.error("--runtime builds the runtime of --best int / nvfp4: give one of them")
        write_runtime_kernel(patches)
        return
    if patches != RUNTIME_PATCHES:
        old = f"RUNTIME_PATCHES = {RUNTIME_PATCHES!r}"
        assert LLM_SERVER.count(old) == 1
        LLM_SERVER = LLM_SERVER.replace(old, f"RUNTIME_PATCHES = {patches!r}")
    if args.mtp_index_share != MTP_INDEX_SHARE and args.mtp == MTP_TOKENS:
        assert LLM_SERVER.count(repr(SPEC_CONFIG)) == 1
        LLM_SERVER = LLM_SERVER.replace(
            repr(SPEC_CONFIG), repr(spec_config(args.mtp, args.mtp_index_share))
        )
    if args.mtp != MTP_TOKENS:  # (the server cell was built with MTP_TOKENS: swap its two settings)
        spec = spec_config(args.mtp, args.mtp_index_share)
        cap = -(-MAX_NUM_SEQS * (1 + args.mtp) // 8) * 8
        old_cap = f'"--max-cudagraph-capture-size", "{CUDAGRAPH_CAPTURE}"'
        old_unit = f'"--prefix-match-unit", "{PREFIX_MATCH_UNIT[MTP_TOKENS]}"'
        assert all(LLM_SERVER.count(s) == 1 for s in (repr(SPEC_CONFIG), old_cap, old_unit))
        unit = PREFIX_MATCH_UNIT.get(args.mtp, PREFIX_MATCH_UNIT[MTP_TOKENS])
        block = f', "--block-size", "{BLOCK_SIZE[args.mtp]}"' if args.mtp in BLOCK_SIZE else ""
        LLM_SERVER = (
            LLM_SERVER.replace(repr(SPEC_CONFIG), repr(spec))
            .replace(old_cap, f'"--max-cudagraph-capture-size", "{cap}"')
            .replace(old_unit, f'"--prefix-match-unit", "{unit}"{block}')
        )
    env_anchor = '"VLLM_GDN_DECODE_KERNEL": "triton",'
    if KV_FP4:
        old = '"--kv-cache-dtype", "fp8_e4m3"'
        assert LLM_SERVER.count(old) == 1 and LLM_SERVER.count(env_anchor) == 1
        LLM_SERVER = LLM_SERVER.replace(old, '"--kv-cache-dtype", "nvfp4"').replace(
            env_anchor, env_anchor + ' "VLLM_KV_CACHE_LAYOUT": "BLHNC",'
        )
    if LM_HEAD_FP8:
        assert LLM_SERVER.count(env_anchor) == 1
        LLM_SERVER = LLM_SERVER.replace(
            env_anchor,
            env_anchor + ' "VLLM_ARC3_LM_HEAD_FP8": "1", "VLLM_ARC3_LM_HEAD_FP8_FREE_BF16": "1",',
        )
    if args.best:  # (runtime_patches/BEST_CONFIGS.md: the server's environment, KV cache and drafting)
        env = {"VLLM_ARC3_LM_HEAD_SUBSET": str(LM_HEAD_SUBSET),
               "VLLM_ARC3_LM_HEAD_SUBSET_VOCAB": "/tmp/lm_head_base.json"}  # (the serving dataset's)
        if args.best in ("int", "nvfp4"):
            mask = json.load(open(args.expert_mask))  # (--expert-mask, s3 by default)
            env |= {
                "VLLM_KV_CACHE_LAYOUT": "BLHNC",  # (the nvfp4 / int cache views)
                "VLLM_ARC3_QSA_KV_INT": "5,6,1",  # K INT5, V INT6 Hadamard-rotated
                "VLLM_ARC3_QSA_KV_INT_MTP": "7,4,1",  # the MTP draft layer: K INT7, V INT4 (same slot size)
                # expert-prune takes the mask's JSON inline
                "VLLM_ARC3_EXPERT_PRUNE": json.dumps(
                    {str(k): sorted(int(e) for e in v) for k, v in mask.items()}, separators=(",", ":")),
                "VLLM_ARC3_GDN_DEFER": str(GDN_DEFER),  # gdn-deferred-commit's history length
                "VLLM_ARC3_DECODE_CKPT": "128",  # decode-ckpt's prefix-match unit
                "VLLM_ARC3_GDN_VERIFY_MMA": "1",  # gdn-verify-mma (JIT nvcc build at start, else Triton)
                "ARC_JUNCTION_PIN": "1",  # junction-pin
                "ARC_REPLY_PIN": "1",  # reply-token-pin
            }
            old_kv = '"--kv-cache-dtype", "fp8_e4m3"'  # (nvfp4 = qsa-kv-int's carrier dtype)
            cur = repr(spec_config(args.mtp, args.mtp_index_share))
            spec = json.loads(spec_config(args.mtp, args.mtp_index_share)) | {
                "draft_sample_method": "probabilistic",
                "disable_eagle_block_drop": True,  # (decode-ckpt needs it)
            }
            prefix = '"--prefix-cache-retention-interval", "0",'
            assert all(LLM_SERVER.count(s) == 1 for s in (old_kv, cur, prefix))
            LLM_SERVER = LLM_SERVER.replace(prefix, prefix + ' "--enable-mamba-shared-prefix-checkpoint",')
            LLM_SERVER = LLM_SERVER.replace(old_kv, '"--kv-cache-dtype", "nvfp4"').replace(cur, repr(json.dumps(spec)))
            if args.best == "nvfp4":  # plain NVFP4 views (no INT); GPU memory 0.96 (0.98: indexer prefill OOM)
                del env["VLLM_ARC3_QSA_KV_INT"], env["VLLM_ARC3_QSA_KV_INT_MTP"]
                old_util = f'"--gpu-memory-utilization", "{GPU_UTIL}"'
                assert LLM_SERVER.count(old_util) == 1
                LLM_SERVER = LLM_SERVER.replace(old_util, '"--gpu-memory-utilization", "0.96"')
        assert LLM_SERVER.count(env_anchor) == 1
        LLM_SERVER = LLM_SERVER.replace(
            env_anchor, env_anchor + "".join(f' "{k}": {json.dumps(v)},' for k, v in env.items())
        )
        # a server without its patches cannot take these settings (nvfp4 KV, the pruned checkpoint): stop here
        # (the prebuilt runtime has them: built only if they applied)
        ready = '\nprint(f"runtime ready in '
        assert LLM_SERVER.count(ready) == 1
        if not prebuilt:
            LLM_SERVER = LLM_SERVER.replace(
                ready, '\nif RUNTIME_PATCHES and r.returncode:\n    raise RuntimeError("runtime patches NOT applied: '
                f'--best {args.best} needs them")' + ready
            )
    if args.best in BEST_BATCHED_TOKENS:
        cur = f'"--max-num-batched-tokens", "{MAX_BATCHED_TOKENS}"'
        assert LLM_SERVER.count(cur) == 1
        LLM_SERVER = LLM_SERVER.replace(cur, f'"--max-num-batched-tokens", "{BEST_BATCHED_TOKENS[args.best]}"')
    if args.slots != SLOTS:  # (the server cell was built with MAX_NUM_SEQS)
        cur = -(-MAX_NUM_SEQS * (1 + args.mtp) // 8) * 8
        cap = -(-args.slots * (1 + args.mtp) // 8) * 8
        for old, new in (
            (f'"--max-num-seqs", "{MAX_NUM_SEQS}"', f'"--max-num-seqs", "{args.slots}"'),
            (f'"--max-cudagraph-capture-size", "{cur}"', f'"--max-cudagraph-capture-size", "{cap}"'),
            (f"def stress_llm(n={MAX_NUM_SEQS},", f"def stress_llm(n={args.slots},"),
        ):
            assert LLM_SERVER.count(old) == 1, old
            LLM_SERVER = LLM_SERVER.replace(old, new)
        SLOTS = MAX_NUM_SEQS = args.slots
    if args.sm12x_moe:  # (FlashInfer 0.7.1 from the serving dataset or the prebuilt runtime, its SM12x MoE on)
        LLM_SERVER = sm12x_server_cell(LLM_SERVER, install=not prebuilt)
    if "qsa-tables" in patches.split(","):  # (the tuned table: --tune-qsa now, or the serving dataset's)
        start = "\nCACHE_AT_START = cache_counts()\nstart_llm()\n"
        assert LLM_SERVER.count(start) == 1
        snippet = TUNE_QSA_SNIPPET.replace("__TUNE_QSA_S__", str(args.tune_qsa * 60))
        LLM_SERVER = LLM_SERVER.replace(start, "\n" + snippet + start)
    elif args.tune_qsa:
        p.error("--tune-qsa needs the qsa-tables runtime patch (--best int)")
    if prebuilt:  # (no apply.py at all: the runtime comes patched)
        LLM_SERVER = prebuilt_server_cell(LLM_SERVER, patches)
    else:  # runtime_patches/apply.py in the notebook (the serving dataset has none since 2026-10-31)
        old = "APPLY_PY = None  #"
        assert LLM_SERVER.count(old) == 1
        LLM_SERVER = LLM_SERVER.replace(old, f"APPLY_PY = {(ROOT / 'runtime_patches' / 'apply.py').read_text(encoding='utf-8')!r}  #")
    if args.no_cache:  # (a sweep that builds the caches from scratch: no stale entries of other configurations)
        old = f'if "{serving_dataset.CACHE}" in want["files"]:'
        assert LLM_SERVER.count(old) == 1
        LLM_SERVER = LLM_SERVER.replace(old, "if False:  # (--no-cache: the compile caches start empty)")
    if args.commit_no_model:  # (after the qsa-tables snippet: it runs before the server starts, also here)
        COMMIT_NO_MODEL = True
        start = "\nCACHE_AT_START = cache_counts()\nstart_llm()\n"
        assert LLM_SERVER.count(start) == 1
        LLM_SERVER = LLM_SERVER.replace(start, (
            "\nif not RERUN:  # (--commit-no-model) the runtime and its patches only: no vLLM\n"
            '    start_llm = lambda: print("commit run: no model loaded (--commit-no-model)", flush=True)\n'
            "    llm_ready = lambda timeout: True\n"
        ) + start)
    if args.test:
        kernel_id, out_dir = f"majkel1337/arcagi3-test-{args.test}", BUILD_DIR / f"test-{args.test}"
    if args.probe:
        kernel_id, out_dir = f"majkel1337/arcagi3-probe-{args.probe}", BUILD_DIR / f"probe-{args.probe}"
        PROBE = (args.probe_minutes, args.probe_copies)
    if args.replica:
        kernel_id, out_dir = f"majkel1337/arcagi3-replica-{args.replica}", BUILD_DIR / f"replica-{args.replica}"
        REPLICA = (args.replica_minutes, args.replica_games)
        REPLICA_KILL_LLM = args.replica_kill_llm
    if EVAL:
        kernel_id, out_dir = f"majkel1337/arcagi3-eval-{EVAL}", BUILD_DIR / f"eval-{EVAL}"
    if args.sweep:
        kernel_id, out_dir = (
            f"majkel1337/arcagi3-sweep-{args.sweep}",
            BUILD_DIR / f"sweep-{args.sweep}",
        )
    if args.sweep:
        cells = build_sweep_cells(
            parse_sweep(args.sweep_configs, args.sweep_minutes), args.sweep_job_minutes
        )
    else:
        cells = build_cells()

    accel, shape = ACCELERATORS[args.accelerator]
    notebook = {
        "metadata": {
            "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": accel,
                "isInternetEnabled": False,
                "isGpuEnabled": shape is not None,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells,
    }
    meta = {
        "id": kernel_id,
        "title": kernel_id.split("/")[1],
        "code_file": "submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": not args.public,
        "enable_gpu": shape is not None,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ([] if prebuilt else DATASET_SOURCES) + [SERVING_DATASET] + args.dataset,
        "kernel_sources": [RUNTIME_KERNEL] if prebuilt else [],
        "competition_sources": [COMPETITION],
        "model_sources": [MODEL_SOURCE, *args.model],
    }
    if shape:
        meta["machine_shape"] = shape
    meta["docker_image_pinning_type"] = "original"
    meta["docker_image"] = DOCKER_IMAGE

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "submission.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"built {out_dir.relative_to(ROOT)} ({args.accelerator}, kernel {kernel_id}, harness "
        f"{HARNESS_COMMIT}, "
        f"{SLOTS} slots x {CONTEXT_TOKENS:_} context, max-model-len {MAX_MODEL_LEN}, T {TEMPERATURE}, "
        f"{VISION_SCALE} px images, max_pixels {MAX_PIXELS}, MTP {args.mtp}"
        f"{', SM12x MoE on FlashInfer 0.7.1' if args.sm12x_moe else ''}"
        f"{' + index share' if args.mtp_index_share else ''}, runtime patches: {patches or 'none'}"
        f"{f', prebuilt runtime {runtime_identity(patches)[1][:12]} ({RUNTIME_KERNEL})' if prebuilt else ''})"
    )


if __name__ == "__main__":
    main()
