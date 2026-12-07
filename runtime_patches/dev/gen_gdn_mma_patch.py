"""gen_gdn_mma_patch.py APPLY_PY: the gdn-verify-mma runtime patch (on gdn-deferred-commit).

With VLLM_ARC3_GDN_VERIFY_MMA=1 the deferred-commit (DEFER) RecoverSSM verify runs as a CUDA kernel (gdn_mma.cu next to
this script, embedded into the patched module) instead of _gdn_recoverssm_verify_kernel: same inputs, outputs, record
layout and flush semantics (records at w_off, this step's keys into the other key buffer on flush, the replayed state
stored on flush). Adapted from TensorRT-LLM PR #20815: the state after history and window in closed form, one bf16
m16n8k16 MMA chain over the raw state for h0 . [k_t, q_t], fp32 history products, a 4x4 forward substitution per value
row - no sequential per-token reductions. Not bit-exact vs Triton (no intermediate bf16 rounding of the replayed state,
other summation order); fp32-level vs an fp64 reference (port/gdn_mma/test_gdn_mma.py).
The op is torch.ops.arc3_gdn_mma.verify, loaded at model construction (allocate_gdn_defer_history): a prebuilt library
from $VLLM_ARC3_GDN_VERIFY_MMA_SO or arc3_gdn_mma.so next to the module, else a JIT build of the embedded source with
nvcc (torch.utils.cpp_extension, cached by source hash under $VLLM_ARC3_GDN_VERIFY_MMA_BUILD or
$XDG_CACHE_HOME/arc3_gdn_mma); if neither works it logs a warning and the Triton verify runs. Shapes it does not cover
(head dims != 128, history > 8, windows > 4 tokens, non-bf16, misaligned q/k/state) also take the Triton verify.
Writes the entry into APPLY_PY (a copy of runtime_patches/apply.py); checks the anchors in $ARC3_GEN_SITE (a runtime
with gdn-deferred-commit and decode-ckpt applied, default ~/arc3/lord_runtime_dbtest).
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_dbtest/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
OPS = "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py"

SOURCE = open(os.path.join(HERE, "gdn_mma.cu")).read()
assert "'''" not in SOURCE and "\\" not in SOURCE, "the CUDA source is embedded as a raw ''' string"

NEW_CODE = r'''
# ---------------------------------------------------------------------------------------------------------------
# arcagi3 runtime_patches gdn-verify-mma: the DEFER verify as a CUDA kernel (VLLM_ARC3_GDN_VERIFY_MMA=1)

ARC3_GDN_VERIFY_MMA = _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA", "0") == "1"
_ARC3_MMA = [None]  # the loaded op; False when unavailable (the Triton verify runs)
_ARC3_MMA_SOURCE = r\'\'\'@@SOURCE@@\'\'\'


def _arc3_mma_load():
    """torch.ops.arc3_gdn_mma.verify: a prebuilt library ($VLLM_ARC3_GDN_VERIFY_MMA_SO, else arc3_gdn_mma.so next to
    this module), else built from _ARC3_MMA_SOURCE with nvcc (torch.utils.cpp_extension, sm_XYa of this GPU), cached
    by source hash under $VLLM_ARC3_GDN_VERIFY_MMA_BUILD or $XDG_CACHE_HOME/arc3_gdn_mma."""
    import hashlib

    try:
        return torch.ops.arc3_gdn_mma.verify
    except (AttributeError, RuntimeError):
        pass
    for so in (
        _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA_SO", ""),
        _arc3_os.path.join(_arc3_os.path.dirname(_arc3_os.path.abspath(__file__)), "arc3_gdn_mma.so"),
    ):
        if so and _arc3_os.path.exists(so):
            torch.ops.load_library(so)

            return torch.ops.arc3_gdn_mma.verify
    from torch.utils.cpp_extension import load

    digest = hashlib.sha256(_ARC3_MMA_SOURCE.encode()).hexdigest()[:16]
    root = _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA_BUILD") or _arc3_os.path.join(
        _arc3_os.environ.get("XDG_CACHE_HOME") or _arc3_os.path.expanduser("~/.cache"), "arc3_gdn_mma"
    )
    build = _arc3_os.path.join(root, digest)
    _arc3_os.makedirs(build, exist_ok=True)
    src = _arc3_os.path.join(build, "gdn_mma.cu")
    if not _arc3_os.path.exists(src):
        tmp = f"{src}.{_arc3_os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(_ARC3_MMA_SOURCE)
        _arc3_os.replace(tmp, src)
    # toolkits without a libcudart.so to link against (the pip CUDA runtime torch loads has only libcudart.so.13)
    ldflags = []
    cudart = _arc3_os.path.join(_arc3_os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib", "libcudart.so.13")
    if _arc3_os.path.exists(cudart):
        stub = _arc3_os.path.join(build, "ldstub")
        _arc3_os.makedirs(stub, exist_ok=True)
        try:
            _arc3_os.symlink(_arc3_os.path.realpath(cudart), _arc3_os.path.join(stub, "libcudart.so"))
        except FileExistsError:
            pass
        ldflags = [f"-L{stub}"]
    major, minor = torch.cuda.get_device_capability()
    old = _arc3_os.environ.get("TORCH_CUDA_ARCH_LIST")
    _arc3_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major >= 9 else "")
    try:
        load(
            name="arc3_gdn_mma", sources=[src], extra_cuda_cflags=["-O3"], extra_ldflags=ldflags,
            build_directory=build, is_python_module=False,
        )
    finally:
        if old is None:
            _arc3_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            _arc3_os.environ["TORCH_CUDA_ARCH_LIST"] = old

    return torch.ops.arc3_gdn_mma.verify


def _arc3_mma_op():
    """The CUDA verify op (loaded or built once), or None: then the Triton verify runs."""
    if _ARC3_MMA[0] is None:
        _ARC3_MMA[0] = False
        try:
            _ARC3_MMA[0] = _arc3_mma_load()
        except Exception as error:  # noqa: BLE001 - a missing toolchain or library falls back to Triton
            import logging

            logging.getLogger(__name__).warning(
                "gdn-verify-mma: CUDA verify unavailable, the Triton verify runs (%s)", error
            )

    return _ARC3_MMA[0] or None


def _arc3_mma_applies(
    q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, records, hist, output, request_indices
) -> bool:
    """Whether the CUDA verify covers this launch (else the Triton verify): bf16 q/k/v/state/output, head dims 128,
    history <= 8, decode windows (<= 4 tokens), 16-byte aligned q/k token rows and state blocks."""
    if not ARC3_GDN_VERIFY_MMA or hist.size > 8 or records.spec_query_len > 4:

        return False
    bf16, fp32, i32, i64 = torch.bfloat16, torch.float32, torch.int32, torch.int64
    if any(t.dtype != bf16 for t in (q, k, v, state, output)) or q.shape[3] != 128 or v.shape[3] != 128:

        return False
    if q.stride(1) % 8 or k.stride(1) % 8 or state.stride(0) % 8:

        return False
    if q.data_ptr() % 16 or k.data_ptr() % 16 or state.data_ptr() % 16:

        return False
    if a.dtype != b.dtype or any(t.dtype not in (bf16, fp32) for t in (a, A_log, dt_bias)):

        return False
    if query_start_loc.dtype != i32 or state_indices.dtype not in (i32, i64):

        return False
    if request_indices is not None and request_indices.dtype not in (i32, i64):

        return False

    return _arc3_mma_op() is not None


'''.replace("@@SOURCE@@", SOURCE).replace("\\'\\'\\'", "'''")

ops_edits = [
    (
        "__all__ = [\n",
        NEW_CODE.lstrip("\n") + "__all__ = [\n",
    ),
    (
        "    a, b = _gate_rows(a), _gate_rows(b)\n"
        "    _gdn_recoverssm_verify_kernel[grid](\n",
        "    a, b = _gate_rows(a), _gate_rows(b)\n"
        "    if hist is not None and _arc3_mma_applies(\n"
        "        q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, records, hist, output,\n"
        "        request_indices,\n"
        "    ):\n"
        "        # arcagi3 runtime_patches gdn-verify-mma: the CUDA DEFER verify (same outputs, records and flush)\n"
        "        _arc3_mma_op()(\n"
        "            A_log, a, b, dt_bias, q, k, v, output, state, query_start_loc, state_indices,\n"
        "            hist.correction, hist.key, hist.gate, hist.length, hist.parity, ARC3_ROW_SLOT[0], request_indices,\n"
        "            head_k_dim**-0.5 if scale is None else scale,\n"
        "        )\n"
        "        if out is not None and output is not out:\n"
        "            out.copy_(output)\n"
        "\n"
        "            return out\n"
        "\n"
        "        return output\n"
        "    _gdn_recoverssm_verify_kernel[grid](\n",
    ),
    (
        "    ARC3_HIST_LENGTHS.append(history.length)\n",
        "    ARC3_HIST_LENGTHS.append(history.length)\n"
        "    if ARC3_GDN_VERIFY_MMA:  # arcagi3 runtime_patches gdn-verify-mma: load (or build) it at model construction\n"
        "        _arc3_mma_op()\n",
    ),
]

text = open(SITE + OPS).read()
for old, new in ops_edits:
    c = text.count(old)
    if c != 1:
        sys.exit(f"{OPS}: old text occurs {c} times: {old[:90]!r}")
    text = text.replace(old, new)
compile(text, OPS, "exec")  # the patched module still parses
print("all anchors unique in the target runtime; the patched module compiles")
entry = {
    "id": "gdn-verify-mma",
    "default": False,
    "requires": ["gdn-deferred-commit"],
    "why": (
        "The deferred-commit RecoverSSM verify as a CUDA kernel (VLLM_ARC3_GDN_VERIFY_MMA=1; port/gdn_mma/gdn_mma.cu "
        "embedded): TensorRT-LLM PR #20815's GDN verify adapted to our DEFER records (fp32 history of <= 8 entries, "
        "double-buffered keys, flush when length + window > 8, raw bf16 output, no gated norm). The state after "
        "history and window in closed form: one bf16 m16n8k16 MMA chain over the raw state for h0 . [k_t, q_t], fp32 "
        "history products, a 4x4 forward substitution per value row - no sequential per-token reductions. "
        "Microbenchmark (SM120, 22 rows, ~1/3 flushing): 48.5 -> 34.8 us per layer with cold L2 (at the DRAM floor), "
        "40.4 -> 18.8 us warm. Not bit-exact vs the Triton verify (no intermediate bf16 rounding of the replayed "
        "state, other summation order): fp32-level vs fp64 (port/gdn_mma/test_gdn_mma.py). The op loads at model "
        "construction from $VLLM_ARC3_GDN_VERIFY_MMA_SO (prebuilt; no nvcc needed, e.g. Kaggle) or a JIT nvcc build "
        "cached by source hash; without either, or for shapes it does not cover, the Triton verify runs."
    ),
    "files": [{"file": OPS, "edits": ops_edits}],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'gdn-verify-mma'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"gdn-verify-mma written to {APPLY}")
