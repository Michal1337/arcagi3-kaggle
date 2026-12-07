"""gdn_mma.py: build/load the CUDA DEFER verify (gdn_mma.cu) and call it like gdn_recoverssm_verify(..., hist=).

load(): a prebuilt library from $VLLM_ARC3_GDN_VERIFY_MMA_SO if set, else a JIT build of gdn_mma.cu next to this file
(torch.utils.cpp_extension, nvcc, sm_120a) into $GDN_MMA_BUILD (default ./build). Registers torch.ops.arc3_gdn_mma.
load(tag=..., flags=[...]) builds an A/B variant as torch.ops.arc3_gdn_mma_<tag> (e.g. flags=["-DGDN_MMA_MINB=4"]).
"""
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_OPS = {}


def _cudart_stub(build):
    """The runtime's CUDA toolkit has no libcudart.so to link against (torch loads the pip libcudart.so.13)."""
    libdir = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib")
    if not os.path.exists(os.path.join(libdir, "libcudart.so.13")):
        return []
    stub = os.path.join(build, "ldstub")
    os.makedirs(stub, exist_ok=True)
    if not os.path.exists(os.path.join(stub, "libcudart.so")):
        os.symlink(os.path.realpath(os.path.join(libdir, "libcudart.so.13")), os.path.join(stub, "libcudart.so"))
    return [f"-L{stub}"]


def load(verbose: bool = False, tag: str = "", flags=()):
    """Load (building if needed) the extension; returns its verify op."""
    key = (tag, tuple(flags))
    if key in _OPS:
        return _OPS[key]
    ns = "arc3_gdn_mma" + (f"_{tag}" if tag else "")
    so = os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA_SO", "") if not tag else ""
    if so and os.path.exists(so):
        torch.ops.load_library(so)
    else:
        from torch.utils.cpp_extension import load as _load

        build = os.environ.get("GDN_MMA_BUILD", os.path.join(HERE, "build")) + (f"_{tag}" if tag else "")
        os.makedirs(build, exist_ok=True)
        old = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
        try:
            _load(
                name=ns,
                sources=[os.path.join(HERE, "gdn_mma.cu")],
                extra_cuda_cflags=["-O3", "-lineinfo", "-Xptxas=-v", f"-DGDN_MMA_NS={ns}", *flags],
                extra_ldflags=_cudart_stub(build),
                build_directory=build,
                is_python_module=False,
                verbose=verbose,
            )
        finally:
            if old is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = old
    _OPS[key] = getattr(torch.ops, ns).verify
    return _OPS[key]


def _token_rows(t):
    if t.stride(3) == 1 and t.stride(2) == t.shape[3] and t.stride(1) % 8 == 0 and t.data_ptr() % 16 == 0:
        return t
    return t.contiguous()


def verify(q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, records, scale=None, out=None,
           hist=None, request_indices=None, row_slot=None, op=None):
    """Same contract as arc3_gdn_recoverssm.gdn_recoverssm_verify with hist= (DEFER mode)."""
    import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

    assert hist is not None
    _, num_tokens, _, head_k_dim = q.shape
    shape = (1, num_tokens, v.shape[2], v.shape[3])
    if out is not None and gr._writable_output(out, q, shape):
        output = out
    else:
        output = q.new_empty(shape)
    if num_tokens == 0 or state_indices.shape[0] == 0:
        return output if out is None else out
    q, k = _token_rows(q), _token_rows(k)
    v = gr._token_rows(v)
    a, b = gr._gate_rows(a), gr._gate_rows(b)
    (op or load())(
        A_log, a, b, dt_bias, q, k, v, output, state, query_start_loc, state_indices,
        hist.correction, hist.key, hist.gate, hist.length, hist.parity,
        gr.ARC3_ROW_SLOT[0] if row_slot is None else row_slot, request_indices,
        head_k_dim ** -0.5 if scale is None else scale,
    )
    if out is not None and output is not out:
        out.copy_(output)
        return out
    return output
