"""gen_fp8_quant_patch.py APPLY_PY [div|mul]: the fp8-quant-rows patch - the planned FP8 projections (arc3_fp8_gemm)
quantize their BF16 activation with a one-pass Triton per-token kernel instead of vLLM's
dynamic_per_token_scaled_fp8_quant (one CTA per row, two passes: 7.9 us at [88, 6144], 3.0 us at [88, 2560] in the
server, both on the decode critical path). Bit-identical FP8 bytes and scales (test_fp8q.py); the formulation of
the scaled value (x / s or x * (1 / s)) is the one that matched."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "div"
assert MODE in ("div", "mul")
F = "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py"
scaled = "tl.math.div_rn(v, s)" if MODE == "div" else "v * tl.math.div_rn(1.0, s)"
old1 = "ARC3_FP8_COUNTERS: dict = {}\n"
new1 = (
    "# arcagi3 runtime_patches fp8-quant-rows: the per-token dynamic FP8 activation quant of the planned rows in one\n"
    "# pass (a row per program, held in registers); the FP8 bytes and the scales equal vLLM's\n"
    "# dynamic_per_token_scaled_fp8_quant (one CTA per row, two passes over it: 7.9 us at [88, 6144], 3.0 us at\n"
    "# [88, 2560] in the server)\n"
    "@triton.jit\n"
    "def arc3_fp8_quant_rows_kernel(x, out, scale, K: tl.constexpr, BLOCK: tl.constexpr):\n"
    "    row = tl.program_id(0).to(tl.int64)\n"
    "    offs = tl.arange(0, BLOCK)\n"
    "    ok = offs < K\n"
    "    v = tl.load(x + row * K + offs, mask=ok, other=0.0).to(tl.float32)\n"
    "    s = tl.maximum(tl.math.div_rn(tl.max(tl.abs(v), 0), 448.0), 1.0 / (448.0 * 512.0))\n"
    "    tl.store(scale + row, s)\n"
    f"    q = tl.minimum(tl.maximum({scaled}, -448.0), 448.0)\n"
    "    tl.store(out + row * K + offs, q.to(tl.float8e4nv), mask=ok)\n"
    "\n"
    "\n"
    "def arc3_fp8_quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    rows, inner = x.shape\n"
    "    out = torch.empty((rows, inner), dtype=torch.float8_e4m3fn, device=x.device)\n"
    "    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)\n"
    "    arc3_fp8_quant_rows_kernel[(rows,)](x, out, scale, inner, triton.next_power_of_2(inner), num_warps=8)\n"
    "    return out, scale\n"
    "\n"
    "\n"
) + old1
old2 = (
    "    \"\"\"CutlassFP8ScaledMMLinearKernel; the planned decode (M, N, K) run arc3_fp8_gemm.\"\"\"\n"
    "\n"
)
new2 = old2 + (
    "    def apply_weights(self, layer, x, bias=None):\n"
    "        # arcagi3 runtime_patches fp8-quant-rows: planned rows quantize with arc3_fp8_quant_rows\n"
    "        quant = self.quant_fp8\n"
    "        if (\n"
    "            type(x) is torch.Tensor\n"
    "            and x.dtype == torch.bfloat16\n"
    "            and x.is_contiguous()\n"
    "            and x.numel() > 0\n"
    "            and not quant.static\n"
    "            and quant.use_per_token_if_dynamic\n"
    "            and quant.num_token_padding is None\n"
    "            and not quant.is_group_quant\n"
    "        ):\n"
    "            w, w_s, x_s, x_s_ub = self._get_layer_params(layer)\n"
    "            inner = x.shape[-1]\n"
    "            rows = x.numel() // inner\n"
    "            if (\n"
    "                x_s is None\n"
    "                and x_s_ub is None\n"
    "                and w.shape[0] == inner\n"
    "                and arc3_fp8_plan(rows, w.shape[1], inner) is not None\n"
    "            ):\n"
    "                x_q, x_s = arc3_fp8_quant_rows(x.view(rows, inner))\n"
    "                out_dtype = self.config.out_dtype\n"
    "                return self.apply_scaled_mm(\n"
    "                    A=x_q,\n"
    "                    B=w,\n"
    "                    out_dtype=x.dtype if out_dtype is None else out_dtype,\n"
    "                    As=x_s,\n"
    "                    Bs=w_s,\n"
    "                    bias=bias,\n"
    "                    output_shape=[*x.shape[:-1], w.shape[1]],\n"
    "                )\n"
    "        return super().apply_weights(layer, x, bias)\n"
    "\n"
)
text = open(SITE + F).read()
assert text.count(old1) == 1 and text.count(old2) == 1, "anchors (needs arc3-sm120-fp8-gemm)"
entry = {
    "id": "fp8-quant-rows",
    "default": False,
    "requires": ["arc3-sm120-fp8-gemm"],
    "why": (
        "The planned FP8 projections (arc3_fp8_gemm: the GDN in/out projections at decode rows) quantized their BF16 "
        "activation with vLLM's dynamic_per_token_scaled_fp8_quant: one CTA per row and two passes over it, 7.9 us "
        "at [88, 6144] and 3.0 us at [88, 2560] in the server, both on the decode critical path. A one-pass Triton "
        "kernel (a row per program, held in registers) writes the same FP8 bytes and scales (test_fp8q.py)."
    ),
    "file": F,
    "edits": [(old1, new1), (old2, new2)],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'fp8-quant-rows'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"fp8-quant-rows ({MODE}) written to {APPLY}")
