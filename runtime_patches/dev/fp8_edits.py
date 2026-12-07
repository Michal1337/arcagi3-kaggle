OLD_PLANS = (
    "# rows; BLOCK_M is 16 / 32 / 64 for M <= 16 / 32 / 64.\n"
    "ARC3_FP8_PLANS = {\n"
    "    (16384, 2560): (\n"
    "        (16, (32, 128, 1, 4, 4, 1)),\n"
    "        (32, (128, 256, 1, 4, 3, 1)),\n"
    "        (64, (128, 128, 1, 4, 4, 1)),\n"
    "    ),\n"
    "    (13312, 2560): (\n"
    "        (16, (32, 128, 1, 4, 4, 1)),\n"
    "        (32, (128, 256, 1, 4, 3, 1)),\n"
    "        (64, (128, 128, 1, 4, 4, 1)),\n"
    "    ),\n"
    "    (2560, 6144): (\n"
    "        (16, (32, 512, 1, 2, 4, 0)),\n"
    "        (32, (32, 512, 1, 4, 4, 0)),\n"
    "        (64, (32, 512, 1, 4, 3, 0)),\n"
    "    ),\n"
    "}\n"
)
NEW_PLANS = (
    "# rows; BLOCK_M is 16 / 32 / 64 for M <= 16 / 32 / 64, or a 7th plan entry.\n"
    "# arcagi3 runtime_patches sm120-gemm-m128: plans for M 65-128 (17-32 sequences, MTP3) - cutlass at M = 80 /\n"
    "# 112 took 32.2 / 33.2 us (16384x2560), 28.5 / 29.4 (13312x2560), 15.3 / 15.3 (2560x6144), the plans\n"
    "# ~25.8 / 27.2, ~23.5 / 24.5, ~13 / 14.6 - and the output projection at M 33-64 retuned (15.3 -> 10.4 us)\n"
    "ARC3_FP8_PLANS = {\n"
    "    (16384, 2560): (\n"
    "        (16, (32, 128, 1, 4, 4, 1)),\n"
    "        (32, (128, 256, 1, 4, 3, 1)),\n"
    "        (64, (128, 128, 1, 4, 4, 1)),\n"
    "        (128, (128, 128, 1, 8, 3, 0, 128)),\n"
    "    ),\n"
    "    (13312, 2560): (\n"
    "        (16, (32, 128, 1, 4, 4, 1)),\n"
    "        (32, (128, 256, 1, 4, 3, 1)),\n"
    "        (64, (128, 128, 1, 4, 4, 1)),\n"
    "        (128, (128, 128, 1, 8, 3, 0, 128)),\n"
    "    ),\n"
    "    (2560, 6144): (\n"
    "        (16, (32, 512, 1, 2, 4, 0)),\n"
    "        (32, (32, 512, 1, 4, 4, 0)),\n"
    "        (64, (64, 128, 4, 4, 4, 1)),\n"
    "        (128, (64, 128, 2, 4, 4, 0, 64)),\n"
    "    ),\n"
    "}\n"
)
FP8_EDITS = [
    (OLD_PLANS, NEW_PLANS),
    (
        "    block_n, block_k, splits, num_warps, num_stages, swap = arc3_fp8_plan(rows, columns, inner)\n"
        "    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64\n",
        "    block_n, block_k, splits, num_warps, num_stages, swap, *tile_m = arc3_fp8_plan(rows, columns, inner)\n"
        "    block_m = tile_m[0] if tile_m else 16 if rows <= 16 else 32 if rows <= 32 else 64\n",
    ),
    (
        "# Other shapes, M > 64, a bias or other scale layouts keep cutlass_scaled_mm.\n",
        "# Other shapes, M > 128 (sm120-gemm-m128; M > 64 without it), a bias or other scale layouts keep\n"
        "# cutlass_scaled_mm.\n",
    ),
    ('        "ARC3 SM120 FP8 GEMM enabled for M <= 64 on %s; ', '        "ARC3 SM120 FP8 GEMM enabled for M <= 128 on %s; '),
]
