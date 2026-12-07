"""gen_topk_pivot_patch.py APPLY_PY: the pr-62596 and pr-62596-fallback runtime patches (vllm#62596, open, head 981f0026).

The combined top-k/top-p Triton sampler kernel (_topk_topp_kernel) gathers top-k candidates above a Gaussian pivot
(avg + 2.19 std at k < V/200) whose mean/std come from tile 0 only (token ids 0..8191). When that gather collects
<= k logits (pivot too high: layout-biased tile 0 or skewed rows, vllm#61998) the row falls back to a ternary search
over the full vocabulary - one full-row DRAM sweep per iteration, up to 18 - and (with top-p) one more full-row
re-gather. One program per row, so the whole batch waits for that row.

The PR (converted hunk by hunk from its diff; the test file is not part of the runtime):
  1. zeroth pass: the Gaussian statistics come from four 2048-wide segments at 0, V/4, V/2, 3V/4 instead of tile 0;
  2. the fallback re-gathers once at a distribution-free pivot (dense rows: the m-th largest of a 2048-lane strided
     whole-row sample, m = max(8, ceil(4 k S / V)); rows with <= 2 BLOCK_SIZE finite logits: the row minimum), with a
     safety net that gathers every finite logit if that still collects <= k, and runs the ternary search inside the
     gathered (L2-resident) buffer instead of over the full row. The top-p part then takes its buffer path.
Adaptation to our base (vLLM e9757321, 2026-09-23): the PR is written against main, which has vllm#61213 (merged
2026-10-12): `if num_finite_total <= k: k_pivot = -inf` ahead of the search. The PR's tier-3 / safety-net comment
relies on it (rows reaching the fallback hold > k finite logits), so the patch carries that 3-line hunk too. Otherwise
the four kernel regions are byte-identical between our base and the PR's base, and the hunks apply verbatim.
Our fix on top (FIX below): the fallback's ternary search starts at the re-gather pivot, not the row minimum - the PR
as is over-keeps (~1/3 of the vocabulary) when the gathered buffer has fewer than k logits above its minimum value.
make_edits(verbatim=True) gives the PR's hunks alone, for A/B.
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/")
APPLY = None  # set from argv in __main__
TOPK = "vllm/v1/sample/ops/topk_topp_triton.py"

# 1. zeroth pass: sample four quarters of the row (PR hunk 1)
E1_OLD = '''            if k < VOCAB_SIZE:
                # Zeroth pass: Compute avg and std from a sample block
                offs = tl.arange(0, BLOCK_SIZE)
'''
E1_NEW = '''            if k < VOCAB_SIZE:
                # arcagi3 runtime_patches pr-62596 (vllm#62596): zeroth-pass sample + fallback re-gather
                # Zeroth pass: Gaussian quantile from four quarters of the
                # row. Sampling tile 0 alone is layout-biased: real logits
                # carry systematically higher values at low token ids, which
                # inflates the mean/std estimate and sets the gather pivot
                # too high (#61998). Four coalesced 2048-wide segments at
                # 0, V/4, V/2 and 3V/4 keep the read coalesced while making
                # the statistics representative of the whole row.
                SUB_TILE: tl.constexpr = BLOCK_SIZE // 4
                i_q = tl.arange(0, BLOCK_SIZE)
                offs = (i_q // SUB_TILE) * (VOCAB_SIZE // 4) + i_q % SUB_TILE
'''

# 2. vllm#61213 (on main, not in our base; the PR's fallback relies on it): rows with <= k finite logits skip the search
E2_OLD = '''                num_min_larger = tl.zeros((), dtype=tl.uint32)
                if num_outliers > k:
                    max_range = max_logit
                    min_range = outlier_pivot
'''
E2_NEW = '''                num_min_larger = tl.zeros((), dtype=tl.uint32)
                if num_finite_total <= k:
                    # All finite logits survive top-k; skip the cutoff search.
                    k_pivot = -float("inf")
                elif num_outliers > k:
                    max_range = max_logit
                    min_range = outlier_pivot
'''

# 3. the fallback: re-gather once at an order-statistic pivot / the row minimum, safety net (PR hunk 2, first part)
E3_OLD = '''                else:
                    # If top-k outlier gathering failed, search whole logit space
                    max_range = max_logit
                    min_range = min_logit
                    found_pivot = 0
'''
E3_NEW_PR = '''                else:
                    # The Gaussian gather under-covered k. Re-gather once at
                    # a distribution-free pivot, then run the ternary search
                    # entirely inside the re-gathered buffer (L2-resident,
                    # replacing the up-to-18 full-vocab DRAM sweeps).
                    #
                    # Tier 2 (dense rows): order-statistic pivot (#61998).
                    # Sample S lanes uniformly across the row and take the
                    # m-th largest sampled value as the pivot. Unlike the
                    # Gaussian quantile this makes no distribution
                    # assumption, so it also covers the skewed rows that
                    # broke the zeroth pass.
                    # Tier 3 (sparse rows, e.g. grammar masks): the row
                    # minimum as pivot, collecting every finite candidate.
                    # The upstream num_finite_total <= k short-circuit
                    # guarantees rows reaching here hold >= k finite logits,
                    # so tier 3 always covers k.
                    regather_pivot = min_logit
                    if num_finite_total > 2 * BLOCK_SIZE:
                        # Uniform whole-row sample: one lane every
                        # NUM_TILES * SAMPLE_STRIDE vocab entries. This is
                        # the "SAMPLE_STRIDE positions per tile, tiles
                        # covering the whole row" lattice collapsed to a
                        # single stride: lane i lands at i-th lattice point,
                        # so the sample spreads uniformly over [0, V) with
                        # no head bias. The last lanes may exceed
                        # VOCAB_SIZE (~2% of S); they are masked out, which
                        # only thins the sample and never biases it.
                        SAMPLE_STRIDE: tl.constexpr = 4
                        SAMPLE_LANES: tl.constexpr = BLOCK_SIZE // SAMPLE_STRIDE
                        offs_s = tl.arange(0, SAMPLE_LANES) * (
                            NUM_TILES * SAMPLE_STRIDE
                        )
                        mask_s = offs_s < VOCAB_SIZE
                        logits_s = tl.load(
                            LOGITS_ROW + offs_s, mask=mask_s, other=-float("inf")
                        )
                        num_finite_s = tl.sum((logits_s > -float("inf")) & mask_s)
                        # Order-statistic target: each lane represents V/S
                        # vocab entries, so the m-th largest sampled value
                        # estimates the (m * V/S)-th largest of the row.
                        # Targeting 4k entries (m = ceil(4kS/V)) keeps a 4x
                        # margin over k so sampling noise cannot under-cover
                        # (#61998 emulation: a 2x margin still fails 3.4% of
                        # rows at k=64; 4x had zero failures for k=20..1000)
                        # while the gathered set stays ~4k entries, so the
                        # buffer search is still a single small tile.
                        # The floor of 8 keeps the statistic robust at small
                        # k (a 1-2 element sample order statistic is pure
                        # noise); the caps at S and at the finite sample
                        # count degenerate gracefully for huge k and for
                        # mostly-masked rows.
                        m_target = tl.cast(
                            (4 * k * SAMPLE_LANES + VOCAB_SIZE - 1) // VOCAB_SIZE,
                            tl.int32,
                        )
                        m_target = tl.maximum(m_target, 8)
                        m_target = tl.minimum(m_target, tl.cast(SAMPLE_LANES, tl.int32))
                        m_target = tl.minimum(m_target, tl.cast(num_finite_s, tl.int32))
                        if num_finite_s > 0:
                            # In-register binary search for the m-th largest
                            # sample value: 12 halvings shrink the bracket to
                            # ~range/4096; the residual only moves a few
                            # boundary tokens in or out of the re-gather,
                            # which the exact ternary search below absorbs.
                            lo_s = tl.min(
                                tl.where(
                                    logits_s > -float("inf"), logits_s, float("inf")
                                )
                            )
                            hi_s = tl.max(logits_s)
                            for _ in tl.static_range(12):
                                if hi_s - lo_s > 1e-3:
                                    mid_s = (lo_s + hi_s) / 2.0
                                    cnt_s = tl.sum((logits_s > mid_s).to(tl.int32))
                                    if cnt_s >= m_target:
                                        lo_s = mid_s
                                    else:
                                        hi_s = mid_s
                            regather_pivot = lo_s
                    num_outliers = tl.zeros((), dtype=tl.uint32)
                    for i in range(0, NUM_TILES):
                        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                        mask_n = offs_n < VOCAB_SIZE
                        logits_blk = tl.load(
                            LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                        )
                        fb_mask = (logits_blk > regather_pivot) & mask_n
                        cumulative_pos = tl.cast(
                            tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32
                        )
                        num_outliers += tl.sum(fb_mask)
                        write_pos = tl.where(fb_mask, cumulative_pos, -1)
                        tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)
                    # Safety net: the re-gather above is only statistically
                    # guaranteed to cover k (an adversarial arrangement of
                    # values against the sampling lattice can under-cover),
                    # and the min_logit pivot uses strict `>`, so a row with
                    # exactly k+1 finite logits and a unique minimum also
                    # collects only k. In either case, re-gather every
                    # finite logit: the upstream num_finite_total <= k
                    # short-circuit guarantees that covers k, so the buffer
                    # search below is always well-defined. This never fires
                    # on any distribution measured; it bounds the worst case.
                    if num_outliers <= k:
                        num_outliers = tl.zeros((), dtype=tl.uint32)
                        for i in range(0, NUM_TILES):
                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                            mask_n = offs_n < VOCAB_SIZE
                            logits_blk = tl.load(
                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                            )
                            fb_mask = (logits_blk > -float("inf")) & mask_n
                            cumulative_pos = tl.cast(
                                tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32
                            )
                            num_outliers += tl.sum(fb_mask)
                            write_pos = tl.where(fb_mask, cumulative_pos, -1)
                            tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)
                    max_range = max_logit
                    min_range = min_logit
                    search_range = tl.cast(num_outliers, tl.int32)
                    search_iters = tl.cast(
                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                        tl.int32,
                    )
                    found_pivot = 0
'''

# 4. the fallback's ternary search reads the gathered buffer, not the full row (PR hunk 2, second part)
E4_OLD = '''                        # Single fused pass over full vocab (same approach
                        # as the buffer path above).
                        for i in range(0, NUM_TILES):
                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                            mask_n = offs_n < VOCAB_SIZE
                            logits_blk2 = tl.load(
                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                            )
'''
E4_NEW = '''                        # Ternary search over the re-gathered buffer (L2).
                        for i in range(0, search_iters):
                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            logits_blk2 = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=-float("inf")
                            )
'''

# Our fix on top of the PR (2026-10-28, test_correctness.py "uniform"): the fallback's ternary search starts at
# min_range = min_logit, but the buffer holds only logits > regather_pivot. When fewer than k gathered logits lie
# strictly above the buffer's minimum value (ties, e.g. ~480 BF16 logits equal to the row max of a uniform row and an
# order-statistic pivot just below them), the first pivots (1/3 and 2/3 of the way up from the row minimum) already
# pass the termination test on buffer counts, and the final full-row mask keeps every logit above that pivot (~83k of
# 248k). Keep the search above the re-gather pivot, as the gather path keeps it above outlier_pivot; the safety net
# gathers every finite logit, so its pivot is the row minimum.
FIX = [
    (
        '''                    if num_outliers <= k:
                        num_outliers = tl.zeros((), dtype=tl.uint32)
''',
        '''                    if num_outliers <= k:
                        regather_pivot = min_logit
                        num_outliers = tl.zeros((), dtype=tl.uint32)
''',
    ),
    (
        '''                    max_range = max_logit
                    min_range = min_logit
                    search_range = tl.cast(num_outliers, tl.int32)
''',
        '''                    max_range = max_logit
                    # arcagi3 fix (not in the PR): the buffer holds only
                    # logits > regather_pivot, so keep the search above it
                    # (as the gather path keeps it above outlier_pivot). From
                    # min_logit, a pivot below regather_pivot can pass the
                    # buffer-count test (ties at the buffer minimum) and the
                    # full-row mask then keeps every logit above that pivot.
                    min_range = regather_pivot
                    search_range = tl.cast(num_outliers, tl.int32)
''',
    ),
]
E3_NEW = E3_NEW_PR
for _old, _new in FIX:
    assert E3_NEW.count(_old) == 1
    E3_NEW = E3_NEW.replace(_old, _new)


def make_edits(verbatim: bool = False, zeroth: bool = True):
    """The patch's edits; verbatim=True: the PR's hunks without our fix, zeroth=False: without the PR's quarter-sample
    zeroth pass (stock tile-0 statistics, only the cheaper fallback) - both for A/B only."""
    edits = [(E1_OLD, E1_NEW)] if zeroth else []
    return edits + [(E2_OLD, E2_NEW), (E3_OLD, E3_NEW_PR if verbatim else E3_NEW), (E4_OLD, E4_NEW)]


def check(edits) -> None:
    # every anchor unique in the stock file, and still unique after the earlier edits (apply.py applies in order)
    text = open(SITE + TOPK).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{TOPK}: old text occurs {c} times: {old[:90]!r}")
        text = text.replace(old, new)
    for old, new in edits:  # revert (apply.py reverts in list order): each new text unique in the patched file
        c = text.count(new)
        if c != 1:
            sys.exit(f"{TOPK}: new text occurs {c} times: {new[:90]!r}")
        text = text.replace(new, old)
    assert text == open(SITE + TOPK).read(), "revert does not restore the stock file"


WHY_PR = (
    "vllm#62596 (open, head 981f0026; fixes #61998): combined top-k/top-p Triton sampler kernel. The zeroth pass takes "
    "its Gaussian gather-pivot statistics from four 2048-wide segments at 0, V/4, V/2, 3V/4 instead of tile 0 (ids "
    "0..8191, layout-biased), and when that gather still collects <= k logits the row re-gathers once at an "
    "order-statistic pivot (m-th largest of a 2048-lane strided whole-row sample, m = max(8, ceil(4kS/V))), or the row "
    "minimum for rows with <= 16384 finite logits, plus a gather-all-finite safety net, and runs the ternary search in "
    "that L2-resident buffer instead of up to 18 full-row DRAM sweeps (the top-p part then takes its buffer path, not "
    "another full-row re-gather). Converted hunk by hunk from the PR diff (test file excluded). Also carries "
    "vllm#61213's 3-line `num_finite_total <= k` short-circuit (on main, after our e9757321 base), which the PR's "
    "fallback relies on. Plus our fix (not in the PR): the fallback's search starts at the re-gather pivot, not the row "
    "minimum - the PR as is keeps up to ~1/3 of the vocabulary when the gathered buffer has < k logits above its "
    "minimum value (ties: uniform BF16 rows, a 1% plateau at the max). Synthetic, 88 x 248320, k 20 p .95: healthy "
    "batches 254 -> 248 us; a batch with one fallback row 1098 -> 294 us. But with lm-head-subset the quarter segments "
    "see [2048, 2048, 0, 3] finite logits, and on token-id-biased rows that sample fails where tile 0 does not (+43..90 "
    "us per batch): prefer pr-62596-fallback with lm-head-subset. fi071/port/topk_fix."
)
WHY_FB = (
    "pr-62596 without the PR's quarter-sample zeroth pass: the stock tile-0 Gaussian gather, and only the PR's cheaper "
    "fallback when it collects <= k (re-gather once at an order-statistic / row-min pivot + safety net, ternary search "
    "in the L2 buffer; with our search-bracket fix and vllm#61213's short-circuit). Same edits as pr-62596 minus its "
    "first hunk (apply one of the two; both = pr-62596). Synthetic, 88 x 248320 with the lm-head-subset fill, k 20 p "
    ".95: healthy batches 250 -> 247 us (never slower than stock, the fallback frequency is stock's), a batch with one "
    "fallback row 1098 -> 293 us, all rows falling back 934-1359 -> 361 us. Masks: top-k identical to stock; top-p "
    "differs only on boundary ties (the kernel's tie handling, as stock). fi071/port/topk_fix."
)


def main() -> None:
    entries = [("pr-62596", make_edits(), WHY_PR), ("pr-62596-fallback", make_edits(zeroth=False), WHY_FB)]
    for pid, edits, _ in entries:
        check(edits)
    print("all anchors unique in the stock runtime; each patch reverts to the stock file")
    s = open(APPLY).read()
    for pid, edits, why in entries:
        entry = {"id": pid, "default": False, "why": why, "files": [{"file": TOPK, "edits": edits}]}
        old_entry = re.compile(r"(?m)^    \{'id': '" + re.escape(pid) + r"'.*\},\n")
        if old_entry.search(s):
            s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
        else:
            marker = "\n]\n\n\ndef patch_files("
            assert s.count(marker) == 1, "apply.py marker"
            s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
        print(f"{pid} written to {APPLY}")
    open(APPLY, "w").write(s)


if __name__ == "__main__":
    APPLY = sys.argv[1]
    main()
