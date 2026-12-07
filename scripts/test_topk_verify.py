"""topk-compact-verify vs the stock verification (apply_sampling_params + rejection_sample), on the
server's shapes: 14 requests x (3 drafts + bonus), vocab 248320, top_k 20, top_p 0.95, T 0.6.

Per trial (a new seed for every request): both paths verify the same logits and drafts.
- acceptance: the same uniforms decide, so num_sampled should agree (up to float ties)
- accepted tokens: the drafts themselves, identical when num_sampled agrees
- the resampled token: drawn with different noise, so compared as distributions (per request,
  total-variation distance between the two histograms vs the same-path noise floor)
Also times both paths (CUDA events).
    GPU=3 RT=<runtime with the patch> rt_env.sh python3.12 -s test_topk_verify.py <patched rejection_sampler.py>
"""

import collections
import importlib.util
import sys
import types

import torch

from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

spec = importlib.util.spec_from_file_location("rs_patched", sys.argv[1])
RS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RS)

R, S, V = 14, 3, 248320
N = R * (S + 1)
TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)

# peaked rows: a few strong candidates over a noisy tail
logits = torch.randn(N, V, device=dev, generator=g) * 2.0
for j in range(N):
    hot = torch.randint(0, V, (8,), device=dev, generator=g)
    logits[j, hot] += torch.linspace(9.0, 4.0, 8, device=dev)
logits = logits.to(torch.bfloat16)
# drafts: mostly a strong candidate of the verifying row, sometimes outside the top-k, sometimes -1
draft = torch.empty(N, dtype=torch.int64, device=dev)
gen = torch.Generator().manual_seed(1)
for r in range(R):
    for i in range(S + 1):
        j = r * (S + 1) + i
        if i == 0:
            draft[j] = 7  # the last accepted token: never verified
            continue
        verifying = logits[j - 1].float()
        top = verifying.topk(30).indices
        u = torch.rand(1, generator=gen).item()
        draft[j] = top[0] if u < 0.55 else (top[int(torch.randint(1, 6, (1,), generator=gen))] if u < 0.85
                                            else (top[25] if u < 0.95 else -1))

cu = torch.arange(0, N + 1, S + 1, device=dev, dtype=torch.int32)
idx_mapping = torch.arange(R, device=dev, dtype=torch.int32)
expanded = torch.arange(R, device=dev, dtype=torch.int32).repeat_interleave(S + 1)
local_pos = torch.arange(S + 1, device=dev, dtype=torch.int32).repeat(R)
pos = (torch.arange(N, device=dev) + 1000).to(torch.int64)


class Buf:
    def __init__(self, values):
        self.gpu = values
        self.np = values.cpu().numpy()


temperature = Buf(torch.full((R,), 0.6, device=dev))
top_k = Buf(torch.full((R,), 20, device=dev, dtype=torch.int32))
top_p = Buf(torch.full((R,), 0.95, device=dev))
seeds = Buf(torch.zeros(R, device=dev, dtype=torch.int64))
states = types.SimpleNamespace(temperature=temperature, top_k=top_k, top_p=top_p, seeds=seeds)
stub = types.SimpleNamespace(sampler=types.SimpleNamespace(sampling_states=states, use_fp64_gumbel=False),
                             num_speculative_steps=S)


def stock():
    processed = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
    apply_temperature(processed, expanded, temperature.gpu)
    processed = apply_top_k_top_p(processed, top_k.gpu[expanded], top_p.gpu[expanded])
    return rejection_sample(processed, None, draft, cu, pos, idx_mapping, expanded, local_pos,
                            temperature.gpu, seeds.gpu, S, None)


def compact():
    _, sampled, num = RS.RejectionSampler._arc3_verify_compact(
        stub, logits, draft, pos, cu, idx_mapping, expanded, local_pos)
    return sampled, num


def timed(fn, iters=30):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters


same_num = 0
same_accepted = 0
hist = [collections.Counter(), collections.Counter()]  # (request, resampled token) per path
for trial in range(TRIALS):
    seeds.gpu.copy_(torch.arange(R, device=dev) * 7919 + trial * 104729)
    s_tok, s_num = stock()
    c_tok, c_num = compact()
    s_num, c_num = s_num.cpu(), c_num.cpu()
    s_tok, c_tok = s_tok.cpu(), c_tok.cpu()
    same_num += int((s_num == c_num).sum())
    for r in range(R):
        n = int(s_num[r])
        if int(c_num[r]) == n:
            same_accepted += int(torch.equal(s_tok[r, : n - 1], c_tok[r, : n - 1]))
        hist[0][(r, int(s_num[r]), int(s_tok[r, int(s_num[r]) - 1]))] += 1
        hist[1][(r, int(c_num[r]), int(c_tok[r, int(c_num[r]) - 1]))] += 1

print(f"num_sampled identical: {same_num}/{TRIALS * R}; accepted prefix identical when it is: "
      f"{same_accepted}/{same_num}")
keys = set(hist[0]) | set(hist[1])
tv = 0.5 * sum(abs(hist[0][k] - hist[1][k]) for k in keys) / (TRIALS * R)
print(f"total-variation distance between the (request, length, last token) distributions: {tv:.4f} "
      f"({len(keys)} outcomes)")
# noise floor: the same path split in two halves of the seeds
half = collections.Counter(), collections.Counter()
for trial in range(TRIALS):
    seeds.gpu.copy_(torch.arange(R, device=dev) * 7919 + trial * 104729 + 17)
    tok, num = stock()
    tok, num = tok.cpu(), num.cpu()
    for r in range(R):
        half[trial % 2][(r, int(num[r]), int(tok[r, int(num[r]) - 1]))] += 1
keys = set(half[0]) | set(half[1])
tv_floor = 0.5 * sum(abs(half[0][k] - half[1][k]) for k in keys) / (TRIALS * R / 2)
print(f"noise floor (stock vs stock, half the samples each): {tv_floor:.4f}")
print(f"time: stock {timed(stock):.1f} us, compact {timed(compact):.1f} us per verification")
