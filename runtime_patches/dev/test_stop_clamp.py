"""test_stop_clamp.py: decode-ckpt's stop-aware commit kernel (_arc3_stop_clamp_kernel in the patched
mamba_hybrid.py) vs a Python reference on random batches: the GDN commit folds the step inputs before the first stop
token among the sampled ones (input i + 1 is sampled token i), none once the slot's reply ended (sticky across steps),
every input when the request has no stop ids (ignore_eos); masked rows keep num_sampled. Also the decode-checkpoint
conv copy's accepted count / post-step position. Run in the patched runtime with VLLM_ARC3_DECODE_CKPT=128."""
import random

import torch

from vllm.triton_utils import triton
from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

assert hasattr(mh, "_arc3_stop_clamp_kernel"), "decode-ckpt not applied"
dev = "cuda"
NSTOP, W, SLOTS = mh.ARC3_STOP_IDS, 4, 40
EOS = [248046, 248044]


def reference(rows, num_sampled, sampled, stop_ids, stopped, computed):
    stopped = list(stopped)
    eff_s, eff_a, eff_c = [], {}, {}
    for r, req in enumerate(rows):
        n = num_sampled[r]
        if req < 0:
            eff_s.append(n)
            continue
        ids = [t for t in stop_ids[req] if t >= 0]
        first = next((i for i in range(n) if sampled[r][i] in ids), None)
        n_eff = 0 if stopped[req] else (n if first is None else min(n, first + 1))
        if not stopped[req] and first is not None:
            stopped[req] = 1
        eff_s.append(n_eff)
        eff_a[req] = n_eff
        eff_c[req] = computed[req] - n + n_eff
    return eff_s, eff_a, eff_c, stopped


def run_case(rng, num_rows):
    reqs = rng.sample(range(SLOTS), num_rows)
    rows = [r if rng.random() > 0.1 else -1 for r in reqs]
    stop_ids = [[-1] * NSTOP for _ in range(SLOTS)]
    for s in range(SLOTS):
        kind = rng.random()
        if kind < 0.7:
            stop_ids[s][:2] = EOS
        elif kind < 0.85:
            stop_ids[s][:3] = EOS + [151645]  # an extra stop_token_id
        # else: ignore_eos, no stop ids
    stopped = [int(rng.random() < 0.15) for _ in range(SLOTS)]
    computed = [rng.randint(5000, 90000) for _ in range(SLOTS)]
    num_sampled, sampled = [], []
    for _ in rows:
        n = rng.randint(1, W)
        toks = [rng.randint(1000, 200000) for _ in range(W)]
        if rng.random() < 0.5:
            toks[rng.randrange(W)] = rng.choice(EOS + [151645])
        num_sampled.append(n)
        sampled.append(toks)
    ref = reference(rows, num_sampled, sampled, stop_ids, stopped, computed)

    t = lambda x, dt=torch.int32: torch.tensor(x, dtype=dt, device=dev)
    g_stopped = t(stopped)
    eff = torch.full((3, SLOTS), -99, dtype=torch.int32, device=dev)
    sampled_t = t(sampled, torch.int64)
    mh._arc3_stop_clamp_kernel[(len(rows),)](
        t(rows), t(num_sampled), sampled_t, sampled_t.stride(0), sampled_t.shape[1], t(stop_ids, torch.int64),
        g_stopped, t(computed), eff[0], eff[1], eff[2], MAXS=triton.next_power_of_2(W), NSTOP=NSTOP,
    )
    eff_s = eff[0, : len(rows)].tolist()
    ok = eff_s == ref[0]
    ok &= all(eff[1, q].item() == v for q, v in ref[1].items())
    ok &= all(eff[2, q].item() == v for q, v in ref[2].items())
    ok &= g_stopped.tolist() == ref[3]
    return ok, sum(1 for s, n in zip(eff_s, num_sampled) if s < n)


def main():
    rng = random.Random(0)
    bad, clamped = 0, 0
    for _ in range(300):
        ok, c = run_case(rng, rng.randint(1, 32))
        bad += not ok
        clamped += c
    # a two-step sequence on one slot: the step with the stop token, then the in-flight step folds nothing
    stopped = torch.zeros(SLOTS, dtype=torch.int32, device=dev)
    stop_ids = torch.full((SLOTS, NSTOP), -1, dtype=torch.int64, device=dev)
    stop_ids[3, :2] = torch.tensor(EOS)
    eff = torch.zeros(3, SLOTS, dtype=torch.int32, device=dev)
    seq = []
    for toks in ([11, EOS[0], 12, 13], [14, 15, 16, 17]):
        s = torch.tensor([toks], dtype=torch.int64, device=dev)
        mh._arc3_stop_clamp_kernel[(1,)](
            torch.tensor([3], dtype=torch.int32, device=dev), torch.tensor([4], dtype=torch.int32, device=dev), s,
            s.stride(0), 4, stop_ids, stopped, torch.full((SLOTS,), 1000, dtype=torch.int32, device=dev),
            eff[0], eff[1], eff[2], MAXS=4, NSTOP=NSTOP,
        )
        seq.append((eff[0, 0].item(), eff[1, 3].item(), eff[2, 3].item()))
    seq_ok = seq == [(2, 2, 998), (0, 0, 996)]
    print(f"300 random batches: {bad} mismatching; {clamped} rows clamped; two-step sequence {seq} "
          f"{'OK' if seq_ok else 'WRONG'}")
    print("PASS" if bad == 0 and seq_ok else "FAIL")


if __name__ == "__main__":
    main()
