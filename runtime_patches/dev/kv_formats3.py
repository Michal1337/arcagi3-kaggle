"""kv_formats.py: attention-output error of KV-cache formats on the real dumped QSA Q/K/V (layers 3 and 27, 12 prefill
chunks): 64 sampled queries x 12 heads per KV head attend over the chunk (<= 2048 tokens, the QSA budget). Every format
is per token and per head (a paged cache writes one token at a time); bytes = K + V per token per layer (2 KV heads).
Runs on CPU."""
import glob
import math
import torch

torch.set_grad_enabled(False)
dev = "cpu"
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
E2M3 = torch.tensor([i / 8 for i in range(8)] + [1 + i / 8 for i in range(8)] + [2 + i / 4 for i in range(8)]
                    + [4 + i / 2 for i in range(8)])  # FP6 E2M3 magnitudes (subnormals 0..7/8, max 7.5)


def e4m3(s):
    return s.clamp(max=448.0).to(torch.float8_e4m3fn).float()


def q_grid(x, g, grid, fs):
    """Group-g quantization onto a magnitude grid with an E4M3 group scale amax / (grid_max * f), f in fs (scale search
    by squared error)."""
    shp = x.shape
    b = x.reshape(-1, g)
    a = b.abs()
    amax = a.amax(-1, keepdim=True)
    gmax = float(grid.max())
    best, best_e = None, None
    for f in fs:
        s = e4m3(amax / (gmax * f)).clamp_min(1e-30)
        r = (a / s).clamp(max=gmax)
        idx = (r.unsqueeze(-1) - grid).abs().argmin(-1)
        d = grid[idx] * b.sign() * s
        e = (d - b).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, best_e = d, e
        else:
            m = e < best_e
            best, best_e = torch.where(m, d, best), torch.where(m, e, best_e)
    return best.reshape(shp)


def q_int(x, g, bits, fs):
    """Symmetric INTn with an E4M3 group scale amax / (qmax * f), scale search."""
    qmax = 2 ** (bits - 1) - 1
    grid = torch.arange(0, qmax + 1).float()
    return q_grid(x, g, grid, fs)


def hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat((torch.cat((H, H), 1), torch.cat((H, -H), 1)), 0)
    return H / math.sqrt(n)


H = hadamard(256)
S1 = (1.0,)
S5 = (1.0, 1.1, 1.2, 1.35, 1.5)  # f = 6/6 .. 6/4 for E2M1, the same relative steps for the others
fp8 = lambda x: x.to(torch.float8_e4m3fn).float()
i4 = lambda x, g=16, fs=S5: q_int(x, g, 4, fs)
i5 = lambda x, g=16, fs=S5: q_int(x, g, 5, fs)
i6 = lambda x, g=16, fs=S5: q_int(x, g, 6, fs)
i5r = lambda x: q_int(x, 16, 5, S1)
def B(kb, vb, g=16):
    return 2 * (256 * kb // 8 + 256 // g) + 2 * (256 * vb // 8 + 256 // g)
# name: (k_fn, v_fn, rotate K, rotate V, bytes)
FORMATS = {
    "FP8 (served)": (fp8, fp8, False, False, 1024),
    "INT5 KH VH": (i5, i5, True, True, B(5, 5)),
    "INT5 KH V-": (i5, i5, True, False, B(5, 5)),
    "INT5 K- VH": (i5, i5, False, True, B(5, 5)),
    "INT5 K- V-": (i5, i5, False, False, B(5, 5)),
    "INT5 KH VH no search": (i5r, i5r, True, True, B(5, 5)),
    "INT4K INT5V KH VH": (i4, i5, True, True, B(4, 5)),
    "INT4K INT5V KH V-": (i4, i5, True, False, B(4, 5)),
    "INT5K INT6V KH VH": (i5, i6, True, True, B(5, 6)),
    "INT5K INT6V KH V-": (i5, i6, True, False, B(5, 6)),
    "INT6 KH VH": (i6, i6, True, True, B(6, 6)),
    "INT6 KH V-": (i6, i6, True, False, B(6, 6)),
    "FP8 K + INT5 V H": (fp8, i5, False, True, 2 * (256 + 160 + 16)),
}
res = {n: [] for n in FORMATS}
for f in sorted(glob.glob("/home/user/arc3/fi071/kvdump/*.pt")):
    d = torch.load(f, map_location="cpu")
    q, k, v = d["q"].float(), d["k"].float(), d["v"].float()
    torch.manual_seed(0)
    rows = torch.randperm(k.shape[0])[:64]
    qs = q[rows]
    def attn(K, V, Q):
        out = []
        for h in range(2):
            p = torch.softmax(torch.einsum("rhd,td->rht", Q[:, h * 12:(h + 1) * 12], K[:, h]) / 16.0, -1)
            out.append(torch.einsum("rht,td->rhd", p, V[:, h]))
        return torch.cat(out, 1)
    ref = attn(k, v, qs)
    for n, (kf, vf, rk, rv, _) in FORMATS.items():
        K = kf(k @ H) if rk else kf(k)
        Q = qs @ H if rk else qs
        V = vf(v @ H) @ H.t() if rv else vf(v)
        o = attn(K, V, Q)
        res[n].append(((o - ref).norm() / ref.norm()).item())
fp8_err = sum(res["FP8 (served)"]) / len(res["FP8 (served)"])
real = lambda b: (1024 + 206) / (b + 206)
print(f"{'format':24s} {'B':>5s} {'bytes x':>8s} {'real x':>7s} {'error':>7s} {'x FP8':>6s}")
for n, (_, _, _, _, b) in FORMATS.items():
    e = sum(res[n]) / len(res[n])
    print(f"{n:24s} {b:5d} {1024 / b:7.2f}x {real(b):6.2f}x {100 * e:6.2f}% {e / fp8_err:6.2f}")
