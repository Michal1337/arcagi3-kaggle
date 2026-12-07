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
import collections
fp8 = lambda x: x.to(torch.float8_e4m3fn).float()
iq = lambda bits: (lambda x: q_int(x, 16, bits, S1))
FORMATS = {"FP8": (fp8, fp8, False), "K5V6H": (iq(5), iq(6), True), "K6V5H": (iq(6), iq(5), True),
           "K7V4H": (iq(7), iq(4), True), "K5V5H": (iq(5), iq(5), True)}
res = collections.defaultdict(lambda: collections.defaultdict(list))
stats = {}
for f in sorted(glob.glob("/home/user/arc3/fi071/kvdump2/*.pt")):
    layer = f.split("/")[-1].rsplit("_", 1)[0]
    d = torch.load(f, map_location="cpu")
    q, k, v = d["q"].float(), d["k"].float(), d["v"].float()
    T = min(k.shape[0], 2048)
    q, k, v = q[:T], k[:T], v[:T]
    torch.manual_seed(0)
    qs = q[torch.randperm(T)[:64]]
    def attn(K, V, Q):
        out = []
        for h in range(2):
            p = torch.softmax(torch.einsum("rhd,td->rhd".replace("rhd,td->rhd", "rhd,td->rht"), Q[:, h * 12:(h + 1) * 12], K[:, h]) / 16.0, -1)
            out.append(torch.einsum("rht,td->rhd", p, V[:, h]))
        return torch.cat(out, 1)
    ref = attn(k, v, qs)
    for n, (kf, vf, rv) in FORMATS.items():
        V = vf(v @ H) @ H.t() if rv else vf(v)
        o = attn(kf(k), V, qs)
        res[layer][n].append(((o - ref).norm() / ref.norm()).item())
    st = stats.setdefault(layer, collections.defaultdict(list))
    for name, x, qmax in (("K", k, 15), ("V", v @ H, 31)):
        g = x.reshape(-1, 16).abs().amax(-1)
        st[name + "_amax_med"].append(g.median().item())
        st[name + "_subnormal"].append(((g / qmax) < 2 ** -6).float().mean().item())
m = lambda xs: sum(xs) / len(xs)
print(f"{'layer':45s} " + " ".join(f"{n:>7s}" for n in FORMATS) + "   K amax med / subn%   V(H) amax med / subn%")
for layer in sorted(res, key=lambda s: ("mtp" in s, s)):
    st = stats[layer]
    print(f"{layer[-45:]:45s} " + " ".join(f"{100 * m(res[layer][n]):6.2f}%" for n in FORMATS)
          + f"   {m(st['K_amax_med']):7.3f} / {100 * m(st['K_subnormal']):5.1f}%   {m(st['V_amax_med']):7.3f} / {100 * m(st['V_subnormal']):5.1f}%")
