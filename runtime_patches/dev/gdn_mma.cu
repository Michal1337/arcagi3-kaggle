// gdn_mma.cu: CUDA drop-in for the ARC3 GDN RecoverSSM DEFER verify (_gdn_recoverssm_verify_kernel with hist=).
//
// Adapted from TensorRT-LLM PR #20815 (gdnVerifyKernels.cu): one CTA per (batch row, value head), 4 warps, warp w
// owns value rows [32 w, 32 w + 32). Instead of replaying the deferred history and the window token by token, the
// state after history and window is written in closed form,
//     h_n = e^{Dtot} h0 + sum_j e^{D_j} c_j k_j^T            (D_j = sum of the history log-decays after entry j)
//     e^{G_t} h_n k_t, h^{(t)} q_t                             (G_t = window log-decay prefix)
// so the state is touched once: h0 [V, K] (raw bf16) x [k_0..k_3, q_0..q_3] (raw bf16, normalized afterwards in
// fp32) is one m16n8k16 BF16 MMA chain per 16 rows (exact products, fp32 accumulation). History products (fp32 keys
// and corrections) run in fp32 on CUDA cores; the window corrections are a 4x4 forward substitution per value row.
//
// Same inputs, outputs, record layout and flush semantics as the Triton DEFER verify: records at w_off (0 on flush,
// else the history length), this step's keys into the other key buffer on flush, the replayed state stored on flush.
// Differences: no intermediate bf16 rounding of the replayed state (round flags are not read), and a different
// summation order. Requires K = V = 128, history size <= 8, at most 4 tokens per row (MTP3 decode).
#include <torch/library.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace gdnmma {

constexpr int kDim = 128;
constexpr int kMaxHist = 8;
constexpr int kMaxT = 4;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr unsigned kFull = 0xffffffffu;
constexpr int kKhStride = kDim + 4;  // padded fp32 rows: 8 rows of one column hit 8 different 16-byte bank groups

struct Params {
    const void* A_log;
    const void* dt_bias;
    const void* a;
    const void* b;
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* o;
    uint16_t* state;
    const int32_t* cu_seqlens;
    const void* state_indices;
    float* corr;  // [slots, HV, N, V]
    float* key;   // [slots, 2, H, N, K]
    float* gate;  // [slots, HV, N]
    const int32_t* length;
    const int32_t* parity;
    const int32_t* row_slot;
    const void* request_indices;
    int64_t sq, sk, sv, sa, sb, so;  // token strides (elements)
    int64_t state_block_stride;
    int64_t sidx_stride;
    float scale;
    int H, HV, hist, record_rows;
    int alog_bf16, dtb_bf16, ab_bf16, sidx_i64, ridx_mode;  // ridx_mode: 0 none, 1 int32, 2 int64
};

__device__ __forceinline__ float bf_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ float bf1(uint16_t x) { return __uint_as_float(static_cast<uint32_t>(x) << 16); }

__device__ __forceinline__ uint16_t f2bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint32_t word(uint4 const& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ uint4 ld16(const void* p) { return *static_cast<const uint4*>(p); }
__device__ __forceinline__ void st16(void* p, uint4 v) { *static_cast<uint4*>(p) = v; }

__device__ __forceinline__ float ld_scalar(const void* p, int64_t i, int is_bf16) {
    return is_bf16 ? bf1(static_cast<const uint16_t*>(p)[i]) : static_cast<const float*>(p)[i];
}

__device__ __forceinline__ int64_t ld_index(const void* p, int64_t i, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(p)[i] : static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
}

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float sel4(int i, float a, float b, float c, float d) {
    return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
}

// Lane layout (as TRT): lane = 4 r + q. Value rows of the lane: v(m, h) = 32 warp + 16 m + 8 h + r; the lane holds
// columns [32 c + 8 q, 32 c + 8 q + 8) of them in chunk c. MMA B columns n = r: x_n = raw k of token n (n < 4) or raw
// q of token n - 4 (n >= 4). C fragment: S[m][2 h + e] = h0[v(m, h)] . x_{2 q + e}.
#ifndef GDN_MMA_MINB
#define GDN_MMA_MINB 3
#endif
__global__ void __launch_bounds__(kThreads, GDN_MMA_MINB) verify_kernel(const Params p) {
    __shared__ __align__(16) float sC[kMaxHist][kDim];       // history corrections of this value head
    __shared__ __align__(16) float sKH[kMaxHist][kKhStride];  // history keys of the key head
    __shared__ float sW[kMaxHist][8];                         // e^{G_t + D_j} inv_x (k_j . x_raw)
    __shared__ float sFac[8];                                 // e^{G_t + Dtot} inv_x
    __shared__ float sA[kMaxT][kMaxT];                        // e^{G_t - G_s} (k_s . k_t), s < t (normalized)
    __shared__ float sQ[kMaxT][kMaxT];                        // e^{G_t - G_s} (k_s . q_t), s <= t (normalized, scaled)
    __shared__ float sBeta[kMaxT];
    __shared__ float sED[kMaxHist + 1];                       // e^{D_j}; [kMaxHist] = e^{Dtot}

    const int HV = p.HV;
    const int row = blockIdx.x / HV;
    const int hv = blockIdx.x - row * HV;
    const int group = HV / p.H;
    const int hk = hv / group;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int vb = warp * 32;
    const int v_own = vb + 16 * (q >> 1) + 8 * (q & 1) + r;  // the value row this lane solves

    // row metadata, all independent loads issued together
    const int bos = p.cu_seqlens[row];
    const int eos = p.cu_seqlens[row + 1];
    const int64_t sidx = ld_index(p.state_indices, static_cast<int64_t>(row) * p.sidx_stride, p.sidx_i64);
    const int64_t brow = p.ridx_mode ? ld_index(p.request_indices, row, p.ridx_mode == 2) : row;
    int T = eos - bos;
    if (T <= 0) return;
    T = T < kMaxT ? T : kMaxT;  // the launcher only runs rows of at most kMaxT tokens (decode windows)
    uint16_t* op = p.o + static_cast<int64_t>(bos) * p.so + hv * kDim + v_own;
    if (sidx <= 0 || row >= p.record_rows) {
        for (int t = 0; t < T; ++t) op[t * p.so] = 0;
        return;
    }

    // ---- loads: the state first (depends on the state index only), then the window, then the history
    uint16_t* sp = p.state + sidx * p.state_block_stride + static_cast<int64_t>(hv) * kDim * kDim;
    uint4 Hs[2][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) Hs[m][h][c] = ld16(sp + (vb + 16 * m + 8 * h + r) * kDim + 32 * c + 8 * q);

    const int tok = r & 3;
    const bool xok = tok < T;
    const uint16_t* xp = (r < 4) ? p.k + static_cast<int64_t>(bos + tok) * p.sk + hk * kDim
                                 : p.q + static_cast<int64_t>(bos + tok) * p.sq + hk * kDim;
    uint4 XR[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) XR[c] = xok ? ld16(xp + 32 * c + 8 * q) : make_uint4(0u, 0u, 0u, 0u);
    float vv[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t)
        vv[t] = t < T ? bf1(p.v[static_cast<int64_t>(bos + t) * p.sv + hv * kDim + v_own]) : 0.f;
    float ga = 0.f, gb = 0.f;
    if (lane < T) {
        ga = ld_scalar(p.a, static_cast<int64_t>(bos + lane) * p.sa + hv, p.ab_bf16);
        gb = ld_scalar(p.b, static_cast<int64_t>(bos + lane) * p.sb + hv, p.ab_bf16);
    }
    const float A_log = ld_scalar(p.A_log, hv, p.alog_bf16);
    const float dtb = ld_scalar(p.dt_bias, hv, p.dtb_bf16);

    const int64_t slot = p.row_slot[brow];
    const int N = p.hist;
    const int n = min(max(p.length[slot], 0), N);  // (a corrupt length must not index past the smem history)
    const bool flush = n + T > N;
    const int w_off = flush ? 0 : n;
    const int kbuf = p.parity[slot];
    const int kwbuf = flush ? 1 - kbuf : kbuf;
    const float* cbase = p.corr + ((slot * HV + hv) * N) * kDim;
    const float* kbase = p.key + (((slot * 2 + kbuf) * p.H + hk) * N) * kDim;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = tid + it * kThreads;  // float4 index over [8 rows][32 float4]
        const int j = i >> 5;
        const int c4 = i & 31;
        if (j < n) {
            const float4 cv = *reinterpret_cast<const float4*>(cbase + j * kDim + 4 * c4);
            const float4 kv = *reinterpret_cast<const float4*>(kbase + j * kDim + 4 * c4);
            *reinterpret_cast<float4*>(&sC[j][4 * c4]) = cv;
            *reinterpret_cast<float4*>(&sKH[j][4 * c4]) = kv;
        }
    }
    const float gh = lane < n ? p.gate[(slot * HV + hv) * N + lane] : 0.f;

    // ---- gates (lane t < T), window prefix G_t (lanes 0..3), history suffix D_j (lanes 0..7); every warp
    float gam = 0.f, beta = 0.f;
    if (lane < T) {
        const float x = ga + dtb;
        const float spl = x <= 20.f ? log1pf(expf(x)) : x;
        gam = -expf(A_log) * spl;
        beta = 1.f / (1.f + expf(-gb));
    }
    float G = gam;
#pragma unroll
    for (int d = 1; d < 4; d <<= 1) {
        const float o = __shfl_up_sync(kFull, G, d);
        if (lane >= d) G += o;
    }
    float D = __shfl_down_sync(kFull, gh, 1);  // g_{j+1}
    if (lane >= kMaxHist - 1) D = 0.f;
#pragma unroll
    for (int d = 1; d < kMaxHist; d <<= 1) {
        const float o = __shfl_down_sync(kFull, D, d);
        if (lane + d < kMaxHist) D += o;
    }
    const float Dtot = __shfl_sync(kFull, D, 0) + __shfl_sync(kFull, gh, 0);

    // ---- norms of the raw window rows (fp32, exact squares of bf16)
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = word(XR[c], w);
            ss = fmaf(bf_lo(x), bf_lo(x), ss);
            ss = fmaf(bf_hi(x), bf_hi(x), ss);
        }
    ss += __shfl_xor_sync(kFull, ss, 1);
    ss += __shfl_xor_sync(kFull, ss, 2);
    const float inv = (r < 4 ? 1.f : p.scale) / sqrtf(ss + 1e-6f);  // lane (r, q): 1/|k_r| or scale/|q_{r-4}|

    // ---- state products h0 . x_n (raw), all warps. (GDN_MMA_CHAINS = 2: two MMA accumulation chains (k-steps e = 0 / 1)
    // added in fp32; measured: no accuracy change vs fp64, so one chain.)
#ifndef GDN_MMA_CHAINS
#define GDN_MMA_CHAINS 1
#endif
    float S[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        float S1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; ++i) S[m][i] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                mma16816((GDN_MMA_CHAINS == 2 && e) ? S1 : S[m], word(Hs[m][0][c], 2 * e), word(Hs[m][1][c], 2 * e),
                         word(Hs[m][0][c], 2 * e + 1), word(Hs[m][1][c], 2 * e + 1), word(XR[c], 2 * e),
                         word(XR[c], 2 * e + 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) S[m][i] += S1[i];
    }

    // ---- warp 0: window Gram (MMA on the raw rows), the CTA's scalar tables
    if (warp == 0) {
        float Gm[4] = {0.f, 0.f, 0.f, 0.f};  // lane (r, q): x_r . x_{2q}, x_r . x_{2q+1}
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                mma16816(Gm, word(XR[c], 2 * e), 0u, word(XR[c], 2 * e + 1), 0u, word(XR[c], 2 * e),
                         word(XR[c], 2 * e + 1));
        float g4[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) g4[t] = __shfl_sync(kFull, gam, t);
        const float inv0 = __shfl_sync(kFull, inv, 4 * (2 * q));
        const float inv1 = __shfl_sync(kFull, inv, 4 * (2 * q + 1));
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int nn = 2 * q + e;  // column (k_s for nn < 4)
            if (nn < 4) {
                const int s = nn;
                const int t = r & 3;
                float dg = 0.f;  // G_t - G_s as a direct sum (no cancellation)
#pragma unroll
                for (int i = 0; i < kMaxT; ++i)
                    if (i > s && i <= t) dg += g4[i];
                const float val = Gm[e] * inv * (e ? inv1 : inv0) * expf(dg);
                if (r < 4) {
                    if (s < t) sA[t][s] = val;
                } else {
                    if (s <= t) sQ[t][s] = val;
                }
            }
        }
        const float Gr = __shfl_sync(kFull, G, r & 3);
        if (q == 0) sFac[r] = expf(Gr + Dtot) * inv;
        if (lane < kMaxT) sBeta[lane] = beta;
        if (lane < kMaxHist) sED[lane] = expf(D);
        if (lane == kMaxHist) sED[kMaxHist] = expf(Dtot);
    } else if (warp == 1 && (hv % group) == 0 && xok && r < 4) {
        // key records (one value head per key head): normalized fp32 keys of this step into the write buffer
        float* kp = p.key + ((((slot * 2 + kwbuf) * p.H + hk) * N) + w_off + r) * kDim;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 x = XR[c];
            *reinterpret_cast<float4*>(kp + 32 * c + 8 * q) =
                make_float4(bf_lo(x.x) * inv, bf_hi(x.x) * inv, bf_lo(x.y) * inv, bf_hi(x.y) * inv);
            *reinterpret_cast<float4*>(kp + 32 * c + 8 * q + 4) =
                make_float4(bf_lo(x.z) * inv, bf_hi(x.z) * inv, bf_lo(x.w) * inv, bf_hi(x.w) * inv);
        }
    }
    __syncthreads();  // sC, sKH, tables; every warp has read the history gates and corrections
    // gate records: this step's per-token log-decays (on flush over history entries read above)
    if (warp == 0 && lane < T) p.gate[(slot * HV + hv) * N + w_off + lane] = gam;

    // ---- history products: warp w takes history entries 2 w, 2 w + 1 (fp32 keys x raw window rows)
    if (n > 0) {
        const float Gr = __shfl_sync(kFull, G, r & 3);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * warp + jj;
            const float Dj = __shfl_sync(kFull, D, j);
            if (j < n) {
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k0 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q]);
                    const float4 k1 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q + 4]);
                    const uint4 x = XR[c];
                    acc0 = fmaf(bf_lo(x.x), k0.x, acc0);
                    acc1 = fmaf(bf_hi(x.x), k0.y, acc1);
                    acc0 = fmaf(bf_lo(x.y), k0.z, acc0);
                    acc1 = fmaf(bf_hi(x.y), k0.w, acc1);
                    acc0 = fmaf(bf_lo(x.z), k1.x, acc0);
                    acc1 = fmaf(bf_hi(x.z), k1.y, acc1);
                    acc0 = fmaf(bf_lo(x.w), k1.z, acc0);
                    acc1 = fmaf(bf_hi(x.w), k1.w, acc1);
                }
                float acc = acc0 + acc1;
                acc += __shfl_xor_sync(kFull, acc, 1);
                acc += __shfl_xor_sync(kFull, acc, 2);
                if (q == 0) sW[j][r] = expf(Gr + Dj) * inv * acc;
            }
        }
        __syncthreads();
    }

    // ---- per value row: gather the row's 8 state products (quad transpose), forward substitution, outputs
    float got[4][2];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int send = q ^ d;  // the row index (m, h) = (send >> 1, send & 1) lane q ^ d solves
        const float s0 = sel4(send, S[0][0], S[0][2], S[1][0], S[1][2]);
        const float s1 = sel4(send, S[0][1], S[0][3], S[1][1], S[1][3]);
        got[d][0] = d ? __shfl_xor_sync(kFull, s0, d) : s0;
        got[d][1] = d ? __shfl_xor_sync(kFull, s1, d) : s1;
    }
    float P[8];
#pragma unroll
    for (int x = 0; x < 8; ++x) {
        const int d = (x >> 1) ^ q;  // columns 2 (q ^ d) + e came in step d
        P[x] = sFac[x] * sel4(d, got[0][x & 1], got[1][x & 1], got[2][x & 1], got[3][x & 1]);
    }
    for (int j = 0; j < n; ++j) {
        const float cj = sC[j][v_own];
#pragma unroll
        for (int x = 0; x < 8; ++x) P[x] = fmaf(cj, sW[j][x], P[x]);
    }
    float u[kMaxT];
    float* cp = p.corr + ((slot * HV + hv) * N + w_off) * kDim + v_own;
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        float acc = vv[t] - P[t];
#pragma unroll
        for (int s = 0; s < t; ++s) acc = fmaf(-sA[t][s], u[s], acc);
        u[t] = sBeta[t < T ? t : 0] * acc;
        if (t < T) {
            float o = P[4 + t];
#pragma unroll
            for (int s = 0; s <= t; ++s) o = fmaf(sQ[t][s], u[s], o);
            op[t * p.so] = f2bf(o);
            cp[t * kDim] = u[t];
        }
    }

    // ---- flush: store the replayed state h_n = e^{Dtot} h0 + sum_j e^{D_j} c_j k_j^T (bf16)
    if (flush && n > 0) {
        const float eD = sED[kMaxHist];
        // e^{D_j} c_j[v] in place (each lane its own row, read by its quad below)
        for (int j = 0; j < n; ++j) sC[j][v_own] *= sED[j];
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float acc[4][8];
#pragma unroll
            for (int rho = 0; rho < 4; ++rho) {
                const uint4 hw = Hs[rho >> 1][rho & 1][c];
                acc[rho][0] = bf_lo(hw.x) * eD;
                acc[rho][1] = bf_hi(hw.x) * eD;
                acc[rho][2] = bf_lo(hw.y) * eD;
                acc[rho][3] = bf_hi(hw.y) * eD;
                acc[rho][4] = bf_lo(hw.z) * eD;
                acc[rho][5] = bf_hi(hw.z) * eD;
                acc[rho][6] = bf_lo(hw.w) * eD;
                acc[rho][7] = bf_hi(hw.w) * eD;
            }
#pragma unroll
            for (int j = 0; j < kMaxHist; ++j) {
                if (j < n) {
                    const float4 k0 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q]);
                    const float4 k1 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q + 4]);
#pragma unroll
                    for (int rho = 0; rho < 4; ++rho) {
                        const float cj = sC[j][vb + 16 * (rho >> 1) + 8 * (rho & 1) + r];
                        acc[rho][0] = fmaf(cj, k0.x, acc[rho][0]);
                        acc[rho][1] = fmaf(cj, k0.y, acc[rho][1]);
                        acc[rho][2] = fmaf(cj, k0.z, acc[rho][2]);
                        acc[rho][3] = fmaf(cj, k0.w, acc[rho][3]);
                        acc[rho][4] = fmaf(cj, k1.x, acc[rho][4]);
                        acc[rho][5] = fmaf(cj, k1.y, acc[rho][5]);
                        acc[rho][6] = fmaf(cj, k1.z, acc[rho][6]);
                        acc[rho][7] = fmaf(cj, k1.w, acc[rho][7]);
                    }
                }
            }
#pragma unroll
            for (int rho = 0; rho < 4; ++rho) {
                const int v = vb + 16 * (rho >> 1) + 8 * (rho & 1) + r;
                st16(sp + v * kDim + 32 * c + 8 * q,
                     make_uint4(pack_bf2(acc[rho][0], acc[rho][1]), pack_bf2(acc[rho][2], acc[rho][3]),
                                pack_bf2(acc[rho][4], acc[rho][5]), pack_bf2(acc[rho][6], acc[rho][7])));
            }
        }
    }
}

int dtype_flag_float(const at::Tensor& t, const char* name) {
    if (t.scalar_type() == at::kBFloat16) return 1;
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32 or bfloat16");
    return 0;
}

int dtype_flag_index(const at::Tensor& t, const char* name) {
    if (t.scalar_type() == at::kLong) return 1;
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32 or int64");
    return 0;
}

// q, k [1, tokens, H, 128] bf16, v [1, tokens, HV, 128] bf16, o like v (token rows may be strided, heads
// contiguous); a, b [tokens, HV]; state [blocks, HV, 128, 128] bf16; history tensors as GDNDeferHistory.
void verify(const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b, const at::Tensor& dt_bias,
            const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor o, at::Tensor state,
            const at::Tensor& cu_seqlens, const at::Tensor& state_indices, at::Tensor correction, at::Tensor key,
            at::Tensor gate, const at::Tensor& length, const at::Tensor& parity, const at::Tensor& row_slot,
            const c10::optional<at::Tensor>& request_indices, double scale) {
    const int64_t num_rows = state_indices.size(0);
    if (num_rows == 0 || q.size(1) == 0) return;
    const int H = static_cast<int>(q.size(2));
    const int HV = static_cast<int>(v.size(2));
    TORCH_CHECK(q.size(3) == kDim && v.size(3) == kDim, "gdn_mma: head dims must be 128");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    v.scalar_type() == at::kBFloat16 && o.scalar_type() == at::kBFloat16 &&
                    state.scalar_type() == at::kBFloat16,
                "gdn_mma: q, k, v, o, state must be bfloat16");
    TORCH_CHECK(q.stride(3) == 1 && q.stride(2) == kDim && k.stride(3) == 1 && k.stride(2) == kDim &&
                    v.stride(3) == 1 && v.stride(2) == kDim && o.stride(3) == 1 && o.stride(2) == kDim,
                "gdn_mma: heads must be contiguous");
    TORCH_CHECK(q.stride(1) % 8 == 0 && k.stride(1) % 8 == 0, "gdn_mma: q/k token rows must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0,
                "gdn_mma: q/k/state must be 16-byte aligned");
    TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == kDim && state.stride(1) == kDim * kDim &&
                    state.stride(0) % 8 == 0,
                "gdn_mma: state heads must be contiguous");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && a.scalar_type() == b.scalar_type(),
                "gdn_mma: a/b heads must be contiguous, same dtype");
    TORCH_CHECK(correction.is_contiguous() && key.is_contiguous() && gate.is_contiguous() &&
                    correction.scalar_type() == at::kFloat && key.scalar_type() == at::kFloat &&
                    gate.scalar_type() == at::kFloat,
                "gdn_mma: history records must be contiguous float32");
    const int hist = static_cast<int>(correction.size(2));
    TORCH_CHECK(hist >= 1 && hist <= kMaxHist, "gdn_mma: history size must be <= 8");
    TORCH_CHECK(length.scalar_type() == at::kInt && parity.scalar_type() == at::kInt &&
                    row_slot.scalar_type() == at::kInt && cu_seqlens.scalar_type() == at::kInt,
                "gdn_mma: length/parity/row_slot/cu_seqlens must be int32");
    TORCH_CHECK(HV % H == 0 && key.size(2) == H && correction.size(1) == HV, "gdn_mma: head counts");

    Params p;
    p.A_log = A_log.data_ptr();
    p.dt_bias = dt_bias.data_ptr();
    p.a = a.data_ptr();
    p.b = b.data_ptr();
    p.q = static_cast<const uint16_t*>(q.data_ptr());
    p.k = static_cast<const uint16_t*>(k.data_ptr());
    p.v = static_cast<const uint16_t*>(v.data_ptr());
    p.o = static_cast<uint16_t*>(o.data_ptr());
    p.state = static_cast<uint16_t*>(state.data_ptr());
    p.cu_seqlens = cu_seqlens.data_ptr<int32_t>();
    p.state_indices = state_indices.data_ptr();
    p.corr = correction.data_ptr<float>();
    p.key = key.data_ptr<float>();
    p.gate = gate.data_ptr<float>();
    p.length = length.data_ptr<int32_t>();
    p.parity = parity.data_ptr<int32_t>();
    p.row_slot = row_slot.data_ptr<int32_t>();
    p.request_indices = request_indices.has_value() ? request_indices->data_ptr() : nullptr;
    p.sq = q.stride(1);
    p.sk = k.stride(1);
    p.sv = v.stride(1);
    p.sa = a.stride(0);
    p.sb = b.stride(0);
    p.so = o.stride(1);
    p.state_block_stride = state.stride(0);
    p.sidx_stride = state_indices.stride(0);
    p.scale = static_cast<float>(scale);
    p.H = H;
    p.HV = HV;
    p.hist = hist;
    p.record_rows = static_cast<int>(correction.size(0));
    p.alog_bf16 = dtype_flag_float(A_log, "A_log");
    p.dtb_bf16 = dtype_flag_float(dt_bias, "dt_bias");
    p.ab_bf16 = dtype_flag_float(a, "a");
    p.sidx_i64 = dtype_flag_index(state_indices, "state_indices");
    p.ridx_mode = request_indices.has_value() ? 1 + dtype_flag_index(*request_indices, "request_indices") : 0;

    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    verify_kernel<<<static_cast<unsigned>(num_rows * HV), kThreads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gdnmma

// op namespace: torch.ops.arc3_gdn_mma (build variants for A/B tests pass -DGDN_MMA_NS=arc3_gdn_mma_<tag>)
#ifndef GDN_MMA_NS
#define GDN_MMA_NS arc3_gdn_mma
#endif
#define GDN_MMA_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define GDN_MMA_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

GDN_MMA_LIBRARY(GDN_MMA_NS, m) {
    m.def(
        "verify(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, Tensor v, Tensor(a!) o, "
        "Tensor(b!) state, Tensor cu_seqlens, Tensor state_indices, Tensor(c!) correction, Tensor(d!) key, "
        "Tensor(e!) gate, Tensor length, Tensor parity, Tensor row_slot, Tensor? request_indices, float scale) -> ()");
}

GDN_MMA_LIBRARY_IMPL(GDN_MMA_NS, CUDA, m) { m.impl("verify", &gdnmma::verify); }
