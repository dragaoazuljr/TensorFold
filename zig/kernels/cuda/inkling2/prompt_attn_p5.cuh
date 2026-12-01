// Phase-5 prompt attention: fused on-the-fly TC rel_proj (eliminates rel_table launch + 4.6 GB tab HBM traffic).
#pragma once

namespace ink2p {

constexpr int kRel = 16;
constexpr int kStagesP5 = 2;
constexpr int kRelCols = 128;
constexpr int kRelStride = 24;
constexpr int kWbCols = 72;

__device__ __forceinline__ void loadRelTile(uint16_t* sp, const uint16_t* __restrict__ proj, int d_base) {
    const int pj = static_cast<int>(threadIdx.x) >> 4;
    const int pc = (static_cast<int>(threadIdx.x) & 15) * 8;
    const uint4 pv = (d_base + pc < kExtent)
        ? __ldg(reinterpret_cast<const uint4*>(proj + static_cast<size_t>(pj) * kExtent + d_base + pc))
        : make_uint4(0u, 0u, 0u, 0u);
    const uint16_t* pp = reinterpret_cast<const uint16_t*>(&pv);
#pragma unroll
    for (int k = 0; k < 8; ++k) sp[(pc + k) * kRelStride + pj] = pp[k];
}

template <bool SLIDING>
__device__ __forceinline__ void promptTileP5(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                             const uint16_t* __restrict__ vc, const uint16_t* __restrict__ rel,
                                             const uint16_t* __restrict__ proj, const Seg* __restrict__ segs,
                                             const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                             uint16_t* __restrict__ out, int heads, int kv_heads, int ring,
                                             int window, int chunk, float scale, uint16_t* smem) {
    constexpr int kSubUse = SLIDING ? 256 : kSub;
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int m0 = bx * kPairs;
    if (m0 >= total) return;
    const int tile_p0 = s.p0 + m0 / group;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int tile_lo = SLIDING ? max(0, tile_p0 - window + 1) : 0;
    const int kvh = blockIdx.y;
    const int b_lo = SLIDING ? (tile_lo & ~(kSubUse - 1)) : 0;
    const int b_hi = SLIDING ? tile_hi : (chunk - 1);
    if (b_lo > tile_hi) return;
    const int k_lo = SLIDING ? tile_lo : b_lo;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    const int w_lo = SLIDING ? max(0, w_first - window + 1) : 0;
    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4], ra[4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = SLIDING ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    for (int i = 0; i < 2; ++i) {
        const uint32_t* rsrc = reinterpret_cast<const uint32_t*>(rel + prow[i] * kRel + 2 * t);
        ra[i] = ok[i] ? rsrc[0] : 0u;
        ra[i + 2] = ok[i] ? rsrc[4] : 0u;
    }
    float acc[16][4];
    float m[2], l[2];
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    uint16_t* kv_smem = smem;
    uint16_t* sp_smem = kv_smem + kStagesP5 * kStage;
    uint16_t* wb = sp_smem + 2 * (kRelCols * kRelStride) + warp * (16 * kWbCols);
    if (n_tiles > 0) {
        loadTile(kv_smem, kv_smem + kTile, kc, vc, head_base, ring, b_lo, k_lo, k_hi);
        const int d0_lo = tile_p0 - (b_lo + kKeys - 1), d0_hi = tile_hi - b_lo;
        if (d0_hi >= 0 && d0_lo < kExtent) loadRelTile(sp_smem, proj, max(0, d0_lo) & ~7);
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSubUse / kKeys)) * kSubUse, s_hi = s_lo + kSubUse - 1;
        if (it % (kSubUse / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        tf_common::cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) {
            const int nxt = (it + 1) & 1, nkt = kt + kKeys;
            uint16_t* nx = kv_smem + nxt * kStage;
            loadTile(nx, nx + kTile, kc, vc, head_base, ring, nkt, k_lo, k_hi);
            const int dn_lo = tile_p0 - (nkt + kKeys - 1), dn_hi = tile_hi - nkt;
            if (dn_hi >= 0 && dn_lo < kExtent) loadRelTile(sp_smem + nxt * (kRelCols * kRelStride), proj, max(0, dn_lo) & ~7);
        }
        const int cur = it & 1;
        const uint16_t* ks = kv_smem + cur * kStage;
        const uint16_t* vs = ks + kTile;
        const uint16_t* sp_cur = sp_smem + cur * (kRelCols * kRelStride);
        if (busy && kt <= w_last && (!SLIDING || kt + kKeys - 1 >= w_lo)) {
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (!SLIDING && full && kt + kKeys - 1 + kExtent <= w_first) {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        sc[j][e] = (sc[j][e] * scale) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
                const int d_lo_raw = tile_p0 - (kt + kKeys - 1), d_hi_raw = tile_hi - kt;
                const int d_base = (d_hi_raw >= 0 && d_lo_raw < kExtent) ? (max(0, d_lo_raw) & ~7) : 0;
                const bool w_has_rel = (d_hi_raw >= 0 && d_lo_raw < kExtent) && (w_last - kt >= 0) && (w_first - (kt + kKeys - 1) < kExtent);
                int wd_base = 0;
                if (w_has_rel) {
                    const int wd0 = max(d_base, w_first - (kt + kKeys - 1));
                    const int w_off = min(max(0, wd0 - d_base), kRelCols - kWbCols);
                    wd_base = d_base + w_off;
#pragma unroll
                    for (int j = 0; j < 9; ++j) {
                        float ba[4] = {};
                        const int nr = w_off + j * 8 + g;
                        qmm_frag::mma(ba, ra[0], ra[1], ra[2], ra[3],
                                      *reinterpret_cast<const uint32_t*>(sp_cur + nr * kRelStride + 2 * t),
                                      *reinterpret_cast<const uint32_t*>(sp_cur + nr * kRelStride + 2 * t + 8));
                        *reinterpret_cast<uint32_t*>(wb + g * kWbCols + j * 8 + 2 * t) = pack(tobf(ba[0]), tobf(ba[1]));
                        *reinterpret_cast<uint32_t*>(wb + (g + 8) * kWbCols + j * 8 + 2 * t) = pack(tobf(ba[2]), tobf(ba[3]));
                    }
                    __syncwarp();
                }
                if (SLIDING && full && window <= kExtent && kt >= max(0, w_last - window + 1) && kt + kKeys - 1 <= w_first) {
                    const uint16_t* wb0 = wb + g * kWbCols;
                    const uint16_t* wb1 = wb + (g + 8) * kWbCols;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int kp0 = kt + 8 * j + 2 * t;
                        const int d0 = pos[0] - kp0 - wd_base;
                        const int d1 = pos[1] - kp0 - wd_base;
                        const float b0 = bf(wb0[d0]);
                        const float b1 = bf(wb0[d0 - 1]);
                        const float b2 = bf(wb1[d1]);
                        const float b3 = bf(wb1[d1 - 1]);
                        sc[j][0] = (sc[j][0] * scale + b0) * kLog2e;
                        sc[j][1] = (sc[j][1] * scale + b1) * kLog2e;
                        sc[j][2] = (sc[j][2] * scale + b2) * kLog2e;
                        sc[j][3] = (sc[j][3] * scale + b3) * kLog2e;
                        mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                        mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                            const int d = pos[i] - kp;
                            const float bias = (live && w_has_rel && d < kExtent) ? bf(wb[(g + i * 8) * kWbCols + (d - wd_base)]) : 0.0f;
                            sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[8][2];
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (busy && (it % (kSubUse / kKeys) == kSubUse / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i] || (SLIDING && s_hi < lo[i])) continue;
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || b_lo > pos[i]) continue;
        const float sk = bf(__ldg(sink + prow[i])) * kLog2e;
        const float mf = fmaxf(M[i], sk);
        const float a = exp2f(M[i] - mf);
        const float denom = L[i] * a + exp2f(sk - mf);
        const uint16_t* gp = gate + prow[i] * kDim + 2 * t;
        uint16_t* op = out + prow[i] * kDim + 2 * t;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * n));
            const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
            const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
            const float y0 = O[n][2 * i] * a / denom;
            const float y1 = O[n][2 * i + 1] * a / denom;
            const uint16_t r0 = tobf(y0 * (1.0f / (1.0f + expf(-gv0))));
            const uint16_t r1 = tobf(y1 * (1.0f / (1.0f + expf(-gv1))));
            *reinterpret_cast<uint32_t*>(op + 8 * n) = pack(r0, r1);
        }
    }
}

}  // namespace ink2p

// Phase-5 single-chunk global prompt attention with fused on-the-fly TC rel_proj (requires group >= 3).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_p5(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const ink2p::Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int chunk, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTileP5<false>(q, kc, vc, rel, proj, segs, sink, gate, out, heads, kv_heads, ring, 0, chunk, scale, smem);
}

// Phase-5 sliding-window prompt attention with fused on-the-fly TC rel_proj (requires group >= 3).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_sliding_p5(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const ink2p::Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTileP5<true>(q, kc, vc, rel, proj, segs, sink, gate, out, heads, kv_heads, ring, window, 256, scale, smem);
}
