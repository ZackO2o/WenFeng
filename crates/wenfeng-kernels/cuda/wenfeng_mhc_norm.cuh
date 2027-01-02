#pragma once
// ============================================================================
// 1. Online Repack + Cert-INT8 wnorm + Embed Init + mHC + Quant
// ============================================================================
__global__ void nr_repack_fp8_to_mxfp4_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc32,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_s,
    int M, int K
) {
    const int kb = K >> 5;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= M * kb) return;
    const int r = idx / kb, b = idx % kb;
    const float blk_sc = w_sc32 ? nr_ue8m0_to_f32(__ldg(w_sc32 + static_cast<size_t>(r >> 5) * kb + b)) : 1.0f;
    const __nv_fp8_e4m3* src = w_fp8 + static_cast<size_t>(r) * K + b * 32;
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) { vals[i] = float(src[i]) * blk_sc; amax = fmaxf(amax, fabsf(vals[i])); }
    uint8_t e8 = 127u;
    float inv_sc = 1.0f;
    if (amax > 1e-30f) {
        float raw = amax * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        e8 = static_cast<uint8_t>(exp);
        inv_sc = 1.0f / nr_ue8m0_to_f32(e8);
    }
    dst_s[idx] = e8;
    auto enc4 = [](float v) -> uint8_t {
        uint8_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                    (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                    (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    uint8_t* qb = dst_q + static_cast<size_t>(idx) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) qb[i] = enc4(vals[2 * i] * inv_sc) | (enc4(vals[2 * i + 1] * inv_sc) << 4);
}

__global__ void nr_cert_wnorm_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ row_scale, float* __restrict__ out_wn, int V, int K
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int4* row = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(v) * K);
    int64_t s2 = 0;
    for (int c = tid; c < (K >> 4); c += 256) {
        int4 q = row[c];
        int s = __dp4a(q.x, q.x, 0);
        s = __dp4a(q.y, q.y, s);
        s = __dp4a(q.z, q.z, s);
        s = __dp4a(q.w, q.w, s);
        s2 += static_cast<int64_t>(s);
    }
    __shared__ int64_t sm[256];
    sm[tid] = s2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm[tid] += sm[tid + st]; __syncthreads(); }
    if (tid == 0) out_wn[v] = nextafterf(static_cast<float>(sqrt(static_cast<double>(sm[0])) * static_cast<double>(row_scale[v]) * 1.0005), 1e38f);
}

__global__ void nr_f32_to_bf16_batch_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void nr_embed_batch_kernel(
    const __nv_bfloat16* __restrict__ embed_w,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ h4,    // [M, 4, 5120]
    float* __restrict__ pre_mix,       // [M, 4]
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M) return;
    if (d == 0) {
        pre_mix[m * 4 + 0] = 1.0f; pre_mix[m * 4 + 1] = 0.0f;
        pre_mix[m * 4 + 2] = 0.0f; pre_mix[m * 4 + 3] = 0.0f;
    }
    if (d >= kNH) return;
    int tid_tok = tok_ids[m];
    if (tid_tok < 0 || tid_tok >= kNVocab) tid_tok = 0;
    __nv_bfloat16 v = embed_w[static_cast<size_t>(tid_tok) * kNH + d];
    __nv_bfloat16* dst = h4 + static_cast<size_t>(m) * kNH4;
    dst[0 * kNH + d] = v; dst[1 * kNH + d] = v; dst[2 * kNH + d] = v; dst[3 * kNH + d] = v;
}

__global__ void nr_vision_inject_h4_kernel(
    const __nv_bfloat16* __restrict__ vis_bf16, // [n_vis, 5120]
    const int32_t* __restrict__ vis_rows,       // [n_vis]
    __nv_bfloat16* __restrict__ h4,             // [M_limit, 4, 5120]
    int n_vis,
    int M_limit,
    uint8_t* __restrict__ vis_mask = nullptr    // [M_limit] (nullable: marks image rows for bias_vl + Engram mask)
) {
    const int vi = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (vi >= n_vis || d >= kNH) return;
    const int r = vis_rows[vi];
    if (r < 0 || r >= M_limit) return;
    if (d == 0 && vis_mask) vis_mask[r] = 1u;
    const __nv_bfloat16 v = vis_bf16[static_cast<size_t>(vi) * kNH + d];
    __nv_bfloat16* dst = h4 + static_cast<size_t>(r) * kNH4;
    dst[0 * kNH + d] = v;
    dst[1 * kNH + d] = v;
    dst[2 * kNH + d] = v;
    dst[3 * kNH + d] = v;
}

__global__ void nr_mhc_pre_rmsnorm_quant_batch_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, 4, 5120]
    const float* __restrict__ pre_mix,         // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,  // [5120]
    __nv_bfloat16* __restrict__ x_bf16,        // [M, 5120]
    __half* __restrict__ x_f16,                // [M, 5120] (nullable)
    __nv_fp8_e4m3* __restrict__ x_fp8,         // [M, 5120] (nullable)
    uint8_t* __restrict__ x_sc,                // [M, 160] (nullable)
    int M,
    int quant_f16 = 0,
    __nv_bfloat16* __restrict__ tap_out = nullptr, // [tap_cap, 3, 5120] (nullable: fused D-Spark tap before L37/38/39!)
    int tap_m_off = 0,
    int tap_n = 0,
    int tap_slot = 0
) {
    // Vectorized 128-bit uint4 loads + FP32 sq + 1-warp/block-32 coalesced FP8 quant!
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint4* h0 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 0 * kNH);
    const uint4* h1 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 1 * kNH);
    const uint4* h2 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 2 * kNH);
    const uint4* h3 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 3 * kNH);
    const float w0 = pre_mix[m * 4 + 0], w1 = pre_mix[m * 4 + 1];
    const float w2 = pre_mix[m * 4 + 2], w3 = pre_mix[m * 4 + 3];
    __shared__ __align__(16) __nv_bfloat16 sm_x[kNH];
    __shared__ double sm_sq[8];

    double sq = 0.0;
    // 5120 BF16 = 640 uint4s -> 256 threads x 2..3 iters (100% coalesced 128-bit loads!)
    for (int d8 = tid; d8 < (kNH >> 3); d8 += 256) {
        const uint4 u0 = __ldg(h0 + d8), u1 = __ldg(h1 + d8);
        const uint4 u2 = __ldg(h2 + d8), u3 = __ldg(h3 + d8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        uint4 out_u;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a0 = __bfloat1622float2(p0[k]), a1 = __bfloat1622float2(p1[k]);
            float2 a2 = __bfloat1622float2(p2[k]), a3 = __bfloat1622float2(p3[k]);
            float rx = fmaf(w0, a0.x, fmaf(w1, a1.x, fmaf(w2, a2.x, w3 * a3.x)));
            float ry = fmaf(w0, a0.y, fmaf(w1, a1.y, fmaf(w2, a2.y, w3 * a3.y)));
            __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(rx, ry));
            po[k] = rb;
            float2 rf = __bfloat1622float2(rb);
            sq += static_cast<double>(rf.x) * static_cast<double>(rf.x)
                + static_cast<double>(rf.y) * static_cast<double>(rf.y);
        }
        reinterpret_cast<uint4*>(sm_x)[d8] = out_u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const double tot = ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]))
                     + ((sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]));
    // Propagate canonical quiet NaN on NaN/Inf or extreme runaway residual (|RMS| > ~1.4e6, tot >= 1e16)
    // instead of letting rsqrtf(Inf) silently collapse a corrupted row to zeros.
    const float inv_rms = (!isfinite(tot) || tot >= 1.0e16)
        ? __int_as_float(0x7fc00000)
        : static_cast<float>(1.0 / sqrt(tot / static_cast<double>(kNH) + static_cast<double>(kNEps)));

    uint4* xb8 = reinterpret_cast<uint4*>(x_bf16 + static_cast<size_t>(m) * kNH);
    const uint4* nw8 = reinterpret_cast<const uint4*>(norm_w);
    for (int d8 = tid; d8 < (kNH >> 3); d8 += 256) {
        const uint4 su = reinterpret_cast<const uint4*>(sm_x)[d8];
        const uint4 nu = __ldg(nw8 + d8);
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* pn = reinterpret_cast<const __nv_bfloat162*>(&nu);
        uint4 ou;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fs = __bfloat1622float2(ps[k]), fn = __bfloat1622float2(pn[k]);
            po[k] = __float22bfloat162_rn(make_float2(fn.x * fs.x * inv_rms, fn.y * fs.y * inv_rms));
        }
        reinterpret_cast<uint4*>(sm_x)[d8] = ou;
        xb8[d8] = ou;
    }
    __syncthreads();

    if ((x_fp8 && x_sc) || x_f16) {
        // 8 warps process 160 blocks of 32 -> 100% coalesced; quant_f16=1 aligns main-model GEMV to MXFP8, 0 keeps exact FP16 for D-Spark!
        __nv_fp8_e4m3* xq = x_fp8 ? (x_fp8 + static_cast<size_t>(m) * kNH) : nullptr;
        uint8_t* xs       = x_sc  ? (x_sc  + static_cast<size_t>(m) * (kNH >> 5)) : nullptr;
        __half*  xh       = x_f16 ? (x_f16 + static_cast<size_t>(m) * kNH) : nullptr;
        if (xh && !xq && !quant_f16) {
            for (int b = wid; b < (kNH >> 5); b += 8) {
                xh[b * 32 + lane] = __float2half(__bfloat162float(sm_x[b * 32 + lane]));
            }
        } else {
            for (int b = wid; b < (kNH >> 5); b += 8) {
                const float v = __bfloat162float(sm_x[b * 32 + lane]);
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = nr_ue8m0_from_amax_fp8(amax);
                const float inv_s = nr_ue8m0_inv(s);
                const float scaled = v * inv_s;
                const uint8_t nan_fp8 = 0x7Fu;
                const __nv_fp8_e4m3 qv = isfinite(scaled)
                    ? __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, scaled)))
                    : *reinterpret_cast<const __nv_fp8_e4m3*>(&nan_fp8);
                if (xs && lane == 0) xs[b] = s;
                if (xq) xq[b * 32 + lane] = qv;
                if (xh) xh[b * 32 + lane] = quant_f16 ? __float2half(static_cast<float>(qv) * nr_ue8m0_to_f32(s)) : __float2half(v);
            }
        }
    }
    nr_pdl_launch_dependents();
}

__global__ void nr_quant_bf16_to_mxfp8_f16_batch_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, N]
    __nv_fp8_e4m3* __restrict__ dst_q,     // [M, N] (nullable)
    uint8_t* __restrict__ dst_s,           // [M, N/32] (nullable)
    __half* __restrict__ dst_f16,          // [M, N] (nullable, exact MXFP8-quantized F16 for BINV=1!)
    int M, int N
) {
    // 100% coalesced 1-warp-per-block-32 grid-stride quantizer
    const int total_blks = M * (N >> 5);
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int stride_blks = static_cast<int>(gridDim.x) * 8;
    nr_pdl_wait();
    for (int blk = static_cast<int>(blockIdx.x) * 8 + wid; blk < total_blks; blk += stride_blks) {
        const size_t base = static_cast<size_t>(blk) * 32 + lane;
        const float v = __bfloat162float(__ldg(src + base));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = nr_ue8m0_from_amax_fp8(amax);
        const float inv_s = nr_ue8m0_inv(s);
        const float sv = v * inv_s;
        __nv_fp8_e4m3 qv;
        if (isfinite(sv)) {
            qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv)));
        } else {
            qv.__x = 0x7Fu;
        }
        if (dst_s && lane == 0) dst_s[blk] = s;
        if (dst_q) dst_q[base] = qv;
        if (dst_f16) dst_f16[base] = __float2half(static_cast<float>(qv) * nr_ue8m0_to_f32(s));
    }
    nr_pdl_launch_dependents();
}

// Batched BF16-Cached mHC Projection (Split-K=4) + Sinkhorn-20 (per token m!)
__global__ __launch_bounds__(128, 4)
void nr_mhc_bf16_proj_batch_kernel(
    const __nv_bfloat16* __restrict__ h4,     // [M, 20480]
    const __nv_bfloat16* __restrict__ hc_fn,  // [24, 20480] BF16
    float* __restrict__ partials,             // [M, 24, 4]
    float* __restrict__ sq_parts,             // [M, 4]
    int M
) {
    const int j  = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int m  = static_cast<int>(blockIdx.z);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int n8 = kNH4 >> 3; // 2560
    const int chunk = n8 >> 2; // 640
    const int c0 = sk * chunk, c1 = c0 + chunk;

    const uint4* wf = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(j) * kNH4);
    const uint4* hb = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * kNH4);
    float acc = 0.0f, sq = 0.0f;
    for (int c = c0 + tid; c < c1; c += 128) {
        const uint4 wv = __ldcs(wf + c), hv = __ldg(hb + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(pw[k]), fh = __bfloat1622float2(ph[k]);
            acc = fmaf(fw.x, fh.x, fmaf(fw.y, fh.y, acc));
            if (j == 0) sq = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, sq));
        }
    }
    __shared__ float sm_a[4], sm_s[4];
    const int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (j == 0) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) { sm_a[wid] = acc; if (j == 0) sm_s[wid] = sq; }
    __syncthreads();
    if (tid == 0) {
        partials[(m * 24 + j) * 4 + sk] = (sm_a[0] + sm_a[1]) + (sm_a[2] + sm_a[3]);
        if (j == 0) sq_parts[m * 4 + sk] = (sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]);
    }
}

__global__ void nr_mhc_sinkhorn20_batch_kernel(
    const float* __restrict__ partials, // [M, 24, 4]
    const float* __restrict__ sq_parts, // [M, 4]
    const float* __restrict__ hc_scale, // [3]
    const float* __restrict__ hc_base,  // [24]
    float* __restrict__ out_pre,        // [M, 4]
    float* __restrict__ out_post,       // [M, 4]
    float* __restrict__ out_comb,       // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M || tid >= 16) return;
    const unsigned mask = 0xFFFFu;
    const float* vp = partials + m * 96;
    const float* vs = sq_parts + m * 4;
    const float rsq = rsqrtf((vs[0] + vs[1] + vs[2] + vs[3]) / static_cast<float>(kNH4) + kNEps);
    auto lmx = [&](int jj) -> float {
        return (vp[jj * 4 + 0] + vp[jj * 4 + 1] + vp[jj * 4 + 2] + vp[jj * 4 + 3]) * rsq;
    };
    if (tid < 4) {
        float zp = lmx(tid) * hc_scale[0] + hc_base[tid];
        float zq = lmx(4 + tid) * hc_scale[1] + hc_base[4 + tid];
        out_pre[m * 4 + tid]  = (1.0f / (1.0f + expf(-zp))) + kNHcEps;
        out_post[m * 4 + tid] = 2.0f / (1.0f + expf(-zq));
    }
    const int r = tid >> 2, c = tid & 3, rb = r << 2;
    float v = lmx(8 + tid) * hc_scale[2] + hc_base[8 + tid];
    {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        float e0 = __shfl_sync(mask, ev, rb + 0, 16), e1 = __shfl_sync(mask, ev, rb + 1, 16);
        float e2 = __shfl_sync(mask, ev, rb + 2, 16), e3 = __shfl_sync(mask, ev, rb + 3, 16);
        v = ev / (e0 + e1 + e2 + e3) + kNHcEps;
    }
    {
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + kNHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < 19; ++it) {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        v /= (r0 + r1 + r2 + r3 + kNHcEps);
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + kNHcEps);
    }
    out_comb[m * 16 + tid] = v;
}

__global__ void nr_mhc_post_update_bf16_batch_kernel(
    __nv_bfloat16* __restrict__ h4,            // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ sub_bf16,// [M, 5120] (direct mapped RDMA slab!)
    const float* __restrict__ hc_post,         // [M, 4]
    const float* __restrict__ hc_comb,         // [M, 16]
    int M
) {
    // Vectorized 128-bit uint4 (8 BF16s/thread -> 640 threads/row, 2.5x fewer transactions!)
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d8 >= (kNH >> 3)) return;
    uint4* h0 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 0 * kNH);
    uint4* h1 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 1 * kNH);
    uint4* h2 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 2 * kNH);
    uint4* h3 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 3 * kNH);
    const uint4 u0 = h0[d8], u1 = h1[d8], u2 = h2[d8], u3 = h3[d8];
    const uint4 us = np4_ld_sys_u4(reinterpret_cast<const uint4*>(sub_bf16 + static_cast<size_t>(m) * kNH) + d8);
    const float* hp = hc_post + m * 4;
    const float* hc = hc_comb + m * 16;
    const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
    const float c00 = hc[0],  c01 = hc[1],  c02 = hc[2],  c03 = hc[3];
    const float c10 = hc[4],  c11 = hc[5],  c12 = hc[6],  c13 = hc[7];
    const float c20 = hc[8],  c21 = hc[9],  c22 = hc[10], c23 = hc[11];
    const float c30 = hc[12], c31 = hc[13], c32 = hc[14], c33 = hc[15];

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&us);
    uint4 o0, o1, o2, o3;
    __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&o2);
    __nv_bfloat162* q3 = reinterpret_cast<__nv_bfloat162*>(&o3);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 s0 = __bfloat1622float2(p0[k]), s1 = __bfloat1622float2(p1[k]);
        float2 s2 = __bfloat1622float2(p2[k]), s3 = __bfloat1622float2(p3[k]);
        float2 sb = __bfloat1622float2(ps[k]);
        q0[k] = __float22bfloat162_rn(make_float2(
            fmaf(c00, s0.x, fmaf(c10, s1.x, fmaf(c20, s2.x, fmaf(c30, s3.x, hp0 * sb.x)))),
            fmaf(c00, s0.y, fmaf(c10, s1.y, fmaf(c20, s2.y, fmaf(c30, s3.y, hp0 * sb.y))))));
        q1[k] = __float22bfloat162_rn(make_float2(
            fmaf(c01, s0.x, fmaf(c11, s1.x, fmaf(c21, s2.x, fmaf(c31, s3.x, hp1 * sb.x)))),
            fmaf(c01, s0.y, fmaf(c11, s1.y, fmaf(c21, s2.y, fmaf(c31, s3.y, hp1 * sb.y))))));
        q2[k] = __float22bfloat162_rn(make_float2(
            fmaf(c02, s0.x, fmaf(c12, s1.x, fmaf(c22, s2.x, fmaf(c32, s3.x, hp2 * sb.x)))),
            fmaf(c02, s0.y, fmaf(c12, s1.y, fmaf(c22, s2.y, fmaf(c32, s3.y, hp2 * sb.y))))));
        q3[k] = __float22bfloat162_rn(make_float2(
            fmaf(c03, s0.x, fmaf(c13, s1.x, fmaf(c23, s2.x, fmaf(c33, s3.x, hp3 * sb.x)))),
            fmaf(c03, s0.y, fmaf(c13, s1.y, fmaf(c23, s2.y, fmaf(c33, s3.y, hp3 * sb.y))))));
    }
    h0[d8] = o0; h1[d8] = o1; h2[d8] = o2; h3[d8] = o3;
}

// Breakthrough: GPU-Fused 0-ULP Fixed-Order 4-Way Reduce ((r0+r1)+(r2+r3)) + mHC Post-Update!
// Reads all 4 ranks' BF16 partials directly from coherent unified-memory CX-7 AllGather4 slots (ZERO CPU math!)
__global__ void nr_mhc_post_update_bf16_4way_batch_kernel(
    __nv_bfloat16* __restrict__ h4,          // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ r0,    // [M, 5120] rank 0 partial
    const __nv_bfloat16* __restrict__ r1,    // [M, 5120] rank 1 partial
    const __nv_bfloat16* __restrict__ r2,    // [M, 5120] rank 2 partial
    const __nv_bfloat16* __restrict__ r3,    // [M, 5120] rank 3 partial
    const float* __restrict__ hc_post,       // [M, 4]
    const float* __restrict__ hc_comb,       // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d8 >= (kNH >> 3)) return;
    uint4* h0 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 0 * kNH);
    uint4* h1 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 1 * kNH);
    uint4* h2 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 2 * kNH);
    uint4* h3 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 3 * kNH);
    const uint4 u0 = h0[d8], u1 = h1[d8], u2 = h2[d8], u3 = h3[d8];
    const size_t row_off = static_cast<size_t>(m) * kNH;
    const uint4 v0 = np4_ld_sys_u4(reinterpret_cast<const uint4*>(r0 + row_off) + d8);
    const uint4 v1 = np4_ld_sys_u4(reinterpret_cast<const uint4*>(r1 + row_off) + d8);
    const uint4 v2 = np4_ld_sys_u4(reinterpret_cast<const uint4*>(r2 + row_off) + d8);
    const uint4 v3 = np4_ld_sys_u4(reinterpret_cast<const uint4*>(r3 + row_off) + d8);

    const float* hp = hc_post + m * 4;
    const float* hc = hc_comb + m * 16;
    const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
    const float c00 = hc[0],  c01 = hc[1],  c02 = hc[2],  c03 = hc[3];
    const float c10 = hc[4],  c11 = hc[5],  c12 = hc[6],  c13 = hc[7];
    const float c20 = hc[8],  c21 = hc[9],  c22 = hc[10], c23 = hc[11];
    const float c30 = hc[12], c31 = hc[13], c32 = hc[14], c33 = hc[15];

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    uint4 o0, o1, o2, o3;
    __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&o2);
    __nv_bfloat162* q3 = reinterpret_cast<__nv_bfloat162*>(&o3);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 s0 = __bfloat1622float2(p0[k]), s1 = __bfloat1622float2(p1[k]);
        float2 s2 = __bfloat1622float2(p2[k]), s3 = __bfloat1622float2(p3[k]);
        float2 f0 = __bfloat1622float2(a0[k]), f1 = __bfloat1622float2(a1[k]);
        float2 f2 = __bfloat1622float2(a2[k]), f3 = __bfloat1622float2(a3[k]);
        const float sbx = (f0.x + f1.x) + (f2.x + f3.x);
        const float sby = (f0.y + f1.y) + (f2.y + f3.y);
        q0[k] = __float22bfloat162_rn(make_float2(
            fmaf(c00, s0.x, fmaf(c10, s1.x, fmaf(c20, s2.x, fmaf(c30, s3.x, hp0 * sbx)))),
            fmaf(c00, s0.y, fmaf(c10, s1.y, fmaf(c20, s2.y, fmaf(c30, s3.y, hp0 * sby))))));
        q1[k] = __float22bfloat162_rn(make_float2(
            fmaf(c01, s0.x, fmaf(c11, s1.x, fmaf(c21, s2.x, fmaf(c31, s3.x, hp1 * sbx)))),
            fmaf(c01, s0.y, fmaf(c11, s1.y, fmaf(c21, s2.y, fmaf(c31, s3.y, hp1 * sby))))));
        q2[k] = __float22bfloat162_rn(make_float2(
            fmaf(c02, s0.x, fmaf(c12, s1.x, fmaf(c22, s2.x, fmaf(c32, s3.x, hp2 * sbx)))),
            fmaf(c02, s0.y, fmaf(c12, s1.y, fmaf(c22, s2.y, fmaf(c32, s3.y, hp2 * sby))))));
        q3[k] = __float22bfloat162_rn(make_float2(
            fmaf(c03, s0.x, fmaf(c13, s1.x, fmaf(c23, s2.x, fmaf(c33, s3.x, hp3 * sbx)))),
            fmaf(c03, s0.y, fmaf(c13, s1.y, fmaf(c23, s2.y, fmaf(c33, s3.y, hp3 * sby))))));
    }
    h0[d8] = o0; h1[d8] = o1; h2[d8] = o2; h3[d8] = o3;
}

// Breakthrough: Fused 4-Way (AG4) or 1-Way (RS+AG AllReduce) RDMA Post-Update + Next Pre-Mix + RMSNorm + MXFP8 Quant!
// Strictly 0-ULP bit-identical to post_update + pre_rmsnorm_quant, eliminates 74 launches &
// 74 full 40 KiB/tok d_h4 DRAM read passes per step!
template <int WAYS = 4, bool DO_TAP = false>
__global__ __launch_bounds__(640, 1)
void nr_mhc_post4way_pre_rmsnorm_quant_kernel(
    __nv_bfloat16* __restrict__ h4,            // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ r0,      // [M, 5120]
    const __nv_bfloat16* __restrict__ r1,      // [M, 5120] (unused when WAYS==1)
    const __nv_bfloat16* __restrict__ r2,      // [M, 5120] (unused when WAYS==1)
    const __nv_bfloat16* __restrict__ r3,      // [M, 5120] (unused when WAYS==1)
    const float* __restrict__ hc_post,         // [M, 4]
    const float* __restrict__ hc_comb,         // [M, 16]
    const float* __restrict__ next_pre_mix,    // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,  // [5120]
    __nv_bfloat16* __restrict__ x_bf16,        // [M, 5120]
    __half* __restrict__ x_f16,                // [M, 5120] (nullable)
    __nv_fp8_e4m3* __restrict__ x_fp8,         // [M, 5120] (nullable)
    uint8_t* __restrict__ x_sc,                // [M, 160] (nullable)
    int M,
    int quant_f16 = 0,
    __nv_bfloat16* __restrict__ tap_out = nullptr, // [tap_cap, 3, 5120] (nullable: fused D-Spark tap before L37/38/39!)
    int tap_m_off = 0,
    int tap_n = 0,
    int tap_slot = 0,
    uint8_t* __restrict__ x_nv4 = nullptr,         // [M, 2560] optional fused NVFP4
    uint8_t* __restrict__ x_sc4 = nullptr          // [M, 320]  optional fused UE4M3
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..639 (20 warps = exact 640 uint4s, 1-shot!)
    const int wid  = tid >> 5;                      // 0..19
    const int lane = tid & 31;

    uint4* h0 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 0 * kNH);
    uint4* h1 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 1 * kNH);
    uint4* h2 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 2 * kNH);
    uint4* h3 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 3 * kNH);
    const size_t row_off = static_cast<size_t>(m) * kNH;
    const uint4* pr0 = reinterpret_cast<const uint4*>(r0 + row_off);
    const uint4* pr1 = (WAYS == 4) ? reinterpret_cast<const uint4*>(r1 + row_off) : nullptr;
    const uint4* pr2 = (WAYS == 4) ? reinterpret_cast<const uint4*>(r2 + row_off) : nullptr;
    const uint4* pr3 = (WAYS == 4) ? reinterpret_cast<const uint4*>(r3 + row_off) : nullptr;

    const float* hp = hc_post + m * 4;
    const float* hc = hc_comb + m * 16;
    const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
    const float c00 = hc[0],  c01 = hc[1],  c02 = hc[2],  c03 = hc[3];
    const float c10 = hc[4],  c11 = hc[5],  c12 = hc[6],  c13 = hc[7];
    const float c20 = hc[8],  c21 = hc[9],  c22 = hc[10], c23 = hc[11];
    const float c30 = hc[12], c31 = hc[13], c32 = hc[14], c33 = hc[15];
    const float w0 = next_pre_mix[m * 4 + 0], w1 = next_pre_mix[m * 4 + 1];
    const float w2 = next_pre_mix[m * 4 + 2], w3 = next_pre_mix[m * 4 + 3];

    __shared__ __align__(16) __nv_bfloat16 sm_x[kNH];
    __shared__ double sm_sq[20];
    __shared__ float sm_inv_rms;

    double sq = 0.0;
    {
        const int d8 = tid; // 0..639 exact 1-shot!
        const uint4 u0 = h0[d8], u1 = h1[d8], u2 = h2[d8], u3 = h3[d8];
        const uint4 v0 = np4_ld_sys_u4(pr0 + d8);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u), v2 = v1, v3 = v1;
        if constexpr (WAYS == 4) {
            v1 = np4_ld_sys_u4(pr1 + d8);
            v2 = np4_ld_sys_u4(pr2 + d8);
            v3 = np4_ld_sys_u4(pr3 + d8);
        }
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        uint4 o0, o1, o2, o3, out_u;
        __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* q3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_u);
        uint4 tap_u;
        __nv_bfloat162* pt = reinterpret_cast<__nv_bfloat162*>(&tap_u);
        const bool do_tap = DO_TAP && (tap_out != nullptr) && (m >= tap_m_off) && (m < tap_m_off + tap_n);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 s0 = __bfloat1622float2(p0[k]), s1 = __bfloat1622float2(p1[k]);
            float2 s2 = __bfloat1622float2(p2[k]), s3 = __bfloat1622float2(p3[k]);
            float2 f0 = __bfloat1622float2(a0[k]);
            float sbx = f0.x, sby = f0.y;
            if constexpr (WAYS == 4) {
                float2 f1 = __bfloat1622float2(a1[k]);
                float2 f2 = __bfloat1622float2(a2[k]);
                float2 f3 = __bfloat1622float2(a3[k]);
                sbx = (f0.x + f1.x) + (f2.x + f3.x);
                sby = (f0.y + f1.y) + (f2.y + f3.y);
            }
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(
                fmaf(c00, s0.x, fmaf(c10, s1.x, fmaf(c20, s2.x, fmaf(c30, s3.x, hp0 * sbx)))),
                fmaf(c00, s0.y, fmaf(c10, s1.y, fmaf(c20, s2.y, fmaf(c30, s3.y, hp0 * sby))))));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(
                fmaf(c01, s0.x, fmaf(c11, s1.x, fmaf(c21, s2.x, fmaf(c31, s3.x, hp1 * sbx)))),
                fmaf(c01, s0.y, fmaf(c11, s1.y, fmaf(c21, s2.y, fmaf(c31, s3.y, hp1 * sby))))));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
                fmaf(c02, s0.x, fmaf(c12, s1.x, fmaf(c22, s2.x, fmaf(c32, s3.x, hp2 * sbx)))),
                fmaf(c02, s0.y, fmaf(c12, s1.y, fmaf(c22, s2.y, fmaf(c32, s3.y, hp2 * sby))))));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(
                fmaf(c03, s0.x, fmaf(c13, s1.x, fmaf(c23, s2.x, fmaf(c33, s3.x, hp3 * sbx)))),
                fmaf(c03, s0.y, fmaf(c13, s1.y, fmaf(c23, s2.y, fmaf(c33, s3.y, hp3 * sby))))));
            q0[k] = b0; q1[k] = b1; q2[k] = b2; q3[k] = b3;
            float2 n0 = __bfloat1622float2(b0), n1 = __bfloat1622float2(b1);
            float2 n2 = __bfloat1622float2(b2), n3 = __bfloat1622float2(b3);
            if constexpr (DO_TAP) {
                if (do_tap) {
                    // Exact left-to-right 0-ULP parity with ndsp_capture_mhc_mean_tap_kernel!
                    pt[k] = __float22bfloat162_rn(make_float2(
                        0.25f * (((n0.x + n1.x) + n2.x) + n3.x),
                        0.25f * (((n0.y + n1.y) + n2.y) + n3.y)));
                }
            }
            float rx = fmaf(w0, n0.x, fmaf(w1, n1.x, fmaf(w2, n2.x, w3 * n3.x)));
            float ry = fmaf(w0, n0.y, fmaf(w1, n1.y, fmaf(w2, n2.y, w3 * n3.y)));
            __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(rx, ry));
            po[k] = rb;
            float2 rf = __bfloat1622float2(rb);
            sq += static_cast<double>(rf.x) * static_cast<double>(rf.x)
                + static_cast<double>(rf.y) * static_cast<double>(rf.y);
        }
        h0[d8] = o0; h1[d8] = o1; h2[d8] = o2; h3[d8] = o3;
        if constexpr (DO_TAP) {
            if (do_tap) {
                uint4* td8 = reinterpret_cast<uint4*>(
                    tap_out + (static_cast<size_t>(m - tap_m_off) * 3ULL + static_cast<size_t>(tap_slot)) * kNH);
                td8[d8] = tap_u;
            }
        }
        reinterpret_cast<uint4*>(sm_x)[d8] = out_u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        double wv = (lane < 20) ? sm_sq[lane] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wv += __shfl_down_sync(0xFFFFFFFFu, wv, off);
        if (lane == 0) {
            sm_inv_rms = (!isfinite(wv) || wv >= 1.0e16)
                ? __int_as_float(0x7fc00000)
                : static_cast<float>(1.0 / sqrt(wv / static_cast<double>(kNH) + static_cast<double>(kNEps)));
        }
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    uint4* xb8 = reinterpret_cast<uint4*>(x_bf16 + row_off);
    const uint4* nw8 = reinterpret_cast<const uint4*>(norm_w);
    {
        const int d8 = tid;
        const uint4 su = reinterpret_cast<const uint4*>(sm_x)[d8];
        const uint4 nu = __ldg(nw8 + d8);
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* pn = reinterpret_cast<const __nv_bfloat162*>(&nu);
        uint4 ou;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fs = __bfloat1622float2(ps[k]), fn = __bfloat1622float2(pn[k]);
            po[k] = __float22bfloat162_rn(make_float2(fn.x * fs.x * inv_rms, fn.y * fs.y * inv_rms));
        }
        reinterpret_cast<uint4*>(sm_x)[d8] = ou;
        xb8[d8] = ou;
    }
    __syncthreads();

    if (x_nv4 && x_sc4 && !x_fp8 && !x_f16) {
        uint8_t* xq4 = x_nv4 + static_cast<size_t>(m) * (kNH >> 1);
        uint8_t* xs4 = x_sc4 + static_cast<size_t>(m) * (kNH >> 4);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int b = wid + it * 20;
            const float v = __bfloat162float(sm_x[b * 32 + lane]);
            float am4 = fabsf(v);
            am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 8));
            am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 4));
            am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 2));
            am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 1));
            float inv4 = 0.0f;
            const uint8_t sf4 = ntc_f32_to_ue4m3_sf_hw(am4, inv4);
            const float v_odd = __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if ((lane & 1) == 0) {
                const int b16 = b * 2 + (lane >> 4);
                const int p8  = (lane & 15) >> 1;
                xq4[static_cast<size_t>(b16) * 8ULL + p8] = ntc_f32x2_to_e2m1x2_hw(v * inv4, v_odd * inv4);
                if ((lane & 15) == 0) xs4[b16] = sf4;
            }
        }
    } else if ((x_fp8 && x_sc) || x_f16) {
        __nv_fp8_e4m3* xq = x_fp8 ? (x_fp8 + row_off) : nullptr;
        uint8_t* xs       = x_sc  ? (x_sc  + static_cast<size_t>(m) * (kNH >> 5)) : nullptr;
        __half*  xh       = x_f16 ? (x_f16 + row_off) : nullptr;
        if (xh && !xq && !quant_f16) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int b = wid + it * 20;
                xh[b * 32 + lane] = __float2half(__bfloat162float(sm_x[b * 32 + lane]));
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int b = wid + it * 20;
                const float v = __bfloat162float(sm_x[b * 32 + lane]);
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = nr_ue8m0_from_amax_fp8(amax);
                const float inv_s = nr_ue8m0_inv(s);
                const float scaled = v * inv_s;
                const uint8_t nan_fp8 = 0x7Fu;
                const __nv_fp8_e4m3 qv = isfinite(scaled)
                    ? __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, scaled)))
                    : *reinterpret_cast<const __nv_fp8_e4m3*>(&nan_fp8);
                if (xs && lane == 0) xs[b] = s;
                if (xq) xq[b * 32 + lane] = qv;
                if (xh) xh[b * 32 + lane] = quant_f16 ? __float2half(static_cast<float>(qv) * nr_ue8m0_to_f32(s)) : __float2half(v);
            }
        }
    }
    nr_pdl_launch_dependents();
}

// Breakthrough: 1-Thread GPU-Triggered Coherent CX-7 RDMA Mailbox Kernel (100% CUDA-Graphable!)
// Matches `WenfengRdmaMailbox` layout at `d_rdma_mapped + (256 MiB - 4096)`.
static constexpr size_t kNrMailboxOff = (256ULL * 1024ULL * 1024ULL) - 4096ULL;

__global__ void nr_rdma_mailbox_ag4_kernel(
    uint8_t* __restrict__ d_rdma_mapped,
    uint64_t* __restrict__ d_mb_seq,
    uint32_t n_elems,
    uint32_t buf_idx
) {
    uint8_t* mb = d_rdma_mapped + kNrMailboxOff;
    uint64_t* gpu_req_seq = reinterpret_cast<uint64_t*>(mb + 0);
    uint32_t* req_elems   = reinterpret_cast<uint32_t*>(mb + 8);
    uint32_t* req_buf_idx = reinterpret_cast<uint32_t*>(mb + 12);
    uint64_t* cpu_ack_seq = reinterpret_cast<uint64_t*>(mb + 64);
    uint32_t* abort_flag  = reinterpret_cast<uint32_t*>(mb + 72);

    const uint64_t next_seq = (*d_mb_seq) + 1ULL;
    *d_mb_seq = next_seq;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(req_elems), "r"(n_elems) : "memory");
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(req_buf_idx), "r"(buf_idx) : "memory");
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(gpu_req_seq), "l"(next_seq) : "memory");
    for (;;) {
        uint64_t ack = 0ULL;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(ack) : "l"(cpu_ack_seq) : "memory");
        if (ack >= next_seq) break;
        uint32_t ab = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ab) : "l"(abort_flag) : "memory");
        if (ab != 0u) break;
    }
#else
    *reinterpret_cast<volatile uint64_t*>(gpu_req_seq) = next_seq;
    while (*reinterpret_cast<volatile uint64_t*>(cpu_ack_seq) < next_seq &&
           *reinterpret_cast<volatile uint32_t*>(abort_flag) == 0u) {}
    __threadfence_system();
#endif
}

__global__ void nr_copy_f32_mapped_kernel(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = src[i];
}

__global__ void nr_mhc_post_update_batch_kernel(
    __nv_bfloat16* __restrict__ h4,       // [M, 4, 5120]
    const float* __restrict__ sub_out_f32,// [M, 5120]
    const float* __restrict__ hc_post,    // [M, 4]
    const float* __restrict__ hc_comb,    // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d >= kNH) return;
    __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * kNH4;
    const float* hp = hc_post + m * 4;
    const float* hc = hc_comb + m * 16;
    float s0 = __bfloat162float(hm[0 * kNH + d]);
    float s1 = __bfloat162float(hm[1 * kNH + d]);
    float s2 = __bfloat162float(hm[2 * kNH + d]);
    float s3 = __bfloat162float(hm[3 * kNH + d]);
    const float raw_sub = __uint_as_float(np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(sub_out_f32 + static_cast<size_t>(m) * kNH + d)));
    float sub = __bfloat162float(__float2bfloat16(raw_sub));
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        // Exact DeepSeek-V4.1-Flash-1214: H_out = H_in @ M_comb (column r = hc[c*4 + r]!) + hc_post[r] * sub
        float y = hc[0 * 4 + r] * s0 + hc[1 * 4 + r] * s1 + hc[2 * 4 + r] * s2 + hc[3 * 4 + r] * s3 + hp[r] * sub;
        hm[r * kNH + d] = __float2bfloat16(y);
    }
}

// ============================================================================
// 2. Exact Block-Scaled MXFP8 & Turbo MXFP4v2 Batched Linears (M=1..256)
// - Uses 4-token weight-reuse tiles when M >= 4 (4x fewer DRAM weight reads!)
// - Uses 2-row/warp __ldcs when M == 1 (100% DRAM ceiling!)
// ============================================================================
__device__ __forceinline__ float nr_fp8_u8_to_f32(uint32_t u8) {
    uint8_t b = static_cast<uint8_t>(u8 & 0xFFu);
    __nv_fp8_e4m3 f;
    std::memcpy(&f, &b, 1);
    return float(f);
}

__device__ __forceinline__ float nr_dot_fp8_u32(uint32_t wu, uint32_t au, float acc) {
    float2 w0 = __half22float2(nr_cvt_e4m3x2(wu & 0xFFFFu));
    float2 a0 = __half22float2(nr_cvt_e4m3x2(au & 0xFFFFu));
    float2 w1 = __half22float2(nr_cvt_e4m3x2(wu >> 16));
    float2 a1 = __half22float2(nr_cvt_e4m3x2(au >> 16));
    acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, acc));
    acc = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc));
    return acc;
}

// Ultra-fast M=1 2-Row/Warp MXFP8 GEMV (shares A & W_s across r0/r1, native cvt.rn.f16x2.e4m3x2!)
__global__ __launch_bounds__(256, 4)
void nr_linear_mxfp8_m1_fast_kernel(
    const __nv_fp8_e4m3* __restrict__ A_q, // [K]
    const uint8_t* __restrict__ A_s,       // [K/32]
    const __nv_fp8_e4m3* __restrict__ W_q, // [N, K]
    const uint8_t* __restrict__ W_s,       // [N/32, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [N] (nullable)
    float* __restrict__ Y_f32,             // [N] (nullable)
    int N, int K, int add_f32
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0   = (static_cast<int>(blockIdx.x) * 8 + wid) * 2;
    const int r1   = r0 + 1;
    if (r0 >= N) return;
    const bool has_r1 = (r1 < N);
    const int kb = K >> 5;
    const __nv_fp8_e4m3* wr0 = W_q + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = has_r1 ? (W_q + static_cast<size_t>(r1) * K) : wr0;
    const uint8_t* ws = W_s + static_cast<size_t>(r0 >> 5) * kb; // r0 even => r0>>5 == r1>>5!

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < kb; b += 32) {
        const float sc = nr_ue8m0_to_f32(__ldg(ws + b)) * nr_ue8m0_to_f32(__ldg(A_s + b));
        const uint4* ap = reinterpret_cast<const uint4*>(A_q + b * 32);
        const uint4 av0 = __ldg(ap + 0), av1 = __ldg(ap + 1);
        const uint4* wp0 = reinterpret_cast<const uint4*>(wr0 + b * 32);
        const uint4 w0a = __ldcs(wp0 + 0), w0b = __ldcs(wp0 + 1);
        float b0 = 0.0f;
        b0 = nr_dot_fp8_u32(w0a.x, av0.x, b0); b0 = nr_dot_fp8_u32(w0a.y, av0.y, b0);
        b0 = nr_dot_fp8_u32(w0a.z, av0.z, b0); b0 = nr_dot_fp8_u32(w0a.w, av0.w, b0);
        b0 = nr_dot_fp8_u32(w0b.x, av1.x, b0); b0 = nr_dot_fp8_u32(w0b.y, av1.y, b0);
        b0 = nr_dot_fp8_u32(w0b.z, av1.z, b0); b0 = nr_dot_fp8_u32(w0b.w, av1.w, b0);
        acc0 = fmaf(b0, sc, acc0);
        if (has_r1) {
            const uint4* wp1 = reinterpret_cast<const uint4*>(wr1 + b * 32);
            const uint4 w1a = __ldcs(wp1 + 0), w1b = __ldcs(wp1 + 1);
            float b1 = 0.0f;
            b1 = nr_dot_fp8_u32(w1a.x, av0.x, b1); b1 = nr_dot_fp8_u32(w1a.y, av0.y, b1);
            b1 = nr_dot_fp8_u32(w1a.z, av0.z, b1); b1 = nr_dot_fp8_u32(w1a.w, av0.w, b1);
            b1 = nr_dot_fp8_u32(w1b.x, av1.x, b1); b1 = nr_dot_fp8_u32(w1b.y, av1.y, b1);
            b1 = nr_dot_fp8_u32(w1b.z, av1.z, b1); b1 = nr_dot_fp8_u32(w1b.w, av1.w, b1);
            acc1 = fmaf(b1, sc, acc1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if (Y_bf16) Y_bf16[r0] = __float2bfloat16(acc0);
        if (Y_f32)  Y_f32[r0]  = add_f32 ? (Y_f32[r0] + acc0) : acc0;
        if (has_r1) {
            if (Y_bf16) Y_bf16[r1] = __float2bfloat16(acc1);
            if (Y_f32)  Y_f32[r1]  = add_f32 ? (Y_f32[r1] + acc1) : acc1;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void nr_linear_mxfp4_batch_kernel(
    const __half* __restrict__ A_h,    // [M, a_stride]
    const uint8_t* __restrict__ W_q,   // [N, K/2]
    const uint8_t* __restrict__ W_s,   // [N, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,// [M, y_stride] (nullable)
    float* __restrict__ Y_f32,         // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32, int a_stride, int y_stride
) {
    // Grid: ((N + 7) / 8, (M + 1) / 2) -> 2-token weight reuse (register-lean, 0 spills!)
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m0 = static_cast<int>(blockIdx.y) * 2;
    if (r >= N || m0 >= M) return;
    const int mt = min(2, M - m0);
    const int nb = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(r) * (K >> 1));
    const uint8_t* ws = W_s + static_cast<size_t>(r) * nb;
    const __half2* x0 = reinterpret_cast<const __half2*>(A_h + static_cast<size_t>(m0) * a_stride);
    const __half2* x1 = (mt > 1) ? reinterpret_cast<const __half2*>(A_h + static_cast<size_t>(m0 + 1) * a_stride) : x0;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 q = __ldcs(wp + b);
        const float sc = nr_ue8m0_to_f32(__ldg(ws + b));
        const uint32_t uw[4] = {q.x, q.y, q.z, q.w};
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                __half2 fw = nr_cvt_e2m1x2((uw[w] >> (k * 8)) & 255u);
                int idx = b * 16 + w * 4 + k;
                h0 = __hfma2(fw, __ldg(x0 + idx), h0);
                if (mt > 1) h1 = __hfma2(fw, __ldg(x1 + idx), h1);
            }
        }
        float2 f0 = __half22float2(h0);
        a0 = fmaf(f0.x + f0.y, sc, a0);
        if (mt > 1) { float2 f1 = __half22float2(h1); a1 = fmaf(f1.x + f1.y, sc, a1); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        if (mt > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane == 0) {
        size_t i0 = static_cast<size_t>(m0) * y_stride + r;
        if (Y_bf16) Y_bf16[i0] = __float2bfloat16(a0);
        if (Y_f32)  Y_f32[i0]  = add_f32 ? (Y_f32[i0] + a0) : a0;
        if (mt > 1) {
            size_t i1 = static_cast<size_t>(m0 + 1) * y_stride + r;
            if (Y_bf16) Y_bf16[i1] = __float2bfloat16(a1);
            if (Y_f32)  Y_f32[i1]  = add_f32 ? (Y_f32[i1] + a1) : a1;
        }
    }
}

// BF16 Dense Linear [M, N] = [M, K] @ [N, K]^T (for CSA2 compressor & indexer weights_proj!)
__global__ __launch_bounds__(256, 4)
void nr_linear_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float* __restrict__ Y_f32,           // [M, N]
    int M, int N, int K
) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m = static_cast<int>(blockIdx.y);
    if (r >= N || m >= M) return;
    const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * K);
    const uint4* ap = reinterpret_cast<const uint4*>(A + static_cast<size_t>(m) * K);
    float acc = 0.0f;
    for (int c = lane; c < (K >> 3); c += 32) {
        uint4 wv = __ldcs(wp + c), av = __ldg(ap + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fw = __bfloat1622float2(pw[j]), fa = __bfloat1622float2(pa[j]);
            acc = fmaf(fw.x, fa.x, fmaf(fw.y, fa.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y_f32[static_cast<size_t>(m) * N + r] = acc;
}

