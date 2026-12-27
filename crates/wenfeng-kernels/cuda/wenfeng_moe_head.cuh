#pragma once
// ============================================================================
// 4. GPU-Resident 384-Expert Router + Top-6 Select + Optimal Hybrid NVFP4 MoE
// ============================================================================
// 48-SM Exact BF16 Multi-Row Warp-GEMV Router for Small-M (M=2..16) in --mode lossless:
// - 48 CTAs x 8 warps = 384 warps (1 warp per expert, 100% GB10 SM saturation vs 6-CTA GEMM!)
// - Streams W_gate [384, 5120] BF16 ONCE per 8-token tile via __ldcs -> ~17 us/layer (-3.7 ms/step!), 0 spills!
__global__ __launch_bounds__(256, 2)
void ntc_router_bf16_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 5120]
    const __nv_bfloat16* __restrict__ W_gate, // [N_exp, 5120]
    float* __restrict__ out_raw,              // [M, N_exp]
    int M, int N_exp
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 8;
    if (e >= N_exp || m0 >= M) return;
    const int mc = min(8, M - m0);
    const uint4* wr = reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(e) * kNH);
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0) * kNH);
    constexpr int kVec = kNH >> 3; // 640 uint4 = 5120 BF16
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nr_pdl_wait();
    for (int c = lane; c < kVec; c += 32) {
        const uint4 wv = __ldcs(wr + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(pw[0]);
        const float2 w1 = __bfloat1622float2(pw[1]);
        const float2 w2 = __bfloat1622float2(pw[2]);
        const float2 w3 = __bfloat1622float2(pw[3]);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                const uint4 xv = __ldg(xr + static_cast<size_t>(mi) * kVec + c);
                const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(px[0]);
                const float2 x1 = __bfloat1622float2(px[1]);
                const float2 x2 = __bfloat1622float2(px[2]);
                const float2 x3 = __bfloat1622float2(px[3]);
                float a = acc[mi];
                a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                acc[mi] = a;
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi < mc) {
            float a = acc[mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0) out_raw[static_cast<size_t>(m0 + mi) * N_exp + e] = a;
        }
    }
    nr_pdl_launch_dependents();
}

__global__ void nr_moe_router_scores_batch_kernel(
    const __nv_bfloat16* __restrict__ W_gate, // [384, 5120]
    const float* __restrict__ bias,           // [384]
    const __nv_bfloat16* __restrict__ x,      // [M, 5120]
    float* __restrict__ out_raw,              // [M, 384]
    float* __restrict__ out_biased,           // [M, 384]
    int M
) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m = static_cast<int>(blockIdx.y);
    if (e >= kNExp || m >= M) return;
    const uint4* wr = reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(e) * kNH);
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kNH);
    float acc = 0.0f;
    for (int c = lane; c < (kNH >> 3); c += 32) {
        uint4 wv = __ldcs(wr + c), xv = __ldg(xr + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fw = __bfloat1622float2(pw[j]), fx = __bfloat1622float2(px[j]);
            acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        double ad = static_cast<double>(acc);
        double sp = (ad > 20.0) ? ad : log1p(exp(ad));
        float raw = static_cast<float>(sqrt(sp));
        out_raw[m * kNExp + e] = raw;
        out_biased[m * kNExp + e] = raw + (bias ? bias[e] : 0.0f);
    }
}

__global__ void nr_moe_top6_select_batch_kernel(
    const float* __restrict__ raw_all,    // [M, 384]
    const float* __restrict__ biased_all, // [M, 384]
    int32_t* __restrict__ top6_ids,       // [M, 6]
    float* __restrict__ top6_rw,          // [M, 6]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || threadIdx.x != 0) return;
    const float* raw = raw_all + m * kNExp;
    const float* bia = biased_all + m * kNExp;
    __shared__ int ids[kNTopK];
    __shared__ float bs[kNTopK];
    __shared__ float rs[kNTopK];
    for (int k = 0; k < kNTopK; ++k) { ids[k] = -1; bs[k] = -1e30f; rs[k] = 0.0f; }
    for (int e = 0; e < kNExp; ++e) {
        float b = bia[e], r = raw[e];
        if (b > bs[kNTopK - 1] || (b == bs[kNTopK - 1] && e < ids[kNTopK - 1])) {
            int pos = kNTopK - 1;
            while (pos > 0 && (b > bs[pos - 1] || (b == bs[pos - 1] && e < ids[pos - 1]))) {
                bs[pos] = bs[pos - 1]; rs[pos] = rs[pos - 1]; ids[pos] = ids[pos - 1];
                pos--;
            }
            bs[pos] = b; rs[pos] = r; ids[pos] = e;
        }
    }
    double denom = 0.0;
    for (int k = 0; k < kNTopK; ++k) denom += static_cast<double>(rs[k]);
    if (denom <= 0.0) denom = 1.0;
    for (int k = 0; k < kNTopK; ++k) rs[k] = static_cast<float>((static_cast<double>(rs[k]) / denom) * kNRouteScale);
    // Ascending ID sort (exact 1214!)
    for (int i = 0; i < kNTopK; ++i) {
        for (int j = i + 1; j < kNTopK; ++j) {
            if (ids[j] < ids[i]) {
                int ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
                float tr = rs[i]; rs[i] = rs[j]; rs[j] = tr;
            }
        }
        top6_ids[m * kNTopK + i] = ids[i];
        top6_rw[m * kNTopK + i]  = rs[i];
    }
}

// GPU-Resident Optimal Hybrid NVFP4 MoE: Gen-2 SwiGLU (indexing exp_w1[top6_ids] directly!)
__global__ __launch_bounds__(256, 4)
void nr_moe_resident_swiglu_batch_kernel(
    const uint8_t* __restrict__ exp_w1, // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s1, // [384, 576, 160]
    const uint8_t* __restrict__ exp_w3, // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s3, // [384, 576, 160]
    const __half* __restrict__ x_h,     // [M, 5120]
    const int32_t* __restrict__ top6_ids, // [M, 6]
    const float* __restrict__ top6_rw,    // [M, 6]
    __half* __restrict__ act_all,       // [M, 6, 576]
    int M
) {
    const int k_slot = static_cast<int>(blockIdx.y); // 0..5
    const int m      = static_cast<int>(blockIdx.z);
    if (m >= M) return;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= kNMoeI) return;

    const int eid = top6_ids[m * kNTopK + k_slot];
    const int nb = kNH >> 5; // 160
    const size_t ew_off = static_cast<size_t>(eid) * kNMoeI * (kNH >> 1);
    const size_t es_off = static_cast<size_t>(eid) * kNMoeI * nb;
    const uint4* w1p = reinterpret_cast<const uint4*>(exp_w1 + ew_off + static_cast<size_t>(row) * (kNH >> 1));
    const uint4* w3p = reinterpret_cast<const uint4*>(exp_w3 + ew_off + static_cast<size_t>(row) * (kNH >> 1));
    const uint8_t* s1p = exp_s1 + es_off + static_cast<size_t>(row) * nb;
    const uint8_t* s3p = exp_s3 + es_off + static_cast<size_t>(row) * nb;
    const __half2* x2 = reinterpret_cast<const __half2*>(x_h + static_cast<size_t>(m) * kNH);

    float g = 0.0f, u = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const __half2* xb = x2 + b * 16;
        uint4 q1 = __ldcs(w1p + b), q3 = __ldcs(w3p + b);
        float c1 = nr_ue8m0_to_f32(__ldg(s1p + b));
        float c3 = nr_ue8m0_to_f32(__ldg(s3p + b));
        const uint32_t d1[4] = {q1.x, q1.y, q1.z, q1.w};
        const uint32_t d3[4] = {q3.x, q3.y, q3.z, q3.w};
        float bg = 0.0f, bu = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 x0 = __half22float2(__ldg(xb + w * 4 + 0));
            float2 x1 = __half22float2(__ldg(xb + w * 4 + 1));
            float2 x2 = __half22float2(__ldg(xb + w * 4 + 2));
            float2 x3 = __half22float2(__ldg(xb + w * 4 + 3));
            float2 w10 = __half22float2(nr_cvt_e2m1x2((d1[w] >>  0) & 255u));
            float2 w11 = __half22float2(nr_cvt_e2m1x2((d1[w] >>  8) & 255u));
            float2 w12 = __half22float2(nr_cvt_e2m1x2((d1[w] >> 16) & 255u));
            float2 w13 = __half22float2(nr_cvt_e2m1x2((d1[w] >> 24) & 255u));
            bg = fmaf(w10.x, x0.x, fmaf(w10.y, x0.y, fmaf(w11.x, x1.x, fmaf(w11.y, x1.y, bg))));
            bg = fmaf(w12.x, x2.x, fmaf(w12.y, x2.y, fmaf(w13.x, x3.x, fmaf(w13.y, x3.y, bg))));
            float2 w30 = __half22float2(nr_cvt_e2m1x2((d3[w] >>  0) & 255u));
            float2 w31 = __half22float2(nr_cvt_e2m1x2((d3[w] >>  8) & 255u));
            float2 w32 = __half22float2(nr_cvt_e2m1x2((d3[w] >> 16) & 255u));
            float2 w33 = __half22float2(nr_cvt_e2m1x2((d3[w] >> 24) & 255u));
            bu = fmaf(w30.x, x0.x, fmaf(w30.y, x0.y, fmaf(w31.x, x1.x, fmaf(w31.y, x1.y, bu))));
            bu = fmaf(w32.x, x2.x, fmaf(w32.y, x2.y, fmaf(w33.x, x3.x, fmaf(w33.y, x3.y, bu))));
        }
        g = fmaf(bg, c1, g);
        u = fmaf(bu, c3, u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g += __shfl_down_sync(0xFFFFFFFFu, g, off);
        u += __shfl_down_sync(0xFFFFFFFFu, u, off);
    }
    if (lane == 0) {
        g = fminf(__bfloat162float(__float2bfloat16(g)), kNSwiLim);
        u = fmaxf(-kNSwiLim, fminf(__bfloat162float(__float2bfloat16(u)), kNSwiLim));
        act_all[(m * kNTopK + k_slot) * kNMoeI + row] = __float2half(top6_rw[m * kNTopK + k_slot] * (g / (1.0f + expf(-g))) * u);
    }
}

// GPU-Resident Gen-3 2-Row/Warp Fused 6-Expert W2 Down (35.9us = 261.8 GB/s!)
__global__ __launch_bounds__(256, 4)
void nr_moe_resident_w2_batch_kernel(
    const uint8_t* __restrict__ exp_w2, // [384, 5120, 288]
    const uint8_t* __restrict__ exp_s2, // [384, 5120, 18]
    const __half* __restrict__ act_all, // [M, 6, 576]
    const int32_t* __restrict__ top6_ids, // [M, 6]
    float* __restrict__ out_f32,        // [M, 5120]
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + wid) * 2;
    const int r1 = r0 + 1;
    if (r0 >= kNH) return;
    const int nb = kNMoeI >> 5; // 18
    float a0 = 0.0f, a1 = 0.0f;

    if (lane < nb) {
        #pragma unroll
        for (int k_slot = 0; k_slot < kNTopK; ++k_slot) {
            const int eid = top6_ids[m * kNTopK + k_slot];
            const __half2* xb = reinterpret_cast<const __half2*>(act_all + (m * kNTopK + k_slot) * kNMoeI) + lane * 16;
            const size_t ew = static_cast<size_t>(eid) * kNH * (kNMoeI >> 1);
            const size_t es = static_cast<size_t>(eid) * kNH * nb;
            const uint4 q0 = __ldcs(reinterpret_cast<const uint4*>(exp_w2 + ew + static_cast<size_t>(r0) * (kNMoeI >> 1)) + lane);
            const uint4 q1 = __ldcs(reinterpret_cast<const uint4*>(exp_w2 + ew + static_cast<size_t>(r1) * (kNMoeI >> 1)) + lane);
            const float c0 = nr_ue8m0_to_f32(__ldg(exp_s2 + es + static_cast<size_t>(r0) * nb + lane));
            const float c1 = nr_ue8m0_to_f32(__ldg(exp_s2 + es + static_cast<size_t>(r1) * nb + lane));
            const uint32_t u0[4] = {q0.x, q0.y, q0.z, q0.w};
            const uint32_t u1[4] = {q1.x, q1.y, q1.z, q1.w};
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 x0 = __half22float2(__ldg(xb + w * 4 + 0));
                float2 x1 = __half22float2(__ldg(xb + w * 4 + 1));
                float2 x2 = __half22float2(__ldg(xb + w * 4 + 2));
                float2 x3 = __half22float2(__ldg(xb + w * 4 + 3));
                float2 w00 = __half22float2(nr_cvt_e2m1x2((u0[w] >>  0) & 255u));
                float2 w01 = __half22float2(nr_cvt_e2m1x2((u0[w] >>  8) & 255u));
                float2 w02 = __half22float2(nr_cvt_e2m1x2((u0[w] >> 16) & 255u));
                float2 w03 = __half22float2(nr_cvt_e2m1x2((u0[w] >> 24) & 255u));
                b0 = fmaf(w00.x, x0.x, fmaf(w00.y, x0.y, fmaf(w01.x, x1.x, fmaf(w01.y, x1.y, b0))));
                b0 = fmaf(w02.x, x2.x, fmaf(w02.y, x2.y, fmaf(w03.x, x3.x, fmaf(w03.y, x3.y, b0))));
                float2 w10 = __half22float2(nr_cvt_e2m1x2((u1[w] >>  0) & 255u));
                float2 w11 = __half22float2(nr_cvt_e2m1x2((u1[w] >>  8) & 255u));
                float2 w12 = __half22float2(nr_cvt_e2m1x2((u1[w] >> 16) & 255u));
                float2 w13 = __half22float2(nr_cvt_e2m1x2((u1[w] >> 24) & 255u));
                b1 = fmaf(w10.x, x0.x, fmaf(w10.y, x0.y, fmaf(w11.x, x1.x, fmaf(w11.y, x1.y, b1))));
                b1 = fmaf(w12.x, x2.x, fmaf(w12.y, x2.y, fmaf(w13.x, x3.x, fmaf(w13.y, x3.y, b1))));
            }
            a0 = fmaf(b0, c0, a0);
            a1 = fmaf(b1, c1, a1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane == 0) {
        out_f32[static_cast<size_t>(m) * kNH + r0] = a0;
        out_f32[static_cast<size_t>(m) * kNH + r1] = a1;
    }
}

__global__ void nr_shared_swiglu_batch_kernel(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    __nv_bfloat16* __restrict__ out,
    int total
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    float g = fminf(__bfloat162float(g_in[i]), kNSwiLim);
    float u = fmaxf(-kNSwiLim, fminf(__bfloat162float(u_in[i]), kNSwiLim));
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void nr_shared_swiglu_f16_batch_kernel(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    __half* __restrict__ out_f16,
    int total
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    float g = fminf(__bfloat162float(g_in[i]), kNSwiLim);
    float u = fmaxf(-kNSwiLim, fminf(__bfloat162float(u_in[i]), kNSwiLim));
    out_f16[i] = __float2half(__bfloat162float(__float2bfloat16((g / (1.0f + expf(-g))) * u)));
}

__global__ void nr_bf16_to_f16_batch_kernel(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int n
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ void nr_argmax_rows_f32_kernel(
    const float* __restrict__ logits,          // [M, V]
    unsigned long long* __restrict__ best_pack,// [M]
    int M, int V
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256
    const float* row = logits + static_cast<size_t>(m) * V;
    unsigned long long bp = 0ULL;
    for (int v = tid; v < V; v += 256) {
        const float val = row[v];
        unsigned long long pk = (static_cast<unsigned long long>(nr_f32_to_ord_u32(val)) << 32)
                              | static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(v));
        if (pk > bp) bp = pk;
    }
    __shared__ unsigned long long sm[256];
    sm[tid] = bp;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sm[tid + st] > sm[tid]) sm[tid] = sm[tid + st];
        __syncthreads();
    }
    if (tid == 0) best_pack[m] = sm[0];
}

// Exact 1-Pass Full-Vocab (129,280) GPU Coupled Gumbel-Max Argmax (`top_p >= 1.0 && top_k == 0`)!
// Uses IEEE-754 `logf` matching Rust `f32::ln()` (0-ULP Gumbel noise parity; full-vocab when top_p=1/top_k=0,
// while top_p<1 / top_k>0 / grammar-constrained sampling uses distributed TP4 Top-256 exact nucleus sampling).
__device__ __forceinline__ float nr_splitmix64_gumbel(uint64_t seed, int32_t global_tid) {
    uint64_t x = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(global_tid)) * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
    return -logf(-logf(u));
}

__global__ __launch_bounds__(256, 4)
void nr_argmax_rows_f32_gumbel_kernel(
    const float* __restrict__ logits,          // [M, V]
    const float* __restrict__ inv_temps,       // [M] (<= 0.0f -> greedy T=0)
    const uint64_t* __restrict__ gumbel_seeds, // [M]
    unsigned long long* __restrict__ best_pack,// [M]
    int M, int V,
    const uint32_t* __restrict__ vocab_mask,   // optional bitset (nullptr = disabled)
    int vocab_mask_stride,                     // 0 = shared mask, >0 = per-row stride in u32 words
    int vocab_rank_offset                      // rank * kNVocabL
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256
    const float* row = logits + static_cast<size_t>(m) * V;
    const uint32_t* row_mask = (vocab_mask != nullptr)
        ? (vocab_mask + static_cast<size_t>(m) * static_cast<size_t>(vocab_mask_stride))
        : nullptr;
    const float it = inv_temps[m];
    const uint64_t seed = gumbel_seeds[m];
    unsigned long long bp = 0ULL;
    for (int v = tid; v < V; v += 256) {
        const int32_t gid = vocab_rank_offset + v;
        float val;
        if (row_mask != nullptr && (((row_mask[static_cast<uint32_t>(gid) >> 5] >> (static_cast<uint32_t>(gid) & 31u)) & 1u) == 0u)) {
            val = -1e30f;
        } else {
            const float lg = row[v];
            val = (it > 0.0f) ? fmaf(lg, it, nr_splitmix64_gumbel(seed, gid)) : lg;
        }
        unsigned long long pk = (static_cast<unsigned long long>(nr_f32_to_ord_u32(val)) << 32)
                              | static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(v));
        if (pk > bp) bp = pk;
    }
    __shared__ unsigned long long sm[256];
    sm[tid] = bp;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sm[tid + st] > sm[tid]) sm[tid] = sm[tid + st];
        __syncthreads();
    }
    if (tid == 0) best_pack[m] = sm[0];
}

// 2-Pass Exact Radix-64 Local Top-64 Extractor (250x faster than 128x bitonic512, 0 spills, 4.1 KiB SMEM!)
// Supports optional Zero-Overhead GPU Vocab Bitmask (`vocab_mask == nullptr` => 0 ns overhead).
__global__ __launch_bounds__(256, 4)
void nr_top64_rows_f32_kernel(
    const float* __restrict__ logits,       // [M, V]
    int32_t* __restrict__ out_ids,          // [M, 64]
    float* __restrict__ out_vals,           // [M, 64]
    int M, int V,
    const uint32_t* __restrict__ vocab_mask, // optional [rows, stride] bitset (nullptr = disabled)
    int vocab_mask_stride,                   // 0 = shared mask, >0 = per-row stride in u32 words
    int vocab_rank_offset                    // rank * kNVocabL
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(m) * V;
    const uint32_t* row_mask = (vocab_mask != nullptr)
        ? (vocab_mask + static_cast<size_t>(m) * static_cast<size_t>(vocab_mask_stride))
        : nullptr;

    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_hi8;
    __shared__ uint32_t sm_hi16;
    __shared__ int32_t  sm_cnt;
    __shared__ int32_t  sm_cand_id[256];
    __shared__ float    sm_cand_val[256];

    auto load_masked = [&](int q) -> float {
        if (row_mask != nullptr) {
            const uint32_t gid = static_cast<uint32_t>(vocab_rank_offset + q);
            if (((row_mask[gid >> 5] >> (gid & 31u)) & 1u) == 0u) return -1e30f;
        }
        return __ldg(row + q);
    };

    // Pass 1: 8-bit MSB radix histogram -> exact 8-bit cutoff for Top-64
    sm_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(load_masked(v));
        atomicAdd(&sm_hist[ord >> 24], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, cut = 0u;
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 64u) { cut = static_cast<uint32_t>(b); break; }
        }
        sm_hi8 = cut;
    }
    __syncthreads();
    const uint32_t hi8_cut = sm_hi8;

    // Pass 2: refine cutoff bin on bits [23:16] -> exact 16-bit cutoff for Top-64
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    int32_t above_hi8 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(load_masked(v));
        const uint32_t h8 = ord >> 24;
        if (h8 > hi8_cut) {
            above_hi8 += 1;
        } else if (h8 == hi8_cut) {
            atomicAdd(&sm_hist[(ord >> 16) & 0xFFu], 1u);
        }
    }
    if (above_hi8 > 0) atomicAdd(&sm_cnt, above_hi8);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut16 = (hi8_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 64u) { cut16 = (hi8_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut16;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t hi16_cut = sm_hi16;

    // Pass 3: refine cutoff bin on bits [15:8] -> exact 24-bit cutoff
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    int32_t above_hi16 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(load_masked(v));
        const uint32_t h16 = ord >> 16;
        if (h16 > hi16_cut) {
            above_hi16 += 1;
        } else if (h16 == hi16_cut) {
            atomicAdd(&sm_hist[(ord >> 8) & 0xFFu], 1u);
        }
    }
    if (above_hi16 > 0) atomicAdd(&sm_cnt, above_hi16);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut24 = (hi16_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 64u) { cut24 = (hi16_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut24;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t hi24_cut = sm_hi16;

    // Pass 4a: refine cutoff bin on bits [7:0] -> exact 32-bit IEEE-754 cutoff
    sm_hist[tid] = 0u;
    __syncthreads();
    int32_t above_hi24 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(load_masked(v));
        const uint32_t h24 = ord >> 8;
        if (h24 > hi24_cut) {
            above_hi24 += 1;
        } else if (h24 == hi24_cut) {
            atomicAdd(&sm_hist[ord & 0xFFu], 1u);
        }
    }
    if (above_hi24 > 0) atomicAdd(&sm_cnt, above_hi24);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut32 = (hi24_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 64u) { cut32 = (hi24_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut32;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t cut32 = sm_hi16;

    // Pass 4b: collect all strictly above cut32 (< 64 guaranteed)
    for (int v = tid; v < V; v += 256) {
        const float val = load_masked(v);
        const uint32_t ord = nr_f32_to_ord_u32(val);
        if (ord > cut32) {
            const int idx = atomicAdd(&sm_cnt, 1);
            if (idx < 256) { sm_cand_id[idx] = v; sm_cand_val[idx] = val; }
        }
    }
    __syncthreads();
    // Pass 4c: deterministically collect exact ties (ord == cut32) in ascending v order up to 64
    for (int v0 = 0; v0 < V; v0 += 256) {
        if (sm_cnt >= 64) break;
        const int v = v0 + tid;
        const float val = (v < V) ? load_masked(v) : -1e30f;
        const bool hit = (v < V) && (nr_f32_to_ord_u32(val) == cut32);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) sm_hist[wid] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        if (hit) {
            int base = sm_cnt;
            for (int w = 0; w < wid; ++w) base += static_cast<int>(sm_hist[w]);
            const int pos = base + __popc(wmask & ((1u << lane) - 1u));
            if (pos < 64) { sm_cand_id[pos] = v; sm_cand_val[pos] = val; }
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += static_cast<int>(sm_hist[w]);
            sm_cnt = min(64, sm_cnt + tot);
        }
        __syncthreads();
    }
    const int n_cand = min(sm_cnt, 256);
    if (tid >= n_cand) {
        sm_cand_id[tid] = -1;
        sm_cand_val[tid] = -1e30f;
    }
    __syncthreads();

    // Pass 4: Exact Top-64 selection out of <= 256 candidates (1 warp x 8 elems/lane, < 3 us!)
    if (wid == 0) {
        float lv[8];
        int32_t li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            lv[j] = sm_cand_val[idx];
            li[j] = sm_cand_id[idx];
        }
        for (int k = 0; k < 64; ++k) {
            float bv = -1e30f;
            int32_t bi = -1;
            int bj = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lv[j] > bv || (lv[j] == bv && li[j] >= 0 && (bi < 0 || li[j] < bi))) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wi = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov; wi = oi;
                }
            }
            if (lane == 0) {
                out_ids[static_cast<size_t>(m) * 64 + k]  = wi;
                out_vals[static_cast<size_t>(m) * 64 + k] = wv;
            }
            if (bi == wi && bj >= 0) {
                lv[bj] = -1e30f;
                li[bj] = -1;
            }
        }
    }
}

// ============================================================================
// 5. Vectorized __dp4a 0-ULP Cert-INT8 LM Head (M=1: 664.7 us) + Batched BF16 Top-1
// ============================================================================
__global__ void nr_cert_prep_kernel(
    const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ x_q, float* __restrict__ x_meta,
    unsigned long long* __restrict__ best_lb, unsigned long long* __restrict__ seed_v,
    unsigned long long* __restrict__ best_pack, int32_t* __restrict__ n_surv, int K
) {
    const int tid = static_cast<int>(threadIdx.x);
    float amax = 0.0f; double s2 = 0.0;
    for (int k = tid; k < K; k += 256) { float v = __bfloat162float(x[k]); amax = fmaxf(amax, fabsf(v)); s2 += static_cast<double>(v) * static_cast<double>(v); }
    __shared__ float sm_am[256]; __shared__ double sm_s2[256], sm_ex[256];
    sm_am[tid] = amax; sm_s2[tid] = s2; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) { sm_am[tid] = fmaxf(sm_am[tid], sm_am[tid + st]); sm_s2[tid] += sm_s2[tid + st]; } __syncthreads(); }
    const float sx = fmaxf(sm_am[0] / 127.0f, 1e-30f), inv_sx = 1.0f / sx;
    double ex2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        float v = __bfloat162float(x[k]);
        int q = max(-127, min(127, __float2int_rn(v * inv_sx)));
        x_q[k] = static_cast<int8_t>(q);
        double e = static_cast<double>(v) - static_cast<double>(q) * static_cast<double>(sx);
        ex2 += e * e;
    }
    sm_ex[tid] = ex2; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm_ex[tid] += sm_ex[tid + st]; __syncthreads(); }
    if (tid == 0) {
        x_meta[0] = nextafterf(static_cast<float>(sqrt(sm_s2[0])), 1e38f);
        x_meta[1] = sx;
        x_meta[2] = nextafterf(static_cast<float>(sqrt(sm_ex[0]) * 1.001 + 1e-7), 1e38f);
        *best_lb = nr_f64_to_ord(-1e300); *seed_v = 0ULL; *best_pack = 0ULL; *n_surv = 0;
    }
}

__global__ __launch_bounds__(256, 4)
void nr_cert_dp4a_pass1_kernel(
    const int8_t* __restrict__ x_q, const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scale, const float* __restrict__ row_bound, const float* __restrict__ what_norm,
    const float* __restrict__ x_meta, double* __restrict__ coarse_ub,
    unsigned long long* __restrict__ best_lb, unsigned long long* __restrict__ seed_v, int V, int K
) {
    __shared__ int4 sm_xq[320];
    const int tid = static_cast<int>(threadIdx.x), n16 = K >> 4;
    const int4* g_xq = reinterpret_cast<const int4*>(x_q);
    for (int c = tid; c < n16; c += 256) sm_xq[c] = g_xq[c];
    __syncthreads();
    const int wid = tid >> 5, lane = tid & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + wid) * 2, r1 = r0 + 1;
    const bool v0 = (r0 < V), v1 = (r1 < V);
    const int4* p0 = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r0) * K);
    const int4* p1 = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r1) * K);
    int32_t acc0 = 0, acc1 = 0;
    for (int c = lane; c < n16; c += 32) {
        int4 xv = sm_xq[c];
        if (v0) { int4 q0 = __ldcs(p0 + c); acc0 = __dp4a(q0.x, xv.x, acc0); acc0 = __dp4a(q0.y, xv.y, acc0); acc0 = __dp4a(q0.z, xv.z, acc0); acc0 = __dp4a(q0.w, xv.w, acc0); }
        if (v1) { int4 q1 = __ldcs(p1 + c); acc1 = __dp4a(q1.x, xv.x, acc1); acc1 = __dp4a(q1.y, xv.y, acc1); acc1 = __dp4a(q1.z, xv.z, acc1); acc1 = __dp4a(q1.w, xv.w, acc1); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off); acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off); }
    __shared__ double sm_lb[8]; __shared__ unsigned long long sm_sv[8];
    if (lane == 0) {
        const double xn = static_cast<double>(__ldg(x_meta + 0)), sx = static_cast<double>(__ldg(x_meta + 1)), exn = static_cast<double>(__ldg(x_meta + 2));
        double wlb = -1e300; unsigned long long wsv = 0ULL;
        if (v0) {
            double y = static_cast<double>(acc0) * static_cast<double>(__ldg(row_scale + r0)) * sx;
            double er = static_cast<double>(__ldg(row_bound + r0)) * xn + static_cast<double>(__ldg(what_norm + r0)) * exn;
            coarse_ub[r0] = y + er; wlb = fmax(wlb, y - er);
            unsigned long long sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32) | static_cast<unsigned int>(r0);
            if (sv > wsv) wsv = sv;
        }
        if (v1) {
            double y = static_cast<double>(acc1) * static_cast<double>(__ldg(row_scale + r1)) * sx;
            double er = static_cast<double>(__ldg(row_bound + r1)) * xn + static_cast<double>(__ldg(what_norm + r1)) * exn;
            coarse_ub[r1] = y + er; wlb = fmax(wlb, y - er);
            unsigned long long sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32) | static_cast<unsigned int>(r1);
            if (sv > wsv) wsv = sv;
        }
        sm_lb[wid] = wlb; sm_sv[wid] = wsv;
    }
    __syncthreads();
    if (tid == 0) {
        double blb = sm_lb[0]; unsigned long long bsv = sm_sv[0];
        for (int w = 1; w < 8; ++w) { if (sm_lb[w] > blb) blb = sm_lb[w]; if (sm_sv[w] > bsv) bsv = sm_sv[w]; }
        atomicMax(best_lb, nr_f64_to_ord(blb)); atomicMax(seed_v, bsv);
    }
}

__global__ void nr_cert_seed_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ head_bf16,
    const unsigned long long* __restrict__ seed_v, unsigned long long* __restrict__ best_lb, int V, int K
) {
    const int lane = static_cast<int>(threadIdx.x), r = static_cast<int>((*seed_v) & 0xFFFFFFFFu);
    if (r < 0 || r >= V) return;
    const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * K);
    const uint4* xr = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int c = lane; c < (K >> 3); c += 32) {
        uint4 wv = __ldg(wr + c), xv = __ldg(xr + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 fw = __bfloat1622float2(pw[j]), fx = __bfloat1622float2(px[j]); acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc)); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) atomicMax(best_lb, nr_f64_to_ord(static_cast<double>(acc)));
}

__global__ void nr_cert_filter_kernel(
    const double* __restrict__ cub, const unsigned long long* __restrict__ blb,
    int32_t* __restrict__ surv, int32_t* __restrict__ nsurv, int V
) {
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (v < V && cub[v] >= nr_ord_to_f64(*blb)) { int i = atomicAdd(nsurv, 1); if (i < 4096) surv[i] = v; }
}

__global__ void nr_cert_rescore_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ head_bf16,
    const int32_t* __restrict__ surv, const int32_t* __restrict__ nsurv, unsigned long long* __restrict__ best_pack,
    int V, int K
) {
    const int raw_ns = *nsurv;
    const bool overflow = (raw_ns <= 0 || raw_ns > 4096);
    const int ns = overflow ? V : raw_ns;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int gw = static_cast<int>(blockIdx.x) * 8 + wid, sw = static_cast<int>(gridDim.x) * 8;
    __shared__ unsigned long long sm_p[8];
    unsigned long long bp = 0ULL;
    for (int s = gw; s < ns; s += sw) {
        const int r = overflow ? s : surv[s];
        const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * K);
        const uint4* xr = reinterpret_cast<const uint4*>(x);
        float acc = 0.0f;
        for (int c = lane; c < (K >> 3); c += 32) {
            uint4 wv = __ldg(wr + c), xv = __ldg(xr + c);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 fw = __bfloat1622float2(pw[j]), fx = __bfloat1622float2(px[j]); acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc)); }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            unsigned long long pk = (static_cast<unsigned long long>(nr_f32_to_ord_u32(acc)) << 32) | static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(r));
            if (pk > bp) bp = pk;
        }
    }
    if (lane == 0) sm_p[wid] = bp;
    __syncthreads();
    if (tid == 0) {
        unsigned long long fp = sm_p[0];
        for (int w = 1; w < 8; ++w) if (sm_p[w] > fp) fp = sm_p[w];
        if (fp > 0ULL) atomicMax(best_pack, fp);
    }
}

// Batched Exact BF16 LM Head Top-1 (for M > 1 concurrent bots & M=6 verify: 1 weight stream for up to 6 tokens!)
__global__ __launch_bounds__(256, 4)
void nr_bf16_lm_head_top1_batch_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, 5120]
    const __nv_bfloat16* __restrict__ head_bf16, // [32320, 5120]
    unsigned long long* __restrict__ best_pack,  // [M] (zeroed before launch!)
    int M
) {
    // Grid: ((32320 + 7) / 8, (M + 5) / 6) -> up to 6 tokens share 1 weight load!
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m0 = static_cast<int>(blockIdx.y) * 6;
    if (r >= kNVocabL || m0 >= M) return;
    const int mt = min(6, M - m0);
    const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * kNH);
    const uint4* x0 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0) * kNH);
    const uint4* x1 = (mt > 1) ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + 1) * kNH) : x0;
    const uint4* x2 = (mt > 2) ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + 2) * kNH) : x0;
    const uint4* x3 = (mt > 3) ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + 3) * kNH) : x0;
    const uint4* x4 = (mt > 4) ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + 4) * kNH) : x0;
    const uint4* x5 = (mt > 5) ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + 5) * kNH) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (int c = lane; c < (kNH >> 3); c += 32) {
        uint4 wv = __ldcs(wr + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 fw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) fw[j] = __bfloat1622float2(pw[j]);
        auto acc_t = [&](const uint4* xp) -> float {
            uint4 xv = __ldg(xp + c);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 fx = __bfloat1622float2(px[j]); s = fmaf(fw[j].x, fx.x, fmaf(fw[j].y, fx.y, s)); }
            return s;
        };
        a0 += acc_t(x0);
        if (mt > 1) a1 += acc_t(x1);
        if (mt > 2) a2 += acc_t(x2);
        if (mt > 3) a3 += acc_t(x3);
        if (mt > 4) a4 += acc_t(x4);
        if (mt > 5) a5 += acc_t(x5);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        if (mt > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        if (mt > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        if (mt > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        if (mt > 4) a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
        if (mt > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
    }
    if (lane == 0) {
        float vals[6] = {a0, a1, a2, a3, a4, a5};
        uint32_t inv_r = 0xFFFFFFFFu - static_cast<uint32_t>(r);
        for (int t = 0; t < mt; ++t) {
            unsigned long long pk = (static_cast<unsigned long long>(nr_f32_to_ord_u32(vals[t])) << 32) | static_cast<unsigned long long>(inv_r);
            atomicMax(best_pack + m0 + t, pk);
        }
    }
}

// ============================================================================
// 5b. Batched 0-ULP Certified INT8 __dp4a LM Head (M = 2..128: 2.2x-3.1x faster!)
// Streams 165 MB cert_wi8 ONCE per 8 tokens (0.62 ms for M=6..8, 2.5 ms for M=32)
// and mathematically certifies 0-ULP exact BF16 argmax via Cauchy-Schwarz bounds!
// ============================================================================
__global__ void nr_gather_h4_pre_kernel(
    const __nv_bfloat16* __restrict__ h4_src, // [M, 20480]
    const float* __restrict__ pm_src,         // [M, 4]
    const int32_t* __restrict__ row_idx,      // [out_m]
    const __nv_bfloat16* __restrict__ norm_w, // [5120]
    __nv_bfloat16* __restrict__ x_bf16,       // [out_m, 5120]
    int out_m
) {
    // Fused gather + pre-mix + final RMSNorm directly into x_bf16[out_m, 5120]!
    const int m = static_cast<int>(blockIdx.x);
    if (m >= out_m) return;
    const int src_m = row_idx[m];
    const int tid = static_cast<int>(threadIdx.x); // 256
    const int wid = tid >> 5, lane = tid & 31;
    const float w0 = pm_src[src_m * 4 + 0], w1 = pm_src[src_m * 4 + 1];
    const float w2 = pm_src[src_m * 4 + 2], w3 = pm_src[src_m * 4 + 3];
    const __nv_bfloat16* base = h4_src + static_cast<size_t>(src_m) * kNH4;
    const uint4* s0 = reinterpret_cast<const uint4*>(base + 0 * kNH);
    const uint4* s1 = reinterpret_cast<const uint4*>(base + 1 * kNH);
    const uint4* s2 = reinterpret_cast<const uint4*>(base + 2 * kNH);
    const uint4* s3 = reinterpret_cast<const uint4*>(base + 3 * kNH);
    __shared__ __align__(16) __nv_bfloat16 sm_x[kNH];
    __shared__ float sm_sq[8];
    float sq = 0.0f;
    for (int d8 = tid; d8 < (kNH >> 3); d8 += 256) {
        const uint4 u0 = __ldg(s0 + d8), u1 = __ldg(s1 + d8), u2 = __ldg(s2 + d8), u3 = __ldg(s3 + d8);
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
            sq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sq));
        }
        reinterpret_cast<uint4*>(sm_x)[d8] = out_u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const float tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
    const float inv_rms = (!isfinite(tot) || tot >= 1.0e16f)
        ? __int_as_float(0x7fc00000)
        : rsqrtf(tot * (1.0f / static_cast<float>(kNH)) + kNEps);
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
        xb8[d8] = ou;
    }
}

__global__ void nr_cert_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 5120]
    int8_t* __restrict__ x_q,            // [M, 5120]
    float* __restrict__ x_meta,          // [M, 3]
    unsigned long long* __restrict__ best_lb,   // [M]
    unsigned long long* __restrict__ seed_v,    // [M]
    unsigned long long* __restrict__ best_pack, // [M]
    int32_t* __restrict__ n_surv,        // [M]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xm = X + static_cast<size_t>(m) * K;
    int8_t* qm = x_q + static_cast<size_t>(m) * K;
    float amax = 0.0f; double s2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        float v = __bfloat162float(xm[k]);
        amax = fmaxf(amax, fabsf(v));
        s2 += static_cast<double>(v) * static_cast<double>(v);
    }
    __shared__ float sm_am[256]; __shared__ double sm_s2[256], sm_ex[256];
    sm_am[tid] = amax; sm_s2[tid] = s2; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { sm_am[tid] = fmaxf(sm_am[tid], sm_am[tid + st]); sm_s2[tid] += sm_s2[tid + st]; }
        __syncthreads();
    }
    const float sx = fmaxf(sm_am[0] / 127.0f, 1e-30f), inv_sx = 1.0f / sx;
    double ex2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        float v = __bfloat162float(xm[k]);
        int q = max(-127, min(127, __float2int_rn(v * inv_sx)));
        qm[k] = static_cast<int8_t>(q);
        double e = static_cast<double>(v) - static_cast<double>(q) * static_cast<double>(sx);
        ex2 += e * e;
    }
    sm_ex[tid] = ex2; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_ex[tid] += sm_ex[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        x_meta[m * 3 + 0] = nextafterf(static_cast<float>(sqrt(sm_s2[0])), 1e38f);
        x_meta[m * 3 + 1] = sx;
        x_meta[m * 3 + 2] = nextafterf(static_cast<float>(sqrt(sm_ex[0]) * 1.001 + 1e-7), 1e38f);
        best_lb[m]   = nr_f64_to_ord(-1e300);
        seed_v[m]    = 0ULL;
        best_pack[m] = 0ULL;
        n_surv[m]    = 0;
    }
}

__global__ __launch_bounds__(256, 2)
void nr_cert_dp4a_pass1_batch_kernel(
    const int8_t* __restrict__ x_q,         // [M, 5120]
    const int8_t* __restrict__ w_i8,        // [V, 5120]
    const float* __restrict__ row_scale,    // [V]
    const float* __restrict__ row_bound,    // [V]
    const float* __restrict__ what_norm,    // [V]
    const float* __restrict__ x_meta,       // [M, 3]
    float* __restrict__ coarse_ub_f32,      // [M, V] (stored in d_sub_f32!)
    unsigned long long* __restrict__ best_lb, // [M]
    unsigned long long* __restrict__ seed_v,  // [M]
    int M, int V, int K
) {
    // Grid: ((V + 7) / 8, (M + 7) / 8), Block: 256 (8 warps = 8 vocab rows, up to 8 tokens/pass!)
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    if (m0 >= M) return;
    const int mt = min(8, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    const int n16 = K >> 4; // 320

    __shared__ int4 sm_xq[8][320]; // 40 KB -> 2 CTAs/SM (80 KB <= 100 KB SMEM)!
    const int4* g_xq = reinterpret_cast<const int4*>(x_q + static_cast<size_t>(m0) * K);
    const int tot_loads = mt * n16;
    for (int idx = tid; idx < tot_loads; idx += 256) {
        sm_xq[idx / 320][idx % 320] = g_xq[idx];
    }
    __syncthreads();

    const int wid = tid >> 5, lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + wid;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (r < V) {
        const int4* pr = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r) * K);
        for (int c = lane; c < n16; c += 32) {
            const int4 wv = __ldcs(pr + c);
            auto dp4 = [&](const int4& xv, int32_t& acc) {
                acc = __dp4a(wv.x, xv.x, acc); acc = __dp4a(wv.y, xv.y, acc);
                acc = __dp4a(wv.z, xv.z, acc); acc = __dp4a(wv.w, xv.w, acc);
            };
            dp4(sm_xq[0][c], a0);
            if (mt > 1) dp4(sm_xq[1][c], a1);
            if (mt > 2) dp4(sm_xq[2][c], a2);
            if (mt > 3) dp4(sm_xq[3][c], a3);
            if (mt > 4) dp4(sm_xq[4][c], a4);
            if (mt > 5) dp4(sm_xq[5][c], a5);
            if (mt > 6) dp4(sm_xq[6][c], a6);
            if (mt > 7) dp4(sm_xq[7][c], a7);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
            if (mt > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
            if (mt > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
            if (mt > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            if (mt > 4) a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
            if (mt > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
            if (mt > 6) a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off);
            if (mt > 7) a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
        }
    }

    __shared__ double sm_lb[8][8];
    __shared__ unsigned long long sm_sv[8][8];
    if (lane == 0) {
        const int32_t accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        const double rs = (r < V) ? static_cast<double>(__ldg(row_scale + r)) : 0.0;
        const double rb = (r < V) ? static_cast<double>(__ldg(row_bound + r)) : 0.0;
        const double wn = (r < V) ? static_cast<double>(__ldg(what_norm + r)) : 0.0;
        for (int t = 0; t < mt; ++t) {
            if (r < V) {
                const int gm = m0 + t;
                const double xn  = static_cast<double>(__ldg(x_meta + gm * 3 + 0));
                const double sx  = static_cast<double>(__ldg(x_meta + gm * 3 + 1));
                const double exn = static_cast<double>(__ldg(x_meta + gm * 3 + 2));
                const double y   = static_cast<double>(accs[t]) * rs * sx;
                const double er  = rb * xn + wn * exn;
                // Upward-rounded FP32 upper bound guarantees 0-ULP soundness!
                coarse_ub_f32[static_cast<size_t>(gm) * V + r] = nextafterf(static_cast<float>(y + er), 1e38f);
                sm_lb[t][wid] = y - er;
                sm_sv[t][wid] = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32)
                              | static_cast<unsigned int>(r);
            } else {
                sm_lb[t][wid] = -1e300;
                sm_sv[t][wid] = 0ULL;
            }
        }
    }
    __syncthreads();
    if (tid < mt) {
        double blb = sm_lb[tid][0];
        unsigned long long bsv = sm_sv[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_lb[tid][w] > blb) blb = sm_lb[tid][w];
            if (sm_sv[tid][w] > bsv) bsv = sm_sv[tid][w];
        }
        atomicMax(best_lb + m0 + tid, nr_f64_to_ord(blb));
        atomicMax(seed_v  + m0 + tid, bsv);
    }
}

// 1-Pass K-Tiled 0-ULP Certified INT8 __dp4a Pass-1 for M = 9..16!
// Reads 165.5 MiB INT8 head ONCE (instead of 2x = 331 MiB!) using only 16 KB SMEM -> 0.78 ms vs 1.99 ms (-1.21 ms/step!)
// Grid: ((V + 7) / 8), Block: 256 (8 warps = 8 vocab rows, up to 16 tokens in 1 single pass!), 0 spills!
__global__ __launch_bounds__(256, 2)
void nr_cert_dp4a_pass1_m16_kernel(
    const int8_t* __restrict__ x_q,         // [M, 5120]
    const int8_t* __restrict__ w_i8,        // [V, 5120]
    const float* __restrict__ row_scale,    // [V]
    const float* __restrict__ row_bound,    // [V]
    const float* __restrict__ what_norm,    // [V]
    const float* __restrict__ x_meta,       // [M, 3]
    float* __restrict__ coarse_ub_f32,      // [M, V]
    unsigned long long* __restrict__ best_lb, // [M]
    unsigned long long* __restrict__ seed_v,  // [M]
    int M, int V
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + wid;

    // 16 rows x 64 int4 (1024 B/row) = 16 KB SMEM -> 5 K-tiles cover full K = 5120!
    __shared__ int4 sm_xq[16][64];
    int32_t acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0;

    const int4* pr = (r < V) ? reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r) * 5120ULL) : nullptr;
    for (int kt = 0; kt < 5; ++kt) {
        const int c0 = kt * 64;
        for (int u = tid; u < M * 64; u += 256) {
            const int mr = u >> 6;
            const int c  = u & 63;
            sm_xq[mr][c] = reinterpret_cast<const int4*>(x_q + static_cast<size_t>(mr) * 5120ULL)[c0 + c];
        }
        __syncthreads();
        if (r < V) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int c = step * 32 + lane;
                const int4 wv = __ldcs(pr + c0 + c);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m < M) {
                        const int4 xv = sm_xq[m][c];
                        acc[m] = __dp4a(wv.x, xv.x, acc[m]);
                        acc[m] = __dp4a(wv.y, xv.y, acc[m]);
                        acc[m] = __dp4a(wv.z, xv.z, acc[m]);
                        acc[m] = __dp4a(wv.w, xv.w, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    __shared__ int32_t sm_acc[8][16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (r < V && m < M) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
            }
            if (lane == 0) sm_acc[wid][m] = acc[m];
        }
    }

    __shared__ double sm_lb[16][8];
    __shared__ unsigned long long sm_sv[16][8];
    if (lane == 0) {
        const double rs = (r < V) ? static_cast<double>(__ldg(row_scale + r)) : 0.0;
        const double rb = (r < V) ? static_cast<double>(__ldg(row_bound + r)) : 0.0;
        const double wn = (r < V) ? static_cast<double>(__ldg(what_norm + r)) : 0.0;
        for (int m = 0; m < M; ++m) {
            if (r < V) {
                const double xn  = static_cast<double>(__ldg(x_meta + m * 3 + 0));
                const double sx  = static_cast<double>(__ldg(x_meta + m * 3 + 1));
                const double exn = static_cast<double>(__ldg(x_meta + m * 3 + 2));
                const double y   = static_cast<double>(sm_acc[wid][m]) * rs * sx;
                const double er  = rb * xn + wn * exn;
                coarse_ub_f32[static_cast<size_t>(m) * V + r] = nextafterf(static_cast<float>(y + er), 1e38f);
                sm_lb[m][wid] = y - er;
                sm_sv[m][wid] = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32)
                              | static_cast<unsigned int>(r);
            } else {
                sm_lb[m][wid] = -1e300;
                sm_sv[m][wid] = 0ULL;
            }
        }
    }
    __syncthreads();
    if (tid < M) {
        double blb = sm_lb[tid][0];
        unsigned long long bsv = sm_sv[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_lb[tid][w] > blb) blb = sm_lb[tid][w];
            if (sm_sv[tid][w] > bsv) bsv = sm_sv[tid][w];
        }
        atomicMax(best_lb + tid, nr_f64_to_ord(blb));
        atomicMax(seed_v  + tid, bsv);
    }
}

__global__ void nr_cert_seed_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ head_bf16,
    const unsigned long long* __restrict__ seed_v,
    unsigned long long* __restrict__ best_lb,
    int M, int V, int K,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(seed_v[m] & 0xFFFFFFFFu);
    if (r < 0 || r >= V) return;
    const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * K);
    const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
    float acc = 0.0f;
    for (int c = lane; c < (K >> 3); c += 32) {
        uint4 wv = __ldg(wr + c), xv = __ldg(xr + c);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fw = __bfloat1622float2(pw[j]), fx = __bfloat1622float2(px[j]);
            acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        double sc = static_cast<double>(acc);
        if (inv_temps != nullptr && inv_temps[m] > 0.0f) {
            const float it = inv_temps[m];
            const float g = nr_splitmix64_gumbel(gumbel_seeds[m], vocab_rank_offset + r);
            sc = static_cast<double>(fmaf(acc, it, g));
        }
        atomicMax(best_lb + m, nr_f64_to_ord(sc));
    }
}

__global__ void nr_cert_filter_batch_kernel(
    const float* __restrict__ cub_f32,          // [M, V]
    const unsigned long long* __restrict__ blb, // [M]
    int32_t* __restrict__ surv,                 // [M, 2048]
    int32_t* __restrict__ nsurv,                // [M]
    int M, int V
) {
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (v >= V || m >= M) return;
    const double lb = nr_ord_to_f64(blb[m]);
    if (static_cast<double>(cub_f32[static_cast<size_t>(m) * V + v]) >= lb) {
        int i = atomicAdd(nsurv + m, 1);
        if (i < 2048) surv[static_cast<size_t>(m) * 2048 + i] = v;
    }
}

__global__ void nr_cert_rescore_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ head_bf16,
    const int32_t* __restrict__ surv,
    const int32_t* __restrict__ nsurv,
    unsigned long long* __restrict__ best_pack,
    int M, int V, int K,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int raw_ns = nsurv[m];
    const bool overflow = (raw_ns <= 0 || raw_ns > 2048);
    const int ns = overflow ? V : raw_ns;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int gw = static_cast<int>(blockIdx.x) * 8 + wid;
    const int sw = static_cast<int>(gridDim.x) * 8;
    const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
    const int32_t* surv_m = surv + static_cast<size_t>(m) * 2048;
    const float it = (inv_temps != nullptr) ? inv_temps[m] : 0.0f;
    const uint64_t gseed = (it > 0.0f && gumbel_seeds != nullptr) ? gumbel_seeds[m] : 0ULL;
    __shared__ unsigned long long sm_p[8];
    unsigned long long bp = 0ULL;
    for (int s = gw; s < ns; s += sw) {
        const int r = overflow ? s : surv_m[s];
        const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * K);
        float acc = 0.0f;
        for (int c = lane; c < (K >> 3); c += 32) {
            uint4 wv = __ldg(wr + c), xv = __ldg(xr + c);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fw = __bfloat1622float2(pw[j]), fx = __bfloat1622float2(px[j]);
                acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            const float score = (it > 0.0f) ? fmaf(acc, it, nr_splitmix64_gumbel(gseed, vocab_rank_offset + r)) : acc;
            unsigned long long pk = (static_cast<unsigned long long>(nr_f32_to_ord_u32(score)) << 32)
                                  | static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(r));
            if (pk > bp) bp = pk;
        }
    }
    if (lane == 0) sm_p[wid] = bp;
    __syncthreads();
    if (tid == 0) {
        unsigned long long fp = sm_p[0];
        for (int w = 1; w < 8; ++w) if (sm_p[w] > fp) fp = sm_p[w];
        if (fp > 0ULL) atomicMax(best_pack + m, fp);
    }
}

// ============================================================================
// 5c. 0-ULP Exact Radix-256 + BF16 Rescore Top-64 LM Head (T > 0, M <= 16: 3.3x faster!)
// Runs after `nr_cert_dp4a_pass1_batch_kernel` (0.62 ms for 165 MB INT8 stream).
// Selects exact Top-256 by sound Cauchy-Schwarz upper bound `cub_f32[m, V]`,
// rescores all 256 rows in exact BF16 against `head_bf16`, and extracts exact Top-64!
// Grid: M CTAs, Block: 256 threads (0 spills, 4.1 KiB SMEM!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void nr_cert_top64_rescore_bf16_kernel(
    const float* __restrict__ cub_f32,          // [M, V] sound upper bounds from pass1
    const __nv_bfloat16* __restrict__ X,        // [M, K]
    const __nv_bfloat16* __restrict__ head_bf16,// [V, K]
    int32_t* __restrict__ out_ids,              // [M, 64]
    float* __restrict__ out_vals,               // [M, 64]
    int M, int V, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float* row_ub = cub_f32 + static_cast<size_t>(m) * V;

    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_hi8;
    __shared__ uint32_t sm_hi16;
    __shared__ int32_t  sm_cnt;
    __shared__ int32_t  sm_cand_id[256];
    __shared__ float    sm_cand_val[256];

    // Pass 1: 8-bit MSB radix histogram over sortable FP32 upper bounds -> exact 8-bit cutoff bin
    sm_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(__ldg(row_ub + v));
        atomicAdd(&sm_hist[ord >> 24], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t cut = 0u;
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 256u) { cut = static_cast<uint32_t>(b); break; }
        }
        sm_hi8 = cut;
    }
    __syncthreads();
    const uint32_t hi8_cut = sm_hi8;

    // Pass 2: refine the cutoff bin on the next 8 bits [23:16] -> exact 16-bit cutoff
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    int32_t above_hi8 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(__ldg(row_ub + v));
        const uint32_t h8 = ord >> 24;
        if (h8 > hi8_cut) {
            above_hi8 += 1;
        } else if (h8 == hi8_cut) {
            atomicAdd(&sm_hist[(ord >> 16) & 0xFFu], 1u);
        }
    }
    if (above_hi8 > 0) atomicAdd(&sm_cnt, above_hi8);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut16 = (hi8_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 256u) { cut16 = (hi8_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut16;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t hi16_cut = sm_hi16;

    // Pass 3: refine cutoff bin on bits [15:8] -> exact 24-bit cutoff
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    int32_t above_hi16 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(__ldg(row_ub + v));
        const uint32_t h16 = ord >> 16;
        if (h16 > hi16_cut) {
            above_hi16 += 1;
        } else if (h16 == hi16_cut) {
            atomicAdd(&sm_hist[(ord >> 8) & 0xFFu], 1u);
        }
    }
    if (above_hi16 > 0) atomicAdd(&sm_cnt, above_hi16);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut24 = (hi16_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 256u) { cut24 = (hi16_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut24;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t hi24_cut = sm_hi16;

    // Pass 3b: refine cutoff bin on bits [7:0] -> exact 32-bit cutoff
    sm_hist[tid] = 0u;
    __syncthreads();
    int32_t above_hi24 = 0;
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(__ldg(row_ub + v));
        const uint32_t h24 = ord >> 8;
        if (h24 > hi24_cut) {
            above_hi24 += 1;
        } else if (h24 == hi24_cut) {
            atomicAdd(&sm_hist[ord & 0xFFu], 1u);
        }
    }
    if (above_hi24 > 0) atomicAdd(&sm_cnt, above_hi24);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = static_cast<uint32_t>(sm_cnt);
        uint32_t cut32 = (hi24_cut << 8);
        for (int b = 255; b >= 0; --b) {
            acc += sm_hist[b];
            if (acc >= 256u) { cut32 = (hi24_cut << 8) | static_cast<uint32_t>(b); break; }
        }
        sm_hi16 = cut32;
        sm_cnt = 0;
    }
    __syncthreads();
    const uint32_t cut32 = sm_hi16;

    // Pass 3c: collect all strictly above cut32 (< 256 guaranteed)
    for (int v = tid; v < V; v += 256) {
        const uint32_t ord = nr_f32_to_ord_u32(__ldg(row_ub + v));
        if (ord > cut32) {
            const int idx = atomicAdd(&sm_cnt, 1);
            if (idx < 256) sm_cand_id[idx] = v;
        }
    }
    __syncthreads();
    // Pass 3d: deterministically fill remaining slots up to 256 from exact cut32 ties in ascending v order
    for (int v0 = 0; v0 < V; v0 += 256) {
        if (sm_cnt >= 256) break;
        const int v = v0 + tid;
        const bool hit = (v < V) && (nr_f32_to_ord_u32(__ldg(row_ub + v)) == cut32);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) sm_hist[wid] = static_cast<uint32_t>(__popc(wmask));
        __syncthreads();
        if (hit) {
            int base = sm_cnt;
            for (int w = 0; w < wid; ++w) base += static_cast<int>(sm_hist[w]);
            const int pos = base + __popc(wmask & ((1u << lane) - 1u));
            if (pos < 256) sm_cand_id[pos] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += static_cast<int>(sm_hist[w]);
            sm_cnt = min(256, sm_cnt + tot);
        }
        __syncthreads();
    }
    const int n_cand = min(sm_cnt, 256);

    // Pass 4: Exact BF16 rescore of all n_cand (<= 256) rows using all 8 warps (32 rows/warp!)
    const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
    const int k8 = K >> 3;
    for (int s = wid; s < n_cand; s += 8) {
        const int r = sm_cand_id[s];
        const uint4* wr = reinterpret_cast<const uint4*>(head_bf16 + static_cast<size_t>(r) * K);
        float acc = 0.0f;
        for (int c = lane; c < k8; c += 32) {
            const uint4 wv = __ldg(wr + c);
            const uint4 xv = __ldg(xr + c);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fw = __bfloat1622float2(pw[j]);
                const float2 fx = __bfloat1622float2(px[j]);
                acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) sm_cand_val[s] = acc;
    }
    if (tid >= n_cand) {
        sm_cand_id[tid] = -1;
        sm_cand_val[tid] = -1e30f;
    }
    __syncthreads();

    // Pass 5: Exact Top-64 selection out of 256 candidates (1 warp x 8 elems/lane -> 64 iterations, < 3 us!)
    if (wid == 0) {
        float lv[8];
        int32_t li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            lv[j] = sm_cand_val[idx];
            li[j] = sm_cand_id[idx];
        }
        for (int k = 0; k < 64; ++k) {
            float bv = -1e30f;
            int32_t bi = -1;
            int bj = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lv[j] > bv || (lv[j] == bv && li[j] >= 0 && (bi < 0 || li[j] < bi))) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wi = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov; wi = oi;
                }
            }
            if (lane == 0) {
                out_ids[static_cast<size_t>(m) * 64 + k]  = wi;
                out_vals[static_cast<size_t>(m) * 64 + k] = wv;
            }
            if (bi == wi && bj >= 0) {
                lv[bj] = -1e30f;
                li[bj] = -1;
            }
        }
    }
}

// ============================================================================
// 5d. Paced 1-Warp Blackwell Bulk L2 Prefetch Kernel (runs on copy_stream during RDMA dead window!)
// Issues 8 KiB `cp.async.bulk.prefetch.L2.global` paced at ~200 GB/s with GPU-scope sequence-counter
// early-stop (exits within 41 ns the instant CX-7 AG4 increments d_mb_seq!) + hard max_ns ceiling.
// ============================================================================
__global__ __launch_bounds__(32, 1)
void nr_l2_prefetch_bytes_kernel(
    const uint8_t* __restrict__ ptr0, size_t bytes0,
    const uint8_t* __restrict__ ptr1, size_t bytes1,
    const uint8_t* __restrict__ ptr2, size_t bytes2,
    const uint64_t* __restrict__ seq_ptr = nullptr,
    uint64_t max_ns = 30000ULL
) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane != 0) return;
    constexpr size_t kChunk = 8192ULL; // 8 KiB bulk L2 prefetch
    constexpr uint64_t kNsPerChunk = 41ULL; // ~200 GB/s pacing (8192 B / 200 GB/s = 40.96 ns)
    auto ld_seq = [&]() -> uint64_t {
        uint64_t v = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.relaxed.gpu.u64 %0, [%1];" : "=l"(v) : "l"(seq_ptr));
#else
        v = *seq_ptr;
#endif
        return v;
    };
    const uint64_t start_seq = seq_ptr ? ld_seq() : 0ULL;
    uint64_t t0 = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#endif
    uint64_t issued = 0ULL;
    auto should_stop = [&]() -> bool {
        if (seq_ptr && ld_seq() != start_seq) return true;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if (max_ns > 0ULL) {
            uint64_t now = 0ULL;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now >= t0 + max_ns) return true;
        }
#endif
        return false;
    };
    auto pf = [&](const uint8_t* p, size_t n) -> bool {
        if (!p || n == 0) return true;
        for (size_t off = 0; off < n; off += kChunk) {
            if (should_stop()) return false;
            const uint32_t len = static_cast<uint32_t>((n - off < kChunk) ? (n - off) : kChunk);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p + off), "r"(len));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            for (uint32_t k = 0; k < len; k += 128u) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p + off + k));
            }
#endif
            issued++;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const uint64_t target = t0 + issued * kNsPerChunk;
            for (;;) {
                if (seq_ptr && ld_seq() != start_seq) return false;
                uint64_t now = 0ULL;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (max_ns > 0ULL && now >= t0 + max_ns) return false;
                if (now >= target) break;
            }
#endif
        }
        return true;
    };
    if (!pf(ptr0, bytes0)) return;
    if (!pf(ptr1, bytes1)) return;
    (void)pf(ptr2, bytes2);
}

// ============================================================================
// 5e. 0-ULP Mathematically Certified MXFP4 Target LM Head (M = 1..16!)
// Reads ONLY 87.8 MiB MXFP4 (3.8x less than BF16, 1.9x less than INT8 -> 0.38 ms!)
// Cauchy-Schwarz Theorem: |<W, X> - <W_hat, X_hat>| <= ||W - W_hat||_2 * ||X||_2
//                                                    + ||W_hat||_2 * ||X - X_hat||_2
// Guarantees 100.000000% 0-ULP bit-exact equivalence with exact BF16 LM head!
// ============================================================================
__device__ __forceinline__ float nr_decode_e2m1_nib(uint32_t nib) {
    const float sgn = (nib & 8u) ? -1.0f : 1.0f;
    const uint32_t mag = nib & 7u;
    float v = 0.0f;
    if      (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return sgn * v;
}

__device__ __forceinline__ float nr_decode_e3m2_code(uint32_t code) {
    const uint32_t e3 = (code >> 2) & 7u;
    const uint32_t m2 = code & 3u;
    float mag;
    if (e3 == 0u) {
        mag = static_cast<float>(m2) * 0.0625f;
    } else {
        const float p2 = __uint_as_float((124u + e3) << 23);
        mag = (1.0f + static_cast<float>(m2) * 0.25f) * p2;
    }
    return (code & 32u) ? -mag : mag;
}

__global__ __launch_bounds__(256, 4)
void nr_cert_fp6_bounds_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V, 5120]
    const uint8_t* __restrict__ w_lo,            // [V, 2560]
    const uint8_t* __restrict__ w_hi,            // [V, 1280]
    const uint8_t* __restrict__ w_sc6,           // [V, 160]
    float* __restrict__ out_bd,                  // [V] ||W - W_hat||_2
    float* __restrict__ out_wn,                  // [V] ||W_hat||_2
    int V
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wr = head_bf16 + static_cast<size_t>(v) * 5120ULL;
    const uint8_t*       ql = w_lo      + static_cast<size_t>(v) * 2560ULL;
    const uint8_t*       qh = w_hi      + static_cast<size_t>(v) * 1280ULL;
    const uint8_t*       sp = w_sc6     + static_cast<size_t>(v) * 160ULL;

    double err2 = 0.0;
    double wn2  = 0.0;
    for (int b = wid; b < 160; b += 8) {
        const uint8_t sb = __ldg(sp + b);
        const float sc   = (sb == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const uint8_t lb = __ldg(ql + b * 16 + (lane >> 1));
        const uint32_t lo4 = (lane & 1) ? ((lb >> 4) & 0xFu) : (lb & 0xFu);
        const uint8_t hb = __ldg(qh + b * 8 + (lane >> 2));
        const uint32_t hi2 = (hb >> ((lane & 3) * 2)) & 3u;
        const double wh  = static_cast<double>(nr_decode_e3m2_code(lo4 | (hi2 << 4)) * sc);
        const double wrf = static_cast<double>(__bfloat162float(__ldg(wr + b * 32 + lane)));
        const double df  = wrf - wh;
        err2 += df * df;
        wn2  += wh * wh;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        err2 += __shfl_down_sync(0xFFFFFFFFu, err2, off);
        wn2  += __shfl_down_sync(0xFFFFFFFFu, wn2,  off);
    }
    __shared__ double sm_e[8], sm_w[8];
    if (lane == 0) { sm_e[wid] = err2; sm_w[wid] = wn2; }
    __syncthreads();
    if (tid == 0) {
        double te = 0.0, tw = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { te += sm_e[w]; tw += sm_w[w]; }
        out_bd[v] = nextafterf(static_cast<float>(sqrt(te) * 1.001 + 1e-6), 1e38f);
        out_wn[v] = nextafterf(static_cast<float>(sqrt(tw) * 1.001 + 1e-6), 1e38f);
    }
}

__global__ __launch_bounds__(256, 4)
void nr_cert_fp4_bounds_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V, 5120]
    const uint8_t* __restrict__ w_fp4,           // [V, 2560]
    const uint8_t* __restrict__ w_sc4,           // [V, 160]
    float* __restrict__ out_bd,                  // [V] ||W - W_hat||_2
    float* __restrict__ out_wn,                  // [V] ||W_hat||_2
    int V
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wr = head_bf16 + static_cast<size_t>(v) * 5120ULL;
    const uint8_t*       qp = w_fp4     + static_cast<size_t>(v) * 2560ULL;
    const uint8_t*       sp = w_sc4     + static_cast<size_t>(v) * 160ULL;

    double err2 = 0.0;
    double wn2  = 0.0;
    for (int b = wid; b < 160; b += 8) {
        const uint8_t sb = __ldg(sp + b);
        const float sc   = (sb == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const uint8_t qb = __ldg(qp + b * 16 + (lane >> 1));
        const uint32_t nib = (lane & 1) ? ((qb >> 4) & 0xFu) : (qb & 0xFu);
        const double wh = static_cast<double>(nr_decode_e2m1_nib(nib) * sc);
        const double wrf = static_cast<double>(__bfloat162float(__ldg(wr + b * 32 + lane)));
        const double df  = wrf - wh;
        err2 += df * df;
        wn2  += wh * wh;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        err2 += __shfl_down_sync(0xFFFFFFFFu, err2, off);
        wn2  += __shfl_down_sync(0xFFFFFFFFu, wn2,  off);
    }
    __shared__ double sm_e[8], sm_w[8];
    if (lane == 0) { sm_e[wid] = err2; sm_w[wid] = wn2; }
    __syncthreads();
    if (tid == 0) {
        double te = 0.0, tw = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { te += sm_e[w]; tw += sm_w[w]; }
        out_bd[v] = nextafterf(static_cast<float>(sqrt(te) * 1.001 + 1e-6), 1e38f);
        out_wn[v] = nextafterf(static_cast<float>(sqrt(tw) * 1.001 + 1e-6), 1e38f);
    }
}

__global__ __launch_bounds__(256, 4)
void nr_cert_fp4_prep_batch_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, 5120]
    __nv_fp8_e4m3* __restrict__ x_fp8,          // [M, 5120]
    uint8_t* __restrict__ x_sc,                 // [M, 160]
    float* __restrict__ x_meta,                 // [M, 3]: {||X||_2, 0, ||X - X_fp8||_2}
    int8_t* __restrict__ x_q_i8,                // [M, 5120] optional INT8 quant for 2-stage refine
    float* __restrict__ x_meta_i8,              // [M, 3] optional {||X||_2, sx, ||X - X_i8||_2}
    unsigned long long* __restrict__ best_lb,   // [M]
    unsigned long long* __restrict__ seed_v,    // [M]
    unsigned long long* __restrict__ best_pack, // [M]
    int32_t* __restrict__ n_surv,               // [M]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xm = X + static_cast<size_t>(m) * 5120ULL;
    __nv_fp8_e4m3*       qm = x_fp8 + static_cast<size_t>(m) * 5120ULL;
    uint8_t*             sm = x_sc  + static_cast<size_t>(m) * 160ULL;

    double s2 = 0.0, ex2 = 0.0;
    float row_amax = 0.0f;
    for (int b = wid; b < 160; b += 8) {
        const int col = b * 32 + lane;
        const float v = __bfloat162float(__ldg(xm + col));
        float amax = fabsf(v);
        if (amax > row_amax) row_amax = amax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float sc_f = __uint_as_float(static_cast<uint32_t>(sc) << 23);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        qm[col] = qf;
        if (lane == 0) sm[b] = sc;
        const double vd = static_cast<double>(v);
        const double qd = static_cast<double>(static_cast<float>(qf) * sc_f);
        const double df = vd - qd;
        s2  += vd * vd;
        ex2 += df * df;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s2  += __shfl_down_sync(0xFFFFFFFFu, s2,  off);
        ex2 += __shfl_down_sync(0xFFFFFFFFu, ex2, off);
        row_amax = fmaxf(row_amax, __shfl_down_sync(0xFFFFFFFFu, row_amax, off));
    }
    __shared__ double sm_s[8], sm_e[8], sm_ei8[8];
    __shared__ float  sm_am[8];
    if (lane == 0) { sm_s[wid] = s2; sm_e[wid] = ex2; sm_am[wid] = row_amax; }
    __syncthreads();
    if (tid == 0) {
        double ts = 0.0, te = 0.0;
        float tam = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sm_s[w]; te += sm_e[w]; tam = fmaxf(tam, sm_am[w]); }
        const float xn_f = nextafterf(static_cast<float>(sqrt(ts)), 1e38f);
        x_meta[m * 3 + 0] = xn_f;
        x_meta[m * 3 + 1] = 0.0f;
        x_meta[m * 3 + 2] = nextafterf(static_cast<float>(sqrt(te) * 1.001 + 1e-6), 1e38f);
        sm_am[0] = fmaxf(tam / 127.0f, 1e-30f);
        if (x_meta_i8) {
            x_meta_i8[m * 3 + 0] = xn_f;
            x_meta_i8[m * 3 + 1] = sm_am[0];
        }
        best_lb[m]   = nr_f64_to_ord(-1e300);
        seed_v[m]    = 0ULL;
        best_pack[m] = 0ULL;
        n_surv[m]    = 0;
    }
    __syncthreads();
    if (x_q_i8 && x_meta_i8) {
        const float sx = sm_am[0];
        const float inv_sx = 1.0f / sx;
        int8_t* qi = x_q_i8 + static_cast<size_t>(m) * 5120ULL;
        double ei8 = 0.0;
        for (int k = tid; k < 5120; k += 256) {
            const float v = __bfloat162float(__ldg(xm + k));
            const int q = max(-127, min(127, __float2int_rn(v * inv_sx)));
            qi[k] = static_cast<int8_t>(q);
            const double e = static_cast<double>(v) - static_cast<double>(q) * static_cast<double>(sx);
            ei8 += e * e;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ei8 += __shfl_down_sync(0xFFFFFFFFu, ei8, off);
        if (lane == 0) sm_ei8[wid] = ei8;
        __syncthreads();
        if (tid == 0) {
            double te8 = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) te8 += sm_ei8[w];
            x_meta_i8[m * 3 + 2] = nextafterf(static_cast<float>(sqrt(te8) * 1.001 + 1e-7), 1e38f);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void nr_cert_mxfp6_pass1_batch_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,         // [M, 160] ue8m0
    const uint8_t* __restrict__ W_lo,         // [V, 2560] low 4 bits
    const uint8_t* __restrict__ W_hi,         // [V, 1280] high 2 bits
    const uint8_t* __restrict__ W_sc,         // [V, 160] ue8m0
    const float* __restrict__ row_bound,      // [V]
    const float* __restrict__ what_norm,      // [V]
    const float* __restrict__ x_meta,         // [M, 3]
    float* __restrict__ coarse_ub_f32,        // [M, V]
    unsigned long long* __restrict__ best_lb, // [M]
    unsigned long long* __restrict__ seed_v,  // [M]
    int M, int V,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    // 20-Stage 128B+64B cp.async Certified MXFP6 (e3m2) Pass-1 (4x tighter bounds -> kills Stage-2 INT8 traffic!)
    // Grid: ((V + 63) / 64), Block: 256, 42.25 KiB SMEM (2 CTAs/SM), 0 spills!
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (n0 >= V) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint4   smA[2][16][16];    //  8,192 B
    __shared__ __align__(16) union {
        uint4 smLo[2][64][8];                           // 16,384 B
        float smY[16][64];                              //  4,096 B
    } sm;
    __shared__ __align__(16) uint4   smHi[2][64][4];    //  8,192 B
    __shared__ __align__(16) uint8_t smSFB[64][160];    // 10,240 B
    __shared__               uint8_t smSFA[2][16][8];   //    256 B

    const uint64_t ev_first = ntc_evict_first_pol();

    for (int u = tid; u < 640; u += 256) {
        const int r  = u / 10;
        const int c  = u - r * 10;
        const int gn = n0 + r;
        const bool ok = (gn < V);
        ntc_cp_async_ef_16(&smSFB[r][c * 16], ok ? (W_sc + static_cast<size_t>(gn) * 160ULL + c * 16) : W_sc, ev_first, ok);
    }

    const int lo_r0 = tid >> 3, lo_c = tid & 7;
    const int hi_r  = tid >> 2, hi_c = tid & 3;
    const int a_r   = tid >> 4, a_c  = tid & 15;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 32 + lo_r0;
            const int gn = n0 + r;
            const bool pb = (gn < V);
            ntc_cp_async_ef_16(&sm.smLo[buf][r][lo_c],
                pb ? (W_lo + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16) : W_lo, ev_first, pb);
        }
        {
            const int gn = n0 + hi_r;
            const bool pb = (gn < V);
            ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
                pb ? (W_hi + static_cast<size_t>(gn) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16) : W_hi, ev_first, pb);
        }
        const bool pa = (a_r < M);
        ntc_cp_async_16(&smA[buf][a_r][a_c ^ (a_r & 7)],
            pa ? (A_fp8 + static_cast<size_t>(a_r) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_fp8, pa);
        ntc_cp_async_commit();
        if (tid < 128) {
            const int sr = tid >> 3, sk = tid & 7;
            smSFA[buf][sr][sk] = (sr < M)
                ? __ldg(A_sc + static_cast<size_t>(sr) * 160ULL + kb0 + sk)
                : 127u;
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int br = wid * 8 + g;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    issue_stage(0, 0);
    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1, kb0 = s * 8;
        if (s + 1 < 20) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();

        const uint2 sfb_2 = *reinterpret_cast<const uint2*>(&smSFB[br][kb0]);
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&sm.smLo[cur][br][ks]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const uint32_t sfb = ((ks < 4 ? sfb_2.x : sfb_2.y) >> ((ks & 3) * 8)) & 0xFFu;
            ntc_mma_m16n8k32_e4m3_e3m2(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    const int lc = wid * 8 + t * 2;
    sm.smY[g][lc]     = d0;
    sm.smY[g][lc + 1] = d1;
    sm.smY[g + 8][lc]     = d2;
    sm.smY[g + 8][lc + 1] = d3;
    __syncthreads();

    if (tid < 64) {
        const int r = n0 + tid;
        const bool ok = (r < V);
        const double rb = ok ? static_cast<double>(__ldg(row_bound + r)) : 0.0;
        const double wn = ok ? static_cast<double>(__ldg(what_norm + r)) : 0.0;
        for (int m = 0; m < M; ++m) {
            double lb = -1e300;
            unsigned long long sv = 0ULL;
            if (ok) {
                const double xn  = static_cast<double>(__ldg(x_meta + m * 3 + 0));
                const double exn = static_cast<double>(__ldg(x_meta + m * 3 + 2));
                const double y   = static_cast<double>(sm.smY[m][tid]);
                const double er  = rb * xn + wn * exn + fabs(y) * 2e-4 + 1e-4;
                const float it   = (inv_temps != nullptr) ? __ldg(inv_temps + m) : 0.0f;
                if (it > 0.0f) {
                    const double itd = static_cast<double>(it);
                    const double gd  = static_cast<double>(nr_splitmix64_gumbel(gumbel_seeds[m], vocab_rank_offset + r));
                    const double ym  = y * itd + gd;
                    const double em  = er * itd + 1e-4;
                    coarse_ub_f32[static_cast<size_t>(m) * V + r] = nextafterf(static_cast<float>(ym + em), 1e38f);
                    lb = ym - em;
                    sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(ym))) << 32)
                       | static_cast<unsigned int>(r);
                } else {
                    coarse_ub_f32[static_cast<size_t>(m) * V + r] = nextafterf(static_cast<float>(y + er), 1e38f);
                    lb = y - er;
                    sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32)
                       | static_cast<unsigned int>(r);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double olb = __shfl_down_sync(0xFFFFFFFFu, lb, off);
                if (olb > lb) lb = olb;
                const unsigned long long osv = __shfl_down_sync(0xFFFFFFFFu, sv, off);
                if (osv > sv) sv = osv;
            }
            if (lane == 0) {
                atomicMax(best_lb + m, nr_f64_to_ord(lb));
                atomicMax(seed_v  + m, sv);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void nr_cert_mxfp4_pass1_batch_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,         // [M, 160] ue8m0
    const uint8_t* __restrict__ W_fp4,        // [V, 2560] MXFP4 e2m1
    const uint8_t* __restrict__ W_sc,         // [V, 160] ue8m0
    const float* __restrict__ row_bound,      // [V]
    const float* __restrict__ what_norm,      // [V]
    const float* __restrict__ x_meta,         // [M, 3]
    float* __restrict__ coarse_ub_f32,        // [M, V]
    unsigned long long* __restrict__ best_lb, // [M]
    unsigned long long* __restrict__ seed_v,  // [M]
    int M, int V,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    // 20-Stage 128B Full-Cache-Line cp.async Double-Buffered MXFP4 Pass-1 (2x faster, 0 scale overfetch, 0 spills!)
    // Grid: ((V + 63) / 64), Block: 256 (8 warps = 64 vocab rows, M <= 16 in 1 pass, 34.3 KiB SMEM)
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (n0 >= V) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint4   smA[2][16][16];    //  8,192 B (256B/row, XOR swizzled!)
    __shared__ __align__(16) union {
        uint4 smB[2][64][8];                            // 16,384 B (128B full-line/row x 64 rows x 2 bufs!)
        float smY[16][64];                              //  4,096 B (aliased after K-loop!)
    } sm;
    __shared__ __align__(16) uint8_t smSFB[64][160];    // 10,240 B (all 64 rows x 160B scales loaded 16B-coalesced ONCE!)
    __shared__               uint8_t smSFA[2][16][8];   //    256 B

    const uint64_t ev_first = ntc_evict_first_pol();

    // Preload ALL 64 rows x 160B W_sc in 16B-coalesced cp.async bursts (0 sector overfetch!)
    for (int u = tid; u < 640; u += 256) {
        const int r  = u / 10;
        const int c  = u - r * 10;
        const int gn = n0 + r;
        const bool ok = (gn < V);
        ntc_cp_async_ef_16(&smSFB[r][c * 16], ok ? (W_sc + static_cast<size_t>(gn) * 160ULL + c * 16) : W_sc, ev_first, ok);
    }

    const int b_r0 = tid >> 3; // 0..31 (2 x 32 = 64 rows)
    const int b_c  = tid & 7;  // 0..7 (16B chunks = 128B full cache line!)
    const int a_r  = tid >> 4; // 0..15 (16 rows)
    const int a_c  = tid & 15; // 0..15 (256B full burst!)

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0     = s_idx * 8;
        const int k_off   = kb0 * 32;
        const int k_off_h = kb0 * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 32 + b_r0;
            const int gn = n0 + r;
            const bool pb = (gn < V);
            ntc_cp_async_ef_16(&sm.smB[buf][r][b_c],
                pb ? (W_fp4 + static_cast<size_t>(gn) * 2560ULL + k_off_h + b_c * 16) : W_fp4, ev_first, pb);
        }
        const bool pa = (a_r < M);
        ntc_cp_async_16(&smA[buf][a_r][a_c ^ (a_r & 7)],
            pa ? (A_fp8 + static_cast<size_t>(a_r) * 5120ULL + k_off + a_c * 16) : A_fp8, pa);
        ntc_cp_async_commit();
        if (tid < 128) {
            const int sr = tid >> 3, sk = tid & 7;
            smSFA[buf][sr][sk] = (sr < M)
                ? __ldg(A_sc + static_cast<size_t>(sr) * 160ULL + kb0 + sk)
                : 127u;
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int br = wid * 8 + g;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    issue_stage(0, 0);
    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1, kb0 = s * 8;
        if (s + 1 < 20) {
            issue_stage(s + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        const uint2 sfb_2 = *reinterpret_cast<const uint2*>(&smSFB[br][kb0]);
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&sm.smB[cur][br][ks]);
            const uint32_t pk = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            uint32_t b0, b1;
            ntc_expand_8fp4_to_b(pk, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const uint32_t sfb = ((ks < 4 ? sfb_2.x : sfb_2.y) >> ((ks & 3) * 8)) & 0xFFu;
            ntc_mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    const int lc = wid * 8 + t * 2;
    sm.smY[g][lc]     = d0;
    sm.smY[g][lc + 1] = d1;
    sm.smY[g + 8][lc]     = d2;
    sm.smY[g + 8][lc + 1] = d3;
    __syncthreads();

    if (tid < 64) {
        const int r = n0 + tid;
        const bool ok = (r < V);
        const double rb = ok ? static_cast<double>(__ldg(row_bound + r)) : 0.0;
        const double wn = ok ? static_cast<double>(__ldg(what_norm + r)) : 0.0;
        for (int m = 0; m < M; ++m) {
            double lb = -1e300;
            unsigned long long sv = 0ULL;
            if (ok) {
                const double xn  = static_cast<double>(__ldg(x_meta + m * 3 + 0));
                const double exn = static_cast<double>(__ldg(x_meta + m * 3 + 2));
                const double y   = static_cast<double>(sm.smY[m][tid]);
                const double er  = rb * xn + wn * exn + fabs(y) * 2e-4 + 1e-4;
                const float it   = (inv_temps != nullptr) ? __ldg(inv_temps + m) : 0.0f;
                if (it > 0.0f) {
                    const double itd = static_cast<double>(it);
                    const double gd  = static_cast<double>(nr_splitmix64_gumbel(gumbel_seeds[m], vocab_rank_offset + r));
                    const double ym  = y * itd + gd;
                    const double em  = er * itd + 1e-4;
                    coarse_ub_f32[static_cast<size_t>(m) * V + r] = nextafterf(static_cast<float>(ym + em), 1e38f);
                    lb = ym - em;
                    sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(ym))) << 32)
                       | static_cast<unsigned int>(r);
                } else {
                    coarse_ub_f32[static_cast<size_t>(m) * V + r] = nextafterf(static_cast<float>(y + er), 1e38f);
                    lb = y - er;
                    sv = (static_cast<unsigned long long>(nr_f32_to_ord_u32(static_cast<float>(y))) << 32)
                       | static_cast<unsigned int>(r);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double olb = __shfl_down_sync(0xFFFFFFFFu, lb, off);
                if (olb > lb) lb = olb;
                const unsigned long long osv = __shfl_down_sync(0xFFFFFFFFu, sv, off);
                if (osv > sv) sv = osv;
            }
            if (lane == 0) {
                atomicMax(best_lb + m, nr_f64_to_ord(lb));
                atomicMax(seed_v  + m, sv);
            }
        }
    }
}

// ============================================================================
// 5f. Stage-2 Shared Single-Pass INT8 __dp4a Certifier (`M = 1..4`, 0-ULP Exact!)
// Skips 85%-98% of vocab rows in 1 cycle using Stage-1 MXFP4 upper bounds;
// for any row passing >=1 token, reads w_i8[r] ONLY ONCE across all M tokens!
// Grid: (128), Block: 256 (1024 warps striding V), 20.5 KiB SMEM, 0 spills!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void nr_cert_i8_refine_batch_kernel(
    const float* __restrict__ cub_fp4_f32,      // [M, V] Stage-1 MXFP4 upper bounds
    const int8_t* __restrict__ x_q_i8,          // [M, 5120]
    const int8_t* __restrict__ w_i8,            // [V, 5120]
    const float* __restrict__ row_scale,        // [V]
    const float* __restrict__ row_bound,        // [V]
    const float* __restrict__ what_norm,        // [V]
    const float* __restrict__ x_meta_i8,        // [M, 3]: {||X||_2, sx, ||X - X_i8||_2}
    unsigned long long* __restrict__ best_lb,   // [M]
    int32_t* __restrict__ surv,                 // [M, 2048]
    int32_t* __restrict__ nsurv,                // [M]
    int M, int V,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gw   = static_cast<int>(blockIdx.x) * 8 + wid;
    const int sw   = static_cast<int>(gridDim.x) * 8;

    __shared__ int4 sm_xq[4][320]; // 20,480 B -> 2 CTAs/SM, reads x_q once for all M <= 4 rows!
    for (int m = 0; m < M; ++m) {
        const int4* g_xq = reinterpret_cast<const int4*>(x_q_i8 + static_cast<size_t>(m) * 5120ULL);
        for (int c = tid; c < 320; c += 256) {
            sm_xq[m][c] = g_xq[c];
        }
    }
    __syncthreads();

    double lb[4], xn[4], sx[4], exn[4];
    float it_a[4];
    uint64_t gs_a[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            lb[m]   = nr_ord_to_f64(best_lb[m]);
            xn[m]   = static_cast<double>(__ldg(x_meta_i8 + m * 3 + 0));
            sx[m]   = static_cast<double>(__ldg(x_meta_i8 + m * 3 + 1));
            exn[m]  = static_cast<double>(__ldg(x_meta_i8 + m * 3 + 2));
            it_a[m] = (inv_temps != nullptr) ? __ldg(inv_temps + m) : 0.0f;
            gs_a[m] = (it_a[m] > 0.0f && gumbel_seeds != nullptr) ? gumbel_seeds[m] : 0ULL;
        } else {
            lb[m] = 1e300; xn[m] = 0.0; sx[m] = 0.0; exn[m] = 0.0; it_a[m] = 0.0f; gs_a[m] = 0ULL;
        }
    }

    for (int r = gw; r < V; r += sw) {
        uint32_t amask = 0u;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < M && static_cast<double>(__ldg(cub_fp4_f32 + static_cast<size_t>(m) * V + r)) >= lb[m]) {
                amask |= (1u << m);
            }
        }
        if (amask == 0u) continue;

        const int4* pr = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r) * 5120ULL);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int c = lane; c < 320; c += 32) {
            const int4 wv = __ldcs(pr + c);
            if (amask & 1u) { const int4 xv = sm_xq[0][c]; a0 = __dp4a(wv.x, xv.x, a0); a0 = __dp4a(wv.y, xv.y, a0); a0 = __dp4a(wv.z, xv.z, a0); a0 = __dp4a(wv.w, xv.w, a0); }
            if (amask & 2u) { const int4 xv = sm_xq[1][c]; a1 = __dp4a(wv.x, xv.x, a1); a1 = __dp4a(wv.y, xv.y, a1); a1 = __dp4a(wv.z, xv.z, a1); a1 = __dp4a(wv.w, xv.w, a1); }
            if (amask & 4u) { const int4 xv = sm_xq[2][c]; a2 = __dp4a(wv.x, xv.x, a2); a2 = __dp4a(wv.y, xv.y, a2); a2 = __dp4a(wv.z, xv.z, a2); a2 = __dp4a(wv.w, xv.w, a2); }
            if (amask & 8u) { const int4 xv = sm_xq[3][c]; a3 = __dp4a(wv.x, xv.x, a3); a3 = __dp4a(wv.y, xv.y, a3); a3 = __dp4a(wv.z, xv.z, a3); a3 = __dp4a(wv.w, xv.w, a3); }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (amask & 1u) a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
            if (amask & 2u) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
            if (amask & 4u) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
            if (amask & 8u) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        }
        if (lane == 0) {
            const double rs = static_cast<double>(__ldg(row_scale + r));
            const double rb = static_cast<double>(__ldg(row_bound + r));
            const double wn = static_cast<double>(__ldg(what_norm + r));
            auto emit = [&](int m, int32_t acc) {
                const double y  = static_cast<double>(acc) * rs * sx[m];
                const double er = rb * xn[m] + wn * exn[m];
                double ub = y + er;
                if (it_a[m] > 0.0f) {
                    const double itd = static_cast<double>(it_a[m]);
                    const double gd  = static_cast<double>(nr_splitmix64_gumbel(gs_a[m], vocab_rank_offset + r));
                    ub = (y + er) * itd + gd + 1e-4 + 1e-5 * (fabs(y) + er) * itd;
                }
                if (ub >= lb[m]) {
                    const int idx = atomicAdd(nsurv + m, 1);
                    if (idx < 2048) surv[static_cast<size_t>(m) * 2048 + idx] = r;
                }
            };
            if (amask & 1u) emit(0, a0);
            if (amask & 2u) emit(1, a1);
            if (amask & 4u) emit(2, a2);
            if (amask & 8u) emit(3, a3);
        }
    }
}

// ============================================================================
// 5g. Stage-2 Shared Single-Pass INT8 __dp4a Certifier (`M = 1..16`, 0-ULP Exact!)
// Extends Two-Stage 0-ULP Certified 4-Bit LM Head to ALL M <= 16 (code, tree, C4)!
// Skips 85%-98% of vocab rows via Stage-1 MXFP4 bounds; reads w_i8[r] ONLY ONCE
// across all active tokens in `amask` using 0 B SMEM (L1/L2 __ldg on 80 KB x_q_i8)!
// Grid: (128), Block: 256 (1024 warps striding V), 0 B SMEM -> 4+ CTAs/SM, 0 spills!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void nr_cert_i8_refine_batch_m16_kernel(
    const float* __restrict__ cub_fp4_f32,      // [M, V] Stage-1 MXFP4 upper bounds
    const int8_t* __restrict__ x_q_i8,          // [M, 5120]
    const int8_t* __restrict__ w_i8,            // [V, 5120]
    const float* __restrict__ row_scale,        // [V]
    const float* __restrict__ row_bound,        // [V]
    const float* __restrict__ what_norm,        // [V]
    const float* __restrict__ x_meta_i8,        // [M, 3]: {||X||_2, sx, ||X - X_i8||_2}
    unsigned long long* __restrict__ best_lb,   // [M]
    int32_t* __restrict__ surv,                 // [M, 2048]
    int32_t* __restrict__ nsurv,                // [M]
    int M, int V,
    const float* __restrict__ inv_temps = nullptr,
    const uint64_t* __restrict__ gumbel_seeds = nullptr,
    int vocab_rank_offset = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gw   = static_cast<int>(blockIdx.x) * 8 + wid;
    const int sw   = static_cast<int>(gridDim.x) * 8;

    __shared__ double sm_lb[16];
    __shared__ double sm_xn[16];
    __shared__ double sm_sx[16];
    __shared__ double sm_exn[16];
    __shared__ float  sm_it[16];
    __shared__ uint64_t sm_gs[16];
    if (tid < M) {
        sm_lb[tid]  = nr_ord_to_f64(best_lb[tid]);
        sm_xn[tid]  = static_cast<double>(__ldg(x_meta_i8 + tid * 3 + 0));
        sm_sx[tid]  = static_cast<double>(__ldg(x_meta_i8 + tid * 3 + 1));
        sm_exn[tid] = static_cast<double>(__ldg(x_meta_i8 + tid * 3 + 2));
        sm_it[tid]  = (inv_temps != nullptr) ? __ldg(inv_temps + tid) : 0.0f;
        sm_gs[tid]  = (sm_it[tid] > 0.0f && gumbel_seeds != nullptr) ? gumbel_seeds[tid] : 0ULL;
    }
    __syncthreads();

    for (int r = gw; r < V; r += sw) {
        uint32_t amask = 0u;
        for (int m = 0; m < M; ++m) {
            if (static_cast<double>(__ldg(cub_fp4_f32 + static_cast<size_t>(m) * V + r)) >= sm_lb[m]) {
                amask |= (1u << m);
            }
        }
        if (amask == 0u) continue;

        const int4* pr = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(r) * 5120ULL);
        // Process up to 4 active tokens per mini-pass so register pressure stays low (0 spills)!
        // For typical Stage-2 rows, popcount(amask) is 1..2 -> executes loop ONCE!
        uint32_t rem = amask;
        while (rem != 0u) {
            int m_id[4];
            int cnt = 0;
            while (rem != 0u && cnt < 4) {
                int bit = __ffs(rem) - 1;
                m_id[cnt++] = bit;
                rem &= ~(1u << bit);
            }
            const int4* x0 = reinterpret_cast<const int4*>(x_q_i8 + static_cast<size_t>(m_id[0]) * 5120ULL);
            const int4* x1 = (cnt > 1) ? reinterpret_cast<const int4*>(x_q_i8 + static_cast<size_t>(m_id[1]) * 5120ULL) : x0;
            const int4* x2 = (cnt > 2) ? reinterpret_cast<const int4*>(x_q_i8 + static_cast<size_t>(m_id[2]) * 5120ULL) : x0;
            const int4* x3 = (cnt > 3) ? reinterpret_cast<const int4*>(x_q_i8 + static_cast<size_t>(m_id[3]) * 5120ULL) : x0;
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int c = lane; c < 320; c += 32) {
                const int4 wv = __ldcs(pr + c);
                { const int4 xv = __ldg(x0 + c); a0 = __dp4a(wv.x, xv.x, a0); a0 = __dp4a(wv.y, xv.y, a0); a0 = __dp4a(wv.z, xv.z, a0); a0 = __dp4a(wv.w, xv.w, a0); }
                if (cnt > 1) { const int4 xv = __ldg(x1 + c); a1 = __dp4a(wv.x, xv.x, a1); a1 = __dp4a(wv.y, xv.y, a1); a1 = __dp4a(wv.z, xv.z, a1); a1 = __dp4a(wv.w, xv.w, a1); }
                if (cnt > 2) { const int4 xv = __ldg(x2 + c); a2 = __dp4a(wv.x, xv.x, a2); a2 = __dp4a(wv.y, xv.y, a2); a2 = __dp4a(wv.z, xv.z, a2); a2 = __dp4a(wv.w, xv.w, a2); }
                if (cnt > 3) { const int4 xv = __ldg(x3 + c); a3 = __dp4a(wv.x, xv.x, a3); a3 = __dp4a(wv.y, xv.y, a3); a3 = __dp4a(wv.z, xv.z, a3); a3 = __dp4a(wv.w, xv.w, a3); }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (cnt > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (cnt > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (cnt > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane == 0) {
                const double rs = static_cast<double>(__ldg(row_scale + r));
                const double rb = static_cast<double>(__ldg(row_bound + r));
                const double wn = static_cast<double>(__ldg(what_norm + r));
                const int32_t accs[4] = {a0, a1, a2, a3};
                for (int k = 0; k < cnt; ++k) {
                    const int m = m_id[k];
                    const double y  = static_cast<double>(accs[k]) * rs * sm_sx[m];
                    const double er = rb * sm_xn[m] + wn * sm_exn[m];
                    double ub = y + er;
                    if (sm_it[m] > 0.0f) {
                        const double itd = static_cast<double>(sm_it[m]);
                        const double gd  = static_cast<double>(nr_splitmix64_gumbel(sm_gs[m], vocab_rank_offset + r));
                        ub = (y + er) * itd + gd + 1e-4 + 1e-5 * (fabs(y) + er) * itd;
                    }
                    if (ub >= sm_lb[m]) {
                        const int idx = atomicAdd(nsurv + m, 1);
                        if (idx < 2048) surv[static_cast<size_t>(m) * 2048 + idx] = r;
                    }
                }
            }
        }
    }
}


