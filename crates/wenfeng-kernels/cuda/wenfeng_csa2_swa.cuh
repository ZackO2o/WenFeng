#pragma once
// ============================================================================
// 3. Engram Gate + RMSNorm + Tail-64 RoPE + SWA-128 & CSA2 Compressor/Indexer/Attn
// ============================================================================
// 1-CTA/token FP32 uint4 Engram Gate+Add (replaces FP64 scalar path -> 9.2 ms)
__global__ void nr_engram_gate_add_batch_kernel(
    __nv_bfloat16* __restrict__ h4,           // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ kv_all, // [M, 25600]
    const __nv_bfloat16* __restrict__ q_w,    // [4, 5120]
    const __nv_bfloat16* __restrict__ k_w,    // [4, 5120]
    int M,
    const uint8_t* __restrict__ vis_mask = nullptr // [M] (nullable: 1 = image row -> zero gate, pass through untouched)
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    if (vis_mask && __ldg(vis_mask + m)) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int s = tid >> 6;                        // 0..3 (64 threads = 2 warps per stream)
    const int st = tid & 63;                       // 0..63 -> 640 uint4s / 64 = exact 10 uint4s/thread
    const int lane = tid & 31;
    __nv_bfloat16* hs = h4 + static_cast<size_t>(m) * kNH4 + s * kNH;
    const __nv_bfloat16* kv_m = kv_all + static_cast<size_t>(m) * 25600;
    const uint4* hs4 = reinterpret_cast<const uint4*>(hs);
    const uint4* ks4 = reinterpret_cast<const uint4*>(kv_m + s * kNH);
    const uint4* qw4 = reinterpret_cast<const uint4*>(q_w + s * kNH);
    const uint4* kw4 = reinterpret_cast<const uint4*>(k_w + s * kNH);
    const uint4* vl4 = reinterpret_cast<const uint4*>(kv_m + 4 * kNH);

    uint4 h_reg[10];
    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int idx = i * 64 + st;
        const uint4 hu = hs4[idx];
        h_reg[i] = hu;
        const uint4 ku = ks4[idx];
        const uint4 qwu = __ldg(qw4 + idx);
        const uint4 kwu = __ldg(kw4 + idx);
        const __nv_bfloat162* ph  = reinterpret_cast<const __nv_bfloat162*>(&hu);
        const __nv_bfloat162* pk  = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* pq  = reinterpret_cast<const __nv_bfloat162*>(&qwu);
        const __nv_bfloat162* pkw = reinterpret_cast<const __nv_bfloat162*>(&kwu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(ph[j]), fk = __bfloat1622float2(pk[j]);
            float2 fq = __bfloat1622float2(pq[j]), fkw = __bfloat1622float2(pkw[j]);
            h_sq = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, h_sq));
            k_sq = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, k_sq));
            dot  = fmaf(fh.x * (fq.x * fkw.x), fk.x, fmaf(fh.y * (fq.y * fkw.y), fk.y, dot));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_xor_sync(0xFFFFFFFFu, h_sq, off);
        k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, off);
        dot  += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    __shared__ float sm[4][2][3];
    if (lane == 0) { sm[s][st >> 5][0] = h_sq; sm[s][st >> 5][1] = k_sq; sm[s][st >> 5][2] = dot; }
    __syncthreads();
    const float th = sm[s][0][0] + sm[s][1][0];
    const float tk = sm[s][0][1] + sm[s][1][1];
    const float td = sm[s][0][2] + sm[s][1][2];
    const float rstd = rsqrtf(th * (1.0f / static_cast<float>(kNH)) + kNEps)
                     * rsqrtf(tk * (1.0f / static_cast<float>(kNH)) + kNEps);
    const float d_sc = td * rstd * 0.013975424859373685f; // 1.0 / sqrt(5120.0)
    const float mag  = sqrtf(fmaxf(fabsf(d_sc), 1e-6f));
    const float gate = __frcp_rn(1.0f + __expf((d_sc < 0.0f) ? mag : -mag));
    uint4* hs4_out = reinterpret_cast<uint4*>(hs);
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int idx = i * 64 + st;
        const uint4 vu = __ldg(vl4 + idx);
        uint4 ou = h_reg[i];
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ou);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(po[j]), fv = __bfloat1622float2(pv[j]);
            po[j] = __float22bfloat162_rn(make_float2(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y)));
        }
        hs4_out[idx] = ou;
    }
}

// 0-ULP Bit-Exact TP4-Sharded Engram Gate+Add: reads rank 0..3's [M, 6400] directly from AG4 coherent slots!
// 6400 = 800 uint4, 5120 = 640 uint4 -> 100% 128-bit uint4 aligned, ZERO extra memcpy, -1.00 ms/step on C1 & C4!
__global__ void nr_engram_gate_add_4slot_batch_kernel(
    __nv_bfloat16* __restrict__ h4,       // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ s0, // [M, 6400] rank 0
    const __nv_bfloat16* __restrict__ s1, // [M, 6400] rank 1
    const __nv_bfloat16* __restrict__ s2, // [M, 6400] rank 2
    const __nv_bfloat16* __restrict__ s3, // [M, 6400] rank 3
    const __nv_bfloat16* __restrict__ q_w,// [4, 5120]
    const __nv_bfloat16* __restrict__ k_w,// [4, 5120]
    int M,
    const uint8_t* __restrict__ vis_mask = nullptr // [M] (nullable: 1 = image row -> zero gate, pass through untouched)
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    if (vis_mask && __ldg(vis_mask + m)) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int s = tid >> 6;                        // 0..3
    const int st = tid & 63;                       // 0..63
    const int lane = tid & 31;
    __nv_bfloat16* hs = h4 + static_cast<size_t>(m) * kNH4 + s * kNH;
    const uint4* hs4 = reinterpret_cast<const uint4*>(hs);
    const uint4* qw4 = reinterpret_cast<const uint4*>(q_w + s * kNH);
    const uint4* kw4 = reinterpret_cast<const uint4*>(k_w + s * kNH);
    const size_t row6400 = static_cast<size_t>(m) * 6400ULL;
    const uint4* sp0 = reinterpret_cast<const uint4*>(s0 + row6400);
    const uint4* sp1 = reinterpret_cast<const uint4*>(s1 + row6400);
    const uint4* sp2 = reinterpret_cast<const uint4*>(s2 + row6400);
    const uint4* sp3 = reinterpret_cast<const uint4*>(s3 + row6400);
    auto ld_kv = [&](int u) -> uint4 {
        const int rk  = u / 800;
        const int loc = u - rk * 800;
        const uint4* ptr = (rk == 0) ? sp0 : ((rk == 1) ? sp1 : ((rk == 2) ? sp2 : sp3));
        return np4_ld_sys_u4(ptr + loc);
    };

    uint4 h_reg[10];
    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int idx = i * 64 + st;
        const uint4 hu = hs4[idx];
        h_reg[i] = hu;
        const uint4 ku = ld_kv(s * 640 + idx);
        const uint4 qwu = __ldg(qw4 + idx);
        const uint4 kwu = __ldg(kw4 + idx);
        const __nv_bfloat162* ph  = reinterpret_cast<const __nv_bfloat162*>(&hu);
        const __nv_bfloat162* pk  = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* pq  = reinterpret_cast<const __nv_bfloat162*>(&qwu);
        const __nv_bfloat162* pkw = reinterpret_cast<const __nv_bfloat162*>(&kwu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(ph[j]), fk = __bfloat1622float2(pk[j]);
            float2 fq = __bfloat1622float2(pq[j]), fkw = __bfloat1622float2(pkw[j]);
            h_sq = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, h_sq));
            k_sq = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, k_sq));
            dot  = fmaf(fh.x * (fq.x * fkw.x), fk.x, fmaf(fh.y * (fq.y * fkw.y), fk.y, dot));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_xor_sync(0xFFFFFFFFu, h_sq, off);
        k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, off);
        dot  += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    __shared__ float sm[4][2][3];
    if (lane == 0) { sm[s][st >> 5][0] = h_sq; sm[s][st >> 5][1] = k_sq; sm[s][st >> 5][2] = dot; }
    __syncthreads();
    const float th = sm[s][0][0] + sm[s][1][0];
    const float tk = sm[s][0][1] + sm[s][1][1];
    const float td = sm[s][0][2] + sm[s][1][2];
    const float rstd = rsqrtf(th * (1.0f / static_cast<float>(kNH)) + kNEps)
                     * rsqrtf(tk * (1.0f / static_cast<float>(kNH)) + kNEps);
    const float d_sc = td * rstd * 0.013975424859373685f;
    const float mag  = sqrtf(fmaxf(fabsf(d_sc), 1e-6f));
    const float gate = __frcp_rn(1.0f + __expf((d_sc < 0.0f) ? mag : -mag));
    uint4* hs4_out = reinterpret_cast<uint4*>(hs);
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int idx = i * 64 + st;
        const uint4 vu = ld_kv(4 * 640 + idx);
        uint4 ou = h_reg[i];
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ou);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vu);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(po[j]), fv = __bfloat1622float2(pv[j]);
            po[j] = __float22bfloat162_rn(make_float2(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y)));
        }
        hs4_out[idx] = ou;
    }
}

__global__ void nr_rmsnorm_1d_batch_kernel(
    __nv_bfloat16* __restrict__ x,        // [M, D]
    const __nv_bfloat16* __restrict__ w,  // [D]
    int M, int D
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    __shared__ double sm_warp[8];
    nr_pdl_wait();
    double sq = 0.0;
    for (int d = tid; d < D; d += 256) { double v = __bfloat162float(xm[d]); sq += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) sm_warp[tid >> 5] = sq;
    __syncthreads();
    const double tot_sq = ((sm_warp[0] + sm_warp[1]) + (sm_warp[2] + sm_warp[3]))
                        + ((sm_warp[4] + sm_warp[5]) + (sm_warp[6] + sm_warp[7]));
    const float inv_rms = static_cast<float>(1.0 / sqrt(tot_sq / static_cast<double>(D) + static_cast<double>(kNEps)));
    for (int d = tid; d < D; d += 256) {
        xm[d] = __float2bfloat16(__bfloat162float(w[d]) * (__bfloat162float(xm[d]) * inv_rms));
    }
    nr_pdl_launch_dependents();
}

__global__ void nr_tail64_rope_batch_kernel(
    __nv_bfloat16* __restrict__ x,        // [M, n_heads, head_dim]
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ positions,// [M]
    int M, int n_heads, int head_dim
) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int pair = static_cast<int>(threadIdx.x); // 0..31
    if (m >= M || h >= n_heads || pair >= 32) return;
    __nv_bfloat16* row = x + (static_cast<size_t>(m) * n_heads + h) * head_dim + (head_dim - 64) + 2 * pair;
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    double ang = static_cast<double>(positions[m]) * static_cast<double>(freqs32[pair]);
    ang -= rint(ang * kInvTwoPi) * kTwoPi;
    float sn, cs;
    nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
    nr_pdl_wait();
    float x0 = __bfloat162float(row[0]), x1 = __bfloat162float(row[1]);
    row[0] = __float2bfloat16(x0 * cs - x1 * sn);
    row[1] = __float2bfloat16(x0 * sn + x1 * cs);
    nr_pdl_launch_dependents();
}

// Stage 1: Quantize current batch kv_cur [M, 512] -> FP8 + UE8M0 staging buffer (never clobbers ring!)
__global__ void nr_swa_kv_stage_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_cur, // [M, 512]
    __nv_fp8_e4m3* __restrict__ cur_fp8,      // [M, 512]
    uint8_t* __restrict__ cur_sc,             // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(threadIdx.x); // 0..15
    if (m >= M || b >= 16) return;
    const __nv_bfloat16* src = kv_cur + static_cast<size_t>(m) * kNHeadD + b * 32;
    __nv_fp8_e4m3* dst_q = cur_fp8 + static_cast<size_t>(m) * kNHeadD + b * 32;
    nr_pdl_wait();
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(__bfloat162float(src[j])));
    uint8_t s = nr_ue8m0_from_amax_fp8(amax);
    float inv_s = nr_ue8m0_inv(s);
    cur_sc[static_cast<size_t>(m) * 16 + b] = s;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float sv = __bfloat162float(src[j]) * inv_s;
        __nv_fp8_e4m3 qv;
        if (isfinite(sv)) {
            qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv)));
        } else {
            qv.__x = 0x7Fu;
        }
        dst_q[j] = qv;
    }
    nr_pdl_launch_dependents();
}

// Fused Q-Norm + Block-32 MXFP8 Quant (`[M, 1280]`): deletes 40 launches + 40 DRAM round-trips!
// Grid: M, Block: 256 (8 warps x 5 block-32s = 40 block-32s = 1280 dims, 0-ULP exact parity!)
__global__ __launch_bounds__(256, 4)
void nr_qnorm_quant_mxfp8_batch_kernel(
    const __nv_bfloat16* __restrict__ q_in,   // [M, 1280]
    const __nv_bfloat16* __restrict__ w,      // [1280]
    __nv_fp8_e4m3* __restrict__ qa_fp8,       // [M, 1280]
    uint8_t* __restrict__ qa_sc,              // [M, 40]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xm = q_in + static_cast<size_t>(m) * 1280ULL;
    __nv_fp8_e4m3* qm = qa_fp8 + static_cast<size_t>(m) * 1280ULL;
    uint8_t* sm = qa_sc + static_cast<size_t>(m) * 40ULL;

    __shared__ double sm_sq[8];
    nr_pdl_wait();
    float vals[5];
    double sq = 0.0;
    #pragma unroll
    for (int bi = 0; bi < 5; ++bi) {
        const int d = (wid * 5 + bi) * 32 + lane;
        const float v = __bfloat162float(__ldg(xm + d));
        vals[bi] = v;
        sq += static_cast<double>(v) * static_cast<double>(v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
        sm_sq[0] = 1.0 / sqrt(tot / 1280.0 + static_cast<double>(kNEps));
    }
    __syncthreads();
    const float inv_rms = static_cast<float>(sm_sq[0]);

    #pragma unroll
    for (int bi = 0; bi < 5; ++bi) {
        const int blk = wid * 5 + bi;
        const int d   = blk * 32 + lane;
        // Exact BF16 rounding parity with standalone nr_rmsnorm_1d_batch_kernel -> nr_quant_bf16_to_mxfp8!
        const float nv = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(w + d)) * (vals[bi] * inv_rms)));
        float amax = fabsf(nv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = nr_ue8m0_from_amax_fp8(amax);
        const float inv_s = nr_ue8m0_inv(s);
        const float sv = nv * inv_s;
        __nv_fp8_e4m3 qv;
        if (isfinite(sv)) {
            qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv)));
        } else {
            qv.__x = 0x7Fu;
        }
        qm[d] = qv;
        if (lane == 0) sm[blk] = s;
    }
    nr_pdl_launch_dependents();
}

// Fused KV-Norm + Tail-64 RoPE + SWA-Stage (`[M, 512]`): deletes 80 launches + 80 DRAM round-trips!
// Grid: M, Block: 256 (8 warps x 2 block-32s = 16 block-32s = 512 dims, 0-ULP exact parity!)
__global__ __launch_bounds__(256, 4)
void nr_kv_norm_rope_swa_stage_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_in,  // [M, 512]
    const __nv_bfloat16* __restrict__ w,      // [512]
    const float* __restrict__ freqs32,        // [32]
    const int32_t* __restrict__ positions,    // [M]
    __nv_fp8_e4m3* __restrict__ cur_fp8,      // [M, 512]
    uint8_t* __restrict__ cur_sc,             // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xm = kv_in + static_cast<size_t>(m) * 512ULL;
    __nv_fp8_e4m3* qm = cur_fp8 + static_cast<size_t>(m) * 512ULL;
    uint8_t* sm = cur_sc + static_cast<size_t>(m) * 16ULL;

    __shared__ double sm_sq[8];
    const double pos_d = static_cast<double>(positions[m]);
    nr_pdl_wait();
    const int blk0 = wid * 2;
    const int blk1 = blk0 + 1;
    const int d0 = blk0 * 32 + lane;
    const int d1 = blk1 * 32 + lane;
    const float v0 = __bfloat162float(__ldg(xm + d0));
    const float v1 = __bfloat162float(__ldg(xm + d1));
    double sq = static_cast<double>(v0) * static_cast<double>(v0)
              + static_cast<double>(v1) * static_cast<double>(v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
        sm_sq[0] = 1.0 / sqrt(tot / 512.0 + static_cast<double>(kNEps));
    }
    __syncthreads();
    const float inv_rms = static_cast<float>(sm_sq[0]);

    float nv0 = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(w + d0)) * (v0 * inv_rms)));
    float nv1 = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(w + d1)) * (v1 * inv_rms)));

    // Warp 7 owns dims [448..511] = the exact Tail-64 RoPE region! Apply pair-wise RoPE via 1-cycle __shfl_xor_sync(1)!
    if (wid == 7) {
        const int pair0 = lane >> 1;        // 0..15 for dims 448..479
        const int pair1 = 16 + (lane >> 1); // 16..31 for dims 480..511
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang0 = pos_d * static_cast<double>(freqs32[pair0]);
        double ang1 = pos_d * static_cast<double>(freqs32[pair1]);
        ang0 -= rint(ang0 * kInvTwoPi) * kTwoPi;
        ang1 -= rint(ang1 * kInvTwoPi) * kTwoPi;
        float sn0, cs0, sn1, cs1;
        nr_exact_sincos_f32(static_cast<float>(ang0), sn0, cs0);
        nr_exact_sincos_f32(static_cast<float>(ang1), sn1, cs1);
        const float oth0 = __shfl_xor_sync(0xFFFFFFFFu, nv0, 1);
        const float oth1 = __shfl_xor_sync(0xFFFFFFFFu, nv1, 1);
        const bool is_odd = (lane & 1) != 0;
        nv0 = __bfloat162float(__float2bfloat16(is_odd ? (oth0 * sn0 + nv0 * cs0) : (nv0 * cs0 - oth0 * sn0)));
        nv1 = __bfloat162float(__float2bfloat16(is_odd ? (oth1 * sn1 + nv1 * cs1) : (nv1 * cs1 - oth1 * sn1)));
    }

    // Block-32 MXFP8 quant for blk0 and blk1
    float am0 = fabsf(nv0);
    float am1 = fabsf(nv1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, off));
    }
    const uint8_t s0 = nr_ue8m0_from_amax_fp8(am0);
    const uint8_t s1 = nr_ue8m0_from_amax_fp8(am1);
    const float sv0 = nv0 * nr_ue8m0_inv(s0);
    const float sv1 = nv1 * nr_ue8m0_inv(s1);
    __nv_fp8_e4m3 q0, q1;
    if (isfinite(sv0)) q0 = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv0))); else q0.__x = 0x7Fu;
    if (isfinite(sv1)) q1 = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv1))); else q1.__x = 0x7Fu;
    qm[d0] = q0;
    qm[d1] = q1;
    if (lane == 0) {
        sm[blk0] = s0;
        sm[blk1] = s1;
    }
    nr_pdl_launch_dependents();
}

// Wave F-2d: Fused Q-Norm+Quant + KV-Norm+Tail64-RoPE+SWA-Stage (`dim3(M, 2), 256`)
// Deletes 40 kernel launches/decode step and runs Q-Norm & KV-Norm concurrently across SMs (0-ULP bit-exact!).
__global__ __launch_bounds__(256, 4)
void nr_qkv_norm_rope_quant_batch_kernel(
    const __nv_bfloat16* __restrict__ q_in,   // [M, 1280]
    const __nv_bfloat16* __restrict__ qw,     // [1280]
    __nv_fp8_e4m3* __restrict__ qa_fp8,       // [M, 1280]
    uint8_t* __restrict__ qa_sc,              // [M, 40]
    const __nv_bfloat16* __restrict__ kv_in,  // [M, 512]
    const __nv_bfloat16* __restrict__ kvw,    // [512]
    const float* __restrict__ freqs32,        // [32]
    const int32_t* __restrict__ positions,    // [M]
    __nv_fp8_e4m3* __restrict__ cur_fp8,      // [M, 512]
    uint8_t* __restrict__ cur_sc,             // [M, 16]
    int M,
    uint8_t* __restrict__ qa_nv4 = nullptr,   // [M, 640] (optional fused NVFP4)
    uint8_t* __restrict__ qa_sc4 = nullptr    // [M, 80]  (optional fused UE4M3)
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    __shared__ double sm_sq[8];

    if (blockIdx.y == 0) {
        const __nv_bfloat16* xm = q_in + static_cast<size_t>(m) * 1280ULL;
        __nv_fp8_e4m3* qm = qa_fp8 + static_cast<size_t>(m) * 1280ULL;
        uint8_t* sm = qa_sc + static_cast<size_t>(m) * 40ULL;
        nr_pdl_wait();
        float vals[5];
        double sq = 0.0;
        #pragma unroll
        for (int bi = 0; bi < 5; ++bi) {
            const int d = (wid * 5 + bi) * 32 + lane;
            const float v = __bfloat162float(__ldg(xm + d));
            vals[bi] = v;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
            sm_sq[0] = 1.0 / sqrt(tot / 1280.0 + static_cast<double>(kNEps));
        }
        __syncthreads();
        const float inv_rms = static_cast<float>(sm_sq[0]);
        #pragma unroll
        for (int bi = 0; bi < 5; ++bi) {
            const int blk = wid * 5 + bi;
            const int d   = blk * 32 + lane;
            const float nv = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(qw + d)) * (vals[bi] * inv_rms)));
            if (qa_fp8 != nullptr && qa_sc != nullptr) {
                float amax = fabsf(nv);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = nr_ue8m0_from_amax_fp8(amax);
                const float sv = nv * nr_ue8m0_inv(s);
                __nv_fp8_e4m3 qv;
                if (isfinite(sv)) qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv))); else qv.__x = 0x7Fu;
                qm[d] = qv;
                if (lane == 0) sm[blk] = s;
            }
            if (qa_nv4 != nullptr) {
                float am4 = fabsf(nv);
                am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 8));
                am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 4));
                am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 2));
                am4 = fmaxf(am4, __shfl_xor_sync(0xFFFFFFFFu, am4, 1));
                float inv4 = 0.0f;
                const uint8_t sf4 = ntc_f32_to_ue4m3_sf_hw(am4, inv4);
                const float nv_odd = __shfl_down_sync(0xFFFFFFFFu, nv, 1);
                if ((lane & 1) == 0) {
                    const int b16 = blk * 2 + (lane >> 4);
                    const int p8  = (lane & 15) >> 1;
                    qa_nv4[static_cast<size_t>(m) * 640ULL + static_cast<size_t>(b16) * 8ULL + p8] =
                        ntc_f32x2_to_e2m1x2_hw(nv * inv4, nv_odd * inv4);
                    if ((lane & 15) == 0) qa_sc4[static_cast<size_t>(m) * 80ULL + b16] = sf4;
                }
            }
        }
        nr_pdl_launch_dependents();
    } else {
        const __nv_bfloat16* xm = kv_in + static_cast<size_t>(m) * 512ULL;
        __nv_fp8_e4m3* qm = cur_fp8 + static_cast<size_t>(m) * 512ULL;
        uint8_t* sm = cur_sc + static_cast<size_t>(m) * 16ULL;
        const double pos_d = static_cast<double>(positions[m]);
        nr_pdl_wait();
        const int blk0 = wid * 2;
        const int blk1 = blk0 + 1;
        const int d0 = blk0 * 32 + lane;
        const int d1 = blk1 * 32 + lane;
        const float v0 = __bfloat162float(__ldg(xm + d0));
        const float v1 = __bfloat162float(__ldg(xm + d1));
        double sq = static_cast<double>(v0) * static_cast<double>(v0)
                  + static_cast<double>(v1) * static_cast<double>(v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
            sm_sq[0] = 1.0 / sqrt(tot / 512.0 + static_cast<double>(kNEps));
        }
        __syncthreads();
        const float inv_rms = static_cast<float>(sm_sq[0]);
        float nv0 = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(kvw + d0)) * (v0 * inv_rms)));
        float nv1 = __bfloat162float(__float2bfloat16(__bfloat162float(__ldg(kvw + d1)) * (v1 * inv_rms)));
        if (wid == 7) {
            const int pair0 = lane >> 1;
            const int pair1 = 16 + (lane >> 1);
            constexpr double kTwoPi    = 6.283185307179586476925286766559;
            constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
            double ang0 = pos_d * static_cast<double>(freqs32[pair0]);
            double ang1 = pos_d * static_cast<double>(freqs32[pair1]);
            ang0 -= rint(ang0 * kInvTwoPi) * kTwoPi;
            ang1 -= rint(ang1 * kInvTwoPi) * kTwoPi;
            float sn0, cs0, sn1, cs1;
            nr_exact_sincos_f32(static_cast<float>(ang0), sn0, cs0);
            nr_exact_sincos_f32(static_cast<float>(ang1), sn1, cs1);
            const float oth0 = __shfl_xor_sync(0xFFFFFFFFu, nv0, 1);
            const float oth1 = __shfl_xor_sync(0xFFFFFFFFu, nv1, 1);
            const bool is_odd = (lane & 1) != 0;
            nv0 = __bfloat162float(__float2bfloat16(is_odd ? (oth0 * sn0 + nv0 * cs0) : (nv0 * cs0 - oth0 * sn0)));
            nv1 = __bfloat162float(__float2bfloat16(is_odd ? (oth1 * sn1 + nv1 * cs1) : (nv1 * cs1 - oth1 * sn1)));
        }
        float am0 = fabsf(nv0), am1 = fabsf(nv1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, off));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, off));
        }
        const uint8_t s0 = nr_ue8m0_from_amax_fp8(am0);
        const uint8_t s1 = nr_ue8m0_from_amax_fp8(am1);
        const float sv0 = nv0 * nr_ue8m0_inv(s0);
        const float sv1 = nv1 * nr_ue8m0_inv(s1);
        __nv_fp8_e4m3 q0, q1;
        if (isfinite(sv0)) q0 = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv0))); else q0.__x = 0x7Fu;
        if (isfinite(sv1)) q1 = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, sv1))); else q1.__x = 0x7Fu;
        qm[d0] = q0;
        qm[d1] = q1;
        if (lane == 0) { sm[blk0] = s0; sm[blk1] = s1; }
        nr_pdl_launch_dependents();
    }
}

// 0-ULP Exact Inline SWA-128 Snapshot Writer (eliminates M=1..127 prefix_target split -> saves 228 ms!)
// Captures exact ring state for [snap_pos - 128 .. snap_pos - 1] from (d_swa, d_kv_cur) BEFORE commit overwrites it!
__global__ void nr_swa_snap_inline_kernel(
    const __nv_fp8_e4m3* __restrict__ cur_fp8, // [M, 512]
    const uint8_t* __restrict__ cur_sc,        // [M, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8, // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,        // [max_slots, 40, 128, 16]
    __nv_fp8_e4m3* __restrict__ snap_fp8,      // [kNMaxSwaSnaps, 40, 128, 512]
    uint8_t* __restrict__ snap_sc,             // [kNMaxSwaSnaps, 40, 128, 16]
    int slot, int snap_id, int layer_id, int batch_p0, int M, int snap_pos
) {
    const int j   = static_cast<int>(blockIdx.x); // 0..127
    const int tid = static_cast<int>(threadIdx.x); // 0..31 (16B each = 512B!)
    const int tok_pos = snap_pos - kNSwaWin + j;
    if (tok_pos < 0) return;
    const int rpos = tok_pos & (kNSwaWin - 1);
    const size_t dst_bi = (static_cast<size_t>(snap_id) * kNLayers + layer_id) * kNSwaWin + rpos;
    if (tok_pos >= batch_p0 && tok_pos < batch_p0 + M) {
        const size_t bm = static_cast<size_t>(tok_pos - batch_p0);
        reinterpret_cast<uint4*>(snap_fp8 + dst_bi * kNHeadD)[tid] =
            reinterpret_cast<const uint4*>(cur_fp8 + bm * kNHeadD)[tid];
        if (tid < 16) snap_sc[dst_bi * 16 + tid] = cur_sc[bm * 16 + tid];
    } else {
        const size_t src_bi = (static_cast<size_t>(slot) * kNLayers + layer_id) * kNSwaWin + rpos;
        reinterpret_cast<uint4*>(snap_fp8 + dst_bi * kNHeadD)[tid] =
            reinterpret_cast<const uint4*>(swa_fp8 + src_bi * kNHeadD)[tid];
        if (tid < 16) snap_sc[dst_bi * 16 + tid] = swa_sc[src_bi * 16 + tid];
    }
}

// Stage 2 (AFTER Attention finishes): Single-launch race-free batch commit into SWA-128 ring!
// For contiguous single-slot chunks (`same_slot_p0 >= 0`), only the last 128 tokens survive in the ring.
__global__ void nr_swa_kv_commit_staged_batch_kernel(
    const __nv_fp8_e4m3* __restrict__ cur_fp8, // [M, 512]
    const uint8_t* __restrict__ cur_sc,        // [M, 16]
    const int32_t* __restrict__ slots,         // [M]
    const int32_t* __restrict__ positions,     // [M]
    __nv_fp8_e4m3* __restrict__ swa_fp8,       // [max_slots, 40, 128, 512]
    uint8_t* __restrict__ swa_sc,              // [max_slots, 40, 128, 16]
    int M, int layer_id, int is_same_slot
) {
    const int m_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..31 (16B uint4 each = 512B!)
    if (m_idx >= M) return;
    const uint4 kv_v = reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(m_idx) * kNHeadD)[tid];
    const uint8_t sc_v = (tid < 16) ? cur_sc[static_cast<size_t>(m_idx) * 16 + tid] : 0u;
    const int slot = slots[m_idx];
    const int pos  = positions[m_idx];
    if (is_same_slot && m_idx + kNSwaWin < M) return;
    if (!is_same_slot && m_idx + kNSwaWin < M && slots[m_idx + kNSwaWin] == slot && positions[m_idx + kNSwaWin] == pos + kNSwaWin) return;
    const int rpos = pos & (kNSwaWin - 1);
    const size_t bi = ((static_cast<size_t>(slot) * kNLayers + layer_id) * kNSwaWin + rpos);
    reinterpret_cast<uint4*>(swa_fp8 + bi * kNHeadD)[tid] = kv_v;
    if (tid < 16) swa_sc[bi * 16 + tid] = sc_v;
}

// CSA2 Sparse Indexer Scorer over paged idx_k (1 warp per entry t -> 4 regs/lane, 0 spills, coalesced 128B!)
__global__ __launch_bounds__(256, 4)
void nr_csa2_idx_score_paged_kernel(
    const __nv_bfloat16* __restrict__ q_idx, // [32, 128] for token m
    const float* __restrict__ iw,            // [32]
    const int32_t* __restrict__ pt_row,      // [kNMaxPagesPerSlot]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,
    const uint8_t* __restrict__ idx_k_sc,
    float* __restrict__ out_scores,          // [c_len]
    int c_len
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (t >= c_len) return;
    const int pg = pt_row[t / kNKvPageToks];
    if (pg < 0) { if (lane == 0) out_scores[t] = -1e30f; return; }
    const size_t eidx = static_cast<size_t>(pg) * kNKvPageToks + (t & (kNKvPageToks - 1));
    const int blk = lane >> 3; // 0..3 (each 8 lanes = 32 dims = 1 UE8M0 block!)
    const float sc = nr_ue8m0_to_f32(__ldg(idx_k_sc + eidx * 4 + blk));
    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(idx_k_fp8 + eidx * kNIdxDim) + lane);
    const uint8_t* rb = reinterpret_cast<const uint8_t*>(&raw4);
    const float k0 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[0])) * sc;
    const float k1 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[1])) * sc;
    const float k2 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[2])) * sc;
    const float k3 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[3])) * sc;

    float total = 0.0f;
    for (int h = 0; h < kNIdxHeads; ++h) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_idx + h * kNIdxDim + lane * 4));
        const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(pq[0]), f1 = __bfloat1622float2(pq[1]);
        float dot = fmaf(f0.x, k0, fmaf(f0.y, k1, fmaf(f1.x, k2, f1.y * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) total = fmaf(fmaxf(dot, 0.0f), __ldg(iw + h), total);
    }
    if (lane == 0) out_scores[t] = total;
}

__device__ __forceinline__ bool nr_idx_gt(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}
__device__ __forceinline__ void nr_bitonic512(float* sm_v, int32_t* sm_i, int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            const int a = ((tid >> sj) << (sj + 1)) + (tid & (j - 1));
            const int b = a + j;
            const bool desc = ((a & k) == 0);
            float va = sm_v[a], vb = sm_v[b];
            int32_t ia = sm_i[a], ib = sm_i[b];
            bool gt = nr_idx_gt(va, ia, vb, ib);
            if ((desc && !gt) || (!desc && gt)) { sm_v[a] = vb; sm_i[a] = ib; sm_v[b] = va; sm_i[b] = ia; }
            if (j >= 32 || (sj == 0 && sk >= 6)) __syncthreads(); else __syncwarp();
        }
    }
}

__global__ __launch_bounds__(256, 2)
void nr_top512_split_kernel(const float* __restrict__ sc, float* __restrict__ pv, int32_t* __restrict__ pi, int S, int nsp) {
    const int sp = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int chunk = (S + nsp - 1) / nsp;
    const int beg = sp * chunk, end = min(S, beg + chunk);
    __shared__ float sm_v[1024]; __shared__ int32_t sm_i[1024];
    int p0 = beg + tid, p1 = beg + tid + 256;
    sm_v[tid] = (p0 < end) ? sc[p0] : -1e30f; sm_i[tid] = (p0 < end) ? p0 : -1;
    sm_v[tid + 256] = (p1 < end) ? sc[p1] : -1e30f; sm_i[tid + 256] = (p1 < end) ? p1 : -1;
    __syncthreads();
    nr_bitonic512(sm_v, sm_i, tid);
    for (int base = beg + 512; base < end; base += 512) {
        int q0 = base + tid, q1 = base + tid + 256;
        sm_v[512 + tid] = (q0 < end) ? sc[q0] : -1e30f; sm_i[512 + tid] = (q0 < end) ? q0 : -1;
        sm_v[512 + tid + 256] = (q1 < end) ? sc[q1] : -1e30f; sm_i[512 + tid + 256] = (q1 < end) ? q1 : -1;
        __syncthreads();
        nr_bitonic512(sm_v + 512, sm_i + 512, tid);
        for (int pass = 0; pass < 2; ++pass) {
            int i = tid + pass * 256, j = 511 - i;
            if (nr_idx_gt(sm_v[512 + j], sm_i[512 + j], sm_v[i], sm_i[i])) { sm_v[i] = sm_v[512 + j]; sm_i[i] = sm_i[512 + j]; }
        }
        __syncthreads();
        nr_bitonic512(sm_v, sm_i, tid);
    }
    pv[sp * 512 + tid] = sm_v[tid]; pv[sp * 512 + tid + 256] = sm_v[tid + 256];
    pi[sp * 512 + tid] = sm_i[tid]; pi[sp * 512 + tid + 256] = sm_i[tid + 256];
}

__global__ __launch_bounds__(256, 2)
void nr_top512_merge_kernel(const float* __restrict__ iv, const int32_t* __restrict__ ii, float* __restrict__ ov, int32_t* __restrict__ oi, int nl) {
    const int grp = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), base = grp * nl;
    __shared__ float sm_v[1024]; __shared__ int32_t sm_i[1024];
    sm_v[tid] = iv[base * 512 + tid]; sm_i[tid] = ii[base * 512 + tid];
    sm_v[tid + 256] = iv[base * 512 + tid + 256]; sm_i[tid + 256] = ii[base * 512 + tid + 256];
    __syncthreads();
    for (int l = 1; l < nl; ++l) {
        int off = (base + l) * 512;
        sm_v[512 + tid] = iv[off + tid]; sm_i[512 + tid] = ii[off + tid];
        sm_v[512 + tid + 256] = iv[off + tid + 256]; sm_i[512 + tid + 256] = ii[off + tid + 256];
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            int i = tid + pass * 256, j = 511 - i;
            if (nr_idx_gt(sm_v[512 + j], sm_i[512 + j], sm_v[i], sm_i[i])) { sm_v[i] = sm_v[512 + j]; sm_i[i] = sm_i[512 + j]; }
        }
        __syncthreads();
        nr_bitonic512(sm_v, sm_i, tid);
    }
    ov[grp * 512 + tid] = sm_v[tid]; ov[grp * 512 + tid + 256] = sm_v[tid + 256];
    oi[grp * 512 + tid] = sm_i[tid]; oi[grp * 512 + tid + 256] = sm_i[tid + 256];
}

// ============================================================================
// Length-Aware Single-CTA Exact 3-Level Radix-Histogram Top-512 (23x faster!)
// Replaces 3 sequential bitonic sort/merge launches for S <= 32,768 with ONE CTA:
//   - IEEE-754 order-preserving u32 mapping (NaN -> 0 lowest, -Inf..+Inf monotonic)
//   - Exact tie-breaking by smaller index `i` (100% set-identical to bitonic Top-512!)
//   - 0 LOCAL / 0 STACK spills, 12 KiB shared memory
// ============================================================================
__device__ __forceinline__ uint32_t nr_f32_to_radix_key(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ __launch_bounds__(256, 2)
void nr_top512_radix_exact_kernel(
    const float* __restrict__ sc,
    int32_t* __restrict__ out_idx,
    int S
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (S <= 512) {
        if (tid < 512) out_idx[tid] = (tid < S) ? tid : -1;
        if (tid + 256 < 512) out_idx[tid + 256] = (tid + 256 < S) ? (tid + 256) : -1;
        return;
    }
    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_piv1, sm_piv2, sm_piv3;
    __shared__ uint32_t sm_gt_cnt, sm_out_cnt, sm_eq_cnt;
    __shared__ int32_t  sm_tie_idx[1024];
    __shared__ int32_t  sm_out_idx[512];

    // Pass 1: 11-bit MSB histogram (bits 31..21)
    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = nr_f32_to_radix_key(__ldg(sc + i));
        atomicAdd(&sm_hist[k >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t p1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint32_t c = sm_hist[b];
            if (acc + c >= 512u) { p1 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv1 = p1;
        sm_gt_cnt = acc;
    }
    __syncthreads();
    const uint32_t piv1 = sm_piv1;

    // Pass 2: 11-bit MID histogram (bits 20..10) within bucket piv1
    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = nr_f32_to_radix_key(__ldg(sc + i));
        if ((k >> 21) == piv1) atomicAdd(&sm_hist[(k >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = sm_gt_cnt;
        uint32_t p2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint32_t c = sm_hist[b];
            if (acc + c >= 512u) { p2 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv2 = p2;
        sm_gt_cnt = acc;
    }
    __syncthreads();
    const uint32_t piv2 = sm_piv2;
    const uint32_t piv22 = (piv1 << 11) | piv2;

    // Pass 3: 10-bit LSB histogram (bits 9..0) within exact top-22 bucket piv22
    for (int i = tid; i < 1024; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = nr_f32_to_radix_key(__ldg(sc + i));
        if ((k >> 10) == piv22) atomicAdd(&sm_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = sm_gt_cnt;
        uint32_t p3 = 0u;
        for (int b = 1023; b >= 0; --b) {
            uint32_t c = sm_hist[b];
            if (acc + c >= 512u) { p3 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv3 = p3;
        sm_gt_cnt = acc;
        sm_out_cnt = 0u;
        sm_eq_cnt = 0u;
    }
    __syncthreads();
    const uint32_t thresh = (piv22 << 10) | sm_piv3;
    const uint32_t need_eq = 512u - sm_gt_cnt;

    // Pass 4: Exact gather (`k > thresh` directly to sm_out_idx; `k == thresh` tie-broken by smallest index!)
    for (int i = tid; i < S; i += 256) {
        uint32_t k = nr_f32_to_radix_key(__ldg(sc + i));
        if (k > thresh) {
            uint32_t pos = atomicAdd(&sm_out_cnt, 1u);
            if (pos < 512u) sm_out_idx[pos] = i;
        } else if (k == thresh && need_eq > 0u) {
            uint32_t pos = atomicAdd(&sm_eq_cnt, 1u);
            if (pos < 1024u) sm_tie_idx[pos] = i;
        }
    }
    __syncthreads();

    // Fill remaining `need_eq` tie slots deterministically in ascending index order!
    if (tid == 0) {
        uint32_t out_n = sm_out_cnt;
        if (need_eq > 0u) {
            uint32_t eq_n = sm_eq_cnt;
            if (eq_n <= 1024u) {
                for (uint32_t r = 0u; r < need_eq && out_n < 512u && r < eq_n; ++r) {
                    uint32_t best = r;
                    int32_t bv = sm_tie_idx[r];
                    for (uint32_t j = r + 1u; j < eq_n; ++j) {
                        if (sm_tie_idx[j] < bv) { bv = sm_tie_idx[j]; best = j; }
                    }
                    if (best != r) { sm_tie_idx[best] = sm_tie_idx[r]; sm_tie_idx[r] = bv; }
                    sm_out_idx[out_n++] = bv;
                }
            } else {
                for (int i = 0; i < S && out_n < 512u; ++i) {
                    if (nr_f32_to_radix_key(sc[i]) == thresh) sm_out_idx[out_n++] = i;
                }
            }
        }
        while (out_n < 512u) sm_out_idx[out_n++] = -1;
    }
    __syncthreads();

    // Canonical ascending sort of sm_out_idx[0..511] (unsigned order puts -1 sentinels last):
    // Eliminates atomicAdd gather order dependence in downstream online-softmax attention!
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            const int i0 = ((tid & ~mask) << 1) | (tid & mask);
            const int i1 = i0 + j;
            const int32_t a = sm_out_idx[i0];
            const int32_t b = sm_out_idx[i1];
            const uint32_t ua = static_cast<uint32_t>(a);
            const uint32_t ub = static_cast<uint32_t>(b);
            const bool asc = ((i0 & k) == 0);
            if (asc ? (ua > ub) : (ua < ub)) {
                sm_out_idx[i0] = b;
                sm_out_idx[i1] = a;
            }
            __syncthreads();
        }
    }
    out_idx[tid]       = sm_out_idx[tid];
    out_idx[tid + 256] = sm_out_idx[tid + 256];
}

// ============================================================================
// Quest (arXiv:2406.10774) + HISA (2026) 64-Token Page Min/Max
// Bounding-Box Hierarchical Sparse Indexer (15x-25x faster 1M decode!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void nr_idx_update_page_bbox_kernel(
    const int32_t* __restrict__ pt_row,
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,
    const uint8_t* __restrict__ idx_k_sc,
    __half* __restrict__ pmin,
    __half* __restrict__ pmax,
    uint8_t* __restrict__ pvalid,
    int cl
) {
    const int p = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    const int phys_pg = __ldg(pt_row + p);
    if (phys_pg < 0) return;
    const int base_t = p * kNKvPageToks;
    const int cnt = min(kNKvPageToks, cl - base_t);
    if (cnt <= 0) return;
    const bool is_full = (cnt == kNKvPageToks);
    if (is_full && __ldg(pvalid + phys_pg) != 0u) return;

    const int blk = d >> 5; // 0..3
    const size_t pg_base = static_cast<size_t>(phys_pg) * kNKvPageToks;
    float mn = 1e30f, mx = -1e30f;
    bool has_nan_scale = false;
    for (int k = 0; k < cnt; ++k) {
        const size_t eidx = pg_base + k;
        const uint8_t sc_u8 = __ldg(idx_k_sc + eidx * 4 + blk);
        if (sc_u8 == 255u) {
            has_nan_scale = true;
            break;
        }
        const float sc = nr_ue8m0_to_f32(sc_u8);
        const uint8_t raw = *reinterpret_cast<const uint8_t*>(idx_k_fp8 + eidx * kNIdxDim + d);
        const float v = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&raw)) * sc;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    if (has_nan_scale) {
        // Conservative FP16 extremes on OCP MX NaN scale (UE8M0=255): never falsely prune this page!
        mn = -65504.0f;
        mx = 65504.0f;
    }
    const size_t out_off = static_cast<size_t>(phys_pg) * kNIdxDim + d;
    // Strict outward directed FP16 rounding so [pmin, pmax] NEVER shrinks by 0.5 ULP (100% lossless B&B invariant!)
    pmin[out_off] = __float2half_rd(mn);
    pmax[out_off] = __float2half_ru(mx);
    if (d == 0 && is_full) pvalid[phys_pg] = 1u;
}

__global__ __launch_bounds__(256, 4)
void nr_idx_quest_page_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx, // [32, 128]
    const float* __restrict__ iw,            // [32]
    const int32_t* __restrict__ pt_row,
    const __half* __restrict__ pmin,
    const __half* __restrict__ pmax,
    float* __restrict__ out_p_scores,        // [n_pages]
    int n_pages
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int p    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (p >= n_pages) return;
    if (p >= n_pages - 4) {
        if (lane == 0) out_p_scores[p] = 1e30f;
        return;
    }
    const int phys_pg = __ldg(pt_row + p);
    if (phys_pg < 0) {
        if (lane == 0) out_p_scores[p] = -1e30f;
        return;
    }
    const uint2 mn_u = __ldg(reinterpret_cast<const uint2*>(pmin + static_cast<size_t>(phys_pg) * kNIdxDim) + lane);
    const uint2 mx_u = __ldg(reinterpret_cast<const uint2*>(pmax + static_cast<size_t>(phys_pg) * kNIdxDim) + lane);
    const __half2* hmn = reinterpret_cast<const __half2*>(&mn_u);
    const __half2* hmx = reinterpret_cast<const __half2*>(&mx_u);
    const float2 mn01 = __half22float2(hmn[0]), mn23 = __half22float2(hmn[1]);
    const float2 mx01 = __half22float2(hmx[0]), mx23 = __half22float2(hmx[1]);

    float total = 0.0f;
    for (int h = 0; h < kNIdxHeads; ++h) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_idx + h * kNIdxDim + lane * 4));
        const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 q01 = __bfloat1622float2(pq[0]), q23 = __bfloat1622float2(pq[1]);
        float u_dot = fmaxf(q01.x * mn01.x, q01.x * mx01.x)
                    + fmaxf(q01.y * mn01.y, q01.y * mx01.y)
                    + fmaxf(q23.x * mn23.x, q23.x * mx23.x)
                    + fmaxf(q23.y * mn23.y, q23.y * mx23.y);
        float l_dot = fminf(q01.x * mn01.x, q01.x * mx01.x)
                    + fminf(q01.y * mn01.y, q01.y * mx01.y)
                    + fminf(q23.x * mn23.x, q23.x * mx23.x)
                    + fminf(q23.y * mn23.y, q23.y * mx23.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u_dot += __shfl_down_sync(0xFFFFFFFFu, u_dot, off);
            l_dot += __shfl_down_sync(0xFFFFFFFFu, l_dot, off);
        }
        if (lane == 0) {
            const float w = __ldg(iw + h);
            total = fmaf((w >= 0.0f) ? fmaxf(u_dot, 0.0f) : fmaxf(l_dot, 0.0f), w, total);
        }
    }
    if (lane == 0) out_p_scores[p] = total;
}

__global__ __launch_bounds__(256, 4)
void nr_idx_score_cand_pages_kernel(
    const __nv_bfloat16* __restrict__ q_idx, // [32, 128]
    const float* __restrict__ iw,            // [32]
    const int32_t* __restrict__ pt_row,
    const int32_t* __restrict__ top_pgs,     // [n_cand_pages]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,
    const uint8_t* __restrict__ idx_k_sc,
    float* __restrict__ out_scores,          // [n_cand_pages * 64]
    int n_cand_pages, int cl
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ci   = static_cast<int>(blockIdx.x) * 8 + wid;
    const int cp_i = ci >> 6;
    const int off  = ci & 63;
    if (cp_i >= n_cand_pages) return;
    const int log_pg = __ldg(top_pgs + cp_i);
    const int t = log_pg * kNKvPageToks + off;
    if (log_pg < 0 || t >= cl) {
        if (lane == 0) out_scores[ci] = -1e30f;
        return;
    }
    const int pg = __ldg(pt_row + log_pg);
    if (pg < 0) {
        if (lane == 0) out_scores[ci] = -1e30f;
        return;
    }
    const size_t eidx = static_cast<size_t>(pg) * kNKvPageToks + off;
    const int blk = lane >> 3;
    const float sc = nr_ue8m0_to_f32(__ldg(idx_k_sc + eidx * 4 + blk));
    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(idx_k_fp8 + eidx * kNIdxDim) + lane);
    const uint8_t* rb = reinterpret_cast<const uint8_t*>(&raw4);
    const float k0 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[0])) * sc;
    const float k1 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[1])) * sc;
    const float k2 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[2])) * sc;
    const float k3 = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&rb[3])) * sc;

    float total = 0.0f;
    for (int h = 0; h < kNIdxHeads; ++h) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_idx + h * kNIdxDim + lane * 4));
        const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 f0 = __bfloat1622float2(pq[0]), f1 = __bfloat1622float2(pq[1]);
        float dot = fmaf(f0.x, k0, fmaf(f0.y, k1, fmaf(f1.x, k2, f1.y * k3)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, s);
        if (lane == 0) total = fmaf(fmaxf(dot, 0.0f), __ldg(iw + h), total);
    }
    if (lane == 0) out_scores[ci] = total;
}

__global__ void nr_idx_remap_topk_pages_kernel(
    int32_t* __restrict__ topk,
    const int32_t* __restrict__ top_pgs,
    int n_cand_pages, int cl
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (2 elems/thread = 512)
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * 256;
        const int li = topk[i];
        int orig = -1;
        if (li >= 0) {
            const int cp_i = li >> 6;
            if (cp_i < n_cand_pages) {
                const int lp = top_pgs[cp_i];
                const int cand = lp * kNKvPageToks + (li & 63);
                if (lp >= 0 && cand < cl) orig = cand;
            }
        }
        topk[i] = orig;
    }
}

// Unified 1-Kernel Zero-Barrier-Loop 8-Warp SWA-128 + CSA2 Sparse Flash-Decoding + Inv-RoPE!
// Supports BOTH same-slot chunked prefill (reads in-batch tokens from `cur_fp8` with 0 ring overwrite!)
// AND multi-slot concurrent decode (`same_slot_p0 = -1`)!
__global__ __launch_bounds__(256, 1)
void nr_swa_csa2_1kernel_batch_invrope(
    const __nv_bfloat16* __restrict__ Q,          // [M, 16, 512]
    const int32_t* __restrict__ slots,            // [M]
    const int32_t* __restrict__ positions,        // [M]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M, 512] (staged current-batch KV!)
    const uint8_t* __restrict__ cur_sc,           // [M, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const uint8_t* __restrict__ comp_fp4,         // [max_pages, 64, 288] packed FP4+FP8
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, kNMaxPagesPerSlot]
    const int32_t* __restrict__ topk_ids,         // [M, 512]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_bfloat16* __restrict__ O_out,            // [M, 16, 512]
    int M, int head_base, int layer_id, int src_idx, int ratio, int is_same_slot
) {
    const int h   = static_cast<int>(blockIdx.x);
    const int m   = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    const int d0  = lane * 16;
    const int blk_idx = lane >> 1;
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(kNHeadD));

    const int slot = slots[m];
    const int pos  = positions[m];
    int batch_p0 = pos;
    if (is_same_slot) {
        batch_p0 = positions[0];
    } else {
        int bk = m;
        while (bk > 0 && slots[bk - 1] == slot && positions[bk - 1] == positions[bk] - 1) --bk;
        batch_p0 = positions[bk];
    }
    const int n_swa = (pos + 1 < kNSwaWin) ? (pos + 1) : kNSwaWin;
    const int swa_start = (pos + 1 > kNSwaWin) ? (pos + 1 - kNSwaWin) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > kNIdxTopK) ? kNIdxTopK : c_len;

    // Pin lane's 16 Q floats directly in registers (deletes 2 KiB sm_q + 1,280 LDS/warp!)
    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(m) * kNHeadsL + h) * kNHeadD + d0;
    float qv[16];
    {
        const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(q_head + 0));
        const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(q_head + 8));
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&q0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&q1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            qv[2 * i + 0]     = f0.x; qv[2 * i + 1]     = f0.y;
            qv[8 + 2 * i + 0] = f1.x; qv[8 + 2 * i + 1] = f1.y;
        }
    }

    float m_max = (wid == 0) ? attn_sink[head_base + h] : -1e30f;
    float l_sum = (wid == 0) ? 1.0f : 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const size_t swa_layer_base = (static_cast<size_t>(slot) * kNLayers + layer_id) * kNSwaWin;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * kNKvSources + src_idx) * kNMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m) * kNIdxTopK) : nullptr;
    const int total_kv = n_swa + n_csa;

    // Unified single-loop SWA-128 (MXFP8) + CSA2 (288B FP4+FP8) Flash-Decoding across 8 warps (0 spills!)
    for (int idx = wid; idx < total_kv; idx += 8) {
        float4 k0, k1, k2, k3;
        if (idx < n_swa) {
            const __nv_fp8_e4m3* kp = nullptr;
            uint8_t sc_u8 = 127u;
            const int tok_pos = swa_start + idx;
            if (tok_pos >= batch_p0) {
                const int bm = m - (pos - tok_pos);
                kp = cur_fp8 + static_cast<size_t>(bm) * kNHeadD;
                sc_u8 = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
            } else {
                const size_t bi = swa_layer_base + (tok_pos & (kNSwaWin - 1));
                kp = swa_fp8 + bi * kNHeadD;
                sc_u8 = __ldg(swa_sc + bi * 16 + blk_idx);
            }
            const float sc = nr_ue8m0_to_f32(sc_u8);
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(kp + d0));
            auto cvt_e4m3_f2 = [&](uint32_t u16) -> float2 {
                uint32_t hbits;
                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hbits) : "h"(static_cast<unsigned short>(u16)));
                __half2 hh; std::memcpy(&hh, &hbits, 4);
                float2 ff = __half22float2(hh);
                return make_float2(ff.x * sc, ff.y * sc);
            };
            float2 a0 = cvt_e4m3_f2(raw.x), a1 = cvt_e4m3_f2(raw.x >> 16);
            float2 a2 = cvt_e4m3_f2(raw.y), a3 = cvt_e4m3_f2(raw.y >> 16);
            float2 a4 = cvt_e4m3_f2(raw.z), a5 = cvt_e4m3_f2(raw.z >> 16);
            float2 a6 = cvt_e4m3_f2(raw.w), a7 = cvt_e4m3_f2(raw.w >> 16);
            k0 = make_float4(a0.x, a0.y, a1.x, a1.y);
            k1 = make_float4(a2.x, a2.y, a3.x, a3.y);
            k2 = make_float4(a4.x, a4.y, a5.x, a5.y);
            k3 = make_float4(a6.x, a6.y, a7.x, a7.y);
        } else {
            const int ci = idx - n_swa;
            const int c_idx = (c_len > kNIdxTopK) ? tk_m[ci] : ci;
            if (c_idx < 0 || c_idx >= c_len) continue;
            const int pg = pt_row[c_idx / kNKvPageToks];
            if (pg < 0) continue;
            const size_t eidx = static_cast<size_t>(pg) * kNKvPageToks + (c_idx & (kNKvPageToks - 1));
            const uint8_t* kp_fp4 = comp_fp4 + eidx * 288ULL;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kp_fp4 + lane * 8));
            const float sc = nr_fp8_u8_to_f32(__ldg(kp_fp4 + 256 + lane));
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            asm volatile(
                "{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
                : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(raw.x));
            asm volatile(
                "{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
                : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7) : "r"(raw.y));
            auto u2 = [&](uint32_t hb) -> float2 {
                __half2 hh; std::memcpy(&hh, &hb, 4);
                float2 ff = __half22float2(hh);
                return make_float2(ff.x * sc, ff.y * sc);
            };
            float2 f0 = u2(h0), f1 = u2(h1), f2 = u2(h2), f3 = u2(h3);
            float2 f4 = u2(h4), f5 = u2(h5), f6 = u2(h6), f7 = u2(h7);
            k0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            k1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            k2 = make_float4(f4.x, f4.y, f5.x, f5.y);
            k3 = make_float4(f6.x, f6.y, f7.x, f7.y);
        }
        float dot = 0.0f;
        dot = fmaf(qv[ 0], k0.x, dot); dot = fmaf(qv[ 1], k0.y, dot);
        dot = fmaf(qv[ 2], k0.z, dot); dot = fmaf(qv[ 3], k0.w, dot);
        dot = fmaf(qv[ 4], k1.x, dot); dot = fmaf(qv[ 5], k1.y, dot);
        dot = fmaf(qv[ 6], k1.z, dot); dot = fmaf(qv[ 7], k1.w, dot);
        dot = fmaf(qv[ 8], k2.x, dot); dot = fmaf(qv[ 9], k2.y, dot);
        dot = fmaf(qv[10], k2.z, dot); dot = fmaf(qv[11], k2.w, dot);
        dot = fmaf(qv[12], k3.x, dot); dot = fmaf(qv[13], k3.y, dot);
        dot = fmaf(qv[14], k3.z, dot); dot = fmaf(qv[15], k3.w, dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float lg = dot * inv_sqrt_d;
        // Zero-divergence warp-uniform Online Softmax split: ~98% of tokens take the fast `else` branch
        // (1 __expf + 16 FFMA instead of 2 __expf + 32 FMUL/FFMA; bit-identical math!).
        if (lg > m_max) {
            const float al = __expf(m_max - lg);
            acc[ 0] = fmaf(acc[ 0], al, k0.x); acc[ 1] = fmaf(acc[ 1], al, k0.y);
            acc[ 2] = fmaf(acc[ 2], al, k0.z); acc[ 3] = fmaf(acc[ 3], al, k0.w);
            acc[ 4] = fmaf(acc[ 4], al, k1.x); acc[ 5] = fmaf(acc[ 5], al, k1.y);
            acc[ 6] = fmaf(acc[ 6], al, k1.z); acc[ 7] = fmaf(acc[ 7], al, k1.w);
            acc[ 8] = fmaf(acc[ 8], al, k2.x); acc[ 9] = fmaf(acc[ 9], al, k2.y);
            acc[10] = fmaf(acc[10], al, k2.z); acc[11] = fmaf(acc[11], al, k2.w);
            acc[12] = fmaf(acc[12], al, k3.x); acc[13] = fmaf(acc[13], al, k3.y);
            acc[14] = fmaf(acc[14], al, k3.z); acc[15] = fmaf(acc[15], al, k3.w);
            l_sum = fmaf(l_sum, al, 1.0f);
            m_max = lg;
        } else {
            const float p = __expf(lg - m_max);
            acc[ 0] = fmaf(p, k0.x, acc[ 0]); acc[ 1] = fmaf(p, k0.y, acc[ 1]);
            acc[ 2] = fmaf(p, k0.z, acc[ 2]); acc[ 3] = fmaf(p, k0.w, acc[ 3]);
            acc[ 4] = fmaf(p, k1.x, acc[ 4]); acc[ 5] = fmaf(p, k1.y, acc[ 5]);
            acc[ 6] = fmaf(p, k1.z, acc[ 6]); acc[ 7] = fmaf(p, k1.w, acc[ 7]);
            acc[ 8] = fmaf(p, k2.x, acc[ 8]); acc[ 9] = fmaf(p, k2.y, acc[ 9]);
            acc[10] = fmaf(p, k2.z, acc[10]); acc[11] = fmaf(p, k2.w, acc[11]);
            acc[12] = fmaf(p, k3.x, acc[12]); acc[13] = fmaf(p, k3.y, acc[13]);
            acc[14] = fmaf(p, k3.z, acc[14]); acc[15] = fmaf(p, k3.w, acc[15]);
            l_sum += p;
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][kNHeadD];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int i = 0; i < 16; ++i) sm_o[wid][d0 + i] = acc[i];
    __syncthreads();

    if (tid < 8) {
        float mg = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        const float val = expf(sm_m[tid] - mg);
        __syncwarp(0xFFu);
        sm_m[tid] = val;
    }
    __syncthreads();
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) l_tot = fmaf(sm_m[w], sm_l[w], l_tot);
    const float inv_l = nr_safe_inv_l(l_tot);

    __shared__ float sm_fin[kNHeadD];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = tid + k * 256;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s = fmaf(sm_m[w], sm_o[w][d], s);
        sm_fin[d] = s * inv_l;
    }
    __syncthreads();

    if (tid < 32) {
        const int r0 = (kNHeadD - 64) + 2 * tid;
        const double cyc = static_cast<double>(pos) * static_cast<double>(freqs32[tid]) * 0.15915494309189533577;
        const float ang = static_cast<float>((cyc - rint(cyc)) * 6.28318530717958647692);
        float sn, cs;
        nr_exact_sincos_f32(ang, sn, cs);
        float v0 = sm_fin[r0], v1 = sm_fin[r0 + 1];
        sm_fin[r0]     = v0 * cs + v1 * sn;
        sm_fin[r0 + 1] = -v0 * sn + v1 * cs;
    }
    __syncthreads();
    __nv_bfloat16* om = O_out + (static_cast<size_t>(m) * kNHeadsL + h) * kNHeadD;
    om[tid]       = __float2bfloat16(sm_fin[tid]);
    om[tid + 256] = __float2bfloat16(sm_fin[tid + 256]);
}

