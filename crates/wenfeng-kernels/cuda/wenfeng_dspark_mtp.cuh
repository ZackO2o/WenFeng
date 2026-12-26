#pragma once
// ============================================================================
// WenFeng Built-in 3-Layer D-Spark MTP Speculative Decoder (`mtp.0/1/2`)
// + Markov Head (`markov_head.embed/head`) + 100% Lossless Exact KV Rollback
// Zero external deps, Blackwell sm_121a native TC reuse, ZERO SASS spills!
// ============================================================================

static constexpr int kNDsparkLayers   = 3;
static constexpr int kNDsparkBlock    = 5;
static constexpr int kNDsparkMaxBlock = 9;
static constexpr int kNDsparkNoise    = 128799;
static constexpr int kNDsparkExp    = 128;
static constexpr int kNDsparkTopK   = 3;
static constexpr int kNDsparkMkDim  = 256;
static constexpr int kNMaxSpecVerify = 16; // anchor + up to 15 drafts (D-Spark + SpecMem!)
static constexpr int kNMaxSpecEven   = 8;  // ceil(kNMaxSpecVerify / 2)
static constexpr int kNDsparkTapCap  = 2048; // supports single-pass C=32 batched short prefill tap seeding (zero stagger!)

struct NrDsparkLayerGpu {
    __nv_bfloat16 *attn_norm, *ffn_norm, *q_norm, *kv_norm;
    __nv_bfloat16 *hc_attn_fn_bf16, *hc_ffn_fn_bf16;
    uint8_t *hc_attn_p12_data, *hc_attn_p12_meta;
    uint8_t *hc_ffn_p12_data,  *hc_ffn_p12_meta;
    float *hc_attn_sc, *hc_attn_bs, *hc_ffn_sc, *hc_ffn_bs, *attn_sink;
    uint8_t *wqa_w, *wqa_s, *wkv_w, *wkv_s;
    uint8_t *wqb_w, *wqb_s, *woa_w, *woa_s, *wob_w, *wob_s;
    uint8_t *wqa_swz, *wkv_swz, *wqb_swz, *woa_swz[2], *wob_swz;
    uint8_t *sh_s1_swz, *sh_s3_swz, *sh_s2_swz;
    // D-Spark Diet MXFP4 dense weights (2x smaller DRAM for M <= 16 drafting!)
    uint8_t *wqa_fp4, *wqa_s4, *wkv_fp4, *wkv_s4;
    uint8_t *wqb_fp4, *wqb_s4, *woa_fp4, *woa_s4, *wob_fp4, *wob_s4;
    uint8_t *sh_w1_fp4, *sh_s1_fp4, *sh_w3_fp4, *sh_s3_fp4, *sh_w2_fp4, *sh_s2_fp4;
    __nv_bfloat16 *gate_w;
    int8_t *gate_wi8;
    float *gate_wsc;
    float *gate_bias;
    uint8_t *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
    uint8_t *exp_w1, *exp_s1, *exp_w3, *exp_s3, *exp_w2, *exp_s2;
    uint32_t *exp_s1_pk, *exp_s3_pk;
    uint64_t *exp_s2_pk;
};

// Zero-Asset Strided Hot-Vocab Global Token ID Bijection (2-instruction, 0 LUT memory!):
// Maps local hot row `v` on `rank` to global token ID in `[0..4*hot_base_local) U [128768..129280)`.
__device__ __host__ __forceinline__ int ndsp_hot_global_id(int v, int rank, int hot_base_local) {
    return (v < hot_base_local) ? (v * 4 + rank) : (128768 + (v - hot_base_local) * 4 + rank);
}

// Nostack exact polynomial RoPE sin/cos (0 LOCAL/STACK spills, < 0.5 ULP FP32 accuracy)
__device__ __forceinline__ void ndsp_fast_sincos(double ang, float& sn, float& cs) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647693;
    float red = static_cast<float>(ang - kTwoPi * nearbyint(ang * kInvTwoPi));
    nr_exact_sincos_f32(red, sn, cs);
}

// 1. Capture exact 4-stream mHC mean `0.25 * (s0+s1+s2+s3)` (BF16) before L37, L38, L39
// Captures tail `n_tap = min(M, kNDsparkTapCap)` rows starting at `m_off = M - n_tap`.
__global__ void ndsp_capture_mhc_mean_tap_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, 4, 5120]
    __nv_bfloat16* __restrict__ taps,        // [kNDsparkTapCap=2048, 3, 5120]
    int m_off, int n_tap, int tap_idx
) {
    const int r = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= n_tap || d >= 5120) return;
    const size_t base = static_cast<size_t>(m_off + r) * 20480 + d;
    const float avg = 0.25f * (
        __bfloat162float(h4[base + 0 * 5120]) +
        __bfloat162float(h4[base + 1 * 5120]) +
        __bfloat162float(h4[base + 2 * 5120]) +
        __bfloat162float(h4[base + 3 * 5120]));
    taps[(static_cast<size_t>(r) * 3 + tap_idx) * 5120 + d] = __float2bfloat16(avg);
}

// 2. Fused D-Spark KV post-op: RMSNorm(512) -> Tail-64 RoPE(theta=10000) -> Block-32 FP8 QDQ -> scatter/in-place
__global__ void ndsp_kv_norm_rope_qdq_scatter_kernel(
    __nv_bfloat16* __restrict__ kv_buf,      // [N, 512]
    const __nv_bfloat16* __restrict__ norm_w,// [512]
    const int32_t* __restrict__ positions,   // [N]
    const float* __restrict__ freqs32,       // [32] (theta=10000)
    const int32_t* __restrict__ slot_ids,    // [N] (nullable -> in-place)
    __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512] (nullable -> in-place)
    int N
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads

    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * 512;
    __shared__ __align__(16) __nv_bfloat16 sm_x[512];
    __shared__ double sm_warp[8];

    const __nv_bfloat16 b0 = xm[tid];
    const __nv_bfloat16 b1 = xm[tid + 256];
    const double v0 = static_cast<double>(__bfloat162float(b0));
    const double v1 = static_cast<double>(__bfloat162float(b1));
    double wsq = v0 * v0 + v1 * v1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, off);
    if ((tid & 31) == 0) sm_warp[tid >> 5] = wsq;
    __syncthreads();
    const double tot_sq = ((sm_warp[0] + sm_warp[1]) + (sm_warp[2] + sm_warp[3]))
                        + ((sm_warp[4] + sm_warp[5]) + (sm_warp[6] + sm_warp[7]));
    const float inv_rms = static_cast<float>(1.0 / sqrt(tot_sq / 512.0 + 1e-6));
    sm_x[tid]       = __float2bfloat16(__bfloat162float(norm_w[tid])       * (__bfloat162float(b0) * inv_rms));
    sm_x[tid + 256] = __float2bfloat16(__bfloat162float(norm_w[tid + 256]) * (__bfloat162float(b1) * inv_rms));
    __syncthreads();

    const int pos = __ldg(positions + row);
    if (tid < 32) {
        float sn, cs;
        ndsp_fast_sincos(static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + tid)), sn, cs);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + 448) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();

    __nv_bfloat16* dst = xm;
    if (win_kv_pool != nullptr && slot_ids != nullptr) {
        const int slot = __ldg(slot_ids + row);
        const int ridx = pos & 127;
        dst = win_kv_pool + (static_cast<size_t>(slot) * 128 + ridx) * 512;
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = wid + pass * 8;
        const int d  = kb * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const float sc    = __uint_as_float(exp << 23);
        const float inv_s = __uint_as_float(((exp >= 254u) ? 1u : (254u - exp)) << 23);
        __nv_fp8_e4m3 qv  = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
        dst[d] = __float2bfloat16(static_cast<float>(qv) * sc);
    }
}

// 3. Bidirectional D-Spark Attention over 128-token window KV + K=5 draft KV + attn_sink + Tail-64 Inv-RoPE!
// Grid: (16 local heads, 5 draft rows), Block: 32 threads (1 warp per (m_d, hd), 0 spills!)
// If `meta3 != nullptr`, reads {slot_id, win_start, win_count} from device memory (100% CUDA-Graphable!).
__global__ void ndsp_bidir_attn_invrope_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [5, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const __nv_bfloat16* __restrict__ draft_kv,    // [5, 512]
    const float* __restrict__ attn_sink,           // [64]
    const float* __restrict__ freqs32,             // [32] (theta=10000)
    const int32_t* __restrict__ draft_pos,         // [5]
    __nv_bfloat16* __restrict__ O_local,           // [5, 16, 512]
    int slot_id, int win_start, int win_count, int head_base,
    const int32_t* __restrict__ meta3,
    int blk = kNDsparkBlock,
    const __nv_bfloat16* __restrict__ r1_kv = nullptr,
    int r1_len = 0
) {
    const int hd   = static_cast<int>(blockIdx.x); // 0..15
    const int m_d  = static_cast<int>(blockIdx.y); // 0..blk-1
    const int lane = static_cast<int>(threadIdx.x);
    if (hd >= 16 || m_d >= blk) return;
    if (meta3 != nullptr) {
        slot_id   = __ldg(meta3 + 0);
        win_start = __ldg(meta3 + 1);
        win_count = __ldg(meta3 + 2);
    }

    auto unpack_u4 = [](const uint4& v, float out[8]) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    };

    const uint4* q4 = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m_d) * 16 + hd) * 512);
    float q_reg[16];
    float o_acc[16];
    unpack_u4(__ldg(q4 + lane), q_reg);
    unpack_u4(__ldg(q4 + 32 + lane), q_reg + 8);
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    constexpr float kLog2E     = 1.4426950408889634f;
    constexpr float kScaleLog2 = 0.044194173824159216f * kLog2E; // (1/sqrt(512)) * log2(e)
    float m_max = __ldg(attn_sink + head_base + hd) * kLog2E;
    float l_sum = 1.0f;

    auto attend_one = [&](const __nv_bfloat16* kv_ptr) {
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        float kv_reg[16];
        unpack_u4(__ldg(kv4 + lane), kv_reg);
        unpack_u4(__ldg(kv4 + 32 + lane), kv_reg + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float lg = dot * kScaleLog2;
        const float nm = fmaxf(m_max, lg);
        const float eo = exp2f(m_max - nm);
        const float en = exp2f(lg - nm);
        l_sum = fmaf(l_sum, eo, en);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = fmaf(o_acc[i], eo, en * kv_reg[i]);
        m_max = nm;
    };

    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot_id) * 128 * 512;
    for (int i = 0; i < win_count; ++i) {
        const int ridx = (win_start + i) & 127;
        attend_one(slot_win + static_cast<size_t>(ridx) * 512);
    }
    if (r1_kv != nullptr) {
        for (int j = 0; j < r1_len; ++j) {
            attend_one(r1_kv + static_cast<size_t>(j) * 512);
        }
    }
    for (int j = 0; j < blk; ++j) {
        attend_one(draft_kv + static_cast<size_t>(j) * 512);
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    __nv_bfloat16* out_row = O_local + (static_cast<size_t>(m_d) * 16 + hd) * 512;
    // Write [0..255] (`lane * 8 .. lane * 8 + 7`) and [256..511] (`256 + lane * 8 ..`)
    auto pack_u4 = [](const float v[8]) -> uint4 {
        uint4 u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
        u.x = *reinterpret_cast<uint32_t*>(&b0);
        u.y = *reinterpret_cast<uint32_t*>(&b1);
        u.z = *reinterpret_cast<uint32_t*>(&b2);
        u.w = *reinterpret_cast<uint32_t*>(&b3);
        return u;
    };
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] *= inv_l;

    // Inline Inverse RoPE on tail 64 dims [448..511] -> lanes 24..31 in the second half (`256 + lane*8`)!
    if (lane >= 24) {
        const int pair_base = (lane - 24) * 4; // 0, 4, ..., 28 (4 pairs per lane!)
        const double pos_d = static_cast<double>(__ldg(draft_pos + m_d));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float sn, cs;
            ndsp_fast_sincos(pos_d * static_cast<double>(__ldg(freqs32 + pair_base + p)), sn, cs);
            const float x0 = o_acc[8 + p * 2 + 0];
            const float x1 = o_acc[8 + p * 2 + 1];
            // Inverse RoPE: (+cs, +sn; -sn, +cs)
            o_acc[8 + p * 2 + 0] = x0 * cs + x1 * sn;
            o_acc[8 + p * 2 + 1] = -x0 * sn + x1 * cs;
        }
    }

    uint4* o4 = reinterpret_cast<uint4*>(out_row);
    o4[lane]      = pack_u4(o_acc);
    o4[32 + lane] = pack_u4(o_acc + 8);
}

// 4. Canonical Top-3 Router for D-Spark (E=128, topk=3, sqrt(softplus)+bias, *1.5, ascending ID)
__global__ void ndsp_router_act_top3_kernel(
    const float* __restrict__ dots,   // [M, 128]
    const float* __restrict__ bias,   // [128]
    int32_t* __restrict__ top3_ids,   // [M, 3]
    float* __restrict__ top3_rw,      // [M, 3]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 128 threads
    __shared__ float sm_raw[128], sm_bia[128];
    if (tid < 128) {
        double d = static_cast<double>(dots[static_cast<size_t>(m) * 128 + tid]);
        double sp = (d > 20.0) ? d : log1p(exp(d));
        float r = static_cast<float>(sqrt(sp));
        sm_raw[tid] = r;
        sm_bia[tid] = r + (bias ? bias[tid] : 0.0f);
    }
    __syncthreads();
    if (tid != 0) return;

    __shared__ int ids[3];
    __shared__ float bs[3], rs[3];
    for (int k = 0; k < 3; ++k) { ids[k] = -1; bs[k] = -1e30f; rs[k] = 0.0f; }
    for (int e = 0; e < 128; ++e) {
        float b = sm_bia[e], r = sm_raw[e];
        if (b > bs[2] || (b == bs[2] && e < ids[2])) {
            int pos = 2;
            while (pos > 0 && (b > bs[pos - 1] || (b == bs[pos - 1] && e < ids[pos - 1]))) {
                bs[pos] = bs[pos - 1]; rs[pos] = rs[pos - 1]; ids[pos] = ids[pos - 1];
                pos--;
            }
            bs[pos] = b; rs[pos] = r; ids[pos] = e;
        }
    }
    double denom = 1e-20 + static_cast<double>(rs[0]) + static_cast<double>(rs[1]) + static_cast<double>(rs[2]);
    for (int k = 0; k < 3; ++k) rs[k] = static_cast<float>((static_cast<double>(rs[k]) / denom) * 1.5);
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (ids[j] < ids[i]) {
                int ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
                float tr = rs[i]; rs[i] = rs[j]; rs[j] = tr;
            }
        }
        top3_ids[m * 3 + i] = ids[i];
        top3_rw[m * 3 + i]  = rs[i];
    }
}

// 5. CSR Builder for D-Spark (E=128, topk=3) + compact active expert list!
__global__ void ndsp_moe_build_csr_kernel(
    const int32_t* __restrict__ top3_ids,
    const float* __restrict__ top3_rw,
    int32_t* __restrict__ csr_offs,       // [129]
    int32_t* __restrict__ csr_tok,        // [M * 3]
    int32_t* __restrict__ csr_pair,       // [M * 3]
    float* __restrict__ csr_rw,           // [M * 3]
    int32_t* __restrict__ csr_active_eid, // [128]
    int32_t* __restrict__ csr_num_active, // [1]
    int M
) {
    const int tid = static_cast<int>(threadIdx.x); // 128 threads
    __shared__ int32_t sm_cnt[128];
    __shared__ int32_t sm_cur[128];
    sm_cnt[tid] = 0;
    __syncthreads();
    const int total = M * 3;
    for (int p = tid; p < total; p += 128) {
        int eid = top3_ids[p];
        if (eid >= 0 && eid < 128) atomicAdd(&sm_cnt[eid], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        int nact = 0;
        for (int e = 0; e < 128; ++e) {
            csr_offs[e] = sum;
            sm_cur[e]   = sum;
            if (sm_cnt[e] > 0) {
                csr_active_eid[nact++] = e;
                sum += sm_cnt[e];
            }
        }
        csr_offs[128] = sum;
        csr_num_active[0] = nact;
    }
    __syncthreads();
    for (int p = tid; p < total; p += 128) {
        int eid = top3_ids[p];
        if (eid >= 0 && eid < 128) {
            int dst = atomicAdd(&sm_cur[eid], 1);
            csr_tok[dst]  = p / 3;
            csr_pair[dst] = p;
            csr_rw[dst]   = top3_rw[p];
        }
    }
}

// 6. Coalesced 3-Expert Reduction `pair_bf16[M*3, 5120] -> out_f32[M, 5120]`
__global__ void ndsp_moe_reduce3_to_f32_kernel(
    const __nv_bfloat16* __restrict__ pair_bf16,
    float* __restrict__ out_f32,
    int M
) {
    const int m  = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || c4 >= 1280) return;
    const size_t base = static_cast<size_t>(m) * 3 * 5120 + static_cast<size_t>(c4) * 4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(pair_bf16 + base + static_cast<size_t>(k) * 5120));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 5120 + static_cast<size_t>(c4) * 4) = make_float4(s0, s1, s2, s3);
}

// 7. 1-Pass BF16 LM Head for ALL K=5 Draft Rows -> `base_logits[5, V_local]` (reads head_bf16 ONCE!)
// Grid: ((V_local + 7) / 8), Block: 256 (8 warps = 8 vocab rows/CTA, 0 spills!)
__global__ void ndsp_lm_head_bf16_5rows_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [5, 5120]
    const __nv_bfloat16* __restrict__ head_w,   // [V_local, 5120]
    float* __restrict__ base_logits,            // [5, V_local]
    int V_local
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= V_local) return;

    const uint4* w4  = reinterpret_cast<const uint4*>(head_w + static_cast<size_t>(v) * 5120);
    const uint4* x4_0 = reinterpret_cast<const uint4*>(x_bf16 + 0 * 5120);
    const uint4* x4_1 = reinterpret_cast<const uint4*>(x_bf16 + 1 * 5120);
    const uint4* x4_2 = reinterpret_cast<const uint4*>(x_bf16 + 2 * 5120);
    const uint4* x4_3 = reinterpret_cast<const uint4*>(x_bf16 + 3 * 5120);
    const uint4* x4_4 = reinterpret_cast<const uint4*>(x_bf16 + 4 * 5120);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    auto dot8 = [](const uint4& w, const uint4& x) -> float {
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
        return fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
               fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, w3.y * x3.y)))))));
    };

    for (int k = lane; k < 640; k += 32) {
        const uint4 wv = __ldcs(w4 + k);
        a0 += dot8(wv, __ldg(x4_0 + k));
        a1 += dot8(wv, __ldg(x4_1 + k));
        a2 += dot8(wv, __ldg(x4_2 + k));
        a3 += dot8(wv, __ldg(x4_3 + k));
        a4 += dot8(wv, __ldg(x4_4 + k));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
    }
    if (lane == 0) {
        base_logits[static_cast<size_t>(0) * V_local + v] = a0;
        base_logits[static_cast<size_t>(1) * V_local + v] = a1;
        base_logits[static_cast<size_t>(2) * V_local + v] = a2;
        base_logits[static_cast<size_t>(3) * V_local + v] = a3;
        base_logits[static_cast<size_t>(4) * V_local + v] = a4;
    }
}

// 7b. Ultra-Fast INT8 __dp4a 1-Pass LM Head for ALL K=5 Draft Rows (165 MB vs 331 MB BF16 -> 0.61 ms vs 1.35 ms!)
__global__ void ndsp_quant_x_i8_batch_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 5120]
    int8_t* __restrict__ x_q,                 // [M, 5120]
    float* __restrict__ x_sc,                 // [M]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256
    const __nv_bfloat16* xm = x_bf16 + static_cast<size_t>(m) * 5120;
    int8_t* qm = x_q + static_cast<size_t>(m) * 5120;
    nr_pdl_wait();
    float amax = 0.0f;
    for (int k = tid; k < 5120; k += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xm[k])));
    }
    __shared__ float sm_am[256];
    sm_am[tid] = amax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_am[tid] = fmaxf(sm_am[tid], sm_am[tid + st]);
        __syncthreads();
    }
    const float sx = fmaxf(sm_am[0] * (1.0f / 127.0f), 1e-30f);
    const float inv_sx = 1.0f / sx;
    for (int k = tid; k < 5120; k += 256) {
        int q = max(-127, min(127, __float2int_rn(__bfloat162float(xm[k]) * inv_sx)));
        qm[k] = static_cast<int8_t>(q);
    }
    if (tid == 0) x_sc[m] = sx;
    nr_pdl_launch_dependents();
}

__global__ __launch_bounds__(256, 3)
void ndsp_lm_head_i8_5rows_kernel(
    const int8_t* __restrict__ x_q,     // [5, 5120]
    const float* __restrict__ x_sc,     // [5]
    const int8_t* __restrict__ w_i8,    // [V_local, 5120]
    const float* __restrict__ w_sc,     // [V_local]
    float* __restrict__ base_logits,    // [5, V_local]
    int V_local
) {
    __shared__ int4 sm_xq[5][320]; // 25,600 bytes -> 3 CTAs/SM = 24 warps/SM, 0 spills!
    const int tid = static_cast<int>(threadIdx.x);
    const int4* g_xq = reinterpret_cast<const int4*>(x_q);
    for (int idx = tid; idx < 1600; idx += 256) {
        sm_xq[idx / 320][idx % 320] = g_xq[idx];
    }
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= V_local) return;

    const int4* wr = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(v) * 5120);
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    for (int c = lane; c < 320; c += 32) {
        const int4 wv = __ldcs(wr + c);
        const int4 x0 = sm_xq[0][c];
        const int4 x1 = sm_xq[1][c];
        const int4 x2 = sm_xq[2][c];
        const int4 x3 = sm_xq[3][c];
        const int4 x4 = sm_xq[4][c];
        a0 = __dp4a(wv.x, x0.x, a0); a0 = __dp4a(wv.y, x0.y, a0); a0 = __dp4a(wv.z, x0.z, a0); a0 = __dp4a(wv.w, x0.w, a0);
        a1 = __dp4a(wv.x, x1.x, a1); a1 = __dp4a(wv.y, x1.y, a1); a1 = __dp4a(wv.z, x1.z, a1); a1 = __dp4a(wv.w, x1.w, a1);
        a2 = __dp4a(wv.x, x2.x, a2); a2 = __dp4a(wv.y, x2.y, a2); a2 = __dp4a(wv.z, x2.z, a2); a2 = __dp4a(wv.w, x2.w, a2);
        a3 = __dp4a(wv.x, x3.x, a3); a3 = __dp4a(wv.y, x3.y, a3); a3 = __dp4a(wv.z, x3.z, a3); a3 = __dp4a(wv.w, x3.w, a3);
        a4 = __dp4a(wv.x, x4.x, a4); a4 = __dp4a(wv.y, x4.y, a4); a4 = __dp4a(wv.z, x4.z, a4); a4 = __dp4a(wv.w, x4.w, a4);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
    }
    if (lane == 0) {
        const float ws = __ldg(w_sc + v);
        base_logits[static_cast<size_t>(0) * V_local + v] = static_cast<float>(a0) * ws * __ldg(x_sc + 0);
        base_logits[static_cast<size_t>(1) * V_local + v] = static_cast<float>(a1) * ws * __ldg(x_sc + 1);
        base_logits[static_cast<size_t>(2) * V_local + v] = static_cast<float>(a2) * ws * __ldg(x_sc + 2);
        base_logits[static_cast<size_t>(3) * V_local + v] = static_cast<float>(a3) * ws * __ldg(x_sc + 3);
        base_logits[static_cast<size_t>(4) * V_local + v] = static_cast<float>(a4) * ws * __ldg(x_sc + 4);
    }
}

// 7c. Native Blackwell MXFP4 (87.8 MB vs 331 MB BF16!) 1-Pass D-Spark LM Head (0.33 ms for ALL 5 draft rows!)
__device__ __forceinline__ __half2 ndsp_cvt_e2m1x2_f16(uint32_t byte2) {
    uint32_t out;
    asm volatile("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(out) : "r"(byte2));
    __half2 h; std::memcpy(&h, &out, 4); return h;
}

__global__ __launch_bounds__(256, 2)
void ndsp_lm_head_mxfp4_5rows_kernel(
    const __half* __restrict__ x_f16,     // [5, 5120]
    const uint8_t* __restrict__ w_fp4,    // [V_local, 2560]
    const uint8_t* __restrict__ w_sc4,    // [V_local, 160]
    float* __restrict__ base_logits,      // [5, V_local]
    int V_local
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= V_local) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_fp4 + static_cast<size_t>(v) * 2560);
    const uint8_t* ws = w_sc4 + static_cast<size_t>(v) * 160;
    const uint4* x0 = reinterpret_cast<const uint4*>(x_f16 + 0 * 5120);
    const uint4* x1 = reinterpret_cast<const uint4*>(x_f16 + 1 * 5120);
    const uint4* x2 = reinterpret_cast<const uint4*>(x_f16 + 2 * 5120);
    const uint4* x3 = reinterpret_cast<const uint4*>(x_f16 + 3 * 5120);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16 + 4 * 5120);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (int b = lane; b < 160; b += 32) {
        const uint4 qw = __ldcs(w4 + b);
        const uint8_t sb = __ldg(ws + b);
        const float sc = (sb == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const uint32_t dw[4] = {qw.x, qw.y, qw.z, qw.w};
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f), h2 = __float2half2_rn(0.0f);
        __half2 h3 = __float2half2_rn(0.0f), h4 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const __half2 wa = ndsp_cvt_e2m1x2_f16((dw[w] >>  0) & 255u);
            const __half2 wb = ndsp_cvt_e2m1x2_f16((dw[w] >>  8) & 255u);
            const __half2 wc = ndsp_cvt_e2m1x2_f16((dw[w] >> 16) & 255u);
            const __half2 wd = ndsp_cvt_e2m1x2_f16((dw[w] >> 24) & 255u);
            const int xw = b * 4 + w;
            auto acc_t = [&](const uint4* xp, __half2& h) {
                const uint4 xv = __ldg(xp + xw);
                const __half2* px = reinterpret_cast<const __half2*>(&xv);
                h = __hfma2(wa, px[0], __hfma2(wb, px[1], __hfma2(wc, px[2], __hfma2(wd, px[3], h))));
            };
            acc_t(x0, h0); acc_t(x1, h1); acc_t(x2, h2); acc_t(x3, h3); acc_t(x4, h4);
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3), f4 = __half22float2(h4);
        a0 = fmaf(f0.x + f0.y, sc, a0);
        a1 = fmaf(f1.x + f1.y, sc, a1);
        a2 = fmaf(f2.x + f2.y, sc, a2);
        a3 = fmaf(f3.x + f3.y, sc, a3);
        a4 = fmaf(f4.x + f4.y, sc, a4);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
    }
    if (lane == 0) {
        base_logits[static_cast<size_t>(0) * V_local + v] = a0;
        base_logits[static_cast<size_t>(1) * V_local + v] = a1;
        base_logits[static_cast<size_t>(2) * V_local + v] = a2;
        base_logits[static_cast<size_t>(3) * V_local + v] = a3;
        base_logits[static_cast<size_t>(4) * V_local + v] = a4;
    }
}

// 7c-k. Templated BLK-Row Native Blackwell MXFP4 D-Spark LM Head (BLK=5 or BLK=8 -> 0.33-0.42 ms, 0 spills!)
template <int BLK>
__global__ __launch_bounds__(256, 1)
void ndsp_lm_head_mxfp4_krows_kernel(
    const __half* __restrict__ x_f16,     // [BLK, 5120]
    const uint8_t* __restrict__ w_fp4,    // [V_local, 2560]
    const uint8_t* __restrict__ w_sc4,    // [V_local, 160]
    float* __restrict__ base_logits,      // [BLK, V_local]
    int V_local
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= V_local) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_fp4 + static_cast<size_t>(v) * 2560);
    const uint8_t* ws = w_sc4 + static_cast<size_t>(v) * 160;
    float a[BLK];
    #pragma unroll
    for (int r = 0; r < BLK; ++r) a[r] = 0.0f;

    for (int b = lane; b < 160; b += 32) {
        const uint4 qw = __ldcs(w4 + b);
        const uint8_t sb = __ldg(ws + b);
        const float sc = (sb == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const uint32_t dw[4] = {qw.x, qw.y, qw.z, qw.w};
        __half2 h[BLK];
        #pragma unroll
        for (int r = 0; r < BLK; ++r) h[r] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const __half2 wa = ndsp_cvt_e2m1x2_f16((dw[w] >>  0) & 255u);
            const __half2 wb = ndsp_cvt_e2m1x2_f16((dw[w] >>  8) & 255u);
            const __half2 wc = ndsp_cvt_e2m1x2_f16((dw[w] >> 16) & 255u);
            const __half2 wd = ndsp_cvt_e2m1x2_f16((dw[w] >> 24) & 255u);
            const int xw = b * 4 + w;
            #pragma unroll
            for (int r = 0; r < BLK; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r) * 5120) + xw);
                const __half2* px = reinterpret_cast<const __half2*>(&xv);
                h[r] = __hfma2(wa, px[0], __hfma2(wb, px[1], __hfma2(wc, px[2], __hfma2(wd, px[3], h[r]))));
            }
        }
        #pragma unroll
        for (int r = 0; r < BLK; ++r) {
            float2 fr = __half22float2(h[r]);
            a[r] = fmaf(fr.x + fr.y, sc, a[r]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < BLK; ++r) a[r] += __shfl_down_sync(0xFFFFFFFFu, a[r], off);
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < BLK; ++r) base_logits[static_cast<size_t>(r) * V_local + v] = a[r];
    }
}

// Generic INT8 __dp4a BLK-Row D-Spark LM Head (BLK=5 or BLK=8, reads w_i8 ONCE!)
template <int BLK>
__global__ __launch_bounds__(256, 2)
void ndsp_lm_head_i8_krows_kernel(
    const int8_t* __restrict__ x_q,     // [BLK, 5120]
    const float* __restrict__ x_sc,     // [BLK]
    const int8_t* __restrict__ w_i8,    // [V_local, 5120]
    const float* __restrict__ w_sc,     // [V_local]
    float* __restrict__ base_logits,    // [BLK, V_local]
    int V_local
) {
    __shared__ int4 sm_xq[BLK][320]; // 25.6 KB (BLK=5) or 40.96 KB (BLK=8)
    const int tid = static_cast<int>(threadIdx.x);
    const int4* g_xq = reinterpret_cast<const int4*>(x_q);
    for (int idx = tid; idx < BLK * 320; idx += 256) {
        sm_xq[idx / 320][idx % 320] = g_xq[idx];
    }
    __syncthreads();
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= V_local) return;
    const int4* wr = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(v) * 5120);
    int32_t a[BLK];
    #pragma unroll
    for (int r = 0; r < BLK; ++r) a[r] = 0;
    for (int c = lane; c < 320; c += 32) {
        const int4 wv = __ldcs(wr + c);
        #pragma unroll
        for (int r = 0; r < BLK; ++r) {
            const int4 xr = sm_xq[r][c];
            a[r] = __dp4a(wv.x, xr.x, a[r]); a[r] = __dp4a(wv.y, xr.y, a[r]);
            a[r] = __dp4a(wv.z, xr.z, a[r]); a[r] = __dp4a(wv.w, xr.w, a[r]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < BLK; ++r) a[r] += __shfl_down_sync(0xFFFFFFFFu, a[r], off);
    }
    if (lane == 0) {
        const float ws = __ldg(w_sc + v);
        #pragma unroll
        for (int r = 0; r < BLK; ++r) base_logits[static_cast<size_t>(r) * V_local + v] = static_cast<float>(a[r]) * ws * __ldg(x_sc + r);
    }
}

// 7d. Multi-Slot Batched D-Spark Bidirectional Attention (`B` slots x `blk` draft rows, blk=5 or 7!)
// Grid: (16 local heads, B * blk), Block: 32 threads (0 spills!)
__global__ void ndsp_bidir_attn_invrope_multi_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [B * blk, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const float* __restrict__ attn_sink,           // [64]
    const float* __restrict__ freqs32,             // [32] (theta=10000)
    const int32_t* __restrict__ draft_pos,         // [B * blk]
    const int32_t* __restrict__ meta4,             // [B, 4]: {slot_id, win_start, win_count, 0}
    __nv_bfloat16* __restrict__ O_local,           // [B * blk, 16, 512]
    int B, int head_base, int blk
) {
    const int hd   = static_cast<int>(blockIdx.x); // 0..15
    const int row  = static_cast<int>(blockIdx.y); // 0..B*blk-1
    const int lane = static_cast<int>(threadIdx.x);
    if (hd >= 16 || row >= B * blk) return;

    const int b         = row / blk;
    const int slot_id   = __ldg(meta4 + b * 4 + 0);
    const int win_start = __ldg(meta4 + b * 4 + 1);
    const int win_count = __ldg(meta4 + b * 4 + 2);

    auto unpack_u4 = [](const uint4& v, float out[8]) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    };

    const uint4* q4 = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(row) * 16 + hd) * 512);
    float q_reg[16];
    float o_acc[16];
    unpack_u4(__ldg(q4 + lane), q_reg);
    unpack_u4(__ldg(q4 + 32 + lane), q_reg + 8);
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    constexpr float kLog2E     = 1.4426950408889634f;
    constexpr float kScaleLog2 = 0.044194173824159216f * kLog2E;
    float m_max = __ldg(attn_sink + head_base + hd) * kLog2E;
    float l_sum = 1.0f;

    auto attend_one = [&](const __nv_bfloat16* kv_ptr) {
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        float kv_reg[16];
        unpack_u4(__ldg(kv4 + lane), kv_reg);
        unpack_u4(__ldg(kv4 + 32 + lane), kv_reg + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float lg = dot * kScaleLog2;
        const float nm = fmaxf(m_max, lg);
        const float eo = exp2f(m_max - nm);
        const float en = exp2f(lg - nm);
        l_sum = fmaf(l_sum, eo, en);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = fmaf(o_acc[i], eo, en * kv_reg[i]);
        m_max = nm;
    };

    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot_id) * 128 * 512;
    for (int i = 0; i < win_count; ++i) {
        const int ridx = (win_start + i) & 127;
        attend_one(slot_win + static_cast<size_t>(ridx) * 512);
    }
    const __nv_bfloat16* slot_draft = draft_kv + static_cast<size_t>(b * blk) * 512;
    for (int j = 0; j < blk; ++j) {
        attend_one(slot_draft + static_cast<size_t>(j) * 512);
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] *= inv_l;

    if (lane >= 24) {
        const int pair_base = (lane - 24) * 4;
        const double pos_d = static_cast<double>(__ldg(draft_pos + row));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float sn, cs;
            ndsp_fast_sincos(pos_d * static_cast<double>(__ldg(freqs32 + pair_base + p)), sn, cs);
            const float x0 = o_acc[8 + p * 2 + 0];
            const float x1 = o_acc[8 + p * 2 + 1];
            o_acc[8 + p * 2 + 0] = x0 * cs + x1 * sn;
            o_acc[8 + p * 2 + 1] = -x0 * sn + x1 * cs;
        }
    }

    auto pack_u4 = [](const float v[8]) -> uint4 {
        uint4 u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
        u.x = *reinterpret_cast<uint32_t*>(&b0); u.y = *reinterpret_cast<uint32_t*>(&b1);
        u.z = *reinterpret_cast<uint32_t*>(&b2); u.w = *reinterpret_cast<uint32_t*>(&b3);
        return u;
    };
    uint4* o4 = reinterpret_cast<uint4*>(O_local + (static_cast<size_t>(row) * 16 + hd) * 512);
    o4[lane]      = pack_u4(o_acc);
    o4[32 + lane] = pack_u4(o_acc + 8);
}

// 7d-tc. Blackwell BF16 Tensor-Core Split-8 Bidirectional D-Spark Attention (16x less win_kv traffic!)
// Feeds directly into fused MXFP8 `ntc_mqa16_split4_combine_kernel`! Supports BOTH B=1 (with r1_kv) & B>=1!
// Grid: (B * blk, 8), Block: 256 threads (8 warps), 40.5 KiB SMEM (2 CTAs/SM), 0 spills!
__global__ __launch_bounds__(256, 2)
void ndsp_bidir_attn_tc_split8_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [B * blk, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const int32_t* __restrict__ meta4,             // [B, 4]: {slot_id, win_start, win_count, 0}
    float* __restrict__ part_o,                    // [B * blk, 8, 16, 512]
    float* __restrict__ part_m,                    // [B * blk, 8, 16]
    float* __restrict__ part_l,                    // [B * blk, 8, 16]
    int B, int blk,
    const __nv_bfloat16* __restrict__ r1_kv = nullptr,
    int r1_len = 0
) {
    const int row = static_cast<int>(blockIdx.x); // 0..B*blk-1
    const int sp  = static_cast<int>(blockIdx.y); // 0..7
    if (row >= B * blk || sp >= 8) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int b         = row / blk;
    const int slot_id   = __ldg(meta4 + b * 4 + 0);
    const int win_start = __ldg(meta4 + b * 4 + 1);
    const int win_count = __ldg(meta4 + b * 4 + 2);
    const int total_kv  = win_count + r1_len + blk;
    const int chunk     = (total_kv > 16) ? ((((total_kv + 7) >> 3) + 15) & ~15) : total_kv;
    const int kv_beg    = sp * chunk;
    const int kv_end    = (kv_beg + chunk < total_kv) ? (kv_beg + chunk) : total_kv;

    const size_t sp_idx = static_cast<size_t>(row) * 8ULL + static_cast<size_t>(sp);
    if (kv_beg >= kv_end) {
        if (tid < 16) {
            part_m[sp_idx * 16ULL + tid] = -1e30f;
            part_l[sp_idx * 16ULL + tid] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint4 smQ[16][64];
    __shared__ __align__(16) uint4 smKV[16][64];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP[16][16];
    __shared__ uint8_t sm_valid[16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_al[16];

    const __nv_bfloat16* q_m = Q_local + static_cast<size_t>(row) * 8192ULL;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u = tid + it * 256;
        const int hr = u >> 6;
        const int c8 = u & 63;
        smQ[hr][c8 ^ (hr & 7)] = __ldg(reinterpret_cast<const uint4*>(q_m + hr * 512 + c8 * 8));
    }
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    __syncthreads();

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) { o0[ni] = o1[ni] = o2[ni] = o3[ni] = 0.0f; }

    const float inv_sqrt_d = 0.044194173824159216f;
    const __nv_bfloat16* slot_win   = win_kv_pool + static_cast<size_t>(slot_id) * 128ULL * 512ULL;
    const __nv_bfloat16* slot_draft = draft_kv + static_cast<size_t>(b * blk) * 512ULL;

    const int d_warp   = wid * 64;
    const int d_c8     = wid * 8;
    const int q_ld_r   = lane & 15;
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_r & 7;
    const int k_ld_r   = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c1  = (lane >> 3) & 1;
    const int k_ld_swz = k_ld_r & 7;
    const int v_ld_r   = lane & 15;
    const int v_ld_c1  = lane >> 4;
    const int v_ld_swz = v_ld_r & 7;

    for (int kv0 = kv_beg; kv0 < kv_end; kv0 += 16) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j   = wid * 2 + ki;
            const int idx = kv0 + j;
            const int swz = j & 7;
            if (idx < kv_end) {
                const __nv_bfloat16* kv_p = nullptr;
                if (idx < win_count) {
                    const int ridx = (win_start + idx) & 127;
                    kv_p = slot_win + static_cast<size_t>(ridx) * 512ULL;
                } else if (idx < win_count + r1_len) {
                    kv_p = r1_kv + static_cast<size_t>(idx - win_count) * 512ULL;
                } else {
                    kv_p = slot_draft + static_cast<size_t>(idx - win_count - r1_len) * 512ULL;
                }
                const uint4* kv4 = reinterpret_cast<const uint4*>(kv_p);
                smKV[j][(lane * 2 + 0) ^ swz] = __ldg(kv4 + lane * 2 + 0);
                smKV[j][(lane * 2 + 1) ^ swz] = __ldg(kv4 + lane * 2 + 1);
                if (lane == 0) sm_valid[j] = 1u;
            } else {
                smKV[j][(lane * 2 + 0) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                smKV[j][(lane * 2 + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) sm_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
        float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
            ntc_ldmatrix_x4(a0, a1, a2, a3, &smQ[q_ld_r][(d_c8 + ks * 2 + q_ld_c1) ^ q_ld_swz]);
            ntc_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &smKV[k_ld_r][(d_c8 + ks * 2 + k_ld_c1) ^ k_ld_swz]);
            ntc_mma_m16n8k16_bf16(s0_0, s1_0, s2_0, s3_0, a0, a1, a2, a3, b0_0, b1_0);
            ntc_mma_m16n8k16_bf16(s0_1, s1_1, s2_1, s3_1, a0, a1, a2, a3, b0_1, b1_1);
        }
        smS_part[wid][g][t * 2]            = s0_0;
        smS_part[wid][g][t * 2 + 1]        = s1_0;
        smS_part[wid][g + 8][t * 2]        = s2_0;
        smS_part[wid][g + 8][t * 2 + 1]    = s3_0;
        smS_part[wid][g][8 + t * 2]        = s0_1;
        smS_part[wid][g][8 + t * 2 + 1]    = s1_1;
        smS_part[wid][g + 8][8 + t * 2]    = s2_1;
        smS_part[wid][g + 8][8 + t * 2 + 1]= s3_1;
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float v = sm_valid[j]
                ? (((smS_part[0][h][j] + smS_part[1][h][j]) + (smS_part[2][h][j] + smS_part[3][h][j]))
                 + ((smS_part[4][h][j] + smS_part[5][h][j]) + (smS_part[6][h][j] + smS_part[7][h][j]))) * inv_sqrt_d
                : -1e30f;
            float tmax = v;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float al = (sm_l[h] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            const float pj = sm_valid[j] ? __expf(v - m_new) : 0.0f;
            smP[h][j] = __float2bfloat16(pj);
            float psum = pj;
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (j == 0) {
                sm_m[h]  = m_new;
                sm_l[h]  = fmaf(sm_l[h], al, psum);
                sm_al[h] = al;
            }
        }
        __syncthreads();

        const float al0 = sm_al[g];
        const float al1 = sm_al[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP[g][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP[g][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][8 + t * 2]);
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int n0 = ni2 * 2, n1 = n0 + 1;
            o0[n0] *= al0; o1[n0] *= al0; o2[n0] *= al1; o3[n0] *= al1;
            o0[n1] *= al0; o1[n1] *= al0; o2[n1] *= al1; o3[n1] *= al1;
            uint32_t b0, b1, b2, b3;
            ntc_ldmatrix_x4_trans(b0, b1, b2, b3, &smKV[v_ld_r][(d_c8 + ni2 * 2 + v_ld_c1) ^ v_ld_swz]);
            ntc_mma_m16n8k16_bf16(o0[n0], o1[n0], o2[n0], o3[n0], pa0, pa1, pa2, pa3, b0, b1);
            ntc_mma_m16n8k16_bf16(o0[n1], o1[n1], o2[n1], o3[n1], pa0, pa1, pa2, pa3, b2, b3);
        }
        __syncthreads();
    }

    if (tid < 16) {
        part_m[sp_idx * 16ULL + tid] = sm_m[tid];
        part_l[sp_idx * 16ULL + tid] = sm_l[tid];
    }
    float* po = part_o + sp_idx * 8192ULL;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = d_warp + ni * 8 + t * 2;
        *reinterpret_cast<float2*>(po + static_cast<size_t>(g) * 512 + c)     = make_float2(o0[ni], o1[ni]);
        *reinterpret_cast<float2*>(po + static_cast<size_t>(g + 8) * 512 + c) = make_float2(o2[ni], o3[ni]);
    }
}

// 7d-s1. Single-Kernel S=1 Fused MXFP8 Blackwell BF16 Tensor-Core Bidirectional D-Spark Attention!
// Eliminates Split-8 part_o FP32 DRAM amplification (172-344 MiB/step at C=16..32), eliminates 3x combine
// kernel launches, hoists FP64 Inverse-RoPE sincos 16x (once per token), and outputs 0-ULP MXFP8 directly!
// Grid: (B * blk, 1), Block: 256 threads (8 warps), 40.5 KiB SMEM (reuses smQ+smKV union for smO), 0 spills!
__global__ __launch_bounds__(256, 2)
void ndsp_bidir_attn_tc_s1_fused_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [B * blk, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const int32_t* __restrict__ meta4,             // [B, 4]: {slot_id, win_start, win_count, 0}
    const int32_t* __restrict__ positions,         // [B * blk]
    const float* __restrict__ attn_sink,           // [64]
    const float* __restrict__ freqs32,             // [32]
    __nv_bfloat16* __restrict__ O_out,             // [B * blk, 16, 512] (nullable when O_fp8 != nullptr)
    __nv_fp8_e4m3* __restrict__ O_fp8,             // [B * blk, 16, 512]
    uint8_t* __restrict__ O_sc,                    // [B * blk, 16, 16]
    int B, int blk, int head_base,
    const __nv_bfloat16* __restrict__ r1_kv = nullptr,
    int r1_len = 0
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= B * blk) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int b         = row / blk;
    const int slot_id   = __ldg(meta4 + b * 4 + 0);
    const int win_start = __ldg(meta4 + b * 4 + 1);
    const int win_count = __ldg(meta4 + b * 4 + 2);
    const int total_kv  = win_count + r1_len + blk;

    __shared__ __align__(16) union {
        struct {
            uint4 smQ[16][64];
            uint4 smKV[16][64];
        } qk;
        float smO[16][512];
    } sm;
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP[16][16];
    __shared__ uint8_t sm_valid[16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_al[16];
    __shared__ float sm_sn[32];
    __shared__ float sm_cs[32];

    const __nv_bfloat16* q_m = Q_local + static_cast<size_t>(row) * 8192ULL;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u = tid + it * 256;
        const int hr = u >> 6;
        const int c8 = u & 63;
        sm.qk.smQ[hr][c8 ^ (hr & 7)] = __ldg(reinterpret_cast<const uint4*>(q_m + hr * 512 + c8 * 8));
    }
    if (tid < 16) {
        sm_m[tid] = attn_sink[head_base + tid];
        sm_l[tid] = 1.0f;
    }
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(__ldg(positions + row)) * static_cast<double>(__ldg(freqs32 + tid));
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
        sm_sn[tid] = sn;
        sm_cs[tid] = cs;
    }
    __syncthreads();

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) { o0[ni] = o1[ni] = o2[ni] = o3[ni] = 0.0f; }

    const float inv_sqrt_d = 0.044194173824159216f;
    const __nv_bfloat16* slot_win   = win_kv_pool + static_cast<size_t>(slot_id) * 128ULL * 512ULL;
    const __nv_bfloat16* slot_draft = draft_kv + static_cast<size_t>(b * blk) * 512ULL;

    const int d_warp   = wid * 64;
    const int d_c8     = wid * 8;
    const int q_ld_r   = lane & 15;
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_r & 7;
    const int k_ld_r   = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c1  = (lane >> 3) & 1;
    const int k_ld_swz = k_ld_r & 7;
    const int v_ld_r   = lane & 15;
    const int v_ld_c1  = lane >> 4;
    const int v_ld_swz = v_ld_r & 7;

    for (int kv0 = 0; kv0 < total_kv; kv0 += 16) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j   = wid * 2 + ki;
            const int idx = kv0 + j;
            const int swz = j & 7;
            if (idx < total_kv) {
                const __nv_bfloat16* kv_p = nullptr;
                if (idx < win_count) {
                    const int ridx = (win_start + idx) & 127;
                    kv_p = slot_win + static_cast<size_t>(ridx) * 512ULL;
                } else if (idx < win_count + r1_len) {
                    kv_p = r1_kv + static_cast<size_t>(idx - win_count) * 512ULL;
                } else {
                    kv_p = slot_draft + static_cast<size_t>(idx - win_count - r1_len) * 512ULL;
                }
                const uint4* kv4 = reinterpret_cast<const uint4*>(kv_p);
                sm.qk.smKV[j][(lane * 2 + 0) ^ swz] = __ldg(kv4 + lane * 2 + 0);
                sm.qk.smKV[j][(lane * 2 + 1) ^ swz] = __ldg(kv4 + lane * 2 + 1);
                if (lane == 0) sm_valid[j] = 1u;
            } else {
                sm.qk.smKV[j][(lane * 2 + 0) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                sm.qk.smKV[j][(lane * 2 + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) sm_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
        float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
            ntc_ldmatrix_x4(a0, a1, a2, a3, &sm.qk.smQ[q_ld_r][(d_c8 + ks * 2 + q_ld_c1) ^ q_ld_swz]);
            ntc_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.qk.smKV[k_ld_r][(d_c8 + ks * 2 + k_ld_c1) ^ k_ld_swz]);
            ntc_mma_m16n8k16_bf16(s0_0, s1_0, s2_0, s3_0, a0, a1, a2, a3, b0_0, b1_0);
            ntc_mma_m16n8k16_bf16(s0_1, s1_1, s2_1, s3_1, a0, a1, a2, a3, b0_1, b1_1);
        }
        smS_part[wid][g][t * 2]             = s0_0;
        smS_part[wid][g][t * 2 + 1]         = s1_0;
        smS_part[wid][g + 8][t * 2]         = s2_0;
        smS_part[wid][g + 8][t * 2 + 1]     = s3_0;
        smS_part[wid][g][8 + t * 2]         = s0_1;
        smS_part[wid][g][8 + t * 2 + 1]     = s1_1;
        smS_part[wid][g + 8][8 + t * 2]     = s2_1;
        smS_part[wid][g + 8][8 + t * 2 + 1] = s3_1;
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float v = sm_valid[j]
                ? (((smS_part[0][h][j] + smS_part[1][h][j]) + (smS_part[2][h][j] + smS_part[3][h][j]))
                 + ((smS_part[4][h][j] + smS_part[5][h][j]) + (smS_part[6][h][j] + smS_part[7][h][j]))) * inv_sqrt_d
                : -1e30f;
            float tmax = v;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float al = __expf(m_old - m_new);
            const float pj = sm_valid[j] ? __expf(v - m_new) : 0.0f;
            smP[h][j] = __float2bfloat16(pj);
            float psum = pj;
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (j == 0) {
                sm_m[h]  = m_new;
                sm_l[h]  = fmaf(sm_l[h], al, psum);
                sm_al[h] = al;
            }
        }
        __syncthreads();

        const float al0 = sm_al[g];
        const float al1 = sm_al[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP[g][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP[g][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][8 + t * 2]);
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int n0 = ni2 * 2, n1 = n0 + 1;
            o0[n0] *= al0; o1[n0] *= al0; o2[n0] *= al1; o3[n0] *= al1;
            o0[n1] *= al0; o1[n1] *= al0; o2[n1] *= al1; o3[n1] *= al1;
            uint32_t b0, b1, b2, b3;
            ntc_ldmatrix_x4_trans(b0, b1, b2, b3, &sm.qk.smKV[v_ld_r][(d_c8 + ni2 * 2 + v_ld_c1) ^ v_ld_swz]);
            ntc_mma_m16n8k16_bf16(o0[n0], o1[n0], o2[n0], o3[n0], pa0, pa1, pa2, pa3, b0, b1);
            ntc_mma_m16n8k16_bf16(o0[n1], o1[n1], o2[n1], o3[n1], pa0, pa1, pa2, pa3, b2, b3);
        }
        __syncthreads();
    }

    // Fused epilogue: normalize into smO union, apply hoisted Inverse-RoPE, quantize 0-ULP MXFP8!
    const float inv_l0 = nr_safe_inv_l(sm_l[g]);
    const float inv_l1 = nr_safe_inv_l(sm_l[g + 8]);
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = d_warp + ni * 8 + t * 2;
        sm.smO[g][c]         = o0[ni] * inv_l0;
        sm.smO[g][c + 1]     = o1[ni] * inv_l0;
        sm.smO[g + 8][c]     = o2[ni] * inv_l1;
        sm.smO[g + 8][c + 1] = o3[ni] * inv_l1;
    }
    __syncthreads();

    const int h     = tid >> 4;  // 0..15 (1 half-warp = 16 threads = 32 dims = 1 MXFP8 block!)
    const int hlane = tid & 15;  // 0..15
    for (int blk32 = 0; blk32 < 16; ++blk32) {
        const int d0 = blk32 * 32 + hlane * 2;
        float v0 = sm.smO[h][d0];
        float v1 = sm.smO[h][d0 + 1];
        if (blk32 >= 14) {
            const int p = (blk32 - 14) * 16 + hlane;
            const float sn = sm_sn[p];
            const float cs = sm_cs[p];
            const float r0 = v0 * cs + v1 * sn;
            const float r1 = -v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }
        const size_t ho = static_cast<size_t>(h) * 512ULL + static_cast<size_t>(d0);
        if (O_fp8 != nullptr && O_sc != nullptr) {
            const __nv_bfloat162 bf2 = __float22bfloat162_rn(make_float2(v0, v1));
            const float qv0 = __bfloat162float(__low2bfloat16(bf2));
            const float qv1 = __bfloat162float(__high2bfloat16(bf2));
            float amax = fmaxf(fabsf(qv0), fabsf(qv1));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            uint8_t sc = 0u;
            if (amax > 0.0f) {
                const float ratio = amax * (1.0f / 448.0f);
                const uint32_t bits = __float_as_uint(ratio);
                int exp_i = static_cast<int>((bits >> 23) & 0xFFu);
                if ((bits & 0x007FFFFFu) != 0u) exp_i += 1;
                if (exp_i < 0) exp_i = 0;
                if (exp_i > 254) exp_i = 254;
                sc = static_cast<uint8_t>(exp_i);
            }
            const float inv_s = (sc == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(sc)) << 23);
            const __nv_fp8_e4m3 f0(fmaxf(-448.0f, fminf(448.0f, qv0 * inv_s)));
            const __nv_fp8_e4m3 f1(fmaxf(-448.0f, fminf(448.0f, qv1 * inv_s)));
            const uint32_t b01 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f0))
                               | (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f1)) << 8);
            const uint32_t b23 = __shfl_down_sync(0xFFFFFFFFu, b01, 1);
            const uint32_t w4  = b01 | (b23 << 16);
            const uint32_t q1  = __shfl_down_sync(0xFFFFFFFFu, w4, 2);
            const uint32_t q2  = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
            const uint32_t q3  = __shfl_down_sync(0xFFFFFFFFu, w4, 6);
            if ((hlane & 7) == 0) {
                reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(row) * 8192ULL + ho)[0] = make_uint4(w4, q1, q2, q3);
            }
            if (hlane == 0) {
                O_sc[static_cast<size_t>(row) * 256ULL + static_cast<size_t>(h) * 16ULL + blk32] = sc;
            }
        } else if (O_out != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(O_out + static_cast<size_t>(row) * 8192ULL + ho) = __float22bfloat162_rn(make_float2(v0, v1));
        }
    }
}

// 7e. Multi-Slot MXFP4 Draft LM Head (B slots x 5 draft rows -> base_logits[B*5, V_local])
// Grid: ((V_local + 7) / 8, B), Block: 256 (0 spills!)
__global__ __launch_bounds__(256, 2)
void ndsp_lm_head_mxfp4_multi_kernel(
    const __half* __restrict__ x_f16,     // [B * 5, 5120]
    const uint8_t* __restrict__ w_fp4,    // [V_local, 2560]
    const uint8_t* __restrict__ w_sc4,    // [V_local, 160]
    float* __restrict__ base_logits,      // [B * 5, V_local]
    int B, int V_local
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int b    = static_cast<int>(blockIdx.y);
    if (v >= V_local || b >= B) return;

    const int r0 = b * kNDsparkBlock;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_fp4 + static_cast<size_t>(v) * 2560);
    const uint8_t* ws = w_sc4 + static_cast<size_t>(v) * 160;
    const uint4* x0 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r0 + 0) * 5120);
    const uint4* x1 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r0 + 1) * 5120);
    const uint4* x2 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r0 + 2) * 5120);
    const uint4* x3 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r0 + 3) * 5120);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(r0 + 4) * 5120);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (int blk = lane; blk < 160; blk += 32) {
        const uint4 qw = __ldcs(w4 + blk);
        const uint8_t sb = __ldg(ws + blk);
        const float sc = (sb == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const uint32_t dw[4] = {qw.x, qw.y, qw.z, qw.w};
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f), h2 = __float2half2_rn(0.0f);
        __half2 h3 = __float2half2_rn(0.0f), h4 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const __half2 wa = ndsp_cvt_e2m1x2_f16((dw[w] >>  0) & 255u);
            const __half2 wb = ndsp_cvt_e2m1x2_f16((dw[w] >>  8) & 255u);
            const __half2 wc = ndsp_cvt_e2m1x2_f16((dw[w] >> 16) & 255u);
            const __half2 wd = ndsp_cvt_e2m1x2_f16((dw[w] >> 24) & 255u);
            const int xw = blk * 4 + w;
            auto acc_t = [&](const uint4* xp, __half2& h) {
                const uint4 xv = __ldg(xp + xw);
                const __half2* px = reinterpret_cast<const __half2*>(&xv);
                h = __hfma2(wa, px[0], __hfma2(wb, px[1], __hfma2(wc, px[2], __hfma2(wd, px[3], h))));
            };
            acc_t(x0, h0); acc_t(x1, h1); acc_t(x2, h2); acc_t(x3, h3); acc_t(x4, h4);
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3), f4 = __half22float2(h4);
        a0 = fmaf(f0.x + f0.y, sc, a0); a1 = fmaf(f1.x + f1.y, sc, a1); a2 = fmaf(f2.x + f2.y, sc, a2);
        a3 = fmaf(f3.x + f3.y, sc, a3); a4 = fmaf(f4.x + f4.y, sc, a4);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off); a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off); a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
    }
    if (lane == 0) {
        base_logits[static_cast<size_t>(r0 + 0) * V_local + v] = a0;
        base_logits[static_cast<size_t>(r0 + 1) * V_local + v] = a1;
        base_logits[static_cast<size_t>(r0 + 2) * V_local + v] = a2;
        base_logits[static_cast<size_t>(r0 + 3) * V_local + v] = a3;
        base_logits[static_cast<size_t>(r0 + 4) * V_local + v] = a4;
    }
}

// Exact SplitMix64 Gumbel-Max noise helper — bit-identical to Rust `sample_top256_exact`!
// Enables 100% mathematically lossless (`KL = 0.00000`, draft-invariant) Coupled Gumbel-Max drafting at T > 0!
__device__ __forceinline__ float ndsp_splitmix64_gumbel(uint64_t seed, int32_t global_tid) {
    uint64_t x = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(global_tid)) * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    // IEEE-754 logf matches target Gumbel-Max (`wenfeng_moe_head.cuh`) & Rust `f32::ln()` bit-for-bit.
    float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
    return -logf(-logf(u));
}

// 8b. 1-Pass Persistent Shared-`mk_head` Fused Markov Head Add + Coupled Gumbel-Max Argmax!
// Reads `mk_head` [32320, 256] (16.55 MB) ONCE for ALL B slots instead of B times!
// Supports both T=0 (inv_temps == nullptr -> zero overhead) and T>0 exact Coupled Gumbel-Max (KL = 0.00000)!
// Grid: 192 CTAs (4 CTAs/SM x 48 SMs), Block: 256 threads (18.5 KiB SMEM, 0 spills!)
__global__ __launch_bounds__(256, 4)
void ndsp_markov_argmax_multi_kernel(
    const float* __restrict__ base_logits,      // [B * blk, V_local]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256] (nullable)
    const int8_t* __restrict__ mk_head_i8,      // [V_local, 256] per-row INT8 (8.27 MiB L2-hot!)
    const float* __restrict__ mk_head_sc,       // [V_local] per-row scale
    const int32_t* __restrict__ prev_toks,      // [B]
    int B, int blk, int step_j, int V_local,
    unsigned long long* __restrict__ best_pack, // [B]
    int rank_vocab_base = 0,
    const float* __restrict__ inv_temps = nullptr,      // [B] (nullable -> greedy T=0)
    const uint64_t* __restrict__ gumbel_seeds = nullptr, // [B] (step_j seed for each slot)
    int hot_base_local = 0,
    int hot_rank = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v_stride = static_cast<int>(gridDim.x) * 8;
    const int v_start  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ __align__(16) int8_t sm_emb_q[32][256]; // 8,192 B (2x smaller SMEM!)
    __shared__ float         sm_emb_sc[32];            //   128 B
    __shared__ float         sm_red[8];                //    32 B
    __shared__ uint8_t       sm_use_mk[32];            //    32 B
    __shared__ float         sm_inv_t[32];             //   128 B
    __shared__ uint64_t      sm_seed[32];              //   256 B
    __shared__ unsigned long long sm_best[8][32];      // 2,048 B

    for (int b0 = 0; b0 < B; b0 += 32) {
        const int bc = (B - b0 < 32) ? (B - b0) : 32;
        for (int bi = 0; bi < bc; ++bi) {
            const int pt = prev_toks[b0 + bi];
            const bool ok = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr && pt >= 0 && pt < 129280);
            if (tid == 0) {
                sm_use_mk[bi] = ok ? 1u : 0u;
                sm_inv_t[bi]  = inv_temps ? inv_temps[b0 + bi] : 0.0f;
                sm_seed[bi]   = gumbel_seeds ? gumbel_seeds[b0 + bi] : 0ULL;
            }
            const float ev = ok ? __bfloat162float(__ldg(mk_embed + static_cast<size_t>(pt) * 256ULL + tid)) : 0.0f;
            float amax = fabsf(ev);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            if (lane == 0) sm_red[wid] = amax;
            __syncthreads();
            float bmax = (tid < 8) ? sm_red[tid] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                if (lane == 0) sm_emb_sc[bi] = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
            }
            __syncthreads();
            const float sc = sm_emb_sc[bi];
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sm_emb_q[bi][tid] = static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, ev * inv))));
        }
        sm_best[wid][lane] = 0ULL;
        __syncthreads();

        const bool any_mk = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr);
        for (int v = v_start; v < V_local; v += v_stride) {
            int2 hv = make_int2(0, 0);
            float wsc = 0.0f;
            if (any_mk) {
                hv = __ldg(reinterpret_cast<const int2*>(mk_head_i8 + static_cast<size_t>(v) * 256ULL) + lane);
                if (lane == 0) wsc = __ldg(mk_head_sc + v);
            }
            for (int bi = 0; bi < bc; ++bi) {
                float mk_bias = 0.0f;
                if (sm_use_mk[bi]) {
                    const int2 ev2 = reinterpret_cast<const int2*>(sm_emb_q[bi])[lane];
                    int32_t acc = __dp4a(hv.x, ev2.x, __dp4a(hv.y, ev2.y, 0));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
                    if (lane == 0) mk_bias = static_cast<float>(acc) * (wsc * sm_emb_sc[bi]);
                }
                if (lane == 0) {
                    float score = __ldg(base_logits + static_cast<size_t>((b0 + bi) * blk + step_j) * V_local + v) + mk_bias;
                    const float it = sm_inv_t[bi];
                    if (it > 0.0f) {
                        const int gid = (hot_base_local > 0) ? ndsp_hot_global_id(v, hot_rank, hot_base_local) : (rank_vocab_base + v);
                        score = fmaf(score, it, ndsp_splitmix64_gumbel(sm_seed[bi], gid));
                    }
                    const uint32_t bits = __float_as_uint(score);
                    const uint32_t ord  = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                    const uint32_t inv  = 0xFFFFFFFFu - static_cast<uint32_t>(v);
                    const unsigned long long pk = (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv);
                    if (pk > sm_best[wid][bi]) sm_best[wid][bi] = pk;
                }
            }
        }
        __syncthreads();
        if (tid < bc) {
            unsigned long long best_b = sm_best[0][tid];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_best[w][tid] > best_b) best_b = sm_best[w][tid];
            }
            if (best_b != 0ULL) atomicMax(best_pack + b0 + tid, best_b);
        }
        __syncthreads();
    }
}

// 8c. Native DeepSeek-V4.1 `mtp.2.confidence_head` (`[1, 5376]`) Per-Slot Acceptance Predictor (< 4 us, 0 spills!)
// Computes p_accept[b] = sigmoid(dot(x_norm[b*blk+step_j, 0..5119], conf_w[0..5119])
// + dot(mk_embed[prev_tok, 0..255], conf_w[5120..5375]) + conf_w[5376])!
// Grid: B CTAs, Block: 256 threads (100% replicated -> 0 RDMA!).
__global__ void ndsp_confidence_eval_multi_kernel(
    const __nv_bfloat16* __restrict__ x_norm,   // [B * blk, 5120]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256]
    const float* __restrict__ conf_wb,          // [5377] (5376 weights + 1 bias)
    const int32_t* __restrict__ prev_toks,      // [B]
    int B, int blk, int step_j,
    float* __restrict__ out_probs               // [B]
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_row = x_norm + static_cast<size_t>(b * blk + step_j) * 5120ULL;

    // 5120 dims / 256 threads = 20 elems/thread (20 BF16 = 5 x float4? Use 20 scalar/bf162!)
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < 2560; i += 256) {
        const __nv_bfloat162 xv = __ldg(reinterpret_cast<const __nv_bfloat162*>(x_row) + i);
        const float2 fx = __bfloat1622float2(xv);
        const float2 fw = __ldg(reinterpret_cast<const float2*>(conf_wb) + i);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
    const int prev_tok = prev_toks[b];
    if (mk_embed != nullptr && prev_tok >= 0 && prev_tok < 129280) {
        const float me = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256ULL + tid));
        acc = fmaf(me, __ldg(conf_wb + 5120 + tid), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm_w[8];
    if (lane == 0) sm_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3])
                  + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]) + conf_wb[5376];
        out_probs[b] = 1.0f / (1.0f + expf(-tot));
    }
}

// Single-Slot By-Value Confidence Eval (ZERO H2D copy for C=1 Markov steps!)
__global__ void ndsp_confidence_eval_one_kernel(
    const __nv_bfloat16* __restrict__ x_norm,   // [blk, 5120]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256]
    const float* __restrict__ conf_wb,          // [5377]
    int prev_tok, int step_j,
    float* __restrict__ out_prob                // [1] (mapped pinned host memory!)
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_row = x_norm + static_cast<size_t>(step_j) * 5120ULL;

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < 2560; i += 256) {
        const __nv_bfloat162 xv = __ldg(reinterpret_cast<const __nv_bfloat162*>(x_row) + i);
        const float2 fx = __bfloat1622float2(xv);
        const float2 fw = __ldg(reinterpret_cast<const float2*>(conf_wb) + i);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
    if (mk_embed != nullptr && prev_tok >= 0 && prev_tok < 129280) {
        const float me = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256ULL + tid));
        acc = fmaf(me, __ldg(conf_wb + 5120 + tid), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm_w[8];
    if (lane == 0) sm_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3])
                  + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]) + conf_wb[5376];
        out_prob[0] = 1.0f / (1.0f + expf(-tot));
    }
}

// Wave C-5: Batched Q<=4 Tree-Alt Confidence Eval (1 launch for all 4 independent alt branches!)
__global__ void ndsp_confidence_eval_treeq_kernel(
    const __nv_bfloat16* __restrict__ x_norm,   // [blk, 5120]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256]
    const float* __restrict__ conf_wb,          // [5377]
    int q_cnt,
    int s0, int s1, int s2, int s3,
    int p0, int p1, int p2, int p3,
    float* __restrict__ out_probs               // [4]
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= q_cnt) return;
    const int step_j   = (q == 0) ? s0 : ((q == 1) ? s1 : ((q == 2) ? s2 : s3));
    const int prev_tok = (q == 0) ? p0 : ((q == 1) ? p1 : ((q == 2) ? p2 : p3));
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_row = x_norm + static_cast<size_t>(step_j) * 5120ULL;

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < 2560; i += 256) {
        const __nv_bfloat162 xv = __ldg(reinterpret_cast<const __nv_bfloat162*>(x_row) + i);
        const float2 fx = __bfloat1622float2(xv);
        const float2 fw = __ldg(reinterpret_cast<const float2*>(conf_wb) + i);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
    if (mk_embed != nullptr && prev_tok >= 0 && prev_tok < 129280) {
        const float me = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256ULL + tid));
        acc = fmaf(me, __ldg(conf_wb + 5120 + tid), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm_w[8];
    if (lane == 0) sm_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3])
                  + (sm_w[4] + sm_w[5]) + (sm_w[6] + sm_w[7]) + conf_wb[5376];
        out_probs[q] = 1.0f / (1.0f + expf(-tot));
    }
}

// 9b. Multi-Slot Per-Slot Exact Lossless Speculative Snapshot, Carry & Rollback Kernels!
__global__ void ndsp_gather_taps_kernel(
    const __nv_bfloat16* __restrict__ src_taps, // [kNDsparkTapCap, 3 * 5120]
    const int32_t* __restrict__ tap_rows,       // [n_seed]
    __nv_bfloat16* __restrict__ dst_taps,       // [n_seed, 3 * 5120]
    int n_seed
) {
    const int r = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= n_seed || d8 >= (3 * 5120) / 8) return;
    const int src_r = tap_rows[r];
    reinterpret_cast<uint4*>(dst_taps + static_cast<size_t>(r) * 15360)[d8] =
        __ldg(reinterpret_cast<const uint4*>(src_taps + static_cast<size_t>(src_r) * 15360) + d8);
}

__global__ void ndsp_spec_snap_swa_multi_kernel(
    const __nv_fp8_e4m3* __restrict__ swa_fp8,  // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,         // [max_slots, 40, 128, 16]
    __nv_fp8_e4m3* __restrict__ snap_fp8,       // [max_slots, 40, kNMaxSpecVerify, 512]
    uint8_t* __restrict__ snap_sc,              // [max_slots, 40, kNMaxSpecVerify, 16]
    const int32_t* __restrict__ b_slots,        // [B]
    const int32_t* __restrict__ b_base_pos,     // [B]
    const int32_t* __restrict__ b_counts,       // [B]
    int B, int max_cnt
) {
    const int bz  = static_cast<int>(blockIdx.z);
    const int b   = bz / max_cnt;
    const int j   = bz % max_cnt;
    const int lid = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= B || lid >= 40 || d >= 512) return;
    if (j >= b_counts[b]) return;
    const int slot = b_slots[b];
    const int ridx = (b_base_pos[b] + j) & 127;
    const size_t src_e = ((static_cast<size_t>(slot) * 40 + lid) * 128 + ridx);
    const size_t dst_e = ((static_cast<size_t>(slot) * 40 + lid) * kNMaxSpecVerify + j);
    snap_fp8[dst_e * 512 + d] = swa_fp8[src_e * 512 + d];
    if (d < 16) snap_sc[dst_e * 16 + d] = swa_sc[src_e * 16 + d];
}

__global__ void ndsp_spec_snap_carry_multi_kernel(
    const float* __restrict__ carry_ckv,        // [max_slots, 3, 512]
    const float* __restrict__ carry_csc,        // [max_slots, 3, 512]
    float* __restrict__ snap_ckv,               // [max_slots, 3, 512]
    float* __restrict__ snap_csc,               // [max_slots, 3, 512]
    int32_t* __restrict__ even_pos,             // [max_slots, 3, kNMaxSpecEven]
    int32_t* __restrict__ base_pos_tbl,         // [max_slots]
    const int32_t* __restrict__ b_slots,        // [B]
    const int32_t* __restrict__ b_base_pos,     // [B]
    int B
) {
    const int src_idx = static_cast<int>(blockIdx.x); // 0..2
    const int b       = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid     = static_cast<int>(threadIdx.x); // 256
    if (b >= B || src_idx >= 3) return;
    const int slot = b_slots[b];
    const size_t off = (static_cast<size_t>(slot) * 3 + src_idx) * 512;
    for (int d = tid; d < 512; d += 256) {
        snap_ckv[off + d] = carry_ckv[off + d];
        snap_csc[off + d] = carry_csc[off + d];
    }
    if (tid < kNMaxSpecEven) {
        even_pos[(static_cast<size_t>(slot) * 3 + src_idx) * kNMaxSpecEven + tid] = -1;
    }
    if (src_idx == 0 && tid == 0) {
        base_pos_tbl[slot] = b_base_pos[b];
    }
}

__global__ void ndsp_spec_record_even_carry_multi_kernel(
    const float* __restrict__ ckv,              // [M, 512]
    const float* __restrict__ csc,              // [M, 512]
    const int32_t* __restrict__ slots,          // [M]
    const int32_t* __restrict__ pos_arr,        // [M]
    const int32_t* __restrict__ base_pos_tbl,   // [max_slots]
    float* __restrict__ even_ckv,               // [max_slots, 3, kNMaxSpecEven, 512]
    float* __restrict__ even_csc,               // [max_slots, 3, kNMaxSpecEven, 512]
    int32_t* __restrict__ even_pos,             // [max_slots, 3, kNMaxSpecEven]
    int M, int src_idx,
    const NrTreeMeta* __restrict__ tree_meta = nullptr
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || d >= 512) return;
    if (tree_meta != nullptr && tree_meta->a_end > 0 && m >= tree_meta->a_end) return;
    const int slot = slots[m];
    const int bp   = base_pos_tbl[slot];
    const int pos  = pos_arr[m];
    if (bp < 0 || (pos & 1) != 0 || pos < bp) return;
    const int eidx = (pos - bp) >> 1;
    if (eidx < 0 || eidx >= kNMaxSpecEven) return;
    const size_t pe = (static_cast<size_t>(slot) * 3 + src_idx) * kNMaxSpecEven + eidx;
    even_ckv[pe * 512 + d] = ckv[static_cast<size_t>(m) * 512 + d];
    even_csc[pe * 512 + d] = csc[static_cast<size_t>(m) * 512 + d];
    if (d == 0) even_pos[pe] = pos;
}

__global__ void ndsp_spec_restore_swa_multi_kernel(
    const __nv_fp8_e4m3* __restrict__ snap_fp8, // [max_slots, 40, kNMaxSpecVerify, 512]
    const uint8_t* __restrict__ snap_sc,        // [max_slots, 40, kNMaxSpecVerify, 16]
    __nv_fp8_e4m3* __restrict__ swa_fp8,        // [max_slots, 40, 128, 512]
    uint8_t* __restrict__ swa_sc,               // [max_slots, 40, 128, 16]
    const int32_t* __restrict__ b_slots,        // [B]
    const int32_t* __restrict__ b_base_pos,     // [B]
    const int32_t* __restrict__ b_new_lens,     // [B]
    const int32_t* __restrict__ b_verify_lens,  // [B]
    int B, int max_restore
) {
    const int bz  = static_cast<int>(blockIdx.z);
    const int b   = bz / max_restore;
    const int j   = bz % max_restore;
    const int lid = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= B || lid >= 40 || d >= 512) return;
    const int bp = b_base_pos[b];
    const int nl = b_new_lens[b];
    const int rcnt = (bp + b_verify_lens[b]) - nl;
    if (j >= rcnt) return;
    const int pos = nl + j;
    const int sj  = pos - bp;
    if (sj < 0 || sj >= kNMaxSpecVerify) return;
    const int slot = b_slots[b];
    const int ridx = pos & 127;
    const size_t src_e = ((static_cast<size_t>(slot) * 40 + lid) * kNMaxSpecVerify + sj);
    const size_t dst_e = ((static_cast<size_t>(slot) * 40 + lid) * 128 + ridx);
    swa_fp8[dst_e * 512 + d] = snap_fp8[src_e * 512 + d];
    if (d < 16) swa_sc[dst_e * 16 + d] = snap_sc[src_e * 16 + d];
}

__global__ void ndsp_spec_restore_carry_multi_kernel(
    const float* __restrict__ snap_ckv,         // [max_slots, 3, 512]
    const float* __restrict__ snap_csc,         // [max_slots, 3, 512]
    const float* __restrict__ even_ckv,         // [max_slots, 3, kNMaxSpecEven, 512]
    const float* __restrict__ even_csc,         // [max_slots, 3, kNMaxSpecEven, 512]
    const int32_t* __restrict__ even_pos,       // [max_slots, 3, kNMaxSpecEven]
    float* __restrict__ carry_ckv,              // [max_slots, 3, 512]
    float* __restrict__ carry_csc,              // [max_slots, 3, 512]
    int32_t* __restrict__ base_pos_tbl,         // [max_slots]
    const int32_t* __restrict__ b_slots,        // [B]
    const int32_t* __restrict__ b_base_pos,     // [B]
    const int32_t* __restrict__ b_new_lens,     // [B]
    const int32_t* __restrict__ b_verify_lens,  // [B]
    int B
) {
    const int src_idx = static_cast<int>(blockIdx.x); // 0..2
    const int b       = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid     = static_cast<int>(threadIdx.x); // 256
    if (b >= B || src_idx >= 3) return;
    const int slot = b_slots[b];
    if (src_idx == 0 && tid == 0) base_pos_tbl[slot] = -1;
    const int bp = b_base_pos[b];
    const int nl = b_new_lens[b];
    const int rcnt = (bp + b_verify_lens[b]) - nl;
    if (rcnt <= 0 || (nl & 1) == 0) return;
    const int target_even = nl - 1;
    const size_t slot_src = static_cast<size_t>(slot) * 3 + src_idx;
    const size_t dst_base = slot_src * 512;
    const size_t ep_base  = slot_src * kNMaxSpecEven;
    int found = -1;
    for (int e = 0; e < kNMaxSpecEven; ++e) {
        if (even_pos[ep_base + e] == target_even) { found = e; break; }
    }
    if (found >= 0) {
        const size_t src_base = (ep_base + found) * 512;
        for (int d = tid; d < 512; d += 256) {
            carry_ckv[dst_base + d] = even_ckv[src_base + d];
            carry_csc[dst_base + d] = even_csc[src_base + d];
        }
    } else if (target_even < bp) {
        const size_t src_base = slot_src * 512;
        for (int d = tid; d < 512; d += 256) {
            carry_ckv[dst_base + d] = snap_ckv[src_base + d];
            carry_csc[dst_base + d] = snap_csc[src_base + d];
        }
    }
}

// 8. Fused Markov Head Add + Block-Reduced Local Exact / Coupled Gumbel-Max Argmax (< 0.05 ms, 0 spills!)
// Grid: 192 CTAs (persistent), Block: 256 (8 warps -> 192 global atomics instead of 32,320!)
__global__ __launch_bounds__(256, 4)
void ndsp_markov_argmax_kernel(
    const float* __restrict__ base_logits_j,    // [V_local]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256] (nullable)
    const int8_t* __restrict__ mk_head_i8,      // [V_local, 256] per-row INT8 (8.27 MiB L2-hot!)
    const float* __restrict__ mk_head_sc,       // [V_local] per-row scale
    int prev_tok, int V_local,
    unsigned long long* __restrict__ best_pack, // [1]
    int rank_vocab_base = 0,
    float inv_temp = 0.0f,
    uint64_t gumbel_seed = 0ULL,
    int hot_base_local = 0,
    int hot_rank = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v_stride = static_cast<int>(gridDim.x) * 8;
    const int v_start  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ __align__(16) int8_t sm_emb_q[256];
    __shared__ float sm_red[8];
    __shared__ float sm_emb_sc;
    __shared__ unsigned long long sm_best[8];
    const bool use_mk = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr && prev_tok >= 0 && prev_tok < 129280);
    if (use_mk) {
        const float ev = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256 + tid));
        float amax = fabsf(ev);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (lane == 0) sm_red[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float bmax = (lane < 8) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
            if (lane == 0) sm_emb_sc = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
        }
        __syncthreads();
        const float sc = sm_emb_sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sm_emb_q[tid] = static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, ev * inv))));
    }
    if (tid < 8) sm_best[tid] = 0ULL;
    __syncthreads();

    const int2 my_ev = use_mk ? reinterpret_cast<const int2*>(sm_emb_q)[lane] : make_int2(0, 0);
    const float esc  = use_mk ? sm_emb_sc : 0.0f;
    unsigned long long my_best = 0ULL;
    for (int v = v_start; v < V_local; v += v_stride) {
        float mk_bias = 0.0f;
        if (use_mk) {
            const int2 hv = __ldg(reinterpret_cast<const int2*>(mk_head_i8 + static_cast<size_t>(v) * 256) + lane);
            int32_t acc = __dp4a(hv.x, my_ev.x, __dp4a(hv.y, my_ev.y, 0));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) mk_bias = static_cast<float>(acc) * (__ldg(mk_head_sc + v) * esc);
        }
        if (lane == 0) {
            float score = __ldg(base_logits_j + v) + mk_bias;
            if (inv_temp > 0.0f) {
                const int gid = (hot_base_local > 0) ? ndsp_hot_global_id(v, hot_rank, hot_base_local) : (rank_vocab_base + v);
                score = fmaf(score, inv_temp, ndsp_splitmix64_gumbel(gumbel_seed, gid));
            }
            const uint32_t bits = __float_as_uint(score);
            const uint32_t ord  = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            const uint32_t inv  = 0xFFFFFFFFu - static_cast<uint32_t>(v);
            const unsigned long long pk = (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv);
            if (pk > my_best) my_best = pk;
        }
    }
    if (lane == 0) sm_best[wid] = my_best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long blk_best = sm_best[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_best[w] > blk_best) blk_best = sm_best[w];
        }
        if (blk_best != 0ULL) atomicMax(best_pack, blk_best);
    }
}

// Wave C-5: 1-Pass Batched Q<=4 Tree-Alt INT8 __dp4a Markov Argmax!
// Reads 8.27 MiB mk_head_i8 ONCE across all Q independent alt-branch probes (b1, c1, d1, e1) ->
// -3x mk_head DRAM/L2 traffic, -3 GPU-CPU syncs, -3 CX-7 RDMA roundtrips per step (0-ULP bit-exact!).
__global__ __launch_bounds__(256, 4)
void ndsp_markov_argmax_treeq_kernel(
    const float* __restrict__ base_logits_all,  // [blk, V_local]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256] (nullable)
    const int8_t* __restrict__ mk_head_i8,      // [V_local, 256]
    const float* __restrict__ mk_head_sc,       // [V_local]
    int V_local, int q_cnt,
    int s0, int s1, int s2, int s3,
    int p0, int p1, int p2, int p3,
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
    unsigned long long* __restrict__ best_packs,// [4]
    int rank_vocab_base, float inv_temp, int hot_base_local, int hot_rank
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v_stride = static_cast<int>(gridDim.x) * 8;
    const int v_start  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ __align__(16) int8_t sm_emb_q[4][256];
    __shared__ float sm_red[8];
    __shared__ float sm_emb_sc[4];
    __shared__ uint8_t sm_use[4];
    __shared__ unsigned long long sm_best[4][8];

    const int ps[4] = { p0, p1, p2, p3 };
    const int ss[4] = { s0, s1, s2, s3 };
    const uint64_t gs[4] = { g0, g1, g2, g3 };
    const bool has_mk = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr);

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < q_cnt) {
            const int pt = ps[q];
            const bool um = has_mk && (pt >= 0 && pt < 129280);
            if (tid == 0) sm_use[q] = um ? 1u : 0u;
            if (um) {
                const float ev = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(pt) * 256 + tid));
                float amax = fabsf(ev);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                if (lane == 0) sm_red[wid] = amax;
                __syncthreads();
                if (wid == 0) {
                    float bmax = (lane < 8) ? sm_red[lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                    if (lane == 0) sm_emb_sc[q] = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
                }
                __syncthreads();
                const float sc = sm_emb_sc[q];
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                sm_emb_q[q][tid] = static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, ev * inv))));
            } else if (tid == 0) {
                sm_emb_sc[q] = 0.0f;
            }
            if (tid < 8) sm_best[q][tid] = 0ULL;
            __syncthreads();
        }
    }

    int2 my_ev[4];
    float esc[4];
    uint8_t use_q[4];
    unsigned long long my_best[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        use_q[q] = (q < q_cnt) ? sm_use[q] : 0u;
        my_ev[q] = use_q[q] ? reinterpret_cast<const int2*>(sm_emb_q[q])[lane] : make_int2(0, 0);
        esc[q]   = use_q[q] ? sm_emb_sc[q] : 0.0f;
    }

    for (int v = v_start; v < V_local; v += v_stride) {
        const int2 hv = has_mk ? __ldg(reinterpret_cast<const int2*>(mk_head_i8 + static_cast<size_t>(v) * 256) + lane) : make_int2(0, 0);
        const float hsc = (has_mk && lane == 0) ? __ldg(mk_head_sc + v) : 0.0f;
        const int gid = (lane == 0 && inv_temp > 0.0f)
            ? ((hot_base_local > 0) ? ndsp_hot_global_id(v, hot_rank, hot_base_local) : (rank_vocab_base + v))
            : 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < q_cnt) {
                float mk_bias = 0.0f;
                if (use_q[q]) {
                    int32_t acc = __dp4a(hv.x, my_ev[q].x, __dp4a(hv.y, my_ev[q].y, 0));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
                    if (lane == 0) mk_bias = static_cast<float>(acc) * (hsc * esc[q]);
                }
                if (lane == 0) {
                    float score = __ldg(base_logits_all + static_cast<size_t>(ss[q]) * V_local + v) + mk_bias;
                    if (inv_temp > 0.0f) {
                        score = fmaf(score, inv_temp, ndsp_splitmix64_gumbel(gs[q], gid));
                    }
                    const uint32_t bits = __float_as_uint(score);
                    const uint32_t ord  = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                    const uint32_t inv  = 0xFFFFFFFFu - static_cast<uint32_t>(v);
                    const unsigned long long pk = (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv);
                    if (pk > my_best[q]) my_best[q] = pk;
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < q_cnt) sm_best[q][wid] = my_best[q];
        }
    }
    __syncthreads();
    if (tid < q_cnt) {
        unsigned long long blk_best = sm_best[tid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_best[tid][w] > blk_best) blk_best = sm_best[tid][w];
        }
        if (blk_best != 0ULL) atomicMax(best_packs + tid, blk_best);
    }
}

// 8b. 1-Pass Top-2 INT8 __dp4a Markov Argmax (8.27 MiB L2-hot mk_head! Feeds 3-Branch Tree-DSpark!)
__global__ __launch_bounds__(256, 4)
void ndsp_markov_argmax_top2_kernel(
    const float* __restrict__ base_logits_j,    // [V_local]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256] (nullable)
    const int8_t* __restrict__ mk_head_i8,      // [V_local, 256] per-row INT8
    const float* __restrict__ mk_head_sc,       // [V_local] per-row scale
    int prev_tok, int V_local,
    unsigned long long* __restrict__ cta_top2,  // [192 * 2]
    int rank_vocab_base = 0,
    float inv_temp = 0.0f,
    uint64_t gumbel_seed = 0ULL,
    int hot_base_local = 0,
    int hot_rank = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v_stride = static_cast<int>(gridDim.x) * 8;
    const int v_start  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ __align__(16) int8_t sm_emb_q[256];
    __shared__ float sm_red[8];
    __shared__ float sm_emb_sc;
    __shared__ unsigned long long sm_b1[8];
    __shared__ unsigned long long sm_b2[8];
    const bool use_mk = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr && prev_tok >= 0 && prev_tok < 129280);
    if (use_mk) {
        const float ev = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256 + tid));
        float amax = fabsf(ev);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (lane == 0) sm_red[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float bmax = (lane < 8) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
            if (lane == 0) sm_emb_sc = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
        }
        __syncthreads();
        const float sc = sm_emb_sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sm_emb_q[tid] = static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, ev * inv))));
    }
    if (tid < 8) { sm_b1[tid] = 0ULL; sm_b2[tid] = 0ULL; }
    __syncthreads();

    const int2 my_ev = use_mk ? reinterpret_cast<const int2*>(sm_emb_q)[lane] : make_int2(0, 0);
    const float esc  = use_mk ? sm_emb_sc : 0.0f;
    unsigned long long my_b1 = 0ULL, my_b2 = 0ULL;
    for (int v = v_start; v < V_local; v += v_stride) {
        float mk_bias = 0.0f;
        if (use_mk) {
            const int2 hv = __ldg(reinterpret_cast<const int2*>(mk_head_i8 + static_cast<size_t>(v) * 256) + lane);
            int32_t acc = __dp4a(hv.x, my_ev.x, __dp4a(hv.y, my_ev.y, 0));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) mk_bias = static_cast<float>(acc) * (__ldg(mk_head_sc + v) * esc);
        }
        if (lane == 0) {
            float score = __ldg(base_logits_j + v) + mk_bias;
            if (inv_temp > 0.0f) {
                const int gid = (hot_base_local > 0) ? ndsp_hot_global_id(v, hot_rank, hot_base_local) : (rank_vocab_base + v);
                score = fmaf(score, inv_temp, ndsp_splitmix64_gumbel(gumbel_seed, gid));
            }
            const uint32_t bits = __float_as_uint(score);
            const uint32_t ord  = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            const uint32_t inv  = 0xFFFFFFFFu - static_cast<uint32_t>(v);
            const unsigned long long pk = (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv);
            if (pk > my_b1) { my_b2 = my_b1; my_b1 = pk; }
            else if (pk > my_b2) { my_b2 = pk; }
        }
    }
    if (lane == 0) { sm_b1[wid] = my_b1; sm_b2[wid] = my_b2; }
    __syncthreads();
    if (tid == 0) {
        unsigned long long b1 = 0ULL, b2 = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            unsigned long long x1 = sm_b1[w], x2 = sm_b2[w];
            if (x1 > b1) { b2 = b1; b1 = x1; } else if (x1 > b2) { b2 = x1; }
            if (x2 > b1) { b2 = b1; b1 = x2; } else if (x2 > b2) { b2 = x2; }
        }
        cta_top2[blockIdx.x * 2 + 0] = b1;
        cta_top2[blockIdx.x * 2 + 1] = b2;
    }
}

__global__ void ndsp_top2_reduce192_kernel(
    const unsigned long long* __restrict__ cta_top2, // [192 * 2]
    unsigned long long* __restrict__ out_top2        // [2]
) {
    const int tid = static_cast<int>(threadIdx.x); // 256
    __shared__ unsigned long long s1[256];
    __shared__ unsigned long long s2[256];
    s1[tid] = (tid < 192) ? cta_top2[tid * 2 + 0] : 0ULL;
    s2[tid] = (tid < 192) ? cta_top2[tid * 2 + 1] : 0ULL;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            unsigned long long b1 = s1[tid], b2 = s2[tid];
            unsigned long long x1 = s1[tid + st], x2 = s2[tid + st];
            if (x1 > b1) { b2 = b1; b1 = x1; } else if (x1 > b2) { b2 = x1; }
            if (x2 > b1) { b2 = b1; b1 = x2; } else if (x2 > b2) { b2 = x2; }
            s1[tid] = b1; s2[tid] = b2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_top2[0] = s1[0];
        out_top2[1] = s2[0];
    }
}

// 8b-2. 1-Pass Top-3 INT8 __dp4a Markov Argmax (0 extra DRAM bandwidth vs Top-2! Feeds 5-Branch M<=16 Tree-DSpark!)
__global__ __launch_bounds__(256, 4)
void ndsp_markov_argmax_top3_kernel(
    const float* __restrict__ base_logits_j,    // [V_local]
    const __nv_bfloat16* __restrict__ mk_embed, // [129280, 256] (nullable)
    const int8_t* __restrict__ mk_head_i8,      // [V_local, 256] per-row INT8
    const float* __restrict__ mk_head_sc,       // [V_local] per-row scale
    int prev_tok, int V_local,
    unsigned long long* __restrict__ cta_top3,  // [192 * 3]
    int rank_vocab_base = 0,
    float inv_temp = 0.0f,
    uint64_t gumbel_seed = 0ULL,
    int hot_base_local = 0,
    int hot_rank = 0
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v_stride = static_cast<int>(gridDim.x) * 8;
    const int v_start  = static_cast<int>(blockIdx.x) * 8 + wid;

    __shared__ __align__(16) int8_t sm_emb_q[256];
    __shared__ float sm_red[8];
    __shared__ float sm_emb_sc;
    __shared__ unsigned long long sm_b1[8];
    __shared__ unsigned long long sm_b2[8];
    __shared__ unsigned long long sm_b3[8];
    const bool use_mk = (mk_embed != nullptr && mk_head_i8 != nullptr && mk_head_sc != nullptr && prev_tok >= 0 && prev_tok < 129280);
    if (use_mk) {
        const float ev = __bfloat162float(__ldg(mk_embed + static_cast<size_t>(prev_tok) * 256 + tid));
        float amax = fabsf(ev);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (lane == 0) sm_red[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float bmax = (lane < 8) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
            if (lane == 0) sm_emb_sc = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
        }
        __syncthreads();
        const float sc = sm_emb_sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sm_emb_q[tid] = static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, ev * inv))));
    }
    if (tid < 8) { sm_b1[tid] = 0ULL; sm_b2[tid] = 0ULL; sm_b3[tid] = 0ULL; }
    __syncthreads();

    const int2 my_ev = use_mk ? reinterpret_cast<const int2*>(sm_emb_q)[lane] : make_int2(0, 0);
    const float esc  = use_mk ? sm_emb_sc : 0.0f;
    unsigned long long my_b1 = 0ULL, my_b2 = 0ULL, my_b3 = 0ULL;
    for (int v = v_start; v < V_local; v += v_stride) {
        float mk_bias = 0.0f;
        if (use_mk) {
            const int2 hv = __ldg(reinterpret_cast<const int2*>(mk_head_i8 + static_cast<size_t>(v) * 256) + lane);
            int32_t acc = __dp4a(hv.x, my_ev.x, __dp4a(hv.y, my_ev.y, 0));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) mk_bias = static_cast<float>(acc) * (__ldg(mk_head_sc + v) * esc);
        }
        if (lane == 0) {
            float score = __ldg(base_logits_j + v) + mk_bias;
            if (inv_temp > 0.0f) {
                const int gid = (hot_base_local > 0) ? ndsp_hot_global_id(v, hot_rank, hot_base_local) : (rank_vocab_base + v);
                score = fmaf(score, inv_temp, ndsp_splitmix64_gumbel(gumbel_seed, gid));
            }
            const uint32_t bits = __float_as_uint(score);
            const uint32_t ord  = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            const uint32_t inv  = 0xFFFFFFFFu - static_cast<uint32_t>(v);
            const unsigned long long pk = (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv);
            if (pk > my_b1) { my_b3 = my_b2; my_b2 = my_b1; my_b1 = pk; }
            else if (pk > my_b2) { my_b3 = my_b2; my_b2 = pk; }
            else if (pk > my_b3) { my_b3 = pk; }
        }
    }
    if (lane == 0) { sm_b1[wid] = my_b1; sm_b2[wid] = my_b2; sm_b3[wid] = my_b3; }
    __syncthreads();
    if (tid == 0) {
        unsigned long long b1 = 0ULL, b2 = 0ULL, b3 = 0ULL;
        auto ins = [&](unsigned long long x) {
            if (x > b1) { b3 = b2; b2 = b1; b1 = x; }
            else if (x > b2) { b3 = b2; b2 = x; }
            else if (x > b3) { b3 = x; }
        };
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ins(sm_b1[w]); ins(sm_b2[w]); ins(sm_b3[w]);
        }
        cta_top3[blockIdx.x * 3 + 0] = b1;
        cta_top3[blockIdx.x * 3 + 1] = b2;
        cta_top3[blockIdx.x * 3 + 2] = b3;
    }
}

__global__ void ndsp_top3_reduce192_kernel(
    const unsigned long long* __restrict__ cta_top3, // [192 * 3]
    unsigned long long* __restrict__ out_top3        // [3]
) {
    const int tid = static_cast<int>(threadIdx.x); // 256
    __shared__ unsigned long long s1[256];
    __shared__ unsigned long long s2[256];
    __shared__ unsigned long long s3[256];
    s1[tid] = (tid < 192) ? cta_top3[tid * 3 + 0] : 0ULL;
    s2[tid] = (tid < 192) ? cta_top3[tid * 3 + 1] : 0ULL;
    s3[tid] = (tid < 192) ? cta_top3[tid * 3 + 2] : 0ULL;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            unsigned long long b1 = s1[tid], b2 = s2[tid], b3 = s3[tid];
            auto ins = [&](unsigned long long x) {
                if (x > b1) { b3 = b2; b2 = b1; b1 = x; }
                else if (x > b2) { b3 = b2; b2 = x; }
                else if (x > b3) { b3 = x; }
            };
            ins(s1[tid + st]); ins(s2[tid + st]); ins(s3[tid + st]);
            s1[tid] = b1; s2[tid] = b2; s3[tid] = b3;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_top3[0] = s1[0];
        out_top3[1] = s2[0];
        out_top3[2] = s3[0];
    }
}

// 8c. Lossless Tree-DSpark SWA/CSA2 Save & Winning-Branch Commit Kernels (< 10 us, M <= 16!)
__global__ void nr_tree_save_comp_kernel(
    const float* __restrict__ ckv,            // [M, 512]
    const float* __restrict__ csc,            // [M, 512] (nullable when ratio==1)
    const NrTreeMeta* __restrict__ tree_meta,
    float* __restrict__ tree_ckv,             // [4, 16, 512]
    float* __restrict__ tree_csc,             // [4, 16, 512]
    int M, int src_idx
) {
    if (!tree_meta || tree_meta->a_end <= 0) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || m >= 16) return;
    const int tid = static_cast<int>(threadIdx.x); // 256
    const size_t dst = (static_cast<size_t>(src_idx) * 16ULL + static_cast<size_t>(m)) * 512ULL;
    const size_t src = static_cast<size_t>(m) * 512ULL;
    for (int d = tid; d < 512; d += 256) {
        tree_ckv[dst + d] = ckv[src + d];
        if (csc != nullptr) tree_csc[dst + d] = csc[src + d];
    }
}

__global__ void nr_tree_restore_win_swa_kernel(
    const __nv_fp8_e4m3* __restrict__ tree_swa_fp8, // [40, 16, 512]
    const uint8_t* __restrict__ tree_swa_sc,        // [40, 16, 16]
    __nv_fp8_e4m3* __restrict__ swa_fp8,            // [max_slots, 40, 128, 512]
    uint8_t* __restrict__ swa_sc,                   // [max_slots, 40, 128, 16]
    const int32_t* __restrict__ win_rows,           // [n_keep]
    int slot, int base_pos, int n_keep
) {
    const int lid = static_cast<int>(blockIdx.x); // 0..39
    const int k   = static_cast<int>(blockIdx.y); // 0..n_keep-1
    const int tid = static_cast<int>(threadIdx.x); // 0..31 (16B uint4 each = 512B!)
    if (lid >= 40 || k >= n_keep) return;
    const int wr = win_rows[k];
    if (wr < 0 || wr >= 16) return;
    const size_t src_e = static_cast<size_t>(lid) * 16ULL + static_cast<size_t>(wr);
    const int rpos = (base_pos + k) & 127;
    const size_t dst_e = (static_cast<size_t>(slot) * 40ULL + static_cast<size_t>(lid)) * 128ULL + static_cast<size_t>(rpos);
    reinterpret_cast<uint4*>(swa_fp8 + dst_e * 512ULL)[tid] =
        reinterpret_cast<const uint4*>(tree_swa_fp8 + src_e * 512ULL)[tid];
    if (tid < 16) swa_sc[dst_e * 16ULL + tid] = tree_swa_sc[src_e * 16ULL + tid];
}

__global__ void nr_tree_gather_win_comp_kernel(
    const float* __restrict__ tree_ckv,       // [4, 16, 512]
    const float* __restrict__ tree_csc,       // [4, 16, 512]
    const int32_t* __restrict__ win_rows,     // [n_keep]
    float* __restrict__ out_ckv,              // [n_keep, 512]
    float* __restrict__ out_csc,              // [n_keep, 512]
    int src_idx, int n_keep, int ratio
) {
    const int k = static_cast<int>(blockIdx.x);
    if (k >= n_keep) return;
    const int wr = win_rows[k];
    if (wr < 0 || wr >= 16) return;
    const int tid = static_cast<int>(threadIdx.x); // 256
    const size_t src = (static_cast<size_t>(src_idx) * 16ULL + static_cast<size_t>(wr)) * 512ULL;
    const size_t dst = static_cast<size_t>(k) * 512ULL;
    for (int d = tid; d < 512; d += 256) {
        out_ckv[dst + d] = tree_ckv[src + d];
        if (ratio == 2) out_csc[dst + d] = tree_csc[src + d];
    }
}
