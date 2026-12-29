#pragma once
// ============================================================================
// WenFeng Hot-Plug PEFT LoRA + GLP v1-v4 (hc_fold_pre_engram) CUDA Kernels
// - Zero-Spill sm_121a (0 LOCAL / 0 STACK)
// - 0-ULP Base Isolation: rows with adapter_id==0 / glp_id==0 are mathematically untouched!
// - In-Graph AG4-Preserving TP4 Sharding for wq_a, wkv, wq_b, wo_b, shexp_w2
// - GLP v4 Oblique Biorthogonal (W != V) + ReLU Half-Space Clamping + DSML/JSON Gate
// ============================================================================

static constexpr int kNMaxLoraAdapters = 8; // slot 0 = base (none), 1..7 = hot-loaded PEFT LoRAs
static constexpr int kNMaxGlpProfiles  = 8; // slot 0 = off,         1..7 = hot-loaded GLP v1-v4
static constexpr int kNMaxLoraRank     = 64;
static constexpr int kNMaxGlpRank      = 16;

// Target indices inside each layer of an adapter
static constexpr int kLoraTgtWqA     = 0; // K=5120, N=1280 (replicated)
static constexpr int kLoraTgtWkv     = 1; // K=5120, N=512  (replicated)
static constexpr int kLoraTgtWqB     = 2; // K=1280, N=8192 (row-sharded TP4)
static constexpr int kLoraTgtWoB     = 3; // K=2048, N=5120 (col-sharded A, replicated B -> exact AG4!)
static constexpr int kLoraTgtShW2    = 4; // K=576,  N=5120 (col-sharded A, replicated B -> exact AG4!)
static constexpr int kLoraNumTargets = 5;

struct NrLoraTargetGpu {
    __nv_bfloat16* A;      // [r, K_tp4] row-major (TP4 sharded)
    __nv_bfloat16* B;      // [r, N_tp4] row-major (TP4 sharded, coalesced across N)
    __nv_bfloat16* A_full; // [r, K_full] row-major (SP4 full; aliases A when K is replicated)
    __nv_bfloat16* B_full; // [r, N_full] row-major (SP4 full; aliases B when N is replicated)
    int rank;
    float scale;           // lora_alpha / r
    size_t tp_bytes;
    size_t full_bytes;
};

struct NrLoraAdapterGpu {
    bool active;
    int first_layer;
    int last_layer;
    uint64_t gpu_bytes;
    NrLoraTargetGpu tgt[kNLayers][kLoraNumTargets];
};

struct NrGlpLayerGpu {
    __nv_bfloat16* W; // [k, 5120] probe vectors
    __nv_bfloat16* V; // [k, 5120] steer vectors (== W for v1-v3, oblique for v4)
    float* bias;      // [k]
    float* tau;       // [k] ReLU half-space threshold
    int rank;         // 0..kNMaxGlpRank
    float layer_scale;
    int relu_mode;    // 0 = linear (v1-v3), 1 = ReLU half-space max(0, dot - b - tau) (v4)
};

struct NrGlpProfileGpu {
    bool active;
    int first_layer;
    int last_layer;
    uint64_t gpu_bytes;
    NrGlpLayerGpu layers[kNLayers];
};

// Device-visible compact descriptor arrays passed to kernels (zero host sync!)
struct NrLoraTargetPtrs {
    const __nv_bfloat16* A[kNMaxLoraAdapters];
    const __nv_bfloat16* B[kNMaxLoraAdapters];
    int rank[kNMaxLoraAdapters];
    float scale[kNMaxLoraAdapters];
};

struct NrGlpLayerPtrs {
    const __nv_bfloat16* W[kNMaxGlpProfiles];
    const __nv_bfloat16* V[kNMaxGlpProfiles];
    const float* bias[kNMaxGlpProfiles];
    const float* tau[kNMaxGlpProfiles];
    int rank[kNMaxGlpProfiles];
    float layer_scale[kNMaxGlpProfiles];
    int relu_mode[kNMaxGlpProfiles];
};

// Stage A: z[m, r] = sum_{k=0..K-1} x[m, k] * A[aid, r, k]  (grid: (max_r, M), block: 256)
// Rows with aid==0 or !A[aid] write 0.0f immediately -> 0-ULP base isolation!
// Optional x_grp_stride (>0, e.g. 1024 for SP4 group-major [8, M, 1024] d_o_mid) supports zero-copy group-major reads.
__global__ __launch_bounds__(256, 4)
void nr_lora_stage_a_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] or [K/x_grp_stride, M, x_grp_stride]
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    float* __restrict__ z_out,                // [M, kNMaxLoraRank]
    int M, int K, int x_grp_stride = 0
) {
    const int r = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || r >= kNMaxLoraRank) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int aid = row_aid ? __ldg(row_aid + m) : 0;
    if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.A[aid] || r >= ptrs.rank[aid]) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }
    const float req_sc = row_scale ? __ldg(row_scale + m) : 1.0f;
    if (req_sc == 0.0f) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }

    const __nv_bfloat16* ar = ptrs.A[aid] + static_cast<size_t>(r) * K;
    const int k8 = K >> 3;
    const uint4* a8 = reinterpret_cast<const uint4*>(ar);
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    const int grp8 = x_grp_stride >> 3;

    float acc = 0.0f;
    if (grp8 > 0) {
        const size_t m_grp = static_cast<size_t>((M + 127) & ~127);
        for (int i = tid; i < k8; i += 256) {
            const int g = i / grp8;
            const int il = i - g * grp8;
            const size_t x_idx = (static_cast<size_t>(g) * m_grp + static_cast<size_t>(m)) * static_cast<size_t>(grp8) + static_cast<size_t>(il);
            const uint4 xv = __ldg(x8_base + x_idx);
            const uint4 av = __ldg(a8 + i);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(px[j]);
                float2 fa = __bfloat1622float2(pa[j]);
                acc = fmaf(fx.x, fa.x, fmaf(fx.y, fa.y, acc));
            }
        }
    } else {
        const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
        for (int i = tid; i < k8; i += 256) {
            const uint4 xv = __ldg(x8 + i);
            const uint4 av = __ldg(a8 + i);
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(px[j]);
                float2 fa = __bfloat1622float2(pa[j]);
                acc = fmaf(fx.x, fa.x, fmaf(fx.y, fa.y, acc));
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        const float v = tot * (ptrs.scale[aid] * req_sc);
        z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = isfinite(v) ? fmaxf(-65504.0f, fminf(65504.0f, v)) : 0.0f;
    }
}

// Stage A (Fused BF16 Shared-Expert SwiGLU for SP4 d_sh_gu [M_sp, 2*K] where K=2304!)
// Computes exact DeepSeek-V4.1 clamped BF16 SwiGLU on-the-fly with 0 extra DRAM buffers and 0-Spill SASS.
__global__ __launch_bounds__(256, 4)
void nr_lora_stage_a_sh_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ sh_gu,  // [M, 2*K]: gate [0..K), up [K..2*K)
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    float* __restrict__ z_out,                // [M, kNMaxLoraRank]
    int M, int K
) {
    const int r = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || r >= kNMaxLoraRank) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int aid = row_aid ? __ldg(row_aid + m) : 0;
    if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.A[aid] || r >= ptrs.rank[aid]) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }
    const float req_sc = row_scale ? __ldg(row_scale + m) : 1.0f;
    if (req_sc == 0.0f) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }

    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K) * 2ULL;
    const uint4* g8 = reinterpret_cast<const uint4*>(sh_gu + row_off);
    const uint4* u8 = reinterpret_cast<const uint4*>(sh_gu + row_off + static_cast<size_t>(K));
    const uint4* a8 = reinterpret_cast<const uint4*>(ptrs.A[aid] + static_cast<size_t>(r) * K);
    const int k8 = K >> 3;

    float acc = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 gv = __ldg(g8 + i);
        const uint4 uv = __ldg(u8 + i);
        const uint4 av = __ldg(a8 + i);
        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(pg[j]);
            float2 fu = __bfloat1622float2(pu[j]);
            float2 fa = __bfloat1622float2(pa[j]);
            const float g0 = fminf(fg.x, 10.0f), u0 = fmaxf(-10.0f, fminf(fu.x, 10.0f));
            const float g1 = fminf(fg.y, 10.0f), u1 = fmaxf(-10.0f, fminf(fu.y, 10.0f));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
                (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0,
                (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1));
            float2 fx = __bfloat1622float2(b2);
            acc = fmaf(fx.x, fa.x, fmaf(fx.y, fa.y, acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        const float v = tot * (ptrs.scale[aid] * req_sc);
        z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = isfinite(v) ? fmaxf(-65504.0f, fminf(65504.0f, v)) : 0.0f;
    }
}

// Stage A (MXFP8 input variant for fused shared-expert SwiGLU `d_sh_fp8` + `d_sh_sc` across ALL M!)
__global__ __launch_bounds__(256, 4)
void nr_lora_stage_a_mxfp8_kernel(
    const __nv_fp8_e4m3* __restrict__ x_fp8,  // [M, K]
    const uint8_t* __restrict__ x_sc,         // [M, K/32]
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    float* __restrict__ z_out,                // [M, kNMaxLoraRank]
    int M, int K
) {
    const int r = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || r >= kNMaxLoraRank) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int aid = row_aid ? __ldg(row_aid + m) : 0;
    if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.A[aid] || r >= ptrs.rank[aid]) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }
    const float req_sc = row_scale ? __ldg(row_scale + m) : 1.0f;
    if (req_sc == 0.0f) {
        if (tid == 0) z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = 0.0f;
        return;
    }
    const __nv_fp8_e4m3* xm = x_fp8 + static_cast<size_t>(m) * K;
    const uint8_t* sm_x = x_sc + static_cast<size_t>(m) * (K >> 5);
    const __nv_bfloat16* ar = ptrs.A[aid] + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const uint8_t sc_u8 = __ldg(sm_x + (k >> 5));
        const uint8_t raw_x = __ldg(reinterpret_cast<const uint8_t*>(xm + k));
        // Sanitize MXFP8 NaN encodings (UE8M0 0xFF or E4M3 0x7F/0xFF) before accumulating LoRA projection
        const bool is_nan_x = (sc_u8 == 0xFFu) || ((raw_x & 0x7Fu) == 0x7Fu);
        const float sc = is_nan_x ? 0.0f : nr_ue8m0_to_f32(sc_u8);
        const __nv_fp8_e4m3 x_fp8_val = *reinterpret_cast<const __nv_fp8_e4m3*>(&raw_x);
        const float xv = is_nan_x ? 0.0f : (static_cast<float>(x_fp8_val) * sc);
        const float av = __bfloat162float(__ldg(ar + k));
        acc = fmaf(xv, av, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sm[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        const float v = tot * (ptrs.scale[aid] * req_sc);
        z_out[static_cast<size_t>(m) * kNMaxLoraRank + r] = isfinite(v) ? fmaxf(-65504.0f, fminf(65504.0f, v)) : 0.0f;
    }
}

// Stage B: y[m, y_col_off + n] += sum_{r=0..rank-1} z[m, r] * B[aid, r, n]  (grid: ((N+255)/256, M), block: 256)
// Supports BF16, FP32, and FP16 (for SP4 d_q_loc) outputs + optional strided row pitch `y_ld` (for fused d_qakv).
// Rows with aid==0 return immediately without touching y -> 0-ULP bit-identical base output!
__global__ __launch_bounds__(256, 4)
void nr_lora_stage_b_add_bf16_kernel(
    const float* __restrict__ z_in,           // [M, kNMaxLoraRank]
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    __nv_bfloat16* __restrict__ y_bf16,       // [M, y_ld] (nullable)
    float* __restrict__ y_f32,                // [M, y_ld] (nullable)
    int M, int N,
    __half* __restrict__ y_f16 = nullptr,     // [M, y_ld] (nullable, SP4 q_f16)
    int y_ld = 0, int y_col_off = 0
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int aid = row_aid ? __ldg(row_aid + m) : 0;
    if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.B[aid]) return;
    const float req_sc = row_scale ? __ldg(row_scale + m) : 1.0f;
    if (req_sc == 0.0f) return;

    const int rank = ptrs.rank[aid];
    if (rank <= 0) return;

    __shared__ float sm_z[kNMaxLoraRank];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < rank) {
        sm_z[tid] = z_in[static_cast<size_t>(m) * kNMaxLoraRank + tid];
    }
    __syncthreads();
    if (n >= N) return;

    // B[aid] is stored [rank, N] row-major for 100% coalesced warp reads across n!
    const __nv_bfloat16* B_base = ptrs.B[aid];
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(sm_z[r], __bfloat162float(__ldg(B_base + static_cast<size_t>(r) * N + n)), acc);
    }
    // Guard against runaway LoRA delta overflow (non-finite -> 0.0f; finite clamped to safe FP16/BF16 range!)
    acc = isfinite(acc) ? fmaxf(-65504.0f, fminf(65504.0f, acc)) : 0.0f;
    const size_t ld = static_cast<size_t>(y_ld > 0 ? y_ld : N);
    const size_t y_idx = static_cast<size_t>(m) * ld + static_cast<size_t>(y_col_off + n);
    if (y_bf16) {
        __nv_bfloat16* dst = y_bf16 + y_idx;
        const float sum = __bfloat162float(*dst) + acc;
        *dst = __float2bfloat16(isfinite(sum) ? sum : __bfloat162float(*dst));
    } else if (y_f16) {
        __half* dst = y_f16 + y_idx;
        const float sum = __half2float(*dst) + acc;
        *dst = __float2half(isfinite(sum) ? fmaxf(-65504.0f, fminf(65504.0f, sum)) : __half2float(*dst));
    } else if (y_f32) {
        y_f32[y_idx] += acc;
    }
}

// ============================================================================
// WF-Tile32-All5-LoRA: 0-Spill Token-Tiled (BM=32) Prefill LoRA for ALL 5 Targets
// - Stage A: reads X ONCE per 8-rank block (8x less X DRAM) & shares A[r, k0..k0+255]
//   in SMEM across 32 tokens (32x less A DRAM), supporting contiguous, group-major
//   (d_o_mid), and fused clamped BF16 shared-expert SwiGLU inputs.
// - Stage B: hoists B[r, c2..c2+1] ONCE into registers via __ldg (32x less B DRAM),
//   applies vectorized bf162/half2 RMW across 32 tokens (64x-128x fewer CTAs).
// - Preserves 0-ULP base isolation (rows with aid==0 or scale==0 never touch Y).
// ============================================================================
template <bool FUSED_SH_SWIGLU>
__global__ __launch_bounds__(256, 2)
void wf_lora_tile32_stage_a_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] or [K/x_grp_stride, M, x_grp_stride] or [M, 2*K] if FUSED_SH_SWIGLU
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    float* __restrict__ z_out,                // [M, kNMaxLoraRank]
    int M, int K, int x_grp_stride = 0
) {
    const int m0  = static_cast<int>(blockIdx.x) * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;

    __shared__ int32_t sm_aid[32];
    __shared__ float   sm_sc[32];
    __shared__ uint4   sm_A[8][32]; // 4 KiB: 8 ranks x 256 BF16 weights shared across 32 tokens

    if (tid < 32) {
        const int gm = m0 + tid;
        int32_t aid = (gm < M && row_aid) ? __ldg(row_aid + gm) : 0;
        float   sc  = (gm < M && row_scale) ? __ldg(row_scale + gm) : 1.0f;
        if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.A[aid] || ptrs.rank[aid] <= 0 || sc == 0.0f) {
            aid = 0;
            sc  = 0.0f;
        }
        sm_aid[tid] = aid;
        sm_sc[tid]  = sc;
    }
    __syncthreads();

    // Fast tile-level adapter classification (uniform active adapter vs empty vs mixed)
    int first_aid = 0;
    bool mixed = false;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int a = sm_aid[i];
        if (a > 0) {
            if (first_aid == 0) first_aid = a;
            else if (first_aid != a) mixed = true;
        }
    }
    if (first_aid == 0) return; // Entire 32-token tile is base model (0-ULP skip!)

    const int k8 = K >> 3;
    const int grp8 = x_grp_stride >> 3;
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);

    auto run_for_adapter = [&](int target_aid) {
        const int rank = ptrs.rank[target_aid];
        const float a_scale = ptrs.scale[target_aid];
        const uint4* A_base = reinterpret_cast<const uint4*>(ptrs.A[target_aid]);

        // Process ranks in strips of 8 so accumulators fit in 32 regs (0 spills guaranteed!)
        for (int r0 = 0; r0 < rank; r0 += 8) {
            const int nr = (rank - r0 < 8) ? (rank - r0) : 8;
            float acc[4][8];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) acc[t][r] = 0.0f;
            }

            // Active mask for this warp's 4 tokens
            const int lm_base = wid * 4;
            bool act[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) act[t] = (sm_aid[lm_base + t] == target_aid);

            for (int kb = 0; kb < k8; kb += 32) {
                // Collaboratively load nr x 32 uint4 (256 BF16) of A into SMEM once for all 32 tokens
                const int r_ld = wid;
                const int idx_k = kb + lane;
                if (r_ld < nr && idx_k < k8) {
                    sm_A[r_ld][lane] = __ldg(A_base + static_cast<size_t>(r0 + r_ld) * static_cast<size_t>(k8) + static_cast<size_t>(idx_k));
                } else if (r_ld < 8) {
                    sm_A[r_ld][lane] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                if (idx_k < k8) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (!act[t]) continue;
                        const int gm = m0 + lm_base + t;
                        uint4 xv;
                        if constexpr (FUSED_SH_SWIGLU) {
                            const size_t row8 = static_cast<size_t>(gm) * static_cast<size_t>(k8) * 2ULL;
                            const uint4 gv = __ldg(x8_base + row8 + static_cast<size_t>(idx_k));
                            const uint4 uv = __ldg(x8_base + row8 + static_cast<size_t>(k8) + static_cast<size_t>(idx_k));
                            const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&gv);
                            const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&uv);
                            __nv_bfloat162* px = reinterpret_cast<__nv_bfloat162*>(&xv);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float2 fg = __bfloat1622float2(pg[j]);
                                float2 fu = __bfloat1622float2(pu[j]);
                                const float g0 = fminf(fg.x, 10.0f), u0 = fmaxf(-10.0f, fminf(fu.x, 10.0f));
                                const float g1 = fminf(fg.y, 10.0f), u1 = fmaxf(-10.0f, fminf(fu.y, 10.0f));
                                px[j] = __float22bfloat162_rn(make_float2(
                                    (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0,
                                    (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1));
                            }
                        } else if (grp8 > 0) {
                            const int g  = idx_k / grp8;
                            const int il = idx_k - g * grp8;
                            const size_t m_grp = static_cast<size_t>((M + 127) & ~127);
                            const size_t x_idx = (static_cast<size_t>(g) * m_grp + static_cast<size_t>(gm)) * static_cast<size_t>(grp8) + static_cast<size_t>(il);
                            xv = __ldg(x8_base + x_idx);
                        } else {
                            xv = __ldg(x8_base + static_cast<size_t>(gm) * static_cast<size_t>(k8) + static_cast<size_t>(idx_k));
                        }
                        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        const float2 fx0 = __bfloat1622float2(px[0]);
                        const float2 fx1 = __bfloat1622float2(px[1]);
                        const float2 fx2 = __bfloat1622float2(px[2]);
                        const float2 fx3 = __bfloat1622float2(px[3]);

                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < nr) {
                                const uint4 av = sm_A[r][lane];
                                const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);
                                float2 fa0 = __bfloat1622float2(pa[0]);
                                float2 fa1 = __bfloat1622float2(pa[1]);
                                float2 fa2 = __bfloat1622float2(pa[2]);
                                float2 fa3 = __bfloat1622float2(pa[3]);
                                float a = acc[t][r];
                                a = fmaf(fx0.x, fa0.x, fmaf(fx0.y, fa0.y, a));
                                a = fmaf(fx1.x, fa1.x, fmaf(fx1.y, fa1.y, a));
                                a = fmaf(fx2.x, fa2.x, fmaf(fx2.y, fa2.y, a));
                                a = fmaf(fx3.x, fa3.x, fmaf(fx3.y, fa3.y, a));
                                acc[t][r] = a;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Warp-reduce each (token, rank) and write z_out[gm, r0 + r]
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (!act[t]) continue;
                const int lm = lm_base + t;
                const int gm = m0 + lm;
                const float tot_sc = a_scale * sm_sc[lm];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < nr) {
                        float v = acc[t][r];
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                        if (lane == 0) {
                            const float zv = v * tot_sc;
                            z_out[static_cast<size_t>(gm) * kNMaxLoraRank + (r0 + r)] =
                                isfinite(zv) ? fmaxf(-65504.0f, fminf(65504.0f, zv)) : 0.0f;
                        }
                    }
                }
            }
        }
    };

    if (!mixed) {
        run_for_adapter(first_aid);
    } else {
        for (int a = 1; a < kNMaxLoraAdapters; ++a) {
            bool present = false;
            #pragma unroll
            for (int i = 0; i < 32; ++i) if (sm_aid[i] == a) present = true;
            if (present) run_for_adapter(a);
        }
    }
}

// Stage B (BM=32, BN=512 = 256 threads x 2 cols vectorized bf162/half2 RMW, register-hoisted B_T)
__global__ __launch_bounds__(256, 4)
void wf_lora_tile32_stage_b_add_kernel(
    const float* __restrict__ z_in,           // [M, kNMaxLoraRank]
    const int32_t* __restrict__ row_aid,      // [M]
    const float* __restrict__ row_scale,      // [M]
    NrLoraTargetPtrs ptrs,
    __nv_bfloat16* __restrict__ y_bf16,       // [M, y_ld] (nullable)
    __half* __restrict__ y_f16,               // [M, y_ld] (nullable)
    int M, int N, int y_ld = 0, int y_col_off = 0
) {
    const int m0  = static_cast<int>(blockIdx.y) * 32;
    const int n0  = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 2;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int32_t sm_aid[32];
    __shared__ float   sm_z[32][16]; // 2 KiB: supports up to rank 16 per pass

    if (tid < 32) {
        const int gm = m0 + tid;
        int32_t aid = (gm < M && row_aid) ? __ldg(row_aid + gm) : 0;
        float   sc  = (gm < M && row_scale) ? __ldg(row_scale + gm) : 1.0f;
        if (aid <= 0 || aid >= kNMaxLoraAdapters || !ptrs.B[aid] || ptrs.rank[aid] <= 0 || sc == 0.0f) {
            aid = 0;
        }
        sm_aid[tid] = aid;
    }
    __syncthreads();

    int first_aid = 0;
    bool mixed = false;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int a = sm_aid[i];
        if (a > 0) {
            if (first_aid == 0) first_aid = a;
            else if (first_aid != a) mixed = true;
        }
    }
    if (first_aid == 0) return;

    const size_t ld = static_cast<size_t>(y_ld > 0 ? y_ld : N);
    const bool col_valid = (n0 + 1 < N);

    auto apply_adapter = [&](int target_aid) {
        const int rank = ptrs.rank[target_aid];
        const __nv_bfloat16* B_base = ptrs.B[target_aid];
        // Load z_in[m0..m0+31, 0..rank-1] into SMEM (rank <= 16 guaranteed by caller)
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int lm = idx >> 4, r = idx & 15;
            if (r < rank && sm_aid[lm] == target_aid) {
                sm_z[lm][r] = z_in[static_cast<size_t>(m0 + lm) * kNMaxLoraRank + r];
            } else {
                sm_z[lm][r] = 0.0f;
            }
        }
        __syncthreads();

        if (!col_valid) { __syncthreads(); return; }

        // Hoist B[target_aid, 0..rank-1, n0..n0+1] ONCE into registers for all 32 tokens!
        float2 b_reg[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < rank) {
                const __nv_bfloat162 bv = __ldg(reinterpret_cast<const __nv_bfloat162*>(B_base + static_cast<size_t>(r) * static_cast<size_t>(N) + n0));
                b_reg[r] = __bfloat1622float2(bv);
            } else {
                b_reg[r] = make_float2(0.0f, 0.0f);
            }
        }

        for (int lm = 0; lm < 32; ++lm) {
            if (sm_aid[lm] != target_aid) continue;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < rank) {
                    const float z = sm_z[lm][r];
                    a0 = fmaf(z, b_reg[r].x, a0);
                    a1 = fmaf(z, b_reg[r].y, a1);
                }
            }
            a0 = isfinite(a0) ? fmaxf(-65504.0f, fminf(65504.0f, a0)) : 0.0f;
            a1 = isfinite(a1) ? fmaxf(-65504.0f, fminf(65504.0f, a1)) : 0.0f;

            const size_t y_idx = static_cast<size_t>(m0 + lm) * ld + static_cast<size_t>(y_col_off + n0);
            if (y_bf16) {
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(y_bf16 + y_idx);
                float2 cur = __bfloat1622float2(*dst);
                const float s0 = cur.x + a0, s1 = cur.y + a1;
                *dst = __float22bfloat162_rn(make_float2(
                    isfinite(s0) ? s0 : cur.x,
                    isfinite(s1) ? s1 : cur.y));
            } else if (y_f16) {
                __half2* dst = reinterpret_cast<__half2*>(y_f16 + y_idx);
                float2 cur = __half22float2(*dst);
                const float s0 = cur.x + a0, s1 = cur.y + a1;
                *dst = __float22half2_rn(make_float2(
                    isfinite(s0) ? fmaxf(-65504.0f, fminf(65504.0f, s0)) : cur.x,
                    isfinite(s1) ? fmaxf(-65504.0f, fminf(65504.0f, s1)) : cur.y));
            }
        }
        __syncthreads();
    };

    if (!mixed) {
        apply_adapter(first_aid);
    } else {
        for (int a = 1; a < kNMaxLoraAdapters; ++a) {
            bool present = false;
            #pragma unroll
            for (int i = 0; i < 32; ++i) if (sm_aid[i] == a) present = true;
            if (present) apply_adapter(a);
        }
    }
}

// ============================================================================
// GLP v1-v4 hc_fold_pre_engram Activation Projection on d_h4 [M, 4, 5120]
// Formula (per stream s in 0..3):
//   h_s <- h_s - alpha_eff * sum_{j=0..k-1} phi(W_j . h_s - b_j) * V_j
//   where phi(x) = x (v1-v3 linear) OR max(0, x - tau_j) (v4 ReLU half-space!)
// Grid: (4, M), Block: 256 (0-Spill SASS, 100% coalesced uint4 loads/stores)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void nr_glp_steer_h4_kernel(
    __nv_bfloat16* __restrict__ h4,           // [M, 4, 5120]
    const int32_t* __restrict__ row_gid,      // [M]
    const float* __restrict__ row_alpha,      // [M] (0.0f when DSML/JSON shield active!)
    const int32_t* __restrict__ positions,    // [M] (optional: skip BOS pos == 0!)
    NrGlpLayerPtrs ptrs,
    int M
) {
    const int s = static_cast<int>(blockIdx.x); // 0..3 stream
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= 4) return;
    if (positions && __ldg(positions + m) == 0) return; // Never steer BOS sink token!
    const int gid = row_gid ? __ldg(row_gid + m) : 0;
    if (gid <= 0 || gid >= kNMaxGlpProfiles || !ptrs.W[gid] || !ptrs.V[gid]) return;
    const int rank = ptrs.rank[gid];
    if (rank <= 0) return;
    const float alpha = (row_alpha ? __ldg(row_alpha + m) : 1.0f) * ptrs.layer_scale[gid];
    if (!isfinite(alpha) || alpha == 0.0f) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    __nv_bfloat16* hs = h4 + static_cast<size_t>(m) * kNH4 + static_cast<size_t>(s) * kNH;
    uint4* h8 = reinterpret_cast<uint4*>(hs);
    constexpr int kN8 = kNH >> 3; // 640 uint4s

    __shared__ float sm_red[8];
    __shared__ float sm_coeff[kNMaxGlpRank];
    const int relu_mode = ptrs.relu_mode[gid];

    // Step 1: compute probe coefficients phi(W_j . h_s - b_j) for j = 0..rank-1
    // Guard against massive residual sink outlier channels (e.g. |h[2455]| ~ 70k-98k) dominating the dot product!
    for (int j = 0; j < rank; ++j) {
        const uint4* w8 = reinterpret_cast<const uint4*>(ptrs.W[gid] + static_cast<size_t>(j) * kNH);
        float dot = 0.0f;
        for (int i = tid; i < kN8; i += 256) {
            const uint4 hv = __ldg(h8 + i);
            const uint4 wv = __ldcs(w8 + i);
            const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 fh = __bfloat1622float2(ph[q]);
                float2 fw = __bfloat1622float2(pw[q]);
                const float hx = (isfinite(fh.x) && fabsf(fh.x) <= 1024.0f) ? fh.x : 0.0f;
                const float hy = (isfinite(fh.y) && fabsf(fh.y) <= 1024.0f) ? fh.y : 0.0f;
                dot = fmaf(hx, fw.x, fmaf(hy, fw.y, dot));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) sm_red[wid] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]) + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7]);
            const float b = ptrs.bias[gid] ? ptrs.bias[gid][j] : 0.0f;
            float x = tot - b;
            if (relu_mode != 0) {
                const float tau = ptrs.tau[gid] ? ptrs.tau[gid][j] : 0.0f;
                x = fmaxf(0.0f, x - tau);
            }
            const float cj = alpha * x;
            sm_coeff[j] = isfinite(cj) ? fmaxf(-65504.0f, fminf(65504.0f, cj)) : 0.0f;
        }
        __syncthreads();
    }

    // Fast skip if ReLU half-space clamped every single probe direction to 0.0f (0-ULP untouched!)
    bool any_nz = false;
    for (int j = 0; j < rank; ++j) {
        if (sm_coeff[j] != 0.0f) { any_nz = true; break; }
    }
    if (!any_nz) return;

    // Step 2: fused subtraction h_s -= sum_j sm_coeff[j] * V_j
    for (int i = tid; i < kN8; i += 256) {
        uint4 hv = h8[i];
        __nv_bfloat162* ph = reinterpret_cast<__nv_bfloat162*>(&hv);
        float2 f0 = __bfloat1622float2(ph[0]);
        float2 f1 = __bfloat1622float2(ph[1]);
        float2 f2 = __bfloat1622float2(ph[2]);
        float2 f3 = __bfloat1622float2(ph[3]);
        for (int j = 0; j < rank; ++j) {
            const float cj = sm_coeff[j];
            if (cj == 0.0f) continue;
            const uint4 vv = __ldcs(reinterpret_cast<const uint4*>(ptrs.V[gid] + static_cast<size_t>(j) * kNH) + i);
            const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 v0 = __bfloat1622float2(pv[0]), v1 = __bfloat1622float2(pv[1]);
            float2 v2 = __bfloat1622float2(pv[2]), v3 = __bfloat1622float2(pv[3]);
            f0.x = fmaf(-cj, v0.x, f0.x); f0.y = fmaf(-cj, v0.y, f0.y);
            f1.x = fmaf(-cj, v1.x, f1.x); f1.y = fmaf(-cj, v1.y, f1.y);
            f2.x = fmaf(-cj, v2.x, f2.x); f2.y = fmaf(-cj, v2.y, f2.y);
            f3.x = fmaf(-cj, v3.x, f3.x); f3.y = fmaf(-cj, v3.y, f3.y);
        }
        ph[0] = __float22bfloat162_rn(f0);
        ph[1] = __float22bfloat162_rn(f1);
        ph[2] = __float22bfloat162_rn(f2);
        ph[3] = __float22bfloat162_rn(f3);
        h8[i] = hv;
    }
}

// ============================================================================
// Fused 4-Way Post-Update + Optional Pre-GLP D-Spark Tap + In-Register GLP Steering
// + Next-Layer Pre-Mix + RMSNorm + MXFP8 Quant!
// Eliminates 38 launches & 57 full d_h4 DRAM passes/step on Uncensored GLP batches
// while keeping Stock model's nr_mhc_post4way_pre_rmsnorm_quant_kernel 100% untouched!
// Grid: (M), Block: 640 (20 warps = exact 640 uint4s, 1-shot, 0-Spill SASS!)
// ============================================================================
__global__ __launch_bounds__(640, 1)
void nr_mhc_post4way_glp_pre_rmsnorm_quant_kernel(
    __nv_bfloat16* __restrict__ h4,            // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ r0,      // [M, 5120]
    const __nv_bfloat16* __restrict__ r1,      // [M, 5120]
    const __nv_bfloat16* __restrict__ r2,      // [M, 5120]
    const __nv_bfloat16* __restrict__ r3,      // [M, 5120]
    const float* __restrict__ hc_post,         // [M, 4]
    const float* __restrict__ hc_comb,         // [M, 16]
    const float* __restrict__ next_pre_mix,    // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,  // [5120]
    __nv_bfloat16* __restrict__ x_bf16,        // [M, 5120]
    __half* __restrict__ x_f16,                // [M, 5120] (nullable)
    __nv_fp8_e4m3* __restrict__ x_fp8,         // [M, 5120] (nullable)
    uint8_t* __restrict__ x_sc,                // [M, 160] (nullable)
    const int32_t* __restrict__ row_gid,       // [M]
    const float* __restrict__ row_alpha,       // [M]
    const int32_t* __restrict__ positions,     // [M]
    NrGlpLayerPtrs ptrs,
    int M,
    __nv_bfloat16* __restrict__ tap_out = nullptr,
    int tap_m_off = 0,
    int tap_n = 0,
    int tap_slot = 0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..639
    const int wid  = tid >> 5;                      // 0..19
    const int lane = tid & 31;

    uint4* h0 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 0 * kNH);
    uint4* h1 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 1 * kNH);
    uint4* h2 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 2 * kNH);
    uint4* h3 = reinterpret_cast<uint4*>(h4 + static_cast<size_t>(m) * kNH4 + 3 * kNH);
    const size_t row_off = static_cast<size_t>(m) * kNH;
    const uint4* pr0 = reinterpret_cast<const uint4*>(r0 + row_off);
    const uint4* pr1 = reinterpret_cast<const uint4*>(r1 + row_off);
    const uint4* pr2 = reinterpret_cast<const uint4*>(r2 + row_off);
    const uint4* pr3 = reinterpret_cast<const uint4*>(r3 + row_off);

    const float* hp = hc_post + m * 4;
    const float* hc = hc_comb + m * 16;
    const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
    const float c00 = hc[0],  c01 = hc[1],  c02 = hc[2],  c03 = hc[3];
    const float c10 = hc[4],  c11 = hc[5],  c12 = hc[6],  c13 = hc[7];
    const float c20 = hc[8],  c21 = hc[9],  c22 = hc[10], c23 = hc[11];
    const float c30 = hc[12], c31 = hc[13], c32 = hc[14], c33 = hc[15];

    __shared__ __align__(16) __nv_bfloat16 sm_x[kNH];
    __shared__ float sm_sq[20];
    __shared__ float sm_inv_rms;
    __shared__ float sm_gred[4][20];
    __shared__ float sm_gcoeff[4][kNMaxGlpRank];
    __shared__ int   sm_any_nz;

    const int d8 = tid;
    uint4 o0, o1, o2, o3;
    {
        const uint4 u0 = h0[d8], u1 = h1[d8], u2 = h2[d8], u3 = h3[d8];
        const uint4 v0 = np4_ld_sys_u4(pr0 + d8);
        const uint4 v1 = np4_ld_sys_u4(pr1 + d8);
        const uint4 v2 = np4_ld_sys_u4(pr2 + d8);
        const uint4 v3 = np4_ld_sys_u4(pr3 + d8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
        __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* q3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        uint4 tap_u;
        __nv_bfloat162* pt = reinterpret_cast<__nv_bfloat162*>(&tap_u);
        const bool do_tap = (tap_out != nullptr) && (m >= tap_m_off) && (m < tap_m_off + tap_n);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 s0 = __bfloat1622float2(p0[k]), s1 = __bfloat1622float2(p1[k]);
            float2 s2 = __bfloat1622float2(p2[k]), s3 = __bfloat1622float2(p3[k]);
            float2 f0 = __bfloat1622float2(a0[k]), f1 = __bfloat1622float2(a1[k]);
            float2 f2 = __bfloat1622float2(a2[k]), f3 = __bfloat1622float2(a3[k]);
            float sbx = (f0.x + f1.x) + (f2.x + f3.x);
            float sby = (f0.y + f1.y) + (f2.y + f3.y);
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
            if (do_tap) {
                float2 n0 = __bfloat1622float2(b0), n1 = __bfloat1622float2(b1);
                float2 n2 = __bfloat1622float2(b2), n3 = __bfloat1622float2(b3);
                pt[k] = __float22bfloat162_rn(make_float2(
                    0.25f * (((n0.x + n1.x) + n2.x) + n3.x),
                    0.25f * (((n0.y + n1.y) + n2.y) + n3.y)));
            }
        }
        if (do_tap) {
            uint4* td8 = reinterpret_cast<uint4*>(
                tap_out + (static_cast<size_t>(m - tap_m_off) * 3ULL + static_cast<size_t>(tap_slot)) * kNH);
            td8[d8] = tap_u;
        }
    }

    // In-Register 4-Stream GLP v1-v4 Steering (reads W_j and V_j ONCE across all 4 streams!)
    const bool not_bos = !(positions && __ldg(positions + m) == 0);
    const int gid = (not_bos && row_gid) ? __ldg(row_gid + m) : 0;
    const int rank = (gid > 0 && gid < kNMaxGlpProfiles && ptrs.W[gid] && ptrs.V[gid]) ? ptrs.rank[gid] : 0;
    const float alpha = (rank > 0) ? ((row_alpha ? __ldg(row_alpha + m) : 1.0f) * ptrs.layer_scale[gid]) : 0.0f;
    if (rank > 0 && isfinite(alpha) && alpha != 0.0f) {
        if (tid == 0) sm_any_nz = 0;
        const int relu_mode = ptrs.relu_mode[gid];
        const __nv_bfloat162* q0 = reinterpret_cast<const __nv_bfloat162*>(&o0);
        const __nv_bfloat162* q1 = reinterpret_cast<const __nv_bfloat162*>(&o1);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&o2);
        const __nv_bfloat162* q3 = reinterpret_cast<const __nv_bfloat162*>(&o3);
        for (int j = 0; j < rank; ++j) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(ptrs.W[gid] + static_cast<size_t>(j) * kNH) + d8);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fw = __bfloat1622float2(pw[k]);
                auto acc_s = [&](const __nv_bfloat162& b, float& acc) {
                    float2 fh = __bfloat1622float2(b);
                    const float hx = (isfinite(fh.x) && fabsf(fh.x) <= 1024.0f) ? fh.x : 0.0f;
                    const float hy = (isfinite(fh.y) && fabsf(fh.y) <= 1024.0f) ? fh.y : 0.0f;
                    acc = fmaf(hx, fw.x, fmaf(hy, fw.y, acc));
                };
                acc_s(q0[k], d0); acc_s(q1[k], d1); acc_s(q2[k], d2); acc_s(q3[k], d3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
            }
            if (lane == 0) {
                sm_gred[0][wid] = d0; sm_gred[1][wid] = d1;
                sm_gred[2][wid] = d2; sm_gred[3][wid] = d3;
            }
            __syncthreads();
            if (wid < 4) {
                float wv_s = (lane < 20) ? sm_gred[wid][lane] : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) wv_s += __shfl_down_sync(0xFFFFFFFFu, wv_s, off);
                if (lane == 0) {
                    const float b = ptrs.bias[gid] ? ptrs.bias[gid][j] : 0.0f;
                    float x = wv_s - b;
                    if (relu_mode != 0) {
                        const float tau = ptrs.tau[gid] ? ptrs.tau[gid][j] : 0.0f;
                        x = fmaxf(0.0f, x - tau);
                    }
                    const float cj = alpha * x;
                    const float cl = isfinite(cj) ? fmaxf(-65504.0f, fminf(65504.0f, cj)) : 0.0f;
                    sm_gcoeff[wid][j] = cl;
                    if (cl != 0.0f) sm_any_nz = 1;
                }
            }
            __syncthreads();
        }
        if (sm_any_nz != 0) {
            __nv_bfloat162* mq0 = reinterpret_cast<__nv_bfloat162*>(&o0);
            __nv_bfloat162* mq1 = reinterpret_cast<__nv_bfloat162*>(&o1);
            __nv_bfloat162* mq2 = reinterpret_cast<__nv_bfloat162*>(&o2);
            __nv_bfloat162* mq3 = reinterpret_cast<__nv_bfloat162*>(&o3);
            for (int j = 0; j < rank; ++j) {
                const float c0 = sm_gcoeff[0][j], c1 = sm_gcoeff[1][j];
                const float c2 = sm_gcoeff[2][j], c3 = sm_gcoeff[3][j];
                if (c0 == 0.0f && c1 == 0.0f && c2 == 0.0f && c3 == 0.0f) continue;
                const uint4 vv = __ldcs(reinterpret_cast<const uint4*>(ptrs.V[gid] + static_cast<size_t>(j) * kNH) + d8);
                const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fv = __bfloat1622float2(pv[k]);
                    if (c0 != 0.0f) { float2 f = __bfloat1622float2(mq0[k]); mq0[k] = __float22bfloat162_rn(make_float2(fmaf(-c0, fv.x, f.x), fmaf(-c0, fv.y, f.y))); }
                    if (c1 != 0.0f) { float2 f = __bfloat1622float2(mq1[k]); mq1[k] = __float22bfloat162_rn(make_float2(fmaf(-c1, fv.x, f.x), fmaf(-c1, fv.y, f.y))); }
                    if (c2 != 0.0f) { float2 f = __bfloat1622float2(mq2[k]); mq2[k] = __float22bfloat162_rn(make_float2(fmaf(-c2, fv.x, f.x), fmaf(-c2, fv.y, f.y))); }
                    if (c3 != 0.0f) { float2 f = __bfloat1622float2(mq3[k]); mq3[k] = __float22bfloat162_rn(make_float2(fmaf(-c3, fv.x, f.x), fmaf(-c3, fv.y, f.y))); }
                }
            }
        }
    }

    // Store final steered d_h4 ONCE + fuse next-layer pre_mix + RMSNorm + MXFP8 Quant!
    h0[d8] = o0; h1[d8] = o1; h2[d8] = o2; h3[d8] = o3;
    const float w0 = next_pre_mix[m * 4 + 0], w1 = next_pre_mix[m * 4 + 1];
    const float w2 = next_pre_mix[m * 4 + 2], w3 = next_pre_mix[m * 4 + 3];
    float sq = 0.0f;
    {
        const __nv_bfloat162* q0 = reinterpret_cast<const __nv_bfloat162*>(&o0);
        const __nv_bfloat162* q1 = reinterpret_cast<const __nv_bfloat162*>(&o1);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&o2);
        const __nv_bfloat162* q3 = reinterpret_cast<const __nv_bfloat162*>(&o3);
        uint4 out_u;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 n0 = __bfloat1622float2(q0[k]), n1 = __bfloat1622float2(q1[k]);
            float2 n2 = __bfloat1622float2(q2[k]), n3 = __bfloat1622float2(q3[k]);
            float rx = fmaf(w0, n0.x, fmaf(w1, n1.x, fmaf(w2, n2.x, w3 * n3.x)));
            float ry = fmaf(w0, n0.y, fmaf(w1, n1.y, fmaf(w2, n2.y, w3 * n3.y)));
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
    if (wid == 0) {
        float wv = (lane < 20) ? sm_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wv += __shfl_down_sync(0xFFFFFFFFu, wv, off);
        if (lane == 0) {
            sm_inv_rms = (!isfinite(wv) || wv >= 1.0e16f)
                ? __int_as_float(0x7fc00000)
                : rsqrtf(wv * (1.0f / static_cast<float>(kNH)) + kNEps);
        }
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    uint4* xb8 = reinterpret_cast<uint4*>(x_bf16 + row_off);
    const uint4* nw8 = reinterpret_cast<const uint4*>(norm_w);
    {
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
        __nv_fp8_e4m3* xq = x_fp8 ? (x_fp8 + row_off) : nullptr;
        uint8_t* xs       = x_sc  ? (x_sc  + static_cast<size_t>(m) * (kNH >> 5)) : nullptr;
        __half*  xh       = x_f16 ? (x_f16 + row_off) : nullptr;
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
            if (xh) xh[b * 32 + lane] = __float2half(v);
        }
    }
    nr_pdl_launch_dependents();
}
