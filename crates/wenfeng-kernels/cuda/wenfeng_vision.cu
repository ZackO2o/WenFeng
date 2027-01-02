// WenFeng Native 32-Layer BF16 Vision Encoder (ViT + Blackwell m16n8k16 TC FlashAttn-2 + 3x3 Aligner)
// Exact DeepSeek-V4.1-Flash-1214 Vision Spec:
// 32 layers, D=1024, H=16 (head_dim=64), inter=2816 (SwiGLU), patch=14 (588), 2D split-half RoPE (theta=10000),
// RMSNorm(eps=1e-6), 3x3 zero-padded unfold -> 9216 -> GELU(erf) -> 5120 BF16 + [image_start, image_newline, image_end].
// Resident on rank 0 ONLY (925.58 MiB GPU arena, 0 B on rank 1..3), 100% 0-spill SASS!

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

static constexpr int kVisNumLayers   = 32;
static constexpr int kVisHidden      = 1024;
static constexpr int kVisHeads       = 16;
static constexpr int kVisInter       = 2816;
static constexpr int kVisPatchSize   = 14;
static constexpr int kVisPatchDim    = 3 * kVisPatchSize * kVisPatchSize; // 588
static constexpr int kVisDownsample  = 3;
static constexpr int kVisAlignIn     = kVisHidden * kVisDownsample * kVisDownsample; // 9216
static constexpr int kVisOutDim      = 5120;
static constexpr float kVisRopeTheta = 10000.0f;
static constexpr int kVisExpectedTensors = 266;
static constexpr size_t kVisHeaderBytes  = 8192;

struct VisBlockPtrs {
    const void* norm1;
    const void* wqkv_w;
    const void* wqkv_b;
    const void* wo_w;
    const void* wo_b;
    const void* norm2;
    const void* mlp_w1;
    const void* mlp_w2;
};

struct NrVisionCtx {
    uint8_t* d_arena;
    size_t   arena_bytes;
    uint8_t* d_scratch;
    size_t   scratch_cap;
    uint16_t* h_align_pinned;
    size_t    h_align_cap;
    cublasHandle_t cublas;
    cudaStream_t   stream;

    const void* patch_w;
    const void* patch_b;
    VisBlockPtrs blocks[kVisNumLayers];
    const void* norm_final;
    const void* aligner_w1_w;
    const void* aligner_w1_b;
    const void* aligner_w2_w;
    const void* aligner_w2_b;

    std::vector<uint16_t> h_img_start;
    std::vector<uint16_t> h_img_newline;
    std::vector<uint16_t> h_img_end;

    // Resumable intra-image quantum slicing state (0 extra VRAM — reuses persistent d_scratch!).
    int cur_vit_h;
    int cur_vit_w;
    int cur_next_layer;
};

__global__ __launch_bounds__(256)
void nv_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    x[idx] = __float2bfloat16_rn(v);
}

__global__ __launch_bounds__(256)
void nv_add_bias_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(residual[idx]) + __bfloat162float(sub[idx])
            + (bias ? __bfloat162float(bias[col]) : 0.0f);
    residual[idx] = __float2bfloat16_rn(v);
}

__global__ __launch_bounds__(256)
void nv_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

__global__ __launch_bounds__(256)
void nv_qkv_rope_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N, int n_w, int H, int D, float rope_theta
) {
    const int p = blockIdx.x;
    if (p >= N) return;
    const int tid = threadIdx.x;
    const int h = tid >> 4;
    const int sub = tid & 15;
    if (h >= H) return;

    const int hi = p / n_w;
    const int wi = p - hi * n_w;
    // Pure SFU fast-math (zero libdevice stack spills; precision ~1e-7 >> BF16 7-bit mantissa)
    const float inv_f = __expf(-__logf(rope_theta) * (static_cast<float>(sub) * 0.0625f));
    float s_h, c_h, s_w, c_w;
    __sincosf(static_cast<float>(hi) * inv_f, &s_h, &c_h);
    __sincosf(static_cast<float>(wi) * inv_f, &s_w, &c_w);

    const __nv_bfloat16* row = qkv + static_cast<size_t>(p) * (3 * D);
    const size_t head_off = (static_cast<size_t>(h) * N + p) * 64;

    #pragma unroll
    for (int is_k = 0; is_k < 2; ++is_k) {
        const int base = is_k * D + h * 64;
        __nv_bfloat16* dst = (is_k == 0) ? (q_out + head_off) : (k_out + head_off);

        float x1_0 = __bfloat162float(row[base + sub])      + __bfloat162float(bias[base + sub]);
        float x2_0 = __bfloat162float(row[base + sub + 32]) + __bfloat162float(bias[base + sub + 32]);
        dst[sub]      = __float2bfloat16_rn(x1_0 * c_h - x2_0 * s_h);
        dst[sub + 32] = __float2bfloat16_rn(x2_0 * c_h + x1_0 * s_h);

        float x1_1 = __bfloat162float(row[base + sub + 16]) + __bfloat162float(bias[base + sub + 16]);
        float x2_1 = __bfloat162float(row[base + sub + 48]) + __bfloat162float(bias[base + sub + 48]);
        dst[sub + 16] = __float2bfloat16_rn(x1_1 * c_w - x2_1 * s_w);
        dst[sub + 48] = __float2bfloat16_rn(x2_1 * c_w + x1_1 * s_w);
    }

    const int vbase = 2 * D + h * 64;
    __nv_bfloat16* vdst = v_out + head_off;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = sub + k * 16;
        vdst[d] = __float2bfloat16_rn(__bfloat162float(row[vbase + d]) + __bfloat162float(bias[vbase + d]));
    }
}

__device__ __forceinline__ void nv_mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t nv_pack_f32x2_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t r;
    std::memcpy(&r, &v, 4);
    return r;
}

__device__ __forceinline__ uint32_t nv_pack_bf16_pair(const __nv_bfloat16& lo, const __nv_bfloat16& hi) {
    uint16_t a, b;
    std::memcpy(&a, &lo, 2);
    std::memcpy(&b, &hi, 2);
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// Zero-Spill Blackwell Tensor Core Bidirectional FlashAttention-2 (D=64, Br=64, Bc=32, FP32 softmax)
__global__ __launch_bounds__(128, 4)
void nv_flash_attn_bidir_d64_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int N, int H
) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int h     = blockIdx.y;

    const int q_base = blockIdx.x * 64 + wid * 16;
    const int q_row0 = q_base + group;
    const int q_row1 = q_base + group + 8;

    const size_t h_stride = static_cast<size_t>(N) * 64;
    const __nv_bfloat16* qh = q + h * h_stride;
    const __nv_bfloat16* kh = k + h * h_stride;
    const __nv_bfloat16* vh = v + h * h_stride;

    uint32_t q_frag[4][4];
    const uint32_t* q0_u32 = (q_row0 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row0) * 64) : nullptr;
    const uint32_t* q1_u32 = (q_row1 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row1) * 64) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int u0 = ks * 8 + tid4;
        int u1 = u0 + 4;
        q_frag[ks][0] = q0_u32 ? q0_u32[u0] : 0u;
        q_frag[ks][1] = q1_u32 ? q1_u32[u0] : 0u;
        q_frag[ks][2] = q0_u32 ? q0_u32[u1] : 0u;
        q_frag[ks][3] = q1_u32 ? q1_u32[u1] : 0u;
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o[nd][0] = 0.0f; o[nd][1] = 0.0f; o[nd][2] = 0.0f; o[nd][3] = 0.0f;
    }

    __shared__ uint32_t s_k[32][32];
    __shared__ __nv_bfloat16 s_v[32][68];
    const uint32_t* kh_u32 = reinterpret_cast<const uint32_t*>(kh);

    for (int k0 = 0; k0 < N; k0 += 32) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int lin = threadIdx.x + it * 128;
            int j   = lin >> 5;
            int u   = lin & 31;
            int gk  = k0 + j;
            if (gk < N) {
                s_k[j][u] = kh_u32[static_cast<size_t>(gk) * 32 + u];
                const __nv_bfloat16* vr = vh + static_cast<size_t>(gk) * 64;
                s_v[j][2 * u]     = vr[2 * u];
                s_v[j][2 * u + 1] = vr[2 * u + 1];
            } else {
                s_k[j][u] = 0u;
                s_v[j][2 * u]     = __float2bfloat16_rn(0.0f);
                s_v[j][2 * u + 1] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        float s[4][4];
        float rmax0 = -1e30f, rmax1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int kj = nb * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0 = s_k[kj][ks * 8 + tid4];
                uint32_t b1 = s_k[kj][ks * 8 + tid4 + 4];
                nv_mma_m16n8k16_f32_bf16(
                    d0, d1, d2, d3,
                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0, b1
                );
            }
            d0 *= 0.125f; d1 *= 0.125f; d2 *= 0.125f; d3 *= 0.125f;
            int col_even = k0 + nb * 8 + tid4 * 2;
            if (col_even >= N)     { d0 = -1e30f; d2 = -1e30f; }
            if (col_even + 1 >= N) { d1 = -1e30f; d3 = -1e30f; }
            s[nb][0] = d0; s[nb][1] = d1; s[nb][2] = d2; s[nb][3] = d3;
            rmax0 = fmaxf(rmax0, fmaxf(d0, d1));
            rmax1 = fmaxf(rmax1, fmaxf(d2, d3));
        }

        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float a0 = __expf(m0 - m0_new);
        float a1 = __expf(m1 - m1_new);
        l0 *= a0; l1 *= a1;
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            o[nd][0] *= a0; o[nd][1] *= a0;
            o[nd][2] *= a1; o[nd][3] *= a1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int nb0 = ks * 2;
            int nb1 = nb0 + 1;
            int c0 = k0 + nb0 * 8 + tid4 * 2;
            int c1 = k0 + nb1 * 8 + tid4 * 2;
            float p00 = (c0     < N) ? __expf(s[nb0][0] - m0_new) : 0.0f;
            float p01 = (c0 + 1 < N) ? __expf(s[nb0][1] - m0_new) : 0.0f;
            float p02 = (c0     < N) ? __expf(s[nb0][2] - m1_new) : 0.0f;
            float p03 = (c0 + 1 < N) ? __expf(s[nb0][3] - m1_new) : 0.0f;
            float p10 = (c1     < N) ? __expf(s[nb1][0] - m0_new) : 0.0f;
            float p11 = (c1 + 1 < N) ? __expf(s[nb1][1] - m0_new) : 0.0f;
            float p12 = (c1     < N) ? __expf(s[nb1][2] - m1_new) : 0.0f;
            float p13 = (c1 + 1 < N) ? __expf(s[nb1][3] - m1_new) : 0.0f;
            p0_sum += (p00 + p01 + p10 + p11);
            p1_sum += (p02 + p03 + p12 + p13);
            p_a[ks][0] = nv_pack_f32x2_bf162(p00, p01);
            p_a[ks][1] = nv_pack_f32x2_bf162(p02, p03);
            p_a[ks][2] = nv_pack_f32x2_bf162(p10, p11);
            p_a[ks][3] = nv_pack_f32x2_bf162(p12, p13);
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);
        l0 += p0_sum;
        l1 += p1_sum;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            int d_col = nd * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int vk = ks * 16 + tid4 * 2;
                uint32_t vb0 = nv_pack_bf16_pair(s_v[vk][d_col],     s_v[vk + 1][d_col]);
                uint32_t vb1 = nv_pack_bf16_pair(s_v[vk + 8][d_col], s_v[vk + 9][d_col]);
                nv_mma_m16n8k16_f32_bf16(
                    o[nd][0], o[nd][1], o[nd][2], o[nd][3],
                    p_a[ks][0], p_a[ks][1], p_a[ks][2], p_a[ks][3],
                    vb0, vb1
                );
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(l0, 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-12f);
    if (q_row0 < N) {
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(q_row0) * (H * 64) + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            dst0[nd * 4 + tid4] = nv_pack_f32x2_bf162(o[nd][0] * inv_l0, o[nd][1] * inv_l0);
        }
    }
    if (q_row1 < N) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(q_row1) * (H * 64) + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            dst1[nd * 4 + tid4] = nv_pack_f32x2_bf162(o[nd][2] * inv_l1, o[nd][3] * inv_l1);
        }
    }
}

__global__ __launch_bounds__(256)
void nv_swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int N, int inter
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * inter;
    if (idx >= tot) return;
    int row = static_cast<int>(idx / inter);
    int col = static_cast<int>(idx - static_cast<size_t>(row) * inter);
    const __nv_bfloat16* r = gu + static_cast<size_t>(row) * (2 * inter);
    float g = __bfloat162float(r[col]);
    float u = __bfloat162float(r[col + inter]);
    float silu_g = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16_rn(silu_g * u);
}

__global__ __launch_bounds__(256)
void nv_aligner_unfold_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int n_h, int n_w, int n_llm_h, int n_llm_w, int D, int r
) {
    const int rr = r * r;
    const int out_cols = D * rr;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(n_llm_h) * n_llm_w * out_cols;
    if (idx >= tot) return;

    int cell = static_cast<int>(idx / out_cols);
    int col  = static_cast<int>(idx - static_cast<size_t>(cell) * out_cols);
    int lh   = cell / n_llm_w;
    int lw   = cell - lh * n_llm_w;
    int c    = col / rr;
    int rem  = col - c * rr;
    int dr   = rem / r;
    int dc   = rem - dr * r;

    int sh = lh * r + dr;
    int sw = lw * r + dc;
    if (sh < n_h && sw < n_w) {
        out[idx] = x[(static_cast<size_t>(sh) * n_w + sw) * D + c];
    } else {
        out[idx] = __float2bfloat16_rn(0.0f);
    }
}

__global__ __launch_bounds__(256)
void nv_gelu_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16_rn(g);
}

static inline cudaError_t nv_gemm_bf16(
    cublasHandle_t cublas,
    const void* x_bf16, const void* w_bf16, void* y_bf16,
    int M, int N, int K
) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta, y_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

} // namespace

extern "C" void* nr_vision_load_from_mem(const uint8_t* data, size_t nbytes) {
    if (!data || nbytes < kVisHeaderBytes) return nullptr;
    if (std::memcmp(data, "WFVIS1\0\0", 8) != 0) return nullptr;
    uint64_t n_tensors = 0, total_data = 0;
    std::memcpy(&n_tensors, data + 8, 8);
    std::memcpy(&total_data, data + 16, 8);
    if (n_tensors != kVisExpectedTensors || total_data == 0 || total_data > (2ULL << 30)) return nullptr;
    if (kVisHeaderBytes + total_data > nbytes) return nullptr;
    uint64_t offs[kVisExpectedTensors];
    uint64_t lens[kVisExpectedTensors];
    for (int i = 0; i < kVisExpectedTensors; ++i) {
        std::memcpy(&offs[i], data + 24 + i * 16, 8);
        std::memcpy(&lens[i], data + 24 + i * 16 + 8, 8);
        if (offs[i] > total_data || lens[i] > total_data - offs[i]) return nullptr;
    }
    // Validate exact expected BF16 tensor byte lengths for all 266 vision tensors before GPU upload / host copy.
    auto check_len = [&](int idx, size_t expected_bytes) -> bool {
        return idx >= 0 && idx < kVisExpectedTensors && lens[idx] == static_cast<uint64_t>(expected_bytes);
    };
    {
        int vc = 0;
        bool ok_lens = check_len(vc++, static_cast<size_t>(kVisHidden) * kVisPatchDim * 2ULL)
                    && check_len(vc++, static_cast<size_t>(kVisHidden) * 2ULL);
        for (int l = 0; l < kVisNumLayers && ok_lens; ++l) {
            ok_lens = check_len(vc++, static_cast<size_t>(kVisHidden) * 2ULL)
                   && check_len(vc++, static_cast<size_t>(3 * kVisHidden) * kVisHidden * 2ULL)
                   && check_len(vc++, static_cast<size_t>(3 * kVisHidden) * 2ULL)
                   && check_len(vc++, static_cast<size_t>(kVisHidden) * kVisHidden * 2ULL)
                   && check_len(vc++, static_cast<size_t>(kVisHidden) * 2ULL)
                   && check_len(vc++, static_cast<size_t>(kVisHidden) * 2ULL)
                   && check_len(vc++, static_cast<size_t>(2 * kVisInter) * kVisHidden * 2ULL)
                   && check_len(vc++, static_cast<size_t>(kVisHidden) * kVisInter * 2ULL);
        }
        ok_lens = ok_lens
               && check_len(vc++, static_cast<size_t>(kVisHidden) * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * kVisAlignIn * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * kVisOutDim * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * 2ULL)
               && check_len(vc++, static_cast<size_t>(kVisOutDim) * 2ULL);
        if (!ok_lens || vc != kVisExpectedTensors) return nullptr;
    }
    const uint8_t* payload = data + kVisHeaderBytes;

    auto* ctx = new NrVisionCtx{};
    ctx->arena_bytes = total_data;
    if (cudaMalloc(&ctx->d_arena, total_data) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    if (cudaMemcpy(ctx->d_arena, payload, total_data, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(ctx->d_arena);
        delete ctx;
        return nullptr;
    }
    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFree(ctx->d_arena);
        delete ctx;
        return nullptr;
    }
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(ctx->stream);
        cudaFree(ctx->d_arena);
        delete ctx;
        return nullptr;
    }

    auto dptr = [&](int idx) -> const void* { return ctx->d_arena + offs[idx]; };
    int cur = 0;
    ctx->patch_w = dptr(cur++);
    ctx->patch_b = dptr(cur++);
    for (int l = 0; l < kVisNumLayers; ++l) {
        ctx->blocks[l].norm1  = dptr(cur++);
        ctx->blocks[l].wqkv_w = dptr(cur++);
        ctx->blocks[l].wqkv_b = dptr(cur++);
        ctx->blocks[l].wo_w   = dptr(cur++);
        ctx->blocks[l].wo_b   = dptr(cur++);
        ctx->blocks[l].norm2  = dptr(cur++);
        ctx->blocks[l].mlp_w1 = dptr(cur++);
        ctx->blocks[l].mlp_w2 = dptr(cur++);
    }
    ctx->norm_final   = dptr(cur++);
    ctx->aligner_w1_w = dptr(cur++);
    ctx->aligner_w1_b = dptr(cur++);
    ctx->aligner_w2_w = dptr(cur++);
    ctx->aligner_w2_b = dptr(cur++);

    int idx_start = cur++;
    int idx_nl    = cur++;
    int idx_end   = cur++;
    ctx->h_img_start.resize(kVisOutDim);
    ctx->h_img_newline.resize(kVisOutDim);
    ctx->h_img_end.resize(kVisOutDim);
    std::memcpy(ctx->h_img_start.data(),   payload + offs[idx_start], kVisOutDim * 2);
    std::memcpy(ctx->h_img_newline.data(), payload + offs[idx_nl],    kVisOutDim * 2);
    std::memcpy(ctx->h_img_end.data(),     payload + offs[idx_end],   kVisOutDim * 2);

    return ctx;
}

extern "C" void nr_vision_trim_scratch(void* handle) {
    auto* ctx = static_cast<NrVisionCtx*>(handle);
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->d_scratch) {
        cudaFree(ctx->d_scratch);
        ctx->d_scratch = nullptr;
        ctx->scratch_cap = 0;
    }
    if (ctx->h_align_pinned) {
        cudaFreeHost(ctx->h_align_pinned);
        ctx->h_align_pinned = nullptr;
        ctx->h_align_cap = 0;
    }
}

extern "C" void nr_vision_free(void* handle) {
    auto* ctx = static_cast<NrVisionCtx*>(handle);
    if (!ctx) return;
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->d_scratch) cudaFree(ctx->d_scratch);
    if (ctx->h_align_pinned) cudaFreeHost(ctx->h_align_pinned);
    if (ctx->d_arena) cudaFree(ctx->d_arena);
    delete ctx;
}

struct VisWorkPtrs {
    int N, n_llm_h, n_llm_w, M_llm;
    __nv_bfloat16* d_patches;
    __nv_bfloat16* d_x;
    __nv_bfloat16* d_norm;
    __nv_bfloat16* d_qkv;
    __nv_bfloat16* d_q;
    __nv_bfloat16* d_k;
    __nv_bfloat16* d_v;
    __nv_bfloat16* d_unfold;
    __nv_bfloat16* d_a1;
    __nv_bfloat16* d_a2;
    size_t total_ws;
};

static inline VisWorkPtrs nv_compute_work_ptrs(uint8_t* ws, int n_vit_h, int n_vit_w) {
    const int N       = n_vit_h * n_vit_w;
    const int D       = kVisHidden;
    const int inter   = kVisInter;
    const int r       = kVisDownsample;
    const int out_dim = kVisOutDim;
    const int n_llm_h = (n_vit_h + r - 1) / r;
    const int n_llm_w = (n_vit_w + r - 1) / r;
    const int M_llm   = n_llm_h * n_llm_w;
    auto align256 = [](size_t n) -> size_t { return (n + 255) & ~static_cast<size_t>(255); };
    size_t sz_patches = align256(static_cast<size_t>(N) * kVisPatchDim * 2);
    size_t sz_x       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_norm    = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_qkv     = align256(static_cast<size_t>(N) * (2 * inter) * 2);
    size_t sz_q       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_k       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_v       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_unfold  = align256(static_cast<size_t>(M_llm) * kVisAlignIn * 2);
    size_t sz_a1      = align256(static_cast<size_t>(M_llm) * out_dim * 2);
    size_t sz_a2      = align256(static_cast<size_t>(M_llm) * out_dim * 2);
    size_t vit_work   = sz_qkv + sz_q + sz_k + sz_v;
    size_t alg_work   = sz_unfold + sz_a1 + sz_a2;
    VisWorkPtrs p{};
    p.N = N; p.n_llm_h = n_llm_h; p.n_llm_w = n_llm_w; p.M_llm = M_llm;
    p.total_ws = sz_patches + sz_x + sz_norm + (vit_work > alg_work ? vit_work : alg_work);
    if (ws) {
        p.d_patches = reinterpret_cast<__nv_bfloat16*>(ws);
        p.d_x       = reinterpret_cast<__nv_bfloat16*>(ws + sz_patches);
        p.d_norm    = reinterpret_cast<__nv_bfloat16*>(ws + sz_patches + sz_x);
        uint8_t* work_base = ws + sz_patches + sz_x + sz_norm;
        p.d_qkv     = reinterpret_cast<__nv_bfloat16*>(work_base);
        p.d_q       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv);
        p.d_k       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv + sz_q);
        p.d_v       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv + sz_q + sz_k);
        p.d_unfold  = reinterpret_cast<__nv_bfloat16*>(work_base);
        p.d_a1      = reinterpret_cast<__nv_bfloat16*>(work_base + sz_unfold);
        p.d_a2      = reinterpret_cast<__nv_bfloat16*>(work_base + sz_unfold + sz_a1);
    }
    return p;
}

extern "C" int nr_vision_encode_begin(
    void* handle,
    const uint16_t* patches_bf16_host,
    int n_vit_h,
    int n_vit_w
) {
    auto* ctx = static_cast<NrVisionCtx*>(handle);
    if (!ctx || !patches_bf16_host || n_vit_h <= 0 || n_vit_w <= 0) return -1;
    VisWorkPtrs sizing = nv_compute_work_ptrs(nullptr, n_vit_h, n_vit_w);
    if (sizing.total_ws > ctx->scratch_cap) {
        if (ctx->d_scratch) {
            cudaFree(ctx->d_scratch);
            ctx->d_scratch = nullptr;
            ctx->scratch_cap = 0;
        }
        cudaError_t alloc_err = cudaMalloc(&ctx->d_scratch, sizing.total_ws);
        if (alloc_err != cudaSuccess) return static_cast<int>(alloc_err);
        ctx->scratch_cap = sizing.total_ws;
    }
    const size_t align_elems = static_cast<size_t>(sizing.M_llm) * kVisOutDim;
    if (align_elems > ctx->h_align_cap) {
        if (ctx->h_align_pinned) {
            cudaFreeHost(ctx->h_align_pinned);
            ctx->h_align_pinned = nullptr;
            ctx->h_align_cap = 0;
        }
        cudaError_t herr = cudaHostAlloc(reinterpret_cast<void**>(&ctx->h_align_pinned), align_elems * 2ULL, cudaHostAllocDefault);
        if (herr != cudaSuccess) return static_cast<int>(herr);
        ctx->h_align_cap = align_elems;
    }
    VisWorkPtrs p = nv_compute_work_ptrs(ctx->d_scratch, n_vit_h, n_vit_w);
    cudaStream_t st = ctx->stream;
    cublasSetStream(ctx->cublas, st);

    // Avoid pageable H2D cudaMemcpyAsync on unified-memory GB10 (CUDA 13.5+ can stall on non-pinned async DMA).
    cudaError_t err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpy(p.d_patches, patches_bf16_host, static_cast<size_t>(p.N) * kVisPatchDim * 2, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = nv_gemm_bf16(ctx->cublas, p.d_patches, ctx->patch_w, p.d_x, p.N, kVisHidden, kVisPatchDim);
    if (err != cudaSuccess) return static_cast<int>(err);
    nv_add_bias_bf16_kernel<<<(static_cast<size_t>(p.N) * kVisHidden + 255) / 256, 256, 0, st>>>(
        p.d_x, reinterpret_cast<const __nv_bfloat16*>(ctx->patch_b), p.N, kVisHidden);
    ctx->cur_vit_h = n_vit_h;
    ctx->cur_vit_w = n_vit_w;
    ctx->cur_next_layer = 0;
    return 0;
}

// Advances the active ViT image by up to `max_layers` blocks and synchronizes `ctx->stream`.
// Returns: 0 = more layers remaining, 1 = all 32 ViT layers complete, <0 or >1 = CUDA error.
extern "C" int nr_vision_encode_step(void* handle, int max_layers) {
    auto* ctx = static_cast<NrVisionCtx*>(handle);
    if (!ctx || ctx->cur_vit_h <= 0 || ctx->cur_vit_w <= 0 || !ctx->d_scratch) return -1;
    if (ctx->cur_next_layer >= kVisNumLayers) return 1;
    const int step = (max_layers <= 0) ? kVisNumLayers : max_layers;
    const int l_end = (ctx->cur_next_layer + step < kVisNumLayers) ? (ctx->cur_next_layer + step) : kVisNumLayers;
    VisWorkPtrs p = nv_compute_work_ptrs(ctx->d_scratch, ctx->cur_vit_h, ctx->cur_vit_w);
    const int N = p.N, D = kVisHidden, H = kVisHeads, inter = kVisInter;
    cudaStream_t st = ctx->stream;
    cublasSetStream(ctx->cublas, st);
    cudaError_t err = cudaSuccess;

    for (int l = ctx->cur_next_layer; l < l_end; ++l) {
        const auto& blk = ctx->blocks[l];
        nv_rmsnorm_bf16_kernel<<<N, 256, 0, st>>>(p.d_x, reinterpret_cast<const __nv_bfloat16*>(blk.norm1), p.d_norm, N, D, 1e-6f);
        err = nv_gemm_bf16(ctx->cublas, p.d_norm, blk.wqkv_w, p.d_qkv, N, 3 * D, D);
        if (err != cudaSuccess) break;
        nv_qkv_rope_split_bf16_kernel<<<N, 256, 0, st>>>(
            p.d_qkv, reinterpret_cast<const __nv_bfloat16*>(blk.wqkv_b), p.d_q, p.d_k, p.d_v, N, ctx->cur_vit_w, H, D, kVisRopeTheta);
        nv_flash_attn_bidir_d64_kernel<<<dim3((N + 63) / 64, H), 128, 0, st>>>(p.d_q, p.d_k, p.d_v, p.d_norm, N, H);
        err = nv_gemm_bf16(ctx->cublas, p.d_norm, blk.wo_w, p.d_q, N, D, D);
        if (err != cudaSuccess) break;
        nv_add_bias_residual_bf16_kernel<<<(static_cast<size_t>(N) * D + 255) / 256, 256, 0, st>>>(
            p.d_x, p.d_q, reinterpret_cast<const __nv_bfloat16*>(blk.wo_b), N, D);

        nv_rmsnorm_bf16_kernel<<<N, 256, 0, st>>>(p.d_x, reinterpret_cast<const __nv_bfloat16*>(blk.norm2), p.d_norm, N, D, 1e-6f);
        err = nv_gemm_bf16(ctx->cublas, p.d_norm, blk.mlp_w1, p.d_qkv, N, 2 * inter, D);
        if (err != cudaSuccess) break;
        nv_swiglu_split_bf16_kernel<<<(static_cast<size_t>(N) * inter + 255) / 256, 256, 0, st>>>(p.d_qkv, p.d_q, N, inter);
        err = nv_gemm_bf16(ctx->cublas, p.d_q, blk.mlp_w2, p.d_norm, N, D, inter);
        if (err != cudaSuccess) break;
        nv_add_bias_residual_bf16_kernel<<<(static_cast<size_t>(N) * D + 255) / 256, 256, 0, st>>>(p.d_x, p.d_norm, nullptr, N, D);
    }
    cudaError_t sync_err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return -static_cast<int>(err);
    if (sync_err != cudaSuccess) return -static_cast<int>(sync_err);
    ctx->cur_next_layer = l_end;
    return (l_end >= kVisNumLayers) ? 1 : 0;
}

extern "C" int nr_vision_encode_finish(void* handle, uint16_t* out_span_bf16_host) {
    auto* ctx = static_cast<NrVisionCtx*>(handle);
    if (!ctx || !out_span_bf16_host || ctx->cur_vit_h <= 0 || ctx->cur_vit_w <= 0 || !ctx->d_scratch || !ctx->h_align_pinned) {
        return -1;
    }
    VisWorkPtrs p = nv_compute_work_ptrs(ctx->d_scratch, ctx->cur_vit_h, ctx->cur_vit_w);
    const int D = kVisHidden, r = kVisDownsample, out_dim = kVisOutDim;
    cudaStream_t st = ctx->stream;
    cublasSetStream(ctx->cublas, st);
    cudaError_t err = cudaSuccess;

    nv_rmsnorm_bf16_kernel<<<p.N, 256, 0, st>>>(p.d_x, reinterpret_cast<const __nv_bfloat16*>(ctx->norm_final), p.d_norm, p.N, D, 1e-6f);
    size_t tot_u = static_cast<size_t>(p.M_llm) * kVisAlignIn;
    nv_aligner_unfold_bf16_kernel<<<(tot_u + 255) / 256, 256, 0, st>>>(
        p.d_norm, p.d_unfold, ctx->cur_vit_h, ctx->cur_vit_w, p.n_llm_h, p.n_llm_w, D, r);
    err = nv_gemm_bf16(ctx->cublas, p.d_unfold, ctx->aligner_w1_w, p.d_a1, p.M_llm, out_dim, kVisAlignIn);
    if (err == cudaSuccess) {
        size_t tot_a = static_cast<size_t>(p.M_llm) * out_dim;
        nv_gelu_bias_bf16_kernel<<<(tot_a + 255) / 256, 256, 0, st>>>(
            p.d_a1, reinterpret_cast<const __nv_bfloat16*>(ctx->aligner_w1_b), p.M_llm, out_dim);
        err = nv_gemm_bf16(ctx->cublas, p.d_a1, ctx->aligner_w2_w, p.d_a2, p.M_llm, out_dim, out_dim);
        if (err == cudaSuccess) {
            nv_add_bias_bf16_kernel<<<(tot_a + 255) / 256, 256, 0, st>>>(
                p.d_a2, reinterpret_cast<const __nv_bfloat16*>(ctx->aligner_w2_b), p.M_llm, out_dim);
            err = cudaMemcpyAsync(ctx->h_align_pinned, p.d_a2, tot_a * 2, cudaMemcpyDeviceToHost, st);
        }
    }
    cudaError_t sync_err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (sync_err != cudaSuccess) return static_cast<int>(sync_err);

    uint16_t* dst = out_span_bf16_host;
    std::memcpy(dst, ctx->h_img_start.data(), out_dim * 2);
    dst += out_dim;
    for (int hr = 0; hr < p.n_llm_h; ++hr) {
        const size_t row_elems = static_cast<size_t>(p.n_llm_w) * out_dim;
        std::memcpy(dst, ctx->h_align_pinned + static_cast<size_t>(hr) * row_elems, row_elems * 2);
        dst += row_elems;
        std::memcpy(dst, ctx->h_img_newline.data(), out_dim * 2);
        dst += out_dim;
    }
    std::memcpy(dst, ctx->h_img_end.data(), out_dim * 2);
    ctx->cur_vit_h = 0;
    ctx->cur_vit_w = 0;
    ctx->cur_next_layer = 0;
    return 0;
}

extern "C" int nr_vision_encode_span_bf16(
    void* handle,
    const uint16_t* patches_bf16_host,
    int n_vit_h,
    int n_vit_w,
    uint16_t* out_span_bf16_host
) {
    int rc = nr_vision_encode_begin(handle, patches_bf16_host, n_vit_h, n_vit_w);
    if (rc != 0) return rc;
    rc = nr_vision_encode_step(handle, kVisNumLayers);
    if (rc < 0) return -rc;
    return nr_vision_encode_finish(handle, out_span_bf16_host);
}
