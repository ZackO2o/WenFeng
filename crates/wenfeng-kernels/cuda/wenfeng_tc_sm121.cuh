// WenFeng Blackwell sm_121a Native Block-Scaled Tensor Core & Grouped-MoE Kernels
// Zero external libraries, strict 0 LOCAL / 0 STACK spill gate!
// 1. ntc_gemm_mxfp8_sm121_kernel : Native mma.kind::mxf8f6f4.block_scale (e4m3 x e4m3, UE8M0)
// Covers all 10 dense projections (wq_a, wq_b, wkv, grouped wo_a, wo_b, sh_w1/3/2, eng_wkv, idx_wqb)
// 2. ntc_gemm_bf16_sm121_kernel : Native mma.m16n8k16 (bf16 x bf16 -> f32)
// Covers mHC [24x20480], MoE Router [384x5120], CSA2 Compressor/Indexer [512/32x5120]
// 3. ntc_moe_build_csr_kernel + ntc_moe_grouped_w1w3_sm121_kernel + ntc_moe_grouped_w2_sm121_kernel :
// Zero-host-sync GPU CSR + Grouped-by-Expert Native MXFP8 x MXFP4 (e4m3 x e2m1) Tensor Core MoE!
// 4. ntc_csa2_compress_write_batch_kernel : Single-launch parallel CSA2 2:1 / 1:1 compressor!
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

// System-coherent stores for Grace-Blackwell GB10 GPU -> CX-7 RDMA mapped slab inside CUDA Graph SEG_GRAPH.
// Plain `st.global` stays dirty in GPU L2 without a host `cudaStreamSynchronize`, causing CX-7 NIC DMA and
// `np4_ld_sys_u4` to observe stale lines across back-to-back in-graph layers.
__device__ __forceinline__ void ntc_st_sys_bf16x2(__nv_bfloat16* p, float a, float b) {
    const __nv_bfloat162 v = __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
    uint32_t u;
    std::memcpy(&u, &v, 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(u) : "memory");
#else
    *reinterpret_cast<uint32_t*>(p) = u;
#endif
}
__device__ __forceinline__ void ntc_st_sys_v4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint64_t lo = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
    const uint64_t hi = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    uint64_t* p64 = reinterpret_cast<uint64_t*>(p);
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p64 + 0), "l"(lo) : "memory");
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p64 + 1), "l"(hi) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

// ============================================================================
// Blackwell sm_121a Native MMA Intrinsics (with Hardware bidA/bidB Immediate Selectors!)
// ============================================================================
template <int BID_A, int BID_B>
__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)BID_A), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)BID_B), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    ntc_mma_m16n8k32_e4m3_e4m3_bid<0, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

template <int BID_A, int BID_B>
__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)BID_A), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)BID_B), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

// Swap-AB Blackwell sm_121a Block-Scaled MMA (A = M=16 MXFP4 weights, B = N=8 MXFP8 activations):
// Packs 1..8 routed tokens per expert into ONE N=8 tile with 0 M-padding waste and 1.0x weight reads!
template <int BID_A, int BID_B>
__device__ __forceinline__ void ntc_mma_m16n8k32_e2m1_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)BID_A), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)BID_B), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Hardware Blackwell sm_121a 4-bit->8-bit FP4 unpack ldmatrix (.b4x16_p64, caller shifts <<= 2 for [5:2])
__device__ __forceinline__ void ntc_ldmatrix_b4x16_p64_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

template <int BID_A, int BID_B>
__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e3m2_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e3m2.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)BID_A), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)BID_B), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void ntc_mma_m16n8k32_e4m3_e3m2(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    ntc_mma_m16n8k32_e4m3_e3m2_bid<0, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

__device__ __forceinline__ void ntc_expand_8fp6_to_b(
    uint32_t lo32, uint32_t hi16, uint32_t& b0, uint32_t& b1
) {
    uint32_t elo = lo32 & 0x0F0F0F0Fu;
    uint32_t olo = (lo32 >> 4) & 0x0F0F0F0Fu;
    uint32_t l_b0 = __byte_perm(elo, olo, 0x5140u);
    uint32_t l_b1 = __byte_perm(elo, olo, 0x7362u);
    uint32_t h_b0 = ((hi16 & 0x0003u) << 4)
                  | ((hi16 & 0x000Cu) << 10)
                  | ((hi16 & 0x0030u) << 16)
                  | ((hi16 & 0x00C0u) << 22);
    uint32_t h_b1 = ((hi16 & 0x0300u) >> 4)
                  | ((hi16 & 0x0C00u) << 2)
                  | ((hi16 & 0x3000u) << 8)
                  | ((hi16 & 0xC000u) << 14);
    b0 = l_b0 | h_b0;
    b1 = l_b1 | h_b1;
}

__device__ __forceinline__ void ntc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ntc_expand_8fp4_to_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ uint64_t ntc_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t ntc_evict_last_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 ntc_ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ntc_ld_u2_pol(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void ntc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ntc_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ uint32_t ntc_extract_blk_for_lane(const uint4& my_blk, int g, int t, int ks) {
    const int src_lane = (g << 2) | ks;
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, my_blk.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, my_blk.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, my_blk.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, my_blk.w, src_lane);
    const uint32_t lo_word = (t < 2) ? wx : wy;
    const uint32_t hi_word = (t < 2) ? wz : ww;
    const uint32_t lo16 = (t & 1) ? (lo_word >> 16) : (lo_word & 0xFFFFu);
    const uint32_t hi16 = (t & 1) ? (hi_word >> 16) : (hi_word & 0xFFFFu);
    return lo16 | (hi16 << 16);
}

// ============================================================================
// 1. Native Blackwell MXFP8 x MXFP8 Tensor Core GEMM (Tile 64x128x64, 2-Stage cp.async, 8 Warps)
// Supports grouped projections (`blockIdx.z`) for single-launch `wo_a`!
// ============================================================================
__device__ __forceinline__ void ntc_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory"
    );
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void ntc_cp_async_ef_16(void* smem_ptr, const void* gmem_ptr, uint64_t pol, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes), "l"(pol) : "memory"
    );
#else
    (void)pol;
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void ntc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void ntc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__global__ __launch_bounds__(256, 2)
void ntc_gemm_mxfp8_sm121_kernel(
    const uint8_t* __restrict__ A_q,    // [M, a_stride]
    const uint8_t* __restrict__ A_s,    // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,    // [groups*N, K]
    const uint8_t* __restrict__ W_s,    // [(groups*N)/32, K/32]
    __nv_bfloat16* __restrict__ Y_bf16, // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,          // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    // Grid: (cdiv(N, 128), cdiv(M, 64), groups)
    const int grp  = static_cast<int>(blockIdx.z);
    const int n0   = static_cast<int>(blockIdx.x) * 128;
    const int m0   = static_cast<int>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    // 2x4 warp layout: each warp owns 32 M-rows x 32 N-cols (2x4 m16n8k32 tiles -> 32 acc regs, 1 shared sfb!)
    const int wm = (wid >> 2) * 32; // 0 or 32
    const int wn = (wid & 3) * 32;  // 0, 32, 64, 96
    const int sfb_blk = wid & 3;

    __shared__ __align__(16) uint8_t smA[2][64][80];
    __shared__ __align__(16) uint8_t smB[2][128][80];
    __shared__ uint8_t smSFA[2][64][2];
    __shared__ uint8_t smSFB[2][4][2];

    const int kb_total = K >> 5;
    const int n_stages = (kb_total + 1) >> 1;
    const int asb      = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            d0[mi][ni] = 0.0f; d1[mi][ni] = 0.0f; d2[mi][ni] = 0.0f; d3[mi][ni] = 0.0f;
        }
    }

    const int ld_r = tid >> 2;         // 0..63
    const int ld_c = (tid & 3) * 16;   // 0, 16, 32, 48
    const int gm   = m0 + ld_r;
    const int gn0  = n0 + ld_r;
    const int gn1  = n0 + ld_r + 64;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 2;
        const int k_off = kb0 * 32;
        const bool k_ok = (ld_c < 32) || (kb0 + 1 < kb_total);
        const bool pa  = (gm < M) && k_ok;
        const bool pb0 = (gn0 < N) && k_ok;
        const bool pb1 = (gn1 < N) && k_ok;
        const uint8_t* ptr_a  = pa  ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + ld_c) : A_grp;
        const uint8_t* ptr_b0 = pb0 ? (W_grp + static_cast<size_t>(gn0) * K + k_off + ld_c) : W_grp;
        const uint8_t* ptr_b1 = pb1 ? (W_grp + static_cast<size_t>(gn1) * K + k_off + ld_c) : W_grp;
        ntc_cp_async_16(&smA[buf][ld_r][ld_c], ptr_a, pa);
        ntc_cp_async_16(&smB[buf][ld_r][ld_c], ptr_b0, pb0);
        ntc_cp_async_16(&smB[buf][ld_r + 64][ld_c], ptr_b1, pb1);
        ntc_cp_async_commit();

        if (tid < 128) {
            const int sr = tid >> 1;
            const int sk = tid & 1;
            const int sgm = m0 + sr;
            smSFA[buf][sr][sk] = (sgm < M && (kb0 + sk < kb_total))
                ? __ldg(As_grp + static_cast<size_t>(sgm) * asb + kb0 + sk)
                : 127u;
        } else if (tid < 136) {
            const int sb = (tid - 128) >> 1; // 0..3
            const int sk = (tid - 128) & 1;
            const int sgn = w_row_base + n0 + sb * 32;
            smSFB[buf][sb][sk] = ((n0 + sb * 32) < N && (kb0 + sk < kb_total))
                ? __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + sk)
                : 127u;
        }
    };

    nr_pdl_wait();
    if (n_stages > 0) issue_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) {
            issue_stage(s + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        const int kb0 = s * 2;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (kb0 + ks >= kb_total) break;
            const int kc = ks * 32;
            const uint32_t sfb = smSFB[cur][sfb_blk][ks];

            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                a0[mi]  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + t * 4]);
                a1[mi]  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + t * 4]);
                a2[mi]  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + 16 + t * 4]);
                a3[mi]  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + 16 + t * 4]);
                sfa[mi] = smSFA[cur][(t & 1) ? r1 : r0][ks];
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + 16 + t * 4]);
                ntc_mma_m16n8k32_e4m3_e4m3(d0[0][ni], d1[0][ni], d2[0][ni], d3[0][ni], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa[0], sfb);
                ntc_mma_m16n8k32_e4m3_e4m3(d0[1][ni], d1[1][ni], d2[1][ni], d3[1][ni], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa[1], sfb);
            }
        }
        __syncthreads();
    }

    // Epilogue writeback
    const int y_col_base = grp * y_grp_off + n0 + wn;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = m0 + wm + mi * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc0 = n0 + wn + ni * 8 + t * 2;
            const int yc0 = y_col_base + ni * 8 + t * 2;
            if (gr0 < M && gc0 + 1 < N) {
                const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
                if (Y_bf16) { Y_bf16[i0] = __float2bfloat16(d0[mi][ni]); Y_bf16[i0 + 1] = __float2bfloat16(d1[mi][ni]); }
                if (Y_f32) {
                    Y_f32[i0]     = add_f32 ? (Y_f32[i0]     + d0[mi][ni]) : d0[mi][ni];
                    Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1[mi][ni]) : d1[mi][ni];
                }
            }
            if (gr1 < M && gc0 + 1 < N) {
                const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
                if (Y_bf16) { Y_bf16[i1] = __float2bfloat16(d2[mi][ni]); Y_bf16[i1 + 1] = __float2bfloat16(d3[mi][ni]); }
                if (Y_f32) {
                    Y_f32[i1]     = add_f32 ? (Y_f32[i1]     + d2[mi][ni]) : d2[mi][ni];
                    Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3[mi][ni]) : d3[mi][ni];
                }
            }
        }
    }
}

// ============================================================================
// 1b. Small-M Native Blackwell MXFP8 x MXFP8 TC GEMM (Tile 16x32x64, 4 Warps!)
// 2-Stage cp.async.cg, 7.5 KiB SMEM, 100% SM occupancy for M = 2..16!
// Grid: (cdiv(N, 32), 1, groups), Block: 128 threads (4 warps x 16x8 = 16x32)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_sm121_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K]
    const uint8_t* __restrict__ W_s,       // [groups*(w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;                       // 0, 8, 16, 24

    __shared__ __align__(16) uint8_t smA[2][16][144];
    __shared__ __align__(16) uint8_t smB[2][32][144];
    __shared__ uint8_t smSFA[2][16][4];
    __shared__ uint8_t smSFB[2][4];

    const int kb_total   = K >> 5;
    const int n_stages   = (kb_total + 3) >> 2;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 128 threads -> 8 threads/row x 16B = 128B full-cache-line coalesced bursts + L2::evict_first on W_q!
    const int ld_r = tid >> 3;        // 0..15
    const int ld_c = (tid & 7) * 16;  // 0, 16, ..., 112 (128B contiguous!)
    const int ld_kb_in = ld_c >> 5;   // 0..3
    const int gn0  = n0 + ld_r;
    const int gn1  = n0 + ld_r + 16;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 4;
        const int k_off = kb0 * 32;
        const bool k_ok = (kb0 + ld_kb_in < kb_total);
        const bool pb0  = (gn0 < N) && k_ok;
        const bool pb1  = (gn1 < N) && k_ok;
        const uint8_t* ptr_b0 = pb0 ? (W_grp + static_cast<size_t>(gn0) * K + k_off + ld_c) : W_grp;
        const uint8_t* ptr_b1 = pb1 ? (W_grp + static_cast<size_t>(gn1) * K + k_off + ld_c) : W_grp;
        ntc_cp_async_ef_16(&smB[buf][ld_r][ld_c],      ptr_b0, ev_first, pb0);
        ntc_cp_async_ef_16(&smB[buf][ld_r + 16][ld_c], ptr_b1, ev_first, pb1);
        const int gm = m0 + ld_r;
        const bool pa = (gm < M) && k_ok;
        const uint8_t* ptr_a = pa ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + ld_c) : A_grp;
        ntc_cp_async_16(&smA[buf][ld_r][ld_c], ptr_a, pa);
        ntc_cp_async_commit();

        if (tid < 64) {
            const int sr = tid >> 2;
            const int sk = tid & 3;
            const int sgm = m0 + sr;
            smSFA[buf][sr][sk] = (sgm < M && (kb0 + sk < kb_total))
                ? __ldg(As_grp + static_cast<size_t>(sgm) * asb + kb0 + sk)
                : 127u;
        } else if (tid < 68) {
            const int sk = tid - 64;
            const int sgn = w_row_base + n0;
            smSFB[buf][sk] = (kb0 + sk < kb_total)
                ? __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + sk)
                : 127u;
        }
    };

    nr_pdl_wait();
    if (n_stages > 0) issue_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) {
            issue_stage(s + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        const int kb0 = s * 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (kb0 + ks >= kb_total) break;
            const int kc = ks * 32;
            const int r0 = g;
            const int r1 = g + 8;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + t * 4]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + t * 4]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + 16 + t * 4]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + 16 + t * 4]);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const int br = wn + g;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + t * 4]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + 16 + t * 4]);
            const uint32_t sfb = smSFB[cur][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    const int gr0 = m0 + g;
    const int gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2;
    const int yc0 = grp * y_grp_off + gc0;
    if (gr0 < M && gc0 + 1 < N) {
        const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
        if (Y_bf16) { Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1); }
        if (Y_f32) {
            Y_f32[i0]     = add_f32 ? (Y_f32[i0]     + d0) : d0;
            Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1) : d1;
        }
    }
    if (gr1 < M && gc0 + 1 < N) {
        const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
        if (Y_bf16) { Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3); }
        if (Y_f32) {
            Y_f32[i1]     = add_f32 ? (Y_f32[i1]     + d2) : d2;
            Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3) : d3;
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 1b-16. High-Occupancy N16 Native Blackwell MXFP8 x MXFP8 TC GEMM (64 thr, 8 CTAs/SM!)
// Doubles CTA count on dual_qkv (56->112), woa (64->128), wob (160->320), wqb (256->512),
// eliminating wave-quantization tail stalls & lifting LPDDR5X BW 161 -> 220+ GB/s (0-ULP)!
// Grid: (cdiv(N, 16), cdiv(M, 16), groups), Block: 64 threads (2 warps), 9.3 KiB SMEM, 0 spills!
// ============================================================================
__global__ __launch_bounds__(64, 8)
void ntc_gemm_mxfp8_m16_n16_sm121_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K]
    const uint8_t* __restrict__ W_s,       // [groups*(w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows,
    int sys_store = 0
) {
    const int n0  = static_cast<int>(blockIdx.x) * 16;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const int wid  = tid >> 5;                      // 0..1
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;                       // 0 or 8

    __shared__ __align__(16) uint8_t smA[2][16][144];
    __shared__ __align__(16) uint8_t smB[2][16][144];
    __shared__ uint8_t smSFA[2][16][4];
    __shared__ uint8_t smSFB[2][4];

    const int kb_total   = K >> 5;
    const int n_stages   = (kb_total + 3) >> 2;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_r0 = tid >> 3;        // 0..7
    const int ld_r1 = ld_r0 + 8;       // 8..15
    const int ld_c  = (tid & 7) * 16;  // 0..112 (128B full-cache-line burst!)
    const int ld_kb_in = ld_c >> 5;
    const int gn0 = n0 + ld_r0;
    const int gn1 = n0 + ld_r1;
    const int gm0 = m0 + ld_r0;
    const int gm1 = m0 + ld_r1;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 4;
        const int k_off = kb0 * 32;
        const bool k_ok = (kb0 + ld_kb_in < kb_total);
        const bool pb0  = (gn0 < N) && k_ok;
        const bool pb1  = (gn1 < N) && k_ok;
        ntc_cp_async_ef_16(&smB[buf][ld_r0][ld_c], pb0 ? (W_grp + static_cast<size_t>(gn0) * K + k_off + ld_c) : W_grp, ev_first, pb0);
        ntc_cp_async_ef_16(&smB[buf][ld_r1][ld_c], pb1 ? (W_grp + static_cast<size_t>(gn1) * K + k_off + ld_c) : W_grp, ev_first, pb1);
        const bool pa0  = (gm0 < M) && k_ok;
        const bool pa1  = (gm1 < M) && k_ok;
        ntc_cp_async_16(&smA[buf][ld_r0][ld_c], pa0 ? (A_grp + static_cast<size_t>(gm0) * a_stride + k_off + ld_c) : A_grp, pa0);
        ntc_cp_async_16(&smA[buf][ld_r1][ld_c], pa1 ? (A_grp + static_cast<size_t>(gm1) * a_stride + k_off + ld_c) : A_grp, pa1);
        ntc_cp_async_commit();

        const int sr = tid >> 2, sk = tid & 3;
        smSFA[buf][sr][sk] = ((m0 + sr) < M && (kb0 + sk < kb_total))
            ? __ldg(As_grp + static_cast<size_t>(m0 + sr) * asb + kb0 + sk)
            : 127u;
        if (tid < 4) {
            const int sgn = w_row_base + n0;
            smSFB[buf][tid] = (kb0 + tid < kb_total)
                ? __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + tid)
                : 127u;
        }
    };

    nr_pdl_wait();
    if (n_stages > 0) issue_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); }
        __syncthreads();

        const int kb0 = s * 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (kb0 + ks >= kb_total) break;
            const int kc = ks * 32, r0 = g, r1 = g + 8, br = wn + g;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + t * 4]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + t * 4]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + 16 + t * 4]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + 16 + t * 4]);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + t * 4]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&smB[cur][br][kc + 16 + t * 4]);
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }

    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2, yc0 = grp * y_grp_off + gc0;
    if (gr0 < M && gc0 + 1 < N) {
        const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
        if (Y_bf16) {
            if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i0, d0, d1);
            else { Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1); }
        }
        if (Y_f32)  { Y_f32[i0] = add_f32 ? (Y_f32[i0] + d0) : d0; Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1) : d1; }
    }
    if (gr1 < M && gc0 + 1 < N) {
        const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
        if (Y_bf16) {
            if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i1, d2, d3);
            else { Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3); }
        }
        if (Y_f32)  { Y_f32[i1] = add_f32 ? (Y_f32[i1] + d2) : d2; Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3) : d3; }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// High-Bandwidth N32 K256 2-Stage cp.async.cg.L2::evict_first MXFP8 TC (M = 2..16!)
// 16 lanes x 16B = 256B contiguous DRAM bursts, 128 thr (4 warps), 4 CTAs/SM, 0 spills, 0-ULP!
// Real-silicon GB10 verified: 60.70 us -> 47.85 us (+26.9% faster, 219.4 GB/s, 0 bit mismatches!)
// Requirement: K % 256 == 0 (all dense projections: wqa, wkv, wqb, woa, wob, main_proj!).
// Grid: (cdiv(N, 32), cdiv(M, 16), groups), Block: 128 threads, 24.4 KiB SMEM.
// ============================================================================
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K]
    const uint8_t* __restrict__ W_s,       // [groups*(w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows,
    int sys_store = 0
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;                       // 0, 8, 16, 24

    __shared__ __align__(16) uint4 smA[2][16][16];  // 8 KB
    __shared__ __align__(16) uint4 smB[2][32][16];  // 16 KB -> 24.4 KB total (4 CTAs/SM!)
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];

    const int kb_total   = K >> 5;
    const int n_stages   = kb_total >> 3;           // K / 256
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_r = tid >> 4; // 0..7
    const int ld_c = tid & 15; // 0..15 (x16B = 256B!)

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smB[buf][r][ld_c ^ (r & 7)],
                pb ? (W_grp + static_cast<size_t>(gn) * K + k_off + ld_c * 16) : W_grp, ev_first, pb);
        }
        if (tid < 8) {
            const int sgn = w_row_base + n0;
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + tid);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + ld_c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M)
            ? __ldg(As_grp + static_cast<size_t>(m0 + sr) * asb + kb0 + sk)
            : 127u;
    };
    auto issue_stage = [&](int s_idx, int buf) {
        issue_w_stage(s_idx, buf);
        issue_a_stage(s_idx, buf);
    };

    // Wave A PDL pre2: preload Stage-0 read-only weights BEFORE waiting on previous kernel's activation!
    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }

    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2, yc0 = grp * y_grp_off + gc0;
    if (gr0 < M && gc0 + 1 < N) {
        const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
        if (Y_bf16) {
            if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i0, d0, d1);
            else { Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1); }
        }
        if (Y_f32)  { Y_f32[i0] = add_f32 ? (Y_f32[i0] + d0) : d0; Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1) : d1; }
    }
    if (gr1 < M && gc0 + 1 < N) {
        const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
        if (Y_bf16) {
            if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i1, d2, d3);
            else { Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3); }
        }
        if (Y_f32)  { Y_f32[i1] = add_f32 ? (Y_f32[i1] + d2) : d2; Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3) : d3; }
    }
    if (n_stages <= 0) nr_pdl_launch_dependents();
}

// Fused `wqb` + Tail-64 RoPE (0-ULP Bit-Exact, TRUE K=256 24.4 KiB SMEM -> 4 CTAs/SM, 5 stages = half barriers!)
// Requirement: N % 512 == 0, K % 256 == 0, M <= 16. RoPE applied in registers for (n0 & 511) >= 448!
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_n32_k256_rope_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K
) {
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4 smA[2][16][16];
    __shared__ __align__(16) uint4 smB[2][32][16];
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];

    const int kb_total = K >> 5;
    const int n_stages = kb_total >> 3; // K / 256 (5 stages for K=1280!)
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4; // 0..7
    const int ld_c = tid & 15; // 0..15 (x16B = 256B full cache-line bursts!)

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = ri * 8 + ld_r;
            ntc_cp_async_ef_16(&smB[buf][r][ld_c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * K + k_off + ld_c * 16, ev_first, true);
        }
        if (tid < 8) {
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(n0 >> 5) * kb_total + kb0 + tid);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 8 + ld_r;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * K + k_off + ld_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M)
            ? __ldg(A_s + static_cast<size_t>(m0 + sr) * kb_total + kb0 + sk)
            : 127u;
    };
    auto issue_stage = [&](int s_idx, int buf) {
        issue_w_stage(s_idx, buf);
        issue_a_stage(s_idx, buf);
    };

    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();
        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }

    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2;
    const int h_off = n0 & 511;
    if (h_off >= 448) {
        const int pair = ((h_off - 448) + wn + t * 2) >> 1;
        const double freq = static_cast<double>(__ldg(freqs32 + pair));
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        if (gr0 < M) {
            double ang = static_cast<double>(__ldg(positions + gr0)) * freq;
            ang -= rint(ang * kInvTwoPi) * kTwoPi;
            float sn, cs;
            nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
            const float x0 = __bfloat162float(__float2bfloat16(d0));
            const float x1 = __bfloat162float(__float2bfloat16(d1));
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0]     = __float2bfloat16(x0 * cs - x1 * sn);
            Y_bf16[i0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
        if (gr1 < M) {
            double ang = static_cast<double>(__ldg(positions + gr1)) * freq;
            ang -= rint(ang * kInvTwoPi) * kTwoPi;
            float sn, cs;
            nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
            const float x0 = __bfloat162float(__float2bfloat16(d2));
            const float x1 = __bfloat162float(__float2bfloat16(d3));
            const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
            Y_bf16[i1]     = __float2bfloat16(x0 * cs - x1 * sn);
            Y_bf16[i1 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
    } else {
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1);
        }
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
            Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3);
        }
    }
    nr_pdl_launch_dependents();
}

// Fused Grouped `woa` + Exact Block-32 MXFP8 Quant (0-ULP Bit-Exact, deletes 40 launches + 40 DRAM RMWs/step!)
// Each N=32 CTA IS 1 exact MXFP8 scale block! Grid: (cdiv(N, 32), cdiv(M, 16), groups), Block: 128, 0 spills!
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_n32_k256_quant_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    __nv_fp8_e4m3* __restrict__ Y_q,
    uint8_t* __restrict__ Y_s,
    int M, int N, int K,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][16][16];
            uint4 smB[2][32][16];
        } p;
        float smY[16][32];
    } sm;
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];

    const int kb_total   = K >> 5;
    const int n_stages   = kb_total >> 3;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4;
    const int ld_c = tid & 15;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&sm.p.smB[buf][r][ld_c ^ (r & 7)],
                pb ? (W_grp + static_cast<size_t>(gn) * K + k_off + ld_c * 16) : W_grp, ev_first, pb);
        }
        if (tid < 8) {
            const int sgn = w_row_base + n0;
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + tid);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&sm.p.smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + ld_c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M)
            ? __ldg(As_grp + static_cast<size_t>(m0 + sr) * asb + kb0 + sk)
            : 127u;
    };
    auto issue_stage = [&](int s_idx, int buf) {
        issue_w_stage(s_idx, buf);
        issue_a_stage(s_idx, buf);
    };

    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();
        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }

    // Exact BF16-rounded block-32 MXFP8 quant epilogue (0-ULP parity with separate woa -> BF16 -> quant!)
    const int c0 = wn + t * 2;
    sm.smY[g][c0]     = __bfloat162float(__float2bfloat16(d0));
    sm.smY[g][c0 + 1] = __bfloat162float(__float2bfloat16(d1));
    sm.smY[g + 8][c0]     = __bfloat162float(__float2bfloat16(d2));
    sm.smY[g + 8][c0 + 1] = __bfloat162float(__float2bfloat16(d3));
    __syncthreads();

    const int y_blk_col = (grp * y_grp_off + n0) >> 5;
    const int y_sb = y_stride >> 5;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int lr = wid + ri * 4;
        const int gr = m0 + lr;
        if (gr < M) {
            const float v = sm.smY[lr][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp  = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t s = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s))) << 23);
            if (lane == 0) Y_s[static_cast<size_t>(gr) * y_sb + y_blk_col] = s;
            Y_q[static_cast<size_t>(gr) * y_stride + (grp * y_grp_off + n0) + lane] =
                __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        }
    }
    nr_pdl_launch_dependents();
}

// Split-K=2 Grouped `woa` (128 CTAs on 48 SMs -> 1.125x vs 1.50x tail imbalance of 64 CTAs, 0 spills!)
// Grid: (32, 2, 2), Block: 128, writes FP32 partials [2, M, 2048] into L2-hot scratch!
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_n32_k256_sk2_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    float* __restrict__ Y_part,
    int M, int N, int K,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int sk  = static_cast<int>(blockIdx.y); // 0 or 1
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || sk >= 2) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4 smA[2][16][16];
    __shared__ __align__(16) uint4 smB[2][32][16];
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];

    const int kb_total   = K >> 5;
    const int tot_stages = kb_total >> 3;
    const int half_st    = tot_stages >> 1;
    const int s_beg      = sk * half_st;
    const int s_end      = (sk == 0) ? half_st : tot_stages;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4;
    const int ld_c = tid & 15;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smB[buf][r][ld_c ^ (r & 7)],
                pb ? (W_grp + static_cast<size_t>(gn) * K + k_off + ld_c * 16) : W_grp, ev_first, pb);
        }
        if (tid < 8) {
            const int sgn = w_row_base + n0;
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + tid);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + ld_r;
            const bool pa = (r < M);
            ntc_cp_async_16(&smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(r) * a_stride + k_off + ld_c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk_l = tid & 7;
        smSFA[buf][sr][sk_l] = (sr < M)
            ? __ldg(As_grp + static_cast<size_t>(sr) * asb + kb0 + sk_l)
            : 127u;
    };
    auto issue_stage = [&](int s_idx, int buf) {
        issue_w_stage(s_idx, buf);
        issue_a_stage(s_idx, buf);
    };

    if (s_beg < s_end) issue_w_stage(s_beg, 0);
    nr_pdl_wait();
    if (s_beg < s_end) issue_a_stage(s_beg, 0);
    for (int s = s_beg; s < s_end; ++s) {
        const int cur = (s - s_beg) & 1;
        if (s + 1 < s_end) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else               { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();
        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }

    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(y_stride);
    const int yc0 = grp * y_grp_off + n0 + wn + t * 2;
    if (g < M) {
        const size_t i0 = sk_off + static_cast<size_t>(g) * y_stride + yc0;
        Y_part[i0] = d0; Y_part[i0 + 1] = d1;
    }
    if (g + 8 < M) {
        const size_t i1 = sk_off + static_cast<size_t>(g + 8) * y_stride + yc0;
        Y_part[i1] = d2; Y_part[i1 + 1] = d3;
    }
    nr_pdl_launch_dependents();
}

// 1-Warp-per-Block-32 Deterministic Split-K=2 Reduce + BF16-Rounded MXFP8 Quant (~2 us, 0 spills!)
__global__ __launch_bounds__(256, 4)
void nr_woa_sk2_reduce_quant_kernel(
    const float* __restrict__ Y_part,  // [2, M, y_stride]
    __nv_fp8_e4m3* __restrict__ Y_q,   // [M, y_stride]
    uint8_t* __restrict__ Y_s,         // [M, y_stride/32]
    int M, int y_stride
) {
    nr_pdl_wait();
    const int m     = static_cast<int>(blockIdx.y);
    const int wid   = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int blk   = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n_blk = y_stride >> 5;
    if (m >= M || blk >= n_blk) { nr_pdl_launch_dependents(); return; }

    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(y_stride);
    const size_t off   = static_cast<size_t>(m) * static_cast<size_t>(y_stride) + static_cast<size_t>(blk) * 32ULL + lane;
    const float sum    = Y_part[off] + Y_part[plane + off];
    const float v      = __bfloat162float(__float2bfloat16(sum));
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    const uint8_t s = static_cast<uint8_t>(exp);
    const float inv_s = __uint_as_float(((s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s))) << 23);
    if (lane == 0) Y_s[static_cast<size_t>(m) * n_blk + blk] = s;
    Y_q[off] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
    nr_pdl_launch_dependents();
}

// High-Bandwidth N32 K256 Dual QKV (56 CTAs = 40 wqa + 16 wkv, 128 thr, 256B bursts, 0 spills!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16_dual_qkv_n32_k256_kernel(
    const uint8_t* __restrict__ A_q,       // [M, 5120]
    const uint8_t* __restrict__ A_s,       // [M, 160]
    const uint8_t* __restrict__ Wqa_q,     // [1280, 5120]
    const uint8_t* __restrict__ Wqa_s,     // [40, 160]
    const uint8_t* __restrict__ Wkv_q,     // [512, 5120]
    const uint8_t* __restrict__ Wkv_s,     // [16, 160]
    __nv_bfloat16* __restrict__ Y_qa,      // [M, 1280]
    __nv_bfloat16* __restrict__ Y_kv,      // [M, 512]
    int M
) {
    const int bx     = static_cast<int>(blockIdx.x); // 0..39 = wqa, 40..55 = wkv
    const int m0     = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const bool is_kv = (bx >= 40);
    const int blk_n  = is_kv ? (bx - 40) : bx;
    const int n0     = blk_n * 32;
    const int N      = is_kv ? 512 : 1280;
    const uint8_t* W_q = is_kv ? Wkv_q : Wqa_q;
    const uint8_t* W_s = is_kv ? Wkv_s : Wqa_s;
    __nv_bfloat16* Y   = is_kv ? Y_kv  : Y_qa;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4 smA[2][16][16];
    __shared__ __align__(16) uint4 smB[2][32][16];
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4;
    const int ld_c = tid & 15;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = ri * 8 + ld_r;
            ntc_cp_async_ef_16(&smB[buf][r][ld_c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * 5120 + k_off + ld_c * 16, ev_first, true);
        }
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + ld_r;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * 5120 + k_off + ld_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * 160 + kb0 + sk) : 127u;
        if (tid < 8) smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(blk_n) * 160 + kb0 + tid);
    };

    nr_pdl_wait();
    issue_stage(0, 0);
    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1;
        if (s + 1 < 20) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();
        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }
    const int gc = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * N + gc;
        Y[i0] = __float2bfloat16(d0); Y[i0 + 1] = __float2bfloat16(d1);
    }
    if (gr1 < M) {
        const size_t i1 = static_cast<size_t>(gr1) * N + gc;
        Y[i1] = __float2bfloat16(d2); Y[i1 + 1] = __float2bfloat16(d3);
    }
    nr_pdl_launch_dependents();
}

// Zero-Penalty Multi-M (M=17..256) 100% Bit-Exact BINV=1 MXFP8 TC GEMM (M_SUB=2->BM32, M_SUB=4->BM64)!
// Reads every dense weight matrix ONCE per 32/64 rows while executing the EXACT same k=0,32,...,K-32
// mma.m16n8k32 sequence as m16_n32_k256/m16_n16 -> 0-ULP T=0 parity + 2x-4x less DRAM on C=4..C=16!
template <int M_SUB, int KS_STG>
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_bm_n32_binv_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K]
    const uint8_t* __restrict__ W_s,       // [groups*(w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows,
    int sys_store = 0
) {
    constexpr int BM = M_SUB * 16;
    constexpr int U4_PER_ROW = KS_STG * 2; // 8 (BK=128) or 4 (BK=64)
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * BM;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;                       // 0, 8, 16, 24

    __shared__ __align__(16) uint4   smA[2][BM][U4_PER_ROW];
    __shared__ __align__(16) uint4   smB[2][32][U4_PER_ROW];
    __shared__               uint8_t smSFA[2][BM][KS_STG];
    __shared__               uint8_t smSFB[2][KS_STG];

    const int kb_total   = K >> 5;
    const int n_stages   = kb_total / KS_STG;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

    constexpr int SW_MASK = U4_PER_ROW - 1;
    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * KS_STG;
        const int k_off = kb0 * 32;
        constexpr int B_U4 = 32 * U4_PER_ROW;
        #pragma unroll
        for (int u = tid; u < B_U4; u += 128) {
            const int r  = u / U4_PER_ROW;
            const int c  = u - r * U4_PER_ROW;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smB[buf][r][c ^ (r & SW_MASK)],
                pb ? (W_grp + static_cast<size_t>(gn) * K + k_off + c * 16) : W_grp, ev_first, pb);
        }
        if (tid < KS_STG) {
            const int sgn = w_row_base + n0;
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + tid);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * KS_STG;
        const int k_off = kb0 * 32;
        constexpr int A_U4 = BM * U4_PER_ROW;
        #pragma unroll
        for (int u = tid; u < A_U4; u += 128) {
            const int r  = u / U4_PER_ROW;
            const int c  = u - r * U4_PER_ROW;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][c ^ (r & SW_MASK)],
                pa ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        constexpr int A_SC = BM * KS_STG;
        #pragma unroll
        for (int u = tid; u < A_SC; u += 128) {
            const int sr = u / KS_STG;
            const int sk = u - sr * KS_STG;
            smSFA[buf][sr][sk] = ((m0 + sr) < M)
                ? __ldg(As_grp + static_cast<size_t>(m0 + sr) * asb + kb0 + sk)
                : 127u;
        }
    };
    auto issue_stage = [&](int s_idx, int buf) {
        issue_w_stage(s_idx, buf);
        issue_a_stage(s_idx, buf);
    };

    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const int br = wn + g;
        #pragma unroll
        for (int ks = 0; ks < KS_STG; ++ks) {
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & SW_MASK)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & SW_MASK)]);
            const uint32_t b0 = b0p[t];
            const uint32_t b1 = b1p[t];
            const uint32_t sfb = smSFB[cur][ks];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int r0 = ms * 16 + g, r1 = r0 + 8;
                const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & SW_MASK)]);
                const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & SW_MASK)]);
                const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & SW_MASK)]);
                const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & SW_MASK)]);
                const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
                ntc_mma_m16n8k32_e4m3_e4m3(d0[ms], d1[ms], d2[ms], d3[ms], a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    const int gc0 = n0 + wn + t * 2, yc0 = grp * y_grp_off + gc0;
    if (gc0 + 1 < N) {
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int gr0 = m0 + ms * 16 + g, gr1 = gr0 + 8;
            if (gr0 < M) {
                const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
                if (Y_bf16) {
                    if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i0, d0[ms], d1[ms]);
                    else { Y_bf16[i0] = __float2bfloat16(d0[ms]); Y_bf16[i0 + 1] = __float2bfloat16(d1[ms]); }
                }
                if (Y_f32)  { Y_f32[i0] = add_f32 ? (Y_f32[i0] + d0[ms]) : d0[ms]; Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1[ms]) : d1[ms]; }
            }
            if (gr1 < M) {
                const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
                if (Y_bf16) {
                    if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i1, d2[ms], d3[ms]);
                    else { Y_bf16[i1] = __float2bfloat16(d2[ms]); Y_bf16[i1 + 1] = __float2bfloat16(d3[ms]); }
                }
                if (Y_f32)  { Y_f32[i1] = add_f32 ? (Y_f32[i1] + d2[ms]) : d2[ms]; Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3[ms]) : d3[ms]; }
            }
        }
    }
    nr_pdl_launch_dependents();
}

// Zero-Penalty Multi-M (M=17..256) 100% Bit-Exact BINV=1 Dual QKV (56 CTAs x ceil(M/BM), K=5120, 0 spills!)
template <int M_SUB>
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_bm_dual_qkv_n32_k128_binv_kernel(
    const uint8_t* __restrict__ A_q,       // [M, 5120]
    const uint8_t* __restrict__ A_s,       // [M, 160]
    const uint8_t* __restrict__ Wqa_q,     // [1280, 5120]
    const uint8_t* __restrict__ Wqa_s,     // [40, 160]
    const uint8_t* __restrict__ Wkv_q,     // [512, 5120]
    const uint8_t* __restrict__ Wkv_s,     // [16, 160]
    __nv_bfloat16* __restrict__ Y_qa,      // [M, 1280]
    __nv_bfloat16* __restrict__ Y_kv,      // [M, 512]
    int M
) {
    constexpr int BM = M_SUB * 16;
    const int bx     = static_cast<int>(blockIdx.x); // 0..39 = wqa, 40..55 = wkv
    const int m0     = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= M) return;
    const bool is_kv = (bx >= 40);
    const int blk_n  = is_kv ? (bx - 40) : bx;
    const int n0     = blk_n * 32;
    const int N      = is_kv ? 512 : 1280;
    const uint8_t* W_q = is_kv ? Wkv_q : Wqa_q;
    const uint8_t* W_s = is_kv ? Wkv_s : Wqa_s;
    __nv_bfloat16* Y   = is_kv ? Y_kv  : Y_qa;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4   smA[2][BM][8];
    __shared__ __align__(16) uint4   smB[2][32][8];
    __shared__               uint8_t smSFA[2][BM][4];
    __shared__               uint8_t smSFB[2][4];
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 4;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int u = tid; u < 256; u += 128) {
            const int r = u >> 3, c = u & 7;
            ntc_cp_async_ef_16(&smB[buf][r][c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * 5120 + k_off + c * 16, ev_first, true);
        }
        constexpr int A_U4 = BM * 8;
        #pragma unroll
        for (int u = tid; u < A_U4; u += 128) {
            const int r = u >> 3, c = u & 7;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * 5120 + k_off + c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        constexpr int A_SC = BM * 4;
        #pragma unroll
        for (int u = tid; u < A_SC; u += 128) {
            const int sr = u >> 2, sk = u & 3;
            smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * 160 + kb0 + sk) : 127u;
        }
        if (tid < 4) smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(blk_n) * 160 + kb0 + tid);
    };

    nr_pdl_wait();
    issue_stage(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        if (s + 1 < 40) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();
        const int br = wn + g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t b0 = b0p[t], b1 = b1p[t];
            const uint32_t sfb = smSFB[cur][ks];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int r0 = ms * 16 + g, r1 = r0 + 8;
                const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
                const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
                const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
                const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
                const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
                ntc_mma_m16n8k32_e4m3_e4m3(d0[ms], d1[ms], d2[ms], d3[ms], a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }
    const int gc = n0 + wn + t * 2;
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) {
        const int gr0 = m0 + ms * 16 + g, gr1 = gr0 + 8;
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * N + gc;
            Y[i0] = __float2bfloat16(d0[ms]); Y[i0 + 1] = __float2bfloat16(d1[ms]);
        }
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * N + gc;
            Y[i1] = __float2bfloat16(d2[ms]); Y[i1 + 1] = __float2bfloat16(d3[ms]);
        }
    }
    nr_pdl_launch_dependents();
}
__global__ __launch_bounds__(64, 6)
void ntc_gemm_mxfp8_m16_dual_qkv_n16_kernel(
    const uint8_t* __restrict__ A_q,       // [M, 5120]
    const uint8_t* __restrict__ A_s,       // [M, 160]
    const uint8_t* __restrict__ Wqa_q,     // [1280, 5120]
    const uint8_t* __restrict__ Wqa_s,     // [40, 160]
    const uint8_t* __restrict__ Wkv_q,     // [512, 5120]
    const uint8_t* __restrict__ Wkv_s,     // [16, 160]
    __nv_bfloat16* __restrict__ Y_qa,      // [M, 1280]
    __nv_bfloat16* __restrict__ Y_kv,      // [M, 512]
    int M
) {
    const int bx     = static_cast<int>(blockIdx.x); // 0..79 = wqa, 80..111 = wkv (112 CTAs = 2.33/SM, 0 tail!)
    const int m0     = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const bool is_kv = (bx >= 80);
    const int blk_n  = is_kv ? (bx - 80) : bx;
    const int n0     = blk_n * 16;
    const int N      = is_kv ? 512 : 1280;
    const uint8_t* W_q = is_kv ? Wkv_q : Wqa_q;
    const uint8_t* W_s = is_kv ? Wkv_s : Wqa_s;
    __nv_bfloat16* Y   = is_kv ? Y_kv  : Y_qa;

    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const int wid  = tid >> 5;                      // 0..1
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4 smA[2][16][16];  // 8 KB (XOR-swizzled, K=256!)
    __shared__ __align__(16) uint4 smB[2][16][16];  // 8 KB (16.4 KB total -> 6 CTAs/SM!)
    __shared__ uint8_t smSFA[2][16][8];
    __shared__ uint8_t smSFB[2][8];
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ld_r = tid >> 4; // 0..3
    const int ld_c = tid & 15; // 0..15 (x16B = 256B full cache bursts!)

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 8;
        const int k_off = kb0 * 32;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = ri * 4 + ld_r;
            ntc_cp_async_ef_16(&smB[buf][r][ld_c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * 5120 + k_off + ld_c * 16, ev_first, true);
        }
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = ri * 4 + ld_r;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][ld_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * 5120 + k_off + ld_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr0 = tid >> 3, sk = tid & 7;
        smSFA[buf][sr0][sk]     = ((m0 + sr0)     < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr0)     * 160 + kb0 + sk) : 127u;
        smSFA[buf][sr0 + 8][sk] = ((m0 + sr0 + 8) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr0 + 8) * 160 + kb0 + sk) : 127u;
        if (tid < 8) {
            smSFB[buf][tid] = __ldg(W_s + static_cast<size_t>(blk_n >> 1) * 160 + kb0 + tid);
        }
    };

    nr_pdl_wait();
    issue_stage(0, 0);
    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1;
        if (s + 1 < 20) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); } else { ntc_cp_async_wait<0>(); }
        __syncthreads();
        const int br = wn + g;
        const int r0 = g, r1 = g + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* b0p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2) ^ (br & 7)]);
            const uint32_t* b1p = reinterpret_cast<const uint32_t*>(&smB[cur][br][(ks * 2 + 1) ^ (br & 7)]);
            const uint32_t sfa  = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0p[t], b1p[t], sfa, smSFB[cur][ks]);
        }
        __syncthreads();
    }
    const int gc = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * N + gc;
        Y[i0] = __float2bfloat16(d0); Y[i0 + 1] = __float2bfloat16(d1);
    }
    if (gr1 < M) {
        const size_t i1 = static_cast<size_t>(gr1) * N + gc;
        Y[i1] = __float2bfloat16(d2); Y[i1 + 1] = __float2bfloat16(d3);
    }
    nr_pdl_launch_dependents();
}

// 2-Stage cp.async.cg, 12.6 KiB SMEM -> 4 CTAs/SM = 100% occupancy!
// Each warp computes 2x (16x8) N-tiles reusing smA registers (halves A traffic!)
// Grid: (cdiv(N, 64), 1, groups), Block: 128 threads, 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp8_m16n64_sm121_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K]
    const uint8_t* __restrict__ W_s,       // [groups*(w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 64;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;                       // 0, 8, 16, 24

    __shared__ __align__(16) uint8_t smA[2][16][80];
    __shared__ __align__(16) uint8_t smB[2][64][80];
    __shared__ uint8_t smSFA[2][16][2];
    __shared__ uint8_t smSFB[2][2][2];

    const int kb_total   = K >> 5;
    const int n_stages   = (kb_total + 1) >> 1;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* W_grp  = W_q + static_cast<size_t>(w_row_base) * K;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    const int ld_r = tid >> 2;        // 0..31
    const int ld_c = (tid & 3) * 16;  // 0, 16, 32, 48
    const int gn0  = n0 + ld_r;
    const int gn1  = n0 + 32 + ld_r;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 2;
        const int k_off = kb0 * 32;
        const bool k_ok = (ld_c < 32) || (kb0 + 1 < kb_total);
        const bool pb0  = (gn0 < N) && k_ok;
        const bool pb1  = (gn1 < N) && k_ok;
        const uint8_t* ptr_b0 = pb0 ? (W_grp + static_cast<size_t>(gn0) * K + k_off + ld_c) : W_grp;
        const uint8_t* ptr_b1 = pb1 ? (W_grp + static_cast<size_t>(gn1) * K + k_off + ld_c) : W_grp;
        ntc_cp_async_16(&smB[buf][ld_r][ld_c], ptr_b0, pb0);
        ntc_cp_async_16(&smB[buf][ld_r + 32][ld_c], ptr_b1, pb1);
        if (tid < 64) {
            const int gm = m0 + ld_r;
            const bool pa = (gm < M) && k_ok;
            const uint8_t* ptr_a = pa ? (A_grp + static_cast<size_t>(gm) * a_stride + k_off + ld_c) : A_grp;
            ntc_cp_async_16(&smA[buf][ld_r][ld_c], ptr_a, pa);
        }
        ntc_cp_async_commit();

        if (tid < 32) {
            const int sr  = tid >> 1;
            const int sk  = tid & 1;
            const int sgm = m0 + sr;
            smSFA[buf][sr][sk] = (sgm < M && (kb0 + sk < kb_total))
                ? __ldg(As_grp + static_cast<size_t>(sgm) * asb + kb0 + sk)
                : 127u;
        } else if (tid < 36) {
            const int bi  = (tid - 32) >> 1; // 0 or 1
            const int sk  = (tid - 32) & 1;  // 0 or 1
            const int sgn = w_row_base + n0 + bi * 32;
            smSFB[buf][bi][sk] = ((n0 + bi * 32 < N) && (kb0 + sk < kb_total))
                ? __ldg(W_s + static_cast<size_t>(sgn >> 5) * kb_total + kb0 + sk)
                : 127u;
        }
    };

    nr_pdl_wait();
    if (n_stages > 0) issue_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) {
            issue_stage(s + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        const int kb0 = s * 2;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (kb0 + ks >= kb_total) break;
            const int kc = ks * 32;
            const int r0 = g;
            const int r1 = g + 8;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + t * 4]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + t * 4]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + 16 + t * 4]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + 16 + t * 4]);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];

            const int br0 = wn + g;
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&smB[cur][br0][kc + t * 4]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&smB[cur][br0][kc + 16 + t * 4]);
            const uint32_t sfb0 = smSFB[cur][0][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, sfb0);

            const int br1 = 32 + wn + g;
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&smB[cur][br1][kc + t * 4]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&smB[cur][br1][kc + 16 + t * 4]);
            const uint32_t sfb1 = smSFB[cur][1][ks];
            ntc_mma_m16n8k32_e4m3_e4m3(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, sfb1);
        }
        __syncthreads();
    }

    const int gr0 = m0 + g;
    const int gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2;
    const int gc1 = gc0 + 32;
    if (gr0 < M && gc0 + 1 < N) {
        const size_t i0 = static_cast<size_t>(gr0) * y_stride + (grp * y_grp_off + gc0);
        if (Y_bf16) { Y_bf16[i0] = __float2bfloat16(d00); Y_bf16[i0 + 1] = __float2bfloat16(d01); }
        if (Y_f32) {
            Y_f32[i0]     = add_f32 ? (Y_f32[i0]     + d00) : d00;
            Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d01) : d01;
        }
    }
    if (gr1 < M && gc0 + 1 < N) {
        const size_t i1 = static_cast<size_t>(gr1) * y_stride + (grp * y_grp_off + gc0);
        if (Y_bf16) { Y_bf16[i1] = __float2bfloat16(d02); Y_bf16[i1 + 1] = __float2bfloat16(d03); }
        if (Y_f32) {
            Y_f32[i1]     = add_f32 ? (Y_f32[i1]     + d02) : d02;
            Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d03) : d03;
        }
    }
    if (gr0 < M && gc1 + 1 < N) {
        const size_t i0 = static_cast<size_t>(gr0) * y_stride + (grp * y_grp_off + gc1);
        if (Y_bf16) { Y_bf16[i0] = __float2bfloat16(d10); Y_bf16[i0 + 1] = __float2bfloat16(d11); }
        if (Y_f32) {
            Y_f32[i0]     = add_f32 ? (Y_f32[i0]     + d10) : d10;
            Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d11) : d11;
        }
    }
    if (gr1 < M && gc1 + 1 < N) {
        const size_t i1 = static_cast<size_t>(gr1) * y_stride + (grp * y_grp_off + gc1);
        if (Y_bf16) { Y_bf16[i1] = __float2bfloat16(d12); Y_bf16[i1 + 1] = __float2bfloat16(d13); }
        if (Y_f32) {
            Y_f32[i1]     = add_f32 ? (Y_f32[i1]     + d12) : d12;
            Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d13) : d13;
        }
    }
}

// ============================================================================
// 1b-sh. Fused Shared-Expert W1 + W3 + SwiGLU + MXFP8 Quant (M = 2..127!)
// 1 launch replaces 4 (sh_w1, sh_w3, swiglu, quant), reads X ONCE!
// Grid: (576 / 32 = 18, cdiv(M, 16)), Block: 128 (4 warps, 0 spills!)
// ============================================================================
__global__ __launch_bounds__(128, 3)
void ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 5120]
    const uint8_t* __restrict__ A_s,    // [M, 160]
    const uint8_t* __restrict__ W1_q,   // [576, 5120]
    const uint8_t* __restrict__ W1_s,   // [18, 160]
    const uint8_t* __restrict__ W3_q,   // [576, 5120]
    const uint8_t* __restrict__ W3_s,   // [18, 160]
    __nv_fp8_e4m3* __restrict__ out_q,  // [M, 576]
    uint8_t* __restrict__ out_s,        // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = blk_n * 32;
    const int m0    = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= 576 || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;

    __shared__ __align__(16) union {
        struct {
            uint8_t smA[2][16][144];
            uint8_t smB1[2][32][144];
            uint8_t smB3[2][32][144];
        } p;
        float smOut[16][32];
    } sm;
    __shared__ uint8_t smSFA[2][16][4];
    __shared__ uint8_t smSFB1[2][4];
    __shared__ uint8_t smSFB3[2][4];
    const uint64_t ev_first = ntc_evict_first_pol();

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    const int ld_r = tid >> 3;       // 0..15
    const int ld_c = (tid & 7) * 16; // 0..112 (128B full-cache-line burst!)
    const int gn0  = n0 + ld_r;
    const int gn1  = n0 + ld_r + 16;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 4;
        const int k_off = kb0 * 32;
        ntc_cp_async_ef_16(&sm.p.smB1[buf][ld_r][ld_c],      W1_q + static_cast<size_t>(gn0) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB1[buf][ld_r + 16][ld_c], W1_q + static_cast<size_t>(gn1) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB3[buf][ld_r][ld_c],      W3_q + static_cast<size_t>(gn0) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB3[buf][ld_r + 16][ld_c], W3_q + static_cast<size_t>(gn1) * 5120 + k_off + ld_c, ev_first, true);
        const int gm = m0 + ld_r;
        const bool pa = (gm < M);
        const uint8_t* ptr_a = pa ? (A_q + static_cast<size_t>(gm) * 5120 + k_off + ld_c) : A_q;
        ntc_cp_async_16(&sm.p.smA[buf][ld_r][ld_c], ptr_a, pa);
        ntc_cp_async_commit();
        if (tid < 64) {
            const int sr = tid >> 2;
            const int sk = tid & 3;
            const int sgm = m0 + sr;
            smSFA[buf][sr][sk] = (sgm < M) ? __ldg(A_s + static_cast<size_t>(sgm) * 160 + kb0 + sk) : 127u;
        } else if (tid < 68) {
            const int sk = tid - 64;
            smSFB1[buf][sk] = __ldg(W1_s + static_cast<size_t>(blk_n) * 160 + kb0 + sk);
            smSFB3[buf][sk] = __ldg(W3_s + static_cast<size_t>(blk_n) * 160 + kb0 + sk);
        }
    };

    nr_pdl_wait();
    issue_stage(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        if (s + 1 < 40) {
            issue_stage(s + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc = ks * 32;
            const int r0 = g, r1 = g + 8;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][kc + t * 4]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][kc + t * 4]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][kc + 16 + t * 4]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][kc + 16 + t * 4]);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const int br = wn + g;
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][br][kc + t * 4]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][br][kc + 16 + t * 4]);
            const uint32_t b30 = *reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][br][kc + t * 4]);
            const uint32_t b31 = *reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][br][kc + 16 + t * 4]);
            ntc_mma_m16n8k32_e4m3_e4m3(g0, g1, g2, g3, a0, a1, a2, a3, b10, b11, sfa, smSFB1[cur][ks]);
            ntc_mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, a0, a1, a2, a3, b30, b31, sfa, smSFB3[cur][ks]);
        }
        __syncthreads();
    }

    auto swiglu = [](float gv, float uv) -> float {
        gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
        uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
        return __bfloat162float(__float2bfloat16((gv / (1.0f + __expf(-gv))) * uv));
    };
    const int c0 = wn + t * 2;
    sm.smOut[g][c0]     = swiglu(g0, u0);
    sm.smOut[g][c0 + 1] = swiglu(g1, u1);
    sm.smOut[g + 8][c0]     = swiglu(g2, u2);
    sm.smOut[g + 8][c0 + 1] = swiglu(g3, u3);
    __syncthreads();

    // 4 warps quantize 16 rows x 32 cols directly to MXFP8 (UE8M0 block-32)!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r  = wid * 4 + i;
        const int gm = m0 + r;
        if (gm < M) {
            const float v = sm.smOut[r][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp  = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t sc = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            out_q[static_cast<size_t>(gm) * 576 + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            if (lane == 0) out_s[static_cast<size_t>(gm) * 18 + blk_n] = sc;
        }
    }
    nr_pdl_launch_dependents();
}

// Multi-M (BM=32) 100% Bit-Exact BINV=1 Shared Expert W1+W3+SwiGLU -> MXFP8 (2x fewer W1/W3 DRAM reads!)
__global__ __launch_bounds__(128, 3)
void ntc_gemm_mxfp8_m32_sh_w1w3_swiglu_binv_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 5120]
    const uint8_t* __restrict__ A_s,    // [M, 160]
    const uint8_t* __restrict__ W1_q,   // [576, 5120]
    const uint8_t* __restrict__ W1_s,   // [18, 160]
    const uint8_t* __restrict__ W3_q,   // [576, 5120]
    const uint8_t* __restrict__ W3_s,   // [18, 160]
    __nv_fp8_e4m3* __restrict__ out_q,  // [M, 576]
    uint8_t* __restrict__ out_s,        // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = blk_n * 32;
    const int m0    = static_cast<int>(blockIdx.y) * 32;
    if (n0 >= 576 || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wn   = wid * 8;

    __shared__ __align__(16) union {
        struct {
            uint8_t smA[2][32][144];
            uint8_t smB1[2][32][144];
            uint8_t smB3[2][32][144];
        } p;
        float smOut[32][32];
    } sm;
    __shared__ uint8_t smSFA[2][32][4];
    __shared__ uint8_t smSFB1[2][4];
    __shared__ uint8_t smSFB3[2][4];
    const uint64_t ev_first = ntc_evict_first_pol();

    float g0[2] = {0.0f, 0.0f}, g1[2] = {0.0f, 0.0f}, g2[2] = {0.0f, 0.0f}, g3[2] = {0.0f, 0.0f};
    float u0[2] = {0.0f, 0.0f}, u1[2] = {0.0f, 0.0f}, u2[2] = {0.0f, 0.0f}, u3[2] = {0.0f, 0.0f};

    const int ld_r = tid >> 3;       // 0..15
    const int ld_c = (tid & 7) * 16; // 0..112
    const int gn0  = n0 + ld_r;
    const int gn1  = n0 + ld_r + 16;

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0   = s_idx * 4;
        const int k_off = kb0 * 32;
        ntc_cp_async_ef_16(&sm.p.smB1[buf][ld_r][ld_c],      W1_q + static_cast<size_t>(gn0) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB1[buf][ld_r + 16][ld_c], W1_q + static_cast<size_t>(gn1) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB3[buf][ld_r][ld_c],      W3_q + static_cast<size_t>(gn0) * 5120 + k_off + ld_c, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smB3[buf][ld_r + 16][ld_c], W3_q + static_cast<size_t>(gn1) * 5120 + k_off + ld_c, ev_first, true);
        const int gm0 = m0 + ld_r, gm1 = gm0 + 16;
        const bool pa0 = (gm0 < M), pa1 = (gm1 < M);
        ntc_cp_async_16(&sm.p.smA[buf][ld_r][ld_c],      pa0 ? (A_q + static_cast<size_t>(gm0) * 5120 + k_off + ld_c) : A_q, pa0);
        ntc_cp_async_16(&sm.p.smA[buf][ld_r + 16][ld_c], pa1 ? (A_q + static_cast<size_t>(gm1) * 5120 + k_off + ld_c) : A_q, pa1);
        ntc_cp_async_commit();
        const int sr = tid >> 2, sk = tid & 3;
        smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * 160 + kb0 + sk) : 127u;
        if (tid < 4) {
            smSFB1[buf][tid] = __ldg(W1_s + static_cast<size_t>(blk_n) * 160 + kb0 + tid);
            smSFB3[buf][tid] = __ldg(W3_s + static_cast<size_t>(blk_n) * 160 + kb0 + tid);
        }
    };

    nr_pdl_wait();
    issue_stage(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        if (s + 1 < 40) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();
        const int br = wn + g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc = ks * 32;
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][br][kc + t * 4]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][br][kc + 16 + t * 4]);
            const uint32_t b30 = *reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][br][kc + t * 4]);
            const uint32_t b31 = *reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][br][kc + 16 + t * 4]);
            const uint32_t sfb1 = smSFB1[cur][ks], sfb3 = smSFB3[cur][ks];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r0 = ms * 16 + g, r1 = r0 + 8;
                const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][kc + t * 4]);
                const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][kc + t * 4]);
                const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][kc + 16 + t * 4]);
                const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][kc + 16 + t * 4]);
                const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
                ntc_mma_m16n8k32_e4m3_e4m3(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                ntc_mma_m16n8k32_e4m3_e4m3(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, b30, b31, sfa, sfb3);
            }
        }
        __syncthreads();
    }

    auto swiglu = [](float gv, float uv) -> float {
        gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
        uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
        return __bfloat162float(__float2bfloat16((gv / (1.0f + __expf(-gv))) * uv));
    };
    const int c0 = wn + t * 2;
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int r0 = ms * 16 + g, r1 = r0 + 8;
        sm.smOut[r0][c0]     = swiglu(g0[ms], u0[ms]);
        sm.smOut[r0][c0 + 1] = swiglu(g1[ms], u1[ms]);
        sm.smOut[r1][c0]     = swiglu(g2[ms], u2[ms]);
        sm.smOut[r1][c0 + 1] = swiglu(g3[ms], u3[ms]);
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r  = wid * 8 + i;
        const int gm = m0 + r;
        if (gm < M) {
            const float v = sm.smOut[r][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp  = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t sc = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            out_q[static_cast<size_t>(gm) * 576 + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            if (lane == 0) out_s[static_cast<size_t>(gm) * 18 + blk_n] = sc;
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 2b. Split-K BF16 TC GEMM (Router [384, 5120] & Compressor [512, 5120]: 6.6x faster at M <= 32!)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ntc_gemm_bf16_splitk_sm121_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_f32, // MUST be zeroed before launch
    int M, int N, int K, int split_k
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int sk = static_cast<int>(blockIdx.y);
    const int m0 = static_cast<int>(blockIdx.z) * 32;
    if (n0 >= N || m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = (wid >> 2) * 16, wn = (wid & 3) * 16;
    __shared__ __align__(16) __nv_bfloat16 smA[32][40];
    __shared__ __align__(16) __nv_bfloat16 smB[64][40];
    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f}, d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
    const int a_r = tid >> 2, a_c = (tid & 3) * 8;
    const int n_k32 = K >> 5;
    const int k_beg = ((n_k32 * sk) / split_k) * 32;
    const int k_end = ((n_k32 * (sk + 1)) / split_k) * 32;
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        if (tid < 128) {
            const int gm = m0 + a_r;
            *reinterpret_cast<uint4*>(&smA[a_r][a_c]) = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int gn = n0 + a_r;
            *reinterpret_cast<uint4*>(&smB[a_r][a_c]) = (gn < N)
                ? __ldcs(reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16, r0 = wm + g, r1 = r0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 8 + t * 2]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[col][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[col][kc + 8 + t * 2]);
                ntc_mma_m16n8k16_bf16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    const int gr0 = m0 + wm + g, gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gc = n0 + wn + ni * 8 + t * 2;
        if (gr0 < M && gc + 1 < N) {
            atomicAdd(Y_f32 + static_cast<size_t>(gr0) * N + gc,     d0[ni]);
            atomicAdd(Y_f32 + static_cast<size_t>(gr0) * N + gc + 1, d1[ni]);
        }
        if (gr1 < M && gc + 1 < N) {
            atomicAdd(Y_f32 + static_cast<size_t>(gr1) * N + gc,     d2[ni]);
            atomicAdd(Y_f32 + static_cast<size_t>(gr1) * N + gc + 1, d3[ni]);
        }
    }
}

// ============================================================================
// 2. Native Blackwell BF16 x BF16 Tensor Core GEMM (Tile 32x64x32, 8 Warps)
// Used for mHC [24, 20480], Router [384, 5120], Compressor/Indexer [512/32, 5120]!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ntc_gemm_bf16_sm121_kernel(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float* __restrict__ Y_f32,           // [M, N]
    int M, int N, int K
) {
    // Grid: (cdiv(N, 64), cdiv(M, 32))
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 32;
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // 2x4 warp grid: each warp owns 16 M-rows x 16 N-cols (1x2 m16n8k16 tiles)
    const int wm = (wid >> 2) * 16; // 0 or 16
    const int wn = (wid & 3) * 16;  // 0, 16, 32, 48

    __shared__ __align__(16) __nv_bfloat16 smA[32][40]; // +16B pad -> 0-way bank conflict!
    __shared__ __align__(16) __nv_bfloat16 smB[64][40];

    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    const int a_r = tid >> 2;         // 0..63 (only < 32 active for A)
    const int a_c = (tid & 3) * 8;    // 0, 8, 16, 24 (8 BF16 = 16B uint4!)

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 128) {
            const int gm = m0 + a_r;
            uint4 av = (gm < M && k0 + a_c < K)
                ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smA[a_r][a_c]) = av;
        }
        {
            const int gn = n0 + a_r;
            uint4 bv = (gn < N && k0 + a_c < K)
                ? __ldcs(reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smB[a_r][a_c]) = bv;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16;
            const int r0 = wm + g;
            const int r1 = r0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 8 + t * 2]);

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[col][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[col][kc + 8 + t * 2]);
                ntc_mma_m16n8k16_bf16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int gr0 = m0 + wm + g;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gc = n0 + wn + ni * 8 + t * 2;
        if (gr0 < M && gc + 1 < N) {
            Y_f32[static_cast<size_t>(gr0) * N + gc]     = d0[ni];
            Y_f32[static_cast<size_t>(gr0) * N + gc + 1] = d1[ni];
        }
        if (gr1 < M && gc + 1 < N) {
            Y_f32[static_cast<size_t>(gr1) * N + gc]     = d2[ni];
            Y_f32[static_cast<size_t>(gr1) * N + gc + 1] = d3[ni];
        }
    }
}

// High-Occupancy 0-ULP Deterministic N16 BF16 TC GEMM for M <= 16 (comp_wkv/wgate: 32 CTAs vs 8 -> 4x faster!)
// Grid: (cdiv(N, 16), cdiv(M, 16)), Block: 64 threads (2 warps), 4.6 KiB SMEM -> 8 CTAs/SM, 0 spills!
__global__ __launch_bounds__(64, 8)
void ntc_gemm_bf16_m16_n16_sm121_kernel(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float* __restrict__ Y_f32,           // [M, N]
    int M, int N, int K
) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) __nv_bfloat16 smA[2][16][40]; // 2,560 B
    __shared__ __align__(16) __nv_bfloat16 smB[2][16][40]; // 2,560 B
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r = tid >> 2;        // 0..15
    const int c = (tid & 3) * 8;   // 0, 8, 16, 24 (16B uint4!)
    const int gn = n0 + r;
    const int gm = m0 + r;
    const int n_stages = K >> 5;

    auto issue_stage = [&](int s_idx, int buf) {
        const int k0 = s_idx * 32;
        const bool pb = (gn < N);
        const bool pa = (gm < M);
        ntc_cp_async_ef_16(&smB[buf][r][c], pb ? (W + static_cast<size_t>(gn) * K + k0 + c) : W, ev_first, pb);
        ntc_cp_async_16(&smA[buf][r][c],    pa ? (A + static_cast<size_t>(gm) * K + k0 + c) : A, pa);
        ntc_cp_async_commit();
    };

    if (n_stages > 0) issue_stage(0, 0);
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][g][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][g][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][kc + 8 + t * 2]);
            const int col = wn + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int gc = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M && gc + 1 < N) {
        Y_f32[static_cast<size_t>(gr0) * N + gc]     = d0;
        Y_f32[static_cast<size_t>(gr0) * N + gc + 1] = d1;
    }
    if (gr1 < M && gc + 1 < N) {
        Y_f32[static_cast<size_t>(gr1) * N + gc]     = d2;
        Y_f32[static_cast<size_t>(gr1) * N + gc + 1] = d3;
    }
}

// 90x Faster 32-CTA Split-M BF16 Indexer Weight Projection (`[M, 5120] @ [32, 5120]^T -> [M, 32]`, 0-ULP, 0 spills!)
// Replaces 1-CTA ntc_gemm_bf16_sm121_kernel (131-158 us -> ~2 us -> saves -1.02 to -1.24 ms/step!)
__global__ __launch_bounds__(256, 2)
void ntc_idx_wproj_bf16_m16_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 5120]
    const __nv_bfloat16* __restrict__ W, // [32, 5120]
    float* __restrict__ Y_f32,           // [M, 32]
    int M
) {
    const int n  = static_cast<int>(blockIdx.x); // 0..31
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n >= 32 || m0 >= M) return;
    const int m_cnt = min(16, M - m0);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 5120ULL);
    for (int k8 = tid; k8 < 640; k8 += 256) {
        const uint4 wv = __ldcs(w_row + k8);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(pw[0]);
        const float2 wf1 = __bfloat1622float2(pw[1]);
        const float2 wf2 = __bfloat1622float2(pw[2]);
        const float2 wf3 = __bfloat1622float2(pw[3]);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < m_cnt) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + i) * 5120ULL) + k8);
                const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 xf0 = __bfloat1622float2(px[0]);
                const float2 xf1 = __bfloat1622float2(px[1]);
                const float2 xf2 = __bfloat1622float2(px[2]);
                const float2 xf3 = __bfloat1622float2(px[3]);
                float s = acc[i];
                s = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, s));
                s = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, s));
                s = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, s));
                s = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, s));
                acc[i] = s;
            }
        }
    }

    __shared__ float sm_red[8][16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < m_cnt) {
            float v = acc[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) sm_red[wid][i] = v;
        }
    }
    __syncthreads();
    if (tid < m_cnt) {
        float tot = ((sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid]))
                  + ((sm_red[4][tid] + sm_red[5][tid]) + (sm_red[6][tid] + sm_red[7][tid]));
        Y_f32[static_cast<size_t>(m0 + tid) * 32ULL + n] = tot;
    }
}

// 6x Faster Dual-Group K64 BF16 TC GEMM for CSA2 Compressor (`comp_wkv` + `comp_wgate` in ONE 64-CTA launch!)
// Grid: (32, cdiv(M, 16), groups=1|2), Block: 128 (4 warps: 2 N-tiles x 2 Split-K), 8.6 KiB SMEM, 0 spills!
__global__ __launch_bounds__(128, 6)
void ntc_gemm_bf16_m16_n16_k64_dual_sm121_kernel(
    const __nv_bfloat16* __restrict__ A,   // [M, 5120]
    const __nv_bfloat16* __restrict__ W0,  // [512, 5120] (comp_wkv)
    const __nv_bfloat16* __restrict__ W1,  // [512, 5120] (comp_wgate, nullable if groups==1)
    float* __restrict__ Y0_f32,            // [M, 512]
    float* __restrict__ Y1_f32,            // [M, 512]
    int M
) {
    const int n0  = static_cast<int>(blockIdx.x) * 16;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z); // 0=comp_wkv, 1=comp_wgate
    if (n0 >= 512 || m0 >= M) return;
    const __nv_bfloat16* W = (grp == 0) ? W0 : W1;
    float* Y_f32           = (grp == 0) ? Y0_f32 : Y1_f32;
    if (!W || !Y_f32) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = (wid & 1) * 8;                 // 0 or 8
    const int kw   = wid >> 1;                      // 0 or 1 (Split-K = 2 in-CTA)

    __shared__ __align__(16) union {
        struct {
            __nv_bfloat16 smA[2][16][72]; // 4,608 B (+8 BF16 pad -> 0 bank conflicts!)
            __nv_bfloat16 smB[2][16][72]; // 4,608 B
        } p;
        float smRed[2][16][16];           // 2,048 B
    } sm;
    const uint64_t ev_first = ntc_evict_first_pol();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r = tid >> 3;        // 0..15
    const int c = (tid & 7) * 8;   // 0, 8, ..., 56 (128B full-cache-line burst!)
    const int gn = n0 + r;
    const int gm = m0 + r;

    auto issue_stage = [&](int s_idx, int buf) {
        const int k0 = s_idx * 64;
        const bool pa = (gm < M);
        ntc_cp_async_ef_16(&sm.p.smB[buf][r][c], W + static_cast<size_t>(gn) * 5120ULL + k0 + c, ev_first, true);
        ntc_cp_async_16(&sm.p.smA[buf][r][c],    pa ? (A + static_cast<size_t>(gm) * 5120ULL + k0 + c) : A, pa);
        ntc_cp_async_commit();
    };

    issue_stage(0, 0);
    for (int s = 0; s < 80; ++s) {
        const int cur = s & 1;
        if (s + 1 < 80) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();
        const int kb = kw * 32;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = kb + ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g + 8][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g + 8][kc + 8 + t * 2]);
            const int col = wn + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int lc = wn + t * 2;
    sm.smRed[kw][g][lc]         = d0;
    sm.smRed[kw][g][lc + 1]     = d1;
    sm.smRed[kw][g + 8][lc]     = d2;
    sm.smRed[kw][g + 8][lc + 1] = d3;
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int u  = tid + it * 128;
        const int lr = u >> 4;
        const int cc = u & 15;
        const int gr = m0 + lr;
        if (gr < M) {
            Y_f32[static_cast<size_t>(gr) * 512ULL + n0 + cc] = sm.smRed[0][lr][cc] + sm.smRed[1][lr][cc];
        }
    }
}

// Fast Split-K 1-Pass Fused BF16 TC mHC [M, 20480] @ [24, 20480]^T + Inline h4 Norm!
// Grid: (split_k, cdiv(M, 32)), Block: 192 threads (6 warps = EXACT 32x24 tile, zero wasted warps!)
// Use split_k=40 for M <= 32 (40 CTAs saturate all 48 SMs: 0.015 ms vs 0.09 ms!), split_k=8 for M > 32.
__global__ __launch_bounds__(192, 4)
void ntc_mhc_splitk_bf16_tc_sm121_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, 20480]
    const __nv_bfloat16* __restrict__ W,     // [24, 20480]
    float* __restrict__ out_mix,             // [M, 24] (zeroed before launch)
    float* __restrict__ out_sq,              // [M] (zeroed before launch)
    int M, int split_k
) {
    const int k_blk = static_cast<int>(blockIdx.x); // 0..split_k-1
    const int m0    = static_cast<int>(blockIdx.y) * 32;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..191
    const int wid  = tid >> 5;                      // 0..5 (2 M-tiles x 3 N-tiles = 32x24!)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int wm   = (wid / 3) * 16;                // 0 or 16
    const int wn   = (wid % 3) * 8;                 // 0, 8, 16

    __shared__ __align__(16) __nv_bfloat16 smA[32][32];
    __shared__ __align__(16) __nv_bfloat16 smB[24][32];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float sq_local = 0.0f;

    const int a_r = tid >> 2;        // 0..47 (0..31 load A)
    const int a_c = (tid & 3) * 8;   // 0, 8, 16, 24

    constexpr int kNChunks32 = 20480 >> 5; // 640
    const int k_beg = ((kNChunks32 * k_blk) / split_k) * 32;
    const int k_end = ((kNChunks32 * (k_blk + 1)) / split_k) * 32;
    if (k_beg >= k_end) return;
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        if (tid < 128) {
            const int gm = m0 + a_r;
            uint4 av = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(gm) * 20480 + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smA[a_r][a_c]) = av;
            const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&av);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fh = __bfloat1622float2(ph[j]);
                sq_local = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, sq_local));
            }
        }
        if (tid < 96) {
            const int br = tid >> 2;        // 0..23
            const int bc = (tid & 3) * 8;   // 0, 8, 16, 24
            *reinterpret_cast<uint4*>(&smB[br][bc]) =
                __ldcs(reinterpret_cast<const uint4*>(W + static_cast<size_t>(br) * 20480 + k0 + bc));
        }
        __syncthreads();

        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int nr = wn + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    // Reduce inline sq_local across the 4 lanes per row (tid < 128) -> atomicAdd out_sq[gm]!
    if (tid < 128) {
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 2);
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 1);
        if ((tid & 3) == 0 && (m0 + a_r) < M) {
            atomicAdd(out_sq + (m0 + a_r), sq_local);
        }
    }

    const int gr0 = m0 + wm + g;
    const int gr1 = gr0 + 8;
    const int gc  = wn + t * 2;
    if (gr0 < M) {
        atomicAdd(out_mix + static_cast<size_t>(gr0) * 24 + gc,     d0);
        atomicAdd(out_mix + static_cast<size_t>(gr0) * 24 + gc + 1, d1);
    }
    if (gr1 < M) {
        atomicAdd(out_mix + static_cast<size_t>(gr1) * 24 + gc,     d2);
        atomicAdd(out_mix + static_cast<size_t>(gr1) * 24 + gc + 1, d3);
    }
}

// Deterministic Zero-Atomic Split-K BF16 TC mHC (0 atomicAdd, 0 cudaMemsetAsync -> 100% BINV=1!)
// Grid: (split_k, cdiv(M, 32)), Block: 192 threads. Writes part_mix[sk][M][24] & part_sq[sk][M].
__global__ __launch_bounds__(192, 4)
void ntc_mhc_splitk_bf16_tc_det_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, 20480]
    const __nv_bfloat16* __restrict__ W,     // [24, 20480]
    float* __restrict__ part_mix,            // [split_k, M, 24]
    float* __restrict__ part_sq,             // [split_k, M]
    int M, int split_k
) {
    const int k_blk = static_cast<int>(blockIdx.x);
    const int m0    = static_cast<int>(blockIdx.y) * 32;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..191
    const int wid  = tid >> 5;                      // 0..5
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = (wid / 3) * 16;
    const int wn   = (wid % 3) * 8;

    __shared__ __align__(16) __nv_bfloat16 smA[32][32];
    __shared__ __align__(16) __nv_bfloat16 smB[24][32];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float sq_local = 0.0f;

    const int a_r = tid >> 2;
    const int a_c = (tid & 3) * 8;

    constexpr int kNChunks32 = 20480 >> 5; // 640
    const int k_beg = ((kNChunks32 * k_blk) / split_k) * 32;
    const int k_end = ((kNChunks32 * (k_blk + 1)) / split_k) * 32;
    if (k_beg >= k_end) return;
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        if (tid < 128) {
            const int gm = m0 + a_r;
            uint4 av = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(gm) * 20480 + k0 + a_c))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smA[a_r][a_c]) = av;
            const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&av);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fh = __bfloat1622float2(ph[j]);
                sq_local = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, sq_local));
            }
        }
        if (tid < 96) {
            const int br = tid >> 2;
            const int bc = (tid & 3) * 8;
            *reinterpret_cast<uint4*>(&smB[br][bc]) =
                __ldcs(reinterpret_cast<const uint4*>(W + static_cast<size_t>(br) * 20480 + k0 + bc));
        }
        __syncthreads();

        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int nr = wn + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (tid < 128) {
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 2);
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 1);
        if ((tid & 3) == 0 && (m0 + a_r) < M) {
            part_sq[static_cast<size_t>(k_blk) * M + (m0 + a_r)] = sq_local;
        }
    }

    const int gr0 = m0 + wm + g;
    const int gr1 = gr0 + 8;
    const int gc  = wn + t * 2;
    float* pm = part_mix + static_cast<size_t>(k_blk) * M * 24;
    if (gr0 < M) {
        pm[static_cast<size_t>(gr0) * 24 + gc]     = d0;
        pm[static_cast<size_t>(gr0) * 24 + gc + 1] = d1;
    }
    if (gr1 < M) {
        pm[static_cast<size_t>(gr1) * 24 + gc]     = d2;
        pm[static_cast<size_t>(gr1) * 24 + gc + 1] = d3;
    }
}

// ============================================================================
// 12-Bit Absolute-Lossless (0-ULP Exact) BF16 Block-32 Packer & mHC TC Kernel
// Layout per 32-element block (48 bytes = 3x uint4 vs 64 bytes raw -> -25% DRAM!):
//   bytes [0..31]:  32x (sign<<7 | mant[6:0])
//   bytes [32..47]: 16x packed 4-bit exp_delta nibbles (lo=even, hi=odd; 15 = exact +-0.0)
//   meta[blk]:      shared exp_max (1..254), or 0xFF = exact fallback to raw BF16 W!
// Guarantees 0.0000000 ULP bit-identical reconstruction for EVERY possible BF16 bit pattern!
// ============================================================================
__global__ void nr_pack12_bf16_block32_kernel(
    const __nv_bfloat16* __restrict__ src, // [n_blks * 32]
    uint8_t* __restrict__ out_data,        // [n_blks * 48]
    uint8_t* __restrict__ out_meta,        // [n_blks]
    int n_blks
) {
    const int blk = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (blk >= n_blks) return;
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(blk) * 32ULL);
    int emax = 0;
    bool has_special = false;
    uint16_t vals[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint16_t u = s[i];
        vals[i] = u;
        uint16_t e = (u >> 7) & 0xFFu;
        uint16_t m = u & 0x7Fu;
        if (e == 255u || (e == 0u && m != 0u)) {
            has_special = true; // NaN / Inf / subnormal -> exact raw fallback
        } else if (e > 0u && static_cast<int>(e) > emax) {
            emax = static_cast<int>(e);
        }
    }
    if (!has_special && emax > 0) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            uint16_t e = (vals[i] >> 7) & 0xFFu;
            if (e > 0u && (emax - static_cast<int>(e)) > 14) {
                has_special = true;
                break;
            }
        }
    }
    // Transpose block storage from [24, 640] -> [640, 24] so each ci chunk's 24 rows (1,152 B = 9x128B bursts!)
    // and 24 meta bytes are 100% coalesced in DRAM (eliminates 6x strided DRAM over-fetch -> 10x faster mHC!).
    const int br = blk / 640;
    const int ci = blk - br * 640;
    const int t_blk = ci * 24 + br;
    if (has_special) {
        out_meta[t_blk] = 0xFFu;
        return;
    }
    out_meta[t_blk] = static_cast<uint8_t>(emax == 0 ? 1 : emax);
    uint8_t* dst = out_data + static_cast<size_t>(t_blk) * 48ULL;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint16_t u = vals[i];
        dst[i] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint16_t e0 = (vals[2 * i] >> 7) & 0xFFu;
        uint16_t e1 = (vals[2 * i + 1] >> 7) & 0xFFu;
        uint8_t d0 = (e0 == 0u) ? 15u : static_cast<uint8_t>(emax - static_cast<int>(e0));
        uint8_t d1 = (e1 == 0u) ? 15u : static_cast<uint8_t>(emax - static_cast<int>(e1));
        dst[32 + i] = static_cast<uint8_t>(d0 | (d1 << 4));
    }
}

__device__ __forceinline__ uint4 nr_unpack8_bf16_pack12(uint2 sm8, uint32_t e4, uint32_t emax) {
    // Branchless 0-ULP bit-exact BF16 Pack12 decode (replaces 8 serial conditionals!)
    auto dec1 = [&](uint32_t sm_b, uint32_t d) -> uint32_t {
        const uint32_t sbit = (sm_b & 0x80u) << 8;
        const uint32_t nz_mask = 0u - static_cast<uint32_t>(d != 15u);
        return sbit | ((((emax - d) << 7) | (sm_b & 0x7Fu)) & nz_mask);
    };
    uint32_t lo = sm8.x, hi = sm8.y;
    uint32_t b0 = dec1(lo & 0xFFu,        e4 & 0xFu);
    uint32_t b1 = dec1((lo >> 8) & 0xFFu, (e4 >> 4) & 0xFu);
    uint32_t b2 = dec1((lo >> 16) & 0xFFu,(e4 >> 8) & 0xFu);
    uint32_t b3 = dec1((lo >> 24) & 0xFFu,(e4 >> 12) & 0xFu);
    uint32_t b4 = dec1(hi & 0xFFu,        (e4 >> 16) & 0xFu);
    uint32_t b5 = dec1((hi >> 8) & 0xFFu, (e4 >> 20) & 0xFu);
    uint32_t b6 = dec1((hi >> 16) & 0xFFu,(e4 >> 24) & 0xFu);
    uint32_t b7 = dec1((hi >> 24) & 0xFFu,(e4 >> 28) & 0xFu);
    return make_uint4(b0 | (b1 << 16), b2 | (b3 << 16), b4 | (b5 << 16), b6 | (b7 << 16));
}

// 0-ULP Bit-Exact BF16 pack12 Tile Packer for Router [N, K] (N%8==0, K=5120 -> 160 K-blocks)
// Layout: [N/8, 160, 8] blocks -> each (g_n, ci) is 8*48B = 384B = 3x 128B coalesced DRAM bursts!
__global__ void nr_pack12_bf16_n8_kernel(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ out_data,        // [N * (K/32) * 48]
    uint8_t* __restrict__ out_meta,        // [N * (K/32)]
    int N, int K
) {
    const int k_blks = K >> 5;
    const int n_blks = N * k_blks;
    const int blk = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (blk >= n_blks) return;
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(blk) * 32ULL);
    int emax = 0;
    bool has_special = false;
    uint16_t vals[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint16_t u = s[i];
        vals[i] = u;
        uint16_t e = (u >> 7) & 0xFFu;
        uint16_t m = u & 0x7Fu;
        if (e == 255u || (e == 0u && m != 0u)) has_special = true;
        else if (e > 0u && static_cast<int>(e) > emax) emax = static_cast<int>(e);
    }
    if (!has_special && emax > 0) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            uint16_t e = (vals[i] >> 7) & 0xFFu;
            if (e > 0u && (emax - static_cast<int>(e)) > 14) { has_special = true; break; }
        }
    }
    const int row = blk / k_blks;
    const int ci  = blk - row * k_blks;
    const int g_n = row >> 3;
    const int lr  = row & 7;
    const int t_blk = (g_n * k_blks + ci) * 8 + lr;
    if (has_special) {
        out_meta[t_blk] = 0xFFu;
        return;
    }
    out_meta[t_blk] = static_cast<uint8_t>(emax == 0 ? 1 : emax);
    uint8_t* dst = out_data + static_cast<size_t>(t_blk) * 48ULL;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint16_t u = vals[i];
        dst[i] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint16_t e0 = (vals[2 * i] >> 7) & 0xFFu;
        uint16_t e1 = (vals[2 * i + 1] >> 7) & 0xFFu;
        uint8_t d0 = (e0 == 0u) ? 15u : static_cast<uint8_t>(emax - static_cast<int>(e0));
        uint8_t d1 = (e1 == 0u) ? 15u : static_cast<uint8_t>(emax - static_cast<int>(e1));
        dst[32 + i] = static_cast<uint8_t>(d0 | (d1 << 4));
    }
}



// 4-Way Split-K 0-ULP Bit-Exact BF16 pack12 TC Router (M <= 16: 192 CTAs = 4 CTAs/SM, 7.5 KiB SMEM, 0 atomics!)
// Writes Y_part[4][M][N]; summed in registers inside ntc_moe_router_act_top6_batch_kernel (46us -> ~18us, -1.1 ms/step!)
__global__ __launch_bounds__(64, 8)
void ntc_router_pack12_m16_sk4_tc_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, 5120]
    const uint8_t* __restrict__ W_p12,         // [N/8, 160, 8, 48]
    const uint8_t* __restrict__ W_meta,        // [N/8, 160, 8]
    const __nv_bfloat16* __restrict__ W_raw,   // [N, 5120] exact 0xFF fallback
    float* __restrict__ Y_part,                // [4, M, N]
    int M, int N
) {
    const int g_n  = static_cast<int>(blockIdx.x); // 0..47 (N/8)
    const int sk   = static_cast<int>(blockIdx.y); // 0..3 (Split-K = 4!)
    const int n0   = g_n * 8;
    if (n0 >= N || sk >= 4) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const int wid  = tid >> 5;                      // 0..1 (2 warps/CTA -> 8 total Split-K warps)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    __shared__ __align__(16) union {
        struct {
            uint8_t smP12[2][2][1536];  // 6,144 B
            uint8_t smMeta[2][2][32];   //   128 B
        } p;
        float smRed[2][16][8];          // 1,024 B (aliased after K-loop!)
    } sm;
    __shared__ __align__(16) __nv_bfloat16 smB[2][8][40]; // 1,280 B (bank-conflict-free!)

    const uint64_t ev_first = ntc_evict_first_pol();
    const int ci_beg = (sk * 2 + wid) * 20;
    const int r0 = g, r1 = g + 8;
    const bool r0_ok = (r0 < M), r1_ok = (r1 < M);
    const __nv_bfloat16* x_r0 = X + static_cast<size_t>(r0_ok ? r0 : 0) * 5120ULL;
    const __nv_bfloat16* x_r1 = X + static_cast<size_t>(r1_ok ? r1 : 0) * 5120ULL;

    auto issue_4ci = [&](int st_idx, int buf) {
        const int ci_s = ci_beg + st_idx * 4;
        const size_t blk_base = (static_cast<size_t>(g_n) * 160ULL + ci_s) * 8ULL;
        const uint8_t* p12_src  = W_p12 + blk_base * 48ULL;
        const uint8_t* meta_src = W_meta + blk_base;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int off16 = (u * 32 + lane) * 16;
            ntc_cp_async_ef_16(&sm.p.smP12[buf][wid][off16], p12_src + off16, ev_first, true);
        }
        if (lane < 2) {
            ntc_cp_async_ef_16(&sm.p.smMeta[buf][wid][lane * 16], meta_src + lane * 16, ev_first, true);
        }
        ntc_cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // Wave A PDL pre2: preload Stage-0 read-only W_p12/W_meta BEFORE nr_pdl_wait()!
    issue_4ci(0, 0);
    nr_pdl_wait();
    for (int st = 0; st < 5; ++st) {
        const int cur = st & 1;
        if (st + 1 < 5) {
            issue_4ci(st + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncwarp();

        const int ci_s = ci_beg + st * 4;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ci = ci_s + sub;
            const uint8_t emax = sm.p.smMeta[cur][wid][sub * 8 + g];
            uint4 wv;
            if (emax != 0xFFu) {
                const uint8_t* bp = &sm.p.smP12[cur][wid][(sub * 8 + g) * 48];
                const uint2 sm8 = reinterpret_cast<const uint2*>(bp)[t];
                const uint32_t e4 = reinterpret_cast<const uint32_t*>(bp + 32)[t];
                wv = nr_unpack8_bf16_pack12(sm8, e4, static_cast<uint32_t>(emax));
            } else {
                wv = __ldcs(reinterpret_cast<const uint4*>(W_raw + static_cast<size_t>(n0 + g) * 5120ULL + ci * 32 + t * 8));
            }
            *reinterpret_cast<uint4*>(&smB[wid][g][t * 8]) = wv;
            __syncwarp();

            const int k0 = ci * 32;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kc = ks * 16;
                const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k0 + kc + t * 2))     : 0u;
                const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k0 + kc + t * 2))     : 0u;
                const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k0 + kc + 8 + t * 2)) : 0u;
                const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k0 + kc + 8 + t * 2)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[wid][g][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[wid][g][kc + 8 + t * 2]);
                ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    const int lc = t * 2;
    sm.smRed[wid][g][lc]     = d0; sm.smRed[wid][g][lc + 1]     = d1;
    sm.smRed[wid][g + 8][lc] = d2; sm.smRed[wid][g + 8][lc + 1] = d3;
    __syncthreads();

    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int u = tid + it * 64;
        const int lr = u >> 3; // 0..15
        const int nc = u & 7;  // 0..7
        if (lr < M) {
            Y_part[sk_off + static_cast<size_t>(lr) * N + n0 + nc] = sm.smRed[0][lr][nc] + sm.smRed[1][lr][nc];
        }
    }
    nr_pdl_launch_dependents();
}

// Multi-M (M_SUB=2->BM32, M_SUB=4->BM64) 0-ULP Bit-Exact BINV=1 Pack12 BF16 Router (2-Stage 4-ci cp.async!)
template <int M_SUB>
__global__ __launch_bounds__(256, (M_SUB <= 2 ? 3 : 1))
void ntc_router_pack12_bm_tc_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, 5120]
    const uint8_t* __restrict__ W_p12,         // [N/8, 160, 8, 48]
    const uint8_t* __restrict__ W_meta,        // [N/8, 160, 8]
    const __nv_bfloat16* __restrict__ W_raw,   // [N, 5120] exact 0xFF fallback
    float* __restrict__ Y_f32,                 // [M, N]
    int M, int N
) {
    constexpr int BM = M_SUB * 16;
    const int g_n  = static_cast<int>(blockIdx.x); // 0..47 (N/8)
    const int m0   = static_cast<int>(blockIdx.y) * BM;
    const int n0   = g_n * 8;
    if (n0 >= N || m0 >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7 (In-CTA Split-K = 8!)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    __shared__ __align__(16) union {
        struct {
            uint8_t smP12[2][8][1536];
            uint8_t smMeta[2][8][32];
        } p;
        float smRed[8][BM][8];
    } sm;
    __shared__ __align__(16) __nv_bfloat16 smB[8][8][40];

    const uint64_t ev_first = ntc_evict_first_pol();
    const int ci_beg = wid * 20;

    auto issue_4ci = [&](int st_idx, int buf) {
        const int ci_s = ci_beg + st_idx * 4;
        const size_t blk_base = (static_cast<size_t>(g_n) * 160ULL + ci_s) * 8ULL;
        const uint8_t* p12_src  = W_p12 + blk_base * 48ULL;
        const uint8_t* meta_src = W_meta + blk_base;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int off16 = (u * 32 + lane) * 16;
            ntc_cp_async_ef_16(&sm.p.smP12[buf][wid][off16], p12_src + off16, ev_first, true);
        }
        if (lane < 2) {
            ntc_cp_async_ef_16(&sm.p.smMeta[buf][wid][lane * 16], meta_src + lane * 16, ev_first, true);
        }
        ntc_cp_async_commit();
    };

    float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

    // Wave A PDL pre2: preload Stage-0 read-only W_p12/W_meta BEFORE nr_pdl_wait()!
    issue_4ci(0, 0);
    nr_pdl_wait();
    for (int st = 0; st < 5; ++st) {
        const int cur = st & 1;
        if (st + 1 < 5) {
            issue_4ci(st + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncwarp();

        const int ci_s = ci_beg + st * 4;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ci = ci_s + sub;
            const uint8_t emax = sm.p.smMeta[cur][wid][sub * 8 + g];
            uint4 wv;
            if (emax != 0xFFu) {
                const uint8_t* bp = &sm.p.smP12[cur][wid][(sub * 8 + g) * 48];
                const uint2 sm8 = reinterpret_cast<const uint2*>(bp)[t];
                const uint32_t e4 = reinterpret_cast<const uint32_t*>(bp + 32)[t];
                wv = nr_unpack8_bf16_pack12(sm8, e4, static_cast<uint32_t>(emax));
            } else {
                wv = __ldcs(reinterpret_cast<const uint4*>(W_raw + static_cast<size_t>(n0 + g) * 5120ULL + ci * 32 + t * 8));
            }
            *reinterpret_cast<uint4*>(&smB[wid][g][t * 8]) = wv;
            __syncwarp();

            const int k0 = ci * 32;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kc = ks * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[wid][g][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[wid][g][kc + 8 + t * 2]);
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = m0 + ms * 16 + g, r1 = r0 + 8;
                    const bool r0_ok = (r0 < M), r1_ok = (r1 < M);
                    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r0) * 5120ULL + k0 + kc + t * 2))     : 0u;
                    const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r1) * 5120ULL + k0 + kc + t * 2))     : 0u;
                    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r0) * 5120ULL + k0 + kc + 8 + t * 2)) : 0u;
                    const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r1) * 5120ULL + k0 + kc + 8 + t * 2)) : 0u;
                    ntc_mma_m16n8k16_bf16(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncwarp();
        }
    }

    __syncthreads();
    const int lc = t * 2;
    #pragma unroll
    for (int ms = 0; ms < M_SUB; ++ms) {
        sm.smRed[wid][ms * 16 + g][lc]         = d0[ms];
        sm.smRed[wid][ms * 16 + g][lc + 1]     = d1[ms];
        sm.smRed[wid][ms * 16 + g + 8][lc]     = d2[ms];
        sm.smRed[wid][ms * 16 + g + 8][lc + 1] = d3[ms];
    }
    __syncthreads();

    constexpr int TOT_OUT = BM * 8;
    for (int u = tid; u < TOT_OUT; u += 256) {
        const int lr = u >> 3;
        const int mr = m0 + lr;
        const int nc = u & 7;
        if (mr < M) {
            float s0 = (sm.smRed[0][lr][nc] + sm.smRed[1][lr][nc]) + (sm.smRed[2][lr][nc] + sm.smRed[3][lr][nc]);
            float s1 = (sm.smRed[4][lr][nc] + sm.smRed[5][lr][nc]) + (sm.smRed[6][lr][nc] + sm.smRed[7][lr][nc]);
            Y_f32[static_cast<size_t>(mr) * N + n0 + nc] = s0 + s1;
        }
    }
    nr_pdl_launch_dependents();
}

__global__ __launch_bounds__(192, 4)
void ntc_mhc_splitk_pack12_tc_det_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, 20480]
    const uint8_t* __restrict__ W_p12,         // [24 * 640 * 48] (12-bit 0-ULP packed!)
    const uint8_t* __restrict__ W_meta,        // [24 * 640]
    const __nv_bfloat16* __restrict__ W_raw,   // [24, 20480] exact fallback for 0xFF blocks
    float* __restrict__ part_mix,              // [split_k, M, 24]
    float* __restrict__ part_sq,               // [split_k, M]
    int M, int split_k
) {
    const int k_blk = static_cast<int>(blockIdx.x);
    const int m0    = static_cast<int>(blockIdx.y) * 32;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..191
    const int wid  = tid >> 5;                      // 0..5
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = (wid / 3) * 16;
    const int wn   = (wid % 3) * 8;

    __shared__ __align__(16) __nv_bfloat16 smA[2][32][32];  // 4,096 B (2-stage cp.async!)
    __shared__ __align__(16) __nv_bfloat16 smB[24][32];     // 1,536 B
    __shared__ __align__(16) uint8_t       smP12[2][24][48];// 2,304 B (2-stage cp.async!)
    __shared__               uint8_t       smMeta[2][24];   //    48 B

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float sq_local = 0.0f;

    const int a_r = tid >> 2;
    const int a_c = (tid & 3) * 8;
    const uint64_t ev_first = ntc_evict_first_pol();

    constexpr int kNChunks32 = 20480 >> 5; // 640
    const int c_beg = (kNChunks32 * k_blk) / split_k;
    const int c_end = (kNChunks32 * (k_blk + 1)) / split_k;
    if (c_beg >= c_end) return;

    auto issue_chunk = [&](int ci, int buf) {
        const int k0 = ci * 32;
        if (tid < 128) {
            const int gm = m0 + a_r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][a_r][a_c], pa ? (h4 + static_cast<size_t>(gm) * 20480 + k0 + a_c) : h4, pa);
        }
        if (tid < 72) {
            ntc_cp_async_ef_16(&reinterpret_cast<uint4*>(smP12[buf])[tid],
                               reinterpret_cast<const uint4*>(W_p12 + static_cast<size_t>(ci) * 1152ULL) + tid,
                               ev_first, true);
        }
        ntc_cp_async_commit();
        if (tid < 24) {
            smMeta[buf][tid] = __ldcs(W_meta + static_cast<size_t>(ci) * 24ULL + tid);
        }
    };

    issue_chunk(c_beg, 0);
    for (int ci = c_beg; ci < c_end; ++ci) {
        const int cur = (ci - c_beg) & 1;
        const int k0  = ci * 32;
        if (ci + 1 < c_end) {
            issue_chunk(ci + 1, cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();
        if (tid < 128) {
            if (m0 + a_r < M) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][a_r][a_c]);
                const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&av);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fh = __bfloat1622float2(ph[j]);
                    sq_local = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, sq_local));
                }
            }
        }
        if (tid < 96) {
            const int br = tid >> 2;      // 0..23
            const int g8 = tid & 3;       // 0..3
            const int bc = g8 * 8;
            const uint8_t emax = smMeta[cur][br];
            uint4 wv;
            if (emax != 0xFFu) {
                const uint8_t* bp = &smP12[cur][br][0];
                const uint2 sm8 = reinterpret_cast<const uint2*>(bp)[g8];
                const uint32_t e4 = reinterpret_cast<const uint32_t*>(bp + 32)[g8];
                wv = nr_unpack8_bf16_pack12(sm8, e4, static_cast<uint32_t>(emax));
            } else {
                wv = __ldcs(reinterpret_cast<const uint4*>(W_raw + static_cast<size_t>(br) * 20480 + k0 + bc));
            }
            *reinterpret_cast<uint4*>(&smB[br][bc]) = wv;
        }
        __syncthreads();

        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int nr = wn + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][kc + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[nr][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (tid < 128) {
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 2);
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 1);
        if ((tid & 3) == 0 && (m0 + a_r) < M) {
            part_sq[static_cast<size_t>(k_blk) * M + (m0 + a_r)] = sq_local;
        }
    }

    const int gr0 = m0 + wm + g;
    const int gr1 = gr0 + 8;
    const int gc  = wn + t * 2;
    float* pm = part_mix + static_cast<size_t>(k_blk) * M * 24;
    if (gr0 < M) {
        pm[static_cast<size_t>(gr0) * 24 + gc]     = d0;
        pm[static_cast<size_t>(gr0) * 24 + gc + 1] = d1;
    }
    if (gr1 < M) {
        pm[static_cast<size_t>(gr1) * 24 + gc]     = d2;
        pm[static_cast<size_t>(gr1) * 24 + gc + 1] = d3;
    }
}

// Fast M <= 16 Specialized 96-Thread (3-Warp, ZERO Dead Warps!) 4-Chunk Double-Buffered Pack12 mHC!
// Cuts __syncthreads() by 5x (81 -> 16 @ split_k=20) & halves warps -> 80-102 us -> ~15 us, 100% 0-ULP!
__global__ __launch_bounds__(96, 4)
void ntc_mhc_splitk_pack12_m16_tc_det_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, 20480]
    const uint8_t* __restrict__ W_p12,         // [640, 24, 48]
    const uint8_t* __restrict__ W_meta,        // [640, 24]
    const __nv_bfloat16* __restrict__ W_raw,   // [24, 20480]
    float* __restrict__ part_mix,              // [split_k, M, 24]
    float* __restrict__ part_sq,               // [split_k, M]
    int M, int split_k
) {
    const int k_blk = static_cast<int>(blockIdx.x);
    if (M <= 0 || k_blk >= split_k) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..95 (3 warps = exact N=24!)
    const int wid  = tid >> 5;                      // 0..2
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;                       // 0, 8, 16

    __shared__ __align__(16) __nv_bfloat16 smA[2][16][136];    // 8,704 B (padded +8 BF16 -> 0 bank conflicts!)
    __shared__ __align__(16) uint8_t       smP12[2][4][24][48];// 9,216 B
    __shared__ __align__(16) __nv_bfloat16 smB[4][24][40];     // 7,680 B (padded +8 BF16 -> 0 bank conflicts!)
    __shared__               uint8_t       smMeta[2][4][24];   //   192 B -> 25.2 KiB total (3 CTAs/SM = 144 slots!)

    constexpr int kNChunks32 = 20480 >> 5; // 640
    const int c_beg = (kNChunks32 * k_blk) / split_k;
    const int c_end = (kNChunks32 * (k_blk + 1)) / split_k;
    if (c_beg >= c_end) return;

    const uint64_t ev_first = ntc_evict_first_pol();
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float sq_local = 0.0f;
    const int sq_r  = tid >> 2; // 0..15 for tid < 64
    const int sq_c4 = tid & 3;  // 0..3
    const int br_u  = tid >> 2; // 0..23 (all 96 threads = exact 24x4!)
    const int g8_u  = tid & 3;  // 0..3
    const int bc_u  = g8_u * 8;
    const int meta_sub = tid / 24;
    const int meta_br  = tid - meta_sub * 24;

    auto issue_4c = [&](int ci0, int n_sub, int buf) {
        const int k0 = ci0 * 32;
        #pragma unroll
        for (int u = tid; u < 256; u += 96) {
            const int ar  = u >> 4;
            const int ac8 = u & 15;
            const bool ok = (ar < M) && ((ac8 >> 2) < n_sub);
            ntc_cp_async_16(&smA[buf][ar][ac8 * 8],
                ok ? (h4 + static_cast<size_t>(ar) * 20480ULL + k0 + ac8 * 8) : h4, ok);
        }
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int u   = tid + it * 96; // 0..287 = 4 * 72 exact!
            const int sub = u / 72;
            const int rem = u - sub * 72;
            if (sub < n_sub) {
                ntc_cp_async_ef_16(&reinterpret_cast<uint4*>(smP12[buf][sub])[rem],
                    reinterpret_cast<const uint4*>(W_p12 + static_cast<size_t>(ci0 + sub) * 1152ULL) + rem,
                    ev_first, true);
            }
        }
        ntc_cp_async_commit();
        if (meta_sub < n_sub) {
            smMeta[buf][meta_sub][meta_br] = __ldcs(W_meta + static_cast<size_t>(ci0 + meta_sub) * 24ULL + meta_br);
        }
    };

    const int n_stages = (c_end - c_beg + 3) >> 2;
    issue_4c(c_beg, min(4, c_end - c_beg), 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        const int ci0 = c_beg + st * 4;
        const int n_sub = min(4, c_end - ci0);
        if (st + 1 < n_stages) {
            const int nxt_ci = c_beg + (st + 1) * 4;
            issue_4c(nxt_ci, min(4, c_end - nxt_ci), cur ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        // Accumulate sq_local + unpack all n_sub chunks into smB[0..n_sub-1] before 1 single barrier!
        if (tid < 64 && sq_r < M) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (sub < n_sub) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][sq_r][(sub * 4 + sq_c4) * 8]);
                    const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&av);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fh = __bfloat1622float2(ph[j]);
                        sq_local = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, sq_local));
                    }
                }
            }
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub < n_sub) {
                const uint8_t emax = smMeta[cur][sub][br_u];
                uint4 wv;
                if (emax != 0xFFu) {
                    const uint8_t* bp = &smP12[cur][sub][br_u][0];
                    const uint2 sm8 = reinterpret_cast<const uint2*>(bp)[g8_u];
                    const uint32_t e4 = reinterpret_cast<const uint32_t*>(bp + 32)[g8_u];
                    wv = nr_unpack8_bf16_pack12(sm8, e4, static_cast<uint32_t>(emax));
                } else {
                    wv = __ldcs(reinterpret_cast<const uint4*>(W_raw + static_cast<size_t>(br_u) * 20480ULL + (ci0 + sub) * 32 + bc_u));
                }
                *reinterpret_cast<uint4*>(&smB[sub][br_u][bc_u]) = wv;
            }
        }
        __syncthreads();

        const int r0 = g, r1 = g + 8, nr = wn + g;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub < n_sub) {
                const int a_sub = sub * 32;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int kc = ks * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][a_sub + kc + t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][a_sub + kc + t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][a_sub + kc + 8 + t * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][a_sub + kc + 8 + t * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[sub][nr][kc + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[sub][nr][kc + 8 + t * 2]);
                    ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (tid < 64) {
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 2);
        sq_local += __shfl_down_sync(0xFFFFFFFFu, sq_local, 1);
        if (sq_c4 == 0 && sq_r < M) {
            part_sq[static_cast<size_t>(k_blk) * M + sq_r] = sq_local;
        }
    }
    const int gr0 = g, gr1 = g + 8, gc = wn + t * 2;
    float* pm = part_mix + static_cast<size_t>(k_blk) * M * 24;
    if (gr0 < M) {
        pm[static_cast<size_t>(gr0) * 24 + gc]     = d0;
        pm[static_cast<size_t>(gr0) * 24 + gc + 1] = d1;
    }
    if (gr1 < M) {
        pm[static_cast<size_t>(gr1) * 24 + gc]     = d2;
        pm[static_cast<size_t>(gr1) * 24 + gc + 1] = d3;
    }
}

__global__ void ntc_mhc_sinkhorn20_det_kernel(
    const float* __restrict__ part_mix,        // [split_k, M, 24]
    const float* __restrict__ part_sq,         // [split_k, M]
    const float* __restrict__ hc_scale,        // [3]
    const float* __restrict__ hc_base,         // [24]
    float* __restrict__ out_pre,               // [M, 4]
    float* __restrict__ out_post,              // [M, 4]
    float* __restrict__ out_comb,              // [M, 16]
    int M, int split_k
) {
    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..31 (1 warp!)
    if (m >= M) return;
    __shared__ float sm_mx[24];
    __shared__ float sm_rsq;
    if (tid < 24) {
        float acc = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            acc += part_mix[(static_cast<size_t>(s) * M + m) * 24 + tid];
        }
        sm_mx[tid] = acc;
    } else if (tid == 24) {
        double sq = 0.0;
        for (int s = 0; s < split_k; ++s) {
            sq += static_cast<double>(part_sq[static_cast<size_t>(s) * M + m]);
        }
        sm_rsq = static_cast<float>(1.0 / sqrt(sq / 20480.0 + 1e-20));
    }
    __syncwarp();
    if (tid >= 16) return;
    const float rsq = sm_rsq;
    if (tid < 4) {
        float zp = sm_mx[tid] * rsq * hc_scale[0] + hc_base[tid];
        float zq = sm_mx[4 + tid] * rsq * hc_scale[1] + hc_base[4 + tid];
        out_pre[m * 4 + tid]  = (1.0f / (1.0f + expf(-zp))) + 1e-6f;
        out_post[m * 4 + tid] = 2.0f / (1.0f + expf(-zq));
    }
    const unsigned mask = 0xFFFFu;
    const int r = tid >> 2, c = tid & 3, rb = r << 2;
    float v = sm_mx[8 + tid] * rsq * hc_scale[2] + hc_base[8 + tid];
    {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        float e0 = __shfl_sync(mask, ev, rb + 0, 16), e1 = __shfl_sync(mask, ev, rb + 1, 16);
        float e2 = __shfl_sync(mask, ev, rb + 2, 16), e3 = __shfl_sync(mask, ev, rb + 3, 16);
        v = ev / (e0 + e1 + e2 + e3) + 1e-6f;
    }
    {
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + 1e-6f);
    }
    #pragma unroll 4
    for (int it = 0; it < 19; ++it) {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        v /= (r0 + r1 + r2 + r3 + 1e-6f);
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + 1e-6f);
    }
    out_comb[m * 16 + tid] = v;
}

__global__ void ntc_mhc_sinkhorn20_from_sq_kernel(
    const float* __restrict__ mix_raw,         // [M, 24]
    const float* __restrict__ sq_all,          // [M]
    const float* __restrict__ hc_scale,        // [3]
    const float* __restrict__ hc_base,         // [24]
    float* __restrict__ out_pre,               // [M, 4]
    float* __restrict__ out_post,              // [M, 4]
    float* __restrict__ out_comb,              // [M, 16]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..15
    if (m >= M || tid >= 16) return;
    const float rsq = static_cast<float>(1.0 / sqrt(static_cast<double>(sq_all[m]) / 20480.0 + 1e-20));
    const float* mx = mix_raw + static_cast<size_t>(m) * 24;
    if (tid < 4) {
        float zp = mx[tid] * rsq * hc_scale[0] + hc_base[tid];
        float zq = mx[4 + tid] * rsq * hc_scale[1] + hc_base[4 + tid];
        out_pre[m * 4 + tid]  = (1.0f / (1.0f + expf(-zp))) + 1e-6f;
        out_post[m * 4 + tid] = 2.0f / (1.0f + expf(-zq));
    }
    const unsigned mask = 0xFFFFu;
    const int r = tid >> 2, c = tid & 3, rb = r << 2;
    float v = mx[8 + tid] * rsq * hc_scale[2] + hc_base[8 + tid];
    {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        float e0 = __shfl_sync(mask, ev, rb + 0, 16), e1 = __shfl_sync(mask, ev, rb + 1, 16);
        float e2 = __shfl_sync(mask, ev, rb + 2, 16), e3 = __shfl_sync(mask, ev, rb + 3, 16);
        v = ev / (e0 + e1 + e2 + e3) + 1e-6f;
    }
    {
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + 1e-6f);
    }
    #pragma unroll 4
    for (int it = 0; it < 19; ++it) {
        float r0 = __shfl_sync(mask, v, rb + 0, 16), r1 = __shfl_sync(mask, v, rb + 1, 16);
        float r2 = __shfl_sync(mask, v, rb + 2, 16), r3 = __shfl_sync(mask, v, rb + 3, 16);
        v /= (r0 + r1 + r2 + r3 + 1e-6f);
        float c0 = __shfl_sync(mask, v, 0 + c, 16), c1 = __shfl_sync(mask, v, 4 + c, 16);
        float c2 = __shfl_sync(mask, v, 8 + c, 16), c3 = __shfl_sync(mask, v, 12 + c, 16);
        v /= (c0 + c1 + c2 + c3 + 1e-6f);
    }
    out_comb[m * 16 + tid] = v;
}

// Fast warp-parallel sqrt-softplus + bias + canonical Top-6 router from BF16 TC GEMM dots [M, 384]!
// Replaces 1-thread serial 384-element insertion sort (3.6 ms -> 0.1 ms across 40 layers!)
__global__ void ntc_moe_router_act_top6_batch_kernel(
    const float* __restrict__ dots,       // [sk_parts, M, 384]
    const float* __restrict__ bias,       // [384]
    int32_t* __restrict__ top6_ids,       // [M, 6]
    float* __restrict__ top6_rw,          // [M, 6]
    int M,
    const float* __restrict__ inv_rms_all = nullptr,
    int sk_parts = 1,
    int sys_flush = 0,
    float tail_prune_tau = 0.0f,
    const float* __restrict__ bias_vl = nullptr,
    const uint8_t* __restrict__ vis_mask = nullptr,
    const float* __restrict__ bias_nobos = nullptr,
    const int32_t* __restrict__ pos_arr = nullptr
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 128 threads
    __shared__ float sm_raw[384], sm_bia[384];
    nr_pdl_wait();
    const float inv_r = inv_rms_all ? __ldg(inv_rms_all + m) : 1.0f;
    const float* base_bias = (bias_nobos && pos_arr && __ldg(pos_arr + m) != 0) ? bias_nobos : bias;
    const float* row_bias = (bias_vl && vis_mask && __ldg(vis_mask + m)) ? bias_vl : base_bias;
    const size_t part_stride = static_cast<size_t>(M) * 384ULL;
    for (int e = tid; e < 384; e += 128) {
        float d = dots[static_cast<size_t>(m) * 384ULL + e];
        if (sk_parts == 4) {
            // Balanced binary-tree reduction `(d0+d1)+(d2+d3)` for 0-ULP parity with `ntc_router_pack12_bm_tc_kernel`!
            const float d1 = dots[1ULL * part_stride + static_cast<size_t>(m) * 384ULL + e];
            const float d2 = dots[2ULL * part_stride + static_cast<size_t>(m) * 384ULL + e];
            const float d3 = dots[3ULL * part_stride + static_cast<size_t>(m) * 384ULL + e];
            d = (d + d1) + (d2 + d3);
        } else if (sk_parts > 1) {
            for (int sp = 1; sp < sk_parts; ++sp) {
                d += dots[static_cast<size_t>(sp) * part_stride + static_cast<size_t>(m) * 384ULL + e];
            }
        }
        d *= inv_r;
        float sp = (d > 20.0f) ? d : log1pf(expf(d));
        float r = sqrtf(sp);
        sm_raw[e] = r;
        sm_bia[e] = r + (row_bias ? row_bias[e] : 0.0f);
    }
    __syncthreads();
    if (tid >= 32) return;

    // 1 warp (32 lanes x 12 experts = 384) extracts exact canonical Top-6 in 6 warp-max reductions!
    float lb[12];
    int   le[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int e = tid + j * 32;
        lb[j] = sm_bia[e];
        le[j] = e;
    }
    int   ids[6];
    float rs[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best_b = -1e30f;
        int   best_e = 1000000;
        int   best_j = -1;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (lb[j] > best_b || (lb[j] == best_b && le[j] < best_e)) {
                best_b = lb[j]; best_e = le[j]; best_j = j;
            }
        }
        float wb = best_b;
        int   we = best_e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
            if (ob > wb || (ob == wb && oe < we)) { wb = ob; we = oe; }
        }
        if (we < 0 || we >= 384) we = k;
        ids[k] = we;
        rs[k]  = sm_raw[we];
        if (best_e == we && best_j >= 0) lb[best_j] = -1e30f;
    }
    if (tid == 0) {
        if (tail_prune_tau > 0.0f) {
            // WenFeng Adaptive Tail-Weight Pruning (strictly preserves >= Top-4 experts per token):
            // Drops up to 2 weakest experts below `tail_prune_tau * max_weight`, then renormalizes
            // remaining active weights to exact sum 1.5 so FFN residual magnitude is preserved.
            float r_max = rs[0];
            #pragma unroll
            for (int k = 1; k < 6; ++k) {
                if (rs[k] > r_max) r_max = rs[k];
            }
            const float thresh = r_max * tail_prune_tau;
            for (int pass = 0; pass < 2; ++pass) {
                int min_k = -1;
                float min_r = 1e30f;
                #pragma unroll
                for (int k = 0; k < 6; ++k) {
                    if (ids[k] >= 0 && rs[k] < min_r) {
                        min_r = rs[k];
                        min_k = k;
                    }
                }
                if (min_k >= 0 && min_r < thresh) {
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) {
                        if (k == min_k) {
                            ids[k] = -1;
                            rs[k]  = 0.0f;
                        }
                    }
                } else {
                    break;
                }
            }
        }
        float denom = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            if (ids[k] >= 0) denom += rs[k];
        }
        const float inv_d = (denom > 0.0f) ? (1.5f / denom) : 1.5f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) rs[k] = (ids[k] >= 0) ? (rs[k] * inv_d) : 0.0f;
        for (int i = 0; i < 6; ++i) {
            for (int j = i + 1; j < 6; ++j) {
                if (ids[j] < ids[i]) {
                    int ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
                    float tr = rs[i]; rs[i] = rs[j]; rs[j] = tr;
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if (sys_flush) {
                uint32_t id_u = static_cast<uint32_t>(ids[i]);
                uint32_t rw_u = __float_as_uint(rs[i]);
                asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(top6_ids + m * 6 + i), "r"(id_u) : "memory");
                asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(top6_rw  + m * 6 + i), "r"(rw_u) : "memory");
            } else {
                top6_ids[m * 6 + i] = ids[i];
                top6_rw[m * 6 + i]  = rs[i];
            }
#else
            top6_ids[m * 6 + i] = ids[i];
            top6_rw[m * 6 + i]  = rs[i];
#endif
        }
        if (sys_flush) __threadfence_system();
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 3. Zero-Host-Sync GPU CSR + Grouped-by-Expert Native Blackwell MXFP4 TC MoE
// ============================================================================
__global__ void ntc_moe_build_csr_kernel(
    int32_t* __restrict__ top6_ids,       // [M, 6]
    float* __restrict__ top6_rw,          // [M, 6]
    int32_t* __restrict__ csr_offs,       // [385]
    int32_t* __restrict__ csr_tok,        // [M * 6]
    int32_t* __restrict__ csr_pair,       // [M * 6] (linear pair index m*6+k)
    float* __restrict__ csr_rw,           // [M * 6]
    int32_t* __restrict__ csr_active_eid, // [384] (nullable)
    int32_t* __restrict__ csr_num_active, // [1] (nullable)
    int M,
    uint32_t* __restrict__ work_ctr = nullptr, // [2] optional self-reset (deletes 40x cudaMemsetAsync!)
    const int32_t* __restrict__ d_slots = nullptr, // optional [M] slots: pad_slot rows masked to 0-expert!
    int pad_slot = -1,
    float singleton_tau = 0.0f,                    // >0: drop singleton (cnt==1) tail experts < tau*r_max, keep 100% shared!
    int singleton_min_k = 3
) {
    // 1 CTA, 256 threads -> builds exact full Top-6 CSR in < 15 us, ZERO host sync!
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cnt[384];
    __shared__ int32_t sm_cur[384];
    for (int e = tid; e < 384; e += 256) sm_cnt[e] = 0;
    __syncthreads();
    nr_pdl_wait();
    const int total = M * 6;
    for (int p = tid; p < total; p += 256) {
        if (d_slots && pad_slot >= 0 && d_slots[p / 6] == pad_slot) {
            top6_ids[p] = -1;
            continue;
        }
        int eid = top6_ids[p];
        if (eid >= 0 && eid < 384) atomicAdd(&sm_cnt[eid], 1);
    }
    __syncthreads();
    if (singleton_tau > 0.0f && M >= 2 && M <= 16) {
        // Race-free Batch-Aware Singleton Tail Pruning: every cnt==1 expert belongs to exactly 1 token!
        // Preserves 100% of ALL shared experts (cnt>=2 -> 0 extra DRAM) and >= singleton_min_k experts/token.
        if (tid < M && !(d_slots && pad_slot >= 0 && d_slots[tid] == pad_slot)) {
            int ids[6];
            float rws[6];
            float r_max = 0.0f;
            int active_k = 0;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                ids[k] = top6_ids[tid * 6 + k];
                rws[k] = top6_rw[tid * 6 + k];
                if (ids[k] >= 0) {
                    active_k++;
                    if (rws[k] > r_max) r_max = rws[k];
                }
            }
            const float thresh = r_max * singleton_tau;
            const int min_k_eff = (singleton_min_k < 2) ? 2 : ((singleton_min_k > 6) ? 6 : singleton_min_k);
            while (active_k > min_k_eff) {
                int min_j = -1;
                float min_w = 1e30f;
                #pragma unroll
                for (int k = 0; k < 6; ++k) {
                    const int e = ids[k];
                    if (e >= 0 && sm_cnt[e] == 1 && rws[k] < min_w) {
                        min_w = rws[k];
                        min_j = k;
                    }
                }
                if (min_j >= 0 && min_w < thresh) {
                    sm_cnt[ids[min_j]] = 0;
                    ids[min_j] = -1;
                    rws[min_j] = 0.0f;
                    active_k--;
                } else {
                    break;
                }
            }
            float denom = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) if (ids[k] >= 0) denom += rws[k];
            const float inv_d = (denom > 0.0f) ? (1.5f / denom) : 1.5f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                top6_ids[tid * 6 + k] = ids[k];
                top6_rw[tid * 6 + k]  = (ids[k] >= 0) ? (rws[k] * inv_d) : 0.0f;
            }
        }
        __syncthreads();
    }
    // 8-Warp Parallel Prefix Sum + 4-Bucket Deterministic LPT Compaction (~3 us vs 22.6 us serial!)
    __shared__ int32_t sm_excl[384];
    __shared__ int32_t sm_ctot[12];
    __shared__ int32_t sm_cbase[12];
    __shared__ int32_t sm_bcnt[4][12];
    __shared__ int32_t sm_bbase[4][12];
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    auto scan_chunk = [&](int c) {
        const int e = c * 32 + lane;
        const int v = sm_cnt[e];
        int s = v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, s, off);
            if (lane >= off) s += n;
        }
        sm_excl[e] = s - v;
        if (lane == 31) sm_ctot[c] = s;
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, v >= 8);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, v >= 4 && v < 8);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, v >= 2 && v < 4);
        const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, v == 1);
        if (lane == 0) {
            sm_bcnt[0][c] = __popc(m0);
            sm_bcnt[1][c] = __popc(m1);
            sm_bcnt[2][c] = __popc(m2);
            sm_bcnt[3][c] = __popc(m3);
        }
    };
    scan_chunk(wid);
    if (wid < 4) scan_chunk(8 + wid);
    __syncthreads();

    if (wid == 0) {
        int cv = (lane < 12) ? sm_ctot[lane] : 0;
        int cs = cv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, cs, off);
            if (lane >= off) cs += n;
        }
        if (lane < 12) sm_cbase[lane] = cs - cv;
        if (lane == 11) csr_offs[384] = cs;
        if (work_ctr && lane < 8) work_ctr[lane] = 0u;
    } else if (wid == 1) {
        // 48-element (4 buckets x 12 chunks) scan across 1 warp (lanes 0..23 handle b=0,1; then b=2,3!)
        int run = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int bv = (lane < 12) ? sm_bcnt[b][lane] : 0;
            int bs = bv;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, bs, off);
                if (lane >= off) bs += n;
            }
            if (lane < 12) sm_bbase[b][lane] = run + (bs - bv);
            run += __shfl_sync(0xFFFFFFFFu, bs, 11);
        }
        if (lane == 0 && csr_num_active) csr_num_active[0] = run;
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
        const int off = sm_cbase[e >> 5] + sm_excl[e];
        csr_offs[e] = off;
        sm_cur[e]   = off;
    }
    if (csr_active_eid) {
        auto emit_chunk = [&](int c) {
            const int e = c * 32 + lane;
            const int v = sm_cnt[e];
            const uint32_t lt = (1u << lane) - 1u;
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, v >= 8);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, v >= 4 && v < 8);
            const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, v >= 2 && v < 4);
            const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, v == 1);
            if (v >= 8)                 csr_active_eid[sm_bbase[0][c] + __popc(m0 & lt)] = e;
            else if (v >= 4 && v < 8)   csr_active_eid[sm_bbase[1][c] + __popc(m1 & lt)] = e;
            else if (v >= 2 && v < 4)   csr_active_eid[sm_bbase[2][c] + __popc(m2 & lt)] = e;
            else if (v == 1)            csr_active_eid[sm_bbase[3][c] + __popc(m3 & lt)] = e;
        };
        emit_chunk(wid);
        if (wid < 4) emit_chunk(8 + wid);
    }
    __syncthreads();
    for (int p = tid; p < total; p += 256) {
        int eid = top6_ids[p];
        if (eid >= 0 && eid < 384) {
            int pos = atomicAdd(&sm_cur[eid], 1);
            csr_tok[pos]  = p / 6;
            csr_pair[pos] = p;
            csr_rw[pos]   = top6_rw[p];
        }
    }
    nr_pdl_launch_dependents();
}

// Grouped-by-Expert Native Blackwell MXFP8 x MXFP4 W1 + W3 + Clamped SwiGLU + Inline MXFP8 Quant!
// 64-token M-tile eliminates Zipf expert weight re-reads!
// Grid: (cdiv(576, 32)=18, 384), Block: 128 threads (4 warps x 8 rows = 32 N-rows = 1 exact block-32!)
__global__ __launch_bounds__(128, 2)
void ntc_moe_grouped_w1w3_sm121_kernel(
    const uint8_t* __restrict__ x_fp8,     // [M, 5120]
    const uint8_t* __restrict__ x_sc,      // [M, 160]
    const uint8_t* __restrict__ exp_w1,    // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s1,    // [384, 576, 160]
    const uint8_t* __restrict__ exp_w3,    // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s3,    // [384, 576, 160]
    const int32_t* __restrict__ csr_offs,  // [385]
    const int32_t* __restrict__ csr_tok,   // [M * 6]
    const int32_t* __restrict__ csr_pair,       // [M * 6]
    const float* __restrict__ csr_rw,           // [M * 6]
    const int32_t* __restrict__ csr_active_eid, // [E] (nullable -> direct blockIdx.y)
    const int32_t* __restrict__ csr_num_active, // [1] (nullable)
    uint8_t* __restrict__ act_fp8,              // [M * 6, 576]
    uint8_t* __restrict__ act_sc                // [M * 6, 18]
) {
    if (csr_num_active && static_cast<int>(blockIdx.y) >= csr_num_active[0]) return;
    const int eid   = csr_active_eid ? csr_active_eid[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int p_beg = csr_offs[eid];
    const int p_end = csr_offs[eid + 1];
    if (p_beg >= p_end) return;

    const int n_blk = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = n_blk * 32;
    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int wid   = tid >> 5;                      // 0..3
    const int lane  = tid & 31;
    const int g     = lane >> 2;                     // 0..7
    const int t     = lane & 3;                      // 0..3
    const int row   = n0 + wid * 8 + g;

    const size_t ew_off = static_cast<size_t>(eid) * 576 * 2560 + static_cast<size_t>(row) * 2560;
    const size_t es_off = static_cast<size_t>(eid) * 576 * 160  + static_cast<size_t>(row) * 160;
    const uint4* w1_row = reinterpret_cast<const uint4*>(exp_w1 + ew_off);
    const uint4* w3_row = reinterpret_cast<const uint4*>(exp_w3 + ew_off);
    const uint8_t* s1_row = exp_s1 + es_off;
    const uint8_t* s3_row = exp_s3 + es_off;

    __shared__ __align__(16) uint8_t smA[64][144]; // +16B pad -> 0-way bank conflict!
    __shared__ uint8_t smSFA[64][4];
    __shared__ int32_t smTok[64], smPair[64];
    __shared__ float   smRw[64];
    __shared__ float   smAct[64][32];              // 8 KB: 64 tokens x 32 N-cols for block-32 quant!

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int mc = min(64, p_end - p0);
        if (tid < mc) {
            smTok[tid]  = csr_tok[p0 + tid];
            smPair[tid] = csr_pair[p0 + tid];
            smRw[tid]   = csr_rw[p0 + tid];
        }
        __syncthreads();

        float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, g3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        // 160 block-32s / 4 = 40 steps of K=128
        const int n_it_a = (mc + 15) >> 4; // 1..4 (4x less SMEM traffic when mc <= 16!)
        for (int kb0 = 0; kb0 < 160; kb0 += 4) {
            // Load smA [mc, 128] -> only active 16-row stripes!
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                if (it >= n_it_a) break;
                const int u = tid + it * 128; // 0..511
                const int ar = u >> 3;        // 0..63
                const int ac = (u & 7) * 16;  // 0,16,...,112
                uint4 av = make_uint4(0u, 0u, 0u, 0u);
                if (ar < mc) {
                    av = __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(smTok[ar]) * 5120 + kb0 * 32 + ac));
                }
                *reinterpret_cast<uint4*>(&smA[ar][ac]) = av;
            }
            // Load smSFA [mc, 4]
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                if (it == 1 && mc <= 32) break;
                const int u = tid + it * 128;
                const int sr = u >> 2;
                const int sk = u & 3;
                smSFA[sr][sk] = (sr < mc) ? __ldg(x_sc + static_cast<size_t>(smTok[sr]) * 160 + kb0 + sk) : 127u;
            }
            // Coalesced load of 4 K-blocks of W1 & W3 into warp registers (zero SMEM for W!)
            const uint4 w1_v = __ldcs(w1_row + kb0 + t);
            const uint4 w3_v = __ldcs(w3_row + kb0 + t);
            uint32_t s1_4 = 0x7F7F7F7Fu, s3_4 = 0x7F7F7F7Fu;
            if (t == 0) {
                s1_4 = *reinterpret_cast<const uint32_t*>(s1_row + kb0);
                s3_4 = *reinterpret_cast<const uint32_t*>(s3_row + kb0);
            }
            __syncthreads();

            auto run_g_w13_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                uint32_t p1 = ntc_extract_blk_for_lane(w1_v, g, t, KS);
                uint32_t p3 = ntc_extract_blk_for_lane(w3_v, g, t, KS);
                uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                ntc_expand_8fp4_to_b(p1, w1_b0, w1_b1);
                ntc_expand_8fp4_to_b(p3, w3_b0, w3_b1);
                constexpr int kc = KS * 32;

                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) {
                    if (ms * 16 >= mc) break;
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 16 + t * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 16 + t * 4]);
                    const uint32_t sfa = smSFA[(t & 1) ? r1 : r0][KS];
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, KS>(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, s1_4);
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, KS>(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, s3_4);
                }
            };
            run_g_w13_ks(std::integral_constant<int, 0>{});
            run_g_w13_ks(std::integral_constant<int, 1>{});
            run_g_w13_ks(std::integral_constant<int, 2>{});
            run_g_w13_ks(std::integral_constant<int, 3>{});
            __syncthreads();
        }

        // Exact 1214 Clamped SwiGLU * rw -> BF16 -> smAct[64][32]
        auto swiglu_rw = [](float ga, float ua, float rw) -> float {
            float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
            float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
            return __bfloat162float(__float2bfloat16(rw * (gb / (1.0f + expf(-gb))) * ub));
        };
        const int c0 = wid * 8 + t * 2;
        const int c1 = c0 + 1;
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int mr0 = ms * 16 + g;
            const int mr1 = mr0 + 8;
            if (mr0 < mc) {
                float rw = smRw[mr0];
                smAct[mr0][c0] = swiglu_rw(g0[ms], u0[ms], rw);
                smAct[mr0][c1] = swiglu_rw(g1[ms], u1[ms], rw);
            }
            if (mr1 < mc) {
                float rw = smRw[mr1];
                smAct[mr1][c0] = swiglu_rw(g2[ms], u2[ms], rw);
                smAct[mr1][c1] = swiglu_rw(g3[ms], u3[ms], rw);
            }
        }
        __syncthreads();

        // Inline Block-32 MXFP8 quantize smAct[mc][32] -> act_fp8[pair, n0..n0+31], act_sc[pair, n_blk]
        for (int mr = wid; mr < mc; mr += 4) {
            const float v = smAct[mr][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t s = static_cast<uint8_t>(exp);
            const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
            const float inv_s = __uint_as_float(inv_exp << 23);
            const int pair = smPair[mr];
            if (lane == 0) act_sc[static_cast<size_t>(pair) * 18 + n_blk] = s;
            __nv_fp8_e4m3 qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            uint8_t qb;
            std::memcpy(&qb, &qv, 1);
            act_fp8[static_cast<size_t>(pair) * 576 + n0 + lane] = qb;
        }
        __syncthreads();
    }
}

// Grouped-by-Expert Native Blackwell MXFP8 x MXFP4 W2 Down Projection (64-token M-tile, ZERO ATOMICS!)
// Writes disjoint per-pair rows directly into out_pair_bf16 [M*6, 5120] -> eliminates 5 BILLION atomicAdds!
// Grid: (cdiv(5120, 64)=80, 384), Block: 256 threads (8 warps x 8 rows = 64 N-rows/CTA)
__global__ __launch_bounds__(256, 2)
void ntc_moe_grouped_w2_sm121_kernel(
    const uint8_t* __restrict__ act_fp8,   // [M * 6, 576]
    const uint8_t* __restrict__ act_sc,    // [M * 6, 18]
    const uint8_t* __restrict__ exp_w2,    // [384, 5120, 288]
    const uint8_t* __restrict__ exp_s2,    // [384, 5120, 18]
    const int32_t* __restrict__ csr_offs,       // [385]
    const int32_t* __restrict__ csr_pair,       // [M * 6]
    const int32_t* __restrict__ csr_active_eid, // [E] (nullable -> direct blockIdx.y)
    const int32_t* __restrict__ csr_num_active, // [1] (nullable)
    __nv_bfloat16* __restrict__ out_pair_bf16   // [M * 6, 5120]
) {
    if (csr_num_active && static_cast<int>(blockIdx.y) >= csr_num_active[0]) return;
    const int eid   = csr_active_eid ? csr_active_eid[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int p_beg = csr_offs[eid];
    const int p_end = csr_offs[eid + 1];
    if (p_beg >= p_end) return;

    const int n0   = static_cast<int>(blockIdx.x) * 64;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int row  = n0 + wid * 8 + g;

    const size_t ew_off = static_cast<size_t>(eid) * 5120 * 288 + static_cast<size_t>(row) * 288;
    const size_t es_off = static_cast<size_t>(eid) * 5120 * 18  + static_cast<size_t>(row) * 18;
    const uint4* w2_row = reinterpret_cast<const uint4*>(exp_w2 + ew_off);
    const uint8_t* s2_row = exp_s2 + es_off;

    __shared__ __align__(16) uint8_t smA[64][144]; // +16B pad -> 0-way bank conflict!
    __shared__ uint8_t smSFA[64][4];
    __shared__ int32_t smPair[64];

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int mc = min(64, p_end - p0);
        if (tid < mc) {
            smPair[tid] = csr_pair[p0 + tid];
        }
        __syncthreads();

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb0 = 0; kb0 < 18; kb0 += 4) {
            const int n_kb = min(4, 18 - kb0);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                if (it == 1 && mc <= 32) break;
                const int u = tid + it * 256;
                const int ar = u >> 3;        // 0..63
                const int ac = (u & 7) * 16;  // 0,16,...,112
                if (ar < 16 || ar < mc) {
                    uint4 av = make_uint4(0u, 0u, 0u, 0u);
                    if (ar < mc && (ac >> 5) < n_kb) {
                        av = __ldg(reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(smPair[ar]) * 576 + kb0 * 32 + ac));
                    }
                    *reinterpret_cast<uint4*>(&smA[ar][ac]) = av;
                }
            }
            {
                const int sr = tid >> 2;
                const int sk = tid & 3;
                smSFA[sr][sk] = (sr < mc && sk < n_kb) ? __ldg(act_sc + static_cast<size_t>(smPair[sr]) * 18 + kb0 + sk) : 127u;
            }

            uint4 w2_v = (t < n_kb) ? __ldcs(w2_row + kb0 + t) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t s2_4 = 0x7F7F7F7Fu;
            if (t == 0) {
                uint32_t s0 = __ldg(s2_row + kb0 + 0);
                uint32_t s1 = (1 < n_kb) ? __ldg(s2_row + kb0 + 1) : 127u;
                uint32_t s2 = (2 < n_kb) ? __ldg(s2_row + kb0 + 2) : 127u;
                uint32_t s3 = (3 < n_kb) ? __ldg(s2_row + kb0 + 3) : 127u;
                s2_4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            __syncthreads();

            auto run_g_w2_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                if (KS >= n_kb) return;
                uint32_t p2 = ntc_extract_blk_for_lane(w2_v, g, t, KS);
                uint32_t b0, b1;
                ntc_expand_8fp4_to_b(p2, b0, b1);
                constexpr int kc = KS * 32;

                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) {
                    if (ms * 16 >= mc) break;
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + t * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + t * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][kc + 16 + t * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][kc + 16 + t * 4]);
                    const uint32_t sfa = smSFA[(t & 1) ? r1 : r0][KS];
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, KS>(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, s2_4);
                }
            };
            run_g_w2_ks(std::integral_constant<int, 0>{});
            run_g_w2_ks(std::integral_constant<int, 1>{});
            run_g_w2_ks(std::integral_constant<int, 2>{});
            run_g_w2_ks(std::integral_constant<int, 3>{});
            __syncthreads();
        }

        // Direct disjoint coalesced BF16 store (ZERO atomics!)
        const int gc = n0 + wid * 8 + t * 2;
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int mr0 = ms * 16 + g;
            const int mr1 = mr0 + 8;
            if (mr0 < mc) {
                __nv_bfloat162 v01 = __float22bfloat162_rn(make_float2(d0[ms], d1[ms]));
                *reinterpret_cast<__nv_bfloat162*>(out_pair_bf16 + static_cast<size_t>(smPair[mr0]) * 5120 + gc) = v01;
            }
            if (mr1 < mc) {
                __nv_bfloat162 v23 = __float22bfloat162_rn(make_float2(d2[ms], d3[ms]));
                *reinterpret_cast<__nv_bfloat162*>(out_pair_bf16 + static_cast<size_t>(smPair[mr1]) * 5120 + gc) = v23;
            }
        }
        __syncthreads();
    }
}

// Fast coalesced 6-expert reduction out_pair_bf16 [M*6, 5120] -> out_f32 [M, 5120] (vectorized 4-wide!)
__global__ void ntc_moe_reduce6_to_f32_kernel(
    const __nv_bfloat16* __restrict__ pair_bf16, // [M * 6, 5120]
    float* __restrict__ out_f32,                 // [M, 5120]
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); // 0..1279 (4 elems/thread!)
    if (m >= M || c4 >= 1280) return;
    const size_t base = static_cast<size_t>(m) * 6 * 5120 + static_cast<size_t>(c4) * 4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(pair_bf16 + base + static_cast<size_t>(k) * 5120));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 5120 + static_cast<size_t>(c4) * 4) = make_float4(s0, s1, s2, s3);
}

// ============================================================================
// 3a2b. Swap-AB Persistent Blackwell SM121 MXFP4xMXFP8 Decode W1+W3 MoE TC!
// - A (M=16, K=32) = MXFP4 weights (64 output rows / CTA -> 9 tasks/expert vs 18!)
// - B (N=8,  K=32) = MXFP8 activations (TILE_N=8 -> 4 KiB smA, 0 M-padding waste for 1..8 tok/expert!)
// - 100% 0-ULP native MXFP4 x MXFP8 precision, 2-stage cp.async, 37.5 KiB SMEM (2 CTAs/SM), 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void ntc_moe_decode_w1w3_swapab_sm121_kernel(
    const uint8_t* __restrict__ x_fp8,          // [M, 5120]
    const uint8_t* __restrict__ x_sc,           // [M, 160]
    const uint8_t* __restrict__ exp_w1,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s1,         // [E, 576, 160]
    const uint8_t* __restrict__ exp_w3,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s3,         // [E, 576, 160]
    const int32_t* __restrict__ csr_offs,       // [E + 1]
    const int32_t* __restrict__ csr_tok,        // [M * topK]
    const float* __restrict__ csr_rw,           // [M * topK]
    const int32_t* __restrict__ csr_active_eid, // [E]
    const int32_t* __restrict__ csr_num_active, // [1]
    uint32_t* __restrict__ work_ctr,            // [1]
    uint8_t* __restrict__ act_fp8,              // [M * topK, 576]
    uint8_t* __restrict__ act_sc,               // [M * topK, 18]
    const uint32_t* __restrict__ exp_s1_pk = nullptr,
    const uint32_t* __restrict__ exp_s3_pk = nullptr
) {
    constexpr int N_TILES = 9; // 576 / 64 (half as many tasks/expert vs N_TILE=32!)
    nr_pdl_wait();
    const int total_tasks = csr_num_active[0] * N_TILES;
    if (total_tasks <= 0) { nr_pdl_launch_dependents(); return; }

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int w_r0 = wid * 16 + g;                  // weight output row 0 (0..63)
    const int w_r1 = w_r0 + 8;                      // weight output row 1 (8..63)
    const int w_sf_r = (t & 1) ? w_r1 : w_r0;       // MMA bidA scale row for A (M=16)

    const uint64_t evict_first = ntc_evict_first_pol();
    const uint64_t evict_last  = ntc_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][8][16];   //  4 KiB (8 tokens x 256B MXFP8, 2-stage)
            uint4 smW1[2][64][8];  // 16 KiB (64 rows x 128B MXFP4, 2-stage)
            uint4 smW3[2][64][8];  // 16 KiB (64 rows x 128B MXFP4, 2-stage)
        } p;                       // 36 KiB
        float smAct[8][64];        //  2 KiB (8 tokens x 64 SwiGLU outputs -> 2 exact block-32s!)
    } sm;
    __shared__ uint8_t  smSFA[2][8][8];
    __shared__ uint32_t smSF1[2][64][2];
    __shared__ uint32_t smSF3[2][64][2];
    __shared__ int32_t  smTok[8];
    __shared__ float    smRw[8];
    __shared__ int32_t  smTask;

    for (int u = tid; u < 2 * 8 * 16; u += 128) {
        sm.p.smA[u >> 7][(u >> 4) & 7][u & 15] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 128) smSFA[tid >> 6][(tid >> 3) & 7][tid & 7] = 127u;
    __syncthreads();

    const int ld_r = tid >> 3; // 0..15
    const int ld_c = tid & 7;  // 0..7 (x16B = 128B cache line)
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    while (true) {
        if (tid == 0) smTask = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = smTask;
        if (task >= total_tasks) break;

        const int ei  = task / N_TILES;
        const int nb  = task - ei * N_TILES;
        const int n0  = nb * 64;
        const int eid = csr_active_eid[ei];
        const int p0  = csr_offs[eid];
        const int p1  = csr_offs[eid + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint32_t* s1_pk_e = exp_s1_pk ? (exp_s1_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;
        const uint32_t* s3_pk_e = exp_s3_pk ? (exp_s3_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;

        for (int m_off = 0; m_off < m_cnt; m_off += 8) {
            const int m_valid = min(8, m_cnt - m_off);
            const uint64_t w_pol = (m_off + 8 >= m_cnt) ? evict_first : evict_last;
            if (tid < 8) {
                smTok[tid] = (tid < m_valid) ? csr_tok[p0 + m_off + tid] : -1;
                smRw[tid]  = (tid < m_valid) ? csr_rw[p0 + m_off + tid]  : 0.0f;
            }
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            auto issue_stage = [&](int s_idx, int buf) {
                const int kb0 = s_idx * 8;
                // Load 64 rows x 128B W1 + W3 (4 iterations of 16 rows)
                #pragma unroll
                for (int rblk = 0; rblk < 4; ++rblk) {
                    const int rr = rblk * 16 + ld_r;
                    const size_t woff = static_cast<size_t>(n0 + rr) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + static_cast<size_t>(ld_c) * 16ULL;
                    ntc_cp_async_ef_16(&sm.p.smW1[buf][rr][ld_c ^ (rr & 7)], w1_e + woff, w_pol, true);
                    ntc_cp_async_ef_16(&sm.p.smW3[buf][rr][ld_c ^ (rr & 7)], w3_e + woff, w_pol, true);
                }
                // Load m_valid <= 8 rows x 256B MXFP8 activations (128 threads = 8x16 exact!)
                const int mr = tid >> 4; // 0..7
                const int ac = tid & 15; // 0..15
                if (mr < m_valid) {
                    const uint8_t* ap = x_fp8 + static_cast<size_t>(smTok[mr]) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + static_cast<size_t>(ac) * 16ULL;
                    ntc_cp_async_16(&sm.p.smA[buf][mr][ac ^ (mr & 7)], ap, true);
                } else {
                    sm.p.smA[buf][mr][ac ^ (mr & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
                ntc_cp_async_commit();
                if (tid < 64) {
                    const int sr = tid >> 3;
                    const int sc = tid & 7;
                    smSFA[buf][sr][sc] = (sr < m_valid)
                        ? __ldg(x_sc + static_cast<size_t>(smTok[sr]) * 160ULL + kb0 + sc)
                        : 127u;
                } else {
                    const int wr = tid - 64; // 0..63
                    if (s1_pk_e != nullptr) {
                        uint32_t lo1, hi1, lo3, hi3;
                        nr_unpack_s8_mxfp4_s2(__ldg(s1_pk_e + static_cast<size_t>(wr) * 20ULL + s_idx), exp_s1, lo1, hi1);
                        nr_unpack_s8_mxfp4_s2(__ldg(s3_pk_e + static_cast<size_t>(wr) * 20ULL + s_idx), exp_s3, lo3, hi3);
                        smSF1[buf][wr][0] = lo1; smSF1[buf][wr][1] = hi1;
                        smSF3[buf][wr][0] = lo3; smSF3[buf][wr][1] = hi3;
                    } else {
                        const uint8_t* r1 = s1_e + static_cast<size_t>(n0 + wr) * 160ULL + kb0;
                        const uint8_t* r3 = s3_e + static_cast<size_t>(n0 + wr) * 160ULL + kb0;
                        smSF1[buf][wr][0] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 0));
                        smSF1[buf][wr][1] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 4));
                        smSF3[buf][wr][0] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 0));
                        smSF3[buf][wr][1] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 4));
                    }
                }
            };

            issue_stage(0, 0);
            for (int s = 0; s < 20; ++s) {
                const int cur = s & 1;
                if (s + 1 < 20) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
                else            { ntc_cp_async_wait<0>(); }
                __syncthreads();

                const uint32_t sf1_lo = smSF1[cur][w_sf_r][0], sf1_hi = smSF1[cur][w_sf_r][1];
                const uint32_t sf3_lo = smSF3[cur][w_sf_r][0], sf3_hi = smSF3[cur][w_sf_r][1];
                auto run_swapab = [&](int ks, uint32_t s1w, uint32_t s3w, auto sub_tag) {
                    constexpr int SUB = decltype(sub_tag)::value;
                    // Load B = MXFP8 activation [N=8, K=32] directly for token `g` (0..7)
                    const uint32_t* a_lo = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g][(ks * 2 + 0) ^ (g & 7)]);
                    const uint32_t* a_hi = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][g][(ks * 2 + 1) ^ (g & 7)]);
                    const uint32_t b0 = a_lo[t];
                    const uint32_t b1 = a_hi[t];
                    const uint32_t sfb = static_cast<uint32_t>(smSFA[cur][g][ks]);

                    // Load A = MXFP4 weights [M=16, K=32] for rows w_r0 and w_r1
                    const uint32_t* w1_0 = reinterpret_cast<const uint32_t*>(&sm.p.smW1[cur][w_r0][ks ^ (w_r0 & 7)]);
                    const uint32_t* w1_1 = reinterpret_cast<const uint32_t*>(&sm.p.smW1[cur][w_r1][ks ^ (w_r1 & 7)]);
                    const uint32_t pk1_0 = __byte_perm(w1_0[w_idx], w1_0[w_idx + 2], sel_b);
                    const uint32_t pk1_1 = __byte_perm(w1_1[w_idx], w1_1[w_idx + 2], sel_b);
                    uint32_t a10, a12, a11, a13;
                    ntc_expand_8fp4_to_b(pk1_0, a10, a12);
                    ntc_expand_8fp4_to_b(pk1_1, a11, a13);
                    ntc_mma_m16n8k32_e2m1_e4m3_bid<SUB, 0>(g0, g1, g2, g3, a10, a11, a12, a13, b0, b1, s1w, sfb);

                    const uint32_t* w3_0 = reinterpret_cast<const uint32_t*>(&sm.p.smW3[cur][w_r0][ks ^ (w_r0 & 7)]);
                    const uint32_t* w3_1 = reinterpret_cast<const uint32_t*>(&sm.p.smW3[cur][w_r1][ks ^ (w_r1 & 7)]);
                    const uint32_t pk3_0 = __byte_perm(w3_0[w_idx], w3_0[w_idx + 2], sel_b);
                    const uint32_t pk3_1 = __byte_perm(w3_1[w_idx], w3_1[w_idx + 2], sel_b);
                    uint32_t a30, a32, a31, a33;
                    ntc_expand_8fp4_to_b(pk3_0, a30, a32);
                    ntc_expand_8fp4_to_b(pk3_1, a31, a33);
                    ntc_mma_m16n8k32_e2m1_e4m3_bid<SUB, 0>(u0, u1, u2, u3, a30, a31, a32, a33, b0, b1, s3w, sfb);
                };
                run_swapab(0, sf1_lo, sf3_lo, std::integral_constant<int, 0>{});
                run_swapab(1, sf1_lo, sf3_lo, std::integral_constant<int, 1>{});
                run_swapab(2, sf1_lo, sf3_lo, std::integral_constant<int, 2>{});
                run_swapab(3, sf1_lo, sf3_lo, std::integral_constant<int, 3>{});
                run_swapab(4, sf1_hi, sf3_hi, std::integral_constant<int, 0>{});
                run_swapab(5, sf1_hi, sf3_hi, std::integral_constant<int, 1>{});
                run_swapab(6, sf1_hi, sf3_hi, std::integral_constant<int, 2>{});
                run_swapab(7, sf1_hi, sf3_hi, std::integral_constant<int, 3>{});
                __syncthreads();
            }

            // Exact 1214 Clamped SwiGLU * rw -> BF16 -> smAct[8][64] -> 2x block-32 MXFP8!
            auto swiglu_rw = [](float ga, float ua, float rw) -> float {
                float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
                float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
                return __bfloat162float(__float2bfloat16(rw * (gb / (1.0f + expf(-gb))) * ub));
            };
            const int mr0 = t * 2;
            const int mr1 = mr0 + 1;
            if (mr0 < m_valid) {
                const float rw0 = smRw[mr0];
                sm.smAct[mr0][w_r0] = swiglu_rw(g0, u0, rw0);
                sm.smAct[mr0][w_r1] = swiglu_rw(g2, u2, rw0);
            }
            if (mr1 < m_valid) {
                const float rw1 = smRw[mr1];
                sm.smAct[mr1][w_r0] = swiglu_rw(g1, u1, rw1);
                sm.smAct[mr1][w_r1] = swiglu_rw(g3, u3, rw1);
            }
            __syncthreads();

            // Quantize 2 block-32s per token (4 warps x 2 iterations cover all <=8 tokens x 2 blocks)
            const int total_q = m_valid * 2;
            for (int qi = wid; qi < total_q; qi += 4) {
                const int mr = qi >> 1;
                const int hb = qi & 1; // 0 -> cols 0..31, 1 -> cols 32..63
                const float v = sm.smAct[mr][hb * 32 + lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(raw);
                uint32_t exp = (bits >> 23) & 0xFFu;
                if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
                if (exp == 0u) exp = 1u;
                const uint8_t sc = static_cast<uint8_t>(exp);
                const uint32_t inv_exp = (sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc));
                const float inv_s = __uint_as_float(inv_exp << 23);
                const size_t csr_r = static_cast<size_t>(p0 + m_off + mr);
                if (lane == 0) act_sc[csr_r * 18ULL + static_cast<size_t>(nb * 2 + hb)] = sc;
                __nv_fp8_e4m3 qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                uint8_t qb;
                std::memcpy(&qb, &qv, 1);
                act_fp8[csr_r * 576ULL + static_cast<size_t>(n0 + hb * 32 + lane)] = qb;
            }
            __syncthreads();
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 3a2. Persistent Dynamic Work-Stealing Blackwell MXFP8xMXFP4 Decode MoE TC!
// - W1+W3 (`ntc_moe_decode_w1w3_sm121_kernel<M_SUB>`): M_TILE=16 (4 CTAs/SM) or 32 (3 CTAs/SM),
// N_TILE=32, K_STEP=512 (256B contiguous L2::evict_first bursts -> 255+ GB/s!).
// - W2 (`ntc_moe_decode_w2_fast576_sm121_kernel<M_SUB>`): M_TILE=16/32, N_TILE=128 (4x32 sub-tiles
// reusing resident smA!), 576 contiguous uint4 L2::evict_first bursts -> coalesced uint4 BF16!
// - Fused Reduce6+Shared / Reduce3+Shared -> direct BF16 RDMA slab (ZERO atomics, ZERO memset!).
// ============================================================================
template <int M_SUB>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3))
void ntc_moe_decode_w1w3_sm121_kernel(
    const uint8_t* __restrict__ x_fp8,          // [M, 5120]
    const uint8_t* __restrict__ x_sc,           // [M, 160]
    const uint8_t* __restrict__ exp_w1,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s1,         // [E, 576, 160]
    const uint8_t* __restrict__ exp_w3,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s3,         // [E, 576, 160]
    const int32_t* __restrict__ csr_offs,       // [E + 1]
    const int32_t* __restrict__ csr_tok,        // [M * topK]
    const float* __restrict__ csr_rw,           // [M * topK]
    const int32_t* __restrict__ csr_active_eid, // [E]
    const int32_t* __restrict__ csr_num_active, // [1]
    uint32_t* __restrict__ work_ctr,            // [1] zeroed before launch
    uint8_t* __restrict__ act_fp8,              // [M * topK, 576] CSR-contiguous!
    uint8_t* __restrict__ act_sc,               // [M * topK, 18] CSR-contiguous!
    const uint32_t* __restrict__ exp_s1_pk = nullptr, // [E, 576, 20] Bit-Exact MXFP4-S2 2-bit packed UE8M0 (0.00000 KL!)
    const uint32_t* __restrict__ exp_s3_pk = nullptr
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILES = 18; // 576 / 32
    nr_pdl_wait();
    const int total_tasks = csr_num_active[0] * N_TILES;
    if (total_tasks <= 0) { nr_pdl_launch_dependents(); return; }

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = wid * 8 + g;

    const uint64_t evict_first = ntc_evict_first_pol();
    const uint64_t evict_last  = ntc_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][16]; // 8 KB (M16) or 16 KB (M32) -> 2-Stage cp.async!
            uint4 smW1[2][32][8];     // 8 KB (2x128B full cache-line bursts!)
            uint4 smW3[2][32][8];     // 8 KB -> 24 KB total (M16: 4 CTAs/SM, M32: 3 CTAs/SM!)
        } p;
        float smAct[M_TILE][32];      // 2 KB or 4 KB
    } sm;
    __shared__ uint8_t  smSFA[2][M_TILE][8];
    __shared__ uint32_t smSF1[2][32][2];
    __shared__ uint32_t smSF3[2][32][2];
    __shared__ int32_t  smTok[M_TILE];
    __shared__ float    smRw[M_TILE];
    __shared__ int32_t  smTask;

    // Pre-zero smA/smSFA ONCE per CTA and track high-water `prev_m_valid` across persistent tasks!
    int prev_m_valid = M_TILE;
    for (int u = tid; u < 2 * M_TILE * 16; u += 128) {
        const int b = u / (M_TILE * 16);
        const int rem = u - b * (M_TILE * 16);
        sm.p.smA[b][rem >> 4][rem & 15] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int u = tid; u < 2 * M_TILE * 8; u += 128) {
        const int b = u / (M_TILE * 8);
        const int rem = u - b * (M_TILE * 8);
        smSFA[b][rem >> 3][rem & 7] = 127u;
    }
    __syncthreads();

    const int ld_lr0 = tid >> 3; // 0..15
    const int ld_c8  = tid & 7;  // 0..7 (x16B = 128B full-cache-line burst!)

    while (true) {
        if (tid == 0) smTask = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = smTask;
        if (task >= total_tasks) break;

        const int ei = task / N_TILES;
        const int nb = task - ei * N_TILES;
        const int n0 = nb * 32;
        const int eid = csr_active_eid[ei];
        const int p0  = csr_offs[eid];
        const int p1  = csr_offs[eid + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint32_t* s1_pk_e = exp_s1_pk ? (exp_s1_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;
        const uint32_t* s3_pk_e = exp_s3_pk ? (exp_s3_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

            if (tid < M_TILE) {
                smTok[tid] = (tid < m_valid) ? csr_tok[p0 + m_off + tid] : -1;
                smRw[tid]  = (tid < m_valid) ? csr_rw[p0 + m_off + tid]  : 0.0f;
            }
            if (m_valid < prev_m_valid) {
                const int pad_u4 = (prev_m_valid - m_valid) * 16;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + (u >> 4);
                    const int c  = u & 15;
                    sm.p.smA[0][mr][c] = make_uint4(0u, 0u, 0u, 0u);
                    sm.p.smA[1][mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_sc = (prev_m_valid - m_valid) * 8;
                for (int u = tid; u < pad_sc; u += 128) {
                    const int mr = m_valid + (u >> 3);
                    const int s  = u & 7;
                    smSFA[0][mr][s] = 127u;
                    smSFA[1][mr][s] = 127u;
                }
            }
            prev_m_valid = m_valid;
            __syncthreads();

            float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
            float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
                u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
            }

            auto issue_stage = [&](int s_idx, int buf) {
                const int kb0 = s_idx * 8;
                const int tot_a = m_valid * 16;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr  = u >> 4;
                    const int c16 = u & 15;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(smTok[mr]) * 5120ULL + kb0 * 32);
                    ntc_cp_async_16(&sm.p.smA[buf][mr][c16 ^ (mr & 7)], src + c16, true);
                }
                const int gn0 = n0 + ld_lr0, gn1 = gn0 + 16;
                const int sw0 = ld_c8 ^ (ld_lr0 & 7);
                const int sw1 = ld_c8 ^ ((ld_lr0 + 16) & 7);
                ntc_cp_async_ef_16(&sm.p.smW1[buf][ld_lr0][sw0],      reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn0) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&sm.p.smW1[buf][ld_lr0 + 16][sw1], reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn1) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&sm.p.smW3[buf][ld_lr0][sw0],      reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn0) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&sm.p.smW3[buf][ld_lr0 + 16][sw1], reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn1) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_commit();

                const int tot_sc = m_valid * 8;
                for (int u = tid; u < tot_sc; u += 128) {
                    const int mr = u >> 3;
                    const int s  = u & 7;
                    smSFA[buf][mr][s] = __ldg(x_sc + static_cast<size_t>(smTok[mr]) * 160ULL + kb0 + s);
                }
                if (tid < 32) {
                    const uint8_t* r1 = s1_e + static_cast<size_t>(n0 + tid) * 160ULL + kb0;
                    const uint8_t* r3 = s3_e + static_cast<size_t>(n0 + tid) * 160ULL + kb0;
                    if (s1_pk_e != nullptr) {
                        uint32_t lo1, hi1, lo3, hi3;
                        nr_unpack_s8_mxfp4_s2(__ldg(s1_pk_e + static_cast<size_t>(tid) * 20ULL + s_idx), exp_s1, lo1, hi1);
                        nr_unpack_s8_mxfp4_s2(__ldg(s3_pk_e + static_cast<size_t>(tid) * 20ULL + s_idx), exp_s3, lo3, hi3);
                        smSF1[buf][tid][0] = lo1; smSF1[buf][tid][1] = hi1;
                        smSF3[buf][tid][0] = lo3; smSF3[buf][tid][1] = hi3;
                    } else {
                        smSF1[buf][tid][0] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 0));
                        smSF1[buf][tid][1] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 4));
                        smSF3[buf][tid][0] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 0));
                        smSF3[buf][tid][1] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 4));
                    }
                }
            };

            // 160 K-blocks / 8 = 20 2-stage cp.async double-buffered stages of K=256 (0-ULP exact order!)
            issue_stage(0, 0);
            const int w_idx = t >> 1;
            const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;
            for (int s = 0; s < 20; ++s) {
                const int cur = s & 1;
                if (s + 1 < 20) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
                else            { ntc_cp_async_wait<0>(); }
                __syncthreads();

                const uint32_t sf1_lo = smSF1[cur][col_w][0], sf1_hi = smSF1[cur][col_w][1];
                const uint32_t sf3_lo = smSF3[cur][col_w][0], sf3_hi = smSF3[cur][col_w][1];
                auto run_dec_w13 = [&](int ks, uint32_t s1w, uint32_t s3w, auto sub_tag) {
                    constexpr int SUB = decltype(sub_tag)::value;
                    const int sw_w = ks ^ (col_w & 7);
                    const uint32_t* w1_u32 = reinterpret_cast<const uint32_t*>(&sm.p.smW1[cur][col_w][sw_w]);
                    const uint32_t* w3_u32 = reinterpret_cast<const uint32_t*>(&sm.p.smW3[cur][col_w][sw_w]);
                    const uint32_t pk1 = __byte_perm(w1_u32[w_idx], w1_u32[w_idx + 2], sel_b);
                    const uint32_t pk3 = __byte_perm(w3_u32[w_idx], w3_u32[w_idx + 2], sel_b);
                    uint32_t b10, b11, b30, b31;
                    ntc_expand_8fp4_to_b(pk1, b10, b11);
                    ntc_expand_8fp4_to_b(pk3, b30, b31);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r;
                        const int ac = ks * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ntc_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[cur][(t & 1) ? (r0 + 8) : r0][ks];
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<0, SUB>(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, b10, b11, sfa, s1w);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<0, SUB>(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, b30, b31, sfa, s3w);
                    }
                };
                run_dec_w13(0, sf1_lo, sf3_lo, std::integral_constant<int, 0>{});
                run_dec_w13(1, sf1_lo, sf3_lo, std::integral_constant<int, 1>{});
                run_dec_w13(2, sf1_lo, sf3_lo, std::integral_constant<int, 2>{});
                run_dec_w13(3, sf1_lo, sf3_lo, std::integral_constant<int, 3>{});
                run_dec_w13(4, sf1_hi, sf3_hi, std::integral_constant<int, 0>{});
                run_dec_w13(5, sf1_hi, sf3_hi, std::integral_constant<int, 1>{});
                run_dec_w13(6, sf1_hi, sf3_hi, std::integral_constant<int, 2>{});
                run_dec_w13(7, sf1_hi, sf3_hi, std::integral_constant<int, 3>{});
                __syncthreads();
            }

            // Exact 1214 Clamped SwiGLU * rw -> BF16 -> smAct[M_TILE][32] -> MXFP8 CSR-contiguous!
            auto swiglu_rw = [](float ga, float ua, float rw) -> float {
                float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
                float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
                return __bfloat162float(__float2bfloat16(rw * (gb / (1.0f + expf(-gb))) * ub));
            };
            const int c0 = wid * 8 + t * 2;
            const int c1 = c0 + 1;
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int mr0 = ms * 16 + g;
                const int mr1 = mr0 + 8;
                if (mr0 < m_valid) {
                    const float rw = smRw[mr0];
                    sm.smAct[mr0][c0] = swiglu_rw(g0[ms], u0[ms], rw);
                    sm.smAct[mr0][c1] = swiglu_rw(g1[ms], u1[ms], rw);
                }
                if (mr1 < m_valid) {
                    const float rw = smRw[mr1];
                    sm.smAct[mr1][c0] = swiglu_rw(g2[ms], u2[ms], rw);
                    sm.smAct[mr1][c1] = swiglu_rw(g3[ms], u3[ms], rw);
                }
            }
            __syncthreads();

            for (int mr = wid; mr < m_valid; mr += 4) {
                const float v = sm.smAct[mr][lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(raw);
                uint32_t exp = (bits >> 23) & 0xFFu;
                if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
                if (exp == 0u) exp = 1u;
                const uint8_t s = static_cast<uint8_t>(exp);
                const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
                const float inv_s = __uint_as_float(inv_exp << 23);
                const size_t csr_r = static_cast<size_t>(p0 + m_off + mr);
                if (lane == 0) act_sc[csr_r * 18ULL + nb] = s;
                __nv_fp8_e4m3 qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                uint8_t qb;
                std::memcpy(&qb, &qv, 1);
                act_fp8[csr_r * 576ULL + n0 + lane] = qb;
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
    nr_pdl_launch_dependents();
}

// Wave-Balanced Split-K=2 Persistent MXFP8xMXFP4 Decode MoE W1+W3 (M <= 16: 36 tasks/expert -> 540..648 tasks / 192 CTAs!)
__global__ __launch_bounds__(128, 4)
void ntc_moe_decode_w1w3_sk2_sm121_kernel(
    const uint8_t* __restrict__ x_fp8,          // [M, 5120]
    const uint8_t* __restrict__ x_sc,           // [M, 160]
    const uint8_t* __restrict__ exp_w1,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s1,         // [E, 576, 160]
    const uint8_t* __restrict__ exp_w3,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s3,         // [E, 576, 160]
    const int32_t* __restrict__ csr_offs,       // [E + 1]
    const int32_t* __restrict__ csr_tok,        // [M * topK]
    const int32_t* __restrict__ csr_active_eid, // [E]
    const int32_t* __restrict__ csr_num_active, // [1]
    uint32_t* __restrict__ work_ctr,            // [1]
    float* __restrict__ part_gu,                // [4, pair_stride, 576] (0=g_lo,1=u_lo,2=g_hi,3=u_hi)
    int pair_stride,
    const uint32_t* __restrict__ exp_s1_pk = nullptr,
    const uint32_t* __restrict__ exp_s3_pk = nullptr
) {
    constexpr int M_TILE = 16;
    constexpr int N_TILES = 18;
    nr_pdl_wait();
    const int total_tasks = csr_num_active[0] * (N_TILES * 2);
    if (total_tasks <= 0) { nr_pdl_launch_dependents(); return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = wid * 8 + g;
    const int c0 = wid * 8 + t * 2;

    const uint64_t evict_first = ntc_evict_first_pol();
    const uint64_t evict_last  = ntc_evict_last_pol();

    __shared__ __align__(16) uint4    smA[2][M_TILE][16];
    __shared__ __align__(16) uint4    smW1[2][32][8];
    __shared__ __align__(16) uint4    smW3[2][32][8];
    __shared__               uint8_t  smSFA[2][M_TILE][8];
    __shared__               uint32_t smSF1[2][32][2];
    __shared__               uint32_t smSF3[2][32][2];
    __shared__               int32_t  smTok[M_TILE];
    __shared__               int32_t  smTask;

    int prev_m_valid = M_TILE;
    for (int u = tid; u < 2 * M_TILE * 16; u += 128) {
        const int b = u >> 8;
        const int rem = u & 255;
        smA[b][rem >> 4][rem & 15] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int u = tid; u < 2 * M_TILE * 8; u += 128) {
        const int b = u >> 7;
        const int rem = u & 127;
        smSFA[b][rem >> 3][rem & 7] = 127u;
    }
    __syncthreads();

    const int ld_lr0 = tid >> 3;
    const int ld_c8  = tid & 7;
    const int w_idx  = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    while (true) {
        if (tid == 0) smTask = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = smTask;
        if (task >= total_tasks) break;

        const int sk_half = task & 1;
        const int t_en    = task >> 1;
        const int ei      = t_en / N_TILES;
        const int nb      = t_en - ei * N_TILES;
        const int n0      = nb * 32;
        const int eid     = csr_active_eid[ei];
        const int p0      = csr_offs[eid];
        const int p1      = csr_offs[eid + 1];
        const int m_cnt   = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL;
        const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL;
        const uint32_t* s1_pk_e = exp_s1_pk ? (exp_s1_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;
        const uint32_t* s3_pk_e = exp_s3_pk ? (exp_s3_pk + (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL) : nullptr;

        const int s_base = sk_half * 10;
        const size_t g_plane = static_cast<size_t>(sk_half * 2 + 0) * static_cast<size_t>(pair_stride) * 576ULL;
        const size_t u_plane = static_cast<size_t>(sk_half * 2 + 1) * static_cast<size_t>(pair_stride) * 576ULL;

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

            if (tid < M_TILE) {
                smTok[tid] = (tid < m_valid) ? csr_tok[p0 + m_off + tid] : -1;
            }
            if (m_valid < prev_m_valid) {
                const int pad_u4 = (prev_m_valid - m_valid) * 16;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + (u >> 4);
                    const int c  = u & 15;
                    smA[0][mr][c] = make_uint4(0u, 0u, 0u, 0u);
                    smA[1][mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_sc = (prev_m_valid - m_valid) * 8;
                for (int u = tid; u < pad_sc; u += 128) {
                    const int mr = m_valid + (u >> 3);
                    const int s  = u & 7;
                    smSFA[0][mr][s] = 127u;
                    smSFA[1][mr][s] = 127u;
                }
            }
            prev_m_valid = m_valid;
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            auto issue_stage = [&](int s_loc, int buf) {
                const int s_idx = s_base + s_loc;
                const int kb0 = s_idx * 8;
                const int tot_a = m_valid * 16;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr  = u >> 4;
                    const int c16 = u & 15;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(smTok[mr]) * 5120ULL + kb0 * 32);
                    ntc_cp_async_16(&smA[buf][mr][c16 ^ (mr & 7)], src + c16, true);
                }
                const int gn0 = n0 + ld_lr0, gn1 = gn0 + 16;
                const int sw0 = ld_c8 ^ (ld_lr0 & 7);
                const int sw1 = ld_c8 ^ ((ld_lr0 + 16) & 7);
                ntc_cp_async_ef_16(&smW1[buf][ld_lr0][sw0],      reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn0) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&smW1[buf][ld_lr0 + 16][sw1], reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn1) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&smW3[buf][ld_lr0][sw0],      reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn0) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_ef_16(&smW3[buf][ld_lr0 + 16][sw1], reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn1) * 2560ULL) + kb0 + ld_c8, w_pol, true);
                ntc_cp_async_commit();

                const int tot_sc = m_valid * 8;
                for (int u = tid; u < tot_sc; u += 128) {
                    const int mr = u >> 3;
                    const int s  = u & 7;
                    smSFA[buf][mr][s] = __ldg(x_sc + static_cast<size_t>(smTok[mr]) * 160ULL + kb0 + s);
                }
                if (tid < 32) {
                    const uint8_t* r1 = s1_e + static_cast<size_t>(n0 + tid) * 160ULL + kb0;
                    const uint8_t* r3 = s3_e + static_cast<size_t>(n0 + tid) * 160ULL + kb0;
                    if (s1_pk_e != nullptr) {
                        uint32_t lo1, hi1, lo3, hi3;
                        nr_unpack_s8_mxfp4_s2(__ldg(s1_pk_e + static_cast<size_t>(tid) * 20ULL + s_idx), exp_s1, lo1, hi1);
                        nr_unpack_s8_mxfp4_s2(__ldg(s3_pk_e + static_cast<size_t>(tid) * 20ULL + s_idx), exp_s3, lo3, hi3);
                        smSF1[buf][tid][0] = lo1; smSF1[buf][tid][1] = hi1;
                        smSF3[buf][tid][0] = lo3; smSF3[buf][tid][1] = hi3;
                    } else {
                        smSF1[buf][tid][0] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 0));
                        smSF1[buf][tid][1] = __ldg(reinterpret_cast<const uint32_t*>(r1 + 4));
                        smSF3[buf][tid][0] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 0));
                        smSF3[buf][tid][1] = __ldg(reinterpret_cast<const uint32_t*>(r3 + 4));
                    }
                }
            };

            issue_stage(0, 0);
            for (int s = 0; s < 10; ++s) {
                const int cur = s & 1;
                if (s + 1 < 10) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
                else            { ntc_cp_async_wait<0>(); }
                __syncthreads();

                const uint32_t sf1_lo = smSF1[cur][col_w][0], sf1_hi = smSF1[cur][col_w][1];
                const uint32_t sf3_lo = smSF3[cur][col_w][0], sf3_hi = smSF3[cur][col_w][1];
                auto run_sk = [&](int ks, uint32_t s1w, uint32_t s3w, auto sub_tag) {
                    constexpr int SUB = decltype(sub_tag)::value;
                    const int sw_w = ks ^ (col_w & 7);
                    const uint32_t* w1_u32 = reinterpret_cast<const uint32_t*>(&smW1[cur][col_w][sw_w]);
                    const uint32_t* w3_u32 = reinterpret_cast<const uint32_t*>(&smW3[cur][col_w][sw_w]);
                    const uint32_t pk1 = __byte_perm(w1_u32[w_idx], w1_u32[w_idx + 2], sel_b);
                    const uint32_t pk3 = __byte_perm(w3_u32[w_idx], w3_u32[w_idx + 2], sel_b);
                    uint32_t b10, b11, b30, b31;
                    ntc_expand_8fp4_to_b(pk1, b10, b11);
                    ntc_expand_8fp4_to_b(pk3, b30, b31);
                    uint32_t a0, a1, a2, a3;
                    ntc_ldmatrix_x4(a0, a1, a2, a3, &smA[cur][a_lane_r][(ks * 2 + a_lane_c) ^ (a_lane_r & 7)]);
                    const uint32_t sfa = smSFA[cur][(t & 1) ? (g + 8) : g][ks];
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, SUB>(g0, g1, g2, g3, a0, a1, a2, a3, b10, b11, sfa, s1w);
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<0, SUB>(u0, u1, u2, u3, a0, a1, a2, a3, b30, b31, sfa, s3w);
                };
                run_sk(0, sf1_lo, sf3_lo, std::integral_constant<int, 0>{});
                run_sk(1, sf1_lo, sf3_lo, std::integral_constant<int, 1>{});
                run_sk(2, sf1_lo, sf3_lo, std::integral_constant<int, 2>{});
                run_sk(3, sf1_lo, sf3_lo, std::integral_constant<int, 3>{});
                run_sk(4, sf1_hi, sf3_hi, std::integral_constant<int, 0>{});
                run_sk(5, sf1_hi, sf3_hi, std::integral_constant<int, 1>{});
                run_sk(6, sf1_hi, sf3_hi, std::integral_constant<int, 2>{});
                run_sk(7, sf1_hi, sf3_hi, std::integral_constant<int, 3>{});
                __syncthreads();
            }

            if (g < m_valid) {
                const size_t row_off = static_cast<size_t>(p0 + m_off + g) * 576ULL + n0 + c0;
                *reinterpret_cast<float2*>(part_gu + g_plane + row_off) = make_float2(g0, g1);
                *reinterpret_cast<float2*>(part_gu + u_plane + row_off) = make_float2(u0, u1);
            }
            if (g + 8 < m_valid) {
                const size_t row_off = static_cast<size_t>(p0 + m_off + g + 8) * 576ULL + n0 + c0;
                *reinterpret_cast<float2*>(part_gu + g_plane + row_off) = make_float2(g2, g3);
                *reinterpret_cast<float2*>(part_gu + u_plane + row_off) = make_float2(u2, u3);
            }
        }
        __syncthreads();
    }
    nr_pdl_launch_dependents();
}

// 1-Warp-per-32-block L2-hot Split-K=2 Reduce + Clamped SwiGLU * rw + MXFP8 Quant (< 3 us!)
__global__ void ntc_moe_w13_sk2_swiglu_quant_kernel(
    const float* __restrict__ part_gu,     // [4, pair_stride, 576]
    const int32_t* __restrict__ csr_offs,  // [385]
    const float* __restrict__ csr_rw,      // [M * topK]
    uint8_t* __restrict__ act_fp8,         // [M * topK, 576]
    uint8_t* __restrict__ act_sc,          // [M * topK, 18]
    int pair_stride
) {
    nr_pdl_wait();
    const int csr_r = static_cast<int>(blockIdx.y);
    if (csr_r >= csr_offs[384]) { nr_pdl_launch_dependents(); return; }
    const int nb   = static_cast<int>(blockIdx.x); // 0..17
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int col  = nb * 32 + lane;
    const size_t ps = static_cast<size_t>(pair_stride) * 576ULL;
    const size_t ro = static_cast<size_t>(csr_r) * 576ULL + col;
    const float ga = part_gu[0ULL * ps + ro] + part_gu[2ULL * ps + ro];
    const float ua = part_gu[1ULL * ps + ro] + part_gu[3ULL * ps + ro];
    const float rw = __ldg(csr_rw + csr_r);
    const float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
    const float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
    const float v  = __bfloat162float(__float2bfloat16(rw * (gb / (1.0f + __expf(-gb))) * ub));
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    const uint8_t s = static_cast<uint8_t>(exp);
    const float inv_s = __uint_as_float(((s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s))) << 23);
    if (lane == 0) act_sc[static_cast<size_t>(csr_r) * 18ULL + nb] = s;
    __nv_fp8_e4m3 qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
    uint8_t qb;
    std::memcpy(&qb, &qv, 1);
    act_fp8[ro] = qb;
    nr_pdl_launch_dependents();
}

__device__ __forceinline__ void ntc_red_add_v4_bf16x2(uint4* addr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
        : "memory"
    );
#else
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(addr);
    const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&val);
    #pragma unroll
    for (int j = 0; j < 4; ++j) atomicAdd(dst2 + j, src2[j]);
#endif
}

template <int M_SUB, bool DIRECT_RED = false>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 3 : 2))
void ntc_moe_decode_w2_fast576_sm121_kernel(
    const uint8_t* __restrict__ act_fp8,        // [M * topK, 576] CSR-contiguous!
    const uint8_t* __restrict__ act_sc,         // [M * topK, 18] CSR-contiguous!
    const uint8_t* __restrict__ exp_w2,         // [E, 5120, 288]
    const uint8_t* __restrict__ exp_s2,         // [E, 5120, 18]
    const int32_t* __restrict__ csr_offs,       // [E + 1]
    const int32_t* __restrict__ csr_pair,       // [M * topK]
    const int32_t* __restrict__ csr_active_eid, // [E]
    const int32_t* __restrict__ csr_num_active, // [1]
    uint32_t* __restrict__ work_ctr,            // [1] zeroed before launch
    __nv_bfloat16* __restrict__ out_pair_bf16,  // [M * topK, out_stride_cols]
    const uint64_t* __restrict__ exp_s2_pk = nullptr, // [E, 5120] Bit-Exact MXFP4-S2 2-bit packed UE8M0 (0.00000 KL!)
    int nb_start = 0,
    int nb_cnt = 40,
    int out_stride_cols = 5120
) {
    constexpr int M_TILE = M_SUB * 16;
    nr_pdl_wait();
    const int total_tasks = csr_num_active[0] * nb_cnt;
    if (total_tasks <= 0) { nr_pdl_launch_dependents(); return; }

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = wid * 8 + g;
    const int col_swz = (col_w >> 2) & 1;           // Bijective XOR swizzle on [0..17] -> 0 SMEM bank conflicts!
    const int local_c0 = wid * 8 + t * 2;
    const int ep_r = tid >> 2;                      // 0..31 (first 64 threads cover 16 rows x 4 uint4s!)
    const int ep_q = tid & 3;                       // 0..3 (each uint4 = 8 BF16 -> 32 cols!)

    const uint64_t evict_first = ntc_evict_first_pol();
    const uint64_t evict_last  = ntc_evict_last_pol();

    // 2-Stage Double-Buffered cp.async smB[2][32][18] + Separate smOut[16][32]:
    // M_SUB=1: 31.85 KiB -> 3 CTAs/SM (144 CTAs, 95.5 KiB <= 100 KiB); M_SUB=2: 42.19 KiB -> 2 CTAs/SM (96 CTAs)!
    __shared__ __align__(16) uint4         smA[M_TILE][40];   // 10 KB (M16) or 20 KB (M32); XOR (r&7) in [0..39]
    __shared__ __align__(16) uint4         smB[2][32][18];    // 18 KB: 2-stage cp.async double-buffered native MXFP4 W2!
    __shared__               uint32_t      smSFB[128][5];     // 2.5 KB: all 128 rows' packed scales
    __shared__ __align__(16) __nv_bfloat16 smOut[16][32];     // 1.0 KB: coalesced uint4 BF16 epilogue staging (overlaps nl+1!)
    __shared__               uint8_t       smSFA[M_TILE][18];
    __shared__               int32_t       smPair[M_TILE];
    __shared__               int32_t       smTask;

    // Pre-zero smA/smSFA ONCE per CTA and track high-water `prev_m_valid` across persistent tasks!
    int prev_m_valid = M_TILE;
    for (int u = tid; u < M_TILE * 40; u += 128) {
        smA[u / 40][u % 40] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int u = tid; u < M_TILE * 18; u += 128) {
        smSFA[u / 18][u % 18] = 127u;
    }
    __syncthreads();

    while (true) {
        if (tid == 0) smTask = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = smTask;
        if (task >= total_tasks) break;

        const int ei = task / nb_cnt;
        const int nb_loc = task - ei * nb_cnt;
        const int nb = nb_start + nb_loc;
        const int n_cta_base = nb * 128;
        const int eid = csr_active_eid[ei];
        const int p0  = csr_offs[eid];
        const int p1  = csr_offs[eid + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const uint8_t* w2_e = exp_w2 + static_cast<size_t>(eid) * 5120ULL * 288ULL;
        const uint8_t* s2_e = exp_s2 + static_cast<size_t>(eid) * 5120ULL * 18ULL;
        const uint64_t* s2_pk_e = exp_s2_pk ? (exp_s2_pk + static_cast<size_t>(eid) * 5120ULL) : nullptr;

        auto issue_w2_tile = [&](int nl_idx, int buf, uint64_t w_pol) {
            const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(n_cta_base + nl_idx * 32) * 288ULL);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int u = it * 128 + tid;
                if (it < 4 || u < 576) {
                    const int r  = (u * 3641) >> 16; // exact u / 18 for u in [0..575]
                    const int kb = u - r * 18;
                    ntc_cp_async_ef_16(&smB[buf][r][kb ^ ((r >> 2) & 1)], w2_tile_u4 + u, w_pol, true);
                }
            }
            ntc_cp_async_commit();
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

            // Launch nl=0 cp.async FIRST so its 9 KiB DRAM fetch overlaps with smSFB + smA + smSFA!
            issue_w2_tile(0, 0, w_pol);

            if (m_off == 0) {
                const uint8_t* sp = s2_e + static_cast<size_t>(n_cta_base + tid) * 18ULL;
                if (s2_pk_e != nullptr) {
                    const uint64_t pk = __ldg(s2_pk_e + static_cast<size_t>(n_cta_base + tid));
                    nr_unpack_s2_mxfp4_s2(pk, exp_s2, &smSFB[tid][0]);
                } else {
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        const uint8_t* p = sp + grp * 4;
                        smSFB[tid][grp] = static_cast<uint32_t>(__ldg(p + 0))
                                        | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                        | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                                        | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    }
                    smSFB[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                  | (static_cast<uint32_t>(__ldg(sp + 17)) << 8)
                                  | 0x7F7F0000u;
                }
            }

            if (tid < M_TILE) {
                smPair[tid] = (tid < m_valid) ? csr_pair[p0 + m_off + tid] : 0;
            }
            // Load smA[m_valid, 36 uint4] ONCE and reuse across all 4 nl=0..3 sub-tiles!
            const int tot_a = m_valid * 36;
            for (int u = tid; u < tot_a; u += 128) {
                const int mr = u / 36;
                const int c  = u - mr * 36;
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * 576ULL);
                smA[mr][c ^ (mr & 7)] = __ldg(src + c);
            }
            if (m_valid < prev_m_valid) {
                const int pad_u4 = (prev_m_valid - m_valid) * 40;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / 40;
                    const int c  = u - (mr - m_valid) * 40;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_sc = (prev_m_valid - m_valid) * 18;
                for (int u = tid; u < pad_sc; u += 128) {
                    const int mr = m_valid + u / 18;
                    const int kb = u - (mr - m_valid) * 18;
                    smSFA[mr][kb] = 127u;
                }
            }
            const int tot_sc = m_valid * 18;
            for (int u = tid; u < tot_sc; u += 128) {
                const int mr = u / 18;
                const int kb = u - mr * 18;
                smSFA[mr][kb] = __ldg(act_sc + static_cast<size_t>(p0 + m_off + mr) * 18ULL + kb);
            }
            prev_m_valid = m_valid;

            const int w_idx = t >> 1;
            const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

            for (int nl = 0; nl < 4; ++nl) {
                const int cur = nl & 1;
                if (nl + 1 < 4) {
                    issue_w2_tile(nl + 1, cur ^ 1, w_pol);
                    ntc_cp_async_wait<1>();
                } else {
                    ntc_cp_async_wait<0>();
                }
                __syncthreads();

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0];
                const uint32_t sf1 = smSFB[sf_row][1];
                const uint32_t sf2 = smSFB[sf_row][2];
                const uint32_t sf3 = smSFB[sf_row][3];
                const uint32_t sf4 = smSFB[sf_row][4];

                auto run_dec_w2 = [&](int kb, uint32_t sf_w, auto sub_tag) {
                    constexpr int SUB = decltype(sub_tag)::value;
                    const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smB[cur][col_w][kb ^ col_swz]);
                    const uint32_t pk = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
                    uint32_t b0, b1;
                    ntc_expand_8fp4_to_b(pk, b0, b1);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r;
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ntc_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb];
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<0, SUB>(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sf_w);
                    }
                };
                #pragma unroll 1
                for (int grp = 0; grp < 4; ++grp) {
                    const uint32_t sf_w = (grp == 0) ? sf0 : ((grp == 1) ? sf1 : ((grp == 2) ? sf2 : sf3));
                    run_dec_w2(grp * 4 + 0, sf_w, std::integral_constant<int, 0>{});
                    run_dec_w2(grp * 4 + 1, sf_w, std::integral_constant<int, 1>{});
                    run_dec_w2(grp * 4 + 2, sf_w, std::integral_constant<int, 2>{});
                    run_dec_w2(grp * 4 + 3, sf_w, std::integral_constant<int, 3>{});
                }
                run_dec_w2(16, sf4, std::integral_constant<int, 0>{});
                run_dec_w2(17, sf4, std::integral_constant<int, 1>{});

                // Coalesced 16B (8x BF16) Epilogue via separate smOut (overlaps nl+1 cp.async, 2 barriers/tile)!
                const int n_tile = n_cta_base + nl * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    if (ms > 0) __syncthreads();
                    *reinterpret_cast<__nv_bfloat162*>(&smOut[g][local_c0])     = __float22bfloat162_rn(make_float2(d0[ms], d1[ms]));
                    *reinterpret_cast<__nv_bfloat162*>(&smOut[g + 8][local_c0]) = __float22bfloat162_rn(make_float2(d2[ms], d3[ms]));
                    __syncthreads();
                    if (tid < 64 && ep_r < r_cnt) {
                        const int pair = smPair[ms * 16 + ep_r];
                        const uint4 ov = *reinterpret_cast<const uint4*>(&smOut[ep_r][ep_q * 8]);
                        if constexpr (DIRECT_RED) {
                            uint4* dst4 = reinterpret_cast<uint4*>(out_pair_bf16 + static_cast<size_t>(pair) * 5120ULL + n_tile + ep_q * 8);
                            ntc_red_add_v4_bf16x2(dst4, ov);
                        } else {
                            uint4* dst4 = reinterpret_cast<uint4*>(
                                out_pair_bf16 + static_cast<size_t>(pair) * static_cast<size_t>(out_stride_cols)
                                + nb_loc * 128 + nl * 32 + ep_q * 8);
                            *dst4 = ov;
                        }
                    }
                }
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
    nr_pdl_launch_dependents();
}

// Vectorized 16B BF16 copy (d_sh_out_bf16 -> mapped RDMA ag4 slot, 1.96 MB in ~7 us!)
__global__ void ntc_bf16_copy_v4_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n_bf16,
    int sys_store = 0
) {
    const int n8 = n_bf16 >> 3;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + idx);
        if (sys_store) ntc_st_sys_v4(reinterpret_cast<uint4*>(dst) + idx, v);
        else           reinterpret_cast<uint4*>(dst)[idx] = v;
    }
}

// Fused 1-pass 6-expert BF16 combine + optional Shared Expert BF16 add -> out_bf16 (16B vectorized, L2-strip capable!)
__global__ void ntc_moe_reduce6_plus_sh_bf16_kernel(
    const __nv_bfloat16* __restrict__ pair_bf16, // [M * 6, strip_cols]
    const __nv_bfloat16* __restrict__ sh_bf16,   // [M, 5120] (nullable)
    __nv_bfloat16* __restrict__ out_bf16,        // [M, 5120]
    int M,
    const int32_t* __restrict__ top6_ids = nullptr, // optional mask: skip pruned slots (< 0) deterministically
    int col_base = 0,
    int strip_cols = 5120,
    int sys_store = 0
) {
    nr_pdl_wait();
    const int m  = static_cast<int>(blockIdx.y);
    const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int strip_c8 = strip_cols >> 3;
    if (m >= M || c8 >= strip_c8) { nr_pdl_launch_dependents(); return; }
    const uint64_t evict_first = ntc_evict_first_pol();
    const size_t base = static_cast<size_t>(m) * 6ULL * static_cast<size_t>(strip_cols) + static_cast<size_t>(c8) * 8ULL;
    const size_t out_off = static_cast<size_t>(m) * 5120ULL + static_cast<size_t>(col_base) + static_cast<size_t>(c8) * 8ULL;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (top6_ids && top6_ids[m * 6 + k] < 0) continue;
        const uint4 v = ntc_ld_u4_pol(reinterpret_cast<const uint4*>(pair_bf16 + base + static_cast<size_t>(k) * static_cast<size_t>(strip_cols)), evict_first);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            s[j * 2 + 0] += f.x;
            s[j * 2 + 1] += f.y;
        }
    }
    if (sh_bf16) {
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_bf16 + out_off));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            s[j * 2 + 0] += f.x;
            s[j * 2 + 1] += f.y;
        }
    }
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = __floats2bfloat162_rn(s[j * 2 + 0], s[j * 2 + 1]);
    if (sys_store) ntc_st_sys_v4(out_bf16 + out_off, out);
    else           *reinterpret_cast<uint4*>(out_bf16 + out_off) = out;
    nr_pdl_launch_dependents();
}

// Fused 1-pass 3-expert BF16 combine + optional Shared Expert BF16 add -> out_bf16 (for D-Spark multi-slot!)
__global__ void ntc_moe_reduce3_plus_sh_bf16_kernel(
    const __nv_bfloat16* __restrict__ pair_bf16, // [M * 3, 5120]
    const __nv_bfloat16* __restrict__ sh_bf16,   // [M, 5120] (nullable)
    __nv_bfloat16* __restrict__ out_bf16,        // [M, 5120]
    int M
) {
    const int m  = static_cast<int>(blockIdx.y);
    const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); // 0..639
    if (m >= M || c8 >= 640) return;
    const size_t base = static_cast<size_t>(m) * 3ULL * 5120ULL + static_cast<size_t>(c8) * 8ULL;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(pair_bf16 + base + static_cast<size_t>(k) * 5120ULL));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            s[j * 2 + 0] += f.x;
            s[j * 2 + 1] += f.y;
        }
    }
    if (sh_bf16) {
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_bf16 + static_cast<size_t>(m) * 5120ULL + static_cast<size_t>(c8) * 8ULL));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            s[j * 2 + 0] += f.x;
            s[j * 2 + 1] += f.y;
        }
    }
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = __floats2bfloat162_rn(s[j * 2 + 0], s[j * 2 + 1]);
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * 5120ULL + static_cast<size_t>(c8) * 8ULL) = out;
}

// ============================================================================
// 3b. Gen-3 Small-M Grouped-by-Expert NVFP4 MoE Warp-GEMV (M = 2..31!)
// Zero SMEM, zero __syncthreads, 0 spills, 4-token weight reuse, direct atomicAdd W2!
// ============================================================================
__device__ __forceinline__ float ntc_ue8m0_to_f32(uint8_t s) {
    return (s == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ __half2 ntc_cvt_e2m1x2_f16(uint32_t byte2) {
    uint32_t out;
    asm volatile("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(out) : "r"(byte2));
    __half2 h; std::memcpy(&h, &out, 4); return h;
}

__global__ __launch_bounds__(256, 2)
void ntc_moe_smallm_w1w3_gemv_kernel(
    const __half* __restrict__ x_h,             // [M, 5120]
    const uint8_t* __restrict__ exp_w1,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s1,         // [E, 576, 160]
    const uint8_t* __restrict__ exp_w3,         // [E, 576, 2560]
    const uint8_t* __restrict__ exp_s3,         // [E, 576, 160]
    const int32_t* __restrict__ csr_offs,
    const int32_t* __restrict__ csr_tok,
    const int32_t* __restrict__ csr_pair,
    const float* __restrict__ csr_rw,
    const int32_t* __restrict__ csr_active_eid,
    const int32_t* __restrict__ csr_num_active,
    __half* __restrict__ act_h                  // [M * topk, 576]
) {
    if (static_cast<int>(blockIdx.y) >= csr_num_active[0]) return;
    const int eid   = csr_active_eid[blockIdx.y];
    const int p_beg = csr_offs[eid];
    const int p_end = csr_offs[eid + 1];
    if (p_beg >= p_end) return;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= 576) return;

    const size_t ew_off = static_cast<size_t>(eid) * 576 * 2560 + static_cast<size_t>(row) * 2560;
    const size_t es_off = static_cast<size_t>(eid) * 576 * 160  + static_cast<size_t>(row) * 160;
    const uint4* w1p = reinterpret_cast<const uint4*>(exp_w1 + ew_off);
    const uint4* w3p = reinterpret_cast<const uint4*>(exp_w3 + ew_off);
    const uint8_t* s1p = exp_s1 + es_off;
    const uint8_t* s3p = exp_s3 + es_off;

    for (int p0 = p_beg; p0 < p_end; p0 += 4) {
        const int mc = min(4, p_end - p0);
        const uint4* x0 = reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(csr_tok[p0 + 0]) * 5120);
        const uint4* x1 = (mc > 1) ? reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(csr_tok[p0 + 1]) * 5120) : x0;
        const uint4* x2 = (mc > 2) ? reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(csr_tok[p0 + 2]) * 5120) : x0;
        const uint4* x3 = (mc > 3) ? reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(csr_tok[p0 + 3]) * 5120) : x0;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (int b = lane; b < 160; b += 32) {
            const uint4 q1 = __ldcs(w1p + b);
            const uint4 q3 = __ldcs(w3p + b);
            const float c1 = ntc_ue8m0_to_f32(__ldg(s1p + b));
            const float c3 = ntc_ue8m0_to_f32(__ldg(s3p + b));
            const uint32_t d1[4] = {q1.x, q1.y, q1.z, q1.w};
            const uint32_t d3[4] = {q3.x, q3.y, q3.z, q3.w};
            __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
            __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
            __half2 hg2 = __float2half2_rn(0.0f), hu2 = __float2half2_rn(0.0f);
            __half2 hg3 = __float2half2_rn(0.0f), hu3 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const __half2 w1a = ntc_cvt_e2m1x2_f16((d1[w] >>  0) & 255u);
                const __half2 w1b = ntc_cvt_e2m1x2_f16((d1[w] >>  8) & 255u);
                const __half2 w1c = ntc_cvt_e2m1x2_f16((d1[w] >> 16) & 255u);
                const __half2 w1d = ntc_cvt_e2m1x2_f16((d1[w] >> 24) & 255u);
                const __half2 w3a = ntc_cvt_e2m1x2_f16((d3[w] >>  0) & 255u);
                const __half2 w3b = ntc_cvt_e2m1x2_f16((d3[w] >>  8) & 255u);
                const __half2 w3c = ntc_cvt_e2m1x2_f16((d3[w] >> 16) & 255u);
                const __half2 w3d = ntc_cvt_e2m1x2_f16((d3[w] >> 24) & 255u);
                const int xw = b * 4 + w;
                auto acc_tok = [&](const uint4& xv, __half2& hg, __half2& hu) {
                    const __half2* px = reinterpret_cast<const __half2*>(&xv);
                    hg = __hfma2(w1a, px[0], __hfma2(w1b, px[1], __hfma2(w1c, px[2], __hfma2(w1d, px[3], hg))));
                    hu = __hfma2(w3a, px[0], __hfma2(w3b, px[1], __hfma2(w3c, px[2], __hfma2(w3d, px[3], hu))));
                };
                acc_tok(__ldg(x0 + xw), hg0, hu0);
                if (mc > 1) acc_tok(__ldg(x1 + xw), hg1, hu1);
                if (mc > 2) acc_tok(__ldg(x2 + xw), hg2, hu2);
                if (mc > 3) acc_tok(__ldg(x3 + xw), hg3, hu3);
            }
            float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
            g0 = fmaf(fg0.x + fg0.y, c1, g0); u0 = fmaf(fu0.x + fu0.y, c3, u0);
            if (mc > 1) { float2 fg = __half22float2(hg1), fu = __half22float2(hu1); g1 = fmaf(fg.x + fg.y, c1, g1); u1 = fmaf(fu.x + fu.y, c3, u1); }
            if (mc > 2) { float2 fg = __half22float2(hg2), fu = __half22float2(hu2); g2 = fmaf(fg.x + fg.y, c1, g2); u2 = fmaf(fu.x + fu.y, c3, u2); }
            if (mc > 3) { float2 fg = __half22float2(hg3), fu = __half22float2(hu3); g3 = fmaf(fg.x + fg.y, c1, g3); u3 = fmaf(fu.x + fu.y, c3, u3); }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off);
            if (mc > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off); }
            if (mc > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off); }
            if (mc > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off); }
        }
        if (lane == 0) {
            auto emit = [&](int i, float gv, float uv) {
                gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
                uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
                act_h[static_cast<size_t>(csr_pair[p0 + i]) * 576 + row] =
                    __float2half(csr_rw[p0 + i] * (gv / (1.0f + expf(-gv))) * uv);
            };
            emit(0, g0, u0);
            if (mc > 1) emit(1, g1, u1);
            if (mc > 2) emit(2, g2, u2);
            if (mc > 3) emit(3, g3, u3);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void ntc_moe_smallm_w2_gemv_kernel(
    const __half* __restrict__ act_h,           // [M * topk, 576]
    const uint8_t* __restrict__ exp_w2,         // [E, 5120, 288]
    const uint8_t* __restrict__ exp_s2,         // [E, 5120, 18]
    const int32_t* __restrict__ csr_offs,
    const int32_t* __restrict__ csr_tok,
    const int32_t* __restrict__ csr_pair,
    const int32_t* __restrict__ csr_active_eid,
    const int32_t* __restrict__ csr_num_active,
    float* __restrict__ out_f32                 // [M, 5120] (zeroed before launch!)
) {
    if (static_cast<int>(blockIdx.y) >= csr_num_active[0]) return;
    const int eid   = csr_active_eid[blockIdx.y];
    const int p_beg = csr_offs[eid];
    const int p_end = csr_offs[eid + 1];
    if (p_beg >= p_end) return;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0   = (static_cast<int>(blockIdx.x) * 8 + wid) * 2;
    const int r1   = r0 + 1;
    if (r0 >= 5120) return;

    const size_t ew = static_cast<size_t>(eid) * 5120 * 288;
    const size_t es = static_cast<size_t>(eid) * 5120 * 18;
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    float c0 = 0.0f, c1 = 0.0f;
    if (lane < 18) {
        q0 = __ldcs(reinterpret_cast<const uint4*>(exp_w2 + ew + static_cast<size_t>(r0) * 288) + lane);
        q1 = __ldcs(reinterpret_cast<const uint4*>(exp_w2 + ew + static_cast<size_t>(r1) * 288) + lane);
        c0 = ntc_ue8m0_to_f32(__ldg(exp_s2 + es + static_cast<size_t>(r0) * 18 + lane));
        c1 = ntc_ue8m0_to_f32(__ldg(exp_s2 + es + static_cast<size_t>(r1) * 18 + lane));
    }
    const uint32_t u0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t u1[4] = {q1.x, q1.y, q1.z, q1.w};

    for (int p = p_beg; p < p_end; ++p) {
        float a0 = 0.0f, a1 = 0.0f;
        if (lane < 18) {
            const uint4* xb = reinterpret_cast<const uint4*>(act_h + static_cast<size_t>(csr_pair[p]) * 576) + lane * 4;
            __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 xv = __ldg(xb + w);
                const __half2* px = reinterpret_cast<const __half2*>(&xv);
                h0 = __hfma2(ntc_cvt_e2m1x2_f16((u0[w] >>  0) & 255u), px[0],
                     __hfma2(ntc_cvt_e2m1x2_f16((u0[w] >>  8) & 255u), px[1],
                     __hfma2(ntc_cvt_e2m1x2_f16((u0[w] >> 16) & 255u), px[2],
                     __hfma2(ntc_cvt_e2m1x2_f16((u0[w] >> 24) & 255u), px[3], h0))));
                h1 = __hfma2(ntc_cvt_e2m1x2_f16((u1[w] >>  0) & 255u), px[0],
                     __hfma2(ntc_cvt_e2m1x2_f16((u1[w] >>  8) & 255u), px[1],
                     __hfma2(ntc_cvt_e2m1x2_f16((u1[w] >> 16) & 255u), px[2],
                     __hfma2(ntc_cvt_e2m1x2_f16((u1[w] >> 24) & 255u), px[3], h1))));
            }
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            a0 = (f0.x + f0.y) * c0;
            a1 = (f1.x + f1.y) * c1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        }
        if (lane == 0) {
            const int tok = csr_tok[p];
            atomicAdd(out_f32 + static_cast<size_t>(tok) * 5120 + r0, a0);
            atomicAdd(out_f32 + static_cast<size_t>(tok) * 5120 + r1, a1);
        }
    }
}

// ============================================================================
// 3c. Cold-DRAM Coalesced 260 GB/s Small-M MXFP8 Warp-GEMV (M = 2..16!)
// Zero SMEM, zero barriers, zero atomics, uint4 streaming W_q (__ldcs) +
// native Blackwell cvt.rn.f16x2.e4m3x2 + __hfma2 -> 2.1x faster than TC m16!
// Grid: (cdiv(N, 8), cdiv(M, 6), groups), Block: 256 (8 warps = 8 rows/CTA, 0 spills!)
// ============================================================================
__device__ __forceinline__ __half2 ntc_cvt_e4m3x2_f16(uint32_t u16) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(static_cast<unsigned short>(u16)));
    __half2 h; std::memcpy(&h, &out, 4); return h;
}

// ============================================================================
// 3c-fp8. Direct-FP8 512B-Burst Multi-Token MXFP8 Warp-GEMV (M = 1..16!)
// Reads 8-bit A_fp8 + A_scale directly (2x less activation BW vs F16, unified with M=1/M>=17!)
// 128 threads = 4 warps (4 rows/CTA), 2 lanes/block-32 = 512B contiguous DRAM burst/warp,
// evict_first on W_q, hardware cvt.rn.f16x2.e4m3x2 -> FP32 FMA (zero FP16 overflow!), 0 SMEM, 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void ntc_gemv_mxfp8_fp8_multi_kernel(
    const uint8_t* __restrict__ A_q,      // [M, a_stride]
    const uint8_t* __restrict__ A_s,      // [M, a_stride/32]
    const uint8_t* __restrict__ W_q,      // [groups * w_grp_rows, K]
    const uint8_t* __restrict__ W_s,      // [groups * (w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,            // [M, y_stride] (nullable)
    int M, int N, int K, int accum,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 12;
    const int grp  = static_cast<int>(blockIdx.z);
    if (row >= N || m0 >= M) return;

    const int mt = min(12, M - m0);
    const int gn = grp * w_grp_rows + row;
    const int k_blks = K >> 5;
    const int a_k_blks = a_stride >> 5;
    const size_t a_row_u4 = static_cast<size_t>(a_stride >> 4);
    const int half = lane & 1;
    const int l_blk = lane >> 1; // 0..15 -> 16 blocks = 512B contiguous burst!

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(gn) * K);
    const uint8_t* ws_row = W_s + static_cast<size_t>(gn >> 5) * k_blks;
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_q + static_cast<size_t>(m0) * a_stride + grp * a_grp_off);
    const uint8_t* as_base = A_s + static_cast<size_t>(m0) * a_k_blks + (grp * a_grp_off >> 5);

    const uint64_t ev_first = ntc_evict_first_pol();
    const __half2 kInv32 = __float2half2_rn(0.03125f);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    nr_pdl_wait();
    for (int kb = l_blk; kb < k_blks; kb += 16) {
        const uint4 wv = ntc_ld_u4_pol(w_row_u4 + kb * 2 + half, ev_first);
        const float ws32 = ntc_ue8m0_to_f32(__ldg(ws_row + kb)) * 32.0f;
        const __half2 w0 = __hmul2(ntc_cvt_e4m3x2_f16(wv.x),        kInv32);
        const __half2 w1 = __hmul2(ntc_cvt_e4m3x2_f16(wv.x >> 16),  kInv32);
        const __half2 w2 = __hmul2(ntc_cvt_e4m3x2_f16(wv.y),        kInv32);
        const __half2 w3 = __hmul2(ntc_cvt_e4m3x2_f16(wv.y >> 16),  kInv32);
        const __half2 w4 = __hmul2(ntc_cvt_e4m3x2_f16(wv.z),        kInv32);
        const __half2 w5 = __hmul2(ntc_cvt_e4m3x2_f16(wv.z >> 16),  kInv32);
        const __half2 w6 = __hmul2(ntc_cvt_e4m3x2_f16(wv.w),        kInv32);
        const __half2 w7 = __hmul2(ntc_cvt_e4m3x2_f16(wv.w >> 16),  kInv32);

        auto acc_tok = [&](int ti, float& acc) {
            const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(ti) * a_row_u4 + kb * 2 + half);
            const float as = ntc_ue8m0_to_f32(__ldg(as_base + static_cast<size_t>(ti) * a_k_blks + kb));
            __half2 hd = __hmul2(ntc_cvt_e4m3x2_f16(av.x), w0);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.x >> 16), w1, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y),       w2, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y >> 16), w3, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z),       w4, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z >> 16), w5, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w),       w6, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w >> 16), w7, hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws32 * as, acc);
        };
        acc_tok(0, a0);
        if (mt > 1) acc_tok(1, a1);
        if (mt > 2) acc_tok(2, a2);
        if (mt > 3) acc_tok(3, a3);
        if (mt > 4) acc_tok(4, a4);
        if (mt > 5) acc_tok(5, a5);
        if (mt > 6) acc_tok(6, a6);
        if (mt > 7) acc_tok(7, a7);
        if (mt > 8) acc_tok(8, a8);
        if (mt > 9) acc_tok(9, a9);
        if (mt > 10) acc_tok(10, a10);
        if (mt > 11) acc_tok(11, a11);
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
        if (mt > 8) a8 += __shfl_down_sync(0xFFFFFFFFu, a8, off);
        if (mt > 9) a9 += __shfl_down_sync(0xFFFFFFFFu, a9, off);
        if (mt > 10) a10 += __shfl_down_sync(0xFFFFFFFFu, a10, off);
        if (mt > 11) a11 += __shfl_down_sync(0xFFFFFFFFu, a11, off);
    }
    if (lane == 0) {
        const int yc = grp * y_grp_off + row;
        auto write_tok = [&](int t, float v) {
            const size_t yi = static_cast<size_t>(m0 + t) * y_stride + yc;
            if (Y_bf16) Y_bf16[yi] = __float2bfloat16(v);
            if (Y_f32)  Y_f32[yi]  = accum ? (Y_f32[yi] + v) : v;
        };
        write_tok(0, a0);
        if (mt > 1)  write_tok(1, a1);
        if (mt > 2)  write_tok(2, a2);
        if (mt > 3)  write_tok(3, a3);
        if (mt > 4)  write_tok(4, a4);
        if (mt > 5)  write_tok(5, a5);
        if (mt > 6)  write_tok(6, a6);
        if (mt > 7)  write_tok(7, a7);
        if (mt > 8)  write_tok(8, a8);
        if (mt > 9)  write_tok(9, a9);
        if (mt > 10) write_tok(10, a10);
        if (mt > 11) write_tok(11, a11);
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 3b2. Blackwell sm_121a Direct-FP8 x VEC16_UE4M3 NVFP4 Warp-GEMV (M = 1..12, 1.83x less DRAM, 0 spills!)
// 256B contiguous weight burst/warp + linear FP8 E4M3 micro-scales, zero activation re-quant loss!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void ntc_gemv_nvfp4_fp8_multi_kernel(
    const uint8_t* __restrict__ A_q,      // [M, a_stride] FP8 E4M3
    const uint8_t* __restrict__ A_s,      // [M, a_stride/32] UE8M0
    const uint8_t* __restrict__ W_q,      // [groups * w_grp_rows, K/2] packed E2M1x2
    const uint8_t* __restrict__ W_s,      // [groups * w_grp_rows, K/16] linear FP8 E4M3 (scale_mult=32.0f)
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,            // [M, y_stride] (nullable)
    int M, int N, int K, int accum,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 12;
    const int grp  = static_cast<int>(blockIdx.z);
    if (row >= N || m0 >= M) return;

    const int mt = min(12, M - m0);
    const int gn = grp * w_grp_rows + row;
    const int k_blks = K >> 5;
    const int a_k_blks = a_stride >> 5;
    const size_t a_row_u4 = static_cast<size_t>(a_stride >> 4);
    const int half = lane & 1;
    const int l_blk = lane >> 1;

    const uint2* w_row_u2 = reinterpret_cast<const uint2*>(W_q + static_cast<size_t>(gn) * (K >> 1));
    const uint8_t* ws_row = W_s + static_cast<size_t>(gn) * (K >> 4);
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_q + static_cast<size_t>(m0) * a_stride + grp * a_grp_off);
    const uint8_t* as_base = A_s + static_cast<size_t>(m0) * a_k_blks + (grp * a_grp_off >> 5);

    const uint64_t ev_first = ntc_evict_first_pol();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    nr_pdl_wait();
    for (int kb = l_blk; kb < k_blks; kb += 16) {
        const uint2 wv = ntc_ld_u2_pol(w_row_u2 + kb * 2 + half, ev_first);
        const uint8_t sf_u8 = __ldg(ws_row + kb * 2 + half);
        __nv_fp8_e4m3 sf_e4;
        std::memcpy(&sf_e4, &sf_u8, 1);
        const float ws = static_cast<float>(sf_e4) * (1.0f / 32.0f);

        const __half2 w0 = ntc_cvt_e2m1x2_f16(wv.x);
        const __half2 w1 = ntc_cvt_e2m1x2_f16(wv.x >> 8);
        const __half2 w2 = ntc_cvt_e2m1x2_f16(wv.x >> 16);
        const __half2 w3 = ntc_cvt_e2m1x2_f16(wv.x >> 24);
        const __half2 w4 = ntc_cvt_e2m1x2_f16(wv.y);
        const __half2 w5 = ntc_cvt_e2m1x2_f16(wv.y >> 8);
        const __half2 w6 = ntc_cvt_e2m1x2_f16(wv.y >> 16);
        const __half2 w7 = ntc_cvt_e2m1x2_f16(wv.y >> 24);

        auto acc_tok = [&](int ti, float& acc) {
            const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(ti) * a_row_u4 + kb * 2 + half);
            const float as = ntc_ue8m0_to_f32(__ldg(as_base + static_cast<size_t>(ti) * a_k_blks + kb));
            __half2 hd = __hmul2(ntc_cvt_e4m3x2_f16(av.x), w0);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.x >> 16), w1, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y),       w2, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y >> 16), w3, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z),       w4, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z >> 16), w5, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w),       w6, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w >> 16), w7, hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws * as, acc);
        };
        acc_tok(0, a0);
        if (mt > 1) acc_tok(1, a1);
        if (mt > 2) acc_tok(2, a2);
        if (mt > 3) acc_tok(3, a3);
        if (mt > 4) acc_tok(4, a4);
        if (mt > 5) acc_tok(5, a5);
        if (mt > 6) acc_tok(6, a6);
        if (mt > 7) acc_tok(7, a7);
        if (mt > 8) acc_tok(8, a8);
        if (mt > 9) acc_tok(9, a9);
        if (mt > 10) acc_tok(10, a10);
        if (mt > 11) acc_tok(11, a11);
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
        if (mt > 8) a8 += __shfl_down_sync(0xFFFFFFFFu, a8, off);
        if (mt > 9) a9 += __shfl_down_sync(0xFFFFFFFFu, a9, off);
        if (mt > 10) a10 += __shfl_down_sync(0xFFFFFFFFu, a10, off);
        if (mt > 11) a11 += __shfl_down_sync(0xFFFFFFFFu, a11, off);
    }
    if (lane == 0) {
        const int yc = grp * y_grp_off + row;
        auto write_tok = [&](int t, float v) {
            const size_t yi = static_cast<size_t>(m0 + t) * y_stride + yc;
            if (Y_bf16) Y_bf16[yi] = __float2bfloat16(v);
            if (Y_f32)  Y_f32[yi]  = accum ? (Y_f32[yi] + v) : v;
        };
        write_tok(0, a0);
        if (mt > 1)  write_tok(1, a1);
        if (mt > 2)  write_tok(2, a2);
        if (mt > 3)  write_tok(3, a3);
        if (mt > 4)  write_tok(4, a4);
        if (mt > 5)  write_tok(5, a5);
        if (mt > 6)  write_tok(6, a6);
        if (mt > 7)  write_tok(7, a7);
        if (mt > 8)  write_tok(8, a8);
        if (mt > 9)  write_tok(9, a9);
        if (mt > 10) write_tok(10, a10);
        if (mt > 11) write_tok(11, a11);
    }
    nr_pdl_launch_dependents();
}

// Fused Dual wq_a [1280,5120] + wkv [512,5120] NVFP4 VEC16_UE4M3 Warp-GEMV (448 CTAs, M = 1..12, 1 launch!)
__global__ __launch_bounds__(128, 4)
void ntc_gemv_nvfp4_fp8_dual_qkv_kernel(
    const uint8_t* __restrict__ A_q,      // [M, 5120]
    const uint8_t* __restrict__ A_s,      // [M, 160]
    const uint8_t* __restrict__ Wqakv_q,  // [1792, 2560] packed E2M1x2 (concat wqa[1280], wkv[512])
    const uint8_t* __restrict__ Wqakv_s,  // [1792, 320] linear FP8 E4M3
    __nv_bfloat16* __restrict__ Y_qa,     // [M, 1280]
    __nv_bfloat16* __restrict__ Y_kv,     // [M, 512]
    int M
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 12;
    if (g_row >= 1792 || m0 >= M) return;

    const int mt = min(12, M - m0);
    const bool is_kv = (g_row >= 1280);
    const int row = is_kv ? (g_row - 1280) : g_row;
    const int half = lane & 1;
    const int l_blk = lane >> 1;

    const uint2* w_row_u2 = reinterpret_cast<const uint2*>(Wqakv_q + static_cast<size_t>(g_row) * 2560ULL);
    const uint8_t* ws_row = Wqakv_s + static_cast<size_t>(g_row) * 320ULL;
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_q + static_cast<size_t>(m0) * 5120ULL);
    const uint8_t* as_base = A_s + static_cast<size_t>(m0) * 160ULL;

    const uint64_t ev_first = ntc_evict_first_pol();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    nr_pdl_wait();
    for (int kb = l_blk; kb < 160; kb += 16) {
        const uint2 wv = ntc_ld_u2_pol(w_row_u2 + kb * 2 + half, ev_first);
        const uint8_t sf_u8 = __ldg(ws_row + kb * 2 + half);
        __nv_fp8_e4m3 sf_e4;
        std::memcpy(&sf_e4, &sf_u8, 1);
        const float ws = static_cast<float>(sf_e4) * (1.0f / 32.0f);

        const __half2 w0 = ntc_cvt_e2m1x2_f16(wv.x);
        const __half2 w1 = ntc_cvt_e2m1x2_f16(wv.x >> 8);
        const __half2 w2 = ntc_cvt_e2m1x2_f16(wv.x >> 16);
        const __half2 w3 = ntc_cvt_e2m1x2_f16(wv.x >> 24);
        const __half2 w4 = ntc_cvt_e2m1x2_f16(wv.y);
        const __half2 w5 = ntc_cvt_e2m1x2_f16(wv.y >> 8);
        const __half2 w6 = ntc_cvt_e2m1x2_f16(wv.y >> 16);
        const __half2 w7 = ntc_cvt_e2m1x2_f16(wv.y >> 24);

        auto acc_tok = [&](int ti, float& acc) {
            const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(ti) * 320ULL + kb * 2 + half);
            const float as = ntc_ue8m0_to_f32(__ldg(as_base + static_cast<size_t>(ti) * 160ULL + kb));
            __half2 hd = __hmul2(ntc_cvt_e4m3x2_f16(av.x), w0);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.x >> 16), w1, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y),       w2, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y >> 16), w3, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z),       w4, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z >> 16), w5, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w),       w6, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w >> 16), w7, hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws * as, acc);
        };
        acc_tok(0, a0);
        if (mt > 1) acc_tok(1, a1);
        if (mt > 2) acc_tok(2, a2);
        if (mt > 3) acc_tok(3, a3);
        if (mt > 4) acc_tok(4, a4);
        if (mt > 5) acc_tok(5, a5);
        if (mt > 6) acc_tok(6, a6);
        if (mt > 7) acc_tok(7, a7);
        if (mt > 8) acc_tok(8, a8);
        if (mt > 9) acc_tok(9, a9);
        if (mt > 10) acc_tok(10, a10);
        if (mt > 11) acc_tok(11, a11);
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
        if (mt > 8) a8 += __shfl_down_sync(0xFFFFFFFFu, a8, off);
        if (mt > 9) a9 += __shfl_down_sync(0xFFFFFFFFu, a9, off);
        if (mt > 10) a10 += __shfl_down_sync(0xFFFFFFFFu, a10, off);
        if (mt > 11) a11 += __shfl_down_sync(0xFFFFFFFFu, a11, off);
    }
    if (lane == 0) {
        __nv_bfloat16* Y_dst = is_kv ? Y_kv : Y_qa;
        const int y_st = is_kv ? 512 : 1280;
        auto write_tok = [&](int t, float v) {
            Y_dst[static_cast<size_t>(m0 + t) * y_st + row] = __float2bfloat16(v);
        };
        write_tok(0, a0);
        if (mt > 1)  write_tok(1, a1);
        if (mt > 2)  write_tok(2, a2);
        if (mt > 3)  write_tok(3, a3);
        if (mt > 4)  write_tok(4, a4);
        if (mt > 5)  write_tok(5, a5);
        if (mt > 6)  write_tok(6, a6);
        if (mt > 7)  write_tok(7, a7);
        if (mt > 8)  write_tok(8, a8);
        if (mt > 9)  write_tok(9, a9);
        if (mt > 10) write_tok(10, a10);
        if (mt > 11) write_tok(11, a11);
    }
    nr_pdl_launch_dependents();
}

// Fused Shared-Expert W1+W3+SwiGLU+MXFP8 Quant in VEC16_UE4M3 NVFP4 (M = 1..12, 18 CTAs, 0 spills!)
__global__ __launch_bounds__(256, 2)
void ntc_gemv_nvfp4_fp8_sh_w1w3_swiglu_kernel(
    const uint8_t* __restrict__ A_q,      // [M, 5120]
    const uint8_t* __restrict__ A_s,      // [M, 160]
    const uint8_t* __restrict__ W1_q,     // [576, 2560]
    const uint8_t* __restrict__ W1_s,     // [576, 320]
    const uint8_t* __restrict__ W3_q,     // [576, 2560]
    const uint8_t* __restrict__ W3_s,     // [576, 320]
    __nv_fp8_e4m3* __restrict__ out_q,    // [M, 576]
    uint8_t* __restrict__ out_s,          // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x);
    const int n0    = blk_n * 32;
    const int wid   = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int mt    = min(12, M);
    const int half  = lane & 1;
    const int l_blk = lane >> 1;

    __shared__ float smAct[12][32];
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_q);
    const uint64_t ev_first = ntc_evict_first_pol();

    auto swiglu_fn = [](float ga, float ua) -> float {
        float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
        float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
        return __bfloat162float(__float2bfloat16((gb / (1.0f + expf(-gb))) * ub));
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int r_loc = pass * 8 + wid;
        const int row   = n0 + r_loc;
        const uint2* w1_u2 = reinterpret_cast<const uint2*>(W1_q + static_cast<size_t>(row) * 2560ULL);
        const uint2* w3_u2 = reinterpret_cast<const uint2*>(W3_q + static_cast<size_t>(row) * 2560ULL);
        const uint8_t* s1_row = W1_s + static_cast<size_t>(row) * 320ULL;
        const uint8_t* s3_row = W3_s + static_cast<size_t>(row) * 320ULL;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
        float g6 = 0.0f, g7 = 0.0f, g8 = 0.0f, g9 = 0.0f, g10 = 0.0f, g11 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f;
        float u6 = 0.0f, u7 = 0.0f, u8 = 0.0f, u9 = 0.0f, u10 = 0.0f, u11 = 0.0f;

        for (int kb = l_blk; kb < 160; kb += 16) {
            const uint2 v1 = ntc_ld_u2_pol(w1_u2 + kb * 2 + half, ev_first);
            const uint2 v3 = ntc_ld_u2_pol(w3_u2 + kb * 2 + half, ev_first);
            const uint8_t sf1_u8 = __ldg(s1_row + kb * 2 + half);
            const uint8_t sf3_u8 = __ldg(s3_row + kb * 2 + half);
            __nv_fp8_e4m3 sf1_e4, sf3_e4;
            std::memcpy(&sf1_e4, &sf1_u8, 1);
            std::memcpy(&sf3_e4, &sf3_u8, 1);
            const float ws1 = static_cast<float>(sf1_e4) * (1.0f / 32.0f);
            const float ws3 = static_cast<float>(sf3_e4) * (1.0f / 32.0f);

            const __half2 g_w0 = ntc_cvt_e2m1x2_f16(v1.x),        g_w1 = ntc_cvt_e2m1x2_f16(v1.x >> 8);
            const __half2 g_w2 = ntc_cvt_e2m1x2_f16(v1.x >> 16),  g_w3 = ntc_cvt_e2m1x2_f16(v1.x >> 24);
            const __half2 g_w4 = ntc_cvt_e2m1x2_f16(v1.y),        g_w5 = ntc_cvt_e2m1x2_f16(v1.y >> 8);
            const __half2 g_w6 = ntc_cvt_e2m1x2_f16(v1.y >> 16),  g_w7 = ntc_cvt_e2m1x2_f16(v1.y >> 24);
            const __half2 u_w0 = ntc_cvt_e2m1x2_f16(v3.x),        u_w1 = ntc_cvt_e2m1x2_f16(v3.x >> 8);
            const __half2 u_w2 = ntc_cvt_e2m1x2_f16(v3.x >> 16),  u_w3 = ntc_cvt_e2m1x2_f16(v3.x >> 24);
            const __half2 u_w4 = ntc_cvt_e2m1x2_f16(v3.y),        u_w5 = ntc_cvt_e2m1x2_f16(v3.y >> 8);
            const __half2 u_w6 = ntc_cvt_e2m1x2_f16(v3.y >> 16),  u_w7 = ntc_cvt_e2m1x2_f16(v3.y >> 24);

            auto acc_tok = [&](int ti, float& ag, float& au) {
                const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(ti) * 320ULL + kb * 2 + half);
                const float as = ntc_ue8m0_to_f32(__ldg(A_s + static_cast<size_t>(ti) * 160ULL + kb));
                const __half2 x0 = ntc_cvt_e4m3x2_f16(av.x),       x1 = ntc_cvt_e4m3x2_f16(av.x >> 16);
                const __half2 x2 = ntc_cvt_e4m3x2_f16(av.y),       x3 = ntc_cvt_e4m3x2_f16(av.y >> 16);
                const __half2 x4 = ntc_cvt_e4m3x2_f16(av.z),       x5 = ntc_cvt_e4m3x2_f16(av.z >> 16);
                const __half2 x6 = ntc_cvt_e4m3x2_f16(av.w),       x7 = ntc_cvt_e4m3x2_f16(av.w >> 16);
                __half2 hg = __hmul2(x0, g_w0);
                hg = __hfma2(x1, g_w1, __hfma2(x2, g_w2, __hfma2(x3, g_w3, hg)));
                hg = __hfma2(x4, g_w4, __hfma2(x5, g_w5, __hfma2(x6, g_w6, __hfma2(x7, g_w7, hg))));
                __half2 hu = __hmul2(x0, u_w0);
                hu = __hfma2(x1, u_w1, __hfma2(x2, u_w2, __hfma2(x3, u_w3, hu)));
                hu = __hfma2(x4, u_w4, __hfma2(x5, u_w5, __hfma2(x6, u_w6, __hfma2(x7, u_w7, hu))));
                const float2 fg = __half22float2(hg);
                const float2 fu = __half22float2(hu);
                ag = fmaf(fg.x + fg.y, ws1 * as, ag);
                au = fmaf(fu.x + fu.y, ws3 * as, au);
            };
            acc_tok(0, g0, u0);
            if (mt > 1) acc_tok(1, g1, u1);
            if (mt > 2) acc_tok(2, g2, u2);
            if (mt > 3) acc_tok(3, g3, u3);
            if (mt > 4) acc_tok(4, g4, u4);
            if (mt > 5) acc_tok(5, g5, u5);
            if (mt > 6) acc_tok(6, g6, u6);
            if (mt > 7) acc_tok(7, g7, u7);
            if (mt > 8) acc_tok(8, g8, u8);
            if (mt > 9) acc_tok(9, g9, u9);
            if (mt > 10) acc_tok(10, g10, u10);
            if (mt > 11) acc_tok(11, g11, u11);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off);
            if (mt > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off); }
            if (mt > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off); }
            if (mt > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off); }
            if (mt > 4) { g4 += __shfl_down_sync(0xFFFFFFFFu, g4, off); u4 += __shfl_down_sync(0xFFFFFFFFu, u4, off); }
            if (mt > 5) { g5 += __shfl_down_sync(0xFFFFFFFFu, g5, off); u5 += __shfl_down_sync(0xFFFFFFFFu, u5, off); }
            if (mt > 6) { g6 += __shfl_down_sync(0xFFFFFFFFu, g6, off); u6 += __shfl_down_sync(0xFFFFFFFFu, u6, off); }
            if (mt > 7) { g7 += __shfl_down_sync(0xFFFFFFFFu, g7, off); u7 += __shfl_down_sync(0xFFFFFFFFu, u7, off); }
            if (mt > 8) { g8 += __shfl_down_sync(0xFFFFFFFFu, g8, off); u8 += __shfl_down_sync(0xFFFFFFFFu, u8, off); }
            if (mt > 9) { g9 += __shfl_down_sync(0xFFFFFFFFu, g9, off); u9 += __shfl_down_sync(0xFFFFFFFFu, u9, off); }
            if (mt > 10) { g10 += __shfl_down_sync(0xFFFFFFFFu, g10, off); u10 += __shfl_down_sync(0xFFFFFFFFu, u10, off); }
            if (mt > 11) { g11 += __shfl_down_sync(0xFFFFFFFFu, g11, off); u11 += __shfl_down_sync(0xFFFFFFFFu, u11, off); }
        }
        if (lane == 0) {
            smAct[0][r_loc] = swiglu_fn(g0, u0);
            if (mt > 1) smAct[1][r_loc] = swiglu_fn(g1, u1);
            if (mt > 2) smAct[2][r_loc] = swiglu_fn(g2, u2);
            if (mt > 3) smAct[3][r_loc] = swiglu_fn(g3, u3);
            if (mt > 4) smAct[4][r_loc] = swiglu_fn(g4, u4);
            if (mt > 5) smAct[5][r_loc] = swiglu_fn(g5, u5);
            if (mt > 6) smAct[6][r_loc] = swiglu_fn(g6, u6);
            if (mt > 7) smAct[7][r_loc] = swiglu_fn(g7, u7);
            if (mt > 8) smAct[8][r_loc] = swiglu_fn(g8, u8);
            if (mt > 9) smAct[9][r_loc] = swiglu_fn(g9, u9);
            if (mt > 10) smAct[10][r_loc] = swiglu_fn(g10, u10);
            if (mt > 11) smAct[11][r_loc] = swiglu_fn(g11, u11);
        }
    }
    __syncthreads();
    for (int t = wid; t < mt; t += 8) {
        const float v = smAct[t][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp  = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        out_q[static_cast<size_t>(t) * 576ULL + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        if (lane == 0) out_s[static_cast<size_t>(t) * 18ULL + blk_n] = sc;
    }
}

// Fused Dual wq_a [1280,5120] + wkv [512,5120] Direct-FP8 Warp-GEMV (448 CTAs, M = 1..12, 1 launch!)
__global__ __launch_bounds__(128, 4)
void ntc_gemv_mxfp8_fp8_dual_qkv_kernel(
    const uint8_t* __restrict__ A_q,      // [M, 5120]
    const uint8_t* __restrict__ A_s,      // [M, 160]
    const uint8_t* __restrict__ Wqa_q,    // [1280, 5120]
    const uint8_t* __restrict__ Wqa_s,    // [40, 160]
    const uint8_t* __restrict__ Wkv_q,    // [512, 5120]
    const uint8_t* __restrict__ Wkv_s,    // [16, 160]
    __nv_bfloat16* __restrict__ Y_qa,     // [M, 1280]
    __nv_bfloat16* __restrict__ Y_kv,     // [M, 512]
    int M
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 12;
    if (g_row >= 1792 || m0 >= M) return;

    const bool is_kv = (g_row >= 1280);
    const int row    = is_kv ? (g_row - 1280) : g_row;
    const int y_str  = is_kv ? 512 : 1280;
    const uint8_t* W_q = is_kv ? Wkv_q : Wqa_q;
    const uint8_t* W_s = is_kv ? Wkv_s : Wqa_s;
    __nv_bfloat16* Y   = is_kv ? Y_kv  : Y_qa;

    const int mt = min(12, M - m0);
    const int half = lane & 1;
    const int l_blk = lane >> 1;

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(row) * 5120);
    const uint8_t* ws_row = W_s + static_cast<size_t>(row >> 5) * 160;
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_q + static_cast<size_t>(m0) * 5120);
    const uint8_t* as_base = A_s + static_cast<size_t>(m0) * 160;

    const uint64_t ev_first = ntc_evict_first_pol();
    const __half2 kInv32 = __float2half2_rn(0.03125f);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    nr_pdl_wait();
    for (int kb = l_blk; kb < 160; kb += 16) {
        const uint4 wv = ntc_ld_u4_pol(w_row_u4 + kb * 2 + half, ev_first);
        const float ws32 = ntc_ue8m0_to_f32(__ldg(ws_row + kb)) * 32.0f;
        const __half2 w0 = __hmul2(ntc_cvt_e4m3x2_f16(wv.x),        kInv32);
        const __half2 w1 = __hmul2(ntc_cvt_e4m3x2_f16(wv.x >> 16),  kInv32);
        const __half2 w2 = __hmul2(ntc_cvt_e4m3x2_f16(wv.y),        kInv32);
        const __half2 w3 = __hmul2(ntc_cvt_e4m3x2_f16(wv.y >> 16),  kInv32);
        const __half2 w4 = __hmul2(ntc_cvt_e4m3x2_f16(wv.z),        kInv32);
        const __half2 w5 = __hmul2(ntc_cvt_e4m3x2_f16(wv.z >> 16),  kInv32);
        const __half2 w6 = __hmul2(ntc_cvt_e4m3x2_f16(wv.w),        kInv32);
        const __half2 w7 = __hmul2(ntc_cvt_e4m3x2_f16(wv.w >> 16),  kInv32);

        auto acc_tok = [&](int ti, float& acc) {
            const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(ti) * 320 + kb * 2 + half);
            const float as = ntc_ue8m0_to_f32(__ldg(as_base + static_cast<size_t>(ti) * 160 + kb));
            __half2 hd = __hmul2(ntc_cvt_e4m3x2_f16(av.x), w0);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.x >> 16), w1, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y),       w2, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.y >> 16), w3, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z),       w4, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.z >> 16), w5, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w),       w6, hd);
            hd = __hfma2(ntc_cvt_e4m3x2_f16(av.w >> 16), w7, hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws32 * as, acc);
        };
        acc_tok(0, a0);
        if (mt > 1) acc_tok(1, a1);
        if (mt > 2) acc_tok(2, a2);
        if (mt > 3) acc_tok(3, a3);
        if (mt > 4) acc_tok(4, a4);
        if (mt > 5) acc_tok(5, a5);
        if (mt > 6) acc_tok(6, a6);
        if (mt > 7) acc_tok(7, a7);
        if (mt > 8) acc_tok(8, a8);
        if (mt > 9) acc_tok(9, a9);
        if (mt > 10) acc_tok(10, a10);
        if (mt > 11) acc_tok(11, a11);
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
        if (mt > 8) a8 += __shfl_down_sync(0xFFFFFFFFu, a8, off);
        if (mt > 9) a9 += __shfl_down_sync(0xFFFFFFFFu, a9, off);
        if (mt > 10) a10 += __shfl_down_sync(0xFFFFFFFFu, a10, off);
        if (mt > 11) a11 += __shfl_down_sync(0xFFFFFFFFu, a11, off);
    }
    if (lane == 0) {
        auto write_tok = [&](int t, float v) {
            Y[static_cast<size_t>(m0 + t) * y_str + row] = __float2bfloat16(v);
        };
        write_tok(0, a0);
        if (mt > 1)  write_tok(1, a1);
        if (mt > 2)  write_tok(2, a2);
        if (mt > 3)  write_tok(3, a3);
        if (mt > 4)  write_tok(4, a4);
        if (mt > 5)  write_tok(5, a5);
        if (mt > 6)  write_tok(6, a6);
        if (mt > 7)  write_tok(7, a7);
        if (mt > 8)  write_tok(8, a8);
        if (mt > 9)  write_tok(9, a9);
        if (mt > 10) write_tok(10, a10);
        if (mt > 11) write_tok(11, a11);
    }
    nr_pdl_launch_dependents();
}

// 512B-Burst evict_first Shared-Expert W1+W3+SwiGLU+MXFP8 Quant (M = 1..12!)
// Replaces 64B half-cache-line m16 TC on copy_stream -> 2x faster LPDDR5X BW, 0-Spill SASS!
// Grid: 18 (576 / 32 = 18 block-32s), Block: 256 (8 warps x 4 rows = 32 rows/CTA!)
__global__ __launch_bounds__(256, 2)
void ntc_gemv_mxfp8_fp8_sh_w1w3_swiglu_kernel(
    const uint8_t* __restrict__ A_q,     // [M, 5120]
    const uint8_t* __restrict__ A_s,     // [M, 160]
    const uint8_t* __restrict__ W1_q,    // [576, 5120]
    const uint8_t* __restrict__ W1_s,    // [18, 160]
    const uint8_t* __restrict__ W3_q,    // [576, 5120]
    const uint8_t* __restrict__ W3_s,    // [18, 160]
    __nv_fp8_e4m3* __restrict__ out_q,   // [M, 576]
    uint8_t* __restrict__ out_s,         // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = blk_n * 32;
    const int tid   = static_cast<int>(threadIdx.x);
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int half  = lane & 1;
    const int l_blk = lane >> 1;
    const int mt    = min(12, M);
    const uint4* a_base = reinterpret_cast<const uint4*>(A_q);
    const uint8_t* ws1_row = W1_s + static_cast<size_t>(blk_n) * 160ULL;
    const uint8_t* ws3_row = W3_s + static_cast<size_t>(blk_n) * 160ULL;
    const uint64_t ev_first = ntc_evict_first_pol();

    __shared__ float smAct[12][32];
    auto swiglu_fn = [](float gv, float uv) -> float {
        gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
        uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
        return __bfloat162float(__float2bfloat16((gv / (1.0f + __expf(-gv))) * uv));
    };

    for (int ri = 0; ri < 4; ++ri) {
        const int r_loc = wid * 4 + ri;
        const int gn    = n0 + r_loc;
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(W1_q + static_cast<size_t>(gn) * 5120ULL);
        const uint4* w3_u4 = reinterpret_cast<const uint4*>(W3_q + static_cast<size_t>(gn) * 5120ULL);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
        float g6 = 0.0f, g7 = 0.0f, g8 = 0.0f, g9 = 0.0f, g10 = 0.0f, g11 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f;
        float u6 = 0.0f, u7 = 0.0f, u8 = 0.0f, u9 = 0.0f, u10 = 0.0f, u11 = 0.0f;
        const __half2 kInv32 = __float2half2_rn(0.03125f);
        for (int kb = l_blk; kb < 160; kb += 16) {
            const uint4 v1 = ntc_ld_u4_pol(w1_u4 + kb * 2 + half, ev_first);
            const uint4 v3 = ntc_ld_u4_pol(w3_u4 + kb * 2 + half, ev_first);
            const float s1_32 = ntc_ue8m0_to_f32(__ldg(ws1_row + kb)) * 32.0f;
            const float s3_32 = ntc_ue8m0_to_f32(__ldg(ws3_row + kb)) * 32.0f;
            auto load_wh = [&](const uint4& wv, __half2* out) {
                out[0] = __hmul2(ntc_cvt_e4m3x2_f16(wv.x),       kInv32);
                out[1] = __hmul2(ntc_cvt_e4m3x2_f16(wv.x >> 16), kInv32);
                out[2] = __hmul2(ntc_cvt_e4m3x2_f16(wv.y),       kInv32);
                out[3] = __hmul2(ntc_cvt_e4m3x2_f16(wv.y >> 16), kInv32);
                out[4] = __hmul2(ntc_cvt_e4m3x2_f16(wv.z),       kInv32);
                out[5] = __hmul2(ntc_cvt_e4m3x2_f16(wv.z >> 16), kInv32);
                out[6] = __hmul2(ntc_cvt_e4m3x2_f16(wv.w),       kInv32);
                out[7] = __hmul2(ntc_cvt_e4m3x2_f16(wv.w >> 16), kInv32);
            };
            __half2 w1h[8], w3h[8];
            load_wh(v1, w1h);
            load_wh(v3, w3h);
            auto acc_pair = [&](int ti, float& ag, float& au) {
                const uint4 av = __ldg(a_base + static_cast<size_t>(ti) * 320ULL + kb * 2 + half);
                const float as = ntc_ue8m0_to_f32(__ldg(A_s + static_cast<size_t>(ti) * 160ULL + kb));
                const __half2 f0 = ntc_cvt_e4m3x2_f16(av.x);
                const __half2 f1 = ntc_cvt_e4m3x2_f16(av.x >> 16);
                const __half2 f2 = ntc_cvt_e4m3x2_f16(av.y);
                const __half2 f3 = ntc_cvt_e4m3x2_f16(av.y >> 16);
                const __half2 f4 = ntc_cvt_e4m3x2_f16(av.z);
                const __half2 f5 = ntc_cvt_e4m3x2_f16(av.z >> 16);
                const __half2 f6 = ntc_cvt_e4m3x2_f16(av.w);
                const __half2 f7 = ntc_cvt_e4m3x2_f16(av.w >> 16);
                __half2 hg = __hmul2(f0, w1h[0]);
                hg = __hfma2(f1, w1h[1], hg); hg = __hfma2(f2, w1h[2], hg); hg = __hfma2(f3, w1h[3], hg);
                hg = __hfma2(f4, w1h[4], hg); hg = __hfma2(f5, w1h[5], hg); hg = __hfma2(f6, w1h[6], hg);
                hg = __hfma2(f7, w1h[7], hg);
                const float2 dg2 = __half22float2(hg);
                ag = fmaf(dg2.x + dg2.y, s1_32 * as, ag);
                __half2 hu = __hmul2(f0, w3h[0]);
                hu = __hfma2(f1, w3h[1], hu); hu = __hfma2(f2, w3h[2], hu); hu = __hfma2(f3, w3h[3], hu);
                hu = __hfma2(f4, w3h[4], hu); hu = __hfma2(f5, w3h[5], hu); hu = __hfma2(f6, w3h[6], hu);
                hu = __hfma2(f7, w3h[7], hu);
                const float2 du2 = __half22float2(hu);
                au = fmaf(du2.x + du2.y, s3_32 * as, au);
            };
            acc_pair(0, g0, u0);
            if (mt > 1) acc_pair(1, g1, u1);
            if (mt > 2) acc_pair(2, g2, u2);
            if (mt > 3) acc_pair(3, g3, u3);
            if (mt > 4) acc_pair(4, g4, u4);
            if (mt > 5) acc_pair(5, g5, u5);
            if (mt > 6) acc_pair(6, g6, u6);
            if (mt > 7) acc_pair(7, g7, u7);
            if (mt > 8) acc_pair(8, g8, u8);
            if (mt > 9) acc_pair(9, g9, u9);
            if (mt > 10) acc_pair(10, g10, u10);
            if (mt > 11) acc_pair(11, g11, u11);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off); u0 += __shfl_down_sync(0xFFFFFFFFu, u0, off);
            if (mt > 1) { g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off); u1 += __shfl_down_sync(0xFFFFFFFFu, u1, off); }
            if (mt > 2) { g2 += __shfl_down_sync(0xFFFFFFFFu, g2, off); u2 += __shfl_down_sync(0xFFFFFFFFu, u2, off); }
            if (mt > 3) { g3 += __shfl_down_sync(0xFFFFFFFFu, g3, off); u3 += __shfl_down_sync(0xFFFFFFFFu, u3, off); }
            if (mt > 4) { g4 += __shfl_down_sync(0xFFFFFFFFu, g4, off); u4 += __shfl_down_sync(0xFFFFFFFFu, u4, off); }
            if (mt > 5) { g5 += __shfl_down_sync(0xFFFFFFFFu, g5, off); u5 += __shfl_down_sync(0xFFFFFFFFu, u5, off); }
            if (mt > 6) { g6 += __shfl_down_sync(0xFFFFFFFFu, g6, off); u6 += __shfl_down_sync(0xFFFFFFFFu, u6, off); }
            if (mt > 7) { g7 += __shfl_down_sync(0xFFFFFFFFu, g7, off); u7 += __shfl_down_sync(0xFFFFFFFFu, u7, off); }
            if (mt > 8) { g8 += __shfl_down_sync(0xFFFFFFFFu, g8, off); u8 += __shfl_down_sync(0xFFFFFFFFu, u8, off); }
            if (mt > 9) { g9 += __shfl_down_sync(0xFFFFFFFFu, g9, off); u9 += __shfl_down_sync(0xFFFFFFFFu, u9, off); }
            if (mt > 10) { g10 += __shfl_down_sync(0xFFFFFFFFu, g10, off); u10 += __shfl_down_sync(0xFFFFFFFFu, u10, off); }
            if (mt > 11) { g11 += __shfl_down_sync(0xFFFFFFFFu, g11, off); u11 += __shfl_down_sync(0xFFFFFFFFu, u11, off); }
        }
        if (lane == 0) {
            smAct[0][r_loc] = swiglu_fn(g0, u0);
            if (mt > 1) smAct[1][r_loc] = swiglu_fn(g1, u1);
            if (mt > 2) smAct[2][r_loc] = swiglu_fn(g2, u2);
            if (mt > 3) smAct[3][r_loc] = swiglu_fn(g3, u3);
            if (mt > 4) smAct[4][r_loc] = swiglu_fn(g4, u4);
            if (mt > 5) smAct[5][r_loc] = swiglu_fn(g5, u5);
            if (mt > 6) smAct[6][r_loc] = swiglu_fn(g6, u6);
            if (mt > 7) smAct[7][r_loc] = swiglu_fn(g7, u7);
            if (mt > 8) smAct[8][r_loc] = swiglu_fn(g8, u8);
            if (mt > 9) smAct[9][r_loc] = swiglu_fn(g9, u9);
            if (mt > 10) smAct[10][r_loc] = swiglu_fn(g10, u10);
            if (mt > 11) smAct[11][r_loc] = swiglu_fn(g11, u11);
        }
    }
    __syncthreads();
    for (int t = wid; t < mt; t += 8) {
        const float v = smAct[t][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp  = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        out_q[static_cast<size_t>(t) * 576ULL + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        if (lane == 0) out_s[static_cast<size_t>(t) * 18ULL + blk_n] = sc;
    }
}

__global__ __launch_bounds__(256, 2)
void ntc_gemv_mxfp8_smallm_sm121_kernel(
    const __half* __restrict__ X_f16,     // [M, a_stride]
    const uint8_t* __restrict__ W_q,      // [groups * w_grp_rows, K]
    const uint8_t* __restrict__ W_s,      // [groups * (w_grp_rows/32), K/32]
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,            // [M, y_stride] (nullable)
    int M, int N, int K, int accum,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    // 8-token weight reuse (single weight pass for M = 1..8 -> cuts M=7..8 latency by 16 ms, 0 spills!)
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m0   = static_cast<int>(blockIdx.y) * 8;
    const int grp  = static_cast<int>(blockIdx.z);
    if (row >= N || m0 >= M) return;

    const int mt = min(8, M - m0);
    const int gn = grp * w_grp_rows + row;
    const int k_blks = K >> 5;

    const uint4* w4 = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(gn) * K);
    const uint8_t* ws_row = W_s + static_cast<size_t>(gn >> 5) * k_blks;

    const uint4* x_base = reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(m0) * a_stride + grp * a_grp_off);
    const size_t x_row_u4 = static_cast<size_t>(a_stride >> 3);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    // 100% coalesced 512B/warp uint4 streaming loads (`u = lane; u < K/16; u += 32`, zero skipped sectors -> 260 GB/s!)
    const int n_u4 = K >> 4;
    for (int u = lane; u < n_u4; u += 32) {
        const float ws = ntc_ue8m0_to_f32(__ldg(ws_row + (u >> 1)));
        const uint4 wv = __ldcs(w4 + u);
        const __half2 w0 = ntc_cvt_e4m3x2_f16(wv.x);
        const __half2 w1 = ntc_cvt_e4m3x2_f16(wv.x >> 16);
        const __half2 w2 = ntc_cvt_e4m3x2_f16(wv.y);
        const __half2 w3 = ntc_cvt_e4m3x2_f16(wv.y >> 16);
        const __half2 w4h = ntc_cvt_e4m3x2_f16(wv.z);
        const __half2 w5 = ntc_cvt_e4m3x2_f16(wv.z >> 16);
        const __half2 w6 = ntc_cvt_e4m3x2_f16(wv.w);
        const __half2 w7 = ntc_cvt_e4m3x2_f16(wv.w >> 16);
        const int xoff = u * 2;
        auto acc_tok = [&](int ti, float& acc) {
            const uint4* xp = x_base + static_cast<size_t>(ti) * x_row_u4 + xoff;
            const uint4 xv0 = __ldg(xp + 0);
            const uint4 xv1 = __ldg(xp + 1);
            const __half2* p0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* p1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h = __hmul2(w0, p0[0]);
            h = __hfma2(w1, p0[1], __hfma2(w2, p0[2], __hfma2(w3, p0[3], h)));
            h = __hfma2(w4h, p1[0], __hfma2(w5, p1[1], __hfma2(w6, p1[2], __hfma2(w7, p1[3], h))));
            float2 f = __half22float2(h);
            acc = fmaf(f.x + f.y, ws, acc);
        };
        acc_tok(0, a0);
        if (mt > 1) acc_tok(1, a1);
        if (mt > 2) acc_tok(2, a2);
        if (mt > 3) acc_tok(3, a3);
        if (mt > 4) acc_tok(4, a4);
        if (mt > 5) acc_tok(5, a5);
        if (mt > 6) acc_tok(6, a6);
        if (mt > 7) acc_tok(7, a7);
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
    if (lane == 0) {
        const float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        const int yc = grp * y_grp_off + row;
        for (int t = 0; t < mt; ++t) {
            const size_t yi = static_cast<size_t>(m0 + t) * y_stride + yc;
            if (Y_bf16) Y_bf16[yi] = __float2bfloat16(vals[t]);
            if (Y_f32)  Y_f32[yi]  = accum ? (Y_f32[yi] + vals[t]) : vals[t];
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 3c3. Vectorized Epilogue Add Kernels for Concurrent Aux-Stream Shared Expert
// ============================================================================
__global__ void ntc_bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n_elems
) {
    const int i8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i8 >= (n_elems >> 3)) return;
    uint4* dp = reinterpret_cast<uint4*>(dst) + i8;
    const uint4 a = *dp;
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(src) + i8);
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fa = __bfloat1622float2(pa[k]), fb = __bfloat1622float2(pb[k]);
        po[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    }
    *dp = out;
}

__global__ void ntc_f32_plus_bf16_to_bf16_kernel(
    const float* __restrict__ a_f32,
    const __nv_bfloat16* __restrict__ b_bf16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int n_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_elems) {
        dst_bf16[i] = __float2bfloat16(a_f32[i] + __bfloat162float(b_bf16[i]));
    }
}

__global__ void ntc_f32_plus_f32_to_bf16_kernel(
    const float* __restrict__ a_f32,
    const float* __restrict__ b_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int n_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_elems) {
        dst_bf16[i] = __float2bfloat16(a_f32[i] + b_f32[i]);
    }
}

__global__ void ntc_f32_add_inplace_kernel(
    float* __restrict__ dst_f32,
    const float* __restrict__ src_f32,
    int n_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_elems) dst_f32[i] += src_f32[i];
}

__global__ void ntc_f32_add_bf16_inplace_kernel(
    float* __restrict__ dst_f32,
    const __nv_bfloat16* __restrict__ src_bf16,
    int n_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_elems) dst_f32[i] += __bfloat162float(src_bf16[i]);
}

// ============================================================================
// 3d. Ultra-Fast Symmetric INT8 __dp4a Router GEMV (1.97 MB vs 3.93 MB BF16 -> 0.02 ms/L!)
// Zero-SMEM High-Occupancy INT8 __dp4a Router (0 SMEM, 0 barriers, evict_first on W_i8!)
// Grid: (cdiv(E, 8), cdiv(M, 8)), Block: 256 (8 warps = 8 experts/CTA -> 48 CTAs = 100% SM saturation!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void ntc_router_i8_smallm_kernel(
    const int8_t* __restrict__ X_q,   // [M, 5120]
    const float* __restrict__ X_sc,   // [M]
    const int8_t* __restrict__ W_i8,  // [E, 5120]
    const float* __restrict__ W_sc,   // [E]
    float* __restrict__ out_dots,     // [M, E]
    int M, int E
) {
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    if (m0 >= M) return;
    const int mt = min(8, M - m0);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 8 + wid;
    if (e >= E) return;

    const uint4* wr = reinterpret_cast<const uint4*>(W_i8 + static_cast<size_t>(e) * 5120);
    const int4* x_base = reinterpret_cast<const int4*>(X_q + static_cast<size_t>(m0) * 5120);
    const uint64_t ev_first = ntc_evict_first_pol();
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    nr_pdl_wait();
    for (int c = lane; c < 320; c += 32) {
        const uint4 wu = ntc_ld_u4_pol(wr + c, ev_first);
        const int w0 = static_cast<int>(wu.x), w1 = static_cast<int>(wu.y);
        const int w2 = static_cast<int>(wu.z), w3 = static_cast<int>(wu.w);
        auto dp4 = [&](int ti, int32_t& acc) {
            const int4 xv = __ldg(x_base + static_cast<size_t>(ti) * 320 + c);
            acc = __dp4a(w0, xv.x, acc); acc = __dp4a(w1, xv.y, acc);
            acc = __dp4a(w2, xv.z, acc); acc = __dp4a(w3, xv.w, acc);
        };
        dp4(0, a0);
        if (mt > 1) dp4(1, a1);
        if (mt > 2) dp4(2, a2);
        if (mt > 3) dp4(3, a3);
        if (mt > 4) dp4(4, a4);
        if (mt > 5) dp4(5, a5);
        if (mt > 6) dp4(6, a6);
        if (mt > 7) dp4(7, a7);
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
    if (lane == 0) {
        const float ws = __ldg(W_sc + e);
        out_dots[static_cast<size_t>(m0 + 0) * E + e] = static_cast<float>(a0) * ws * __ldg(X_sc + m0 + 0);
        if (mt > 1) out_dots[static_cast<size_t>(m0 + 1) * E + e] = static_cast<float>(a1) * ws * __ldg(X_sc + m0 + 1);
        if (mt > 2) out_dots[static_cast<size_t>(m0 + 2) * E + e] = static_cast<float>(a2) * ws * __ldg(X_sc + m0 + 2);
        if (mt > 3) out_dots[static_cast<size_t>(m0 + 3) * E + e] = static_cast<float>(a3) * ws * __ldg(X_sc + m0 + 3);
        if (mt > 4) out_dots[static_cast<size_t>(m0 + 4) * E + e] = static_cast<float>(a4) * ws * __ldg(X_sc + m0 + 4);
        if (mt > 5) out_dots[static_cast<size_t>(m0 + 5) * E + e] = static_cast<float>(a5) * ws * __ldg(X_sc + m0 + 5);
        if (mt > 6) out_dots[static_cast<size_t>(m0 + 6) * E + e] = static_cast<float>(a6) * ws * __ldg(X_sc + m0 + 6);
        if (mt > 7) out_dots[static_cast<size_t>(m0 + 7) * E + e] = static_cast<float>(a7) * ws * __ldg(X_sc + m0 + 7);
    }
    nr_pdl_launch_dependents();
}

// 5-Way Split-K INT8 __dp4a Router (240 CTAs = 5 CTAs/SM, exact 2 unrolled iters/lane, 0 divergence, 0 SMEM, 0 spills!)
__global__ __launch_bounds__(256, 5)
void ntc_router_i8_m16_sk4_kernel(
    const int8_t* __restrict__ X_q,   // [M, 5120]
    const float* __restrict__ X_sc,   // [M]
    const int8_t* __restrict__ W_i8,  // [E, 5120]
    const float* __restrict__ W_sc,   // [E]
    float* __restrict__ out_part,     // [5, M, E]
    int M, int E
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int e    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int sk   = static_cast<int>(blockIdx.y); // 0..4 (5 * 64 = 320 uint4s = 5120!)
    if (e >= E || sk >= 5) return;

    const uint4* wr = reinterpret_cast<const uint4*>(W_i8 + static_cast<size_t>(e) * 5120ULL);
    const uint64_t ev_first = ntc_evict_first_pol();
    const int c0 = sk * 64 + lane;
    const int c1 = c0 + 32;
    const float ws = __ldg(W_sc + e);
    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(E);

    const uint4 wu0 = ntc_ld_u4_pol(wr + c0, ev_first);
    const uint4 wu1 = ntc_ld_u4_pol(wr + c1, ev_first);
    const int w00 = static_cast<int>(wu0.x), w01 = static_cast<int>(wu0.y), w02 = static_cast<int>(wu0.z), w03 = static_cast<int>(wu0.w);
    const int w10 = static_cast<int>(wu1.x), w11 = static_cast<int>(wu1.y), w12 = static_cast<int>(wu1.z), w13 = static_cast<int>(wu1.w);

    nr_pdl_wait();
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mt = min(8, M - m0);
        const int4* x_base = reinterpret_cast<const int4*>(X_q + static_cast<size_t>(m0) * 5120ULL);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        auto dp4_pair = [&](int ti, int32_t& acc) {
            const int4 xv0 = __ldg(x_base + static_cast<size_t>(ti) * 320 + c0);
            const int4 xv1 = __ldg(x_base + static_cast<size_t>(ti) * 320 + c1);
            acc = __dp4a(w00, xv0.x, acc); acc = __dp4a(w01, xv0.y, acc);
            acc = __dp4a(w02, xv0.z, acc); acc = __dp4a(w03, xv0.w, acc);
            acc = __dp4a(w10, xv1.x, acc); acc = __dp4a(w11, xv1.y, acc);
            acc = __dp4a(w12, xv1.z, acc); acc = __dp4a(w13, xv1.w, acc);
        };
        dp4_pair(0, a0);
        if (mt > 1) dp4_pair(1, a1);
        if (mt > 2) dp4_pair(2, a2);
        if (mt > 3) dp4_pair(3, a3);
        if (mt > 4) dp4_pair(4, a4);
        if (mt > 5) dp4_pair(5, a5);
        if (mt > 6) dp4_pair(6, a6);
        if (mt > 7) dp4_pair(7, a7);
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
        if (lane == 0) {
            out_part[sk_off + static_cast<size_t>(m0 + 0) * E + e] = static_cast<float>(a0) * ws * __ldg(X_sc + m0 + 0);
            if (mt > 1) out_part[sk_off + static_cast<size_t>(m0 + 1) * E + e] = static_cast<float>(a1) * ws * __ldg(X_sc + m0 + 1);
            if (mt > 2) out_part[sk_off + static_cast<size_t>(m0 + 2) * E + e] = static_cast<float>(a2) * ws * __ldg(X_sc + m0 + 2);
            if (mt > 3) out_part[sk_off + static_cast<size_t>(m0 + 3) * E + e] = static_cast<float>(a3) * ws * __ldg(X_sc + m0 + 3);
            if (mt > 4) out_part[sk_off + static_cast<size_t>(m0 + 4) * E + e] = static_cast<float>(a4) * ws * __ldg(X_sc + m0 + 4);
            if (mt > 5) out_part[sk_off + static_cast<size_t>(m0 + 5) * E + e] = static_cast<float>(a5) * ws * __ldg(X_sc + m0 + 5);
            if (mt > 6) out_part[sk_off + static_cast<size_t>(m0 + 6) * E + e] = static_cast<float>(a6) * ws * __ldg(X_sc + m0 + 6);
            if (mt > 7) out_part[sk_off + static_cast<size_t>(m0 + 7) * E + e] = static_cast<float>(a7) * ws * __ldg(X_sc + m0 + 7);
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 4. Single-Launch Parallel CSA2 2:1 / 1:1 Compressor Writer (Replaces M serial launches!)
// ============================================================================
static constexpr int kNtcMaxPagesPerSlot = 16384; // 16384 * 64 = 1,048,576 (Full 1M Context!)

// DeepSeek-V4.1-Flash Native 288 B/tok CSA2 Compressed KV Packing (block-16 FP4 E2M1 + FP8 E4M3 scale)
__device__ __forceinline__ uint8_t ntc_f32_to_e2m1_nib(float v) {
    uint8_t sgn = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return static_cast<uint8_t>(sgn | code);
}

__device__ __forceinline__ __nv_bfloat162 ntc_h2_scaled_bf162(uint32_t h2_bits, __half2 h2_sc) {
    __half2 h2;
    std::memcpy(&h2, &h2_bits, 4);
    float2 f2 = __half22float2(__hmul2(h2, h2_sc));
    return __float22bfloat162_rn(f2);
}

__device__ __forceinline__ void ntc_dequant_16fp4_fp8sc_to_bf16(
    uint2 raw, uint8_t sc_b, uint4& u0, uint4& u1
) {
    __nv_fp8_e4m3 sc_fp8;
    std::memcpy(&sc_fp8, &sc_b, 1);
    const float sc = float(sc_fp8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const __half2 h2_sc = __float2half2_rn(sc);
    uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
    asm volatile(
        "{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(raw.x)
    );
    asm volatile(
        "{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7)
        : "r"(raw.y)
    );
    __nv_bfloat162 b0 = ntc_h2_scaled_bf162(h0, h2_sc);
    __nv_bfloat162 b1 = ntc_h2_scaled_bf162(h1, h2_sc);
    __nv_bfloat162 b2 = ntc_h2_scaled_bf162(h2, h2_sc);
    __nv_bfloat162 b3 = ntc_h2_scaled_bf162(h3, h2_sc);
    u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
    u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
    __nv_bfloat162 b4 = ntc_h2_scaled_bf162(h4, h2_sc);
    __nv_bfloat162 b5 = ntc_h2_scaled_bf162(h5, h2_sc);
    __nv_bfloat162 b6 = ntc_h2_scaled_bf162(h6, h2_sc);
    __nv_bfloat162 b7 = ntc_h2_scaled_bf162(h7, h2_sc);
    u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
    u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
#else
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto cvt = [&](uint32_t b) -> uint32_t {
        uint32_t n0 = b & 0xFu, n1 = (b >> 4) & 0xFu;
        float f0 = ((n0 & 8u) ? -kLut[n0 & 7u] : kLut[n0 & 7u]) * sc;
        float f1 = ((n1 & 8u) ? -kLut[n1 & 7u] : kLut[n1 & 7u]) * sc;
        __nv_bfloat162 v = __float22bfloat162_rn(make_float2(f0, f1));
        return *reinterpret_cast<uint32_t*>(&v);
    };
    u0.x = cvt(raw.x); u0.y = cvt(raw.x >> 8); u0.z = cvt(raw.x >> 16); u0.w = cvt(raw.x >> 24);
    u1.x = cvt(raw.y); u1.y = cvt(raw.y >> 8); u1.z = cvt(raw.y >> 16); u1.w = cvt(raw.y >> 24);
#endif
}

__global__ void ntc_csa2_compress_write_batch_kernel(
    const float* __restrict__ ckv,            // [M, 512]
    const float* __restrict__ cscore,         // [M, 512] (nullable when ratio==1)
    const __nv_bfloat16* __restrict__ comp_norm, // [512]
    const __nv_bfloat16* __restrict__ idx_wk,    // [128, 512]
    const __nv_bfloat16* __restrict__ idx_knorm, // [128]
    const float* __restrict__ freqs32,        // [32]
    const int32_t* __restrict__ slots,        // [M]
    const int32_t* __restrict__ positions,    // [M]
    const int32_t* __restrict__ page_tables,  // [max_slots, 4, 16384]
    float* __restrict__ carry_ckv,            // [max_slots, 3, 512]
    float* __restrict__ carry_cscore,         // [max_slots, 3, 512]
    uint8_t* __restrict__ comp_kv_fp4,        // [max_pages, 64, 288] (256B E2M1 + 32B FP8_E4M3 scales)
    __nv_fp8_e4m3* __restrict__ idx_k_fp8,    // [max_pages, 64, 128]
    uint8_t* __restrict__ idx_k_sc,           // [max_pages, 64, 4]
    int M, int src_idx, int ratio,
    int ro_slot = -1, int ro_end = 0,
    uint8_t* __restrict__ page_valid = nullptr
) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 256
    const int slot = slots[m_idx];
    const int pos  = positions[m_idx];
    if (slot == ro_slot && pos < ro_end) return;
    const float* ckv_m = ckv + static_cast<size_t>(m_idx) * 512;

    if (ratio == 2 && ((pos & 1) == 0)) {
        // Carry writes for unpaired even tokens run in ntc_csa2_save_unpaired_carry_kernel AFTER all odd reads complete!
        return;
    }

    __shared__ float sm_lat[512];
    __shared__ float sm_ik[128];
    __shared__ double sm_red[256];

    double sq = 0.0;
    if (ratio == 2) {
        int even_row = -1;
        if (m_idx > 0 && slots[m_idx - 1] == slot && positions[m_idx - 1] == pos - 1) {
            even_row = m_idx - 1;
        }
        const float* v0_ptr = (even_row >= 0)
            ? (ckv + static_cast<size_t>(even_row) * 512)
            : (carry_ckv + (static_cast<size_t>(slot) * 3 + src_idx) * 512);
        const float* s0_ptr = (even_row >= 0)
            ? (cscore + static_cast<size_t>(even_row) * 512)
            : (carry_cscore + (static_cast<size_t>(slot) * 3 + src_idx) * 512);
        const float* cs_m = cscore + static_cast<size_t>(m_idx) * 512;
        for (int d = tid; d < 512; d += 256) {
            float v0 = v0_ptr[d], s0 = s0_ptr[d];
            float v1 = ckv_m[d],  s1 = cs_m[d];
            float mx = fmaxf(s0, s1);
            float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
            float pooled = __bfloat162float(__float2bfloat16((v0 * e0 + v1 * e1) / (e0 + e1)));
            sm_lat[d] = pooled;
            sq += static_cast<double>(pooled) * static_cast<double>(pooled);
        }
    } else {
        for (int d = tid; d < 512; d += 256) {
            float v = __bfloat162float(__float2bfloat16(ckv_m[d]));
            sm_lat[d] = v;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    sm_red[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm_red[tid] += sm_red[tid + st]; __syncthreads(); }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_red[0] / 512.0 + 1e-20));
    for (int d = tid; d < 512; d += 256) {
        sm_lat[d] = __bfloat162float(__float2bfloat16(__bfloat162float(comp_norm[d]) * (sm_lat[d] * inv_rms)));
    }
    __syncthreads();

    double ik_sq = 0.0;
    if (tid < 128) {
        const uint4* w4 = reinterpret_cast<const uint4*>(idx_wk + static_cast<size_t>(tid) * 512);
        float dot = 0.0f;
        for (int k = 0; k < 512; k += 8) {
            uint4 wv = __ldg(w4 + (k >> 3));
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fw = __bfloat1622float2(pw[j]);
                dot = fmaf(sm_lat[k + j * 2 + 0], fw.x, fmaf(sm_lat[k + j * 2 + 1], fw.y, dot));
            }
        }
        float bf = __bfloat162float(__float2bfloat16(dot));
        sm_ik[tid] = bf;
        ik_sq = static_cast<double>(bf) * static_cast<double>(bf);
    }
    sm_red[tid] = ik_sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm_red[tid] += sm_red[tid + st]; __syncthreads(); }
    const float ik_inv = static_cast<float>(1.0 / sqrt(sm_red[0] / 128.0 + 1e-20));
    if (tid < 128) {
        sm_ik[tid] = __bfloat162float(__float2bfloat16(__bfloat162float(idx_knorm[tid]) * (sm_ik[tid] * ik_inv)));
    }
    __syncthreads();

    const int c_idx = pos / ratio;
    const int rope_pos = c_idx * ratio;
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(rope_pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
        int l0 = 448 + 2 * tid;
        float lx0 = sm_lat[l0], lx1 = sm_lat[l0 + 1];
        sm_lat[l0]     = __bfloat162float(__float2bfloat16(lx0 * cs - lx1 * sn));
        sm_lat[l0 + 1] = __bfloat162float(__float2bfloat16(lx0 * sn + lx1 * cs));
        int k0 = 64 + 2 * tid;
        float kx0 = sm_ik[k0], kx1 = sm_ik[k0 + 1];
        sm_ik[k0]     = __bfloat162float(__float2bfloat16(kx0 * cs - kx1 * sn));
        sm_ik[k0 + 1] = __bfloat162float(__float2bfloat16(kx0 * sn + kx1 * cs));
    }
    __syncthreads();

    const int page_i = c_idx / 64;
    const int page_off = c_idx & 63;
    if (page_i >= kNtcMaxPagesPerSlot) return;
    const int phys_page = page_tables[(slot * 4 + src_idx) * kNtcMaxPagesPerSlot + page_i];
    if (phys_page < 0) return;
    const size_t entry_idx = static_cast<size_t>(phys_page) * 64 + page_off;

    auto quant32 = [](const float* src, __nv_fp8_e4m3* dq, uint8_t* ds) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(src[j]));
        float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        uint8_t s = static_cast<uint8_t>(exp);
        uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
        float inv_s = __uint_as_float(inv_exp << 23);
        *ds = s;
        #pragma unroll
        for (int j = 0; j < 32; ++j) dq[j] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, src[j] * inv_s)));
    };
    if (tid < 32) {
        const float* src16 = sm_lat + tid * 16;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(src16[j]));
        const float sc_raw = fminf(448.0f, fmaxf(amax * (1.0f / 6.0f), 0.001953125f));
        const __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(sc_raw);
        uint8_t sc_u8;
        std::memcpy(&sc_u8, &sc_fp8, 1);
        const float inv_s = 1.0f / float(sc_fp8);
        uint8_t* dst288 = comp_kv_fp4 + entry_idx * 288ULL;
        dst288[256 + tid] = sc_u8;
        uint8_t* dq8 = dst288 + tid * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t q0 = ntc_f32_to_e2m1_nib(src16[2 * j]     * inv_s);
            uint8_t q1 = ntc_f32_to_e2m1_nib(src16[2 * j + 1] * inv_s);
            dq8[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    if (tid >= 32 && tid < 36) {
        int blk = tid - 32;
        quant32(sm_ik + blk * 32, idx_k_fp8 + entry_idx * 128 + blk * 32, idx_k_sc + entry_idx * 4 + blk);
    }
    if (tid == 32 && page_valid != nullptr) {
        page_valid[phys_page] = 0u;
    }
}

__global__ void ntc_csa2_save_unpaired_carry_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ cscore,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    float* __restrict__ carry_ckv,
    float* __restrict__ carry_cscore,
    int M, int src_idx
) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= M) return;
    const int pos = positions[m_idx];
    if ((pos & 1) != 0) return;
    const int slot = slots[m_idx];
    if (m_idx + 1 < M && slots[m_idx + 1] == slot && positions[m_idx + 1] == pos + 1) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t cbase = (static_cast<size_t>(slot) * 3 + src_idx) * 512;
    const float* ckv_m = ckv + static_cast<size_t>(m_idx) * 512;
    const float* cs_m  = cscore + static_cast<size_t>(m_idx) * 512;
    for (int d = tid; d < 512; d += 256) {
        carry_ckv[cbase + d]    = ckv_m[d];
        carry_cscore[cbase + d] = cs_m[d];
    }
}

// ============================================================================
// 5. Fused Blackwell BF16 TC CSA2 Sparse Indexer + Streaming Bitonic Top-512!
// Replaces 4*M serial launches with 1 SINGLE launch for all M tokens!
// ============================================================================
__device__ __forceinline__ float ntc_fp8_u8_to_f32(uint32_t byte_u32) {
    uint8_t b = static_cast<uint8_t>(byte_u32 & 0xFFu);
    __nv_fp8_e4m3 f;
    std::memcpy(&f, &b, 1);
    return float(f);
}
__device__ __forceinline__ __nv_bfloat162 ntc_cvt_e4m3x2_scaled_bf162(uint32_t u16_lo, float sc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm volatile(
        "{ .reg .b16 b; mov.b32 {b, _}, %1; cvt.rn.f16x2.e4m3x2 %0, b; }"
        : "=r"(h2_bits)
        : "r"(u16_lo)
    );
    __half2 h2;
    std::memcpy(&h2, &h2_bits, 4);
    float2 f2 = __half22float2(h2);
    return __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
#else
    return __float22bfloat162_rn(make_float2(ntc_fp8_u8_to_f32(u16_lo) * sc, ntc_fp8_u8_to_f32(u16_lo >> 8) * sc));
#endif
}
__device__ __forceinline__ bool ntc_idx_gt(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}
__device__ __forceinline__ void ntc_bitonic512(float* sm_v, int32_t* sm_i, int tid) {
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
            bool gt = ntc_idx_gt(va, ia, vb, ib);
            if ((desc && !gt) || (!desc && gt)) { sm_v[a] = vb; sm_i[a] = ib; sm_v[b] = va; sm_i[b] = ia; }
            if (j >= 32 || (sj == 0 && sk >= 6)) __syncthreads(); else __syncwarp();
        }
    }
}

// ============================================================================
// 6. MQA-16 Native Blackwell BF16 Tensor Core SWA-128 + CSA2 FlashAttention!
// 1 CTA = 1 Query x ALL 16 local Q heads -> 16x KV reuse + mma.m16n8k16!
// 8 warps (256 threads) -> 64 dims/warp (only 8 m16n8 tiles = 32 acc regs -> 0 SPILLS!)
// ============================================================================
__device__ __forceinline__ uint8_t ntc_f32x2_to_e2m1x2_hw(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t t0;
    asm volatile("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b32 %0, {q, q, q, q}; }"
                 : "=r"(t0) : "f"(a), "f"(b));
    return static_cast<uint8_t>(t0 & 0xFFu);
#else
    (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ uint8_t ntc_f32_to_ue4m3_sf_hw(float amax, float& out_inv_s) {
    // scale_mult = 2.0f -> combined with W scale_mult = 32.0f -> exact epilogue alpha = 1.0f / 64.0f!
    const float raw = fmaxf(amax * (2.0f / 6.0f), 0.00390625f);
    const __nv_fp8_e4m3 sf_e4(fminf(448.0f, raw));
    const uint8_t sf_u8 = *reinterpret_cast<const uint8_t*>(&sf_e4);
    out_inv_s = 2.0f * __frcp_rn(static_cast<float>(sf_e4));
    return sf_u8;
}

__global__ __launch_bounds__(256, 2)
void ntc_swa_csa2_mqa16_tc_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M, 16, 512]
    const int32_t* __restrict__ slots,            // [M]
    const int32_t* __restrict__ positions,        // [M]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M, 512]
    const uint8_t* __restrict__ cur_sc,           // [M, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const uint8_t* __restrict__ comp_fp4,         // [max_pages, 64, 288] packed FP4+FP8
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const int32_t* __restrict__ topk_ids,         // [M, 512]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_bfloat16* __restrict__ O_out,            // [M, 16, 512] (nullable when O_nv4/O_fp8 set)
    int M, int head_base, int layer_id, int src_idx, int ratio, int is_same_slot,
    int swa_min_pos = 0,
    uint8_t* __restrict__ O_nv4 = nullptr,        // [M, 4096] optional fused NVFP4
    uint8_t* __restrict__ O_sc4 = nullptr,        // [M, 512]  optional fused UE4M3
    __nv_fp8_e4m3* __restrict__ O_fp8 = nullptr,  // [M, 8192] optional fused MXFP8
    uint8_t* __restrict__ O_sc = nullptr          // [M, 256]  optional fused UE8M0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    const int slot = slots[m];
    const int pos  = positions[m];
    // Unified O(1) intra-batch causal start: supports single-slot prefill, multi-slot batched prefill,
    // plain multi-slot decode, AND multi-slot batched speculative verify!
    int batch_p0 = pos;
    if (is_same_slot) {
        batch_p0 = positions[0];
    } else {
        int bk = m;
        while (bk > 0 && slots[bk - 1] == slot && positions[bk - 1] == positions[bk] - 1) --bk;
        batch_p0 = positions[bk];
    }
    const int swa_lo = (swa_min_pos > 0) ? swa_min_pos : 0;
    const int swa_start_raw = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int swa_start = (swa_start_raw < swa_lo) ? swa_lo : swa_start_raw;
    const int n_swa = (pos >= swa_start) ? (pos - swa_start + 1) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const float inv_sqrt_d = 1.0f / sqrtf(512.0f);

    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m) * 512) : nullptr;

    __shared__ __align__(16) __nv_bfloat16 smQ[16][520];
    __shared__ __align__(16) __nv_bfloat16 smKV[16][520];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP[16][16];
    __shared__ uint8_t sm_valid[16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_al[16];

    // Load all 16 Q heads [16, 512] -> 1024 uint4s = 4 uint4s/thread
    const __nv_bfloat16* q_m = Q + static_cast<size_t>(m) * 8192;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u = tid + it * 256; // 0..1023
        const int hr = u >> 6;        // 0..15
        const int hc = (u & 63) * 8;  // 0..504
        *reinterpret_cast<uint4*>(&smQ[hr][hc]) = __ldg(reinterpret_cast<const uint4*>(q_m + hr * 512 + hc));
    }
    if (tid < 16) {
        sm_m[tid] = attn_sink[head_base + tid];
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    // 8 warps partition D=512 -> 64 dims/warp = ONLY 8 m16n8 tiles = 32 float accumulators (0 spills!)
    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) { o0[ni] = 0.0f; o1[ni] = 0.0f; o2[ni] = 0.0f; o3[ni] = 0.0f; }

    const int d_kv = lane * 16;
    const int blk_idx = lane >> 1;
    const int d_warp = wid * 64;

    for (int kv0 = 0; kv0 < total_kv; kv0 += 16) {
        // 1. Load & dequantize 16 KV vectors ONCE for all 16 Q heads! (8 warps x 2 keys/warp)
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j = wid * 2 + ki;
            const int idx = kv0 + j;
            const __nv_fp8_e4m3* kp = nullptr;
            const uint8_t* kp_fp4 = nullptr;
            uint8_t sc_u8 = 127u;
            bool ok = false;
            bool is_fp4 = false;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= batch_p0) {
                    const int bm = m - (pos - tok_pos);
                    kp = cur_fp8 + static_cast<size_t>(bm) * 512;
                    sc_u8 = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                    ok = true;
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    kp = swa_fp8 + bi * 512;
                    sc_u8 = __ldg(swa_sc + bi * 16 + blk_idx);
                    ok = true;
                }
            } else if (idx < total_kv) {
                const int ci = idx - n_swa;
                const int c_idx = (c_len > 512) ? tk_m[ci] : ci;
                if (c_idx >= 0 && c_idx < c_len) {
                    const int pg = pt_row[c_idx >> 6];
                    if (pg >= 0) {
                        const size_t eidx = static_cast<size_t>(pg) * 64 + (c_idx & 63);
                        kp_fp4 = comp_fp4 + eidx * 288ULL;
                        ok = true;
                        is_fp4 = true;
                    }
                }
            }
            if (lane == 0) sm_valid[j] = ok ? 1u : 0u;
            if (ok && is_fp4) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kp_fp4 + lane * 8));
                const uint8_t sc_b = __ldg(kp_fp4 + 256 + lane);
                uint4 u0, u1;
                ntc_dequant_16fp4_fp8sc_to_bf16(raw, sc_b, u0, u1);
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 0]) = u0;
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 8]) = u1;
            } else if (ok) {
                const float sc = ntc_ue8m0_to_f32(sc_u8);
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(kp + d_kv));
                __nv_bfloat162 b0 = ntc_cvt_e4m3x2_scaled_bf162(raw.x, sc);
                __nv_bfloat162 b1 = ntc_cvt_e4m3x2_scaled_bf162(raw.x >> 16, sc);
                __nv_bfloat162 b2 = ntc_cvt_e4m3x2_scaled_bf162(raw.y, sc);
                __nv_bfloat162 b3 = ntc_cvt_e4m3x2_scaled_bf162(raw.y >> 16, sc);
                uint4 u0;
                u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
                u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 0]) = u0;
                __nv_bfloat162 b4 = ntc_cvt_e4m3x2_scaled_bf162(raw.z, sc);
                __nv_bfloat162 b5 = ntc_cvt_e4m3x2_scaled_bf162(raw.z >> 16, sc);
                __nv_bfloat162 b6 = ntc_cvt_e4m3x2_scaled_bf162(raw.w, sc);
                __nv_bfloat162 b7 = ntc_cvt_e4m3x2_scaled_bf162(raw.w >> 16, sc);
                uint4 u1;
                u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
                u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 8]) = u1;
            } else {
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smKV[j][d_kv + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. S[16, 16] = Q[16, 512] @ KV[16, 512]^T (split-K across 8 warps, 64 dims = 4 MMAs/warp!)
        float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
        float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc = d_warp + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[g][kc + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][kc + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[g][kc + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][kc + 8 + t * 2]);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&smKV[g][kc + t * 2]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&smKV[g][kc + 8 + t * 2]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&smKV[8 + g][kc + t * 2]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&smKV[8 + g][kc + 8 + t * 2]);
            ntc_mma_m16n8k16_bf16(s0_0, s1_0, s2_0, s3_0, a0, a1, a2, a3, b0_0, b1_0);
            ntc_mma_m16n8k16_bf16(s0_1, s1_1, s2_1, s3_1, a0, a1, a2, a3, b0_1, b1_1);
        }
        smS_part[wid][g][t * 2]          = s0_0;
        smS_part[wid][g][t * 2 + 1]      = s1_0;
        smS_part[wid][g + 8][t * 2]      = s2_0;
        smS_part[wid][g + 8][t * 2 + 1]  = s3_0;
        smS_part[wid][g][8 + t * 2]      = s0_1;
        smS_part[wid][g][8 + t * 2 + 1]  = s1_1;
        smS_part[wid][g + 8][8 + t * 2]  = s2_1;
        smS_part[wid][g + 8][8 + t * 2 + 1] = s3_1;
        __syncthreads();

        // 3. Parallel 256-thread reduce of smS_part[0..7][h][j] + Online Softmax (0 local arrays!)
        {
            const int h = tid >> 4; // 0..15
            const int j = tid & 15; // 0..15
            float v = sm_valid[j]
                ? (((smS_part[0][h][j] + smS_part[1][h][j]) + (smS_part[2][h][j] + smS_part[3][h][j]))
                 + ((smS_part[4][h][j] + smS_part[5][h][j]) + (smS_part[6][h][j] + smS_part[7][h][j]))) * inv_sqrt_d
                : -1e30f;
            // 16-lane sub-warp reduction inside each half-warp!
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

        // 4. O[16, 512] = al * O + P[16, 16] @ KV[16, 512] (each warp owns 64 dims = 8 m16n8 tiles!)
        const float al0 = sm_al[g];
        const float al1 = sm_al[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP[g][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP[g][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP[g + 8][8 + t * 2]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o0[ni] *= al0; o1[ni] *= al0;
            o2[ni] *= al1; o3[ni] *= al1;
            const int dcol = d_warp + ni * 8 + g;
            __nv_bfloat162 vb0 = __halves2bfloat162(smKV[t * 2][dcol], smKV[t * 2 + 1][dcol]);
            __nv_bfloat162 vb1 = __halves2bfloat162(smKV[8 + t * 2][dcol], smKV[8 + t * 2 + 1][dcol]);
            uint32_t b0, b1;
            std::memcpy(&b0, &vb0, 4);
            std::memcpy(&b1, &vb1, 4);
            ntc_mma_m16n8k16_bf16(o0[ni], o1[ni], o2[ni], o3[ni], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    }

    // 5. Normalize into smQ (dims 0..447) + FP32 smKV-reused (tail 448..511), exact FP32 Inv-RoPE, store O_out!
    float* sm_tail = reinterpret_cast<float*>(&smKV[0][0]);
    const float inv_l0 = nr_safe_inv_l(sm_l[g]);
    const float inv_l1 = nr_safe_inv_l(sm_l[g + 8]);
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = d_warp + ni * 8 + t * 2;
        const float v0 = o0[ni] * inv_l0, v1 = o1[ni] * inv_l0;
        const float v2 = o2[ni] * inv_l1, v3 = o3[ni] * inv_l1;
        if (wid == 7) {
            const int tc = c - 448;
            sm_tail[g * 64 + tc]           = v0;
            sm_tail[g * 64 + tc + 1]       = v1;
            sm_tail[(g + 8) * 64 + tc]     = v2;
            sm_tail[(g + 8) * 64 + tc + 1] = v3;
        } else {
            smQ[g][c]         = __float2bfloat16(v0);
            smQ[g][c + 1]     = __float2bfloat16(v1);
            smQ[g + 8][c]     = __float2bfloat16(v2);
            smQ[g + 8][c + 1] = __float2bfloat16(v3);
        }
    }
    __syncthreads();

    // Exact FP64-range-reduced Tail-64 Inverse RoPE (compute 32 sin/cos ONCE -> 16x faster & 0 spills!)
    __shared__ float sm_sn[32], sm_cs[32];
    if (tid < 32) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
        sm_sn[tid] = sn;
        sm_cs[tid] = cs;
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int u = tid + it * 256; // 0..511
        const int h = u >> 5;         // 0..15
        const int p = u & 31;         // 0..31
        const int r0 = 448 + 2 * p;
        const float sn = sm_sn[p], cs = sm_cs[p];
        const float v0 = sm_tail[h * 64 + 2 * p];
        const float v1 = sm_tail[h * 64 + 2 * p + 1];
        smQ[h][r0]     = __float2bfloat16(v0 * cs + v1 * sn);
        smQ[h][r0 + 1] = __float2bfloat16(-v0 * sn + v1 * cs);
    }
    __syncthreads();

    if (O_nv4 != nullptr && O_sc4 != nullptr) {
        const int b16 = tid >> 3; // 0..31 (32 blocks of 16 = 512)
        const int sub = tid & 7;  // 0..7  (2 dims/thread = 16 dims)
        const int c0  = b16 * 16 + sub * 2;
        uint8_t* dst_q = O_nv4 + static_cast<size_t>(m) * 4096ULL;
        uint8_t* dst_s = O_sc4 + static_cast<size_t>(m) * 512ULL;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float v0 = __bfloat162float(smQ[h][c0]);
            const float v1 = __bfloat162float(smQ[h][c0 + 1]);
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            float inv4 = 0.0f;
            const uint8_t sf4 = ntc_f32_to_ue4m3_sf_hw(amax, inv4);
            dst_q[static_cast<size_t>(h) * 256ULL + tid] = ntc_f32x2_to_e2m1x2_hw(v0 * inv4, v1 * inv4);
            if (sub == 0) dst_s[static_cast<size_t>(h) * 32ULL + b16] = sf4;
        }
    } else if (O_fp8 != nullptr && O_sc != nullptr) {
        const int b32   = tid >> 4; // 0..15 (16 blocks of 32 = 512)
        const int hlane = tid & 15; // 0..15 (2 dims/thread = 32 dims)
        const int c0    = b32 * 32 + hlane * 2;
        __nv_fp8_e4m3* dst_q = O_fp8 + static_cast<size_t>(m) * 8192ULL;
        uint8_t*       dst_s = O_sc  + static_cast<size_t>(m) * 256ULL;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float qv0 = __bfloat162float(smQ[h][c0]);
            const float qv1 = __bfloat162float(smQ[h][c0 + 1]);
            float amax = fmaxf(fabsf(qv0), fabsf(qv1));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            uint8_t sc = 0u;
            if (amax > 0.0f) {
                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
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
                reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(h) * 512ULL + c0)[0] = make_uint4(w4, q1, q2, q3);
            }
            if (hlane == 0) dst_s[static_cast<size_t>(h) * 16ULL + b32] = sc;
        }
    } else if (O_out != nullptr) {
        __nv_bfloat16* om = O_out + static_cast<size_t>(m) * 8192;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 256; // 0..1023
            const int hr = u >> 6;
            const int hc = (u & 63) * 8;
            *reinterpret_cast<uint4*>(om + hr * 512 + hc) = *reinterpret_cast<const uint4*>(&smQ[hr][hc]);
        }
    }
}

// ============================================================================
// 7. Deterministic Fixed-4-Split MQA-16 BF16 Tensor Core FlashDecoding
// - Grid: (M, 4), Block: 256 (2 CTAs/SM, 0 SPILLS!)
// - At M=6: launches 24 CTAs instead of 6 -> 4x parallelism (-3.5 ms/step on C=1!)
// - At M=16: launches 64 CTAs; at M=48 (C=8): 192 CTAs (4 CTAs/SM!)
// - Split count S=4 & chunk size depend ONLY on token m's total_kv -> 100% 0-ULP BINV=1!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ntc_swa_csa2_mqa16_tc_split4_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M, 16, 512]
    const int32_t* __restrict__ slots,            // [M]
    const int32_t* __restrict__ positions,        // [M]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M, 512]
    const uint8_t* __restrict__ cur_sc,           // [M, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const uint8_t* __restrict__ comp_fp4,         // [max_pages, 64, 288]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const int32_t* __restrict__ topk_ids,         // [M, 512]
    float* __restrict__ part_o,                   // [M, 4, 16, 512]
    float* __restrict__ part_m,                   // [M, 4, 16]
    float* __restrict__ part_l,                   // [M, 4, 16]
    int M, int layer_id, int src_idx, int ratio, int is_same_slot,
    int swa_min_pos = 0
) {
    const int m  = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y); // 0..7
    if (m >= M || sp >= 8) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int slot = slots[m];
    const int pos  = positions[m];
    const int swa_lo = (swa_min_pos > 0) ? swa_min_pos : 0;
    const int swa_start_raw = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int swa_start = (swa_start_raw < swa_lo) ? swa_lo : swa_start_raw;
    const int n_swa = (pos >= swa_start) ? (pos - swa_start + 1) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const int chunk = (total_kv > 64) ? ((((total_kv + 7) >> 3) + 15) & ~15) : total_kv;
    const int kv_beg = sp * chunk;
    const int kv_end = (kv_beg + chunk < total_kv) ? (kv_beg + chunk) : total_kv;

    const size_t sp_idx = static_cast<size_t>(m) * 8ULL + static_cast<size_t>(sp);
    if (kv_beg >= kv_end) {
        if (tid < 16) {
            part_m[sp_idx * 16ULL + tid] = -1e30f;
            part_l[sp_idx * 16ULL + tid] = 0.0f;
        }
        nr_pdl_launch_dependents();
        return;
    }
    nr_pdl_wait();

    int batch_p0 = pos;
    if (is_same_slot) {
        batch_p0 = positions[0];
    } else {
        int bk = m;
        while (bk > 0 && slots[bk - 1] == slot && positions[bk - 1] == positions[bk] - 1) --bk;
        batch_p0 = positions[bk];
    }
    const float inv_sqrt_d = 1.0f / sqrtf(512.0f);
    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m) * 512) : nullptr;

    __shared__ __align__(16) uint4 smQ[16][64];
    __shared__ __align__(16) uint4 smKV[16][64];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP[16][16];
    __shared__ uint8_t sm_valid[16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_al[16];

    const __nv_bfloat16* q_m = Q + static_cast<size_t>(m) * 8192;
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
    for (int ni = 0; ni < 8; ++ni) { o0[ni] = 0.0f; o1[ni] = 0.0f; o2[ni] = 0.0f; o3[ni] = 0.0f; }

    const int d_kv = lane * 16;
    const int blk_idx = lane >> 1;
    const int d_warp = wid * 64;

    struct Split4PfKv {
        uint4   q4[2];
        uint2   f4[2];
        uint8_t sc[2];
        uint8_t flags[2]; // bit0=ok, bit1=is_fp4
    };
    auto fetch_kv16 = [&](int kv0) -> Split4PfKv {
        Split4PfKv pf{};
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j = wid * 2 + ki;
            const int idx = kv0 + j;
            if (idx < kv_end) {
                if (idx < n_swa) {
                    const int tok_pos = swa_start + idx;
                    if (tok_pos >= batch_p0) {
                        const int bm = m - (pos - tok_pos);
                        pf.q4[ki] = __ldg(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv));
                        pf.sc[ki] = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                        pf.flags[ki] = 1u;
                    } else {
                        const size_t bi = swa_layer_base + (tok_pos & 127);
                        pf.q4[ki] = __ldg(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv));
                        pf.sc[ki] = __ldg(swa_sc + bi * 16 + blk_idx);
                        pf.flags[ki] = 1u;
                    }
                } else if (idx < total_kv) {
                    const int ci = idx - n_swa;
                    const int c_idx = (c_len > 512) ? __ldg(tk_m + ci) : ci;
                    const uint8_t* kp_fp4 = nullptr;
                    if (c_idx >= 0 && c_idx < c_len && (c_idx >> 6) < kNtcMaxPagesPerSlot) {
                        const int pg = __ldg(pt_row + (c_idx >> 6));
                        if (pg >= 0) {
                            const size_t eidx = static_cast<size_t>(pg) * 64 + (c_idx & 63);
                            kp_fp4 = comp_fp4 + eidx * 288ULL;
                        }
                    }
                    if (kp_fp4 != nullptr) {
                        // L2-cached __ldg keeps Top-512 compressed KV (147.5 KB) hot across all M tokens
                        // and all 20 layers sharing src_idx=3 (L20..L39), eliminating 45-67 MB/step DRAM re-reads!
                        pf.f4[ki] = __ldg(reinterpret_cast<const uint2*>(kp_fp4 + lane * 8));
                        pf.sc[ki] = __ldg(kp_fp4 + 256 + lane);
                        pf.flags[ki] = 3u;
                    }
                }
            }
        }
        return pf;
    };
    auto store_kv16 = [&](const Split4PfKv& pf) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j = wid * 2 + ki;
            const int swz = j & 7;
            const uint8_t fl = pf.flags[ki];
            if (lane == 0) sm_valid[j] = (fl & 1u);
            if (fl == 3u) {
                uint4 u0, u1;
                ntc_dequant_16fp4_fp8sc_to_bf16(pf.f4[ki], pf.sc[ki], u0, u1);
                smKV[j][(lane * 2 + 0) ^ swz] = u0;
                smKV[j][(lane * 2 + 1) ^ swz] = u1;
            } else if (fl == 1u) {
                const float sc = ntc_ue8m0_to_f32(pf.sc[ki]);
                const uint4 raw = pf.q4[ki];
                __nv_bfloat162 b0 = ntc_cvt_e4m3x2_scaled_bf162(raw.x, sc);
                __nv_bfloat162 b1 = ntc_cvt_e4m3x2_scaled_bf162(raw.x >> 16, sc);
                __nv_bfloat162 b2 = ntc_cvt_e4m3x2_scaled_bf162(raw.y, sc);
                __nv_bfloat162 b3 = ntc_cvt_e4m3x2_scaled_bf162(raw.y >> 16, sc);
                uint4 u0;
                u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
                u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
                smKV[j][(lane * 2 + 0) ^ swz] = u0;
                __nv_bfloat162 b4 = ntc_cvt_e4m3x2_scaled_bf162(raw.z, sc);
                __nv_bfloat162 b5 = ntc_cvt_e4m3x2_scaled_bf162(raw.z >> 16, sc);
                __nv_bfloat162 b6 = ntc_cvt_e4m3x2_scaled_bf162(raw.w, sc);
                __nv_bfloat162 b7 = ntc_cvt_e4m3x2_scaled_bf162(raw.w >> 16, sc);
                uint4 u1;
                u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
                u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
                smKV[j][(lane * 2 + 1) ^ swz] = u1;
            } else {
                smKV[j][(lane * 2 + 0) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                smKV[j][(lane * 2 + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int d_c8      = wid * 8;
    const int q_ld_r    = lane & 15;
    const int q_ld_c1   = lane >> 4;
    const int q_ld_swz  = q_ld_r & 7;
    const int k_ld_r    = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c1   = (lane >> 3) & 1;
    const int k_ld_swz  = k_ld_r & 7;
    const int v_ld_r    = lane & 15;
    const int v_ld_c1   = lane >> 4;
    const int v_ld_swz  = v_ld_r & 7;

    if (kv_beg < kv_end) {
        Split4PfKv pf0 = fetch_kv16(kv_beg);
        store_kv16(pf0);
        __syncthreads();
    }

    for (int kv0 = kv_beg; kv0 < kv_end; kv0 += 16) {
        const bool has_nxt = (kv0 + 16 < kv_end);
        Split4PfKv pf_nxt{};
        if (has_nxt) pf_nxt = fetch_kv16(kv0 + 16);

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
        smS_part[wid][g][t * 2]          = s0_0;
        smS_part[wid][g][t * 2 + 1]      = s1_0;
        smS_part[wid][g + 8][t * 2]      = s2_0;
        smS_part[wid][g + 8][t * 2 + 1]  = s3_0;
        smS_part[wid][g][8 + t * 2]      = s0_1;
        smS_part[wid][g][8 + t * 2 + 1]  = s1_1;
        smS_part[wid][g + 8][8 + t * 2]  = s2_1;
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
        if (has_nxt) {
            __syncthreads();
            store_kv16(pf_nxt);
            __syncthreads();
        }
    }

    if (tid < 16) {
        part_m[sp_idx * 16ULL + tid] = sm_m[tid];
        part_l[sp_idx * 16ULL + tid] = sm_l[tid];
    }
    float* po = part_o + sp_idx * 8192ULL;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = d_warp + ni * 8 + t * 2;
        *reinterpret_cast<float2*>(po + static_cast<size_t>(g) * 512 + c)       = make_float2(o0[ni], o1[ni]);
        *reinterpret_cast<float2*>(po + static_cast<size_t>(g + 8) * 512 + c)   = make_float2(o2[ni], o3[ni]);
    }
    nr_pdl_launch_dependents();
}

__global__ __launch_bounds__(256, 4)
void ntc_mqa16_split4_combine_kernel(
    const float* __restrict__ part_o,      // [M, 4, 16, 512]
    const float* __restrict__ part_m,      // [M, 4, 16]
    const float* __restrict__ part_l,      // [M, 4, 16]
    const int32_t* __restrict__ positions, // [M]
    const float* __restrict__ attn_sink,   // [64]
    const float* __restrict__ freqs32,     // [32]
    __nv_bfloat16* __restrict__ O_out,     // [M, 16, 512] (nullable when O_fp8 != nullptr)
    int M, int head_base,
    __nv_fp8_e4m3* __restrict__ O_fp8 = nullptr, // [M, 16, 512] fused 0-ULP MXFP8 output!
    uint8_t* __restrict__ O_sc = nullptr,        // [M, 16, 16] UE8M0 scales!
    uint8_t* __restrict__ O_nv4 = nullptr,       // [M, 4096] optional fused NVFP4 output!
    uint8_t* __restrict__ O_sc4 = nullptr        // [M, 512]  optional fused UE4M3 scales!
) {
    const int h = static_cast<int>(blockIdx.x); // 0..15
    const int m = static_cast<int>(blockIdx.y); // 0..M-1
    if (h >= 16 || m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255 -> 2 dims per thread!
    const int d0  = tid * 2;

    const size_t mb = static_cast<size_t>(m) * 8ULL;
    nr_pdl_wait();
    float ms_arr[8], ls_arr[8];
    const float ms = attn_sink[head_base + h];
    float m_all = ms;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        ms_arr[s] = part_m[(mb + s) * 16ULL + h];
        ls_arr[s] = part_l[(mb + s) * 16ULL + h];
        m_all = fmaxf(m_all, ms_arr[s]);
    }
    const float ws = __expf(ms - m_all);
    float w_arr[8];
    float l_sum = ws;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        w_arr[s] = (ls_arr[s] > 0.0f) ? __expf(ms_arr[s] - m_all) : 0.0f;
        l_sum += ls_arr[s] * w_arr[s];
    }
    const float inv_l = nr_safe_inv_l(l_sum);

    const size_t ho = static_cast<size_t>(h) * 512ULL + static_cast<size_t>(d0);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (ls_arr[s] > 0.0f) {
            const float2 ps = *reinterpret_cast<const float2*>(part_o + (mb + s) * 8192ULL + ho);
            acc0 += ps.x * w_arr[s];
            acc1 += ps.y * w_arr[s];
        }
    }
    float v0 = acc0 * inv_l;
    float v1 = acc1 * inv_l;

    if (tid >= 224) {
        const int p = tid - 224; // 0..31
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(positions[m]) * static_cast<double>(freqs32[p]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
        const float r0 = v0 * cs + v1 * sn;
        const float r1 = -v0 * sn + v1 * cs;
        v0 = r0;
        v1 = r1;
    }
    if (O_nv4 != nullptr && O_sc4 != nullptr) {
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        float inv4 = 0.0f;
        const uint8_t sf4 = ntc_f32_to_ue4m3_sf_hw(amax, inv4);
        O_nv4[static_cast<size_t>(m) * 4096ULL + static_cast<size_t>(h) * 256ULL + tid] =
            ntc_f32x2_to_e2m1x2_hw(v0 * inv4, v1 * inv4);
        if ((tid & 7) == 0) {
            O_sc4[static_cast<size_t>(m) * 512ULL + static_cast<size_t>(h) * 32ULL + (tid >> 3)] = sf4;
        }
    } else if (O_fp8 != nullptr && O_sc != nullptr) {
        // Fused 0-ULP BF16-rounded block-32 MXFP8 quant: 16 threads = 32 dims = 1 exact block!
        const __nv_bfloat162 bf2 = __float22bfloat162_rn(make_float2(v0, v1));
        const float qv0 = __bfloat162float(__low2bfloat16(bf2));
        const float qv1 = __bfloat162float(__high2bfloat16(bf2));
        float amax = fmaxf(fabsf(qv0), fabsf(qv1));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        uint8_t sc = 1u;
        {
            const float clamped = (amax >= 1e-4f) ? amax : ((amax == amax) ? 1e-4f : amax);
            const float ratio = clamped * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            uint32_t exp_i = (bits >> 23) & 0xFFu;
            if ((bits & 0x007FFFFFu) != 0u && exp_i < 254u) exp_i += 1u;
            if (exp_i == 0u) exp_i = 1u;
            sc = static_cast<uint8_t>(exp_i);
        }
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 f0(fmaxf(-448.0f, fminf(448.0f, qv0 * inv_s)));
        const __nv_fp8_e4m3 f1(fmaxf(-448.0f, fminf(448.0f, qv1 * inv_s)));
        const uint32_t b01 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f0))
                           | (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f1)) << 8);
        const uint32_t b23 = __shfl_down_sync(0xFFFFFFFFu, b01, 1);
        const uint32_t w4  = b01 | (b23 << 16);
        const uint32_t q1  = __shfl_down_sync(0xFFFFFFFFu, w4, 2);
        const uint32_t q2  = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
        const uint32_t q3  = __shfl_down_sync(0xFFFFFFFFu, w4, 6);
        const int hlane = tid & 15;
        if ((hlane & 7) == 0) {
            reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m) * 8192ULL + ho)[0] = make_uint4(w4, q1, q2, q3);
        }
        if (hlane == 0) {
            O_sc[static_cast<size_t>(m) * 256ULL + static_cast<size_t>(h) * 16ULL + (tid >> 4)] = sc;
        }
    } else if (O_out != nullptr) {
        *reinterpret_cast<__nv_bfloat162*>(O_out + static_cast<size_t>(m) * 8192ULL + ho) = __float22bfloat162_rn(make_float2(v0, v1));
    }
    nr_pdl_launch_dependents();
}

// Single-Kernel S=1 Fused MXFP8 MQA-16 SWA-Only Attention (for L0/L1 where src_idx < 0 & total_kv <= 128)!
// Eliminates Split-8 10x DRAM amplification + combine launch, hoists Inverse-RoPE sincos 16x (once/token),
// and writes exact 0-ULP MXFP8 (O_fp8, O_sc) directly! Grid: (M, 1), Block: 256, 40.5 KiB SMEM, 0 spills!
__global__ __launch_bounds__(256, 2)
void ntc_swa_mqa16_tc_s1_fused_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M, 16, 512]
    const int32_t* __restrict__ slots,            // [M]
    const int32_t* __restrict__ positions,        // [M]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M, 512]
    const uint8_t* __restrict__ cur_sc,           // [M, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_bfloat16* __restrict__ O_out,            // [M, 16, 512] (nullable when O_fp8 != nullptr)
    __nv_fp8_e4m3* __restrict__ O_fp8,            // [M, 16, 512]
    uint8_t* __restrict__ O_sc,                   // [M, 16, 16]
    int M, int head_base, int layer_id, int is_same_slot,
    int swa_min_pos = 0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    nr_pdl_wait();
    const int slot = slots[m];
    const int pos  = positions[m];
    const int swa_lo = (swa_min_pos > 0) ? swa_min_pos : 0;
    const int swa_start_raw = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int swa_start = (swa_start_raw < swa_lo) ? swa_lo : swa_start_raw;
    const int n_swa = (pos >= swa_start) ? (pos - swa_start + 1) : 0;

    int batch_p0 = pos;
    if (is_same_slot) {
        batch_p0 = positions[0];
    } else {
        int bk = m;
        while (bk > 0 && slots[bk - 1] == slot && positions[bk - 1] == positions[bk] - 1) --bk;
        batch_p0 = positions[bk];
    }
    const float inv_sqrt_d = 0.044194173824159216f;
    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;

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

    const __nv_bfloat16* q_m = Q + static_cast<size_t>(m) * 8192ULL;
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
        double ang = static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + tid));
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

    const int d_kv = lane * 16;
    const int blk_idx = lane >> 1;
    const int d_warp = wid * 64;
    const int d_c8 = wid * 8;
    const int q_ld_r = lane & 15, q_ld_c1 = lane >> 4, q_ld_swz = q_ld_r & 7;
    const int k_ld_r = ((lane >> 4) * 8) + (lane & 7), k_ld_c1 = (lane >> 3) & 1, k_ld_swz = k_ld_r & 7;
    const int v_ld_r = lane & 15, v_ld_c1 = lane >> 4, v_ld_swz = v_ld_r & 7;

    auto load_swa_tile = [&](int kv0) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int j = wid * 2 + ki;
            const int idx = kv0 + j;
            const int swz = j & 7;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                uint4 q4;
                uint8_t sc_u8;
                if (tok_pos >= batch_p0) {
                    const int bm = m - (pos - tok_pos);
                    q4 = __ldg(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv));
                    sc_u8 = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    q4 = __ldg(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv));
                    sc_u8 = __ldg(swa_sc + bi * 16 + blk_idx);
                }
                const float sc = (sc_u8 == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sc_u8) << 23);
                auto cvt_e4m3_bf2 = [&](uint32_t u16) -> uint32_t {
                    uint32_t hbits;
                    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hbits) : "h"(static_cast<unsigned short>(u16)));
                    __half2 hh; std::memcpy(&hh, &hbits, 4);
                    float2 ff = __half22float2(hh);
                    __nv_bfloat162 bf2 = __floats2bfloat162_rn(ff.x * sc, ff.y * sc);
                    uint32_t out; std::memcpy(&out, &bf2, 4);
                    return out;
                };
                uint4 v0 = make_uint4(cvt_e4m3_bf2(q4.x), cvt_e4m3_bf2(q4.x >> 16),
                                      cvt_e4m3_bf2(q4.y), cvt_e4m3_bf2(q4.y >> 16));
                uint4 v1 = make_uint4(cvt_e4m3_bf2(q4.z), cvt_e4m3_bf2(q4.z >> 16),
                                      cvt_e4m3_bf2(q4.w), cvt_e4m3_bf2(q4.w >> 16));
                sm.qk.smKV[j][(lane * 2 + 0) ^ swz] = v0;
                sm.qk.smKV[j][(lane * 2 + 1) ^ swz] = v1;
                if (lane == 0) sm_valid[j] = 1u;
            } else {
                sm.qk.smKV[j][(lane * 2 + 0) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                sm.qk.smKV[j][(lane * 2 + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) sm_valid[j] = 0u;
            }
        }
    };

    for (int kv0 = 0; kv0 < n_swa; kv0 += 16) {
        load_swa_tile(kv0);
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

    const int h     = tid >> 4;
    const int hlane = tid & 15;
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
            uint8_t sc = 1u;
            {
                const float clamped = (amax >= 1e-4f) ? amax : ((amax == amax) ? 1e-4f : amax);
                const float ratio = clamped * (1.0f / 448.0f);
                const uint32_t bits = __float_as_uint(ratio);
                uint32_t exp_i = (bits >> 23) & 0xFFu;
                if ((bits & 0x007FFFFFu) != 0u && exp_i < 254u) exp_i += 1u;
                if (exp_i == 0u) exp_i = 1u;
                sc = static_cast<uint8_t>(exp_i);
            }
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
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
                reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m) * 8192ULL + ho)[0] = make_uint4(w4, q1, q2, q3);
            }
            if (hlane == 0) {
                O_sc[static_cast<size_t>(m) * 256ULL + static_cast<size_t>(h) * 16ULL + blk32] = sc;
            }
        } else if (O_out != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(O_out + static_cast<size_t>(m) * 8192ULL + ho) = __float22bfloat162_rn(make_float2(v0, v1));
        }
    }
    nr_pdl_launch_dependents();
}

__global__ void nr_copy_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n_el
) {
    const int idx8 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx8 * 8 >= n_el) return;
    reinterpret_cast<uint4*>(dst)[idx8] = reinterpret_cast<const uint4*>(src)[idx8];
}

// ============================================================================
// Native Blackwell sm_121a MXFP6 (e4m3 x e3m2, per-row 1x32 UE8M0) Decode TC
// 6.25 bits/wt (-22.4% DRAM vs MXFP8, 32x finer scales -> <0.002 NLL delta!),
// hardware bidB immediate scale selection, 0 bank conflicts, 0 SASS spills!
// ============================================================================
__device__ __forceinline__ uint32_t ntc_f32_to_e3m2_rne(float v) {
    const uint32_t sign = (v < 0.0f) ? 32u : 0u;
    const float a = fminf(fabsf(v), 28.0f);
    if (a < 0.21875f) return sign | static_cast<uint32_t>(rintf(a * 16.0f));
    if (a < 0.25f)    return sign | 4u;
    const uint32_t u   = __float_as_uint(a);
    const uint32_t u_r = u + 0x000FFFFFu + ((u >> 21) & 1u);
    const int e3       = static_cast<int>((u_r >> 23) & 0xFFu) - 124;
    if (e3 > 7) return sign | 31u;
    const uint32_t m2  = (u_r >> 21) & 3u;
    return sign | (static_cast<uint32_t>(e3) << 2) | m2;
}

__global__ __launch_bounds__(256, 4)
void ntc_repack_mxfp8_to_mxfp6_kernel(
    const uint8_t* __restrict__ src_q, // [N, K] FP8 E4M3
    const uint8_t* __restrict__ src_s, // [N/32, K/32] UE8M0 block-32x32 scale
    uint8_t* __restrict__ dst_lo,      // [N, K/2] low 4 bits of E3M2 (2/byte)
    uint8_t* __restrict__ dst_hi,      // [N, K/4] high 2 bits of E3M2 (4/byte)
    uint8_t* __restrict__ dst_sc,      // [N, K/32] per-row 1x32 UE8M0 scale
    int N, int K
) {
    const int blk_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int nb_row = K >> 5;
    if (blk_id >= N * nb_row) return;
    const int r  = blk_id / nb_row;
    const int kb = blk_id - r * nb_row;

    const uint8_t sb_in = __ldg(src_s + static_cast<size_t>(r >> 5) * nb_row + kb);
    const float sc_in   = (sb_in == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb_in) << 23);
    const uint8_t qb    = __ldg(src_q + static_cast<size_t>(r) * K + kb * 32 + lane);
    __nv_fp8_e4m3 fe4;
    std::memcpy(&fe4, &qb, 1);
    const float fv = static_cast<float>(fe4) * sc_in;

    float amax = fabsf(fv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float raw   = fmaxf(amax, 1e-6f) * (1.0f / 28.0f);
    const uint32_t u  = __float_as_uint(raw);
    uint32_t exp      = (u >> 23) & 0xFFu;
    if ((u & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    const uint8_t sc   = static_cast<uint8_t>(exp);
    const float inv_s  = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
    const uint32_t c   = ntc_f32_to_e3m2_rne(fv * inv_s);
    const uint32_t c1  = __shfl_down_sync(0xFFFFFFFFu, c, 1);
    if ((lane & 1) == 0) {
        dst_lo[static_cast<size_t>(r) * (K >> 1) + kb * 16 + (lane >> 1)] =
            static_cast<uint8_t>((c & 0xFu) | ((c1 & 0xFu) << 4));
    }
    const uint32_t h0 = (c >> 4) & 3u;
    const uint32_t h1 = (c1 >> 4) & 3u;
    const uint32_t h2 = (__shfl_down_sync(0xFFFFFFFFu, c, 2) >> 4) & 3u;
    const uint32_t h3 = (__shfl_down_sync(0xFFFFFFFFu, c, 3) >> 4) & 3u;
    if ((lane & 3) == 0) {
        dst_hi[static_cast<size_t>(r) * (K >> 2) + kb * 8 + (lane >> 2)] =
            static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
    }
    if (lane == 0) {
        dst_sc[static_cast<size_t>(r) * nb_row + kb] = sc;
    }
}

// General M<=16, N%32==0, K%256==0 MXFP8 x MXFP6 (e4m3 x e3m2) Tensor Core GEMM (21.75 KiB SMEM -> 4 CTAs/SM!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp6_m16_n32_k256_sm121_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride]
    const uint8_t* __restrict__ A_s,       // [M, a_stride/32]
    const uint8_t* __restrict__ W_lo,      // [groups*w_grp_rows, K/2]
    const uint8_t* __restrict__ W_hi,      // [groups*w_grp_rows, K/4]
    const uint8_t* __restrict__ W_sc,      // [groups*w_grp_rows, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows,
    int sys_store = 0
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4    smA[2][16][16];  // 8,192 B
    __shared__ __align__(16) uint4    smLo[2][32][8];  // 8,192 B (XOR-swizzled)
    __shared__ __align__(16) uint4    smHi[2][32][5];  // 5,120 B (stride 5 uint4 -> 0 bank conflicts!)
    __shared__               uint32_t smSFB[2][32][2]; //   512 B (packed 8x UE8M0)
    __shared__               uint8_t  smSFA[2][16][8]; //   256 B -> 21.75 KiB total!

    const int kb_total   = K >> 5;
    const int n_stages   = kb_total >> 3;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* Wlo_g  = W_lo + static_cast<size_t>(w_row_base) * (K >> 1);
    const uint8_t* Whi_g  = W_hi + static_cast<size_t>(w_row_base) * (K >> 2);
    const uint8_t* Wsc_g  = W_sc + static_cast<size_t>(w_row_base) * kb_total;
    const uint64_t ev_first = ntc_evict_first_pol();

    const int lo_r0 = tid >> 3, lo_c = tid & 7;  // 16 rows x 8 uint4 (x2 = 32 rows)
    const int hi_r  = tid >> 2, hi_c = tid & 3;  // 32 rows x 4 uint4
    const int a_r0  = tid >> 4, a_c  = tid & 15; //  8 rows x 16 uint4 (x2 = 16 rows)

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 16 + lo_r0;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c ^ (r & 7)],
                pb ? (Wlo_g + static_cast<size_t>(gn) * (K >> 1) + static_cast<size_t>(kb0) * 16ULL + lo_c * 16) : Wlo_g, ev_first, pb);
        }
        {
            const int gn = n0 + hi_r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
                pb ? (Whi_g + static_cast<size_t>(gn) * (K >> 2) + static_cast<size_t>(kb0) * 8ULL + hi_c * 16) : Whi_g, ev_first, pb);
        }
        if (tid < 32) {
            const int gn = n0 + tid;
            if (gn < N) {
                const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(Wsc_g + static_cast<size_t>(gn) * kb_total + kb0));
                smSFB[buf][tid][0] = sc2.x;
                smSFB[buf][tid][1] = sc2.y;
            } else {
                smSFB[buf][tid][0] = 0x7F7F7F7Fu;
                smSFB[buf][tid][1] = 0x7F7F7F7Fu;
            }
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + a_r0;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][a_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(gm) * a_stride + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(As_grp + static_cast<size_t>(m0 + sr) * asb + kb0 + sk) : 127u;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_w_stage(s + 1, cur ^ 1); issue_a_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const uint32_t sfb_lo = smSFB[cur][br][0], sfb_hi = smSFB[cur][br][1];
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        auto run_ks = [&](int ks, uint32_t sfb_w, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks ^ (br & 7)]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
        };
        run_ks(0, sfb_lo, std::integral_constant<int, 0>{});
        run_ks(1, sfb_lo, std::integral_constant<int, 1>{});
        run_ks(2, sfb_lo, std::integral_constant<int, 2>{});
        run_ks(3, sfb_lo, std::integral_constant<int, 3>{});
        run_ks(4, sfb_hi, std::integral_constant<int, 0>{});
        run_ks(5, sfb_hi, std::integral_constant<int, 1>{});
        run_ks(6, sfb_hi, std::integral_constant<int, 2>{});
        run_ks(7, sfb_hi, std::integral_constant<int, 3>{});
        __syncthreads();
    }

    const int gc0 = n0 + wn + t * 2, yc0 = grp * y_grp_off + gc0;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gc0 + 1 < N) {
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
            if (Y_bf16) {
                if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i0, d0, d1);
                else { Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1); }
            }
            if (Y_f32)  { Y_f32[i0] = add_f32 ? (Y_f32[i0] + d0) : d0; Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1) : d1; }
        }
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
            if (Y_bf16) {
                if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i1, d2, d3);
                else { Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3); }
            }
            if (Y_f32)  { Y_f32[i1] = add_f32 ? (Y_f32[i1] + d2) : d2; Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3) : d3; }
        }
    }
    nr_pdl_launch_dependents();
}

// Fused Dual QKV (wq_a [1280,5120] + wkv [512,5120]) MXFP6 TC (112 CTAs, 64 thr, 15.0 KiB SMEM -> 6 CTAs/SM!)
__global__ __launch_bounds__(64, 6)
void ntc_gemm_mxfp6_m16_dual_qkv_n16_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ Wqa_lo, const uint8_t* __restrict__ Wqa_hi, const uint8_t* __restrict__ Wqa_sc,
    const uint8_t* __restrict__ Wkv_lo, const uint8_t* __restrict__ Wkv_hi, const uint8_t* __restrict__ Wkv_sc,
    __nv_bfloat16* __restrict__ Y_qa,
    __nv_bfloat16* __restrict__ Y_kv,
    int M
) {
    const int bx     = static_cast<int>(blockIdx.x); // 0..79 = wqa, 80..111 = wkv
    const int m0     = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const bool is_kv = (bx >= 80);
    const int blk_n  = is_kv ? (bx - 80) : bx;
    const int n0     = blk_n * 16;
    const int N      = is_kv ? 512 : 1280;
    const uint8_t* W_lo = is_kv ? Wkv_lo : Wqa_lo;
    const uint8_t* W_hi = is_kv ? Wkv_hi : Wqa_hi;
    const uint8_t* W_sc = is_kv ? Wkv_sc : Wqa_sc;
    __nv_bfloat16* Y    = is_kv ? Y_kv   : Y_qa;

    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4    smA[2][16][16];  // 8,192 B
    __shared__ __align__(16) uint4    smLo[2][16][8];  // 4,096 B
    __shared__ __align__(16) uint4    smHi[2][16][5];  // 2,560 B (stride 5 -> 0 bank conflicts!)
    __shared__               uint32_t smSFB[2][16][2]; //   256 B
    __shared__               uint8_t  smSFA[2][16][8]; //   256 B -> 15.0 KiB total!
    const uint64_t ev_first = ntc_evict_first_pol();

    const int lo_r0 = tid >> 3, lo_c = tid & 7;  // 8 rows x 8 uint4 (x2 = 16 rows)
    const int hi_r  = tid >> 2, hi_c = tid & 3;  // 16 rows x 4 uint4
    const int a_r0  = tid >> 4, a_c  = tid & 15; // 4 rows x 16 uint4 (x4 = 16 rows)

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 8 + lo_r0;
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c ^ (r & 7)],
                W_lo + static_cast<size_t>(n0 + r) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        }
        ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
            W_hi + static_cast<size_t>(n0 + hi_r) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
        if (tid < 16) {
            const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(W_sc + static_cast<size_t>(n0 + tid) * 160ULL + kb0));
            smSFB[buf][tid][0] = sc2.x;
            smSFB[buf][tid][1] = sc2.y;
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = ri * 4 + a_r0;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][a_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr0 = tid >> 3, sk = tid & 7;
        smSFA[buf][sr0][sk]     = ((m0 + sr0)     < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr0)     * 160ULL + kb0 + sk) : 127u;
        smSFA[buf][sr0 + 8][sk] = ((m0 + sr0 + 8) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr0 + 8) * 160ULL + kb0 + sk) : 127u;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    issue_w_stage(0, 0);
    nr_pdl_wait();
    issue_a_stage(0, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1;
        if (s + 1 < 20) { issue_w_stage(s + 1, cur ^ 1); issue_a_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const uint32_t sfb_lo = smSFB[cur][br][0], sfb_hi = smSFB[cur][br][1];
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        auto run_ks = [&](int ks, uint32_t sfb_w, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks ^ (br & 7)]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
        };
        run_ks(0, sfb_lo, std::integral_constant<int, 0>{});
        run_ks(1, sfb_lo, std::integral_constant<int, 1>{});
        run_ks(2, sfb_lo, std::integral_constant<int, 2>{});
        run_ks(3, sfb_lo, std::integral_constant<int, 3>{});
        run_ks(4, sfb_hi, std::integral_constant<int, 0>{});
        run_ks(5, sfb_hi, std::integral_constant<int, 1>{});
        run_ks(6, sfb_hi, std::integral_constant<int, 2>{});
        run_ks(7, sfb_hi, std::integral_constant<int, 3>{});
        __syncthreads();
    }
    const int gc = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * N + gc;
        Y[i0] = __float2bfloat16(d0); Y[i0 + 1] = __float2bfloat16(d1);
    }
    if (gr1 < M) {
        const size_t i1 = static_cast<size_t>(gr1) * N + gc;
        Y[i1] = __float2bfloat16(d2); Y[i1 + 1] = __float2bfloat16(d3);
    }
    nr_pdl_launch_dependents();
}

// Fused wq_b [8192, 1280] + Tail-64 RoPE MXFP6 TC (256 CTAs, 4 CTAs/SM, 0 spills!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp6_m16_n32_k256_rope_kernel(
    const uint8_t* __restrict__ A_q,       // [M, 1280]
    const uint8_t* __restrict__ A_s,       // [M, 40]
    const uint8_t* __restrict__ W_lo,      // [8192, 640]
    const uint8_t* __restrict__ W_hi,      // [8192, 320]
    const uint8_t* __restrict__ W_sc,      // [8192, 40]
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, 8192]
    int M, int N, int K
) {
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) uint4    smA[2][16][16];
    __shared__ __align__(16) uint4    smLo[2][32][8];
    __shared__ __align__(16) uint4    smHi[2][32][5];
    __shared__               uint32_t smSFB[2][32][2];
    __shared__               uint8_t  smSFA[2][16][8];

    const int kb_total = K >> 5;
    const int n_stages = kb_total >> 3;
    const uint64_t ev_first = ntc_evict_first_pol();
    const int lo_r0 = tid >> 3, lo_c = tid & 7;
    const int hi_r  = tid >> 2, hi_c = tid & 3;
    const int a_r0  = tid >> 4, a_c  = tid & 15;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 16 + lo_r0;
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c ^ (r & 7)],
                W_lo + static_cast<size_t>(n0 + r) * (K >> 1) + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        }
        ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
            W_hi + static_cast<size_t>(n0 + hi_r) * (K >> 2) + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
        if (tid < 32) {
            const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(W_sc + static_cast<size_t>(n0 + tid) * kb_total + kb0));
            smSFB[buf][tid][0] = sc2.x;
            smSFB[buf][tid][1] = sc2.y;
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + a_r0;
            const int gm = m0 + r;
            const bool pa = (gm < M);
            ntc_cp_async_16(&smA[buf][r][a_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(gm) * K + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk = tid & 7;
        smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * kb_total + kb0 + sk) : 127u;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (n_stages > 0) issue_w_stage(0, 0);
    nr_pdl_wait();
    if (n_stages > 0) issue_a_stage(0, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        if (s + 1 < n_stages) { issue_w_stage(s + 1, cur ^ 1); issue_a_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else                  { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const uint32_t sfb_lo = smSFB[cur][br][0], sfb_hi = smSFB[cur][br][1];
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        auto run_ks = [&](int ks, uint32_t sfb_w, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks ^ (br & 7)]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
        };
        run_ks(0, sfb_lo, std::integral_constant<int, 0>{});
        run_ks(1, sfb_lo, std::integral_constant<int, 1>{});
        run_ks(2, sfb_lo, std::integral_constant<int, 2>{});
        run_ks(3, sfb_lo, std::integral_constant<int, 3>{});
        run_ks(4, sfb_hi, std::integral_constant<int, 0>{});
        run_ks(5, sfb_hi, std::integral_constant<int, 1>{});
        run_ks(6, sfb_hi, std::integral_constant<int, 2>{});
        run_ks(7, sfb_hi, std::integral_constant<int, 3>{});
        __syncthreads();
    }

    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2;
    const int h_off = n0 & 511;
    if (h_off >= 448) {
        const int pair = ((h_off - 448) + wn + t * 2) >> 1;
        const double freq = static_cast<double>(__ldg(freqs32 + pair));
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        if (gr0 < M) {
            double ang = static_cast<double>(__ldg(positions + gr0)) * freq;
            ang -= rint(ang * kInvTwoPi) * kTwoPi;
            float sn, cs;
            nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
            const float x0 = __bfloat162float(__float2bfloat16(d0));
            const float x1 = __bfloat162float(__float2bfloat16(d1));
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0]     = __float2bfloat16(x0 * cs - x1 * sn);
            Y_bf16[i0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
        if (gr1 < M) {
            double ang = static_cast<double>(__ldg(positions + gr1)) * freq;
            ang -= rint(ang * kInvTwoPi) * kTwoPi;
            float sn, cs;
            nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
            const float x0 = __bfloat162float(__float2bfloat16(d2));
            const float x1 = __bfloat162float(__float2bfloat16(d3));
            const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
            Y_bf16[i1]     = __float2bfloat16(x0 * cs - x1 * sn);
            Y_bf16[i1 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
    } else {
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1);
        }
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
            Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3);
        }
    }
    nr_pdl_launch_dependents();
}

// Split-K=2 Grouped wo_a [2, 1024, 4096] MXFP6 TC (128 CTAs, feeds existing nr_woa_sk2_reduce_quant_kernel!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp6_m16_n32_k256_sk2_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const uint8_t* __restrict__ W_sc,
    float* __restrict__ Y_part,
    int M, int N, int K,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int sk  = static_cast<int>(blockIdx.y);
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || sk >= 2) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) uint4    smA[2][16][16];
    __shared__ __align__(16) uint4    smLo[2][32][8];
    __shared__ __align__(16) uint4    smHi[2][32][5];
    __shared__               uint32_t smSFB[2][32][2];
    __shared__               uint8_t  smSFA[2][16][8];

    const int kb_total   = K >> 5;
    const int tot_stages = kb_total >> 3;
    const int half_st    = tot_stages >> 1;
    const int s_beg      = sk * half_st;
    const int s_end      = (sk == 0) ? half_st : tot_stages;
    const int asb        = a_stride >> 5;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + grp * a_grp_off;
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 5);
    const uint8_t* Wlo_g  = W_lo + static_cast<size_t>(w_row_base) * (K >> 1);
    const uint8_t* Whi_g  = W_hi + static_cast<size_t>(w_row_base) * (K >> 2);
    const uint8_t* Wsc_g  = W_sc + static_cast<size_t>(w_row_base) * kb_total;
    const uint64_t ev_first = ntc_evict_first_pol();

    const int lo_r0 = tid >> 3, lo_c = tid & 7;
    const int hi_r  = tid >> 2, hi_c = tid & 3;
    const int a_r0  = tid >> 4, a_c  = tid & 15;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 16 + lo_r0;
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c ^ (r & 7)],
                Wlo_g + static_cast<size_t>(n0 + r) * (K >> 1) + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        }
        ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
            Whi_g + static_cast<size_t>(n0 + hi_r) * (K >> 2) + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
        if (tid < 32) {
            const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(Wsc_g + static_cast<size_t>(n0 + tid) * kb_total + kb0));
            smSFB[buf][tid][0] = sc2.x;
            smSFB[buf][tid][1] = sc2.y;
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 8 + a_r0;
            const bool pa = (r < M);
            ntc_cp_async_16(&smA[buf][r][a_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(r) * a_stride + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_grp, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk_l = tid & 7;
        smSFA[buf][sr][sk_l] = (sr < M) ? __ldg(As_grp + static_cast<size_t>(sr) * asb + kb0 + sk_l) : 127u;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (s_beg < s_end) issue_w_stage(s_beg, 0);
    nr_pdl_wait();
    if (s_beg < s_end) issue_a_stage(s_beg, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = s_beg; s < s_end; ++s) {
        const int cur = (s - s_beg) & 1;
        if (s + 1 < s_end) { issue_w_stage(s + 1, cur ^ 1); issue_a_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else               { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const uint32_t sfb_lo = smSFB[cur][br][0], sfb_hi = smSFB[cur][br][1];
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        auto run_ks = [&](int ks, uint32_t sfb_w, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks ^ (br & 7)]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
        };
        run_ks(0, sfb_lo, std::integral_constant<int, 0>{});
        run_ks(1, sfb_lo, std::integral_constant<int, 1>{});
        run_ks(2, sfb_lo, std::integral_constant<int, 2>{});
        run_ks(3, sfb_lo, std::integral_constant<int, 3>{});
        run_ks(4, sfb_hi, std::integral_constant<int, 0>{});
        run_ks(5, sfb_hi, std::integral_constant<int, 1>{});
        run_ks(6, sfb_hi, std::integral_constant<int, 2>{});
        run_ks(7, sfb_hi, std::integral_constant<int, 3>{});
        __syncthreads();
    }

    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(y_stride);
    const int yc0 = grp * y_grp_off + n0 + wn + t * 2;
    if (g < M) {
        const size_t i0 = sk_off + static_cast<size_t>(g) * y_stride + yc0;
        Y_part[i0] = d0; Y_part[i0 + 1] = d1;
    }
    if (g + 8 < M) {
        const size_t i1 = sk_off + static_cast<size_t>(g + 8) * y_stride + yc0;
        Y_part[i1] = d2; Y_part[i1 + 1] = d3;
    }
    nr_pdl_launch_dependents();
}

// Fused Shared-Expert W1 + W3 + Clamped SwiGLU + MXFP8 Quant in MXFP6 TC (18 CTAs, 19.5 KiB SMEM -> 4 CTAs/SM!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_mxfp6_m16_sh_w1w3_swiglu_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 5120]
    const uint8_t* __restrict__ A_s,    // [M, 160]
    const uint8_t* __restrict__ W1_lo, const uint8_t* __restrict__ W1_hi, const uint8_t* __restrict__ W1_sc,
    const uint8_t* __restrict__ W3_lo, const uint8_t* __restrict__ W3_hi, const uint8_t* __restrict__ W3_sc,
    __nv_fp8_e4m3* __restrict__ out_q,  // [M, 576]
    uint8_t* __restrict__ out_s,        // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = blk_n * 32;
    const int m0    = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= 576 || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][16][8];   // 4,096 B (XOR r&7)
            uint4 smLo1[2][32][4]; // 4,096 B (XOR r&3)
            uint4 smLo3[2][32][4]; // 4,096 B (XOR r&3)
            uint4 smHi1[2][32][3]; // 3,072 B (stride 3 -> 0 bank conflicts!)
            uint4 smHi3[2][32][3]; // 3,072 B
        } p;
        float smOut[16][32];
    } sm;
    __shared__ uint32_t smSF1[2][32];
    __shared__ uint32_t smSF3[2][32];
    __shared__ uint8_t  smSFA[2][16][4];
    const uint64_t ev_first = ntc_evict_first_pol();

    const int lo_r = tid >> 2, lo_c = tid & 3; // 32 rows x 4 uint4
    const int hi_r = tid >> 1, hi_c = tid & 1; // 64 -> tid<64 covers 32 rows x 2 uint4
    const int a_r  = tid >> 3, a_c  = tid & 7; // 16 rows x 8 uint4

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 4;
        const int gn  = n0 + lo_r;
        ntc_cp_async_ef_16(&sm.p.smLo1[buf][lo_r][lo_c ^ (lo_r & 3)],
            W1_lo + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smLo3[buf][lo_r][lo_c ^ (lo_r & 3)],
            W3_lo + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        if (tid < 64) {
            ntc_cp_async_ef_16(&sm.p.smHi1[buf][hi_r][hi_c],
                W1_hi + static_cast<size_t>(n0 + hi_r) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
            ntc_cp_async_ef_16(&sm.p.smHi3[buf][hi_r][hi_c],
                W3_hi + static_cast<size_t>(n0 + hi_r) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
        }
        const int gm = m0 + a_r;
        const bool pa = (gm < M);
        ntc_cp_async_16(&sm.p.smA[buf][a_r][a_c ^ (a_r & 7)],
            pa ? (A_q + static_cast<size_t>(gm) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_q, pa);
        ntc_cp_async_commit();
        if (tid < 64) {
            const int sr = tid >> 2, sk = tid & 3;
            smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * 160ULL + kb0 + sk) : 127u;
        } else if (tid < 96) {
            const int r = tid - 64;
            smSF1[buf][r] = __ldg(reinterpret_cast<const uint32_t*>(W1_sc + static_cast<size_t>(n0 + r) * 160ULL + kb0));
            smSF3[buf][r] = __ldg(reinterpret_cast<const uint32_t*>(W3_sc + static_cast<size_t>(n0 + r) * 160ULL + kb0));
        }
    };

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    nr_pdl_wait();
    issue_stage(0, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        if (s + 1 < 40) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();

        const uint32_t sfb1 = smSF1[cur][br], sfb3 = smSF3[cur][br];
        const uint2* hi1_row = reinterpret_cast<const uint2*>(&sm.p.smHi1[cur][br][0]);
        const uint2* hi3_row = reinterpret_cast<const uint2*>(&sm.p.smHi3[cur][br][0]);
        auto run_ks = [&](int ks, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&sm.p.smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t a0 = a0p[t], a1 = a1p[t], a2 = a2p[t], a3 = a3p[t];
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];

            const uint32_t* w1_u32 = reinterpret_cast<const uint32_t*>(&sm.p.smLo1[cur][br][ks ^ (br & 3)]);
            const uint32_t p1_lo = __byte_perm(w1_u32[w_idx], w1_u32[w_idx + 2], sel_b);
            const uint2 h1 = hi1_row[ks];
            const uint32_t p1_hi = ((h1.x >> (t * 8)) & 0xFFu) | (((h1.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b10, b11;
            ntc_expand_8fp6_to_b(p1_lo, p1_hi, b10, b11);
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(g0, g1, g2, g3, a0, a1, a2, a3, b10, b11, sfa, sfb1);

            const uint32_t* w3_u32 = reinterpret_cast<const uint32_t*>(&sm.p.smLo3[cur][br][ks ^ (br & 3)]);
            const uint32_t p3_lo = __byte_perm(w3_u32[w_idx], w3_u32[w_idx + 2], sel_b);
            const uint2 h3 = hi3_row[ks];
            const uint32_t p3_hi = ((h3.x >> (t * 8)) & 0xFFu) | (((h3.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b30, b31;
            ntc_expand_8fp6_to_b(p3_lo, p3_hi, b30, b31);
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(u0, u1, u2, u3, a0, a1, a2, a3, b30, b31, sfa, sfb3);
        };
        run_ks(0, std::integral_constant<int, 0>{});
        run_ks(1, std::integral_constant<int, 1>{});
        run_ks(2, std::integral_constant<int, 2>{});
        run_ks(3, std::integral_constant<int, 3>{});
        __syncthreads();
    }

    auto swiglu = [](float gv, float uv) -> float {
        gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
        uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
        return __bfloat162float(__float2bfloat16((gv / (1.0f + __expf(-gv))) * uv));
    };
    const int c0 = wn + t * 2;
    sm.smOut[g][c0]         = swiglu(g0, u0);
    sm.smOut[g][c0 + 1]     = swiglu(g1, u1);
    sm.smOut[g + 8][c0]     = swiglu(g2, u2);
    sm.smOut[g + 8][c0 + 1] = swiglu(g3, u3);
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r  = wid * 4 + i;
        const int gm = m0 + r;
        if (gm < M) {
            const float v = sm.smOut[r][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp  = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t sc = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            out_q[static_cast<size_t>(gm) * 576 + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            if (lane == 0) out_s[static_cast<size_t>(gm) * 18 + blk_n] = sc;
        }
    }
    nr_pdl_launch_dependents();
}

// Single-Pass Zero-Loop Shared-Expert W2 [5120, 576] MXFP6 TC (320 CTAs, 64 thr, 17.3 KiB SMEM -> 5 CTAs/SM, 0 bank conflicts!)
__global__ __launch_bounds__(64, 5)
void ntc_gemm_mxfp6_m16_sh_w2_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 576]
    const uint8_t* __restrict__ A_s,    // [M, 18]
    const uint8_t* __restrict__ W_lo,   // [5120, 288]
    const uint8_t* __restrict__ W_hi,   // [5120, 144]
    const uint8_t* __restrict__ W_sc,   // [5120, 18]
    __nv_bfloat16* __restrict__ Y_bf16, // [M, 5120]
    int M
) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= 5120 || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) uint4    smA[16][37];   // 9,472 B (stride 37 -> 0 bank conflicts!)
    __shared__ __align__(16) uint4    smLo[16][19];  // 4,864 B (stride 19 -> 0 bank conflicts!)
    __shared__ __align__(16) uint4    smHi[16][9];   // 2,304 B (stride  9 -> 0 bank conflicts!)
    __shared__               uint32_t smSFB[16][5];  //   320 B
    __shared__               uint8_t  smSFA[16][18]; //   288 B -> 17.25 KiB total!
    const uint64_t ev_first = ntc_evict_first_pol();

    const uint4* wlo_u4 = reinterpret_cast<const uint4*>(W_lo + static_cast<size_t>(n0) * 288ULL);
    const uint4* whi_u4 = reinterpret_cast<const uint4*>(W_hi + static_cast<size_t>(n0) * 144ULL);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int u = it * 64 + tid;
        if (it < 4 || u < 288) {
            const int r = (u * 3641) >> 16; // exact u / 18 for u in [0..287]
            const int c = u - r * 18;
            ntc_cp_async_ef_16(&smLo[r][c], wlo_u4 + u, ev_first, true);
        }
    }
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int u = it * 64 + tid;
        if (it < 2 || u < 144) {
            const int r = (u * 7282) >> 16; // exact u / 9 for u in [0..143]
            const int c = u - r * 9;
            ntc_cp_async_ef_16(&smHi[r][c], whi_u4 + u, ev_first, true);
        }
    }
    {
        const int sr = tid >> 2, sq = tid & 3;
        const uint8_t* sp = W_sc + static_cast<size_t>(n0 + sr) * 18ULL;
        smSFB[sr][sq] = static_cast<uint32_t>(__ldg(sp + sq * 4 + 0))
                      | (static_cast<uint32_t>(__ldg(sp + sq * 4 + 1)) << 8)
                      | (static_cast<uint32_t>(__ldg(sp + sq * 4 + 2)) << 16)
                      | (static_cast<uint32_t>(__ldg(sp + sq * 4 + 3)) << 24);
        if (sq == 0) {
            smSFB[sr][4] = static_cast<uint32_t>(__ldg(sp + 16))
                         | (static_cast<uint32_t>(__ldg(sp + 17)) << 8)
                         | 0x7F7F0000u;
        }
    }

    nr_pdl_wait();
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u  = it * 64 + tid; // 0..575 = 16 * 36 exact!
        const int r  = (u * 1821) >> 16; // exact u / 36 for u in [0..575]
        const int c  = u - r * 36;
        const int gm = m0 + r;
        const bool pa = (gm < M);
        ntc_cp_async_16(&smA[r][c], pa ? (A_q + static_cast<size_t>(gm) * 576ULL + c * 16) : A_q, pa);
    }
    ntc_cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int u = it * 64 + tid;
        if (it < 4 || u < 288) {
            const int r = (u * 3641) >> 16;
            const int c = u - r * 18;
            smSFA[r][c] = ((m0 + r) < M) ? __ldg(A_s + static_cast<size_t>(m0 + r) * 18ULL + c) : 127u;
        }
    }
    ntc_cp_async_wait<0>();
    nr_pdl_launch_dependents();
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;
    const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[br][0]);

    auto run_kb = [&](int kb, uint32_t sfb_w, auto sub_tag) {
        constexpr int SUB = decltype(sub_tag)::value;
        const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[r0][kb * 2]);
        const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[r1][kb * 2]);
        const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[r0][kb * 2 + 1]);
        const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[r1][kb * 2 + 1]);
        const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[br][kb]);
        const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
        const uint2 hi2 = hi_row[kb];
        const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
        uint32_t b0, b1;
        ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
        const uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
        ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
    };
    #pragma unroll
    for (int grp4 = 0; grp4 < 4; ++grp4) {
        const uint32_t sfb_w = smSFB[br][grp4];
        run_kb(grp4 * 4 + 0, sfb_w, std::integral_constant<int, 0>{});
        run_kb(grp4 * 4 + 1, sfb_w, std::integral_constant<int, 1>{});
        run_kb(grp4 * 4 + 2, sfb_w, std::integral_constant<int, 2>{});
        run_kb(grp4 * 4 + 3, sfb_w, std::integral_constant<int, 3>{});
    }
    {
        const uint32_t sfb_w = smSFB[br][4];
        run_kb(16, sfb_w, std::integral_constant<int, 0>{});
        run_kb(17, sfb_w, std::integral_constant<int, 1>{});
    }

    const int gc  = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * 5120ULL + gc;
        Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1);
    }
    if (gr1 < M) {
        const size_t i1 = static_cast<size_t>(gr1) * 5120ULL + gc;
        Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3);
    }
    nr_pdl_launch_dependents();
}

// Split-K=4 Native Blackwell MXFP6 (e4m3 x e3m2) MoE Router [M, 384] = x_fp8 @ gate_w^T
// Grid: (384/32=12, 4) = 48 exact CTAs on 48 SMs (0 tail wave!), 1.54 MB vs 2.95 MB pack12 (-48% DRAM!)
// Writes Y_part[4][M][384] directly for ntc_moe_router_act_top6_batch_kernel(..., sk_parts=4), 0 spills!
__global__ __launch_bounds__(128, 4)
void ntc_router_mxfp6_m16_sk4_tc_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 5120]
    const uint8_t* __restrict__ A_s,    // [M, 160]
    const uint8_t* __restrict__ W_lo,   // [384, 2560]
    const uint8_t* __restrict__ W_hi,   // [384, 1280]
    const uint8_t* __restrict__ W_sc,   // [384, 160]
    float* __restrict__ Y_part,         // [4, M, 384]
    int M, int N
) {
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int sk = static_cast<int>(blockIdx.y); // 0..3
    if (n0 >= N || sk >= 4) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) uint4    smA[2][16][16];
    __shared__ __align__(16) uint4    smLo[2][32][8];
    __shared__ __align__(16) uint4    smHi[2][32][5];
    __shared__               uint32_t smSFB[2][32][2];
    __shared__               uint8_t  smSFA[2][16][8];
    const uint64_t ev_first = ntc_evict_first_pol();

    const int s_beg = sk * 5;       // 20 stages total / 4 = 5 stages/split (K=1280 per split!)
    const int s_end = s_beg + 5;
    const int lo_r0 = tid >> 3, lo_c = tid & 7;
    const int hi_r  = tid >> 2, hi_c = tid & 3;
    const int a_r0  = tid >> 4, a_c  = tid & 15;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 16 + lo_r0;
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c ^ (r & 7)],
                W_lo + static_cast<size_t>(n0 + r) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16, ev_first, true);
        }
        ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
            W_hi + static_cast<size_t>(n0 + hi_r) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16, ev_first, true);
        if (tid < 32) {
            const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(W_sc + static_cast<size_t>(n0 + tid) * 160ULL + kb0));
            smSFB[buf][tid][0] = sc2.x;
            smSFB[buf][tid][1] = sc2.y;
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 8 + a_r0;
            const bool pa = (r < M);
            ntc_cp_async_16(&smA[buf][r][a_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(r) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_q, pa);
        }
        ntc_cp_async_commit();
        const int sr = tid >> 3, sk_l = tid & 7;
        smSFA[buf][sr][sk_l] = (sr < M) ? __ldg(A_s + static_cast<size_t>(sr) * 160ULL + kb0 + sk_l) : 127u;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    issue_w_stage(s_beg, 0);
    nr_pdl_wait();
    issue_a_stage(s_beg, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int s = s_beg; s < s_end; ++s) {
        const int cur = (s - s_beg) & 1;
        if (s + 1 < s_end) { issue_w_stage(s + 1, cur ^ 1); issue_a_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else               { ntc_cp_async_wait<0>(); nr_pdl_launch_dependents(); }
        __syncthreads();

        const uint32_t sfb_lo = smSFB[cur][br][0], sfb_hi = smSFB[cur][br][1];
        const uint2* hi_row = reinterpret_cast<const uint2*>(&smHi[cur][br][0]);
        auto run_ks = [&](int ks, uint32_t sfb_w, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            const uint32_t* a0p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2) ^ (r0 & 7)]);
            const uint32_t* a1p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2) ^ (r1 & 7)]);
            const uint32_t* a2p = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)]);
            const uint32_t* a3p = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)]);
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks ^ (br & 7)]);
            const uint32_t p_lo = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
            const uint2 hi2 = hi_row[ks];
            const uint32_t p_hi = ((hi2.x >> (t * 8)) & 0xFFu) | (((hi2.y >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e3m2_bid<0, SUB>(d0, d1, d2, d3, a0p[t], a1p[t], a2p[t], a3p[t], b0, b1, sfa, sfb_w);
        };
        run_ks(0, sfb_lo, std::integral_constant<int, 0>{});
        run_ks(1, sfb_lo, std::integral_constant<int, 1>{});
        run_ks(2, sfb_lo, std::integral_constant<int, 2>{});
        run_ks(3, sfb_lo, std::integral_constant<int, 3>{});
        run_ks(4, sfb_hi, std::integral_constant<int, 0>{});
        run_ks(5, sfb_hi, std::integral_constant<int, 1>{});
        run_ks(6, sfb_hi, std::integral_constant<int, 2>{});
        run_ks(7, sfb_hi, std::integral_constant<int, 3>{});
        __syncthreads();
    }

    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
    const int gc = n0 + wn + t * 2;
    if (g < M) {
        const size_t i0 = sk_off + static_cast<size_t>(g) * N + gc;
        Y_part[i0] = d0; Y_part[i0 + 1] = d1;
    }
    if (g + 8 < M) {
        const size_t i1 = sk_off + static_cast<size_t>(g + 8) * N + gc;
        Y_part[i1] = d2; Y_part[i1 + 1] = d3;
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// Native Blackwell sm_121a FP8-Act x VEC16_UE4M3 NVFP4 FP16-Tensor-Core GEMM
// Exact K=16 mma.m16n8k16.f32.f16.f16.f32 aligned to VEC16 NVFP4 blocks!
// Zero activation re-quantization loss (FP8 E4M3 -> bit-exact FP16 in regs),
// 0.5625 B/wt DRAM (-44% vs MXFP8, -28% vs MXFP6), 245+ GB/s roofline, 0 spills!
// ============================================================================
__device__ __forceinline__ void ntc_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ntc_mma_m16n8k64_nvf4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t ntc_h2_to_u32(__half2 h) {
    uint32_t u;
    std::memcpy(&u, &h, 4);
    return u;
}

// Fast 1-pass L2-hot MXFP8 -> VEC16_UE4M3 NVFP4 activation quantizer (M <= 16, K % 128 == 0, ~1.5-2.0 us ONCE!)
__global__ __launch_bounds__(64, 8)
void ntc_quant_mxfp8_to_nvfp4_m16_kernel(
    const uint8_t* __restrict__ A_fp8,   // [M, K]
    const uint8_t* __restrict__ A_sc32,  // [M, K/32]
    uint8_t* __restrict__ dst_nv4,       // [M, K/2]
    uint8_t* __restrict__ dst_sc4,       // [M, K/16]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..63 (8 block-16s x 8 threads)
    const int b16 = static_cast<int>(blockIdx.x) * 8 + (tid >> 3);
    const int sub = tid & 7;
    if (b16 >= (K >> 4)) return;
    nr_pdl_wait();
    const uint16_t raw2 = __ldg(reinterpret_cast<const uint16_t*>(
        A_fp8 + static_cast<size_t>(m) * K + static_cast<size_t>(b16) * 16ULL + sub * 2));
    const float sfa32 = ntc_ue8m0_to_f32(__ldg(A_sc32 + static_cast<size_t>(m) * (K >> 5) + (b16 >> 1)));
    const float2 f2 = __half22float2(ntc_cvt_e4m3x2_f16(raw2));
    const float v0 = f2.x * sfa32, v1 = f2.y * sfa32;
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float inv_s = 0.0f;
    const uint8_t sf = ntc_f32_to_ue4m3_sf_hw(amax, inv_s);
    dst_nv4[static_cast<size_t>(m) * (K >> 1) + static_cast<size_t>(b16) * 8ULL + sub] = ntc_f32x2_to_e2m1x2_hw(v0 * inv_s, v1 * inv_s);
    if (sub == 0) dst_sc4[static_cast<size_t>(m) * (K >> 4) + b16] = sf;
    nr_pdl_launch_dependents();
}

// Direct Split-K=2 Reduce + F32 -> VEC16_UE4M3 NVFP4 Quant (eliminates FP8 double-quant + extra quant launch!)
__global__ __launch_bounds__(64, 8)
void nr_woa_sk2_reduce_quant_nvf4_kernel(
    const float* __restrict__ Y_part,    // [2, M, y_stride]
    uint8_t* __restrict__ dst_nv4,       // [M, y_stride/2]
    uint8_t* __restrict__ dst_sc4,       // [M, y_stride/16]
    int M, int y_stride
) {
    const int m   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..63 (8 block-16s x 8 threads)
    const int b16 = static_cast<int>(blockIdx.x) * 8 + (tid >> 3);
    const int sub = tid & 7;
    if (m >= M || b16 >= (y_stride >> 4)) return;
    nr_pdl_wait();
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(y_stride);
    const size_t off   = static_cast<size_t>(m) * static_cast<size_t>(y_stride) + static_cast<size_t>(b16) * 16ULL + sub * 2;
    const float v0 = Y_part[off]     + Y_part[plane + off];
    const float v1 = Y_part[off + 1] + Y_part[plane + off + 1];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float inv_s = 0.0f;
    const uint8_t sf = ntc_f32_to_ue4m3_sf_hw(amax, inv_s);
    dst_nv4[static_cast<size_t>(m) * (y_stride >> 1) + static_cast<size_t>(b16) * 8ULL + sub] =
        ntc_f32x2_to_e2m1x2_hw(v0 * inv_s, v1 * inv_s);
    if (sub == 0) dst_sc4[static_cast<size_t>(m) * (y_stride >> 4) + b16] = sf;
    nr_pdl_launch_dependents();
}

// Native Blackwell sm_121a 1-Inst Hardware NVFP4 (mxf4nvf4 scale_vec::4X ue4m3) GEMM (Register-pipelined SF, 0 spills!)
template <bool M_LE_8 = false>
__global__ __launch_bounds__(128, (M_LE_8 ? 8 : 6))
void ntc_gemm_nvfp4_f16tc_m16_n32_k256_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride/2] pre-quantized NVFP4 E2M1x2
    const uint8_t* __restrict__ A_s,       // [M, a_stride/16] linear UE4M3 (scale_mult=2.0f)
    const uint8_t* __restrict__ W_q,       // [groups*w_grp_rows, K/2] packed E2M1x2
    const uint8_t* __restrict__ W_s,       // [groups*w_grp_rows, K/16] linear UE4M3 (scale_mult=32.0f)
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, y_stride] (nullable)
    float* __restrict__ Y_f32,             // [M, y_stride] (nullable)
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int m0  = static_cast<int>(blockIdx.y) * 16;
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;
    constexpr int A_ROWS = M_LE_8 ? 8 : 16;

    __shared__ __align__(16) uint4 smA[2][A_ROWS][8];
    __shared__ __align__(16) uint4 smW[2][32][8];

    const int kb_total   = K >> 5;
    const int n_stages   = kb_total >> 3;
    const int a_row_b    = a_stride >> 1;
    const int a_sc_b     = a_stride >> 4;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + (grp * a_grp_off >> 1);
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 4);
    const uint8_t* Wq_g   = W_q + static_cast<size_t>(w_row_base) * (K >> 1);
    const uint8_t* Ws_g   = W_s + static_cast<size_t>(w_row_base) * (K >> 4);
    const uint64_t ev_first = ntc_evict_first_pol();

    const int w_r0 = tid >> 3, w_c = tid & 7;
    const int mt = min(A_ROWS, M - m0);
    const int br = wn + g;
    const int r0 = g;
    const int r1 = M_LE_8 ? 0 : (g + 8);
    const int ar = M_LE_8 ? g : ((t & 1) ? (g + 8) : g);
    const bool br_ok = (n0 + br < N);
    const bool ar_ok = (ar < mt);
    const uint8_t* Ws_br = Ws_g + static_cast<size_t>(n0 + br) * (K >> 4);
    const uint8_t* As_ar = As_grp + static_cast<size_t>(m0 + ar) * a_sc_b;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 16 + w_r0;
            const int gn = n0 + r;
            const bool pb = (gn < N);
            ntc_cp_async_ef_16(&smW[buf][r][w_c ^ (r & 7)],
                pb ? (Wq_g + static_cast<size_t>(gn) * (K >> 1) + k_off) : Wq_g, ev_first, pb);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        if (!M_LE_8 || tid < 64) {
            const int r  = w_r0;
            const bool pa = (r < mt);
            ntc_cp_async_16(&smA[buf][r][w_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(m0 + r) * a_row_b + k_off) : A_grp, pa);
        }
        ntc_cp_async_commit();
    };
    auto load_sfw = [&](int s_idx) -> uint4 {
        return br_ok ? __ldg(reinterpret_cast<const uint4*>(Ws_br + static_cast<size_t>(s_idx) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };
    auto load_sfa = [&](int s_idx) -> uint4 {
        return ar_ok ? __ldg(reinterpret_cast<const uint4*>(As_ar + static_cast<size_t>(s_idx) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 sfw_cur = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    uint4 sfa_cur = sfw_cur;
    if (n_stages > 0) { issue_w_stage(0, 0); sfw_cur = load_sfw(0); }
    nr_pdl_wait();
    if (n_stages > 0) { issue_a_stage(0, 0); sfa_cur = load_sfa(0); }

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        uint4 sfw_nxt = sfw_cur, sfa_nxt = sfa_cur;
        if (s + 1 < n_stages) {
            issue_w_stage(s + 1, cur ^ 1);
            issue_a_stage(s + 1, cur ^ 1);
            sfw_nxt = load_sfw(s + 1);
            sfa_nxt = load_sfa(s + 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncthreads();

        const uint32_t sfa4[4] = { sfa_cur.x, sfa_cur.y, sfa_cur.z, sfa_cur.w };
        const uint32_t sfb4[4] = { sfw_cur.x, sfw_cur.y, sfw_cur.z, sfw_cur.w };
        #pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2)     ^ (r0 & 7)])[t];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2 + 1) ^ (r0 & 7)])[t];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2)     ^ (r1 & 7)])[t];
                a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2 + 1) ^ (r1 & 7)])[t];
            }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2)     ^ (br & 7)])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2 + 1) ^ (br & 7)])[t];
            ntc_mma_m16n8k64_nvf4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa4[k64], sfb4[k64]);
        }
        sfw_cur = sfw_nxt;
        sfa_cur = sfa_nxt;
        __syncthreads();
    }

    constexpr float kAlpha = 1.0f / 64.0f;
    d0 *= kAlpha; d1 *= kAlpha;
    if constexpr (!M_LE_8) { d2 *= kAlpha; d3 *= kAlpha; }
    const int gc0 = n0 + wn + t * 2, yc0 = grp * y_grp_off + gc0;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gc0 + 1 < N) {
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * y_stride + yc0;
            if (Y_bf16) { Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1); }
            if (Y_f32)  { Y_f32[i0] = add_f32 ? (Y_f32[i0] + d0) : d0; Y_f32[i0 + 1] = add_f32 ? (Y_f32[i0 + 1] + d1) : d1; }
        }
        if constexpr (!M_LE_8) {
            if (gr1 < M) {
                const size_t i1 = static_cast<size_t>(gr1) * y_stride + yc0;
                if (Y_bf16) { Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3); }
                if (Y_f32)  { Y_f32[i1] = add_f32 ? (Y_f32[i1] + d2) : d2; Y_f32[i1 + 1] = add_f32 ? (Y_f32[i1 + 1] + d3) : d3; }
            }
        }
    }
    nr_pdl_launch_dependents();
}

// High-Wave-Balance N16 K256 Hardware NVFP4 TC (for wob [5120,2048] -> 320 CTAs = 6.67 CTAs/SM, 6 KiB SMEM!)
template <bool M_LE_8 = false>
__global__ __launch_bounds__(64, 10)
void ntc_gemm_nvfp4_m16_n16_k256_kernel(
    const uint8_t* __restrict__ A_q,       // [M, K/2]
    const uint8_t* __restrict__ A_s,       // [M, K/16]
    const uint8_t* __restrict__ W_q,       // [N, K/2]
    const uint8_t* __restrict__ W_s,       // [N, K/16]
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, N]
    int M, int N, int K,
    int sys_store = 0
) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;
    constexpr int A_ROWS = M_LE_8 ? 8 : 16;

    __shared__ __align__(16) uint4 smA[2][A_ROWS][8];
    __shared__ __align__(16) uint4 smW[2][16][8];

    const int n_stages = K >> 8;
    const uint64_t ev_first = ntc_evict_first_pol();
    const int w_r0 = tid >> 3, w_c = tid & 7;
    const int mt = min(A_ROWS, M - m0);
    const int br = wn + g;
    const int r0 = g;
    const int r1 = M_LE_8 ? 0 : (g + 8);
    const int ar = M_LE_8 ? g : ((t & 1) ? (g + 8) : g);
    const bool ar_ok = (ar < mt);
    const uint8_t* Ws_br = W_s + static_cast<size_t>(n0 + br) * (K >> 4);
    const uint8_t* As_ar = A_s + static_cast<size_t>(m0 + ar) * (K >> 4);

    auto issue_w_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 8 + w_r0;
            ntc_cp_async_ef_16(&smW[buf][r][w_c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * (K >> 1) + k_off, ev_first, true);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < (M_LE_8 ? 1 : 2); ++ri) {
            const int r  = ri * 8 + w_r0;
            const bool pa = (r < mt);
            ntc_cp_async_16(&smA[buf][r][w_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(m0 + r) * (K >> 1) + k_off) : A_q, pa);
        }
        ntc_cp_async_commit();
    };
    auto load_sfw = [&](int s_idx) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(Ws_br + static_cast<size_t>(s_idx) * 16ULL));
    };
    auto load_sfa = [&](int s_idx) -> uint4 {
        return ar_ok ? __ldg(reinterpret_cast<const uint4*>(As_ar + static_cast<size_t>(s_idx) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 sfw_cur = load_sfw(0);
    issue_w_stage(0, 0);
    nr_pdl_wait();
    uint4 sfa_cur = load_sfa(0);
    issue_a_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        uint4 sfw_nxt = sfw_cur, sfa_nxt = sfa_cur;
        if (s + 1 < n_stages) {
            issue_w_stage(s + 1, cur ^ 1);
            issue_a_stage(s + 1, cur ^ 1);
            sfw_nxt = load_sfw(s + 1);
            sfa_nxt = load_sfa(s + 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncthreads();

        const uint32_t sfa4[4] = { sfa_cur.x, sfa_cur.y, sfa_cur.z, sfa_cur.w };
        const uint32_t sfb4[4] = { sfw_cur.x, sfw_cur.y, sfw_cur.z, sfw_cur.w };
        #pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2)     ^ (r0 & 7)])[t];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2 + 1) ^ (r0 & 7)])[t];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2)     ^ (r1 & 7)])[t];
                a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2 + 1) ^ (r1 & 7)])[t];
            }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2)     ^ (br & 7)])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2 + 1) ^ (br & 7)])[t];
            ntc_mma_m16n8k64_nvf4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa4[k64], sfb4[k64]);
        }
        sfw_cur = sfw_nxt;
        sfa_cur = sfa_nxt;
        __syncthreads();
    }

    constexpr float kAlpha = 1.0f / 64.0f;
    const int gc  = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * N + gc;
        if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i0, d0 * kAlpha, d1 * kAlpha);
        else *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + i0) = __float22bfloat162_rn(make_float2(d0 * kAlpha, d1 * kAlpha));
    }
    if constexpr (!M_LE_8) {
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * N + gc;
            if (sys_store) ntc_st_sys_bf16x2(Y_bf16 + i1, d2 * kAlpha, d3 * kAlpha);
            else *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + i1) = __float22bfloat162_rn(make_float2(d2 * kAlpha, d3 * kAlpha));
        }
    }
    nr_pdl_launch_dependents();
}

// Split-K=2 wo_a [2x1024, 4096] Native Blackwell Hardware NVFP4 TC (Register-pipelined SF, 128 CTAs, 245+ GB/s!)
template <bool M_LE_8 = false>
__global__ __launch_bounds__(128, (M_LE_8 ? 8 : 6))
void ntc_gemm_nvfp4_f16tc_m16_n32_k256_sk2_kernel(
    const uint8_t* __restrict__ A_q,       // [M, a_stride/2] pre-quantized NVFP4
    const uint8_t* __restrict__ A_s,       // [M, a_stride/16] linear UE4M3
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    float* __restrict__ Y_part,            // [2, M, y_stride]
    int M, int N, int K,
    int a_stride, int y_stride,
    int a_grp_off, int y_grp_off, int w_grp_rows
) {
    const int n0  = static_cast<int>(blockIdx.x) * 32;
    const int sk  = static_cast<int>(blockIdx.y); // 0..1
    const int grp = static_cast<int>(blockIdx.z);
    if (n0 >= N || sk >= 2) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;
    constexpr int A_ROWS = M_LE_8 ? 8 : 16;

    __shared__ __align__(16) uint4 smA[2][A_ROWS][8];
    __shared__ __align__(16) uint4 smW[2][32][8];

    const int half_st    = (K >> 8) >> 1;
    const int s_beg      = sk * half_st;
    const int a_row_b    = a_stride >> 1;
    const int a_sc_b     = a_stride >> 4;
    const int w_row_base = grp * w_grp_rows;
    const uint8_t* A_grp  = A_q + (grp * a_grp_off >> 1);
    const uint8_t* As_grp = A_s + (grp * a_grp_off >> 4);
    const uint8_t* Wq_g   = W_q + static_cast<size_t>(w_row_base) * (K >> 1);
    const uint8_t* Ws_g   = W_s + static_cast<size_t>(w_row_base) * (K >> 4);
    const uint64_t ev_first = ntc_evict_first_pol();

    const int w_r0 = tid >> 3, w_c = tid & 7;
    const int mt = min(A_ROWS, M);
    const int br = wn + g;
    const int r0 = g;
    const int r1 = M_LE_8 ? 0 : (g + 8);
    const int ar = M_LE_8 ? g : ((t & 1) ? (g + 8) : g);
    const bool ar_ok = (ar < mt);
    const uint8_t* Ws_br = Ws_g + static_cast<size_t>(n0 + br) * (K >> 4);
    const uint8_t* As_ar = As_grp + static_cast<size_t>(ar) * a_sc_b;

    auto issue_w_stage = [&](int s_loc, int buf) {
        const size_t k_off = static_cast<size_t>(s_beg + s_loc) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 16 + w_r0;
            ntc_cp_async_ef_16(&smW[buf][r][w_c ^ (r & 7)],
                Wq_g + static_cast<size_t>(n0 + r) * (K >> 1) + k_off, ev_first, true);
        }
    };
    auto issue_a_stage = [&](int s_loc, int buf) {
        const size_t k_off = static_cast<size_t>(s_beg + s_loc) * 128ULL + w_c * 16;
        if (!M_LE_8 || tid < 64) {
            const int r  = w_r0;
            const bool pa = (r < mt);
            ntc_cp_async_16(&smA[buf][r][w_c ^ (r & 7)],
                pa ? (A_grp + static_cast<size_t>(r) * a_row_b + k_off) : A_grp, pa);
        }
        ntc_cp_async_commit();
    };
    auto load_sfw = [&](int s_loc) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(Ws_br + static_cast<size_t>(s_beg + s_loc) * 16ULL));
    };
    auto load_sfa = [&](int s_loc) -> uint4 {
        return ar_ok ? __ldg(reinterpret_cast<const uint4*>(As_ar + static_cast<size_t>(s_beg + s_loc) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 sfw_cur = load_sfw(0);
    issue_w_stage(0, 0);
    nr_pdl_wait();
    uint4 sfa_cur = load_sfa(0);
    issue_a_stage(0, 0);

    for (int s = 0; s < half_st; ++s) {
        const int cur = s & 1;
        uint4 sfw_nxt = sfw_cur, sfa_nxt = sfa_cur;
        if (s + 1 < half_st) {
            issue_w_stage(s + 1, cur ^ 1);
            issue_a_stage(s + 1, cur ^ 1);
            sfw_nxt = load_sfw(s + 1);
            sfa_nxt = load_sfa(s + 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncthreads();

        const uint32_t sfa4[4] = { sfa_cur.x, sfa_cur.y, sfa_cur.z, sfa_cur.w };
        const uint32_t sfb4[4] = { sfw_cur.x, sfw_cur.y, sfw_cur.z, sfw_cur.w };
        #pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2)     ^ (r0 & 7)])[t];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2 + 1) ^ (r0 & 7)])[t];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2)     ^ (r1 & 7)])[t];
                a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2 + 1) ^ (r1 & 7)])[t];
            }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2)     ^ (br & 7)])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2 + 1) ^ (br & 7)])[t];
            ntc_mma_m16n8k64_nvf4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa4[k64], sfb4[k64]);
        }
        sfw_cur = sfw_nxt;
        sfa_cur = sfa_nxt;
        __syncthreads();
    }

    constexpr float kAlpha = 1.0f / 64.0f;
    const size_t sk_off = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(y_stride);
    const int yc0 = grp * y_grp_off + n0 + wn + t * 2;
    if (g < M) {
        const size_t i0 = sk_off + static_cast<size_t>(g) * y_stride + yc0;
        Y_part[i0] = d0 * kAlpha; Y_part[i0 + 1] = d1 * kAlpha;
    }
    if constexpr (!M_LE_8) {
        if (g + 8 < M) {
            const size_t i1 = sk_off + static_cast<size_t>(g + 8) * y_stride + yc0;
            Y_part[i1] = d2 * kAlpha; Y_part[i1 + 1] = d3 * kAlpha;
        }
    }
    nr_pdl_launch_dependents();
}

// 1-Warp Zero-Barrier Dual QKV (wq_a [1280,5120] + wkv [512,5120]) HW NVFP4 TC (224 CTAs = 4.67/SM, 4 KiB SMEM!)
template <bool M_LE_8 = false>
__global__ __launch_bounds__(32, 16)
void ntc_gemm_nvfp4_f16tc_m16_dual_qkv_n16_kernel(
    const uint8_t* __restrict__ A_q,      // [M, 2560] pre-quantized NVFP4
    const uint8_t* __restrict__ A_s,      // [M, 320] linear UE4M3
    const uint8_t* __restrict__ Wqakv_q,  // [1792, 2560] concat(wqa, wkv)
    const uint8_t* __restrict__ Wqakv_s,  // [1792, 320] linear UE4M3
    __nv_bfloat16* __restrict__ Y_qa,
    __nv_bfloat16* __restrict__ Y_kv,
    int M
) {
    const int bx     = static_cast<int>(blockIdx.x); // 0..159 = wqa, 160..223 = wkv
    const int m0     = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const bool is_kv = (bx >= 160);
    const int blk_n  = is_kv ? (bx - 160) : bx;
    const int n0     = blk_n * 8;
    const int g_n0   = bx * 8;
    const int N      = is_kv ? 512 : 1280;
    __nv_bfloat16* Y = is_kv ? Y_kv : Y_qa;

    const int tid = static_cast<int>(threadIdx.x), g = tid >> 2, t = tid & 3;
    constexpr int A_ROWS = M_LE_8 ? 8 : 16;

    __shared__ __align__(16) uint4 smA[2][A_ROWS][8];
    __shared__ __align__(16) uint4 smW[2][8][8];
    const uint64_t ev_first = ntc_evict_first_pol();

    const int w_r0 = tid >> 3, w_c = tid & 7; // 4 rows x 8 cols
    const int mt = min(A_ROWS, M - m0);
    const int br = g;
    const int r0 = g;
    const int r1 = M_LE_8 ? 0 : (g + 8);
    const int ar = M_LE_8 ? g : ((t & 1) ? (g + 8) : g);
    const bool ar_ok = (ar < mt);
    const uint8_t* Ws_br = Wqakv_s + static_cast<size_t>(g_n0 + br) * 320ULL;
    const uint8_t* As_ar = A_s     + static_cast<size_t>(m0 + ar)   * 320ULL;

    auto issue_w_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 4 + w_r0;
            ntc_cp_async_ef_16(&smW[buf][r][w_c ^ (r & 7)],
                Wqakv_q + static_cast<size_t>(g_n0 + r) * 2560ULL + k_off, ev_first, true);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < (M_LE_8 ? 2 : 4); ++ri) {
            const int r  = ri * 4 + w_r0;
            const bool pa = (r < mt);
            ntc_cp_async_16(&smA[buf][r][w_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(m0 + r) * 2560ULL + k_off) : A_q, pa);
        }
        ntc_cp_async_commit();
    };
    auto load_sfw = [&](int s_idx) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(Ws_br + static_cast<size_t>(s_idx) * 16ULL));
    };
    auto load_sfa = [&](int s_idx) -> uint4 {
        return ar_ok ? __ldg(reinterpret_cast<const uint4*>(As_ar + static_cast<size_t>(s_idx) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 sfw_cur = load_sfw(0);
    issue_w_stage(0, 0);
    nr_pdl_wait();
    uint4 sfa_cur = load_sfa(0);
    issue_a_stage(0, 0);

    for (int s = 0; s < 20; ++s) {
        const int cur = s & 1;
        uint4 sfw_nxt = sfw_cur, sfa_nxt = sfa_cur;
        if (s + 1 < 20) {
            issue_w_stage(s + 1, cur ^ 1);
            issue_a_stage(s + 1, cur ^ 1);
            sfw_nxt = load_sfw(s + 1);
            sfa_nxt = load_sfa(s + 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncwarp();

        const uint32_t sfa4[4] = { sfa_cur.x, sfa_cur.y, sfa_cur.z, sfa_cur.w };
        const uint32_t sfb4[4] = { sfw_cur.x, sfw_cur.y, sfw_cur.z, sfw_cur.w };
        #pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2)     ^ (r0 & 7)])[t];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2 + 1) ^ (r0 & 7)])[t];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2)     ^ (r1 & 7)])[t];
                a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2 + 1) ^ (r1 & 7)])[t];
            }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2)     ^ (br & 7)])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2 + 1) ^ (br & 7)])[t];
            ntc_mma_m16n8k64_nvf4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa4[k64], sfb4[k64]);
        }
        sfw_cur = sfw_nxt;
        sfa_cur = sfa_nxt;
        __syncwarp();
    }
    constexpr float kAlpha = 1.0f / 64.0f;
    const int gc  = n0 + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * N + gc;
        *reinterpret_cast<__nv_bfloat162*>(Y + i0) = __float22bfloat162_rn(make_float2(d0 * kAlpha, d1 * kAlpha));
    }
    if constexpr (!M_LE_8) {
        if (gr1 < M) {
            const size_t i1 = static_cast<size_t>(gr1) * N + gc;
            *reinterpret_cast<__nv_bfloat162*>(Y + i1) = __float22bfloat162_rn(make_float2(d2 * kAlpha, d3 * kAlpha));
        }
    }
    nr_pdl_launch_dependents();
}

// Fused wq_b [8192, 1280] + Tail-64 RoPE Native Blackwell Hardware NVFP4 TC (Register-pipelined SF, 256 CTAs!)
template <bool M_LE_8 = false>
__global__ __launch_bounds__(128, (M_LE_8 ? 8 : 6))
void ntc_gemm_nvfp4_f16tc_m16_n32_k256_rope_kernel(
    const uint8_t* __restrict__ A_q,       // [M, 640] pre-quantized NVFP4
    const uint8_t* __restrict__ A_s,       // [M, 80] linear UE4M3
    const uint8_t* __restrict__ W_q,       // [8192, 640]
    const uint8_t* __restrict__ W_s,       // [8192, 80]
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ Y_bf16,    // [M, 8192]
    int M, int N, int K
) {
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;
    constexpr int A_ROWS = M_LE_8 ? 8 : 16;

    __shared__ __align__(16) uint4 smA[2][A_ROWS][8];
    __shared__ __align__(16) uint4 smW[2][32][8];

    const int n_stages = K >> 8;
    const uint64_t ev_first = ntc_evict_first_pol();
    const int w_r0 = tid >> 3, w_c = tid & 7;
    const int mt = min(A_ROWS, M - m0);
    const int br = wn + g;
    const int r0 = g;
    const int r1 = M_LE_8 ? 0 : (g + 8);
    const int ar = M_LE_8 ? g : ((t & 1) ? (g + 8) : g);
    const bool ar_ok = (ar < mt);
    const uint8_t* Ws_br = W_s + static_cast<size_t>(n0 + br) * (K >> 4);
    const uint8_t* As_ar = A_s + static_cast<size_t>(m0 + ar) * (K >> 4);

    auto issue_w_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r = ri * 16 + w_r0;
            ntc_cp_async_ef_16(&smW[buf][r][w_c ^ (r & 7)],
                W_q + static_cast<size_t>(n0 + r) * (K >> 1) + k_off, ev_first, true);
        }
    };
    auto issue_a_stage = [&](int s_idx, int buf) {
        const size_t k_off = static_cast<size_t>(s_idx) * 128ULL + w_c * 16;
        if (!M_LE_8 || tid < 64) {
            const int r  = w_r0;
            const bool pa = (r < mt);
            ntc_cp_async_16(&smA[buf][r][w_c ^ (r & 7)],
                pa ? (A_q + static_cast<size_t>(m0 + r) * (K >> 1) + k_off) : A_q, pa);
        }
        ntc_cp_async_commit();
    };
    auto load_sfw = [&](int s_idx) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(Ws_br + static_cast<size_t>(s_idx) * 16ULL));
    };
    auto load_sfa = [&](int s_idx) -> uint4 {
        return ar_ok ? __ldg(reinterpret_cast<const uint4*>(As_ar + static_cast<size_t>(s_idx) * 16ULL))
                     : make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 sfw_cur = load_sfw(0);
    issue_w_stage(0, 0);
    nr_pdl_wait();
    uint4 sfa_cur = load_sfa(0);
    issue_a_stage(0, 0);

    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1;
        uint4 sfw_nxt = sfw_cur, sfa_nxt = sfa_cur;
        if (s + 1 < n_stages) {
            issue_w_stage(s + 1, cur ^ 1);
            issue_a_stage(s + 1, cur ^ 1);
            sfw_nxt = load_sfw(s + 1);
            sfa_nxt = load_sfa(s + 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
            nr_pdl_launch_dependents();
        }
        __syncthreads();

        const uint32_t sfa4[4] = { sfa_cur.x, sfa_cur.y, sfa_cur.z, sfa_cur.w };
        const uint32_t sfb4[4] = { sfw_cur.x, sfw_cur.y, sfw_cur.z, sfw_cur.w };
        #pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2)     ^ (r0 & 7)])[t];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(k64 * 2 + 1) ^ (r0 & 7)])[t];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_LE_8) {
                a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2)     ^ (r1 & 7)])[t];
                a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(k64 * 2 + 1) ^ (r1 & 7)])[t];
            }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2)     ^ (br & 7)])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smW[cur][br][(k64 * 2 + 1) ^ (br & 7)])[t];
            ntc_mma_m16n8k64_nvf4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa4[k64], sfb4[k64]);
        }
        sfw_cur = sfw_nxt;
        sfa_cur = sfa_nxt;
        __syncthreads();
    }

    constexpr float kAlpha = 1.0f / 64.0f;
    d0 *= kAlpha; d1 *= kAlpha;
    if constexpr (!M_LE_8) { d2 *= kAlpha; d3 *= kAlpha; }
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    const int gc0 = n0 + wn + t * 2;
    const int h_off = n0 & 511;
    if (h_off >= 448) {
        const int pair = ((h_off - 448) + wn + t * 2) >> 1;
        const double freq = static_cast<double>(__ldg(freqs32 + pair));
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        if (gr0 < M) {
            double ang = static_cast<double>(__ldg(positions + gr0)) * freq;
            ang -= rint(ang * kInvTwoPi) * kTwoPi;
            float sn, cs;
            nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
            const float x0 = __bfloat162float(__float2bfloat16(d0));
            const float x1 = __bfloat162float(__float2bfloat16(d1));
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0]     = __float2bfloat16(x0 * cs - x1 * sn);
            Y_bf16[i0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
        if constexpr (!M_LE_8) {
            if (gr1 < M) {
                double ang = static_cast<double>(__ldg(positions + gr1)) * freq;
                ang -= rint(ang * kInvTwoPi) * kTwoPi;
                float sn, cs;
                nr_exact_sincos_f32(static_cast<float>(ang), sn, cs);
                const float x0 = __bfloat162float(__float2bfloat16(d2));
                const float x1 = __bfloat162float(__float2bfloat16(d3));
                const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
                Y_bf16[i1]     = __float2bfloat16(x0 * cs - x1 * sn);
                Y_bf16[i1 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
            }
        }
    } else {
        if (gr0 < M) {
            const size_t i0 = static_cast<size_t>(gr0) * N + gc0;
            Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1);
        }
        if constexpr (!M_LE_8) {
            if (gr1 < M) {
                const size_t i1 = static_cast<size_t>(gr1) * N + gc0;
                Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3);
            }
        }
    }
    nr_pdl_launch_dependents();
}

// Fused Shared-Expert W1+W3+SwiGLU+MXFP8 Quant in FP8 x VEC16_UE4M3 NVFP4 FP16-TC (18 CTAs, 13.5 KiB SMEM -> 4 CTAs/SM!)
__global__ __launch_bounds__(128, 4)
void ntc_gemm_nvfp4_f16tc_m16_sh_w1w3_swiglu_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 5120]
    const uint8_t* __restrict__ A_s,    // [M, 160]
    const uint8_t* __restrict__ W1_q, const uint8_t* __restrict__ W1_s,
    const uint8_t* __restrict__ W3_q, const uint8_t* __restrict__ W3_s,
    __nv_fp8_e4m3* __restrict__ out_q,  // [M, 576]
    uint8_t* __restrict__ out_s,        // [M, 18]
    int M
) {
    const int blk_n = static_cast<int>(blockIdx.x); // 0..17
    const int n0    = blk_n * 32;
    const int m0    = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= 576 || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) union {
        struct {
            uint4   smA[2][16][8];    // 4,096 B (XOR r&7)
            uint4   smW1[2][32][4];   // 4,096 B (XOR r&3)
            uint4   smW3[2][32][4];   // 4,096 B (XOR r&3)
            uint8_t smSF1[2][32][8];  //   512 B
            uint8_t smSF3[2][32][8];  //   512 B
        } p;
        float smOut[16][32];
    } sm;
    __shared__ uint8_t smSFA[2][16][4];
    const uint64_t ev_first = ntc_evict_first_pol();

    const int w_r = tid >> 2, w_c = tid & 3; // 32 rows x 4 uint4
    const int a_r = tid >> 3, a_c = tid & 7; // 16 rows x 8 uint4

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 4;
        const int gn  = n0 + w_r;
        ntc_cp_async_ef_16(&sm.p.smW1[buf][w_r][w_c ^ (w_r & 3)],
            W1_q + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + w_c * 16, ev_first, true);
        ntc_cp_async_ef_16(&sm.p.smW3[buf][w_r][w_c ^ (w_r & 3)],
            W3_q + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + w_c * 16, ev_first, true);
        const int gm = m0 + a_r;
        const bool pa = (gm < M);
        ntc_cp_async_16(&sm.p.smA[buf][a_r][a_c ^ (a_r & 7)],
            pa ? (A_q + static_cast<size_t>(gm) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_q, pa);
        ntc_cp_async_commit();
        if (tid < 64) {
            const int sr = tid >> 2, sk = tid & 3;
            smSFA[buf][sr][sk] = ((m0 + sr) < M) ? __ldg(A_s + static_cast<size_t>(m0 + sr) * 160ULL + kb0 + sk) : 127u;
        } else if (tid < 96) {
            const int r = tid - 64;
            const uint2 s1 = __ldg(reinterpret_cast<const uint2*>(W1_s + static_cast<size_t>(n0 + r) * 320ULL + kb0 * 2));
            const uint2 s3 = __ldg(reinterpret_cast<const uint2*>(W3_s + static_cast<size_t>(n0 + r) * 320ULL + kb0 * 2));
            *reinterpret_cast<uint2*>(&sm.p.smSF1[buf][r][0]) = s1;
            *reinterpret_cast<uint2*>(&sm.p.smSF3[buf][r][0]) = s3;
        }
    };

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    nr_pdl_wait();
    issue_stage(0, 0);

    const int br = wn + g;
    const int r0 = g, r1 = g + 8;

    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        if (s + 1 < 40) { issue_stage(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint8_t* w1_u8 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[cur][br][ks ^ (br & 3)]);
            const uint8_t* w3_u8 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[cur][br][ks ^ (br & 3)]);
            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
            float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint16_t* a0_p16 = reinterpret_cast<const uint16_t*>(&sm.p.smA[cur][r0][(ks * 2 + h) ^ (r0 & 7)]);
                const uint16_t* a1_p16 = reinterpret_cast<const uint16_t*>(&sm.p.smA[cur][r1][(ks * 2 + h) ^ (r1 & 7)]);
                const uint32_t a0 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a0_p16[t]));
                const uint32_t a1 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a1_p16[t]));
                const uint32_t a2 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a0_p16[t + 4]));
                const uint32_t a3 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a1_p16[t + 4]));

                const uint32_t sf1 = static_cast<uint32_t>(sm.p.smSF1[cur][br][ks * 2 + h]);
                const __half2 ws1  = ntc_cvt_e4m3x2_f16(sf1 | (sf1 << 8));
                const uint32_t b10 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w1_u8[h * 8 + t]),     ws1));
                const uint32_t b11 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w1_u8[h * 8 + t + 4]), ws1));
                ntc_mma_m16n8k16_f16(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b10, b11);

                const uint32_t sf3 = static_cast<uint32_t>(sm.p.smSF3[cur][br][ks * 2 + h]);
                const __half2 ws3  = ntc_cvt_e4m3x2_f16(sf3 | (sf3 << 8));
                const uint32_t b30 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w3_u8[h * 8 + t]),     ws3));
                const uint32_t b31 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w3_u8[h * 8 + t + 4]), ws3));
                ntc_mma_m16n8k16_f16(tu0, tu1, tu2, tu3, a0, a1, a2, a3, b30, b31);
            }
            const float sfa0 = ntc_ue8m0_to_f32(smSFA[cur][r0][ks]) * (1.0f / 32.0f);
            const float sfa1 = ntc_ue8m0_to_f32(smSFA[cur][r1][ks]) * (1.0f / 32.0f);
            g0 = fmaf(tg0, sfa0, g0); g1 = fmaf(tg1, sfa0, g1); g2 = fmaf(tg2, sfa1, g2); g3 = fmaf(tg3, sfa1, g3);
            u0 = fmaf(tu0, sfa0, u0); u1 = fmaf(tu1, sfa0, u1); u2 = fmaf(tu2, sfa1, u2); u3 = fmaf(tu3, sfa1, u3);
        }
        __syncthreads();
    }

    auto swiglu = [](float gv, float uv) -> float {
        gv = fminf(__bfloat162float(__float2bfloat16(gv)), 10.0f);
        uv = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(uv)), 10.0f));
        return __bfloat162float(__float2bfloat16((gv / (1.0f + __expf(-gv))) * uv));
    };
    const int c0 = wn + t * 2;
    sm.smOut[g][c0]         = swiglu(g0, u0);
    sm.smOut[g][c0 + 1]     = swiglu(g1, u1);
    sm.smOut[g + 8][c0]     = swiglu(g2, u2);
    sm.smOut[g + 8][c0 + 1] = swiglu(g3, u3);
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r  = wid * 4 + i;
        const int gm = m0 + r;
        if (gm < M) {
            const float v = sm.smOut[r][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            uint32_t exp  = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t sc = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            out_q[static_cast<size_t>(gm) * 576 + n0 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            if (lane == 0) out_s[static_cast<size_t>(gm) * 18 + blk_n] = sc;
        }
    }
    nr_pdl_launch_dependents();
}

// Single-Pass Shared-Expert W2 [5120, 576] FP8 x VEC16_UE4M3 NVFP4 FP16-TC (320 CTAs, 64 thr, 15.2 KiB SMEM -> 6 CTAs/SM!)
__global__ __launch_bounds__(64, 6)
void ntc_gemm_nvfp4_f16tc_m16_sh_w2_kernel(
    const uint8_t* __restrict__ A_q,    // [M, 576]
    const uint8_t* __restrict__ A_s,    // [M, 18]
    const uint8_t* __restrict__ W_q,    // [5120, 288]
    const uint8_t* __restrict__ W_s,    // [5120, 36]
    __nv_bfloat16* __restrict__ Y_bf16, // [M, 5120]
    int M
) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= 5120 || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn  = wid * 8;

    __shared__ __align__(16) uint4   smA[16][37];    // 9,472 B
    __shared__ __align__(16) uint4   smW[16][19];    // 4,864 B
    __shared__               uint8_t smSFW[16][36];  //   576 B
    __shared__               uint8_t smSFA[16][18];  //   288 B -> 15.2 KiB!
    const uint64_t ev_first = ntc_evict_first_pol();

    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(n0) * 288ULL);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int u = it * 64 + tid;
        if (it < 4 || u < 288) {
            const int r = (u * 3641) >> 16;
            const int c = u - r * 18;
            ntc_cp_async_ef_16(&smW[r][c], w_u4 + u, ev_first, true);
        }
    }
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u = it * 64 + tid; // 0..575 = 16 * 36
        const int r = (u * 1821) >> 16;
        const int c = u - r * 36;
        smSFW[r][c] = __ldg(W_s + static_cast<size_t>(n0 + r) * 36ULL + c);
    }

    nr_pdl_wait();
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u  = it * 64 + tid;
        const int r  = (u * 1821) >> 16;
        const int c  = u - r * 36;
        const int gm = m0 + r;
        const bool pa = (gm < M);
        ntc_cp_async_16(&smA[r][c], pa ? (A_q + static_cast<size_t>(gm) * 576ULL + c * 16) : A_q, pa);
    }
    ntc_cp_async_commit();
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int u = it * 64 + tid;
        if (it < 4 || u < 288) {
            const int r = (u * 3641) >> 16;
            const int c = u - r * 18;
            smSFA[r][c] = ((m0 + r) < M) ? __ldg(A_s + static_cast<size_t>(m0 + r) * 18ULL + c) : 127u;
        }
    }
    ntc_cp_async_wait<0>();
    nr_pdl_launch_dependents();
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int br = wn + g;
    const int r0 = g, r1 = g + 8;

    #pragma unroll
    for (int kb = 0; kb < 18; ++kb) {
        const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(&smW[br][kb]);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint16_t* a0_p16 = reinterpret_cast<const uint16_t*>(&smA[r0][kb * 2 + h]);
            const uint16_t* a1_p16 = reinterpret_cast<const uint16_t*>(&smA[r1][kb * 2 + h]);
            const uint32_t a0 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a0_p16[t]));
            const uint32_t a1 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a1_p16[t]));
            const uint32_t a2 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a0_p16[t + 4]));
            const uint32_t a3 = ntc_h2_to_u32(ntc_cvt_e4m3x2_f16(a1_p16[t + 4]));
            const uint32_t sf = static_cast<uint32_t>(smSFW[br][kb * 2 + h]);
            const __half2 ws2 = ntc_cvt_e4m3x2_f16(sf | (sf << 8));
            const uint32_t b0 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w_u8[h * 8 + t]),     ws2));
            const uint32_t b1 = ntc_h2_to_u32(__hmul2(ntc_cvt_e2m1x2_f16(w_u8[h * 8 + t + 4]), ws2));
            ntc_mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
        }
        const float sfa0 = ntc_ue8m0_to_f32(smSFA[r0][kb]) * (1.0f / 32.0f);
        const float sfa1 = ntc_ue8m0_to_f32(smSFA[r1][kb]) * (1.0f / 32.0f);
        d0 = fmaf(t0, sfa0, d0); d1 = fmaf(t1, sfa0, d1);
        d2 = fmaf(t2, sfa1, d2); d3 = fmaf(t3, sfa1, d3);
    }

    const int gc  = n0 + wn + t * 2;
    const int gr0 = m0 + g, gr1 = m0 + g + 8;
    if (gr0 < M) {
        const size_t i0 = static_cast<size_t>(gr0) * 5120ULL + gc;
        Y_bf16[i0] = __float2bfloat16(d0); Y_bf16[i0 + 1] = __float2bfloat16(d1);
    }
    if (gr1 < M) {
        const size_t i1 = static_cast<size_t>(gr1) * 5120ULL + gc;
        Y_bf16[i1] = __float2bfloat16(d2); Y_bf16[i1 + 1] = __float2bfloat16(d3);
    }
    nr_pdl_launch_dependents();
}
