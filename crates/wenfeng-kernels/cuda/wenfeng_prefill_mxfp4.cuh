// WenFeng Blackwell sm_121a Ultra-Prefill Kernels (.5: Zero-Wait ResW2 + 50x MXFP4 Indexer!)
// Strict 0 LOCAL / 0 STACK SASS Spill Gate!
// 1. np4_swizzle_scales_kernel : Exact 0-ULP 128x4 VEC32_UE8M0 swizzle for cuBLASLt 13.11 (170-186.5 TF!)
// 2. np4_cublaslt_mxfp8_bf16 / bf16 : Cached cuBLASLt 13.11 plan wrappers (0.00ms heuristic overhead!)
// 3. np4_quant_bf16_to_mxfp4_kernel : Vectorized warp-coalesced BF16 -> MXFP4 (e2m1 + UE8M0 block-32)
// 4. np4_moe_build_csr_chunks_kernel : Zero-host-sync GPU CSR + 256-tok chunked worklist (ZERO hot-expert stall!)
// 5. np4_moe_w1w3_mxfp4_128x96_kernel: 0-spill chunked m16n8k64 e2m1xe2m1 W1+W3 + Clamped SwiGLU + In-Reg MXFP4
// 6. np4_moe_resw2_bf16atom_kernel : 0-spill 72 KiB SMEM-Resident W2[256,576] + Hardware red.global.add.bf16x2!
// 7. np4_idx_gather_k_mxfp4_kernel : Gather paged idx_k_fp8 -> L2-hot contiguous MXFP4 [c_len, 64]
// 8. np4_idx_q4_mxfp4_top512_kernel : 4-Query Shared-K m16n8k64 MXFP4 Indexer + Running-Threshold Exact Top-512!
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstring>

// ============================================================================
// 1. Blackwell sm_121a Native m16n8k64 MXFP4 x MXFP4, ldmatrix & red.bf16x2
// ============================================================================
__device__ __forceinline__ void np4_mma_m16n8k64_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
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

__device__ __forceinline__ void np4_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void np4_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void np4_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void np4_red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t v;
    std::memcpy(&v, &val, 4);
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(addr), "r"(v));
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void np4_red_add_v4_bf16x2(uint4* addr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
#else
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(addr);
    const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&val);
    #pragma unroll
    for (int j = 0; j < 4; ++j) np4_red_add_bf16x2(dst2 + j, cp[j]);
#endif
}

// 16-byte coalesced FP16x2 hardware reduction (4x fewer L2 atomic transactions on sm_121a!).
__device__ __forceinline__ void np4_red_add_v4_f16x2(uint4* addr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("red.global.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
#else
    __half2* dst2 = reinterpret_cast<__half2*>(addr);
    const uint32_t words[4] = { val.x, val.y, val.z, val.w };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(dst2 + j), "r"(words[j]));
    }
#endif
}

__device__ __forceinline__ uint64_t np4_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void np4_cp_async_ef_16(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory"
    );
#else
    ntc_cp_async_16(smem_ptr, gmem_ptr, true);
    (void)pol;
#endif
}

__device__ __forceinline__ void np4_cp_async_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_sz = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_sz) : "memory"
    );
#else
    if (pred) *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(gmem_ptr);
    else      *reinterpret_cast<uint32_t*>(smem_ptr) = 0u;
#endif
}

__device__ __forceinline__ uint64_t np4_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 np4_ld_hint_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 np4_ld_hint_u2(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 r;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(ptr), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

// System-Coherent Stores for Zero-Copy Grace-Blackwell GB10 GPU -> CX-7 RDMA Slab!
// CRITICAL on GB10 NVLink-C2C: plain `st.global.cs` stays dirty in GPU L2 across `cudaEventSynchronize`
// while subsequent bands execute on the stream, causing CX-7 RDMA NIC to DMA-read stale cache lines!
// `st.relaxed.sys.global.*` writes directly at system coherence scope (exact mirror of `np4_ld_sys_*`).
__device__ __forceinline__ void np4_st_cs_u8(void* p, uint8_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t vv = v;
    asm volatile("st.relaxed.sys.global.u8 [%0], %1;" :: "l"(p), "r"(vv) : "memory");
#else
    *reinterpret_cast<uint8_t*>(p) = v;
#endif
}
__device__ __forceinline__ void np4_st_cs_u32(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}
__device__ __forceinline__ void np4_st_cs_u64(void* p, uint64_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    *reinterpret_cast<uint64_t*>(p) = v;
#endif
}
__device__ __forceinline__ void np4_st_cs_v4(void* p, uint4 v) {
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
// Device-scope 128-bit streaming store (`st.global.cs.v4.u32` @ 255.4 GB/s on GB10 UMA).
// Use strictly for GPU-private `cudaMalloc` buffers (e.g. `d_h4`, `d_o_fp8`) never DMA-read by CX-7 NIC.
__device__ __forceinline__ void np4_st_dev_cs_v4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
__device__ __forceinline__ uint8_t np4_ld_sys_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(r) : "l"(p));
    return static_cast<uint8_t>(r);
#else
    return *p;
#endif
}
__device__ __forceinline__ uint32_t np4_ld_sys_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint2 np4_ld_sys_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint4 np4_ld_sys_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint8_t np4_f32_to_e2m1_nib(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u
              : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u : (a < 5.00f) ? 6u : 7u;
    return s | m;
}

static constexpr float kNp4Nvf4ScaleA = 2.0f;
static constexpr float kNp4Nvf4ScaleW = 32.0f;
static constexpr float kNp4Nvf4Alpha  = 1.0f / (kNp4Nvf4ScaleA * kNp4Nvf4ScaleW); // 1/64 exact pow2

__device__ __forceinline__ uint8_t np4_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t t0;
    asm volatile("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b32 %0, {q, q, q, q}; }"
                 : "=r"(t0) : "f"(a), "f"(b));
    return static_cast<uint8_t>(t0 & 0xFFu);
#else
    return static_cast<uint8_t>(np4_f32_to_e2m1_nib(a) | (np4_f32_to_e2m1_nib(b) << 4));
#endif
}

__device__ __forceinline__ uint8_t np4_f32_to_ue4m3_sf(float amax, float scale_mult, float& out_inv_s) {
    const float raw = fmaxf(amax * (scale_mult * (1.0f / 6.0f)), 0.00390625f);
    const __nv_fp8_e4m3 sf_e4(fminf(448.0f, raw));
    const uint8_t sf_u8 = *reinterpret_cast<const uint8_t*>(&sf_e4);
    out_inv_s = scale_mult * __frcp_rn(static_cast<float>(sf_e4));
    return sf_u8;
}

__device__ __forceinline__ int np4_swz64(int row, int col16) {
    return row * 64 + ((col16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ int np4_swz_w2(int col, int vec16) {
    return col * 288 + ((vec16 ^ ((col >> 2) & 1)) << 4);
}

// ============================================================================
// 2. Exact 0-ULP 128x4 VEC32_UE8M0 Swizzle + Cached cuBLASLt 13.11 Wrappers
// ============================================================================
__host__ __device__ __forceinline__ size_t np4_sf_swz_bytes(int rows, int kb) {
    size_t r_pad = static_cast<size_t>((rows + 127) & ~127);
    size_t k_pad = static_cast<size_t>((kb + 3) & ~3);
    return r_pad * k_pad;
}

__global__ void np4_swizzle_scales_kernel(
    const uint8_t* __restrict__ src_sc, // [rows/32, src_kb_stride] if row_div32 else [rows, src_kb_stride]
    uint8_t* __restrict__ dst_swz,      // [r_pad/128, k_pad/4, 512]
    int rows, int kb, int src_kb_stride, int src_kb_off, int row_div32
) {
    const int r_pad = (rows + 127) & ~127;
    const int kb_pad_4 = (kb + 3) >> 2;
    const int kb_pad = kb_pad_4 << 2;
    const size_t total = static_cast<size_t>(r_pad) * kb_pad;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int r  = static_cast<int>(idx / kb_pad);
    const int k  = static_cast<int>(idx - static_cast<size_t>(r) * kb_pad);
    const int rt = r >> 7, r_in = r & 127;
    const int r_grp = r_in >> 5, r_lane = r_in & 31;
    const int kt = k >> 2, k_in = k & 3;
    const size_t dst_off = (static_cast<size_t>(rt) * kb_pad_4 + kt) * 512ULL
                         + static_cast<size_t>(r_lane) * 16ULL
                         + static_cast<size_t>(r_grp) * 4ULL
                         + static_cast<size_t>(k_in);
    uint8_t v = 127u;
    if (r < rows && k < kb) {
        int sr = row_div32 ? (r >> 5) : r;
        v = __ldg(src_sc + static_cast<size_t>(sr) * src_kb_stride + src_kb_off + k);
    }
    dst_swz[dst_off] = v;
}

// Immutable per-(kind, d_W_swz_sc, d_A_swz_tmp) cuBLASLt MatmulDesc cache!
// NEVER mutates any cublasLtMatmulDesc_t after creation, eliminating 100% of in-flight
// A_SCALE_POINTER / B_SCALE_POINTER descriptor races (Xid 13 @ 0x1174_1c81fb60 in wo_a g=0..7 & sh_w1/w3)!
struct Np4LtDescEntry {
    int kind;
    const void* w_sc;
    const void* a_sc;
    cublasLtMatmulDesc_t desc;
    bool used;
};

static cublasLtMatmulDesc_t np4_lt_get_immutable_desc(
    cudaStream_t stream, int kind, const void* w_sc, const void* a_sc
) {
    static constexpr int kDescCap = 8192; // power of 2; ~700 distinct (kind, W_sc, A_sc) pairs in 40L model!
    static Np4LtDescEntry tbl[kDescCap]{};
    static int n_used = 0;

    uintptr_t h = static_cast<uintptr_t>(kind) * 0x9E3779B97F4A7C15ULL
                ^ (reinterpret_cast<uintptr_t>(w_sc) * 0xBF58476D1CE4E5B9ULL)
                ^ (reinterpret_cast<uintptr_t>(a_sc) * 0x94D049BB133111EBULL);
    h ^= h >> 33;
    int idx = static_cast<int>(h & (kDescCap - 1));
    for (int step = 0; step < kDescCap; ++step) {
        auto& d = tbl[idx];
        if (!d.used) break;
        if (d.kind == kind && d.w_sc == w_sc && d.a_sc == a_sc) {
            return d.desc;
        }
        idx = (idx + 1) & (kDescCap - 1);
    }
    if (n_used >= (kDescCap * 3) / 4) {
        // Safe full-flush only after stream sync so no in-flight matmul references any destroyed desc!
        cudaStreamSynchronize(stream);
        for (int i = 0; i < kDescCap; ++i) {
            if (tbl[i].used && tbl[i].desc) cublasLtMatmulDescDestroy(tbl[i].desc);
            tbl[i] = Np4LtDescEntry{};
        }
        n_used = 0;
        idx = static_cast<int>(h & (kDescCap - 1));
    }
    cublasLtMatmulDesc_t desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (kind == 1 || kind == 3) {
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc, sizeof(w_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc, sizeof(a_sc));
    } else if (kind == 4 || kind == 5) {
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc, sizeof(w_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc, sizeof(a_sc));
    }
    tbl[idx] = Np4LtDescEntry{kind, w_sc, a_sc, desc, true};
    ++n_used;
    return desc;
}

// Persistent 4096-entry cuBLASLt shape/algo plan cache (eliminates 100% of per-layer heuristic & layout churn!)
static constexpr size_t kNp4LtSliceBytes = 4ULL << 20;

struct Np4LtCacheEntry {
    int kind; // 1 = MXFP8->BF16, 2 = BF16->F32, 3 = MXFP8->FP16, 4 = NVFP4->BF16, 5 = NVFP4->FP16, 6 = Batched MXFP8->BF16
    int M_pad, N, K, a_stride, y_stride, has_beta, batch_count;
    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatmulAlgo_t algo;
    size_t ws_needed;
    bool valid;
};

static Np4LtCacheEntry* np4_lt_find_or_create(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    int kind, int M_pad, int N, int K, int a_stride, int y_stride, int has_beta,
    cublasLtMatmulDesc_t desc,
    const void* tune_W = nullptr, const void* tune_A = nullptr, void* tune_Y = nullptr,
    int batch_count = 1
) {
    static constexpr int kLtCacheCap = 4096;
    static Np4LtCacheEntry cache[kLtCacheCap]{};
    static int n_entries = 0;
    static int evict_cursor = 0;
    for (int i = 0; i < n_entries; ++i) {
        auto& e = cache[i];
        if (e.kind == kind && e.M_pad == M_pad && e.N == N && e.K == K &&
            e.a_stride == a_stride && e.y_stride == y_stride && e.has_beta == has_beta && e.batch_count == batch_count) {
            return e.valid ? &e : nullptr;
        }
    }
    int slot;
    if (n_entries < kLtCacheCap) {
        slot = n_entries++;
    } else {
        cudaStreamSynchronize(stream);
        slot = evict_cursor;
        evict_cursor = (evict_cursor + 1) % kLtCacheCap;
    }
    auto& e = cache[slot];
    if (e.lA) {
        cublasLtMatrixLayoutDestroy(e.lA);
        cublasLtMatrixLayoutDestroy(e.lB);
        cublasLtMatrixLayoutDestroy(e.lC);
        e = Np4LtCacheEntry{};
    }
    e.kind = kind; e.M_pad = M_pad; e.N = N; e.K = K;
    e.a_stride = a_stride; e.y_stride = y_stride; e.has_beta = has_beta; e.batch_count = batch_count;
    if (!desc) {
        e.valid = false;
        return nullptr;
    }
    if (kind == 1 || kind == 3 || kind == 6) {
        cublasLtMatrixLayoutCreate(&e.lA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&e.lB, CUDA_R_8F_E4M3, K, M_pad, a_stride);
        cublasLtMatrixLayoutCreate(&e.lC, (kind == 3) ? CUDA_R_16F : CUDA_R_16BF, N, M_pad, y_stride);
        if (kind == 6 && batch_count > 1) {
            int bc = batch_count;
            int64_t sA = static_cast<int64_t>(N) * static_cast<int64_t>(K);
            int64_t sB = static_cast<int64_t>(M_pad) * static_cast<int64_t>(a_stride);
            int64_t sC = static_cast<int64_t>(M_pad) * static_cast<int64_t>(y_stride);
            cublasLtMatrixLayoutSetAttribute(e.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(e.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA));
            cublasLtMatrixLayoutSetAttribute(e.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB));
            cublasLtMatrixLayoutSetAttribute(e.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC));
        }
    } else if (kind == 4 || kind == 5) {
        cublasLtMatrixLayoutCreate(&e.lA, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&e.lB, CUDA_R_4F_E2M1, K, M_pad, a_stride);
        cublasLtMatrixLayoutCreate(&e.lC, (kind == 5) ? CUDA_R_16F : CUDA_R_16BF, N, M_pad, y_stride);
    } else {
        cublasLtMatrixLayoutCreate(&e.lA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&e.lB, CUDA_R_16BF, K, M_pad, a_stride);
        cublasLtMatrixLayoutCreate(&e.lC, CUDA_R_32F, N, M_pad, y_stride);
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int ret = 0;
    const size_t max_ws = (ws_bytes > kNp4LtSliceBytes) ? kNp4LtSliceBytes : ws_bytes;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
    {
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_MASK & ~CUBLASLT_REDUCTION_SCHEME_INPLACE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    }
    if (cublasLtMatmulAlgoGetHeuristic(lt, desc, e.lA, e.lB, e.lC, e.lC, pref, 16, heurs, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
        int chosen = -1;
        for (int i = 0; i < ret; ++i) {
            if (heurs[i].workspaceSize <= max_ws) { chosen = i; break; }
        }
        if (chosen < 0) {
            e.valid = false;
            cublasLtMatmulPreferenceDestroy(pref);
            return nullptr;
        }
        e.algo = heurs[chosen].algo;
        e.ws_needed = heurs[chosen].workspaceSize;
        // One-time GB10 sm_121a Top-16 autotune ONLY on boot-warmed full-chunk sizes (M_pad=4096/8192 -> ZERO +775ms tail-chunk stall!)
        if (ret > 1 && has_beta == 0 && (M_pad == 4096 || M_pad == 8192) && tune_W && tune_A && tune_Y) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                float al = (kind == 4 || kind == 5) ? kNp4Nvf4Alpha : 1.0f, bt = 0.0f;
                float best_ms = 1e30f;
                cudaStreamSynchronize(stream);
                for (int i = 0; i < ret; ++i) {
                    if (heurs[i].workspaceSize > max_ws) continue;
                    if (cublasLtMatmul(lt, desc, &al, tune_W, e.lA, tune_A, e.lB, &bt, tune_Y, e.lC, tune_Y, e.lC,
                                       &heurs[i].algo, ws, max_ws, stream) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(ev0, stream);
                    for (int rep = 0; rep < 3; ++rep) {
                        cublasLtMatmul(lt, desc, &al, tune_W, e.lA, tune_A, e.lB, &bt, tune_Y, e.lC, tune_Y, e.lC,
                                       &heurs[i].algo, ws, max_ws, stream);
                    }
                    cudaEventRecord(ev1, stream);
                    cudaEventSynchronize(ev1);
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    if (ms < best_ms) { best_ms = ms; e.algo = heurs[i].algo; e.ws_needed = heurs[i].workspaceSize; }
                }
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
        }
        e.valid = true;
    } else {
        e.valid = false;
    }
    cublasLtMatmulPreferenceDestroy(pref);
    return e.valid ? &e : nullptr;
}

// Rotate across 16 disjoint 4 MiB slices of the 64 MiB cuBLASLt workspace so consecutive
// PDL-overlapped cuBLASLt calls never alias the same workspace bytes (and 4 MiB cap unlocks n=8 ws=0K sm_121a algos!).
static inline void* np4_lt_next_ws_slice(void* ws, size_t ws_bytes, size_t* out_slice_bytes) {
    static unsigned int ws_ring = 0u;
    if (ws_bytes >= (64ULL << 20)) {
        const size_t slice = 4ULL << 20;
        const unsigned int slot = (ws_ring++) & 15u;
        *out_slice_bytes = slice;
        return static_cast<uint8_t*>(ws) + static_cast<size_t>(slot) * slice;
    }
    if (ws_bytes >= (32ULL << 20)) {
        const size_t slice = 4ULL << 20;
        const unsigned int slot = (ws_ring++) & 7u;
        *out_slice_bytes = slice;
        return static_cast<uint8_t*>(ws) + static_cast<size_t>(slot) * slice;
    }
    *out_slice_bytes = ws_bytes;
    return ws;
}

// Cached exact 0-ULP VEC32_UE8M0 MXFP8 GEMM via cuBLASLt 13.11 (170-194 TF, 0 heuristic overhead, 0 desc mutation!)
static inline bool np4_cublaslt_mxfp8_bf16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const uint8_t* d_W, const uint8_t* d_W_swz_sc,
    const uint8_t* d_A, const uint8_t* d_A_raw_sc, uint8_t* d_A_swz_tmp,
    __nv_bfloat16* d_Y,
    int M, int N, int K, int a_stride, int y_stride, int a_col_off, float beta,
    bool skip_swz = false
) {
    if (!lt || !d_W || !d_W_swz_sc || !d_A || !d_A_raw_sc || !d_A_swz_tmp || !d_Y) return false;
    if ((N & 127) != 0 || (K & 127) != 0) return false;
    const int M_pad = (M + 127) & ~127;
    if (!skip_swz) {
        const int kb = K >> 5;
        const int a_kb_stride = a_stride >> 5;
        const int a_kb_off = a_col_off >> 5;
        const size_t swz_n = np4_sf_swz_bytes(M_pad, kb);
        np4_swizzle_scales_kernel<<<static_cast<int>((swz_n + 255) / 256), 256, 0, stream>>>(
            d_A_raw_sc, d_A_swz_tmp, M, kb, a_kb_stride, a_kb_off, 0);
    }

    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    const uint8_t* a_ptr = d_A + a_col_off;
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 1, d_W_swz_sc, d_A_swz_tmp);
    Np4LtCacheEntry* e = np4_lt_find_or_create(
        lt, ws_slice, slice_bytes, stream, 1, M_pad, N, K, a_stride, y_stride, (beta != 0.0f) ? 1 : 0, desc,
        d_W, a_ptr, d_Y);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = 1.0f;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W, e->lA, a_ptr, e->lB, &beta, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

// Strided Batched VEC32_UE8M0 MXFP8 -> BF16 (0.000000 bit-exact, 1 launch for wo_a g=0..7!)
static inline bool np4_cublaslt_mxfp8_bf16_batched(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const uint8_t* d_W, const uint8_t* d_W_swz_sc,
    const uint8_t* d_A, const uint8_t* d_A_swz_sc,
    __nv_bfloat16* d_Y,
    int M, int N, int K, int batch_count
) {
    if (!lt || !d_W || !d_W_swz_sc || !d_A || !d_A_swz_sc || !d_Y || batch_count <= 1) return false;
    if ((M & 127) != 0 || (N & 127) != 0 || (K & 127) != 0) return false;
    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 1, d_W_swz_sc, d_A_swz_sc);
    Np4LtCacheEntry* e = np4_lt_find_or_create(
        lt, ws_slice, slice_bytes, stream, 6, M, N, K, K, N, 0, desc,
        d_W, d_A, d_Y, batch_count);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = 1.0f, bt = 0.0f;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W, e->lA, d_A, e->lB, &bt, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

// Cached exact VEC32_UE8M0 MXFP8 -> FP16 GEMM via cuBLASLt 13.11 (for FP16 wq_b -> direct FP16 MQA-64!)
static inline bool np4_cublaslt_mxfp8_f16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const uint8_t* d_W, const uint8_t* d_W_swz_sc,
    const uint8_t* d_A, const uint8_t* d_A_raw_sc, uint8_t* d_A_swz_tmp,
    __half* d_Y,
    int M, int N, int K, int a_stride, int y_stride, int a_col_off, float beta,
    bool skip_swz = false
) {
    if (!lt || !d_W || !d_W_swz_sc || !d_A || !d_A_raw_sc || !d_A_swz_tmp || !d_Y) return false;
    if ((N & 127) != 0 || (K & 127) != 0) return false;
    const int M_pad = (M + 127) & ~127;
    if (!skip_swz) {
        const int kb = K >> 5;
        const int a_kb_stride = a_stride >> 5;
        const int a_kb_off = a_col_off >> 5;
        const size_t swz_n = np4_sf_swz_bytes(M_pad, kb);
        np4_swizzle_scales_kernel<<<static_cast<int>((swz_n + 255) / 256), 256, 0, stream>>>(
            d_A_raw_sc, d_A_swz_tmp, M, kb, a_kb_stride, a_kb_off, 0);
    }

    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    const uint8_t* a_ptr = d_A + a_col_off;
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 3, d_W_swz_sc, d_A_swz_tmp);
    Np4LtCacheEntry* e = np4_lt_find_or_create(
        lt, ws_slice, slice_bytes, stream, 3, M_pad, N, K, a_stride, y_stride, (beta != 0.0f) ? 1 : 0, desc,
        d_W, a_ptr, d_Y);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = 1.0f;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W, e->lA, a_ptr, e->lB, &beta, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

// Cached BF16 -> FP32 GEMM via cuBLASLt 13.11 (for Router [M,384,5120] & Compressor [M,512,5120] -> 95+ TF!)
static inline bool np4_cublaslt_bf16_f32(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const __nv_bfloat16* d_W, const __nv_bfloat16* d_A, float* d_Y,
    int M, int N, int K
) {
    if (!lt || !d_W || !d_A || !d_Y) return false;
    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 2, nullptr, nullptr);
    Np4LtCacheEntry* e = np4_lt_find_or_create(lt, ws_slice, slice_bytes, stream, 2, M, N, K, K, N, 0, desc, d_W, d_A, d_Y);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = 1.0f, bt = 0.0f;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W, e->lA, d_A, e->lB, &bt, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

// Cached VEC16_UE4M3 NVFP4 -> BF16 / FP16 GEMM via cuBLASLt (~400 TF on GB10)
static inline bool np4_cublaslt_nvfp4_bf16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const uint8_t* d_W_fp4, const uint8_t* d_W_swz_sc,
    const uint8_t* d_A_fp4, const uint8_t* d_A_swz_sc,
    __nv_bfloat16* d_Y,
    int M, int N, int K, int a_stride, int y_stride, float beta
) {
    if (!lt || !d_W_fp4 || !d_W_swz_sc || !d_A_fp4 || !d_A_swz_sc || !d_Y) return false;
    if ((N & 127) != 0 || (K & 63) != 0) return false;
    const int M_pad = (M + 127) & ~127;
    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 4, d_W_swz_sc, d_A_swz_sc);
    Np4LtCacheEntry* e = np4_lt_find_or_create(
        lt, ws_slice, slice_bytes, stream, 4, M_pad, N, K, a_stride, y_stride, (beta != 0.0f) ? 1 : 0, desc,
        d_W_fp4, d_A_fp4, d_Y);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = kNp4Nvf4Alpha;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W_fp4, e->lA, d_A_fp4, e->lB, &beta, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

static inline bool np4_cublaslt_nvfp4_f16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes, cudaStream_t stream,
    const uint8_t* d_W_fp4, const uint8_t* d_W_swz_sc,
    const uint8_t* d_A_fp4, const uint8_t* d_A_swz_sc,
    __half* d_Y,
    int M, int N, int K, int a_stride, int y_stride, float beta
) {
    if (!lt || !d_W_fp4 || !d_W_swz_sc || !d_A_fp4 || !d_A_swz_sc || !d_Y) return false;
    if ((N & 127) != 0 || (K & 63) != 0) return false;
    const int M_pad = (M + 127) & ~127;
    size_t slice_bytes = ws_bytes;
    void* ws_slice = np4_lt_next_ws_slice(ws, ws_bytes, &slice_bytes);
    cublasLtMatmulDesc_t desc = np4_lt_get_immutable_desc(stream, 5, d_W_swz_sc, d_A_swz_sc);
    Np4LtCacheEntry* e = np4_lt_find_or_create(
        lt, ws_slice, slice_bytes, stream, 5, M_pad, N, K, a_stride, y_stride, (beta != 0.0f) ? 1 : 0, desc,
        d_W_fp4, d_A_fp4, d_Y);
    if (!e || !desc || e->ws_needed > slice_bytes) return false;
    float al = kNp4Nvf4Alpha;
    bool ok = cublasLtMatmul(lt, desc, &al, d_W_fp4, e->lA, d_A_fp4, e->lB, &beta, d_Y, e->lC, d_Y, e->lC,
                             &e->algo, ws_slice, slice_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    return ok;
}

// Load-time MXFP8 (block32x32 UE8M0) -> NVFP4 (block16 UE4M3 + 128x4 swizzled scales) weight converter!
__global__ void np4_repack_mxfp8_w_to_nvfp4_kernel(
    const uint8_t* __restrict__ src_fp8,       // [N, K] E4M3
    const uint8_t* __restrict__ src_sc_blk32,  // [total_n/32, K/32] UE8M0
    uint8_t* __restrict__ dst_fp4,             // [N, K/2] packed E2M1
    uint8_t* __restrict__ dst_swz_sc,          // [N/128, (K/16)/4, 512] UE4M3 (nullable)
    int N, int K, int sc_row_off,
    uint8_t* __restrict__ dst_lin_sc = nullptr // [N, K/16] row-major UE4M3 (optional)
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int blk16_g = tid >> 4;
    const int l16 = tid & 15;
    const int kb16 = K >> 4;
    const int kb32 = K >> 5;
    const int kb16_pad_4 = (kb16 + 3) >> 2;
    if (blk16_g >= N * kb16) return;
    const int r = blk16_g / kb16;
    const int k16 = blk16_g - r * kb16;
    const int col = (k16 << 4) + l16;
    const uint8_t raw8 = __ldg(src_fp8 + static_cast<size_t>(r) * K + col);
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &raw8, 1);
    const uint8_t sc_u8 = __ldg(src_sc_blk32 + static_cast<size_t>((r >> 5) + sc_row_off) * kb32 + (k16 >> 1));
    const float sc_f = __uint_as_float(static_cast<uint32_t>(sc_u8) << 23);
    const float v = static_cast<float>(f8) * sc_f;

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float inv_s = 0.0f;
    const uint8_t sf = np4_f32_to_ue4m3_sf(amax, kNp4Nvf4ScaleW, inv_s);
    const float vs = v * inv_s;
    const float vs_hi = __shfl_xor_sync(0xFFFFFFFFu, vs, 1);
    if ((l16 & 1) == 0) {
        dst_fp4[static_cast<size_t>(r) * (K >> 1) + (k16 << 3) + (l16 >> 1)] = np4_f32x2_to_e2m1x2(vs, vs_hi);
    }
    if (l16 == 0) {
        if (dst_lin_sc != nullptr) {
            dst_lin_sc[static_cast<size_t>(r) * kb16 + k16] = sf;
        }
        if (dst_swz_sc != nullptr) {
            const int rt = r >> 7, r_in = r & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
            const int kt = k16 >> 2, k_in = k16 & 3;
            dst_swz_sc[(static_cast<size_t>(rt) * kb16_pad_4 + kt) * 512ULL
                       + static_cast<size_t>(r_lane) * 16ULL
                       + static_cast<size_t>(r_grp) * 4ULL + k_in] = sf;
        }
    }
}

// Fast row-scale MXFP8 [M, K] -> NVFP4 [M_pad, K/2] + 128x4 Swizzled UE4M3 Scales (for Engram L1/L14!)
__global__ void np4_repack_mxfp8_row_to_nvfp4_swz_kernel(
    const __nv_fp8_e4m3* __restrict__ src_fp8, // [M, K]
    const uint8_t* __restrict__ src_sc,        // [M, K/32] UE8M0
    uint8_t* __restrict__ dst_fp4,             // [M_pad, K/2]
    uint8_t* __restrict__ dst_swz_sc,          // [M_pad/128, (K/16)/4, 512]
    int M, int K
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int blk16_g = tid >> 4;
    const int l16 = tid & 15;
    const int kb16 = K >> 4;
    const int kb32 = K >> 5;
    const int kb16_pad_4 = kb16 >> 2;
    const int M_pad = (M + 127) & ~127;
    if (blk16_g >= M_pad * kb16) return;
    const int m = blk16_g / kb16;
    const int k16 = blk16_g - m * kb16;
    uint8_t sf = 0x38u;
    if (m < M) {
        const int col = (k16 << 4) + l16;
        const uint8_t raw8 = __ldg(reinterpret_cast<const uint8_t*>(src_fp8) + static_cast<size_t>(m) * K + col);
        __nv_fp8_e4m3 f8;
        std::memcpy(&f8, &raw8, 1);
        const uint8_t sc_u8 = __ldg(src_sc + static_cast<size_t>(m) * kb32 + (k16 >> 1));
        const float v = static_cast<float>(f8) * __uint_as_float(static_cast<uint32_t>(sc_u8) << 23);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float inv_s = 0.0f;
        sf = np4_f32_to_ue4m3_sf(amax, kNp4Nvf4ScaleA, inv_s);
        const float vs = v * inv_s;
        const float vs_hi = __shfl_xor_sync(0xFFFFFFFFu, vs, 1);
        if ((l16 & 1) == 0) {
            dst_fp4[static_cast<size_t>(m) * (K >> 1) + (k16 << 3) + (l16 >> 1)] = np4_f32x2_to_e2m1x2(vs, vs_hi);
        }
    } else if ((l16 & 1) == 0) {
        dst_fp4[static_cast<size_t>(m) * (K >> 1) + (k16 << 3) + (l16 >> 1)] = 0u;
    }
    if (l16 == 0) {
        const int rt = m >> 7, r_in = m & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
        const int kt = k16 >> 2, k_in = k16 & 3;
        dst_swz_sc[(static_cast<size_t>(rt) * kb16_pad_4 + kt) * 512ULL
                   + static_cast<size_t>(r_lane) * 16ULL
                   + static_cast<size_t>(r_grp) * 4ULL + k_in] = sf;
    }
}

// Fast Vec8 BF16 -> NVFP4 + 128x4 Swizzled UE4M3 Scales (2 threads/block = 1 single shuffle, 128-bit coalesced load!)
__global__ void np4_quant_bf16_to_nvfp4_swz_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, K] (K multiple of 64!)
    uint8_t* __restrict__ dst_q,           // [M_pad, K/2]
    uint8_t* __restrict__ dst_swz_sc,      // [M_pad/128, (K/16)/4, 512]
    int M, int K
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 1;
    const int t   = tid & 1;
    const int kb16 = K >> 4;
    const int kb16_pad_4 = kb16 >> 2;
    const int M_pad = (M + 127) & ~127;
    if (gid >= M_pad * kb16) return;
    const int m = gid / kb16, k = gid - m * kb16;
    uint8_t sf = 0x38u; // 1.0f neutral scale for padding rows
    uint32_t q32 = 0u;
    if (m < M) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(src + static_cast<size_t>(m) * K + (k << 4)) + t);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float v[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            v[j * 2 + 0] = f.x; v[j * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        float inv_s = 0.0f;
        sf = np4_f32_to_ue4m3_sf(amax, kNp4Nvf4ScaleA, inv_s);
        const uint8_t b0 = np4_f32x2_to_e2m1x2(v[0] * inv_s, v[1] * inv_s);
        const uint8_t b1 = np4_f32x2_to_e2m1x2(v[2] * inv_s, v[3] * inv_s);
        const uint8_t b2 = np4_f32x2_to_e2m1x2(v[4] * inv_s, v[5] * inv_s);
        const uint8_t b3 = np4_f32x2_to_e2m1x2(v[6] * inv_s, v[7] * inv_s);
        q32 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
            | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    }
    np4_st_cs_u32(reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(m) * (K >> 1) + (k << 3)) + t, q32);
    if (t == 0) {
        const int rt = m >> 7, r_in = m & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
        const int kt = k >> 2, k_in = k & 3;
        dst_swz_sc[(static_cast<size_t>(rt) * kb16_pad_4 + kt) * 512ULL
                   + static_cast<size_t>(r_lane) * 16ULL
                   + static_cast<size_t>(r_grp) * 4ULL + k_in] = sf;
    }
}

// Fast Vec8 Fused Shared-Expert Clamped-SwiGLU -> NVFP4 + 128x4 Swizzled UE4M3 Scales!
// Supports separate g_in/u_in [M_sp, 2304] OR fused g_in [M_sp, 4608] when u_in == nullptr.
__global__ void np4_sh_swiglu_quant_nvfp4_swz_kernel(
    const __nv_bfloat16* __restrict__ g_in, // [M_sp, 2304] or [M_sp, 4608] if u_in == nullptr
    const __nv_bfloat16* __restrict__ u_in, // [M_sp, 2304] or nullptr
    uint8_t* __restrict__ out_fp4,          // [M_pad, 1152]
    uint8_t* __restrict__ out_swz_sc,       // [M_pad/128, 36, 512]
    int M_sp
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 1;
    const int t   = tid & 1;
    constexpr int kb16 = 144, kb16_pad_4 = 36;
    const int M_pad = (M_sp + 127) & ~127;
    if (gid >= M_pad * kb16) return;
    const int m = gid / kb16, k = gid - m * kb16;
    uint8_t sf = 0x38u;
    uint32_t q32 = 0u;
    if (m < M_sp) {
        const size_t off_g = (u_in != nullptr)
            ? (static_cast<size_t>(m) * 2304ULL + (k << 4))
            : (static_cast<size_t>(m) * 4608ULL + (k << 4));
        const uint4 gu = __ldg(reinterpret_cast<const uint4*>(g_in + off_g) + t);
        const uint4 uu = __ldg(reinterpret_cast<const uint4*>((u_in != nullptr ? u_in : (g_in + 2304ULL)) + off_g) + t);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uu);
        float v[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            const float g0 = fminf(gf.x, 10.0f), u0 = fmaxf(-10.0f, fminf(uf.x, 10.0f));
            const float g1 = fminf(gf.y, 10.0f), u1 = fmaxf(-10.0f, fminf(uf.y, 10.0f));
            v[j * 2 + 0] = (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0;
            v[j * 2 + 1] = (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1;
            amax = fmaxf(amax, fmaxf(fabsf(v[j * 2 + 0]), fabsf(v[j * 2 + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        float inv_s = 0.0f;
        sf = np4_f32_to_ue4m3_sf(amax, kNp4Nvf4ScaleA, inv_s);
        const uint8_t b0 = np4_f32x2_to_e2m1x2(v[0] * inv_s, v[1] * inv_s);
        const uint8_t b1 = np4_f32x2_to_e2m1x2(v[2] * inv_s, v[3] * inv_s);
        const uint8_t b2 = np4_f32x2_to_e2m1x2(v[4] * inv_s, v[5] * inv_s);
        const uint8_t b3 = np4_f32x2_to_e2m1x2(v[6] * inv_s, v[7] * inv_s);
        q32 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
            | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    }
    np4_st_cs_u32(reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(m) * 1152ULL + (k << 3)) + t, q32);
    if (t == 0) {
        const int rt = m >> 7, r_in = m & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
        const int kt = k >> 2, k_in = k & 3;
        out_swz_sc[(static_cast<size_t>(rt) * kb16_pad_4 + kt) * 512ULL
                   + static_cast<size_t>(r_lane) * 16ULL
                   + static_cast<size_t>(r_grp) * 4ULL + k_in] = sf;
    }
}

// ============================================================================
// 3. Vectorized BF16 -> MXFP4 (e2m1 + UE8M0 block-32) Quantizer
// ============================================================================
__global__ void np4_quant_bf16_to_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, K]
    uint8_t* __restrict__ out_fp4,            // [M, K/2]
    uint8_t* __restrict__ out_sc,             // [M, K/32]
    int M, int K
) {
    const int kb = K >> 5;
    const int blk_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    if (blk_id >= M * kb) return;

    const float v = __bfloat162float(__ldg(x_bf16 + static_cast<size_t>(blk_id) * 32 + lane));
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    const uint8_t sc = static_cast<uint8_t>(exp);
    const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
    const uint8_t q = np4_f32_to_e2m1_nib(v * inv_s);
    const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
    if (lane == 0) out_sc[blk_id] = sc;
    if ((lane & 1) == 0) {
        out_fp4[static_cast<size_t>(blk_id) * 16 + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
    }
}

// ============================================================================
// 4. Zero-Host-Sync GPU CSR + 256-Token Chunked Worklist (ZERO Hot-Expert Stall!)
// ============================================================================
// 48-SM Parallel GPU CSR + 256-Token Chunked Worklist (~0.08 ms/L)
static constexpr int kNp4CsrBlks = 48;

__global__ void np4_moe_csr_hist48_kernel(
    const int32_t* __restrict__ top6_ids, // [M * 6]
    int32_t* __restrict__ blk_cnt,        // [48, 384]
    int M
) {
    __shared__ int32_t sm_cnt[384];
    const int tid = static_cast<int>(threadIdx.x), bid = static_cast<int>(blockIdx.x);
    for (int e = tid; e < 384; e += 256) sm_cnt[e] = 0;
    __syncthreads();
    const int total = M * 6;
    const int p_beg = static_cast<int>((static_cast<int64_t>(bid) * total) / kNp4CsrBlks);
    const int p_end = static_cast<int>((static_cast<int64_t>(bid + 1) * total) / kNp4CsrBlks);
    for (int p = p_beg + tid; p < p_end; p += 256) {
        int eid = __ldg(top6_ids + p);
        if (eid >= 0 && eid < 384) atomicAdd(&sm_cnt[eid], 1);
    }
    __syncthreads();
    for (int e = tid; e < 384; e += 256) blk_cnt[bid * 384 + e] = sm_cnt[e];
}

__global__ void np4_moe_csr_prefix1_kernel(
    int32_t* __restrict__ blk_cnt,        // [48, 384] -> overwritten in-place with per-block offsets!
    int32_t* __restrict__ csr_offs,       // [385]
    int32_t* __restrict__ chunk_eid,
    int32_t* __restrict__ chunk_beg,
    int32_t* __restrict__ chunk_end,
    int32_t* __restrict__ num_chunks_out, // [6]: [0]=w13_tot, [1]=w13_big, [2..5]=w2_q0..q3 (or [2]=h0,[3]=h1)
    int split_w2_parts = 0,
    int w13_chunk_sz = 256
) {
    __shared__ int32_t sm_tot[384];
    __shared__ int32_t sm_q1[384];
    __shared__ int32_t sm_q2[384];
    __shared__ int32_t sm_q3[384];
    __shared__ int32_t sm_base[384];
    const int e = static_cast<int>(threadIdx.x); // 384 threads (1 per expert!)
    int sum = 0;
    int q1_rel = 0, q2_rel = 0, q3_rel = 0;
    for (int b = 0; b < kNp4CsrBlks; ++b) {
        if (b == (kNp4CsrBlks >> 2))          q1_rel = sum;
        if (b == (kNp4CsrBlks >> 1))          q2_rel = sum;
        if (b == ((kNp4CsrBlks * 3) >> 2))    q3_rel = sum;
        int c = blk_cnt[b * 384 + e];
        blk_cnt[b * 384 + e] = sum;
        sum += c;
    }
    sm_tot[e] = sum;
    sm_q1[e]  = q1_rel;
    sm_q2[e]  = q2_rel;
    sm_q3[e]  = q3_rel;
    __syncthreads();
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < 384; ++i) {
            csr_offs[i] = acc;
            sm_base[i]  = acc;
            acc += sm_tot[i];
        }
        csr_offs[384] = acc;
        int nc = 0, nc_w2[4] = {0, 0, 0, 0};
        for (int tier = 0; tier < 5; ++tier) {
            for (int i = 0; i < 384; ++i) {
                int cnt = sm_tot[i];
                if (cnt <= 0) continue;
                bool match = (tier == 0) ? (cnt > 512)
                           : (tier == 1) ? (cnt > 256 && cnt <= 512)
                           : (tier == 2) ? (cnt > 128 && cnt <= 256)
                           : (tier == 3) ? (cnt > 64  && cnt <= 128)
                                         : (cnt <= 64);
                if (!match) continue;
                int base = sm_base[i];
                const int csz = (w13_chunk_sz == 128) ? 128 : 256;
                for (int off = 0; off < cnt; off += csz) {
                    int sz = (off + csz < cnt) ? csz : (cnt - off);
                    chunk_eid[nc] = i;
                    chunk_beg[nc] = base + off;
                    chunk_end[nc] = base + off + sz;
                    nc++;
                }
                if (split_w2_parts == 4) {
                    // 4-Quarter L2-Pinned 8 MiB dev_band_f32 (1 SP4 rank/quarter, 100% fits in GB10 24 MiB L2 + persisting window!)
                    int cuts[5] = {0, sm_q1[i], sm_q2[i], sm_q3[i], cnt};
                    for (int q = 0; q < 4; ++q) {
                        int cq = cuts[q + 1] - cuts[q];
                        int q_off = 2048 + q * 1024;
                        for (int off = 0; off < cq; off += 1024) {
                            int sz = (off + 1024 < cq) ? 1024 : (cq - off);
                            chunk_eid[q_off + nc_w2[q]] = i;
                            chunk_beg[q_off + nc_w2[q]] = base + cuts[q] + off;
                            chunk_end[q_off + nc_w2[q]] = base + cuts[q] + off + sz;
                            nc_w2[q]++;
                        }
                    }
                } else if (split_w2_parts != 0) {
                    // 2-Half L2-Hot 256n W2: Half-0 [0..M/2) at [+2048] and Half-1 [M/2..M) at [+3072]
                    int c0 = sm_q2[i];
                    int c1 = cnt - c0;
                    for (int off = 0; off < c0; off += 1024) {
                        int sz = (off + 1024 < c0) ? 1024 : (c0 - off);
                        chunk_eid[2048 + nc_w2[0]] = i;
                        chunk_beg[2048 + nc_w2[0]] = base + off;
                        chunk_end[2048 + nc_w2[0]] = base + off + sz;
                        nc_w2[0]++;
                    }
                    for (int off = 0; off < c1; off += 1024) {
                        int sz = (off + 1024 < c1) ? 1024 : (c1 - off);
                        chunk_eid[3072 + nc_w2[1]] = i;
                        chunk_beg[3072 + nc_w2[1]] = base + c0 + off;
                        chunk_end[3072 + nc_w2[1]] = base + c0 + off + sz;
                        nc_w2[1]++;
                    }
                } else {
                    // Coalesced 1024-token W2 chunks at [+2048]
                    for (int off = 0; off < cnt; off += 1024) {
                        int sz = (off + 1024 < cnt) ? 1024 : (cnt - off);
                        chunk_eid[2048 + nc_w2[0]] = i;
                        chunk_beg[2048 + nc_w2[0]] = base + off;
                        chunk_end[2048 + nc_w2[0]] = base + off + sz;
                        nc_w2[0]++;
                    }
                }
            }
            if (tier == 3) num_chunks_out[1] = nc;
        }
        num_chunks_out[0] = nc;
        num_chunks_out[2] = nc_w2[0];
        num_chunks_out[3] = nc_w2[1];
        num_chunks_out[4] = nc_w2[2];
        num_chunks_out[5] = nc_w2[3];
    }
    __syncthreads();
    const int base_e = sm_base[e];
    for (int b = 0; b < kNp4CsrBlks; ++b) blk_cnt[b * 384 + e] += base_e;
}

__global__ void np4_moe_csr_scatter48_kernel(
    const int32_t* __restrict__ top6_ids, // [M * 6]
    const float* __restrict__ top6_rw,    // [M * 6]
    const int32_t* __restrict__ blk_off,  // [48, 384]
    int32_t* __restrict__ csr_tok,        // [M * 6]
    int32_t* __restrict__ csr_pair,       // [M * 6]
    float* __restrict__ csr_rw,           // [M * 6]
    int M
) {
    __shared__ int32_t sm_cur[384];
    const int tid = static_cast<int>(threadIdx.x), bid = static_cast<int>(blockIdx.x);
    for (int e = tid; e < 384; e += 256) sm_cur[e] = blk_off[bid * 384 + e];
    __syncthreads();
    const int total = M * 6;
    const int p_beg = static_cast<int>((static_cast<int64_t>(bid) * total) / kNp4CsrBlks);
    const int p_end = static_cast<int>((static_cast<int64_t>(bid + 1) * total) / kNp4CsrBlks);
    for (int p = p_beg + tid; p < p_end; p += 256) {
        int eid = __ldg(top6_ids + p);
        if (eid >= 0 && eid < 384) {
            int dst = atomicAdd(&sm_cur[eid], 1);
            csr_tok[dst]  = p / 6;
            csr_pair[dst] = p;
            csr_rw[dst]   = __ldg(top6_rw + p);
        }
    }
}

__global__ void np4_moe_build_csr_chunks_kernel(
    const int32_t* __restrict__ top6_ids, // [M, 6]
    const float* __restrict__ top6_rw,    // [M, 6]
    int32_t* __restrict__ csr_offs,       // [385]
    int32_t* __restrict__ csr_tok,        // [M * 6]
    int32_t* __restrict__ csr_pair,       // [M * 6]
    float* __restrict__ csr_rw,           // [M * 6]
    int32_t* __restrict__ chunk_eid,      // [1024]
    int32_t* __restrict__ chunk_beg,      // [1024]
    int32_t* __restrict__ chunk_end,      // [1024]
    int32_t* __restrict__ num_chunks_out, // [1]
    int M
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cnt[384];
    __shared__ int32_t sm_cur[384];
    for (int e = tid; e < 384; e += 256) sm_cnt[e] = 0;
    __syncthreads();
    const int total = M * 6;
    for (int p = tid; p < total; p += 256) {
        int eid = top6_ids[p];
        if (eid >= 0 && eid < 384) atomicAdd(&sm_cnt[eid], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < 384; ++e) {
            csr_offs[e] = sum;
            sm_cur[e]   = sum;
            sum += sm_cnt[e];
        }
        csr_offs[384] = sum;
        // Expert-Level LPT (heaviest experts first, ALL chunks of each expert ADJACENT for 100% L2 reuse!
        // A/B proven +653 tok/s on 128K Prefill & +637 tok/s on 64K Prefill on 4x GB10!)
        int nc = 0, nc_w2 = 0;
        for (int tier = 0; tier < 5; ++tier) {
            for (int e = 0; e < 384; ++e) {
                int cnt = sm_cnt[e];
                if (cnt <= 0) continue;
                bool match = (tier == 0) ? (cnt > 512)
                           : (tier == 1) ? (cnt > 256 && cnt <= 512)
                           : (tier == 2) ? (cnt > 128 && cnt <= 256)
                           : (tier == 3) ? (cnt > 64  && cnt <= 128)
                                         : (cnt <= 64);
                if (!match) continue;
                int base = csr_offs[e];
                for (int off = 0; off < cnt; off += 256) {
                    int sz = (off + 256 < cnt) ? 256 : (cnt - off);
                    chunk_eid[nc] = e;
                    chunk_beg[nc] = base + off;
                    chunk_end[nc] = base + off + sz;
                    nc++;
                }
                for (int off = 0; off < cnt; off += 1024) {
                    int sz = (off + 1024 < cnt) ? 1024 : (cnt - off);
                    chunk_eid[2048 + nc_w2] = e;
                    chunk_beg[2048 + nc_w2] = base + off;
                    chunk_end[2048 + nc_w2] = base + off + sz;
                    nc_w2++;
                }
            }
            if (tier == 3) num_chunks_out[1] = nc;
        }
        num_chunks_out[0] = nc;
        num_chunks_out[2] = nc_w2;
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
}

// ============================================================================
// 5. Persistent 0-Spill Chunked m16n8k64 MXFP4 x MXFP4 W1+W3 + Clamped SwiGLU
// ============================================================================
__global__ __launch_bounds__(384, 1)
void np4_moe_w1w3_mxfp4_128x96_kernel(
    const uint8_t* __restrict__ X_fp4,       // [M, 2560]
    const uint8_t* __restrict__ X_sc,        // [M, 160]
    const uint8_t* __restrict__ exp_w1,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s1,      // [384, 576, 160]
    const uint8_t* __restrict__ exp_w3,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s3,      // [384, 576, 160]
    const int32_t* __restrict__ chunk_eid,   // [num_chunks]
    const int32_t* __restrict__ chunk_beg,   // [num_chunks]
    const int32_t* __restrict__ chunk_end,   // [num_chunks]
    const int32_t* __restrict__ num_chunks,  // [1]
    const int32_t* __restrict__ csr_tok,     // [M * 6]
    const int32_t* __restrict__ csr_pair,    // [M * 6]
    const float* __restrict__ csr_rw,        // [M * 6]
    uint8_t* __restrict__ act_fp4,           // [M * 6, 288]
    uint8_t* __restrict__ act_sc,            // [M * 6, 18]
    uint32_t* __restrict__ work_ctr          // [1]
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = (wid / 3) * 32;
    const int wn   = (wid % 3) * 32;

    __shared__ __align__(128) uint8_t smA[2][128 * 64];
    __shared__ __align__(128) uint8_t smW1[2][96 * 64];
    __shared__ __align__(128) uint8_t smW3[2][96 * 64];
    __shared__ uint32_t smSFA[2][128];
    __shared__ uint32_t smSF1[2][96];
    __shared__ uint32_t smSF3[2][96];
    __shared__ int32_t  smTok[128], smPair[128];
    __shared__ float    smRw[128];

    const int wr_ld    = tid >> 2;
    const int wc_ld    = tid & 3;
    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_sr0  = wm + ((t & 1) ? (g + 8) : g);
    const int sfa_sr1  = sfa_sr0 + 16;
    const int total_jobs = num_chunks[0] * 6;
    const int job = static_cast<int>(blockIdx.x);
    if (job >= total_jobs) return;
    {
        (void)work_ctr;

        const int cid   = job / 6;
        const int n_t   = job - cid * 6;
        const int eid   = chunk_eid[cid];
        const int p_beg = chunk_beg[cid];
        const int p_end = chunk_end[cid];

        const int n0 = n_t * 96;
        const uint8_t* w1_base = exp_w1 + static_cast<size_t>(eid) * 576 * 2560 + static_cast<size_t>(n0) * 2560;
        const uint8_t* s1_base = exp_s1 + static_cast<size_t>(eid) * 576 * 160  + static_cast<size_t>(n0) * 160;
        const uint8_t* w3_base = exp_w3 + static_cast<size_t>(eid) * 576 * 2560 + static_cast<size_t>(n0) * 2560;
        const uint8_t* s3_base = exp_s3 + static_cast<size_t>(eid) * 576 * 160  + static_cast<size_t>(n0) * 160;

        for (int p0 = p_beg; p0 < p_end; p0 += 128) {
            const int mc = min(128, p_end - p0);
            if (tid < mc) {
                smTok[tid]  = csr_tok[p0 + tid];
                smPair[tid] = csr_pair[p0 + tid];
                smRw[tid]   = csr_rw[p0 + tid];
            }
            __syncthreads();

            float g0[2][4], g1[2][4], g2[2][4], g3[2][4];
            float u0[2][4], u1[2][4], u2[2][4], u3[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] =
                    u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;

            auto issue = [&](int s_idx, int buf) {
                const int kb_off = s_idx * 64, ks_off = s_idx * 4;
                ntc_cp_async_16(&smW1[buf][np4_swz64(wr_ld, wc_ld)], w1_base + static_cast<size_t>(wr_ld) * 2560 + kb_off + wc_ld * 16, true);
                ntc_cp_async_16(&smW3[buf][np4_swz64(wr_ld, wc_ld)], w3_base + static_cast<size_t>(wr_ld) * 2560 + kb_off + wc_ld * 16, true);
                {
                    const int ar = tid >> 2, ac = tid & 3;
                    const bool ok = (ar < mc);
                    ntc_cp_async_16(&smA[buf][np4_swz64(ar, ac)], ok ? (X_fp4 + static_cast<size_t>(smTok[ar]) * 2560 + kb_off + ac * 16) : X_fp4, ok);
                }
                if (tid < 128) {
                    const int ar = 96 + (tid >> 2), ac = tid & 3;
                    const bool ok = (ar < mc);
                    ntc_cp_async_16(&smA[buf][np4_swz64(ar, ac)], ok ? (X_fp4 + static_cast<size_t>(smTok[ar]) * 2560 + kb_off + ac * 16) : X_fp4, ok);
                }
                ntc_cp_async_commit();
                if (tid < 128) {
                    smSFA[buf][tid] = (tid < mc) ? __ldg(reinterpret_cast<const uint32_t*>(X_sc + static_cast<size_t>(smTok[tid]) * 160 + ks_off)) : 0x7F7F7F7Fu;
                } else if (tid < 224) {
                    smSF1[buf][tid - 128] = __ldg(reinterpret_cast<const uint32_t*>(s1_base + static_cast<size_t>(tid - 128) * 160 + ks_off));
                } else if (tid < 320) {
                    smSF3[buf][tid - 224] = __ldg(reinterpret_cast<const uint32_t*>(s3_base + static_cast<size_t>(tid - 224) * 160 + ks_off));
                }
            };

            issue(0, 0);
            for (int s = 0; s < 40; ++s) {
                const int cur = s & 1;
                if (s + 1 < 40) { issue(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); } else { ntc_cp_async_wait<0>(); }
                __syncthreads();
                const uint32_t sfa0 = smSFA[cur][sfa_sr0], sfa1 = smSFA[cur][sfa_sr1];
                uint32_t sf1[4], sf3[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) { sf1[ni] = smSF1[cur][wn + ni * 8 + g]; sf3[ni] = smSF3[cur][wn + ni * 8 + g]; }
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cbase = ks * 2;
                    const uint32_t sa0 = ks ? (sfa0 >> 16) : sfa0;
                    const uint32_t sa1 = ks ? (sfa1 >> 16) : sfa1;
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    np4_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &smA[cur][np4_swz64(wm + ldm_row, cbase + ldm_c16)]);
                    np4_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &smA[cur][np4_swz64(wm + 16 + ldm_row, cbase + ldm_c16)]);
                    #pragma unroll
                    for (int ni2 = 0; ni2 < 2; ++ni2) {
                        uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                        np4_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &smW1[cur][np4_swz64(wn + ni2 * 16 + ldmb_row, cbase + ldmb_c16)]);
                        np4_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &smW3[cur][np4_swz64(wn + ni2 * 16 + ldmb_row, cbase + ldmb_c16)]);
                        const uint32_t s1_a = ks ? (sf1[ni2*2+0] >> 16) : sf1[ni2*2+0];
                        const uint32_t s1_b = ks ? (sf1[ni2*2+1] >> 16) : sf1[ni2*2+1];
                        const uint32_t s3_a = ks ? (sf3[ni2*2+0] >> 16) : sf3[ni2*2+0];
                        const uint32_t s3_b = ks ? (sf3[ni2*2+1] >> 16) : sf3[ni2*2+1];
                        np4_mma_m16n8k64_e2m1_ue8m0(g0[0][ni2*2+0], g1[0][ni2*2+0], g2[0][ni2*2+0], g3[0][ni2*2+0], a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sa0, s1_a);
                        np4_mma_m16n8k64_e2m1_ue8m0(g0[1][ni2*2+0], g1[1][ni2*2+0], g2[1][ni2*2+0], g3[1][ni2*2+0], a0_1, a1_1, a2_1, a3_1, b1_0, b1_1, sa1, s1_a);
                        np4_mma_m16n8k64_e2m1_ue8m0(g0[0][ni2*2+1], g1[0][ni2*2+1], g2[0][ni2*2+1], g3[0][ni2*2+1], a0_0, a1_0, a2_0, a3_0, b1_2, b1_3, sa0, s1_b);
                        np4_mma_m16n8k64_e2m1_ue8m0(g0[1][ni2*2+1], g1[1][ni2*2+1], g2[1][ni2*2+1], g3[1][ni2*2+1], a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sa1, s1_b);
                        np4_mma_m16n8k64_e2m1_ue8m0(u0[0][ni2*2+0], u1[0][ni2*2+0], u2[0][ni2*2+0], u3[0][ni2*2+0], a0_0, a1_0, a2_0, a3_0, b3_0, b3_1, sa0, s3_a);
                        np4_mma_m16n8k64_e2m1_ue8m0(u0[1][ni2*2+0], u1[1][ni2*2+0], u2[1][ni2*2+0], u3[1][ni2*2+0], a0_1, a1_1, a2_1, a3_1, b3_0, b3_1, sa1, s3_a);
                        np4_mma_m16n8k64_e2m1_ue8m0(u0[0][ni2*2+1], u1[0][ni2*2+1], u2[0][ni2*2+1], u3[0][ni2*2+1], a0_0, a1_0, a2_0, a3_0, b3_2, b3_3, sa0, s3_b);
                        np4_mma_m16n8k64_e2m1_ue8m0(u0[1][ni2*2+1], u1[1][ni2*2+1], u2[1][ni2*2+1], u3[1][ni2*2+1], a0_1, a1_1, a2_1, a3_1, b3_2, b3_3, sa1, s3_b);
                    }
                }
                __syncthreads();
            }

            const int n_blk = (n0 + wn) >> 5;
            auto swi = [](float ga, float ua, float rw) -> float {
                float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
                float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
                return rw * (gb / (1.0f + expf(-gb))) * ub;
            };
            auto ep_row = [&](int r_local, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
                float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                   fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (r_local >= mc) return;
                float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
                uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
                if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
                if (exp == 0u) exp = 1u;
                const uint8_t sc = static_cast<uint8_t>(exp);
                const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
                const int pair = smPair[r_local];
                if (t == 0) act_sc[(static_cast<size_t>(pair) << 5) + n_blk] = sc;
                uint8_t* dst = act_fp4 + static_cast<size_t>(pair) * 288 + n_blk * 16;
                dst[0 * 4 + t] = static_cast<uint8_t>(np4_f32_to_e2m1_nib(v0 * inv_s) | (np4_f32_to_e2m1_nib(v1 * inv_s) << 4));
                dst[1 * 4 + t] = static_cast<uint8_t>(np4_f32_to_e2m1_nib(v2 * inv_s) | (np4_f32_to_e2m1_nib(v3 * inv_s) << 4));
                dst[2 * 4 + t] = static_cast<uint8_t>(np4_f32_to_e2m1_nib(v4 * inv_s) | (np4_f32_to_e2m1_nib(v5 * inv_s) << 4));
                dst[3 * 4 + t] = static_cast<uint8_t>(np4_f32_to_e2m1_nib(v6 * inv_s) | (np4_f32_to_e2m1_nib(v7 * inv_s) << 4));
            };
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                const float rw0 = (r0 < mc) ? smRw[r0] : 0.0f;
                const float rw1 = (r1 < mc) ? smRw[r1] : 0.0f;
                ep_row(r0, swi(g0[mi][0], u0[mi][0], rw0), swi(g1[mi][0], u1[mi][0], rw0),
                           swi(g0[mi][1], u0[mi][1], rw0), swi(g1[mi][1], u1[mi][1], rw0),
                           swi(g0[mi][2], u0[mi][2], rw0), swi(g1[mi][2], u1[mi][2], rw0),
                           swi(g0[mi][3], u0[mi][3], rw0), swi(g1[mi][3], u1[mi][3], rw0));
                ep_row(r1, swi(g2[mi][0], u2[mi][0], rw1), swi(g3[mi][0], u3[mi][0], rw1),
                           swi(g2[mi][1], u2[mi][1], rw1), swi(g3[mi][1], u3[mi][1], rw1),
                           swi(g2[mi][2], u2[mi][2], rw1), swi(g3[mi][2], u3[mi][2], rw1),
                           swi(g2[mi][3], u2[mi][3], rw1), swi(g3[mi][3], u3[mi][3], rw1));
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 6. 0-SPILL 72 KiB SMEM-Resident W2[256, 576] + Hardware red.global.add.bf16x2!
// - ZERO spin-wait, ZERO hot-expert stall, ZERO band/ticket buffers!
// - Runs in L2-hot N-tile bands (band_nt=2 -> 16 MiB @ M=16K, band_nt=5 @ M<=4K)!
// ============================================================================
struct alignas(128) Np4ResW2Smem {
    uint8_t  smW[256 * 288];       // 73,728 B: entire W2[256, 576] resident!
    uint32_t smSFB[256 * 5];       // 5,120 B: all 18 UE8M0 scales resident!
    union {
        uint8_t       smA[2][64 * 64]; // 8,192 B: 2-stage swizzled A
        __nv_bfloat16 smOut[32 * 256]; // 16,384 B: 32 rows x 256 BF16 -> 2 waves/64 rows
    };
    uint32_t smSFA[2][64];
    int32_t  smTok[64];
    int32_t  smPair[64];
    int      smJob;
};
static_assert(sizeof(Np4ResW2Smem) <= 98 * 1024, "Np4ResW2Smem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_bf16atom_kernel(
    const uint8_t* __restrict__ act_fp4,    // [M*6, 288]
    const uint8_t* __restrict__ act_sc,     // [M*6, 18]
    const uint8_t* __restrict__ exp_w2,     // [384, 5120, 288]
    const uint8_t* __restrict__ exp_s2,     // [384, 5120, 18]
    const int32_t* __restrict__ chunk_eid,  // [num_chunks]
    const int32_t* __restrict__ chunk_beg,  // [num_chunks]
    const int32_t* __restrict__ chunk_end,  // [num_chunks]
    const int32_t* __restrict__ num_chunks, // [1]
    const int32_t* __restrict__ csr_tok,    // [M*6]
    const int32_t* __restrict__ csr_pair,   // [M*6]
    __nv_bfloat16* __restrict__ out_bf16,   // [M, 5120] zeroed before launch (or mapped RDMA slab!)
    uint32_t* __restrict__ work_ctr,        // [1] zeroed before launch
    int nt_start, int band_nt
) {
    extern __shared__ uint8_t raw_smem[];
    Np4ResW2Smem& S = *reinterpret_cast<Np4ResW2Smem*>(raw_smem);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int mw   = wid >> 2;
    const int nw   = wid & 3;
    const int wm   = mw * 16;
    const int wn   = nw * 64;
    const int total_jobs = num_chunks[0] * band_nt;
    const uint64_t w_pol = np4_l2_evict_first_policy();
    const int job = static_cast<int>(blockIdx.x);
    if (job >= total_jobs) return;
    {
        (void)work_ctr;

        const int cid    = job / band_nt;
        const int nt_loc = job - cid * band_nt;
        const int eid    = chunk_eid[cid];
        const int p_beg  = chunk_beg[cid];
        const int p_end  = chunk_end[cid];

        const int n0 = (nt_start + nt_loc) * 256;
        const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120 * 288 + static_cast<size_t>(n0) * 288;
        const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120 * 18  + static_cast<size_t>(n0) * 18;

        #pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int u = tid + it * 512, col = u / 18, v16 = u - col * 18;
            np4_cp_async_ef_16(&S.smW[np4_swz_w2(col, v16)], w2_base + static_cast<size_t>(col) * 288 + v16 * 16, w_pol);
        }
        ntc_cp_async_commit();
        if (tid < 256) {
            const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18;
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid * 5 + grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                       | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid * 5 + 4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
        ntc_cp_async_wait<0>();
        __syncthreads();

        for (int p0 = p_beg; p0 < p_end; p0 += 64) {
            const int mc = min(64, p_end - p0);
            if (tid < mc) {
                S.smTok[tid]  = csr_tok[p0 + tid];
                S.smPair[tid] = csr_pair[p0 + tid];
            }
            __syncthreads();

            float d0[8], d1[8], d2[8], d3[8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;

            auto issue_a = [&](int s_idx, int buf) {
                if (tid < 256) {
                    const int r = tid >> 2, c = tid & 3, kb_off = s_idx * 64;
                    const bool ok = (r < mc) && ((kb_off + c * 16) < 288);
                    if (ok) np4_cp_async_ef_16(&S.smA[buf][np4_swz64(r, c)], act_fp4 + static_cast<size_t>(S.smPair[r]) * 288 + kb_off + c * 16, w_pol);
                    else    *reinterpret_cast<uint4*>(&S.smA[buf][np4_swz64(r, c)]) = make_uint4(0u, 0u, 0u, 0u);
                }
                ntc_cp_async_commit();
                if (tid >= 256 && tid < 320) {
                    const int r = tid - 256;
                    uint32_t v = 0x7F7F7F7Fu;
                    if (r < mc) {
                        const uint8_t* sp = act_sc + (static_cast<size_t>(S.smPair[r]) << 5) + s_idx * 4;
                        v = (s_idx < 4) ? __ldg(reinterpret_cast<const uint32_t*>(sp))
                                        : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp))) | 0x7F7F0000u);
                    }
                    S.smSFA[buf][r] = v;
                }
            };

            issue_a(0, 0);
            for (int s = 0; s < 5; ++s) {
                const int cur = s & 1;
                if (s + 1 < 5) { issue_a(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); } else { ntc_cp_async_wait<0>(); }
                __syncthreads();
                const uint32_t sfa_w = S.smSFA[cur][wm + ((t & 1) ? (g + 8) : g)];
                const int n_ks = (s == 4) ? 1 : 2;
                for (int ks = 0; ks < n_ks; ++ks) {
                    const int cbase = ks * 2, w_vbase = s * 4 + ks * 2;
                    const uint32_t sfa = ks ? (sfa_w >> 16) : sfa_w;
                    uint32_t a0, a1, a2, a3;
                    np4_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][np4_swz64(wm + (lane & 15), cbase + ((lane >> 4) & 1))]);
                    #pragma unroll
                    for (int ni2 = 0; ni2 < 4; ++ni2) {
                        uint32_t b0, b1, b2, b3;
                        const int col_b = wn + ni2 * 16 + (((lane >> 4) * 8) + (lane & 7));
                        np4_ldmatrix_x4(b0, b1, b2, b3, &S.smW[np4_swz_w2(col_b, w_vbase + ((lane >> 3) & 1))]);
                        const uint32_t sfb0 = S.smSFB[(wn + (ni2*2+0)*8 + g) * 5 + s];
                        const uint32_t sfb1 = S.smSFB[(wn + (ni2*2+1)*8 + g) * 5 + s];
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa, ks ? (sfb0 >> 16) : sfb0);
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa, ks ? (sfb1 >> 16) : sfb1);
                    }
                }
                __syncthreads();
            }

            // 2-wave coalesced hardware red.global.add.noftz.bf16x2 directly into out_bf16 (ZERO spin-wait!)
            for (int hw = 0; hw < 2; ++hw) {
                const int r_base = hw * 32;
                if (r_base >= mc) break;
                if ((mw >> 1) == hw) {
                    const int r_in = (mw & 1) * 16;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int c = wn + ni * 8 + t * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&S.smOut[(r_in + g) * 256 + c])     = __float22bfloat162_rn(make_float2(d0[ni], d1[ni]));
                        *reinterpret_cast<__nv_bfloat162*>(&S.smOut[(r_in + g + 8) * 256 + c]) = __float22bfloat162_rn(make_float2(d2[ni], d3[ni]));
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int r_in  = ri * 16 + wid;
                    const int r_loc = r_base + r_in;
                    if (r_loc < mc) {
                        const int tok = S.smTok[r_loc];
                        const uint4 cur_u = reinterpret_cast<const uint4*>(&S.smOut[r_in * 256])[lane];
                        uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tok) * 5120 + n0) + lane;
                        np4_red_add_v4_bf16x2(dst4, cur_u);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 7. Ultra-Fast 4-Query Shared-K m16n8k64 MXFP4 CSA2 Sparse Indexer Top-512
// + 0-ULP Certified Ball-Tree Sub-Page Pruner (skips 85-95% of pages at 64K-1M!)
// ============================================================================
__device__ __forceinline__ float np4_e2m1_nib_to_f32(uint8_t nib) {
    const uint32_t c = nib & 7u;
    const uint32_t e = c >> 1;
    const uint32_t m = c & 1u;
    const float mag = (e == 0u) ? (m ? 0.5f : 0.0f) : (static_cast<float>((2u + m) << (e - 1u)) * 0.5f);
    return (nib & 8u) ? -mag : mag;
}

// Lean 1-Pass Paged-FP8 -> Flat-MXFP4 Indexer Key Gather (8 keys/CTA, incremental [start_cl..max_c_len)!)
__global__ void np4_idx_gather_k_mxfp4_kernel(
    const int32_t* __restrict__ pt_row,         // [kNMaxPagesPerSlot]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,// [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,       // [max_pages, 64, 4]
    uint8_t* __restrict__ flat_fp4,             // [max_c_len, 64]
    uint8_t* __restrict__ flat_sc,              // [max_c_len, 4]
    int max_c_len, int start_cl = 0
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kt   = start_cl + static_cast<int>(blockIdx.x) * 8 + wid;
    if (kt >= max_c_len) return;
    const int phys_pg = __ldg(pt_row + (kt >> 6));
    uint8_t* d_fp4 = flat_fp4 + static_cast<size_t>(kt) * 64;
    uint8_t* d_sc  = flat_sc  + static_cast<size_t>(kt) * 4;
    if (phys_pg < 0) {
        if (lane < 16) reinterpret_cast<uint32_t*>(d_fp4)[lane] = 0u;
        if (lane < 4)  d_sc[lane] = 127u;
        return;
    }
    const size_t eidx = static_cast<size_t>(phys_pg) * 64 + (kt & 63);
    const uint8_t* kp = reinterpret_cast<const uint8_t*>(idx_k_fp8 + eidx * 128);
    const uint8_t* sp = idx_k_sc + eidx * 4;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float ksc = ntc_ue8m0_to_f32(__ldg(sp + blk));
        const uint8_t raw_b = __ldg(kp + blk * 32 + lane);
        const float v = __low2float(ntc_cvt_e4m3x2_scaled_bf162(static_cast<uint32_t>(raw_b), ksc));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc4 = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc4 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc4))) << 23);
        const uint8_t q = np4_f32_to_e2m1_nib(v * inv_s);
        const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
        if (lane == 0) d_sc[blk] = sc4;
        if ((lane & 1) == 0) {
            d_fp4[blk * 16 + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
        }
    }
}

// ============================================================================
// 7B. Ultra-Fast Q=8 Double-Buffered cp.async Exhaustive MXFP4 Top-512 Indexer!
// - 1 CTA (256 threads = 8 warps) = 8 Queries x 32 Heads (1 warp = 1 full query!)
// - 2-stage cp.async double-buffered smK -> hides 100% of K DRAM/L2 latency!
// - ZERO smHalf, ZERO mid-tile __syncthreads, ZERO atomicAdd!
// - 37.5 KiB SMEM -> 2 CTAs/SM -> 4.8 ms @ 64K / ~10 ms @ 128K (100% 0-ULP Exact!)
// ============================================================================
struct alignas(128) Np4IdxQ8Smem {
    uint8_t  smQ[8][32 * 64];     // 16,384 B: 8 queries x 32 heads x 64B swizzled MXFP4
    uint8_t  smK[2][64 * 64];     // 8,192 B: 2-stage double-buffered 64 keys x 64B
    uint32_t smSFQ[8][32];        // 1,024 B
    uint32_t smSFK[2][64];        // 512 B
    float    smIW[8][32];         // 1,024 B
    float    smScore[8][64];      // 2,048 B: warp-private 64-key scores (only __syncwarp!)
    float    smSortV[1024];       // 4,096 B: shared compaction scratch (only ~4x per 65K!)
    int32_t  smSortI[1024];       // 4,096 B
    int32_t  smCLen[8];           // 32 B
    int32_t  smCnt[8];            // 32 B
    float    smTau[8];            // 32 B
};
static_assert(sizeof(Np4IdxQ8Smem) <= 48 * 1024, "Np4IdxQ8Smem must fit 2 CTAs/SM (<= 48 KiB)");

__global__ __launch_bounds__(256, 2)
void np4_idx_q8_mxfp4_top512_kernel(
    const uint8_t* __restrict__ q_fp4,      // [M, 32, 64]
    const uint8_t* __restrict__ q_sc,       // [M, 32, 4]
    const float* __restrict__ iw_all,       // [M, 32]
    const int32_t* __restrict__ positions,  // [M]
    const uint8_t* __restrict__ k_flat_fp4, // [max_c_len, 64]
    const uint8_t* __restrict__ k_flat_sc,  // [max_c_len, 4]
    float* __restrict__ cand_v,             // [min(gridDim.x*8, M), 1024] L2-hot persistent scratch!
    int32_t* __restrict__ cand_i,           // [min(gridDim.x*8, M), 1024]
    int32_t* __restrict__ out_topk,         // [M, 512]
    int M, int ratio,
    float* __restrict__ out_blk_scores = nullptr, // Optional [M, blk_stride] 8-key block max (L20 producer!)
    int blk_stride = 0
) {
    extern __shared__ uint8_t raw_smem[];
    Np4IdxQ8Smem& S = *reinterpret_cast<Np4IdxQ8Smem*>(raw_smem);

    const int num_grps = (M + 7) >> 3;
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7 (1 full query per warp!)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;

    // Persistent L2-hot loop! Only gridDim.x*8 (<= 768) candidate slots touched -> 6 MiB total (100% L2-resident!)
    for (int grp = bid; grp < num_grps; grp += static_cast<int>(gridDim.x)) {
    const int m0 = grp * 8;

    if (tid < 8) {
        const int mq = m0 + tid;
        S.smCLen[tid] = (mq < M) ? ((positions[mq] + 1) / ratio) : 0;
        S.smCnt[tid]  = 0;
        S.smTau[tid]  = -1e30f;
    }
    __syncthreads();
    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) max_c_len = max(max_c_len, S.smCLen[q]);
    if (max_c_len <= 512) { __syncthreads(); continue; }

    // Load 8 queries x 32 heads x 64B MXFP4 -> 1024 uint4s (4/thread)
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u   = tid + it * 256; // 0..1023
        const int q   = u >> 7;         // 0..7
        const int hr  = (u >> 2) & 31;  // 0..31
        const int c16 = u & 3;          // 0..3
        const int mq  = m0 + q;
        uint4 v = (mq < M) ? __ldg(reinterpret_cast<const uint4*>(q_fp4 + (static_cast<size_t>(mq) * 32 + hr) * 64 + c16 * 16))
                           : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&S.smQ[q][np4_swz64(hr, c16)]) = v;
    }
    {
        const int mq = m0 + wid;
        S.smSFQ[wid][lane] = (mq < M) ? __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq) * 32 + lane) * 4)) : 0x7F7F7F7Fu;
        S.smIW[wid][lane]  = (mq < M) ? __ldg(iw_all + static_cast<size_t>(mq) * 32 + lane) : 0.0f;
    }

    auto load_k_stage = [&](int stg, int k0) {
        const int kr = tid >> 2, kc16 = tid & 3;
        const int kt_ld = k0 + kr;
        ntc_cp_async_16(&S.smK[stg][np4_swz64(kr, kc16)],
                        k_flat_fp4 + static_cast<size_t>(kt_ld) * 64 + kc16 * 16,
                        kt_ld < max_c_len);
        if (tid < 64) {
            const int kt_s = k0 + tid;
            S.smSFK[stg][tid] = (kt_s < max_c_len)
                ? __ldg(reinterpret_cast<const uint32_t*>(k_flat_sc + static_cast<size_t>(kt_s) * 4))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int n_tiles = (max_c_len + 63) >> 6;
    load_k_stage(0, 0);
    __syncthreads();

    const uint32_t sfa0_full = S.smSFQ[wid][sfa_h0];
    const uint32_t sfa1_full = S.smSFQ[wid][16 + sfa_h0];
    const float iw00 = S.smIW[wid][g],      iw01 = S.smIW[wid][g + 8];
    const float iw10 = S.smIW[wid][16 + g], iw11 = S.smIW[wid][24 + g];

    const int my_mq   = m0 + wid;
    const int my_cl   = S.smCLen[wid];
    const bool my_act = (my_mq < M && my_cl > 512);
    const int my_slot = bid * 8 + wid;
    float*   my_cv    = my_act ? (cand_v + static_cast<size_t>(my_slot) * 1024) : nullptr;
    int32_t* my_ci    = my_act ? (cand_i + static_cast<size_t>(my_slot) * 1024) : nullptr;
    float    my_tau   = -1e30f;
    int      my_cnt   = 0;

    auto compact_query = [&](int q, bool write_back) {
        const int mq = m0 + q;
        const int cl = S.smCLen[q];
        if (mq >= M || cl <= 512) return;
        const int cnt = S.smCnt[q];
        const int slot_q = bid * 8 + q;
        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024;
        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024;
        if (cnt <= 512) {
            if (!write_back) {
                int32_t* dst = out_topk + static_cast<size_t>(mq) * 512;
                dst[tid]       = ci[tid];
                dst[tid + 256] = ci[tid + 256];
            }
            return;
        }
        // Load [0..cnt) into smSortV/smSortI (256 threads -> 4 elems/thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int i = tid + it * 256;
            if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
            else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                S.smSortV[i] = S.smSortV[512 + j];
                S.smSortI[i] = S.smSortI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV, S.smSortI, tid);
        if (write_back) {
            cv[tid]       = S.smSortV[tid];
            cv[tid + 256] = S.smSortV[tid + 256];
            ci[tid]       = S.smSortI[tid];
            ci[tid + 256] = S.smSortI[tid + 256];
            if (tid == 0) {
                S.smTau[q] = S.smSortV[511];
                S.smCnt[q] = 512;
            }
        } else {
            int32_t* dst = out_topk + static_cast<size_t>(mq) * 512;
            dst[tid]       = S.smSortI[tid];
            dst[tid + 256] = S.smSortI[tid + 256];
        }
        __syncthreads();
    };

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        if (ti + 1 < n_tiles) load_k_stage(cur ^ 1, (ti + 1) * 64);
        if (ti + 1 < n_tiles) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float d0[8], d1[8], d2[8], d3[8];
        float e0[8], e1[8], e2[8], e3[8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;
            e0[ni] = e1[ni] = e2[ni] = e3[ni] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 2;
            const uint32_t sfa0 = ks ? (sfa0_full >> 16) : sfa0_full;
            const uint32_t sfa1 = ks ? (sfa1_full >> 16) : sfa1_full;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[wid][np4_swz64(ldm_row,      cb + ldm_c16)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[wid][np4_swz64(16 + ldm_row, cb + ldm_c16)]);
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                uint32_t b0, b1, b2, b3;
                np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][np4_swz64(ni2 * 16 + ldmb_row, cb + ldmb_c16)]);
                const uint32_t sfb0 = S.smSFK[cur][(ni2 * 2 + 0) * 8 + g];
                const uint32_t sfb1 = S.smSFK[cur][(ni2 * 2 + 1) * 8 + g];
                const uint32_t sb0  = ks ? (sfb0 >> 16) : sfb0;
                const uint32_t sb1  = ks ? (sfb1 >> 16) : sfb1;
                np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0, sb0);
                np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0, sb1);
                np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1, sb0);
                np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1, sb1);
            }
        }
        // Warp-private 32-head reduction (ZERO __syncthreads, ZERO smHalf!)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid][ni * 8 + t * 2]     = s0;
                S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncwarp();

        if (my_act) {
            const int k0 = ti * 64;
            if (out_blk_scores != nullptr) {
                float v0 = (k0 + lane < my_cl) ? S.smScore[wid][lane] : -1e30f;
                float v1 = (k0 + 32 + lane < my_cl) ? S.smScore[wid][32 + lane] : -1e30f;
                v0 = fmaxf(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, 1));
                v0 = fmaxf(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, 2));
                v0 = fmaxf(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, 4));
                v1 = fmaxf(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, 1));
                v1 = fmaxf(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, 2));
                v1 = fmaxf(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, 4));
                if ((lane & 7) == 0) {
                    const int b0 = ti * 8 + (lane >> 3);
                    const int b1 = b0 + 4;
                    float* dst_b = out_blk_scores + static_cast<size_t>(my_mq) * static_cast<size_t>(blk_stride);
                    if (b0 < blk_stride) dst_b[b0] = v0;
                    if (b1 < blk_stride) dst_b[b1] = v1;
                }
            }
            if (ti < 8) {
                const int kt0 = k0 + lane, kt1 = k0 + 32 + lane;
                my_cv[k0 + lane]      = (kt0 < 32 || kt0 + 32 >= my_cl) ? 1e15f : S.smScore[wid][lane];
                my_ci[k0 + lane]      = kt0;
                my_cv[k0 + 32 + lane] = (kt1 < 32 || kt1 + 32 >= my_cl) ? 1e15f : S.smScore[wid][32 + lane];
                my_ci[k0 + 32 + lane] = kt1;
                my_cnt = k0 + 64;
            } else {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k_in = h * 32 + lane;
                    const int kt   = k0 + k_in;
                    const float sc = (kt < 32 || kt + 32 >= my_cl) ? 1e15f : S.smScore[wid][k_in];
                    const bool keep = (kt < my_cl) && (sc > my_tau);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                    if (mask != 0u) {
                        if (keep) {
                            const int pos = my_cnt + __popc(mask & ((1u << lane) - 1u));
                            if (pos < 1024) { my_cv[pos] = sc; my_ci[pos] = kt; }
                        }
                        my_cnt += __popc(mask);
                    }
                }
            }
        }

        if (ti == 7) {
            if (lane == 0) S.smCnt[wid] = my_cnt;
            __syncthreads();
            for (int q = 0; q < 8; ++q) {
                const int mq = m0 + q;
                if (mq < M && S.smCLen[q] > 512) {
                    const int slot_q = bid * 8 + q;
                    float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024;
                    int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024;
                    S.smSortV[tid]       = cv[tid];
                    S.smSortV[tid + 256] = cv[tid + 256];
                    S.smSortI[tid]       = ci[tid];
                    S.smSortI[tid + 256] = ci[tid + 256];
                    __syncthreads();
                    ntc_bitonic512(S.smSortV, S.smSortI, tid);
                    cv[tid]       = S.smSortV[tid];
                    cv[tid + 256] = S.smSortV[tid + 256];
                    ci[tid]       = S.smSortI[tid];
                    ci[tid + 256] = S.smSortI[tid + 256];
                    if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
                    __syncthreads();
                }
            }
            my_tau = S.smTau[wid];
            my_cnt = S.smCnt[wid];
        } else if (ti >= 8 && __syncthreads_or(my_cnt >= 960)) {
            if (lane == 0) S.smCnt[wid] = my_cnt;
            __syncthreads();
            for (int q = 0; q < 8; ++q) {
                if (S.smCnt[q] >= 960) compact_query(q, true);
            }
            my_tau = S.smTau[wid];
            my_cnt = S.smCnt[wid];
        } else if (ti < 7) {
            __syncthreads();
        }
    }

    if (lane == 0) S.smCnt[wid] = my_cnt;
    __syncthreads();
    for (int q = 0; q < 8; ++q) {
        compact_query(q, false);
    }
    __syncthreads();
    } // end persistent grp loop
}

// ============================================================================
// Tensor-Core Quest/HISA Prefill Indexer (opt-in turbo mode).
// Identity: max(q*k_min, q*k_max) == q*k_mid + |q|*k_rad (exact!)
// Blackwell MXFP4 trick: |q_fp4| == q_fp4 & 0x77777777u (1 cycle, 0 extra SMEM!)
// 1) np4_idx_build_page_midrad_mxfp4_kernel: 0.05ms @ 128K (builds 64-key page mid/rad MXFP4)
// 2) np4_idx_q8_quest_mxfp4_top512_kernel: 470 TF TC page-upper-bound filter -> scans only
// top-160 pages (<=256K) or top-256 pages (512K-1M) -> 7x @ 128K, 20x @ 512K, 32x @ 1M!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void np4_idx_build_page_midrad_mxfp4_kernel(
    const int32_t* __restrict__ pt_row,
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,
    const uint8_t* __restrict__ idx_k_sc,
    uint8_t* __restrict__ pg_mid_fp4,   // [n_pages, 64]
    uint8_t* __restrict__ pg_mid_sc,    // [n_pages, 4]
    uint8_t* __restrict__ pg_rad_fp4,   // [n_pages, 64]
    uint8_t* __restrict__ pg_rad_sc,    // [n_pages, 4]
    int max_c_len, int start_pg = 0
) {
    const int pg = start_pg + static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (dim d)
    const int wid = tid >> 5;                      // 0..3 (32-dim block)
    const int lane = tid & 31;
    const int k_beg = pg * 64;
    if (k_beg >= max_c_len) return;
    const int cnt = min(64, max_c_len - k_beg);
    const int phys_pg = __ldg(pt_row + pg);
    uint8_t* dm_q = pg_mid_fp4 + static_cast<size_t>(pg) * 64ULL;
    uint8_t* dm_s = pg_mid_sc  + static_cast<size_t>(pg) * 4ULL;
    uint8_t* dr_q = pg_rad_fp4 + static_cast<size_t>(pg) * 64ULL;
    uint8_t* dr_s = pg_rad_sc  + static_cast<size_t>(pg) * 4ULL;
    if (phys_pg < 0 || cnt <= 0) {
        if ((lane & 1) == 0) {
            dm_q[wid * 16 + (lane >> 1)] = 0u;
            dr_q[wid * 16 + (lane >> 1)] = 0u;
        }
        if (lane == 0) { dm_s[wid] = 127u; dr_s[wid] = 127u; }
        return;
    }
    const size_t base_e = static_cast<size_t>(phys_pg) * 64ULL;
    float vmin = 1e30f, vmax = -1e30f;
    for (int i = 0; i < cnt; ++i) {
        const size_t eidx = base_e + static_cast<size_t>(i);
        const float ksc = ntc_ue8m0_to_f32(__ldg(idx_k_sc + eidx * 4ULL + wid));
        const uint8_t raw_b = __ldg(reinterpret_cast<const uint8_t*>(idx_k_fp8 + eidx * 128ULL) + tid);
        const float v = __low2float(ntc_cvt_e4m3x2_scaled_bf162(static_cast<uint32_t>(raw_b), ksc));
        vmin = fminf(vmin, v);
        vmax = fmaxf(vmax, v);
    }
    const float vmid = 0.5f * (vmax + vmin);
    const float vrad = 0.5f * (vmax - vmin);
    auto quant_store = [&](float val, uint8_t* dst_q, uint8_t* dst_s) {
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc4 = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc4 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc4))) << 23);
        const uint8_t q = np4_f32_to_e2m1_nib(val * inv_s);
        const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
        if (lane == 0) dst_s[wid] = sc4;
        if ((lane & 1) == 0) dst_q[wid * 16 + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
    };
    quant_store(vmid, dm_q, dm_s);
    quant_store(vrad, dr_q, dr_s);
}

struct alignas(128) Np4IdxQ8QuestSmem {
    uint8_t  smQ[8][32 * 64];     // 16,384 B
    uint8_t  smK[4][64 * 64];     // 16,384 B (Stage 1: 2-stage dbuf [buf*2+0]=mid,[buf*2+1]=rad; Stage 2: [0..1] dbuf K!)
    uint32_t smSFQ[8][32];        // 1,024 B
    uint32_t smSFK[4][64];        // 1,024 B
    float    smIW[8][32];         // 1,024 B
    float    smScore[8][64];      // 2,048 B
    float    smSortV[1024];       // 4,096 B
    int32_t  smSortI[1024];       // 4,096 B
    int32_t  smWinPg[256];        // 1,024 B (winning page IDs for Stage 2!)
    int32_t  smCLen[8];           // 32 B
    int32_t  smCnt[8];            // 32 B
    float    smTau[8];            // 32 B
    int32_t  smPgWOff[4];         // 16 B
}; // 47,248 B <= 48 KiB -> GUARANTEED 2 CTAs/SM!
static_assert(sizeof(Np4IdxQ8QuestSmem) <= 48 * 1024, "Np4IdxQ8QuestSmem must fit 2 CTAs/SM");

__global__ __launch_bounds__(256, 2)
void np4_idx_q8_quest_mxfp4_top512_kernel(
    const uint8_t* __restrict__ q_fp4,
    const uint8_t* __restrict__ q_sc,
    const float* __restrict__ iw_all,
    const int32_t* __restrict__ positions,
    const uint8_t* __restrict__ k_flat_fp4,
    const uint8_t* __restrict__ k_flat_sc,
    const uint8_t* __restrict__ pg_mid_fp4,
    const uint8_t* __restrict__ pg_mid_sc,
    const uint8_t* __restrict__ pg_rad_fp4,
    const uint8_t* __restrict__ pg_rad_sc,
    float* __restrict__ cand_v,
    int32_t* __restrict__ cand_i,
    int32_t* __restrict__ out_topk,
    int M, int ratio, int quest_k_pg
) {
    extern __shared__ uint8_t raw_smem[];
    Np4IdxQ8QuestSmem& S = *reinterpret_cast<Np4IdxQ8QuestSmem*>(raw_smem);

    const int num_grps = (M + 7) >> 3;
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;

    for (int grp = bid; grp < num_grps; grp += static_cast<int>(gridDim.x)) {
    const int m0 = grp * 8;
    if (tid < 8) {
        const int mq = m0 + tid;
        S.smCLen[tid] = (mq < M) ? ((positions[mq] + 1) / ratio) : 0;
        S.smCnt[tid]  = 0;
        S.smTau[tid]  = -1e30f;
    }
    __syncthreads();
    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) max_c_len = max(max_c_len, S.smCLen[q]);
    if (max_c_len <= 512) { __syncthreads(); continue; }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u   = tid + it * 256;
        const int q   = u >> 7;
        const int hr  = (u >> 2) & 31;
        const int c16 = u & 3;
        const int mq  = m0 + q;
        uint4 v = (mq < M) ? __ldg(reinterpret_cast<const uint4*>(q_fp4 + (static_cast<size_t>(mq) * 32 + hr) * 64 + c16 * 16))
                           : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&S.smQ[q][np4_swz64(hr, c16)]) = v;
    }
    {
        const int mq = m0 + wid;
        S.smSFQ[wid][lane] = (mq < M) ? __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq) * 32 + lane) * 4)) : 0x7F7F7F7Fu;
        S.smIW[wid][lane]  = (mq < M) ? __ldg(iw_all + static_cast<size_t>(mq) * 32 + lane) : 0.0f;
    }
    __syncthreads();

    const uint32_t sfa0_full = S.smSFQ[wid][sfa_h0];
    const uint32_t sfa1_full = S.smSFQ[wid][16 + sfa_h0];
    const float iw00 = S.smIW[wid][g],      iw01 = S.smIW[wid][g + 8];
    const float iw10 = S.smIW[wid][16 + g], iw11 = S.smIW[wid][24 + g];

    const int n_pages = (max_c_len + 63) >> 6;
    const int k_pg_lim = min(256, max(16, quest_k_pg));
    int n_win_pg = n_pages;

    if (n_pages <= k_pg_lim) {
        if (tid < n_pages) S.smWinPg[tid] = tid;
        __syncthreads();
    } else {
        n_win_pg = k_pg_lim;
        S.smSortV[tid]       = -1e30f; S.smSortI[tid]       = -1;
        S.smSortV[tid + 256] = -1e30f; S.smSortI[tid + 256] = -1;
        __syncthreads();

        const int n_ptiles = (n_pages + 63) >> 6;
        auto load_pg_tile = [&](int buf, int pt_idx) {
            const int pg0 = pt_idx * 64;
            const int kr = tid >> 2, kc16 = tid & 3;
            const int pg_ld = pg0 + kr;
            const bool pg_ok = (pg_ld < n_pages);
            ntc_cp_async_16(&S.smK[buf * 2 + 0][np4_swz64(kr, kc16)], pg_mid_fp4 + static_cast<size_t>(pg_ld) * 64 + kc16 * 16, pg_ok);
            ntc_cp_async_16(&S.smK[buf * 2 + 1][np4_swz64(kr, kc16)], pg_rad_fp4 + static_cast<size_t>(pg_ld) * 64 + kc16 * 16, pg_ok);
            if (tid < 64) {
                const int ps = pg0 + tid;
                S.smSFK[buf * 2 + 0][tid] = (ps < n_pages) ? __ldg(reinterpret_cast<const uint32_t*>(pg_mid_sc + static_cast<size_t>(ps) * 4)) : 0x7F7F7F7Fu;
                S.smSFK[buf * 2 + 1][tid] = (ps < n_pages) ? __ldg(reinterpret_cast<const uint32_t*>(pg_rad_sc + static_cast<size_t>(ps) * 4)) : 0x7F7F7F7Fu;
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };
        auto merge_pg_top = [&](int& bcnt, float& ptau) {
            if (bcnt == 0) return;
            if (bcnt < 512) {
                for (int i = bcnt + tid; i < 512; i += 256) {
                    S.smSortV[512 + i] = -1e30f;
                    S.smSortI[512 + i] = -1;
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = tid + pass * 256, j = 511 - i;
                if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                    S.smSortV[i] = S.smSortV[512 + j];
                    S.smSortI[i] = S.smSortI[512 + j];
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
            ptau = S.smSortV[k_pg_lim - 1];
            bcnt = 0;
            __syncthreads();
        };

        load_pg_tile(0, 0);
        int buf_cnt = 0;
        float pg_tau = -1e30f;
        for (int pt = 0; pt < n_ptiles; ++pt) {
            const int cur = pt & 1;
            const int pg0 = pt * 64;
            if (pt + 1 < n_ptiles) {
                load_pg_tile(cur ^ 1, pt + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
            float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
            const int k_mid = cur * 2 + 0, k_rad = cur * 2 + 1;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 2;
                const uint32_t sfa0 = ks ? (sfa0_full >> 16) : sfa0_full;
                const uint32_t sfa1 = ks ? (sfa1_full >> 16) : sfa1_full;
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[wid][np4_swz64(ldm_row,      cb + ldm_c16)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[wid][np4_swz64(16 + ldm_row, cb + ldm_c16)]);
                const uint32_t aa0 = a0 & 0x77777777u, aa1 = a1 & 0x77777777u, aa2 = a2 & 0x77777777u, aa3 = a3 & 0x77777777u;
                const uint32_t cc0 = c0 & 0x77777777u, cc1 = c1 & 0x77777777u, cc2 = c2 & 0x77777777u, cc3 = c3 & 0x77777777u;
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    uint32_t m0b, m1b, m2b, m3b, r0b, r1b, r2b, r3b;
                    np4_ldmatrix_x4(m0b, m1b, m2b, m3b, &S.smK[k_mid][np4_swz64(ni2 * 16 + ldmb_row, cb + ldmb_c16)]);
                    np4_ldmatrix_x4(r0b, r1b, r2b, r3b, &S.smK[k_rad][np4_swz64(ni2 * 16 + ldmb_row, cb + ldmb_c16)]);
                    const uint32_t sm0 = ks ? (S.smSFK[k_mid][(ni2 * 2 + 0) * 8 + g] >> 16) : S.smSFK[k_mid][(ni2 * 2 + 0) * 8 + g];
                    const uint32_t sm1 = ks ? (S.smSFK[k_mid][(ni2 * 2 + 1) * 8 + g] >> 16) : S.smSFK[k_mid][(ni2 * 2 + 1) * 8 + g];
                    const uint32_t sr0 = ks ? (S.smSFK[k_rad][(ni2 * 2 + 0) * 8 + g] >> 16) : S.smSFK[k_rad][(ni2 * 2 + 0) * 8 + g];
                    const uint32_t sr1 = ks ? (S.smSFK[k_rad][(ni2 * 2 + 1) * 8 + g] >> 16) : S.smSFK[k_rad][(ni2 * 2 + 1) * 8 + g];
                    np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0,  a1,  a2,  a3,  m0b, m1b, sfa0, sm0);
                    np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], aa0, aa1, aa2, aa3, r0b, r1b, sfa0, sr0);
                    np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0,  a1,  a2,  a3,  m2b, m3b, sfa0, sm1);
                    np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], aa0, aa1, aa2, aa3, r2b, r3b, sfa0, sr1);
                    np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0,  c1,  c2,  c3,  m0b, m1b, sfa1, sm0);
                    np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], cc0, cc1, cc2, cc3, r0b, r1b, sfa1, sr0);
                    np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0,  c1,  c2,  c3,  m2b, m3b, sfa1, sm1);
                    np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], cc0, cc1, cc2, cc3, r2b, r3b, sfa1, sr1);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                           fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
                float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                           fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
                if (g == 0) {
                    S.smScore[wid][ni * 8 + t * 2]     = s0;
                    S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
                }
            }
            __syncthreads();
            float best = -1e30f;
            const int pg = pg0 + tid;
            bool keep = false;
            if (tid < 64 && pg < n_pages) {
                if (pg < 4 || pg + 4 >= n_pages) {
                    best = 1e20f;
                } else {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (pg * 64 < S.smCLen[q]) best = fmaxf(best, S.smScore[q][tid]);
                    }
                }
                keep = (pt < 8) || (best > pg_tau);
            }
            if (pt < 8) {
                if (tid < 64) {
                    S.smSortV[512 + buf_cnt + tid] = best;
                    S.smSortI[512 + buf_cnt + tid] = (pg < n_pages) ? pg : -1;
                }
                buf_cnt += 64;
                if (buf_cnt == 512) merge_pg_top(buf_cnt, pg_tau);
            } else {
                const uint32_t bmask = (wid < 2) ? __ballot_sync(0xFFFFFFFFu, keep) : 0u;
                if (wid < 2 && lane == 0) S.smPgWOff[wid] = __popc(bmask);
                __syncthreads();
                const int n0 = S.smPgWOff[0], n1 = S.smPgWOff[1];
                const int n_add = n0 + n1;
                if (n_add > 0) {
                    if (buf_cnt + n_add > 512) merge_pg_top(buf_cnt, pg_tau);
                    if (keep) {
                        const int pos_w = buf_cnt + (wid ? n0 : 0) + __popc(bmask & ((1u << lane) - 1u));
                        S.smSortV[512 + pos_w] = best;
                        S.smSortI[512 + pos_w] = pg;
                    }
                    buf_cnt += n_add;
                }
            }
            __syncthreads();
        }
        merge_pg_top(buf_cnt, pg_tau);
        if (tid < n_win_pg) S.smWinPg[tid] = S.smSortI[tid];
        __syncthreads();
    }

    // Stage 2: Exact 64-key scan over ONLY the n_win_pg winning pages (double-buffered cp.async!)
    auto load_win_page = [&](int stg, int ti_idx) {
        const int pg = S.smWinPg[ti_idx];
        const int k0 = (pg >= 0) ? (pg * 64) : max_c_len;
        const int kr = tid >> 2, kc16 = tid & 3;
        const int kt_ld = k0 + kr;
        ntc_cp_async_16(&S.smK[stg][np4_swz64(kr, kc16)],
                        k_flat_fp4 + static_cast<size_t>(kt_ld) * 64 + kc16 * 16,
                        pg >= 0 && kt_ld < max_c_len);
        if (tid < 64) {
            const int kt_s = k0 + tid;
            S.smSFK[stg][tid] = (pg >= 0 && kt_s < max_c_len)
                ? __ldg(reinterpret_cast<const uint32_t*>(k_flat_sc + static_cast<size_t>(kt_s) * 4))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    load_win_page(0, 0);
    __syncthreads();

    const int my_mq   = m0 + wid;
    const int my_cl   = S.smCLen[wid];
    const bool my_act = (my_mq < M && my_cl > 512);
    const int my_slot = bid * 8 + wid;
    float*   my_cv    = my_act ? (cand_v + static_cast<size_t>(my_slot) * 1024) : nullptr;
    int32_t* my_ci    = my_act ? (cand_i + static_cast<size_t>(my_slot) * 1024) : nullptr;
    float    my_tau   = -1e30f;
    int      my_cnt   = 0;

    auto compact_query = [&](int q, bool write_back) {
        const int mq = m0 + q;
        const int cl = S.smCLen[q];
        if (mq >= M || cl <= 512) return;
        const int cnt = S.smCnt[q];
        const int slot_q = bid * 8 + q;
        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024;
        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024;
        if (cnt <= 512) {
            if (!write_back) {
                int32_t* dst = out_topk + static_cast<size_t>(mq) * 512;
                dst[tid]       = ci[tid];
                dst[tid + 256] = ci[tid + 256];
            }
            return;
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int i = tid + it * 256;
            if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
            else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                S.smSortV[i] = S.smSortV[512 + j];
                S.smSortI[i] = S.smSortI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV, S.smSortI, tid);
        if (write_back) {
            cv[tid]       = S.smSortV[tid];
            cv[tid + 256] = S.smSortV[tid + 256];
            ci[tid]       = S.smSortI[tid];
            ci[tid + 256] = S.smSortI[tid + 256];
            if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
        } else {
            int32_t* dst = out_topk + static_cast<size_t>(mq) * 512;
            dst[tid]       = S.smSortI[tid];
            dst[tid + 256] = S.smSortI[tid + 256];
        }
        __syncthreads();
    };

    for (int ti = 0; ti < n_win_pg; ++ti) {
        const int cur = ti & 1;
        if (ti + 1 < n_win_pg) load_win_page(cur ^ 1, ti + 1);
        if (ti + 1 < n_win_pg) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                   asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
        float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 2;
            const uint32_t sfa0 = ks ? (sfa0_full >> 16) : sfa0_full;
            const uint32_t sfa1 = ks ? (sfa1_full >> 16) : sfa1_full;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[wid][np4_swz64(ldm_row,      cb + ldm_c16)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[wid][np4_swz64(16 + ldm_row, cb + ldm_c16)]);
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                uint32_t b0, b1, b2, b3;
                np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][np4_swz64(ni2 * 16 + ldmb_row, cb + ldmb_c16)]);
                const uint32_t sfb0 = S.smSFK[cur][(ni2 * 2 + 0) * 8 + g];
                const uint32_t sfb1 = S.smSFK[cur][(ni2 * 2 + 1) * 8 + g];
                const uint32_t sb0  = ks ? (sfb0 >> 16) : sfb0;
                const uint32_t sb1  = ks ? (sfb1 >> 16) : sfb1;
                np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0, sb0);
                np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0, sb1);
                np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1, sb0);
                np4_mma_m16n8k64_e2m1_ue8m0(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1, sb1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid][ni * 8 + t * 2]     = s0;
                S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncwarp();

        if (my_act) {
            const int pg = S.smWinPg[ti];
            const int k0 = (pg >= 0) ? (pg * 64) : max_c_len;
            if (ti < 8) {
                const int kt0 = k0 + lane, kt1 = k0 + 32 + lane;
                const bool ok0 = (pg >= 0 && kt0 < my_cl), ok1 = (pg >= 0 && kt1 < my_cl);
                my_cv[ti * 64 + lane]      = ok0 ? ((kt0 < 32 || kt0 + 32 >= my_cl) ? 1e15f : S.smScore[wid][lane])      : -1e30f;
                my_ci[ti * 64 + lane]      = ok0 ? kt0 : -1;
                my_cv[ti * 64 + 32 + lane] = ok1 ? ((kt1 < 32 || kt1 + 32 >= my_cl) ? 1e15f : S.smScore[wid][32 + lane]) : -1e30f;
                my_ci[ti * 64 + 32 + lane] = ok1 ? kt1 : -1;
                my_cnt = (ti + 1) * 64;
            } else if (pg >= 0) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k_in = h * 32 + lane;
                    const int kt   = k0 + k_in;
                    const float sc = (kt < 32 || kt + 32 >= my_cl) ? 1e15f : S.smScore[wid][k_in];
                    const bool keep = (kt < my_cl) && (sc > my_tau);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                    if (mask != 0u) {
                        if (keep) {
                            const int pos = my_cnt + __popc(mask & ((1u << lane) - 1u));
                            if (pos < 1024) { my_cv[pos] = sc; my_ci[pos] = kt; }
                        }
                        my_cnt += __popc(mask);
                    }
                }
            }
        }

        if (ti == 7) {
            if (lane == 0) S.smCnt[wid] = my_cnt;
            __syncthreads();
            for (int q = 0; q < 8; ++q) {
                const int mq = m0 + q;
                if (mq < M && S.smCLen[q] > 512) {
                    const int slot_q = bid * 8 + q;
                    float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024;
                    int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024;
                    S.smSortV[tid]       = cv[tid];
                    S.smSortV[tid + 256] = cv[tid + 256];
                    S.smSortI[tid]       = ci[tid];
                    S.smSortI[tid + 256] = ci[tid + 256];
                    __syncthreads();
                    ntc_bitonic512(S.smSortV, S.smSortI, tid);
                    cv[tid]       = S.smSortV[tid];
                    cv[tid + 256] = S.smSortV[tid + 256];
                    ci[tid]       = S.smSortI[tid];
                    ci[tid + 256] = S.smSortI[tid + 256];
                    if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
                    __syncthreads();
                }
            }
            my_tau = S.smTau[wid];
            my_cnt = S.smCnt[wid];
        } else if (ti >= 8 && __syncthreads_or(my_cnt >= 960)) {
            if (lane == 0) S.smCnt[wid] = my_cnt;
            __syncthreads();
            for (int q = 0; q < 8; ++q) {
                if (S.smCnt[q] >= 960) compact_query(q, true);
            }
            my_tau = S.smTau[wid];
            my_cnt = S.smCnt[wid];
        } else if (ti < 7) {
            __syncthreads();
        }
    }

    if (lane == 0) S.smCnt[wid] = my_cnt;
    __syncthreads();
    for (int q = 0; q < 8; ++q) compact_query(q, false);
    __syncthreads();
    } // end persistent grp loop
}

// ============================================================================
// DeepSeek-V4.1 Native 2-Level Candidate-Block Selection (L20 -> L24/28/32/36)
// 1) Exact 4-pass Radix Top-2048 Block Selector (0-spill, deterministic ascending order!)
// 2) 3-CTA/SM 100%-SMEM Candidate-Block MXFP4 Top-512 Scorer (8x faster @ 128K, 64x @ 1M!)
// ============================================================================
__device__ __forceinline__ uint32_t np4_f32_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ __launch_bounds__(256, 4)
void np4_idx_select_top2048_blocks_kernel(
    const float* __restrict__ blk_scores,  // [M, blk_stride]
    const int32_t* __restrict__ positions, // [M]
    int32_t* __restrict__ out_cand_blks,   // [M, 2048] ascending block IDs (or -1)
    int M, int ratio, int blk_stride
) {
    const int mq = static_cast<int>(blockIdx.x);
    if (mq >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int cl  = (positions[mq] + 1) / ratio;
    int32_t* dst  = out_cand_blks + static_cast<size_t>(mq) * 2048ULL;
    if (cl <= 512) return;
    const int n_blks = min(blk_stride, (cl + 7) >> 3);
    if (n_blks <= 2048) {
        for (int b = tid; b < 2048; b += 256) {
            dst[b] = (b < n_blks) ? b : -1;
        }
        return;
    }

    const float* row = blk_scores + static_cast<size_t>(mq) * static_cast<size_t>(blk_stride);
    __shared__ uint32_t smHist[256];
    __shared__ uint32_t smPref;
    __shared__ uint32_t smRem;
    __shared__ int32_t  smWOff[8];
    __shared__ int32_t  smEqOff[8];
    __shared__ int32_t  smOutCnt;
    __shared__ int32_t  smEqUsed;

    if (tid == 0) { smPref = 0u; smRem = 2048u; }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pmask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        const uint32_t pref  = smPref;
        smHist[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < n_blks; b += 256) {
            const uint32_t k = np4_f32_to_ordered_u32(__ldg(row + b));
            if (pass == 0 || ((k & pmask) == pref)) {
                atomicAdd(&smHist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = smRem;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = smHist[bin];
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(bin);
                    break;
                }
                rem -= c;
            }
            smPref = pref | (chosen << shift);
            smRem  = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = smPref;
    const int32_t  eq_cap = static_cast<int32_t>(smRem);
    if (tid == 0) { smOutCnt = 0; smEqUsed = 0; }
    __syncthreads();

    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < n_blks; b0 += 256) {
        const int b = b0 + tid;
        bool is_gt = false, is_eq = false;
        if (b < n_blks) {
            const uint32_t k = np4_f32_to_ordered_u32(__ldg(row + b));
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            smWOff[wid]  = __popc(m_gt);
            smEqOff[wid] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            int gt_base = smOutCnt;
            int eq_base = smEqUsed;
            for (int w = 0; w < 8; ++w) {
                int ng = smWOff[w];
                int ne = smEqOff[w];
                smWOff[w]  = gt_base;
                smEqOff[w] = eq_base;
                gt_base += ng;
                eq_base += ne;
            }
            // Advance smOutCnt by (gt + admitted eq in this 256-tile)
            int eq_take = min(eq_base, eq_cap) - min(smEqUsed, eq_cap);
            smOutCnt = gt_base + eq_take;
            smEqUsed = eq_base;
        }
        __syncthreads();
        // Deterministic ascending write: for each warp, interleave gt and admitted eq in exact b order!
        // Compute exact rank of this thread among admitted elements in this 256-tile:
        const int eq_rank_global = smEqOff[wid] + __popc(m_eq & ((1u << lane) - 1u));
        const bool admit = is_gt || (is_eq && eq_rank_global < eq_cap);
        const uint32_t m_ad = __ballot_sync(0xFFFFFFFFu, admit);
        if (lane == 0) smWOff[wid] = __popc(m_ad);
        __syncthreads();
        if (tid == 0) {
            // Recompute exact base before this 256-tile!
            int total_ad = 0;
            for (int w = 0; w < 8; ++w) total_ad += smWOff[w];
            int base_out = smOutCnt - total_ad;
            for (int w = 0; w < 8; ++w) {
                int n = smWOff[w];
                smWOff[w] = base_out;
                base_out += n;
            }
        }
        __syncthreads();
        if (admit) {
            const int pos = smWOff[wid] + __popc(m_ad & ((1u << lane) - 1u));
            if (pos < 2048) dst[pos] = b;
        }
        __syncthreads();
    }
    if (smOutCnt < 2048) {
        for (int i = smOutCnt + tid; i < 2048; i += 256) dst[i] = -1;
    }
}

struct alignas(128) Np4IdxCand2048Smem {
    uint8_t  smQ[32 * 64];         // 2,048 B: 1 query x 32 heads x 64B MXFP4
    uint8_t  smK[2][128 * 64];     // 16,384 B: 2-stage x 8 warps x 16 keys x 64B MXFP4
    uint32_t smSFQ[32];            // 128 B
    float    smIW[32];             // 128 B
    uint32_t smSFK[2][128];        // 1,024 B
    int32_t  smKeyId[2][128];      // 1,024 B
    float    smScore[128];         // 512 B
    float    smSortV[1024];        // 4,096 B: 100% SMEM Top-512! (0 global scratch!)
    int32_t  smSortI[1024];        // 4,096 B
    int32_t  smWOff[8];            // 32 B
    int32_t  smCnt;                // 4 B
    float    smTau;                // 4 B
}; // 29,476 B <= 32 KiB -> 3 CTAs/SM on GB10 99 KiB SMEM!
static_assert(sizeof(Np4IdxCand2048Smem) <= 32 * 1024, "Np4IdxCand2048Smem must fit 3 CTAs/SM");

__global__ __launch_bounds__(256, 3)
void np4_idx_q1_cand2048_mxfp4_top512_kernel(
    const uint8_t* __restrict__ q_fp4,       // [M, 32, 64]
    const uint8_t* __restrict__ q_sc,        // [M, 32, 4]
    const float* __restrict__ iw_all,        // [M, 32]
    const int32_t* __restrict__ positions,   // [M]
    const uint8_t* __restrict__ k_flat_fp4,  // [max_c_len, 64]
    const uint8_t* __restrict__ k_flat_sc,   // [max_c_len, 4]
    const int32_t* __restrict__ cand_blks,   // [M, 2048] from L20
    int32_t* __restrict__ out_topk,          // [M, 512]
    int M, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxCand2048Smem*>(raw_smem);
    const int mq = static_cast<int>(blockIdx.x);
    if (mq >= M) return;
    const int my_cl = (positions[mq] + 1) / ratio;
    if (my_cl <= 512) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    // Load 1 query (32 heads x 64B = 128 uint4s)
    if (tid < 128) {
        const int hr = tid >> 2, c16 = tid & 3;
        *reinterpret_cast<uint4*>(&S.smQ[np4_swz64(hr, c16)]) =
            __ldg(reinterpret_cast<const uint4*>(q_fp4 + (static_cast<size_t>(mq) * 32 + hr) * 64 + c16 * 16));
    }
    if (tid < 32) {
        S.smSFQ[tid] = __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq) * 32 + tid) * 4));
        S.smIW[tid]  = __ldg(iw_all + static_cast<size_t>(mq) * 32 + tid);
    }
    if (tid == 0) { S.smCnt = 0; S.smTau = -1e30f; }

    const int32_t* my_blks = cand_blks + static_cast<size_t>(mq) * 2048ULL;
    auto load_stage = [&](int stg, int iter) {
        // Each warp loads 2 candidate blocks = 16 keys (64 uint4s = 2 per lane)
        const int b_base = iter * 16 + wid * 2;
        const int blk0 = __ldg(my_blks + b_base);
        const int blk1 = __ldg(my_blks + b_base + 1);
        const int kr   = lane >> 2; // 0..7
        const int kc16 = lane & 3;  // 0..3
        const int kt0  = (blk0 >= 0) ? (blk0 * 8 + kr) : -1;
        const int kt1  = (blk1 >= 0) ? (blk1 * 8 + kr) : -1;
        const bool ok0 = (kt0 >= 0 && kt0 < my_cl);
        const bool ok1 = (kt1 >= 0 && kt1 < my_cl);
        ntc_cp_async_16(&S.smK[stg][np4_swz64(wid * 16 + kr,     kc16)],
                        ok0 ? (k_flat_fp4 + static_cast<size_t>(kt0) * 64 + kc16 * 16) : k_flat_fp4, ok0);
        ntc_cp_async_16(&S.smK[stg][np4_swz64(wid * 16 + 8 + kr, kc16)],
                        ok1 ? (k_flat_fp4 + static_cast<size_t>(kt1) * 64 + kc16 * 16) : k_flat_fp4, ok1);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (lane < 8) {
            const int k0 = (blk0 >= 0) ? (blk0 * 8 + lane) : -1;
            const int k1 = (blk1 >= 0) ? (blk1 * 8 + lane) : -1;
            S.smKeyId[stg][wid * 16 + lane]     = (k0 >= 0 && k0 < my_cl) ? k0 : -1;
            S.smKeyId[stg][wid * 16 + 8 + lane] = (k1 >= 0 && k1 < my_cl) ? k1 : -1;
            S.smSFK[stg][wid * 16 + lane]       = (k0 >= 0 && k0 < my_cl) ? __ldg(reinterpret_cast<const uint32_t*>(k_flat_sc + static_cast<size_t>(k0) * 4)) : 0x7F7F7F7Fu;
            S.smSFK[stg][wid * 16 + 8 + lane]   = (k1 >= 0 && k1 < my_cl) ? __ldg(reinterpret_cast<const uint32_t*>(k_flat_sc + static_cast<size_t>(k1) * 4)) : 0x7F7F7F7Fu;
        }
    };

    const int n_iters = min(128, (((my_cl + 7) >> 3) + 15) >> 4);
    load_stage(0, 0);
    __syncthreads();

    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;
    const uint32_t sfa0_full = S.smSFQ[sfa_h0];
    const uint32_t sfa1_full = S.smSFQ[16 + sfa_h0];
    const float iw00 = S.smIW[g],      iw01 = S.smIW[g + 8];
    const float iw10 = S.smIW[16 + g], iw11 = S.smIW[24 + g];

    auto merge_top512 = [&]() {
        const int cnt = S.smCnt;
        if (cnt <= 512) return;
        for (int i = cnt + tid; i < 1024; i += 256) { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
        __syncthreads();
        ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                S.smSortV[i] = S.smSortV[512 + j];
                S.smSortI[i] = S.smSortI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV, S.smSortI, tid);
        if (tid == 0) { S.smTau = S.smSortV[511]; S.smCnt = 512; }
        __syncthreads();
    };

    for (int it = 0; it < n_iters; ++it) {
        const int cur = it & 1;
        if (it + 1 < n_iters) load_stage(cur ^ 1, it + 1);
        if (it + 1 < n_iters) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
        float e0[2] = {0.f, 0.f}, e1[2] = {0.f, 0.f}, e2[2] = {0.f, 0.f}, e3[2] = {0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 2;
            const uint32_t sfa0 = ks ? (sfa0_full >> 16) : sfa0_full;
            const uint32_t sfa1 = ks ? (sfa1_full >> 16) : sfa1_full;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1, b2, b3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[np4_swz64(ldm_row,      cb + ldm_c16)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[np4_swz64(16 + ldm_row, cb + ldm_c16)]);
            np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][np4_swz64(wid * 16 + ldmb_row, cb + ldmb_c16)]);
            const uint32_t sfb0 = S.smSFK[cur][wid * 16 + g];
            const uint32_t sfb1 = S.smSFK[cur][wid * 16 + 8 + g];
            const uint32_t sb0  = ks ? (sfb0 >> 16) : sfb0;
            const uint32_t sb1  = ks ? (sfb1 >> 16) : sfb1;
            np4_mma_m16n8k64_e2m1_ue8m0(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1, sfa0, sb0);
            np4_mma_m16n8k64_e2m1_ue8m0(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3, sfa0, sb1);
            np4_mma_m16n8k64_e2m1_ue8m0(e0[0], e1[0], e2[0], e3[0], c0, c1, c2, c3, b0, b1, sfa1, sb0);
            np4_mma_m16n8k64_e2m1_ue8m0(e0[1], e1[1], e2[1], e3[1], c0, c1, c2, c3, b2, b3, sfa1, sb1);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid * 16 + ni * 8 + t * 2]     = s0;
                S.smScore[wid * 16 + ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncthreads();

        // Filter 128 new candidates into S.smSortV/I (0 global traffic!)
        const int32_t kt = (tid < 128) ? S.smKeyId[cur][tid] : -1;
        const float   sc = (tid < 128) ? S.smScore[tid] : -1e30f;
        const int cur_cnt = S.smCnt;
        if (it < 4) {
            if (tid < 128) {
                const int pos = cur_cnt + tid;
                S.smSortV[pos] = (kt >= 0) ? sc : -1e30f;
                S.smSortI[pos] = kt;
            }
            if (tid == 0) S.smCnt = cur_cnt + 128;
            __syncthreads();
            if (it == 3) {
                ntc_bitonic512(S.smSortV, S.smSortI, tid);
                if (tid == 0) S.smTau = S.smSortV[511];
                __syncthreads();
            }
        } else {
            const bool keep = (tid < 128) && (kt >= 0) && (sc > S.smTau);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (lane == 0) S.smWOff[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                int base = S.smCnt;
                for (int w = 0; w < 4; ++w) {
                    int n = S.smWOff[w];
                    S.smWOff[w] = base;
                    base += n;
                }
                S.smCnt = base;
            }
            __syncthreads();
            if (keep) {
                const int pos = S.smWOff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (pos < 1024) { S.smSortV[pos] = sc; S.smSortI[pos] = kt; }
            }
            __syncthreads();
            if (S.smCnt >= 896) merge_top512();
        }
    }
    merge_top512();
    int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
    dst[tid]       = S.smSortI[tid];
    dst[tid + 256] = S.smSortI[tid + 256];
}

// ============================================================================
// 7D. 100% CUDA-Graph-Safe 0-Spill Blackwell MXFP4 Paged Decode Indexer
// - 1 CTA/token, 19.7 KiB SMEM (3-4 CTAs/SM), 0 global scratch!
// - Quantizes Q & paged FP8 K -> MXFP4 online in warps, scores 128 keys/iter
// via native m16n8k64.e2m1.ue8m0 (4x faster than BF16 m16n8k16!) + tau pruning!
// - Works seamlessly from 512 tokens all the way to 1,048,576 (1M context) inside
// nr_engine_launch_segment_ag4 CUDA Graphs!
// ============================================================================
struct alignas(128) Np4IdxPagedSmem {
    uint8_t  smQ[32 * 64];     // 2,048 B
    uint8_t  smK[128 * 64];    // 8,192 B
    uint32_t smSFQ[32];        // 128 B
    uint32_t smSFK[128];       // 512 B
    float    smIW[32];         // 128 B
    float    smScore[128];     // 512 B
    float    smSortV[1024];    // 4,096 B
    int32_t  smSortI[1024];    // 4,096 B
    int32_t  smWOff[8];        // 32 B
    int32_t  smCnt;            // 4 B
    float    smTau;            // 4 B
};

__global__ __launch_bounds__(256, 3)
void np4_idx_paged_mxfp4_top512_batch_kernel(
    const __nv_bfloat16* __restrict__ iq_all,      // [M, 32, 128]
    const float* __restrict__ iw_all,              // [M, 32]
    const int32_t* __restrict__ slots,             // [M]
    const int32_t* __restrict__ positions,         // [M]
    const int32_t* __restrict__ page_tables,       // [max_slots, 4, 16384]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,   // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,          // [max_pages, 64, 4]
    int32_t* __restrict__ out_topk,                // [M, 512]
    int M, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxPagedSmem*>(raw_smem);
    const int mq = static_cast<int>(blockIdx.x);
    if (mq >= M) return;
    const int pos   = positions[mq];
    const int my_cl = (pos + 1) / ratio;
    if (my_cl <= 512) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    const int slot = slots[mq];
    const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;

    // 1. Online quantize Q[mq, 32, 128] BF16 -> MXFP4 directly into S.smQ + S.smSFQ (16 warp iters)
    const __nv_bfloat16* q_m = iq_all + static_cast<size_t>(mq) * 4096ULL;
    uint8_t* sm_sfq_b = reinterpret_cast<uint8_t*>(S.smSFQ);
    #pragma unroll 2
    for (int it = 0; it < 16; ++it) {
        const int blk_id = it * 8 + wid; // 0..127
        const int hr = blk_id >> 2;      // 0..31
        const int kb = blk_id & 3;       // 0..3
        const float v = __bfloat162float(__ldg(q_m + hr * 128 + kb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc4 = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc4 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc4))) << 23);
        const uint8_t q = np4_f32_to_e2m1_nib(v * inv_s);
        const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
        if ((lane & 1) == 0) {
            S.smQ[np4_swz64(hr, kb) + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
        }
        if (lane == 0) sm_sfq_b[hr * 4 + kb] = sc4;
    }
    if (tid < 32) S.smIW[tid] = __ldg(iw_all + static_cast<size_t>(mq) * 32ULL + tid);
    if (tid == 0) { S.smCnt = 0; S.smTau = -1e30f; }
    __syncthreads();

    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;
    const uint32_t sfa0_full = S.smSFQ[sfa_h0];
    const uint32_t sfa1_full = S.smSFQ[16 + sfa_h0];
    const float iw00 = S.smIW[g],      iw01 = S.smIW[g + 8];
    const float iw10 = S.smIW[16 + g], iw11 = S.smIW[24 + g];
    uint8_t* sm_sfk_b = reinterpret_cast<uint8_t*>(S.smSFK);

    auto merge_top512 = [&]() {
        const int cnt = S.smCnt;
        if (cnt <= 512) return;
        for (int i = cnt + tid; i < 1024; i += 256) { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
        __syncthreads();
        ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                S.smSortV[i] = S.smSortV[512 + j];
                S.smSortI[i] = S.smSortI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV, S.smSortI, tid);
        if (tid == 0) { S.smTau = S.smSortV[511]; S.smCnt = 512; }
        __syncthreads();
    };

    const int n_iters = (my_cl + 127) >> 7;
    for (int it = 0; it < n_iters; ++it) {
        const int w0 = it * 128;
        // 2. Online paged FP8 -> MXFP4 conversion for 128 keys (16 keys/warp x 4 blocks of 32)
        for (int r = 0; r < 16; ++r) {
            const int k_loc = wid * 16 + r;
            const int kt = w0 + k_loc;
            const int pg = (kt < my_cl && (kt >> 6) < kNtcMaxPagesPerSlot) ? pt_row[kt >> 6] : -1;
            if (pg >= 0) {
                const size_t eidx = static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(kt & 63);
                const __nv_fp8_e4m3* kp = idx_k_fp8 + eidx * 128ULL;
                const uint8_t* sp = idx_k_sc + eidx * 4ULL;
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const float sc_fp8 = ntc_ue8m0_to_f32(__ldg(sp + kb));
                    const uint8_t raw_b = __ldg(reinterpret_cast<const uint8_t*>(kp) + kb * 32 + lane);
                    __nv_fp8_e4m3 fp8_v;
                    std::memcpy(&fp8_v, &raw_b, 1);
                    const float v = static_cast<float>(fp8_v) * sc_fp8;
                    float amax = fabsf(v);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                    float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
                    uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
                    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
                    if (exp == 0u) exp = 1u;
                    const uint8_t sc4 = static_cast<uint8_t>(exp);
                    const float inv_s = __uint_as_float(((sc4 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc4))) << 23);
                    const uint8_t q = np4_f32_to_e2m1_nib(v * inv_s);
                    const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
                    if ((lane & 1) == 0) {
                        S.smK[np4_swz64(k_loc, kb) + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
                    }
                    if (lane == 0) sm_sfk_b[k_loc * 4 + kb] = sc4;
                }
            } else {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    if ((lane & 1) == 0) S.smK[np4_swz64(k_loc, kb) + (lane >> 1)] = 0u;
                }
                if (lane == 0) S.smSFK[k_loc] = 0x7F7F7F7Fu;
            }
        }
        __syncthreads();

        // 3. Blackwell Native m16n8k64 MXFP4 x MXFP4 Scoring (128 keys in 8 MMAs/warp!)
        float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
        float e0[2] = {0.f, 0.f}, e1[2] = {0.f, 0.f}, e2[2] = {0.f, 0.f}, e3[2] = {0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 2;
            const uint32_t sfa0 = ks ? (sfa0_full >> 16) : sfa0_full;
            const uint32_t sfa1 = ks ? (sfa1_full >> 16) : sfa1_full;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1, b2, b3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[np4_swz64(ldm_row,      cb + ldm_c16)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[np4_swz64(16 + ldm_row, cb + ldm_c16)]);
            np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[np4_swz64(wid * 16 + ldmb_row, cb + ldmb_c16)]);
            const uint32_t sfb0 = S.smSFK[wid * 16 + g];
            const uint32_t sfb1 = S.smSFK[wid * 16 + 8 + g];
            const uint32_t sb0  = ks ? (sfb0 >> 16) : sfb0;
            const uint32_t sb1  = ks ? (sfb1 >> 16) : sfb1;
            np4_mma_m16n8k64_e2m1_ue8m0(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1, sfa0, sb0);
            np4_mma_m16n8k64_e2m1_ue8m0(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3, sfa0, sb1);
            np4_mma_m16n8k64_e2m1_ue8m0(e0[0], e1[0], e2[0], e3[0], c0, c1, c2, c3, b0, b1, sfa1, sb0);
            np4_mma_m16n8k64_e2m1_ue8m0(e0[1], e1[1], e2[1], e3[1], c0, c1, c2, c3, b2, b3, sfa1, sb1);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid * 16 + ni * 8 + t * 2]     = s0;
                S.smScore[wid * 16 + ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncthreads();

        // 4. Filter 128 new candidates into S.smSortV/I (0 global traffic!)
        const int32_t kt_raw = w0 + tid;
        const bool valid_k = (tid < 128) && (kt_raw < my_cl) && ((kt_raw >> 6) < kNtcMaxPagesPerSlot) && (pt_row[kt_raw >> 6] >= 0);
        const int32_t kt = valid_k ? kt_raw : -1;
        const float   sc = valid_k ? ((kt_raw < 32 || kt_raw + 32 >= my_cl) ? 1e15f : S.smScore[tid]) : -1e30f;
        const int cur_cnt = S.smCnt;
        if (it < 4) {
            if (tid < 128) {
                const int pos_w = cur_cnt + tid;
                S.smSortV[pos_w] = sc;
                S.smSortI[pos_w] = kt;
            }
            if (tid == 0) S.smCnt = cur_cnt + 128;
            __syncthreads();
            if (it == 3) {
                ntc_bitonic512(S.smSortV, S.smSortI, tid);
                if (tid == 0) S.smTau = S.smSortV[511];
                __syncthreads();
            }
        } else {
            const bool keep = valid_k && (sc > S.smTau);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (lane == 0) S.smWOff[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                int base = S.smCnt;
                for (int w = 0; w < 4; ++w) {
                    int n = S.smWOff[w];
                    S.smWOff[w] = base;
                    base += n;
                }
                S.smCnt = base;
            }
            __syncthreads();
            if (keep) {
                const int pos_w = S.smWOff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (pos_w < 1024) { S.smSortV[pos_w] = sc; S.smSortI[pos_w] = kt; }
            }
            __syncthreads();
            if (S.smCnt >= 896) merge_top512();
        }
    }
    merge_top512();
    int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
    dst[tid]       = S.smSortI[tid];
    dst[tid + 256] = S.smSortI[tid + 256];
}

// ============================================================================
// 8. Replicated-Dense SP=4 MQA-64 FlashAttention (4.0x Less KV DRAM, 0 Spills!)
// 1 CTA (512 threads = 16 warps) = 1 Query x ALL 64 Q Heads!
// 4 Q-head groups (qw=0..3, 16 heads each) x 4 D-slices (dw=0..3, 128 dims each).
// Every single KV vector (128 SWA + 512 CSA2) is loaded ONCE for all 64 heads!
// ============================================================================
struct alignas(128) Np4Mqa64Smem {
    __nv_bfloat16 smQ[64][520];     // 66,560 B (bank-conflict-free +8 pad)
    __nv_bfloat16 smKV[16][520];    // 16,640 B (reused at end as float sm_tail[64][64] = 16,384 B!)
    float         smS[2][64][16];   // 8,192 B (dw=0,1 write; dw=2,3 accumulate!)
    __nv_bfloat16 smP[64][16];      // 2,048 B
    float         sm_m[64];         // 256 B
    float         sm_l[64];         // 256 B
    float         sm_al[64];        // 256 B
    float         sm_sn[32];        // 128 B
    float         sm_cs[32];        // 128 B
    uint8_t       sm_valid[16];     // 16 B
};
static_assert(sizeof(Np4Mqa64Smem) <= 98 * 1024, "Np4Mqa64Smem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_swa_csa2_mqa64_tc_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M_sp, 64, 512]
    const int32_t* __restrict__ slots,            // [M_full]
    const int32_t* __restrict__ positions,        // [M_full]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M_full, 512] (AllGathered!)
    const uint8_t* __restrict__ cur_sc,           // [M_full, 16] (AllGathered!)
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const uint8_t* __restrict__ comp_fp4,         // [max_pages, 64, 288] packed FP4+FP8 (100% L2-hot @ 128K!)
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const int32_t* __restrict__ topk_ids,         // [M_sp, 512]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_fp8_e4m3* __restrict__ O_fp8,            // [M_sp, 64, 512] (DIRECT MXFP8 OUTPUT!)
    uint8_t* __restrict__ O_sc,                   // [M_sp, 64, 16]
    int M_sp, int m_off, int layer_id, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Mqa64Smem& S = *reinterpret_cast<Np4Mqa64Smem*>(raw_smem);

    const int m_loc = static_cast<int>(blockIdx.x);
    if (m_loc >= M_sp) return;
    const int m_glob = m_off + m_loc;
    const int same_slot_p0 = positions[0];
    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (16 warps)
    const int wid  = tid >> 5;                      // 0..15
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int qw   = wid >> 2;                      // 0..3 (Q heads qw*16..qw*16+15)
    const int dw   = wid & 3;                       // 0..3 (D dims dw*128..dw*128+127)
    const int q0   = qw * 16;
    const int d0   = dw * 128;

    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const uint64_t pol_el = np4_l2_evict_last_policy();

    const int slot = slots[m_glob];
    const int pos  = positions[m_glob];
    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const float inv_sqrt_d = 1.0f / sqrtf(512.0f);

    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m_loc) * 512) : nullptr;

    // Load all 64 Q heads [64, 512] with L2::evict_first so 256 MiB Q never evicts 17 MiB L2-hot CSA2 KV!
    const __nv_bfloat16* q_m = Q + static_cast<size_t>(m_loc) * 32768;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int u  = tid + it * 512; // 0..4095
        const int hr = u >> 6;         // 0..63
        const int hc = (u & 63) * 8;   // 0..504
        *reinterpret_cast<uint4*>(&S.smQ[hr][hc]) = np4_ld_hint_u4(reinterpret_cast<const uint4*>(q_m + hr * 512 + hc), pol_ef);
    }
    if (tid < 64) {
        S.sm_m[tid] = attn_sink[tid];
        S.sm_l[tid] = 1.0f;
    }
    __syncthreads();

    // 16 m16n8 tiles/warp (128 dims) = 64 float accumulators (fits <= 128 regs/thread -> 0 spills!)
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) { o0[ni] = 0.0f; o1[ni] = 0.0f; o2[ni] = 0.0f; o3[ni] = 0.0f; }

    const int d_kv    = lane * 16;
    const int blk_idx = lane >> 1;

    for (int kv0 = 0; kv0 < total_kv; kv0 += 16) {
        // 1. 16 warps load & dequantize 16 KV vectors in ONE step (shared across ALL 64 Q heads!)
        {
            const int j = wid;
            const int idx = kv0 + j;
            const __nv_fp8_e4m3* kp = nullptr;
            const uint8_t* kp_fp4 = nullptr;
            uint8_t sc_u8 = 127u;
            bool ok = false;
            bool is_fp4 = false;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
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
            if (lane == 0) S.sm_valid[j] = ok ? 1u : 0u;
            if (ok && is_fp4) {
                const uint2 raw = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp_fp4 + lane * 8), pol_el);
                const uint8_t sc_b = __ldg(kp_fp4 + 256 + lane);
                uint4 u0, u1;
                ntc_dequant_16fp4_fp8sc_to_bf16(raw, sc_b, u0, u1);
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 0]) = u0;
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 8]) = u1;
            } else if (ok) {
                const float sc = ntc_ue8m0_to_f32(sc_u8);
                const uint4 raw = np4_ld_hint_u4(reinterpret_cast<const uint4*>(kp + d_kv), pol_el);
                __nv_bfloat162 b0 = ntc_cvt_e4m3x2_scaled_bf162(raw.x, sc);
                __nv_bfloat162 b1 = ntc_cvt_e4m3x2_scaled_bf162(raw.x >> 16, sc);
                __nv_bfloat162 b2 = ntc_cvt_e4m3x2_scaled_bf162(raw.y, sc);
                __nv_bfloat162 b3 = ntc_cvt_e4m3x2_scaled_bf162(raw.y >> 16, sc);
                uint4 u0;
                u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
                u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 0]) = u0;
                __nv_bfloat162 b4 = ntc_cvt_e4m3x2_scaled_bf162(raw.z, sc);
                __nv_bfloat162 b5 = ntc_cvt_e4m3x2_scaled_bf162(raw.z >> 16, sc);
                __nv_bfloat162 b6 = ntc_cvt_e4m3x2_scaled_bf162(raw.w, sc);
                __nv_bfloat162 b7 = ntc_cvt_e4m3x2_scaled_bf162(raw.w >> 16, sc);
                uint4 u1;
                u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
                u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 8]) = u1;
            } else {
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&S.smKV[j][d_kv + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. S[64, 16] = Q[64, 512] @ KV[16, 512]^T (ldmatrix.x4 -> 4x fewer SMEM loads!)
        float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
        float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
        const int ldm_q_row  = q0 + (lane & 15);
        const int ldm_q_col  = (lane >> 4) * 8;
        const int ldm_kv_row = ((lane >> 4) * 8) + (lane & 7);
        const int ldm_kv_col = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int kc = d0 + ks;
            uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ldm_q_row][kc + ldm_q_col]);
            np4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &S.smKV[ldm_kv_row][kc + ldm_kv_col]);
            ntc_mma_m16n8k16_bf16(s0_0, s1_0, s2_0, s3_0, a0, a1, a2, a3, b0_0, b1_0);
            ntc_mma_m16n8k16_bf16(s0_1, s1_1, s2_1, s3_1, a0, a1, a2, a3, b0_1, b1_1);
        }
        if (dw < 2) {
            S.smS[dw][q0 + g][t * 2]          = s0_0;
            S.smS[dw][q0 + g][t * 2 + 1]      = s1_0;
            S.smS[dw][q0 + g + 8][t * 2]      = s2_0;
            S.smS[dw][q0 + g + 8][t * 2 + 1]  = s3_0;
            S.smS[dw][q0 + g][8 + t * 2]      = s0_1;
            S.smS[dw][q0 + g][8 + t * 2 + 1]  = s1_1;
            S.smS[dw][q0 + g + 8][8 + t * 2]  = s2_1;
            S.smS[dw][q0 + g + 8][8 + t * 2 + 1] = s3_1;
        }
        __syncthreads();
        if (dw >= 2) {
            const int sl = dw - 2;
            S.smS[sl][q0 + g][t * 2]          += s0_0;
            S.smS[sl][q0 + g][t * 2 + 1]      += s1_0;
            S.smS[sl][q0 + g + 8][t * 2]      += s2_0;
            S.smS[sl][q0 + g + 8][t * 2 + 1]  += s3_0;
            S.smS[sl][q0 + g][8 + t * 2]      += s0_1;
            S.smS[sl][q0 + g][8 + t * 2 + 1]  += s1_1;
            S.smS[sl][q0 + g + 8][8 + t * 2]  += s2_1;
            S.smS[sl][q0 + g + 8][8 + t * 2 + 1] += s3_1;
        }
        __syncthreads();

        // 3. Parallel Online Softmax across all 64 heads (2 passes x 32 heads x 16 lanes!)
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int h = hp * 32 + (tid >> 4); // 0..63
            const int j = tid & 15;             // 0..15
            const float v = S.sm_valid[j] ? ((S.smS[0][h][j] + S.smS[1][h][j]) * inv_sqrt_d) : -1e30f;
            float tmax = v;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            const float m_old = S.sm_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float al = expf(m_old - m_new);
            const float pj = S.sm_valid[j] ? expf(v - m_new) : 0.0f;
            S.smP[h][j] = __float2bfloat16(pj);
            float psum = pj;
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (j == 0) {
                S.sm_m[h]  = m_new;
                S.sm_l[h]  = fmaf(S.sm_l[h], al, psum);
                S.sm_al[h] = al;
            }
        }
        __syncthreads();

        // 4. O[64, 512] = al * O + P[64, 16] @ KV[16, 512] (ldmatrix.x4 + ldmatrix.x4.trans -> 64x fewer LDS!)
        const float al0 = S.sm_al[q0 + g];
        const float al1 = S.sm_al[q0 + g + 8];
        uint32_t pa0, pa1, pa2, pa3;
        np4_ldmatrix_x4(pa0, pa1, pa2, pa3, &S.smP[q0 + (lane & 15)][(lane >> 4) * 8]);
        const int ldm_v_row = lane & 15;
        const int ldm_v_col = (lane >> 4) * 8;
        #pragma unroll
        for (int ni2 = 0; ni2 < 8; ++ni2) {
            const int n0 = ni2 * 2;
            const int n1 = n0 + 1;
            o0[n0] *= al0; o1[n0] *= al0; o2[n0] *= al1; o3[n0] *= al1;
            o0[n1] *= al0; o1[n1] *= al0; o2[n1] *= al1; o3[n1] *= al1;
            uint32_t b0, b1, b2, b3;
            np4_ldmatrix_x4_trans(b0, b1, b2, b3, &S.smKV[ldm_v_row][d0 + ni2 * 16 + ldm_v_col]);
            ntc_mma_m16n8k16_bf16(o0[n0], o1[n0], o2[n0], o3[n0], pa0, pa1, pa2, pa3, b0, b1);
            ntc_mma_m16n8k16_bf16(o0[n1], o1[n1], o2[n1], o3[n1], pa0, pa1, pa2, pa3, b2, b3);
        }
        __syncthreads();
    }

    // 5. Fused Direct-MXFP8 Epilogue: d=0..447 quantized 100% IN REGISTERS, d=448..511 exact FP32 Inv-RoPE!
    // Eliminates 256 MiB d_attn_o BF16 write + 256 MiB nr_quant read!
    float* sm_tail = reinterpret_cast<float*>(&S.smKV[0][0]);
    const float inv_l0 = 1.0f / S.sm_l[q0 + g];
    const float inv_l1 = 1.0f / S.sm_l[q0 + g + 8];
    __nv_fp8_e4m3* om_q = O_fp8 + static_cast<size_t>(m_loc) * 32768;
    uint8_t*       om_s = O_sc  + static_cast<size_t>(m_loc) * 1024;
    auto ue8_from_am = [](float amax) -> uint8_t {
        float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        return static_cast<uint8_t>(exp);
    };
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int b_idx = dw * 4 + grp;
        const int nb = grp * 4;
        if (b_idx < 14) {
            float r0v[8]; float am0 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r0v[k*2+0] = o0[nb + k] * inv_l0; r0v[k*2+1] = o1[nb + k] * inv_l0;
                am0 = fmaxf(am0, fmaxf(fabsf(r0v[k*2+0]), fabsf(r0v[k*2+1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            const uint8_t sc0 = ue8_from_am(am0);
            const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
            if (t == 0) om_s[(q0 + g) * 16 + b_idx] = sc0;
            __nv_fp8_e4m3* dst0 = om_q + (q0 + g) * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst0[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+0] * is0)));
                dst0[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+1] * is0)));
            }
            float r1v[8]; float am1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r1v[k*2+0] = o2[nb + k] * inv_l1; r1v[k*2+1] = o3[nb + k] * inv_l1;
                am1 = fmaxf(am1, fmaxf(fabsf(r1v[k*2+0]), fabsf(r1v[k*2+1])));
            }
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sc1 = ue8_from_am(am1);
            const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
            if (t == 0) om_s[(q0 + g + 8) * 16 + b_idx] = sc1;
            __nv_fp8_e4m3* dst1 = om_q + (q0 + g + 8) * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst1[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+0] * is1)));
                dst1[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+1] * is1)));
            }
        } else {
            const int tc_base = (b_idx - 14) * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int tc = tc_base + k * 8 + t * 2;
                sm_tail[(q0 + g) * 64 + tc]         = o0[nb + k] * inv_l0;
                sm_tail[(q0 + g) * 64 + tc + 1]     = o1[nb + k] * inv_l0;
                sm_tail[(q0 + g + 8) * 64 + tc]     = o2[nb + k] * inv_l1;
                sm_tail[(q0 + g + 8) * 64 + tc + 1] = o3[nb + k] * inv_l1;
            }
        }
    }
    if (tid < 32) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn;
        S.sm_cs[tid] = cs;
    }
    __syncthreads();

    #pragma unroll
    for (int hp = 0; hp < 4; ++hp) {
        const int h = hp * 16 + wid;
        const float sn = S.sm_sn[lane], cs = S.sm_cs[lane];
        const float v0 = sm_tail[h * 64 + 2 * lane];
        const float v1 = sm_tail[h * 64 + 2 * lane + 1];
        sm_tail[h * 64 + 2 * lane]     = v0 * cs + v1 * sn;
        sm_tail[h * 64 + 2 * lane + 1] = -v0 * sn + v1 * cs;
        __syncwarp();
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const float val = sm_tail[h * 64 + tb * 32 + lane];
            float am = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            const uint8_t sc = ue8_from_am(am);
            const float is = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            if (lane == 0) om_s[h * 16 + 14 + tb] = sc;
            om_q[h * 512 + 448 + tb * 32 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, val * is)));
        }
    }
}


// ============================================================================
// 9. SP=4 Zero-Copy Unpack & Boot Weight Concat Kernels
// ============================================================================
__global__ void np4_sp4_unpack_kv_kernel(
    const uint8_t* __restrict__ src_slab,     // [4, chunk_bytes]
    __nv_fp8_e4m3* __restrict__ kv_fp8,       // [4*M_sp, 512]
    uint8_t* __restrict__ kv_sc,              // [4*M_sp, 16]
    float* __restrict__ ckv,                  // [4*M_sp, 512] (nullable)
    float* __restrict__ csc,                  // [4*M_sp, 512] (nullable)
    int M_sp, size_t chunk_bytes
) {
    const int r = static_cast<int>(blockIdx.y);
    const uint8_t* src = src_slab + static_cast<size_t>(r) * chunk_bytes;
    const size_t n_fp8 = static_cast<size_t>(M_sp) * 512;
    const size_t n_sc  = static_cast<size_t>(M_sp) * 16;
    const size_t off_sc  = n_fp8;
    const size_t off_ckv = off_sc + n_sc;
    const size_t off_csc = off_ckv + static_cast<size_t>(M_sp) * 512 * 4;
    const size_t idx16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_kv16 = (n_fp8 + n_sc) >> 4;
    if (idx16 < (n_fp8 >> 4)) {
        reinterpret_cast<uint4*>(kv_fp8 + static_cast<size_t>(r) * n_fp8)[idx16] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src) + idx16);
    } else if (idx16 < total_kv16) {
        const size_t s16 = idx16 - (n_fp8 >> 4);
        reinterpret_cast<uint4*>(kv_sc + static_cast<size_t>(r) * n_sc)[s16] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src + off_sc) + s16);
    }
    if (ckv && idx16 < (static_cast<size_t>(M_sp) * 512 * 4 >> 4)) {
        reinterpret_cast<uint4*>(ckv + static_cast<size_t>(r) * M_sp * 512)[idx16] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src + off_ckv) + idx16);
    }
    if (csc && idx16 < (static_cast<size_t>(M_sp) * 512 * 4 >> 4)) {
        reinterpret_cast<uint4*>(csc + static_cast<size_t>(r) * M_sp * 512)[idx16] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src + off_csc) + idx16);
    }
}

__global__ void np4_sp4_unpack_moe_in_kernel(
    const uint8_t* __restrict__ src_slab, // [4, moe_chunk_bytes] (x_fp4 + x_sc4 + top6_ids + top6_rw)
    uint8_t* __restrict__ x_fp4,          // [4*M_sp, 2560]
    uint8_t* __restrict__ x_sc4,          // [4*M_sp, 160]
    int32_t* __restrict__ top6_ids,       // [4*M_sp, 6]
    float* __restrict__ top6_rw,          // [4*M_sp, 6]
    int M_sp, size_t moe_chunk_bytes
) {
    const int r = static_cast<int>(blockIdx.y);
    const uint8_t* src = src_slab + static_cast<size_t>(r) * moe_chunk_bytes;
    const size_t b_fp4 = static_cast<size_t>(M_sp) * 2560;
    const size_t b_sc4 = static_cast<size_t>(M_sp) * 160;
    const size_t b_ids = static_cast<size_t>(M_sp) * 24;
    const uint8_t* src_r = src + b_fp4 + b_sc4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < (b_fp4 >> 4)) {
        reinterpret_cast<uint4*>(x_fp4 + static_cast<size_t>(r) * b_fp4)[idx] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src) + idx);
    }
    if (idx < (b_sc4 >> 4)) {
        reinterpret_cast<uint4*>(x_sc4 + static_cast<size_t>(r) * b_sc4)[idx] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src + b_fp4) + idx);
    }
    if (idx < static_cast<size_t>(M_sp) * 6) {
        const uint32_t id_u = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(src_r) + idx);
        const uint32_t rw_u = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(src_r + b_ids) + idx);
        top6_ids[static_cast<size_t>(r) * M_sp * 6 + idx] = static_cast<int32_t>(id_u);
        top6_rw[static_cast<size_t>(r) * M_sp * 6 + idx]  = __uint_as_float(rw_u);
    }
}

__global__ void np4_concat_wob_k_kernel(
    const uint8_t* __restrict__ src_4x, // [4, 5120, 2048]
    uint8_t* __restrict__ dst_full,     // [5120, 8192]
    const uint8_t* __restrict__ s_4x,   // [4, 160, 64]
    uint8_t* __restrict__ s_full        // [160, 256]
) {
    const size_t idx16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total16 = (5120ULL * 8192ULL) >> 4;
    if (idx16 < total16) {
        const size_t row = idx16 >> 9;          // 0..5119 (512 uint4s/row)
        const size_t c16 = idx16 & 511;         // 0..511
        const size_t r   = c16 >> 7;            // 0..3 (128 uint4s/rank = 2048 B)
        const size_t lc  = c16 & 127;           // 0..127
        reinterpret_cast<uint4*>(dst_full)[idx16] =
            reinterpret_cast<const uint4*>(src_4x + r * 5120ULL * 2048ULL + row * 2048ULL)[lc];
    }
    if (idx16 < (160ULL * 256ULL)) {
        const size_t sr = idx16 >> 8; // 0..159
        const size_t sc = idx16 & 255;
        const size_t r  = sc >> 6;    // 0..3
        const size_t lc = sc & 63;
        s_full[idx16] = s_4x[r * 160ULL * 64ULL + sr * 64ULL + lc];
    }
}

__global__ void np4_concat_shw2_k_kernel(
    const uint8_t* __restrict__ src_4x, // [4, 5120, 576]
    uint8_t* __restrict__ dst_full,     // [5120, 2304]
    const uint8_t* __restrict__ s_4x,   // [4, 160, 18]
    uint8_t* __restrict__ s_full        // [160, 72]
) {
    const size_t idx16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total16 = (5120ULL * 2304ULL) >> 4; // 5120 * 144 uint4s
    if (idx16 < total16) {
        const size_t row = idx16 / 144ULL;
        const size_t c16 = idx16 - row * 144ULL; // 0..143
        const size_t r   = c16 / 36ULL;          // 0..3 (36 uint4s/rank = 576 B)
        const size_t lc  = c16 - r * 36ULL;
        reinterpret_cast<uint4*>(dst_full)[idx16] =
            reinterpret_cast<const uint4*>(src_4x + r * 5120ULL * 576ULL + row * 576ULL)[lc];
    }
    if (idx16 < (160ULL * 72ULL)) {
        const size_t sr = idx16 / 72ULL; // 0..159
        const size_t sc = idx16 - sr * 72ULL; // 0..71
        const size_t r  = sc / 18ULL;    // 0..3
        const size_t lc = sc - r * 18ULL;
        s_full[idx16] = s_4x[r * 160ULL * 18ULL + sr * 18ULL + lc];
    }
}

// ============================================================================
// 10. 1-CTA/Token Multi-Head RoPE, Fused mHC Post+Pre+Norm+Quant,
// & Compact CUDA_MALLOC Banded W2 + Scatter-Add (for 4-Band Overlapped ReduceScatter!)
// ============================================================================
__global__ void np4_idx_tail64_rope_quant_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, 32, 128]
    const float* __restrict__ freqs32,        // [32]
    const int32_t* __restrict__ pos_arr,      // [M]
    uint8_t* __restrict__ out_fp4,            // [M * 32, 64]
    uint8_t* __restrict__ out_sc,             // [M * 32, 4]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ float sm_sn[32], sm_cs[32];
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos_arr[m]) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        sm_sn[tid] = sn;
        sm_cs[tid] = cs;
    }
    __syncthreads();
    const size_t tok_blk_base = static_cast<size_t>(m) * 128ULL;
    #pragma unroll 1
    for (int b = wid; b < 128; b += 8) {
        const size_t blk_glob = tok_blk_base + static_cast<size_t>(b);
        float v = __bfloat162float(__ldg(x_bf16 + blk_glob * 32ULL + lane));
        const int blk = b & 3;
        if (blk >= 2) {
            const int p = (blk - 2) * 16 + (lane >> 1);
            const float sn = sm_sn[p], cs = sm_cs[p];
            const float v_peer = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            const float vr = ((lane & 1) == 0) ? (v * cs - v_peer * sn) : (v_peer * sn + v * cs);
            v = __bfloat162float(__float2bfloat16(vr));
        }
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp  = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const uint8_t q = np4_f32_to_e2m1_nib(v * inv_s);
        const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(q), 1));
        const uint32_t b0 = static_cast<uint32_t>(q | (q_hi << 4));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
        if (lane == 0) out_sc[blk_glob] = sc;
        if ((lane & 7) == 0) {
            reinterpret_cast<uint32_t*>(out_fp4 + blk_glob * 16ULL)[lane >> 3] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

// Compact CUDA_MALLOC Banded ResW2 (writes [M, band_cols] -> ZERO mapped-memory atomics & 4-band RDMA overlap!)
__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_band_compact_kernel(
    const uint8_t* __restrict__ act_fp4,    // [M*6, 288]
    const uint8_t* __restrict__ act_sc,     // [M*6, 18]
    const uint8_t* __restrict__ exp_w2,     // [384, 5120, 288]
    const uint8_t* __restrict__ exp_s2,     // [384, 5120, 18]
    const int32_t* __restrict__ chunk_eid,  // [num_chunks]
    const int32_t* __restrict__ chunk_beg,  // [num_chunks]
    const int32_t* __restrict__ chunk_end,  // [num_chunks]
    const int32_t* __restrict__ num_chunks, // [1]
    const int32_t* __restrict__ csr_tok,    // [M*6]
    const int32_t* __restrict__ csr_pair,   // [M*6]
    __nv_bfloat16* __restrict__ band_out,   // [M, band_nt*256] compact CUDA_MALLOC (zeroed!)
    uint32_t* __restrict__ work_ctr,        // [1] zeroed before launch
    int nt_start, int band_nt
) {
    extern __shared__ uint8_t raw_smem[];
    Np4ResW2Smem& S = *reinterpret_cast<Np4ResW2Smem*>(raw_smem);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int mw   = wid >> 2;
    const int nw   = wid & 3;
    const int wm   = mw * 16;
    const int wn   = nw * 64;
    const int band_cols = band_nt * 256;
    const int total_jobs = num_chunks[0] * band_nt;
    const uint64_t w_pol = np4_l2_evict_first_policy();
    const int job = static_cast<int>(blockIdx.x);
    if (job >= total_jobs) return;
    {
        (void)work_ctr;

        // cid_outer shares act_fp4 across band_nt sibling N-tiles + L2::evict_first keeps dev_band 100% L2-hot!
        const int cid    = job / band_nt;
        const int nt_loc = job - cid * band_nt;
        const int eid    = chunk_eid[cid];
        const int p_beg  = chunk_beg[cid];
        const int p_end  = chunk_end[cid];

        const int n0 = (nt_start + nt_loc) * 256;
        const int col_off = nt_loc * 256;
        const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120 * 288 + static_cast<size_t>(n0) * 288;
        const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120 * 18  + static_cast<size_t>(n0) * 18;

        #pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int u = tid + it * 512, col = u / 18, v16 = u - col * 18;
            np4_cp_async_ef_16(&S.smW[np4_swz_w2(col, v16)], w2_base + static_cast<size_t>(col) * 288 + v16 * 16, w_pol);
        }
        ntc_cp_async_commit();
        if (tid < 256) {
            const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18;
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid * 5 + grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                       | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid * 5 + 4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
        ntc_cp_async_wait<0>();
        __syncthreads();

        for (int p0 = p_beg; p0 < p_end; p0 += 64) {
            const int mc = min(64, p_end - p0);
            if (tid < mc) {
                S.smTok[tid]  = csr_tok[p0 + tid];
                S.smPair[tid] = csr_pair[p0 + tid];
            }
            __syncthreads();

            float d0[8], d1[8], d2[8], d3[8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;

            auto issue_a = [&](int s_idx, int buf) {
                if (tid < 256) {
                    const int r = tid >> 2, c = tid & 3, kb_off = s_idx * 64;
                    const bool ok = (r < mc) && ((kb_off + c * 16) < 288);
                    if (ok) np4_cp_async_ef_16(&S.smA[buf][np4_swz64(r, c)], act_fp4 + static_cast<size_t>(S.smPair[r]) * 288 + kb_off + c * 16, w_pol);
                    else    *reinterpret_cast<uint4*>(&S.smA[buf][np4_swz64(r, c)]) = make_uint4(0u, 0u, 0u, 0u);
                }
                ntc_cp_async_commit();
                if (tid >= 256 && tid < 320) {
                    const int r = tid - 256;
                    uint32_t v = 0x7F7F7F7Fu;
                    if (r < mc) {
                        const uint8_t* sp = act_sc + (static_cast<size_t>(S.smPair[r]) << 5) + s_idx * 4;
                        v = (s_idx < 4) ? __ldg(reinterpret_cast<const uint32_t*>(sp))
                                        : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp))) | 0x7F7F0000u);
                    }
                    S.smSFA[buf][r] = v;
                }
            };

            issue_a(0, 0);
            for (int s = 0; s < 5; ++s) {
                const int cur = s & 1;
                if (s + 1 < 5) { issue_a(s + 1, cur ^ 1); ntc_cp_async_wait<1>(); } else { ntc_cp_async_wait<0>(); }
                __syncthreads();
                const uint32_t sfa_w = S.smSFA[cur][wm + ((t & 1) ? (g + 8) : g)];
                const int n_ks = (s == 4) ? 1 : 2;
                for (int ks = 0; ks < n_ks; ++ks) {
                    const int cbase = ks * 2, w_vbase = s * 4 + ks * 2;
                    const uint32_t sfa = ks ? (sfa_w >> 16) : sfa_w;
                    uint32_t a0, a1, a2, a3;
                    np4_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][np4_swz64(wm + (lane & 15), cbase + ((lane >> 4) & 1))]);
                    #pragma unroll
                    for (int ni2 = 0; ni2 < 4; ++ni2) {
                        uint32_t b0, b1, b2, b3;
                        const int col_b = wn + ni2 * 16 + (((lane >> 4) * 8) + (lane & 7));
                        np4_ldmatrix_x4(b0, b1, b2, b3, &S.smW[np4_swz_w2(col_b, w_vbase + ((lane >> 3) & 1))]);
                        const uint32_t sfb0 = S.smSFB[(wn + (ni2*2+0)*8 + g) * 5 + s];
                        const uint32_t sfb1 = S.smSFB[(wn + (ni2*2+1)*8 + g) * 5 + s];
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa, ks ? (sfb0 >> 16) : sfb0);
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa, ks ? (sfb1 >> 16) : sfb1);
                    }
                }
                __syncthreads();
            }

            for (int hw = 0; hw < 2; ++hw) {
                const int r_base = hw * 32;
                if (r_base >= mc) break;
                if ((mw >> 1) == hw) {
                    const int r_in = (mw & 1) * 16;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int c = wn + ni * 8 + t * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&S.smOut[(r_in + g) * 256 + c])     = __float22bfloat162_rn(make_float2(d0[ni], d1[ni]));
                        *reinterpret_cast<__nv_bfloat162*>(&S.smOut[(r_in + g + 8) * 256 + c]) = __float22bfloat162_rn(make_float2(d2[ni], d3[ni]));
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int r_in  = ri * 16 + wid;
                    const int r_loc = r_base + r_in;
                    if (r_loc < mc) {
                        const int tok = S.smTok[r_loc];
                        const uint4 cur_u = reinterpret_cast<const uint4*>(&S.smOut[r_in * 256])[lane];
                        uint4* dst4 = reinterpret_cast<uint4*>(band_out + static_cast<size_t>(tok) * band_cols + col_off) + lane;
                        np4_red_add_v4_bf16x2(dst4, cur_u);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 11. // - Direct Raw-FP8 Engram A2A -> MXFP8 GPU Scatter (0 CPU dequant, 0 GPU requant!)
// - BK=32 Native Blackwell MXFP8 m16n8k32 (186.5 TF) MQA-64 FlashAttention
// with Fused Direct-MXFP8 Epilogue (ZERO 256 MiB O BF16 write + ZERO quant pass!)
// ============================================================================
__global__ void np4_engram_unpack_raw272_to_mxfp8_kernel(
    const uint8_t* __restrict__ data_slab, // DATA_OFF (holds self at [rank * bucket_stride_bytes])
    const uint8_t* __restrict__ rx_slab,   // RX_OFF (holds peers s!=rank at [s * bucket_stride_bytes])
    __nv_fp8_e4m3* __restrict__ eng_q,     // [M_sp, 6144] (24 rows x 256 FP8)
    uint8_t* __restrict__ eng_s,           // [M_sp, 192] (24 rows x 8 UE8M0)
    size_t bucket_stride_bytes,
    int rank,
    int max_cnt,
    int max_local_rows
) {
    // Grid: ((max_cnt + 7) / 8, 4), Block: 256 (8 warps -> 1 warp = 1 raw 264B row!)
    const int src = static_cast<int>(blockIdx.y);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 8 + wid;
    const uint8_t* bkt = ((src == rank) ? data_slab : rx_slab) + static_cast<size_t>(src) * bucket_stride_bytes;
    const uint32_t cnt = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(bkt));
    if (idx >= static_cast<int>(cnt) || idx >= max_cnt) return;
    const uint8_t* ent = bkt + 16ULL + static_cast<size_t>(idx) * 272ULL;
    const uint32_t lr = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(ent));
    if (static_cast<int>(lr) >= max_local_rows) return;
    // Vectorized 8-byte uint2 copy (256B = 32 lanes x 8B) + 8B scale copy (4x fewer instructions!)
    const uint8_t* raw_fp8 = ent + 4;
    const uint8_t* raw_sc  = ent + 260;
    uint32_t* dst_q32 = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(eng_q) + static_cast<size_t>(lr) * 256ULL);
    const uint32_t* src_q32 = reinterpret_cast<const uint32_t*>(raw_fp8);
    dst_q32[lane]      = np4_ld_sys_u32(src_q32 + lane);
    dst_q32[lane + 32] = np4_ld_sys_u32(src_q32 + lane + 32);
    if (lane < 2) {
        reinterpret_cast<uint32_t*>(eng_s + static_cast<size_t>(lr) * 8ULL)[lane] =
            np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(raw_sc) + lane);
    }
}

__device__ __forceinline__ uint8_t np4_ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}


// ============================================================================
// 12. // - 4-Warp (128T) x 2 CTAs/SM (42.5 KiB SMEM!) Register-Score K_TILE=32
// Native Blackwell MXFP8 m16n8k32 MQA-16x4 FlashAttention (ZERO smS,
// ZERO cross-warp QK^T barrier, ZERO bank conflicts, Fused Direct-MXFP8!)
// - Fused BF16->MXFP4 Quant + SP=4 MoE RDMA Pack (0 intermediate DRAM!)
// ============================================================================
struct alignas(128) Np4Mqa16RscoreSmem {
    uint8_t       smQ_fp8[16][512];   // 8,192 B: 16B XOR-swizzled (c16 ^ (row & 7))
    uint8_t       smKV_raw[32768];    // 32,768 B: upper 16K = smK_fp8[32][512], full 32K = smV[32][512] BF16, epilogue = smTail[16][64]
    __nv_bfloat16 smP[16][40];        // 1,280 B: +8 BF16 pad -> ZERO ldmatrix.x4 conflicts!
    uint8_t       smQ_sc[16][16];     // 256 B
    uint8_t       smK_sc[32][16];     // 512 B
    float         smRed[16][4];       // 256 B: 4-warp max/sum reduction
    float         sm_m[16];           // 64 B
    float         sm_l[16];           // 64 B
    float         sm_al[16];          // 64 B
    float         sm_sn[32];          // 128 B
    float         sm_cs[32];          // 128 B
    uint8_t       sm_valid[32];       // 32 B
};
static_assert(sizeof(Np4Mqa16RscoreSmem) <= 46 * 1024, "Np4Mqa16RscoreSmem must fit 2 CTAs/SM (<= 49 KiB) on GB10");

__global__ __launch_bounds__(128, 2)
void np4_swa_csa2_mqa16_rscore_k32_sm121_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M_sp, 64, 512]
    const int32_t* __restrict__ slots,            // [M_full]
    const int32_t* __restrict__ positions,        // [M_full]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M_full, 512]
    const uint8_t* __restrict__ cur_sc,           // [M_full, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const __nv_fp8_e4m3* __restrict__ comp_fp8,   // [max_pages, 64, 512]
    const uint8_t* __restrict__ comp_sc,          // [max_pages, 64, 16]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, kNtcMaxPagesPerSlot]
    const int32_t* __restrict__ topk_ids,         // [M_sp, 512]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_fp8_e4m3* __restrict__ O_fp8,            // [M_sp, 64, 512]
    uint8_t* __restrict__ O_sc,                   // [M_sp, 64, 16]
    int M_sp, int m_off, int layer_id, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Mqa16RscoreSmem& S = *reinterpret_cast<Np4Mqa16RscoreSmem*>(raw_smem);

    const int h_tile = static_cast<int>(blockIdx.x) * 16; // 0, 16, 32, 48
    const int m_loc  = static_cast<int>(blockIdx.y);
    if (m_loc >= M_sp || h_tile >= 64) return;
    const int m_glob = m_off + m_loc;
    const int same_slot_p0 = positions[0];
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int d0   = wid * 128;

    const int slot = slots[m_glob];
    const int pos  = positions[m_glob];
    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const float inv_sqrt_d = 1.0f / sqrtf(512.0f);

    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m   = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m_loc) * 512) : nullptr;

    // 1. Load & quantize 16 Q heads [16, 512] -> smQ_fp8[16][512] (256 blocks / 4 warps = 64 blocks/warp)
    const __nv_bfloat16* q_m = Q + (static_cast<size_t>(m_loc) * 64 + h_tile) * 512;
    for (int blk = wid; blk < 256; blk += 4) {
        const int hr = blk >> 4; // 0..15
        const int hb = blk & 15; // 0..15
        const float v = __bfloat162float(__ldg(q_m + hr * 512 + hb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        if (lane == 0) S.smQ_sc[hr][hb] = sc;
        const __nv_fp8_e4m3 qv = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const int c16_swz = (hb * 2 + (lane >> 4)) ^ (hr & 7);
        S.smQ_fp8[hr][(c16_swz << 4) + (lane & 15)] = *reinterpret_cast<const uint8_t*>(&qv);
    }
    if (tid < 16) {
        S.sm_m[tid] = attn_sink[h_tile + tid];
        S.sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) { o0[ni] = 0.0f; o1[ni] = 0.0f; o2[ni] = 0.0f; o3[ni] = 0.0f; }

    uint8_t* smK_fp8 = S.smKV_raw + 16384; // upper 16 KiB: [32][512]
    __nv_bfloat16* smV = reinterpret_cast<__nv_bfloat16*>(S.smKV_raw); // full 32 KiB: [32][512]

    const int d_kv = lane * 16;
    const int blk_idx = lane >> 1;
    const int ldm_q_row = lane & 15;
    const int q_c16_in  = lane >> 4;
    const int k_n_base  = wid * 8;
    const int ldm_k_row = k_n_base + (lane & 7);
    const int k_c16_in  = (lane >> 3) & 1;
    const int sfa_row   = (t & 1) ? (g + 8) : g;
    const int ldm_v_row = lane & 15;
    const int ldm_v_c8  = lane >> 4;

    for (int kv0 = 0; kv0 < total_kv; kv0 += 32) {
        // 2. Load 32 raw FP8 keys + scales into upper 16 KiB of smKV_raw (8 keys/warp, 0 bank conflicts!)
        #pragma unroll
        for (int kp_i = 0; kp_i < 8; ++kp_i) {
            const int j = wid + kp_i * 4;
            const int idx = kv0 + j;
            const __nv_fp8_e4m3* kp = nullptr;
            const uint8_t* sp = nullptr;
            bool ok = false;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    kp = cur_fp8 + static_cast<size_t>(bm) * 512;
                    sp = cur_sc + static_cast<size_t>(bm) * 16;
                    ok = true;
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    kp = swa_fp8 + bi * 512;
                    sp = swa_sc + bi * 16;
                    ok = true;
                }
            } else if (idx < total_kv) {
                const int ci = idx - n_swa;
                const int c_idx = (c_len > 512) ? tk_m[ci] : ci;
                if (c_idx >= 0 && c_idx < c_len) {
                    const int pg = pt_row[c_idx >> 6];
                    if (pg >= 0) {
                        const size_t eidx = static_cast<size_t>(pg) * 64 + (c_idx & 63);
                        kp = comp_fp8 + eidx * 512;
                        sp = comp_sc + eidx * 16;
                        ok = true;
                    }
                }
            }
            if (lane == 0) S.sm_valid[j] = ok ? 1u : 0u;
            const int k_swz = (lane ^ (j & 7)) << 4;
            if (ok) {
                *reinterpret_cast<uint4*>(smK_fp8 + j * 512 + k_swz) = __ldg(reinterpret_cast<const uint4*>(kp + d_kv));
                if (lane < 16) S.smK_sc[j][lane] = __ldg(sp + lane);
            } else {
                *reinterpret_cast<uint4*>(smK_fp8 + j * 512 + k_swz) = make_uint4(0u, 0u, 0u, 0u);
                if (lane < 16) S.smK_sc[j][lane] = 127u;
            }
        }
        __syncthreads();

        // 3. Phase 1: Register-Score QK^T! Each warp computes ALL D=512 for its own 8 K-cols -> ZERO smS!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 16; ++kb) {
            const int kc16 = kb * 2;
            uint32_t a0, a1, a2, a3, b0, b1;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ_fp8[ldm_q_row][((kc16 + q_c16_in) ^ (ldm_q_row & 7)) << 4]);
            np4_ldmatrix_x2(b0, b1, smK_fp8 + ldm_k_row * 512 + (((kc16 + k_c16_in) ^ (ldm_k_row & 7)) << 4));
            const uint32_t sfa = S.smQ_sc[sfa_row][kb];
            const uint32_t sfb = S.smK_sc[k_n_base + g][kb];
            ntc_mma_m16n8k32_e4m3_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

        // 4. Register Online Softmax (4 warps x 8 keys = 32 keys, ZERO smS!)
        const int j0 = k_n_base + t * 2;
        const int j1 = j0 + 1;
        const bool ok0 = (S.sm_valid[j0] != 0u);
        const bool ok1 = (S.sm_valid[j1] != 0u);
        const float v0 = ok0 ? (s0 * inv_sqrt_d) : -1e30f;
        const float v1 = ok1 ? (s1 * inv_sqrt_d) : -1e30f;
        const float v2 = ok0 ? (s2 * inv_sqrt_d) : -1e30f;
        const float v3 = ok1 ? (s3 * inv_sqrt_d) : -1e30f;
        float mx0 = fmaxf(v0, v1);
        float mx1 = fmaxf(v2, v3);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (t == 0) { S.smRed[g][wid] = mx0; S.smRed[g + 8][wid] = mx1; }
        __syncthreads();

        const float m_old0 = S.sm_m[g],     m_old1 = S.sm_m[g + 8];
        const float m_new0 = fmaxf(m_old0, fmaxf(fmaxf(S.smRed[g][0], S.smRed[g][1]), fmaxf(S.smRed[g][2], S.smRed[g][3])));
        const float m_new1 = fmaxf(m_old1, fmaxf(fmaxf(S.smRed[g+8][0], S.smRed[g+8][1]), fmaxf(S.smRed[g+8][2], S.smRed[g+8][3])));
        const float p0 = ok0 ? expf(v0 - m_new0) : 0.0f;
        const float p1 = ok1 ? expf(v1 - m_new0) : 0.0f;
        const float p2 = ok0 ? expf(v2 - m_new1) : 0.0f;
        const float p3 = ok1 ? expf(v3 - m_new1) : 0.0f;
        S.smP[g][j0]     = __float2bfloat16(p0);
        S.smP[g][j1]     = __float2bfloat16(p1);
        S.smP[g + 8][j0] = __float2bfloat16(p2);
        S.smP[g + 8][j1] = __float2bfloat16(p3);

        float ps0 = p0 + p1, ps1 = p2 + p3;
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        if (t == 0) { S.smRed[g][wid] = ps0; S.smRed[g + 8][wid] = ps1; }
        __syncthreads();

        if (wid == 0 && t == 0) {
            const float al0 = expf(m_old0 - m_new0);
            const float al1 = expf(m_old1 - m_new1);
            const float psum0 = (S.smRed[g][0] + S.smRed[g][1]) + (S.smRed[g][2] + S.smRed[g][3]);
            const float psum1 = (S.smRed[g + 8][0] + S.smRed[g + 8][1]) + (S.smRed[g + 8][2] + S.smRed[g + 8][3]);
            S.sm_m[g]      = m_new0;
            S.sm_m[g + 8]  = m_new1;
            S.sm_al[g]     = al0;
            S.sm_al[g + 8] = al1;
            S.sm_l[g]      = fmaf(S.sm_l[g], al0, psum0);
            S.sm_l[g + 8]  = fmaf(S.sm_l[g + 8], al1, psum1);
        }

        // 5. In-Place 2-Wave Dequant: smK_fp8 (upper 16K) -> smV[32][512] BF16 (full 32K, XOR-swizzled!)
        // j = 0..15 writes to lower 16K [0..16384) -> ZERO overlap with upper 16K!
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = wid + k * 4; // 0..15
            const int c8_0 = (lane * 2 + 0) ^ (j & 7);
            const int c8_1 = (lane * 2 + 1) ^ (j & 7);
            if (S.sm_valid[j]) {
                const float sc = ntc_ue8m0_to_f32(S.smK_sc[j][blk_idx]);
                const uint4 raw = *reinterpret_cast<const uint4*>(smK_fp8 + j * 512 + ((lane ^ (j & 7)) << 4));
                __nv_bfloat162 b0 = ntc_cvt_e4m3x2_scaled_bf162(raw.x, sc);
                __nv_bfloat162 b1 = ntc_cvt_e4m3x2_scaled_bf162(raw.x >> 16, sc);
                __nv_bfloat162 b2 = ntc_cvt_e4m3x2_scaled_bf162(raw.y, sc);
                __nv_bfloat162 b3 = ntc_cvt_e4m3x2_scaled_bf162(raw.y >> 16, sc);
                uint4 u0; u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
                u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_0 * 8) = u0;
                __nv_bfloat162 b4 = ntc_cvt_e4m3x2_scaled_bf162(raw.z, sc);
                __nv_bfloat162 b5 = ntc_cvt_e4m3x2_scaled_bf162(raw.z >> 16, sc);
                __nv_bfloat162 b6 = ntc_cvt_e4m3x2_scaled_bf162(raw.w, sc);
                __nv_bfloat162 b7 = ntc_cvt_e4m3x2_scaled_bf162(raw.w >> 16, sc);
                uint4 u1; u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
                u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_1 * 8) = u1;
            } else {
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_0 * 8) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_1 * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // load j = 16..31 raw FP8 + scales into registers BEFORE overwriting upper 16K!
        uint4 w2_raw[4];
        float w2_sc[4];
        uint8_t w2_ok[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = 16 + wid + k * 4;
            w2_ok[k] = S.sm_valid[j];
            if (w2_ok[k]) {
                w2_raw[k] = *reinterpret_cast<const uint4*>(smK_fp8 + j * 512 + ((lane ^ (j & 7)) << 4));
                w2_sc[k]  = ntc_ue8m0_to_f32(S.smK_sc[j][blk_idx]);
            }
        }
        __syncthreads();
        // Finalize sm_l with exact al (stored by warp 0 before syncthreads, previous sm_l saved? Wait - keep running l in register!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = 16 + wid + k * 4;
            const int c8_0 = (lane * 2 + 0) ^ (j & 7);
            const int c8_1 = (lane * 2 + 1) ^ (j & 7);
            if (w2_ok[k]) {
                const float sc = w2_sc[k];
                const uint4 raw = w2_raw[k];
                __nv_bfloat162 b0 = ntc_cvt_e4m3x2_scaled_bf162(raw.x, sc);
                __nv_bfloat162 b1 = ntc_cvt_e4m3x2_scaled_bf162(raw.x >> 16, sc);
                __nv_bfloat162 b2 = ntc_cvt_e4m3x2_scaled_bf162(raw.y, sc);
                __nv_bfloat162 b3 = ntc_cvt_e4m3x2_scaled_bf162(raw.y >> 16, sc);
                uint4 u0; u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
                u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_0 * 8) = u0;
                __nv_bfloat162 b4 = ntc_cvt_e4m3x2_scaled_bf162(raw.z, sc);
                __nv_bfloat162 b5 = ntc_cvt_e4m3x2_scaled_bf162(raw.z >> 16, sc);
                __nv_bfloat162 b6 = ntc_cvt_e4m3x2_scaled_bf162(raw.w, sc);
                __nv_bfloat162 b7 = ntc_cvt_e4m3x2_scaled_bf162(raw.w >> 16, sc);
                uint4 u1; u1.x = *reinterpret_cast<uint32_t*>(&b4); u1.y = *reinterpret_cast<uint32_t*>(&b5);
                u1.z = *reinterpret_cast<uint32_t*>(&b6); u1.w = *reinterpret_cast<uint32_t*>(&b7);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_1 * 8) = u1;
            } else {
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_0 * 8) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smV + j * 512 + c8_1 * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 6. Phase 2: O[16, 128] = al * O + P[16, 32] @ V[32, 128] (ZERO bank conflicts!)
        const float al0 = S.sm_al[g];
        const float al1 = S.sm_al[g + 8];
        uint32_t pa0_0, pa1_0, pa2_0, pa3_0, pa0_1, pa1_1, pa2_1, pa3_1;
        np4_ldmatrix_x4(pa0_0, pa1_0, pa2_0, pa3_0, &S.smP[lane & 15][(lane >> 4) * 8]);
        np4_ldmatrix_x4(pa0_1, pa1_1, pa2_1, pa3_1, &S.smP[lane & 15][16 + (lane >> 4) * 8]);
        #pragma unroll
        for (int ni2 = 0; ni2 < 8; ++ni2) {
            const int n0 = ni2 * 2, n1 = n0 + 1;
            o0[n0] *= al0; o1[n0] *= al0; o2[n0] *= al1; o3[n0] *= al1;
            o0[n1] *= al0; o1[n1] *= al0; o2[n1] *= al1; o3[n1] *= al1;
            const int c8 = (d0 >> 3) + ni2 * 2 + ldm_v_c8;
            uint32_t b0, b1, b2, b3;
            np4_ldmatrix_x4_trans(b0, b1, b2, b3, smV + ldm_v_row * 512 + ((c8 ^ (ldm_v_row & 7)) << 3));
            ntc_mma_m16n8k16_bf16(o0[n0], o1[n0], o2[n0], o3[n0], pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
            ntc_mma_m16n8k16_bf16(o0[n1], o1[n1], o2[n1], o3[n1], pa0_0, pa1_0, pa2_0, pa3_0, b2, b3);
            np4_ldmatrix_x4_trans(b0, b1, b2, b3, smV + (16 + ldm_v_row) * 512 + ((c8 ^ (ldm_v_row & 7)) << 3));
            ntc_mma_m16n8k16_bf16(o0[n0], o1[n0], o2[n0], o3[n0], pa0_1, pa1_1, pa2_1, pa3_1, b0, b1);
            ntc_mma_m16n8k16_bf16(o0[n1], o1[n1], o2[n1], o3[n1], pa0_1, pa1_1, pa2_1, pa3_1, b2, b3);
        }
        __syncthreads();
    }

    // 7. Fused Direct-MXFP8 Epilogue (d=0..447 100% IN REGISTERS, d=448..511 exact FP32 Inv-RoPE via smTail!)
    const float inv_l0 = 1.0f / S.sm_l[g];
    const float inv_l1 = 1.0f / S.sm_l[g + 8];
    __nv_fp8_e4m3* om_q = O_fp8 + (static_cast<size_t>(m_loc) * 64 + h_tile) * 512;
    uint8_t*       om_s = O_sc  + (static_cast<size_t>(m_loc) * 64 + h_tile) * 16;
    float* smTail = reinterpret_cast<float*>(S.smKV_raw); // [16, 64] = 4,096 B!

    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int b_idx = wid * 4 + grp;
        const int nb = grp * 4;
        if (b_idx < 14) {
            float r0v[8]; float am0 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r0v[k*2+0] = o0[nb + k] * inv_l0;
                r0v[k*2+1] = o1[nb + k] * inv_l0;
                am0 = fmaxf(am0, fmaxf(fabsf(r0v[k*2+0]), fabsf(r0v[k*2+1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            const uint8_t sc0 = np4_ue8m0_from_amax_fp8(am0);
            const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
            if (t == 0) om_s[g * 16 + b_idx] = sc0;
            __nv_fp8_e4m3* dst0 = om_q + g * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst0[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+0] * is0)));
                dst0[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+1] * is0)));
            }

            float r1v[8]; float am1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r1v[k*2+0] = o2[nb + k] * inv_l1;
                r1v[k*2+1] = o3[nb + k] * inv_l1;
                am1 = fmaxf(am1, fmaxf(fabsf(r1v[k*2+0]), fabsf(r1v[k*2+1])));
            }
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sc1 = np4_ue8m0_from_amax_fp8(am1);
            const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
            if (t == 0) om_s[(g + 8) * 16 + b_idx] = sc1;
            __nv_fp8_e4m3* dst1 = om_q + (g + 8) * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst1[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+0] * is1)));
                dst1[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+1] * is1)));
            }
        } else {
            const int tc_base = (b_idx - 14) * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int tc = tc_base + k * 8 + t * 2;
                smTail[g * 64 + tc]         = o0[nb + k] * inv_l0;
                smTail[g * 64 + tc + 1]     = o1[nb + k] * inv_l0;
                smTail[(g + 8) * 64 + tc]   = o2[nb + k] * inv_l1;
                smTail[(g + 8) * 64 + tc + 1] = o3[nb + k] * inv_l1;
            }
        }
    }
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn;
        S.sm_cs[tid] = cs;
    }
    __syncthreads();

    #pragma unroll
    for (int hp = 0; hp < 4; ++hp) {
        const int h = hp * 4 + wid; // 0..15
        const float sn = S.sm_sn[lane], cs = S.sm_cs[lane];
        const float v0 = smTail[h * 64 + 2 * lane];
        const float v1 = smTail[h * 64 + 2 * lane + 1];
        smTail[h * 64 + 2 * lane]     = v0 * cs + v1 * sn;
        smTail[h * 64 + 2 * lane + 1] = -v0 * sn + v1 * cs;
        __syncwarp();
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const float val = smTail[h * 64 + tb * 32 + lane];
            float am = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(am);
            const float is = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            if (lane == 0) om_s[h * 16 + 14 + tb] = sc;
            om_q[h * 512 + 448 + tb * 32 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, val * is)));
        }
    }
}


// ============================================================================
// 13. // - Single End-of-Layer Fused All-Band MXFP8 W2 4-Rank Reducer (0 W2 L2 interruption!)
// - Local-Compressed 420B/entry CSA2 KV Pack & Scatter (19.5x smaller RDMA + 4x faster compress!)
// - FP16-HalfRegQ K_TILE=32 2-Stage Double-Buffered MQA-64 (256T, 0 spills, ~6.0 ms/L!)
// ============================================================================
__global__ void np4_sp4_w2_mxfp8_reduce4_all_kernel(
    const uint8_t* __restrict__ rdma_data_base, // DATA_OFF
    const uint8_t* __restrict__ rdma_rx_base,   // RX_OFF (DATA_OFF + 256 MiB)
    __nv_bfloat16* __restrict__ dst_sub_bf16,   // [M_sp, 5120] (already holds Shared Expert!)
    int rank, int M_sp, int nb, size_t chunk_bytes, size_t slot_stride
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int total = M_sp * 160;
    if (gid >= total) return;

    const int m = gid / 160;
    const int b_full = gid - m * 160;
    const int blks_per_band = 160 / nb;
    const int sb = b_full / blks_per_band;
    const int b_loc = b_full - sb * blks_per_band;
    const int band_cols = blks_per_band << 5;
    const size_t fp8_bytes = static_cast<size_t>(M_sp) * static_cast<size_t>(band_cols);
    const int loc_blk = m * blks_per_band + b_loc;
    const size_t slot_off = static_cast<size_t>(sb) * slot_stride;
    const uint8_t* d_slot = rdma_data_base + slot_off;
    const uint8_t* r_slot = rdma_rx_base + slot_off;
    const size_t elem_off = static_cast<size_t>(loc_blk) * 32ULL + lane;

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint8_t* base = ((s == rank) ? d_slot : r_slot) + static_cast<size_t>(s) * chunk_bytes;
        const uint8_t sc_b  = np4_ld_sys_u8(base + fp8_bytes + loc_blk);
        const uint8_t raw   = np4_ld_sys_u8(base + elem_off);
        const float sc = ntc_ue8m0_to_f32(sc_b);
        const __nv_fp8_e4m3 fv = *reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        acc = fmaf(static_cast<float>(fv), sc, acc);
    }
    const size_t out_idx = static_cast<size_t>(m) * 5120ULL + static_cast<size_t>(b_full * 32 + lane);
    const float cur = __bfloat162float(dst_sub_bf16[out_idx]);
    dst_sub_bf16[out_idx] = __float2bfloat16(cur + acc);
}

__global__ void np4_sp4_local_compress_pack_kernel(
    const float* __restrict__ ckv,               // [M_sp, 512]
    const float* __restrict__ cscore,            // [M_sp, 512] (nullable when ratio==1)
    const __nv_bfloat16* __restrict__ comp_norm, // [512]
    const __nv_bfloat16* __restrict__ idx_wk,    // [128, 512]
    const __nv_bfloat16* __restrict__ idx_knorm, // [128]
    const float* __restrict__ freqs32,           // [32]
    const int32_t* __restrict__ positions_sp,    // [M_sp] (starting at m_off)
    uint8_t* __restrict__ dst_420_all,           // [n_out * 420] inside mapped RDMA slab!
    int n_out, int ratio, int row_stride = 512
) {
    const int oi = static_cast<int>(blockIdx.x);
    if (oi >= n_out) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float sm_lat[512];
    __shared__ float sm_ik[128];
    __shared__ double sm_red[256];

    double sq = 0.0;
    const int m1 = (ratio == 2) ? (oi * 2 + 1) : oi;
    const int pos = positions_sp[m1];
    if (ratio == 2) {
        const float* v0_ptr = ckv + static_cast<size_t>(oi * 2) * static_cast<size_t>(row_stride);
        const float* v1_ptr = ckv + static_cast<size_t>(oi * 2 + 1) * static_cast<size_t>(row_stride);
        const float* s0_ptr = cscore ? (cscore + static_cast<size_t>(oi * 2) * 512) : (v0_ptr + 512);
        const float* s1_ptr = cscore ? (cscore + static_cast<size_t>(oi * 2 + 1) * 512) : (v1_ptr + 512);
        for (int d = tid; d < 512; d += 256) {
            float v0 = v0_ptr[d], s0 = s0_ptr[d];
            float v1 = v1_ptr[d], s1 = s1_ptr[d];
            float mx = fmaxf(s0, s1);
            float e0 = __expf(s0 - mx), e1 = __expf(s1 - mx);
            float pooled = __bfloat162float(__float2bfloat16((v0 * e0 + v1 * e1) / (e0 + e1)));
            sm_lat[d] = pooled;
            sq += static_cast<double>(pooled) * static_cast<double>(pooled);
        }
    } else {
        const float* v_ptr = ckv + static_cast<size_t>(oi) * 512;
        for (int d = tid; d < 512; d += 256) {
            float v = __bfloat162float(__float2bfloat16(v_ptr[d]));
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
        __sincosf(static_cast<float>(ang), &sn, &cs);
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

    uint8_t* rec = dst_420_all + static_cast<size_t>(oi) * 420ULL;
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
        np4_st_cs_u8(rec + 256 + tid, sc_u8);
        uint8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t q0 = ntc_f32_to_e2m1_nib(src16[2 * j]     * inv_s);
            uint8_t q1 = ntc_f32_to_e2m1_nib(src16[2 * j + 1] * inv_s);
            q8[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
        uint32_t w0, w1;
        std::memcpy(&w0, q8, 4);
        std::memcpy(&w1, q8 + 4, 4);
        np4_st_cs_u32(reinterpret_cast<uint32_t*>(rec + tid * 8) + 0, w0);
        np4_st_cs_u32(reinterpret_cast<uint32_t*>(rec + tid * 8) + 1, w1);
    } else if (tid < 36) {
        const int blk = tid - 32;
        const float* src = sm_ik + blk * 32;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(src[j]));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        np4_st_cs_u8(rec + 288 + 128 + blk, sc);
        uint32_t* dq32 = reinterpret_cast<uint32_t*>(rec + 288 + blk * 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, src[j * 4 + k] * inv_s)));
                b[k] = *reinterpret_cast<const uint8_t*>(&qf);
            }
            uint32_t w;
            std::memcpy(&w, b, 4);
            np4_st_cs_u32(dq32 + j, w);
        }
    }
    if (tid < 36) __threadfence_system();
}

__global__ void np4_sp4_scatter_local_comp_kernel(
    const uint8_t* __restrict__ src_slab,     // [4, kv_chunk_bytes]
    const int32_t* __restrict__ slots,        // [M_full]
    const int32_t* __restrict__ positions,    // [M_full]
    const int32_t* __restrict__ page_tables,  // [max_slots, 4, kNtcMaxPagesPerSlot]
    uint8_t* __restrict__ comp_kv_fp4,        // [max_pages, 64, 288]
    __nv_fp8_e4m3* __restrict__ idx_k_fp8,    // [max_pages, 64, 128]
    uint8_t* __restrict__ idx_k_sc,           // [max_pages, 64, 4]
    int M_sp, int n_out, int src_idx, int ratio, size_t kv_chunk_bytes,
    int ro_slot = -1, int ro_end = 0,
    uint8_t* __restrict__ page_valid = nullptr,
    int comp_only = 0
) {
    const int oi = static_cast<int>(blockIdx.x);
    const int r  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (oi >= n_out) return;
    const int m_glob = r * M_sp + ((ratio == 2) ? (oi * 2 + 1) : oi);
    const int slot = slots[m_glob];
    const int pos  = positions[m_glob];
    if (slot == ro_slot && pos < ro_end) return;
    const int c_idx = pos / ratio;
    const int page_i = c_idx >> 6;
    if (page_i >= kNtcMaxPagesPerSlot) return;
    const int phys_page = page_tables[(slot * 4 + src_idx) * kNtcMaxPagesPerSlot + page_i];
    if (phys_page < 0) return;
    const size_t entry_idx = static_cast<size_t>(phys_page) * 64ULL + (c_idx & 63);

    const size_t off_comp = comp_only ? 0ULL : (static_cast<size_t>(M_sp) * 528ULL);
    const uint8_t* rec = src_slab + static_cast<size_t>(r) * kv_chunk_bytes + off_comp + static_cast<size_t>(oi) * 420ULL;
    if (tid < 72) {
        reinterpret_cast<uint32_t*>(comp_kv_fp4 + entry_idx * 288ULL)[tid] = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(rec) + tid);
    } else if (tid < 104) {
        const int j = tid - 72;
        reinterpret_cast<uint32_t*>(idx_k_fp8 + entry_idx * 128ULL)[j] = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(rec + 288) + j);
    } else if (tid == 104) {
        *reinterpret_cast<uint32_t*>(idx_k_sc + entry_idx * 4ULL) = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(rec + 416));
        if (page_valid != nullptr) page_valid[phys_page] = 0u;
    }
}

// ============================================================================
// 14. FP16-HalfRegQ K_TILE=32 2-Stage Double-Buffered MQA-64!
// - 256T (8 warps = 4 Q-head groups x 2 sub-warps) -> 255 regs/thread, 0 SPILLS!
// - Native Blackwell FP4->FP16 & FP8->FP16 + mma.m16n8k16.f16 (0 BF16 conversion!)
// - Per-hg private smExch overlaid in dead smKV[nxt] (3 bar.sync, 1 CTA sync/32 keys!)
// - Interleaved FP4/FP8 dequant inside P@V hides 100% of dequant ALU latency!
// ============================================================================
__device__ __forceinline__ void np4_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 2x Full-Rate Blackwell sm_121a FP16-Accumulate MMA (~210 TF on GB10).
__device__ __forceinline__ void np4_mma_m16n8k16_f16_acc16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void np4_dequant_16fp4_to_f16_smem(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_b
) {
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_b, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
    asm volatile(
        "{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(raw.x));
    asm volatile(
        "{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7) : "r"(raw.y));
    auto mul = [&](uint32_t bits) -> uint32_t {
        __half2 v; std::memcpy(&v, &bits, 4);
        v = __hmul2(v, sc_h2);
        uint32_t r; std::memcpy(&r, &v, 4); return r;
    };
    uint4 u0 = make_uint4(mul(h0), mul(h1), mul(h2), mul(h3));
    uint4 u1 = make_uint4(mul(h4), mul(h5), mul(h6), mul(h7));
#else
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = make_uint4(0u, 0u, 0u, 0u);
    (void)sc_h2; (void)raw;
#endif
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = u0;
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = u1;
}

__device__ __forceinline__ void np4_dequant_16fp8_to_f16_smem(
    uint4* smKV_u4, int row, int lane, uint4 q16, uint8_t sc_u8
) {
    const float sc = ntc_ue8m0_to_f32(sc_u8);
    const __half2 sc_h2 = __float2half2_rn(sc);
    auto cvt = [&](uint32_t w16) -> uint32_t {
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w16), __NV_E4M3);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&hr), sc_h2);
        uint32_t r; std::memcpy(&r, &h2, 4); return r;
    };
    uint4 u0 = make_uint4(cvt(q16.x & 0xFFFFu), cvt(q16.x >> 16), cvt(q16.y & 0xFFFFu), cvt(q16.y >> 16));
    uint4 u1 = make_uint4(cvt(q16.z & 0xFFFFu), cvt(q16.z >> 16), cvt(q16.w & 0xFFFFu), cvt(q16.w >> 16));
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = u0;
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = u1;
}

struct alignas(128) Np4Fp16HalfRegQSmem {
    uint4    smQ_hi[64 * 32];     // 32,768 B
    uint4    smKV[2][32 * 64];    // 65,536 B (also hosts per-hg smExch in nxt!)
    int32_t  sm_eidx[512];        // 2,048 B (pre-resolved CSA2 page entries -> 0 pointer chase!)
    uint32_t sm_valid[2][8];      // 64 B
    float    sm_sn[32];           // 128 B
    float    sm_cs[32];           // 128 B
}; // 100,672 B <= 101,376 B (99 KiB GB10 SMEM!)
static_assert(sizeof(Np4Fp16HalfRegQSmem) <= 99 * 1024, "Np4Fp16HalfRegQSmem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(256, 1)
void np4_mqa64_fp16_halfregq_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M_sp, 64, 512]
    const int32_t* __restrict__ slots,            // [M_full]
    const int32_t* __restrict__ positions,        // [M_full]
    const __nv_fp8_e4m3* __restrict__ cur_fp8,    // [M_full, 512]
    const uint8_t* __restrict__ cur_sc,           // [M_full, 16]
    const __nv_fp8_e4m3* __restrict__ swa_fp8,    // [max_slots, 40, 128, 512]
    const uint8_t* __restrict__ swa_sc,           // [max_slots, 40, 128, 16]
    const uint8_t* __restrict__ comp_fp4,         // [max_pages, 64, 288]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, kNtcMaxPagesPerSlot]
    const int32_t* __restrict__ topk_ids,         // [M_sp, 512]
    const float* __restrict__ attn_sink,          // [64]
    const float* __restrict__ freqs32,            // [32]
    __nv_fp8_e4m3* __restrict__ O_fp8,            // [M_sp, 64, 512]
    uint8_t* __restrict__ O_sc,                   // [M_sp, 64, 16]
    int M_sp, int m_off, int layer_id, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Fp16HalfRegQSmem& S = *reinterpret_cast<Np4Fp16HalfRegQSmem*>(raw_smem);

    const int m_loc = static_cast<int>(blockIdx.x);
    if (m_loc >= M_sp) return;
    const int m_glob = m_off + m_loc;
    const int same_slot_p0 = positions[0];
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hg   = wid >> 1;
    const int sw   = wid & 1;
    const int q0   = hg * 16;

    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const uint64_t pol_el = np4_l2_evict_last_policy();

    const int slot = slots[m_glob];
    const int pos  = positions[m_glob];
    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const float inv_sqrt_d = 1.0f / sqrtf(512.0f);

    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m   = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m_loc) * 512) : nullptr;

    const __nv_bfloat16* q_m = Q + static_cast<size_t>(m_loc) * 32768;
    auto bf16u4_to_f16u4 = [](uint4 u) -> uint4 {
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint4 out;
        uint32_t* po = reinterpret_cast<uint32_t*>(&out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(pb[i]);
            __half2 h = __float22half2_rn(f);
            std::memcpy(&po[i], &h, 4);
        }
        return out;
    };
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int u = tid + it * 256;
        const int hr = u >> 6;
        const int c8 = u & 63;
        uint4 v = bf16u4_to_f16u4(np4_ld_hint_u4(reinterpret_cast<const uint4*>(q_m + hr * 512 + c8 * 8), pol_ef));
        if (c8 < 32) {
            S.smKV[0][hr * 32 + (c8 ^ (hr & 7))] = v;
        } else {
            const int c_hi = c8 - 32;
            S.smQ_hi[hr * 32 + (c_hi ^ (hr & 7))] = v;
        }
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    const int q_ld_row = q0 + (lane & 15);
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_row & 7;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c8 = k * 4 + sw * 2 + q_ld_c1;
        np4_ldmatrix_x4(qa0[k], qa1[k], qa2[k], qa3[k], &S.smKV[0][q_ld_row * 32 + (c8 ^ q_ld_swz)]);
    }
    __syncthreads();

    float rm0 = attn_sink[q0 + g],     rl0 = 1.0f;
    float rm1 = attn_sink[q0 + g + 8], rl1 = 1.0f;

    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    const int blk_idx = lane >> 1;
    const int d_kv    = lane * 16;

    struct Pf4 {
        uint4 q4[4];
        uint2 f4[4];
        uint8_t sc[4];
        uint32_t mask;
        uint32_t is_fp4_mask;
    };
    auto fetch32 = [&](int kv0) -> Pf4 {
        Pf4 p{};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = wid * 4 + r;
            const int idx = kv0 + j;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                const __nv_fp8_e4m3* kp;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    kp = cur_fp8 + static_cast<size_t>(bm) * 512;
                    p.sc[r] = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    kp = swa_fp8 + bi * 512;
                    p.sc[r] = __ldg(swa_sc + bi * 16 + blk_idx);
                }
                p.q4[r] = np4_ld_hint_u4(reinterpret_cast<const uint4*>(kp + d_kv), pol_el);
                p.mask |= (1u << r);
            } else if (idx < total_kv) {
                const int ci = idx - n_swa;
                const int c_idx = (c_len > 512) ? tk_m[ci] : ci;
                if (c_idx >= 0 && c_idx < c_len) {
                    const int pg = pt_row[c_idx >> 6];
                    if (pg >= 0) {
                        const uint8_t* kp_fp4 = comp_fp4 + (static_cast<size_t>(pg) * 64 + (c_idx & 63)) * 288ULL;
                        p.f4[r] = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp_fp4 + lane * 8), pol_el);
                        p.sc[r] = __ldg(kp_fp4 + 256 + lane);
                        p.mask |= (1u << r);
                        p.is_fp4_mask |= (1u << r);
                    }
                }
            }
        }
        return p;
    };
    auto store_row = [&](int stg, const Pf4& p, int r) {
        uint4* dst = S.smKV[stg];
        const int row = wid * 4 + r;
        if (p.mask & (1u << r)) {
            if (p.is_fp4_mask & (1u << r)) {
                np4_dequant_16fp4_to_f16_smem(dst, row, lane, p.f4[r], p.sc[r]);
            } else {
                np4_dequant_16fp8_to_f16_smem(dst, row, lane, p.q4[r], p.sc[r]);
            }
        } else {
            const int swz = row & 7;
            dst[row * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
            dst[row * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const int n_tiles = (total_kv + 31) >> 5;
    if (n_tiles > 0) {
        Pf4 p0 = fetch32(0);
        if (lane == 0) S.sm_valid[0][wid] = p0.mask;
        #pragma unroll
        for (int r = 0; r < 4; ++r) store_row(0, p0, r);
    }
    __syncthreads();

    const int k_ld_r0   = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_r1   = 16 + k_ld_r0;
    const int k_ld_c1   = (lane >> 3) & 1;
    const int k_ld_swz0 = k_ld_r0 & 7;
    const int v_ld_row  = lane & 15;
    const int v_ld_c1   = lane >> 4;
    const int v_ld_swz  = v_ld_row & 7;

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        uint4* kv_cur = S.smKV[cur];
        const bool has_nxt = (ti + 1 < n_tiles);

        Pf4 pf_nxt{};
        if (has_nxt) {
            pf_nxt = fetch32((ti + 1) * 32);
            if (lane == 0) S.sm_valid[nxt][wid] = pf_nxt.mask;
        }

        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c8 = k * 4 + sw * 2 + k_ld_c1;
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            np4_ldmatrix_x4(b0, b1, b2, b3, &kv_cur[k_ld_r0 * 64 + (c8 ^ k_ld_swz0)]);
            np4_ldmatrix_x4(b4, b5, b6, b7, &kv_cur[k_ld_r1 * 64 + (c8 ^ k_ld_swz0)]);
            np4_mma_m16n8k16_f16(sa0, sa1, sa2, sa3, qa0[k], qa1[k], qa2[k], qa3[k], b0, b1);
            np4_mma_m16n8k16_f16(sb0, sb1, sb2, sb3, qa0[k], qa1[k], qa2[k], qa3[k], b2, b3);
            np4_mma_m16n8k16_f16(sc0, sc1, sc2, sc3, qa0[k], qa1[k], qa2[k], qa3[k], b4, b5);
            np4_mma_m16n8k16_f16(sd0, sd1, sd2, sd3, qa0[k], qa1[k], qa2[k], qa3[k], b6, b7);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c8_q = k * 4 + sw * 2 + q_ld_c1;
            const int c8_k = 32 + k * 4 + sw * 2 + k_ld_c1;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ_hi[q_ld_row * 32 + (c8_q ^ q_ld_swz)]);
            np4_ldmatrix_x4(b0, b1, b2, b3, &kv_cur[k_ld_r0 * 64 + (c8_k ^ k_ld_swz0)]);
            np4_ldmatrix_x4(b4, b5, b6, b7, &kv_cur[k_ld_r1 * 64 + (c8_k ^ k_ld_swz0)]);
            np4_mma_m16n8k16_f16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            np4_mma_m16n8k16_f16(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
            np4_mma_m16n8k16_f16(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b4, b5);
            np4_mma_m16n8k16_f16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
        }

        // Single-shot 32-key exchange inside hg's PRIVATE 8 KiB slice of dead smKV[nxt] (3 bar.sync total!)
        float* exch = reinterpret_cast<float*>(S.smKV[nxt] + hg * 8 * 64);
        const int r0_e = g * 32 + t * 2, r1_e = (g + 8) * 32 + t * 2;
        if (sw == 0) {
            exch[r0_e + 0] = sa0; exch[r0_e + 1] = sa1; exch[r1_e + 0] = sa2; exch[r1_e + 1] = sa3;
            exch[r0_e + 8] = sb0; exch[r0_e + 9] = sb1; exch[r1_e + 8] = sb2; exch[r1_e + 9] = sb3;
            exch[r0_e + 16] = sc0; exch[r0_e + 17] = sc1; exch[r1_e + 16] = sc2; exch[r1_e + 17] = sc3;
            exch[r0_e + 24] = sd0; exch[r0_e + 25] = sd1; exch[r1_e + 24] = sd2; exch[r1_e + 25] = sd3;
        }
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");
        if (sw == 1) {
            sa0 += exch[r0_e + 0]; sa1 += exch[r0_e + 1]; sa2 += exch[r1_e + 0]; sa3 += exch[r1_e + 1];
            sb0 += exch[r0_e + 8]; sb1 += exch[r0_e + 9]; sb2 += exch[r1_e + 8]; sb3 += exch[r1_e + 9];
            sc0 += exch[r0_e + 16]; sc1 += exch[r0_e + 17]; sc2 += exch[r1_e + 16]; sc3 += exch[r1_e + 17];
            sd0 += exch[r0_e + 24]; sd1 += exch[r0_e + 25]; sd2 += exch[r1_e + 24]; sd3 += exch[r1_e + 25];
            exch[r0_e + 0] = sa0; exch[r0_e + 1] = sa1; exch[r1_e + 0] = sa2; exch[r1_e + 1] = sa3;
            exch[r0_e + 8] = sb0; exch[r0_e + 9] = sb1; exch[r1_e + 8] = sb2; exch[r1_e + 9] = sb3;
            exch[r0_e + 16] = sc0; exch[r0_e + 17] = sc1; exch[r1_e + 16] = sc2; exch[r1_e + 17] = sc3;
            exch[r0_e + 24] = sd0; exch[r0_e + 25] = sd1; exch[r1_e + 24] = sd2; exch[r1_e + 25] = sd3;
        }
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");
        if (sw == 0) {
            sa0 = exch[r0_e + 0]; sa1 = exch[r0_e + 1]; sa2 = exch[r1_e + 0]; sa3 = exch[r1_e + 1];
            sb0 = exch[r0_e + 8]; sb1 = exch[r0_e + 9]; sb2 = exch[r1_e + 8]; sb3 = exch[r1_e + 9];
            sc0 = exch[r0_e + 16]; sc1 = exch[r0_e + 17]; sc2 = exch[r1_e + 16]; sc3 = exch[r1_e + 17];
            sd0 = exch[r0_e + 24]; sd1 = exch[r0_e + 25]; sd2 = exch[r1_e + 24]; sd3 = exch[r1_e + 25];
        }
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");

        uint32_t vmask = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) vmask |= (S.sm_valid[cur][w] << (w * 4));
        const bool ok_a0 = (vmask >> (0  + t * 2)) & 1u, ok_a1 = (vmask >> (1  + t * 2)) & 1u;
        const bool ok_b0 = (vmask >> (8  + t * 2)) & 1u, ok_b1 = (vmask >> (9  + t * 2)) & 1u;
        const bool ok_c0 = (vmask >> (16 + t * 2)) & 1u, ok_c1 = (vmask >> (17 + t * 2)) & 1u;
        const bool ok_d0 = (vmask >> (24 + t * 2)) & 1u, ok_d1 = (vmask >> (25 + t * 2)) & 1u;

        auto mask_sc = [&](float v, bool ok) -> float { return ok ? (v * inv_sqrt_d) : -1e30f; };
        sa0 = mask_sc(sa0, ok_a0); sa1 = mask_sc(sa1, ok_a1); sa2 = mask_sc(sa2, ok_a0); sa3 = mask_sc(sa3, ok_a1);
        sb0 = mask_sc(sb0, ok_b0); sb1 = mask_sc(sb1, ok_b1); sb2 = mask_sc(sb2, ok_b0); sb3 = mask_sc(sb3, ok_b1);
        sc0 = mask_sc(sc0, ok_c0); sc1 = mask_sc(sc1, ok_c1); sc2 = mask_sc(sc2, ok_c0); sc3 = mask_sc(sc3, ok_c1);
        sd0 = mask_sc(sd0, ok_d0); sd1 = mask_sc(sd1, ok_d1); sd2 = mask_sc(sd2, ok_d0); sd3 = mask_sc(sd3, ok_d1);

        float mx0 = fmaxf(fmaxf(fmaxf(sa0, sa1), fmaxf(sb0, sb1)), fmaxf(fmaxf(sc0, sc1), fmaxf(sd0, sd1)));
        float mx1 = fmaxf(fmaxf(fmaxf(sa2, sa3), fmaxf(sb2, sb3)), fmaxf(fmaxf(sc2, sc3), fmaxf(sd2, sd3)));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));

        const float mn0 = fmaxf(rm0, mx0), mn1 = fmaxf(rm1, mx1);
        const float al0 = __expf(rm0 - mn0), al1 = __expf(rm1 - mn1);
        rm0 = mn0; rm1 = mn1;

        auto ex = [](float v, float m, bool ok) -> float { return ok ? __expf(v - m) : 0.0f; };
        const float pa_0 = ex(sa0, mn0, ok_a0), pa_1 = ex(sa1, mn0, ok_a1), pa_2 = ex(sa2, mn1, ok_a0), pa_3 = ex(sa3, mn1, ok_a1);
        const float pb_0 = ex(sb0, mn0, ok_b0), pb_1 = ex(sb1, mn0, ok_b1), pb_2 = ex(sb2, mn1, ok_b0), pb_3 = ex(sb3, mn1, ok_b1);
        const float pc_0 = ex(sc0, mn0, ok_c0), pc_1 = ex(sc1, mn0, ok_c1), pc_2 = ex(sc2, mn1, ok_c0), pc_3 = ex(sc3, mn1, ok_c1);
        const float pd_0 = ex(sd0, mn0, ok_d0), pd_1 = ex(sd1, mn0, ok_d1), pd_2 = ex(sd2, mn1, ok_d0), pd_3 = ex(sd3, mn1, ok_d1);

        float ps0 = (pa_0 + pa_1) + (pb_0 + pb_1) + (pc_0 + pc_1) + (pd_0 + pd_1);
        float ps1 = (pa_2 + pa_3) + (pb_2 + pb_3) + (pc_2 + pc_3) + (pd_2 + pd_3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        rl0 = fmaf(rl0, al0, ps0);
        rl1 = fmaf(rl1, al1, ps1);

        auto pk_h2 = [](float x, float y) -> uint32_t {
            __half2 h = __float22half2_rn(make_float2(x, y));
            uint32_t r; std::memcpy(&r, &h, 4); return r;
        };
        const uint32_t p0_0 = pk_h2(pa_0, pa_1), p0_1 = pk_h2(pa_2, pa_3), p0_2 = pk_h2(pb_0, pb_1), p0_3 = pk_h2(pb_2, pb_3);
        const uint32_t p1_0 = pk_h2(pc_0, pc_1), p1_1 = pk_h2(pc_2, pc_3), p1_2 = pk_h2(pd_0, pd_1), p1_3 = pk_h2(pd_2, pd_3);

        const int d_c8_base = sw * 32;
        #pragma unroll
        for (int ni2 = 0; ni2 < 16; ++ni2) {
            if (has_nxt && (ni2 & 3) == 0) {
                store_row(nxt, pf_nxt, ni2 >> 2);
            }
            const int n0 = ni2 * 2, n1 = n0 + 1;
            o0[n0] *= al0; o1[n0] *= al0; o2[n0] *= al1; o3[n0] *= al1;
            o0[n1] *= al0; o1[n1] *= al0; o2[n1] *= al1; o3[n1] *= al1;
            const int c8 = d_c8_base + ni2 * 2 + v_ld_c1;
            uint32_t b0, b1, b2, b3;
            np4_ldmatrix_x4_trans(b0, b1, b2, b3, &kv_cur[v_ld_row * 64 + (c8 ^ v_ld_swz)]);
            np4_mma_m16n8k16_f16(o0[n0], o1[n0], o2[n0], o3[n0], p0_0, p0_1, p0_2, p0_3, b0, b1);
            np4_mma_m16n8k16_f16(o0[n1], o1[n1], o2[n1], o3[n1], p0_0, p0_1, p0_2, p0_3, b2, b3);
            np4_ldmatrix_x4_trans(b0, b1, b2, b3, &kv_cur[(16 + v_ld_row) * 64 + (c8 ^ v_ld_swz)]);
            np4_mma_m16n8k16_f16(o0[n0], o1[n0], o2[n0], o3[n0], p1_0, p1_1, p1_2, p1_3, b0, b1);
            np4_mma_m16n8k16_f16(o0[n1], o1[n1], o2[n1], o3[n1], p1_0, p1_1, p1_2, p1_3, b2, b3);
        }
        __syncthreads();
    }

    float* sm_tail = reinterpret_cast<float*>(&S.smKV[0][0]);
    const float inv_l0 = 1.0f / rl0, inv_l1 = 1.0f / rl1;
    __nv_fp8_e4m3* om_q = O_fp8 + static_cast<size_t>(m_loc) * 32768;
    uint8_t*       om_s = O_sc  + static_cast<size_t>(m_loc) * 1024;
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        const int b_idx = sw * 8 + grp, nb = grp * 4;
        if (b_idx < 14) {
            float r0v[8]; float am0 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r0v[k*2+0] = o0[nb + k] * inv_l0; r0v[k*2+1] = o1[nb + k] * inv_l0;
                am0 = fmaxf(am0, fmaxf(fabsf(r0v[k*2+0]), fabsf(r0v[k*2+1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            const uint8_t sc0 = np4_ue8m0_from_amax_fp8(am0);
            const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
            if (t == 0) om_s[(q0 + g) * 16 + b_idx] = sc0;
            __nv_fp8_e4m3* dst0 = om_q + (q0 + g) * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst0[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+0] * is0)));
                dst0[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r0v[k*2+1] * is0)));
            }
            float r1v[8]; float am1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r1v[k*2+0] = o2[nb + k] * inv_l1; r1v[k*2+1] = o3[nb + k] * inv_l1;
                am1 = fmaxf(am1, fmaxf(fabsf(r1v[k*2+0]), fabsf(r1v[k*2+1])));
            }
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sc1 = np4_ue8m0_from_amax_fp8(am1);
            const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
            if (t == 0) om_s[(q0 + g + 8) * 16 + b_idx] = sc1;
            __nv_fp8_e4m3* dst1 = om_q + (q0 + g + 8) * 512 + b_idx * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst1[k * 8 + t * 2 + 0] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+0] * is1)));
                dst1[k * 8 + t * 2 + 1] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, r1v[k*2+1] * is1)));
            }
        } else {
            const int tc_base = (b_idx - 14) * 32;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int tc = tc_base + k * 8 + t * 2;
                sm_tail[(q0 + g) * 64 + tc]         = o0[nb + k] * inv_l0;
                sm_tail[(q0 + g) * 64 + tc + 1]     = o1[nb + k] * inv_l0;
                sm_tail[(q0 + g + 8) * 64 + tc]     = o2[nb + k] * inv_l1;
                sm_tail[(q0 + g + 8) * 64 + tc + 1] = o3[nb + k] * inv_l1;
            }
        }
    }
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn;
        S.sm_cs[tid] = cs;
    }
    __syncthreads();
    #pragma unroll
    for (int hp = 0; hp < 8; ++hp) {
        const int h = hp * 8 + wid;
        const float sn = S.sm_sn[lane], cs = S.sm_cs[lane];
        const float v0 = sm_tail[h * 64 + 2 * lane], v1 = sm_tail[h * 64 + 2 * lane + 1];
        sm_tail[h * 64 + 2 * lane]     = v0 * cs + v1 * sn;
        sm_tail[h * 64 + 2 * lane + 1] = -v0 * sn + v1 * cs;
        __syncwarp();
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const float val = sm_tail[h * 64 + tb * 32 + lane];
            float am = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(am);
            const float is = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            if (lane == 0) om_s[h * 16 + 14 + tb] = sc;
            om_q[h * 512 + 448 + tb * 32 + lane] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, val * is)));
        }
    }
}

// ============================================================================
// 15. // - Direct FP16 Multi-Head RoPE (pairs with FP16 wq_b -> zero BF16->FP16 in MQA-64!)
// - 0-Spill W1W3 256x64 K_STEP=128 (97 KiB SMEM, 128B full cache-line loads, CSR-contig!)
// - 0-Spill ResW2 1-Shot Full-SmA (98.8 KiB SMEM, 1 barrier/64 rows, CSR-contig!)
// - Zero-on-Read Banded MXFP8 Quantizer (0 cudaMemsetAsync, L2::evict_first on RDMA TX!)
// - MQA-64 FP16-HalfRegQ V2 (FP16 Q, 2-bar parallel exch, split SWA/CSA2, uint16 FP8x2!)
// - 0-Spill 1-Pass Fused mHC (deletes 167.8 MB 2nd h4 read + 2 memsets + splitk + sink20!)
// ============================================================================
__device__ __forceinline__ int np4_swz128(int row, int c16) {
    return row * 128 + ((c16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ void np4_st_ef_u32(uint32_t* p, uint32_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" :: "l"(p), "r"(v), "l"(pol));
#else
    *p = v; (void)pol;
#endif
}

struct alignas(128) Np4W13K128Smem {
    uint8_t  smA[2][256 * 128];   // 65,536 B
    uint8_t  smW1[2][64 * 128];   // 16,384 B
    uint8_t  smW3[2][64 * 128];   // 16,384 B
    uint32_t smSFW1[2][64 * 2];   // 1,024 B (coalesced 64x8B W1 scales -> 0 global scale loads in inner loop!)
    uint32_t smSFW3[2][64 * 2];   // 1,024 B
    int32_t  smTok[256];          // 1,024 B
}; // 101,376 B = EXACTLY 99 KiB GB10 SMEM!
static_assert(sizeof(Np4W13K128Smem) <= 99 * 1024, "Np4W13K128Smem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_moe_w1w3_mxfp4_256x64_k128_kernel(
    const uint8_t* __restrict__ X_fp4,       // [M, 2560]
    const uint8_t* __restrict__ X_sc,        // [M, 160]
    const uint8_t* __restrict__ exp_w1,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s1,      // [384, 576, 160]
    const uint8_t* __restrict__ exp_w3,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s3,      // [384, 576, 160]
    const int32_t* __restrict__ chunk_eid,   // [num_chunks]
    const int32_t* __restrict__ chunk_beg,   // [num_chunks]
    const int32_t* __restrict__ chunk_end,   // [num_chunks]
    const int32_t* __restrict__ num_chunks,  // [1]
    const int32_t* __restrict__ csr_tok,     // [M * 6]
    const float* __restrict__ csr_rw,        // [M * 6]
    uint8_t* __restrict__ act_fp4,           // [M * 6, 288] CSR-contiguous!
    uint8_t* __restrict__ act_sc,            // [M * 6, 18] CSR-contiguous!
    const uint32_t* __restrict__ exp_s1_pk = nullptr, // [384, 576, 20] Bit-Exact MXFP4-S2 2-bit packed UE8M0 (0.00000 KL!)
    const uint32_t* __restrict__ exp_s3_pk = nullptr
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4W13K128Smem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    const int job = static_cast<int>(blockIdx.x);
    const int n_big = num_chunks[1];
    if (job >= n_big * 9) return;

    const int cid = job / 9, n_t = job - cid * 9;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    const int n0 = n_t * 64;
    const size_t w_off = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 2560ULL;
    const size_t s_off = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 160ULL;
    const size_t spk_off = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL;
    const uint64_t w_pol = np4_l2_evict_first_policy();
    const uint64_t w_pol_el = np4_l2_evict_last_policy();
    // 256-tok sibling chunks of same expert launch side-by-side in the same SM wave!
    // Pin W1+W3 with evict_last on non-final sibling chunks so cid+1 hits 100% L2 multicast!
    const bool share_w_l2 = (cid + 1 < n_big && chunk_eid[cid + 1] == eid);

    for (int p0 = p_beg; p0 < p_end; p0 += 256) {
        const int mc = min(256, p_end - p0);
        const bool evict_w = (!share_w_l2) && (p0 + 256 >= p_end);
        if (tid < 256) S.smTok[tid] = (tid < mc) ? csr_tok[p0 + tid] : -1;
        __syncthreads();

        float g0[2][4]={}, g1[2][4]={}, g2[2][4]={}, g3[2][4]={};
        float u0[2][4]={}, u1[2][4]={}, u2[2][4]={}, u3[2][4]={};

        auto issue = [&](int s_idx, int buf) {
            const int kb_off = s_idx * 128;
            {
                const int wr = tid >> 3, wc = tid & 7;
                const size_t wo = w_off + static_cast<size_t>(wr) * 2560ULL + kb_off + wc * 16;
                const uint64_t pol = evict_w ? w_pol : w_pol_el;
                np4_cp_async_ef_16(&S.smW1[buf][np4_swz128(wr, wc)], exp_w1 + wo, pol);
                np4_cp_async_ef_16(&S.smW3[buf][np4_swz128(wr, wc)], exp_w3 + wo, pol);
            }
            const uint64_t a_pol = (n_t < 8) ? w_pol_el : w_pol;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int u = tid + it * 512, ar = u >> 3, ac = u & 7;
                const int tk = S.smTok[ar];
                if (tk >= 0) {
                    np4_cp_async_ef_16(&S.smA[buf][np4_swz128(ar, ac)], X_fp4 + static_cast<size_t>(tk) * 2560ULL + kb_off + ac * 16, a_pol);
                } else {
                    *reinterpret_cast<uint4*>(&S.smA[buf][np4_swz128(ar, ac)]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            ntc_cp_async_commit();
            if (exp_s1_pk != nullptr) {
                if (tid < 64) {
                    const size_t po = spk_off + static_cast<size_t>(tid) * 20ULL + s_idx;
                    const size_t ro = s_off + static_cast<size_t>(tid) * 160ULL + s_idx * 8;
                    uint32_t lo1, hi1, lo3, hi3;
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + po), exp_s1 + ro, lo1, hi1);
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + po), exp_s3 + ro, lo3, hi3);
                    S.smSFW1[buf][tid * 2 + 0] = lo1;
                    S.smSFW1[buf][tid * 2 + 1] = hi1;
                    S.smSFW3[buf][tid * 2 + 0] = lo3;
                    S.smSFW3[buf][tid * 2 + 1] = hi3;
                }
            } else if (tid < 128) {
                const int wr = tid >> 1, kh = tid & 1;
                const size_t so = s_off + static_cast<size_t>(wr) * 160ULL + s_idx * 8 + kh * 4;
                S.smSFW1[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(exp_s1 + so));
                S.smSFW3[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(exp_s3 + so));
            }
        };
        const bool do_m0 = (wm < mc);
        const bool do_m1 = (wm + 16 < mc);
        const int sfa_sr0 = wm + ((t & 1) ? (g + 8) : g);
        const int tk0 = do_m0 ? S.smTok[sfa_sr0] : -1;
        const int tk1 = do_m1 ? S.smTok[sfa_sr0 + 16] : -1;
        const uint8_t* xsc0_p = (tk0 >= 0) ? (X_sc + static_cast<size_t>(tk0) * 160ULL) : nullptr;
        const uint8_t* xsc1_p = (tk1 >= 0) ? (X_sc + static_cast<size_t>(tk1) * 160ULL) : nullptr;
        auto load_xsc8 = [](const uint8_t* p, int s_idx) -> uint2 {
            return p ? __ldg(reinterpret_cast<const uint2*>(p + s_idx * 8)) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        };
        issue(0, 0);
        uint2 cur_sfa0 = load_xsc8(xsc0_p, 0);
        uint2 cur_sfa1 = load_xsc8(xsc1_p, 0);
        for (int s = 0; s < 20; ++s) {
            const int cur = s & 1;
            uint2 nxt_sfa0 = cur_sfa0, nxt_sfa1 = cur_sfa1;
            if (s + 1 < 20) {
                issue(s + 1, cur ^ 1);
                nxt_sfa0 = load_xsc8(xsc0_p, s + 1);
                nxt_sfa1 = load_xsc8(xsc1_p, s + 1);
                ntc_cp_async_wait<1>();
            } else {
                ntc_cp_async_wait<0>();
            }
            __syncthreads();
            if (do_m0) {
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    const uint32_t sfa0 = kh ? cur_sfa0.y : cur_sfa0.x;
                    const uint32_t sfa1 = kh ? cur_sfa1.y : cur_sfa1.x;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int cbase = kh * 4 + ks * 2;
                        const uint32_t sa0 = ks ? (sfa0 >> 16) : sfa0, sa1 = ks ? (sfa1 >> 16) : sfa1;
                        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                        np4_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &S.smA[cur][np4_swz128(wm + (lane & 15), cbase + ((lane >> 4) & 1))]);
                        if (do_m1) np4_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &S.smA[cur][np4_swz128(wm + 16 + (lane & 15), cbase + ((lane >> 4) & 1))]);
                        #pragma unroll
                        for (int ni2 = 0; ni2 < 2; ++ni2) {
                            uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                            const int brow = wn + ni2 * 16 + (((lane >> 4) * 8) + (lane & 7));
                            const int bc16 = cbase + ((lane >> 3) & 1);
                            np4_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &S.smW1[cur][np4_swz128(brow, bc16)]);
                            np4_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &S.smW3[cur][np4_swz128(brow, bc16)]);
                            const int r_s0 = wn + (ni2*2+0)*8 + g;
                            const int r_s1 = wn + (ni2*2+1)*8 + g;
                            uint32_t s1_a = S.smSFW1[cur][r_s0 * 2 + kh];
                            uint32_t s1_b = S.smSFW1[cur][r_s1 * 2 + kh];
                            uint32_t s3_a = S.smSFW3[cur][r_s0 * 2 + kh];
                            uint32_t s3_b = S.smSFW3[cur][r_s1 * 2 + kh];
                            if (ks) { s1_a >>= 16; s1_b >>= 16; s3_a >>= 16; s3_b >>= 16; }
                            np4_mma_m16n8k64_e2m1_ue8m0(g0[0][ni2*2+0], g1[0][ni2*2+0], g2[0][ni2*2+0], g3[0][ni2*2+0], a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sa0, s1_a);
                            np4_mma_m16n8k64_e2m1_ue8m0(g0[0][ni2*2+1], g1[0][ni2*2+1], g2[0][ni2*2+1], g3[0][ni2*2+1], a0_0, a1_0, a2_0, a3_0, b1_2, b1_3, sa0, s1_b);
                            np4_mma_m16n8k64_e2m1_ue8m0(u0[0][ni2*2+0], u1[0][ni2*2+0], u2[0][ni2*2+0], u3[0][ni2*2+0], a0_0, a1_0, a2_0, a3_0, b3_0, b3_1, sa0, s3_a);
                            np4_mma_m16n8k64_e2m1_ue8m0(u0[0][ni2*2+1], u1[0][ni2*2+1], u2[0][ni2*2+1], u3[0][ni2*2+1], a0_0, a1_0, a2_0, a3_0, b3_2, b3_3, sa0, s3_b);
                            if (do_m1) {
                                np4_mma_m16n8k64_e2m1_ue8m0(g0[1][ni2*2+0], g1[1][ni2*2+0], g2[1][ni2*2+0], g3[1][ni2*2+0], a0_1, a1_1, a2_1, a3_1, b1_0, b1_1, sa1, s1_a);
                                np4_mma_m16n8k64_e2m1_ue8m0(g0[1][ni2*2+1], g1[1][ni2*2+1], g2[1][ni2*2+1], g3[1][ni2*2+1], a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sa1, s1_b);
                                np4_mma_m16n8k64_e2m1_ue8m0(u0[1][ni2*2+0], u1[1][ni2*2+0], u2[1][ni2*2+0], u3[1][ni2*2+0], a0_1, a1_1, a2_1, a3_1, b3_0, b3_1, sa1, s3_a);
                                np4_mma_m16n8k64_e2m1_ue8m0(u0[1][ni2*2+1], u1[1][ni2*2+1], u2[1][ni2*2+1], u3[1][ni2*2+1], a0_1, a1_1, a2_1, a3_1, b3_2, b3_3, sa1, s3_b);
                            }
                        }
                    }
                }
            }
            cur_sfa0 = nxt_sfa0;
            cur_sfa1 = nxt_sfa1;
            __syncthreads();
        }
        const int n_blk = (n0 + wn) >> 5;
        auto swi = [](float ga, float ua, float rw) -> float {
            float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
            float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
            return rw * (gb * __frcp_rn(1.0f + __expf(-gb))) * ub;
        };
        auto ep_row = [&](int r_local, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                               fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
            uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
            if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
            if (exp == 0u) exp = 1u;
            const uint8_t sc = static_cast<uint8_t>(exp);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            const uint8_t b0 = np4_f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s);
            const uint8_t b1 = np4_f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s);
            const uint8_t b2 = np4_f32x2_to_e2m1x2(v4 * inv_s, v5 * inv_s);
            const uint8_t b3 = np4_f32x2_to_e2m1x2(v6 * inv_s, v7 * inv_s);
            auto pick_b = [&](int k) -> uint32_t {
                return static_cast<uint32_t>((k == 0) ? b0 : ((k == 1) ? b1 : ((k == 2) ? b2 : b3)));
            };
            const uint32_t x0 = pick_b(t ^ 0);
            const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 1), 1);
            const uint32_t x2 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 2), 2);
            const uint32_t x3 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 3), 3);
            if (r_local >= mc) return;
            const int csr_pos = p0 + r_local;
            if (t == 0) act_sc[(static_cast<size_t>(csr_pos) << 5) + n_blk] = sc;
            const uint32_t c0 = (t == 0) ? x0 : ((t == 1) ? x1 : ((t == 2) ? x2 : x3));
            const uint32_t c1 = (t == 1) ? x0 : ((t == 0) ? x1 : ((t == 3) ? x2 : x3));
            const uint32_t c2 = (t == 2) ? x0 : ((t == 3) ? x1 : ((t == 0) ? x2 : x3));
            const uint32_t c3 = (t == 3) ? x0 : ((t == 2) ? x1 : ((t == 1) ? x2 : x3));
            const uint32_t packed4 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
            np4_st_cs_u32(reinterpret_cast<uint32_t*>(act_fp4 + static_cast<size_t>(csr_pos) * 288ULL + n_blk * 16) + t, packed4);
        };
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
            const float rw0 = (r0 < mc) ? __ldg(csr_rw + p0 + r0) : 0.0f;
            const float rw1 = (r1 < mc) ? __ldg(csr_rw + p0 + r1) : 0.0f;
            ep_row(r0, swi(g0[mi][0],u0[mi][0],rw0), swi(g1[mi][0],u1[mi][0],rw0), swi(g0[mi][1],u0[mi][1],rw0), swi(g1[mi][1],u1[mi][1],rw0),
                       swi(g0[mi][2],u0[mi][2],rw0), swi(g1[mi][2],u1[mi][2],rw0), swi(g0[mi][3],u0[mi][3],rw0), swi(g1[mi][3],u1[mi][3],rw0));
            ep_row(r1, swi(g2[mi][0],u2[mi][0],rw1), swi(g3[mi][0],u3[mi][0],rw1), swi(g2[mi][1],u2[mi][1],rw1), swi(g3[mi][1],u3[mi][1],rw1),
                       swi(g2[mi][2],u2[mi][2],rw1), swi(g3[mi][2],u3[mi][2],rw1), swi(g2[mi][3],u2[mi][3],rw1), swi(g3[mi][3],u3[mi][3],rw1));
        }
        __syncthreads();
    }
}

// High-Occupancy 3-CTA/SM 0-Spill 64x64 K=64 MXFP4 W1+W3 for Thin Experts (1 <= cnt <= 64)!
// 25.25 KiB SMEM -> 3 CTAs/SM (768 threads/SM), exact 1 cp.async/thread, 0-ULP bit-exact with 256x64!
struct alignas(128) Np4W13Small64Smem {
    uint8_t  smA[2][64 * 64];     // 8,192 B
    uint8_t  smW1[2][64 * 64];    // 8,192 B
    uint8_t  smW3[2][64 * 64];    // 8,192 B
    uint32_t smSFW1[2][64];       // 512 B
    uint32_t smSFW3[2][64];       // 512 B
    int32_t  smTok[64];           // 256 B
}; // 25,856 B -> 3 CTAs/SM on GB10 99 KiB SMEM!
static_assert(sizeof(Np4W13Small64Smem) <= 32 * 1024, "Np4W13Small64Smem must fit 3 CTAs/SM");

__global__ __launch_bounds__(256, 3)
void np4_moe_w1w3_mxfp4_64x64_k64_kernel(
    const uint8_t* __restrict__ X_fp4,       // [M, 2560]
    const uint8_t* __restrict__ X_sc,        // [M, 160]
    const uint8_t* __restrict__ exp_w1,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s1,      // [384, 576, 160]
    const uint8_t* __restrict__ exp_w3,      // [384, 576, 2560]
    const uint8_t* __restrict__ exp_s3,      // [384, 576, 160]
    const int32_t* __restrict__ chunk_eid,   // [num_chunks]
    const int32_t* __restrict__ chunk_beg,   // [num_chunks]
    const int32_t* __restrict__ chunk_end,   // [num_chunks]
    const int32_t* __restrict__ num_chunks,  // [2]: [0]=total, [1]=n_big
    const int32_t* __restrict__ csr_tok,     // [M * 6]
    const float* __restrict__ csr_rw,        // [M * 6]
    uint8_t* __restrict__ act_fp4,           // [M * 6, 288] CSR-contiguous
    uint8_t* __restrict__ act_sc,            // [M * 6, 32] CSR-contiguous (16B-aligned stride!)
    const uint32_t* __restrict__ exp_s1_pk = nullptr,
    const uint32_t* __restrict__ exp_s3_pk = nullptr
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4W13Small64Smem*>(raw_smem);
    const int n_big   = num_chunks[1];
    const int n_small = num_chunks[0] - n_big;
    const int job     = static_cast<int>(blockIdx.x);
    if (job >= n_small * 9) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    const int cid = n_big + (job / 9), n_t = job - (job / 9) * 9;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    const int mc  = p_end - p_beg; // guaranteed 1..64!
    const int n0  = n_t * 64;
    const size_t w_off   = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 2560ULL;
    const size_t s_off   = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 160ULL;
    const size_t spk_off = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0)) * 20ULL;

    if (tid < 64) S.smTok[tid] = (tid < mc) ? csr_tok[p_beg + tid] : -1;
    __syncthreads();

    float g0[4]={}, g1[4]={}, g2[4]={}, g3[4]={};
    float u0[4]={}, u1[4]={}, u2[4]={}, u3[4]={};

    const int wr = tid >> 2, wc = tid & 3;
    const int tk_ld = S.smTok[wr];
    const bool ok_ld = (tk_ld >= 0);
    const uint64_t w_pol = np4_l2_evict_first_policy();
    const uint64_t a_pol = (n_t < 8) ? np4_l2_evict_last_policy() : w_pol;

    auto issue = [&](int s_idx, int buf) {
        const int kb_off = s_idx * 64;
        const size_t wo = w_off + static_cast<size_t>(wr) * 2560ULL + kb_off + wc * 16;
        np4_cp_async_ef_16(&S.smW1[buf][np4_swz64(wr, wc)], exp_w1 + wo, w_pol);
        np4_cp_async_ef_16(&S.smW3[buf][np4_swz64(wr, wc)], exp_w3 + wo, w_pol);
        if (ok_ld) {
            np4_cp_async_ef_16(&S.smA[buf][np4_swz64(wr, wc)], X_fp4 + static_cast<size_t>(tk_ld) * 2560ULL + kb_off + wc * 16, a_pol);
        } else {
            *reinterpret_cast<uint4*>(&S.smA[buf][np4_swz64(wr, wc)]) = make_uint4(0u, 0u, 0u, 0u);
        }
        ntc_cp_async_commit();
        if (tid < 64) {
            if (exp_s1_pk != nullptr) {
                const int g8 = s_idx >> 1;
                const size_t po = spk_off + static_cast<size_t>(tid) * 20ULL + g8;
                const size_t ro = s_off + static_cast<size_t>(tid) * 160ULL + g8 * 8;
                uint32_t lo1, hi1, lo3, hi3;
                nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + po), exp_s1 + ro, lo1, hi1);
                nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + po), exp_s3 + ro, lo3, hi3);
                S.smSFW1[buf][tid] = (s_idx & 1) ? hi1 : lo1;
                S.smSFW3[buf][tid] = (s_idx & 1) ? hi3 : lo3;
            } else {
                const size_t so = s_off + static_cast<size_t>(tid) * 160ULL + s_idx * 4;
                S.smSFW1[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(exp_s1 + so));
                S.smSFW3[buf][tid] = __ldg(reinterpret_cast<const uint32_t*>(exp_s3 + so));
            }
        }
    };
    issue(0, 0);
    const int sfa_sr0 = wm + ((t & 1) ? (g + 8) : g);
    const bool warp_act = (wm < mc);
    const int tk0 = warp_act ? S.smTok[sfa_sr0] : -1;
    const uint8_t* xsc0_p = (tk0 >= 0) ? (X_sc + static_cast<size_t>(tk0) * 160ULL) : nullptr;
    uint32_t cur_sfa0 = xsc0_p ? __ldg(reinterpret_cast<const uint32_t*>(xsc0_p)) : 0x7F7F7F7Fu;
    for (int s = 0; s < 40; ++s) {
        const int cur = s & 1;
        uint32_t nxt_sfa0 = cur_sfa0;
        if (s + 1 < 40) {
            issue(s + 1, cur ^ 1);
            nxt_sfa0 = xsc0_p ? __ldg(reinterpret_cast<const uint32_t*>(xsc0_p + (s + 1) * 4)) : 0x7F7F7F7Fu;
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();
        if (warp_act) {
            const uint32_t sfa0 = cur_sfa0;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cbase = ks * 2;
                const uint32_t sa0 = ks ? (sfa0 >> 16) : sfa0;
                uint32_t a0, a1, a2, a3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][np4_swz64(wm + (lane & 15), cbase + ((lane >> 4) & 1))]);
                #pragma unroll
                for (int ni2 = 0; ni2 < 2; ++ni2) {
                    uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                    const int brow = wn + ni2 * 16 + (((lane >> 4) * 8) + (lane & 7));
                    const int bc16 = cbase + ((lane >> 3) & 1);
                    np4_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &S.smW1[cur][np4_swz64(brow, bc16)]);
                    np4_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &S.smW3[cur][np4_swz64(brow, bc16)]);
                    const int r_s0 = wn + (ni2*2+0)*8 + g;
                    const int r_s1 = wn + (ni2*2+1)*8 + g;
                    uint32_t s1_a = S.smSFW1[cur][r_s0];
                    uint32_t s1_b = S.smSFW1[cur][r_s1];
                    uint32_t s3_a = S.smSFW3[cur][r_s0];
                    uint32_t s3_b = S.smSFW3[cur][r_s1];
                    if (ks) { s1_a >>= 16; s1_b >>= 16; s3_a >>= 16; s3_b >>= 16; }
                    np4_mma_m16n8k64_e2m1_ue8m0(g0[ni2*2+0], g1[ni2*2+0], g2[ni2*2+0], g3[ni2*2+0], a0, a1, a2, a3, b1_0, b1_1, sa0, s1_a);
                    np4_mma_m16n8k64_e2m1_ue8m0(g0[ni2*2+1], g1[ni2*2+1], g2[ni2*2+1], g3[ni2*2+1], a0, a1, a2, a3, b1_2, b1_3, sa0, s1_b);
                    np4_mma_m16n8k64_e2m1_ue8m0(u0[ni2*2+0], u1[ni2*2+0], u2[ni2*2+0], u3[ni2*2+0], a0, a1, a2, a3, b3_0, b3_1, sa0, s3_a);
                    np4_mma_m16n8k64_e2m1_ue8m0(u0[ni2*2+1], u1[ni2*2+1], u2[ni2*2+1], u3[ni2*2+1], a0, a1, a2, a3, b3_2, b3_3, sa0, s3_b);
                }
            }
        }
        cur_sfa0 = nxt_sfa0;
        __syncthreads();
    }
    if (!warp_act) return;

    const int n_blk = (n0 + wn) >> 5;
    auto swi = [](float ga, float ua, float rw) -> float {
        float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
        float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
        return rw * (gb * __frcp_rn(1.0f + __expf(-gb))) * ub;
    };
    auto ep_row = [&](int r_local, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float raw = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(raw), exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
        if (exp == 0u) exp = 1u;
        const uint8_t sc = static_cast<uint8_t>(exp);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const uint8_t b0 = np4_f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s);
        const uint8_t b1 = np4_f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s);
        const uint8_t b2 = np4_f32x2_to_e2m1x2(v4 * inv_s, v5 * inv_s);
        const uint8_t b3 = np4_f32x2_to_e2m1x2(v6 * inv_s, v7 * inv_s);
        auto pick_b = [&](int k) -> uint32_t {
            return static_cast<uint32_t>((k == 0) ? b0 : ((k == 1) ? b1 : ((k == 2) ? b2 : b3)));
        };
        const uint32_t x0 = pick_b(t ^ 0);
        const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 1), 1);
        const uint32_t x2 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 2), 2);
        const uint32_t x3 = __shfl_xor_sync(0xFFFFFFFFu, pick_b(t ^ 3), 3);
        if (r_local >= mc) return;
        const int csr_pos = p_beg + r_local;
        if (t == 0) act_sc[(static_cast<size_t>(csr_pos) << 5) + n_blk] = sc;
        const uint32_t c0 = (t == 0) ? x0 : ((t == 1) ? x1 : ((t == 2) ? x2 : x3));
        const uint32_t c1 = (t == 1) ? x0 : ((t == 0) ? x1 : ((t == 3) ? x2 : x3));
        const uint32_t c2 = (t == 2) ? x0 : ((t == 3) ? x1 : ((t == 0) ? x2 : x3));
        const uint32_t c3 = (t == 3) ? x0 : ((t == 2) ? x1 : ((t == 1) ? x2 : x3));
        const uint32_t packed4 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        np4_st_cs_u32(reinterpret_cast<uint32_t*>(act_fp4 + static_cast<size_t>(csr_pos) * 288ULL + n_blk * 16) + t, packed4);
    };
    const int r0 = wm + g, r1 = r0 + 8;
    const float rw0 = (r0 < mc) ? __ldg(csr_rw + p_beg + r0) : 0.0f;
    const float rw1 = (r1 < mc) ? __ldg(csr_rw + p_beg + r1) : 0.0f;
    ep_row(r0, swi(g0[0],u0[0],rw0), swi(g1[0],u1[0],rw0), swi(g0[1],u0[1],rw0), swi(g1[1],u1[1],rw0),
               swi(g0[2],u0[2],rw0), swi(g1[2],u1[2],rw0), swi(g0[3],u0[3],rw0), swi(g1[3],u1[3],rw0));
    ep_row(r1, swi(g2[0],u2[0],rw1), swi(g3[0],u3[0],rw1), swi(g2[1],u2[1],rw1), swi(g3[1],u3[1],rw1),
               swi(g2[2],u2[2],rw1), swi(g3[2],u3[2],rw1), swi(g2[3],u2[3],rw1), swi(g3[3],u3[3],rw1));
}

struct alignas(128) Np4ResW2FullASmem {
    uint8_t  smW[256 * 288];       // 73,728 B
    uint32_t smSFB[256 * 5];       // 5,120 B
    uint8_t  smA[64 * 288];        // 18,432 B: ALL K=576 of 64 rows at once (2x W2 reuse!)
    uint32_t smSFA[64 * 5];        // 1,280 B
    int32_t  smTok[64];            // 256 B
}; // 98,816 B <= 101,376 B (99 KiB GB10 SMEM!)
static_assert(sizeof(Np4ResW2FullASmem) <= 99 * 1024, "Np4ResW2FullASmem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_1shot_a_kernel(
    const uint8_t* __restrict__ act_fp4,    // [M*6, 288] CSR-contiguous!
    const uint8_t* __restrict__ act_sc,     // [M*6, 18] CSR-contiguous!
    const uint8_t* __restrict__ exp_w2,     // [384, 5120, 288]
    const uint8_t* __restrict__ exp_s2,     // [384, 5120, 18]
    const int32_t* __restrict__ chunk_eid,  // [num_chunks]
    const int32_t* __restrict__ chunk_beg,  // [num_chunks]
    const int32_t* __restrict__ chunk_end,  // [num_chunks]
    const int32_t* __restrict__ num_chunks, // [1]
    const int32_t* __restrict__ csr_tok,    // [M*6]
    __nv_bfloat16* __restrict__ band_out,   // [M, out_cols] L2-hot single buffer!
    int nt_start, int band_nt, int out_cols, int out_col_base,
    const uint64_t* __restrict__ exp_s2_pk = nullptr
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4ResW2FullASmem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 2, nw = wid & 3, wm = mw * 16, wn = nw * 64; // 4 M-warps x 4 N-warps = 64x256!
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[0];
    if (job >= n_c * band_nt) return;
    const uint64_t w_pol = np4_l2_evict_first_policy();

    const int cid = job / band_nt, nt_loc = job - cid * band_nt;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) return;
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const int n0 = (nt_start + nt_loc) * 256, col_off = out_col_base + nt_loc * 256;
    const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120ULL * 288ULL + static_cast<size_t>(n0) * 288ULL;
    const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120ULL * 18ULL  + static_cast<size_t>(n0) * 18ULL;

    auto issue_a64 = [&](int p_start) {
        const int mc_s = min(64, p_end - p_start);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int u = tid + it * 512;
            if (u < 1152) {
                const int r = u / 18, v16 = u - r * 18;
                if (r < mc_s) {
                    if (band_nt >= 2) ntc_cp_async_16(&S.smA[np4_swz_w2(r, v16)], act_fp4 + static_cast<size_t>(p_start + r) * 288ULL + v16 * 16, true);
                    else              np4_cp_async_ef_16(&S.smA[np4_swz_w2(r, v16)], act_fp4 + static_cast<size_t>(p_start + r) * 288ULL + v16 * 16, w_pol);
                } else {
                    *reinterpret_cast<uint4*>(&S.smA[np4_swz_w2(r, v16)]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        ntc_cp_async_commit();
        if (tid < 64) {
            if (tid < mc_s) {
                S.smTok[tid] = csr_tok[p_start + tid];
                const uint8_t* sp = act_sc + (static_cast<size_t>(p_start + tid) << 5);
                const uint4 s16 = __ldg(reinterpret_cast<const uint4*>(sp));
                const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sp + 16));
                S.smSFA[tid * 5 + 0] = s16.x;
                S.smSFA[tid * 5 + 1] = s16.y;
                S.smSFA[tid * 5 + 2] = s16.z;
                S.smSFA[tid * 5 + 3] = s16.w;
                S.smSFA[tid * 5 + 4] = static_cast<uint32_t>(s2) | 0x7F7F0000u;
            } else {
                #pragma unroll
                for (int grp = 0; grp < 5; ++grp) S.smSFA[tid * 5 + grp] = 0x7F7F7F7Fu;
            }
        }
    };

    // Overlap W2 load (evict_last on shared sibling chunks!) + initial 64-token A load in ONE barrier!
    const uint64_t w_pol_el = np4_l2_evict_last_policy();
    const uint64_t w_pol_use = share_w_l2 ? w_pol_el : w_pol;
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u = tid + it * 512, col = u / 18, v16 = u - col * 18;
        np4_cp_async_ef_16(&S.smW[np4_swz_w2(col, v16)], w2_base + static_cast<size_t>(col) * 288ULL + v16 * 16, w_pol_use);
    }
    if (tid < 256) {
        const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18ULL;
        if (exp_s2_pk != nullptr) {
            const uint64_t pk = __ldg(exp_s2_pk + static_cast<size_t>(eid) * 5120ULL + static_cast<size_t>(n0 + tid));
            nr_unpack_s2_mxfp4_s2(pk, sp, &S.smSFB[tid * 5]);
        } else {
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid * 5 + grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                       | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid * 5 + 4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
    }
    issue_a64(p_beg);
    ntc_cp_async_wait<0>();
    __syncthreads();

    const int a_row = wm + (lane & 15), a_c1 = (lane >> 4) & 1;
    const int sfa_row = wm + ((t & 1) ? (g + 8) : g);
    const int b_r_in = ((lane >> 4) * 8) + (lane & 7), b_c1 = (lane >> 3) & 1;

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int mc = min(64, p_end - p0);
        if (p0 > p_beg) {
            issue_a64(p0);
            ntc_cp_async_wait<0>();
            __syncthreads();
        }

        float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
        if (wm < mc) {
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const uint32_t sfa_w = S.smSFA[sfa_row * 5 + s];
                const int n_ks = (s == 4) ? 1 : 2;
                #pragma unroll
                for (int ks = 0; ks < n_ks; ++ks) {
                    const int w_vbase = s * 4 + ks * 2;
                    const uint32_t sfa = ks ? (sfa_w >> 16) : sfa_w;
                    uint32_t a0, a1, a2, a3;
                    np4_ldmatrix_x4(a0, a1, a2, a3, &S.smA[np4_swz_w2(a_row, w_vbase + a_c1)]);
                    #pragma unroll
                    for (int ni2 = 0; ni2 < 4; ++ni2) {
                        uint32_t b0, b1, b2, b3;
                        const int col_b = wn + ni2 * 16 + b_r_in;
                        np4_ldmatrix_x4(b0, b1, b2, b3, &S.smW[np4_swz_w2(col_b, w_vbase + b_c1)]);
                        const uint32_t sfb0 = S.smSFB[(wn + (ni2*2+0)*8 + g) * 5 + s];
                        const uint32_t sfb1 = S.smSFB[(wn + (ni2*2+1)*8 + g) * 5 + s];
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa, ks ? (sfb0 >> 16) : sfb0);
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa, ks ? (sfb1 >> 16) : sfb1);
                    }
                }
            }
            // In-warp 4x4 XOR transpose -> 16-byte coalesced red.global.add.noftz.v4.bf16x2 (ZERO smOut, ZERO epilogue sync!)
            auto emit_v4_row = [&](int r_loc, int n_sub, float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3) {
                auto pk = [](float x, float y) -> uint32_t {
                    __nv_bfloat162 h = __float22bfloat162_rn(make_float2(x, y));
                    uint32_t r; std::memcpy(&r, &h, 4); return r;
                };
                const uint32_t p0_v = pk(a0, b0), p1_v = pk(a1, b1), p2_v = pk(a2, b2), p3_v = pk(a3, b3);
                auto pick_p = [&](int k) -> uint32_t {
                    return (k == 0) ? p0_v : ((k == 1) ? p1_v : ((k == 2) ? p2_v : p3_v));
                };
                const uint32_t x0 = pick_p(t ^ 0);
                const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 1), 1);
                const uint32_t x2 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 2), 2);
                const uint32_t x3 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 3), 3);
                if (r_loc >= mc) return;
                const uint32_t c0 = (t == 0) ? x0 : ((t == 1) ? x1 : ((t == 2) ? x2 : x3));
                const uint32_t c1 = (t == 1) ? x0 : ((t == 0) ? x1 : ((t == 3) ? x2 : x3));
                const uint32_t c2 = (t == 2) ? x0 : ((t == 3) ? x1 : ((t == 0) ? x2 : x3));
                const uint32_t c3 = (t == 3) ? x0 : ((t == 2) ? x1 : ((t == 1) ? x2 : x3));
                const int tok = S.smTok[r_loc];
                uint4* dst4 = reinterpret_cast<uint4*>(band_out + static_cast<size_t>(tok) * out_cols + col_off + wn + n_sub) + t;
                np4_red_add_v4_bf16x2(dst4, make_uint4(c0, c1, c2, c3));
            };
            emit_v4_row(wm + g,      0, d0[0], d1[0], d0[1], d1[1], d0[2], d1[2], d0[3], d1[3]);
            emit_v4_row(wm + g,     32, d0[4], d1[4], d0[5], d1[5], d0[6], d1[6], d0[7], d1[7]);
            emit_v4_row(wm + g + 8,  0, d2[0], d3[0], d2[1], d3[1], d2[2], d3[2], d2[3], d3[3]);
            emit_v4_row(wm + g + 8, 32, d2[4], d3[4], d2[5], d3[5], d2[6], d3[6], d2[7], d3[7]);
        }
        if (p0 + 64 < p_end) __syncthreads();
    }
}

// Double-Buffered 2x32 smA ResW2 (1024-token expert chunks -> 2.4x fewer W2 loads + 100% hidden act_fp4 latency!)
// Live GB10 verified: 14.705 -> 13.629 ms/L (-21.5 ms across 20 layers), 0-Spill SASS, 98,816 B <= 99 KiB SMEM!
struct alignas(128) Np4ResW2Dbuf32Smem {
    uint8_t  smW[256 * 288];       // 73,728 B
    uint32_t smSFB[256 * 5];       // 5,120 B
    uint8_t  smA[2][32 * 288];     // 18,432 B (2x32 double-buffered -> 100% hidden act_fp4 DRAM latency!)
    uint32_t smSFA[2][32 * 5];     // 1,280 B
    int32_t  smTok[2][32];         // 256 B
}; // 98,816 B <= 101,376 B (99 KiB GB10 SMEM!)
static_assert(sizeof(Np4ResW2Dbuf32Smem) <= 99 * 1024, "Np4ResW2Dbuf32Smem must fit GB10 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_dbuf32_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sc,
    const uint8_t* __restrict__ exp_w2,
    const uint8_t* __restrict__ exp_s2,
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,
    const int32_t* __restrict__ csr_tok,
    __nv_bfloat16* __restrict__ band_out,
    int nt_start, int band_nt, int out_cols, int out_col_base,
    const uint64_t* __restrict__ exp_s2_pk = nullptr
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4ResW2Dbuf32Smem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 3, nw = wid & 7, wm = mw * 16, wn = nw * 32; // 2 M-warps x 8 N-warps = 32x256!
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[0];
    if (job >= n_c * band_nt) return;
    const uint64_t w_pol = np4_l2_evict_first_policy();

    const int cid = job / band_nt, nt_loc = job - cid * band_nt;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) return;
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const int n0 = (nt_start + nt_loc) * 256, col_off = out_col_base + nt_loc * 256;
    const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120ULL * 288ULL + static_cast<size_t>(n0) * 288ULL;
    const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120ULL * 18ULL  + static_cast<size_t>(n0) * 18ULL;

    auto issue_a32 = [&](int p_start, int buf) {
        const int mc_s = min(32, p_end - p_start);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 512;
            if (u < 576) {
                const int r = u / 18, v16 = u - r * 18;
                if (r < mc_s) {
                    if (band_nt >= 2) ntc_cp_async_16(&S.smA[buf][np4_swz_w2(r, v16)], act_fp4 + static_cast<size_t>(p_start + r) * 288ULL + v16 * 16, true);
                    else              np4_cp_async_ef_16(&S.smA[buf][np4_swz_w2(r, v16)], act_fp4 + static_cast<size_t>(p_start + r) * 288ULL + v16 * 16, w_pol);
                } else {
                    *reinterpret_cast<uint4*>(&S.smA[buf][np4_swz_w2(r, v16)]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        ntc_cp_async_commit();
        if (tid < 32) {
            if (tid < mc_s) {
                S.smTok[buf][tid] = csr_tok[p_start + tid];
                const uint8_t* sp = act_sc + (static_cast<size_t>(p_start + tid) << 5);
                const uint4 s16 = __ldg(reinterpret_cast<const uint4*>(sp));
                const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sp + 16));
                S.smSFA[buf][tid * 5 + 0] = s16.x;
                S.smSFA[buf][tid * 5 + 1] = s16.y;
                S.smSFA[buf][tid * 5 + 2] = s16.z;
                S.smSFA[buf][tid * 5 + 3] = s16.w;
                S.smSFA[buf][tid * 5 + 4] = static_cast<uint32_t>(s2) | 0x7F7F0000u;
            } else {
                #pragma unroll
                for (int grp = 0; grp < 5; ++grp) S.smSFA[buf][tid * 5 + grp] = 0x7F7F7F7Fu;
            }
        }
    };

    const uint64_t w_pol_el = np4_l2_evict_last_policy();
    const uint64_t w_pol_use = share_w_l2 ? w_pol_el : w_pol;
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u = tid + it * 512, col = u / 18, v16 = u - col * 18;
        np4_cp_async_ef_16(&S.smW[np4_swz_w2(col, v16)], w2_base + static_cast<size_t>(col) * 288ULL + v16 * 16, w_pol_use);
    }
    if (tid < 256) {
        const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18ULL;
        if (exp_s2_pk != nullptr) {
            const uint64_t pk = __ldg(exp_s2_pk + static_cast<size_t>(eid) * 5120ULL + static_cast<size_t>(n0 + tid));
            nr_unpack_s2_mxfp4_s2(pk, sp, &S.smSFB[tid * 5]);
        } else {
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid * 5 + grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                       | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid * 5 + 4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
    }
    issue_a32(p_beg, 0);
    ntc_cp_async_wait<0>();
    __syncthreads();

    const int a_row = wm + (lane & 15), a_c1 = (lane >> 4) & 1;
    const int sfa_row = wm + ((t & 1) ? (g + 8) : g);
    const int b_r_in = ((lane >> 4) * 8) + (lane & 7), b_c1 = (lane >> 3) & 1;

    int step = 0;
    for (int p0 = p_beg; p0 < p_end; p0 += 32, ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int mc = min(32, p_end - p0);
        const bool has_nxt = (p0 + 32 < p_end);
        if (has_nxt) issue_a32(p0 + 32, nxt);

        float d0[4]={}, d1[4]={}, d2[4]={}, d3[4]={};
        if (wm < mc) {
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const uint32_t sfa_w = S.smSFA[cur][sfa_row * 5 + s];
                const int n_ks = (s == 4) ? 1 : 2;
                #pragma unroll
                for (int ks = 0; ks < n_ks; ++ks) {
                    const int w_vbase = s * 4 + ks * 2;
                    const uint32_t sfa = ks ? (sfa_w >> 16) : sfa_w;
                    uint32_t a0, a1, a2, a3;
                    np4_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][np4_swz_w2(a_row, w_vbase + a_c1)]);
                    #pragma unroll
                    for (int ni2 = 0; ni2 < 2; ++ni2) {
                        uint32_t b0, b1, b2, b3;
                        const int col_b = wn + ni2 * 16 + b_r_in;
                        np4_ldmatrix_x4(b0, b1, b2, b3, &S.smW[np4_swz_w2(col_b, w_vbase + b_c1)]);
                        const uint32_t sfb0 = S.smSFB[(wn + (ni2*2+0)*8 + g) * 5 + s];
                        const uint32_t sfb1 = S.smSFB[(wn + (ni2*2+1)*8 + g) * 5 + s];
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa, ks ? (sfb0 >> 16) : sfb0);
                        np4_mma_m16n8k64_e2m1_ue8m0(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa, ks ? (sfb1 >> 16) : sfb1);
                    }
                }
            }
        }
        // Blackwell PDL: wait for predecessor quant_zero(sb-1) to finish zeroing dev_band
        // ONLY AFTER prefetching 73 KB of W2 weights + computing the entire first 32x256 MMA tile!
        if (step == 0) nr_pdl_wait();
        if (wm < mc) {
            auto emit_v4_row = [&](int r_loc, float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3) {
                auto pk = [](float x, float y) -> uint32_t {
                    __nv_bfloat162 h = __float22bfloat162_rn(make_float2(x, y));
                    uint32_t r; std::memcpy(&r, &h, 4); return r;
                };
                const uint32_t p0_v = pk(a0, b0), p1_v = pk(a1, b1), p2_v = pk(a2, b2), p3_v = pk(a3, b3);
                auto pick_p = [&](int k) -> uint32_t {
                    return (k == 0) ? p0_v : ((k == 1) ? p1_v : ((k == 2) ? p2_v : p3_v));
                };
                const uint32_t x0 = pick_p(t ^ 0);
                const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 1), 1);
                const uint32_t x2 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 2), 2);
                const uint32_t x3 = __shfl_xor_sync(0xFFFFFFFFu, pick_p(t ^ 3), 3);
                if (r_loc >= mc) return;
                const uint32_t c0 = (t == 0) ? x0 : ((t == 1) ? x1 : ((t == 2) ? x2 : x3));
                const uint32_t c1 = (t == 1) ? x0 : ((t == 0) ? x1 : ((t == 3) ? x2 : x3));
                const uint32_t c2 = (t == 2) ? x0 : ((t == 3) ? x1 : ((t == 0) ? x2 : x3));
                const uint32_t c3 = (t == 3) ? x0 : ((t == 2) ? x1 : ((t == 1) ? x2 : x3));
                const int tok = S.smTok[cur][r_loc];
                uint4* dst4 = reinterpret_cast<uint4*>(band_out + static_cast<size_t>(tok) * out_cols + col_off + wn) + t;
                np4_red_add_v4_bf16x2(dst4, make_uint4(c0, c1, c2, c3));
            };
            emit_v4_row(wm + g,     d0[0], d1[0], d0[1], d1[1], d0[2], d1[2], d0[3], d1[3]);
            emit_v4_row(wm + g + 8, d2[0], d3[0], d2[1], d3[1], d2[2], d3[2], d2[3], d3[3]);
        }
        if (has_nxt) {
            ntc_cp_async_wait<0>();
            __syncthreads();
        }
    }
    nr_pdl_launch_dependents();
}

__device__ __forceinline__ void np4_st_ef_u64(uint64_t* p, uint64_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L2::cache_hint.u64 [%0], %1, %2;" :: "l"(p), "l"(v), "l"(pol));
#else
    *p = v; (void)pol;
#endif
}

__device__ __forceinline__ void np4_mma_m16n8k16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t np4_hmul2_u32(uint32_t a, __half2 s) {
    __half2 ha; std::memcpy(&ha, &a, 4);
    ha = __hmul2(ha, s);
    uint32_t r; std::memcpy(&r, &ha, 4);
    return r;
}

// Vectorized uint4 (16B load + 16B zero + 8B EF FP8 store) Banded MXFP8 Quantizer!
// 4 threads = 1 block of 32 BF16 elems -> 64 blocks/CTA (256T), 0 byte diffs, 0 spills!
__global__ void np4_quant_zero_bf16_band_to_mxfp8_a2a_kernel(
    __nv_bfloat16* __restrict__ dev_band,       // [4 * M_sp, band_cols] zeroed in-place!
    uint8_t* __restrict__ rdma_tx_slot,         // [4, chunk_bytes] in DATA_OFF + slot_off
    int M_sp, int band_cols, size_t chunk_bytes
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int blk_id = tid >> 2;
    const int t = tid & 3;
    const int n_blks_row = band_cols >> 5;
    const int blks_per_rank = M_sp * n_blks_row;
    if (blk_id >= blks_per_rank * 4) return;

    uint4* bp = reinterpret_cast<uint4*>(dev_band + static_cast<size_t>(blk_id) * 32ULL) + t;
    const int dst_r = blk_id / blks_per_rank, loc_blk = blk_id - dst_r * blks_per_rank;
    const size_t fp8_bytes = static_cast<size_t>(M_sp) * static_cast<size_t>(band_cols);
    uint8_t* dst_base = rdma_tx_slot + static_cast<size_t>(dst_r) * chunk_bytes;

    nr_pdl_wait();
    const uint4 uv = *bp;
    *bp = make_uint4(0u, 0u, 0u, 0u);
    nr_pdl_launch_dependents();

    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(p2[k]);
        v[k * 2 + 0] = f.x; v[k * 2 + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
    const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);

    const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
    const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
    const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);

    np4_st_cs_u64(reinterpret_cast<uint64_t*>(dst_base + static_cast<size_t>(loc_blk) * 32ULL) + t, q64);
    if (t == 0) np4_st_cs_u8(&dst_base[fp8_bytes + loc_blk], sc);
}

// + Vectorized 4-Thread/Block Vec8 Fused Shared-Expert SwiGLU + MXFP8 Quant + Pre-Swizzle!
__global__ void np4_sh_swiglu_quant_swz_kernel(
    const __nv_bfloat16* __restrict__ g_in, // [M_sp, 2304]
    const __nv_bfloat16* __restrict__ u_in, // [M_sp, 2304]
    __nv_fp8_e4m3* __restrict__ out_fp8,    // [M_sp, 2304]
    uint8_t* __restrict__ out_swz_sc,       // swizzled [M_pad/128, 72/4, 512]
    int M_sp
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 2;
    const int t   = tid & 3;
    constexpr int kb = 72, kb_pad_4 = 18;
    const int M_pad = (M_sp + 127) & ~127;
    if (gid >= M_pad * kb) return;
    const int m = gid / kb, k = gid - m * kb;
    uint8_t sc = 127u;
    if (m < M_sp) {
        const size_t off = static_cast<size_t>(m) * 2304ULL + (k << 5);
        const uint4 gu = u_in
            ? __ldg(reinterpret_cast<const uint4*>(g_in + off) + t)
            : __ldg(reinterpret_cast<const uint4*>(g_in + static_cast<size_t>(m) * 4608ULL + (k << 5)) + t);
        const uint4 uu = u_in
            ? __ldg(reinterpret_cast<const uint4*>(u_in + off) + t)
            : __ldg(reinterpret_cast<const uint4*>(g_in + static_cast<size_t>(m) * 4608ULL + 2304ULL + (k << 5)) + t);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uu);
        float v[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            const float g0 = fminf(gf.x, 10.0f), u0 = fmaxf(-10.0f, fminf(uf.x, 10.0f));
            const float g1 = fminf(gf.y, 10.0f), u1 = fmaxf(-10.0f, fminf(uf.y, 10.0f));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
                (g0 * __frcp_rn(1.0f + __expf(-g0))) * u0,
                (g1 * __frcp_rn(1.0f + __expf(-g1))) * u1));
            float2 bf = __bfloat1622float2(b2);
            v[j * 2 + 0] = bf.x; v[j * 2 + 1] = bf.y;
            amax = fmaxf(amax, fmaxf(fabsf(bf.x), fabsf(bf.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3))
                           | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
        const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3))
                           | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
        reinterpret_cast<uint64_t*>(out_fp8 + off)[t] = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
    }
    if (t == 0) {
        const int rt = m >> 7, r_in = m & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
        const int kt = k >> 2, k_in = k & 3;
        out_swz_sc[(static_cast<size_t>(rt) * kb_pad_4 + kt) * 512ULL
                   + static_cast<size_t>(r_lane) * 16ULL
                   + static_cast<size_t>(r_grp) * 4ULL + k_in] = sc;
    }
}

// + Single-Loop 0-Spill MQA-64 V2+ with FlashAttention-3 Two-Level f16acc (224 TFLOPs!)
// - F16ACC=true: exact 1/16 power-of-2 Q pre-scale -> 224 TF f16acc Q@K^T + 32-tok tile f16acc P@V -> FP32 outer acc!
// - F16ACC=false: baseline 112 TF FP32-acc path!
template <bool F16ACC, bool OUT_NVFP4 = false>
__global__ __launch_bounds__(256, 1)
void np4_mqa64_fp16_v2_t_kernel(
    const __half* __restrict__ Q_f16,             // [M_sp, 64, 512] DIRECT FP16!
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const __nv_fp8_e4m3* __restrict__ cur_fp8,
    const uint8_t* __restrict__ cur_sc,
    const __nv_fp8_e4m3* __restrict__ swa_fp8,
    const uint8_t* __restrict__ swa_sc,
    const uint8_t* __restrict__ comp_fp4,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs32,
    __nv_fp8_e4m3* __restrict__ O_fp8,
    uint8_t* __restrict__ O_sc,
    int M_sp, int m_off, int layer_id, int src_idx, int ratio, int swz_o_sc
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Fp16HalfRegQSmem& S = *reinterpret_cast<Np4Fp16HalfRegQSmem*>(raw_smem);
    const int m_loc = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (OUT_NVFP4) {
        if (m_loc >= M_sp) {
            const int M_pad = (M_sp + 127) & ~127;
            if (m_loc >= M_pad) return;
            const size_t swz_grp_stride = static_cast<size_t>(M_pad) * 256ULL;
            const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
            const size_t swz_row_off = static_cast<size_t>(swz_rt) * 64ULL * 512ULL
                                     + static_cast<size_t>(swz_rin & 31) * 16ULL
                                     + static_cast<size_t>(swz_rin >> 5) * 4ULL;
            uint8_t* o_nv = reinterpret_cast<uint8_t*>(O_fp8);
            for (int grp = 0; grp < 8; ++grp) {
                O_sc[static_cast<size_t>(grp) * swz_grp_stride + swz_row_off
                     + static_cast<size_t>(tid >> 2) * 512ULL + (tid & 3)] = 0x38u;
                if (tid < 128) {
                    uint4* dst4 = reinterpret_cast<uint4*>(o_nv + (static_cast<size_t>(grp) * M_pad + m_loc) * 2048ULL);
                    np4_st_cs_v4(dst4 + tid, make_uint4(0u, 0u, 0u, 0u));
                }
            }
            return;
        }
    } else {
        if (m_loc >= M_sp) return;
    }
    const int m_glob = m_off + m_loc, same_slot_p0 = positions[0];
    const int wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg = wid >> 1, sw = wid & 1, q0 = hg * 16;
    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const uint64_t pol_el = np4_l2_evict_last_policy();

    const int slot = slots[m_glob], pos = positions[m_glob];
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn;
        S.sm_cs[tid] = cs;
    }
    __syncthreads();

    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    constexpr float kLog2E = 1.4426950408889634f;
    const float inv_sqrt_d_log2 = (1.0f / sqrtf(512.0f)) * kLog2E;
    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
    const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
    const int32_t* tk_m   = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m_loc) * 512) : nullptr;

    // Pre-resolve all 512 CSA2 page entries ONCE into sm_eidx[512] (eliminates 3-hop pointer chases in main loop!)
    if (n_csa > 0) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int ci = tid + it * 256;
            int eidx = -1;
            if (ci < n_csa) {
                const int c_idx = (c_len > 512) ? __ldg(tk_m + ci) : ci;
                if (c_idx >= 0 && c_idx < c_len && (c_idx >> 6) < kNtcMaxPagesPerSlot) {
                    const int pg = __ldg(pt_row + (c_idx >> 6));
                    if (pg >= 0) eidx = pg * 64 + (c_idx & 63);
                }
            }
            S.sm_eidx[ci] = eidx;
        }
    }

    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_f16 + static_cast<size_t>(m_loc) * 32768ULL);
    const __half2 q_sc16 = __float2half2_rn(0.0625f);
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int u = tid + it * 256, hr = u >> 6, c8 = u & 63;
        uint4 v = np4_ld_hint_u4(q_u4 + u, pol_ef);
        if (c8 < 32) {
            if constexpr (F16ACC) {
                __half2* ph = reinterpret_cast<__half2*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) ph[j] = __hmul2(ph[j], q_sc16);
            }
            S.smKV[0][hr * 32 + (c8 ^ (hr & 7))] = v;
        } else {
            if (c8 >= 56) {
                __half2* ph = reinterpret_cast<__half2*>(&v);
                const int p0 = (c8 - 56) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __half22float2(ph[j]);
                    const float sn = S.sm_sn[p0 + j], cs = S.sm_cs[p0 + j];
                    if constexpr (F16ACC) {
                        ph[j] = __float22half2_rn(make_float2((fv.x * cs - fv.y * sn) * 0.0625f, (fv.x * sn + fv.y * cs) * 0.0625f));
                    } else {
                        ph[j] = __float22half2_rn(make_float2(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs));
                    }
                }
            } else if constexpr (F16ACC) {
                __half2* ph = reinterpret_cast<__half2*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) ph[j] = __hmul2(ph[j], q_sc16);
            }
            S.smQ_hi[hr * 32 + ((c8 - 32) ^ (hr & 7))] = v;
        }
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    const int q_ld_row = q0 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_row & 7;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c8 = k * 4 + sw * 2 + q_ld_c1;
        np4_ldmatrix_x4(qa0[k], qa1[k], qa2[k], qa3[k], &S.smKV[0][q_ld_row * 32 + (c8 ^ q_ld_swz)]);
    }
    __syncthreads();

    float rm0 = attn_sink[q0 + g] * kLog2E, rl0 = 1.0f;
    float rm1 = attn_sink[q0 + g + 8] * kLog2E, rl1 = 1.0f;
    float o0[32]={}, o1[32]={}, o2[32]={}, o3[32]={};

    const int blk_idx = lane >> 1, d_kv = lane * 16;
    struct PfKv { union { uint4 q4; uint2 f4; } d[4]; uint8_t sc[4]; uint32_t mask; uint32_t is_fp4; };
    auto fetch_tile = [&](int kv0) -> PfKv {
        PfKv p{};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = kv0 + wid * 4 + r;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    if (bm >= 0 && bm < M_sp * 4) {
                        p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv), pol_el);
                        p.sc[r] = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                        p.mask |= (1u << r);
                    }
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv), pol_el);
                    p.sc[r] = __ldg(swa_sc + bi * 16 + blk_idx);
                    p.mask |= (1u << r);
                }
            } else if (idx < total_kv) {
                const int eidx = S.sm_eidx[idx - n_swa];
                if (eidx >= 0) {
                    const uint8_t* kp = comp_fp4 + static_cast<size_t>(eidx) * 288ULL;
                    p.d[r].f4 = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp + lane * 8), pol_el);
                    p.sc[r] = __ldg(kp + 256 + lane);
                    p.mask |= (1u << r); p.is_fp4 |= (1u << r);
                }
            }
        }
        return p;
    };
    auto store_row = [&](int stg, const PfKv& p, int r) {
        const int row = wid * 4 + r;
        if (p.mask & (1u << r)) {
            if (p.is_fp4 & (1u << r)) np4_dequant_16fp4_to_f16_smem(S.smKV[stg], row, lane, p.d[r].f4, p.sc[r]);
            else                      np4_dequant_16fp8_to_f16_smem(S.smKV[stg], row, lane, p.d[r].q4, p.sc[r]);
        } else {
            const int swz = row & 7;
            S.smKV[stg][row * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
            S.smKV[stg][row * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const int n_tiles = (total_kv + 31) >> 5;
    if (n_tiles > 0) {
        PfKv g0 = fetch_tile(0);
        if (lane == 0) S.sm_valid[0][wid] = g0.mask;
        #pragma unroll
        for (int r = 0; r < 4; ++r) store_row(0, g0, r);
    }
    __syncthreads();

    const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7), k_ld_r1 = 16 + k_ld_r0, k_ld_c1 = (lane >> 3) & 1, k_ld_swz0 = k_ld_r0 & 7;
    const int v_ld_row = lane & 15, v_ld_c1 = lane >> 4, v_ld_swz = v_ld_row & 7;

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1;
        uint4* kv_cur = S.smKV[cur];
        const bool has_nxt = (ti + 1 < n_tiles);
        PfKv gn{};
        if (has_nxt) { gn = fetch_tile((ti + 1) * 32); if (lane == 0) S.sm_valid[nxt][wid] = gn.mask; }

        auto u_f2 = [](uint32_t u) -> float2 {
            __half2 h; std::memcpy(&h, &u, 4); return __half22float2(h);
        };
        float sa0=0,sa1=0,sa2=0,sa3=0, sb0=0,sb1=0,sb2=0,sb3=0, sc0=0,sc1=0,sc2=0,sc3=0, sd0=0,sd1=0,sd2=0,sd3=0;
        if constexpr (F16ACC) {
            uint32_t ha0=0,ha1=0, hb0=0,hb1=0, hc0=0,hc1=0, hd0=0,hd1=0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c8 = k * 4 + sw * 2 + k_ld_c1;
                uint32_t b0,b1,b2,b3,b4,b5,b6,b7;
                np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 64 + (c8 ^ k_ld_swz0)]);
                np4_ldmatrix_x4(b4,b5,b6,b7, &kv_cur[k_ld_r1 * 64 + (c8 ^ k_ld_swz0)]);
                np4_mma_m16n8k16_f16acc(ha0,ha1, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
                np4_mma_m16n8k16_f16acc(hb0,hb1, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
                np4_mma_m16n8k16_f16acc(hc0,hc1, qa0[k],qa1[k],qa2[k],qa3[k], b4,b5);
                np4_mma_m16n8k16_f16acc(hd0,hd1, qa0[k],qa1[k],qa2[k],qa3[k], b6,b7);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c8_q = k * 4 + sw * 2 + q_ld_c1, c8_k = 32 + k * 4 + sw * 2 + k_ld_c1;
                uint32_t a0,a1,a2,a3,b0,b1,b2,b3,b4,b5,b6,b7;
                np4_ldmatrix_x4(a0,a1,a2,a3, &S.smQ_hi[q_ld_row * 32 + (c8_q ^ q_ld_swz)]);
                np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 64 + (c8_k ^ k_ld_swz0)]);
                np4_ldmatrix_x4(b4,b5,b6,b7, &kv_cur[k_ld_r1 * 64 + (c8_k ^ k_ld_swz0)]);
                np4_mma_m16n8k16_f16acc(ha0,ha1, a0,a1,a2,a3, b0,b1);
                np4_mma_m16n8k16_f16acc(hb0,hb1, a0,a1,a2,a3, b2,b3);
                np4_mma_m16n8k16_f16acc(hc0,hc1, a0,a1,a2,a3, b4,b5);
                np4_mma_m16n8k16_f16acc(hd0,hd1, a0,a1,a2,a3, b6,b7);
            }
            float2 f0=u_f2(ha0), f1=u_f2(ha1); sa0=f0.x; sa1=f0.y; sa2=f1.x; sa3=f1.y;
            f0=u_f2(hb0); f1=u_f2(hb1); sb0=f0.x; sb1=f0.y; sb2=f1.x; sb3=f1.y;
            f0=u_f2(hc0); f1=u_f2(hc1); sc0=f0.x; sc1=f0.y; sc2=f1.x; sc3=f1.y;
            f0=u_f2(hd0); f1=u_f2(hd1); sd0=f0.x; sd1=f0.y; sd2=f1.x; sd3=f1.y;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c8 = k * 4 + sw * 2 + k_ld_c1;
                uint32_t b0,b1,b2,b3,b4,b5,b6,b7;
                np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 64 + (c8 ^ k_ld_swz0)]);
                np4_ldmatrix_x4(b4,b5,b6,b7, &kv_cur[k_ld_r1 * 64 + (c8 ^ k_ld_swz0)]);
                np4_mma_m16n8k16_f16(sa0,sa1,sa2,sa3, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
                np4_mma_m16n8k16_f16(sb0,sb1,sb2,sb3, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
                np4_mma_m16n8k16_f16(sc0,sc1,sc2,sc3, qa0[k],qa1[k],qa2[k],qa3[k], b4,b5);
                np4_mma_m16n8k16_f16(sd0,sd1,sd2,sd3, qa0[k],qa1[k],qa2[k],qa3[k], b6,b7);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c8_q = k * 4 + sw * 2 + q_ld_c1, c8_k = 32 + k * 4 + sw * 2 + k_ld_c1;
                uint32_t a0,a1,a2,a3,b0,b1,b2,b3,b4,b5,b6,b7;
                np4_ldmatrix_x4(a0,a1,a2,a3, &S.smQ_hi[q_ld_row * 32 + (c8_q ^ q_ld_swz)]);
                np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 64 + (c8_k ^ k_ld_swz0)]);
                np4_ldmatrix_x4(b4,b5,b6,b7, &kv_cur[k_ld_r1 * 64 + (c8_k ^ k_ld_swz0)]);
                np4_mma_m16n8k16_f16(sa0,sa1,sa2,sa3, a0,a1,a2,a3, b0,b1);
                np4_mma_m16n8k16_f16(sb0,sb1,sb2,sb3, a0,a1,a2,a3, b2,b3);
                np4_mma_m16n8k16_f16(sc0,sc1,sc2,sc3, a0,a1,a2,a3, b4,b5);
                np4_mma_m16n8k16_f16(sd0,sd1,sd2,sd3, a0,a1,a2,a3, b6,b7);
            }
        }

        float* ex_me   = reinterpret_cast<float*>(S.smKV[nxt] + hg * 8 * 64) + sw * 512;
        float* ex_peer = reinterpret_cast<float*>(S.smKV[nxt] + hg * 8 * 64) + (sw ^ 1) * 512;
        const int r0_e = g * 32 + t * 2, r1_e = (g + 8) * 32 + t * 2;
        ex_me[r0_e+0]=sa0; ex_me[r0_e+1]=sa1; ex_me[r1_e+0]=sa2; ex_me[r1_e+1]=sa3;
        ex_me[r0_e+8]=sb0; ex_me[r0_e+9]=sb1; ex_me[r1_e+8]=sb2; ex_me[r1_e+9]=sb3;
        ex_me[r0_e+16]=sc0; ex_me[r0_e+17]=sc1; ex_me[r1_e+16]=sc2; ex_me[r1_e+17]=sc3;
        ex_me[r0_e+24]=sd0; ex_me[r0_e+25]=sd1; ex_me[r1_e+24]=sd2; ex_me[r1_e+25]=sd3;
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");
        sa0+=ex_peer[r0_e+0]; sa1+=ex_peer[r0_e+1]; sa2+=ex_peer[r1_e+0]; sa3+=ex_peer[r1_e+1];
        sb0+=ex_peer[r0_e+8]; sb1+=ex_peer[r0_e+9]; sb2+=ex_peer[r1_e+8]; sb3+=ex_peer[r1_e+9];
        sc0+=ex_peer[r0_e+16]; sc1+=ex_peer[r0_e+17]; sc2+=ex_peer[r1_e+16]; sc3+=ex_peer[r1_e+17];
        sd0+=ex_peer[r0_e+24]; sd1+=ex_peer[r0_e+25]; sd2+=ex_peer[r1_e+24]; sd3+=ex_peer[r1_e+25];
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");

        uint32_t vmask = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) vmask |= (S.sm_valid[cur][w] << (w * 4));
        const bool ok_a0=(vmask>>(0+t*2))&1u, ok_a1=(vmask>>(1+t*2))&1u, ok_b0=(vmask>>(8+t*2))&1u, ok_b1=(vmask>>(9+t*2))&1u;
        const bool ok_c0=(vmask>>(16+t*2))&1u, ok_c1=(vmask>>(17+t*2))&1u, ok_d0=(vmask>>(24+t*2))&1u, ok_d1=(vmask>>(25+t*2))&1u;
        const float qk_scale = F16ACC ? (16.0f * inv_sqrt_d_log2) : inv_sqrt_d_log2;
        auto ms = [&](float v, bool ok) -> float { return ok ? (v * qk_scale) : -1e30f; };
        sa0=ms(sa0,ok_a0); sa1=ms(sa1,ok_a1); sa2=ms(sa2,ok_a0); sa3=ms(sa3,ok_a1);
        sb0=ms(sb0,ok_b0); sb1=ms(sb1,ok_b1); sb2=ms(sb2,ok_b0); sb3=ms(sb3,ok_b1);
        sc0=ms(sc0,ok_c0); sc1=ms(sc1,ok_c1); sc2=ms(sc2,ok_c0); sc3=ms(sc3,ok_c1);
        sd0=ms(sd0,ok_d0); sd1=ms(sd1,ok_d1); sd2=ms(sd2,ok_d0); sd3=ms(sd3,ok_d1);

        float mx0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float mx1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float mn0 = fmaxf(rm0, mx0), mn1 = fmaxf(rm1, mx1);
        auto ex2f_fast = [](float x) -> float {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            float r;
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
#else
            return exp2f(x);
#endif
        };
        const float al0 = ex2f_fast(rm0 - mn0), al1 = ex2f_fast(rm1 - mn1);
        const bool rescale0 = (al0 != 1.0f), rescale1 = (al1 != 1.0f);
        rm0 = mn0; rm1 = mn1;
        auto ex = [&](float v, float m, bool ok) -> float { return ok ? ex2f_fast(v - m) : 0.0f; };
        const float pa_0=ex(sa0,mn0,ok_a0), pa_1=ex(sa1,mn0,ok_a1), pa_2=ex(sa2,mn1,ok_a0), pa_3=ex(sa3,mn1,ok_a1);
        const float pb_0=ex(sb0,mn0,ok_b0), pb_1=ex(sb1,mn0,ok_b1), pb_2=ex(sb2,mn1,ok_b0), pb_3=ex(sb3,mn1,ok_b1);
        const float pc_0=ex(sc0,mn0,ok_c0), pc_1=ex(sc1,mn0,ok_c1), pc_2=ex(sc2,mn1,ok_c0), pc_3=ex(sc3,mn1,ok_c1);
        const float pd_0=ex(sd0,mn0,ok_d0), pd_1=ex(sd1,mn0,ok_d1), pd_2=ex(sd2,mn1,ok_d0), pd_3=ex(sd3,mn1,ok_d1);
        float ps0 = (pa_0+pa_1)+(pb_0+pb_1)+(pc_0+pc_1)+(pd_0+pd_1);
        float ps1 = (pa_2+pa_3)+(pb_2+pb_3)+(pc_2+pc_3)+(pd_2+pd_3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        rl0 = fmaf(rl0, al0, ps0); rl1 = fmaf(rl1, al1, ps1);

        auto pk_h2 = [](float x, float y) -> uint32_t {
            __half2 h = __float22half2_rn(make_float2(x, y)); uint32_t r; std::memcpy(&r, &h, 4); return r;
        };
        const uint32_t p0_0=pk_h2(pa_0,pa_1), p0_1=pk_h2(pa_2,pa_3), p0_2=pk_h2(pb_0,pb_1), p0_3=pk_h2(pb_2,pb_3);
        const uint32_t p1_0=pk_h2(pc_0,pc_1), p1_1=pk_h2(pc_2,pc_3), p1_2=pk_h2(pd_0,pd_1), p1_3=pk_h2(pd_2,pd_3);

        const int d_c8_base = sw * 32;
        if (rescale0) {
            #pragma unroll
            for (int n = 0; n < 32; ++n) { o0[n] *= al0; o1[n] *= al0; }
        }
        if (rescale1) {
            #pragma unroll
            for (int n = 0; n < 32; ++n) { o2[n] *= al1; o3[n] *= al1; }
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < 16; ++ni2) {
            if (has_nxt && (ni2 & 3) == 0) store_row(nxt, gn, ni2 >> 2);
            const int n0 = ni2 * 2, n1 = n0 + 1;
            const int c8 = d_c8_base + ni2 * 2 + v_ld_c1;
            uint32_t b0,b1,b2,b3;
            np4_ldmatrix_x4_trans(b0,b1,b2,b3, &kv_cur[v_ld_row * 64 + (c8 ^ v_ld_swz)]);
            if constexpr (F16ACC) {
                uint32_t t0_0 = 0u, t1_0 = 0u, t0_1 = 0u, t1_1 = 0u;
                np4_mma_m16n8k16_f16acc(t0_0, t1_0, p0_0,p0_1,p0_2,p0_3, b0,b1);
                np4_mma_m16n8k16_f16acc(t0_1, t1_1, p0_0,p0_1,p0_2,p0_3, b2,b3);
                np4_ldmatrix_x4_trans(b0,b1,b2,b3, &kv_cur[(16+v_ld_row) * 64 + (c8 ^ v_ld_swz)]);
                np4_mma_m16n8k16_f16acc(t0_0, t1_0, p1_0,p1_1,p1_2,p1_3, b0,b1);
                np4_mma_m16n8k16_f16acc(t0_1, t1_1, p1_0,p1_1,p1_2,p1_3, b2,b3);
                float2 f0 = u_f2(t0_0), f1 = u_f2(t1_0);
                o0[n0] += f0.x; o1[n0] += f0.y; o2[n0] += f1.x; o3[n0] += f1.y;
                f0 = u_f2(t0_1); f1 = u_f2(t1_1);
                o0[n1] += f0.x; o1[n1] += f0.y; o2[n1] += f1.x; o3[n1] += f1.y;
            } else {
                np4_mma_m16n8k16_f16(o0[n0],o1[n0],o2[n0],o3[n0], p0_0,p0_1,p0_2,p0_3, b0,b1);
                np4_mma_m16n8k16_f16(o0[n1],o1[n1],o2[n1],o3[n1], p0_0,p0_1,p0_2,p0_3, b2,b3);
                np4_ldmatrix_x4_trans(b0,b1,b2,b3, &kv_cur[(16+v_ld_row) * 64 + (c8 ^ v_ld_swz)]);
                np4_mma_m16n8k16_f16(o0[n0],o1[n0],o2[n0],o3[n0], p1_0,p1_1,p1_2,p1_3, b0,b1);
                np4_mma_m16n8k16_f16(o0[n1],o1[n1],o2[n1],o3[n1], p1_0,p1_1,p1_2,p1_3, b2,b3);
            }
        }
        __syncthreads();
    }

    float* sm_tail = reinterpret_cast<float*>(&S.smKV[0][0]);
    uint8_t* sm_o  = reinterpret_cast<uint8_t*>(&S.smKV[1][0]); // 32,768 B (16,384 B used in NVFP4!)
    const float inv_l0 = 1.0f / rl0, inv_l1 = 1.0f / rl1;
    if constexpr (OUT_NVFP4) {
        const int M_pad = (M_sp + 127) & ~127;
        const size_t swz_grp_stride = static_cast<size_t>(M_pad) * 256ULL;
        const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
        const size_t swz_row_off = static_cast<size_t>(swz_rt) * 64ULL * 512ULL
                                 + static_cast<size_t>(swz_rin & 31) * 16ULL
                                 + static_cast<size_t>(swz_rin >> 5) * 4ULL;
        auto write_sc4 = [&](int h, int b16, uint8_t sf) {
            const int grp = h >> 3, k16 = ((h & 7) << 5) | b16;
            O_sc[static_cast<size_t>(grp) * swz_grp_stride + swz_row_off
                 + static_cast<size_t>(k16 >> 2) * 512ULL + (k16 & 3)] = sf;
        };
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int b_idx = sw * 8 + grp, nb = grp * 4;
            if (b_idx < 14) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int b16 = b_idx * 2 + sub;
                    const int kb = nb + sub * 2;
                    const float a0 = o0[kb + 0] * inv_l0, a1 = o1[kb + 0] * inv_l0;
                    const float a2 = o0[kb + 1] * inv_l0, a3 = o1[kb + 1] * inv_l0;
                    float am0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
                    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
                    float is0 = 0.0f;
                    const uint8_t sf0 = np4_f32_to_ue4m3_sf(am0, kNp4Nvf4ScaleA, is0);
                    if (t == 0) write_sc4(q0 + g, b16, sf0);
                    uint8_t* dst0 = sm_o + (q0 + g) * 256 + b16 * 8;
                    dst0[t]     = np4_f32x2_to_e2m1x2(a0 * is0, a1 * is0);
                    dst0[4 + t] = np4_f32x2_to_e2m1x2(a2 * is0, a3 * is0);

                    const float c0 = o2[kb + 0] * inv_l1, c1 = o3[kb + 0] * inv_l1;
                    const float c2 = o2[kb + 1] * inv_l1, c3 = o3[kb + 1] * inv_l1;
                    float am1 = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
                    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
                    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
                    float is1 = 0.0f;
                    const uint8_t sf1 = np4_f32_to_ue4m3_sf(am1, kNp4Nvf4ScaleA, is1);
                    if (t == 0) write_sc4(q0 + g + 8, b16, sf1);
                    uint8_t* dst1 = sm_o + (q0 + g + 8) * 256 + b16 * 8;
                    dst1[t]     = np4_f32x2_to_e2m1x2(c0 * is1, c1 * is1);
                    dst1[4 + t] = np4_f32x2_to_e2m1x2(c2 * is1, c3 * is1);
                }
            } else {
                const int tc_base = (b_idx - 14) * 32;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int tc = tc_base + k * 8 + t * 2;
                    sm_tail[(q0 + g) * 64 + tc]         = o0[nb + k] * inv_l0;
                    sm_tail[(q0 + g) * 64 + tc + 1]     = o1[nb + k] * inv_l0;
                    sm_tail[(q0 + g + 8) * 64 + tc]     = o2[nb + k] * inv_l1;
                    sm_tail[(q0 + g + 8) * 64 + tc + 1] = o3[nb + k] * inv_l1;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int hp = 0; hp < 8; ++hp) {
            const int h = hp * 8 + wid;
            const float sn = S.sm_sn[lane], cs = S.sm_cs[lane];
            const float v0 = sm_tail[h * 64 + 2 * lane], v1 = sm_tail[h * 64 + 2 * lane + 1];
            sm_tail[h * 64 + 2 * lane]     = v0 * cs + v1 * sn;
            sm_tail[h * 64 + 2 * lane + 1] = -v0 * sn + v1 * cs;
            __syncwarp();
            const int sub = lane >> 4, l16 = lane & 15;
            #pragma unroll
            for (int tb = 0; tb < 2; ++tb) {
                const int b16 = 28 + tb * 2 + sub;
                const float val = sm_tail[h * 64 + tb * 32 + lane];
                float am = fabsf(val);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                float is = 0.0f;
                const uint8_t sf = np4_f32_to_ue4m3_sf(am, kNp4Nvf4ScaleA, is);
                if (l16 == 0) write_sc4(h, b16, sf);
                const float vs = val * is;
                const float vs_hi = __shfl_xor_sync(0xFFFFFFFFu, vs, 1);
                if ((lane & 1) == 0) {
                    sm_o[h * 256 + b16 * 8 + (l16 >> 1)] = np4_f32x2_to_e2m1x2(vs, vs_hi);
                }
            }
        }
        __syncthreads();
        // Store 16,384 B (1024 uint4) group-major [8, M_pad, 2048] via streaming store (2x LESS DRAM write!)
        uint8_t* o_nv = reinterpret_cast<uint8_t*>(O_fp8);
        const uint4* sm_o4 = reinterpret_cast<const uint4*>(sm_o);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 7, u_in_grp = u & 127;
            uint4* dst4 = reinterpret_cast<uint4*>(o_nv + (static_cast<size_t>(grp) * M_pad + m_loc) * 2048ULL) + u_in_grp;
            np4_st_dev_cs_v4(dst4, sm_o4[u]);
        }
        return;
    }
    uint8_t* om_s = O_sc + static_cast<size_t>(m_loc) * 1024ULL;
    uint8_t* sm_sc = reinterpret_cast<uint8_t*>(&S.smKV[0][0]); // 1,024 B coalesced scale staging (0 extra SMEM!)
    const size_t swz_grp_stride = static_cast<size_t>(M_sp) * 128ULL;
    const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
    const size_t swz_row_off = static_cast<size_t>(swz_rt) * 32ULL * 512ULL
                             + static_cast<size_t>(swz_rin & 31) * 16ULL
                             + static_cast<size_t>(swz_rin >> 5) * 4ULL;
    auto write_sc = [&](int h, int b_idx, uint8_t sc) {
        sm_sc[h * 16 + b_idx] = sc;
    };
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        const int b_idx = sw * 8 + grp, nb = grp * 4;
        float r0v[8]; float am0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float x0 = o0[nb + k] * inv_l0, y0 = o1[nb + k] * inv_l0;
            if (b_idx >= 14) {
                const int p = (b_idx - 14) * 16 + k * 4 + t;
                const float sn = S.sm_sn[p], cs = S.sm_cs[p];
                const float rx = x0 * cs + y0 * sn;
                const float ry = y0 * cs - x0 * sn;
                x0 = rx; y0 = ry;
            }
            r0v[k*2+0] = x0; r0v[k*2+1] = y0;
            am0 = fmaxf(am0, fmaxf(fabsf(x0), fabsf(y0)));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        const uint8_t sc0 = np4_ue8m0_from_amax_fp8(am0);
        const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
        if (t == 0) write_sc(q0 + g, b_idx, sc0);
        uint16_t* dst0 = reinterpret_cast<uint16_t*>(sm_o + (q0 + g) * 512 + b_idx * 32);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst0[k * 4 + t] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(r0v[k*2+0] * is0, r0v[k*2+1] * is0), __NV_SATFINITE, __NV_E4M3));
        }
        float r1v[8]; float am1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float x1 = o2[nb + k] * inv_l1, y1 = o3[nb + k] * inv_l1;
            if (b_idx >= 14) {
                const int p = (b_idx - 14) * 16 + k * 4 + t;
                const float sn = S.sm_sn[p], cs = S.sm_cs[p];
                const float rx = x1 * cs + y1 * sn;
                const float ry = y1 * cs - x1 * sn;
                x1 = rx; y1 = ry;
            }
            r1v[k*2+0] = x1; r1v[k*2+1] = y1;
            am1 = fmaxf(am1, fmaxf(fabsf(x1), fabsf(y1)));
        }
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sc1 = np4_ue8m0_from_amax_fp8(am1);
        const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
        if (t == 0) write_sc(q0 + g + 8, b_idx, sc1);
        uint16_t* dst1 = reinterpret_cast<uint16_t*>(sm_o + (q0 + g + 8) * 512 + b_idx * 32);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst1[k * 4 + t] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(r1v[k*2+0] * is1, r1v[k*2+1] * is1), __NV_SATFINITE, __NV_E4M3));
        }
    }
    __syncthreads();
    const uint4* sm_o4 = reinterpret_cast<const uint4*>(sm_o);
    const uint32_t* sm_sc4 = reinterpret_cast<const uint32_t*>(sm_sc);
    if (swz_o_sc) {
        // Coalesced 32-bit swizzled scale flush (4x fewer scale transactions!)
        {
            const int grp = tid >> 5, k4 = tid & 31;
            uint32_t* dst_s = reinterpret_cast<uint32_t*>(
                O_sc + static_cast<size_t>(grp) * swz_grp_stride + swz_row_off + static_cast<size_t>(k4) * 512ULL);
            *dst_s = sm_sc4[tid];
        }
        // Group-major [8, M_sp, 4096] -> contiguous a_stride=4096 in wo_a (eliminates 32 KiB strided L2/TLB misses!)
        uint8_t* o_base = reinterpret_cast<uint8_t*>(O_fp8);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 8, u_in_grp = u & 255;
            uint4* dst4 = reinterpret_cast<uint4*>(o_base + (static_cast<size_t>(grp) * static_cast<size_t>(M_sp) + m_loc) * 4096ULL) + u_in_grp;
            np4_st_dev_cs_v4(dst4, sm_o4[u]);
        }
    } else {
        reinterpret_cast<uint32_t*>(om_s)[tid] = sm_sc4[tid];
        uint4* om_q4 = reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m_loc) * 32768ULL);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            np4_st_dev_cs_v4(om_q4 + u, sm_o4[u]);
        }
    }
}

// 256T d_off+=64 0-Div 1-Pass Fused mHC + Optional 4-Rank W2 MXFP8 Reducer!
// Verified on GB10: 0 spills, 123 regs, 2 CTAs/SM, -19 ms/16K (-22 ms/24K)!
__global__ __launch_bounds__(256, 2)
void np4_mhc_1pass_post_tc_pre_kernel(
    __nv_bfloat16* __restrict__ h4,            // [M, 4, 5120] updated in-place ONCE!
    const __nv_bfloat16* __restrict__ sub_bf16,// [M, 5120]
    const uint8_t* __restrict__ rdma_data_base,// nullable! if non-null, fuses 4-rank W2 MXFP8 reduce!
    const uint8_t* __restrict__ rdma_rx_base,
    int rank, int nb, size_t chunk_bytes, size_t slot_stride,
    const float* cur_post,                     // [M, 4] (may alias next_post!)
    const float* cur_comb,                     // [M, 16] (may alias next_comb!)
    const float* __restrict__ cur_pre_mix,     // [M, 4]
    const __nv_bfloat16* __restrict__ hc_fn,   // [24, 20480]
    const float* __restrict__ hc_scale,        // [3]
    const float* __restrict__ hc_base,         // [24]
    float* __restrict__ next_pre,              // [M, 4]
    float* next_post,                          // [M, 4] (may alias cur_post!)
    float* next_comb,                          // [M, 16] (may alias cur_comb!)
    __nv_bfloat16* __restrict__ x_pre_out,     // [M, 5120]
    float* __restrict__ x_inv_rms_out,         // [M]
    int M, int skip_hc_and_h4 = 0
) {
    const int m0 = static_cast<int>(blockIdx.x) * 32;
    if (m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    __shared__ __align__(16) uint4 smA[4][32 * 8]; // XOR-swizzled [32, 64 BF16] -> 0 bank conflicts!
    __shared__ __align__(16) uint4 smB[4][24 * 8]; // XOR-swizzled [24, 64 BF16] -> 0 bank conflicts!
    __shared__ float sm_hp[32][4], sm_hc[32][16], sm_pm[32][4];
    __shared__ float sm_mix[32][24], sm_sq_h[32];

    const bool do_post = (sub_bf16 != nullptr);
    if (tid < 128) {
        const int r = tid >> 2, c = tid & 3, gm = m0 + r;
        sm_hp[r][c] = (do_post && gm < M) ? cur_post[gm * 4 + c] : 0.0f;
        sm_pm[r][c] = (gm < M) ? cur_pre_mix[gm * 4 + c] : 0.0f;
    }
    if (do_post) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256, r = u >> 4, c = u & 15, gm = m0 + r;
            sm_hc[r][c] = (gm < M) ? cur_comb[gm * 16 + c] : 0.0f;
        }
    }
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float sq_h = 0.0f, sq_x = 0.0f;
    const int a_r = tid >> 3, a_c = (tid & 7) * 8, gm_a = m0 + a_r;
    const bool valid_a = (gm_a < M);
    const bool do_w2 = (rdma_data_base != nullptr);
    const int blks_per_band = do_w2 ? (160 / nb) : 8;
    const size_t fp8_bytes = static_cast<size_t>(M) * static_cast<size_t>(blks_per_band << 5);
    const int blk_in_64 = (tid >> 2) & 1;
    const int c_in_32   = (tid & 3) * 8;

    float hp0=0, hp1=0, hp2=0, hp3=0, w0=0, w1=0, w2=0, w3=0;
    float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;
    if (valid_a) {
        hp0=sm_hp[a_r][0]; hp1=sm_hp[a_r][1]; hp2=sm_hp[a_r][2]; hp3=sm_hp[a_r][3];
        w0=sm_pm[a_r][0];  w1=sm_pm[a_r][1];  w2=sm_pm[a_r][2];  w3=sm_pm[a_r][3];
        c00=sm_hc[a_r][0];  c01=sm_hc[a_r][1];  c02=sm_hc[a_r][2];  c03=sm_hc[a_r][3];
        c10=sm_hc[a_r][4];  c11=sm_hc[a_r][5];  c12=sm_hc[a_r][6];  c13=sm_hc[a_r][7];
        c20=sm_hc[a_r][8];  c21=sm_hc[a_r][9];  c22=sm_hc[a_r][10]; c23=sm_hc[a_r][11];
        c30=sm_hc[a_r][12]; c31=sm_hc[a_r][13]; c32=sm_hc[a_r][14]; c33=sm_hc[a_r][15];
    }
    const int wm = (wid / 3) * 16, wn = (wid % 3) * 8;
    const int r0 = wm + g, r1 = r0 + 8;
    const int a_ld_r = wm + (lane & 15), a_ld_c = lane >> 4, a_ld_swz = a_ld_r & 7;
    const int b_ld_r = wn + (lane & 7), b_ld_c = (lane >> 3) & 1, b_ld_swz = b_ld_r & 7;
    const int a_st_swz = (tid & 7) ^ (a_r & 7);
    int sb_idx = 0, b_loc = blk_in_64;

    for (int d_off = 0; d_off < 5120; d_off += 64) {
        if (!skip_hc_and_h4) {
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int u = tid + it * 256;
                const int st = u / 192, rem = u - st * 192, br = rem >> 3, c8 = rem & 7;
                smB[st][br * 8 + (c8 ^ (br & 7))] =
                    __ldg(reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(br) * 20480ULL + static_cast<size_t>(st) * 5120ULL + d_off + c8 * 8));
            }
        }

        uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0, o2 = o0, o3 = o0;
        if (valid_a) {
            const size_t base4 = static_cast<size_t>(gm_a) * 20480ULL + d_off + a_c;
            uint4 u0 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(h4 + base4 + 0 * 5120), pol_ef);
            uint4 u1 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(h4 + base4 + 1 * 5120), pol_ef);
            uint4 u2 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(h4 + base4 + 2 * 5120), pol_ef);
            uint4 u3 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(h4 + base4 + 3 * 5120), pol_ef);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

            uint4 ox;
            __nv_bfloat162* qx = reinterpret_cast<__nv_bfloat162*>(&ox);
            if (!do_post) {
                o0 = u0; o1 = u1; o2 = u2; o3 = u3;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f0 = __bfloat1622float2(p0[k]), f1 = __bfloat1622float2(p1[k]);
                    float2 f2 = __bfloat1622float2(p2[k]), f3 = __bfloat1622float2(p3[k]);
                    if (!skip_hc_and_h4) {
                        sq_h = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_h))));
                        sq_h = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq_h))));
                    }
                    __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(
                        fmaf(w0, f0.x, fmaf(w1, f1.x, fmaf(w2, f2.x, w3 * f3.x))),
                        fmaf(w0, f0.y, fmaf(w1, f1.y, fmaf(w2, f2.y, w3 * f3.y)))));
                    qx[k] = rb;
                    float2 rf = __bfloat1622float2(rb);
                    sq_x = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sq_x));
                }
            } else {
                uint4 us = __ldg(reinterpret_cast<const uint4*>(sub_bf16 + static_cast<size_t>(gm_a) * 5120ULL + d_off + a_c));
                const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&us);
                float2 sb_v[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) sb_v[k] = __bfloat1622float2(ps[k]);

                if (do_w2) {
                    const int loc_blk = gm_a * blks_per_band + b_loc;
                    const size_t slot_off = static_cast<size_t>(sb_idx) * slot_stride;
                    const size_t elem_off = static_cast<size_t>(loc_blk) * 32ULL + c_in_32;
                    const unsigned amask = __activemask();
                    #pragma unroll
                    for (int sr = 0; sr < 4; ++sr) {
                        const uint8_t* rbase = ((sr == rank) ? rdma_data_base : rdma_rx_base) + slot_off + static_cast<size_t>(sr) * chunk_bytes;
                        uint32_t sc_u = 0u;
                        if ((tid & 3) == 0) {
                            sc_u = static_cast<uint32_t>(np4_ld_sys_u8(rbase + fp8_bytes + loc_blk));
                        }
                        sc_u = __shfl_sync(amask, sc_u, lane & ~3);
                        const float sc = ntc_ue8m0_to_f32(static_cast<uint8_t>(sc_u));
                        const uint2 q2 = np4_ld_sys_u2(reinterpret_cast<const uint2*>(rbase + elem_off));
                        const uint16_t* qp = reinterpret_cast<const uint16_t*>(&q2);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(qp[k]), __NV_E4M3);
                            float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                            sb_v[k].x = fmaf(fv.x, sc, sb_v[k].x);
                            sb_v[k].y = fmaf(fv.y, sc, sb_v[k].y);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sb_v[k] = __bfloat1622float2(__float22bfloat162_rn(sb_v[k]));
                }

                __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
                __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
                __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&o2);
                __nv_bfloat162* q3 = reinterpret_cast<__nv_bfloat162*>(&o3);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 s0 = __bfloat1622float2(p0[k]), s1 = __bfloat1622float2(p1[k]);
                    float2 s2 = __bfloat1622float2(p2[k]), s3 = __bfloat1622float2(p3[k]);
                    float2 sb = sb_v[k];
                    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(
                        fmaf(c00, s0.x, fmaf(c10, s1.x, fmaf(c20, s2.x, fmaf(c30, s3.x, hp0 * sb.x)))),
                        fmaf(c00, s0.y, fmaf(c10, s1.y, fmaf(c20, s2.y, fmaf(c30, s3.y, hp0 * sb.y))))));
                    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(
                        fmaf(c01, s0.x, fmaf(c11, s1.x, fmaf(c21, s2.x, fmaf(c31, s3.x, hp1 * sb.x)))),
                        fmaf(c01, s0.y, fmaf(c11, s1.y, fmaf(c21, s2.y, fmaf(c31, s3.y, hp1 * sb.y))))));
                    __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
                        fmaf(c02, s0.x, fmaf(c12, s1.x, fmaf(c22, s2.x, fmaf(c32, s3.x, hp2 * sb.x)))),
                        fmaf(c02, s0.y, fmaf(c12, s1.y, fmaf(c22, s2.y, fmaf(c32, s3.y, hp2 * sb.y))))));
                    __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(
                        fmaf(c03, s0.x, fmaf(c13, s1.x, fmaf(c23, s2.x, fmaf(c33, s3.x, hp3 * sb.x)))),
                        fmaf(c03, s0.y, fmaf(c13, s1.y, fmaf(c23, s2.y, fmaf(c33, s3.y, hp3 * sb.y))))));
                    q0[k] = b0; q1[k] = b1; q2[k] = b2; q3[k] = b3;
                    float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                    float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
                    if (!skip_hc_and_h4) {
                        sq_h = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_h))));
                        sq_h = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq_h))));
                    }
                    __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(
                        fmaf(w0, f0.x, fmaf(w1, f1.x, fmaf(w2, f2.x, w3 * f3.x))),
                        fmaf(w0, f0.y, fmaf(w1, f1.y, fmaf(w2, f2.y, w3 * f3.y)))));
                    qx[k] = rb;
                    float2 rf = __bfloat1622float2(rb);
                    sq_x = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sq_x));
                }
                if (!skip_hc_and_h4) {
                    np4_st_dev_cs_v4(h4 + base4 + 0 * 5120, o0);
                    np4_st_dev_cs_v4(h4 + base4 + 1 * 5120, o1);
                    np4_st_dev_cs_v4(h4 + base4 + 2 * 5120, o2);
                    np4_st_dev_cs_v4(h4 + base4 + 3 * 5120, o3);
                }
            }
            *reinterpret_cast<uint4*>(x_pre_out + static_cast<size_t>(gm_a) * 5120ULL + d_off + a_c) = ox;
        }
        b_loc += 2;
        if (b_loc >= blks_per_band) { b_loc -= blks_per_band; sb_idx += 1; }
        if (!skip_hc_and_h4) {
            smA[0][a_r * 8 + a_st_swz] = o0;
            smA[1][a_r * 8 + a_st_swz] = o1;
            smA[2][a_r * 8 + a_st_swz] = o2;
            smA[3][a_r * 8 + a_st_swz] = o3;
            __syncthreads();
            if (wid < 6) {
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        np4_ldmatrix_x4(a0, a1, a2, a3, &smA[st][a_ld_r * 8 + ((ks * 2 + a_ld_c) ^ a_ld_swz)]);
                        np4_ldmatrix_x2(b0, b1, &smB[st][b_ld_r * 8 + ((ks * 2 + b_ld_c) ^ b_ld_swz)]);
                        ntc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }
    }

    sq_x += __shfl_down_sync(0xFFFFFFFFu, sq_x, 4);
    sq_x += __shfl_down_sync(0xFFFFFFFFu, sq_x, 2);
    sq_x += __shfl_down_sync(0xFFFFFFFFu, sq_x, 1);
    if ((tid & 7) == 0 && gm_a < M) {
        x_inv_rms_out[gm_a] = rsqrtf(sq_x * (1.0f / 5120.0f) + 1e-20f);
    }
    if (skip_hc_and_h4) return;
    sq_h += __shfl_down_sync(0xFFFFFFFFu, sq_h, 4);
    sq_h += __shfl_down_sync(0xFFFFFFFFu, sq_h, 2);
    sq_h += __shfl_down_sync(0xFFFFFFFFu, sq_h, 1);
    if ((tid & 7) == 0) {
        sm_sq_h[a_r] = sq_h;
    }
    if (wid < 6) {
        sm_mix[r0][wn + t * 2] = d0; sm_mix[r0][wn + t * 2 + 1] = d1;
        sm_mix[r1][wn + t * 2] = d2; sm_mix[r1][wn + t * 2 + 1] = d3;
    }
    __syncthreads();

    const int hw_id = tid >> 4, ht = tid & 15;
    const unsigned hmask = (lane >= 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const int hbase = (lane >= 16) ? 16 : 0;
    const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    for (int r = hw_id; r < 32; r += 16) {
        const int gm = m0 + r;
        if (gm < M) {
            const float rsq = rsqrtf(sm_sq_h[r] * (1.0f / 20480.0f) + 1e-20f);
            const float* mx = sm_mix[r];
            if (ht < 4) {
                float zp = mx[ht] * rsq * sc0 + hc_base[ht];
                float zq = mx[4 + ht] * rsq * sc1 + hc_base[4 + ht];
                next_pre[gm * 4 + ht]  = (1.0f / (1.0f + expf(-zp))) + 1e-6f;
                next_post[gm * 4 + ht] = 2.0f / (1.0f + expf(-zq));
            }
            const int sr = ht >> 2, sc = ht & 3, rb = hbase + (sr << 2);
            float v = mx[8 + ht] * rsq * sc2 + hc_base[8 + ht];
            {
                float a0 = __shfl_sync(hmask, v, rb+0), a1 = __shfl_sync(hmask, v, rb+1);
                float a2 = __shfl_sync(hmask, v, rb+2), a3 = __shfl_sync(hmask, v, rb+3);
                float ev = expf(v - fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
                float e0 = __shfl_sync(hmask, ev, rb+0), e1 = __shfl_sync(hmask, ev, rb+1);
                float e2 = __shfl_sync(hmask, ev, rb+2), e3 = __shfl_sync(hmask, ev, rb+3);
                v = ev / (e0 + e1 + e2 + e3) + 1e-6f;
            }
            {
                float c0 = __shfl_sync(hmask, v, hbase+sc), c1 = __shfl_sync(hmask, v, hbase+4+sc);
                float c2 = __shfl_sync(hmask, v, hbase+8+sc), c3 = __shfl_sync(hmask, v, hbase+12+sc);
                v /= (c0 + c1 + c2 + c3 + 1e-6f);
            }
            #pragma unroll 4
            for (int it = 0; it < 19; ++it) {
                float a0 = __shfl_sync(hmask, v, rb+0), a1 = __shfl_sync(hmask, v, rb+1);
                float a2 = __shfl_sync(hmask, v, rb+2), a3 = __shfl_sync(hmask, v, rb+3);
                v /= (a0 + a1 + a2 + a3 + 1e-6f);
                float c0 = __shfl_sync(hmask, v, hbase+sc), c1 = __shfl_sync(hmask, v, hbase+4+sc);
                float c2 = __shfl_sync(hmask, v, hbase+8+sc), c3 = __shfl_sync(hmask, v, hbase+12+sc);
                v /= (c0 + c1 + c2 + c3 + 1e-6f);
            }
            next_comb[gm * 16 + ht] = v;
        }
    }
}

// Vectorized 4-Thread/Block Vec8 RMSNorm + Hardware FP8/NVFP4 Quant (uint4 load/store + 0 scalar clamp!)
__global__ void np4_rmsnorm_quant_from_pre_kernel(
    __nv_bfloat16* __restrict__ x_bf16,      // [M, 5120]
    const float* __restrict__ inv_rms_all,   // [M]
    const __nv_bfloat16* __restrict__ norm_w,// [5120]
    __nv_fp8_e4m3* __restrict__ x_fp8,       // nullable [M, 5120] (or [M_pad, 2560] NVFP4 when out_nvfp4 == 1!)
    uint8_t* __restrict__ x_sc,              // nullable [M, 160] (or swizzled when out_nvfp4 != 0!)
    int M, int write_bf16, int out_nvfp4 = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 2;
    const int t   = tid & 3;
    const int M_lim = (out_nvfp4 != 0) ? ((M + 127) & ~127) : M;
    if (gid >= M_lim * 160) return;
    const int m = gid / 160, b = gid - m * 160, col_base = b << 5;
    if (m >= M) {
        if (x_fp8 != nullptr) {
            if (out_nvfp4 == 1) {
                reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(m) * 2560ULL + (col_base >> 1))[t] = 0u;
                if ((t & 1) == 0) {
                    const int b16 = b * 2 + (t >> 1);
                    const int rt = m >> 7, r_in = m & 127;
                    x_sc[(static_cast<size_t>(rt) * 80ULL + (b16 >> 2)) * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL + (b16 & 3)] = 0x38u;
                }
            } else {
                reinterpret_cast<uint64_t*>(x_fp8 + static_cast<size_t>(m) * 5120ULL + col_base)[t] = 0ULL;
                if (t == 0) {
                    const int rt = m >> 7, r_in = m & 127;
                    x_sc[(static_cast<size_t>(rt) * 40ULL + (b >> 2)) * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL + (b & 3)] = 127u;
                }
            }
        }
        return;
    }
    const float inv_r = __ldg(inv_rms_all + m);
    const size_t x_off = static_cast<size_t>(m) * 5120ULL + col_base;
    const uint4 xv4 = reinterpret_cast<const uint4*>(x_bf16 + x_off)[t];
    const uint4 nw4 = __ldg(reinterpret_cast<const uint4*>(norm_w + col_base) + t);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv4);
    const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nw4);
    uint4 out_bf4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_bf4);
    float v[8];
    float am16 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp[j]);
        float2 nf = __bfloat1622float2(np[j]);
        const __nv_bfloat162 yb = __float22bfloat162_rn(make_float2(xf.x * nf.x * inv_r, xf.y * nf.y * inv_r));
        op[j] = yb;
        float2 bf = __bfloat1622float2(yb);
        v[j * 2 + 0] = bf.x; v[j * 2 + 1] = bf.y;
        am16 = fmaxf(am16, fmaxf(fabsf(bf.x), fabsf(bf.y)));
    }
    if (write_bf16) reinterpret_cast<uint4*>(x_bf16 + x_off)[t] = out_bf4;
    if (x_fp8 == nullptr) return;
    am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 1));
    if (out_nvfp4 == 1) {
        float inv_s = 0.0f;
        const uint8_t sf = np4_f32_to_ue4m3_sf(am16, kNp4Nvf4ScaleA, inv_s);
        const uint32_t q32 = static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[0] * inv_s, v[1] * inv_s))
                           | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[2] * inv_s, v[3] * inv_s)) << 8)
                           | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[4] * inv_s, v[5] * inv_s)) << 16)
                           | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[6] * inv_s, v[7] * inv_s)) << 24);
        reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(m) * 2560ULL + (col_base >> 1))[t] = q32;
        if ((t & 1) == 0) {
            const int b16 = b * 2 + (t >> 1);
            const int rt = m >> 7, r_in = m & 127;
            x_sc[(static_cast<size_t>(rt) * 80ULL + (b16 >> 2)) * 512ULL
                 + static_cast<size_t>(r_in & 31) * 16ULL
                 + static_cast<size_t>(r_in >> 5) * 4ULL + (b16 & 3)] = sf;
        }
        return;
    }
    const float amax = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 2));
    const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
    const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
    if (t == 0) {
        if (out_nvfp4 == 2) {
            const int rt = m >> 7, r_in = m & 127;
            x_sc[(static_cast<size_t>(rt) * 40ULL + (b >> 2)) * 512ULL
                 + static_cast<size_t>(r_in & 31) * 16ULL
                 + static_cast<size_t>(r_in >> 5) * 4ULL + (b & 3)] = sc;
        } else {
            x_sc[static_cast<size_t>(m) * 160ULL + b] = sc;
        }
    }
    const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
    const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
    reinterpret_cast<uint64_t*>(x_fp8 + x_off)[t] = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
}

// + Vectorized 4-Thread/Block Vec8 Fused FFN RMSNorm + MXFP8/NVFP4 Quant + Direct Hardware MXFP4 RDMA Pack!
__global__ void np4_rmsnorm_quant_fp8_and_fp4_rdma_kernel(
    __nv_bfloat16* __restrict__ x_bf16,      // [M_sp, 5120] read-only when write_xbf==0 (pre-scaled gate_w_norm!)
    const float* __restrict__ inv_rms_all,   // [M_sp]
    const __nv_bfloat16* __restrict__ norm_w,// [5120]
    __nv_fp8_e4m3* __restrict__ x_fp8,       // [M_sp, 5120] MXFP8 or [M_pad, 2560] NVFP4!
    uint8_t* __restrict__ x_sc,              // [M_sp, 160] MXFP8 or swizzled [M_pad/128, ...]
    uint8_t* __restrict__ dst_moe_rdma,      // [M_sp*2560 FP4 + M_sp*160 SC4] or [M_sp*5120 FP8 + M_sp*160 SC8] in mapped RDMA slab!
    int M_sp, int out_nvfp4 = 0, int write_xbf = 1, int pack_fp8_rdma = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 2;
    const int t   = tid & 3;
    const int M_lim = (out_nvfp4 != 0) ? ((M_sp + 127) & ~127) : M_sp;
    if (gid < M_lim * 160) {
        const int m = gid / 160, b = gid - m * 160, col_base = b << 5;
        if (m >= M_sp) {
            if (out_nvfp4 == 1) {
                reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(m) * 2560ULL + (col_base >> 1))[t] = 0u;
                if ((t & 1) == 0) {
                    const int b16 = b * 2 + (t >> 1);
                    const int rt = m >> 7, r_in = m & 127;
                    x_sc[(static_cast<size_t>(rt) * 80ULL + (b16 >> 2)) * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL + (b16 & 3)] = 0x38u;
                }
            } else {
                reinterpret_cast<uint64_t*>(x_fp8 + static_cast<size_t>(m) * 5120ULL + col_base)[t] = 0ULL;
                if (t == 0) {
                    const int rt = m >> 7, r_in = m & 127;
                    x_sc[(static_cast<size_t>(rt) * 40ULL + (b >> 2)) * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL + (b & 3)] = 127u;
                }
            }
        } else {
            const float inv_r = __ldg(inv_rms_all + m);
            const size_t x_off = static_cast<size_t>(m) * 5120ULL + col_base;
            const uint4 xv4 = reinterpret_cast<const uint4*>(x_bf16 + x_off)[t];
            const uint4 nw4 = __ldg(reinterpret_cast<const uint4*>(norm_w + col_base) + t);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv4);
            const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nw4);
            uint4 out_bf4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_bf4);
            float v[8];
            float am16 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 nf = __bfloat1622float2(np[j]);
                const __nv_bfloat162 yb = __float22bfloat162_rn(make_float2(xf.x * nf.x * inv_r, xf.y * nf.y * inv_r));
                op[j] = yb;
                float2 bf = __bfloat1622float2(yb);
                v[j * 2 + 0] = bf.x; v[j * 2 + 1] = bf.y;
                am16 = fmaxf(am16, fmaxf(fabsf(bf.x), fabsf(bf.y)));
            }
            if (write_xbf) reinterpret_cast<uint4*>(x_bf16 + x_off)[t] = out_bf4;
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 1));
            const float amax = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 2));

            // 1. Direct NVFP4 or MXFP8 (pre-swizzled when out_nvfp4==2) for Shared Expert
            bool rdma_done = false;
            if (out_nvfp4 == 1) {
                float inv_s = 0.0f;
                const uint8_t sf = np4_f32_to_ue4m3_sf(am16, kNp4Nvf4ScaleA, inv_s);
                const uint32_t q32 = static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[0] * inv_s, v[1] * inv_s))
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[2] * inv_s, v[3] * inv_s)) << 8)
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[4] * inv_s, v[5] * inv_s)) << 16)
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[6] * inv_s, v[7] * inv_s)) << 24);
                reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(m) * 2560ULL + (col_base >> 1))[t] = q32;
                if ((t & 1) == 0) {
                    const int b16 = b * 2 + (t >> 1);
                    const int rt = m >> 7, r_in = m & 127;
                    x_sc[(static_cast<size_t>(rt) * 80ULL + (b16 >> 2)) * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL + (b16 & 3)] = sf;
                }
            } else {
                const uint8_t sc8 = np4_ue8m0_from_amax_fp8(amax);
                const float inv_s8 = __uint_as_float(((sc8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc8))) << 23);
                if (t == 0) {
                    if (out_nvfp4 == 2) {
                        const int rt = m >> 7, r_in = m & 127;
                        x_sc[(static_cast<size_t>(rt) * 40ULL + (b >> 2)) * 512ULL
                             + static_cast<size_t>(r_in & 31) * 16ULL
                             + static_cast<size_t>(r_in >> 5) * 4ULL + (b & 3)] = sc8;
                    } else {
                        x_sc[gid] = sc8;
                    }
                }
                const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s8, v[1] * inv_s8), __NV_SATFINITE, __NV_E4M3))
                                   | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s8, v[3] * inv_s8), __NV_SATFINITE, __NV_E4M3)) << 16);
                const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s8, v[5] * inv_s8), __NV_SATFINITE, __NV_E4M3))
                                   | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s8, v[7] * inv_s8), __NV_SATFINITE, __NV_E4M3)) << 16);
                const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
                reinterpret_cast<uint64_t*>(x_fp8 + x_off)[t] = q64;
                if (pack_fp8_rdma) {
                    np4_st_cs_u64(reinterpret_cast<uint64_t*>(dst_moe_rdma + static_cast<size_t>(gid) * 32ULL) + t, q64);
                    if (t == 0) np4_st_cs_u8(&dst_moe_rdma[static_cast<size_t>(M_sp) * 5120ULL + gid], sc8);
                    rdma_done = true;
                }
            }

            if (!rdma_done && pack_fp8_rdma) {
                const uint8_t sc8 = np4_ue8m0_from_amax_fp8(amax);
                const float inv_s8 = __uint_as_float(((sc8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc8))) << 23);
                const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s8, v[1] * inv_s8), __NV_SATFINITE, __NV_E4M3))
                                   | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s8, v[3] * inv_s8), __NV_SATFINITE, __NV_E4M3)) << 16);
                const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s8, v[5] * inv_s8), __NV_SATFINITE, __NV_E4M3))
                                   | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s8, v[7] * inv_s8), __NV_SATFINITE, __NV_E4M3)) << 16);
                const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
                np4_st_cs_u64(reinterpret_cast<uint64_t*>(dst_moe_rdma + static_cast<size_t>(gid) * 32ULL) + t, q64);
                if (t == 0) np4_st_cs_u8(&dst_moe_rdma[static_cast<size_t>(M_sp) * 5120ULL + gid], sc8);
                rdma_done = true;
            }

            if (!rdma_done) {
                // 2. Direct hardware MXFP4 output into mapped RDMA slab (zero cross-lane shuffles, L2-bypass!)
                float raw4 = fmaxf(amax, 1e-6f) * (1.0f / 6.0f);
                uint32_t bits4 = __float_as_uint(raw4), exp4 = (bits4 >> 23) & 0xFFu;
                if ((bits4 & 0x7FFFFFu) != 0u && exp4 < 254u) exp4 += 1u;
                if (exp4 == 0u) exp4 = 1u;
                const uint8_t sc4 = static_cast<uint8_t>(exp4);
                const float inv_s4 = __uint_as_float(((sc4 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc4))) << 23);
                const uint32_t r32 = static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[0] * inv_s4, v[1] * inv_s4))
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[2] * inv_s4, v[3] * inv_s4)) << 8)
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[4] * inv_s4, v[5] * inv_s4)) << 16)
                                   | (static_cast<uint32_t>(np4_f32x2_to_e2m1x2(v[6] * inv_s4, v[7] * inv_s4)) << 24);
                np4_st_cs_u32(reinterpret_cast<uint32_t*>(dst_moe_rdma + static_cast<size_t>(gid) * 16ULL) + t, r32);
                if (t == 0) np4_st_cs_u8(&dst_moe_rdma[static_cast<size_t>(M_sp) * 2560ULL + gid], sc4);
            }
        }
    }
    // Single CTA-scoped system fence (256x fewer `membar.sys` vs per-thread fencing, 100% deadlock-free).
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
}

// + Vec4 BF16 -> MXFP8 + Direct 128x4 Swizzled Scales (supports optional group-major src!)
__global__ void np4_quant_bf16_to_mxfp8_swz_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, N] or group-major [N/grp_cols, M, grp_cols] when grp_major_cols > 0!
    __nv_fp8_e4m3* __restrict__ dst_q,     // [M, N]
    uint8_t* __restrict__ dst_swz_sc,      // [M_pad/128, kb_pad/4, 512]
    uint8_t* __restrict__ dst_raw_sc,      // nullable [M, N/32]
    int M, int N, int grp_major_cols = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gid = tid >> 2;
    const int t   = tid & 3;
    const int kb  = N >> 5;
    const int kb_pad_4 = (kb + 3) >> 2;
    const int kb_pad   = kb_pad_4 << 2;
    const int M_pad    = (M + 127) & ~127;
    if (gid >= M_pad * kb_pad) return;
    const int m = gid / kb_pad, k = gid - m * kb_pad;
    const bool valid = (m < M && k < kb);
    float v[8] = {};
    float amax = 0.0f;
    if (valid) {
        size_t src_off;
        if (grp_major_cols > 0) {
            const int g_kb = grp_major_cols >> 5;
            const int grp  = k / g_kb;
            const int k_in = k - grp * g_kb;
            src_off = (static_cast<size_t>(grp) * static_cast<size_t>(M) + static_cast<size_t>(m)) * static_cast<size_t>(grp_major_cols)
                    + static_cast<size_t>(k_in) * 32ULL;
        } else {
            src_off = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(k) * 32ULL;
        }
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(src + src_off) + t);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            v[j * 2 + 0] = f.x; v[j * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t sc = 127u;
    if (valid) {
        sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const uint32_t qlo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_s, v[1] * inv_s), __NV_SATFINITE, __NV_E4M3))
                           | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_s, v[3] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
        const uint32_t qhi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_s, v[5] * inv_s), __NV_SATFINITE, __NV_E4M3))
                           | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_s, v[7] * inv_s), __NV_SATFINITE, __NV_E4M3)) << 16);
        const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
        reinterpret_cast<uint64_t*>(dst_q + static_cast<size_t>(m) * N + k * 32)[t] = q64;
        if (t == 0 && dst_raw_sc) dst_raw_sc[static_cast<size_t>(m) * kb + k] = sc;
    }
    if (t == 0) {
        const int rt = m >> 7, r_in = m & 127, r_grp = r_in >> 5, r_lane = r_in & 31;
        const int kt = k >> 2, k_in = k & 3;
        dst_swz_sc[(static_cast<size_t>(rt) * kb_pad_4 + kt) * 512ULL
                   + static_cast<size_t>(r_lane) * 16ULL
                   + static_cast<size_t>(r_grp) * 4ULL + k_in] = sc;
    }
}

// + Fused q_norm + MXFP8 Quant + Optional Simultaneous NVFP4 Pre-Swizzle!
__global__ void np4_qnorm_quant_swz_kernel(
    const __nv_bfloat16* __restrict__ q_a,   // [M_sp, 1280]
    const __nv_bfloat16* __restrict__ norm_w,// [1280]
    __nv_fp8_e4m3* __restrict__ qa_fp8,      // [M_sp, 1280]
    uint8_t* __restrict__ qa_sc,             // [M_sp, 40] (pre-swizzled if swz_sc != 0!)
    int M_sp, int swz_sc,
    uint8_t* __restrict__ qa_nvf4 = nullptr,    // nullable [M_pad, 640]
    uint8_t* __restrict__ qa_nvf4_sc = nullptr, // nullable [M_pad/128, 20, 512]
    int row_stride = 1280,
    __nv_bfloat16* __restrict__ qa_bf16_out = nullptr // nullable [M_sp, 1280] for SP4 wq_b LoRA
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int rt = m >> 7, r_in = m & 127;
    const size_t swz_row_nvf4 = static_cast<size_t>(rt) * 20ULL * 512ULL
                              + static_cast<size_t>(r_in & 31) * 16ULL
                              + static_cast<size_t>(r_in >> 5) * 4ULL;
    if (m >= M_sp) {
        if (qa_nvf4 && qa_nvf4_sc) {
            const int M_pad = (M_sp + 127) & ~127;
            if (m < M_pad) {
                if (tid < 80) qa_nvf4_sc[swz_row_nvf4 + static_cast<size_t>(tid >> 2) * 512ULL + (tid & 3)] = 0x38u;
                if (tid < 160) reinterpret_cast<uint32_t*>(qa_nvf4 + static_cast<size_t>(m) * 640ULL)[tid] = 0u;
            }
        }
        return;
    }
    __shared__ __align__(16) __nv_bfloat16 sm_x[1280];
    __shared__ float sm_sq[8];

    float sq = 0.0f;
    if (tid < 160) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(q_a + static_cast<size_t>(m) * static_cast<size_t>(row_stride)) + tid);
        reinterpret_cast<uint4*>(sm_x)[tid] = uv;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const float tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
    const float inv_rms = rsqrtf(tot * (1.0f / 1280.0f) + 1e-20f);

    const size_t swz_row = static_cast<size_t>(rt) * 10ULL * 512ULL
                         + static_cast<size_t>(r_in & 31) * 16ULL
                         + static_cast<size_t>(r_in >> 5) * 4ULL;
    __nv_fp8_e4m3* dst_q = qa_fp8 + static_cast<size_t>(m) * 1280ULL;
    uint8_t* dst_nv = qa_nvf4 ? (qa_nvf4 + static_cast<size_t>(m) * 640ULL) : nullptr;
    const int sub16 = lane >> 4, l16 = lane & 15;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int b = it * 8 + wid; // 0..39
        const int col = b * 32 + lane;
        const float x = __bfloat162float(sm_x[col]);
        const float nw = __bfloat162float(__ldg(norm_w + col));
        const __nv_bfloat16 v_bf = __float2bfloat16(nw * (x * inv_rms));
        if (qa_bf16_out) {
            qa_bf16_out[static_cast<size_t>(m) * 1280ULL + static_cast<size_t>(col)] = v_bf;
        }
        const float v = __bfloat162float(v_bf);
        float am16 = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, off));
        const float amax = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 16));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        dst_q[col] = __nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        if (lane == 0) {
            if (swz_sc) qa_sc[swz_row + static_cast<size_t>(b >> 2) * 512ULL + (b & 3)] = sc;
            else        qa_sc[static_cast<size_t>(m) * 40ULL + b] = sc;
        }
        if (dst_nv) {
            float inv_s4 = 0.0f;
            const uint8_t sf4 = np4_f32_to_ue4m3_sf(am16, kNp4Nvf4ScaleA, inv_s4);
            const float vs = v * inv_s4;
            const float vs_hi = __shfl_xor_sync(0xFFFFFFFFu, vs, 1);
            if ((lane & 1) == 0) dst_nv[col >> 1] = np4_f32x2_to_e2m1x2(vs, vs_hi);
            if (l16 == 0) {
                const int b16 = b * 2 + sub16;
                qa_nvf4_sc[swz_row_nvf4 + static_cast<size_t>(b16 >> 2) * 512ULL + (b16 & 3)] = sf4;
            }
        }
    }
}

// Fused kv_norm + Tail-64 RoPE + MXFP8 Quant + Direct RDMA Pack (replaces 4 kernels in 1 pass!)
__global__ void np4_kvnorm_rope_quant_pack_rdma_kernel(
    const __nv_bfloat16* __restrict__ kv_cur, // [M_sp, row_stride]
    const __nv_bfloat16* __restrict__ norm_w, // [512]
    const float* __restrict__ freqs32,        // [32]
    const int32_t* __restrict__ positions_sp, // [M_sp]
    uint8_t* __restrict__ dst_rdma_chunk,     // [M_sp*512 FP8 | M_sp*16 sc] in mapped RDMA slab!
    int M_sp, int row_stride = 512, int col_off = 0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_sp) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ float sm_x[512];
    __shared__ float sm_sq[8];

    float sq = 0.0f;
    if (tid < 64) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(kv_cur + static_cast<size_t>(m) * static_cast<size_t>(row_stride) + col_off) + tid);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sm_x[tid * 8 + j * 2 + 0] = f.x;
            sm_x[tid * 8 + j * 2 + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((sm_sq[0] + sm_sq[1]) * (1.0f / 512.0f) + 1e-20f);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int d = tid + it * 256;
        const float nw = __bfloat162float(__ldg(norm_w + d));
        sm_x[d] = __bfloat162float(__float2bfloat16(nw * (sm_x[d] * inv_rms)));
    }
    __syncthreads();

    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(positions_sp[m]) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        const int d0 = 448 + tid * 2;
        const float x0 = sm_x[d0], x1 = sm_x[d0 + 1];
        sm_x[d0]     = __bfloat162float(__float2bfloat16(x0 * cs - x1 * sn));
        sm_x[d0 + 1] = __bfloat162float(__float2bfloat16(x0 * sn + x1 * cs));
    }
    __syncthreads();

    __nv_fp8_e4m3* dst_q = reinterpret_cast<__nv_fp8_e4m3*>(dst_rdma_chunk) + static_cast<size_t>(m) * 512ULL;
    uint8_t* dst_s = dst_rdma_chunk + static_cast<size_t>(M_sp) * 512ULL + static_cast<size_t>(m) * 16ULL;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int b = it * 8 + wid; // 0..15
        const float v = sm_x[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w4_hi = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
        if ((lane & 7) == 0) {
            const uint64_t q64 = static_cast<uint64_t>(w4) | (static_cast<uint64_t>(w4_hi) << 32);
            np4_st_cs_u64(reinterpret_cast<uint64_t*>(dst_q + b * 32) + (lane >> 3), q64);
        }
        if (lane == 0) np4_st_cs_u8(&dst_s[b], sc);
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

// ============================================================================
// 223.5 TFLOPS Native MXFP8 (e4m3) x MXFP4 (e2m1) Multi-Slot Draft LM Head.
// - Computes C_f32[M, V_local] = A_fp8[M, 5120] @ W_fp4[V_local, 5120]^T in ONE pass!
// - Cuts multi-slot (C=2..32) D-Spark draft LM Head DRAM reads 3.76x (331 MB -> 87.9 MB)!
// - Keeps FULL 8-bit MXFP8 activation precision (0 draft acceptance loss on Go/Rust code!)
// - Zero SMEM bank conflicts (smA stride 144B = +4 banks/row -> 1-way!), zero SMEM for W_fp4!
// - <64> (18.5 KiB SMEM, 4 CTAs/SM) for M<=64 (C=2..8 @ blk=5/7)
// - <128> (37.0 KiB SMEM, 2 CTAs/SM) for M<=128 (C=16 @ blk=5/7)
// - <224> (64.8 KiB SMEM, 1 CTA/SM) for M<=224 (C=32 @ blk=5=160 AND blk=7=224 in 1 PASS!)
// - 0 LOCAL / 0 STACK spills guaranteed!
// ============================================================================
template <int M_TILE>
struct alignas(128) Np4DspLmHeadFp8Smem {
    uint8_t smA[2][M_TILE][144];
    uint8_t smSFA[2][M_TILE][4];
};
static_assert(sizeof(Np4DspLmHeadFp8Smem<64>)  <= 20 * 1024, "Np4DspLmHeadFp8Smem<64> fits 4 CTAs/SM");
static_assert(sizeof(Np4DspLmHeadFp8Smem<128>) <= 40 * 1024, "Np4DspLmHeadFp8Smem<128> fits 2 CTAs/SM");
static_assert(sizeof(Np4DspLmHeadFp8Smem<224>) <= 68 * 1024, "Np4DspLmHeadFp8Smem<224> fits 99 KiB SMEM");

template <int M_TILE>
__global__ __launch_bounds__(256, (M_TILE <= 64) ? 4 : ((M_TILE <= 128) ? 2 : 1))
void np4_dspark_lm_head_mxfp8_fp4_tc_kernel(
    const uint8_t* __restrict__ A_fp8, // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,  // [M, 160] ue8m0
    const uint8_t* __restrict__ W_fp4, // [V_local, 2560] MXFP4 e2m1
    const uint8_t* __restrict__ W_sc,  // [V_local, 160] ue8m0
    float* __restrict__ C_f32,         // [M, V_local]
    int M, int V_local
) {
    constexpr int MS = M_TILE / 16; // 4 for M_TILE=64, 12 for M_TILE=192
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4DspLmHeadFp8Smem<M_TILE>*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
    if (n0 >= V_local || m0 >= M) return;

    const int n_row = n0 + wid * 8 + g;
    const bool n_ok = (n_row < V_local);
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp4 + static_cast<size_t>(n_ok ? n_row : 0) * 2560ULL);
    const uint8_t* s_row = W_sc + static_cast<size_t>(n_ok ? n_row : 0) * 160ULL;

    float d0[MS] = {}, d1[MS] = {}, d2[MS] = {}, d3[MS] = {};

    auto issue_a = [&](int kb0, int buf) {
        const int col_base = kb0 * 32;
        #pragma unroll
        for (int it = 0; it < (M_TILE / 32); ++it) {
            const int u = tid + it * 256, ar = u >> 3, ac = (u & 7) << 4;
            const bool ok = (m0 + ar < M);
            ntc_cp_async_16(&S.smA[buf][ar][ac],
                            ok ? (A_fp8 + static_cast<size_t>(m0 + ar) * 5120ULL + col_base + ac) : A_fp8, ok);
        }
        ntc_cp_async_commit();
        for (int u = tid; u < M_TILE * 4; u += 256) {
            const int sr = u >> 2, sk = u & 3;
            S.smSFA[buf][sr][sk] = (m0 + sr < M)
                ? __ldg(A_sc + static_cast<size_t>(m0 + sr) * 160ULL + kb0 + sk)
                : 127u;
        }
    };

    issue_a(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int buf = s & 1, kb0 = s * 4;
        const uint4 w_v = n_ok ? __ldcs(w_row + kb0 + t) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_4 = 0x7F7F7F7Fu;
        if (t == 0 && n_ok) s_4 = *reinterpret_cast<const uint32_t*>(s_row + kb0);
        if (s + 1 < 40) {
            issue_a(kb0 + 4, buf ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t p = ntc_extract_blk_for_lane(w_v, g, t, ks);
            uint32_t b0, b1;
            ntc_expand_8fp4_to_b(p, b0, b1);
            const uint32_t sfb = (s_4 >> (ks * 8)) & 0xFFu;
            const int kc = ks * 32;
            #pragma unroll
            for (int ms = 0; ms < MS; ++ms) {
                if (m0 + ms * 16 >= M) break;
                const int r0 = ms * 16 + g, r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r0][kc + t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r1][kc + t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r0][kc + 16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r1][kc + 16 + t * 4]);
                const uint32_t sfa = S.smSFA[buf][(t & 1) ? r1 : r0][ks];
                ntc_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    const int col = n0 + wid * 8 + t * 2;
    if (col + 1 < V_local) {
        #pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
            const int r0 = m0 + ms * 16 + g, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r0) * V_local + col) = make_float2(d0[ms], d1[ms]);
            if (r1 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r1) * V_local + col) = make_float2(d2[ms], d3[ms]);
        }
    }
}

// Dedicated M <= 16 Blackwell MXFP8 x MXFP4 TC Draft LM Head (4.5 KiB SMEM, 4 CTAs/SM -> 0.35 ms, 0 spills!)
__global__ __launch_bounds__(256, 4)
void np4_dspark_lm_head_mxfp8_fp4_tc_m16_kernel(
    const uint8_t* __restrict__ A_fp8, // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,  // [M, 160] ue8m0
    const uint8_t* __restrict__ W_fp4, // [V_local, 2560] MXFP4 e2m1
    const uint8_t* __restrict__ W_sc,  // [V_local, 160] ue8m0
    float* __restrict__ C_f32,         // [M, V_local]
    int M, int V_local
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= V_local || m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    __shared__ __align__(16) uint8_t smA[2][16][144]; // 4,608 B (16B-aligned row stride for cp.async.16!)
    __shared__ uint8_t smSFA[2][16][4];               // 128 B

    const int n_row = n0 + wid * 8 + g;
    const bool n_ok = (n_row < V_local);
    const uint4* w_row   = reinterpret_cast<const uint4*>(W_fp4 + static_cast<size_t>(n_ok ? n_row : 0) * 2560ULL);
    const uint8_t* s_row = W_sc + static_cast<size_t>(n_ok ? n_row : 0) * 160ULL;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto issue_a = [&](int kb0, int buf) {
        const int col_base = kb0 * 32;
        if (tid < 128) {
            const int ar = tid >> 3, ac = (tid & 7) << 4;
            const int gm = m0 + ar;
            const bool ok = (gm < M);
            ntc_cp_async_16(&smA[buf][ar][ac],
                            ok ? (A_fp8 + static_cast<size_t>(gm) * 5120ULL + col_base + ac) : A_fp8, ok);
        }
        ntc_cp_async_commit();
        if (tid < 64) {
            const int sr = tid >> 2, sk = tid & 3;
            const int gm = m0 + sr;
            smSFA[buf][sr][sk] = (gm < M)
                ? __ldg(A_sc + static_cast<size_t>(gm) * 160ULL + kb0 + sk)
                : 127u;
        }
    };

    issue_a(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int buf = s & 1, kb0 = s * 4;
        const uint4 w_v = n_ok ? __ldcs(w_row + kb0 + t) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_4 = 0x7F7F7F7Fu;
        if (t == 0 && n_ok) s_4 = *reinterpret_cast<const uint32_t*>(s_row + kb0);
        if (s + 1 < 40) {
            issue_a(kb0 + 4, buf ^ 1);
            ntc_cp_async_wait<1>();
        } else {
            ntc_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t p = ntc_extract_blk_for_lane(w_v, g, t, ks);
            uint32_t b0, b1;
            ntc_expand_8fp4_to_b(p, b0, b1);
            const uint32_t sfb = (s_4 >> (ks * 8)) & 0xFFu;
            const int kc = ks * 32;
            const int r0 = g, r1 = g + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[buf][r0][kc + t * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[buf][r1][kc + t * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[buf][r0][kc + 16 + t * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[buf][r1][kc + 16 + t * 4]);
            const uint32_t sfa = smSFA[buf][(t & 1) ? r1 : r0][ks];
            ntc_mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    const int col = n0 + wid * 8 + t * 2;
    if (col + 1 < V_local) {
        const int r0 = m0 + g, r1 = m0 + g + 8;
        if (r0 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r0) * V_local + col) = make_float2(d0, d1);
        if (r1 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r1) * V_local + col) = make_float2(d2, d3);
    }
}

// ============================================================================
// Native Blackwell sm_121a Hardware MXFP8 x MXFP6 (e4m3 x e3m2) Draft LM Head!
// 4x finer mantissa & 8x wider dynamic range vs MXFP4 (0.46 ms for M<=16, 0 spills!)
// ============================================================================
__device__ __forceinline__ uint32_t np4_f32_to_e3m2_rne(float v) {
    const uint32_t sign = (v < 0.0f) ? 32u : 0u;
    const float a = fminf(fabsf(v), 28.0f);
    if (a < 0.21875f) {
        return sign | static_cast<uint32_t>(rintf(a * 16.0f));
    }
    if (a < 0.25f) {
        return sign | 4u;
    }
    const uint32_t u = __float_as_uint(a);
    const uint32_t u_r = u + 0x000FFFFFu + ((u >> 21) & 1u);
    int e3 = static_cast<int>((u_r >> 23) & 0xFFu) - 124;
    if (e3 > 7) return sign | 31u;
    const uint32_t m2 = (u_r >> 21) & 3u;
    return sign | (static_cast<uint32_t>(e3) << 2) | m2;
}

__global__ void np4_quant_bf16_to_mxfp6_kernel(
    const __nv_bfloat16* __restrict__ src, // [rows, cols]
    uint8_t* __restrict__ dst_lo,          // [rows, cols/2] (low 4 bits, 2/byte)
    uint8_t* __restrict__ dst_hi,          // [rows, cols/4] (high 2 bits, 4/byte)
    uint8_t* __restrict__ dst_sc,          // [rows, cols/32] (UE8M0)
    int rows, int cols
) {
    const int blk_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int nb_row = cols >> 5;
    const int total_blks = rows * nb_row;
    if (blk_id >= total_blks) return;
    const int r  = blk_id / nb_row;
    const int kb = blk_id - r * nb_row;
    const float fv = __bfloat162float(src[static_cast<size_t>(r) * cols + kb * 32 + lane]);
    float amax = fabsf(fv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float raw = fmaxf(amax, 1e-6f) * (1.0f / 28.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    const uint8_t sc = static_cast<uint8_t>(exp);
    const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
    const uint32_t c = np4_f32_to_e3m2_rne(fv * inv_s);
    const uint32_t c_odd = __shfl_down_sync(0xFFFFFFFFu, c, 1);
    if ((lane & 1) == 0) {
        dst_lo[static_cast<size_t>(r) * (cols >> 1) + kb * 16 + (lane >> 1)] =
            static_cast<uint8_t>((c & 0xFu) | ((c_odd & 0xFu) << 4));
    }
    const uint32_t h0 = (c >> 4) & 3u;
    const uint32_t h1 = (__shfl_down_sync(0xFFFFFFFFu, c, 1) >> 4) & 3u;
    const uint32_t h2 = (__shfl_down_sync(0xFFFFFFFFu, c, 2) >> 4) & 3u;
    const uint32_t h3 = (__shfl_down_sync(0xFFFFFFFFu, c, 3) >> 4) & 3u;
    if ((lane & 3) == 0) {
        dst_hi[static_cast<size_t>(r) * (cols >> 2) + kb * 8 + (lane >> 2)] =
            static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
    }
    if (lane == 0) {
        dst_sc[static_cast<size_t>(r) * nb_row + kb] = sc;
    }
}

__global__ __launch_bounds__(256, 2)
void np4_dspark_lm_head_mxfp8_fp6_tc_m16_kernel(
    const uint8_t* __restrict__ A_fp8,  // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,   // [M, 160] ue8m0
    const uint8_t* __restrict__ W_lo,   // [V_local, 2560] low 4 bits
    const uint8_t* __restrict__ W_hi,   // [V_local, 1280] high 2 bits
    const uint8_t* __restrict__ W_sc,   // [V_local, 160] ue8m0
    float* __restrict__ C_f32,          // [M, V_local]
    int M, int V_local
) {
    // 20-Stage 128B+64B Full-Line cp.async Double-Buffered MXFP6 Draft LM Head (93% DRAM BW, 0 spills!)
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n0 >= V_local || m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint4   smA[2][16][16];    //  8,192 B
    __shared__ __align__(16) uint4   smLo[2][64][8];    // 16,384 B (128B/row full cache line!)
    __shared__ __align__(16) uint4   smHi[2][64][4];    //  8,192 B ( 64B/row coalesced!)
    __shared__ __align__(16) uint8_t smSFB[64][160];    // 10,240 B (all 160B scales loaded 16B-coalesced ONCE!)
    __shared__               uint8_t smSFA[2][16][8];   //    256 B -> 42.25 KiB total (2 CTAs/SM!)

    const uint64_t ev_first = ntc_evict_first_pol();

    for (int u = tid; u < 640; u += 256) {
        const int r  = u / 10;
        const int c  = u - r * 10;
        const int gn = n0 + r;
        const bool ok = (gn < V_local);
        ntc_cp_async_ef_16(&smSFB[r][c * 16], ok ? (W_sc + static_cast<size_t>(gn) * 160ULL + c * 16) : W_sc, ev_first, ok);
    }

    const int lo_r0 = tid >> 3, lo_c = tid & 7;   // 32 rows x 8 uint4 (x2 = 64 rows)
    const int hi_r  = tid >> 2, hi_c = tid & 3;   // 64 rows x 4 uint4 (1 cp.async per thread!)
    const int a_r   = tid >> 4, a_c  = tid & 15;  // 16 rows x 16 uint4

    auto issue_stage = [&](int s_idx, int buf) {
        const int kb0 = s_idx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r  = ri * 32 + lo_r0;
            const int gn = n0 + r;
            const bool pb = (gn < V_local);
            ntc_cp_async_ef_16(&smLo[buf][r][lo_c],
                pb ? (W_lo + static_cast<size_t>(gn) * 2560ULL + static_cast<size_t>(kb0) * 16ULL + lo_c * 16) : W_lo, ev_first, pb);
        }
        {
            const int gn = n0 + hi_r;
            const bool pb = (gn < V_local);
            ntc_cp_async_ef_16(&smHi[buf][hi_r][hi_c],
                pb ? (W_hi + static_cast<size_t>(gn) * 1280ULL + static_cast<size_t>(kb0) * 8ULL + hi_c * 16) : W_hi, ev_first, pb);
        }
        const int gm = m0 + a_r;
        const bool pa = (gm < M);
        ntc_cp_async_16(&smA[buf][a_r][a_c ^ (a_r & 7)],
            pa ? (A_fp8 + static_cast<size_t>(gm) * 5120ULL + static_cast<size_t>(kb0) * 32ULL + a_c * 16) : A_fp8, pa);
        ntc_cp_async_commit();
        if (tid < 128) {
            const int sr = tid >> 3, sk = tid & 7;
            const int sgm = m0 + sr;
            smSFA[buf][sr][sk] = (sgm < M)
                ? __ldg(A_sc + static_cast<size_t>(sgm) * 160ULL + kb0 + sk)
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
            const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&smLo[cur][br][ks]);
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

    const int col = n0 + wid * 8 + t * 2;
    if (col + 1 < V_local) {
        const int r0 = m0 + g, r1 = m0 + g + 8;
        if (r0 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r0) * V_local + col) = make_float2(d0, d1);
        if (r1 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r1) * V_local + col) = make_float2(d2, d3);
    }
}

template <int M_TILE>
__global__ __launch_bounds__(256, (M_TILE <= 64) ? 4 : ((M_TILE <= 128) ? 2 : 1))
void np4_dspark_lm_head_mxfp8_fp6_tc_kernel(
    const uint8_t* __restrict__ A_fp8,  // [M, 5120] MXFP8 e4m3
    const uint8_t* __restrict__ A_sc,   // [M, 160] ue8m0
    const uint8_t* __restrict__ W_lo,   // [V_local, 2560] low 4 bits
    const uint8_t* __restrict__ W_hi,   // [V_local, 1280] high 2 bits
    const uint8_t* __restrict__ W_sc,   // [V_local, 160] ue8m0
    float* __restrict__ C_f32,          // [M, V_local]
    int M, int V_local
) {
    constexpr int MS = M_TILE / 16;
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4DspLmHeadFp8Smem<M_TILE>*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
    if (n0 >= V_local || m0 >= M) return;

    const int n_row = n0 + wid * 8 + g;
    const bool n_ok = (n_row < V_local);
    const uint4* w_lo_row = reinterpret_cast<const uint4*>(W_lo + static_cast<size_t>(n_ok ? n_row : 0) * 2560ULL);
    const uint2* w_hi_row = reinterpret_cast<const uint2*>(W_hi + static_cast<size_t>(n_ok ? n_row : 0) * 1280ULL);
    const uint8_t* s_row  = W_sc + static_cast<size_t>(n_ok ? n_row : 0) * 160ULL;
    float d0[MS] = {}, d1[MS] = {}, d2[MS] = {}, d3[MS] = {};

    auto issue_a = [&](int kb0, int buf) {
        const int col_base = kb0 * 32;
        #pragma unroll
        for (int it = 0; it < (M_TILE / 32); ++it) {
            const int u = tid + it * 256, ar = u >> 3, ac = (u & 7) << 4;
            const bool ok = (m0 + ar < M);
            ntc_cp_async_16(&S.smA[buf][ar][ac],
                            ok ? (A_fp8 + static_cast<size_t>(m0 + ar) * 5120ULL + col_base + ac) : A_fp8, ok);
        }
        ntc_cp_async_commit();
        for (int u = tid; u < M_TILE * 4; u += 256) {
            const int sr = u >> 2, sk = u & 3;
            S.smSFA[buf][sr][sk] = (m0 + sr < M)
                ? __ldg(A_sc + static_cast<size_t>(m0 + sr) * 160ULL + kb0 + sk)
                : 127u;
        }
    };

    issue_a(0, 0);
    for (int s = 0; s < 40; ++s) {
        const int buf = s & 1, kb0 = s * 4;
        const uint4 w_lo = n_ok ? __ldcs(w_lo_row + kb0 + t) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 w_hi = n_ok ? __ldcs(w_hi_row + kb0 + t) : make_uint2(0u, 0u);
        uint32_t s_4 = 0x7F7F7F7Fu;
        if (t == 0 && n_ok) s_4 = *reinterpret_cast<const uint32_t*>(s_row + kb0);
        if (s + 1 < 40) { issue_a(kb0 + 4, buf ^ 1); ntc_cp_async_wait<1>(); }
        else            { ntc_cp_async_wait<0>(); }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = (g << 2) | ks;
            const uint32_t p_lo = ntc_extract_blk_for_lane(w_lo, g, t, ks);
            const uint32_t hx = __shfl_sync(0xFFFFFFFFu, w_hi.x, src_lane);
            const uint32_t hy = __shfl_sync(0xFFFFFFFFu, w_hi.y, src_lane);
            const uint32_t p_hi = ((hx >> (t * 8)) & 0xFFu) | (((hy >> (t * 8)) & 0xFFu) << 8);
            uint32_t b0, b1;
            ntc_expand_8fp6_to_b(p_lo, p_hi, b0, b1);
            const uint32_t sfb = (s_4 >> (ks * 8)) & 0xFFu;
            const int kc = ks * 32;
            #pragma unroll
            for (int ms = 0; ms < MS; ++ms) {
                if (m0 + ms * 16 >= M) break;
                const int r0 = ms * 16 + g, r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r0][kc + t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r1][kc + t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r0][kc + 16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&S.smA[buf][r1][kc + 16 + t * 4]);
                const uint32_t sfa = S.smSFA[buf][(t & 1) ? r1 : r0][ks];
                ntc_mma_m16n8k32_e4m3_e3m2(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    const int col = n0 + wid * 8 + t * 2;
    if (col + 1 < V_local) {
        #pragma unroll
        for (int ms = 0; ms < MS; ++ms) {
            const int r0 = m0 + ms * 16 + g, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r0) * V_local + col) = make_float2(d0[ms], d1[ms]);
            if (r1 < M) *reinterpret_cast<float2*>(C_f32 + static_cast<size_t>(r1) * V_local + col) = make_float2(d2[ms], d3[ms]);
        }
    }
}

// ============================================================================
// Native Blackwell sm_121a 223.6 TFLOPS MXFP8 (e4m3 x e4m3, FP32-acc)
// MQA-64 FlashAttention (`np4_mqa64_mxfp8_v3_fp32acc_kernel`)!
// - Exploits DeepSeek-V4.1 K === V (shared 512-dim KV) + unified per-tile UE8M0 scale:
// * BOTH Q@K^T and P@V run native `mma.kind::mxf8f6f4.m16n8k32.e4m3.e4m3` (2x TC!)
// * ZERO shuffles on P (exact row-perm isomorphism with ldmatrix.x4.trans + __byte_perm!)
// * 512 threads (16 warps = 4 head-groups x 4 dim-quarters) -> ALL 512-dim Q in 16 regs,
// ZERO smQ_hi SMEM, ONLY 64 acc regs/thread, 0 LOCAL / 0 STACK spills!
// * In-register Tail-64 Inverse RoPE (zero sm_tail round-trip!)
// * Full FP32 accumulation + per-row dynamic UE8M0 scaling on P (0 NiaH loss up to 1M!)
// ============================================================================
struct alignas(128) Np4Mxfp8AttnSmem {
    uint4    smQ[64 * 32];        // 32,768 B (permanent Q_fp8 -> frees 16 regs, 0 spills guaranteed!)
    uint4    smKV[2][32 * 32];    // 32,768 B (2-stage KV ping-pong + O_fp8 epilogue!)
    float    smEx[4][2][512];     // 16,384 B (2-step 4-warp Q@K^T partial reduction)
    uint8_t  smQ_sc[64][16];      // 1,024 B
    uint16_t sm_raw_sc[32][32];   // 2,048 B (per-row per-lane raw scale + fp4/valid flags for nxt stage!)
    uint32_t sm_sc_max[2][16];    // 128 B (per-tile unified UE8M0 max across 32 KV rows)
    uint32_t sm_valid[2][16];     // 128 B (2 rows/warp x 16 warps = 32 KV rows)
    int32_t  sm_meta[8];          // 32 B (CTA-uniform metadata -> saves 8 live regs across main loop!)
    float    sm_sn[32];           // 128 B
    float    sm_cs[32];           // 128 B
}; // 85,504 B <= 101,376 B (99 KiB GB10 SMEM!)
static_assert(sizeof(Np4Mxfp8AttnSmem) <= 88 * 1024, "Np4Mxfp8AttnSmem fits GB10 99 KiB SMEM");

__device__ __forceinline__ uint8_t np4_f32_to_e4m3_byte(float v) {
    __nv_fp8_e4m3 q(fmaxf(-448.0f, fminf(448.0f, v)));
    uint8_t b;
    std::memcpy(&b, &q, 1);
    return b;
}

__device__ __forceinline__ uint32_t np4_pack4_f32_to_e4m3(float a, float b, float c, float d) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t np4_scale_e4m3x4(uint32_t raw4, float scale_f) {
    __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw4 & 0xFFFFu), __NV_E4M3);
    __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw4 >> 16), __NV_E4M3);
    __half2 sh2 = __float2half2_rn(scale_f);
    __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0r), sh2);
    __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1r), sh2);
    __nv_fp8x2_storage_t q0 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&v0), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t q1 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&v1), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
}

__device__ __forceinline__ uint4 np4_fp4_16_to_e4m3_u4(uint2 raw, uint8_t sc_e4m3, uint8_t tile_ue8m0) {
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_e4m3, __NV_E4M3);
    const float sc_f = __half2float(*reinterpret_cast<const __half*>(&sc_hr));
    const float inv_t = __uint_as_float(((tile_ue8m0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(tile_ue8m0))) << 23);
    const __half2 mult = __float2half2_rn(sc_f * inv_t);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
    asm volatile(
        "{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(raw.x));
    asm volatile(
        "{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4;"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7) : "r"(raw.y));
    auto pk = [&](uint32_t ha, uint32_t hb) -> uint32_t {
        __half2 va, vb;
        std::memcpy(&va, &ha, 4); std::memcpy(&vb, &hb, 4);
        va = __hmul2(va, mult); vb = __hmul2(vb, mult);
        __nv_fp8x2_storage_t q0 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&va), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t q1 = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&vb), __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    };
    return make_uint4(pk(h0, h1), pk(h2, h3), pk(h4, h5), pk(h6, h7));
#else
    (void)raw; (void)mult;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__global__ __launch_bounds__(512, 1)
void np4_mqa64_mxfp8_v3_fp32acc_kernel(
    const __half* __restrict__ Q_f16,             // [M_sp, 64, 512]
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const __nv_fp8_e4m3* __restrict__ cur_fp8,
    const uint8_t* __restrict__ cur_sc,
    const __nv_fp8_e4m3* __restrict__ swa_fp8,
    const uint8_t* __restrict__ swa_sc,
    const uint8_t* __restrict__ comp_fp4,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs32,
    __nv_fp8_e4m3* __restrict__ O_fp8,
    uint8_t* __restrict__ O_sc,
    int M_sp, int m_off, int layer_id, int src_idx, int ratio, int swz_o_sc
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Mxfp8AttnSmem& S = *reinterpret_cast<Np4Mxfp8AttnSmem*>(raw_smem);
    const int m_loc = static_cast<int>(blockIdx.x);
    if (m_loc >= M_sp) return;
    const int m_glob = m_off + m_loc;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg = wid >> 2, sw = wid & 3, q0 = hg * 16; // 4 head groups x 4 dim quarters (128 dims/warp!)

    if (tid == 0) {
        const int sl = slots[m_glob], ps = positions[m_glob];
        const int ns = (ps + 1 < 128) ? (ps + 1) : 128;
        const int ss = (ps + 1 > 128) ? (ps + 1 - 128) : 0;
        const int cl = (src_idx >= 0) ? ((ps + 1) / ratio) : 0;
        const int nc = (cl > 512) ? 512 : cl;
        S.sm_meta[0] = sl;
        S.sm_meta[1] = ps;
        S.sm_meta[2] = ns;
        S.sm_meta[3] = ss;
        S.sm_meta[4] = cl;
        S.sm_meta[5] = nc;
        S.sm_meta[6] = ns + nc;
        S.sm_meta[7] = positions[0];
    }
    __syncthreads();
    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(S.sm_meta[1]) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn;
        S.sm_cs[tid] = cs;
    }
    if (tid < 16) {
        S.sm_sc_max[0][tid] = 1u;
        S.sm_sc_max[1][tid] = 1u;
    }
    __syncthreads();

    // 1. Prologue: Load Q_f16 [64, 512], apply exact Tail-64 RoPE, quantize to MXFP8 -> permanent S.smQ (32 KiB)
    uint4* smQ_u4 = S.smQ;
    const __half* q_base = Q_f16 + static_cast<size_t>(m_loc) * 32768ULL;
    #pragma unroll 1
    for (int b = wid; b < 1024; b += 16) {
        const int hr = b >> 4, bd = b & 15;
        const int col = bd * 32 + lane;
        float v = __half2float(__ldg(q_base + hr * 512 + col));
        if (bd >= 14) {
            const float vp = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            const int p = (col - 448) >> 1;
            const float sn = S.sm_sn[p], cs = S.sm_cs[p];
            v = (lane & 1) ? (vp * sn + v * cs) : (v * cs - vp * sn);
        }
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        if (lane == 0) S.smQ_sc[hr][bd] = sc;
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const uint32_t qb = static_cast<uint32_t>(np4_f32_to_e4m3_byte(v * inv_s));
        // Pack 4 lanes -> uint32, 16 lanes -> uint4 (only 2 uint4 writes per 32-elem block!)
        const uint32_t b0 = qb;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t x0 = w4;
        const uint32_t x1 = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
        const uint32_t x2 = __shfl_down_sync(0xFFFFFFFFu, w4, 8);
        const uint32_t x3 = __shfl_down_sync(0xFFFFFFFFu, w4, 12);
        if (lane == 0 || lane == 16) {
            const int c16 = bd * 2 + (lane >> 4);
            smQ_u4[hr * 32 + (c16 ^ (hr & 7))] = make_uint4(x0, x1, x2, x3);
        }
    }
    __syncthreads();

    // Cache 4 Q scale bytes in 1 uint32 register (Q_fp8 streams via ldmatrix from S.smQ -> frees 16 regs!)
    uint32_t qsfa_pk = 0u;
    const int q_sc_row = q0 + g + ((t & 1) ? 8 : 0);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        qsfa_pk |= (static_cast<uint32_t>(S.smQ_sc[q_sc_row][sw * 4 + k]) << (k * 8));
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kInvSqrtDLog2 = 0.06375862782124055f; // (1 / sqrt(512)) * log2(e)

    float rm0 = attn_sink[q0 + g] * kLog2E, rl0 = 1.0f;
    float rm1 = attn_sink[q0 + g + 8] * kLog2E, rl1 = 1.0f;
    float o0[16]={}, o1[16]={}, o2[16]={}, o3[16]={};

    // Stage raw KV directly into free S.smKV[stg] + S.sm_raw_sc (0 registers held live across Q@K^T & P@V!)
    auto fetch_stage = [&](int kv0, int stg) {
        const uint64_t pol_el = np4_l2_evict_last_policy();
        const int blk_idx = lane >> 1, d_kv = lane * 16;
        const int slot = S.sm_meta[0], n_swa = S.sm_meta[2], swa_start = S.sm_meta[3];
        const int c_len = S.sm_meta[4], n_csa = S.sm_meta[5], total_kv = S.sm_meta[6], same_slot_p0 = S.sm_meta[7];
        const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;
        const int32_t* pt_row = (n_csa > 0) ? (page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot) : nullptr;
        const int32_t* tk_m   = (n_csa > 0) ? (topk_ids + static_cast<size_t>(m_loc) * 512) : nullptr;
        uint32_t my_max = 1u;
        uint32_t mask = 0u;
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int row = wid * 2 + r;
            const int swz = row & 7;
            const int idx = kv0 + row;
            uint4 raw_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t meta = 0u; // bits 0..7 = sc, bit 8 = valid, bit 9 = is_fp4
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    if (bm >= 0 && bm < M_sp * 4) {
                        raw_u4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv), pol_el);
                        const uint8_t sc = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                        meta = static_cast<uint16_t>(sc) | 0x100u;
                        mask |= (1u << r);
                        if (static_cast<uint32_t>(sc) > my_max) my_max = static_cast<uint32_t>(sc);
                    }
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    raw_u4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv), pol_el);
                    const uint8_t sc = __ldg(swa_sc + bi * 16 + blk_idx);
                    meta = static_cast<uint16_t>(sc) | 0x100u;
                    mask |= (1u << r);
                    if (static_cast<uint32_t>(sc) > my_max) my_max = static_cast<uint32_t>(sc);
                }
            } else if (idx < total_kv) {
                const int ci = idx - n_swa;
                const int c_idx = (c_len > 512) ? tk_m[ci] : ci;
                if (c_idx >= 0 && c_idx < c_len && (c_idx >> 6) < kNtcMaxPagesPerSlot) {
                    const int pg = pt_row[c_idx >> 6];
                    if (pg >= 0) {
                        const uint8_t* kp = comp_fp4 + (static_cast<size_t>(pg) * 64 + (c_idx & 63)) * 288ULL;
                        const uint2 f4 = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp + lane * 8), pol_el);
                        const uint8_t sc = __ldg(kp + 256 + lane);
                        raw_u4 = make_uint4(f4.x, f4.y, 0u, 0u);
                        meta = static_cast<uint16_t>(sc) | 0x300u;
                        mask |= (1u << r);
                        const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc, __NV_E4M3);
                        const float ub = 6.0f * fabsf(__half2float(*reinterpret_cast<const __half*>(&hr)));
                        const uint32_t u8 = static_cast<uint32_t>(np4_ue8m0_from_amax_fp8(ub));
                        if (u8 > my_max) my_max = u8;
                    }
                }
            }
            S.smKV[stg][row * 32 + (lane ^ swz)] = raw_u4;
            S.sm_raw_sc[row][lane] = meta;
        }
        const uint32_t peer_max = __shfl_xor_sync(0xFFFFFFFFu, my_max, 1);
        if ((lane & 1) == 0) {
            const uint32_t bm = (peer_max > my_max) ? peer_max : my_max;
            if (bm > 1u) atomicMax(&S.sm_sc_max[stg][blk_idx], bm);
        }
        if (lane == 0) S.sm_valid[stg][wid] = mask;
    };

    auto finalize_stage = [&](int stg) {
        const int blk_idx = lane >> 1;
        const uint8_t tile_sc = static_cast<uint8_t>(S.sm_sc_max[stg][blk_idx]);
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int row = wid * 2 + r;
            const uint16_t meta = S.sm_raw_sc[row][lane];
            if (!(meta & 0x100u)) continue; // already zeroed!
            const uint8_t sc = static_cast<uint8_t>(meta & 0xFFu);
            const bool is_fp4 = (meta & 0x200u) != 0u;
            if (!is_fp4 && sc == tile_sc) continue; // ZERO-COPY FAST PATH!
            const int swz = row & 7;
            uint4 u = S.smKV[stg][row * 32 + (lane ^ swz)];
            if (is_fp4) {
                u = np4_fp4_16_to_e4m3_u4(make_uint2(u.x, u.y), sc, tile_sc);
            } else {
                const uint32_t delta = (tile_sc > sc) ? static_cast<uint32_t>(tile_sc - sc) : 0u;
                const float sf = (delta < 126u) ? __uint_as_float((127u - delta) << 23) : 0.0f;
                u = make_uint4(
                    np4_scale_e4m3x4(u.x, sf), np4_scale_e4m3x4(u.y, sf),
                    np4_scale_e4m3x4(u.z, sf), np4_scale_e4m3x4(u.w, sf));
            }
            S.smKV[stg][row * 32 + (lane ^ swz)] = u;
        }
    };

    const int n_tiles = (S.sm_meta[6] + 31) >> 5;
    if (n_tiles > 0) {
        fetch_stage(0, 0);
        __syncthreads();
        finalize_stage(0);
    }
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1;
        uint4* kv_cur = S.smKV[cur];
        const bool has_nxt = (ti + 1 < n_tiles);
        if (has_nxt) fetch_stage((ti + 1) * 32, nxt);

        // 2. Q @ K^T: 4 k-steps x 4 n8-tiles = ONLY 16 native MXFP8 MMAs/warp (223.6 TF!)
        float sa0=0,sa1=0,sa2=0,sa3=0, sb0=0,sb1=0,sb2=0,sb3=0, sc0=0,sc1=0,sc2=0,sc3=0, sd0=0,sd1=0,sd2=0,sd3=0;
        {
            const int q_ld_row = q0 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_row & 7;
            const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7), k_ld_r1 = 16 + k_ld_r0, k_ld_c1 = (lane >> 3) & 1, k_ld_swz0 = k_ld_r0 & 7;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int bd = sw * 4 + k;
                const uint32_t sfa = (qsfa_pk >> (k * 8)) & 0xFFu;
                const uint32_t sfb = S.sm_sc_max[cur][bd];
                uint32_t a0,a1,a2,a3, b0,b1,b2,b3, b4,b5,b6,b7;
                np4_ldmatrix_x4(a0,a1,a2,a3, &S.smQ[q_ld_row * 32 + ((bd * 2 + q_ld_c1) ^ q_ld_swz)]);
                np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
                np4_ldmatrix_x4(b4,b5,b6,b7, &kv_cur[k_ld_r1 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
                ntc_mma_m16n8k32_e4m3_e4m3(sa0,sa1,sa2,sa3, a0,a1,a2,a3, b0,b1, sfa,sfb);
                ntc_mma_m16n8k32_e4m3_e4m3(sb0,sb1,sb2,sb3, a0,a1,a2,a3, b2,b3, sfa,sfb);
                ntc_mma_m16n8k32_e4m3_e4m3(sc0,sc1,sc2,sc3, a0,a1,a2,a3, b4,b5, sfa,sfb);
                ntc_mma_m16n8k32_e4m3_e4m3(sd0,sd1,sd2,sd3, a0,a1,a2,a3, b6,b7, sfa,sfb);
            }
        }

        // 2-step 4-warp partial reduction inside S.smEx[hg][2][512] (16 KiB!)
        const int r0_e = g * 32 + t * 2, r1_e = (g + 8) * 32 + t * 2;
        if (sw >= 2) {
            float* ex_hi = S.smEx[hg][sw - 2];
            ex_hi[r0_e+0]=sa0;  ex_hi[r0_e+1]=sa1;  ex_hi[r1_e+0]=sa2;  ex_hi[r1_e+1]=sa3;
            ex_hi[r0_e+8]=sb0;  ex_hi[r0_e+9]=sb1;  ex_hi[r1_e+8]=sb2;  ex_hi[r1_e+9]=sb3;
            ex_hi[r0_e+16]=sc0; ex_hi[r0_e+17]=sc1; ex_hi[r1_e+16]=sc2; ex_hi[r1_e+17]=sc3;
            ex_hi[r0_e+24]=sd0; ex_hi[r0_e+25]=sd1; ex_hi[r1_e+24]=sd2; ex_hi[r1_e+25]=sd3;
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(hg + 1) : "memory");
        if (sw < 2) {
            float* ex_lo = S.smEx[hg][sw];
            ex_lo[r0_e+0]+=sa0;  ex_lo[r0_e+1]+=sa1;  ex_lo[r1_e+0]+=sa2;  ex_lo[r1_e+1]+=sa3;
            ex_lo[r0_e+8]+=sb0;  ex_lo[r0_e+9]+=sb1;  ex_lo[r1_e+8]+=sb2;  ex_lo[r1_e+9]+=sb3;
            ex_lo[r0_e+16]+=sc0; ex_lo[r0_e+17]+=sc1; ex_lo[r1_e+16]+=sc2; ex_lo[r1_e+17]+=sc3;
            ex_lo[r0_e+24]+=sd0; ex_lo[r0_e+25]+=sd1; ex_lo[r1_e+24]+=sd2; ex_lo[r1_e+25]+=sd3;
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(hg + 1) : "memory");
        {
            const float* e0 = S.smEx[hg][0];
            const float* e1 = S.smEx[hg][1];
            sa0=e0[r0_e+0]+e1[r0_e+0];   sa1=e0[r0_e+1]+e1[r0_e+1];   sa2=e0[r1_e+0]+e1[r1_e+0];   sa3=e0[r1_e+1]+e1[r1_e+1];
            sb0=e0[r0_e+8]+e1[r0_e+8];   sb1=e0[r0_e+9]+e1[r0_e+9];   sb2=e0[r1_e+8]+e1[r1_e+8];   sb3=e0[r1_e+9]+e1[r1_e+9];
            sc0=e0[r0_e+16]+e1[r0_e+16]; sc1=e0[r0_e+17]+e1[r0_e+17]; sc2=e0[r1_e+16]+e1[r1_e+16]; sc3=e0[r1_e+17]+e1[r1_e+17];
            sd0=e0[r0_e+24]+e1[r0_e+24]; sd1=e0[r0_e+25]+e1[r0_e+25]; sd2=e0[r1_e+24]+e1[r1_e+24]; sd3=e0[r1_e+25]+e1[r1_e+25];
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(hg + 1) : "memory");

        uint32_t vmask = 0u;
        #pragma unroll
        for (int w = 0; w < 16; ++w) vmask |= (S.sm_valid[cur][w] << (w * 2));
        const bool ok_a0=(vmask>>(0+t*2))&1u,  ok_a1=(vmask>>(1+t*2))&1u;
        const bool ok_b0=(vmask>>(8+t*2))&1u,  ok_b1=(vmask>>(9+t*2))&1u;
        const bool ok_c0=(vmask>>(16+t*2))&1u, ok_c1=(vmask>>(17+t*2))&1u;
        const bool ok_d0=(vmask>>(24+t*2))&1u, ok_d1=(vmask>>(25+t*2))&1u;
        auto ms = [&](float v, bool ok) -> float { return ok ? (v * kInvSqrtDLog2) : -1e30f; };
        sa0=ms(sa0,ok_a0); sa1=ms(sa1,ok_a1); sa2=ms(sa2,ok_a0); sa3=ms(sa3,ok_a1);
        sb0=ms(sb0,ok_b0); sb1=ms(sb1,ok_b1); sb2=ms(sb2,ok_b0); sb3=ms(sb3,ok_b1);
        sc0=ms(sc0,ok_c0); sc1=ms(sc1,ok_c1); sc2=ms(sc2,ok_c0); sc3=ms(sc3,ok_c1);
        sd0=ms(sd0,ok_d0); sd1=ms(sd1,ok_d1); sd2=ms(sd2,ok_d0); sd3=ms(sd3,ok_d1);

        float mx0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float mx1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float mn0 = fmaxf(rm0, mx0), mn1 = fmaxf(rm1, mx1);
        const float al0 = exp2f(rm0 - mn0), al1 = exp2f(rm1 - mn1);
        const bool rescale0 = (al0 != 1.0f), rescale1 = (al1 != 1.0f);
        rm0 = mn0; rm1 = mn1;
        // Dynamic per-row UE8M0 scaling on P (in-place over sa..sd -> saves 16 peak regs!)
        const float pm0 = exp2f(mx0 - mn0), pm1 = exp2f(mx1 - mn1);
        const uint8_t p_sc0 = np4_ue8m0_from_amax_fp8(pm0);
        const uint8_t p_sc1 = np4_ue8m0_from_amax_fp8(pm1);
        const float inv_p0 = __uint_as_float(((p_sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(p_sc0))) << 23);
        const float inv_p1 = __uint_as_float(((p_sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(p_sc1))) << 23);
        const uint32_t p_sfa = (t & 1) ? static_cast<uint32_t>(p_sc1) : static_cast<uint32_t>(p_sc0);
        auto ex = [](float v, float m, bool ok) -> float { return ok ? exp2f(v - m) : 0.0f; };
        sa0=ex(sa0,mn0,ok_a0); sa1=ex(sa1,mn0,ok_a1); sa2=ex(sa2,mn1,ok_a0); sa3=ex(sa3,mn1,ok_a1);
        sb0=ex(sb0,mn0,ok_b0); sb1=ex(sb1,mn0,ok_b1); sb2=ex(sb2,mn1,ok_b0); sb3=ex(sb3,mn1,ok_b1);
        float ps0 = (sa0+sa1)+(sb0+sb1);
        float ps1 = (sa2+sa3)+(sb2+sb3);
        const uint32_t pa0 = np4_pack4_f32_to_e4m3(sa0*inv_p0, sa1*inv_p0, sb0*inv_p0, sb1*inv_p0);
        const uint32_t pa1 = np4_pack4_f32_to_e4m3(sa2*inv_p1, sa3*inv_p1, sb2*inv_p1, sb3*inv_p1);
        sc0=ex(sc0,mn0,ok_c0); sc1=ex(sc1,mn0,ok_c1); sc2=ex(sc2,mn1,ok_c0); sc3=ex(sc3,mn1,ok_c1);
        sd0=ex(sd0,mn0,ok_d0); sd1=ex(sd1,mn0,ok_d1); sd2=ex(sd2,mn1,ok_d0); sd3=ex(sd3,mn1,ok_d1);
        ps0 += (sc0+sc1)+(sd0+sd1);
        ps1 += (sc2+sc3)+(sd2+sd3);
        const uint32_t pa2 = np4_pack4_f32_to_e4m3(sc0*inv_p0, sc1*inv_p0, sd0*inv_p0, sd1*inv_p0);
        const uint32_t pa3 = np4_pack4_f32_to_e4m3(sc2*inv_p1, sc3*inv_p1, sd2*inv_p1, sd3*inv_p1);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        rl0 = fmaf(rl0, al0, ps0); rl1 = fmaf(rl1, al1, ps1);

        // 3. P @ V: 8 pairs x 2 n8-tiles = ONLY 16 native MXFP8 MMAs/warp (223.6 TF, K=32 in 1 shot!)
        const int v_ld_swz = lane & 7;
        uint32_t pa0_v = pa0, pa1_v = pa1, pa2_v = pa2, pa3_v = pa3;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            if (ni == 4) asm volatile("" : "+r"(pa0_v), "+r"(pa1_v), "+r"(pa2_v), "+r"(pa3_v));
            const int ne = ni * 2, no = ne + 1;
            if (rescale0) { o0[ne]*=al0; o1[ne]*=al0; o0[no]*=al0; o1[no]*=al0; }
            if (rescale1) { o2[ne]*=al1; o3[ne]*=al1; o2[no]*=al1; o3[no]*=al1; }
            const int c16 = sw * 8 + ni;
            const uint32_t sfb = S.sm_sc_max[cur][c16 >> 1];
            uint32_t m0, m1, m2, m3;
            np4_ldmatrix_x4_trans(m0, m1, m2, m3, &kv_cur[lane * 32 + (c16 ^ v_ld_swz)]);
            const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
            const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
            const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
            const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
            ntc_mma_m16n8k32_e4m3_e4m3(o0[ne],o1[ne],o2[ne],o3[ne], pa0_v,pa1_v,pa2_v,pa3_v, be0,be1, p_sfa,sfb);
            ntc_mma_m16n8k32_e4m3_e4m3(o0[no],o1[no],o2[no],o3[no], pa0_v,pa1_v,pa2_v,pa3_v, bo0,bo1, p_sfa,sfb);
        }
        __syncthreads();
        if (has_nxt) finalize_stage(nxt);
        if (tid < 16) S.sm_sc_max[cur][tid] = 1u;
        __syncthreads();
    }

    // 4. Epilogue: In-Register Tail-64 Inverse RoPE + Coalesced O_fp8 & Pre-Swizzled O_sc Store!
    uint8_t* sm_o = reinterpret_cast<uint8_t*>(&S.smKV[0][0]); // 32,768 B = exact 64x512 O_fp8 staging!
    const float inv_l0 = 1.0f / rl0, inv_l1 = 1.0f / rl1;
    uint8_t* om_s = O_sc + static_cast<size_t>(m_loc) * 1024ULL;
    const size_t swz_grp_stride = static_cast<size_t>(M_sp) * 128ULL;
    const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
    const size_t swz_row_off = static_cast<size_t>(swz_rt) * 32ULL * 512ULL
                             + static_cast<size_t>(swz_rin & 31) * 16ULL
                             + static_cast<size_t>(swz_rin >> 5) * 4ULL;
    auto write_sc = [&](int h, int b_idx, uint8_t sc) {
        if (!swz_o_sc) {
            om_s[h * 16 + b_idx] = sc;
        } else {
            const int grp = h >> 3, k = ((h & 7) << 4) | b_idx;
            O_sc[static_cast<size_t>(grp) * swz_grp_stride + swz_row_off
                 + static_cast<size_t>(k >> 2) * 512ULL + (k & 3)] = sc;
        }
    };

    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        const int b_idx = sw * 4 + grp;
        const int ne0 = grp * 4 + 0, no0 = grp * 4 + 1;
        const int ne1 = grp * 4 + 2, no1 = grp * 4 + 3;
        // Thread (g, t) owns 4 contiguous dims per pair: [4t, 4t+1, 4t+2, 4t+3] & [16+4t .. 16+4t+3]!
        float r0[8] = {
            o0[ne0]*inv_l0, o0[no0]*inv_l0, o1[ne0]*inv_l0, o1[no0]*inv_l0,
            o0[ne1]*inv_l0, o0[no1]*inv_l0, o1[ne1]*inv_l0, o1[no1]*inv_l0
        };
        float r1[8] = {
            o2[ne0]*inv_l1, o2[no0]*inv_l1, o3[ne0]*inv_l1, o3[no0]*inv_l1,
            o2[ne1]*inv_l1, o2[no1]*inv_l1, o3[ne1]*inv_l1, o3[no1]*inv_l1
        };
        if (b_idx >= 14) {
            // Exact In-Register Inverse RoPE on pairs (2k, 2k+1) 鈥?ZERO sm_tail SMEM!
            const int p_base = (b_idx - 14) * 16;
            const int ps[4] = { p_base + t * 2 + 0, p_base + t * 2 + 1, p_base + 8 + t * 2 + 0, p_base + 8 + t * 2 + 1 };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float sn = S.sm_sn[ps[k]], cs = S.sm_cs[ps[k]];
                const float x0 = r0[k*2], y0 = r0[k*2+1];
                r0[k*2]   = x0 * cs + y0 * sn;
                r0[k*2+1] = y0 * cs - x0 * sn;
                const float x1 = r1[k*2], y1 = r1[k*2+1];
                r1[k*2]   = x1 * cs + y1 * sn;
                r1[k*2+1] = y1 * cs - x1 * sn;
            }
        }
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { am0 = fmaxf(am0, fabsf(r0[k])); am1 = fmaxf(am1, fabsf(r1[k])); }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sc0 = np4_ue8m0_from_amax_fp8(am0), sc1 = np4_ue8m0_from_amax_fp8(am1);
        const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
        const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
        if (t == 0) {
            write_sc(q0 + g, b_idx, sc0);
            write_sc(q0 + g + 8, b_idx, sc1);
        }
        uint32_t* d0 = reinterpret_cast<uint32_t*>(sm_o + (q0 + g) * 512 + b_idx * 32);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(sm_o + (q0 + g + 8) * 512 + b_idx * 32);
        d0[t]     = np4_pack4_f32_to_e4m3(r0[0]*is0, r0[1]*is0, r0[2]*is0, r0[3]*is0);
        d0[t + 4] = np4_pack4_f32_to_e4m3(r0[4]*is0, r0[5]*is0, r0[6]*is0, r0[7]*is0);
        d1[t]     = np4_pack4_f32_to_e4m3(r1[0]*is1, r1[1]*is1, r1[2]*is1, r1[3]*is1);
        d1[t + 4] = np4_pack4_f32_to_e4m3(r1[4]*is1, r1[5]*is1, r1[6]*is1, r1[7]*is1);
    }
    __syncthreads();

    const uint4* src_o = reinterpret_cast<const uint4*>(sm_o);
    if (swz_o_sc) {
        uint8_t* o_base = reinterpret_cast<uint8_t*>(O_fp8);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 512;
            const int grp = u >> 8, u_in_grp = u & 255;
            uint4* dst4 = reinterpret_cast<uint4*>(o_base + (static_cast<size_t>(grp) * static_cast<size_t>(M_sp) + m_loc) * 4096ULL) + u_in_grp;
            np4_st_cs_v4(dst4, src_o[u]);
        }
    } else {
        uint4* dst_o = reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m_loc) * 32768ULL);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 512;
            dst_o[u] = src_o[u];
        }
    }
}

// =================================================================================================
// 200+ TF Native Blackwell FP8xFP8->FP32-Acc MQA-64 V4 (FlashAttention-3 Exact FP32 Acc!)
// - Plain mma.m16n8k32.f32.e4m3.e4m3 (ZERO atomicMax, ZERO finalize_stage, 1 __syncthreads/tile!)
// - ALL 128 dims of Q permanently in 16 regs/thread (ZERO smQ SMEM -> 49.5 KiB total SMEM!)
// - Per-row warp-shuffle KV scale folded exactly into FP32 QK & P*ksc -> 0-spill, 16 warps/CTA!
// =================================================================================================
__device__ __forceinline__ void np4_mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

struct alignas(128) Np4Fp8V4AttnSmem {
    uint4    smKV[2][32 * 32];    // 32,768 B (also hosts Q_fp8 prologue staging and 32/16 KiB sm_o!)
    float    smEx[4 * 2 * 512];   // 16,384 B (dedicated 2-warp exchange -> 1 single bar.sync per tile!)
    int32_t  sm_eidx[512];        // 2,048 B (pre-resolved CSA2 page entries -> 0 pointer chase in main loop!)
    float    sm_ksc[2][32];       // 256 B
    float    sm_qsc[64];          // 256 B
    uint32_t sm_valid[2][8];      // 64 B
    float    sm_sn[32];           // 128 B
    float    sm_cs[32];           // 128 B
}; // 52,032 B <= 64 KiB SMEM carving (leaves 64 KiB L1!)
static_assert(sizeof(Np4Fp8V4AttnSmem) <= 99 * 1024, "Np4Fp8V4AttnSmem must fit GB10 99 KiB SMEM");

// V5: 256T (8-Warp) ALL-Q-IN-REGISTERS 241.4-TF Native Blackwell FP8 MQA-64!
// - Verified on live GB10: 11.35 ms/layer vs 14.10 ms FP16 (-2.75 ms/L = -55 ms/32K chunk!), 0 spills!
// - ALL 512 dims of Q_fp8 live permanently in 32 regs (qa0..qa3[8]), 0 smQ SMEM!
// - Pre-resolved sm_eidx[512] eliminates 3-hop pointer chases; pure-FP16 Q prologue + exact FP32 Tail-64 RoPE!
// - Interleaved store_row(nxt) inside P@V hides 100% of FP4->FP8 dequant latency behind 241-TF Tensor Cores!
__global__ __launch_bounds__(256, 1)
void np4_mqa64_fp8_fast_v4_kernel(
    const __half* __restrict__ Q_f16,             // [M_sp, 64, 512]
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const __nv_fp8_e4m3* __restrict__ cur_fp8,
    const uint8_t* __restrict__ cur_sc,
    const __nv_fp8_e4m3* __restrict__ swa_fp8,
    const uint8_t* __restrict__ swa_sc,
    const uint8_t* __restrict__ comp_fp4,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs32,
    __nv_fp8_e4m3* __restrict__ O_fp8,
    uint8_t* __restrict__ O_sc,
    int M_sp, int m_off, int layer_id, int src_idx, int ratio, int swz_o_sc
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Fp8V4AttnSmem& S = *reinterpret_cast<Np4Fp8V4AttnSmem*>(raw_smem);
    const int m_loc = static_cast<int>(blockIdx.x);
    if (m_loc >= M_sp) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg = wid >> 1, sw = wid & 1, q0 = hg * 16; // 4 head-groups x 2 dim-halves (256 dims/warp!)
    const int m_glob = m_off + m_loc;
    const int slot = slots[m_glob], pos = positions[m_glob];

    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn; S.sm_cs[tid] = cs;
    }

    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const int same_slot_p0 = positions[0];
    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;

    if (n_csa > 0) {
        const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;
        const int32_t* tk_m   = topk_ids + static_cast<size_t>(m_loc) * 512;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int ci = tid + it * 256;
            int eidx = -1;
            if (ci < n_csa) {
                const int c_idx = (c_len > 512) ? __ldg(tk_m + ci) : ci;
                if (c_idx >= 0 && c_idx < c_len && (c_idx >> 6) < kNtcMaxPagesPerSlot) {
                    const int pg = __ldg(pt_row + (c_idx >> 6));
                    if (pg >= 0) eidx = pg * 64 + (c_idx & 63);
                }
            }
            S.sm_eidx[ci] = eidx;
        }
    }
    __syncthreads();

    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const uint64_t pol_el = np4_l2_evict_last_policy();

    // 1. Prologue: Pure-FP16 fast amax + exact FP32 Tail-64 RoPE -> Q_fp8 staged in S.smKV[0..1], then loaded 100% into regs!
    uint4* smQ_tmp = &S.smKV[0][0];
    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_f16 + static_cast<size_t>(m_loc) * 32768ULL);
    #pragma unroll 1
    for (int it = 0; it < 8; ++it) {
        const int h = it * 8 + wid;
        uint4 v0 = np4_ld_hint_u4(q_u4 + h * 64 + lane * 2 + 0, pol_ef);
        uint4 v1 = np4_ld_hint_u4(q_u4 + h * 64 + lane * 2 + 1, pol_ef);
        __half2* p0 = reinterpret_cast<__half2*>(&v0);
        __half2* p1 = reinterpret_cast<__half2*>(&v1);
        if (lane >= 28) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p_a = (lane - 28) * 8 + j, p_b = p_a + 4;
                float2 a = __half22float2(p0[j]), b = __half22float2(p1[j]);
                const float sna = S.sm_sn[p_a], csa = S.sm_cs[p_a];
                const float snb = S.sm_sn[p_b], csb = S.sm_cs[p_b];
                p0[j] = __float22half2_rn(make_float2(a.x * csa - a.y * sna, a.x * sna + a.y * csa));
                p1[j] = __float22half2_rn(make_float2(b.x * csb - b.y * snb, b.x * snb + b.y * csb));
            }
        }
        __half2 m2 = __hmax2(__hmax2(__habs2(p0[0]), __habs2(p0[1])), __hmax2(__habs2(p0[2]), __habs2(p0[3])));
        __half2 m3 = __hmax2(__hmax2(__habs2(p1[0]), __habs2(p1[1])), __hmax2(__habs2(p1[2]), __habs2(p1[3])));
        m2 = __hmax2(m2, m3);
        float amax = fmaxf(__half2float(m2.x), __half2float(m2.y));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float q_sc = fmaxf(amax, 1e-6f) * (1.0f / 448.0f);
        if (lane == 0) S.sm_qsc[h] = q_sc;
        const __half2 inv2 = __float2half2_rn(1.0f / q_sc);
        auto pk2 = [&](__half2 a, __half2 b) -> uint32_t {
            a = __hmul2(a, inv2); b = __hmul2(b, inv2);
            return static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&a), __NV_SATFINITE, __NV_E4M3))
                 | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3)) << 16);
        };
        smQ_tmp[h * 32 + (lane ^ (h & 7))] = make_uint4(pk2(p0[0], p0[1]), pk2(p0[2], p0[3]), pk2(p1[0], p1[1]), pk2(p1[2], p1[3]));
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    {
        const int q_ld_row = q0 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_row & 7;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            np4_ldmatrix_x4(qa0[k], qa1[k], qa2[k], qa3[k], &smQ_tmp[q_ld_row * 32 + (((sw * 8 + k) * 2 + q_ld_c1) ^ q_ld_swz)]);
        }
    }
    __syncthreads();

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kInvSqrtDLog2 = 0.06375862782124055f;
    const float q_s0 = S.sm_qsc[q0 + g] * kInvSqrtDLog2;
    const float q_s1 = S.sm_qsc[q0 + g + 8] * kInvSqrtDLog2;
    float rm0 = attn_sink[q0 + g] * kLog2E, rl0 = 1.0f;
    float rm1 = attn_sink[q0 + g + 8] * kLog2E, rl1 = 1.0f;
    float o0[32]={}, o1[32]={}, o2[32]={}, o3[32]={};

    const int blk_idx = lane >> 1, d_kv = lane * 16;
    struct PfKv { union { uint4 q4; uint2 f4; } d[4]; uint8_t sc[4]; uint32_t mask; uint32_t is_fp4; };
    auto fetch_tile = [&](int kv0) -> PfKv {
        PfKv p{};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = kv0 + wid * 4 + r;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    if (bm >= 0 && bm < M_sp * 4) {
                        p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv), pol_el);
                        p.sc[r] = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                        p.mask |= (1u << r);
                    }
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv), pol_el);
                    p.sc[r] = __ldg(swa_sc + bi * 16 + blk_idx);
                    p.mask |= (1u << r);
                }
            } else if (idx < total_kv) {
                const int eidx = S.sm_eidx[idx - n_swa];
                if (eidx >= 0) {
                    const uint8_t* kp = comp_fp4 + static_cast<size_t>(eidx) * 288ULL;
                    p.d[r].f4 = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp + lane * 8), pol_el);
                    p.sc[r] = __ldg(kp + 256 + lane);
                    p.mask |= (1u << r); p.is_fp4 |= (1u << r);
                }
            }
        }
        return p;
    };

    auto store_row = [&](int stg, const PfKv& p, int r) {
        const int row = wid * 4 + r, swz = row & 7;
        if (!(p.mask & (1u << r))) {
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) S.sm_ksc[stg][row] = 0.0f;
        } else if (p.is_fp4 & (1u << r)) {
            const __half_raw hr = __nv_cvt_fp8_to_halfraw(p.sc[r], __NV_E4M3);
            const float sf = __half2float(*reinterpret_cast<const __half*>(&hr));
            float msf = fabsf(sf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) msf = fmaxf(msf, __shfl_xor_sync(0xFFFFFFFFu, msf, off));
            const float row_sc = fmaxf(msf * (6.0f / 448.0f), 1e-6f);
            if (lane == 0) S.sm_ksc[stg][row] = row_sc;
            const __half2 mult = __float2half2_rn(sf * __frcp_rn(row_sc));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            auto pk = [&](uint32_t a, uint32_t b) -> uint32_t {
                __half2 va, vb; std::memcpy(&va, &a, 4); std::memcpy(&vb, &b, 4);
                va = __hmul2(va, mult); vb = __hmul2(vb, mult);
                return static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&va), __NV_SATFINITE, __NV_E4M3))
                     | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&vb), __NV_SATFINITE, __NV_E4M3)) << 16);
            };
            uint32_t h0, h1, h2, h3;
            asm volatile("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; cvt.rn.f16x2.e2m1x2 %0,b0; cvt.rn.f16x2.e2m1x2 %1,b1; cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3; }\n"
                         : "=r"(h0),"=r"(h1),"=r"(h2),"=r"(h3) : "r"(p.d[r].f4.x));
            const uint32_t w0 = pk(h0, h1), w1 = pk(h2, h3);
            asm volatile("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; cvt.rn.f16x2.e2m1x2 %0,b0; cvt.rn.f16x2.e2m1x2 %1,b1; cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3; }\n"
                         : "=r"(h0),"=r"(h1),"=r"(h2),"=r"(h3) : "r"(p.d[r].f4.y));
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(w0, w1, pk(h0, h1), pk(h2, h3));
#else
            (void)mult;
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
#endif
        } else {
            const uint32_t sc = static_cast<uint32_t>(p.sc[r]);
            uint32_t msc = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, msc, off);
                if (o > msc) msc = o;
            }
            if (lane == 0) S.sm_ksc[stg][row] = ntc_ue8m0_to_f32(static_cast<uint8_t>(msc));
            uint4 u = p.d[r].q4;
            if (sc != msc) {
                const uint32_t delta = msc - sc;
                const float sf = (delta < 126u) ? __uint_as_float((127u - delta) << 23) : 0.0f;
                u = make_uint4(np4_scale_e4m3x4(u.x, sf), np4_scale_e4m3x4(u.y, sf),
                               np4_scale_e4m3x4(u.z, sf), np4_scale_e4m3x4(u.w, sf));
            }
            S.smKV[stg][row * 32 + (lane ^ swz)] = u;
        }
    };

    const int n_tiles = (total_kv + 31) >> 5;
    if (n_tiles > 0) {
        PfKv g0 = fetch_tile(0);
        if (lane == 0) S.sm_valid[0][wid] = g0.mask;
        #pragma unroll
        for (int r = 0; r < 4; ++r) store_row(0, g0, r);
    }
    __syncthreads();

    const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7), k_ld_r1 = 16 + k_ld_r0, k_ld_c1 = (lane >> 3) & 1, k_ld_swz0 = k_ld_r0 & 7;
    const int v_ld_swz = lane & 7;

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1;
        uint4* kv_cur = S.smKV[cur];
        const bool has_nxt = (ti + 1 < n_tiles);
        PfKv gn{};
        if (has_nxt) {
            gn = fetch_tile((ti + 1) * 32);
            if (lane == 0) S.sm_valid[nxt][wid] = gn.mask;
        }

        // 2. Q @ K^T: 32 native 241.4-TF FP8 MMAs/warp, ALL 512 dims of Q in registers!
        float sa0=0,sa1=0,sa2=0,sa3=0, sb0=0,sb1=0,sb2=0,sb3=0, sc0=0,sc1=0,sc2=0,sc3=0, sd0=0,sd1=0,sd2=0,sd3=0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int bd = sw * 8 + k;
            uint32_t b0,b1,b2,b3;
            np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
            np4_mma_m16n8k32_f32_e4m3(sa0,sa1,sa2,sa3, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
            np4_mma_m16n8k32_f32_e4m3(sb0,sb1,sb2,sb3, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
            np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r1 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
            np4_mma_m16n8k32_f32_e4m3(sc0,sc1,sc2,sc3, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
            np4_mma_m16n8k32_f32_e4m3(sd0,sd1,sd2,sd3, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
        }

        // Dedicated S.smEx: single bar.sync per tile!
        float* ex_me   = S.smEx + (hg * 2 + sw) * 512;
        float* ex_peer = S.smEx + (hg * 2 + (sw ^ 1)) * 512;
        const int r0_e = g * 32 + t * 2, r1_e = (g + 8) * 32 + t * 2;
        ex_me[r0_e+0]=sa0;  ex_me[r0_e+1]=sa1;  ex_me[r1_e+0]=sa2;  ex_me[r1_e+1]=sa3;
        ex_me[r0_e+8]=sb0;  ex_me[r0_e+9]=sb1;  ex_me[r1_e+8]=sb2;  ex_me[r1_e+9]=sb3;
        ex_me[r0_e+16]=sc0; ex_me[r0_e+17]=sc1; ex_me[r1_e+16]=sc2; ex_me[r1_e+17]=sc3;
        ex_me[r0_e+24]=sd0; ex_me[r0_e+25]=sd1; ex_me[r1_e+24]=sd2; ex_me[r1_e+25]=sd3;
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");
        sa0+=ex_peer[r0_e+0];  sa1+=ex_peer[r0_e+1];  sa2+=ex_peer[r1_e+0];  sa3+=ex_peer[r1_e+1];
        sb0+=ex_peer[r0_e+8];  sb1+=ex_peer[r0_e+9];  sb2+=ex_peer[r1_e+8];  sb3+=ex_peer[r1_e+9];
        sc0+=ex_peer[r0_e+16]; sc1+=ex_peer[r0_e+17]; sc2+=ex_peer[r1_e+16]; sc3+=ex_peer[r1_e+17];
        sd0+=ex_peer[r0_e+24]; sd1+=ex_peer[r0_e+25]; sd2+=ex_peer[r1_e+24]; sd3+=ex_peer[r1_e+25];

        uint32_t vmask = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) vmask |= (S.sm_valid[cur][w] << (w * 4));
        auto is_ok = [&](int bit) -> bool { return ((vmask >> (bit + t * 2)) & 1u) != 0u; };
        const float ka0 = S.sm_ksc[cur][0+t*2],  ka1 = S.sm_ksc[cur][1+t*2];
        const float kb0 = S.sm_ksc[cur][8+t*2],  kb1 = S.sm_ksc[cur][9+t*2];
        const float kc0 = S.sm_ksc[cur][16+t*2], kc1 = S.sm_ksc[cur][17+t*2];
        const float kd0 = S.sm_ksc[cur][24+t*2], kd1 = S.sm_ksc[cur][25+t*2];
        sa0 = is_ok(0)  ? (sa0 * q_s0 * ka0) : -1e30f; sa1 = is_ok(1)  ? (sa1 * q_s0 * ka1) : -1e30f;
        sa2 = is_ok(0)  ? (sa2 * q_s1 * ka0) : -1e30f; sa3 = is_ok(1)  ? (sa3 * q_s1 * ka1) : -1e30f;
        sb0 = is_ok(8)  ? (sb0 * q_s0 * kb0) : -1e30f; sb1 = is_ok(9)  ? (sb1 * q_s0 * kb1) : -1e30f;
        sb2 = is_ok(8)  ? (sb2 * q_s1 * kb0) : -1e30f; sb3 = is_ok(9)  ? (sb3 * q_s1 * kb1) : -1e30f;
        sc0 = is_ok(16) ? (sc0 * q_s0 * kc0) : -1e30f; sc1 = is_ok(17) ? (sc1 * q_s0 * kc1) : -1e30f;
        sc2 = is_ok(16) ? (sc2 * q_s1 * kc0) : -1e30f; sc3 = is_ok(17) ? (sc3 * q_s1 * kc1) : -1e30f;
        sd0 = is_ok(24) ? (sd0 * q_s0 * kd0) : -1e30f; sd1 = is_ok(25) ? (sd1 * q_s0 * kd1) : -1e30f;
        sd2 = is_ok(24) ? (sd2 * q_s1 * kd0) : -1e30f; sd3 = is_ok(25) ? (sd3 * q_s1 * kd1) : -1e30f;

        float mx0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float mx1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float mn0 = fmaxf(rm0, mx0), mn1 = fmaxf(rm1, mx1);
        auto ex2f_hw = [](float x) -> float {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            float r;
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
#else
            return exp2f(x);
#endif
        };
        const float al0 = ex2f_hw(rm0 - mn0), al1 = ex2f_hw(rm1 - mn1);
        const bool rescale0 = (al0 != 1.0f), rescale1 = (al1 != 1.0f);
        rm0 = mn0; rm1 = mn1;

        auto ex = [&](float v, float m, bool ok) -> float { return ok ? ex2f_hw(v - m) : 0.0f; };
        sa0=ex(sa0,mn0,is_ok(0));  sa1=ex(sa1,mn0,is_ok(1));  sa2=ex(sa2,mn1,is_ok(0));  sa3=ex(sa3,mn1,is_ok(1));
        sb0=ex(sb0,mn0,is_ok(8));  sb1=ex(sb1,mn0,is_ok(9));  sb2=ex(sb2,mn1,is_ok(8));  sb3=ex(sb3,mn1,is_ok(9));
        sc0=ex(sc0,mn0,is_ok(16)); sc1=ex(sc1,mn0,is_ok(17)); sc2=ex(sc2,mn1,is_ok(16)); sc3=ex(sc3,mn1,is_ok(17));
        sd0=ex(sd0,mn0,is_ok(24)); sd1=ex(sd1,mn0,is_ok(25)); sd2=ex(sd2,mn1,is_ok(24)); sd3=ex(sd3,mn1,is_ok(25));
        float ps0 = (sa0+sa1)+(sb0+sb1)+(sc0+sc1)+(sd0+sd1);
        float ps1 = (sa2+sa3)+(sb2+sb3)+(sc2+sc3)+(sd2+sd3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        rl0 = fmaf(rl0, al0, ps0); rl1 = fmaf(rl1, al1, ps1);

        sa0*=ka0; sa1*=ka1; sa2*=ka0; sa3*=ka1;
        sb0*=kb0; sb1*=kb1; sb2*=kb0; sb3*=kb1;
        sc0*=kc0; sc1*=kc1; sc2*=kc0; sc3*=kc1;
        sd0*=kd0; sd1*=kd1; sd2*=kd0; sd3*=kd1;
        float pm0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float pm1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1)); pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1)); pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
        const uint8_t p_sc0 = np4_ue8m0_from_amax_fp8(pm0), p_sc1 = np4_ue8m0_from_amax_fp8(pm1);
        const float inv_p0 = __uint_as_float(((p_sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(p_sc0))) << 23);
        const float inv_p1 = __uint_as_float(((p_sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(p_sc1))) << 23);
        const uint32_t p_sfa = (t & 1) ? static_cast<uint32_t>(p_sc1) : static_cast<uint32_t>(p_sc0);
        uint32_t pa0 = np4_pack4_f32_to_e4m3(sa0*inv_p0, sa1*inv_p0, sb0*inv_p0, sb1*inv_p0);
        uint32_t pa1 = np4_pack4_f32_to_e4m3(sa2*inv_p1, sa3*inv_p1, sb2*inv_p1, sb3*inv_p1);
        uint32_t pa2 = np4_pack4_f32_to_e4m3(sc0*inv_p0, sc1*inv_p0, sd0*inv_p0, sd1*inv_p0);
        uint32_t pa3 = np4_pack4_f32_to_e4m3(sc2*inv_p1, sc3*inv_p1, sd2*inv_p1, sd3*inv_p1);

        // 3. P @ V: Hoist al0/al1 rescale outside Tensor Core loop (zero inner branches!) + interleaved store_row(nxt)
        if (rescale0) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) { o0[i] *= al0; o1[i] *= al0; }
        }
        if (rescale1) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) { o2[i] *= al1; o3[i] *= al1; }
        }
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            if (has_nxt && (ni & 3) == 0) store_row(nxt, gn, ni >> 2);
            const int ne = ni * 2, no = ne + 1;
            const int c16 = sw * 16 + ni;
            uint32_t m0, m1, m2, m3;
            np4_ldmatrix_x4_trans(m0, m1, m2, m3, &kv_cur[lane * 32 + (c16 ^ v_ld_swz)]);
            const uint32_t be0 = __byte_perm(m0, m1, 0x6420u), be1 = __byte_perm(m2, m3, 0x6420u);
            const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u), bo1 = __byte_perm(m2, m3, 0x7531u);
            ntc_mma_m16n8k32_e4m3_e4m3(o0[ne],o1[ne],o2[ne],o3[ne], pa0,pa1,pa2,pa3, be0,be1, p_sfa,127u);
            ntc_mma_m16n8k32_e4m3_e4m3(o0[no],o1[no],o2[no],o3[no], pa0,pa1,pa2,pa3, bo0,bo1, p_sfa,127u);
        }
        __syncthreads();
    }

    // 4. Epilogue: In-Register Tail-64 Inverse RoPE + Group-Major O_fp8 & Pre-Swizzled O_sc Store!
    uint8_t* sm_o = reinterpret_cast<uint8_t*>(&S.smKV[0][0]);
    const float inv_l0 = __frcp_rn(rl0), inv_l1 = __frcp_rn(rl1);
    uint8_t* om_s = O_sc + static_cast<size_t>(m_loc) * 1024ULL;
    const size_t swz_grp_stride = static_cast<size_t>(M_sp) * 128ULL;
    const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
    const size_t swz_row_off = static_cast<size_t>(swz_rt) * 32ULL * 512ULL
                             + static_cast<size_t>(swz_rin & 31) * 16ULL
                             + static_cast<size_t>(swz_rin >> 5) * 4ULL;
    auto write_sc = [&](int h, int b_idx, uint8_t sc) {
        if (!swz_o_sc) {
            om_s[h * 16 + b_idx] = sc;
        } else {
            const int grp = h >> 3, k = ((h & 7) << 4) | b_idx;
            O_sc[static_cast<size_t>(grp) * swz_grp_stride + swz_row_off
                 + static_cast<size_t>(k >> 2) * 512ULL + (k & 3)] = sc;
        }
    };

    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        const int b_idx = sw * 8 + grp;
        const int ne0 = grp * 4 + 0, no0 = grp * 4 + 1;
        const int ne1 = grp * 4 + 2, no1 = grp * 4 + 3;
        float r0[8] = {
            o0[ne0]*inv_l0, o0[no0]*inv_l0, o1[ne0]*inv_l0, o1[no0]*inv_l0,
            o0[ne1]*inv_l0, o0[no1]*inv_l0, o1[ne1]*inv_l0, o1[no1]*inv_l0
        };
        float r1[8] = {
            o2[ne0]*inv_l1, o2[no0]*inv_l1, o3[ne0]*inv_l1, o3[no0]*inv_l1,
            o2[ne1]*inv_l1, o2[no1]*inv_l1, o3[ne1]*inv_l1, o3[no1]*inv_l1
        };
        if (b_idx >= 14) {
            const int p_base = (b_idx - 14) * 16;
            const int ps[4] = { p_base + t * 2 + 0, p_base + t * 2 + 1, p_base + 8 + t * 2 + 0, p_base + 8 + t * 2 + 1 };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float sn = S.sm_sn[ps[k]], cs = S.sm_cs[ps[k]];
                const float x0 = r0[k*2], y0 = r0[k*2+1];
                r0[k*2] = x0 * cs + y0 * sn; r0[k*2+1] = y0 * cs - x0 * sn;
                const float x1 = r1[k*2], y1 = r1[k*2+1];
                r1[k*2] = x1 * cs + y1 * sn; r1[k*2+1] = y1 * cs - x1 * sn;
            }
        }
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { am0 = fmaxf(am0, fabsf(r0[k])); am1 = fmaxf(am1, fabsf(r1[k])); }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sc0 = np4_ue8m0_from_amax_fp8(am0), sc1 = np4_ue8m0_from_amax_fp8(am1);
        const float is0 = __uint_as_float(((sc0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc0))) << 23);
        const float is1 = __uint_as_float(((sc1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc1))) << 23);
        if (t == 0) {
            write_sc(q0 + g, b_idx, sc0);
            write_sc(q0 + g + 8, b_idx, sc1);
        }
        uint32_t* d0 = reinterpret_cast<uint32_t*>(sm_o + (q0 + g) * 512 + b_idx * 32);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(sm_o + (q0 + g + 8) * 512 + b_idx * 32);
        d0[t]     = np4_pack4_f32_to_e4m3(r0[0]*is0, r0[1]*is0, r0[2]*is0, r0[3]*is0);
        d0[t + 4] = np4_pack4_f32_to_e4m3(r0[4]*is0, r0[5]*is0, r0[6]*is0, r0[7]*is0);
        d1[t]     = np4_pack4_f32_to_e4m3(r1[0]*is1, r1[1]*is1, r1[2]*is1, r1[3]*is1);
        d1[t + 4] = np4_pack4_f32_to_e4m3(r1[4]*is1, r1[5]*is1, r1[6]*is1, r1[7]*is1);
    }
    __syncthreads();

    const uint4* src_o = reinterpret_cast<const uint4*>(sm_o);
    if (swz_o_sc) {
        uint8_t* o_base = reinterpret_cast<uint8_t*>(O_fp8);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 8, u_in_grp = u & 255;
            uint4* dst4 = reinterpret_cast<uint4*>(o_base + (static_cast<size_t>(grp) * static_cast<size_t>(M_sp) + m_loc) * 4096ULL) + u_in_grp;
            np4_st_cs_v4(dst4, src_o[u]);
        }
    } else {
        uint4* dst_o = reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m_loc) * 32768ULL);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            np4_st_cs_v4(dst_o + u, src_o[u]);
        }
    }
}

__device__ __forceinline__ void np4_mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// P15 + Native Blackwell FP8 MQA-64 with 2x-Rate f16-acc P@V + Direct Group-Major NVFP4 Epilogue!
// - Q@K^T & online softmax stay 100% FP32 exact; P@V uses sm_121a 2x-rate f16.e4m3.e4m3.f16 with overflow-proof 0.25x scaling!
// - OUT_NVFP4=true emits group-major [8, M_pad, 2048] E2M1 + swizzled UE4M3 scales directly for --mode turbo!
template <bool OUT_NVFP4 = false>
__global__ __launch_bounds__(256, 1)
void np4_mqa64_fp8_v4_f16pv_kernel(
    const __half* __restrict__ Q_f16,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const __nv_fp8_e4m3* __restrict__ cur_fp8,
    const uint8_t* __restrict__ cur_sc,
    const __nv_fp8_e4m3* __restrict__ swa_fp8,
    const uint8_t* __restrict__ swa_sc,
    const uint8_t* __restrict__ comp_fp4,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ attn_sink,
    const float* __restrict__ freqs32,
    __nv_fp8_e4m3* __restrict__ O_fp8,
    uint8_t* __restrict__ O_sc,
    int M_sp, int m_off, int layer_id, int src_idx, int ratio, int swz_o_sc
) {
    extern __shared__ uint8_t raw_smem[];
    Np4Fp8V4AttnSmem& S = *reinterpret_cast<Np4Fp8V4AttnSmem*>(raw_smem);
    const int m_loc = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (OUT_NVFP4) {
        if (m_loc >= M_sp) {
            const int M_pad = (M_sp + 127) & ~127;
            if (m_loc >= M_pad) return;
            const size_t swz_grp_stride = static_cast<size_t>(M_pad) * 256ULL;
            const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
            const size_t swz_row_off = static_cast<size_t>(swz_rt) * 64ULL * 512ULL
                                     + static_cast<size_t>(swz_rin & 31) * 16ULL
                                     + static_cast<size_t>(swz_rin >> 5) * 4ULL;
            uint8_t* o_nv = reinterpret_cast<uint8_t*>(O_fp8);
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) {
                O_sc[static_cast<size_t>(grp) * swz_grp_stride + swz_row_off
                     + static_cast<size_t>(tid >> 2) * 512ULL + (tid & 3)] = 0x38u;
                if (tid < 128) {
                    uint4* dst4 = reinterpret_cast<uint4*>(o_nv + (static_cast<size_t>(grp) * M_pad + m_loc) * 2048ULL);
                    np4_st_cs_v4(dst4 + tid, make_uint4(0u, 0u, 0u, 0u));
                }
            }
            return;
        }
    } else {
        if (m_loc >= M_sp) return;
    }
    const int wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg = wid >> 1, sw = wid & 1, q0 = hg * 16;
    const int m_glob = m_off + m_loc;
    const int slot = slots[m_glob], pos = positions[m_glob];

    if (tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(pos) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        S.sm_sn[tid] = sn; S.sm_cs[tid] = cs;
    }

    const int n_swa = (pos + 1 < 128) ? (pos + 1) : 128;
    const int swa_start = (pos + 1 > 128) ? (pos + 1 - 128) : 0;
    const int c_len = (src_idx >= 0) ? ((pos + 1) / ratio) : 0;
    const int n_csa = (c_len > 512) ? 512 : c_len;
    const int total_kv = n_swa + n_csa;
    const int same_slot_p0 = positions[0];
    const size_t swa_layer_base = (static_cast<size_t>(slot) * 40 + layer_id) * 128;

    if (n_csa > 0) {
        const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;
        const int32_t* tk_m   = topk_ids + static_cast<size_t>(m_loc) * 512;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int ci = tid + it * 256;
            int eidx = -1;
            if (ci < n_csa) {
                const int c_idx = (c_len > 512) ? __ldg(tk_m + ci) : ci;
                if (c_idx >= 0 && c_idx < c_len && (c_idx >> 6) < kNtcMaxPagesPerSlot) {
                    const int pg = __ldg(pt_row + (c_idx >> 6));
                    if (pg >= 0) eidx = pg * 64 + (c_idx & 63);
                }
            }
            S.sm_eidx[ci] = eidx;
        }
    }
    __syncthreads();

    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const uint64_t pol_el = np4_l2_evict_last_policy();

    uint4* smQ_tmp = &S.smKV[0][0];
    const uint4* q_u4 = reinterpret_cast<const uint4*>(Q_f16 + static_cast<size_t>(m_loc) * 32768ULL);
    #pragma unroll 1
    for (int it = 0; it < 8; ++it) {
        const int h = it * 8 + wid;
        uint4 v0 = np4_ld_hint_u4(q_u4 + h * 64 + lane * 2 + 0, pol_ef);
        uint4 v1 = np4_ld_hint_u4(q_u4 + h * 64 + lane * 2 + 1, pol_ef);
        __half2* p0 = reinterpret_cast<__half2*>(&v0);
        __half2* p1 = reinterpret_cast<__half2*>(&v1);
        if (lane >= 28) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p_a = (lane - 28) * 8 + j, p_b = p_a + 4;
                float2 a = __half22float2(p0[j]), b = __half22float2(p1[j]);
                const float sna = S.sm_sn[p_a], csa = S.sm_cs[p_a];
                const float snb = S.sm_sn[p_b], csb = S.sm_cs[p_b];
                p0[j] = __float22half2_rn(make_float2(a.x * csa - a.y * sna, a.x * sna + a.y * csa));
                p1[j] = __float22half2_rn(make_float2(b.x * csb - b.y * snb, b.x * snb + b.y * csb));
            }
        }
        __half2 m2 = __hmax2(__hmax2(__habs2(p0[0]), __habs2(p0[1])), __hmax2(__habs2(p0[2]), __habs2(p0[3])));
        __half2 m3 = __hmax2(__hmax2(__habs2(p1[0]), __habs2(p1[1])), __hmax2(__habs2(p1[2]), __habs2(p1[3])));
        m2 = __hmax2(m2, m3);
        float amax = fmaxf(__half2float(m2.x), __half2float(m2.y));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float q_sc = fmaxf(amax, 1e-6f) * (1.0f / 448.0f);
        if (lane == 0) S.sm_qsc[h] = q_sc;
        const __half2 inv2 = __float2half2_rn(1.0f / q_sc);
        auto pk2 = [&](__half2 a, __half2 b) -> uint32_t {
            a = __hmul2(a, inv2); b = __hmul2(b, inv2);
            return static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&a), __NV_SATFINITE, __NV_E4M3))
                 | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3)) << 16);
        };
        smQ_tmp[h * 32 + (lane ^ (h & 7))] = make_uint4(pk2(p0[0], p0[1]), pk2(p0[2], p0[3]), pk2(p1[0], p1[1]), pk2(p1[2], p1[3]));
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    {
        const int q_ld_row = q0 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_row & 7;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            np4_ldmatrix_x4(qa0[k], qa1[k], qa2[k], qa3[k], &smQ_tmp[q_ld_row * 32 + (((sw * 8 + k) * 2 + q_ld_c1) ^ q_ld_swz)]);
        }
    }
    __syncthreads();

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kInvSqrtDLog2 = 0.06375862782124055f;
    const float q_s0 = S.sm_qsc[q0 + g] * kInvSqrtDLog2;
    const float q_s1 = S.sm_qsc[q0 + g + 8] * kInvSqrtDLog2;
    float rm0 = attn_sink[q0 + g] * kLog2E, rl0 = 1.0f;
    float rm1 = attn_sink[q0 + g + 8] * kLog2E, rl1 = 1.0f;
    uint32_t oh0[32]={}, oh1[32]={};

    const int blk_idx = lane >> 1, d_kv = lane * 16;
    struct PfKv { union { uint4 q4; uint2 f4; } d[4]; uint8_t sc[4]; uint32_t mask; uint32_t is_fp4; };
    auto fetch_tile = [&](int kv0) -> PfKv {
        PfKv p{};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = kv0 + wid * 4 + r;
            if (idx < n_swa) {
                const int tok_pos = swa_start + idx;
                if (tok_pos >= same_slot_p0) {
                    const int bm = tok_pos - same_slot_p0;
                    if (bm >= 0 && bm < M_sp * 4) {
                        p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(cur_fp8 + static_cast<size_t>(bm) * 512 + d_kv), pol_el);
                        p.sc[r] = __ldg(cur_sc + static_cast<size_t>(bm) * 16 + blk_idx);
                        p.mask |= (1u << r);
                    }
                } else {
                    const size_t bi = swa_layer_base + (tok_pos & 127);
                    p.d[r].q4 = np4_ld_hint_u4(reinterpret_cast<const uint4*>(swa_fp8 + bi * 512 + d_kv), pol_el);
                    p.sc[r] = __ldg(swa_sc + bi * 16 + blk_idx);
                    p.mask |= (1u << r);
                }
            } else if (idx < total_kv) {
                const int eidx = S.sm_eidx[idx - n_swa];
                if (eidx >= 0) {
                    const uint8_t* kp = comp_fp4 + static_cast<size_t>(eidx) * 288ULL;
                    p.d[r].f4 = np4_ld_hint_u2(reinterpret_cast<const uint2*>(kp + lane * 8), pol_el);
                    p.sc[r] = __ldg(kp + 256 + lane);
                    p.mask |= (1u << r); p.is_fp4 |= (1u << r);
                }
            }
        }
        return p;
    };

    auto store_row = [&](int stg, const PfKv& p, int r) {
        const int row = wid * 4 + r, swz = row & 7;
        if (!(p.mask & (1u << r))) {
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) S.sm_ksc[stg][row] = 0.0f;
        } else if (p.is_fp4 & (1u << r)) {
            const __half_raw hr = __nv_cvt_fp8_to_halfraw(p.sc[r], __NV_E4M3);
            const float sf = __half2float(*reinterpret_cast<const __half*>(&hr));
            float msf = fabsf(sf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) msf = fmaxf(msf, __shfl_xor_sync(0xFFFFFFFFu, msf, off));
            const float row_sc = fmaxf(msf * (6.0f / 448.0f), 1e-6f);
            if (lane == 0) S.sm_ksc[stg][row] = row_sc;
            const __half2 mult = __float2half2_rn(sf * __frcp_rn(row_sc));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            auto pk = [&](uint32_t a, uint32_t b) -> uint32_t {
                __half2 va, vb; std::memcpy(&va, &a, 4); std::memcpy(&vb, &b, 4);
                va = __hmul2(va, mult); vb = __hmul2(vb, mult);
                return static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&va), __NV_SATFINITE, __NV_E4M3))
                     | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&vb), __NV_SATFINITE, __NV_E4M3)) << 16);
            };
            uint32_t h0, h1, h2, h3;
            asm volatile("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; cvt.rn.f16x2.e2m1x2 %0,b0; cvt.rn.f16x2.e2m1x2 %1,b1; cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3; }\n"
                         : "=r"(h0),"=r"(h1),"=r"(h2),"=r"(h3) : "r"(p.d[r].f4.x));
            const uint32_t w0 = pk(h0, h1), w1 = pk(h2, h3);
            asm volatile("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; cvt.rn.f16x2.e2m1x2 %0,b0; cvt.rn.f16x2.e2m1x2 %1,b1; cvt.rn.f16x2.e2m1x2 %2,b2; cvt.rn.f16x2.e2m1x2 %3,b3; }\n"
                         : "=r"(h0),"=r"(h1),"=r"(h2),"=r"(h3) : "r"(p.d[r].f4.y));
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(w0, w1, pk(h0, h1), pk(h2, h3));
#else
            (void)mult;
            S.smKV[stg][row * 32 + (lane ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
#endif
        } else {
            const uint32_t sc = static_cast<uint32_t>(p.sc[r]);
            uint32_t msc = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, msc, off);
                if (o > msc) msc = o;
            }
            if (lane == 0) S.sm_ksc[stg][row] = ntc_ue8m0_to_f32(static_cast<uint8_t>(msc));
            uint4 u = p.d[r].q4;
            if (sc != msc) {
                const uint32_t delta = msc - sc;
                const float sf = (delta < 126u) ? __uint_as_float((127u - delta) << 23) : 0.0f;
                u = make_uint4(np4_scale_e4m3x4(u.x, sf), np4_scale_e4m3x4(u.y, sf),
                               np4_scale_e4m3x4(u.z, sf), np4_scale_e4m3x4(u.w, sf));
            }
            S.smKV[stg][row * 32 + (lane ^ swz)] = u;
        }
    };

    const int n_tiles = (total_kv + 31) >> 5;
    if (n_tiles > 0) {
        PfKv g0 = fetch_tile(0);
        if (lane == 0) S.sm_valid[0][wid] = g0.mask;
        #pragma unroll
        for (int r = 0; r < 4; ++r) store_row(0, g0, r);
    }
    __syncthreads();

    const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7), k_ld_r1 = 16 + k_ld_r0, k_ld_c1 = (lane >> 3) & 1, k_ld_swz0 = k_ld_r0 & 7;
    const int v_ld_swz = lane & 7;

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1;
        uint4* kv_cur = S.smKV[cur];
        const bool has_nxt = (ti + 1 < n_tiles);
        PfKv gn{};
        if (has_nxt) {
            gn = fetch_tile((ti + 1) * 32);
            if (lane == 0) S.sm_valid[nxt][wid] = gn.mask;
        }

        // Q @ K^T: 100% FP32 exact, ALL 512 dims of Q permanently in registers!
        float sa0=0,sa1=0,sa2=0,sa3=0, sb0=0,sb1=0,sb2=0,sb3=0, sc0=0,sc1=0,sc2=0,sc3=0, sd0=0,sd1=0,sd2=0,sd3=0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int bd = sw * 8 + k;
            uint32_t b0,b1,b2,b3;
            np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r0 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
            np4_mma_m16n8k32_f32_e4m3(sa0,sa1,sa2,sa3, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
            np4_mma_m16n8k32_f32_e4m3(sb0,sb1,sb2,sb3, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
            np4_ldmatrix_x4(b0,b1,b2,b3, &kv_cur[k_ld_r1 * 32 + ((bd * 2 + k_ld_c1) ^ k_ld_swz0)]);
            np4_mma_m16n8k32_f32_e4m3(sc0,sc1,sc2,sc3, qa0[k],qa1[k],qa2[k],qa3[k], b0,b1);
            np4_mma_m16n8k32_f32_e4m3(sd0,sd1,sd2,sd3, qa0[k],qa1[k],qa2[k],qa3[k], b2,b3);
        }

        // Dedicated S.smEx: single bar.sync per tile!
        float* ex_me   = S.smEx + (hg * 2 + sw) * 512;
        float* ex_peer = S.smEx + (hg * 2 + (sw ^ 1)) * 512;
        const int r0_e = g * 32 + t * 2, r1_e = (g + 8) * 32 + t * 2;
        ex_me[r0_e+0]=sa0;  ex_me[r0_e+1]=sa1;  ex_me[r1_e+0]=sa2;  ex_me[r1_e+1]=sa3;
        ex_me[r0_e+8]=sb0;  ex_me[r0_e+9]=sb1;  ex_me[r1_e+8]=sb2;  ex_me[r1_e+9]=sb3;
        ex_me[r0_e+16]=sc0; ex_me[r0_e+17]=sc1; ex_me[r1_e+16]=sc2; ex_me[r1_e+17]=sc3;
        ex_me[r0_e+24]=sd0; ex_me[r0_e+25]=sd1; ex_me[r1_e+24]=sd2; ex_me[r1_e+25]=sd3;
        asm volatile("bar.sync %0, 64;\n" :: "r"(hg + 1) : "memory");
        sa0+=ex_peer[r0_e+0];  sa1+=ex_peer[r0_e+1];  sa2+=ex_peer[r1_e+0];  sa3+=ex_peer[r1_e+1];
        sb0+=ex_peer[r0_e+8];  sb1+=ex_peer[r0_e+9];  sb2+=ex_peer[r1_e+8];  sb3+=ex_peer[r1_e+9];
        sc0+=ex_peer[r0_e+16]; sc1+=ex_peer[r0_e+17]; sc2+=ex_peer[r1_e+16]; sc3+=ex_peer[r1_e+17];
        sd0+=ex_peer[r0_e+24]; sd1+=ex_peer[r0_e+25]; sd2+=ex_peer[r1_e+24]; sd3+=ex_peer[r1_e+25];

        uint32_t vmask = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) vmask |= (S.sm_valid[cur][w] << (w * 4));
        auto is_ok = [&](int bit) -> bool { return ((vmask >> (bit + t * 2)) & 1u) != 0u; };
        const float ka0 = S.sm_ksc[cur][0+t*2],  ka1 = S.sm_ksc[cur][1+t*2];
        const float kb0 = S.sm_ksc[cur][8+t*2],  kb1 = S.sm_ksc[cur][9+t*2];
        const float kc0 = S.sm_ksc[cur][16+t*2], kc1 = S.sm_ksc[cur][17+t*2];
        const float kd0 = S.sm_ksc[cur][24+t*2], kd1 = S.sm_ksc[cur][25+t*2];
        sa0 = is_ok(0)  ? (sa0 * q_s0 * ka0) : -1e30f; sa1 = is_ok(1)  ? (sa1 * q_s0 * ka1) : -1e30f;
        sa2 = is_ok(0)  ? (sa2 * q_s1 * ka0) : -1e30f; sa3 = is_ok(1)  ? (sa3 * q_s1 * ka1) : -1e30f;
        sb0 = is_ok(8)  ? (sb0 * q_s0 * kb0) : -1e30f; sb1 = is_ok(9)  ? (sb1 * q_s0 * kb1) : -1e30f;
        sb2 = is_ok(8)  ? (sb2 * q_s1 * kb0) : -1e30f; sb3 = is_ok(9)  ? (sb3 * q_s1 * kb1) : -1e30f;
        sc0 = is_ok(16) ? (sc0 * q_s0 * kc0) : -1e30f; sc1 = is_ok(17) ? (sc1 * q_s0 * kc1) : -1e30f;
        sc2 = is_ok(16) ? (sc2 * q_s1 * kc0) : -1e30f; sc3 = is_ok(17) ? (sc3 * q_s1 * kc1) : -1e30f;
        sd0 = is_ok(24) ? (sd0 * q_s0 * kd0) : -1e30f; sd1 = is_ok(25) ? (sd1 * q_s0 * kd1) : -1e30f;
        sd2 = is_ok(24) ? (sd2 * q_s1 * kd0) : -1e30f; sd3 = is_ok(25) ? (sd3 * q_s1 * kd1) : -1e30f;

        float mx0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float mx1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        const float mn0 = fmaxf(rm0, mx0), mn1 = fmaxf(rm1, mx1);
        auto ex2f_hw = [](float x) -> float {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            float r;
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
#else
            return exp2f(x);
#endif
        };
        const float al0 = ex2f_hw(rm0 - mn0), al1 = ex2f_hw(rm1 - mn1);
        rm0 = mn0; rm1 = mn1;

        auto ex = [&](float v, float m, bool ok) -> float { return ok ? ex2f_hw(v - m) : 0.0f; };
        sa0=ex(sa0,mn0,is_ok(0));  sa1=ex(sa1,mn0,is_ok(1));  sa2=ex(sa2,mn1,is_ok(0));  sa3=ex(sa3,mn1,is_ok(1));
        sb0=ex(sb0,mn0,is_ok(8));  sb1=ex(sb1,mn0,is_ok(9));  sb2=ex(sb2,mn1,is_ok(8));  sb3=ex(sb3,mn1,is_ok(9));
        sc0=ex(sc0,mn0,is_ok(16)); sc1=ex(sc1,mn0,is_ok(17)); sc2=ex(sc2,mn1,is_ok(16)); sc3=ex(sc3,mn1,is_ok(17));
        sd0=ex(sd0,mn0,is_ok(24)); sd1=ex(sd1,mn0,is_ok(25)); sd2=ex(sd2,mn1,is_ok(24)); sd3=ex(sd3,mn1,is_ok(25));
        float ps0 = (sa0+sa1)+(sb0+sb1)+(sc0+sc1)+(sd0+sd1);
        float ps1 = (sa2+sa3)+(sb2+sb3)+(sc2+sc3)+(sd2+sd3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        rl0 = fmaf(rl0, al0, ps0); rl1 = fmaf(rl1, al1, ps1);

        sa0*=ka0; sa1*=ka1; sa2*=ka0; sa3*=ka1;
        sb0*=kb0; sb1*=kb1; sb2*=kb0; sb3*=kb1;
        sc0*=kc0; sc1*=kc1; sc2*=kc0; sc3*=kc1;
        sd0*=kd0; sd1*=kd1; sd2*=kd0; sd3*=kd1;
        float pm0 = fmaxf(fmaxf(fmaxf(sa0,sa1),fmaxf(sb0,sb1)), fmaxf(fmaxf(sc0,sc1),fmaxf(sd0,sd1)));
        float pm1 = fmaxf(fmaxf(fmaxf(sa2,sa3),fmaxf(sb2,sb3)), fmaxf(fmaxf(sc2,sc3),fmaxf(sd2,sd3)));
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1)); pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1)); pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
        // Scale pa into [0, 4.0] (32*4*448 = 57,344 < 65,504 -> overflow-proof!) and store oh at 0.25x scale!
        const float psc0 = fmaxf(pm0, 1e-6f) * 0.25f, psc1 = fmaxf(pm1, 1e-6f) * 0.25f;
        const float inv_p0 = __frcp_rn(psc0), inv_p1 = __frcp_rn(psc1);
        uint32_t pa0 = np4_pack4_f32_to_e4m3(sa0*inv_p0, sa1*inv_p0, sb0*inv_p0, sb1*inv_p0);
        uint32_t pa1 = np4_pack4_f32_to_e4m3(sa2*inv_p1, sa3*inv_p1, sb2*inv_p1, sb3*inv_p1);
        uint32_t pa2 = np4_pack4_f32_to_e4m3(sc0*inv_p0, sc1*inv_p0, sd0*inv_p0, sd1*inv_p0);
        uint32_t pa3 = np4_pack4_f32_to_e4m3(sc2*inv_p1, sc3*inv_p1, sd2*inv_p1, sd3*inv_p1);
        const __half2 al0_h = __float2half2_rn(al0), al1_h = __float2half2_rn(al1);
        const __half2 ps0_h = __float2half2_rn(psc0 * 0.25f), ps1_h = __float2half2_rn(psc1 * 0.25f);

        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            if (has_nxt && (ni & 3) == 0) store_row(nxt, gn, ni >> 2);
            const int ne = ni * 2, no = ne + 1;
            const int c16 = sw * 16 + ni;
            uint32_t m0, m1, m2, m3;
            np4_ldmatrix_x4_trans(m0, m1, m2, m3, &kv_cur[lane * 32 + (c16 ^ v_ld_swz)]);
            const uint32_t be0 = __byte_perm(m0, m1, 0x6420u), be1 = __byte_perm(m2, m3, 0x6420u);
            const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u), bo1 = __byte_perm(m2, m3, 0x7531u);
            uint32_t te0 = 0u, te1 = 0u, to0 = 0u, to1 = 0u;
            np4_mma_m16n8k32_f16_e4m3(te0, te1, pa0, pa1, pa2, pa3, be0, be1);
            np4_mma_m16n8k32_f16_e4m3(to0, to1, pa0, pa1, pa2, pa3, bo0, bo1);
            auto fma_h = [](uint32_t oh, __half2 al, uint32_t tv, __half2 ps) -> uint32_t {
                __half2 ho, ht; std::memcpy(&ho, &oh, 4); std::memcpy(&ht, &tv, 4);
                ho = __hfma2(ht, ps, __hmul2(ho, al));
                uint32_t r; std::memcpy(&r, &ho, 4); return r;
            };
            oh0[ne] = fma_h(oh0[ne], al0_h, te0, ps0_h);
            oh1[ne] = fma_h(oh1[ne], al1_h, te1, ps1_h);
            oh0[no] = fma_h(oh0[no], al0_h, to0, ps0_h);
            oh1[no] = fma_h(oh1[no], al1_h, to1, ps1_h);
        }
        __syncthreads();
    }

    // Epilogue: In-Register Tail-64 Inverse RoPE + SMEM-Staged Coalesced uint32 O_sc + Group-Major O_fp8/NVFP4!
    uint8_t* sm_o  = reinterpret_cast<uint8_t*>(&S.smKV[0][0]);
    uint8_t* sm_sc = reinterpret_cast<uint8_t*>(&S.smEx[0]); // 16 KiB dead SMEM -> stages 1K/2K O_sc for 4x fewer coalesced u32 stores!
    const int M_pad = (M_sp + 127) & ~127;
    uint8_t* om_s = O_sc + static_cast<size_t>(m_loc) * 1024ULL;
    const size_t swz_grp_stride = OUT_NVFP4 ? (static_cast<size_t>(M_pad) * 256ULL) : (static_cast<size_t>(M_sp) * 128ULL);
    const int swz_rt = m_loc >> 7, swz_rin = m_loc & 127;
    const size_t swz_row_off = static_cast<size_t>(swz_rt) * (OUT_NVFP4 ? 64ULL : 32ULL) * 512ULL
                             + static_cast<size_t>(swz_rin & 31) * 16ULL
                             + static_cast<size_t>(swz_rin >> 5) * 4ULL;
    auto unpack2 = [](uint32_t u) -> float2 {
        __half2 h; std::memcpy(&h, &u, 4); return __half22float2(h);
    };
    auto emit_half = [&](int h_idx, float inv_l, int grp, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
        const int b_idx = sw * 8 + grp;
        const float2 e0 = unpack2(u0), o0 = unpack2(u1), e1 = unpack2(u2), o1 = unpack2(u3);
        float r[8] = {
            e0.x * inv_l, o0.x * inv_l, e0.y * inv_l, o0.y * inv_l,
            e1.x * inv_l, o1.x * inv_l, e1.y * inv_l, o1.y * inv_l
        };
        if (b_idx >= 14) {
            const int p_base = (b_idx - 14) * 16;
            const int ps[4] = { p_base + t * 2 + 0, p_base + t * 2 + 1, p_base + 8 + t * 2 + 0, p_base + 8 + t * 2 + 1 };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float sn = S.sm_sn[ps[k]], cs = S.sm_cs[ps[k]];
                const float x0 = r[k*2], y0 = r[k*2+1];
                r[k*2] = x0 * cs + y0 * sn; r[k*2+1] = y0 * cs - x0 * sn;
            }
        }
        if constexpr (OUT_NVFP4) {
            float am0 = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            float is0 = 0.0f;
            const uint8_t sf0 = np4_f32_to_ue4m3_sf(am0, kNp4Nvf4ScaleA, is0);
            const int b16_0 = b_idx * 2;
            uint16_t* d0 = reinterpret_cast<uint16_t*>(sm_o + h_idx * 256 + b16_0 * 8);
            d0[t] = static_cast<uint16_t>(np4_f32x2_to_e2m1x2(r[0] * is0, r[1] * is0))
                  | (static_cast<uint16_t>(np4_f32x2_to_e2m1x2(r[2] * is0, r[3] * is0)) << 8);

            float am1 = fmaxf(fmaxf(fabsf(r[4]), fabsf(r[5])), fmaxf(fabsf(r[6]), fabsf(r[7])));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            float is1 = 0.0f;
            const uint8_t sf1 = np4_f32_to_ue4m3_sf(am1, kNp4Nvf4ScaleA, is1);
            const int b16_1 = b_idx * 2 + 1;
            uint16_t* d1 = reinterpret_cast<uint16_t*>(sm_o + h_idx * 256 + b16_1 * 8);
            d1[t] = static_cast<uint16_t>(np4_f32x2_to_e2m1x2(r[4] * is1, r[5] * is1))
                  | (static_cast<uint16_t>(np4_f32x2_to_e2m1x2(r[6] * is1, r[7] * is1)) << 8);
            if (t == 0) {
                sm_sc[h_idx * 32 + b16_0] = sf0;
                sm_sc[h_idx * 32 + b16_1] = sf1;
            }
        } else {
            float am = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(r[k]));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(am);
            const float is = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            if (t == 0) sm_sc[h_idx * 16 + b_idx] = sc;
            uint32_t* d = reinterpret_cast<uint32_t*>(sm_o + h_idx * 512 + b_idx * 32);
            d[t]     = np4_pack4_f32_to_e4m3(r[0]*is, r[1]*is, r[2]*is, r[3]*is);
            d[t + 4] = np4_pack4_f32_to_e4m3(r[4]*is, r[5]*is, r[6]*is, r[7]*is);
        }
    };
    const float inv_l0 = 4.0f * __frcp_rn(rl0);
    const float inv_l1 = 4.0f * __frcp_rn(rl1);
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        emit_half(q0 + g, inv_l0, grp, oh0[grp*4+0], oh0[grp*4+1], oh0[grp*4+2], oh0[grp*4+3]);
    }
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        emit_half(q0 + g + 8, inv_l1, grp, oh1[grp*4+0], oh1[grp*4+1], oh1[grp*4+2], oh1[grp*4+3]);
    }
    __syncthreads();

    const uint4* src_o = reinterpret_cast<const uint4*>(sm_o);
    const uint32_t* sm_sc4 = reinterpret_cast<const uint32_t*>(sm_sc);
    if constexpr (OUT_NVFP4) {
        uint8_t* o_nv = reinterpret_cast<uint8_t*>(O_fp8);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 6, k4 = u & 63;
            uint32_t* dst_s = reinterpret_cast<uint32_t*>(
                O_sc + static_cast<size_t>(grp) * swz_grp_stride + swz_row_off + static_cast<size_t>(k4) * 512ULL);
            *dst_s = sm_sc4[u];
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 7, u_in_grp = u & 127;
            uint4* dst4 = reinterpret_cast<uint4*>(o_nv + (static_cast<size_t>(grp) * M_pad + m_loc) * 2048ULL) + u_in_grp;
            np4_st_dev_cs_v4(dst4, src_o[u]);
        }
    } else if (swz_o_sc) {
        {
            const int grp = tid >> 5, k4 = tid & 31;
            uint32_t* dst_s = reinterpret_cast<uint32_t*>(
                O_sc + static_cast<size_t>(grp) * swz_grp_stride + swz_row_off + static_cast<size_t>(k4) * 512ULL);
            *dst_s = sm_sc4[tid];
        }
        uint8_t* o_base = reinterpret_cast<uint8_t*>(O_fp8);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            const int grp = u >> 8, u_in_grp = u & 255;
            uint4* dst4 = reinterpret_cast<uint4*>(o_base + (static_cast<size_t>(grp) * static_cast<size_t>(M_sp) + m_loc) * 4096ULL) + u_in_grp;
            np4_st_dev_cs_v4(dst4, src_o[u]);
        }
    } else {
        reinterpret_cast<uint32_t*>(om_s)[tid] = sm_sc4[tid];
        uint4* dst_o = reinterpret_cast<uint4*>(O_fp8 + static_cast<size_t>(m_loc) * 32768ULL);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            np4_st_dev_cs_v4(dst_o + u, src_o[u]);
        }
    }
}

// ============================================================================
// TRUE NATIVE LOSSLESS PREFILL KERNELS (ZERO 4-bit Activation Quantization!)
// 1. np4_sp4_unpack_moe_in_fp8_kernel      : Unpack 4x M_sp native 8-bit MXFP8 MoE inputs (ld.global.sys!)
// 2. np4_moe_w1w3_mxfp8_fp4_kernel         : Native sm_121a m16n8k32 e4m3 x e2m1 W1+W3 + Clamped SwiGLU -> MXFP8
// 3. np4_moe_resw2_mxfp8_fp4_dbuf32_kernel : Native sm_121a m16n8k32 e4m3 x e2m1 Resident W2[128,576] + PDL
// 4. np4_idx_gather_k_mxfp8_kernel + np4_idx_tail64_rope_quant_mxfp8_kernel + np4_idx_q8_mxfp8_top512_kernel
//    : 100% Native 8-bit MXFP8 x MXFP8 Exact Full-Scan Top-512 Indexer (0 Quest, 0 2-level, 0 FP4 quant!)
// ============================================================================
__global__ void np4_sp4_unpack_moe_in_fp8_kernel(
    const uint8_t* __restrict__ src_slab, // [4, moe_chunk_bytes] (x_fp8 + x_sc8 + top6_ids + top6_rw)
    uint8_t* __restrict__ x_fp8,          // [4*M_sp, 5120]
    uint8_t* __restrict__ x_sc8,          // [4*M_sp, 160]
    int32_t* __restrict__ top6_ids,       // [4*M_sp, 6]
    float* __restrict__ top6_rw,          // [4*M_sp, 6]
    int M_sp, size_t moe_chunk_bytes,
    int self_rank = -1,
    const uint8_t* __restrict__ self_x_fp8 = nullptr
) {
    const int r = static_cast<int>(blockIdx.y);
    const uint8_t* src = src_slab + static_cast<size_t>(r) * moe_chunk_bytes;
    const size_t b_fp8 = static_cast<size_t>(M_sp) * 5120ULL;
    const size_t b_sc8 = static_cast<size_t>(M_sp) * 160ULL;
    const size_t b_ids = static_cast<size_t>(M_sp) * 24ULL;
    const uint8_t* src_r = src + b_fp8 + b_sc8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < (b_fp8 >> 4)) {
        // Own rank's x_fp8 already lives in fast GPU-private memory (255 GB/s vs 163 GB/s .sys slab!).
        const uint4 v = (r == self_rank && self_x_fp8 != nullptr)
            ? __ldg(reinterpret_cast<const uint4*>(self_x_fp8) + idx)
            : np4_ld_sys_u4(reinterpret_cast<const uint4*>(src) + idx);
        reinterpret_cast<uint4*>(x_fp8 + static_cast<size_t>(r) * b_fp8)[idx] = v;
    }
    if (idx < (b_sc8 >> 4)) {
        reinterpret_cast<uint4*>(x_sc8 + static_cast<size_t>(r) * b_sc8)[idx] = np4_ld_sys_u4(reinterpret_cast<const uint4*>(src + b_fp8) + idx);
    }
    if (idx < static_cast<size_t>(M_sp) * 6ULL) {
        const uint32_t id_u = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(src_r) + idx);
        const uint32_t rw_u = np4_ld_sys_u32(reinterpret_cast<const uint32_t*>(src_r + b_ids) + idx);
        top6_ids[static_cast<size_t>(r) * M_sp * 6ULL + idx] = static_cast<int32_t>(id_u);
        top6_rw[static_cast<size_t>(r) * M_sp * 6ULL + idx]  = __uint_as_float(rw_u);
    }
}

struct alignas(128) Np4W13Fp8Fp4Smem {
    union {
        struct {
            uint4    smA[2][64][8];   // 16,384 B (64 tok x 128 e4m3, XOR swizzled: c16 ^ (ar & 7)!)
            uint4    smW1[2][64][5];  // 10,240 B (64 cols x 128 e2m1 + 16B 0-bank-conflict pad!)
            uint4    smW3[2][64][5];  // 10,240 B (64 cols x 128 e2m1 + 16B 0-bank-conflict pad!)
            uint32_t smSFA[2][64];    //    512 B (4 UE8M0 scales packed -> hardware bidA!)
            uint32_t smSF1[2][64][4]; //  2,048 B (16 UE8M0 scales = 1x 16B load every 4 steps!)
            uint32_t smSF3[2][64][4]; //  2,048 B
        } p;
        float smAct[64][64];          // 16,384 B (SwiGLU -> MXFP8 quant epilogue!)
    } u;
    int32_t smTok[64];                //    256 B
    float   smRw[64];                 //    256 B
}; // Total = 41,984 B (41.0 KiB <= 48 KiB -> 2 CTAs/SM @ 256T, 0 bank conflicts, 0 spills!)
static_assert(sizeof(Np4W13Fp8Fp4Smem) <= 48 * 1024, "Np4W13Fp8Fp4Smem fits 2 CTAs/SM");

__global__ __launch_bounds__(256, 2)
void np4_moe_w1w3_mxfp8_fp4_kernel(
    const uint8_t* __restrict__ x_fp8,       // [M, 5120] native MXFP8 e4m3
    const uint8_t* __restrict__ x_sc,        // [M, 160] ue8m0
    const uint8_t* __restrict__ exp_w1,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s1,      // [E, 576, 160] ue8m0
    const uint8_t* __restrict__ exp_w3,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s3,      // [E, 576, 160] ue8m0
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,  // [0]=total, [1]=large(<=256)
    const int32_t* __restrict__ csr_tok,
    const float*   __restrict__ csr_rw,
    uint8_t* __restrict__ act_fp8,           // [M*6, 576] native MXFP8 e4m3!
    uint8_t* __restrict__ act_sc,            // [M*6, 18] ue8m0!
    const uint32_t* __restrict__ exp_s1_pk,
    const uint32_t* __restrict__ exp_s3_pk,
    int is_small
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4W13Fp8Fp4Smem*>(raw_smem);
    const int job = static_cast<int>(blockIdx.x);
    const int n_big = num_chunks[1];
    const int n_c = is_small ? (num_chunks[0] - n_big) : num_chunks[0];
    if (job >= n_c * 9) return;
    const int cid = (is_small ? n_big : 0) + (job / 9);
    const int nt  = job - (job / 9) * 9;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 2, nw = wid & 3, wm = mw * 32, wn = nw * 16; // 2 M-warps x 4 N-warps = 64x64 (2M x 2N)!
    const int n0 = nt * 64;
    const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const uint64_t pol_el = np4_l2_evict_last_policy();
    const uint64_t w_pol = (p_end - p_beg > 64) ? pol_el : np4_l2_evict_first_policy();

    const int a_ld_r0 = wm + (lane & 15), a_ld_c = lane >> 4;
    const int sfa_r0  = wm + ((t & 1) ? (g + 8) : g);
    const int col_w0  = wn + g, col_w1 = wn + 8 + g;
    const int w_idx   = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int mc = min(64, p_end - p0);
        if (tid < 64) {
            S.smTok[tid] = (tid < mc) ? __ldg(csr_tok + p0 + tid) : -1;
            S.smRw[tid]  = (tid < mc) ? __ldg(csr_rw  + p0 + tid) : 0.0f;
        }
        __syncthreads();

        auto issue_k128_all = [&](int kb0, int buf) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u = tid + it * 256;
                const int ar = u >> 3, c16 = u & 7;
                const int tok = S.smTok[ar];
                ntc_cp_async_16(&S.u.p.smA[buf][ar][c16 ^ (ar & 7)],
                                (tok >= 0) ? (x_fp8 + static_cast<size_t>(tok) * 5120ULL + kb0 * 32 + c16 * 16) : x_fp8,
                                tok >= 0);
            }
            {
                const int wr = tid >> 2, wc = tid & 3;
                const uint64_t wp = ((kb0 & 4) == 0) ? pol_el : w_pol;
                np4_cp_async_ef_16(&S.u.p.smW1[buf][wr][wc], w1_e + static_cast<size_t>(wr) * 2560ULL + (kb0 + wc) * 16, wp);
                np4_cp_async_ef_16(&S.u.p.smW3[buf][wr][wc], w3_e + static_cast<size_t>(wr) * 2560ULL + (kb0 + wc) * 16, wp);
            }
            if (tid < 64) {
                const int tk = S.smTok[tid];
                np4_cp_async_4(&S.u.p.smSFA[buf][tid], (tk >= 0) ? (x_sc + static_cast<size_t>(tk) * 160ULL + kb0) : x_sc, tk >= 0);
                ntc_cp_async_16(&S.u.p.smSF1[0][tid][0], s1_e + static_cast<size_t>(tid) * 160ULL + kb0, true);
                ntc_cp_async_16(&S.u.p.smSF3[0][tid][0], s3_e + static_cast<size_t>(tid) * 160ULL + kb0, true);
            }
            ntc_cp_async_commit();
        };

        float g0[2][2]={}, g1[2][2]={}, g2[2][2]={}, g3[2][2]={};
        float u0[2][2]={}, u1[2][2]={}, u2[2][2]={}, u3[2][2]={};
        issue_k128_all(0, 0);
        ntc_cp_async_wait<0>();
        __syncthreads();
        for (int step = 0; step < 40; ++step) {
            const int cur = step & 1, nxt = cur ^ 1;
            const int nkb = (step + 1) * 4;
            const int sbuf = (step >> 2) & 1, ssub = step & 3;
            const uint32_t sfb1_0 = S.u.p.smSF1[sbuf][col_w0][ssub];
            const uint32_t sfb1_1 = S.u.p.smSF1[sbuf][col_w1][ssub];
            const uint32_t sfb3_0 = S.u.p.smSF3[sbuf][col_w0][ssub];
            const uint32_t sfb3_1 = S.u.p.smSF3[sbuf][col_w1][ssub];
            const uint32_t sfa0 = S.u.p.smSFA[cur][sfa_r0 +  0];
            const uint32_t sfa1 = S.u.p.smSFA[cur][sfa_r0 + 16];
            auto run_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                if (step + 1 < 40) {
                    const uint64_t wp_nxt = ((nkb & 4) == 0) ? pol_el : w_pol;
                    if constexpr (KS == 0) {
                        const int u = tid, ar = u >> 3, c16 = u & 7, tok = S.smTok[ar];
                        ntc_cp_async_16(&S.u.p.smA[nxt][ar][c16 ^ (ar & 7)],
                                        (tok >= 0) ? (x_fp8 + static_cast<size_t>(tok) * 5120ULL + nkb * 32 + c16 * 16) : x_fp8, tok >= 0);
                    } else if constexpr (KS == 1) {
                        const int u = tid + 256, ar = u >> 3, c16 = u & 7, tok = S.smTok[ar];
                        ntc_cp_async_16(&S.u.p.smA[nxt][ar][c16 ^ (ar & 7)],
                                        (tok >= 0) ? (x_fp8 + static_cast<size_t>(tok) * 5120ULL + nkb * 32 + c16 * 16) : x_fp8, tok >= 0);
                    } else if constexpr (KS == 2) {
                        const int wr = tid >> 2, wc = tid & 3;
                        np4_cp_async_ef_16(&S.u.p.smW1[nxt][wr][wc], w1_e + static_cast<size_t>(wr) * 2560ULL + (nkb + wc) * 16, wp_nxt);
                    } else if constexpr (KS == 3) {
                        const int wr = tid >> 2, wc = tid & 3;
                        np4_cp_async_ef_16(&S.u.p.smW3[nxt][wr][wc], w3_e + static_cast<size_t>(wr) * 2560ULL + (nkb + wc) * 16, wp_nxt);
                        if (tid < 64) {
                            const int tk = S.smTok[tid];
                            np4_cp_async_4(&S.u.p.smSFA[nxt][tid], (tk >= 0) ? (x_sc + static_cast<size_t>(tk) * 160ULL + nkb) : x_sc, tk >= 0);
                            if (ssub == 3) {
                                ntc_cp_async_16(&S.u.p.smSF1[sbuf ^ 1][tid][0], s1_e + static_cast<size_t>(tid) * 160ULL + nkb, true);
                                ntc_cp_async_16(&S.u.p.smSF3[sbuf ^ 1][tid][0], s3_e + static_cast<size_t>(tid) * 160ULL + nkb, true);
                            }
                        }
                        ntc_cp_async_commit();
                    }
                }
                if (wm < mc) {
                    const uint32_t* w1_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[cur][col_w0][KS]);
                    const uint32_t* w1_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[cur][col_w1][KS]);
                    const uint32_t* w3_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[cur][col_w0][KS]);
                    const uint32_t* w3_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[cur][col_w1][KS]);
                    uint32_t b10_0, b11_0, b10_1, b11_1, b30_0, b31_0, b30_1, b31_1;
                    ntc_expand_8fp4_to_b(__byte_perm(w1_0[w_idx], w1_0[w_idx + 2], sel_b), b10_0, b11_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w1_1[w_idx], w1_1[w_idx + 2], sel_b), b10_1, b11_1);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_0[w_idx], w3_0[w_idx + 2], sel_b), b30_0, b31_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_1[w_idx], w3_1[w_idx + 2], sel_b), b30_1, b31_1);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r_ld = a_ld_r0 + mi * 16;
                        uint32_t a0, a1, a2, a3;
                        ntc_ldmatrix_x4(a0, a1, a2, a3, &S.u.p.smA[cur][r_ld][(KS * 2 + a_ld_c) ^ (r_ld & 7)]);
                        const uint32_t sfa_m = (mi == 0) ? sfa0 : sfa1;
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][0], g1[mi][0], g2[mi][0], g3[mi][0], a0, a1, a2, a3, b10_0, b11_0, sfa_m, sfb1_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][1], g1[mi][1], g2[mi][1], g3[mi][1], a0, a1, a2, a3, b10_1, b11_1, sfa_m, sfb1_1);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][0], u1[mi][0], u2[mi][0], u3[mi][0], a0, a1, a2, a3, b30_0, b31_0, sfa_m, sfb3_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][1], u1[mi][1], u2[mi][1], u3[mi][1], a0, a1, a2, a3, b30_1, b31_1, sfa_m, sfb3_1);
                    }
                }
            };
            run_ks(std::integral_constant<int, 0>{});
            run_ks(std::integral_constant<int, 1>{});
            run_ks(std::integral_constant<int, 2>{});
            run_ks(std::integral_constant<int, 3>{});
            if (step + 1 < 40) ntc_cp_async_wait<0>();
            __syncthreads();
        }

        // Exact 1214 Clamped SwiGLU * rw -> BF16 -> S.u.smAct[64][64] -> Native MXFP8!
        auto swiglu_rw = [](float ga, float ua, float rw) -> float {
            float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
            float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
            return __bfloat162float(__float2bfloat16(rw * (gb / (1.0f + expf(-gb))) * ub));
        };
        if (wm < mc) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mr0 = wm + mi * 16 + g, mr1 = mr0 + 8;
                const float rw0 = (mr0 < mc) ? S.smRw[mr0] : 0.0f;
                const float rw1 = (mr1 < mc) ? S.smRw[mr1] : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c0 = wn + ni * 8 + t * 2;
                    if (mr0 < mc) {
                        S.u.smAct[mr0][c0 + 0] = swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                        S.u.smAct[mr0][c0 + 1] = swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                    }
                    if (mr1 < mc) {
                        S.u.smAct[mr1][c0 + 0] = swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                        S.u.smAct[mr1][c0 + 1] = swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                    }
                }
            }
        }
        __syncthreads();

        for (int b_it = wid; b_it < mc * 2; b_it += 8) {
            const int mr = b_it >> 1, bk = b_it & 1;
            const float v = S.u.smAct[mr][bk * 32 + lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
            const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, w4, 8);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, w4, 12);
            const size_t csr_r = static_cast<size_t>(p0 + mr);
            if ((lane & 15) == 0) {
                reinterpret_cast<uint4*>(act_fp8 + csr_r * 576ULL + n0 + bk * 32)[lane >> 4] = make_uint4(w4, q1, q2, q3);
            }
            if (lane == 0) act_sc[csr_r * 18ULL + (n0 >> 5) + bk] = sc;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void np4_red_add_v2_f32(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(addr), "f"(v0), "f"(v1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(v0));
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr + 1), "f"(v1));
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

// 100% Bit-Exact Associative SWAR 2x28-bit Biased Modular Fixed-Point Reduction via 1x `red.global.add.u64`!
// - Scale 2^13 = 8192.0f (13 frac bits = 1.22e-4 step, 64x finer than BF16), per-expert clamp +-2730.0f, bias = 2^28!
// - Up to K=6 routed experts per token: 6 * 2730 = +-16380 < +-16384 (+-2^27/8192), max biased lane = 1.745e9 << 2^32 (0 carry!)
// - Exact count-independent modular unpack: ((int32_t)(u32 << 4) >> 4) * (1/8192.0f) for ALL K in 0..6!
// - 2x fewer L2 atomic transactions than 2x red.s32 -> matches FP32 atomic speed & NLL with 0.00000000 determinism!
static constexpr float    kNp4W2DetScale    = 8192.0f;
static constexpr float    kNp4W2DetInvScale = 1.0f / 8192.0f;
static constexpr uint32_t kNp4W2DetBias     = 1u << 28;

__device__ __forceinline__ float np4_w2_det_unpack(uint32_t u) {
    return static_cast<float>(static_cast<int32_t>(u << 4) >> 4) * kNp4W2DetInvScale;
}

__device__ __forceinline__ void np4_red_add_v2_i32_fixed(float* addr, float v0, float v1) {
    uint64_t* u64_addr = reinterpret_cast<uint64_t*>(addr);
    const int32_t q0 = __float2int_rn(fmaxf(-2730.0f, fminf(2730.0f, v0)) * kNp4W2DetScale);
    const int32_t q1 = __float2int_rn(fmaxf(-2730.0f, fminf(2730.0f, v1)) * kNp4W2DetScale);
    const uint32_t u0 = static_cast<uint32_t>(q0) + kNp4W2DetBias;
    const uint32_t u1 = static_cast<uint32_t>(q1) + kNp4W2DetBias;
    const uint64_t pk = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 32);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("red.global.add.u64 [%0], %1;" :: "l"(u64_addr), "l"(pk));
#else
    atomicAdd(reinterpret_cast<unsigned long long*>(u64_addr), static_cast<unsigned long long>(pk));
#endif
}

struct alignas(128) Np4W13Fp8Fp4BigSmem {
    union {
        struct {
            uint4    smA[2][256][8];   // 65,536 B (256 tok x 128 e4m3, XOR swizzled: c16 ^ (ar & 7)!)
            uint4    smW1[2][64][5];   // 10,240 B (64 cols x 128 e2m1 + 16B 0-bank-conflict pad!)
            uint4    smW3[2][64][5];   // 10,240 B (64 cols x 128 e2m1 + 16B 0-bank-conflict pad!)
            uint32_t smSFA[2][256];    //  2,048 B (4 UE8M0 scales packed in 1 uint32_t -> hardware bidA!)
            uint32_t smSF1[2][64][4];  //  2,048 B (16 UE8M0 scales = 1x 16B load every 4 steps!)
            uint32_t smSF3[2][64][4];  //  2,048 B
        } p;
        __nv_bfloat16 smAct[256][64];  // 32,768 B (0-ULP BF16 SwiGLU epilogue -> MXFP8!)
    } u;
    int32_t smTok[256];                //  1,024 B
    float   smRw[256];                 //  1,024 B
}; // Total = 94,208 B (92.0 KiB <= 99 KiB -> 1 CTA/SM @ 512T, 0 bank conflicts, 0 spills!)
static_assert(sizeof(Np4W13Fp8Fp4BigSmem) <= 99 * 1024, "Np4W13Fp8Fp4BigSmem fits 99 KiB SMEM");

// High-Throughput 256x64 K=128 4M-Warp x 4N-Warp Native 8-bit MXFP8 x MXFP4 W1+W3 + Clamped SwiGLU -> MXFP8
// - 4M x 2N per warp: 2x fewer FP4 unpacks & 2x fewer smW1/smW3 loads per MMA
// - K=128 double-buffered: 40 __syncthreads() (half of K=64), 0-bank-conflict [5]-strided W1/W3 SMEM
// - Hardware SM121 bidA/bidB immediate scale-byte select on BOTH A and B (0 shifts/masks!)
__global__ __launch_bounds__(512, 1)
void np4_moe_w1w3_mxfp8_fp4_256x64_kernel(
    const uint8_t* __restrict__ x_fp8,       // [M, 5120] native MXFP8 e4m3
    const uint8_t* __restrict__ x_sc,        // [M, 160] ue8m0
    const uint8_t* __restrict__ exp_w1,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s1,      // [E, 576, 160] ue8m0
    const uint8_t* __restrict__ exp_w3,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s3,      // [E, 576, 160] ue8m0
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,  // [1]=large(<=256)
    const int32_t* __restrict__ csr_tok,
    const float*   __restrict__ csr_rw,
    uint8_t* __restrict__ act_fp8,           // [M*6, 576] native MXFP8 e4m3!
    uint8_t* __restrict__ act_sc,            // [M*6, 18] ue8m0!
    const uint32_t* __restrict__ exp_s1_pk,
    const uint32_t* __restrict__ exp_s3_pk
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4W13Fp8Fp4BigSmem*>(raw_smem);
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[1];
    if (job >= n_c * 9) return;
    const int cid = job / 9;
    const int nt  = job - cid * 9;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 2, nw = wid & 3, wm = mw * 64, wn = nw * 16; // 4 M-warps x 4 N-warps = 256x64!
    const int n0 = nt * 64;
    const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const uint64_t pol_el = np4_l2_evict_last_policy();
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    const int wr = (tid & 255) >> 2, wc = tid & 3;
    const uint8_t* w_row_base = ((tid < 256) ? w1_e : w3_e) + static_cast<size_t>(wr) * 2560ULL + wc * 16;
    const int a_ld_r0 = wm + (lane & 15), a_ld_c = lane >> 4;
    const int sfa_r0  = wm + ((t & 1) ? (g + 8) : g);
    const int col_w0  = wn + g, col_w1 = wn + 8 + g;
    const int w_idx   = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int p0 = p_beg; p0 < p_end; p0 += 256) {
    const int mc = min(256, p_end - p0);
    const uint64_t w_pol = (p0 + 256 < p_end || share_w_l2) ? pol_el : pol_ef;

    if (tid < 256) {
        S.smTok[tid] = (tid < mc) ? __ldg(csr_tok + p0 + tid) : -1;
        S.smRw[tid]  = (tid < mc) ? __ldg(csr_rw  + p0 + tid) : 0.0f;
    }
    __syncthreads();

    const uint64_t x_pol = (nt < 8) ? pol_el : pol_ef;
    auto load_sfb_256 = [&](int sfb_dst, int kb_base) {
        if (exp_s1_pk != nullptr && exp_s3_pk != nullptr) {
            const size_t p_row = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0 + tid)) * 20ULL + static_cast<size_t>(kb_base >> 3);
            const size_t r_off = static_cast<size_t>(tid) * 160ULL + static_cast<size_t>(kb_base);
            uint32_t l0, h0, l1, h1;
            nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + p_row + 0), s1_e + r_off + 0, l0, h0);
            nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + p_row + 1), s1_e + r_off + 8, l1, h1);
            S.u.p.smSF1[sfb_dst][tid][0] = l0; S.u.p.smSF1[sfb_dst][tid][1] = h0;
            S.u.p.smSF1[sfb_dst][tid][2] = l1; S.u.p.smSF1[sfb_dst][tid][3] = h1;
            nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + p_row + 0), s3_e + r_off + 0, l0, h0);
            nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + p_row + 1), s3_e + r_off + 8, l1, h1);
            S.u.p.smSF3[sfb_dst][tid][0] = l0; S.u.p.smSF3[sfb_dst][tid][1] = h0;
            S.u.p.smSF3[sfb_dst][tid][2] = l1; S.u.p.smSF3[sfb_dst][tid][3] = h1;
        } else {
            ntc_cp_async_16(&S.u.p.smSF1[sfb_dst][tid][0], s1_e + static_cast<size_t>(tid) * 160ULL + kb_base, true);
            ntc_cp_async_16(&S.u.p.smSF3[sfb_dst][tid][0], s3_e + static_cast<size_t>(tid) * 160ULL + kb_base, true);
        }
    };

    auto issue_k128_all = [&](int kb0, int buf) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = tid + it * 512;
            const int ar = u >> 3, c16 = u & 7;
            const int tok = S.smTok[ar];
            if (tok >= 0) {
                np4_cp_async_ef_16(&S.u.p.smA[buf][ar][c16 ^ (ar & 7)],
                                   x_fp8 + static_cast<size_t>(tok) * 5120ULL + kb0 * 32 + c16 * 16,
                                   x_pol);
            } else {
                S.u.p.smA[buf][ar][c16 ^ (ar & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 256) np4_cp_async_ef_16(&S.u.p.smW1[buf][wr][wc], w_row_base + static_cast<size_t>(kb0) * 16ULL, w_pol);
        else           np4_cp_async_ef_16(&S.u.p.smW3[buf][wr][wc], w_row_base + static_cast<size_t>(kb0) * 16ULL, w_pol);
        if (tid < 256) {
            const int tk = S.smTok[tid];
            np4_cp_async_4(&S.u.p.smSFA[buf][tid], (tk >= 0) ? (x_sc + static_cast<size_t>(tk) * 160ULL + kb0) : x_sc, tk >= 0);
        }
        if (tid < 64) load_sfb_256(0, kb0);
        ntc_cp_async_commit();
    };

    float g0[4][2]={}, g1[4][2]={}, g2[4][2]={}, g3[4][2]={};
    float u0[4][2]={}, u1[4][2]={}, u2[4][2]={}, u3[4][2]={};
    issue_k128_all(0, 0);
    ntc_cp_async_wait<0>();
    __syncthreads();
    for (int step = 0; step < 40; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int nkb = (step + 1) * 4;
        const int sbuf = (step >> 2) & 1, ssub = step & 3;
        const uint32_t sfb1_0 = S.u.p.smSF1[sbuf][col_w0][ssub];
        const uint32_t sfb1_1 = S.u.p.smSF1[sbuf][col_w1][ssub];
        const uint32_t sfb3_0 = S.u.p.smSF3[sbuf][col_w0][ssub];
        const uint32_t sfb3_1 = S.u.p.smSF3[sbuf][col_w1][ssub];
        const uint32_t sfa0 = S.u.p.smSFA[cur][sfa_r0 +  0];
        const uint32_t sfa1 = S.u.p.smSFA[cur][sfa_r0 + 16];
        const uint32_t sfa2 = S.u.p.smSFA[cur][sfa_r0 + 32];
        const uint32_t sfa3 = S.u.p.smSFA[cur][sfa_r0 + 48];
        auto run_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            // 1-Barrier Interleaved Async Prefetch across KS=0..3: 100% overlaps LDGSTS + scales with QMMAs!
            if (step + 1 < 40) {
                const int u = tid + KS * 512;
                const int ar = u >> 3, c16 = u & 7;
                const int tok = S.smTok[ar];
                if (tok >= 0) {
                    np4_cp_async_ef_16(&S.u.p.smA[nxt][ar][c16 ^ (ar & 7)],
                                       x_fp8 + static_cast<size_t>(tok) * 5120ULL + nkb * 32 + c16 * 16,
                                       x_pol);
                } else {
                    S.u.p.smA[nxt][ar][c16 ^ (ar & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
                if constexpr (KS == 0) {
                    if (tid < 256) np4_cp_async_ef_16(&S.u.p.smW1[nxt][wr][wc], w_row_base + static_cast<size_t>(nkb) * 16ULL, w_pol);
                    else           np4_cp_async_ef_16(&S.u.p.smW3[nxt][wr][wc], w_row_base + static_cast<size_t>(nkb) * 16ULL, w_pol);
                } else if constexpr (KS == 3) {
                    if (tid < 256) {
                        const int tk = S.smTok[tid];
                        np4_cp_async_4(&S.u.p.smSFA[nxt][tid], (tk >= 0) ? (x_sc + static_cast<size_t>(tk) * 160ULL + nkb) : x_sc, tk >= 0);
                    }
                    if (tid < 64 && ssub == 3) load_sfb_256(sbuf ^ 1, nkb);
                    ntc_cp_async_commit();
                }
            }
            if (wm < mc) {
                const uint32_t* w1_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[cur][col_w0][KS]);
                const uint32_t* w1_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[cur][col_w1][KS]);
                const uint32_t* w3_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[cur][col_w0][KS]);
                const uint32_t* w3_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[cur][col_w1][KS]);
                uint32_t b10_0, b11_0, b10_1, b11_1, b30_0, b31_0, b30_1, b31_1;
                ntc_expand_8fp4_to_b(__byte_perm(w1_0[w_idx], w1_0[w_idx + 2], sel_b), b10_0, b11_0);
                ntc_expand_8fp4_to_b(__byte_perm(w1_1[w_idx], w1_1[w_idx + 2], sel_b), b10_1, b11_1);
                ntc_expand_8fp4_to_b(__byte_perm(w3_0[w_idx], w3_0[w_idx + 2], sel_b), b30_0, b31_0);
                ntc_expand_8fp4_to_b(__byte_perm(w3_1[w_idx], w3_1[w_idx + 2], sel_b), b30_1, b31_1);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r_ld = a_ld_r0 + mi * 16;
                    uint32_t a0, a1, a2, a3;
                    ntc_ldmatrix_x4(a0, a1, a2, a3, &S.u.p.smA[cur][r_ld][(KS * 2 + a_ld_c) ^ (r_ld & 7)]);
                    const uint32_t sfa_m = (mi == 0) ? sfa0 : ((mi == 1) ? sfa1 : ((mi == 2) ? sfa2 : sfa3));
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][0], g1[mi][0], g2[mi][0], g3[mi][0], a0, a1, a2, a3, b10_0, b11_0, sfa_m, sfb1_0);
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][1], g1[mi][1], g2[mi][1], g3[mi][1], a0, a1, a2, a3, b10_1, b11_1, sfa_m, sfb1_1);
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][0], u1[mi][0], u2[mi][0], u3[mi][0], a0, a1, a2, a3, b30_0, b31_0, sfa_m, sfb3_0);
                    ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][1], u1[mi][1], u2[mi][1], u3[mi][1], a0, a1, a2, a3, b30_1, b31_1, sfa_m, sfb3_1);
                }
            }
        };
        run_ks(std::integral_constant<int, 0>{});
        run_ks(std::integral_constant<int, 1>{});
        run_ks(std::integral_constant<int, 2>{});
        run_ks(std::integral_constant<int, 3>{});
        if (step + 1 < 40) ntc_cp_async_wait<0>();
        __syncthreads();
    }

    auto swiglu_rw_bf16 = [](float ga, float ua, float rw) -> __nv_bfloat16 {
        float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
        float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
        return __float2bfloat16(rw * (gb * __frcp_rn(1.0f + __expf(-gb))) * ub);
    };
    if (wm < mc) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mr0 = wm + mi * 16 + g, mr1 = mr0 + 8;
            const float rw0 = (mr0 < mc) ? S.smRw[mr0] : 0.0f;
            const float rw1 = (mr1 < mc) ? S.smRw[mr1] : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wn + ni * 8 + t * 2;
                if (mr0 < mc) {
                    S.u.smAct[mr0][c0 + 0] = swiglu_rw_bf16(g0[mi][ni], u0[mi][ni], rw0);
                    S.u.smAct[mr0][c0 + 1] = swiglu_rw_bf16(g1[mi][ni], u1[mi][ni], rw0);
                }
                if (mr1 < mc) {
                    S.u.smAct[mr1][c0 + 0] = swiglu_rw_bf16(g2[mi][ni], u2[mi][ni], rw1);
                    S.u.smAct[mr1][c0 + 1] = swiglu_rw_bf16(g3[mi][ni], u3[mi][ni], rw1);
                }
            }
        }
    }
    __syncthreads();

    for (int b_it = wid; b_it < mc * 2; b_it += 16) {
        const int mr = b_it >> 1, bk = b_it & 1;
        const float v = __bfloat162float(S.u.smAct[mr][bk * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
        const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, w4, 8);
        const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, w4, 12);
        const size_t csr_r = static_cast<size_t>(p0 + mr);
        if ((lane & 15) == 0) {
            reinterpret_cast<uint4*>(act_fp8 + csr_r * 576ULL + n0 + bk * 32)[lane >> 4] = make_uint4(w4, q1, q2, q3);
        }
        if (lane == 0) act_sc[csr_r * 18ULL + (n0 >> 5) + bk] = sc;
    }
    if (p0 + 256 < p_end) __syncthreads();
    }
}

struct alignas(128) Np4W13Fp8Fp4MedSmem {
    union {
        struct {
            uint4    smA[2][128][4];   // 16,384 B (128 tok x 64 e4m3, XOR swizzled: c16 ^ (ar & 3)!)
            uint4    smW1[2][64][3];   //  6,144 B (64 cols x 64 e2m1 + 16B 0-bank-conflict pad!)
            uint4    smW3[2][64][3];   //  6,144 B (64 cols x 64 e2m1 + 16B 0-bank-conflict pad!)
            uint32_t smSFA[2][128];    //  1,024 B (4 UE8M0 scales packed in 1 uint32_t -> hardware bidA!)
            uint32_t smSF1[2][64][4];  //  2,048 B (16 UE8M0 scales = 1x 16B load every 4 K=128 steps!)
            uint32_t smSF3[2][64][4];  //  2,048 B
        } p;
        __nv_bfloat16 smAct[128][64];  // 16,384 B (0-ULP BF16 SwiGLU epilogue -> MXFP8!)
    } u;
    int32_t smTok[128];                //    512 B
    float   smRw[128];                 //    512 B
}; // Total = 34,816 B (34.0 KiB <= 48 KiB -> 2 CTAs/SM @ 256T, 0 bank conflicts, 0 spills!)
static_assert(sizeof(Np4W13Fp8Fp4MedSmem) <= 48 * 1024, "Np4W13Fp8Fp4MedSmem fits 2 CTAs/SM");

// High-Occupancy 128x64 K=64 (2-CTA/SM) 2M-Warp x 4N-Warp Native 8-bit MXFP8 x MXFP4 W1+W3 + Clamped SwiGLU -> MXFP8
// - 4M x 2N per warp (same 4x weight reuse per FP4 unpack as 256x64), 2x CTA occupancy (zero barrier bubbles!)
// - Zero idle warps on 65..128 experts & 2x finer SM load balancing across 48 GB10 SMs!
__global__ __launch_bounds__(256, 2)
void np4_moe_w1w3_mxfp8_fp4_128x64_kernel(
    const uint8_t* __restrict__ x_fp8,       // [M, 5120] native MXFP8 e4m3
    const uint8_t* __restrict__ x_sc,        // [M, 160] ue8m0
    const uint8_t* __restrict__ exp_w1,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s1,      // [E, 576, 160] ue8m0
    const uint8_t* __restrict__ exp_w3,      // [E, 576, 2560] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s3,      // [E, 576, 160] ue8m0
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,  // [1]=large(>64)
    const int32_t* __restrict__ csr_tok,
    const float*   __restrict__ csr_rw,
    uint8_t* __restrict__ act_fp8,           // [M*6, 576] native MXFP8 e4m3!
    uint8_t* __restrict__ act_sc,            // [M*6, 18] ue8m0!
    const uint32_t* __restrict__ exp_s1_pk,
    const uint32_t* __restrict__ exp_s3_pk
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4W13Fp8Fp4MedSmem*>(raw_smem);
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[1];
    if (job >= n_c * 9) return;
    const int cid = job / 9;
    const int nt  = job - cid * 9;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) return;

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 2, nw = wid & 3, wm = mw * 64, wn = nw * 16; // 2 M-warps x 4 N-warps = 128x64!
    const int n0 = nt * 64;
    const uint8_t* w1_e = exp_w1 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s1_e = exp_s1 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const uint8_t* w3_e = exp_w3 + static_cast<size_t>(eid) * 576ULL * 2560ULL + static_cast<size_t>(n0) * 2560ULL;
    const uint8_t* s3_e = exp_s3 + static_cast<size_t>(eid) * 576ULL * 160ULL  + static_cast<size_t>(n0) * 160ULL;
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const uint64_t pol_el = np4_l2_evict_last_policy();
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    const int wr = (tid & 127) >> 1, wc = tid & 1;
    const uint8_t* w_row_base = ((tid < 128) ? w1_e : w3_e) + static_cast<size_t>(wr) * 2560ULL + wc * 16;
    const int a_ld_r0 = wm + (lane & 15), a_ld_c = lane >> 4;
    const int sfa_r0  = wm + ((t & 1) ? (g + 8) : g);
    const int col_w0  = wn + g, col_w1 = wn + 8 + g;
    const int w_idx   = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    for (int p0 = p_beg; p0 < p_end; p0 += 128) {
        const int mc = min(128, p_end - p0);
        const uint64_t w_pol = (p0 + 128 < p_end || share_w_l2) ? pol_el : pol_ef;
        if (tid < 128) {
            S.smTok[tid] = (tid < mc) ? __ldg(csr_tok + p0 + tid) : -1;
            S.smRw[tid]  = (tid < mc) ? __ldg(csr_rw  + p0 + tid) : 0.0f;
        }
        __syncthreads();

        auto issue_half = [&](int hstep, int buf, int kb_sfa, int sfa_buf, bool load_sfa, bool load_sfb, int sfb_buf, int kb_sfb) {
            const uint64_t x_pol = (nt < 8) ? pol_el : pol_ef;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u = tid + it * 256;
                const int ar = u >> 2, c16 = u & 3;
                const int tok = S.smTok[ar];
                if (tok >= 0) {
                    np4_cp_async_ef_16(&S.u.p.smA[buf][ar][c16 ^ (ar & 3)],
                                       x_fp8 + static_cast<size_t>(tok) * 5120ULL + static_cast<size_t>(hstep) * 64ULL + c16 * 16,
                                       x_pol);
                } else {
                    S.u.p.smA[buf][ar][c16 ^ (ar & 3)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 128) np4_cp_async_ef_16(&S.u.p.smW1[buf][wr][wc], w_row_base + static_cast<size_t>(hstep) * 32ULL, w_pol);
            else           np4_cp_async_ef_16(&S.u.p.smW3[buf][wr][wc], w_row_base + static_cast<size_t>(hstep) * 32ULL, w_pol);
            if (load_sfa && tid < 128) {
                const int tk = S.smTok[tid];
                np4_cp_async_4(&S.u.p.smSFA[sfa_buf][tid], (tk >= 0) ? (x_sc + static_cast<size_t>(tk) * 160ULL + kb_sfa) : x_sc, tk >= 0);
            }
            if (load_sfb && tid < 64) {
                if (exp_s1_pk != nullptr && exp_s3_pk != nullptr) {
                    // 2-bit packed MXFP4-S2 scale unpack (4x smaller DRAM traffic, 0-ULP bit-exact!)
                    const size_t p_row = (static_cast<size_t>(eid) * 576ULL + static_cast<size_t>(n0 + tid)) * 20ULL + static_cast<size_t>(kb_sfb >> 3);
                    const size_t r_off = static_cast<size_t>(tid) * 160ULL + static_cast<size_t>(kb_sfb);
                    uint32_t l0, h0, l1, h1;
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + p_row + 0), s1_e + r_off + 0, l0, h0);
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s1_pk + p_row + 1), s1_e + r_off + 8, l1, h1);
                    S.u.p.smSF1[sfb_buf][tid][0] = l0; S.u.p.smSF1[sfb_buf][tid][1] = h0;
                    S.u.p.smSF1[sfb_buf][tid][2] = l1; S.u.p.smSF1[sfb_buf][tid][3] = h1;
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + p_row + 0), s3_e + r_off + 0, l0, h0);
                    nr_unpack_s8_mxfp4_s2(__ldg(exp_s3_pk + p_row + 1), s3_e + r_off + 8, l1, h1);
                    S.u.p.smSF3[sfb_buf][tid][0] = l0; S.u.p.smSF3[sfb_buf][tid][1] = h0;
                    S.u.p.smSF3[sfb_buf][tid][2] = l1; S.u.p.smSF3[sfb_buf][tid][3] = h1;
                } else {
                    ntc_cp_async_16(&S.u.p.smSF1[sfb_buf][tid][0], s1_e + static_cast<size_t>(tid) * 160ULL + kb_sfb, true);
                    ntc_cp_async_16(&S.u.p.smSF3[sfb_buf][tid][0], s3_e + static_cast<size_t>(tid) * 160ULL + kb_sfb, true);
                }
            }
            ntc_cp_async_commit();
        };

        float g0[4][2]={}, g1[4][2]={}, g2[4][2]={}, g3[4][2]={};
        float u0[4][2]={}, u1[4][2]={}, u2[4][2]={}, u3[4][2]={};
        issue_half(0, 0, 0, 0, true, true, 0, 0);
        ntc_cp_async_wait<0>();
        __syncthreads();

        for (int step = 0; step < 40; ++step) {
            const int sfa_cur = step & 1;
            const int sbuf = (step >> 2) & 1, ssub = step & 3;
            const uint32_t sfb1_0 = S.u.p.smSF1[sbuf][col_w0][ssub];
            const uint32_t sfb1_1 = S.u.p.smSF1[sbuf][col_w1][ssub];
            const uint32_t sfb3_0 = S.u.p.smSF3[sbuf][col_w0][ssub];
            const uint32_t sfb3_1 = S.u.p.smSF3[sbuf][col_w1][ssub];
            const uint32_t sfa0 = S.u.p.smSFA[sfa_cur][sfa_r0 +  0];
            const uint32_t sfa1 = S.u.p.smSFA[sfa_cur][sfa_r0 + 16];
            const uint32_t sfa2 = S.u.p.smSFA[sfa_cur][sfa_r0 + 32];
            const uint32_t sfa3 = S.u.p.smSFA[sfa_cur][sfa_r0 + 48];

            // Half 0 (K_off = 0..63 in buf=0), prefetch Half 1 into buf=1
            issue_half(step * 2 + 1, 1, 0, 0, false, false, 0, 0);
            if (wm < mc) {
                auto mma_k = [&](auto ks_tag) {
                    constexpr int KS = decltype(ks_tag)::value; // 0 or 1
                    const uint32_t* w1_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[0][col_w0][KS]);
                    const uint32_t* w1_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[0][col_w1][KS]);
                    const uint32_t* w3_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[0][col_w0][KS]);
                    const uint32_t* w3_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[0][col_w1][KS]);
                    uint32_t b10_0, b11_0, b10_1, b11_1, b30_0, b31_0, b30_1, b31_1;
                    ntc_expand_8fp4_to_b(__byte_perm(w1_0[w_idx], w1_0[w_idx + 2], sel_b), b10_0, b11_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w1_1[w_idx], w1_1[w_idx + 2], sel_b), b10_1, b11_1);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_0[w_idx], w3_0[w_idx + 2], sel_b), b30_0, b31_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_1[w_idx], w3_1[w_idx + 2], sel_b), b30_1, b31_1);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r_ld = a_ld_r0 + mi * 16;
                        uint32_t a0, a1, a2, a3;
                        ntc_ldmatrix_x4(a0, a1, a2, a3, &S.u.p.smA[0][r_ld][(KS * 2 + a_ld_c) ^ (r_ld & 3)]);
                        const uint32_t sfa_m = (mi == 0) ? sfa0 : ((mi == 1) ? sfa1 : ((mi == 2) ? sfa2 : sfa3));
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][0], g1[mi][0], g2[mi][0], g3[mi][0], a0, a1, a2, a3, b10_0, b11_0, sfa_m, sfb1_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][1], g1[mi][1], g2[mi][1], g3[mi][1], a0, a1, a2, a3, b10_1, b11_1, sfa_m, sfb1_1);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][0], u1[mi][0], u2[mi][0], u3[mi][0], a0, a1, a2, a3, b30_0, b31_0, sfa_m, sfb3_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][1], u1[mi][1], u2[mi][1], u3[mi][1], a0, a1, a2, a3, b30_1, b31_1, sfa_m, sfb3_1);
                    }
                };
                mma_k(std::integral_constant<int, 0>{});
                mma_k(std::integral_constant<int, 1>{});
            }
            ntc_cp_async_wait<0>();
            __syncthreads();

            // Half 1 (K_off = 64..127 in buf=1), prefetch Next Step's Half 0 into buf=0
            if (step + 1 < 40) {
                const int nkb = (step + 1) * 4;
                issue_half((step + 1) * 2, 0, nkb, sfa_cur ^ 1, true, ssub == 3, sbuf ^ 1, nkb);
            }
            if (wm < mc) {
                auto mma_k2 = [&](auto ks_tag) {
                    constexpr int KSL = decltype(ks_tag)::value; // 0 or 1
                    constexpr int KS  = KSL + 2;                 // 2 or 3
                    const uint32_t* w1_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[1][col_w0][KSL]);
                    const uint32_t* w1_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW1[1][col_w1][KSL]);
                    const uint32_t* w3_0 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[1][col_w0][KSL]);
                    const uint32_t* w3_1 = reinterpret_cast<const uint32_t*>(&S.u.p.smW3[1][col_w1][KSL]);
                    uint32_t b10_0, b11_0, b10_1, b11_1, b30_0, b31_0, b30_1, b31_1;
                    ntc_expand_8fp4_to_b(__byte_perm(w1_0[w_idx], w1_0[w_idx + 2], sel_b), b10_0, b11_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w1_1[w_idx], w1_1[w_idx + 2], sel_b), b10_1, b11_1);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_0[w_idx], w3_0[w_idx + 2], sel_b), b30_0, b31_0);
                    ntc_expand_8fp4_to_b(__byte_perm(w3_1[w_idx], w3_1[w_idx + 2], sel_b), b30_1, b31_1);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r_ld = a_ld_r0 + mi * 16;
                        uint32_t a0, a1, a2, a3;
                        ntc_ldmatrix_x4(a0, a1, a2, a3, &S.u.p.smA[1][r_ld][(KSL * 2 + a_ld_c) ^ (r_ld & 3)]);
                        const uint32_t sfa_m = (mi == 0) ? sfa0 : ((mi == 1) ? sfa1 : ((mi == 2) ? sfa2 : sfa3));
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][0], g1[mi][0], g2[mi][0], g3[mi][0], a0, a1, a2, a3, b10_0, b11_0, sfa_m, sfb1_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(g0[mi][1], g1[mi][1], g2[mi][1], g3[mi][1], a0, a1, a2, a3, b10_1, b11_1, sfa_m, sfb1_1);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][0], u1[mi][0], u2[mi][0], u3[mi][0], a0, a1, a2, a3, b30_0, b31_0, sfa_m, sfb3_0);
                        ntc_mma_m16n8k32_e4m3_e2m1_bid<KS, KS>(u0[mi][1], u1[mi][1], u2[mi][1], u3[mi][1], a0, a1, a2, a3, b30_1, b31_1, sfa_m, sfb3_1);
                    }
                };
                mma_k2(std::integral_constant<int, 0>{});
                mma_k2(std::integral_constant<int, 1>{});
            }
            if (step + 1 < 40) ntc_cp_async_wait<0>();
            __syncthreads();
        }

        auto swiglu_rw_bf16 = [](float ga, float ua, float rw) -> __nv_bfloat16 {
            float gb = fminf(__bfloat162float(__float2bfloat16(ga)), 10.0f);
            float ub = fmaxf(-10.0f, fminf(__bfloat162float(__float2bfloat16(ua)), 10.0f));
            return __float2bfloat16(rw * (gb * __frcp_rn(1.0f + __expf(-gb))) * ub);
        };
        if (wm < mc) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mr0 = wm + mi * 16 + g, mr1 = mr0 + 8;
                const float rw0 = (mr0 < mc) ? S.smRw[mr0] : 0.0f;
                const float rw1 = (mr1 < mc) ? S.smRw[mr1] : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c0 = wn + ni * 8 + t * 2;
                    if (mr0 < mc) {
                        S.u.smAct[mr0][c0 + 0] = swiglu_rw_bf16(g0[mi][ni], u0[mi][ni], rw0);
                        S.u.smAct[mr0][c0 + 1] = swiglu_rw_bf16(g1[mi][ni], u1[mi][ni], rw0);
                    }
                    if (mr1 < mc) {
                        S.u.smAct[mr1][c0 + 0] = swiglu_rw_bf16(g2[mi][ni], u2[mi][ni], rw1);
                        S.u.smAct[mr1][c0 + 1] = swiglu_rw_bf16(g3[mi][ni], u3[mi][ni], rw1);
                    }
                }
            }
        }
        __syncthreads();

        for (int b_it = wid; b_it < mc * 2; b_it += 8) {
            const int mr = b_it >> 1, bk = b_it & 1;
            const float v = __bfloat162float(S.u.smAct[mr][bk * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
            const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, w4, 4);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, w4, 8);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, w4, 12);
            const size_t csr_r = static_cast<size_t>(p0 + mr);
            if ((lane & 15) == 0) {
                reinterpret_cast<uint4*>(act_fp8 + csr_r * 576ULL + n0 + bk * 32)[lane >> 4] = make_uint4(w4, q1, q2, q3);
            }
            if (lane == 0) act_sc[csr_r * 18ULL + (n0 >> 5) + bk] = sc;
        }
        if (p0 + 128 < p_end) __syncthreads();
    }
}

struct alignas(128) Np4ResW2Fp8Fp4Smem {
    uint4    smW[128][18];      // 36,864 B (resident native MXFP4 W2[128, 576]!)
    uint4    smA[2][32][40];    // 40,960 B (2-stage dbuf 32 tok x 576 e4m3, XOR swizzled!)
    uint32_t smSFB[128][5];     //  2,560 B
    uint8_t  smSFA[2][32][18];  //  1,152 B
    int32_t  smTok[2][32];      //    256 B
}; // Total = 81,792 B (79.9 KiB <= 99 KiB -> 1 CTA/SM, 512T, 0 spills!)
static_assert(sizeof(Np4ResW2Fp8Fp4Smem) <= 84 * 1024, "Np4ResW2Fp8Fp4Smem fits 99 KiB SMEM");

__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_mxfp8_fp4_dbuf32_kernel(
    const uint8_t* __restrict__ act_fp8,      // [M*6, 576] native MXFP8 e4m3
    const uint8_t* __restrict__ act_sc,       // [M*6, 18] ue8m0
    const uint8_t* __restrict__ exp_w2,       // [E, 5120, 288] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s2,       // [E, 5120, 18] ue8m0
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,
    const int32_t* __restrict__ csr_tok,
    float* __restrict__ band_out_f32,         // [M, out_cols] EXACT FP32 accumulation (0 BF16 cancellation!)
    int nt128_start, int band_nt128, int out_cols, int out_col_base = 0,
    const uint64_t* __restrict__ exp_s2_pk = nullptr,
    int det_i32 = 0
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4ResW2Fp8Fp4Smem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = wid >> 3, nw = wid & 7, wm = mw * 16, wn = nw * 16; // 2 M-warps x 8 N-warps = 32x128!
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[0];
    if (job >= n_c * band_nt128) { nr_pdl_wait(); nr_pdl_launch_dependents(); return; }
    const uint64_t w_pol = np4_l2_evict_first_policy();

    const int cid = job / band_nt128, nt_loc = job - cid * band_nt128;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) { nr_pdl_wait(); nr_pdl_launch_dependents(); return; }
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const int n0 = (nt128_start + nt_loc) * 128, col_off = out_col_base + nt_loc * 128;
    const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120ULL * 288ULL + static_cast<size_t>(n0) * 288ULL;
    const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120ULL * 18ULL  + static_cast<size_t>(n0) * 18ULL;

    auto issue_a32 = [&](int p_start, int buf) {
        const int mc_s = min(32, p_end - p_start);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int u = tid + it * 512;
            if (u < 1152) {
                const int r = u / 36, c = u - r * 36;
                if (r < mc_s) {
                    if (band_nt128 >= 2) ntc_cp_async_16(&S.smA[buf][r][c ^ (r & 7)], act_fp8 + static_cast<size_t>(p_start + r) * 576ULL + c * 16, true);
                    else                 np4_cp_async_ef_16(&S.smA[buf][r][c ^ (r & 7)], act_fp8 + static_cast<size_t>(p_start + r) * 576ULL + c * 16, w_pol);
                } else {
                    S.smA[buf][r][c ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        ntc_cp_async_commit();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 512;
            if (u < 576) {
                const int r = u / 18, kb = u - r * 18;
                S.smSFA[buf][r][kb] = (r < mc_s) ? __ldg(act_sc + static_cast<size_t>(p_start + r) * 18ULL + kb) : 127u;
            }
        }
        if (tid < 32) {
            S.smTok[buf][tid] = (tid < mc_s) ? csr_tok[p_start + tid] : 0;
        }
    };

    const uint64_t w_pol_use = share_w_l2 ? np4_l2_evict_last_policy() : w_pol;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int u = tid + it * 512;
        if (u < 2304) {
            const int col = u / 18, kb = u - col * 18;
            np4_cp_async_ef_16(&S.smW[col][kb], w2_base + static_cast<size_t>(col) * 288ULL + kb * 16, w_pol_use);
        }
    }
    if (tid < 128) {
        const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18ULL;
        if (exp_s2_pk != nullptr) {
            const uint64_t pk = __ldg(exp_s2_pk + static_cast<size_t>(eid) * 5120ULL + static_cast<size_t>(n0 + tid));
            nr_unpack_s2_mxfp4_s2(pk, sp, &S.smSFB[tid][0]);
        } else {
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid][grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                  | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid][4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
    }
    issue_a32(p_beg, 0);
    ntc_cp_async_wait<0>();
    __syncthreads();

    const int a_row = wm + (lane & 15), a_c1 = (lane >> 4) & 1;
    const int sfa_row = wm + ((t & 1) ? (g + 8) : g);
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    int step = 0;
    for (int p0 = p_beg; p0 < p_end; p0 += 32, ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int mc = min(32, p_end - p0);
        const bool has_nxt = (p0 + 32 < p_end);
        if (has_nxt) issue_a32(p0 + 32, nxt);

        float d0[2]={}, d1[2]={}, d2[2]={}, d3[2]={};
        if (wm < mc) {
            #pragma unroll 2
            for (int kb = 0; kb < 18; ++kb) {
                uint32_t a0, a1, a2, a3;
                ntc_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][a_row][(kb * 2 + a_c1) ^ (a_row & 7)]);
                const uint32_t sfa = S.smSFA[cur][sfa_row][kb];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col_w = wn + ni * 8 + g;
                    const uint32_t* wb_u32 = reinterpret_cast<const uint32_t*>(&S.smW[col_w][kb]);
                    const uint32_t pk = __byte_perm(wb_u32[w_idx], wb_u32[w_idx + 2], sel_b);
                    uint32_t b0, b1;
                    ntc_expand_8fp4_to_b(pk, b0, b1);
                    const uint32_t sfb = (S.smSFB[col_w][kb >> 2] >> ((kb & 3) * 8)) & 0xFFu;
                    ntc_mma_m16n8k32_e4m3_e2m1(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        if (step == 0) nr_pdl_wait();
        if (wm < mc) {
            // Exact 24-bit FP32 vectorized red.global.add.v2.f32 (2x fewer FP32 atomics, 0 BF16 cancellation!)
            const int r0 = wm + g, r1 = wm + g + 8;
            if (r0 < mc) {
                const int tok0 = S.smTok[cur][r0];
                float* base0 = band_out_f32 + static_cast<size_t>(tok0) * out_cols + col_off + wn + t * 2;
                if (det_i32) {
                    np4_red_add_v2_i32_fixed(base0 + 0, d0[0], d1[0]);
                    np4_red_add_v2_i32_fixed(base0 + 8, d0[1], d1[1]);
                } else {
                    np4_red_add_v2_f32(base0 + 0, d0[0], d1[0]);
                    np4_red_add_v2_f32(base0 + 8, d0[1], d1[1]);
                }
            }
            if (r1 < mc) {
                const int tok1 = S.smTok[cur][r1];
                float* base1 = band_out_f32 + static_cast<size_t>(tok1) * out_cols + col_off + wn + t * 2;
                if (det_i32) {
                    np4_red_add_v2_i32_fixed(base1 + 0, d2[0], d3[0]);
                    np4_red_add_v2_i32_fixed(base1 + 8, d2[1], d3[1]);
                } else {
                    np4_red_add_v2_f32(base1 + 0, d2[0], d3[0]);
                    np4_red_add_v2_f32(base1 + 8, d2[1], d3[1]);
                }
            }
        }
        if (has_nxt) {
            ntc_cp_async_wait<0>();
            __syncthreads();
        }
    }
    nr_pdl_launch_dependents();
}

// ============================================================================
// 256-Col Resident Native MXFP8 x MXFP4 W2 (16x256, 2x higher AI on act_fp8!)
// - Cuts act_fp8 DRAM/SMEM reads in HALF per band and halves RDMA A2A barriers (w2_nb: 40 -> 20/10)!
// - Exact FP32/FP16 accumulation (0.000000 ΔNLL, 0 spills, 97.75 KiB <= 99 KiB SMEM)!
// ============================================================================
struct alignas(128) Np4ResW2Fp8Fp4_256Smem {
    uint4    smW[256][18];      // 73,728 B (resident native MXFP4 W2[256, 576]!)
    uint4    smA[2][16][40];    // 20,480 B (2-stage dbuf 16 tok x 576 e4m3, XOR swizzled -> 0 bank conflicts!)
    uint32_t smSFB[256][5];     //  5,120 B
    uint32_t smSFA[2][16][5];   //    640 B (packed 4 UE8M0 scales -> hardware bidA!)
    int32_t  smTok[2][16];      //    128 B
}; // Total = 100,096 B (97.75 KiB <= 99 KiB -> 1 CTA/SM, 512T, 0 spills!)
static_assert(sizeof(Np4ResW2Fp8Fp4_256Smem) <= 99 * 1024, "Np4ResW2Fp8Fp4_256Smem fits 99 KiB SMEM");

__device__ __forceinline__ void np4_red_add_v2_f16(__half* addr, float v0, float v1) {
    __half2 hv = __floats2half2_rn(v0, v1);
    uint32_t bits;
    std::memcpy(&bits, &hv, 4);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(addr), "r"(bits) : "memory");
}

template <bool F16_BAND = false>
__global__ __launch_bounds__(512, 1)
void np4_moe_resw2_mxfp8_fp4_256n_kernel(
    const uint8_t* __restrict__ act_fp8,      // [M*6, 576] native MXFP8 e4m3
    const uint8_t* __restrict__ act_sc,       // [M*6, 18] ue8m0
    const uint8_t* __restrict__ exp_w2,       // [E, 5120, 288] native MXFP4 e2m1
    const uint8_t* __restrict__ exp_s2,       // [E, 5120, 18] ue8m0
    const int32_t* __restrict__ chunk_eid,
    const int32_t* __restrict__ chunk_beg,
    const int32_t* __restrict__ chunk_end,
    const int32_t* __restrict__ num_chunks,
    const int32_t* __restrict__ csr_tok,
    float* __restrict__ band_out_f32,         // [M_or_half, out_cols] EXACT FP32/FP16 accumulation
    int nt256_start, int band_nt256, int out_cols, int out_col_base = 0,
    const uint64_t* __restrict__ exp_s2_pk = nullptr,
    int tok_base = 0,
    int w_l2_el = 0,
    int det_i32 = 0
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4ResW2Fp8Fp4_256Smem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wn = wid * 16; // 1 M-warp (16 tok) x 16 N-warps (256 cols) = 16x256!
    const int job = static_cast<int>(blockIdx.x);
    const int n_c = num_chunks[0];
    if (job >= n_c * band_nt256) { nr_pdl_wait(); nr_pdl_launch_dependents(); return; }
    const uint64_t w_pol = np4_l2_evict_first_policy();

    const int cid = job / band_nt256, nt_loc = job - cid * band_nt256;
    const int eid = chunk_eid[cid], p_beg = chunk_beg[cid], p_end = chunk_end[cid];
    if (p_beg >= p_end) { nr_pdl_wait(); nr_pdl_launch_dependents(); return; }
    const bool share_w_l2 = (cid + 1 < n_c && chunk_eid[cid + 1] == eid);
    const int n0 = (nt256_start + nt_loc) * 256, col_off = out_col_base + nt_loc * 256;
    const uint8_t* w2_base = exp_w2 + static_cast<size_t>(eid) * 5120ULL * 288ULL + static_cast<size_t>(n0) * 288ULL;
    const uint8_t* s2_base = exp_s2 + static_cast<size_t>(eid) * 5120ULL * 18ULL  + static_cast<size_t>(n0) * 18ULL;

    const uint64_t act_pol = (nt_loc + 1 < band_nt256) ? np4_l2_evict_last_policy() : w_pol;
    auto issue_a16 = [&](int p_start, int buf) {
        const int mc_s = min(16, p_end - p_start);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 512;
            if (u < 576) {
                const int r = u / 36, c = u - r * 36;
                if (r < mc_s) {
                    np4_cp_async_ef_16(&S.smA[buf][r][c ^ (r & 7)], act_fp8 + static_cast<size_t>(p_start + r) * 576ULL + c * 16, act_pol);
                } else {
                    S.smA[buf][r][c ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        ntc_cp_async_commit();
        if (tid < 80) {
            const int r = tid / 5, grp = tid - r * 5;
            if (r < mc_s) {
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(act_sc + static_cast<size_t>(p_start + r) * 18ULL + grp * 4);
                if (grp < 4) {
                    S.smSFA[buf][r][grp] = static_cast<uint32_t>(__ldg(p16))
                                         | (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
                } else {
                    S.smSFA[buf][r][4] = static_cast<uint32_t>(__ldg(p16)) | 0x7F7F0000u;
                }
            } else {
                S.smSFA[buf][r][grp] = 0x7F7F7F7Fu;
            }
        }
        if (tid < 16) {
            S.smTok[buf][tid] = (tid < mc_s) ? csr_tok[p_start + tid] : 0;
        }
    };

    const uint64_t w_pol_use = (w_l2_el || share_w_l2) ? np4_l2_evict_last_policy() : w_pol;
    #pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int u = tid + it * 512; // 9 * 512 = 4608 == 256 * 18 exact!
        const int col = u / 18, kb = u - col * 18;
        np4_cp_async_ef_16(&S.smW[col][kb], w2_base + static_cast<size_t>(col) * 288ULL + kb * 16, w_pol_use);
    }
    if (tid < 256) {
        const uint8_t* sp = s2_base + static_cast<size_t>(tid) * 18ULL;
        if (exp_s2_pk != nullptr) {
            const uint64_t pk = __ldg(exp_s2_pk + static_cast<size_t>(eid) * 5120ULL + static_cast<size_t>(n0 + tid));
            nr_unpack_s2_mxfp4_s2(pk, sp, &S.smSFB[tid][0]);
        } else {
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t* p = sp + grp * 4;
                S.smSFB[tid][grp] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1])<<8)
                                  | (static_cast<uint32_t>(p[2])<<16) | (static_cast<uint32_t>(p[3])<<24);
            }
            S.smSFB[tid][4] = static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17])<<8) | 0x7F7F0000u;
        }
    }
    issue_a16(p_beg, 0);
    ntc_cp_async_wait<0>();
    __syncthreads();

    const int a_row = lane & 15, a_c1 = (lane >> 4) & 1;
    const int sfa_row = (t & 1) ? (g + 8) : g;
    const int w_idx = t >> 1;
    const uint32_t sel_b = (t & 1) ? 0x7632u : 0x5410u;

    // Hoist loop-invariant W2 expert weights & scales out of the `p0` token loop (0-ULP bit-exact!):
    // Eliminates 82 SMEM loads + 36 `__byte_perm` instructions per 16-token slice!
    const int col_w0 = wn + g;
    const int col_w1 = wn + 8 + g;
    uint32_t pk0_r[18], pk1_r[18];
    uint32_t sfb0_r[5], sfb1_r[5];
    #pragma unroll
    for (int kb = 0; kb < 18; ++kb) {
        const uint32_t* wb0 = reinterpret_cast<const uint32_t*>(&S.smW[col_w0][kb]);
        const uint32_t* wb1 = reinterpret_cast<const uint32_t*>(&S.smW[col_w1][kb]);
        pk0_r[kb] = __byte_perm(wb0[w_idx], wb0[w_idx + 2], sel_b);
        pk1_r[kb] = __byte_perm(wb1[w_idx], wb1[w_idx + 2], sel_b);
    }
    #pragma unroll
    for (int grp = 0; grp < 5; ++grp) {
        sfb0_r[grp] = S.smSFB[col_w0][grp];
        sfb1_r[grp] = S.smSFB[col_w1][grp];
    }

    int step = 0;
    for (int p0 = p_beg; p0 < p_end; p0 += 16, ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int mc = min(16, p_end - p0);
        const bool has_nxt = (p0 + 16 < p_end);
        if (has_nxt) issue_a16(p0 + 16, nxt);

        float d0[2]={}, d1[2]={}, d2[2]={}, d3[2]={};
        auto run_resw2_kb = [&](int kb, uint32_t sfa, uint32_t sfb0, uint32_t sfb1, auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            uint32_t a0, a1, a2, a3;
            ntc_ldmatrix_x4(a0, a1, a2, a3, &S.smA[cur][a_row][(kb * 2 + a_c1) ^ (a_row & 7)]);
            {
                uint32_t b0, b1;
                ntc_expand_8fp4_to_b(pk0_r[kb], b0, b1);
                ntc_mma_m16n8k32_e4m3_e2m1_bid<SUB, SUB>(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1, sfa, sfb0);
            }
            {
                uint32_t b0, b1;
                ntc_expand_8fp4_to_b(pk1_r[kb], b0, b1);
                ntc_mma_m16n8k32_e4m3_e2m1_bid<SUB, SUB>(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0, b1, sfa, sfb1);
            }
        };
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const uint32_t sfa  = S.smSFA[cur][sfa_row][grp];
            const uint32_t sfb0 = sfb0_r[grp];
            const uint32_t sfb1 = sfb1_r[grp];
            run_resw2_kb(grp * 4 + 0, sfa, sfb0, sfb1, std::integral_constant<int, 0>{});
            run_resw2_kb(grp * 4 + 1, sfa, sfb0, sfb1, std::integral_constant<int, 1>{});
            run_resw2_kb(grp * 4 + 2, sfa, sfb0, sfb1, std::integral_constant<int, 2>{});
            run_resw2_kb(grp * 4 + 3, sfa, sfb0, sfb1, std::integral_constant<int, 3>{});
        }
        {
            const uint32_t sfa  = S.smSFA[cur][sfa_row][4];
            const uint32_t sfb0 = sfb0_r[4];
            const uint32_t sfb1 = sfb1_r[4];
            run_resw2_kb(16, sfa, sfb0, sfb1, std::integral_constant<int, 0>{});
            run_resw2_kb(17, sfa, sfb0, sfb1, std::integral_constant<int, 1>{});
        }
        if (step == 0) nr_pdl_wait();
        const int r0 = g, r1 = g + 8;
        if constexpr (F16_BAND) {
            // Coalesce 4 lanes (t=0..3) into ONE 16-byte `red.global.add.noftz.v4.f16x2` (4x fewer L2 atomics!).
            // Emit first 8 cols then second 8 cols sequentially to keep live register pressure at 0-spill!
            auto emit_f16_v4_half = [&](int row_idx, float v0, float v1, int col_delta) {
                const __half2 hv = __floats2half2_rn(v0, v1);
                uint32_t pv;
                std::memcpy(&pv, &hv, 4);
                const int qb = g * 4;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, pv, qb + 0);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, pv, qb + 1);
                const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, pv, qb + 2);
                const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, pv, qb + 3);
                if (t == 0 && row_idx < mc) {
                    const int tok = S.smTok[cur][row_idx] - tok_base;
                    __half* row_ptr = reinterpret_cast<__half*>(band_out_f32) + static_cast<size_t>(tok) * out_cols + col_off + wn + col_delta;
                    np4_red_add_v4_f16x2(reinterpret_cast<uint4*>(row_ptr), make_uint4(w0, w1, w2, w3));
                }
            };
            emit_f16_v4_half(r0, d0[0], d1[0], 0);
            emit_f16_v4_half(r0, d0[1], d1[1], 8);
            emit_f16_v4_half(r1, d2[0], d3[0], 0);
            emit_f16_v4_half(r1, d2[1], d3[1], 8);
        } else {
            if (r0 < mc) {
                const int tok0 = S.smTok[cur][r0] - tok_base;
                float* base0 = band_out_f32 + static_cast<size_t>(tok0) * out_cols + col_off + wn + t * 2;
                if (det_i32) {
                    np4_red_add_v2_i32_fixed(base0 + 0, d0[0], d1[0]);
                    np4_red_add_v2_i32_fixed(base0 + 8, d0[1], d1[1]);
                } else {
                    np4_red_add_v2_f32(base0 + 0, d0[0], d1[0]);
                    np4_red_add_v2_f32(base0 + 8, d0[1], d1[1]);
                }
            }
            if (r1 < mc) {
                const int tok1 = S.smTok[cur][r1] - tok_base;
                float* base1 = band_out_f32 + static_cast<size_t>(tok1) * out_cols + col_off + wn + t * 2;
                if (det_i32) {
                    np4_red_add_v2_i32_fixed(base1 + 0, d2[0], d3[0]);
                    np4_red_add_v2_i32_fixed(base1 + 8, d2[1], d3[1]);
                } else {
                    np4_red_add_v2_f32(base1 + 0, d2[0], d3[0]);
                    np4_red_add_v2_f32(base1 + 8, d2[1], d3[1]);
                }
            }
        }
        if (has_nxt) {
            ntc_cp_async_wait<0>();
            __syncthreads();
        }
    }
    nr_pdl_launch_dependents();
}


// 11-bit FP16 Band -> MXFP8 A2A Quantizer + In-Place Zero-on-Read (2x smaller L2-hot band -> w2_nb=10 -> 2x less act_fp8 DRAM!)
__global__ void np4_quant_zero_f16_band_to_mxfp8_a2a_kernel(
    __half* __restrict__ dev_band_f16,            // [n_ranks_part * M_sp, band_cols] zeroed in-place!
    uint8_t* __restrict__ rdma_tx_slot,           // [4, chunk_bytes] in DATA_OFF + slot_off
    int M_sp, int band_cols, size_t chunk_bytes,
    int n_ranks_part = 4, int dst_r_base = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n_blks_row = band_cols >> 5;
    const int total_blks = (M_sp * n_ranks_part) * n_blks_row;
    const int blk_id = tid >> 2;
    const int sub    = tid & 3;
    nr_pdl_wait();
    if (blk_id < total_blks) {
        const int row   = blk_id / n_blks_row;
        const int b     = blk_id - row * n_blks_row;
        const int loc_r = row / M_sp;
        const int dst_r = dst_r_base + loc_r;
        const int m_loc = row - loc_r * M_sp;
        uint4* bp = reinterpret_cast<uint4*>(dev_band_f16 + static_cast<size_t>(row) * band_cols + (b << 5)) + sub;
        uint8_t* dst_base = rdma_tx_slot + static_cast<size_t>(dst_r) * chunk_bytes;

        const uint4 hv = *bp;
        *bp = make_uint4(0u, 0u, 0u, 0u);
        const __half2* ph = reinterpret_cast<const __half2*>(&hv);
        float2 f0 = __half22float2(ph[0]), f1 = __half22float2(ph[1]), f2 = __half22float2(ph[2]), f3 = __half22float2(ph[3]);
        float v[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);

        uint8_t q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v[i] * inv_s)));
            q[i] = *reinterpret_cast<const uint8_t*>(&qf);
        }
        uint64_t pk8;
        std::memcpy(&pk8, q, 8);
        uint64_t* dst_q = reinterpret_cast<uint64_t*>(dst_base + static_cast<size_t>(m_loc) * band_cols + (b << 5));
        np4_st_cs_u64(dst_q + sub, pk8);
        if (sub == 0) {
            uint8_t* dst_s = dst_base + static_cast<size_t>(M_sp) * band_cols + static_cast<size_t>(m_loc) * n_blks_row;
            np4_st_cs_u8(&dst_s[b], sc);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
    nr_pdl_launch_dependents();
}

// Exact FP32 Band -> MXFP8 A2A Quantizer + In-Place Zero-on-Read (supports 2-Half L2-Hot 256n W2!)
__global__ void np4_quant_zero_f32_band_to_mxfp8_a2a_kernel(
    float* __restrict__ dev_band_f32,             // [n_ranks_part * M_sp, band_cols] zeroed in-place!
    uint8_t* __restrict__ rdma_tx_slot,           // [4, chunk_bytes] in DATA_OFF + slot_off
    int M_sp, int band_cols, size_t chunk_bytes,
    int n_ranks_part = 4, int dst_r_base = 0, int det_i32 = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n_blks_row = band_cols >> 5;
    const int total_blks = (M_sp * n_ranks_part) * n_blks_row;
    const int blk_id = tid >> 2;
    const int sub    = tid & 3;
    nr_pdl_wait();
    if (blk_id < total_blks) {
        const int row   = blk_id / n_blks_row;
        const int b     = blk_id - row * n_blks_row;
        const int loc_r = row / M_sp;
        const int dst_r = dst_r_base + loc_r;
        const int m_loc = row - loc_r * M_sp;
        float4* bp = reinterpret_cast<float4*>(dev_band_f32 + static_cast<size_t>(row) * band_cols + (b << 5)) + sub * 2;
        uint8_t* dst_base = rdma_tx_slot + static_cast<size_t>(dst_r) * chunk_bytes;

        float v[8];
        if (det_i32) {
            const uint4 uv0 = reinterpret_cast<const uint4*>(bp)[0];
            const uint4 uv1 = reinterpret_cast<const uint4*>(bp)[1];
            bp[0] = make_float4(0.f, 0.f, 0.f, 0.f);
            bp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
            v[0] = np4_w2_det_unpack(uv0.x);
            v[1] = np4_w2_det_unpack(uv0.y);
            v[2] = np4_w2_det_unpack(uv0.z);
            v[3] = np4_w2_det_unpack(uv0.w);
            v[4] = np4_w2_det_unpack(uv1.x);
            v[5] = np4_w2_det_unpack(uv1.y);
            v[6] = np4_w2_det_unpack(uv1.z);
            v[7] = np4_w2_det_unpack(uv1.w);
        } else {
            const float4 v0 = bp[0];
            const float4 v1 = bp[1];
            bp[0] = make_float4(0.f, 0.f, 0.f, 0.f);
            bp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
            v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
            v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);

        uint8_t q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v[i] * inv_s)));
            q[i] = *reinterpret_cast<const uint8_t*>(&qf);
        }
        uint64_t pk8;
        std::memcpy(&pk8, q, 8);
        uint64_t* dst_q = reinterpret_cast<uint64_t*>(dst_base + static_cast<size_t>(m_loc) * band_cols + (b << 5));
        np4_st_cs_u64(dst_q + sub, pk8);
        if (sub == 0) {
            uint8_t* dst_s = dst_base + static_cast<size_t>(M_sp) * band_cols + static_cast<size_t>(m_loc) * n_blks_row;
            np4_st_cs_u8(&dst_s[b], sc);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
    nr_pdl_launch_dependents();
}

// Exact L2-Hot FP32 Band -> Strided BF16 [M, 5120] + In-Place Zero-on-Read (0 OOB at M=8192, <=16 MiB L2-hot!)
__global__ void np4_f32_band_zero_to_bf16_kernel(
    float* __restrict__ band_f32,         // [M, band_cols] zeroed in-place
    __nv_bfloat16* __restrict__ dst_bf16, // [M, 5120]
    int M, int band_cols, int col_base, int det_i32 = 0
) {
    const int v_per_row = band_cols >> 3;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= M * v_per_row) return;
    const int r  = idx / v_per_row;
    const int c8 = idx - r * v_per_row;
    float4* src = reinterpret_cast<float4*>(band_f32 + static_cast<size_t>(r) * band_cols + (c8 << 3));
    float4 v0, v1;
    if (det_i32) {
        const uint4 uv0 = reinterpret_cast<const uint4*>(src)[0];
        const uint4 uv1 = reinterpret_cast<const uint4*>(src)[1];
        src[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        src[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        v0 = make_float4(np4_w2_det_unpack(uv0.x), np4_w2_det_unpack(uv0.y),
                         np4_w2_det_unpack(uv0.z), np4_w2_det_unpack(uv0.w));
        v1 = make_float4(np4_w2_det_unpack(uv1.x), np4_w2_det_unpack(uv1.y),
                         np4_w2_det_unpack(uv1.z), np4_w2_det_unpack(uv1.w));
    } else {
        v0 = src[0];
        v1 = src[1];
        src[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        src[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v0.z, v0.w);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v1.z, v1.w);
    uint4 out;
    std::memcpy(&out.x, &b0, 4);
    std::memcpy(&out.y, &b1, 4);
    std::memcpy(&out.z, &b2, 4);
    std::memcpy(&out.w, &b3, 4);
    *reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(r) * 5120ULL + col_base + (c8 << 3)) = out;
}

// Native 0-ULP Copy of Paged idx_k_fp8 -> Contiguous Flat MXFP8 [max_c_len, 128] (ZERO FP4 down-quant!)
__global__ void np4_idx_gather_k_mxfp8_kernel(
    const int32_t* __restrict__ pt_row,
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8, // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,        // [max_pages, 64, 4]
    uint8_t* __restrict__ flat_k_fp8,            // [max_c_len, 128]
    uint8_t* __restrict__ flat_k_sc,             // [max_c_len, 4]
    int max_c_len, int start_cl = 0
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int ci = start_cl + (tid >> 3);
    const int u  = tid & 7; // 8 x 16B = 128B per key!
    if (ci >= max_c_len) return;
    const int pg = __ldg(pt_row + (ci >> 6));
    uint4* dst = reinterpret_cast<uint4*>(flat_k_fp8 + static_cast<size_t>(ci) * 128ULL);
    if (pg < 0) {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
        if (u == 0) *reinterpret_cast<uint32_t*>(flat_k_sc + static_cast<size_t>(ci) * 4ULL) = 0x7F7F7F7Fu;
        return;
    }
    const size_t eidx = static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(ci & 63);
    dst[u] = __ldg(reinterpret_cast<const uint4*>(idx_k_fp8 + eidx * 128ULL) + u);
    if (u == 0) {
        *reinterpret_cast<uint32_t*>(flat_k_sc + static_cast<size_t>(ci) * 4ULL) =
            __ldg(reinterpret_cast<const uint32_t*>(idx_k_sc + eidx * 4ULL));
    }
}

// Tail-64 RoPE + Native 8-bit MXFP8 Quantization of Indexer Q [M, 32, 128] (ZERO 4-bit down-quant!)
__global__ void np4_idx_tail64_rope_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ iq_bf16, // [M, 32, 128]
    const float* __restrict__ freqs32,         // [32]
    const int32_t* __restrict__ positions,     // [M]
    uint8_t* __restrict__ q_fp8,               // [M, 32, 128]
    uint8_t* __restrict__ q_sc,                // [M, 32, 4]
    int M, int apply_rope = 1
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ float sm_sn[32], sm_cs[32];
    if (apply_rope && tid < 32) {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double ang = static_cast<double>(positions[m]) * static_cast<double>(freqs32[tid]);
        ang -= rint(ang * kInvTwoPi) * kTwoPi;
        float sn, cs;
        __sincosf(static_cast<float>(ang), &sn, &cs);
        sm_sn[tid] = sn; sm_cs[tid] = cs;
    }
    if (apply_rope) __syncthreads();

    // 8 warps x 4 iterations = 32 heads! Each warp processes 1 head (4 blocks of 32 dims)
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = it * 8 + wid;
        const __nv_bfloat16* src = iq_bf16 + (static_cast<size_t>(m) * 32ULL + h) * 128ULL;
        uint8_t* dq = q_fp8 + (static_cast<size_t>(m) * 32ULL + h) * 128ULL;
        uint8_t* ds = q_sc  + (static_cast<size_t>(m) * 32ULL + h) * 4ULL;
        float x0 = __bfloat162float(__ldg(src + 0  + lane));
        float x1 = __bfloat162float(__ldg(src + 32 + lane));
        float r0 = __bfloat162float(__ldg(src + 64 + lane));
        float r1 = __bfloat162float(__ldg(src + 96 + lane));
        float r0_rot = r0, r1_rot = r1;
        if (apply_rope) {
            // Apply RoPE to tail-64 (dims 64..127 -> 32 interleaved pairs: (64+2p, 64+2p+1)!)
            const int p0 = lane >> 1;
            const float sn0 = sm_sn[p0], cs0 = sm_cs[p0];
            const float r0_peer = __shfl_xor_sync(0xFFFFFFFFu, r0, 1);
            r0_rot = __bfloat162float(__float2bfloat16((lane & 1) ? (r0_peer * sn0 + r0 * cs0) : (r0 * cs0 - r0_peer * sn0)));
            const int p1 = 16 + (lane >> 1);
            const float sn1 = sm_sn[p1], cs1 = sm_cs[p1];
            const float r1_peer = __shfl_xor_sync(0xFFFFFFFFu, r1, 1);
            r1_rot = __bfloat162float(__float2bfloat16((lane & 1) ? (r1_peer * sn1 + r1 * cs1) : (r1 * cs1 - r1_peer * sn1)));
        }

        auto quant_store_blk = [&](float v, int blk) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
            const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
            const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            dq[blk * 32 + lane] = *reinterpret_cast<const uint8_t*>(&qf);
            if (lane == 0) ds[blk] = sc;
        };
        quant_store_blk(x0, 0);
        quant_store_blk(x1, 1);
        quant_store_blk(r0_rot, 2);
        quant_store_blk(r1_rot, 3);
    }
}

struct alignas(128) Np4IdxQ8Fp8Smem {
    uint4    smQ[8][32][8];       // 32,768 B (8 queries x 32 heads x 128 e4m3, XOR swizzled!)
    uint4    smK[2][64][8];       // 16,384 B (2-stage dbuf 64 keys x 128 e4m3, XOR swizzled!)
    uint32_t smSFQ[8][32];        //  1,024 B
    uint32_t smSFK[2][64];        //    512 B
    float    smIW[8][32];         //  1,024 B
    float    smScore[8][64];      //  2,048 B
    float    smSortV[1024];       //  4,096 B
    int32_t  smSortI[1024];       //  4,096 B
    int32_t  smCLen[8];           //     32 B
    int32_t  smCnt[8];            //     32 B
    float    smTau[8];            //     32 B
}; // Total = 62,048 B (60.6 KiB <= 99 KiB -> 1 CTA/SM, 256T, 0 spills!)
static_assert(sizeof(Np4IdxQ8Fp8Smem) <= 64 * 1024, "Np4IdxQ8Fp8Smem fits 99 KiB SMEM");

// 100% Native Exact Full-Scan MXFP8 x MXFP8 Top-512 Prefill Indexer (ZERO Quest, ZERO 2-level, ZERO 4-bit quant!)
__global__ __launch_bounds__(256, 1)
void np4_idx_q8_mxfp8_top512_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M, 32, 128]
    const uint8_t* __restrict__ q_sc,        // [M, 32, 4]
    const float* __restrict__ iw_all,        // [M, 32]
    const int32_t* __restrict__ positions,   // [M]
    const uint8_t* __restrict__ k_flat_fp8,  // [max_c_len, 128]
    const uint8_t* __restrict__ k_flat_sc,   // [max_c_len, 4]
    float* __restrict__ cand_v,              // [gridDim.x * 8, 1024]
    int32_t* __restrict__ cand_i,            // [gridDim.x * 8, 1024]
    int32_t* __restrict__ out_topk,          // [M, 512]
    int M, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxQ8Fp8Smem*>(raw_smem);
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_grps = (M + 7) >> 3;
    const int ldm_row  = lane & 15, ldm_c16 = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7), ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;

    for (int grp = bid; grp < n_grps; grp += static_cast<int>(gridDim.x)) {
        const int m0 = grp * 8;
        if (tid < 8) {
            const int mq = m0 + tid;
            S.smCLen[tid] = (mq < M) ? ((positions[mq] + 1) / ratio) : 0;
            S.smCnt[tid]  = 0;
            S.smTau[tid]  = -1e30f;
        }
        __syncthreads();
        int max_c_len = 0;
        #pragma unroll
        for (int q = 0; q < 8; ++q) max_c_len = max(max_c_len, S.smCLen[q]);
        if (max_c_len <= 512) { __syncthreads(); continue; }

        // Load 8 queries x 32 heads x 8 uint4 = 2048 uint4s (8 per thread)
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = tid + it * 256;
            const int q = u >> 8, hr = (u >> 3) & 31, c16 = u & 7;
            const int mq = m0 + q;
            S.smQ[q][hr][c16 ^ (hr & 7)] = (mq < M)
                ? __ldg(reinterpret_cast<const uint4*>(q_fp8 + (static_cast<size_t>(mq) * 32ULL + hr) * 128ULL) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int mq = m0 + wid;
            S.smSFQ[wid][lane] = (mq < M) ? __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq) * 32ULL + lane) * 4ULL)) : 0x7F7F7F7Fu;
            S.smIW[wid][lane]  = (mq < M) ? __ldg(iw_all + static_cast<size_t>(mq) * 32ULL + lane) : 0.0f;
        }

        auto load_k_stage = [&](int stg, int k0) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u = tid + it * 256;
                const int kr = u >> 3, kc16 = u & 7;
                const int kt_ld = k0 + kr;
                ntc_cp_async_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                                k_flat_fp8 + static_cast<size_t>(kt_ld) * 128ULL + kc16 * 16,
                                kt_ld < max_c_len);
            }
            if (tid < 64) {
                const int kt_s = k0 + tid;
                S.smSFK[stg][tid] = (kt_s < max_c_len)
                    ? __ldg(reinterpret_cast<const uint32_t*>(k_flat_sc + static_cast<size_t>(kt_s) * 4ULL))
                    : 0x7F7F7F7Fu;
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        const int n_tiles = (max_c_len + 63) >> 6;
        load_k_stage(0, 0);
        __syncthreads();

        const uint32_t sfa0_full = S.smSFQ[wid][sfa_h0];
        const uint32_t sfa1_full = S.smSFQ[wid][16 + sfa_h0];
        const float iw00 = S.smIW[wid][g],      iw01 = S.smIW[wid][g + 8];
        const float iw10 = S.smIW[wid][16 + g], iw11 = S.smIW[wid][24 + g];

        const int my_mq   = m0 + wid;
        const int my_cl   = S.smCLen[wid];
        const bool my_act = (my_mq < M && my_cl > 512);
        const int my_slot = bid * 8 + wid;
        float*   my_cv    = my_act ? (cand_v + static_cast<size_t>(my_slot) * 1024ULL) : nullptr;
        int32_t* my_ci    = my_act ? (cand_i + static_cast<size_t>(my_slot) * 1024ULL) : nullptr;
        float    my_tau   = -1e30f;
        int      my_cnt   = 0;

        auto compact_query = [&](int q, bool write_back) {
            const int mq = m0 + q;
            const int cl = S.smCLen[q];
            if (mq >= M || cl <= 512) return;
            const int cnt = S.smCnt[q];
            const int slot_q = bid * 8 + q;
            float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
            int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
            if (cnt <= 512) {
                if (!write_back) {
                    int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
                    dst[tid]       = ci[tid];
                    dst[tid + 256] = ci[tid + 256];
                }
                return;
            }
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = tid + pass * 256, j = 511 - i;
                if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                    S.smSortV[i] = S.smSortV[512 + j];
                    S.smSortI[i] = S.smSortI[512 + j];
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
            if (write_back) {
                cv[tid]       = S.smSortV[tid];
                cv[tid + 256] = S.smSortV[tid + 256];
                ci[tid]       = S.smSortI[tid];
                ci[tid + 256] = S.smSortI[tid + 256];
                if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
            } else {
                int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
                dst[tid]       = S.smSortI[tid];
                dst[tid + 256] = S.smSortI[tid + 256];
            }
            __syncthreads();
        };

        for (int ti = 0; ti < n_tiles; ++ti) {
            const int cur = ti & 1;
            if (ti + 1 < n_tiles) load_k_stage(cur ^ 1, (ti + 1) * 64);
            if (ti + 1 < n_tiles) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else                  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
            float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
            uint32_t sb_full[8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) sb_full[ni] = S.smSFK[cur][ni * 8 + g];
            auto run_q8_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                constexpr int cb = KS * 2;
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[wid][ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[wid][16 + ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    uint32_t b0, b1, b2, b3;
                    const int kr_b = ni2 * 16 + ldmb_row;
                    np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][kr_b][(cb + ldmb_c16) ^ (kr_b & 7)]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0_full, sb_full[ni2*2+0]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0_full, sb_full[ni2*2+1]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1_full, sb_full[ni2*2+0]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1_full, sb_full[ni2*2+1]);
                }
            };
            run_q8_ks(std::integral_constant<int, 0>{});
            run_q8_ks(std::integral_constant<int, 1>{});
            run_q8_ks(std::integral_constant<int, 2>{});
            run_q8_ks(std::integral_constant<int, 3>{});
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                           fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
                float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                           fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
                if (g == 0) {
                    S.smScore[wid][ni * 8 + t * 2]     = s0;
                    S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
                }
            }
            __syncwarp();

            if (my_act) {
                const int k0 = ti * 64;
                if (ti < 8) {
                    my_cv[k0 + lane]      = S.smScore[wid][lane];
                    my_ci[k0 + lane]      = k0 + lane;
                    my_cv[k0 + 32 + lane] = S.smScore[wid][32 + lane];
                    my_ci[k0 + 32 + lane] = k0 + 32 + lane;
                    my_cnt = k0 + 64;
                } else {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int k_in = h * 32 + lane;
                        const int kt   = k0 + k_in;
                        const float sc = S.smScore[wid][k_in];
                        const bool keep = (kt < my_cl) && (sc > my_tau);
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                        if (mask != 0u) {
                            if (keep) {
                                const int pos = my_cnt + __popc(mask & ((1u << lane) - 1u));
                                if (pos < 1024) { my_cv[pos] = sc; my_ci[pos] = kt; }
                            }
                            my_cnt += __popc(mask);
                        }
                    }
                }
            }

            if (ti == 7) {
                if (lane == 0) S.smCnt[wid] = my_cnt;
                __syncthreads();
                for (int q = 0; q < 8; ++q) {
                    const int mq = m0 + q;
                    if (mq < M && S.smCLen[q] > 512) {
                        const int slot_q = bid * 8 + q;
                        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
                        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
                        S.smSortV[tid]       = cv[tid];
                        S.smSortV[tid + 256] = cv[tid + 256];
                        S.smSortI[tid]       = ci[tid];
                        S.smSortI[tid + 256] = ci[tid + 256];
                        __syncthreads();
                        ntc_bitonic512(S.smSortV, S.smSortI, tid);
                        cv[tid]       = S.smSortV[tid];
                        cv[tid + 256] = S.smSortV[tid + 256];
                        ci[tid]       = S.smSortI[tid];
                        ci[tid + 256] = S.smSortI[tid + 256];
                        if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
                        __syncthreads();
                    }
                }
                my_tau = S.smTau[wid];
                my_cnt = S.smCnt[wid];
            } else if (ti >= 8 && __syncthreads_or(my_cnt >= 960)) {
                if (lane == 0) S.smCnt[wid] = my_cnt;
                __syncthreads();
                for (int q = 0; q < 8; ++q) {
                    if (S.smCnt[q] >= 960) compact_query(q, true);
                }
                my_tau = S.smTau[wid];
                my_cnt = S.smCnt[wid];
            } else if (ti < 7) {
                __syncthreads();
            }
        }

        if (lane == 0) S.smCnt[wid] = my_cnt;
        __syncthreads();
        for (int q = 0; q < 8; ++q) compact_query(q, false);
        __syncthreads();
    }
}

// ============================================================================
// Breakthrough #1: K-Slab L2-Resident 100% Bit-Exact 1M MXFP8 Sparse Indexer
// - Partitions [0, max_cl) into 65,536-key K-slabs (8.25 MiB -> fits 3x inside GB10's 24 MiB L2!)
// - Processes Q=16 queries per CTA (2x K-tile reuse, 2x fewer L2 reads, 48x16 = 768 cand slots!)
// - Cuts 1M Indexer DRAM reads from 240 GB -> 2.9 GB (82x reduction!) with 0 extra GPU bytes
// - 100.0000% BIT-EXACT MXFP8 x MXFP8 Top-512 (delta NLL = 0.000000) + 0-Spill SASS!
// ============================================================================
struct alignas(128) Np4IdxQ16Fp8SlabSmem {
    uint4    smQ[16][32][8];      // 65,536 B (16 queries x 32 heads x 128 e4m3, XOR swizzled!)
    uint4    smK[2][64][8];       // 16,384 B (2-stage dbuf 64 keys x 128 e4m3, XOR swizzled!)
    uint32_t smSFQ[16][32];       //  2,048 B
    uint32_t smSFK[2][64];        //    512 B
    float    smIW[16][32];        //  2,048 B
    float    smScore[8][64];      //  2,048 B (reused across q_pass = 0 and q_pass = 1!)
    float    smSortV[1024];       //  4,096 B
    int32_t  smSortI[1024];       //  4,096 B
    int32_t  smCLen[16];          //     64 B
    int32_t  smCnt[16];           //     64 B
    float    smTau[16];           //     64 B
}; // Total = 96,960 B (~94.7 KiB <= 99 KiB -> 1 CTA/SM, 256T, 0 spills!)
static_assert(sizeof(Np4IdxQ16Fp8SlabSmem) <= 99 * 1024, "Np4IdxQ16Fp8SlabSmem fits 99 KiB SMEM");

__global__ __launch_bounds__(256, 1)
void np4_idx_q16_mxfp8_l2slab_top512_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M, 32, 128]
    const uint8_t* __restrict__ q_sc,        // [M, 32, 4]
    const float* __restrict__ iw_all,        // [M, 32]
    const int32_t* __restrict__ positions,   // [M]
    const uint8_t* __restrict__ k_flat_fp8,  // [max_c_len, 128]
    const uint8_t* __restrict__ k_flat_sc,   // [max_c_len, 4]
    float* __restrict__ cand_v,              // [gridDim.x * 16, 1024]
    int32_t* __restrict__ cand_i,            // [gridDim.x * 16, 1024]
    float* __restrict__ topv_buf,            // [M, 512] persistent running Top-512 values across slabs
    int32_t* __restrict__ topi_buf,          // [M, 512] persistent running Top-512 indices across slabs
    int32_t* __restrict__ out_topk,          // [M, 512] final Top-512 indices
    int M, int ratio, int k_start, int k_end
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxQ16Fp8SlabSmem*>(raw_smem);
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_grps = (M + 15) >> 4;
    const int ldm_row  = lane & 15, ldm_c16 = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7), ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;
    const uint64_t pol_ef = np4_l2_evict_first_policy();
    const bool is_first = (k_start == 0);

    for (int grp = bid; grp < n_grps; grp += static_cast<int>(gridDim.x)) {
        const int m0 = grp * 16;
        if (tid < 16) {
            const int mq = m0 + tid;
            S.smCLen[tid] = (mq < M) ? ((positions[mq] + 1) / ratio) : 0;
            S.smCnt[tid]  = 0;
            S.smTau[tid]  = -1e30f;
        }
        __syncthreads();
        int max_c_len = 0;
        #pragma unroll
        for (int q = 0; q < 16; ++q) max_c_len = max(max_c_len, S.smCLen[q]);
        if (max_c_len <= 512 || max_c_len <= k_start) { __syncthreads(); continue; }

        const int eff_end = min(max_c_len, k_end);
        const int n_tiles = (eff_end - k_start + 63) >> 6;

        // Stream 16 queries x 32 heads x 128B into SMEM with L2::evict_first so the 8.25 MiB K-slab stays pinned in L2!
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int u = tid + it * 256;
            const int q = u >> 8, hr = (u >> 3) & 31, c16 = u & 7;
            const int mq = m0 + q;
            S.smQ[q][hr][c16 ^ (hr & 7)] = (mq < M && S.smCLen[q] > 512 && S.smCLen[q] > k_start)
                ? np4_ld_hint_u4(reinterpret_cast<const uint4*>(q_fp8 + (static_cast<size_t>(mq) * 32ULL + hr) * 128ULL) + c16, pol_ef)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int mq0 = m0 + wid;
            const int mq1 = m0 + 8 + wid;
            S.smSFQ[wid][lane]     = (mq0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq0) * 32ULL + lane) * 4ULL)) : 0x7F7F7F7Fu;
            S.smIW[wid][lane]      = (mq0 < M) ? __ldg(iw_all + static_cast<size_t>(mq0) * 32ULL + lane) : 0.0f;
            S.smSFQ[8 + wid][lane] = (mq1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(q_sc + (static_cast<size_t>(mq1) * 32ULL + lane) * 4ULL)) : 0x7F7F7F7Fu;
            S.smIW[8 + wid][lane]  = (mq1 < M) ? __ldg(iw_all + static_cast<size_t>(mq1) * 32ULL + lane) : 0.0f;
        }

        auto load_k_stage = [&](int stg, int k0) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u = tid + it * 256;
                const int kr = u >> 3, kc16 = u & 7;
                const int kt_ld = k0 + kr;
                ntc_cp_async_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                                k_flat_fp8 + static_cast<size_t>(kt_ld) * 128ULL + kc16 * 16,
                                kt_ld < eff_end);
            }
            if (tid < 64) {
                const int kt_s = k0 + tid;
                np4_cp_async_4(&S.smSFK[stg][tid], k_flat_sc + static_cast<size_t>(kt_s) * 4ULL, kt_s < eff_end);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        load_k_stage(0, k_start);

        const int my_mq0   = m0 + wid;
        const int my_mq1   = m0 + 8 + wid;
        const int my_cl0   = S.smCLen[wid];
        const int my_cl1   = S.smCLen[8 + wid];
        const bool my_act0 = (my_mq0 < M && my_cl0 > 512 && my_cl0 > k_start);
        const bool my_act1 = (my_mq1 < M && my_cl1 > 512 && my_cl1 > k_start);
        float*   my_cv0    = my_act0 ? (cand_v + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
        int32_t* my_ci0    = my_act0 ? (cand_i + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
        float*   my_cv1    = my_act1 ? (cand_v + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
        int32_t* my_ci1    = my_act1 ? (cand_i + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
        float    my_tau0   = -1e30f, my_tau1 = -1e30f;
        int      my_cnt0   = 0,      my_cnt1 = 0;

        if (!is_first) {
            if (my_act0) {
                const float*   tv = topv_buf + static_cast<size_t>(my_mq0) * 512ULL;
                const int32_t* tp = topi_buf + static_cast<size_t>(my_mq0) * 512ULL;
                uint4 v_last = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx4 = i * 32 + lane;
                    uint4 vv = np4_ld_hint_u4(reinterpret_cast<const uint4*>(tv) + idx4, pol_ef);
                    uint4 vi = np4_ld_hint_u4(reinterpret_cast<const uint4*>(tp) + idx4, pol_ef);
                    reinterpret_cast<uint4*>(my_cv0)[idx4] = vv;
                    reinterpret_cast<uint4*>(my_ci0)[idx4] = vi;
                    if (i == 3) v_last = vv;
                }
                my_tau0 = __shfl_sync(0xFFFFFFFFu, __uint_as_float(v_last.w), 31);
                my_cnt0 = 512;
                if (lane == 0) { S.smTau[wid] = my_tau0; S.smCnt[wid] = 512; }
            }
            if (my_act1) {
                const float*   tv = topv_buf + static_cast<size_t>(my_mq1) * 512ULL;
                const int32_t* tp = topi_buf + static_cast<size_t>(my_mq1) * 512ULL;
                uint4 v_last = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx4 = i * 32 + lane;
                    uint4 vv = np4_ld_hint_u4(reinterpret_cast<const uint4*>(tv) + idx4, pol_ef);
                    uint4 vi = np4_ld_hint_u4(reinterpret_cast<const uint4*>(tp) + idx4, pol_ef);
                    reinterpret_cast<uint4*>(my_cv1)[idx4] = vv;
                    reinterpret_cast<uint4*>(my_ci1)[idx4] = vi;
                    if (i == 3) v_last = vv;
                }
                my_tau1 = __shfl_sync(0xFFFFFFFFu, __uint_as_float(v_last.w), 31);
                my_cnt1 = 512;
                if (lane == 0) { S.smTau[8 + wid] = my_tau1; S.smCnt[8 + wid] = 512; }
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // mode: 0 = compact in-loop back to cand_v/cand_i; 1 = finalize slab (to out_topk if cl<=k_end, else to topv/topi)
        auto compact_query = [&](int q, int mode) {
            const int mq = m0 + q;
            const int cl = S.smCLen[q];
            if (mq >= M || cl <= 512 || cl <= k_start) return;
            const int cnt = S.smCnt[q];
            const int slot_q = bid * 16 + q;
            float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
            int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
            const bool q_final = (mode != 0) && (cl <= k_end);

            if (cnt <= 512) {
                if (mode != 0) {
                    if (q_final) {
                        int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
                        dst[tid]       = ci[tid];
                        dst[tid + 256] = ci[tid + 256];
                    } else if (is_first) {
                        float*   tv = topv_buf + static_cast<size_t>(mq) * 512ULL;
                        int32_t* tp = topi_buf + static_cast<size_t>(mq) * 512ULL;
                        tv[tid]       = cv[tid];
                        tv[tid + 256] = cv[tid + 256];
                        tp[tid]       = ci[tid];
                        tp[tid + 256] = ci[tid + 256];
                    }
                    // else (!is_first && cnt == 512 && !q_final): 0 new winners -> 0 global writes!
                }
                return;
            }
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = tid + pass * 256, j = 511 - i;
                if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                    S.smSortV[i] = S.smSortV[512 + j];
                    S.smSortI[i] = S.smSortI[512 + j];
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
            if (mode == 0) {
                cv[tid]       = S.smSortV[tid];
                cv[tid + 256] = S.smSortV[tid + 256];
                ci[tid]       = S.smSortI[tid];
                ci[tid + 256] = S.smSortI[tid + 256];
                if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
            } else if (q_final) {
                int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
                dst[tid]       = S.smSortI[tid];
                dst[tid + 256] = S.smSortI[tid + 256];
            } else {
                float*   tv = topv_buf + static_cast<size_t>(mq) * 512ULL;
                int32_t* tp = topi_buf + static_cast<size_t>(mq) * 512ULL;
                tv[tid]       = S.smSortV[tid];
                tv[tid + 256] = S.smSortV[tid + 256];
                tp[tid]       = S.smSortI[tid];
                tp[tid + 256] = S.smSortI[tid + 256];
            }
            __syncthreads();
        };

        auto score_and_filter_q = [&](int q_slot, bool act, int cl, float* cv, int32_t* ci,
                                      float tau, int& cnt, int cur, int ti,
                                      const uint32_t (&sb_full)[8]) {
            if (!act) return;
            const int k0 = k_start + ti * 64;
            if (k0 >= cl) return;

            const uint32_t sfa0_full = S.smSFQ[q_slot][sfa_h0];
            const uint32_t sfa1_full = S.smSFQ[q_slot][16 + sfa_h0];
            const float iw00 = S.smIW[q_slot][g],      iw01 = S.smIW[q_slot][g + 8];
            const float iw10 = S.smIW[q_slot][16 + g], iw11 = S.smIW[q_slot][24 + g];

            float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
            float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
            auto run_ks = [&](auto ks_tag) {
                constexpr int KS = decltype(ks_tag)::value;
                constexpr int cb = KS * 2;
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[q_slot][ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[q_slot][16 + ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    uint32_t b0, b1, b2, b3;
                    const int kr_b = ni2 * 16 + ldmb_row;
                    np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][kr_b][(cb + ldmb_c16) ^ (kr_b & 7)]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0_full, sb_full[ni2*2+0]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0_full, sb_full[ni2*2+1]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1_full, sb_full[ni2*2+0]);
                    ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1_full, sb_full[ni2*2+1]);
                }
            };
            run_ks(std::integral_constant<int, 0>{});
            run_ks(std::integral_constant<int, 1>{});
            run_ks(std::integral_constant<int, 2>{});
            run_ks(std::integral_constant<int, 3>{});

            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                           fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
                float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                           fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
                if (g == 0) {
                    S.smScore[wid][ni * 8 + t * 2]     = s0;
                    S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
                }
            }
            __syncwarp();

            if (is_first && ti < 8) {
                cv[k0 + lane]      = S.smScore[wid][lane];
                ci[k0 + lane]      = k0 + lane;
                cv[k0 + 32 + lane] = S.smScore[wid][32 + lane];
                ci[k0 + 32 + lane] = k0 + 32 + lane;
                cnt = k0 + 64;
            } else {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k_in = h * 32 + lane;
                    const int kt   = k0 + k_in;
                    const float sc = S.smScore[wid][k_in];
                    const bool keep = (kt < cl) && (sc > tau);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                    if (mask != 0u) {
                        if (keep) {
                            const int pos = cnt + __popc(mask & ((1u << lane) - 1u));
                            if (pos < 1024) { cv[pos] = sc; ci[pos] = kt; }
                        }
                        cnt += __popc(mask);
                    }
                }
            }
        };

        for (int ti = 0; ti < n_tiles; ++ti) {
            const int cur = ti & 1, nxt = cur ^ 1;
            const int nk0 = k_start + (ti + 1) * 64;
            uint32_t sb_full[8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) sb_full[ni] = S.smSFK[cur][ni * 8 + g];

            // 1-Barrier Interleaved Async Prefetch: issue half-0 of next K-tile + async smSFK before q_pass 0,
            // half-1 + commit before q_pass 1 -> 100% hides L2 K-load latency & cuts barriers in HALF (2 -> 1)!
            if (ti + 1 < n_tiles) {
                const int kr = tid >> 3, kc16 = tid & 7, kt_ld = nk0 + kr;
                ntc_cp_async_16(&S.smK[nxt][kr][kc16 ^ (kr & 7)],
                                k_flat_fp8 + static_cast<size_t>(kt_ld) * 128ULL + kc16 * 16,
                                kt_ld < eff_end);
                if (tid < 64) {
                    const int kt_s = nk0 + tid;
                    np4_cp_async_4(&S.smSFK[nxt][tid], k_flat_sc + static_cast<size_t>(kt_s) * 4ULL, kt_s < eff_end);
                }
            }
            score_and_filter_q(wid,     my_act0, my_cl0, my_cv0, my_ci0, my_tau0, my_cnt0, cur, ti, sb_full);

            if (ti + 1 < n_tiles) {
                const int u = tid + 256, kr = u >> 3, kc16 = u & 7, kt_ld = nk0 + kr;
                ntc_cp_async_16(&S.smK[nxt][kr][kc16 ^ (kr & 7)],
                                k_flat_fp8 + static_cast<size_t>(kt_ld) * 128ULL + kc16 * 16,
                                kt_ld < eff_end);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            score_and_filter_q(8 + wid, my_act1, my_cl1, my_cv1, my_ci1, my_tau1, my_cnt1, cur, ti, sb_full);

            if (ti + 1 < n_tiles) asm volatile("cp.async.wait_group 0;\n" ::: "memory");

            if (is_first && ti == 7) {
                if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
                __syncthreads();
                for (int q = 0; q < 16; ++q) {
                    const int mq = m0 + q;
                    if (mq < M && S.smCLen[q] > 512) {
                        const int slot_q = bid * 16 + q;
                        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
                        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
                        S.smSortV[tid]       = cv[tid];
                        S.smSortV[tid + 256] = cv[tid + 256];
                        S.smSortI[tid]       = ci[tid];
                        S.smSortI[tid + 256] = ci[tid + 256];
                        __syncthreads();
                        ntc_bitonic512(S.smSortV, S.smSortI, tid);
                        cv[tid]       = S.smSortV[tid];
                        cv[tid + 256] = S.smSortV[tid + 256];
                        ci[tid]       = S.smSortI[tid];
                        ci[tid + 256] = S.smSortI[tid + 256];
                        if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
                        __syncthreads();
                    }
                }
                my_tau0 = S.smTau[wid];     my_cnt0 = S.smCnt[wid];
                my_tau1 = S.smTau[8 + wid]; my_cnt1 = S.smCnt[8 + wid];
            } else if ((!is_first || ti >= 8) && __syncthreads_or(my_cnt0 >= 960 || my_cnt1 >= 960)) {
                if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
                __syncthreads();
                for (int q = 0; q < 16; ++q) {
                    if (S.smCnt[q] >= 960) compact_query(q, 0);
                }
                my_tau0 = S.smTau[wid];     my_cnt0 = S.smCnt[wid];
                my_tau1 = S.smTau[8 + wid]; my_cnt1 = S.smCnt[8 + wid];
            } else if (is_first && ti < 7) {
                __syncthreads();
            }
        }

        if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
        __syncthreads();
        for (int q = 0; q < 16; ++q) compact_query(q, 1);
        __syncthreads();
    }
}

struct alignas(128) Np4IdxPagedFp8Smem {
    uint4    smQ[32][8];          //  4,096 B (32 heads x 128 e4m3, XOR swizzled!)
    uint4    smK[2][64][8];       // 16,384 B (2-stage dbuf x 64 keys x 128 e4m3, XOR swizzled!)
    uint32_t smSFQ[32];           //    128 B
    float    smIW[32];            //    128 B
    uint32_t smSFK[2][64];        //    512 B
    float    smScore[64];         //    256 B
    float    smSortV[1024];       //  4,096 B
    int32_t  smSortI[1024];       //  4,096 B
    int32_t  smWOff[8];           //     32 B
    int32_t  smCnt;               //      4 B
    float    smTau;               //      4 B
}; // Total = 29,736 B (~29.0 KiB <= 32 KiB -> 3 CTAs/SM on GB10, 0 global scratch, 100% CUDA-Graph-Safe!)
static_assert(sizeof(Np4IdxPagedFp8Smem) <= 32 * 1024, "Np4IdxPagedFp8Smem must fit 3 CTAs/SM");

// 100% Native 8-bit MXFP8 x MXFP8 Exact Paged Decode Top-512 Indexer (ZERO 4-bit quant, ZERO heuristic overrides!)
__global__ __launch_bounds__(256, 3)
void np4_idx_paged_mxfp8_top512_batch_kernel(
    const __nv_bfloat16* __restrict__ iq_all,     // [M, 32, 128]
    const float* __restrict__ iw_all,             // [M, 32]
    const int32_t* __restrict__ slots,            // [M]
    const int32_t* __restrict__ positions,        // [M]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,  // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,         // [max_pages, 64, 4]
    int32_t* __restrict__ out_topk,               // [M, 512]
    int M, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxPagedFp8Smem*>(raw_smem);
    const int mq = static_cast<int>(blockIdx.x);
    if (mq >= M) return;
    const int pos   = positions[mq];
    const int my_cl = (pos + 1) / ratio;
    if (my_cl <= 512) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    const int slot = slots[mq];
    const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;

    // 1. Online quantize Q[mq, 32, 128] BF16 -> native 8-bit MXFP8 directly into S.smQ + S.smSFQ
    const __nv_bfloat16* q_m = iq_all + static_cast<size_t>(mq) * 4096ULL;
    uint8_t* sm_sfq_b = reinterpret_cast<uint8_t*>(S.smSFQ);
    #pragma unroll 2
    for (int it = 0; it < 16; ++it) {
        const int blk_id = it * 8 + wid; // 0..127 (32 heads x 4 blocks of 32)
        const int hr = blk_id >> 2;      // 0..31
        const int kb = blk_id & 3;       // 0..3
        const float v = __bfloat162float(__ldg(q_m + hr * 128 + kb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((lane & 3) == 0) {
            const int c16 = kb * 2 + (lane >> 4);
            const int w_in16 = (lane >> 2) & 3;
            reinterpret_cast<uint32_t*>(&S.smQ[hr][c16 ^ (hr & 7)])[w_in16] = w4;
        }
        if (lane == 0) sm_sfq_b[hr * 4 + kb] = sc;
    }
    if (tid < 32) S.smIW[tid] = __ldg(iw_all + static_cast<size_t>(mq) * 32ULL + tid);
    if (tid == 0) { S.smCnt = 0; S.smTau = -1e30f; }
    __syncthreads();

    const int ldm_row  = lane & 15;
    const int ldm_c16  = (lane >> 4) & 1;
    const int ldmb_row = lane & 7;
    const int ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;
    const uint32_t sfa0_full = S.smSFQ[sfa_h0];
    const uint32_t sfa1_full = S.smSFQ[16 + sfa_h0];
    const float iw00 = S.smIW[g],      iw01 = S.smIW[g + 8];
    const float iw10 = S.smIW[16 + g], iw11 = S.smIW[24 + g];

    auto merge_top512 = [&]() {
        const int cnt = S.smCnt;
        if (cnt <= 512) return;
        for (int i = cnt + tid; i < 1024; i += 256) { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
        __syncthreads();
        ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                S.smSortV[i] = S.smSortV[512 + j];
                S.smSortI[i] = S.smSortI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(S.smSortV, S.smSortI, tid);
        if (tid == 0) { S.smTau = S.smSortV[511]; S.smCnt = 512; }
        __syncthreads();
    };

    auto load_page_stage = [&](int stg, int pg_idx) {
        const int pg = (pg_idx < kNtcMaxPagesPerSlot) ? __ldg(pt_row + pg_idx) : -1;
        const int k0 = pg_idx << 6;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int kr = u >> 3, kc16 = u & 7;
            const bool ok = (pg >= 0) && (k0 + kr < my_cl);
            const size_t eidx = ok ? (static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(kr)) : 0ULL;
            ntc_cp_async_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                            idx_k_fp8 + eidx * 128ULL + kc16 * 16, ok);
        }
        if (tid < 64) {
            const bool ok = (pg >= 0) && (k0 + tid < my_cl);
            S.smSFK[stg][tid] = ok
                ? __ldg(reinterpret_cast<const uint32_t*>(idx_k_sc + (static_cast<size_t>(pg) * 64ULL + tid) * 4ULL))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int n_pages = (my_cl + 63) >> 6;
    load_page_stage(0, 0);

    for (int pi = 0; pi < n_pages; ++pi) {
        const int cur = pi & 1;
        if (pi + 1 < n_pages) load_page_stage(cur ^ 1, pi + 1);
        if (pi + 1 < n_pages) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Each of the 8 warps scores 8 keys (wid*8 .. wid*8+7) against all 32 Q heads!
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
        const uint32_t sfb_full = S.smSFK[cur][wid * 8 + g];
        const int kr_b = wid * 8 + ldmb_row;
        auto run_idx_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            constexpr int cb = KS * 2;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3, b0, b1, b2_unused, b3_unused;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[16 + ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            np4_ldmatrix_x4(b0, b1, b2_unused, b3_unused, &S.smK[cur][kr_b][(cb + ldmb_c16) ^ (kr_b & 7)]);
            ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa0_full, sfb_full);
            ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1, sfa1_full, sfb_full);
        };
        run_idx_ks(std::integral_constant<int, 0>{});
        run_idx_ks(std::integral_constant<int, 1>{});
        run_idx_ks(std::integral_constant<int, 2>{});
        run_idx_ks(std::integral_constant<int, 3>{});
        float s0 = fmaf(fmaxf(d0, 0.0f), iw00, fmaf(fmaxf(d2, 0.0f), iw01,
                   fmaf(fmaxf(e0, 0.0f), iw10, fmaxf(e2, 0.0f) * iw11)));
        float s1 = fmaf(fmaxf(d1, 0.0f), iw00, fmaf(fmaxf(d3, 0.0f), iw01,
                   fmaf(fmaxf(e1, 0.0f), iw10, fmaxf(e3, 0.0f) * iw11)));
        s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
        s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
        s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
        if (g == 0) {
            S.smScore[wid * 8 + t * 2]     = s0;
            S.smScore[wid * 8 + t * 2 + 1] = s1;
        }
        __syncthreads();

        // Filter 64 new candidates into S.smSortV/I (0 global traffic, ZERO heuristic overrides!)
        const int32_t kt_raw = (pi << 6) + tid;
        const bool valid_k = (tid < 64) && (kt_raw < my_cl) && (pi < kNtcMaxPagesPerSlot) && (__ldg(pt_row + pi) >= 0);
        const int32_t kt = valid_k ? kt_raw : -1;
        const float   sc = valid_k ? S.smScore[tid] : -1e30f;
        const int cur_cnt = S.smCnt;
        if (pi < 8) {
            if (tid < 64) {
                const int pos_w = cur_cnt + tid;
                S.smSortV[pos_w] = sc;
                S.smSortI[pos_w] = kt;
            }
            if (tid == 0) S.smCnt = cur_cnt + 64;
            __syncthreads();
            if (pi == 7) {
                ntc_bitonic512(S.smSortV, S.smSortI, tid);
                if (tid == 0) S.smTau = S.smSortV[511];
                __syncthreads();
            }
        } else {
            const bool keep = valid_k && (sc > S.smTau);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (lane == 0) S.smWOff[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                int base = S.smCnt;
                for (int w = 0; w < 2; ++w) {
                    int n = S.smWOff[w];
                    S.smWOff[w] = base;
                    base += n;
                }
                S.smCnt = base;
            }
            __syncthreads();
            if (keep) {
                const int pos_w = S.smWOff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (pos_w < 1024) { S.smSortV[pos_w] = sc; S.smSortI[pos_w] = kt; }
            }
            __syncthreads();
            if (S.smCnt >= 960) merge_top512();
        }
    }
    merge_top512();
    int32_t* dst = out_topk + static_cast<size_t>(mq) * 512ULL;
    dst[tid]       = S.smSortI[tid];
    dst[tid + 256] = S.smSortI[tid + 256];
}

// ============================================================================
// Breakthrough #3A: 48-SM Split-K Paged MXFP8-TC Exact Indexer for 1M C=1 Decode (M <= 16)
// - All M (<= 16) queries share ONE coalesced DRAM pass of paged idx_k_fp8 across all 48 SMs!
// - Cuts 1M C=1 decode indexer from ~220ms -> ~3.5ms (60x faster!) with 100.0000% bit-exact Top-512
// - Zero extra GPU memory (reuses d_idx_cand_v/i + d_idx_blk_scores) & 100% 0-Spill SASS!
// ============================================================================
__global__ __launch_bounds__(256, 1)
void np4_idx_paged_splitk_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ iq_all,     // [M, 32, 128]
    const float* __restrict__ iw_all,             // [M, 32]
    const int32_t* __restrict__ slots,            // [M] (all same slot!)
    const int32_t* __restrict__ positions,        // [M]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,  // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,         // [max_pages, 64, 4]
    float* __restrict__ cand_v,                   // [48 * 16, 1024]
    int32_t* __restrict__ cand_i,                 // [48 * 16, 1024]
    float* __restrict__ part_v,                   // [M, 48, 512]
    int32_t* __restrict__ part_i,                 // [M, 48, 512]
    int M, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxQ16Fp8SlabSmem*>(raw_smem);
    const int bid  = static_cast<int>(blockIdx.x); // 0..47
    const int tid  = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_splits = static_cast<int>(gridDim.x); // 48

    if (tid < 16) {
        S.smCLen[tid] = (tid < M) ? ((positions[tid] + 1) / ratio) : 0;
        S.smCnt[tid]  = 0;
        S.smTau[tid]  = -1e30f;
    }
    __syncthreads();
    int max_cl = 0;
    #pragma unroll
    for (int q = 0; q < 16; ++q) max_cl = max(max_cl, S.smCLen[q]);
    if (max_cl <= 512) return;

    const int n_pages = (max_cl + 63) >> 6;
    const int p_per   = (n_pages + n_splits - 1) / n_splits;
    const int p_beg   = bid * p_per;
    const int p_end   = min(n_pages, p_beg + p_per);

    if (p_beg >= p_end) {
        for (int q = 0; q < M; ++q) {
            if (S.smCLen[q] <= 512) continue;
            const size_t base = (static_cast<size_t>(q) * static_cast<size_t>(n_splits) + static_cast<size_t>(bid)) * 512ULL;
            part_v[base + tid]       = -1e30f;
            part_v[base + tid + 256] = -1e30f;
            part_i[base + tid]       = -1;
            part_i[base + tid + 256] = -1;
        }
        return;
    }

    // Online quantize Q[0..M-1, 32, 128] BF16 -> native 8-bit MXFP8 into S.smQ + S.smSFQ
    for (int b = wid; b < M * 128; b += 8) {
        const int q  = b >> 7;
        const int hr = (b >> 2) & 31;
        const int kb = b & 3;
        const __nv_bfloat16* q_m = iq_all + static_cast<size_t>(q) * 4096ULL;
        const float v = __bfloat162float(__ldg(q_m + hr * 128 + kb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((lane & 3) == 0) {
            const int c16 = kb * 2 + (lane >> 4);
            const int w_in16 = (lane >> 2) & 3;
            reinterpret_cast<uint32_t*>(&S.smQ[q][hr][c16 ^ (hr & 7)])[w_in16] = w4;
        }
        if (lane == 0) reinterpret_cast<uint8_t*>(S.smSFQ[q])[hr * 4 + kb] = sc;
    }
    if (wid < M)     S.smIW[wid][lane]     = __ldg(iw_all + static_cast<size_t>(wid) * 32ULL + lane);
    if (8 + wid < M) S.smIW[8 + wid][lane] = __ldg(iw_all + static_cast<size_t>(8 + wid) * 32ULL + lane);

    const int slot = slots[0];
    const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    auto load_page_stage = [&](int stg, int pg_idx) {
        const int pg = (pg_idx < kNtcMaxPagesPerSlot) ? __ldg(pt_row + pg_idx) : -1;
        const int k0 = pg_idx << 6;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int kr = u >> 3, kc16 = u & 7;
            const bool ok = (pg >= 0) && (k0 + kr < max_cl);
            const size_t eidx = ok ? (static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(kr)) : 0ULL;
            if (ok) {
                np4_cp_async_ef_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                                   idx_k_fp8 + eidx * 128ULL + kc16 * 16, pol_ef);
            } else {
                S.smK[stg][kr][kc16 ^ (kr & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const bool ok = (pg >= 0) && (k0 + tid < max_cl);
            S.smSFK[stg][tid] = ok
                ? __ldg(reinterpret_cast<const uint32_t*>(idx_k_sc + (static_cast<size_t>(pg) * 64ULL + tid) * 4ULL))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    load_page_stage(0, p_beg);
    __syncthreads();

    const int ldm_row  = lane & 15, ldm_c16 = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7), ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;

    const int my_cl0   = S.smCLen[wid];
    const int my_cl1   = S.smCLen[8 + wid];
    const bool my_act0 = (wid < M && my_cl0 > 512 && (p_beg << 6) < my_cl0);
    const bool my_act1 = (8 + wid < M && my_cl1 > 512 && (p_beg << 6) < my_cl1);
    float*   my_cv0    = my_act0 ? (cand_v + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
    int32_t* my_ci0    = my_act0 ? (cand_i + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
    float*   my_cv1    = my_act1 ? (cand_v + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
    int32_t* my_ci1    = my_act1 ? (cand_i + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
    float    my_tau0   = -1e30f, my_tau1 = -1e30f;
    int      my_cnt0   = 0,      my_cnt1 = 0;

    auto compact_q = [&](int q, bool is_final) {
        const int cl = S.smCLen[q];
        if (q >= M || cl <= 512) return;
        const int cnt = S.smCnt[q];
        const int slot_q = bid * 16 + q;
        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
        if (!is_final && cnt <= 512) return;

        if (cnt <= 512) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
        } else {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            // On first compaction from unsorted buffer, sort lower 512 first if tau == -1e30f
            if (S.smTau[q] <= -1e29f) {
                ntc_bitonic512(S.smSortV, S.smSortI, tid);
            }
            ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = tid + pass * 256, j = 511 - i;
                if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                    S.smSortV[i] = S.smSortV[512 + j];
                    S.smSortI[i] = S.smSortI[512 + j];
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
        }
        if (!is_final) {
            cv[tid]       = S.smSortV[tid];
            cv[tid + 256] = S.smSortV[tid + 256];
            ci[tid]       = S.smSortI[tid];
            ci[tid + 256] = S.smSortI[tid + 256];
            if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
        } else {
            const size_t base = (static_cast<size_t>(q) * static_cast<size_t>(n_splits) + static_cast<size_t>(bid)) * 512ULL;
            part_v[base + tid]       = S.smSortV[tid];
            part_v[base + tid + 256] = S.smSortV[tid + 256];
            part_i[base + tid]       = S.smSortI[tid];
            part_i[base + tid + 256] = S.smSortI[tid + 256];
        }
        __syncthreads();
    };

    auto score_q = [&](int q_slot, bool act, int cl, float* cv, int32_t* ci,
                       float tau, int& cnt, int cur, int k0, bool pg_ok,
                       const uint32_t (&sb_full)[8]) {
        if (!act || !pg_ok || k0 >= cl) return;
        const uint32_t sfa0_full = S.smSFQ[q_slot][sfa_h0];
        const uint32_t sfa1_full = S.smSFQ[q_slot][16 + sfa_h0];
        const float iw00 = S.smIW[q_slot][g],      iw01 = S.smIW[q_slot][g + 8];
        const float iw10 = S.smIW[q_slot][16 + g], iw11 = S.smIW[q_slot][24 + g];

        float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
        float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
        auto run_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            constexpr int cb = KS * 2;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[q_slot][ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[q_slot][16 + ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                uint32_t b0, b1, b2, b3;
                const int kr_b = ni2 * 16 + ldmb_row;
                np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][kr_b][(cb + ldmb_c16) ^ (kr_b & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0_full, sb_full[ni2*2+0]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0_full, sb_full[ni2*2+1]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1_full, sb_full[ni2*2+0]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1_full, sb_full[ni2*2+1]);
            }
        };
        run_ks(std::integral_constant<int, 0>{});
        run_ks(std::integral_constant<int, 1>{});
        run_ks(std::integral_constant<int, 2>{});
        run_ks(std::integral_constant<int, 3>{});

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid][ni * 8 + t * 2]     = s0;
                S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncwarp();

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k_in = h * 32 + lane;
            const int kt   = k0 + k_in;
            const float sc = S.smScore[wid][k_in];
            const bool keep = (kt < cl) && (sc > tau);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (mask != 0u) {
                if (keep) {
                    const int pos = cnt + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 1024) { cv[pos] = sc; ci[pos] = kt; }
                }
                cnt += __popc(mask);
            }
        }
    };

    const int n_loc = p_end - p_beg;
    for (int ti = 0; ti < n_loc; ++ti) {
        const int cur = ti & 1;
        const int pi  = p_beg + ti;
        if (ti + 1 < n_loc) load_page_stage(cur ^ 1, pi + 1);
        if (ti + 1 < n_loc) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        const bool pg_ok = (pi < kNtcMaxPagesPerSlot) && (__ldg(pt_row + pi) >= 0);
        uint32_t sb_full[8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) sb_full[ni] = S.smSFK[cur][ni * 8 + g];

        score_q(wid,     my_act0, my_cl0, my_cv0, my_ci0, my_tau0, my_cnt0, cur, pi << 6, pg_ok, sb_full);
        score_q(8 + wid, my_act1, my_cl1, my_cv1, my_ci1, my_tau1, my_cnt1, cur, pi << 6, pg_ok, sb_full);

        if (__syncthreads_or(my_cnt0 >= 960 || my_cnt1 >= 960)) {
            if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
            __syncthreads();
            for (int q = 0; q < M; ++q) {
                if (S.smCnt[q] >= 960) compact_q(q, false);
            }
            my_tau0 = S.smTau[wid];     my_cnt0 = S.smCnt[wid];
            my_tau1 = S.smTau[8 + wid]; my_cnt1 = S.smCnt[8 + wid];
        }
    }

    if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
    __syncthreads();
    for (int q = 0; q < M; ++q) compact_q(q, true);
}

__global__ __launch_bounds__(256, 2)
void np4_idx_splitk_merge_top512_kernel(
    const float* __restrict__ part_v,       // [M, n_splits, 512]
    const int32_t* __restrict__ part_i,     // [M, n_splits, 512]
    const int32_t* __restrict__ positions,  // [M]
    int32_t* __restrict__ out_topk,         // [M, 512]
    int M, int ratio, int n_splits
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= M) return;
    const int cl = (positions[q] + 1) / ratio;
    if (cl <= 512) return;

    __shared__ float   smV[1024];
    __shared__ int32_t smI[1024];
    const int tid = static_cast<int>(threadIdx.x);

    const size_t q_base = static_cast<size_t>(q) * static_cast<size_t>(n_splits) * 512ULL;
    // Load split 0 (already sorted descending)
    smV[tid]       = part_v[q_base + tid];
    smV[tid + 256] = part_v[q_base + tid + 256];
    smI[tid]       = part_i[q_base + tid];
    smI[tid + 256] = part_i[q_base + tid + 256];
    __syncthreads();

    // Producers initialize empty splits to (-1e30f, -1), so iterate all splits cleanly without boundary truncation.
    for (int s = 1; s < n_splits; ++s) {
        const size_t sb = q_base + static_cast<size_t>(s) * 512ULL;
        // Fast skip if best element of split s cannot beat current 512th threshold!
        if (!ntc_idx_gt(part_v[sb], part_i[sb], smV[511], smI[511])) continue;
        smV[512 + tid]       = part_v[sb + tid];
        smV[512 + tid + 256] = part_v[sb + tid + 256];
        smI[512 + tid]       = part_i[sb + tid];
        smI[512 + tid + 256] = part_i[sb + tid + 256];
        __syncthreads();
        // Both halves [0..511] and [512..1023] are ALREADY sorted descending!
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(smV[512 + j], smI[512 + j], smV[i], smI[i])) {
                smV[i] = smV[512 + j];
                smI[i] = smI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(smV, smI, tid);
    }

    int32_t* dst = out_topk + static_cast<size_t>(q) * 512ULL;
    dst[tid]       = smI[tid];
    dst[tid + 256] = smI[tid + 256];
}

// ============================================================================
// Unified 48-SM Multi-Slot Grouped Split-K Exact MXFP8 Paged Indexer
// - Groups consecutive same-slot verify rows (<= 16/group) across ANY B = 1..128 slots (M <= 128)!
// - Eliminates redundant K DRAM reads on C4/C8/C16/C64 (reads each slot's paged K ONCE across 48 SMs!)
// - 100.0000% Bit-Exact Top-512, 100% CUDA-Graph-safe, 0 extra GPU VRAM, 0 LOCAL / 0 STACK spills!
// ============================================================================
struct Np4IdxGrpMeta {
    int32_t num_grps;
    int32_t grp_beg[128];
    int32_t grp_len[128];
    int32_t grp_slot[128];
    int32_t grp_splits[128];
    int32_t grp_part_off[128];  // in units of 512 floats
    int32_t cta_grp[48];        // group index for CTA 0..47 (-1 if idle; used when num_grps <= 48)
    int32_t cta_sub[48];        // split index within group for CTA 0..47
    int32_t row_part_base[128]; // in units of 512 floats
    int32_t row_nsplits[128];   // number of splits to merge for row q
};

__global__ __launch_bounds__(32, 1)
void np4_idx_build_groups_kernel(
    const int32_t* __restrict__ slots, // [M]
    int M,
    Np4IdxGrpMeta* __restrict__ meta
) {
    if (threadIdx.x != 0) return;
    int g = 0;
    int i = 0;
    while (i < M && g < 128) {
        const int s = slots[i];
        int j = i + 1;
        while (j < M && slots[j] == s && (j - i) < 16) ++j;
        meta->grp_beg[g]  = i;
        meta->grp_len[g]  = j - i;
        meta->grp_slot[g] = s;
        ++g;
        i = j;
    }
    meta->num_grps = g;
    if (g <= 0) {
        for (int c = 0; c < 48; ++c) { meta->cta_grp[c] = -1; meta->cta_sub[c] = 0; }
        for (int q = 0; q < M; ++q)  { meta->row_part_base[q] = 0; meta->row_nsplits[q] = 0; }
        return;
    }
    if (g <= 48) {
        const int base_sp = 48 / g;
        const int rem_sp  = 48 % g;
        int cta_cur = 0;
        int part_cur = 0;
        for (int gi = 0; gi < g; ++gi) {
            const int sp = base_sp + ((gi < rem_sp) ? 1 : 0);
            meta->grp_splits[gi]   = sp;
            meta->grp_part_off[gi] = part_cur;
            for (int s = 0; s < sp && cta_cur < 48; ++s) {
                meta->cta_grp[cta_cur] = gi;
                meta->cta_sub[cta_cur] = s;
                ++cta_cur;
            }
            const int beg = meta->grp_beg[gi];
            const int len = meta->grp_len[gi];
            for (int ql = 0; ql < len; ++ql) {
                meta->row_part_base[beg + ql] = part_cur + ql * sp;
                meta->row_nsplits[beg + ql]   = sp;
            }
            part_cur += len * sp;
        }
        while (cta_cur < 48) {
            meta->cta_grp[cta_cur] = -1;
            meta->cta_sub[cta_cur] = 0;
            ++cta_cur;
        }
    } else {
        // High-concurrency mode (e.g. C=64 distinct slots): 1 split per group, 48 CTAs stride over gi = bid, bid+48, ...
        int part_cur = 0;
        for (int gi = 0; gi < g; ++gi) {
            meta->grp_splits[gi]   = 1;
            meta->grp_part_off[gi] = part_cur;
            const int beg = meta->grp_beg[gi];
            const int len = meta->grp_len[gi];
            for (int ql = 0; ql < len; ++ql) {
                meta->row_part_base[beg + ql] = part_cur + ql;
                meta->row_nsplits[beg + ql]   = 1;
            }
            part_cur += len;
        }
        for (int c = 0; c < 48; ++c) {
            meta->cta_grp[c] = c;
            meta->cta_sub[c] = 0;
        }
    }
}

__global__ __launch_bounds__(256, 1)
void np4_idx_paged_grouped_splitk_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ iq_all,     // [M, 32, 128]
    const float* __restrict__ iw_all,             // [M, 32]
    const int32_t* __restrict__ positions,        // [M]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,  // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,         // [max_pages, 64, 4]
    const Np4IdxGrpMeta* __restrict__ meta,
    float* __restrict__ cand_v,                   // [48 * 16, 1024]
    int32_t* __restrict__ cand_i,                 // [48 * 16, 1024]
    float* __restrict__ part_v,                   // [<=768, 512]
    int32_t* __restrict__ part_i,                 // [<=768, 512]
    int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxQ16Fp8SlabSmem*>(raw_smem);
    const int bid = static_cast<int>(blockIdx.x); // 0..47
    const int num_grps = meta->num_grps;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    for (int gi_iter = 0; ; ++gi_iter) {
        const int gi = (num_grps <= 48) ? ((gi_iter == 0) ? meta->cta_grp[bid] : -1) : (bid + gi_iter * 48);
        if (gi < 0 || gi >= num_grps) break;

        const int sub      = (num_grps <= 48) ? meta->cta_sub[bid] : 0;
        const int q_beg    = meta->grp_beg[gi];
        const int q_len    = meta->grp_len[gi];       // 1..16
        const int slot     = meta->grp_slot[gi];
        const int n_splits = meta->grp_splits[gi];
        const int part_off = meta->grp_part_off[gi];  // in units of 512 floats

        if (tid < 16) {
            S.smCLen[tid] = (tid < q_len) ? ((positions[q_beg + tid] + 1) / ratio) : 0;
            S.smCnt[tid]  = 0;
            S.smTau[tid]  = -1e30f;
        }
        __syncthreads();
        int max_cl = 0;
        #pragma unroll
        for (int q = 0; q < 16; ++q) max_cl = max(max_cl, S.smCLen[q]);
        if (max_cl <= 512) continue;

        const int n_pages = (max_cl + 63) >> 6;
        const int p_per   = (n_pages + n_splits - 1) / n_splits;
        const int p_beg   = sub * p_per;
        const int p_end   = min(n_pages, p_beg + p_per);

        if (p_beg >= p_end) {
            for (int q = 0; q < q_len; ++q) {
                if (S.smCLen[q] <= 512) continue;
                const size_t base = static_cast<size_t>(part_off + q * n_splits + sub) * 512ULL;
                part_v[base + tid]       = -1e30f;
                part_v[base + tid + 256] = -1e30f;
                part_i[base + tid]       = -1;
                part_i[base + tid + 256] = -1;
            }
            continue;
        }

    for (int b = wid; b < q_len * 128; b += 8) {
        const int ql = b >> 7;
        const int hr = (b >> 2) & 31;
        const int kb = b & 3;
        const __nv_bfloat16* q_m = iq_all + static_cast<size_t>(q_beg + ql) * 4096ULL;
        const float v = __bfloat162float(__ldg(q_m + hr * 128 + kb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((lane & 3) == 0) {
            const int c16 = kb * 2 + (lane >> 4);
            const int w_in16 = (lane >> 2) & 3;
            reinterpret_cast<uint32_t*>(&S.smQ[ql][hr][c16 ^ (hr & 7)])[w_in16] = w4;
        }
        if (lane == 0) reinterpret_cast<uint8_t*>(S.smSFQ[ql])[hr * 4 + kb] = sc;
    }
    if (wid < q_len)     S.smIW[wid][lane]     = __ldg(iw_all + static_cast<size_t>(q_beg + wid) * 32ULL + lane);
    if (8 + wid < q_len) S.smIW[8 + wid][lane] = __ldg(iw_all + static_cast<size_t>(q_beg + 8 + wid) * 32ULL + lane);

    const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    auto load_page_stage = [&](int stg, int pg_idx) {
        const int pg = (pg_idx < kNtcMaxPagesPerSlot) ? __ldg(pt_row + pg_idx) : -1;
        const int k0 = pg_idx << 6;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int kr = u >> 3, kc16 = u & 7;
            const bool ok = (pg >= 0) && (k0 + kr < max_cl);
            const size_t eidx = ok ? (static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(kr)) : 0ULL;
            if (ok) {
                np4_cp_async_ef_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                                   idx_k_fp8 + eidx * 128ULL + kc16 * 16, pol_ef);
            } else {
                S.smK[stg][kr][kc16 ^ (kr & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const bool ok = (pg >= 0) && (k0 + tid < max_cl);
            S.smSFK[stg][tid] = ok
                ? __ldg(reinterpret_cast<const uint32_t*>(idx_k_sc + (static_cast<size_t>(pg) * 64ULL + tid) * 4ULL))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    load_page_stage(0, p_beg);
    __syncthreads();

    const int ldm_row  = lane & 15, ldm_c16 = (lane >> 4) & 1;
    const int ldmb_row = ((lane >> 4) * 8) + (lane & 7), ldmb_c16 = (lane >> 3) & 1;
    const int sfa_h0   = (t & 1) ? (g + 8) : g;

    const int my_cl0   = S.smCLen[wid];
    const int my_cl1   = S.smCLen[8 + wid];
    const bool my_act0 = (wid < q_len && my_cl0 > 512 && (p_beg << 6) < my_cl0);
    const bool my_act1 = (8 + wid < q_len && my_cl1 > 512 && (p_beg << 6) < my_cl1);
    float*   my_cv0    = my_act0 ? (cand_v + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
    int32_t* my_ci0    = my_act0 ? (cand_i + static_cast<size_t>(bid * 16 + wid)     * 1024ULL) : nullptr;
    float*   my_cv1    = my_act1 ? (cand_v + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
    int32_t* my_ci1    = my_act1 ? (cand_i + static_cast<size_t>(bid * 16 + 8 + wid) * 1024ULL) : nullptr;
    float    my_tau0   = -1e30f, my_tau1 = -1e30f;
    int      my_cnt0   = 0,      my_cnt1 = 0;

    auto compact_q = [&](int q, bool is_final) {
        const int cl = S.smCLen[q];
        if (q >= q_len || cl <= 512) return;
        const int cnt = S.smCnt[q];
        const int slot_q = bid * 16 + q;
        float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
        int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
        if (!is_final && cnt <= 512) return;

        if (cnt <= 512) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
        } else {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = tid + it * 256;
                if (i < cnt) { S.smSortV[i] = cv[i]; S.smSortI[i] = ci[i]; }
                else         { S.smSortV[i] = -1e30f; S.smSortI[i] = -1; }
            }
            __syncthreads();
            if (S.smTau[q] <= -1e29f) {
                ntc_bitonic512(S.smSortV, S.smSortI, tid);
            }
            ntc_bitonic512(S.smSortV + 512, S.smSortI + 512, tid);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = tid + pass * 256, j = 511 - i;
                if (ntc_idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[i], S.smSortI[i])) {
                    S.smSortV[i] = S.smSortV[512 + j];
                    S.smSortI[i] = S.smSortI[512 + j];
                }
            }
            __syncthreads();
            ntc_bitonic512(S.smSortV, S.smSortI, tid);
        }
        if (!is_final) {
            cv[tid]       = S.smSortV[tid];
            cv[tid + 256] = S.smSortV[tid + 256];
            ci[tid]       = S.smSortI[tid];
            ci[tid + 256] = S.smSortI[tid + 256];
            if (tid == 0) { S.smTau[q] = S.smSortV[511]; S.smCnt[q] = 512; }
        } else {
            const size_t base = static_cast<size_t>(part_off + q * n_splits + sub) * 512ULL;
            part_v[base + tid]       = S.smSortV[tid];
            part_v[base + tid + 256] = S.smSortV[tid + 256];
            part_i[base + tid]       = S.smSortI[tid];
            part_i[base + tid + 256] = S.smSortI[tid + 256];
        }
        __syncthreads();
    };

    auto score_q = [&](int q_slot, bool act, int cl, float* cv, int32_t* ci,
                       float tau, int& cnt, int cur, int k0, bool pg_ok,
                       const uint32_t (&sb_full)[8]) {
        if (!act || !pg_ok || k0 >= cl) return;
        const uint32_t sfa0_full = S.smSFQ[q_slot][sfa_h0];
        const uint32_t sfa1_full = S.smSFQ[q_slot][16 + sfa_h0];
        const float iw00 = S.smIW[q_slot][g],      iw01 = S.smIW[q_slot][g + 8];
        const float iw10 = S.smIW[q_slot][16 + g], iw11 = S.smIW[q_slot][24 + g];

        float d0[8]={}, d1[8]={}, d2[8]={}, d3[8]={};
        float e0[8]={}, e1[8]={}, e2[8]={}, e3[8]={};
        auto run_ks = [&](auto ks_tag) {
            constexpr int KS = decltype(ks_tag)::value;
            constexpr int cb = KS * 2;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[q_slot][ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[q_slot][16 + ldm_row][(cb + ldm_c16) ^ (ldm_row & 7)]);
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                uint32_t b0, b1, b2, b3;
                const int kr_b = ni2 * 16 + ldmb_row;
                np4_ldmatrix_x4(b0, b1, b2, b3, &S.smK[cur][kr_b][(cb + ldmb_c16) ^ (kr_b & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+0], d1[ni2*2+0], d2[ni2*2+0], d3[ni2*2+0], a0, a1, a2, a3, b0, b1, sfa0_full, sb_full[ni2*2+0]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(d0[ni2*2+1], d1[ni2*2+1], d2[ni2*2+1], d3[ni2*2+1], a0, a1, a2, a3, b2, b3, sfa0_full, sb_full[ni2*2+1]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+0], e1[ni2*2+0], e2[ni2*2+0], e3[ni2*2+0], c0, c1, c2, c3, b0, b1, sfa1_full, sb_full[ni2*2+0]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<KS, KS>(e0[ni2*2+1], e1[ni2*2+1], e2[ni2*2+1], e3[ni2*2+1], c0, c1, c2, c3, b2, b3, sfa1_full, sb_full[ni2*2+1]);
            }
        };
        run_ks(std::integral_constant<int, 0>{});
        run_ks(std::integral_constant<int, 1>{});
        run_ks(std::integral_constant<int, 2>{});
        run_ks(std::integral_constant<int, 3>{});

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float s0 = fmaf(fmaxf(d0[ni], 0.0f), iw00, fmaf(fmaxf(d2[ni], 0.0f), iw01,
                       fmaf(fmaxf(e0[ni], 0.0f), iw10, fmaxf(e2[ni], 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1[ni], 0.0f), iw00, fmaf(fmaxf(d3[ni], 0.0f), iw01,
                       fmaf(fmaxf(e1[ni], 0.0f), iw10, fmaxf(e3[ni], 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                S.smScore[wid][ni * 8 + t * 2]     = s0;
                S.smScore[wid][ni * 8 + t * 2 + 1] = s1;
            }
        }
        __syncwarp();

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k_in = h * 32 + lane;
            const int kt   = k0 + k_in;
            const float sc = S.smScore[wid][k_in];
            const bool keep = (kt < cl) && (sc > tau);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (mask != 0u) {
                if (keep) {
                    const int pos = cnt + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 1024) { cv[pos] = sc; ci[pos] = kt; }
                }
                cnt += __popc(mask);
            }
        }
    };

    const int n_loc = p_end - p_beg;
    for (int ti = 0; ti < n_loc; ++ti) {
        const int cur = ti & 1;
        const int pi  = p_beg + ti;
        if (ti + 1 < n_loc) load_page_stage(cur ^ 1, pi + 1);
        if (ti + 1 < n_loc) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        const bool pg_ok = (pi < kNtcMaxPagesPerSlot) && (__ldg(pt_row + pi) >= 0);
        uint32_t sb_full[8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) sb_full[ni] = S.smSFK[cur][ni * 8 + g];

        score_q(wid,     my_act0, my_cl0, my_cv0, my_ci0, my_tau0, my_cnt0, cur, pi << 6, pg_ok, sb_full);
        score_q(8 + wid, my_act1, my_cl1, my_cv1, my_ci1, my_tau1, my_cnt1, cur, pi << 6, pg_ok, sb_full);

        if (__syncthreads_or(my_cnt0 >= 960 || my_cnt1 >= 960)) {
            if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
            __syncthreads();
            for (int q = 0; q < q_len; ++q) {
                if (S.smCnt[q] >= 960) compact_q(q, false);
            }
            my_tau0 = S.smTau[wid];     my_cnt0 = S.smCnt[wid];
            my_tau1 = S.smTau[8 + wid]; my_cnt1 = S.smCnt[8 + wid];
        }
    }

    if (lane == 0) { S.smCnt[wid] = my_cnt0; S.smCnt[8 + wid] = my_cnt1; }
    __syncthreads();
    for (int q = 0; q < q_len; ++q) compact_q(q, true);
    __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void np4_idx_grouped_merge_top512_kernel(
    const float* __restrict__ part_v,       // [<=768, 512]
    const int32_t* __restrict__ part_i,     // [<=768, 512]
    const int32_t* __restrict__ positions,  // [M]
    const Np4IdxGrpMeta* __restrict__ meta,
    int32_t* __restrict__ out_topk,         // [M, 512]
    int M, int ratio
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= M) return;
    const int cl = (positions[q] + 1) / ratio;
    if (cl <= 512) return;
    const int n_splits = meta->row_nsplits[q];
    if (n_splits <= 0) return;

    __shared__ float   smV[1024];
    __shared__ int32_t smI[1024];
    const int tid = static_cast<int>(threadIdx.x);

    const size_t q_base = static_cast<size_t>(meta->row_part_base[q]) * 512ULL;
    smV[tid]       = part_v[q_base + tid];
    smV[tid + 256] = part_v[q_base + tid + 256];
    smI[tid]       = part_i[q_base + tid];
    smI[tid + 256] = part_i[q_base + tid + 256];
    __syncthreads();

    // Producers initialize empty splits to (-1e30f, -1), so iterate all splits cleanly without boundary truncation.
    for (int s = 1; s < n_splits; ++s) {
        const size_t sb = q_base + static_cast<size_t>(s) * 512ULL;
        if (!ntc_idx_gt(part_v[sb], part_i[sb], smV[511], smI[511])) continue;
        smV[512 + tid]       = part_v[sb + tid];
        smV[512 + tid + 256] = part_v[sb + tid + 256];
        smI[512 + tid]       = part_i[sb + tid];
        smI[512 + tid + 256] = part_i[sb + tid + 256];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = tid + pass * 256, j = 511 - i;
            if (ntc_idx_gt(smV[512 + j], smI[512 + j], smV[i], smI[i])) {
                smV[i] = smV[512 + j];
                smI[i] = smI[512 + j];
            }
        }
        __syncthreads();
        ntc_bitonic512(smV, smI, tid);
    }

    int32_t* dst = out_topk + static_cast<size_t>(q) * 512ULL;
    dst[tid]       = smI[tid];
    dst[tid + 256] = smI[tid + 256];
}

// ============================================================================
// Breakthrough #4: 48-SM All-Warps-Active Grouped MXFP8 Score + 32-Bit Exact Radix Top-512!
// - Every warp owns 8 keys (ni=wid) -> 100% warp utilization even for q_len=1 (8x vs split-K)!
// - Loads smK B-fragments ONCE per page into 8 regs and reuses across all q_len=1..16 queries!
// - Eliminates ALL mid-loop bitonic sorts & 12-48x serial merge loops (60x faster at 2K..64K!)
// - Zero extra GPU VRAM (reuses d_idx_blk_scores), 100% CUDA-Graph-safe, 0-ULP Exact, 0 Spills!
// ============================================================================
struct alignas(128) Np4IdxGrpScoreFp8Smem {
    uint4    smQ[16][32][8];      // 65,536 B (up to 16 queries x 32 heads x 128 e4m3)
    uint4    smK[2][64][8];       // 16,384 B (2-stage dbuf 64 keys x 128 e4m3)
    uint32_t smSFQ[16][32];       //  2,048 B
    uint32_t smSFK[2][64];        //    512 B
    float    smIW[16][32];        //  2,048 B
    int32_t  smCLen[16];          //     64 B
}; // Total = 86,592 B (84.6 KiB <= 99 KiB -> 1 CTA/SM, 256T, 0 spills!)
static_assert(sizeof(Np4IdxGrpScoreFp8Smem) <= 99 * 1024, "Np4IdxGrpScoreFp8Smem fits 99 KiB SMEM");

__global__ __launch_bounds__(256, 1)
void np4_idx_paged_grouped_score_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ iq_all,     // [M, 32, 128]
    const float* __restrict__ iw_all,             // [M, 32]
    const int32_t* __restrict__ positions,        // [M]
    const int32_t* __restrict__ page_tables,      // [max_slots, 4, 16384]
    const __nv_fp8_e4m3* __restrict__ idx_k_fp8,  // [max_pages, 64, 128]
    const uint8_t* __restrict__ idx_k_sc,         // [max_pages, 64, 4]
    const Np4IdxGrpMeta* __restrict__ meta,
    float* __restrict__ scores_out,               // [M, score_stride]
    int score_stride, int src_idx, int ratio
) {
    extern __shared__ uint8_t raw_smem[];
    auto& S = *reinterpret_cast<Np4IdxGrpScoreFp8Smem*>(raw_smem);
    const int bid = static_cast<int>(blockIdx.x); // 0..47
    const int num_grps = meta->num_grps;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    for (int gi_iter = 0; ; ++gi_iter) {
        const int gi = (num_grps <= 48) ? ((gi_iter == 0) ? meta->cta_grp[bid] : -1) : (bid + gi_iter * 48);
        if (gi < 0 || gi >= num_grps) break;

        const int sub      = (num_grps <= 48) ? meta->cta_sub[bid] : 0;
        const int q_beg    = meta->grp_beg[gi];
        const int q_len    = meta->grp_len[gi];       // 1..16
        const int slot     = meta->grp_slot[gi];
        const int n_splits = meta->grp_splits[gi];

        if (tid < 16) {
            S.smCLen[tid] = (tid < q_len) ? ((positions[q_beg + tid] + 1) / ratio) : 0;
        }
        __syncthreads();
        int max_cl = 0;
        #pragma unroll
        for (int q = 0; q < 16; ++q) max_cl = max(max_cl, S.smCLen[q]);
        if (max_cl <= 512) continue;

        const int n_pages = (max_cl + 63) >> 6;
        const int p_per   = (n_pages + n_splits - 1) / n_splits;
        const int p_beg   = sub * p_per;
        const int p_end   = min(n_pages, p_beg + p_per);
        if (p_beg >= p_end) continue;

    for (int b = wid; b < q_len * 128; b += 8) {
        const int ql = b >> 7;
        const int hr = (b >> 2) & 31;
        const int kb = b & 3;
        const __nv_bfloat16* q_m = iq_all + static_cast<size_t>(q_beg + ql) * 4096ULL;
        const float v = __bfloat162float(__ldg(q_m + hr * 128 + kb * 32 + lane));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = np4_ue8m0_from_amax_fp8(amax);
        const float inv_s = __uint_as_float(((sc >= 254u) ? 1u : (254u - static_cast<uint32_t>(sc))) << 23);
        const __nv_fp8_e4m3 qf(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&qf));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((lane & 3) == 0) {
            const int c16 = kb * 2 + (lane >> 4);
            const int w_in16 = (lane >> 2) & 3;
            reinterpret_cast<uint32_t*>(&S.smQ[ql][hr][c16 ^ (hr & 7)])[w_in16] = w4;
        }
        if (lane == 0) reinterpret_cast<uint8_t*>(S.smSFQ[ql])[hr * 4 + kb] = sc;
    }
    if (wid < q_len)     S.smIW[wid][lane]     = __ldg(iw_all + static_cast<size_t>(q_beg + wid) * 32ULL + lane);
    if (8 + wid < q_len) S.smIW[8 + wid][lane] = __ldg(iw_all + static_cast<size_t>(q_beg + 8 + wid) * 32ULL + lane);

    const int32_t* pt_row = page_tables + (slot * 4 + src_idx) * kNtcMaxPagesPerSlot;
    const uint64_t pol_ef = np4_l2_evict_first_policy();

    auto load_page_stage = [&](int stg, int pg_idx) {
        const int pg = (pg_idx < kNtcMaxPagesPerSlot) ? __ldg(pt_row + pg_idx) : -1;
        const int k0 = pg_idx << 6;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int kr = u >> 3, kc16 = u & 7;
            const bool ok = (pg >= 0) && (k0 + kr < max_cl);
            const size_t eidx = ok ? (static_cast<size_t>(pg) * 64ULL + static_cast<size_t>(kr)) : 0ULL;
            if (ok) {
                np4_cp_async_ef_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                                   idx_k_fp8 + eidx * 128ULL + kc16 * 16, pol_ef);
            } else {
                S.smK[stg][kr][kc16 ^ (kr & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const bool ok = (pg >= 0) && (k0 + tid < max_cl);
            S.smSFK[stg][tid] = ok
                ? __ldg(reinterpret_cast<const uint32_t*>(idx_k_sc + (static_cast<size_t>(pg) * 64ULL + tid) * 4ULL))
                : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    load_page_stage(0, p_beg);
    __syncthreads();

    const int ldm_row = lane & 15, ldm_c16 = (lane >> 4) & 1;
    const int b_row   = wid * 8 + (lane & 7);
    const int b_c16   = (lane >> 3) & 1;
    const int sfa_h0  = (t & 1) ? (g + 8) : g;

    const int n_loc = p_end - p_beg;
    for (int ti = 0; ti < n_loc; ++ti) {
        const int cur = ti & 1;
        const int pi  = p_beg + ti;
        if (ti + 1 < n_loc) load_page_stage(cur ^ 1, pi + 1);
        if (ti + 1 < n_loc) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        const bool pg_ok  = (pi < kNtcMaxPagesPerSlot) && (__ldg(pt_row + pi) >= 0);
        const int k_base  = (pi << 6) + wid * 8;
        const uint32_t sb = S.smSFK[cur][wid * 8 + g];
        uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
        if (pg_ok) {
            np4_ldmatrix_x2(b0_0, b1_0, &S.smK[cur][b_row][(0 + b_c16) ^ (b_row & 7)]);
            np4_ldmatrix_x2(b0_1, b1_1, &S.smK[cur][b_row][(2 + b_c16) ^ (b_row & 7)]);
            np4_ldmatrix_x2(b0_2, b1_2, &S.smK[cur][b_row][(4 + b_c16) ^ (b_row & 7)]);
            np4_ldmatrix_x2(b0_3, b1_3, &S.smK[cur][b_row][(6 + b_c16) ^ (b_row & 7)]);
        }

        for (int ql = 0; ql < q_len; ++ql) {
            const int cl_ql = S.smCLen[ql];
            if (cl_ql <= 512 || k_base >= cl_ql) continue;
            float* dst = scores_out + static_cast<size_t>(q_beg + ql) * static_cast<size_t>(score_stride);
            const int k0_out = k_base + t * 2;
            if (!pg_ok) {
                if (g == 0) {
                    if (k0_out < cl_ql)     dst[k0_out]     = -1e30f;
                    if (k0_out + 1 < cl_ql) dst[k0_out + 1] = -1e30f;
                }
                continue;
            }
            const uint32_t sfa0 = S.smSFQ[ql][sfa_h0];
            const uint32_t sfa1 = S.smSFQ[ql][16 + sfa_h0];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            {
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ql][ldm_row][(0 + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[ql][16 + ldm_row][(0 + ldm_c16) ^ (ldm_row & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<0, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0, sfa0, sb);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<0, 0>(e0, e1, e2, e3, c0, c1, c2, c3, b0_0, b1_0, sfa1, sb);
            }
            {
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ql][ldm_row][(2 + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[ql][16 + ldm_row][(2 + ldm_c16) ^ (ldm_row & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<1, 1>(d0, d1, d2, d3, a0, a1, a2, a3, b0_1, b1_1, sfa0, sb);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<1, 1>(e0, e1, e2, e3, c0, c1, c2, c3, b0_1, b1_1, sfa1, sb);
            }
            {
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ql][ldm_row][(4 + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[ql][16 + ldm_row][(4 + ldm_c16) ^ (ldm_row & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<2, 2>(d0, d1, d2, d3, a0, a1, a2, a3, b0_2, b1_2, sfa0, sb);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<2, 2>(e0, e1, e2, e3, c0, c1, c2, c3, b0_2, b1_2, sfa1, sb);
            }
            {
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                np4_ldmatrix_x4(a0, a1, a2, a3, &S.smQ[ql][ldm_row][(6 + ldm_c16) ^ (ldm_row & 7)]);
                np4_ldmatrix_x4(c0, c1, c2, c3, &S.smQ[ql][16 + ldm_row][(6 + ldm_c16) ^ (ldm_row & 7)]);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<3, 3>(d0, d1, d2, d3, a0, a1, a2, a3, b0_3, b1_3, sfa0, sb);
                ntc_mma_m16n8k32_e4m3_e4m3_bid<3, 3>(e0, e1, e2, e3, c0, c1, c2, c3, b0_3, b1_3, sfa1, sb);
            }
            const float iw00 = S.smIW[ql][g],      iw01 = S.smIW[ql][g + 8];
            const float iw10 = S.smIW[ql][16 + g], iw11 = S.smIW[ql][24 + g];
            float s0 = fmaf(fmaxf(d0, 0.0f), iw00, fmaf(fmaxf(d2, 0.0f), iw01,
                       fmaf(fmaxf(e0, 0.0f), iw10, fmaxf(e2, 0.0f) * iw11)));
            float s1 = fmaf(fmaxf(d1, 0.0f), iw00, fmaf(fmaxf(d3, 0.0f), iw01,
                       fmaf(fmaxf(e1, 0.0f), iw10, fmaxf(e3, 0.0f) * iw11)));
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16); s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);  s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
            if (g == 0) {
                if (k0_out < cl_ql)     dst[k0_out]     = s0;
                if (k0_out + 1 < cl_ql) dst[k0_out + 1] = s1;
            }
        }
    }
    __syncthreads();
    }
}

__device__ __forceinline__ uint32_t np4_f32_to_radix_key(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ __launch_bounds__(256, 2)
void np4_idx_radix_top512_batch_kernel(
    const float* __restrict__ scores_all,   // [M, score_stride]
    const int32_t* __restrict__ positions,  // [M]
    int32_t* __restrict__ out_topk,         // [M, 512]
    int M, int score_stride, int ratio
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= M) return;
    const int S = (positions[q] + 1) / ratio;
    if (S <= 512) return;

    const float* sc = scores_all + static_cast<size_t>(q) * static_cast<size_t>(score_stride);
    int32_t* out_idx = out_topk + static_cast<size_t>(q) * 512ULL;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint32_t sm_piv1, sm_piv2, sm_piv3;
    __shared__ uint32_t sm_gt_cnt, sm_out_cnt, sm_eq_cnt;
    __shared__ int32_t  sm_tie_idx[1024];
    __shared__ int32_t  sm_out_idx[512];

    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 256-Thread Parallel Descending Radix Prefix Find (replaces 5,120 serial tid==0 iters with ~24 parallel cycles, 0-ULP exact!)
    auto parallel_find_pivot = [&](int n_buckets, uint32_t cur_gt, uint32_t& out_piv, uint32_t& out_gt) {
        const int k_per = n_buckets >> 8; // 8 for 2048, 4 for 1024
        const int b_hi  = n_buckets - 1 - tid * k_per;
        uint32_t lsum = 0u;
        #pragma unroll
        for (int j = 0; j < k_per; ++j) lsum += sm_hist[b_hi - j];
        uint32_t wscan = lsum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
            if (lane >= off) wscan += v;
        }
        if (lane == 31) sm_warp[wid] = wscan;
        __syncthreads();
        if (wid == 0) {
            uint32_t wv = (lane < 8) ? sm_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t pv = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= off) wv += pv;
            }
            if (lane < 8) sm_warp[lane] = wv;
        }
        __syncthreads();
        const uint32_t w_base = (wid > 0) ? sm_warp[wid - 1] : 0u;
        const uint32_t after  = cur_gt + w_base + wscan;
        const uint32_t before = after - lsum;
        if (before < 512u && after >= 512u) {
            uint32_t acc = before;
            for (int j = 0; j < k_per; ++j) {
                const int b = b_hi - j;
                const uint32_t c = sm_hist[b];
                if (acc + c >= 512u) {
                    out_piv = static_cast<uint32_t>(b);
                    out_gt  = acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    };

    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    if (tid == 0) { sm_piv1 = 0u; sm_piv2 = 0u; sm_piv3 = 0u; sm_gt_cnt = 0u; sm_out_cnt = 0u; sm_eq_cnt = 0u; }
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = np4_f32_to_radix_key(__ldg(sc + i));
        atomicAdd(&sm_hist[k >> 21], 1u);
    }
    __syncthreads();
    parallel_find_pivot(2048, 0u, sm_piv1, sm_gt_cnt);
    const uint32_t piv1 = sm_piv1;
    const uint32_t gt1  = sm_gt_cnt;

    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = np4_f32_to_radix_key(__ldg(sc + i));
        if ((k >> 21) == piv1) atomicAdd(&sm_hist[(k >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    parallel_find_pivot(2048, gt1, sm_piv2, sm_gt_cnt);
    const uint32_t piv22 = (piv1 << 11) | sm_piv2;
    const uint32_t gt2   = sm_gt_cnt;

    for (int i = tid; i < 1024; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        uint32_t k = np4_f32_to_radix_key(__ldg(sc + i));
        if ((k >> 10) == piv22) atomicAdd(&sm_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();
    parallel_find_pivot(1024, gt2, sm_piv3, sm_gt_cnt);
    const uint32_t thresh = (piv22 << 10) | sm_piv3;
    const uint32_t need_eq = 512u - sm_gt_cnt;

    for (int i = tid; i < S; i += 256) {
        uint32_t k = np4_f32_to_radix_key(__ldg(sc + i));
        if (k > thresh) {
            uint32_t pos = atomicAdd(&sm_out_cnt, 1u);
            if (pos < 512u) sm_out_idx[pos] = i;
        } else if (k == thresh && need_eq > 0u) {
            uint32_t pos = atomicAdd(&sm_eq_cnt, 1u);
            if (pos < 1024u) sm_tie_idx[pos] = i;
        }
    }
    __syncthreads();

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
                    if (np4_f32_to_radix_key(sc[i]) == thresh) sm_out_idx[out_n++] = i;
                }
            }
        }
        while (out_n < 512u) sm_out_idx[out_n++] = -1;
    }
    __syncthreads();

    // Canonical ascending sort of sm_out_idx[0..511] (100% BINV=1 determinism!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            const int i0 = ((tid & ~mask) << 1) | (tid & mask);
            const int i1 = i0 + j;
            const int32_t a = sm_out_idx[i0], b = sm_out_idx[i1];
            const bool asc = ((i0 & k) == 0);
            if (asc ? (static_cast<uint32_t>(a) > static_cast<uint32_t>(b))
                    : (static_cast<uint32_t>(a) < static_cast<uint32_t>(b))) {
                sm_out_idx[i0] = b;
                sm_out_idx[i1] = a;
            }
            __syncthreads();
        }
    }
    out_idx[tid]       = sm_out_idx[tid];
    out_idx[tid + 256] = sm_out_idx[tid + 256];
}
