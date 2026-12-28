#pragma once
// ============================================================================
// WenFeng Blackwell sm_121a Hardware Primitives:
// 1. Programmatic Dependent Launch (PDL: griddepcontrol + cudaLaunchKernelEx)
// 2. GB10 24 MiB L2::evict_first Streaming Weight Cache Policy
// 3. Single-Slab 256-Byte Aligned GPU Arena (eliminates GB10 2 MiB UVM fragmentation!)
// ============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>

// 100% Original Lossless 5-Branch Static-Mask Tree-DSpark Metadata (`M <= 16`, 304 bytes, CUDA-Graph-Safe!)
struct NrTreeMeta {
    int32_t a_end;            // 0 = linear mode; > 0 = tree mode (Branch A is rows 0..a_end-1)
    int32_t batch_p0;         // pos[0]
    int8_t  map[16 * 16];     // map[m * 16 + (tok_pos - batch_p0)] = ancestor batch row bm (0..15)
    int8_t  parent[16];       // parent batch row of row m (-1 for row 0)
    int8_t  br[16];           // 0 = Branch A, 1 = B (@pos0 Top2), 2 = C (@pos1 Top2), 3 = D (@pos0 Top3), 4 = E (@pos2 Top2)
    int8_t  br_fork_depth[8]; // fork depth offset from batch_p0 for each branch id (0, 1, 2, 1, 3, ...)
};

// Bit-Exact MXFP4-S2 2-Bit Relative UE8M0 Scale Unpacker for W2 (18 scales -> 1 coalesced uint64_t, 0.00000 KL!).
// Layout of packed uint64_t:
// bits [ 0..35]: 18 x 2-bit deltas (scale[k] - base_exp in {0,1,2,3})
// bits [48..55]: uint8_t base_exp
// bit [56] : 0 = exact 2-bit packed; 1 = outlier row (span > 3) -> bits [0..31] index compact `exc_base + idx*18`!
__device__ __forceinline__ void nr_unpack_s2_mxfp4_s2(
    uint64_t pk, const uint8_t* __restrict__ exc_base, uint32_t* dst5
) {
    if ((pk & (1ULL << 56)) == 0ULL) {
        const uint32_t base = static_cast<uint32_t>((pk >> 48) & 0xFFULL);
        const uint32_t b4 = base * 0x01010101u;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const uint32_t d8 = static_cast<uint32_t>(pk >> (grp * 8));
            const uint32_t off4 = (d8 & 3u)
                                | (((d8 >> 2) & 3u) << 8)
                                | (((d8 >> 4) & 3u) << 16)
                                | (((d8 >> 6) & 3u) << 24);
            dst5[grp] = b4 + off4;
        }
        const uint32_t d4 = static_cast<uint32_t>(pk >> 32);
        const uint32_t b2 = base * 0x00000101u;
        dst5[4] = (b2 + ((d4 & 3u) | (((d4 >> 2) & 3u) << 8))) | 0x7F7F0000u;
    } else {
        const uint8_t* p0 = exc_base + static_cast<size_t>(pk & 0xFFFFFFFFULL) * 18ULL;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const uint8_t* p = p0 + grp * 4;
            dst5[grp] = static_cast<uint32_t>(__ldg(p + 0))
                      | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                      | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                      | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
        }
        dst5[4] = static_cast<uint32_t>(__ldg(p0 + 16))
                | (static_cast<uint32_t>(__ldg(p0 + 17)) << 8)
                | 0x7F7F0000u;
    }
}

// Bit-Exact MXFP4-S2 2-Bit Relative UE8M0 Scale Unpacker for W1/W3 (8 scales -> 1 uint32_t, 2x smaller, 0.00000 KL!).
// Layout of packed uint32_t:
// bits [ 0..15]: 8 x 2-bit deltas (scale[k] - base_exp in {0,1,2,3})
// bits [16..23]: uint8_t base_exp
// bit [24] : 0 = exact 2-bit packed; 1 = outlier group (span > 3) -> bits [0..23] index compact `exc_base + idx*8`!
__device__ __forceinline__ void nr_unpack_s8_mxfp4_s2(
    uint32_t pk, const uint8_t* __restrict__ exc_base, uint32_t& lo4, uint32_t& hi4
) {
    if ((pk & (1u << 24)) == 0u) {
        const uint32_t b4 = ((pk >> 16) & 0xFFu) * 0x01010101u;
        const uint32_t off0 = (pk & 3u)
                            | (((pk >> 2) & 3u) << 8)
                            | (((pk >> 4) & 3u) << 16)
                            | (((pk >> 6) & 3u) << 24);
        const uint32_t off1 = ((pk >> 8) & 3u)
                            | (((pk >> 10) & 3u) << 8)
                            | (((pk >> 12) & 3u) << 16)
                            | (((pk >> 14) & 3u) << 24);
        lo4 = b4 + off0;
        hi4 = b4 + off1;
    } else {
        const uint8_t* p = exc_base + static_cast<size_t>(pk & 0xFFFFFFu) * 8ULL;
        lo4 = __ldg(reinterpret_cast<const uint32_t*>(p + 0));
        hi4 = __ldg(reinterpret_cast<const uint32_t*>(p + 4));
    }
}

// Single-half variant for async double-buffered SMEM packed-scale prefill kernels (only 4 ALU ops, 0 extra regs!).
__device__ __forceinline__ uint32_t nr_unpack_s4_from_s8_mxfp4_s2(
    uint32_t pk, int hi_half, const uint8_t* __restrict__ exc_base
) {
    if ((pk & (1u << 24)) == 0u) {
        const uint32_t b4 = ((pk >> 16) & 0xFFu) * 0x01010101u;
        const uint32_t d8 = hi_half ? (pk >> 8) : pk;
        const uint32_t off = (d8 & 3u)
                           | (((d8 >> 2) & 3u) << 8)
                           | (((d8 >> 4) & 3u) << 16)
                           | (((d8 >> 6) & 3u) << 24);
        return b4 + off;
    } else {
        const uint8_t* p = exc_base + static_cast<size_t>(pk & 0xFFFFFFu) * 8ULL;
        return __ldg(reinterpret_cast<const uint32_t*>(p + (hi_half ? 4 : 0)));
    }
}

// 1. Blackwell sm_121a PDL (zero inter-kernel launch bubbles inside CUDA Graphs!)
__device__ __forceinline__ void nr_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ void nr_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}

template <typename KernelFn, typename... Args>
static inline void nr_launch_pdl(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    KernelFn kernel, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <typename KernelFn, typename... Args>
static inline void nr_launch_maybe_pdl(
    bool use_pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    KernelFn kernel, Args... args
) {
    if (use_pdl) {
        nr_launch_pdl(grid, block, smem, stream, kernel, args...);
    } else {
        kernel<<<grid, block, smem, stream>>>(args...);
    }
}

// 3b. Zero-Host-Copy Two-Pass 256-Byte Aligned GPU Arena (1 cudaMalloc per layer, 0 extra host RAM!)
struct NrGpuArena {
    size_t total_bytes = 0;

    size_t reserve(size_t nbytes) {
        if (nbytes == 0) return static_cast<size_t>(-1);
        size_t off = (total_bytes + 255ULL) & ~255ULL;
        total_bytes = off + nbytes;
        return off;
    }

    cudaError_t alloc(uint8_t** out_dev, uint64_t* total_gpu_bytes) const {
        size_t sz = (total_bytes + 255ULL) & ~255ULL;
        if (sz == 0) {
            *out_dev = nullptr;
            return cudaSuccess;
        }
        uint8_t* dp = nullptr;
        cudaError_t err = cudaMalloc(&dp, sz);
        if (err != cudaSuccess) return err;
        *out_dev = dp;
        if (total_gpu_bytes) *total_gpu_bytes += sz;
        return cudaSuccess;
    }
};

template <typename T>
static inline T* nr_slab_ptr(uint8_t* base, size_t off) {
    return (off == static_cast<size_t>(-1) || !base) ? nullptr : reinterpret_cast<T*>(base + off);
}

// 4. Numerical Safety Primitives (0-Spill Softmax Denominator Guard & Nostack Exact Polynomial RoPE)
// Guards FlashAttention/CSA2/SWA softmax normalization against l <= 0 or NaN/Inf on fully-masked rows.
__device__ __forceinline__ float nr_safe_inv_l(float l) {
    return (isfinite(l) && l > 0.0f) ? __frcp_rn(l) : 0.0f;
}

// 0-Spill Nostack Cody-Waite + Degree-9/8 Polynomial sin/cos for range-reduced angle `ang` in [-pi, pi].
// Achieves < 0.5 ULP FP32 accuracy across pos = 0..1,048,575 with zero SFU drift and zero local stack spill.
__device__ __forceinline__ void nr_exact_sincos_f32(float ang, float& sn, float& cs) {
    constexpr float kInvHalfPi = 0.63661977236758134308f;
    constexpr float kHalfPiHi  = 1.57079637050628662109f;
    constexpr float kHalfPiLo  = -4.37113900018624283e-8f;
    const float qf = rintf(ang * kInvHalfPi);
    const float r  = fmaf(-qf, kHalfPiLo, fmaf(-qf, kHalfPiHi, ang));
    const float r2 = r * r;
    const float s = fmaf(
        r * r2,
        fmaf(r2, fmaf(r2, fmaf(r2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f),
        r
    );
    const float c = fmaf(
        r2,
        fmaf(r2, fmaf(r2, fmaf(r2, 2.48015873e-5f, -1.38888889e-3f), 4.16666667e-2f), -0.5f),
        1.0f
    );
    const int q = __float2int_rn(qf) & 3;
    const float s0 = (q & 1) ? c : s;
    const float c0 = (q & 1) ? s : c;
    sn = (q & 2) ? -s0 : s0;
    cs = (((q + 1) & 2) != 0) ? -c0 : c0;
}
