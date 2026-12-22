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

// 100% Original Lossless 3-Branch Static-Mask Tree-DSpark Metadata (`M <= 12`, 224 bytes, CUDA-Graph-Safe!)
struct NrTreeMeta {
    int32_t a_end;          // 0 = linear mode; > 0 = tree mode (Branch A is rows 0..a_end-1)
    int32_t batch_p0;       // pos[0]
    int8_t  map[12 * 16];   // map[m * 16 + (tok_pos - batch_p0)] = ancestor batch row bm (0..11)
    int8_t  parent[12];     // parent batch row of row m (-1 for row 0)
    int8_t  br[12];         // 0 = Branch A, 1 = Branch B (@pos0), 2 = Branch C (@pos1)
};

// Bit-Exact MXFP4-S2 2-Bit Relative UE8M0 Scale Unpacker for W2 (18 scales -> 1 coalesced uint64_t, 0.00000 KL!).
// Layout of packed uint64_t:
// bits [ 0..35]: 18 x 2-bit deltas (scale[k] - base_exp in {0,1,2,3})
// bits [48..55]: uint8_t base_exp
// bit [56] : 0 = exact 2-bit packed; 1 = outlier row (span > 3) -> exact fallback to raw_s2_row!
__device__ __forceinline__ void nr_unpack_s2_mxfp4_s2(
    uint64_t pk, const uint8_t* __restrict__ raw_s2_row, uint32_t* dst5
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
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const uint8_t* p = raw_s2_row + grp * 4;
            dst5[grp] = static_cast<uint32_t>(__ldg(p + 0))
                      | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                      | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                      | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
        }
        dst5[4] = static_cast<uint32_t>(__ldg(raw_s2_row + 16))
                | (static_cast<uint32_t>(__ldg(raw_s2_row + 17)) << 8)
                | 0x7F7F0000u;
    }
}

// Bit-Exact MXFP4-S2 2-Bit Relative UE8M0 Scale Unpacker for W1/W3 (8 scales -> 1 uint32_t, 2x smaller, 0.00000 KL!).
// Layout of packed uint32_t:
// bits [ 0..15]: 8 x 2-bit deltas (scale[k] - base_exp in {0,1,2,3})
// bits [16..23]: uint8_t base_exp
// bit [24] : 0 = exact 2-bit packed; 1 = outlier group (span > 3) -> exact raw 8-byte fallback!
__device__ __forceinline__ void nr_unpack_s8_mxfp4_s2(
    uint32_t pk, const uint8_t* __restrict__ raw8, uint32_t& lo4, uint32_t& hi4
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
        lo4 = __ldg(reinterpret_cast<const uint32_t*>(raw8 + 0));
        hi4 = __ldg(reinterpret_cast<const uint32_t*>(raw8 + 4));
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

// 2. GB10 24 MiB L2 Protection: evict-first streaming weight loads (keeps activations & KV L2-hot!)
__device__ __forceinline__ uint64_t nr_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 nr_ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = __ldg(reinterpret_cast<const uint4*>(ptr));
    (void)pol;
#endif
    return v;
}

// 3. Single-Slab 256-Byte Aligned GPU Arena Builder (1 cudaMalloc + 1 bulk H2D per layer!)
struct NrSlabBuilder {
    std::vector<uint8_t> host;

    explicit NrSlabBuilder(size_t reserve_bytes = 0) {
        if (reserve_bytes > 0) host.reserve(reserve_bytes);
    }

    size_t push_raw(const void* src, size_t nbytes) {
        if (!src || nbytes == 0) return static_cast<size_t>(-1);
        size_t off = (host.size() + 255ULL) & ~255ULL;
        host.resize(off + nbytes, 0);
        std::memcpy(host.data() + off, src, nbytes);
        return off;
    }

    size_t push_zero(size_t nbytes) {
        if (nbytes == 0) return static_cast<size_t>(-1);
        size_t off = (host.size() + 255ULL) & ~255ULL;
        host.resize(off + nbytes, 0);
        return off;
    }

    cudaError_t upload(uint8_t** out_dev, size_t* out_bytes, cudaStream_t stream) const {
        size_t sz = (host.size() + 255ULL) & ~255ULL;
        if (sz == 0) {
            *out_dev = nullptr;
            if (out_bytes) *out_bytes = 0;
            return cudaSuccess;
        }
        uint8_t* dp = nullptr;
        cudaError_t err = cudaMalloc(&dp, sz);
        if (err != cudaSuccess) return err;
        err = cudaMemcpyAsync(dp, host.data(), host.size(), cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            cudaFree(dp);
            return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            cudaFree(dp);
            return err;
        }
        *out_dev = dp;
        if (out_bytes) *out_bytes = sz;
        return cudaSuccess;
    }
};

template <typename T>
static inline T* nr_slab_ptr(uint8_t* base, size_t off) {
    return (off == static_cast<size_t>(-1) || !base) ? nullptr : reinterpret_cast<T*>(base + off);
}
