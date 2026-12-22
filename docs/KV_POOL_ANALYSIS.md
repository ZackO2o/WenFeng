# WenFeng v1.0.0 — 1M-Context Paged KV Pool Capacity, Safety & High-Concurrency Analysis

This document records the exact memory architecture, anti-explosion safety guards, and high-concurrency behavior of WenFeng's self-engineered **Radix-Superblock `PagedKvPool`** on **4× NVIDIA DGX Spark (GB10)** (`512 GiB` UMA cluster).

## 1. Static GPU Pool Allocation & Exact Token Capacity

- **Zero Dynamic `cudaMalloc` Growth**: At startup (`wenfeng_resident_fwd.cu`), each GB10 rank statically pre-allocates `max_kv_pages = 262,144` physical pages (`64` compressed tokens/page, `~27.4 KiB/page` covering FP4 CSA2 KV, FP8 Indexer keys/scales, and Quest/HISA per-page `[min, max]` bounding boxes) = **`~6.84 GiB` fixed per node**.
- **Hard 8 GiB OS Free-RAM Floor**: `ResidentMemoryPlan` (`crates/wenfeng-model/src/resident.rs`) reserves `HARD_MIN_FREE_RAM_BYTES = 8 GiB` per node; live 4-node production telemetry holds **`11.8–13.5 GiB` MemAvailable** and **`0 MiB` Swap**.
- **Logical Token Capacity (`6.71M` Hot Tokens)**:
  - DeepSeek-V4.1-Flash uses 4 CSA2 KV sources (`L2, L8, L14` at 2:1 compression; `L20` at 1:1 compression).
  - Each `128`-token content-addressed prefix block occupies **exact integer `5` GPU pages** (`src0: 1`, `src1: 1`, `src2: 1`, `src3: 2`).
  - Total logical capacity = `262,144 / 5 * 128 = 6,710,886` tokens:
    - **`C = 32` zero-sharing cold sessions**: **`209,715` tokens/session** (~204K each).
    - **TRUE 1M zero-sharing cold sessions**: **6 completely independent 1M sessions** concurrently resident.
    - **Shared-prefix Multi-Agent / Late-Layer LoRA SWA-Fork**: 32 concurrent agents sharing one 1M repository consume only 1 shared copy (`40,960` pages = `15.6%` of pool), leaving `84.4%` for diverging conversation tails.

## 2. Six-Layer Anti-Explosion Hardening

1. **L1-Resident `32 KiB` Contiguous TZCNT Bitset Allocator** (`resident.rs`): `O(1)` lowest-address page allocation (`0%` external fragmentation, maximal LPDDR5X & GPU L2 TLB locality).
2. **Radix Leaf-First + Redis Morris 8-bit Sampled-16 LFU Eviction** (`resident.rs`): Only evicts unpinned leaves (`refcount == 0 && child_count == 0`), protecting shared root system/repo prefixes structurally in `< 0.1 ms` with zero orphaned zombie blocks.
3. **2% Batch Headroom Eviction** (`resident.rs:909-913`): Reclaims `deficit + clamp(max_pages/64, 512..4096)` pages per eviction cycle, preventing 100%-full page thrashing (verified by 180s saturation hold: `kv_free = 220,964`, `+11.1%` steady throughput).
4. **Smooth `slot_cv` Queuing for BOTH Slot-Full AND KV-Full Concurrency** (`scheduler.rs`): If `< max_concurrency` ultra-long sessions (e.g., 7× 1M cold prompts) temporarily fill all 6.71M KV pages, arriving requests release their temporary slot and wait smoothly on `slot_cv` up to `WENFENG_QUEUE_TIMEOUT_SECS` instead of failing immediately with HTTP 429.
5. **Admission `/proc/meminfo` Safety Circuit-Breaker + RAII `SlotLease::drop`** (`scheduler.rs`): Enforces `MemAvailable >= 2048 MiB` and `SwapUsed <= 512 MiB` before admitting new sessions; client TCP disconnects or errors immediately drop `SlotLease` and reclaim pages/refcounts with zero leaks.
6. **Mid-Decode Graceful Single-Slot Isolation** (`gpu_worker.rs`): Even under pathological simultaneous growth across all 32 slots, any single request hitting `lease.reserve(...)` failure terminates cleanly (`kv_oom_indices`) and frees its pages without affecting sibling sessions or crashing the engine.

## 3. Tiered Storage Architecture Note (`kv_store.rs` vs `/v1/state/*`)

- The live production hot path uses **L0 GPU UMA Resident `PagedKvPool` (`6.71M` tokens)** + **4-Node Parallel NVMe Snapshot API (`/v1/state/save|load|fork`, `3.39 GiB/s` aggregate, `0.081 ms` CoW fork)**.
- `crates/wenfeng-model/src/kv_store.rs` (`TieredKvStore` L2 Slab + L3 NVMe) is retained as a tested standalone storage module for optional future automatic cold-prefix spilling; keeping it off the hot path avoids background UMA bandwidth contention on 4× GB10's `228 GB/s` bus while `6.71M` hot pages remain abundant.
