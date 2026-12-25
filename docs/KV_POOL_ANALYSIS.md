# WenFeng v1.9.2 — 1M-Context Paged KV Pool Capacity, Safety & High-Concurrency Analysis

This document records the exact memory architecture, anti-explosion safety guards, and high-concurrency behavior of WenFeng's self-engineered **Radix-Superblock `PagedKvPool`** on **4× NVIDIA DGX Spark (GB10)** (`512 GiB` UMA cluster).

## 1. Static & Elastic VMM GPU Pool Allocation & Exact Token Capacity

- **Elastic CUDA Virtual Memory (`WENFENG_VMM_KV=1`) + Hard Ceiling**: At startup (`wenfeng_resident_fwd.cu`), each GB10 rank defaults to `max_kv_pages = 131,072` physical pages (recommended `262,144` via `--kv-pages` for `6.71M` hot tokens; hard CLI ceiling `524,288`) where each page stores `64` compressed tokens across **`26,880 B`** of KV payload (`18,432 B` FP4 CSA2 KV + `8,192 B` FP8 Indexer keys + `256 B` scales; snapshot export moves exactly this `26,880 B`) plus `1 B` valid flag, with an optional `512 B` HISA `[min, max]` pair allocated only when Quest/turbo page filtering is enabled. That is **`3.28 GiB` at `131,072` pages** (`6.56 GiB` at `262,144`) for default lossless, or **`3.34 GiB` / `6.69 GiB`** when HISA metadata is enabled (`27,393 B/page` in that mode). With `WENFENG_VMM_KV=1`, physical backing grows on demand in `210 MiB` (`8,192`-page) chunks; v1.9.0–v1.9.2 additionally release freed tail slabs back to OS UMA (`cuMemUnmap` + `cuMemRelease` via `CMD_OP_RECLAIM_MEMORY=31`) under `MemGuard` pressure and 15 s idle sweeps.
- **Hard 8 GiB OS Free-RAM Floor**: `ResidentMemoryPlan` (`crates/wenfeng-model/src/resident.rs`) reserves `HARD_MIN_FREE_RAM_BYTES = 8 GiB` per node. Fresh-boot headroom is **`19.5–22.0 GiB`** on Rank 0 (`16.4 GiB` post-262K) and **`28.0–29.6 GiB`** on Workers (`24.5–24.9 GiB` post-262K) per [ARCHITECTURE.md §1](../ARCHITECTURE.md); live 4-node production telemetry under active traffic holds **`10–13.5 GiB`** MemAvailable and **`0 MiB`** Swap.
- **Logical Token Capacity (`3.36M` Default / `6.71M` at Recommended `262,144` Pages)**:
  - DeepSeek-V4.1-Flash uses 4 CSA2 KV sources (`L2, L8, L14` at 2:1 compression; `L20` at 1:1 compression).
  - Each `128`-token content-addressed prefix block occupies **exact integer `5` GPU pages** (`src0: 1`, `src1: 1`, `src2: 1`, `src3: 2`).
  - At `131,072` default pages: `131,072 / 5 * 128 = 3,355,392` hot tokens (~3.36M, supporting 3 independent 1M sessions or 32× 104K cold sessions).
  - At `262,144` pages (`--kv-pages 262144`): `262,144 / 5 * 128 = 6,710,784` hot tokens:
    - **`C = 32` zero-sharing cold sessions**: **`209,712` tokens/session** (~204K each).
    - **TRUE 1M zero-sharing cold sessions**: **6 completely independent 1M sessions** concurrently resident.
    - **Shared-prefix Multi-Agent / Late-Layer LoRA SWA-Fork**: 32 concurrent agents sharing one 1M repository consume only 1 shared copy (`40,960` pages = `15.6%` of a 262K-page pool), leaving `84.4%` for diverging conversation tails.

## 2. Seven-Layer Anti-Explosion Hardening

1. **L1-Resident `32 KiB` Contiguous TZCNT Bitset Allocator** (`resident.rs`): `O(1)` lowest-address page allocation (`0%` external fragmentation, maximal LPDDR5X & GPU L2 TLB locality).
2. **Radix Leaf-First + Redis Morris 8-bit Sampled-16 LFU Eviction** (`resident.rs`): Only evicts unpinned leaves (`refcount == 0 && child_count == 0`), protecting shared root system/repo prefixes structurally in `< 0.1 ms` with zero orphaned zombie blocks.
3. **2% Batch Headroom Eviction** (`resident.rs:1294-1297`): Reclaims `deficit + clamp(max_pages/64, 512..4096)` pages per eviction cycle, preventing 100%-full page thrashing (verified by 180s saturation hold: `kv_free = 220,964`, `+11.1%` steady throughput).
4. **Smooth `slot_cv` Queuing for BOTH Slot-Full AND KV-Full Concurrency** (`scheduler.rs`): If `< max_concurrency` ultra-long sessions (e.g., 7× 1M cold prompts) temporarily fill all 6.71M KV tokens, arriving requests release their temporary slot and wait smoothly on `slot_cv` up to `WENFENG_QUEUE_TIMEOUT_SECS` instead of failing immediately with HTTP 429.
5. **Relative-Swap + `MemAvailable` Admission MemGuard + RAII `SlotLease::drop`** (`scheduler.rs`): Enforces `WENFENG_MIN_AVAIL_MIB` (default `768` MiB, capped to `min(floor, 512)` MiB when `active_slots == 0`; `0` disables) and relative swap growth `WENFENG_MAX_SWAP_GROWTH_MIB` (default `+1024` MiB above post-boot baseline; `0` disables) — calling `malloc_trim(0)` and evicting up to `4,096` unpinned blocks before returning HTTP 429. Client TCP disconnects or errors immediately drop `SlotLease` and reclaim pages/refcounts with zero leaks.
6. **Mid-Decode Graceful Single-Slot Isolation** (`gpu_worker.rs`): Even under pathological simultaneous growth across all 32 slots, any single request hitting `lease.reserve(...)` failure terminates cleanly (`kv_oom_indices`) and frees its pages without affecting sibling sessions or crashing the engine.
7. **Numerical-Fault Prefix Quarantine** (`resident.rs`, v1.8.0–v1.9.2): If a slot encounters a non-finite logit or invalid token, zero-sync sentinel `-1` propagation routes it to `quarantine_if_corrupt_token()` (16-hex incident ID), and `taint_and_purge_slot_prefixes` releases its pinned short/tail snapshots and purges unpinned Radix leaves bottom-up, so future requests never inherit tainted KV (covered by the deterministic quarantine unit test). Under urgent `MemGuard` pressure, v1.9.2 `TieredKvStore::clear_l2_ram` drops L2 RAM slabs before admission backpressure.

## 3. Tiered Storage Architecture Note (`kv_store.rs` vs `/v1/state/*`)

- The live production hot path uses **L0 GPU UMA Resident `PagedKvPool` (`6.71M` tokens)** + **4-Node Parallel NVMe Snapshot API (`/v1/state/save|load|fork`, `3.39 GiB/s` aggregate, `0.081 ms` CoW fork)**.
- `crates/wenfeng-model/src/kv_store.rs` (`TieredKvStore` L2 Slab + L3 NVMe) is retained as a tested standalone storage module for optional future automatic cold-prefix spilling; keeping it off the hot path avoids background UMA bandwidth contention on 4× GB10's `228 GB/s` bus while the `6.71M`-token pool remains abundant.
