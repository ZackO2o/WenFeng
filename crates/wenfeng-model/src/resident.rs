//! Resident zero-copy 40-layer weight memory planner & O(1) Paged 1M-Context KV Pool
//! with hard 8 GiB OS free-RAM safety floor (zero Swap, zero Watchdog/OOM risk).

use std::collections::HashMap;
use wenfeng_pack::safetensors::SafetensorsIndex;

pub const HARD_MIN_FREE_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB hard OS safety floor
pub const KV_BYTES_PER_TOK_RANK: u64 = 890; // 4-source CSA2 FP4 KV + index keys (ratios 2,2,2,1)
pub const KV_PAGE_TOKENS: usize = 64;
/// Content-addressed Prefix Block granularity = 128 logical tokens!
/// Exact integer page alignment across ALL 4 CSA2 sources:
/// - src 0, 1, 2 (ratio=2): 128/2 = 64 entries = EXACTLY 1 GPU page each
/// - src 3 (ratio=1): 128/1 = 128 entries = EXACTLY 2 GPU pages
/// Zero partial-page overlap, zero CoW write conflict, even-aligned 2:1 compressor!
pub const PREFIX_BLOCK_TOKENS: usize = 128;
pub const MAX_SWA_SNAPSHOTS: usize = 255; // Slot 255 reserved for 0-ULP inline SWA-128 snapshot staging!
pub const INLINE_SWA_SNAP_SLOT: i32 = MAX_SWA_SNAPSHOTS as i32;
/// Exact 0-ULP causal receptive field of all 40 layers' SWA-128 rings (`128 + 39*127 = 5081`, plus 40-tok CED margin):
/// Recomputing just 41 blocks (5,248 tokens) with read-only shared CSA2 KV reconstructs bit-exact 40L SWA-128!
pub const SWA_BRIDGE_BLOCKS: usize = 41;
pub const SWA_BRIDGE_TOKENS: usize = SWA_BRIDGE_BLOCKS * PREFIX_BLOCK_TOKENS;
pub const SWA_WINDOW: usize = 128;
pub const NUM_KV_SOURCES: usize = 4;
pub const KV_SOURCE_LAYERS: [usize; NUM_KV_SOURCES] = [2, 8, 14, 20];
pub const KV_COMPRESS_RATIOS: [usize; NUM_KV_SOURCES] = [2, 2, 2, 1];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Exact 0-ULP 32x32 block-scaled FP8 across all 40 layers + Cert-INT8 0-ULP LM Head.
    Lossless,
    /// L0/L1/L39 exact FP8 + L2..L38 online MXFP4v2 dense attention + Cert-INT8 0-ULP LM Head.
    Turbo,
}

impl PrecisionMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
            Self::Turbo => "turbo",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResidentMemoryPlan {
    pub mode: PrecisionMode,
    pub total_ram_bytes: u64,
    pub raw_pack_bytes: u64,
    pub tp4_sliced_attn_saved_bytes: u64,
    pub tp4_sliced_mtp_saved_bytes: u64,
    pub turbo_mxfp4_saved_bytes: u64,
    pub resident_weights_bytes: u64,
    pub cert_int8_head_bytes: u64,
    pub runtime_workspace_bytes: u64,
    pub kv_pool_budget_bytes: u64,
    pub max_kv_tokens_cluster: u64,
    pub max_kv_pages_per_rank: usize,
    pub free_ram_floor_bytes: u64,
}

impl ResidentMemoryPlan {
    /// Computes an exact resident unified-memory budget for one GB10 rank (`total_ram_bytes`,
    /// typically 123 GiB usable out of 128 GiB LPDDR5X) directly from a Hugging Face `SafetensorsIndex`.
    pub fn from_safetensors(st: &SafetensorsIndex, mode: PrecisionMode, total_ram_bytes: u64) -> Self {
        let mut non_vision_per_rank = 0u64;
        for (name, meta) in &st.tensors {
            if name.starts_with("vision")
                || name.starts_with("aligner")
                || name.starts_with("projector")
                || name.contains(".engram.embed.")
            {
                continue;
            }
            if name.contains(".experts.") || name == "head.weight" || name == "lm_head.weight" {
                non_vision_per_rank += meta.data_len / 4;
            } else {
                non_vision_per_rank += meta.data_len;
            }
        }

        // Exact TP4 attention slicing savings per rank across 40 layers + 3 MTP layers:
        // wq_b (40 MiB -> 10 MiB), wo_a (32 MiB -> 8 MiB), wo_b (40 MiB -> 10 MiB) = 84 MiB/layer saved!
        let tp4_sliced_attn_saved_bytes: u64 = 43 * (84 * 1024 * 1024);
        // Exact TP4 column-slicing of mtp.{0,1,2}.main_proj [5120, 15360] (75 MiB -> 18.75 MiB) = 56.25 MiB * 3
        let tp4_sliced_mtp_saved_bytes: u64 = 3 * (56_250 * 1024);

        // Dense attention stays exact native MXFP8 in all modes (0-ULP lossless parity):
        let turbo_mxfp4_saved_bytes: u64 = 0;

        let resident_weights_bytes = non_vision_per_rank
            .saturating_sub(tp4_sliced_attn_saved_bytes)
            .saturating_sub(tp4_sliced_mtp_saved_bytes);

        let cert_int8_head_bytes: u64 = 165_871_616; // in-memory Cert-INT8 LM head (~158.2 MiB/rank)
        let runtime_workspace_bytes: u64 = 2_048 * 1024 * 1024; // ~2.0 GiB activations (post Engram alias) + CUDA Graphs + RDMA slab + SWA rings

        let fixed_used = resident_weights_bytes + cert_int8_head_bytes + runtime_workspace_bytes + HARD_MIN_FREE_RAM_BYTES;
        let kv_pool_budget_bytes = total_ram_bytes.saturating_sub(fixed_used);
        let max_kv_tokens_cluster = kv_pool_budget_bytes / KV_BYTES_PER_TOK_RANK;
        let max_kv_pages_per_rank = (max_kv_tokens_cluster as usize) / KV_PAGE_TOKENS;

        Self {
            mode,
            total_ram_bytes,
            raw_pack_bytes: non_vision_per_rank,
            tp4_sliced_attn_saved_bytes,
            tp4_sliced_mtp_saved_bytes,
            turbo_mxfp4_saved_bytes,
            resident_weights_bytes,
            cert_int8_head_bytes,
            runtime_workspace_bytes,
            kv_pool_budget_bytes,
            max_kv_tokens_cluster,
            max_kv_pages_per_rank,
            free_ram_floor_bytes: HARD_MIN_FREE_RAM_BYTES,
        }
    }
}

/// Content-addressed descriptor of one multimodal image placeholder span inside `prompt_tokens`.
/// Enables 0-contamination prefix caching when distinct images expand to identical `129264` placeholder IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpanHash {
    /// Starting token index of the image span inside `prompt_tokens`.
    pub start_tok: usize,
    /// Number of logical placeholder tokens occupied by the image (`[IMG_START .. IMG_END]`).
    pub n_tok: usize,
    /// 128-bit content hash `(h0, h1)` over preprocessed BF16 ViT patches + grid geometry.
    pub content_hash: [u64; 2],
}

/// Content-addressed 128-token Prefix KV Block with EXACT token + multimodal hash verification (0% collision risk!),
/// Copy-on-Write refcounting, and optional 40-layer SWA-128 GPU snapshot ID for 0-ULP exact skip!
#[derive(Debug, Clone)]
pub struct CachedPrefixBlock {
    pub hash: u64,
    /// Parent radix block hash (`0` for root block 0) for Leaf-First eviction (0 orphaned zombies!).
    pub parent_hash: u64,
    /// Number of active child blocks in `prefix_cache` (only `child_count == 0` leaves are evictable!).
    pub child_count: u32,
    pub tokens: [i32; PREFIX_BLOCK_TOKENS],
    /// Deterministic multimodal content hash over image spans overlapping this block (`0` for pure-text blocks).
    pub mm_hash: u64,
    /// Exact GPU pages: `[src0_r2, src1_r2, src2_r2, src3_r1_lo, src3_r1_hi]` (5 pages/block!)
    pub pages: [u32; 5],
    /// Optional 40-layer SWA-128 GPU snapshot ID (`0..MAX_SWA_SNAPSHOTS`) captured right after this block!
    pub swa_snap_id: Option<i32>,
    /// Plugin tag (`0` = base stock) owning `swa_snap_id`.
    pub swa_tag: i32,
    /// Additional per-endpoint SWA-128 fork snapshots `(swa_tag, snap_id)` sharing the exact same
    /// 0-copy CSA2 KV pages (powers World-First 1M Late-Layer SWA-Fork across `stock`/`ultra`/`uncensored`!).
    pub alt_swa_snaps: Vec<(i32, i32)>,
    pub refcount: u32,
    pub last_used_tick: u64,
    /// Redis-inspired 8-bit logarithmic Morris LFU counter (initial 5, max 255) + decay tick
    pub lfu_counter: u8,
    pub lfu_decay_tick: u64,
    /// 2-bit information-theoretic salience tier (`0 = Noise/Low-reuse`, `1 = Normal`, `2 = Structured Anchor`).
    /// Biases Sampled-16 LFU victim eviction so high-entropy noise leaves evict ahead of valuable code/doc prefixes
    /// (zero GPU cost, zero KV math change -> 100% 0-ULP lossless).
    pub salience_tier: u8,
    /// Block depth index (`0` = tokens `0..128`, `128` = `16K`, `512` = `64K`) for bounded warm long-prefix eviction credit.
    pub block_depth: u16,
    /// Quarantined due to a numerical fault on a slot that used/shared this block:
    /// excluded from all future prefix matches and freed immediately when `refcount == 0 && child_count == 0`.
    pub tainted: bool,
}

/// Zero-allocation stack-only $O(128 \log 128)$ 2-bit block salience classifier:
/// - `0` (Noise/Loop): `>= 124 / 128` (`>= 96.9%` unique random hashes) OR `<= 12 / 128` degenerate loops
/// - `2` (Anchor): `36..=104 / 128` structured code, APIs, and contracts
/// - `1` (Normal): all other blocks (rich CJK/English prose, mixed tables)
#[inline]
pub fn classify_prefix_block_salience(tokens: &[i32; PREFIX_BLOCK_TOKENS]) -> u8 {
    let mut tmp = *tokens;
    tmp.sort_unstable();
    let mut uniq = 1usize;
    for i in 1..PREFIX_BLOCK_TOKENS {
        if tmp[i] != tmp[i - 1] {
            uniq += 1;
        }
    }
    if uniq >= 124 || uniq <= 12 {
        0
    } else if (36..=104).contains(&uniq) {
        2
    } else {
        1
    }
}

/// Short `< 128` token 0-ULP Prefix Snapshot (`16..=126` even tokens) using 4–5 private snapshot pages + 1 SWA-128 snap.
pub const MAX_SHORT_PREFIX_ENTRIES: usize = 256;
pub const MIN_SHORT_PREFIX_TOKENS: usize = 16;

#[derive(Debug, Clone)]
pub struct ShortPrefixEntry {
    pub key: u64,
    /// `0` for `< 128` root short prefixes, or the committed Radix leaf hash (`chain_hashes[pin_blocks - 1]`)
    /// for `> 128` long-prompt exact sub-block tails (`tail_len` in `2..=126`, even).
    pub parent_hash: u64,
    pub kv_salt: u64,
    pub swa_tag: i32,
    /// Multimodal content hash over `[base..base + tokens.len())` (`0` for pure-text prefixes).
    pub mm_hash: u64,
    pub tokens: Vec<i32>,
    /// Snapshot pages `[src0_r2, src1_r2, src2_r2, src3_r1_lo, src3_r1_hi]` (`u32::MAX` for unused `pages[4]` when `len <= 64`).
    pub pages: [u32; 5],
    pub swa_snap_id: i32,
    pub refcount: u32,
    pub last_used_tick: u64,
    pub lfu_counter: u8,
    pub lfu_decay_tick: u64,
    pub tainted: bool,
    /// When `true`, `d_last_hidden_snap[swa_snap_id]` holds the 0-ULP post-`final_norm` BF16 hidden
    /// vector for an exact full-prompt hit (0-layer `<1.5 ms` TTFT replay!).
    pub has_last_hidden: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixMatch {
    pub matched_blocks: usize,
    pub matched_tokens: usize,
    pub uncached_tokens: usize,
    /// When `Some(snap_id)`, holds the 0-ULP exact 40-layer SWA-128 ring at `matched_tokens` (instant 0-bridge skip!).
    pub swa_snap_id: Option<i32>,
    /// Starting token position for GPU prefill (`== matched_tokens` on SWA-snap hit, or `matched_tokens - SWA_BRIDGE_TOKENS` on SWA-Bridge hit).
    pub prefill_start_tokens: usize,
    /// When `> 0`, CSA2 KV pages for `[0..readonly_kv_end)` are shared read-only (GPU skips overwriting them during SWA-Bridge!).
    pub readonly_kv_end: usize,
    /// When `> 0`, capture & promote a permanent SWA-128 fork snapshot at `fork_snap_pos` right after SWA-Bridge completes!
    pub fork_snap_pos: usize,
    /// When `short_kv_copy_len > 0`, D2D `(dst_page, src_page)` pairs to restore a `< 128` token short-prefix snapshot!
    pub short_kv_copy: [(i32, i32); 5],
    pub short_kv_copy_len: u8,
    /// When `true`, the full prompt matched an exact `LAST_HIDDEN_REPLAY` entry (`prefill_start_tokens == prompt_len`):
    /// restore KV + SWA/carry snapshot and run ONLY the LM head on `d_last_hidden_snap[swa_snap_id]` (0 layers, `<1.5 ms` TTFT!).
    pub exact_hidden_replay: bool,
}

#[inline]
fn splitmix64_mix(mut h: u64, x: u64) -> u64 {
    h ^= x.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
    h ^ (h >> 31)
}

/// Computes a deterministic 64-bit multimodal content hash for all `image_spans` overlapping `[range_start, range_end)`.
/// Returns strictly `0` when no image span overlaps (100% compatible with pure-text blocks!),
/// and a guaranteed non-zero hash whenever one or more image spans overlap.
#[inline]
pub fn range_mm_hash(range_start: usize, range_end: usize, image_spans: &[ImageSpanHash]) -> u64 {
    let mut h = 0u64;
    let mut count = 0u64;
    for span in image_spans {
        if span.n_tok == 0 {
            continue;
        }
        let span_end = span.start_tok.saturating_add(span.n_tok);
        if span.start_tok < range_end && span_end > range_start {
            if count == 0 {
                h = 0xD6E8_FEB8_6659_FD93u64;
            }
            count += 1;
            h = splitmix64_mix(h, span.content_hash[0]);
            h = splitmix64_mix(h, span.content_hash[1]);
            h = splitmix64_mix(h, span.start_tok as u64);
            h = splitmix64_mix(h, span.n_tok as u64);
        }
    }
    if count == 0 {
        0
    } else {
        let h = splitmix64_mix(h, count);
        if h == 0 { 1 } else { h }
    }
}

/// Computes the multimodal content hash for 128-token prefix block `block_idx`.
/// Returns strictly `0` when no image span overlaps `[block_idx * 128, (block_idx + 1) * 128)`.
#[inline]
pub fn block_mm_hash(block_idx: usize, image_spans: &[ImageSpanHash]) -> u64 {
    let blk_start = block_idx * PREFIX_BLOCK_TOKENS;
    let blk_end = blk_start + PREFIX_BLOCK_TOKENS;
    range_mm_hash(blk_start, blk_end, image_spans)
}

/// 64-bit SplitMix chained block hash for 128-token KV prefix blocks.
#[inline]
pub fn hash_prefix_block(parent_hash: u64, tokens: &[i32; PREFIX_BLOCK_TOKENS]) -> u64 {
    let mut h = parent_hash ^ 0x9E37_79B9_7F4A_7C15u64;
    for &t in tokens {
        h ^= (t as u64).wrapping_add(0x9E37_79B9_7F4A_7C15u64);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
        h ^= h >> 31;
    }
    h
}

/// 64-bit SplitMix chained block hash incorporating optional multimodal content hash.
/// Returns the exact same hash as `hash_prefix_block(parent_hash, tokens)` when `mm_hash == 0`.
#[inline]
pub fn hash_prefix_block_mm(
    parent_hash: u64,
    tokens: &[i32; PREFIX_BLOCK_TOKENS],
    mm_hash: u64,
) -> u64 {
    let h = hash_prefix_block(parent_hash, tokens);
    if mm_hash == 0 {
        h
    } else {
        splitmix64_mix(h, mm_hash)
    }
}

/// Radix-Superblock Ultra-KV Pool (`O(1)` Contiguous Bitset Allocator + Leaf-First Sampled-16 LFU
/// + 0-ULP Exact 128-Token Content-Addressed Prefix Caching + SWA-Bridge Snapshotless Radix Reconstruction):
/// - Contiguous `u64` TZCNT bitset packs physical pages sequentially for maximum LPDDR5X & GPU L2 TLB locality!
/// - Radix Leaf-First `O(1)` Sampled-16 LFU eviction guarantees 0 orphaned zombie blocks & `< 0.1 ms` eviction!
/// - SWA-Bridge reconstructs 0-ULP bit-exact 40-layer SWA-128 rings at ANY diverging radix fork in 5,248 tokens,
/// then auto-promotes a permanent SWA-128 snapshot (`255` slots) so subsequent agents hit 100% instantly!
#[derive(Debug)]
pub struct PagedKvPool {
    max_pages: usize,
    /// L1-hot bitset (`1` = free page, `0` = allocated); 262,144 pages = only 32 KiB!
    free_bits: Vec<u64>,
    free_count: usize,
    alloc_hint_word: usize,
    free_swa_snaps: Vec<i32>,
    slot_pages: Vec<[Vec<u32>; NUM_KV_SOURCES]>,
    slot_pinned_prefixes: Vec<Vec<u64>>,
    slot_pinned_short: Vec<Option<u64>>,
    slot_tokens: Vec<usize>,
    slot_active: Vec<bool>,
    prefix_cache: HashMap<u64, CachedPrefixBlock>,
    short_prefixes: Vec<ShortPrefixEntry>,
    next_short_key: u64,
    /// O(1) swap-remove index of all radix leaves (`child_count == 0`) for Sampled-16 LFU eviction.
    leaves: Vec<u64>,
    leaf_pos: HashMap<u64, usize>,
    /// O(1) swap-remove index of blocks owning an SWA-128 snapshot (`<= 255` entries!) for instant steal.
    snap_owners: Vec<u64>,
    snap_owner_pos: HashMap<u64, usize>,
    evict_cursor: u64,
    lru_tick: u64,
    pub prefix_hits_total: u64,
    pub swa_bridge_hits: u64,
    pub prefix_tokens_saved: u64,
    pub prefix_evictions: u64,
}

impl PagedKvPool {
    pub fn new(max_slots: usize, max_pages: usize) -> Self {
        let n_words = max_pages.div_ceil(64);
        let mut free_bits = vec![u64::MAX; n_words];
        let rem = max_pages & 63;
        if rem != 0 && n_words > 0 {
            free_bits[n_words - 1] = (1u64 << rem) - 1;
        }
        let mut free_swa_snaps = Vec::with_capacity(MAX_SWA_SNAPSHOTS);
        for s in (0..MAX_SWA_SNAPSHOTS as i32).rev() {
            free_swa_snaps.push(s);
        }
        let slot_pages = (0..max_slots)
            .map(|_| [Vec::new(), Vec::new(), Vec::new(), Vec::new()])
            .collect();
        let slot_pinned_prefixes = (0..max_slots).map(|_| Vec::new()).collect();
        Self {
            max_pages,
            free_bits,
            free_count: max_pages,
            alloc_hint_word: 0,
            free_swa_snaps,
            slot_pages,
            slot_pinned_prefixes,
            slot_pinned_short: vec![None; max_slots],
            slot_tokens: vec![0; max_slots],
            slot_active: vec![false; max_slots],
            prefix_cache: HashMap::new(),
            short_prefixes: Vec::with_capacity(MAX_SHORT_PREFIX_ENTRIES),
            next_short_key: 1,
            leaves: Vec::new(),
            leaf_pos: HashMap::new(),
            snap_owners: Vec::with_capacity(MAX_SWA_SNAPSHOTS),
            snap_owner_pos: HashMap::with_capacity(MAX_SWA_SNAPSHOTS),
            evict_cursor: 0x9E37_79B9_7F4A_7C15u64,
            lru_tick: 0,
            prefix_hits_total: 0,
            swa_bridge_hits: 0,
            prefix_tokens_saved: 0,
            prefix_evictions: 0,
        }
    }

    /// O(1) lowest-index contiguous physical page allocator (`TZCNT` over L1-resident bitset).
    #[inline]
    fn alloc_page(&mut self) -> Option<u32> {
        if self.free_count == 0 {
            return None;
        }
        let n = self.free_bits.len();
        let mut w = self.alloc_hint_word.min(n.saturating_sub(1));
        for _ in 0..n {
            let word = self.free_bits[w];
            if word != 0 {
                let bit = word.trailing_zeros() as usize;
                self.free_bits[w] &= !(1u64 << bit);
                self.free_count -= 1;
                self.alloc_hint_word = w;
                return Some(((w << 6) + bit) as u32);
            }
            w += 1;
            if w == n {
                w = 0;
            }
        }
        None
    }

    /// O(1) bit-set physical page release keeping low physical addresses packed first.
    #[inline]
    fn free_page(&mut self, pg: u32) {
        let idx = pg as usize;
        if idx >= self.max_pages {
            return;
        }
        let w = idx >> 6;
        let mask = 1u64 << (idx & 63);
        if (self.free_bits[w] & mask) == 0 {
            self.free_bits[w] |= mask;
            self.free_count += 1;
            if w < self.alloc_hint_word {
                self.alloc_hint_word = w;
            }
        }
    }

    /// Returns the highest currently allocated physical KV page index (`None` if pool is completely empty).
    /// Used by Elastic CUDA VMM physical slab reclamation to safely unmap unused tail slabs.
    pub fn max_allocated_page(&self) -> Option<usize> {
        if self.free_count >= self.max_pages {
            return None;
        }
        let n_words = self.free_bits.len();
        for w in (0..n_words).rev() {
            let valid_bits = (self.max_pages - (w << 6)).min(64);
            let valid_mask = if valid_bits == 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
            let used_mask = (!self.free_bits[w]) & valid_mask;
            if used_mask != 0 {
                let top_bit = 63 - used_mask.leading_zeros() as usize;
                return Some((w << 6) + top_bit);
            }
        }
        None
    }

    #[inline]
    fn add_leaf(&mut self, h: u64) {
        if !self.leaf_pos.contains_key(&h) {
            let idx = self.leaves.len();
            self.leaves.push(h);
            self.leaf_pos.insert(h, idx);
        }
    }

    #[inline]
    fn remove_leaf(&mut self, h: u64) {
        if let Some(idx) = self.leaf_pos.remove(&h) {
            let last = self.leaves.pop().unwrap();
            if idx < self.leaves.len() {
                self.leaves[idx] = last;
                self.leaf_pos.insert(last, idx);
            }
        }
    }

    #[inline]
    fn add_snap_owner(&mut self, h: u64) {
        if !self.snap_owner_pos.contains_key(&h) {
            let idx = self.snap_owners.len();
            self.snap_owners.push(h);
            self.snap_owner_pos.insert(h, idx);
        }
    }

    #[inline]
    fn remove_snap_owner(&mut self, h: u64) {
        if let Some(idx) = self.snap_owner_pos.remove(&h) {
            let last = self.snap_owners.pop().unwrap();
            if idx < self.snap_owners.len() {
                self.snap_owners[idx] = last;
                self.snap_owner_pos.insert(last, idx);
            }
        }
    }

    pub fn alloc_slot(&mut self) -> Option<usize> {
        for (i, active) in self.slot_active.iter_mut().enumerate() {
            if !*active {
                *active = true;
                self.slot_tokens[i] = 0;
                self.slot_pinned_prefixes[i].clear();
                return Some(i);
            }
        }
        None
    }

    /// Redis `volatile-lfu` logarithmic increment (Morris counter: p = 1 / (baseval * lfu_log_factor + 1)).
    #[inline]
    fn lfu_touch(counter: &mut u8, decay_tick: &mut u64, now_tick: u64, rng_mix: u64) {
        // Decay 1 unit per 64 global ticks of inactivity (prevents stale hot blocks from sticking forever)
        let elapsed = now_tick.saturating_sub(*decay_tick);
        let decay = (elapsed / 64).min(255) as u8;
        *counter = counter.saturating_sub(decay);
        *decay_tick = now_tick;
        if *counter < 255 {
            let baseval = (*counter).saturating_sub(5) as u64;
            let denom = baseval.saturating_mul(10).saturating_add(1);
            let r = (rng_mix ^ now_tick.wrapping_mul(0x9E37_79B9_7F4A_7C15u64)) % denom;
            if r == 0 {
                *counter = counter.saturating_add(1);
            }
        }
    }

    #[inline]
    fn lfu_effective_score(blk: &CachedPrefixBlock, now_tick: u64) -> (u8, u64) {
        let elapsed = now_tick.saturating_sub(blk.lfu_decay_tick);
        let decayed = blk.lfu_counter.saturating_sub((elapsed / 64).min(255) as u8);
        // Semantic salience weighting: evict Noise/Loop leaves (tier 0) first; protect active
        // Structured Anchors (tier 2) ONLY while `decayed > 0` so dead old anchors still evict!
        let weighted = match blk.salience_tier {
            0 => decayed.saturating_sub(3),
            2 if decayed > 0 => decayed.saturating_add(4),
            _ => decayed,
        };
        // Bounded recency credit for warm long-context prefix leaves (>=16K / >=64K):
        // shields expensive 64K-1M agent prefixes from transient short-prompt churn while
        // decaying cleanly to 0 once idle > 64 ticks so stale blocks always evict!
        let age = now_tick.saturating_sub(blk.last_used_tick);
        let (depth_lfu, depth_tick) = if age <= 64 {
            if blk.block_depth >= 512 {
                (6u8, 24u64)
            } else if blk.block_depth >= 128 {
                (2u8, 8u64)
            } else {
                (0u8, 0u64)
            }
        } else {
            (0u8, 0u64)
        };
        (
            weighted.saturating_add(depth_lfu),
            blk.last_used_tick.saturating_add(depth_tick),
        )
    }

    /// O(1) Radix Leaf-First Sampled-16 LFU Eviction:
    /// - ONLY evicts unpinned leaves (`refcount == 0 && child_count == 0`) -> 0 orphaned zombie blocks!
    /// - Shared root system prompts (`child_count > 0`) are structurally immune until all diverging leaves evict!
    /// - Samples up to 16 leaves in O(1) (`< 0.1 ms` for 1,000 blocks vs 250 ms O(N^2) scan!).
    pub fn evict_lru_unpinned(&mut self, needed_pages: usize) -> usize {
        let mut reclaimed = 0usize;
        let now_tick = self.lru_tick;
        while reclaimed < needed_pages && (!self.leaves.is_empty() || !self.short_prefixes.is_empty()) {
            let n = self.leaves.len();
            let mut best_h: Option<u64> = None;
            let mut best_score = (u8::MAX, u64::MAX);
            if n <= 32 {
                for &h in &self.leaves {
                    if let Some(b) = self.prefix_cache.get(&h) {
                        if b.refcount == 0 {
                            let sc = Self::lfu_effective_score(b, now_tick);
                            if best_h.is_none() || sc < best_score {
                                best_score = sc;
                                best_h = Some(h);
                            }
                        }
                    }
                }
            } else {
                let mut found = 0usize;
                let max_probes = n.min(64);
                for _ in 0..max_probes {
                    self.evict_cursor = self.evict_cursor.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
                    let mut z = self.evict_cursor;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
                    let idx = ((z ^ (z >> 27)) as usize) % n;
                    let h = self.leaves[idx];
                    if let Some(b) = self.prefix_cache.get(&h) {
                        if b.refcount == 0 {
                            let sc = Self::lfu_effective_score(b, now_tick);
                            if best_h.is_none() || sc < best_score {
                                best_score = sc;
                                best_h = Some(h);
                            }
                            found += 1;
                            if found >= 16 {
                                break;
                            }
                        }
                    }
                }
                if best_h.is_none() {
                    // Fallback linear pass over leaves ONLY when all 64 sampled leaves are pinned
                    for &h in &self.leaves {
                        if let Some(b) = self.prefix_cache.get(&h) {
                            if b.refcount == 0 {
                                let sc = Self::lfu_effective_score(b, now_tick);
                                if best_h.is_none() || sc < best_score {
                                    best_score = sc;
                                    best_h = Some(h);
                                }
                            }
                        }
                    }
                }
            }
            let Some(vh) = best_h else {
                // Reclaim unpinned `< 128` short-prefix snapshots if radix leaves cannot cover the deficit.
                if let Some((sidx, _)) = self.find_short_evict_victim(now_tick) {
                    let e = self.short_prefixes.swap_remove(sidx);
                    for &pg in &e.pages {
                        if pg != u32::MAX {
                            self.free_page(pg);
                            reclaimed += 1;
                        }
                    }
                    self.free_swa_snaps.push(e.swa_snap_id);
                    self.prefix_evictions += 1;
                    continue;
                }
                break;
            };
            self.remove_leaf(vh);
            if let Some(blk) = self.prefix_cache.remove(&vh) {
                for &pg in &blk.pages {
                    self.free_page(pg);
                    reclaimed += 1;
                }
                if let Some(sid) = blk.swa_snap_id {
                    self.remove_snap_owner(vh);
                    self.free_swa_snaps.push(sid);
                }
                for &(_, sid) in &blk.alt_swa_snaps {
                    if !self.free_swa_snaps.contains(&sid) {
                        self.free_swa_snaps.push(sid);
                    }
                }
                if !blk.alt_swa_snaps.is_empty() {
                    self.remove_snap_owner(vh);
                }
                if blk.parent_hash != 0 {
                    let parent_now_leaf = if let Some(parent) = self.prefix_cache.get_mut(&blk.parent_hash) {
                        parent.child_count = parent.child_count.saturating_sub(1);
                        parent.child_count == 0
                    } else {
                        false
                    };
                    if parent_now_leaf {
                        self.add_leaf(blk.parent_hash);
                    }
                }
                self.prefix_evictions += 1;
            }
        }
        reclaimed
    }

    /// SSD-TRIM High-Address-First Unpinned Tail Eviction:
    /// Defeats VMM tail-pinning by evicting unpinned radix leaves and short-prefix entries whose
    /// physical pages sit at the highest indices (above the live watermark), allowing `nr_engine_vmm_shrink`
    /// to actually `cuMemUnmap` physical UMA slabs instead of returning 0 MiB behind a single high leaf.
    pub fn evict_high_tail_unpinned(&mut self, max_evict_blocks: usize) -> usize {
        let mut evicted_blocks = 0usize;
        while evicted_blocks < max_evict_blocks {
            let Some(cur_max) = self.max_allocated_page() else {
                break;
            };
            // Find unpinned radix leaf holding the highest physical page index
            let mut best_leaf: Option<(u32, u64)> = None;
            for &h in &self.leaves {
                if let Some(b) = self.prefix_cache.get(&h) {
                    if b.refcount == 0 {
                        let hi = b.pages.iter().copied().max().unwrap_or(0);
                        if best_leaf.map_or(true, |(bh, _)| hi > bh) {
                            best_leaf = Some((hi, h));
                        }
                    }
                }
            }
            // Also check unpinned short-prefix entries holding high pages (NEVER evict refcount > 0!)
            let mut best_short: Option<(u32, usize)> = None;
            for (i, e) in self.short_prefixes.iter().enumerate() {
                if e.refcount != 0 {
                    continue;
                }
                let hi = e.pages.iter().copied().filter(|&p| p != u32::MAX).max().unwrap_or(0);
                if best_short.map_or(true, |(bh, _)| hi > bh) {
                    best_short = Some((hi, i));
                }
            }
            // Only evict if the highest unpinned entry is actually near/at the live tail (within top 8,192 pages)
            let tail_floor = cur_max.saturating_sub(8192) as u32;
            let leaf_hi = best_leaf.map(|(p, _)| p).unwrap_or(0);
            let short_hi = best_short.map(|(p, _)| p).unwrap_or(0);
            if leaf_hi < tail_floor && short_hi < tail_floor {
                break;
            }
            if best_short.is_some() && short_hi >= leaf_hi {
                let Some((_, sidx)) = best_short else { break };
                let e = self.short_prefixes.swap_remove(sidx);
                for &pg in &e.pages {
                    if pg != u32::MAX {
                        self.free_page(pg);
                    }
                }
                self.free_swa_snaps.push(e.swa_snap_id);
                self.prefix_evictions += 1;
                evicted_blocks += 1;
            } else {
                let Some((_, vh)) = best_leaf else { break };
                self.remove_leaf(vh);
                if let Some(blk) = self.prefix_cache.remove(&vh) {
                    for &pg in &blk.pages {
                        self.free_page(pg);
                    }
                    if let Some(sid) = blk.swa_snap_id {
                        self.remove_snap_owner(vh);
                        self.free_swa_snaps.push(sid);
                    }
                    for &(_, sid) in &blk.alt_swa_snaps {
                        if !self.free_swa_snaps.contains(&sid) {
                            self.free_swa_snaps.push(sid);
                        }
                    }
                    if !blk.alt_swa_snaps.is_empty() {
                        self.remove_snap_owner(vh);
                    }
                    if blk.parent_hash != 0 {
                        let parent_now_leaf = if let Some(parent) = self.prefix_cache.get_mut(&blk.parent_hash) {
                            parent.child_count = parent.child_count.saturating_sub(1);
                            parent.child_count == 0
                        } else {
                            false
                        };
                        if parent_now_leaf {
                            self.add_leaf(blk.parent_hash);
                        }
                    }
                    self.prefix_evictions += 1;
                    evicted_blocks += 1;
                }
            }
        }
        evicted_blocks
    }

    fn alloc_swa_snap_id(&mut self) -> Option<i32> {
        if let Some(id) = self.free_swa_snaps.pop() {
            return Some(id);
        }
        // O(255) scan over snap_owners ONLY (never scans 50,000 prefix_cache entries!)
        let now_tick = self.lru_tick;
        let mut victim: Option<u64> = None;
        let mut best_score = (u8::MAX, u64::MAX);
        for &h in &self.snap_owners {
            if let Some(b) = self.prefix_cache.get(&h) {
                if b.refcount == 0 && (b.swa_snap_id.is_some() || !b.alt_swa_snaps.is_empty()) {
                    let sc = Self::lfu_effective_score(b, now_tick);
                    if victim.is_none() || sc < best_score {
                        best_score = sc;
                        victim = Some(h);
                    }
                }
            }
        }
        if let Some(vh) = victim {
            let (stolen, keep_owner) = if let Some(blk) = self.prefix_cache.get_mut(&vh) {
                if let Some((_, sid)) = blk.alt_swa_snaps.pop() {
                    (Some(sid), blk.swa_snap_id.is_some() || !blk.alt_swa_snaps.is_empty())
                } else {
                    (blk.swa_snap_id.take(), !blk.alt_swa_snaps.is_empty())
                }
            } else {
                (None, false)
            };
            if !keep_owner {
                self.remove_snap_owner(vh);
            }
            return stolen;
        }
        if let Some((sidx, _)) = self.find_short_evict_victim(now_tick) {
            let e = self.short_prefixes.swap_remove(sidx);
            for &pg in &e.pages {
                if pg != u32::MAX {
                    self.free_page(pg);
                }
            }
            self.prefix_evictions += 1;
            return Some(e.swa_snap_id);
        }
        None
    }

    fn find_short_evict_victim(&self, now_tick: u64) -> Option<(usize, (u8, u64))> {
        let mut best: Option<(usize, (u8, u64))> = None;
        for (i, e) in self.short_prefixes.iter().enumerate() {
            if e.refcount > 0 {
                continue;
            }
            let elapsed = now_tick.saturating_sub(e.lfu_decay_tick);
            let decays = (elapsed / 4096).min(255) as u8;
            let sc = (e.lfu_counter.saturating_sub(decays), e.last_used_tick);
            if best.is_none() || sc < best.unwrap().1 {
                best = Some((i, sc));
            }
        }
        best
    }

    #[inline]
    fn block_snap_for_tag(entry: &CachedPrefixBlock, swa_tag: i32) -> Option<i32> {
        if let Some(sid) = entry.swa_snap_id {
            if entry.swa_tag == swa_tag {
                return Some(sid);
            }
        }
        for &(tag, sid) in &entry.alt_swa_snaps {
            if tag == swa_tag {
                return Some(sid);
            }
        }
        None
    }

    /// Read-only radix probe returning `(chain_hashes, best_snap_blocks, best_snap_id)`.
    /// `kv_salt == 0` shares the base CSA2 KV tree (`L2/L8/L14/L20`); `swa_tag` selects endpoint-exact SWA-128 snap!
    /// Blocks overlapping any `ImageSpanHash` mix their 128-bit image content hash into both the radix key and
    /// `entry.mm_hash` verification; pure-text blocks (`mm_hash == 0`) remain 100% shared with pure-text prompts.
    fn probe_prefix_chain_tagged_mm(
        &self,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> (Vec<u64>, usize, Option<i32>) {
        let max_prefix_blocks = prompt_tokens.len().saturating_sub(1) / PREFIX_BLOCK_TOKENS;
        let mut parent_h = kv_salt;
        let mut chain_hashes: Vec<u64> = Vec::with_capacity(max_prefix_blocks);
        let mut best_snap_blocks = 0usize;
        let mut best_snap: Option<i32> = None;
        for b in 0..max_prefix_blocks {
            let mut chunk = [0i32; PREFIX_BLOCK_TOKENS];
            chunk.copy_from_slice(&prompt_tokens[b * PREFIX_BLOCK_TOKENS..(b + 1) * PREFIX_BLOCK_TOKENS]);
            let mm_h = block_mm_hash(b, image_spans);
            let h = hash_prefix_block_mm(parent_h, &chunk, mm_h);
            if let Some(entry) = self.prefix_cache.get(&h) {
                if !entry.tainted && entry.tokens == chunk && entry.mm_hash == mm_h {
                    chain_hashes.push(h);
                    if let Some(sid) = Self::block_snap_for_tag(entry, swa_tag) {
                        best_snap_blocks = b + 1;
                        best_snap = Some(sid);
                    }
                    parent_h = h;
                    continue;
                }
            }
            break;
        }
        (chain_hashes, best_snap_blocks, best_snap)
    }

    /// Matches and pins ALREADY-COMPUTED 128-token prefix blocks for `slot` with EXACT token equality:
    /// - Case 1 (Instant SWA-Snap Hit): restores 40-layer SWA-128 ring in 10 us, skips 100% of matched prefix!
    /// - Case 2 (SWA-Bridge Hit): when diverging radix match exceeds `best_snap_blocks + SWA_BRIDGE_BLOCKS`,
    /// pins ALL matched CSA2 KV blocks read-only, skips `(exact_blocks - 41) * 128` tokens, and reconstructs
    /// a 0-ULP bit-exact 40-layer SWA-128 ring in 5,248 tokens (then auto-promotes a permanent fork snapshot!).
    pub fn attach_prefix_and_reserve(&mut self, slot: usize, prompt_tokens: &[i32]) -> Result<PrefixMatch, &'static str> {
        self.attach_prefix_and_reserve_tagged_mm(slot, prompt_tokens, 0, 0, &[])
    }

    /// Plugin-aware prefix matcher powering World-First 1M Late-Layer SWA-Fork:
    /// - When `kv_salt == 0` (`first_layer > 20`, e.g. L30-37 LoRA): shares 100% of CSA2 KV pages with base `stock`
    ///   with 0 extra KV RAM, using SWA-Bridge on first hit and promoting a per-`swa_tag` instant SWA-128 snapshot!
    /// - When `kv_salt != 0` (`first_layer <= 20`): isolates CSA2 KV tree cleanly with zero cross-contamination!
    pub fn attach_prefix_and_reserve_tagged(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
    ) -> Result<PrefixMatch, &'static str> {
        self.attach_prefix_and_reserve_tagged_mm(slot, prompt_tokens, kv_salt, swa_tag, &[])
    }

    /// Content-addressed multimodal + plugin-aware prefix matcher:
    /// identical images reuse 100% of CSA2 KV + SWA-128 snapshots (skipping ViT + prefill),
    /// while different images with identical `129264` placeholder IDs never collide and still share
    /// any preceding pure-text system prompt blocks (`mm_hash == 0`).
    pub fn attach_prefix_and_reserve_tagged_mm(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> Result<PrefixMatch, &'static str> {
        self.attach_prefix_and_reserve_inner(slot, prompt_tokens, kv_salt, swa_tag, image_spans, true)
    }

    fn attach_prefix_and_reserve_inner(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
        allow_bridge: bool,
    ) -> Result<PrefixMatch, &'static str> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return Err("invalid or inactive slot");
        }
        let total = prompt_tokens.len().max(1);
        self.lru_tick += 1;
        let tick = self.lru_tick;

        let (chain_hashes, best_snap_blocks, best_snap) =
            self.probe_prefix_chain_tagged_mm(prompt_tokens, kv_salt, swa_tag, image_spans);
        let exact_blocks = chain_hashes.len();
        if exact_blocks == 0 && !prompt_tokens.is_empty() {
            let mut best_short: Option<(usize, usize, bool)> = None;
            for (i, e) in self.short_prefixes.iter().enumerate() {
                let elen = e.tokens.len();
                let is_exact = e.has_last_hidden && elen == prompt_tokens.len();
                let is_strict_even_prefix = elen >= MIN_SHORT_PREFIX_TOKENS
                    && elen < prompt_tokens.len()
                    && (elen & 1) == 0;
                if !e.tainted
                    && e.parent_hash == 0
                    && e.kv_salt == kv_salt
                    && e.swa_tag == swa_tag
                    && (is_exact || is_strict_even_prefix)
                    && e.mm_hash == range_mm_hash(0, elen, image_spans)
                    && prompt_tokens.starts_with(&e.tokens)
                    && best_short.map_or(true, |(_, bl, bex)| (is_exact && !bex) || (is_exact == bex && elen > bl))
                {
                    best_short = Some((i, elen, is_exact));
                }
            }
            if let Some((sidx, matched_len, is_exact)) = best_short {
                let (skey, spages, ssnap) = {
                    let e = &mut self.short_prefixes[sidx];
                    e.refcount += 1;
                    e.last_used_tick = tick;
                    Self::lfu_touch(&mut e.lfu_counter, &mut e.lfu_decay_tick, tick, e.key);
                    (e.key, e.pages, e.swa_snap_id)
                };
                self.slot_pinned_short[slot] = Some(skey);
                if let Err(err) = self.reserve_private_tokens(slot, total, total) {
                    if let Some(e) = self.short_prefixes.iter_mut().find(|e| e.key == skey) {
                        e.refcount = e.refcount.saturating_sub(1);
                    }
                    self.slot_pinned_short[slot] = None;
                    return Err(err);
                }
                let mut copy_pairs = [(0i32, 0i32); 5];
                let mut copy_len = 0u8;
                if spages[0] != u32::MAX {
                    copy_pairs[0] = (self.slot_pages[slot][0][0] as i32, spages[0] as i32);
                    copy_pairs[1] = (self.slot_pages[slot][1][0] as i32, spages[1] as i32);
                    copy_pairs[2] = (self.slot_pages[slot][2][0] as i32, spages[2] as i32);
                    copy_pairs[3] = (self.slot_pages[slot][3][0] as i32, spages[3] as i32);
                    copy_len = 4;
                    if spages[4] != u32::MAX && self.slot_pages[slot][3].len() >= 2 {
                        copy_pairs[4] = (self.slot_pages[slot][3][1] as i32, spages[4] as i32);
                        copy_len = 5;
                    }
                }
                self.prefix_hits_total += 1;
                self.prefix_tokens_saved += matched_len as u64;
                return Ok(PrefixMatch {
                    matched_blocks: 0,
                    matched_tokens: matched_len,
                    uncached_tokens: total.saturating_sub(matched_len),
                    swa_snap_id: Some(ssnap),
                    prefill_start_tokens: matched_len,
                    readonly_kv_end: 0,
                    fork_snap_pos: 0,
                    short_kv_copy: copy_pairs,
                    short_kv_copy_len: copy_len,
                    exact_hidden_replay: is_exact,
                });
            }
        }
        // Check whether `exact_blocks` itself has a committed exact/sub-block tail snapshot (`short_prefixes`
        // carrying its own `swa_snap_id`, e.g. from post-decode prefix commit!). That strictly beats
        // both an older block-level `best_snap_blocks` and a 5K-token SWA-Bridge replay at 0-ULP!
        let mut exact_blocks_tail_idx: Option<usize> = None;
        if exact_blocks > 0 && exact_blocks > best_snap_blocks && total >= exact_blocks * PREFIX_BLOCK_TOKENS {
            let em = exact_blocks * PREFIX_BLOCK_TOKENS;
            let parent_h = chain_hashes[exact_blocks - 1];
            let mut best_et: Option<(usize, usize, bool)> = None;
            for (i, e) in self.short_prefixes.iter().enumerate() {
                let elen = e.tokens.len();
                let is_exact = e.has_last_hidden && em + elen == total;
                let is_strict_tail = elen >= 1 && em + elen < total;
                if !e.tainted
                    && e.parent_hash == parent_h
                    && e.kv_salt == kv_salt
                    && e.swa_tag == swa_tag
                    && (is_exact || is_strict_tail)
                    && e.mm_hash == range_mm_hash(em, em + elen, image_spans)
                    && prompt_tokens[em..em + elen] == e.tokens[..]
                    && best_et.map_or(true, |(_, bl, bex)| (is_exact && !bex) || (is_exact == bex && elen > bl))
                {
                    best_et = Some((i, elen, is_exact));
                }
            }
            exact_blocks_tail_idx = best_et.map(|(i, _, _)| i);
        }

        let use_bridge = exact_blocks_tail_idx.is_none()
            && allow_bridge
            && exact_blocks >= SWA_BRIDGE_BLOCKS + 4
            && exact_blocks > best_snap_blocks + SWA_BRIDGE_BLOCKS;

        let (pin_blocks, swa_snap_id, prefill_start_tokens, readonly_kv_end, fork_snap_pos) = if exact_blocks_tail_idx.is_some() {
            let matched_toks = exact_blocks * PREFIX_BLOCK_TOKENS;
            (exact_blocks, None, matched_toks, 0, 0)
        } else if use_bridge {
            let matched_toks = exact_blocks * PREFIX_BLOCK_TOKENS;
            let start_toks = (exact_blocks - SWA_BRIDGE_BLOCKS) * PREFIX_BLOCK_TOKENS;
            (exact_blocks, None, start_toks, matched_toks, matched_toks)
        } else {
            let matched_toks = best_snap_blocks * PREFIX_BLOCK_TOKENS;
            (best_snap_blocks, best_snap, matched_toks, 0, 0)
        };

        for &h in chain_hashes.iter().take(pin_blocks) {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount += 1;
                entry.last_used_tick = tick;
                Self::lfu_touch(&mut entry.lfu_counter, &mut entry.lfu_decay_tick, tick, h);
                self.slot_pinned_prefixes[slot].push(h);
            }
        }

        let matched_tokens = pin_blocks * PREFIX_BLOCK_TOKENS;

        // Check for an exact sub-block tail snapshot (`2..=126` even tokens OR exact full-prompt `LAST_HIDDEN_REPLAY`)
        // pinned directly beneath `chain_hashes[pin_blocks - 1]`. Turns `M=53..127` warm replays into `M=0..4`!
        let mut pinned_tail: Option<(u64, [u32; 5], i32, usize, bool)> = None;
        if let Some(tidx) = exact_blocks_tail_idx {
            let e = &mut self.short_prefixes[tidx];
            let tail_len = e.tokens.len();
            let is_exact = e.has_last_hidden && matched_tokens + tail_len == total;
            e.refcount += 1;
            e.last_used_tick = tick;
            Self::lfu_touch(&mut e.lfu_counter, &mut e.lfu_decay_tick, tick, e.key);
            self.slot_pinned_short[slot] = Some(e.key);
            pinned_tail = Some((e.key, e.pages, e.swa_snap_id, tail_len, is_exact));
        } else if pin_blocks > 0 && !use_bridge && swa_snap_id.is_some() && total >= matched_tokens {
            let parent_h = chain_hashes[pin_blocks - 1];
            let mut best_tail: Option<(usize, usize, bool)> = None;
            for (i, e) in self.short_prefixes.iter().enumerate() {
                let elen = e.tokens.len();
                let is_exact = e.has_last_hidden && matched_tokens + elen == total;
                let is_strict_tail = elen >= 1 && matched_tokens + elen < total;
                if !e.tainted
                    && e.parent_hash == parent_h
                    && e.kv_salt == kv_salt
                    && e.swa_tag == swa_tag
                    && (is_exact || is_strict_tail)
                    && e.mm_hash == range_mm_hash(matched_tokens, matched_tokens + elen, image_spans)
                    && prompt_tokens[matched_tokens..matched_tokens + elen] == e.tokens[..]
                    && best_tail.map_or(true, |(_, bl, bex)| (is_exact && !bex) || (is_exact == bex && elen > bl))
                {
                    best_tail = Some((i, elen, is_exact));
                }
            }
            if let Some((tidx, tail_len, is_exact)) = best_tail {
                let e = &mut self.short_prefixes[tidx];
                e.refcount += 1;
                e.last_used_tick = tick;
                Self::lfu_touch(&mut e.lfu_counter, &mut e.lfu_decay_tick, tick, e.key);
                self.slot_pinned_short[slot] = Some(e.key);
                pinned_tail = Some((e.key, e.pages, e.swa_snap_id, tail_len, is_exact));
            }
        }

        let private_tokens = total.saturating_sub(matched_tokens).max(1);
        if let Err(err) = self.reserve_private_tokens(slot, private_tokens, total) {
            for h in self.slot_pinned_prefixes[slot].drain(..) {
                if let Some(entry) = self.prefix_cache.get_mut(&h) {
                    entry.refcount = entry.refcount.saturating_sub(1);
                }
            }
            if let Some(sk) = self.slot_pinned_short[slot].take() {
                if let Some(entry) = self.short_prefixes.iter_mut().find(|e| e.key == sk) {
                    entry.refcount = entry.refcount.saturating_sub(1);
                }
            }
            return Err(err);
        }

        if let Some((_tkey, tpages, tsnap, tail_len, is_exact)) = pinned_tail {
            let mut copy_pairs = [(0i32, 0i32); 5];
            let mut copy_len = 0u8;
            if tpages[0] != u32::MAX {
                copy_pairs[0] = (self.slot_pages[slot][0][0] as i32, tpages[0] as i32);
                copy_pairs[1] = (self.slot_pages[slot][1][0] as i32, tpages[1] as i32);
                copy_pairs[2] = (self.slot_pages[slot][2][0] as i32, tpages[2] as i32);
                copy_pairs[3] = (self.slot_pages[slot][3][0] as i32, tpages[3] as i32);
                copy_len = 4;
                if tpages[4] != u32::MAX && self.slot_pages[slot][3].len() >= 2 {
                    copy_pairs[4] = (self.slot_pages[slot][3][1] as i32, tpages[4] as i32);
                    copy_len = 5;
                }
            }
            let full_matched = matched_tokens + tail_len;
            self.prefix_hits_total += 1;
            self.prefix_tokens_saved += full_matched as u64;
            return Ok(PrefixMatch {
                matched_blocks: pin_blocks,
                matched_tokens: full_matched,
                uncached_tokens: total.saturating_sub(full_matched),
                swa_snap_id: Some(tsnap),
                prefill_start_tokens: full_matched,
                readonly_kv_end: 0,
                fork_snap_pos: 0,
                short_kv_copy: copy_pairs,
                short_kv_copy_len: copy_len,
                exact_hidden_replay: is_exact,
            });
        }

        if prefill_start_tokens > 0 {
            self.prefix_hits_total += 1;
            if use_bridge {
                self.swa_bridge_hits += 1;
            }
            self.prefix_tokens_saved += prefill_start_tokens as u64;
        }

        Ok(PrefixMatch {
            matched_blocks: pin_blocks,
            matched_tokens,
            uncached_tokens: total.saturating_sub(prefill_start_tokens),
            swa_snap_id,
            prefill_start_tokens,
            readonly_kv_end,
            fork_snap_pos,
            short_kv_copy: [(0, 0); 5],
            short_kv_copy_len: 0,
            exact_hidden_replay: false,
        })
    }

    /// Reserves private KV pages for a slot WITHOUT matching or attaching any token-ID prefix cache blocks.
    /// Required for multimodal prompts where distinct images expand to identical `129264` placeholder IDs.
    pub fn reserve_uncached_slot(&mut self, slot: usize, total_tokens: usize) -> Result<PrefixMatch, &'static str> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return Err("invalid or inactive slot");
        }
        let total = total_tokens.max(1);
        self.reserve_private_tokens(slot, total, total)?;
        Ok(PrefixMatch {
            matched_blocks: 0,
            matched_tokens: 0,
            uncached_tokens: total,
            swa_snap_id: None,
            prefill_start_tokens: 0,
            readonly_kv_end: 0,
            fork_snap_pos: 0,
            short_kv_copy: [(0, 0); 5],
            short_kv_copy_len: 0,
            exact_hidden_replay: false,
        })
    }

    /// In-Flight Cold-Burst Prefix Deduplication:
    /// - `allow_bridge = false`: only upgrades when an instant permanent SWA-128 snapshot now matches
    /// (prevents 15 waiting agents from redundantly entering SWA-Bridge before Agent 2 promotes the fork snap!).
    /// - `allow_bridge = true`: also upgrades the single active prefill job into SWA-Bridge (`bridge_delta = 1`!).
    pub fn reattach_prefix_if_better(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        cur_match: PrefixMatch,
        allow_bridge: bool,
    ) -> Result<Option<PrefixMatch>, &'static str> {
        self.reattach_prefix_if_better_tagged_mm(slot, prompt_tokens, cur_match, allow_bridge, 0, 0, &[])
    }

    pub fn reattach_prefix_if_better_tagged_mm(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        cur_match: PrefixMatch,
        allow_bridge: bool,
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> Result<Option<PrefixMatch>, &'static str> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return Err("invalid or inactive slot");
        }
        let (chain_hashes, best_snap_blocks, best_snap) =
            self.probe_prefix_chain_tagged_mm(prompt_tokens, kv_salt, swa_tag, image_spans);
        let exact_blocks = chain_hashes.len();
        let use_bridge = allow_bridge
            && exact_blocks >= SWA_BRIDGE_BLOCKS + 4
            && exact_blocks > best_snap_blocks + SWA_BRIDGE_BLOCKS;
        let total = prompt_tokens.len().max(1);
        let pin_blocks = if use_bridge { exact_blocks } else { best_snap_blocks };
        let matched_tokens = pin_blocks * PREFIX_BLOCK_TOKENS;
        // Also check whether a newer exact full-prompt or even sub-block tail snapshot exists beneath `best_snap_blocks`.
        let mut best_tail_key: Option<(u64, usize, bool)> = None;
        if !use_bridge && best_snap_blocks > 0 && best_snap.is_some() && total >= matched_tokens {
            let parent_h = chain_hashes[best_snap_blocks - 1];
            for e in &self.short_prefixes {
                let elen = e.tokens.len();
                let is_exact = e.has_last_hidden && matched_tokens + elen == total;
                let is_strict_tail = elen >= 1 && matched_tokens + elen < total;
                if !e.tainted
                    && e.parent_hash == parent_h
                    && e.kv_salt == kv_salt
                    && e.swa_tag == swa_tag
                    && (is_exact || is_strict_tail)
                    && e.mm_hash == range_mm_hash(matched_tokens, matched_tokens + elen, image_spans)
                    && prompt_tokens[matched_tokens..matched_tokens + elen] == e.tokens[..]
                    && best_tail_key.map_or(true, |(_, bl, bex)| (is_exact && !bex) || (is_exact == bex && elen > bl))
                {
                    best_tail_key = Some((e.key, elen, is_exact));
                }
            }
        }
        let new_start = if use_bridge {
            (exact_blocks - SWA_BRIDGE_BLOCKS) * PREFIX_BLOCK_TOKENS
        } else {
            best_snap_blocks * PREFIX_BLOCK_TOKENS + best_tail_key.map_or(0, |(_, tl, _)| tl)
        };
        let upgraded_to_exact = best_tail_key.is_some_and(|(_, _, ex)| ex) && !cur_match.exact_hidden_replay;
        let upgraded_to_snap = !use_bridge && best_snap.is_some() && cur_match.swa_snap_id.is_none() && new_start >= cur_match.prefill_start_tokens;
        if new_start <= cur_match.prefill_start_tokens && !upgraded_to_snap && !upgraded_to_exact {
            return Ok(None);
        }
        // Temporarily pin target prefix blocks (and optional tail snapshot) BEFORE preflight eviction
        // so `evict_lru_unpinned` cannot self-evict unpinned target entries.
        let mut temp_pinned: Vec<u64> = Vec::with_capacity(pin_blocks);
        for &h in chain_hashes.iter().take(pin_blocks) {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount += 1;
                temp_pinned.push(h);
            }
        }
        let temp_tail_key = if let Some((tk, _, _)) = best_tail_key {
            if let Some(entry) = self.short_prefixes.iter_mut().find(|e| e.key == tk) {
                entry.refcount += 1;
                Some(tk)
            } else {
                None
            }
        } else {
            None
        };
        let private_tokens = total.saturating_sub(matched_tokens).max(1);
        let needed_pages = Self::private_pages_needed(private_tokens);
        let old_priv_pages: usize = self.slot_pages[slot].iter().map(|v| v.len()).sum();
        if needed_pages > self.free_count + old_priv_pages {
            let deficit = needed_pages - (self.free_count + old_priv_pages);
            let headroom = (self.max_pages / 64).clamp(512, 4096);
            self.evict_lru_unpinned(deficit + headroom);
            if needed_pages > self.free_count + old_priv_pages {
                for h in temp_pinned {
                    if let Some(entry) = self.prefix_cache.get_mut(&h) {
                        entry.refcount = entry.refcount.saturating_sub(1);
                    }
                }
                if let Some(tk) = temp_tail_key {
                    if let Some(entry) = self.short_prefixes.iter_mut().find(|e| e.key == tk) {
                        entry.refcount = entry.refcount.saturating_sub(1);
                    }
                }
                return Err("KV pool capacity reached during prefix reattach");
            }
        }
        // Release existing private pages & unpin old prefixes before re-attaching (slot has NOT run any GPU token yet!)
        for src in 0..NUM_KV_SOURCES {
            while let Some(pg) = self.slot_pages[slot][src].pop() {
                self.free_page(pg);
            }
        }
        let mut saw_tainted = false;
        for h in self.slot_pinned_prefixes[slot].drain(..) {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount = entry.refcount.saturating_sub(1);
                if entry.tainted && entry.refcount == 0 {
                    saw_tainted = true;
                }
            }
        }
        if let Some(sk) = self.slot_pinned_short[slot].take() {
            if let Some(pos) = self.short_prefixes.iter().position(|e| e.key == sk) {
                self.short_prefixes[pos].refcount = self.short_prefixes[pos].refcount.saturating_sub(1);
                if self.short_prefixes[pos].tainted && self.short_prefixes[pos].refcount == 0 {
                    let old = self.short_prefixes.swap_remove(pos);
                    for &pg in &old.pages {
                        if pg != u32::MAX {
                            self.free_page(pg);
                        }
                    }
                    self.free_swa_snaps.push(old.swa_snap_id);
                }
            }
        }
        if saw_tainted {
            self.reclaim_tainted_unpinned_leaves();
        }
        let attach_res = self.attach_prefix_and_reserve_inner(slot, prompt_tokens, kv_salt, swa_tag, image_spans, allow_bridge);
        for h in temp_pinned {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount = entry.refcount.saturating_sub(1);
            }
        }
        if let Some(tk) = temp_tail_key {
            if let Some(entry) = self.short_prefixes.iter_mut().find(|e| e.key == tk) {
                entry.refcount = entry.refcount.saturating_sub(1);
            }
        }
        let pm = attach_res?;
        Ok(Some(pm))
    }

    /// Numerical-Fault Prefix Quarantine: if a slot encounters a non-finite logit or invalid token,
    /// mark all pinned Radix blocks, their descendants, and any anchored short/tail snapshots as `tainted`
    /// so NO future request can ever attach to tainted KV (even if sibling slots still hold `refcount > 0`),
    /// and immediately purge every tainted leaf/snapshot whose `refcount == 0`.
    pub fn taint_and_purge_slot_prefixes(&mut self, slot: usize) -> usize {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return 0;
        }
        let mut purged = 0usize;
        if let Some(sk) = self.slot_pinned_short[slot].take() {
            if let Some(pos) = self.short_prefixes.iter().position(|e| e.key == sk) {
                self.short_prefixes[pos].tainted = true;
                self.short_prefixes[pos].refcount = self.short_prefixes[pos].refcount.saturating_sub(1);
                if self.short_prefixes[pos].refcount == 0 {
                    let old = self.short_prefixes.swap_remove(pos);
                    for &pg in &old.pages {
                        if pg != u32::MAX {
                            self.free_page(pg);
                        }
                    }
                    self.free_swa_snaps.push(old.swa_snap_id);
                    purged += 1;
                }
            }
        }
        let pinned: Vec<u64> = self.slot_pinned_prefixes[slot].drain(..).collect();
        let mut tainted_set: std::collections::HashSet<u64> = std::collections::HashSet::with_capacity(pinned.len() * 2);
        for &h in &pinned {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount = entry.refcount.saturating_sub(1);
                entry.tainted = true;
                tainted_set.insert(h);
            }
        }
        // Propagate `tainted = true` to ALL descendants of any tainted Radix block so no cached child
        // derived from damaged KV can ever be matched by a future request.
        if !tainted_set.is_empty() {
            let mut changed = true;
            while changed {
                changed = false;
                let keys: Vec<u64> = self.prefix_cache.keys().copied().collect();
                for kh in keys {
                    if !tainted_set.contains(&kh) {
                        let parent = self.prefix_cache.get(&kh).map(|e| e.parent_hash).unwrap_or(0);
                        if parent != 0 && tainted_set.contains(&parent) {
                            if let Some(e) = self.prefix_cache.get_mut(&kh) {
                                e.tainted = true;
                            }
                            tainted_set.insert(kh);
                            changed = true;
                        }
                    }
                }
            }
            // Mark/purge all short/tail snapshots anchored to any tainted Radix block.
            let mut idx = 0usize;
            while idx < self.short_prefixes.len() {
                if tainted_set.contains(&self.short_prefixes[idx].parent_hash) {
                    self.short_prefixes[idx].tainted = true;
                    if self.short_prefixes[idx].refcount == 0 {
                        let tail_old = self.short_prefixes.swap_remove(idx);
                        for &pg in &tail_old.pages {
                            if pg != u32::MAX {
                                self.free_page(pg);
                            }
                        }
                        self.free_swa_snaps.push(tail_old.swa_snap_id);
                        purged += 1;
                        continue;
                    }
                }
                idx += 1;
            }
        }
        purged += self.reclaim_tainted_unpinned_leaves();
        purged
    }

    /// Bottom-up reclamation of any `tainted` Radix blocks that have `refcount == 0 && child_count == 0`.
    fn reclaim_tainted_unpinned_leaves(&mut self) -> usize {
        let mut purged = 0usize;
        loop {
            let victim = self
                .leaves
                .iter()
                .copied()
                .find(|h| {
                    self.prefix_cache
                        .get(h)
                        .map(|e| e.tainted && e.refcount == 0 && e.child_count == 0)
                        .unwrap_or(false)
                });
            let Some(vh) = victim else { break };
            if let Some(old) = self.prefix_cache.remove(&vh) {
                self.remove_leaf(vh);
                self.remove_snap_owner(vh);
                for pg in old.pages {
                    self.free_page(pg);
                }
                if let Some(sid) = old.swa_snap_id {
                    self.free_swa_snaps.push(sid);
                }
                for &(_, sid) in &old.alt_swa_snaps {
                    self.free_swa_snaps.push(sid);
                }
                if old.parent_hash != 0 {
                    if let Some(p) = self.prefix_cache.get_mut(&old.parent_hash) {
                        p.child_count = p.child_count.saturating_sub(1);
                        if p.child_count == 0 {
                            self.add_leaf(old.parent_hash);
                        }
                    }
                }
                purged += 1;
            }
        }
        purged
    }

    /// Promotes a permanent 40-layer SWA-128 snapshot onto a pinned fork block right after SWA-Bridge finishes
    /// reconstructing `[fork_tokens - SWA_BRIDGE_TOKENS .. fork_tokens)`, boosting its LFU score so hot branch
    /// points remain resident for instant 0-bridge hits across all subsequent diverging agents!
    pub fn attach_fork_swa_snap(&mut self, slot: usize, fork_tokens: usize) -> Option<i32> {
        self.attach_fork_swa_snap_tagged(slot, fork_tokens, 0)
    }

    pub fn attach_fork_swa_snap_tagged(&mut self, slot: usize, fork_tokens: usize, swa_tag: i32) -> Option<i32> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] || fork_tokens < PREFIX_BLOCK_TOKENS {
            return None;
        }
        let bidx = (fork_tokens / PREFIX_BLOCK_TOKENS) - 1;
        let h = *self.slot_pinned_prefixes[slot].get(bidx)?;
        let already_has = self
            .prefix_cache
            .get(&h)
            .map(|e| Self::block_snap_for_tag(e, swa_tag).is_some())
            .unwrap_or(true);
        if already_has {
            return None;
        }
        let sid = self.alloc_swa_snap_id()?;
        self.lru_tick += 1;
        let tick = self.lru_tick;
        if let Some(entry) = self.prefix_cache.get_mut(&h) {
            if entry.swa_snap_id.is_none() {
                entry.swa_snap_id = Some(sid);
                entry.swa_tag = swa_tag;
            } else {
                entry.alt_swa_snaps.push((swa_tag, sid));
            }
            entry.last_used_tick = tick;
            entry.lfu_counter = entry.lfu_counter.saturating_add(20);
            entry.lfu_decay_tick = tick;
        }
        self.add_snap_owner(h);
        Some(sid)
    }

    /// Publishes newly GPU-computed 128-token prefix blocks (`0 .. computed_tokens`) into `prefix_cache`
    /// AFTER prefill finishes on GPU (100% race-free!). Returns `(Some(snap_id), pt_swapped)`:
    /// - If `pt_swapped` is true, existing cached prefix blocks were deduplicated and pinned into this
    /// slot (freeing duplicate private pages), so the caller should re-sync this slot's GPU page table.
    /// - If `save_snap` is true and `Some(snap_id)` is returned, the caller should call `save_swa_snap_head(slot, snap_id)`.
    pub fn commit_computed_prefix(&mut self, slot: usize, prompt_tokens: &[i32], computed_tokens: usize) -> (Option<i32>, bool) {
        self.commit_computed_prefix_tagged_mm(slot, prompt_tokens, computed_tokens, true, 0, 0, &[])
    }

    pub fn commit_computed_prefix_ex(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        computed_tokens: usize,
        save_snap: bool,
    ) -> (Option<i32>, bool) {
        self.commit_computed_prefix_tagged_mm(slot, prompt_tokens, computed_tokens, save_snap, 0, 0, &[])
    }

    pub fn commit_computed_prefix_tagged(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        computed_tokens: usize,
        save_snap: bool,
        kv_salt: u64,
        swa_tag: i32,
    ) -> (Option<i32>, bool) {
        self.commit_computed_prefix_tagged_mm(slot, prompt_tokens, computed_tokens, save_snap, kv_salt, swa_tag, &[])
    }

    pub fn commit_computed_prefix_tagged_mm(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        computed_tokens: usize,
        save_snap: bool,
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> (Option<i32>, bool) {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return (None, false);
        }
        let usable = computed_tokens.min(prompt_tokens.len());
        let total_blocks = usable / PREFIX_BLOCK_TOKENS;
        let already_pinned = self.slot_pinned_prefixes[slot].len();
        if total_blocks == 0 || total_blocks <= already_pinned {
            return (None, false);
        }
        self.lru_tick += 1;
        let tick = self.lru_tick;

        // O(new_blocks) incremental prefix hashing: resume from last pinned block hash instead of
        // re-hashing all 0..already_pinned blocks on 220K+ multi-turn resumes!
        let new_blocks = total_blocks - already_pinned;
        let mut parent_h = if already_pinned > 0 {
            *self.slot_pinned_prefixes[slot].last().unwrap_or(&kv_salt)
        } else {
            kv_salt
        };
        let mut hashes: Vec<(u64, u64, [i32; PREFIX_BLOCK_TOKENS], u64)> = Vec::with_capacity(new_blocks);
        for b in already_pinned..total_blocks {
            let mut chunk = [0i32; PREFIX_BLOCK_TOKENS];
            chunk.copy_from_slice(&prompt_tokens[b * PREFIX_BLOCK_TOKENS..(b + 1) * PREFIX_BLOCK_TOKENS]);
            let mm_h = block_mm_hash(b, image_spans);
            let h = hash_prefix_block_mm(parent_h, &chunk, mm_h);
            hashes.push((h, if b == 0 { 0 } else { parent_h }, chunk, mm_h));
            parent_h = h;
        }

        if self.slot_pages[slot][0].len() < new_blocks
            || self.slot_pages[slot][1].len() < new_blocks
            || self.slot_pages[slot][2].len() < new_blocks
            || self.slot_pages[slot][3].len() < new_blocks * 2
        {
            return (None, false);
        }

        let mut out_snap: Option<i32> = None;
        let mut pt_swapped = false;
        let mut committed_k = 0usize;
        for k in 0..new_blocks {
            let (h, p_hash, chunk, mm_h) = hashes[k];
            if let Some(existing_matches) = self.prefix_cache.get(&h).map(|e| !e.tainted && e.tokens == chunk && e.mm_hash == mm_h) {
                if !existing_matches {
                    // Ultra-rare 64-bit hash collision: stop safely without touching remaining pages.
                    break;
                }
                // Exact prefix block already cached by another session: deduplicate & reclaim
                // our private pages, pin the shared block, and CONTINUE caching the diverging tail!
                let p0 = self.slot_pages[slot][0][k];
                let p1 = self.slot_pages[slot][1][k];
                let p2 = self.slot_pages[slot][2][k];
                let p3a = self.slot_pages[slot][3][k * 2];
                let p3b = self.slot_pages[slot][3][k * 2 + 1];
                committed_k = k + 1;
                for pg in [p0, p1, p2, p3a, p3b] {
                    self.free_page(pg);
                }
                pt_swapped = true;

                let needs_snap = save_snap
                    && (k == new_blocks - 1)
                    && self
                        .prefix_cache
                        .get(&h)
                        .map(|e| Self::block_snap_for_tag(e, swa_tag).is_none())
                        .unwrap_or(false);
                let new_sid = if needs_snap { self.alloc_swa_snap_id() } else { None };
                if let Some(entry) = self.prefix_cache.get_mut(&h) {
                    entry.refcount += 1;
                    entry.last_used_tick = tick;
                    Self::lfu_touch(&mut entry.lfu_counter, &mut entry.lfu_decay_tick, tick, h);
                    if let Some(sid) = new_sid {
                        if entry.swa_snap_id.is_none() {
                            entry.swa_snap_id = Some(sid);
                            entry.swa_tag = swa_tag;
                        } else {
                            entry.alt_swa_snaps.push((swa_tag, sid));
                        }
                        out_snap = Some(sid);
                    }
                }
                if new_sid.is_some() {
                    self.add_snap_owner(h);
                }
                self.slot_pinned_prefixes[slot].push(h);
                continue;
            }

            let p0 = self.slot_pages[slot][0][k];
            let p1 = self.slot_pages[slot][1][k];
            let p2 = self.slot_pages[slot][2][k];
            let p3a = self.slot_pages[slot][3][k * 2];
            let p3b = self.slot_pages[slot][3][k * 2 + 1];
            committed_k = k + 1;
            let snap_opt = if save_snap && k == new_blocks - 1 {
                self.alloc_swa_snap_id()
            } else {
                None
            };
            // Maintain Radix parent -> child_count invariant (parent stops being a leaf!)
            let actual_parent = if p_hash != 0 && self.prefix_cache.contains_key(&p_hash) {
                let was_leaf = if let Some(parent) = self.prefix_cache.get_mut(&p_hash) {
                    let wl = parent.child_count == 0;
                    parent.child_count += 1;
                    if parent.child_count >= 2 {
                        // Radix branch point discovered: protect shared ancestor with LFU boost!
                        parent.lfu_counter = parent.lfu_counter.saturating_add(10);
                    }
                    wl
                } else {
                    false
                };
                if was_leaf {
                    self.remove_leaf(p_hash);
                }
                p_hash
            } else {
                0
            };
            self.prefix_cache.insert(
                h,
                CachedPrefixBlock {
                    hash: h,
                    parent_hash: actual_parent,
                    child_count: 0,
                    tokens: chunk,
                    mm_hash: mm_h,
                    pages: [p0, p1, p2, p3a, p3b],
                    swa_snap_id: snap_opt,
                    swa_tag,
                    alt_swa_snaps: Vec::new(),
                    refcount: 1,
                    last_used_tick: tick,
                    lfu_counter: 5,
                    lfu_decay_tick: tick,
                    salience_tier: classify_prefix_block_salience(&chunk),
                    block_depth: k.min(u16::MAX as usize) as u16,
                    tainted: false,
                },
            );
            self.add_leaf(h);
            if snap_opt.is_some() {
                self.add_snap_owner(h);
            }
            self.slot_pinned_prefixes[slot].push(h);
            if k == new_blocks - 1 {
                out_snap = snap_opt;
            }
        }
        // O(N) single drain instead of O(B^2) front-remove (saves ~536 MB memcpy on 1M commit!)
        if committed_k > 0 {
            self.slot_pages[slot][0].drain(0..committed_k);
            self.slot_pages[slot][1].drain(0..committed_k);
            self.slot_pages[slot][2].drain(0..committed_k);
            self.slot_pages[slot][3].drain(0..(committed_k * 2));
        }
        (out_snap, pt_swapped)
    }

    /// Commits a `< 128` token short-prompt 0-ULP snapshot (`16..=126` even tokens) into `short_prefixes`.
    /// Returns `Some((swa_snap_id, copy_pairs, n_pairs))` where each pair is `(snap_dst_page, slot_src_page)`
    /// for GPU D2D copy + `save_swa_snap_head(slot, swa_snap_id)`.
    pub fn commit_short_prefix_tagged(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
    ) -> Option<(i32, [(i32, i32); 5], usize)> {
        self.commit_short_prefix_tagged_mm(slot, prompt_tokens, kv_salt, swa_tag, &[])
    }

    pub fn commit_short_prefix_tagged_mm(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> Option<(i32, [(i32, i32); 5], usize)> {
        if slot >= self.slot_active.len()
            || !self.slot_active[slot]
            || !self.slot_pinned_prefixes[slot].is_empty()
            || prompt_tokens.len() <= MIN_SHORT_PREFIX_TOKENS
            || prompt_tokens.len() > PREFIX_BLOCK_TOKENS
        {
            return None;
        }
        let len = (prompt_tokens.len() - 1) & !1;
        if len < MIN_SHORT_PREFIX_TOKENS {
            return None;
        }
        let prefix = &prompt_tokens[..len];
        let mm_h = range_mm_hash(0, len, image_spans);
        self.lru_tick += 1;
        let tick = self.lru_tick;
        if let Some(existing) = self
            .short_prefixes
            .iter_mut()
            .find(|e| e.parent_hash == 0 && e.kv_salt == kv_salt && e.swa_tag == swa_tag && e.mm_hash == mm_h && e.tokens.as_slice() == prefix)
        {
            existing.last_used_tick = tick;
            Self::lfu_touch(&mut existing.lfu_counter, &mut existing.lfu_decay_tick, tick, existing.key);
            return None;
        }
        let need_hi = len > KV_PAGE_TOKENS;
        let n_pages = if need_hi { 5usize } else { 4usize };
        if self.slot_pages[slot][0].is_empty()
            || self.slot_pages[slot][1].is_empty()
            || self.slot_pages[slot][2].is_empty()
            || self.slot_pages[slot][3].len() < (if need_hi { 2 } else { 1 })
        {
            return None;
        }
        let src_pages = [
            self.slot_pages[slot][0][0],
            self.slot_pages[slot][1][0],
            self.slot_pages[slot][2][0],
            self.slot_pages[slot][3][0],
            if need_hi { self.slot_pages[slot][3][1] } else { u32::MAX },
        ];
        if self.short_prefixes.len() >= MAX_SHORT_PREFIX_ENTRIES {
            let (sidx, _) = self.find_short_evict_victim(tick)?;
            let old = self.short_prefixes.swap_remove(sidx);
            for &pg in &old.pages {
                if pg != u32::MAX {
                    self.free_page(pg);
                }
            }
            self.free_swa_snaps.push(old.swa_snap_id);
            self.prefix_evictions += 1;
        }
        if self.free_count < n_pages {
            self.evict_lru_unpinned(n_pages);
        }
        if self.free_count < n_pages {
            return None;
        }
        let mut dst_pages = [u32::MAX; 5];
        for i in 0..n_pages {
            dst_pages[i] = self.alloc_page()?;
        }
        let Some(swa_snap_id) = self.alloc_swa_snap_id() else {
            for &pg in &dst_pages[..n_pages] {
                self.free_page(pg);
            }
            return None;
        };
        let key = self.next_short_key;
        self.next_short_key = self.next_short_key.wrapping_add(1).max(1);
        self.short_prefixes.push(ShortPrefixEntry {
            key,
            parent_hash: 0,
            kv_salt,
            swa_tag,
            mm_hash: mm_h,
            tokens: prefix.to_vec(),
            pages: dst_pages,
            swa_snap_id,
            refcount: 0,
            last_used_tick: tick,
            lfu_counter: 5,
            lfu_decay_tick: tick,
            tainted: false,
            has_last_hidden: false,
        });
        let mut pairs = [(0i32, 0i32); 5];
        for i in 0..n_pages {
            pairs[i] = (dst_pages[i] as i32, src_pages[i] as i32);
        }
        Some((swa_snap_id, pairs, n_pages))
    }

    /// Commits a 0-ULP exact sub-block tail snapshot (`[base..computed_end)`) directly beneath
    /// the slot's last committed 128-token Radix block (`base = slot_pinned_prefixes.len() * 128`).
    /// Must be called right when `computed_end` (`1..=127` tokens past `base`) is the exact live
    /// GPU SWA-128 position (0 wraparound, 0 carry residue). Supports both even prefill splits and
    /// arbitrary even/odd post-decode completions!
    pub fn commit_tail_prefix_tagged_mm(
        &mut self,
        slot: usize,
        computed_prefix: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> Option<(i32, [(i32, i32); 5], usize)> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return None;
        }
        let n_pinned = self.slot_pinned_prefixes[slot].len();
        if n_pinned == 0 {
            return None;
        }
        let base = n_pinned * PREFIX_BLOCK_TOKENS;
        let computed_end = computed_prefix.len();
        if computed_end <= base {
            return None;
        }
        let tail_len = computed_end - base;
        if !(1..=PREFIX_BLOCK_TOKENS - 1).contains(&tail_len) {
            return None;
        }
        let parent_h = self.slot_pinned_prefixes[slot][n_pinned - 1];
        let tail = &computed_prefix[base..computed_end];
        let mm_h = range_mm_hash(base, computed_end, image_spans);
        self.lru_tick += 1;
        let tick = self.lru_tick;
        if let Some(existing) = self.short_prefixes.iter_mut().find(|e| {
            e.parent_hash == parent_h
                && e.kv_salt == kv_salt
                && e.swa_tag == swa_tag
                && e.mm_hash == mm_h
                && e.tokens.as_slice() == tail
        }) {
            existing.last_used_tick = tick;
            Self::lfu_touch(&mut existing.lfu_counter, &mut existing.lfu_decay_tick, tick, existing.key);
            return None;
        }
        let need_hi = tail_len > KV_PAGE_TOKENS;
        let n_pages = if need_hi { 5usize } else { 4usize };
        if self.slot_pages[slot][0].is_empty()
            || self.slot_pages[slot][1].is_empty()
            || self.slot_pages[slot][2].is_empty()
            || self.slot_pages[slot][3].len() < (if need_hi { 2 } else { 1 })
        {
            return None;
        }
        let src_pages = [
            self.slot_pages[slot][0][0],
            self.slot_pages[slot][1][0],
            self.slot_pages[slot][2][0],
            self.slot_pages[slot][3][0],
            if need_hi { self.slot_pages[slot][3][1] } else { u32::MAX },
        ];
        if self.short_prefixes.len() >= MAX_SHORT_PREFIX_ENTRIES {
            let (sidx, _) = self.find_short_evict_victim(tick)?;
            let old = self.short_prefixes.swap_remove(sidx);
            for &pg in &old.pages {
                if pg != u32::MAX {
                    self.free_page(pg);
                }
            }
            self.free_swa_snaps.push(old.swa_snap_id);
            self.prefix_evictions += 1;
        }
        if self.free_count < n_pages {
            self.evict_lru_unpinned(n_pages);
        }
        if self.free_count < n_pages {
            return None;
        }
        let mut dst_pages = [u32::MAX; 5];
        for i in 0..n_pages {
            dst_pages[i] = self.alloc_page()?;
        }
        let Some(swa_snap_id) = self.alloc_swa_snap_id() else {
            for &pg in &dst_pages[..n_pages] {
                self.free_page(pg);
            }
            return None;
        };
        let key = self.next_short_key;
        self.next_short_key = self.next_short_key.wrapping_add(1).max(1);
        self.short_prefixes.push(ShortPrefixEntry {
            key,
            parent_hash: parent_h,
            kv_salt,
            swa_tag,
            mm_hash: mm_h,
            tokens: tail.to_vec(),
            pages: dst_pages,
            swa_snap_id,
            refcount: 0,
            last_used_tick: tick,
            lfu_counter: 5,
            lfu_decay_tick: tick,
            tainted: false,
            has_last_hidden: false,
        });
        let mut pairs = [(0i32, 0i32); 5];
        for i in 0..n_pages {
            pairs[i] = (dst_pages[i] as i32, src_pages[i] as i32);
        }
        Some((swa_snap_id, pairs, n_pages))
    }

    /// Commits a 0-ULP exact full-prompt `LAST_HIDDEN_REPLAY` snapshot (`< 1.5 ms` TTFT on exact repeat!).
    /// Stores the trailing `0..=128` tokens past the slot's last committed 128-token Radix block along with
    /// their `0..=5` private KV pages and a `swa_snap_id` (whose GPU slot also stores `d_last_hidden_snap`
    /// and `d_carry_snap_ckv/csc`).
    pub fn commit_exact_replay_tagged_mm(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        kv_salt: u64,
        swa_tag: i32,
        image_spans: &[ImageSpanHash],
    ) -> Option<(i32, [(i32, i32); 5], usize)> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] || prompt_tokens.is_empty() {
            return None;
        }
        let pinned_blocks = self.slot_pinned_prefixes[slot].len();
        let base = pinned_blocks * PREFIX_BLOCK_TOKENS;
        if prompt_tokens.len() < base {
            return None;
        }
        let tail_len = prompt_tokens.len() - base;
        if tail_len > PREFIX_BLOCK_TOKENS {
            return None;
        }
        let parent_h = if pinned_blocks > 0 {
            *self.slot_pinned_prefixes[slot].last()?
        } else {
            0
        };
        let tail = &prompt_tokens[base..];
        let mm_h = range_mm_hash(base, prompt_tokens.len(), image_spans);
        self.lru_tick += 1;
        let tick = self.lru_tick;
        if let Some(existing) = self.short_prefixes.iter_mut().find(|e| {
            !e.tainted
                && e.has_last_hidden
                && e.parent_hash == parent_h
                && e.kv_salt == kv_salt
                && e.swa_tag == swa_tag
                && e.mm_hash == mm_h
                && e.tokens.as_slice() == tail
        }) {
            existing.last_used_tick = tick;
            Self::lfu_touch(&mut existing.lfu_counter, &mut existing.lfu_decay_tick, tick, existing.key);
            return None;
        }
        let (n_pages, src_pages) = if tail_len == 0 {
            (0usize, [u32::MAX; 5])
        } else {
            let need_hi = tail_len > KV_PAGE_TOKENS;
            let np = if need_hi { 5usize } else { 4usize };
            if self.slot_pages[slot][0].is_empty()
                || self.slot_pages[slot][1].is_empty()
                || self.slot_pages[slot][2].is_empty()
                || self.slot_pages[slot][3].len() < (if need_hi { 2 } else { 1 })
            {
                return None;
            }
            (
                np,
                [
                    self.slot_pages[slot][0][0],
                    self.slot_pages[slot][1][0],
                    self.slot_pages[slot][2][0],
                    self.slot_pages[slot][3][0],
                    if need_hi { self.slot_pages[slot][3][1] } else { u32::MAX },
                ],
            )
        };
        if self.short_prefixes.len() >= MAX_SHORT_PREFIX_ENTRIES {
            let (sidx, _) = self.find_short_evict_victim(tick)?;
            let old = self.short_prefixes.swap_remove(sidx);
            for &pg in &old.pages {
                if pg != u32::MAX {
                    self.free_page(pg);
                }
            }
            self.free_swa_snaps.push(old.swa_snap_id);
            self.prefix_evictions += 1;
        }
        if n_pages > 0 && self.free_count < n_pages {
            self.evict_lru_unpinned(n_pages);
        }
        if self.free_count < n_pages {
            return None;
        }
        let mut dst_pages = [u32::MAX; 5];
        for i in 0..n_pages {
            dst_pages[i] = self.alloc_page()?;
        }
        let Some(swa_snap_id) = self.alloc_swa_snap_id() else {
            for &pg in &dst_pages[..n_pages] {
                self.free_page(pg);
            }
            return None;
        };
        let key = self.next_short_key;
        self.next_short_key = self.next_short_key.wrapping_add(1).max(1);
        self.short_prefixes.push(ShortPrefixEntry {
            key,
            parent_hash: parent_h,
            kv_salt,
            swa_tag,
            mm_hash: mm_h,
            tokens: tail.to_vec(),
            pages: dst_pages,
            swa_snap_id,
            refcount: 0,
            last_used_tick: tick,
            lfu_counter: 6,
            lfu_decay_tick: tick,
            tainted: false,
            has_last_hidden: true,
        });
        let mut pairs = [(0i32, 0i32); 5];
        for i in 0..n_pages {
            pairs[i] = (dst_pages[i] as i32, src_pages[i] as i32);
        }
        Some((swa_snap_id, pairs, n_pages))
    }

    /// Rolls back a just-published short/tail prefix snapshot whose GPU-side KV page copy or
    /// SWA-128 ring save failed (`copy_kv_pages_head` / `save_swa_snap_head`).
    /// An unpinned entry is removed immediately and its snapshot pages + SWA snapshot id are
    /// reclaimed, so no future request can ever attach to uncopied/corrupt KV. If a concurrent
    /// reader already pinned it, the entry is marked `tainted` (lookups skip tainted entries) and
    /// it is purged as soon as the last reader releases it.
    /// Returns `true` iff an entry with `swa_snap_id` was found and invalidated.
    pub fn rollback_short_prefix(&mut self, swa_snap_id: i32) -> bool {
        let Some(pos) = self.short_prefixes.iter().position(|e| e.swa_snap_id == swa_snap_id) else {
            return false;
        };
        if self.short_prefixes[pos].refcount == 0 {
            let old = self.short_prefixes.swap_remove(pos);
            for &pg in &old.pages {
                if pg != u32::MAX {
                    self.free_page(pg);
                }
            }
            self.free_swa_snaps.push(old.swa_snap_id);
        } else {
            self.short_prefixes[pos].tainted = true;
        }
        true
    }

    fn private_pages_needed(private_tokens: usize) -> usize {
        let mut needed_total = 0usize;
        for src in 0..NUM_KV_SOURCES {
            let compressed_toks = private_tokens.div_ceil(KV_COMPRESS_RATIOS[src]);
            let req_pages = compressed_toks.div_ceil(KV_PAGE_TOKENS);
            needed_total += req_pages;
        }
        needed_total
    }

    fn reserve_private_tokens(&mut self, slot: usize, private_tokens: usize, logical_total: usize) -> Result<(), &'static str> {
        let mut needed_total = 0usize;
        let mut needed_per_src = [0usize; NUM_KV_SOURCES];
        for src in 0..NUM_KV_SOURCES {
            let compressed_toks = private_tokens.div_ceil(KV_COMPRESS_RATIOS[src]);
            let req_pages = compressed_toks.div_ceil(KV_PAGE_TOKENS);
            let cur_pages = self.slot_pages[slot][src].len();
            if req_pages > cur_pages {
                needed_per_src[src] = req_pages - cur_pages;
                needed_total += needed_per_src[src];
            }
        }
        if needed_total > self.free_count {
            let deficit = needed_total - self.free_count;
            // Batch headroom eviction: keep ~2% free headroom (512..4096 pages) so the KV pool
            // never pins at 100% (`free_pages == 0`) and thrashes eviction/TLB on every decode growth!
            let headroom = (self.max_pages / 64).clamp(512, 4096);
            self.evict_lru_unpinned(deficit + headroom);
        }
        if needed_total > self.free_count {
            return Err("KV pool page capacity exhausted (insufficient free/evictable pages under configured --kv-pages ceiling)");
        }
        for (src, &cnt) in needed_per_src.iter().enumerate() {
            for _ in 0..cnt {
                let pg = self.alloc_page().unwrap();
                self.slot_pages[slot][src].push(pg);
            }
        }
        self.slot_tokens[slot] = logical_total;
        Ok(())
    }

    /// Reserves physical pages across all 4 CSA2 KV sources needed to hold `new_total_tokens`.
    pub fn reserve_tokens(&mut self, slot: usize, new_total_tokens: usize) -> Result<(), &'static str> {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return Err("invalid or inactive slot");
        }
        let shared_toks = self.slot_pinned_prefixes[slot].len() * PREFIX_BLOCK_TOKENS;
        let private_toks = new_total_tokens.saturating_sub(shared_toks).max(1);
        self.reserve_private_tokens(slot, private_toks, new_total_tokens)
    }

    /// Immediately reclaims all private KV pages and unpins shared prefix blocks (O(pages)).
    pub fn free_slot(&mut self, slot: usize) {
        if slot >= self.slot_active.len() || !self.slot_active[slot] {
            return;
        }
        for src in 0..NUM_KV_SOURCES {
            while let Some(pg) = self.slot_pages[slot][src].pop() {
                self.free_page(pg);
            }
        }
        let mut saw_tainted = false;
        for h in self.slot_pinned_prefixes[slot].drain(..) {
            if let Some(entry) = self.prefix_cache.get_mut(&h) {
                entry.refcount = entry.refcount.saturating_sub(1);
                if entry.tainted && entry.refcount == 0 {
                    saw_tainted = true;
                }
            }
        }
        if let Some(sk) = self.slot_pinned_short[slot].take() {
            if let Some(pos) = self.short_prefixes.iter().position(|e| e.key == sk) {
                self.short_prefixes[pos].refcount = self.short_prefixes[pos].refcount.saturating_sub(1);
                if self.short_prefixes[pos].tainted && self.short_prefixes[pos].refcount == 0 {
                    let old = self.short_prefixes.swap_remove(pos);
                    for &pg in &old.pages {
                        if pg != u32::MAX {
                            self.free_page(pg);
                        }
                    }
                    self.free_swa_snaps.push(old.swa_snap_id);
                }
            }
        }
        if saw_tainted {
            self.reclaim_tainted_unpinned_leaves();
        }
        self.slot_tokens[slot] = 0;
        self.slot_active[slot] = false;
    }

    pub fn used_pages(&self) -> usize {
        self.max_pages - self.free_count
    }

    pub fn free_pages(&self) -> usize {
        self.free_count
    }

    pub fn radix_leaf_count(&self) -> usize {
        self.leaves.len()
    }

    pub fn active_slots(&self) -> usize {
        self.slot_active.iter().filter(|&&a| a).count()
    }

    pub fn cached_prefix_blocks(&self) -> usize {
        self.prefix_cache.len()
    }

    /// O(1) zero-allocation physical page table length query across all 4 KV sources
    /// (eliminates up to 524K HashMap lookups + 10 MiB heap alloc/step on C=32 long-context decode!).
    #[inline]
    pub fn slot_page_table_lens(&self, slot: usize) -> [usize; NUM_KV_SOURCES] {
        if slot >= self.slot_active.len() {
            return [0; NUM_KV_SOURCES];
        }
        let np = self.slot_pinned_prefixes[slot].len();
        [
            np + self.slot_pages[slot][0].len(),
            np + self.slot_pages[slot][1].len(),
            np + self.slot_pages[slot][2].len(),
            np * 2 + self.slot_pages[slot][3].len(),
        ]
    }

    /// Returns the flat physical page table for `(slot, src_idx)` combining pinned shared prefix pages
    /// (`1` page/block for src 0..2, `2` pages/block for src 3!) followed by private slot pages.
    pub fn slot_page_table(&self, slot: usize, src_idx: usize) -> Vec<i32> {
        if slot >= self.slot_active.len() || src_idx >= NUM_KV_SOURCES {
            return Vec::new();
        }
        let mult = if src_idx == 3 { 2 } else { 1 };
        let mut out = Vec::with_capacity(self.slot_pinned_prefixes[slot].len() * mult + self.slot_pages[slot][src_idx].len());
        for &h in &self.slot_pinned_prefixes[slot] {
            if let Some(b) = self.prefix_cache.get(&h) {
                if src_idx < 3 {
                    out.push(b.pages[src_idx] as i32);
                } else {
                    out.push(b.pages[3] as i32);
                    out.push(b.pages[4] as i32);
                }
            }
        }
        for &pg in &self.slot_pages[slot][src_idx] {
            out.push(pg as i32);
        }
        out
    }

    /// Collects the exact 4-source GPU page tables + final `swa_snap_id` for a cached prefix chain.
    pub fn collect_prefix_chain_pages(
        &self,
        hashes: &[u64],
    ) -> Option<([Vec<i32>; NUM_KV_SOURCES], Option<i32>)> {
        if hashes.is_empty() {
            return None;
        }
        let mut pts: [Vec<i32>; NUM_KV_SOURCES] = [
            Vec::with_capacity(hashes.len()),
            Vec::with_capacity(hashes.len()),
            Vec::with_capacity(hashes.len()),
            Vec::with_capacity(hashes.len() * 2),
        ];
        let mut final_snap = None;
        for (i, &h) in hashes.iter().enumerate() {
            let b = self.prefix_cache.get(&h)?;
            pts[0].push(b.pages[0] as i32);
            pts[1].push(b.pages[1] as i32);
            pts[2].push(b.pages[2] as i32);
            pts[3].push(b.pages[3] as i32);
            pts[3].push(b.pages[4] as i32);
            if i + 1 == hashes.len() {
                final_snap = b.swa_snap_id;
            }
        }
        Some((pts, final_snap))
    }

    /// Returns the currently pinned prefix chain hashes for an active slot.
    pub fn slot_prefix_hashes(&self, slot: usize) -> Vec<u64> {
        if slot >= self.slot_active.len() {
            return Vec::new();
        }
        self.slot_pinned_prefixes[slot].clone()
    }

    /// O(blocks) zero-copy CoW pin of an existing prefix chain (powers `<0.1 ms` `/v1/state/fork`!).
    pub fn pin_prefix_chain(&mut self, hashes: &[u64]) -> bool {
        if hashes.is_empty()
            || !hashes
                .iter()
                .all(|h| self.prefix_cache.get(h).map_or(false, |b| !b.tainted))
        {
            return false;
        }
        self.lru_tick += 1;
        let tick = self.lru_tick;
        for &h in hashes {
            if let Some(b) = self.prefix_cache.get_mut(&h) {
                b.refcount += 1;
                b.last_used_tick = tick;
                Self::lfu_touch(&mut b.lfu_counter, &mut b.lfu_decay_tick, tick, h);
            }
        }
        true
    }

    /// Releases a pin acquired by `pin_prefix_chain` or `install_imported_prefix_chain`.
    pub fn unpin_prefix_chain(&mut self, hashes: &[u64]) {
        let mut saw_tainted = false;
        for &h in hashes {
            if let Some(b) = self.prefix_cache.get_mut(&h) {
                b.refcount = b.refcount.saturating_sub(1);
                if b.tainted && b.refcount == 0 {
                    saw_tainted = true;
                }
            }
        }
        if saw_tainted {
            self.reclaim_tainted_unpinned_leaves();
        }
    }

    /// Reserves physical pages (`5 * n_blocks`) + an SWA snapshot ID for 4-node parallel NVMe state import.
    pub fn alloc_import_pages(
        &mut self,
        n_blocks: usize,
    ) -> Result<([Vec<i32>; NUM_KV_SOURCES], i32), &'static str> {
        if n_blocks == 0 {
            return Err("snapshot has zero prefix blocks");
        }
        let needed = n_blocks * 5;
        if needed > self.free_count {
            self.evict_lru_unpinned(needed - self.free_count);
        }
        if needed > self.free_count {
            return Err("KV pool capacity reached during snapshot import");
        }
        let snap_id = self
            .alloc_swa_snap_id()
            .ok_or("no free SWA snapshot slot available for import")?;
        let mut pts: [Vec<i32>; NUM_KV_SOURCES] = [
            Vec::with_capacity(n_blocks),
            Vec::with_capacity(n_blocks),
            Vec::with_capacity(n_blocks),
            Vec::with_capacity(n_blocks * 2),
        ];
        for _ in 0..n_blocks {
            pts[0].push(self.alloc_page().unwrap() as i32);
            pts[1].push(self.alloc_page().unwrap() as i32);
            pts[2].push(self.alloc_page().unwrap() as i32);
            pts[3].push(self.alloc_page().unwrap() as i32);
            pts[3].push(self.alloc_page().unwrap() as i32);
        }
        Ok((pts, snap_id))
    }

    /// Reclaims pages & SWA snapshot ID if an NVMe state import fails mid-flight (zero leak!).
    pub fn abort_import_pages(&mut self, page_tables: &[Vec<i32>; NUM_KV_SOURCES], swa_snap_id: i32) {
        for src in 0..NUM_KV_SOURCES {
            for &pg in &page_tables[src] {
                if pg >= 0 {
                    self.free_page(pg as u32);
                }
            }
        }
        if swa_snap_id >= 0 && !self.free_swa_snaps.contains(&swa_snap_id) {
            self.free_swa_snaps.push(swa_snap_id);
        }
    }

    /// Pre-validates that all `n_blocks` prefix blocks in `tokens` can be installed without
    /// hitting a quarantined (`tainted`) cache entry or a distinct-block hash collision.
    pub fn can_install_imported_prefix_chain(
        &self,
        tokens: &[i32],
        n_blocks: usize,
    ) -> Result<(), String> {
        let mut parent_h = 0u64;
        for k in 0..n_blocks {
            let mut chunk = [0i32; PREFIX_BLOCK_TOKENS];
            chunk.copy_from_slice(&tokens[k * PREFIX_BLOCK_TOKENS..(k + 1) * PREFIX_BLOCK_TOKENS]);
            let h = hash_prefix_block(parent_h, &chunk);
            if let Some(existing) = self.prefix_cache.get(&h) {
                if existing.tainted {
                    return Err(format!(
                        "cannot import snapshot: prefix block {k} is quarantined (tainted) in KV cache"
                    ));
                }
                if existing.tokens != chunk || existing.mm_hash != 0 {
                    return Err(format!(
                        "cannot import snapshot: prefix block {k} collided with a distinct resident block"
                    ));
                }
            }
            parent_h = h;
        }
        Ok(())
    }

    /// Installs 4-node NVMe-imported pages directly into `prefix_cache` (`share_to_prefix_cache` dual-write!),
    /// deduplicating any already-cached blocks without leaking pages and returning the pinned chain hashes.
    pub fn install_imported_prefix_chain(
        &mut self,
        tokens: &[i32],
        page_tables: &[Vec<i32>; NUM_KV_SOURCES],
        swa_snap_id: i32,
        pin_state: bool,
    ) -> Vec<u64> {
        let n_blocks = (tokens.len() / PREFIX_BLOCK_TOKENS)
            .min(page_tables[0].len())
            .min(page_tables[1].len())
            .min(page_tables[2].len())
            .min(page_tables[3].len() / 2);
        self.lru_tick += 1;
        let tick = self.lru_tick;
        let mut out_hashes = Vec::with_capacity(n_blocks);
        let mut parent_h = 0u64;
        let mut snap_used = false;

        for k in 0..n_blocks {
            let mut chunk = [0i32; PREFIX_BLOCK_TOKENS];
            chunk.copy_from_slice(&tokens[k * PREFIX_BLOCK_TOKENS..(k + 1) * PREFIX_BLOCK_TOKENS]);
            let h = hash_prefix_block(parent_h, &chunk);
            let p0 = page_tables[0][k] as u32;
            let p1 = page_tables[1][k] as u32;
            let p2 = page_tables[2][k] as u32;
            let p3a = page_tables[3][k * 2] as u32;
            let p3b = page_tables[3][k * 2 + 1] as u32;
            let is_last = k + 1 == n_blocks;

            if let Some(matches) = self
                .prefix_cache
                .get(&h)
                .map(|e| !e.tainted && e.tokens == chunk && e.mm_hash == 0)
            {
                if matches {
                    for pg in [p0, p1, p2, p3a, p3b] {
                        self.free_page(pg);
                    }
                    let attach_snap = is_last
                        && swa_snap_id >= 0
                        && self
                            .prefix_cache
                            .get(&h)
                            .map(|e| Self::block_snap_for_tag(e, 0).is_none() && e.swa_snap_id.is_none())
                            .unwrap_or(false);
                    if let Some(entry) = self.prefix_cache.get_mut(&h) {
                        if pin_state {
                            entry.refcount += 1;
                        }
                        entry.last_used_tick = tick;
                        Self::lfu_touch(&mut entry.lfu_counter, &mut entry.lfu_decay_tick, tick, h);
                        if attach_snap {
                            entry.swa_tag = 0;
                            entry.swa_snap_id = Some(swa_snap_id);
                            snap_used = true;
                        }
                    }
                    if attach_snap {
                        self.add_snap_owner(h);
                    }
                    out_hashes.push(h);
                    parent_h = h;
                    continue;
                } else {
                    // Hash collision with an existing distinct block: free remaining imported pages safely and stop.
                    for rem_k in k..n_blocks {
                        for pg in [
                            page_tables[0][rem_k] as u32,
                            page_tables[1][rem_k] as u32,
                            page_tables[2][rem_k] as u32,
                            page_tables[3][rem_k * 2] as u32,
                            page_tables[3][rem_k * 2 + 1] as u32,
                        ] {
                            self.free_page(pg);
                        }
                    }
                    break;
                }
            }

            let actual_parent = if parent_h != 0 && self.prefix_cache.contains_key(&parent_h) {
                let was_leaf = if let Some(parent) = self.prefix_cache.get_mut(&parent_h) {
                    let wl = parent.child_count == 0;
                    parent.child_count += 1;
                    if parent.child_count >= 2 {
                        parent.lfu_counter = parent.lfu_counter.saturating_add(10);
                    }
                    wl
                } else {
                    false
                };
                if was_leaf {
                    self.remove_leaf(parent_h);
                }
                parent_h
            } else {
                0
            };
            let snap_opt = if is_last && swa_snap_id >= 0 {
                snap_used = true;
                Some(swa_snap_id)
            } else {
                None
            };
            self.prefix_cache.insert(
                h,
                CachedPrefixBlock {
                    hash: h,
                    parent_hash: actual_parent,
                    child_count: 0,
                    tokens: chunk,
                    mm_hash: 0,
                    pages: [p0, p1, p2, p3a, p3b],
                    swa_snap_id: snap_opt,
                    swa_tag: 0,
                    alt_swa_snaps: Vec::new(),
                    refcount: if pin_state { 1 } else { 0 },
                    last_used_tick: tick,
                    lfu_counter: 10,
                    lfu_decay_tick: tick,
                    salience_tier: classify_prefix_block_salience(&chunk),
                    block_depth: k.min(u16::MAX as usize) as u16,
                    tainted: false,
                },
            );
            self.add_leaf(h);
            if snap_opt.is_some() {
                self.add_snap_owner(h);
            }
            out_hashes.push(h);
            parent_h = h;
        }
        if swa_snap_id >= 0 && !snap_used && !self.free_swa_snaps.contains(&swa_snap_id) {
            self.free_swa_snaps.push(swa_snap_id);
        }
        out_hashes
    }
}

/// Minimum shifted suffix length (in tokens) required to engage `CacheSlide` in-place RoPE shift.
pub const CACHESLIDE_MIN_SUFFIX_TOKENS: usize = 512;
/// Exact 128-token SWA sliding-window seam replay width across a shifted prefix edit boundary.
pub const CACHESLIDE_SWA_REPLAY_TOKENS: usize = 128;

/// Descriptor for an exact shifted-suffix KV reuse (`CacheSlide`) when a dynamic system/tool block
/// or mid-prompt edit shifts a long shared suffix by an **even** token delta (`delta_tokens % 2 == 0`).
/// - Tokens `[0 .. prefix_tokens)` are reused via normal zero-copy prefix caching.
/// - Tokens `[prefix_tokens .. swa_replay_end)` (including `128`-token SWA seam replay) are prefilled.
/// - Tokens `[dst_start .. dst_start + suffix_tokens)` can be copied + RoPE-shifted in-place on GPU
///   from `[src_start .. src_start + suffix_tokens)` via `ResidentClusterEngine::kv_copy_rope_shift_head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSlideMatch {
    pub prefix_tokens: usize,
    pub src_start: usize,
    pub dst_start: usize,
    pub suffix_tokens: usize,
    pub delta_tokens: isize,
    pub swa_replay_start: usize,
    pub swa_replay_end: usize,
}

/// O(N) Rabin-Karp exact shifted-suffix matcher for `CacheSlide` (0-ULP fail-closed on odd shifts).
/// Returns `Some(CacheSlideMatch)` only when:
/// 1. `old_tokens` and `new_tokens` share a shifted suffix of `>= min_suffix_tokens.max(512)` tokens
///    after their common prefix with `delta_tokens = dst_start - src_start != 0`.
/// 2. `delta_tokens` is **even** (exact CSA2 `ratio=2` compressed-slot RoPE alignment invariant).
/// 3. Both `src_start` and `dst_start` are aligned to even token boundaries after reserving
///    `CACHESLIDE_SWA_REPLAY_TOKENS` (`128`) seam replay tokens so SWA-128 state stays exact.
pub fn find_cacheslide_match(
    old_tokens: &[i32],
    new_tokens: &[i32],
    min_suffix_tokens: usize,
) -> Option<CacheSlideMatch> {
    let min_suf = min_suffix_tokens.max(CACHESLIDE_MIN_SUFFIX_TOKENS);
    const ANCHOR: usize = 32;
    if old_tokens.len() < min_suf + ANCHOR || new_tokens.len() < min_suf + ANCHOR {
        return None;
    }
    let prefix = old_tokens
        .iter()
        .zip(new_tokens.iter())
        .take_while(|&(a, b)| a == b)
        .count();
    let old_rem = old_tokens.len().saturating_sub(prefix);
    let new_rem = new_tokens.len().saturating_sub(prefix);
    if old_rem < min_suf || new_rem < min_suf {
        return None;
    }

    // Build rolling 64-bit hash table of 32-token anchors in `old_tokens[prefix..]` (stride 16)
    // and scan `new_tokens[prefix..]` in O(N) to locate the earliest shifted suffix alignment.
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut pow_base = 1u64;
    for _ in 0..(ANCHOR - 1) {
        pow_base = pow_base.wrapping_mul(BASE);
    }
    let hash_win = |s: &[i32]| -> u64 {
        let mut h = 0u64;
        for &t in s {
            h = h.wrapping_mul(BASE).wrapping_add((t as u32) as u64 ^ 0x517C_C1B7_2722_0A95);
        }
        h
    };
    let mut anchors: HashMap<u64, usize> = HashMap::with_capacity((old_rem / 16).min(16_384) + 1);
    let mut pos = prefix;
    while pos + ANCHOR <= old_tokens.len() {
        let h = hash_win(&old_tokens[pos..pos + ANCHOR]);
        anchors.entry(h).or_insert(pos);
        pos += 16;
    }

    let mut cur_h = hash_win(&new_tokens[prefix..prefix + ANCHOR]);
    let mut best: Option<(usize, usize, usize)> = None; // (raw_src, raw_dst, raw_len)
    let limit = new_tokens.len() - ANCHOR;
    for np in prefix..=limit {
        if let Some(&op) = anchors.get(&cur_h) {
            let delta = np as isize - op as isize;
            if delta != 0
                && (delta & 1) == 0
                && old_tokens[op..op + ANCHOR] == new_tokens[np..np + ANCHOR]
            {
                // Extend backward to exact match start (bounded by common prefix)
                let mut back = 0usize;
                while op - back > prefix
                    && np - back > prefix
                    && old_tokens[op - back - 1] == new_tokens[np - back - 1]
                {
                    back += 1;
                }
                let s0 = op - back;
                let d0 = np - back;
                // Extend forward to exact match end
                let mut fwd = ANCHOR;
                while op + fwd < old_tokens.len()
                    && np + fwd < new_tokens.len()
                    && old_tokens[op + fwd] == new_tokens[np + fwd]
                {
                    fwd += 1;
                }
                let total_len = back + fwd;
                if total_len >= min_suf && best.map_or(true, |(_, _, bl)| total_len > bl) {
                    best = Some((s0, d0, total_len));
                    if d0 + total_len == new_tokens.len() {
                        break;
                    }
                }
            }
        }
        if np < limit {
            let out_v = (new_tokens[np] as u32) as u64 ^ 0x517C_C1B7_2722_0A95;
            let in_v = (new_tokens[np + ANCHOR] as u32) as u64 ^ 0x517C_C1B7_2722_0A95;
            cur_h = cur_h
                .wrapping_sub(out_v.wrapping_mul(pow_base))
                .wrapping_mul(BASE)
                .wrapping_add(in_v);
        }
    }

    let (raw_src, raw_dst, raw_len) = best?;
    // Reserve 128-token SWA seam replay at the start of the matched suffix, then align to even token index.
    if raw_len <= CACHESLIDE_SWA_REPLAY_TOKENS {
        return None;
    }
    let mut src_start = raw_src + CACHESLIDE_SWA_REPLAY_TOKENS;
    let mut dst_start = raw_dst + CACHESLIDE_SWA_REPLAY_TOKENS;
    let mut suffix_tokens = raw_len - CACHESLIDE_SWA_REPLAY_TOKENS;
    if (src_start & 1) != 0 {
        src_start += 1;
        dst_start += 1;
        suffix_tokens = suffix_tokens.saturating_sub(1);
    }
    // Trim trailing odd token so copied span is an exact pair-aligned CSA2 range
    suffix_tokens &= !1usize;
    if suffix_tokens < min_suf.saturating_sub(CACHESLIDE_SWA_REPLAY_TOKENS).max(256) {
        return None;
    }
    let delta_tokens = dst_start as isize - src_start as isize;
    if delta_tokens == 0 || (delta_tokens & 1) != 0 || (dst_start & 1) != 0 {
        return None;
    }
    Some(CacheSlideMatch {
        prefix_tokens: prefix,
        src_start,
        dst_start,
        suffix_tokens,
        delta_tokens,
        swa_replay_start: raw_dst,
        swa_replay_end: dst_start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cacheslide_even_shift_insertion_deletion_and_odd_fail_closed() {
        let shared_prefix: Vec<i32> = (100..300).collect();
        let shared_suffix: Vec<i32> = (10_000..11_200).collect(); // 1200 tokens

        // 1. Even +64 token insertion in the middle (e.g. dynamic tool/timestamp header grew)
        let mut old_t = shared_prefix.clone();
        old_t.extend(500..540);
        old_t.extend_from_slice(&shared_suffix);

        let mut new_t = shared_prefix.clone();
        new_t.extend(500..604); // +64 tokens (even!)
        new_t.extend_from_slice(&shared_suffix);

        let m = find_cacheslide_match(&old_t, &new_t, 512).expect("even +64 insertion must match");
        assert_eq!(m.prefix_tokens, 240);
        assert_eq!(m.delta_tokens, 64);
        assert_eq!(m.src_start & 1, 0);
        assert_eq!(m.dst_start & 1, 0);
        assert_eq!(m.swa_replay_end - m.swa_replay_start, CACHESLIDE_SWA_REPLAY_TOKENS);
        assert_eq!(m.suffix_tokens, 1200 - CACHESLIDE_SWA_REPLAY_TOKENS);
        assert_eq!(
            old_t[m.src_start..m.src_start + m.suffix_tokens],
            new_t[m.dst_start..m.dst_start + m.suffix_tokens]
        );

        // 2. Even -32 token deletion
        let mut del_t = shared_prefix.clone();
        del_t.extend(500..508); // -32 tokens (even!)
        del_t.extend_from_slice(&shared_suffix);
        let m_del = find_cacheslide_match(&old_t, &del_t, 512).expect("even -32 deletion must match");
        assert_eq!(m_del.delta_tokens, -32);
        assert_eq!(
            old_t[m_del.src_start..m_del.src_start + m_del.suffix_tokens],
            del_t[m_del.dst_start..m_del.dst_start + m_del.suffix_tokens]
        );

        // 3. Odd +63 token shift MUST fail closed (return None) to preserve CSA2 ratio=2 0-ULP!
        let mut odd_t = shared_prefix.clone();
        odd_t.extend(500..603); // +63 tokens (odd!)
        odd_t.extend_from_slice(&shared_suffix);
        assert!(
            find_cacheslide_match(&old_t, &odd_t, 512).is_none(),
            "odd token shift must fail closed"
        );

        // 4. Identical sequences (delta == 0) return None (handled by normal zero-copy prefix cache)
        assert!(find_cacheslide_match(&old_t, &old_t, 512).is_none());
    }

    #[test]
    fn test_paged_kv_pool_1m_alloc_and_reclaim() {
        // 1M tokens across 4 sources (ratios 2,2,2,1) -> (8192*3 + 16384) = 40,960 pages!
        let mut pool = PagedKvPool::new(16, 45_000);
        let s0 = pool.alloc_slot().unwrap();
        pool.reserve_tokens(s0, 1_048_576).unwrap();
        assert_eq!(pool.used_pages(), 40_960);
        assert_eq!(pool.active_slots(), 1);
        // Simulate abrupt TCP disconnect -> instant zero-leak reclaim!
        pool.free_slot(s0);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_pages(), 45_000);
        assert_eq!(pool.active_slots(), 0);
    }

    #[test]
    fn test_dsbot_16agent_prefix_cache_isolation_and_lru_evict() {
        let mut pool = PagedKvPool::new(16, 4_096);
        // Shared 512-token (4 blocks of 128) agent system + tool schema prefix
        let shared_sys: Vec<i32> = (1000..1512).collect();

        // Bot 0 populates the shared 512-token prefix + 160 unique tokens
        let mut bot0_prompt = shared_sys.clone();
        bot0_prompt.extend(2000..2160);
        let s0 = pool.alloc_slot().unwrap();
        let m0 = pool.attach_prefix_and_reserve(s0, &bot0_prompt).unwrap();
        assert_eq!(m0.matched_tokens, 0);
        assert_eq!(m0.swa_snap_id, None);
        // After GPU prefill finishes 512 tokens, commit_computed_prefix publishes 4 blocks + 1 SWA snapshot!
        let (snap0, swapped0) = pool.commit_computed_prefix(s0, &bot0_prompt, 512);
        assert!(snap0.is_some());
        assert!(!swapped0);
        assert_eq!(pool.cached_prefix_blocks(), 4);
        // Verify exact page table alignment: src0..2 have 4 shared pages + 2 private pages; src3 has 8 shared + 3 private!
        assert_eq!(pool.slot_page_table(s0, 0).len(), 6);
        assert_eq!(pool.slot_page_table(s0, 3).len(), 11);

        // Bots 1..15 share the exact 512-token prefix with distinct per-bot memories
        let mut slots = vec![s0];
        for b in 1..16 {
            let mut bp = shared_sys.clone();
            bp.extend((10_000 * b)..(10_000 * b + 160));
            let sid = pool.alloc_slot().unwrap();
            let mb = pool.attach_prefix_and_reserve(sid, &bp).unwrap();
            assert_eq!(mb.matched_tokens, 512, "bot {b} must hit all 512 shared prefix tokens");
            assert_eq!(mb.swa_snap_id, snap0);
            assert_eq!(mb.uncached_tokens, 160);
            slots.push(sid);
        }
        assert_eq!(pool.active_slots(), 16);
        assert_eq!(pool.prefix_hits_total, 15);
        assert_eq!(pool.prefix_tokens_saved, 15 * 512);

        // Free all 16 bots -> slots=0, cached blocks stay warm (refcount=0) and evict cleanly under pressure
        for sid in slots {
            pool.free_slot(sid);
        }
        assert_eq!(pool.active_slots(), 0);
        let evicted = pool.evict_lru_unpinned(10_000);
        assert_eq!(evicted, 4 * 5); // 4 blocks * 5 pages/block = 20 pages reclaimed!
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_pages(), 4_096);
    }

    #[test]
    fn test_diverging_prefix_commit_and_dedup() {
        let mut pool = PagedKvPool::new(8, 4_096);
        // Session A: 512-token shared root (blocks 0..4, SWA snap ONLY at block 3 = 512)
        let mut sess_a: Vec<i32> = (100..612).collect();
        sess_a.extend(9000..9032);
        let sa = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(sa, &sess_a).unwrap();
        let (snap_a, _) = pool.commit_computed_prefix(sa, &sess_a, 512);
        assert!(snap_a.is_some());
        pool.free_slot(sa);

        // Session B shares ONLY the first 256 tokens (blocks 0..2, which had NO SWA snap!) then diverges for 768 tokens!
        let mut sess_b: Vec<i32> = (100..356).collect();
        sess_b.extend(50_000..50_800);
        let sb = pool.alloc_slot().unwrap();
        let mb = pool.attach_prefix_and_reserve(sb, &sess_b).unwrap();
        assert_eq!(mb.matched_tokens, 0);
        let (snap_b, pt_swapped) = pool.commit_computed_prefix(sb, &sess_b, 1024);
        assert!(pt_swapped, "blocks 0..2 must deduplicate against Session A");
        assert!(snap_b.is_some(), "Session B must still cache & snapshot its full 1024-token prefix!");
        pool.free_slot(sb);

        // Session C repeats Session B's 1024-token prefix -> MUST hit all 1024 tokens with valid SWA snap!
        let mut sess_c = sess_b[..1024].to_vec();
        sess_c.extend(70_000..70_050);
        let sc = pool.alloc_slot().unwrap();
        let mc = pool.attach_prefix_and_reserve(sc, &sess_c).unwrap();
        assert_eq!(mc.matched_tokens, 1024);
        assert_eq!(mc.swa_snap_id, snap_b);
        pool.free_slot(sc);

        let _ = pool.evict_lru_unpinned(10_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_pages(), 4_096);
        assert_eq!(pool.radix_leaf_count(), 0);
    }

    #[test]
    fn test_radix_leaf_evict_swa_bridge_and_cold_burst_reattach() {
        let mut pool = PagedKvPool::new(16, 16_384);
        // 1. Agent A prefills a 24K shared repo (192 blocks = 24,576 tok) + 4K Task A (32 blocks = 4,096 tok) = 28,672 + 32
        let shared_repo: Vec<i32> = (10_000..34_576).collect();
        let mut agent_a = shared_repo.clone();
        agent_a.extend(100_000..104_128);
        let sa = pool.alloc_slot().unwrap();
        let ma = pool.attach_prefix_and_reserve(sa, &agent_a).unwrap();
        assert_eq!(ma.matched_tokens, 0);
        // Commit full 28,672 tokens (SWA snap ONLY at 28,672, NO snap at 24,576!)
        let (snap_a, _) = pool.commit_computed_prefix(sa, &agent_a, 28_672);
        assert!(snap_a.is_some());
        assert_eq!(pool.radix_leaf_count(), 1); // single linear chain -> 1 leaf!
        pool.free_slot(sa);

        // 2. Agent B arrives with [24,576 shared repo | 2,048 Task B] (diverging at 24,576 where NO SWA snap exists!)
        let mut agent_b = shared_repo.clone();
        agent_b.extend(200_000..202_100);
        let sb = pool.alloc_slot().unwrap();
        let mb = pool.attach_prefix_and_reserve(sb, &agent_b).unwrap();
        // SWA-Bridge MUST match all 24,576 CSA2 tokens, skip 19,328 tokens, and bridge only 5,248 tokens!
        assert_eq!(mb.matched_tokens, 24_576);
        assert_eq!(mb.swa_snap_id, None);
        assert_eq!(mb.prefill_start_tokens, 24_576 - SWA_BRIDGE_TOKENS);
        assert_eq!(mb.readonly_kv_end, 24_576);
        assert_eq!(mb.fork_snap_pos, 24_576);
        assert_eq!(pool.swa_bridge_hits, 1);

        // After GPU runs the 5,248-token SWA-Bridge, promote a permanent SWA snapshot at the 24,576 fork point!
        let fork_snap = pool.attach_fork_swa_snap(sb, mb.fork_snap_pos);
        assert!(fork_snap.is_some());

        // 3. Agent C arrived BEFORE Agent B finished (cold burst!) -> initially got matched=0, now calls reattach_prefix_if_better!
        let mut agent_c = shared_repo.clone();
        agent_c.extend(300_000..300_256);
        let sc = pool.alloc_slot().unwrap();
        // Simulate cold-burst arrival with stale cur_match = PrefixMatch::default
        let mc_cold = PrefixMatch::default();
        pool.reserve_tokens(sc, agent_c.len()).unwrap();
        let upgraded = pool.reattach_prefix_if_better(sc, &agent_c, mc_cold, false).unwrap();
        let mc = upgraded.expect("cold-burst Agent C must upgrade to instant 24,576-tok SWA-snap hit!");
        assert_eq!(mc.matched_tokens, 24_576);
        assert_eq!(mc.prefill_start_tokens, 24_576);
        assert_eq!(mc.swa_snap_id, fork_snap);
        assert_eq!(mc.readonly_kv_end, 0);

        // 4. Leaf-First Eviction check: evicting 10 blocks (50 pages) MUST evict Agent A's unpinned tail leaves first,
        // NEVER orphaning or evicting the shared 24K root!
        let reclaimed = pool.evict_lru_unpinned(50);
        assert_eq!(reclaimed, 50);
        assert_eq!(pool.cached_prefix_blocks(), 224 - 10);

        pool.free_slot(sb);
        pool.free_slot(sc);
        // Contiguous bitset check: evict everything -> 0 used pages, 0 leaves, next alloc starts at page 0!
        let _ = pool.evict_lru_unpinned(100_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_pages(), 16_384);
        assert_eq!(pool.radix_leaf_count(), 0);
        let sd = pool.alloc_slot().unwrap();
        pool.reserve_tokens(sd, 1024).unwrap();
        let pt0 = pool.slot_page_table(sd, 0);
        assert_eq!(pt0, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        pool.free_slot(sd);
    }

    #[test]
    fn test_snapshot_import_fork_dualwrite_and_zero_leak() {
        let mut pool = PagedKvPool::new(8, 2_048);
        let tokens: Vec<i32> = (500..1012).collect(); // 4 blocks = 512 tokens
        let (pts, snap_id) = pool.alloc_import_pages(4).unwrap();
        assert_eq!(pool.used_pages(), 20);
        let hashes = pool.install_imported_prefix_chain(&tokens, &pts, snap_id, true);
        assert_eq!(hashes.len(), 4);

        // Dual-write check: a plain request sharing those 512 tokens MUST hit 100% warm prefix cache!
        let mut q = tokens.clone();
        q.extend(9000..9032);
        let s0 = pool.alloc_slot().unwrap();
        let m = pool.attach_prefix_and_reserve(s0, &q).unwrap();
        assert_eq!(m.matched_tokens, 512);
        assert_eq!(m.swa_snap_id, Some(snap_id));
        pool.free_slot(s0);

        // Zero-copy CoW fork pin & unpin -> 0 extra pages allocated, 0 leak after unpin + evict!
        assert!(pool.pin_prefix_chain(&hashes));
        assert_eq!(pool.used_pages(), 20);
        pool.unpin_prefix_chain(&hashes);
        pool.unpin_prefix_chain(&hashes);
        let reclaimed = pool.evict_lru_unpinned(100);
        assert_eq!(reclaimed, 20);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_pages(), 2_048);
    }

    #[test]
    fn test_late_layer_swa_fork_1m_sharing_and_early_isolation() {
        let mut pool = PagedKvPool::new(8, 16_384);
        // 16K shared document (128 blocks = 16,384 tokens) + 32-tok query tail
        let shared_doc: Vec<i32> = (10_000..26_384).collect();
        let mut req_stock = shared_doc.clone();
        req_stock.extend(50_000..50_032);

        // 1. Base stock (kv_salt=0, swa_tag=0) prefills and commits 128 blocks + SWA snap 0
        let s0 = pool.alloc_slot().unwrap();
        let m0 = pool.attach_prefix_and_reserve_tagged(s0, &req_stock, 0, 0).unwrap();
        assert_eq!(m0.matched_tokens, 0);
        let (snap_stock, _) = pool.commit_computed_prefix_tagged(s0, &req_stock, 16_384, true, 0, 0);
        assert!(snap_stock.is_some());
        let pages_after_stock = pool.used_pages();
        pool.free_slot(s0);

        // 2. Late-Layer LoRA `ultra` (`first_layer=30 > 20` -> kv_salt=0, swa_tag=1) shares 100% of CSA2 blocks!
        let mut req_ultra = shared_doc.clone();
        req_ultra.extend(60_000..60_032);
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged(s1, &req_ultra, 0, 1).unwrap();
        assert_eq!(m1.matched_tokens, 16_384, "ultra MUST share all 16,384 CSA2 tokens from stock");
        assert_eq!(m1.swa_snap_id, None, "ultra must NOT reuse stock's L30-37 SWA snap");
        assert_eq!(m1.prefill_start_tokens, 16_384 - SWA_BRIDGE_TOKENS);
        assert_eq!(m1.readonly_kv_end, 16_384);
        // Promote ultra's own swa_tag=1 snapshot on the exact same shared CSA2 block!
        let snap_ultra = pool.attach_fork_swa_snap_tagged(s1, m1.fork_snap_pos, 1);
        assert!(snap_ultra.is_some());
        assert_ne!(snap_ultra, snap_stock);
        pool.free_slot(s1);
        assert_eq!(pool.cached_prefix_blocks(), 128, "ZERO duplicate CSA2 prefix blocks allocated!");

        // 3. Second `ultra` request hits instant 0-bridge SWA snap while `stock` ALSO keeps its instant snap!
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged(s2, &req_ultra, 0, 1).unwrap();
        assert_eq!(m2.matched_tokens, 16_384);
        assert_eq!(m2.prefill_start_tokens, 16_384);
        assert_eq!(m2.swa_snap_id, snap_ultra);
        pool.free_slot(s2);

        let s3 = pool.alloc_slot().unwrap();
        let m3 = pool.attach_prefix_and_reserve_tagged(s3, &req_stock, 0, 0).unwrap();
        assert_eq!(m3.matched_tokens, 16_384);
        assert_eq!(m3.swa_snap_id, snap_stock);
        pool.free_slot(s3);

        // 4. Early-layer plugin (`first_layer <= 20` -> kv_salt=0xA55A, swa_tag=2) MUST NOT collide with stock!
        let s4 = pool.alloc_slot().unwrap();
        let m4 = pool.attach_prefix_and_reserve_tagged(s4, &req_stock, 0xA55A, 2).unwrap();
        assert_eq!(m4.matched_tokens, 0);
        pool.free_slot(s4);

        // 5. Full eviction reclaims 100% of pages & BOTH SWA snapshots with zero leaks!
        let _ = pool.evict_lru_unpinned(100_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
        assert!(pages_after_stock > 0);
    }

    #[test]
    fn short_prefix_rollback_reclaims_pages_and_hides_entry() {
        let mut pool = PagedKvPool::new(8, 2048);
        let p50: Vec<i32> = (100..150).collect(); // 50 tokens -> L_short = 48 (4 pages)
        let s0 = pool.alloc_slot().unwrap();
        let m0 = pool.attach_prefix_and_reserve_tagged(s0, &p50, 0, 0).unwrap();
        assert_eq!(m0.matched_tokens, 0);
        let (snap0, _pairs0, n_pairs0) = pool.commit_short_prefix_tagged(s0, &p50, 0, 0).unwrap();
        assert_eq!(n_pairs0, 4);
        assert_eq!(pool.short_prefixes.len(), 1);
        let pages_committed = pool.used_pages();
        assert!(pages_committed > 0);

        // Simulated `copy_kv_pages_head` failure: the entry must disappear and free its pages/snap.
        assert!(pool.rollback_short_prefix(snap0));
        assert!(pool.short_prefixes.is_empty());
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
        pool.free_slot(s0);
        assert_eq!(pool.used_pages(), 0);
        // Rolling back twice is a harmless no-op.
        assert!(!pool.rollback_short_prefix(snap0));

        // A request with the same prompt must NOT hit the rolled-back entry.
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged(s1, &p50, 0, 0).unwrap();
        assert_eq!(m1.matched_tokens, 0);
        assert_eq!(m1.swa_snap_id, None);
        pool.free_slot(s1);
    }

    #[test]
    fn short_prefix_cache_hit_evict_and_zero_leak() {
        let mut pool = PagedKvPool::new(8, 2048);
        let p50: Vec<i32> = (100..150).collect(); // 50 tokens -> L_short = 48 (4 pages)
        let s0 = pool.alloc_slot().unwrap();
        let m0 = pool.attach_prefix_and_reserve_tagged(s0, &p50, 0, 0).unwrap();
        assert_eq!(m0.matched_tokens, 0);
        assert_eq!(m0.short_kv_copy_len, 0);
        let commit0 = pool.commit_short_prefix_tagged(s0, &p50, 0, 0);
        assert!(commit0.is_some());
        let (snap0, _pairs0, n_pairs0) = commit0.unwrap();
        assert_eq!(n_pairs0, 4);
        // Duplicate commit is a no-op
        assert!(pool.commit_short_prefix_tagged(s0, &p50, 0, 0).is_none());
        pool.free_slot(s0);

        // Exact repeated prompt hits 48/50 tokens (96%) with 4 page copies + SWA snap!
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged(s1, &p50, 0, 0).unwrap();
        assert_eq!(m1.matched_tokens, 48);
        assert_eq!(m1.prefill_start_tokens, 48);
        assert_eq!(m1.uncached_tokens, 2);
        assert_eq!(m1.swa_snap_id, Some(snap0));
        assert_eq!(m1.short_kv_copy_len, 4);
        // Pinned entry cannot be evicted while s1 is active
        let _ = pool.evict_lru_unpinned(10_000);
        assert_eq!(pool.short_prefixes.len(), 1);
        pool.free_slot(s1);

        // Longer prompt sharing the 48-token prefix ALSO hits (e.g. shared short system prompt)!
        let mut p100 = p50[..48].to_vec();
        p100.extend(500..552); // 100 tokens -> L_short = 98 (5 pages)
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged(s2, &p100, 0, 0).unwrap();
        assert_eq!(m2.matched_tokens, 48);
        assert_eq!(m2.short_kv_copy_len, 4);
        let commit2 = pool.commit_short_prefix_tagged(s2, &p100, 0, 0);
        assert!(commit2.is_some());
        assert_eq!(commit2.unwrap().2, 5);
        pool.free_slot(s2);

        // Plugin tag mismatch does NOT collide
        let s3 = pool.alloc_slot().unwrap();
        let m3 = pool.attach_prefix_and_reserve_tagged(s3, &p100, 0, 1).unwrap();
        assert_eq!(m3.matched_tokens, 0);
        pool.free_slot(s3);

        // Full eviction reclaims 100% of short pages and SWA snaps with zero leaks
        let _ = pool.evict_lru_unpinned(10_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);

        // Long-prompt exact even-tail sub-block cache (`256 + 53 = 309` -> `308` matched, `1` uncached!)
        let p309: Vec<i32> = (1000..1309).collect();
        let st0 = pool.alloc_slot().unwrap();
        let mt0 = pool.attach_prefix_and_reserve_tagged(st0, &p309, 0, 0).unwrap();
        assert_eq!(mt0.matched_tokens, 0);
        let (snap_blk, _) = pool.commit_computed_prefix(st0, &p309, 256);
        assert!(snap_blk.is_some());
        let tail_c = pool.commit_tail_prefix_tagged_mm(st0, &p309[..308], 0, 0, &[]);
        assert!(tail_c.is_some());
        assert_eq!(tail_c.unwrap().2, 4); // 52 tail tokens <= 64 -> 4 pages
        pool.free_slot(st0);

        let st1 = pool.alloc_slot().unwrap();
        let mt1 = pool.attach_prefix_and_reserve_tagged(st1, &p309, 0, 0).unwrap();
        assert_eq!(mt1.matched_blocks, 2);
        assert_eq!(mt1.matched_tokens, 308);
        assert_eq!(mt1.uncached_tokens, 1);
        assert_eq!(mt1.prefill_start_tokens, 308);
        assert_eq!(mt1.short_kv_copy_len, 4);
        assert!(mt1.swa_snap_id.is_some());
        pool.free_slot(st1);
    }

    #[test]
    fn test_vision_prefix_different_images_no_collision_and_shared_text_root() {
        let mut pool = PagedKvPool::new(8, 4_096);
        // 256-token pure-text system prompt (blocks 0..2)
        let sys_toks: Vec<i32> = (1000..1256).collect();
        // Warm pure-text system prompt with SWA snap at 256
        let mut pure_text = sys_toks.clone();
        pure_text.extend(5000..5032);
        let s_txt = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged_mm(s_txt, &pure_text, 0, 0, &[]).unwrap();
        let (snap_sys, _) = pool.commit_computed_prefix_tagged_mm(s_txt, &pure_text, 256, true, 0, 0, &[]);
        assert!(snap_sys.is_some());
        pool.free_slot(s_txt);

        // Two DIFFERENT same-resolution images producing IDENTICAL 184-token `129264` placeholder runs at [256..440)!
        let mut mm_prompt = sys_toks.clone();
        mm_prompt.extend(std::iter::repeat(129_264i32).take(184));
        mm_prompt.extend(6000..6096); // total = 536 tokens -> prefix_target = 512 (4 blocks)

        let span_a = [ImageSpanHash {
            start_tok: 256,
            n_tok: 184,
            content_hash: [0x1111_2222_3333_4444, 0xAAAA_BBBB_CCCC_DDDD],
        }];
        let span_b = [ImageSpanHash {
            start_tok: 256,
            n_tok: 184,
            content_hash: [0x9999_8888_7777_6666, 0xEEEE_FFFF_0000_1111],
        }];

        // Pure-text blocks [0..256) have mm_hash == 0; image blocks [256..512) have distinct non-zero mm_hash!
        assert_eq!(block_mm_hash(0, &span_a), 0);
        assert_eq!(block_mm_hash(1, &span_a), 0);
        assert_ne!(block_mm_hash(2, &span_a), 0);
        assert_ne!(block_mm_hash(3, &span_a), 0);
        assert_ne!(block_mm_hash(2, &span_a), block_mm_hash(2, &span_b));

        // Request A hits the 256-token pure-text system prompt and commits Image A's blocks 2..4!
        let sa = pool.alloc_slot().unwrap();
        let ma = pool.attach_prefix_and_reserve_tagged_mm(sa, &mm_prompt, 0, 0, &span_a).unwrap();
        assert_eq!(ma.matched_tokens, 256, "multimodal request MUST reuse preceding pure-text system prompt");
        assert_eq!(ma.swa_snap_id, snap_sys);
        let (snap_a, _) = pool.commit_computed_prefix_tagged_mm(sa, &mm_prompt, 512, true, 0, 0, &span_a);
        assert!(snap_a.is_some());
        assert_eq!(pool.cached_prefix_blocks(), 4);
        pool.free_slot(sa);

        // Request B has IDENTICAL token IDs (`129264`) but DIFFERENT image pixels -> MUST hit ONLY 256 text tokens,
        // ZERO cross-image collision on blocks 2..4!
        let sb = pool.alloc_slot().unwrap();
        let mb = pool.attach_prefix_and_reserve_tagged_mm(sb, &mm_prompt, 0, 0, &span_b).unwrap();
        assert_eq!(mb.matched_tokens, 256, "different image MUST NOT collide with Image A blocks");
        assert_eq!(mb.swa_snap_id, snap_sys);
        let (snap_b, pt_swapped_b) = pool.commit_computed_prefix_tagged_mm(sb, &mm_prompt, 512, true, 0, 0, &span_b);
        assert!(!pt_swapped_b, "Image B blocks 2..4 must be distinct from Image A");
        assert!(snap_b.is_some());
        assert_ne!(snap_b, snap_a);
        assert_eq!(pool.cached_prefix_blocks(), 6); // 2 shared text + 2 Image A + 2 Image B
        pool.free_slot(sb);

        // Follow-ups for A and B each hit their exact 512-token snapshot with 0 contamination!
        let sa2 = pool.alloc_slot().unwrap();
        let ma2 = pool.attach_prefix_and_reserve_tagged_mm(sa2, &mm_prompt, 0, 0, &span_a).unwrap();
        assert_eq!(ma2.matched_tokens, 512);
        assert_eq!(ma2.swa_snap_id, snap_a);
        pool.free_slot(sa2);

        let sb2 = pool.alloc_slot().unwrap();
        let mb2 = pool.attach_prefix_and_reserve_tagged_mm(sb2, &mm_prompt, 0, 0, &span_b).unwrap();
        assert_eq!(mb2.matched_tokens, 512);
        assert_eq!(mb2.swa_snap_id, snap_b);
        pool.free_slot(sb2);

        let _ = pool.evict_lru_unpinned(10_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
    }

    #[test]
    fn test_vision_prefix_multiturn_instant_hit_and_short_isolation() {
        let mut pool = PagedKvPool::new(8, 4_096);
        // Turn 1: [sys 128t] + [Img A 184t @ 128..312] + [Q1 88t] = 400 tokens -> commits 384t (3 blocks)
        let mut turn1: Vec<i32> = (100..228).collect();
        turn1.extend(std::iter::repeat(129_264i32).take(184));
        turn1.extend(2000..2088);
        let img_a = ImageSpanHash {
            start_tok: 128,
            n_tok: 184,
            content_hash: [0xA1A1_A1A1_A1A1_A1A1, 0xA2A2_A2A2_A2A2_A2A2],
        };
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged_mm(s1, &turn1, 0, 0, &[img_a]).unwrap();
        assert_eq!(m1.matched_tokens, 0);
        let (snap1, _) = pool.commit_computed_prefix_tagged_mm(s1, &turn1, 384, true, 0, 0, &[img_a]);
        assert!(snap1.is_some());
        pool.free_slot(s1);

        // Turn 2: appends [A1 + Q2 (36t)] + [Img B 184t @ 436..620] + [tail 40t] = 660 tokens
        let mut turn2 = turn1.clone();
        turn2.extend(3000..3036);
        turn2.extend(std::iter::repeat(129_264i32).take(184));
        turn2.extend(4000..4040);
        let img_b = ImageSpanHash {
            start_tok: 436,
            n_tok: 184,
            content_hash: [0xB1B1_B1B1_B1B1_B1B1, 0xB2B2_B2B2_B2B2_B2B2],
        };
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged_mm(s2, &turn2, 0, 0, &[img_a, img_b]).unwrap();
        assert_eq!(m2.matched_tokens, 384, "Turn 2 must hit instant SWA snap skipping Img A");
        assert_eq!(m2.prefill_start_tokens, 384);
        assert_eq!(m2.swa_snap_id, snap1);
        let (snap2, _) = pool.commit_computed_prefix_tagged_mm(s2, &turn2, 640, true, 0, 0, &[img_a, img_b]);
        assert!(snap2.is_some());
        pool.free_slot(s2);

        // Turn 3 with same Img A + DIFFERENT Img C at 436..620 reuses 384t (Img A) and isolates Img C!
        let img_c = ImageSpanHash {
            start_tok: 436,
            n_tok: 184,
            content_hash: [0xC1C1_C1C1_C1C1_C1C1, 0xC2C2_C2C2_C2C2_C2C2],
        };
        let s3 = pool.alloc_slot().unwrap();
        let m3 = pool.attach_prefix_and_reserve_tagged_mm(s3, &turn2, 0, 0, &[img_a, img_c]).unwrap();
        assert_eq!(m3.matched_tokens, 384);
        assert_eq!(m3.swa_snap_id, snap1);
        pool.free_slot(s3);

        // Short-prefix (<128t) multimodal isolation: synthetic tiny image span must never collide with pure text or another image!
        let short_toks: Vec<i32> = (700..760).collect(); // 60 tokens -> L_short = 58
        let tiny_a = [ImageSpanHash { start_tok: 20, n_tok: 16, content_hash: [1, 2] }];
        let tiny_b = [ImageSpanHash { start_tok: 20, n_tok: 16, content_hash: [3, 4] }];
        let ss0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged_mm(ss0, &short_toks, 0, 0, &tiny_a).unwrap();
        assert!(pool.commit_short_prefix_tagged_mm(ss0, &short_toks, 0, 0, &tiny_a).is_some());
        pool.free_slot(ss0);

        let ss1 = pool.alloc_slot().unwrap();
        let ms1 = pool.attach_prefix_and_reserve_tagged_mm(ss1, &short_toks, 0, 0, &tiny_b).unwrap();
        assert_eq!(ms1.matched_tokens, 0, "short prefix with different image hash must not collide");
        pool.free_slot(ss1);

        let ss2 = pool.alloc_slot().unwrap();
        let ms2 = pool.attach_prefix_and_reserve_tagged_mm(ss2, &short_toks, 0, 0, &[]).unwrap();
        assert_eq!(ms2.matched_tokens, 0, "pure-text short prefix must not collide with image short prefix");
        pool.free_slot(ss2);

        let _ = pool.evict_lru_unpinned(10_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
    }

    #[test]
    fn test_vision_prefix_straddling_block_and_swa_bridge() {
        let mut pool = PagedKvPool::new(16, 16_384);
        // (a) Straddling image [100..284) spans block 0 [0..128), block 1 [128..256), and block 2 [256..384)!
        let img_straddle_a = [ImageSpanHash {
            start_tok: 100,
            n_tok: 184,
            content_hash: [0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321],
        }];
        let img_straddle_b = [ImageSpanHash {
            start_tok: 100,
            n_tok: 184,
            content_hash: [0xDEAD_BEEF_CAFE_BABE, 0x1357_9BDF_2468_ACE0],
        }];
        assert_ne!(block_mm_hash(0, &img_straddle_a), 0);
        assert_ne!(block_mm_hash(1, &img_straddle_a), 0);
        assert_ne!(block_mm_hash(2, &img_straddle_a), 0);
        assert_eq!(block_mm_hash(3, &img_straddle_a), 0);

        let mut p_short: Vec<i32> = (10..110).collect();
        p_short.extend(std::iter::repeat(129_264i32).take(184)); // total = 284 -> prefix_target = 256 (splits image!)
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged_mm(s0, &p_short, 0, 0, &img_straddle_a).unwrap();
        let (snap_straddle, _) = pool.commit_computed_prefix_tagged_mm(s0, &p_short, 256, true, 0, 0, &img_straddle_a);
        assert!(snap_straddle.is_some());
        pool.free_slot(s0);

        let mut p_long = p_short.clone();
        p_long.extend(9000..9064);
        // Same straddling image hits 256 (leaving suffix [256..284) for GPU chunk slicer!)
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged_mm(s1, &p_long, 0, 0, &img_straddle_a).unwrap();
        assert_eq!(m1.matched_tokens, 256);
        assert_eq!(m1.prefill_start_tokens, 256);
        assert_eq!(m1.swa_snap_id, snap_straddle);
        pool.free_slot(s1);
        // Different straddling image gets 0 match (even block 0 differs because [100..128) overlaps!)
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged_mm(s2, &p_long, 0, 0, &img_straddle_b).unwrap();
        assert_eq!(m2.matched_tokens, 0);
        pool.free_slot(s2);

        // (b) SWA-Bridge with an image sitting inside the 5,248-token bridge replay window [19_328..24_576)!
        let shared_doc: Vec<i32> = (20_000..44_576).collect(); // 24,576 tokens = 192 blocks
        let bridge_img_a = [ImageSpanHash {
            start_tok: 20_000, // inside [24_576 - 5_248 = 19_328 .. 24_576)
            n_tok: 184,
            content_hash: [0x5555_AAAA_5555_AAAA, 0xAAAA_5555_AAAA_5555],
        }];
        let bridge_img_b = [ImageSpanHash {
            start_tok: 20_000,
            n_tok: 184,
            content_hash: [0x7777_8888_9999_0000, 0x0000_9999_8888_7777],
        }];
        let mut agent_a = shared_doc.clone();
        agent_a.extend(100_000..104_128); // 28,672 + 32
        let sa = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged_mm(sa, &agent_a, 0, 0, &bridge_img_a).unwrap();
        let _ = pool.commit_computed_prefix_tagged_mm(sa, &agent_a, 28_672, true, 0, 0, &bridge_img_a);
        pool.free_slot(sa);

        // Agent B diverges at 24,576 with SAME bridge image -> enters SWA-Bridge cleanly!
        let mut agent_b = shared_doc.clone();
        agent_b.extend(200_000..202_100);
        let sb = pool.alloc_slot().unwrap();
        let mb = pool.attach_prefix_and_reserve_tagged_mm(sb, &agent_b, 0, 0, &bridge_img_a).unwrap();
        assert_eq!(mb.matched_tokens, 24_576);
        assert_eq!(mb.prefill_start_tokens, 24_576 - SWA_BRIDGE_TOKENS);
        assert_eq!(mb.readonly_kv_end, 24_576);
        assert_eq!(mb.fork_snap_pos, 24_576);
        let fork_snap = pool.attach_fork_swa_snap(sb, mb.fork_snap_pos);
        assert!(fork_snap.is_some());

        // Cold-burst Agent C with SAME image upgrades via reattach_prefix_if_better_tagged_mm!
        let mut agent_c = shared_doc.clone();
        agent_c.extend(300_000..300_256);
        let sc = pool.alloc_slot().unwrap();
        pool.reserve_tokens(sc, agent_c.len()).unwrap();
        let up_c = pool
            .reattach_prefix_if_better_tagged_mm(sc, &agent_c, PrefixMatch::default(), false, 0, 0, &bridge_img_a)
            .unwrap()
            .expect("cold-burst multimodal Agent C must upgrade to fork snapshot");
        assert_eq!(up_c.matched_tokens, 24_576);
        assert_eq!(up_c.swa_snap_id, fork_snap);
        pool.free_slot(sb);
        pool.free_slot(sc);

        // Agent D with DIFFERENT image at 20,000 stops before block 156 (156*128 = 19,968) and NEVER collides!
        let sd = pool.alloc_slot().unwrap();
        let md = pool.attach_prefix_and_reserve_tagged_mm(sd, &agent_b, 0, 0, &bridge_img_b).unwrap();
        assert!(md.matched_tokens <= 19_968, "different bridge image must stop before 20,000");
        pool.free_slot(sd);

        let _ = pool.evict_lru_unpinned(100_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
    }

    #[test]
    fn test_vision_prefix_orthogonality_with_kv_salt_and_swa_tag() {
        let mut pool = PagedKvPool::new(8, 16_384);
        // 16K multimodal prefix (128 blocks = 16,384 tokens) with Image A at [256..440)
        let shared_doc: Vec<i32> = (10_000..26_384).collect();
        let mut req_stock = shared_doc.clone();
        req_stock.extend(50_000..50_032);
        let img_a = [ImageSpanHash {
            start_tok: 256,
            n_tok: 184,
            content_hash: [0x1020_3040_5060_7080, 0x8070_6050_4030_2010],
        }];
        let img_b = [ImageSpanHash {
            start_tok: 256,
            n_tok: 184,
            content_hash: [0xF0E0_D0C0_B0A0_9080, 0x0102_0304_0506_0708],
        }];

        // 1. Base stock (kv_salt=0, swa_tag=0) commits 128 blocks + snap_stock
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged_mm(s0, &req_stock, 0, 0, &img_a).unwrap();
        let (snap_stock, _) = pool.commit_computed_prefix_tagged_mm(s0, &req_stock, 16_384, true, 0, 0, &img_a);
        assert!(snap_stock.is_some());
        pool.free_slot(s0);

        // 2. Late-layer LoRA (kv_salt=0, swa_tag=1) on SAME Image A shares ALL 128 CSA2 blocks (0 extra blocks!)
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged_mm(s1, &req_stock, 0, 1, &img_a).unwrap();
        assert_eq!(m1.matched_tokens, 16_384);
        assert_eq!(m1.swa_snap_id, None, "late-layer LoRA must build its own swa_tag=1 snapshot");
        assert_eq!(m1.readonly_kv_end, 16_384);
        let snap_lora = pool.attach_fork_swa_snap_tagged(s1, m1.fork_snap_pos, 1);
        assert!(snap_lora.is_some());
        assert_ne!(snap_lora, snap_stock);
        pool.free_slot(s1);
        assert_eq!(pool.cached_prefix_blocks(), 128, "ZERO duplicate CSA2 vision blocks allocated!");

        // 3. Second late-layer LoRA request on SAME Image A hits instant snap_lora
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged_mm(s2, &req_stock, 0, 1, &img_a).unwrap();
        assert_eq!(m2.matched_tokens, 16_384);
        assert_eq!(m2.swa_snap_id, snap_lora);
        pool.free_slot(s2);

        // 4. Late-layer LoRA (kv_salt=0, swa_tag=1) on DIFFERENT Image B NEVER collides with Image A!
        let s3 = pool.alloc_slot().unwrap();
        let m3 = pool.attach_prefix_and_reserve_tagged_mm(s3, &req_stock, 0, 1, &img_b).unwrap();
        assert_eq!(m3.matched_tokens, 0);
        pool.free_slot(s3);

        // 5. Early-layer plugin (kv_salt!=0, swa_tag=2) on SAME Image A is strictly isolated!
        let s4 = pool.alloc_slot().unwrap();
        let m4 = pool.attach_prefix_and_reserve_tagged_mm(s4, &req_stock, 0xA55A, 2, &img_a).unwrap();
        assert_eq!(m4.matched_tokens, 0);
        pool.free_slot(s4);

        let _ = pool.evict_lru_unpinned(100_000);
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
    }

    #[test]
    fn test_reattach_prefix_preserves_existing_pages_on_capacity_error() {
        let mut pool = PagedKvPool::new(4, 100);
        let shared: Vec<i32> = (1000..1128).collect();
        let mut p1 = shared.clone();
        p1.extend(2000..2128);
        let mut p2 = shared.clone();
        p2.extend(3000..3128);

        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &p1).unwrap();
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve(s1, &p2).unwrap();
        assert_eq!(m1.prefill_start_tokens, 0);

        let pt1_before = [
            pool.slot_page_table(s1, 0),
            pool.slot_page_table(s1, 1),
            pool.slot_page_table(s1, 2),
            pool.slot_page_table(s1, 3),
        ];
        assert!(!pt1_before[0].is_empty());

        let (snap0, _) = pool.commit_computed_prefix(s0, &p1, 128);
        assert!(snap0.is_some());

        let mut p2_huge = shared.clone();
        p2_huge.extend(4000..14_000);
        let res = pool.reattach_prefix_if_better(s1, &p2_huge, m1, false);
        assert!(res.is_err(), "reattach must fail cleanly when KV capacity is exhausted");
        let pt1_after = [
            pool.slot_page_table(s1, 0),
            pool.slot_page_table(s1, 1),
            pool.slot_page_table(s1, 2),
            pool.slot_page_table(s1, 3),
        ];
        assert_eq!(pt1_before, pt1_after, "failed reattach must preserve existing slot page tables");

        pool.free_slot(s1);
        pool.free_slot(s0);
    }

    #[test]
    fn test_reattach_preflight_does_not_self_evict_unpinned_target_prefix() {
        let mut pool = PagedKvPool::new(4, 20);
        let shared: Vec<i32> = (1000..1128).collect();
        let mut p1 = shared.clone();
        p1.extend(2000..2128);
        let mut p2 = shared.clone();
        p2.extend(3000..3128);

        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &p1).unwrap();
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve(s1, &p2).unwrap();
        assert_eq!(m1.prefill_start_tokens, 0);

        let (snap0, _) = pool.commit_computed_prefix(s0, &p1, 128);
        assert!(snap0.is_some());
        pool.free_slot(s0);
        assert_eq!(pool.free_pages(), 5);

        let pt1_before = [
            pool.slot_page_table(s1, 0),
            pool.slot_page_table(s1, 1),
            pool.slot_page_table(s1, 2),
            pool.slot_page_table(s1, 3),
        ];
        assert!(!pt1_before[0].is_empty());

        let mut p2_640 = shared.clone();
        p2_640.extend(4000..4512);
        let res = pool.reattach_prefix_if_better(s1, &p2_640, m1, false);
        assert!(res.is_err(), "reattach must fail cleanly without self-evicting target prefix");
        let pt1_after = [
            pool.slot_page_table(s1, 0),
            pool.slot_page_table(s1, 1),
            pool.slot_page_table(s1, 2),
            pool.slot_page_table(s1, 3),
        ];
        assert_eq!(pt1_before, pt1_after, "failed reattach must preserve s1 page table intact");
        assert_eq!(pool.cached_prefix_blocks(), 1, "target prefix block must remain in prefix_cache");

        pool.free_slot(s1);
    }

    #[test]
    fn test_tail_prefix_pinned_before_reserve_survives_kv_eviction() {
        let mut pool = PagedKvPool::new(4, 24);
        let p_base: Vec<i32> = (1000..1180).collect(); // 128 block + 52 tail
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &p_base).unwrap();
        let (snap0, _) = pool.commit_computed_prefix(s0, &p_base, 128);
        assert!(snap0.is_some());
        let tail_res = pool.commit_tail_prefix_tagged_mm(s0, &p_base[..178], 0, 0, &[]);
        assert!(tail_res.is_some());
        pool.free_slot(s0);

        // Attach a prompt matching both the 128 block and 50-token tail while forcing eviction of any unpinned entries.
        let mut p_long = p_base[..178].to_vec();
        p_long.extend(5000..5320); // forces reserve_private_tokens to run eviction under tight 24-page cap
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve(s1, &p_long);
        assert!(m1.is_ok(), "pinned tail must survive reserve_private_tokens eviction");
        let m1 = m1.unwrap();
        assert_eq!(m1.matched_tokens, 178);
        assert_eq!(m1.short_kv_copy_len, 4);
        pool.free_slot(s1);
    }

    #[test]
    fn test_taint_and_purge_slot_prefixes_quarantines_faulty_kv() {
        let mut pool = PagedKvPool::new(4, 64);
        let p: Vec<i32> = (100..400).collect();
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &p).unwrap();
        let _ = pool.commit_computed_prefix(s0, &p, 256);
        let _ = pool.commit_tail_prefix_tagged_mm(s0, &p[..280], 0, 0, &[]);
        assert_eq!(pool.cached_prefix_blocks(), 2);

        // Simulate a numerical fault on s0: quarantine must purge committed blocks so future slots start clean.
        let purged = pool.taint_and_purge_slot_prefixes(s0);
        assert!(purged >= 2, "must purge tainted radix blocks");
        pool.free_slot(s0);
        assert_eq!(pool.cached_prefix_blocks(), 0);
        assert_eq!(pool.used_pages(), 0);
    }

    #[test]
    fn test_kv_pool_property_fuzz_10k_ops_conservation_and_disjointness() {
        let max_pages = 256usize;
        let mut pool = PagedKvPool::new(8, max_pages);
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut live: Vec<(usize, Vec<i32>, PrefixMatch)> = Vec::new();
        let shared_a: Vec<i32> = (1000..1256).collect();
        let shared_b: Vec<i32> = (2000..2256).collect();

        for _ in 0..10_000 {
            let op = (next_u64() % 10) as u8;
            match op {
                0..=3 if live.len() < 8 => {
                    if let Some(slot) = pool.alloc_slot() {
                        let base = if (next_u64() & 1) == 0 { &shared_a } else { &shared_b };
                        let extra = ((next_u64() % 180) as usize) + 10;
                        let mut prompt = base[..(((next_u64() % 3) as usize) * 128).min(base.len())].to_vec();
                        let tag = (next_u64() % 7) as i32;
                        for k in 0..extra {
                            prompt.push(10_000 + tag * 1000 + k as i32);
                        }
                        match pool.attach_prefix_and_reserve(slot, &prompt) {
                            Ok(pm) => live.push((slot, prompt, pm)),
                            Err(_) => pool.free_slot(slot),
                        }
                    }
                }
                4..=5 if !live.is_empty() => {
                    let i = (next_u64() as usize) % live.len();
                    let (slot, ref prompt, _) = live[i];
                    let blocks_end = (prompt.len().saturating_sub(1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
                    if blocks_end >= PREFIX_BLOCK_TOKENS {
                        let _ = pool.commit_computed_prefix(slot, prompt, blocks_end);
                        let tail_even = (prompt.len().saturating_sub(1)) & !1;
                        if tail_even > blocks_end + 2 && tail_even < blocks_end + PREFIX_BLOCK_TOKENS {
                            let _ = pool.commit_tail_prefix_tagged_mm(slot, &prompt[..tail_even], 0, 0, &[]);
                        }
                    }
                }
                6 if !live.is_empty() => {
                    let i = (next_u64() as usize) % live.len();
                    let (slot, ref prompt, pm) = live[i];
                    if let Ok(Some(new_pm)) = pool.reattach_prefix_if_better(slot, prompt, pm, (next_u64() & 1) == 0) {
                        live[i].2 = new_pm;
                    }
                }
                7 if !live.is_empty() => {
                    let i = (next_u64() as usize) % live.len();
                    let (slot, _, _) = live.swap_remove(i);
                    let _ = pool.taint_and_purge_slot_prefixes(slot);
                    pool.free_slot(slot);
                }
                8 if !live.is_empty() => {
                    let i = (next_u64() as usize) % live.len();
                    let (slot, _, _) = live.swap_remove(i);
                    pool.free_slot(slot);
                }
                _ => {
                    let _ = pool.evict_lru_unpinned(16);
                }
            }
            assert_eq!(
                pool.used_pages() + pool.free_pages(),
                max_pages,
                "exact KV page conservation violated"
            );
        }
        for (slot, _, _) in live {
            pool.free_slot(slot);
        }
        let _ = pool.evict_lru_unpinned(max_pages * 4);
        assert_eq!(pool.used_pages(), 0, "all KV pages must reclaim cleanly after drain");
        assert_eq!(pool.free_pages(), max_pages);
        assert_eq!(pool.free_swa_snaps.len(), MAX_SWA_SNAPSHOTS);
    }

    #[test]
    fn test_evict_high_tail_unpinned_lowers_max_allocated_page_for_vmm_trim() {
        let mut pool = PagedKvPool::new(4, 256);
        let s0 = pool.alloc_slot().unwrap();
        let s1 = pool.alloc_slot().unwrap();
        let p0: Vec<i32> = (1..=260).collect(); // 2 prefix blocks (10 pages) at low addresses
        let p1: Vec<i32> = (1000..=1260).collect(); // 2 prefix blocks (10 pages) at higher addresses
        let _ = pool.attach_prefix_and_reserve(s0, &p0).unwrap();
        let _ = pool.attach_prefix_and_reserve(s1, &p1).unwrap();
        let _ = pool.commit_computed_prefix(s0, &p0, 256);
        let _ = pool.commit_computed_prefix(s1, &p1, 256);
        // Free s1 so its high-index cached prefix blocks become unpinned tail leaves, keep s0 pinned!
        pool.free_slot(s1);
        let before = pool.max_allocated_page().unwrap();
        let evicted = pool.evict_high_tail_unpinned(4);
        let after = pool.max_allocated_page().unwrap();
        assert!(evicted >= 2, "must evict unpinned high-tail blocks");
        assert!(after < before, "max_allocated_page must drop ({before} -> {after}) so VMM can shrink");
        pool.free_slot(s0);
    }

    #[test]
    fn test_tainted_shared_prefix_unlinked_immediately_and_freed_on_sibling_release() {
        let mut pool = PagedKvPool::new(4, 256);
        let p: Vec<i32> = (10..=270).collect(); // 2 prefix blocks + tail
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &p).unwrap();
        let _ = pool.commit_computed_prefix(s0, &p, 256);

        // Sibling s1 attaches and shares the exact same 256-token prefix (refcount == 2).
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve(s1, &p).unwrap();
        assert_eq!(m1.matched_tokens, 256);

        // s0 hits a numerical fault -> taint must hide shared blocks from s2 IMMEDIATELY!
        let _ = pool.taint_and_purge_slot_prefixes(s0);
        pool.free_slot(s0);

        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve(s2, &p).unwrap();
        assert_eq!(m2.matched_tokens, 0, "new request must NEVER attach to a tainted shared block");
        pool.free_slot(s2);

        // Once sibling s1 finishes, tainted blocks must be reclaimed automatically (0 leaked pages!).
        pool.free_slot(s1);
        assert_eq!(pool.cached_prefix_blocks(), 0, "tainted blocks must auto-free when last sibling releases");
        assert_eq!(pool.used_pages(), 0);
    }

    #[test]
    fn test_semantic_salience_evicts_noise_leaf_before_anchor_leaf() {
        let mut pool = PagedKvPool::new(4, 256);
        // Noise block: 128/128 distinct random-like token IDs -> salience_tier == 0
        let noise_p: Vec<i32> = (10000..10130).collect();
        // Structured anchor block: 64 distinct repeated tokens across 128 positions -> salience_tier == 2
        let anchor_p: Vec<i32> = (0..130).map(|i| 20000 + (i % 64)).collect();

        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s0, &noise_p).unwrap();
        let _ = pool.commit_computed_prefix(s0, &noise_p, 128);
        pool.free_slot(s0);

        let s1 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve(s1, &anchor_p).unwrap();
        let _ = pool.commit_computed_prefix(s1, &anchor_p, 128);
        pool.free_slot(s1);

        assert_eq!(pool.cached_prefix_blocks(), 2);
        // Evict exactly 1 block (5 pages): noise leaf (tier 0) MUST be evicted before anchor leaf (tier 2)
        let reclaimed = pool.evict_lru_unpinned(5);
        assert_eq!(reclaimed, 5);
        assert_eq!(pool.cached_prefix_blocks(), 1);
        let s2 = pool.alloc_slot().unwrap();
        let m_anchor = pool.attach_prefix_and_reserve(s2, &anchor_p).unwrap();
        assert_eq!(m_anchor.matched_tokens, 128, "structured anchor block must survive noise eviction");
        pool.free_slot(s2);
    }

    #[test]
    fn test_warm_long_prefix_credit_protects_hot_and_evicts_stale() {
        let mk = |depth: u16, last_used: u64| CachedPrefixBlock {
            hash: depth as u64 + 1,
            parent_hash: 0,
            child_count: 0,
            tokens: [1i32; PREFIX_BLOCK_TOKENS],
            mm_hash: 0,
            pages: [0; 5],
            swa_snap_id: None,
            swa_tag: 0,
            alt_swa_snaps: Vec::new(),
            refcount: 0,
            last_used_tick: last_used,
            lfu_counter: 5,
            lfu_decay_tick: last_used,
            salience_tier: 1,
            block_depth: depth,
            tainted: false,
        };
        let short_blk = mk(4, 100);
        let long16k_blk = mk(128, 100);
        let long64k_blk = mk(512, 100);
        let s_short = PagedKvPool::lfu_effective_score(&short_blk, 110);
        let s_16k = PagedKvPool::lfu_effective_score(&long16k_blk, 110);
        let s_64k = PagedKvPool::lfu_effective_score(&long64k_blk, 110);
        assert!(s_64k > s_16k && s_16k > s_short, "warm long prefixes must receive bounded credit");
        let stale_short = PagedKvPool::lfu_effective_score(&short_blk, 228);
        let stale_64k = PagedKvPool::lfu_effective_score(&long64k_blk, 228);
        assert_eq!(stale_64k, stale_short, "stale long prefix credit must decay cleanly to 0");
    }

    #[test]
    fn test_exact_hidden_replay_hit_and_even_only_prefix_continuation() {
        let mut pool = PagedKvPool::new(4, 256);
        // Odd-length short prompt (35 tokens) -> commits exact LAST_HIDDEN_REPLAY entry
        let p35: Vec<i32> = (100..135).collect();
        let s0 = pool.alloc_slot().unwrap();
        let m0 = pool.attach_prefix_and_reserve_tagged(s0, &p35, 0, 0).unwrap();
        assert!(!m0.exact_hidden_replay);
        let (ex_sid, _pairs, n_pairs) = pool
            .commit_exact_replay_tagged_mm(s0, &p35, 0, 0, &[])
            .expect("must commit exact replay for short odd prompt");
        assert_eq!(n_pairs, 4);
        pool.free_slot(s0);

        // 1. Exact repeat of p35 MUST hit exact_hidden_replay with matched_tokens == 35!
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged(s1, &p35, 0, 0).unwrap();
        assert!(m1.exact_hidden_replay, "exact full-prompt repeat must trigger 0-layer LAST_HIDDEN_REPLAY");
        assert_eq!(m1.matched_tokens, 35);
        assert_eq!(m1.prefill_start_tokens, 35);
        assert_eq!(m1.swa_snap_id, Some(ex_sid));
        pool.free_slot(s1);

        // 2. Longer prompt extending odd p35 MUST NOT reuse odd-length snapshot as a non-exact prefix!
        let mut p40 = p35.clone();
        p40.extend(135..140);
        let s2 = pool.alloc_slot().unwrap();
        let m2 = pool.attach_prefix_and_reserve_tagged(s2, &p40, 0, 0).unwrap();
        assert!(!m2.exact_hidden_replay);
        assert_eq!(m2.matched_tokens, 0, "odd-length exact_replay entry must not be reused as non-exact prefix");
        pool.free_slot(s2);

        // 3. Long prompt (>128 tokens) with committed Radix block + tail -> exact_hidden_replay works too!
        let p150: Vec<i32> = (500..650).collect();
        let s3 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged(s3, &p150, 0, 0).unwrap();
        let _ = pool.commit_computed_prefix(s3, &p150, 128);
        let (ex_long_sid, _, n_long_pairs) = pool
            .commit_exact_replay_tagged_mm(s3, &p150, 0, 0, &[])
            .expect("must commit exact replay for >128 prompt");
        assert_eq!(n_long_pairs, 4);
        pool.free_slot(s3);

        let s4 = pool.alloc_slot().unwrap();
        let m4 = pool.attach_prefix_and_reserve_tagged(s4, &p150, 0, 0).unwrap();
        assert!(m4.exact_hidden_replay, "exact >128 repeat must trigger 0-layer LAST_HIDDEN_REPLAY");
        assert_eq!(m4.matched_tokens, 150);
        assert_eq!(m4.prefill_start_tokens, 150);
        assert_eq!(m4.swa_snap_id, Some(ex_long_sid));
        pool.free_slot(s4);
    }

    #[test]
    fn test_post_decode_blocks_and_odd_tail_hit_without_block_swa_snap() {
        let mut pool = PagedKvPool::new(8, 4_096);
        // Turn 1: prompt 200 tokens (1 block + 72), then decoded 185 tokens -> total 385 tokens (3 full blocks + 1 odd tail!)
        let mut turn1: Vec<i32> = (10_000..10_385).collect();
        let s0 = pool.alloc_slot().unwrap();
        let _ = pool.attach_prefix_and_reserve_tagged(s0, &turn1[..200], 0, 0).unwrap();
        // Prefill commits block 0 (128 tok) with block-level SWA snap
        let (snap0, _) = pool.commit_computed_prefix(s0, &turn1[..200], 128);
        assert!(snap0.is_some());
        // Decode extends slot to 385 tokens; post-decode commits blocks 1..2 WITHOUT block-level SWA snap
        // plus exact odd-length tail snapshot at 385 (384 + 1)!
        pool.reserve_tokens(s0, 385).unwrap();
        let (snap_none, _) = pool.commit_computed_prefix_tagged_mm(s0, &turn1, 384, false, 0, 0, &[]);
        assert!(snap_none.is_none());
        let (tail_sid, _, n_pairs) = pool
            .commit_tail_prefix_tagged_mm(s0, &turn1, 0, 0, &[])
            .expect("must commit odd-length post-decode tail snapshot at 385");
        assert_eq!(n_pairs, 4);
        pool.free_slot(s0);

        // Turn 2: appends 40 tool-result tokens -> 425 total tokens; MUST hit all 385 tokens (3 blocks + tail)!
        turn1.extend(20_000..20_040);
        let s1 = pool.alloc_slot().unwrap();
        let m1 = pool.attach_prefix_and_reserve_tagged(s1, &turn1, 0, 0).unwrap();
        assert_eq!(m1.matched_blocks, 3, "must pin all 3 post-decode blocks via exact_blocks_tail_idx");
        assert_eq!(m1.matched_tokens, 385, "must match full 385 post-decode tokens including odd tail");
        assert_eq!(m1.uncached_tokens, 40, "only the 40 new tool-result tokens remain uncached");
        assert_eq!(m1.prefill_start_tokens, 385);
        assert_eq!(m1.swa_snap_id, Some(tail_sid));
        pool.free_slot(s1);
    }
}
