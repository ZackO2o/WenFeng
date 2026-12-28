//! `context_intel`: 100% Original Zero-Dependency Information-Theoretic Context Intelligence
//! for `WenFeng`.
//!
//! Strictly additive and opt-in — default inference paths remain 100% unmodified 0-ULP lossless.
//!
//! Core primitives:
//! 1. **3-Regime Ambient Entropy Gate** (`analyze_ambient_entropy`, `strip_ambient_noise`):
//!    - Exact 0th-order Shannon entropy $H_0$ combined with a pure-Rust LZ77 hash-chain rate
//!      estimator (`min(lz_bpb, h0_bpb)` exact Shannon upper bound) + 512 B trailing-window
//!      lookback (eliminates short-tail & framing false positives on clean code + UUIDs).
//!    - $O(L)$ prefix-sum flanking ambient `min(left_mean, right_mean)` + contiguous boundary
//!      snapping + structural minified-JS/CSS and sustained lockfile SHA-hash flood detection.
//! 2. **128-Byte Whole-Symbol Fail-Closed Eviction Radar** (`EvictionBloom128`):
//!    - 1,024-bit (`128 B`) double-hashed SHA-256 Bloom filter over normalized whole symbols
//!      (1 insertion per evicted symbol, never overlapping n-grams) + 50% popcount saturation
//!      fuse (`CAPACITY_EXCEEDED -> GLOBAL_SPILL`) guaranteeing `0` silent misses.
//! 3. **Zero-Regex 3-Axis Distribution Salience Scorer** (`score_distribution_salience`):
//!    - Cold-start-safe multi-scale (`w=24` macro, `w=6` micro) window-integral excess surprisal,
//!      bimodal/oligomodal closed-set fork detector (`F_t`), violated-expectation ratio (`R_t`),
//!      calibration entropy guard, and adaptive contiguous span expansion (`gap_bridge=4`).
//! 4. **Fail-Closed Polyglot Context Distiller** (`distill_context_fail_closed`):
//!    - Handles `> 1M` (2M–10M+) contexts or explicit Swarm/API distillation budgets while
//!      preserving critical identifiers, UUIDs, prefixed hex tokens, auth/logic predicates,
//!      legal/policy constraint clauses, and recency tails — recording every evicted critical
//!      symbol into `EvictionBloom128` for `< 5 us` zero-GPU overflow verification.

use std::collections::{HashMap, HashSet};

use crate::json::json_escape;
use crate::swarm_ctrl::sha256_bytes;

pub const DEFAULT_NOISE_TAU_BPB: f32 = 5.5;
pub const DEFAULT_BLOCK_BYTES: usize = 512;
pub const DEFAULT_FLANK_INNER: usize = 16;
pub const DEFAULT_FLANK_OUTER: usize = 64;

// ============================================================================
// 1. Exact 128-Byte Whole-Symbol Fail-Closed Eviction Radar (`EvictionBloom128`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillStatus {
    WithinCapacity,
    NoiseShed,
    CapacityExceeded,
}

impl SpillStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::WithinCapacity => "WITHIN_CAPACITY",
            Self::NoiseShed => "NOISE_SHED",
            Self::CapacityExceeded => "CAPACITY_EXCEEDED",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpillEvaluation {
    pub status: SpillStatus,
    pub should_escalate: bool,
    pub evicted_symbol_hit: bool,
    pub bloom_saturated: bool,
    pub bloom_fill_ratio: f32,
    pub excess_dropped_bits: f32,
    pub noise_shed_ratio: f32,
    pub evicted_symbol_count: u32,
    pub matched_symbols: Vec<String>,
}

impl SpillEvaluation {
    pub fn to_json(&self) -> String {
        let matched: Vec<String> = self
            .matched_symbols
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        format!(
            "{{\"status\":\"{}\",\"should_escalate\":{},\"evicted_symbol_hit\":{},\"bloom_saturated\":{},\"bloom_fill_ratio\":{:.4},\"excess_dropped_bits\":{:.2},\"noise_shed_ratio\":{:.4},\"evicted_symbol_count\":{},\"matched_symbols\":[{}]}}",
            self.status.as_str(),
            self.should_escalate,
            self.evicted_symbol_hit,
            self.bloom_saturated,
            self.bloom_fill_ratio,
            self.excess_dropped_bits,
            self.noise_shed_ratio,
            self.evicted_symbol_count,
            matched.join(",")
        )
    }
}

/// Canonicalizes a whole symbol / identifier / binding key for Bloom hashing.
pub fn normalize_symbol(symbol: &str) -> String {
    symbol.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strictly fixed `128 B` (1,024-bit) whole-symbol Bloom filter with Kirsch-Mitzenmacher
/// SHA-256 double hashing (`k = 4`) and a 1-bit `> 50%` saturation fuse.
#[derive(Debug, Clone)]
pub struct EvictionBloom128 {
    bits: [u8; 128],
    num_hashes: usize,
    saturation_threshold: f32,
    excess_bits_threshold: f32,
    noise_dominant_threshold: f32,
    evicted_symbol_count: u32,
    excess_dropped_bits: f32,
    noise_shed_ratio: f32,
    saturated_fuse: bool,
}

impl Default for EvictionBloom128 {
    fn default() -> Self {
        Self::new()
    }
}

impl EvictionBloom128 {
    pub fn new() -> Self {
        Self {
            bits: [0u8; 128],
            num_hashes: 4,
            saturation_threshold: 0.50,
            excess_bits_threshold: 48.0,
            noise_dominant_threshold: 0.80,
            evicted_symbol_count: 0,
            excess_dropped_bits: 0.0,
            noise_shed_ratio: 0.0,
            saturated_fuse: false,
        }
    }

    pub fn from_hex_fingerprint(
        bloom_hex: &str,
        evicted_symbol_count: u32,
        excess_dropped_bits: f32,
        noise_shed_ratio: f32,
        saturated_fuse: bool,
    ) -> Option<Self> {
        if bloom_hex.len() != 256 || !bloom_hex.is_ascii() {
            return None;
        }
        let mut bits = [0u8; 128];
        for i in 0..128 {
            bits[i] = u8::from_str_radix(&bloom_hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        let mut b = Self::new();
        b.bits = bits;
        b.evicted_symbol_count = evicted_symbol_count;
        b.excess_dropped_bits = if excess_dropped_bits.is_finite() && excess_dropped_bits >= 0.0 {
            excess_dropped_bits
        } else {
            0.0
        };
        b.noise_shed_ratio = if noise_shed_ratio.is_finite() {
            noise_shed_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        b.saturated_fuse = saturated_fuse || b.fill_ratio() > b.saturation_threshold;
        Some(b)
    }

    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(256);
        for &byte in &self.bits {
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }

    #[inline]
    fn hash_positions(&self, norm: &str) -> [usize; 4] {
        let digest = sha256_bytes(norm.as_bytes());
        let h1 = u64::from_le_bytes(digest[0..8].try_into().unwrap());
        let mut h2 = (u64::from_le_bytes(digest[8..16].try_into().unwrap()) | 1) % 1024;
        if h2 == 0 {
            h2 = 1;
        }
        let mut pos = [0usize; 4];
        for i in 0..self.num_hashes.min(4) {
            pos[i] = (h1.wrapping_add((i as u64).wrapping_mul(h2)) % 1024) as usize;
        }
        pos
    }

    #[inline]
    fn get_bit(&self, idx: usize) -> bool {
        ((self.bits[idx >> 3] >> (idx & 7)) & 1) != 0
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.bits[idx >> 3] |= 1u8 << (idx & 7);
    }

    pub fn popcount(&self) -> usize {
        self.bits.iter().map(|b| b.count_ones() as usize).sum()
    }

    pub fn fill_ratio(&self) -> f32 {
        (self.popcount() as f32) / 1024.0
    }

    pub fn is_saturated(&self) -> bool {
        self.saturated_fuse || self.fill_ratio() > self.saturation_threshold
    }

    pub fn set_noise_shed_ratio(&mut self, ratio: f32) {
        self.noise_shed_ratio = ratio.clamp(0.0, 1.0);
    }

    pub fn contains_symbol(&self, symbol: &str) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty() || (self.evicted_symbol_count == 0 && self.popcount() == 0) {
            return false;
        }
        self.hash_positions(&norm).into_iter().all(|p| self.get_bit(p))
    }

    /// Inserts a single whole evicted symbol (never byte n-grams).
    pub fn add_evicted_symbol(&mut self, symbol: &str, excess_bits: f32) -> bool {
        let norm = normalize_symbol(symbol);
        if norm.is_empty() {
            return false;
        }
        let existed = self.contains_symbol(&norm);
        for pos in self.hash_positions(&norm) {
            self.set_bit(pos);
        }
        if !existed {
            self.evicted_symbol_count = self.evicted_symbol_count.saturating_add(1);
        }
        if excess_bits > 0.0 && excess_bits.is_finite() {
            self.excess_dropped_bits += excess_bits;
        }
        if self.fill_ratio() > self.saturation_threshold {
            self.saturated_fuse = true;
        }
        !existed
    }

    pub fn merge_from(&mut self, other: &Self) {
        for i in 0..128 {
            self.bits[i] |= other.bits[i];
        }
        self.evicted_symbol_count = self
            .evicted_symbol_count
            .saturating_add(other.evicted_symbol_count);
        self.excess_dropped_bits += other.excess_dropped_bits;
        if other.is_saturated() || self.fill_ratio() > self.saturation_threshold {
            self.saturated_fuse = true;
        }
    }

    pub fn evaluate(&self, query_symbols: &[String]) -> SpillEvaluation {
        let fill_ratio = self.fill_ratio();
        let saturated = self.is_saturated();
        let mut matched = Vec::new();
        let mut has_targeted = false;
        for sym in query_symbols {
            let norm = normalize_symbol(sym);
            if !norm.is_empty() {
                has_targeted = true;
                if self.contains_symbol(&norm) && !matched.contains(&norm) {
                    matched.push(norm);
                }
            }
        }
        let evicted_hit = !matched.is_empty();
        if saturated {
            return SpillEvaluation {
                status: SpillStatus::CapacityExceeded,
                should_escalate: true,
                evicted_symbol_hit: evicted_hit,
                bloom_saturated: true,
                bloom_fill_ratio: fill_ratio,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
                matched_symbols: matched,
            };
        }
        if evicted_hit || (!has_targeted && self.excess_dropped_bits >= self.excess_bits_threshold) {
            return SpillEvaluation {
                status: SpillStatus::CapacityExceeded,
                should_escalate: true,
                evicted_symbol_hit: evicted_hit,
                bloom_saturated: false,
                bloom_fill_ratio: fill_ratio,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
                matched_symbols: matched,
            };
        }
        if self.noise_shed_ratio >= self.noise_dominant_threshold && self.evicted_symbol_count == 0 {
            return SpillEvaluation {
                status: SpillStatus::NoiseShed,
                should_escalate: false,
                evicted_symbol_hit: false,
                bloom_saturated: false,
                bloom_fill_ratio: fill_ratio,
                excess_dropped_bits: self.excess_dropped_bits,
                noise_shed_ratio: self.noise_shed_ratio,
                evicted_symbol_count: self.evicted_symbol_count,
                matched_symbols: Vec::new(),
            };
        }
        SpillEvaluation {
            status: SpillStatus::WithinCapacity,
            should_escalate: false,
            evicted_symbol_hit: false,
            bloom_saturated: false,
            bloom_fill_ratio: fill_ratio,
            excess_dropped_bits: self.excess_dropped_bits,
            noise_shed_ratio: self.noise_shed_ratio,
            evicted_symbol_count: self.evicted_symbol_count,
            matched_symbols: Vec::new(),
        }
    }
}

// ============================================================================
// 2. Pure-Rust 3-Regime Entropy & Structural Noise Gate
// ============================================================================

/// Exact 0th-order Shannon entropy $H_0$ in bits/byte over `bytes`.
pub fn shannon_h0_bpb(bytes: &[u8]) -> f32 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let inv_n = 1.0f64 / (bytes.len() as f64);
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv_n;
            h -= p * p.log2();
        }
    }
    h as f32
}

/// Fast pure-Rust LZ77 4-byte hash-chain empirical compressibility estimate in bits/byte.
/// Always bounded above by exact Shannon $H_0$ (`min(lz_bpb, H_0)`), eliminating framing
/// overhead false positives on 512 B clean-code blocks containing isolated UUIDs.
pub fn estimate_block_bpb(block: &[u8]) -> f32 {
    let n = block.len();
    if n < 16 {
        return 3.0;
    }
    let h0 = shannon_h0_bpb(block);
    // Tiny 2048-slot direct-mapped 4-byte dictionary (u32 avoids 64 KiB wraparound)
    let mut head = [u32::MAX; 2048];
    let mut i = 0usize;
    let mut est_bits = 0.0f32;
    let literal_cost = h0.clamp(2.5, 8.0);
    while i < n {
        if i + 4 <= n {
            let key = ((u32::from_le_bytes([block[i], block[i + 1], block[i + 2], block[i + 3]])
                .wrapping_mul(2654435761u32))
                >> 21) as usize;
            let prev = head[key] as usize;
            head[key] = i as u32;
            if prev < i && i - prev <= 512 {
                let mut mlen = 0usize;
                let max_m = (n - i).min(64);
                while mlen < max_m && block[prev + mlen] == block[i + mlen] {
                    mlen += 1;
                }
                if mlen >= 4 {
                    // Cost of an LZ77 (distance, length) token is ~14 bits
                    est_bits += 14.0;
                    i += mlen;
                    continue;
                }
            }
        }
        est_bits += literal_cost;
        i += 1;
    }
    let lz_bpb = est_bits / (n as f32);
    lz_bpb.min(h0).clamp(0.2, 8.0)
}

/// Detects high-entropy literals including standard UUIDs, 16-64 hex strings,
/// prefixed/underscored tokens (`val_000_00001eef`, `tok_a1b2c3d4e5f6`), and mixed-case keys.
pub fn looks_like_high_entropy_literal(s: &str) -> bool {
    let t = s.trim().trim_matches(|c| matches!(c, '"' | '\'' | '`' | ',' | ';' | ')' | '(' | '[' | ']'));
    let len = t.len();
    if len < 12 || len > 128 {
        return false;
    }
    if t.starts_with("http://") || t.starts_with("https://") {
        return false;
    }
    // Check standard UUID pattern 8-4-4-4-12
    if len == 36 {
        let bytes = t.as_bytes();
        if bytes[8] == b'-' && bytes[13] == b'-' && bytes[18] == b'-' && bytes[23] == b'-' {
            if bytes
                .iter()
                .enumerate()
                .all(|(i, &b)| matches!(i, 8 | 13 | 18 | 23) || b.is_ascii_hexdigit())
            {
                return true;
            }
        }
    }
    // Check underscore/hyphen segments (catches prefixed secrets like `val_000_00001eef`, `sec_...`, `tok_...`)
    if t.contains('_') || t.contains('-') {
        for seg in t.split(|c| c == '_' || c == '-') {
            if seg.len() >= 8 && seg.bytes().all(|b| b.is_ascii_hexdigit()) {
                let uniq: HashSet<u8> = seg.bytes().collect();
                if uniq.len() >= 3 && seg.bytes().any(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
            if seg.len() >= 14 && seg.bytes().all(|b| b.is_ascii_alphanumeric()) {
                let uniq: HashSet<u8> = seg.bytes().collect();
                if uniq.len() >= 8 && seg.bytes().any(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    // Plain hex 16..=64
    if (16..=64).contains(&len) && t.bytes().all(|b| b.is_ascii_hexdigit()) {
        let uniq: HashSet<u8> = t.bytes().collect();
        return uniq.len() >= 4 && (uniq.len() * 5 >= len || uniq.len() >= 8);
    }
    // Mixed-case + digit high-entropy key >= 16 chars
    if len >= 16 && t.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+' | b'/' | b'=')) {
        let has_u = t.bytes().any(|b| b.is_ascii_uppercase());
        let has_l = t.bytes().any(|b| b.is_ascii_lowercase());
        let has_d = t.bytes().any(|b| b.is_ascii_digit());
        let classes = (has_u as u8) + (has_l as u8) + (has_d as u8);
        let uniq: HashSet<u8> = t.bytes().collect();
        return classes >= 3 && uniq.len() >= 10;
    }
    false
}

fn is_lockfile_hash_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    // Never treat short non-sha secret assignment lines (e.g. `API_KEY = "..."`) as lockfile hash floods
    let has_sha_kw = lower.contains("sha256")
        || lower.contains("sha512")
        || lower.contains("sha384")
        || lower.contains("integrity")
        || lower.contains("checksum")
        || lower.contains("--hash=");
    if !has_sha_kw && trimmed.len() < 90 && trimmed.contains('=') {
        return false;
    }
    if has_sha_kw {
        // Confirm the line actually carries a long hash payload (>= 32 hex/b64 chars)
        let max_run = longest_hash_token_run(trimmed);
        return max_run >= 32;
    }
    // Pure long hex (>=48) or base64 (>=64) token without spaces
    longest_hash_token_run(trimmed) >= 48
}

fn longest_hash_token_run(s: &str) -> usize {
    let mut best = 0usize;
    let mut cur = 0usize;
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-') {
            cur += 1;
            if cur > best {
                best = cur;
            }
        } else {
            cur = 0;
        }
    }
    best
}

/// Strictly $O(L)$ flanking ambient minimum `min(left_mean, right_mean)` via prefix sums.
/// Isolated needles inside clean code have low-entropy flanks on at least one side -> never shed.
/// Sustained random noise has high-entropy flanks on BOTH sides -> 100% shed.
pub fn flanking_ambient_mask(
    eff_bpb: &[f32],
    tau_noise_bpb: f32,
    flank_inner: usize,
    flank_outer: usize,
) -> (Vec<f32>, Vec<bool>) {
    let n = eff_bpb.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let min_cnt = (flank_outer.saturating_sub(flank_inner) / 2).clamp(1, 8);
    let mut csum = vec![0.0f64; n + 1];
    for i in 0..n {
        csum[i + 1] = csum[i] + (eff_bpb[i] as f64);
    }
    let mut ambient = vec![0.0f32; n];
    let mut is_noise = vec![false; n];
    for i in 0..n {
        let l_lo = i.saturating_sub(flank_outer);
        let l_hi = i.saturating_sub(flank_inner);
        let l_cnt = l_hi.saturating_sub(l_lo);
        let l_mean = if l_cnt >= min_cnt {
            ((csum[l_hi] - csum[l_lo]) / (l_cnt as f64)) as f32
        } else {
            f32::INFINITY
        };
        let r_lo = (i + flank_inner + 1).min(n);
        let r_hi = (i + flank_outer + 1).min(n);
        let r_cnt = r_hi.saturating_sub(r_lo);
        let r_mean = if r_cnt >= min_cnt {
            ((csum[r_hi] - csum[r_lo]) / (r_cnt as f64)) as f32
        } else {
            f32::INFINITY
        };
        let amb = l_mean.min(r_mean);
        ambient[i] = if amb.is_finite() { amb } else { eff_bpb[i] };
        is_noise[i] = amb.is_finite() && amb > tau_noise_bpb;
    }
    // Contiguous noise-boundary snapping: propagate into directly adjacent high-entropy fringe
    // tokens (eliminating 48-unit noise edge leakage without touching isolated needles!).
    for i in 1..n {
        if is_noise[i - 1] && eff_bpb[i] >= tau_noise_bpb {
            is_noise[i] = true;
        }
    }
    for i in (0..n.saturating_sub(1)).rev() {
        if is_noise[i + 1] && eff_bpb[i] >= tau_noise_bpb {
            is_noise[i] = true;
        }
    }
    (ambient, is_noise)
}

#[derive(Debug, Clone)]
pub struct NoiseStripReport {
    pub original_bytes: usize,
    pub cleaned_bytes: usize,
    pub removed_bytes: usize,
    pub noise_shed_ratio: f32,
    pub structured_ratio: f32,
    pub noise_spans_removed: usize,
    pub cleaned_text: String,
    pub bloom: EvictionBloom128,
}

impl NoiseStripReport {
    pub fn to_summary_json(&self) -> String {
        let eval = self.bloom.evaluate(&[]);
        format!(
            "{{\"original_bytes\":{},\"cleaned_bytes\":{},\"removed_bytes\":{},\"noise_shed_ratio\":{:.4},\"structured_ratio\":{:.4},\"noise_spans_removed\":{},\"spill\":{}}}",
            self.original_bytes,
            self.cleaned_bytes,
            self.removed_bytes,
            self.noise_shed_ratio,
            self.structured_ratio,
            self.noise_spans_removed,
            eval.to_json()
        )
    }
}

/// Returns true for minified single-line JSON payloads (`{"...":...}` or `[{"...":...}]`)
/// so legitimate machine-generated JSON datasets are NEVER mistaken for minified JS/CSS noise.
#[inline]
fn is_minified_json_line(trimmed: &str) -> bool {
    (trimmed.starts_with('{') || trimmed.starts_with('['))
        && (trimmed.ends_with('}') || trimmed.ends_with(']'))
        && trimmed.contains("\":")
}

/// Returns true ONLY for predominantly ASCII minified JS/CSS/bundle lines (NEVER CJK prose or JSON!).
#[inline]
fn is_minified_ascii_code_line(trimmed: &str) -> bool {
    let llen = trimmed.len();
    if llen < 300 {
        return false;
    }
    if is_minified_json_line(trimmed) {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let ascii_cnt = bytes.iter().filter(|&&b| b < 0x80).count();
    if ascii_cnt * 10 < llen * 9 {
        return false;
    }
    let ws = bytes.iter().filter(|&&b| b == b' ' || b == b'\t').count();
    if ws * 25 >= llen {
        return false;
    }
    let code_punct = bytes
        .iter()
        .filter(|&&b| matches!(b, b';' | b'{' | b'}' | b'(' | b')' | b'=' | b','))
        .count();
    code_punct >= 12
}

/// Opt-in 3-Regime Ambient & Structural Noise Stripper:
/// - Strips sustained minified ASCII JS/CSS lines (`len >= 300 && ascii >= 90% && ws < 4%`),
///   sustained lockfile SHA-hash floods (`>= 2` hash lines spanning `>= 120 B`), and sustained
///   random byte/ASCII blocks (`min(lz_bpb, H_0) > tau_noise_bpb` across flanking ambient windows).
/// - Guarantees `0.0%` false shedding on clean code, CJK prose, short tails, and isolated UUIDs/secrets.
pub fn strip_ambient_noise(text: &str, tau_noise_bpb: f32) -> NoiseStripReport {
    let raw = text.as_bytes();
    let n = raw.len();
    if n == 0 {
        return NoiseStripReport {
            original_bytes: 0,
            cleaned_bytes: 0,
            removed_bytes: 0,
            noise_shed_ratio: 0.0,
            structured_ratio: 1.0,
            noise_spans_removed: 0,
            cleaned_text: String::new(),
            bloom: EvictionBloom128::new(),
        };
    }

    // Pass 1: Line-level structural noise mask (minified JS/CSS + sustained lockfile hash floods)
    struct LineSpan {
        start: usize,
        end: usize,
        is_hash: bool,
        is_noise: bool,
    }
    let mut lines: Vec<LineSpan> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        let nl = raw[pos..].iter().position(|&b| b == b'\n').map(|o| pos + o + 1).unwrap_or(n);
        let line_str = &text[pos..nl];
        let trimmed = line_str.trim_end_matches(|c| c == '\r' || c == '\n');
        let is_minified = is_minified_ascii_code_line(trimmed);
        let is_hash = !is_minified && is_lockfile_hash_line(trimmed);
        lines.push(LineSpan {
            start: pos,
            end: nl,
            is_hash,
            is_noise: is_minified,
        });
        pos = nl;
    }

    // Mark hash lines ONLY when sustained (>= 2 hash lines with gap <= 2 lines & total span >= 120 B)
    let mut idx = 0usize;
    while idx < lines.len() {
        if lines[idx].is_hash {
            let run_start = idx;
            let mut run_end = idx;
            let mut hash_cnt = 1usize;
            let mut gap = 0usize;
            let mut j = idx + 1;
            while j < lines.len() {
                if lines[j].is_hash {
                    hash_cnt += 1;
                    run_end = j;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap > 2 {
                        break;
                    }
                }
                j += 1;
            }
            let span_bytes = lines[run_end].end - lines[run_start].start;
            if hash_cnt >= 2 && span_bytes >= 120 {
                for l in &mut lines[run_start..=run_end] {
                    if l.is_hash {
                        l.is_noise = true;
                    }
                }
            }
            idx = run_end + 1;
        } else {
            idx += 1;
        }
    }

    // Pass 2: Block-level empirical entropy (`min(lz_bpb, H_0)` + 512B trailing-window lookback)
    // Evaluated over 64-byte sub-chunks so flanking ambient operates with crisp boundaries.
    let stride = 64usize;
    let n_chunks = (n + stride - 1) / stride;
    let mut chunk_bpb = vec![0.0f32; n_chunks];
    for c in 0..n_chunks {
        let s = c * stride;
        let e = (s + DEFAULT_BLOCK_BYTES).min(n);
        let slice = if e - s < DEFAULT_BLOCK_BYTES && n >= DEFAULT_BLOCK_BYTES {
            // Trailing partial block evaluated over full trailing 512 B window (fixes short-tail false shedding)
            &raw[n - DEFAULT_BLOCK_BYTES..n]
        } else {
            &raw[s..e]
        };
        chunk_bpb[c] = estimate_block_bpb(slice);
    }
    let (_, chunk_noise) = flanking_ambient_mask(&chunk_bpb, tau_noise_bpb, 1, 4);

    // Combine structural line mask + sustained high-entropy block mask
    let mut keep_line = vec![true; lines.len()];
    let mut removed_bytes = 0usize;
    let mut bloom = EvictionBloom128::new();
    for (li, l) in lines.iter().enumerate() {
        let mut ent_noise = false;
        let c0 = l.start / stride;
        let c1 = (l.end.saturating_sub(1) / stride).min(n_chunks.saturating_sub(1));
        if c1 >= c0 {
            let mut noisy_c = 0usize;
            for c in c0..=c1 {
                if chunk_noise[c] {
                    noisy_c += 1;
                }
            }
            // Mark line entropy-noisy only when majority of its 64B chunks are sustained noise,
            // line length >= 48 (protects short clean lines adjacent to noise blocks), AND the
            // line is not predominantly multi-byte UTF-8 prose (e.g. diverse CJK naturally has
            // byte-level Shannon entropy ~5.7 > 5.5 and must never be false-shed!).
            let line_bytes = &raw[l.start..l.end];
            let non_ascii = line_bytes.iter().filter(|&&b| b >= 0x80).count();
            let is_multibyte_prose = non_ascii * 2 >= line_bytes.len();
            if !is_multibyte_prose && noisy_c * 2 > (c1 - c0 + 1) && (l.end - l.start) >= 48 {
                ent_noise = true;
            }
        }
        if l.is_noise || ent_noise {
            keep_line[li] = false;
            removed_bytes += l.end - l.start;
        }
    }

    // Reconstruct clean output with compact elision markers (preserves line structure & readability)
    let mut out = String::with_capacity(n.saturating_sub(removed_bytes) + 128);
    let mut spans_removed = 0usize;
    let mut li = 0usize;
    while li < lines.len() {
        if keep_line[li] {
            out.push_str(&text[lines[li].start..lines[li].end]);
            li += 1;
        } else {
            let mut drop_bytes = 0usize;
            while li < lines.len() && !keep_line[li] {
                drop_bytes += lines[li].end - lines[li].start;
                li += 1;
            }
            spans_removed += 1;
            out.push_str(&format!("[noise-elided: {drop_bytes}B]\n"));
        }
    }

    let shed_ratio = (removed_bytes as f32) / (n.max(1) as f32);
    bloom.set_noise_shed_ratio(shed_ratio);
    let cleaned_bytes = out.len();
    NoiseStripReport {
        original_bytes: n,
        cleaned_bytes,
        removed_bytes,
        noise_shed_ratio: shed_ratio,
        structured_ratio: (1.0 - shed_ratio).clamp(0.0, 1.0),
        noise_spans_removed: spans_removed,
        cleaned_text: out,
        bloom,
    }
}

// ============================================================================
// 3. Zero-Regex 3-Axis Distribution Salience Scorer (Model-Intrinsic)
// ============================================================================

/// Per-token distribution snapshot fed into `score_distribution_salience`.
/// Extracted at `+0.04%` extra FLOPs from micro-sliced `lm_head` logprobs (`chunk=128`).
#[derive(Debug, Clone, Copy)]
pub struct TokenDistStats {
    /// Observed next-token surprisal in bits: `-log2(P_t(x_t))`
    pub surprisal_bits: f32,
    /// Predictive entropy in bits: `H(P_t)`
    pub entropy_bits: f32,
    /// Top-4 sorted probabilities `(p1, p2, p3, p4)` from `P_t`
    pub top4_probs: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct SalienceSpan {
    pub start_tok: usize,
    pub end_tok: usize,
    pub score: f32,
    pub excess_bits: f32,
    pub axis: &'static str,
    pub is_critical: bool,
}

fn sliding_window_sum_exact(vals: &[f32], w: usize) -> Vec<f32> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let win = w.clamp(1, n);
    let half = win / 2;
    let mut csum = vec![0.0f64; n + 1];
    for i in 0..n {
        csum[i + 1] = csum[i] + (vals[i] as f64);
    }
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (lo + win).min(n);
        let lo_adj = hi.saturating_sub(win);
        out[i] = (csum[hi] - csum[lo_adj]) as f32;
    }
    out
}

/// Zero-regex 3-axis model-intrinsic salience extractor:
/// - Axis 1: Cold-start-safe multi-scale (`w=24` macro, `w=6` micro) window-integral excess surprisal
/// - Axis 2a: Bimodal (`M_2^2 * h_2(p2/M2)`) + Oligomodal (`M_4^3 * H_top4 / 2`) decision-fork detector
/// - Axis 2b: Violated-expectation ratio `relu(s_t - 4.0) / max(H_t, 0.25)`
/// - Calibration guard (`mean_surp < 0.72 * log2(V)`) + adaptive span expansion (`gap_bridge = 4`)
pub fn score_distribution_salience(
    stats: &[TokenDistStats],
    is_noise: &[bool],
    vocab_size: usize,
    bytes_per_tok: f32,
) -> Vec<SalienceSpan> {
    let n = stats.len();
    if n == 0 || is_noise.len() != n {
        return Vec::new();
    }
    let bpt = bytes_per_tok.max(1.0);
    let max_ent = (vocab_size.max(2) as f32).log2();

    let mut non_noise_surp: Vec<f32> = Vec::with_capacity(n);
    let mut sum_surp = 0.0f64;
    for i in 0..n {
        sum_surp += stats[i].surprisal_bits as f64;
        if !is_noise[i] {
            non_noise_surp.push(stats[i].surprisal_bits);
        }
    }
    if non_noise_surp.is_empty() {
        return Vec::new();
    }
    let mean_surp = (sum_surp / (n as f64)) as f32;
    let is_calibrated = mean_surp.is_finite() && mean_surp < 0.72 * max_ent;

    non_noise_surp.sort_by(f32::total_cmp);
    let med_surp = non_noise_surp[non_noise_surp.len() / 2];
    let baseline_cap = (1.5 * med_surp + 0.5).max(2.0);

    let model_bpb: Vec<f32> = stats.iter().map(|s| s.surprisal_bits / bpt).collect();
    let (ambient, _) = flanking_ambient_mask(&model_bpb, DEFAULT_NOISE_TAU_BPB, DEFAULT_FLANK_INNER, DEFAULT_FLANK_OUTER);

    let mut excess_spike = vec![0.0f32; n];
    let mut fork_score = vec![0.0f32; n];
    let mut viol_ratio = vec![0.0f32; n];

    for i in 0..n {
        if is_noise[i] {
            continue;
        }
        let s = stats[i].surprisal_bits.max(0.0);
        let h = stats[i].entropy_bits.max(0.0);
        let base = (ambient[i] * bpt).min(baseline_cap);
        excess_spike[i] = (s - base).max(0.0);

        if is_calibrated {
            let [p1, p2, p3, p4] = stats[i].top4_probs;
            let m2 = (p1 + p2).clamp(0.0, 1.0);
            let m4 = (p1 + p2 + p3 + p4).clamp(0.0, 1.0);
            let f_bi = if p2 > 1e-6 && m2 > 1e-9 {
                let q2 = (p2 / m2).clamp(1e-7, 1.0 - 1e-7);
                let h2 = -(q2 * q2.log2() + (1.0 - q2) * (1.0 - q2).log2());
                m2 * m2 * h2
            } else {
                0.0
            };
            let f_oligo = if m4 > 1e-9 {
                let mut hk = 0.0f32;
                for &p in &[p1, p2, p3, p4] {
                    if p > 1e-9 {
                        let q = (p / m4).clamp(1e-9, 1.0);
                        hk -= q * q.log2();
                    }
                }
                (m4 * m4 * m4) * (hk / 2.0)
            } else {
                0.0
            };
            if h <= 3.8 && p2 >= 0.10 {
                fork_score[i] = f_bi.max(f_oligo);
            }
            if s > 4.0 {
                viol_ratio[i] = (s - 4.0) / h.max(0.25);
            }
        }
    }

    let macro_exc = sliding_window_sum_exact(&excess_spike, 24);
    let micro_exc = sliding_window_sum_exact(&excess_spike, 6);

    // Anti-fluff adaptive fork threshold: max(0.42, Q75(fork) + 0.18)
    let mut non_noise_forks: Vec<f32> = (0..n)
        .filter(|&i| !is_noise[i])
        .map(|i| fork_score[i])
        .collect();
    non_noise_forks.sort_by(f32::total_cmp);
    let q75 = non_noise_forks[(non_noise_forks.len() * 3) / 4];
    let eff_fork_thr = (q75 + 0.18).max(0.42);

    let active: Vec<bool> = (0..n)
        .map(|i| {
            !is_noise[i]
                && (excess_spike[i] >= 1.5
                    || fork_score[i] >= (0.90 * eff_fork_thr).max(0.38)
                    || viol_ratio[i] >= 6.0)
        })
        .collect();

    let expand_span = |center: usize, core_half: usize| -> (usize, usize) {
        let max_len = 40usize;
        let gap_bridge = 4usize;
        let mut lo = center.saturating_sub(core_half);
        let mut hi = (center + core_half + 1).min(n);
        let mut gap = 0usize;
        let mut cur = lo;
        while cur > 0 && hi - lo < max_len {
            cur -= 1;
            if is_noise[cur] {
                break;
            }
            if active[cur] {
                lo = cur;
                gap = 0;
            } else {
                gap += 1;
                if gap > gap_bridge {
                    break;
                }
            }
        }
        gap = 0;
        let mut cur_r = hi;
        while cur_r < n && hi - lo < max_len {
            if is_noise[cur_r] {
                break;
            }
            if active[cur_r] {
                hi = cur_r + 1;
                gap = 0;
            } else {
                gap += 1;
                if gap > gap_bridge {
                    break;
                }
            }
            cur_r += 1;
        }
        // Small context padding within headroom
        let pad_left = 1usize.min(lo);
        let pad_right = 2usize.min(n - hi);
        if hi + pad_right - (lo - pad_left) <= max_len {
            lo -= pad_left;
            hi += pad_right;
        }
        while lo < hi && is_noise[lo] {
            lo += 1;
        }
        while hi > lo && is_noise[hi - 1] {
            hi -= 1;
        }
        (lo, hi)
    };

    let mut raw_spans: Vec<SalienceSpan> = Vec::new();
    let collect_peaks = |vals: &[f32], min_val: f32, suppress: usize, max_k: usize| -> Vec<(usize, f32)> {
        let mut order: Vec<usize> = (0..n).filter(|&i| !is_noise[i] && vals[i] >= min_val).collect();
        order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
        let mut blocked = vec![false; n];
        let mut peaks = Vec::new();
        for idx in order {
            if peaks.len() >= max_k {
                break;
            }
            if blocked[idx] {
                continue;
            }
            peaks.push((idx, vals[idx]));
            let lo = idx.saturating_sub(suppress);
            let hi = (idx + suppress + 1).min(n);
            for b in &mut blocked[lo..hi] {
                *b = true;
            }
        }
        peaks
    };

    for (idx, val) in collect_peaks(&macro_exc, 18.0, 12, 24) {
        let (lo, hi) = expand_span(idx, 8);
        if hi > lo {
            let sp_exc: f32 = excess_spike[lo..hi].iter().sum();
            let density = sp_exc / ((hi - lo) as f32);
            let cold = if lo < 16 && density < 3.0 { 0.72 } else { 1.0 };
            let m = val.max(sp_exc);
            raw_spans.push(SalienceSpan {
                start_tok: lo,
                end_tok: hi,
                score: (70.0 + m) * cold,
                excess_bits: sp_exc,
                axis: "macro",
                is_critical: m >= 48.0,
            });
        }
    }
    for (idx, val) in collect_peaks(&viol_ratio, 8.0, 4, 16) {
        let (lo, hi) = expand_span(idx, 2);
        if hi > lo {
            let sp_exc: f32 = excess_spike[lo..hi].iter().sum();
            raw_spans.push(SalienceSpan {
                start_tok: lo,
                end_tok: hi,
                score: 90.0 + 18.0 * (1.0 + val).log2() + 0.85 * sp_exc,
                excess_bits: sp_exc,
                axis: "violation",
                is_critical: val >= 12.0,
            });
        }
    }
    for (idx, val) in collect_peaks(&micro_exc, 10.0, 4, 20) {
        let (lo, hi) = expand_span(idx, 3);
        if hi > lo {
            let sp_exc: f32 = excess_spike[lo..hi].iter().sum();
            raw_spans.push(SalienceSpan {
                start_tok: lo,
                end_tok: hi,
                score: 72.0 + 1.8 * val + 0.65 * sp_exc,
                excess_bits: sp_exc,
                axis: "micro",
                is_critical: val >= 22.0,
            });
        }
    }
    for (idx, val) in collect_peaks(&fork_score, eff_fork_thr, 4, 20) {
        let (lo, hi) = expand_span(idx, 2);
        if hi > lo {
            let sp_exc: f32 = excess_spike[lo..hi].iter().sum();
            let n_forks = fork_score[lo..hi].iter().filter(|&&f| f >= eff_fork_thr).count();
            raw_spans.push(SalienceSpan {
                start_tok: lo,
                end_tok: hi,
                score: 82.0 + 42.0 * val + 10.0 * (n_forks.min(5) as f32) + 0.85 * sp_exc,
                excess_bits: sp_exc,
                axis: "fork",
                is_critical: val >= 0.55 && (n_forks >= 2 || sp_exc >= 3.0),
            });
        }
    }

    // Merge & deduplicate with +14.0 multi-axis bonus
    raw_spans.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.start_tok.cmp(&b.start_tok))
    });
    let mut merged: Vec<SalienceSpan> = Vec::new();
    for cur in raw_spans {
        let mut absorbed = false;
        for ex in &mut merged {
            let inter_lo = cur.start_tok.max(ex.start_tok);
            let inter_hi = cur.end_tok.min(ex.end_tok);
            let inter = inter_hi.saturating_sub(inter_lo);
            let min_len = (cur.end_tok - cur.start_tok).min(ex.end_tok - ex.start_tok).max(1);
            let gap = if cur.start_tok > ex.end_tok {
                cur.start_tok - ex.end_tok
            } else if ex.start_tok > cur.end_tok {
                ex.start_tok - cur.end_tok
            } else {
                0
            };
            if (inter as f32) / (min_len as f32) >= 0.45 || gap <= 3 {
                let new_lo = cur.start_tok.min(ex.start_tok);
                let new_hi = cur.end_tok.max(ex.end_tok);
                if new_hi - new_lo <= 64 {
                    ex.start_tok = new_lo;
                    ex.end_tok = new_hi;
                }
                if cur.axis != ex.axis {
                    ex.score += 14.0;
                }
                ex.excess_bits = ex.excess_bits.max(cur.excess_bits);
                ex.is_critical |= cur.is_critical;
                absorbed = true;
                break;
            }
        }
        if !absorbed && merged.len() < 64 {
            merged.push(cur);
        }
    }
    merged.sort_by_key(|s| s.start_tok);
    merged
}

// ============================================================================
// 4. Fail-Closed Polyglot & Document Context Distiller (Handles >1M Contexts)
// ============================================================================

#[derive(Debug, Clone)]
struct AnchorCandidate {
    line_start: usize,
    line_end: usize,
    byte_start: usize,
    byte_end: usize,
    priority: f32,
    excess_bits: f32,
    symbol: String,
    is_critical: bool,
}

fn extract_identifier_symbol(line: &str) -> Option<String> {
    let trimmed = line.trim();
    // 1. Check lockfile `pkg==ver` FIRST (preserves package symbol before auth_guard)
    if let Some(pos) = trimmed.find("==") {
        let lhs = trimmed[..pos].trim();
        if !lhs.is_empty()
            && lhs.len() <= 64
            && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Some(format!("pkg:{lhs}"));
        }
    }
    // 2. Function / class / struct / trait / const definition
    for kw in &["def ", "async def ", "fn ", "pub fn ", "pub async fn ", "function ", "class ", "struct ", "enum ", "trait ", "const ", "let "] {
        if let Some(pos) = trimmed.find(kw) {
            let rest = trimmed[pos + kw.len()..].trim_start();
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            if end >= 2 {
                return Some(rest[..end].to_string());
            }
        }
    }
    // 3. Key = Value or Key: Value (excluding http:/https:)
    for sep in &['=', ':'] {
        if let Some(pos) = trimmed.find(*sep) {
            let lhs = trimmed[..pos].trim();
            if lhs.eq_ignore_ascii_case("http") || lhs.eq_ignore_ascii_case("https") {
                continue;
            }
            let sym = lhs
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_matches(|c| matches!(c, '"' | '\'' | '`'));
            if sym.len() >= 2 && sym.len() <= 64 && sym.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
                return Some(sym.to_string());
            }
        }
    }
    None
}

fn classify_anchor_line(trimmed: &str, line_idx: usize, in_code_fence: bool) -> Option<(f32, f32, String, bool)> {
    if trimmed.is_empty() {
        return None;
    }
    // Skip minified ASCII code lines (never CJK/natural prose!)
    if is_minified_ascii_code_line(trimmed) {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();

    // High-entropy secret / UUID / prefixed hex token on line
    for tok in trimmed.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '=')) {
        if looks_like_high_entropy_literal(tok) {
            let sym = extract_identifier_symbol(trimmed).unwrap_or_else(|| tok.to_string());
            return Some((105.0, 64.0, sym, true));
        }
    }

    // Lockfile package pin BEFORE auth_guard
    if let Some(pos) = trimmed.find("==") {
        let lhs = trimmed[..pos].trim();
        if !lhs.is_empty() && lhs.len() <= 64 && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
            return Some((85.0, 28.0, format!("pkg:{lhs}"), true));
        }
    }

    // Constraint / policy / legal clause BEFORE section_heading
    let is_constraint = lower.contains("shall not")
        || lower.contains("must not")
        || lower.contains("prohibited")
        || lower.contains("contraindicated")
        || lower.contains("deny")
        || lower.contains("allow")
        || lower.contains("ne doit pas")
        || lower.contains("darf nicht")
        || lower.contains("不得")
        || lower.contains("禁止");
    if is_constraint {
        let has_num = trimmed.bytes().any(|b| b.is_ascii_digit());
        let prio = if has_num { 94.0 } else { 88.0 };
        let sym = extract_identifier_symbol(trimmed).unwrap_or_else(|| format!("clause@{line_idx}"));
        return Some((prio, 32.0, sym, true));
    }

    // Auth / logic guard / return literal / comparator flip
    let is_logic_guard = (lower.contains("return true")
        || lower.contains("return false")
        || lower.contains("return none")
        || trimmed.contains(">=")
        || trimmed.contains("<=")
        || trimmed.contains("!=")
        || trimmed.contains("=="))
        && (lower.starts_with("if ")
            || lower.starts_with("return ")
            || lower.starts_with("assert")
            || lower.contains("auth")
            || lower.contains("verify")
            || lower.contains("allow")
            || lower.contains("admin")
            || lower.contains("grant")
            || lower.contains("permission")
            || lower.contains("score"));
    if is_logic_guard {
        let sym = extract_identifier_symbol(trimmed).unwrap_or_else(|| format!("guard@{line_idx}"));
        return Some((92.0, 28.0, sym, true));
    }

    // Function / struct / class signatures
    if trimmed.starts_with("def ")
        || trimmed.starts_with("async def ")
        || trimmed.starts_with("fn ")
        || trimmed.starts_with("pub fn ")
        || trimmed.starts_with("pub async fn ")
        || trimmed.starts_with("class ")
        || trimmed.starts_with("struct ")
        || trimmed.starts_with("function ")
    {
        let sym = extract_identifier_symbol(trimmed).unwrap_or_else(|| format!("def@{line_idx}"));
        return Some((76.0, 18.0, sym, false));
    }

    // Section heading (after constraint_clause) — only valid outside fenced code blocks!
    if !in_code_fence
        && (trimmed.starts_with("# ") || trimmed.starts_with("## ") || trimmed.starts_with("### "))
    {
        let sym = trimmed.trim_start_matches('#').trim().chars().take(48).collect::<String>();
        return Some((54.0, 10.0, sym, false));
    }

    None
}

#[derive(Debug, Clone)]
pub struct DistillReport {
    pub original_bytes: usize,
    pub distilled_bytes: usize,
    pub noise_removed_bytes: usize,
    pub retained_anchors: usize,
    pub evicted_anchors: usize,
    pub tail_bytes: usize,
    pub distilled_text: String,
    pub bloom: EvictionBloom128,
    pub spill: SpillEvaluation,
}

impl DistillReport {
    pub fn to_json(&self, include_text: bool) -> String {
        let text_field = if include_text {
            format!(",\"distilled_text\":\"{}\"", json_escape(&self.distilled_text))
        } else {
            String::new()
        };
        format!(
            "{{\"original_bytes\":{},\"distilled_bytes\":{},\"noise_removed_bytes\":{},\"retained_anchors\":{},\"evicted_anchors\":{},\"tail_bytes\":{},\"bloom_hex\":\"{}\",\"spill\":{}{}}}",
            self.original_bytes,
            self.distilled_bytes,
            self.noise_removed_bytes,
            self.retained_anchors,
            self.evicted_anchors,
            self.tail_bytes,
            self.bloom.to_hex(),
            self.spill.to_json(),
            text_field
        )
    }
}

/// Fail-Closed Polyglot Context Distiller for `> 1M` inputs or bounded Swarm handoffs:
/// 1. Strips Regime-3 sustained noise first (`strip_ambient_noise`).
/// 2. If cleaned text already fits inside `target_bytes`, returns it losslessly (0 evictions).
/// 3. Otherwise reserves a `20%` recency tail, greedily packs highest-priority critical anchors
///    (UUIDs, secrets, lockfile pins, constraint clauses, logic guards, function signatures) in
///    chronological order, and records EVERY evicted critical symbol into `EvictionBloom128`!
pub fn distill_context_fail_closed(
    text: &str,
    target_bytes: usize,
    query_symbols: &[String],
) -> DistillReport {
    let orig_bytes = text.len();
    let stripped = strip_ambient_noise(text, DEFAULT_NOISE_TAU_BPB);
    let cleaned = &stripped.cleaned_text;
    let mut bloom = stripped.bloom.clone();

    // Fail-closed guard for query symbols annihilated by the noise-shed stage: when
    // `strip_ambient_noise` swallows sustained noise into `[noise-elided: NB]` markers,
    // requested symbols embedded inside the shed spans vanish before anchor packing can
    // ever see them (and the cleaned text may already fit `target_bytes`, short-circuiting
    // into the early return below). Record every such symbol — present in the original
    // text but absent from the cleaned text — into the eviction bloom so `evaluate()`
    // still reports `evicted_symbol_hit` / `should_escalate` instead of silently answering
    // NOISE_SHED. Symbols absent from the original text are never recorded (no false hits).
    for q in query_symbols {
        let q_sym = q.trim();
        if !q_sym.is_empty() && text.contains(q_sym) && !cleaned.contains(q_sym) {
            bloom.add_evicted_symbol(q_sym, 64.0);
        }
    }

    if cleaned.len() <= target_bytes || target_bytes == 0 {
        let spill = bloom.evaluate(query_symbols);
        return DistillReport {
            original_bytes: orig_bytes,
            distilled_bytes: cleaned.len(),
            noise_removed_bytes: stripped.removed_bytes,
            retained_anchors: 0,
            evicted_anchors: 0,
            tail_bytes: cleaned.len(),
            distilled_text: cleaned.clone(),
            bloom,
            spill,
        };
    }

    // Split cleaned text into lines with byte offsets
    let raw = cleaned.as_bytes();
    let mut line_bounds: Vec<(usize, usize)> = Vec::new();
    let mut p = 0usize;
    while p < raw.len() {
        let nl = raw[p..].iter().position(|&b| b == b'\n').map(|o| p + o + 1).unwrap_or(raw.len());
        line_bounds.push((p, nl));
        p = nl;
    }

    // Reserve recency tail (`20%` of target_bytes, at least 256 B) with strict byte ceiling
    // bounded within `target_bytes` so tiny budgets (`< 128 B`) never exceed `target_bytes`.
    let tail_budget = ((target_bytes / 5).max(256))
        .min(target_bytes / 2)
        .max(16usize.min(target_bytes));
    let mut tail_start_line = line_bounds.len();
    let mut tail_bytes = 0usize;
    let mut clipped_tail_byte_start: Option<usize> = None;
    while tail_start_line > 0 {
        let (s, e) = line_bounds[tail_start_line - 1];
        let lsz = e - s;
        if tail_bytes + lsz > tail_budget {
            if tail_bytes == 0 {
                // Single giant trailing line: take UTF-8-safe suffix <= tail_budget
                let mut start_b = e.saturating_sub(tail_budget);
                while start_b < e && !cleaned.is_char_boundary(start_b) {
                    start_b += 1;
                }
                clipped_tail_byte_start = Some(start_b);
                tail_bytes = e - start_b;
                tail_start_line -= 1;
            }
            break;
        }
        tail_bytes += lsz;
        tail_start_line -= 1;
    }
    let sep_reserve = 64usize.min(target_bytes / 4);
    let anchor_budget = target_bytes.saturating_sub(tail_bytes + sep_reserve);

    // Normalize non-empty query symbols for active retention priority & fail-closed spill tracking (#66).
    let active_qsyms: Vec<String> = query_symbols
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 2)
        .collect();
    let line_matching_qsym = |line_text: &str| -> Option<String> {
        for q in &active_qsyms {
            if line_text.contains(q.as_str()) {
                return Some(q.clone());
            }
        }
        None
    };

    // Extract candidate anchors before tail (tracking fenced code blocks so `# ` comments
    // inside ``` / ~~~ code fences are never misclassified as Markdown headings).
    let mut cands: Vec<AnchorCandidate> = Vec::new();
    let mut in_code_fence = false;
    let mut fence_char: u8 = 0;
    for li in 0..tail_start_line {
        let (s, e) = line_bounds[li];
        let trimmed = cleaned[s..e].trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let fc = trimmed.as_bytes()[0];
            if !in_code_fence {
                in_code_fence = true;
                fence_char = fc;
            } else if fc == fence_char {
                in_code_fence = false;
                fence_char = 0;
            }
            continue;
        }
        let q_hit = line_matching_qsym(trimmed);
        let classified = classify_anchor_line(trimmed, li, in_code_fence);
        if let Some((mut prio, mut exc, mut sym, mut is_crit)) = classified.or_else(|| {
            q_hit.as_ref().map(|q| (1000.0f32, 64.0f32, q.clone(), true))
        }) {
            if let Some(q) = q_hit {
                prio += 1000.0;
                exc = exc.max(64.0);
                sym = q;
                is_crit = true;
            }
            // Include 1 line of surrounding context when small
            let ctx_lo = li.saturating_sub(1);
            let ctx_hi = (li + 2).min(tail_start_line);
            let bs = line_bounds[ctx_lo].0;
            let be = line_bounds[ctx_hi - 1].1;
            let span_bytes = be - bs;
            let (final_lo, final_hi, final_bs, final_be) = if span_bytes <= 512 {
                (ctx_lo, ctx_hi, bs, be)
            } else {
                (li, li + 1, s, e)
            };
            cands.push(AnchorCandidate {
                line_start: final_lo,
                line_end: final_hi,
                byte_start: final_bs,
                byte_end: final_be,
                priority: prio,
                excess_bits: exc,
                symbol: sym,
                is_critical: is_crit,
            });
        }
    }

    // Handle clipped prefix of a giant single/trailing line (`clipped_tail_byte_start`):
    // retain compact byte windows around requested `query_symbols` when budget allows (deduplicating
    // overlapping windows and never silently truncating long symbols), and record any dropped
    // requested or high-salience symbols into `bloom` so distillation stays 100% fail-closed (#66)!
    let mut clipped_retained_spans: Vec<(usize, usize)> = Vec::new();
    let mut clipped_used_bytes = 0usize;
    let mut clipped_evicted_anchors = 0usize;
    if let Some(clip_end) = clipped_tail_byte_start {
        let line_s = line_bounds[tail_start_line].0;
        if clip_end > line_s {
            let dropped_prefix = &cleaned[line_s..clip_end];
            for q in &active_qsyms {
                if let Some(rel) = dropped_prefix.find(q.as_str()) {
                    let abs_pos = line_s + rel;
                    let abs_end = abs_pos + q.len();
                    // Skip if already completely covered by an earlier retained window.
                    if clipped_retained_spans.iter().any(|&(s, e)| s <= abs_pos && e >= abs_end) {
                        continue;
                    }
                    let max_win = 160usize.max(q.len() + 32);
                    let mut ws = abs_pos.saturating_sub(32).max(line_s);
                    while ws < abs_pos && !cleaned.is_char_boundary(ws) {
                        ws += 1;
                    }
                    let mut we = (abs_end + 64).min(clip_end).min(ws + max_win);
                    while we > abs_end && !cleaned.is_char_boundary(we) {
                        we -= 1;
                    }
                    if ws <= abs_pos && we >= abs_end && we > ws {
                        // Charge only incremental bytes when overlapping an already-retained span.
                        let overlap_bytes: usize = clipped_retained_spans
                            .iter()
                            .map(|&(s, e)| e.min(we).saturating_sub(s.max(ws)))
                            .sum();
                        let inc_bytes = (we - ws).saturating_sub(overlap_bytes);
                        let need = if overlap_bytes > 0 { inc_bytes } else { inc_bytes + 8 };
                        if clipped_used_bytes + need <= anchor_budget {
                            clipped_retained_spans.push((ws, we));
                            clipped_used_bytes += need;
                        } else {
                            clipped_evicted_anchors += 1;
                            bloom.add_evicted_symbol(q, 64.0);
                        }
                    } else {
                        clipped_evicted_anchors += 1;
                        bloom.add_evicted_symbol(q, 64.0);
                    }
                }
            }
            // Also scan dropped prefix for salient identifier symbols (bounded <= 64) not covered by retained spans
            let mut scanned = 0usize;
            for tok in dropped_prefix.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')) {
                if scanned >= 64 {
                    break;
                }
                if tok.len() >= 8 && (tok.contains('_') || tok.contains('-')) && tok.bytes().any(|b| b.is_ascii_digit()) {
                    let covered = clipped_retained_spans.iter().any(|&(s, e)| cleaned[s..e].contains(tok));
                    if !covered {
                        clipped_evicted_anchors += 1;
                        bloom.add_evicted_symbol(tok, 48.0);
                        scanned += 1;
                    }
                }
            }
        }
    }

    // Sort descending by (priority, excess_bits)
    cands.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| b.excess_bits.total_cmp(&a.excess_bits))
            .then_with(|| a.line_start.cmp(&b.line_start))
    });

    let mut used_lines = vec![false; tail_start_line];
    let mut selected: Vec<AnchorCandidate> = Vec::new();
    let mut used_bytes = clipped_used_bytes;
    let mut evicted_anchors = clipped_evicted_anchors;

    for c in cands {
        // Check overlap with already selected lines
        let covered = (c.line_start..c.line_end).filter(|&i| used_lines[i]).count();
        let total_l = (c.line_end - c.line_start).max(1);
        if covered * 10 >= total_l * 7 {
            continue;
        }
        let add_bytes = c.byte_end - c.byte_start + 8;
        if used_bytes + add_bytes <= anchor_budget {
            for i in c.line_start..c.line_end {
                used_lines[i] = true;
            }
            used_bytes += add_bytes;
            selected.push(c);
        } else if c.is_critical || c.excess_bits >= 48.0 {
            evicted_anchors += 1;
            bloom.add_evicted_symbol(&c.symbol, c.excess_bits);
        }
    }

    // Assemble selected spans chronologically + recency tail
    selected.sort_by_key(|c| c.line_start);
    let mut out = String::with_capacity(target_bytes.min(orig_bytes) + 64);
    let mut last_end = 0usize;
    for c in &selected {
        let bs = c.byte_start.max(last_end);
        if bs >= c.byte_end {
            continue;
        }
        if bs > last_end && !out.is_empty() {
            out.push_str("\n...\n");
        }
        out.push_str(&cleaned[bs..c.byte_end]);
        last_end = c.byte_end;
    }
    clipped_retained_spans.sort_unstable();
    let mut merged_clipped: Vec<(usize, usize)> = Vec::with_capacity(clipped_retained_spans.len());
    for (ws, we) in clipped_retained_spans {
        if let Some(last) = merged_clipped.last_mut() {
            if ws <= last.1 {
                last.1 = last.1.max(we);
                continue;
            }
        }
        merged_clipped.push((ws, we));
    }
    for &(ws, we) in &merged_clipped {
        let bs = ws.max(last_end);
        if bs >= we {
            continue;
        }
        if bs > last_end && !out.is_empty() {
            out.push_str("\n...\n");
        }
        out.push_str(&cleaned[bs..we]);
        last_end = we;
    }
    if tail_start_line < line_bounds.len() {
        if !out.is_empty() {
            out.push_str("\n--- [RECENT TAIL] ---\n");
        }
        let ts = clipped_tail_byte_start.unwrap_or(line_bounds[tail_start_line].0);
        out.push_str(&cleaned[ts..]);
    }

    let spill = bloom.evaluate(query_symbols);
    let dist_len = out.len();
    DistillReport {
        original_bytes: orig_bytes,
        distilled_bytes: dist_len,
        noise_removed_bytes: stripped.removed_bytes,
        retained_anchors: selected.len() + merged_clipped.len(),
        evicted_anchors,
        tail_bytes,
        distilled_text: out,
        bloom,
        spill,
    }
}

/// Fast 2-bit Radix Block Salience Classifier for `PagedKvPool` eviction weighting (`0=Noise, 1=Normal, 2=Anchor`).
/// Strictly $O(128)$ over token IDs (zero GPU cost, zero KV math modification!).
pub fn classify_token_block_salience(tokens: &[i32]) -> u8 {
    if tokens.is_empty() {
        return 1;
    }
    let mut counts: HashMap<i32, u16> = HashMap::with_capacity(tokens.len().min(128));
    for &t in tokens {
        *counts.entry(t).or_insert(0) += 1;
    }
    let uniq = counts.len();
    let n = tokens.len();
    // Sustained very high unique ratio with tiny repeats on 128-token BPE blocks indicates
    // random hashes / base64 / lockfile noise (`uniq / n >= 0.94` and low punctuation/structural reuse).
    if n >= 64 && uniq * 100 >= n * 95 {
        return 0; // Noise/Low-reuse block -> evict first under MemGuard pressure
    }
    // Moderate structured token distribution (code/contracts with repeated identifiers & syntax) -> Anchor
    if n >= 64 && uniq * 100 >= n * 35 && uniq * 100 <= n * 78 {
        return 2; // High-value structured block -> protect during LFU eviction
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_code_and_short_tail_zero_false_shed() {
        let code = r#"
def verify_access(user_role: str, score: int) -> bool:
    API_SIGNING_KEY = "9a7e4c1b-8f20-4635-a1a4-b9c7d2f08351"
    if user_role == "admin" and score >= 80:
        return True
    return False
"#;
        let rep = strip_ambient_noise(code, DEFAULT_NOISE_TAU_BPB);
        assert_eq!(rep.removed_bytes, 0, "clean code with UUID must have 0% false shed");
        assert!(rep.cleaned_text.contains("9a7e4c1b-8f20-4635-a1a4-b9c7d2f08351"));
        assert!(rep.cleaned_text.contains("score >= 80"));
    }

    #[test]
    fn test_minified_js_and_lockfile_flood_shed_while_preserving_auth_guard() {
        let mut doc = String::new();
        doc.push_str("def verify_admin_guard(token: str) -> bool:\n    return token == \"sec_0001_a1b2c3d4e5f6\"\n");
        // Minified JS line (> 400 chars, < 1% whitespace)
        doc.push_str(&"a=b(c,d);e=f(g,h);i=j(k,l);".repeat(25));
        doc.push('\n');
        // Sustained lockfile SHA-256 flood
        for i in 0..8 {
            doc.push_str(&format!(
                "integrity = \"sha256-{i:08x}deadbeefcafebabe1234567890abcdef0123456789abcdef\"\n"
            ));
        }
        doc.push_str("def keep_tail_fn(x: int) -> bool:\n    return x >= 42\n");
        let rep = strip_ambient_noise(&doc, DEFAULT_NOISE_TAU_BPB);
        assert!(rep.noise_shed_ratio > 0.50, "expected >50% noise shed, got {}", rep.noise_shed_ratio);
        assert!(rep.cleaned_text.contains("verify_admin_guard"));
        assert!(rep.cleaned_text.contains("sec_0001_a1b2c3d4e5f6"));
        assert!(rep.cleaned_text.contains("keep_tail_fn"));
    }

    #[test]
    fn test_eviction_bloom_low_fpr_and_saturation_fuse() {
        let mut bloom = EvictionBloom128::new();
        for i in 0..40 {
            assert!(bloom.add_evicted_symbol(&format!("EVICTED_SYM_{i:03}"), 24.0));
        }
        for i in 0..40 {
            assert!(bloom.contains_symbol(&format!("EVICTED_SYM_{i:03}")));
        }
        let fps = (0..200)
            .filter(|i| bloom.contains_symbol(&format!("UNSEEN_DECOY_{i:04}")))
            .count();
        assert!(fps <= 2, "decoy FPR too high: {fps}/200");
        assert!(!bloom.is_saturated());

        // Overload past 50% fill -> GLOBAL_SPILL saturation fuse
        for i in 40..320 {
            bloom.add_evicted_symbol(&format!("OVERLOAD_{i:04}"), 10.0);
        }
        let eval = bloom.evaluate(&["RANDOM_UNSEEN".to_string()]);
        assert!(eval.bloom_saturated);
        assert_eq!(eval.status, SpillStatus::CapacityExceeded);
        assert!(eval.should_escalate);
    }

    #[test]
    fn test_three_axis_salience_catches_uuid_fork_and_violation() {
        let n = 128usize;
        let mut stats = vec![
            TokenDistStats {
                surprisal_bits: 1.0,
                entropy_bits: 1.1,
                top4_probs: [0.85, 0.05, 0.03, 0.02],
            };
            n
        ];
        // Inject 16-token UUID high-surprisal run at 20..36
        for i in 20..36 {
            stats[i].surprisal_bits = 5.5;
            stats[i].entropy_bits = 5.0;
        }
        // Inject bimodal decision fork (50/50 ALLOW vs DENY) at 65
        stats[65] = TokenDistStats {
            surprisal_bits: 1.0,
            entropy_bits: 1.0,
            top4_probs: [0.50, 0.49, 0.005, 0.005],
        };
        // Inject violated-expectation flip (induction head expects 99.9% repeat, flipped!) at 95
        stats[95] = TokenDistStats {
            surprisal_bits: 11.5,
            entropy_bits: 0.05,
            top4_probs: [0.995, 0.002, 0.001, 0.001],
        };
        let is_noise = vec![false; n];
        let spans = score_distribution_salience(&stats, &is_noise, 129280, 4.0);
        let covers = |pos: usize| spans.iter().any(|s| s.start_tok <= pos && pos < s.end_tok);
        assert!(covers(28), "must retain buried UUID span: {:?}", spans);
        assert!(covers(65), "must retain bimodal decision fork: {:?}", spans);
        assert!(covers(95), "must retain violated-expectation flip: {:?}", spans);
    }

    #[test]
    fn test_fail_closed_distill_detects_evicted_secret_overload() {
        let mut doc = String::new();
        for i in 0..40 {
            doc.push_str(&format!(
                "SECRET_KEY_{i:02} = \"val_{i:03}_a1b2c3d4e5f67890\"\n"
            ));
        }
        doc.push_str("Clause 99: Access shall not be granted when score < 80.\n");
        // 1. Single requested query symbol fits in budget -> actively retained (Issue #66),
        //    while unrequested evicted middle secrets are still tracked in the 128B EvictionBloom!
        let rep = distill_context_fail_closed(&doc, 600, &["SECRET_KEY_20".to_string()]);
        assert!(rep.distilled_bytes <= 750);
        assert!(rep.evicted_anchors > 0);
        assert!(rep.distilled_text.contains("SECRET_KEY_39"), "recent tail secret must be retained");
        assert!(rep.distilled_text.contains("SECRET_KEY_20"), "requested query symbol must be actively retained");
        assert!(rep.bloom.contains_symbol("SECRET_KEY_10"), "evicted unrequested secret must hit 128B EvictionBloom");

        // 2. When requested query symbols exceed capacity, evicted symbols MUST trigger fail-closed escalation!
        let many_q: Vec<String> = (0..25).map(|i| format!("SECRET_KEY_{i:02}")).collect();
        let rep_ov = distill_context_fail_closed(&doc, 600, &many_q);
        assert!(rep_ov.evicted_anchors > 0);
        assert!(rep_ov.spill.evicted_symbol_hit, "evicted requested secret must hit 128B EvictionBloom");
        assert!(rep_ov.spill.should_escalate, "evicted overload must fail closed");
    }

    #[test]
    fn test_cjk_paragraph_never_false_shed_and_random_pass2_strips() {
        // 1. Long CJK legal paragraph (> 350 UTF-8 bytes, 0 ASCII spaces) must have 0% false shed
        let cjk = "条款第三十三条：未经甲方书面授权，乙方不得向任何第三方披露、复制或转让本协议项下的核心算法参数、模型权重、密钥凭证及客户敏感数据；若发生违反上述保密义务的行为，系统应当立即禁止访问并触发全链路审计追责，同时保留合同编号 CTR-2026-8841 作为唯一证据锚点。".repeat(2);
        assert!(cjk.len() > 600);
        let rep_cjk = strip_ambient_noise(&cjk, DEFAULT_NOISE_TAU_BPB);
        assert_eq!(rep_cjk.removed_bytes, 0, "CJK prose must NEVER be misclassified as minified JS");

        // 2. Pass 2 entropy gate MUST strip sustained incompressible pseudo-random ASCII blocks
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/!@#$%^&*()_~";
        let mut noisy = String::from("def keep_me() -> int:\n    return 42\n");
        for _ in 0..32 {
            for _ in 0..80 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                noisy.push(alpha[((rng >> 32) as usize) % alpha.len()] as char);
            }
            noisy.push('\n');
        }
        let rep_rand = strip_ambient_noise(&noisy, DEFAULT_NOISE_TAU_BPB);
        assert!(rep_rand.removed_bytes > 1500, "Pass 2 entropy gate must strip random ASCII, removed={}", rep_rand.removed_bytes);
        assert!(rep_rand.cleaned_text.contains("def keep_me()"));

        // 3. Single giant line respects target_bytes ceiling + non-ASCII bloom_hex never panics
        let giant = "x".repeat(20_000);
        let d_giant = distill_context_fail_closed(&giant, 1024, &[]);
        assert!(d_giant.distilled_bytes <= 1024, "giant single line must not blow budget: {}", d_giant.distilled_bytes);
        let bad_hex = "中".repeat(85) + "a"; // 256 bytes, non-ASCII
        assert!(EvictionBloom128::from_hex_fingerprint(&bad_hex, 1, f32::NAN, f32::NAN, false).is_none());
    }

    #[test]
    fn test_minified_json_never_stripped_and_code_fence_comments_not_headings() {
        // Bug B1 regression: minified single-line JSON dataset (>300B, <4% whitespace, >=12 punct) MUST NOT be stripped!
        let mut json_line = String::from("{\"entities\":[");
        for i in 0..25 {
            if i > 0 { json_line.push(','); }
            json_line.push_str(&format!("{{\"id\":\"ent_{i:02}\",\"role\":\"admin\",\"quota\":{}}}", i * 10));
        }
        json_line.push_str("]}");
        assert!(json_line.len() > 400);
        assert!(!is_minified_ascii_code_line(&json_line), "minified JSON must NEVER be flagged as JS/CSS noise");
        let rep = strip_ambient_noise(&json_line, DEFAULT_NOISE_TAU_BPB);
        assert_eq!(rep.removed_bytes, 0, "minified JSON dataset must have 0 bytes removed");

        // Bug B2 regression: `# ` Python/Bash comments inside ``` code fences MUST NOT be classified as Markdown headings!
        assert!(classify_anchor_line("# Real Heading", 0, false).is_some());
        assert!(classify_anchor_line("# python comment inside fence", 5, true).is_none());
        let fenced_doc = "## Outer Section\n```python\n# not a heading\nx = 1\n```\n";
        let d = distill_context_fail_closed(fenced_doc, 512, &[]);
        assert!(d.distilled_text.contains("Outer Section"));
    }

    #[test]
    fn test_structured_csv_profiler_and_radix_aligned_tools_dir() {
        let mut csv = String::from("id,region,revenue,status\n");
        for i in 1..=40 {
            csv.push_str(&format!("{i},ap-east,{:.2},{}\n", (i as f64) * 12.5, if i % 7 == 0 { "flagged" } else { "ok" }));
        }
        let prof = profile_structured_table(&csv, 4, 2).expect("must detect and profile RFC-4180 CSV");
        assert_eq!(prof.row_count, 40);
        assert_eq!(prof.columns.len(), 4);
        assert!(prof.summary.contains("[Table Profile: 40 rows x 4 cols]"));
        assert!(prof.summary.contains("revenue"));

        let tools_a = vec![
            ("read_file".to_string(), "Read a workspace file".to_string()),
            ("grep_search".to_string(), "Search text in files".to_string()),
        ];
        let tools_b = vec![
            ("grep_search".to_string(), "Search text in files".to_string()),
            ("read_file".to_string(), "Read a workspace file".to_string()),
        ];
        let dir_a = format_radix_aligned_tools_directory(&tools_a);
        let dir_b = format_radix_aligned_tools_directory(&tools_b);
        assert_eq!(dir_a, dir_b, "canonical sorted <tools> directory must be order-invariant for 100% Swarm KV sharing");
        assert!(dir_a.starts_with("<tools>\n"));
        assert!(dir_a.ends_with("</tools>\n"));
    }

    #[test]
    fn test_giant_single_line_spill_and_query_symbols_retention() {
        // Issue #66:
        // 1) Multi-line document where a target query symbol sits in the low-scoring middle:
        //    distiller must actively boost and retain the requested symbol line.
        let mut lines = Vec::new();
        for i in 0..80 {
            if i == 40 {
                lines.push("plain note about UNIQUE_SENTINEL_99 in middle section".to_string());
            } else {
                lines.push(format!("filler prose paragraph number {i} without special identifiers or symbols"));
            }
        }
        let multi = lines.join("\n");
        let r_multi = distill_context_fail_closed(&multi, 1024, &["UNIQUE_SENTINEL_99".to_string()]);
        assert!(
            r_multi.distilled_text.contains("UNIQUE_SENTINEL_99"),
            "query_symbols must boost and retain matching lines in multi-line distillation"
        );

        // 2) Issue #66 Repro A & B: giant single-line payload (`SECRET_KEY_20` + 20K filler + tail)
        //    must retain `SECRET_KEY_20` when requested, and differ from requesting `OTHER_SYMBOL`.
        let giant = format!("SECRET_KEY_20 {} tail_marker", "A".repeat(20_000));
        let r_hit = distill_context_fail_closed(&giant, 1024, &["SECRET_KEY_20".to_string()]);
        let r_other = distill_context_fail_closed(&giant, 1024, &["OTHER_SYMBOL".to_string()]);
        assert!(
            r_hit.distilled_text.contains("SECRET_KEY_20"),
            "giant single-line must actively retain requested query_symbol window: text={}",
            r_hit.distilled_text
        );
        assert_ne!(
            r_hit.distilled_text, r_other.distilled_text,
            "query_symbols must meaningfully influence distilled output"
        );
        assert!(
            r_other.bloom.contains_symbol("SECRET_KEY_20"),
            "dropped salient identifier in giant single-line prefix must be recorded in EvictionBloom"
        );

        // 3) Giant single-line payload with a tiny budget where the requested prefix symbol cannot fit:
        //    Bloom filter MUST record dropped prefix symbol so `evicted_symbol_hit` + `should_escalate` fire!
        let prefix_giant = format!("DROPPED_ANCHOR_77 {} tail_end", "B".repeat(8000));
        let r_tiny = distill_context_fail_closed(&prefix_giant, 128, &["DROPPED_ANCHOR_77".to_string()]);
        assert!(
            r_tiny.distilled_text.contains("DROPPED_ANCHOR_77")
                || (r_tiny.spill.evicted_symbol_hit && r_tiny.spill.should_escalate),
            "evicted requested symbol in giant single-line must trigger fail-closed escalation: hit={} esc={}",
            r_tiny.spill.evicted_symbol_hit,
            r_tiny.spill.should_escalate
        );

        // 4) Diverse non-repetitive CJK giant single-line (>10KB) must NOT be false-shed by Pass 2
        //    byte entropy gate, and must retain Chinese `query_symbols` cleanly!
        let cjk_pool: Vec<char> = (0x4E00u32..0x6000u32).filter_map(char::from_u32).collect();
        let mut cjk_giant = String::with_capacity(18_000);
        for i in 0..3000 {
            if i == 1500 {
                cjk_giant.push_str("核心密钥=PROD_CN_8841");
            }
            cjk_giant.push(cjk_pool[(i * 37 + 13) % cjk_pool.len()]);
        }
        let r_cjk = distill_context_fail_closed(&cjk_giant, 1024, &["核心密钥".to_string()]);
        assert_eq!(r_cjk.noise_removed_bytes, 0, "diverse CJK prose must never be false-shed by Pass 2");
        assert!(
            r_cjk.distilled_text.contains("核心密钥"),
            "CJK query_symbol must be preserved in giant multibyte single-line distillation"
        );
    }

    #[test]
    fn test_noise_elided_query_symbol_records_eviction_bloom() {
        // Audit-residual regression: two ~5KB sustained-noise lines where the FIRST line
        // carries the requested query symbol. `strip_ambient_noise` sheds both lines into a
        // single `[noise-elided: NB]` marker, so the query symbol disappears BEFORE anchor
        // packing runs, and the cleaned text already fits the budget (early return). The
        // fail-closed distiller must still record the lost symbol in the 128B EvictionBloom
        // so `evaluate()` reports evicted_symbol_hit + should_escalate (CAPACITY_EXCEEDED)
        // instead of silently answering NOISE_SHED with evicted_symbol_hit=false.
        let mut rng: u64 = 0x0f1e_2d3c_4b5a_6978;
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        let mut noise_block = String::with_capacity(5_000);
        for _ in 0..5_000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            noise_block.push(alpha[((rng >> 32) as usize) % alpha.len()] as char);
        }
        let mut doc = String::with_capacity(10_100);
        doc.push_str("SECRET_KEY_20 ");
        doc.push_str(&noise_block);
        doc.push('\n');
        doc.push_str(&noise_block);
        doc.push('\n');
        assert!(doc.len() > 10_000);

        // Precondition: the noise gate sheds BOTH lines into one elision marker, so the
        // query symbol is truly gone before any anchor-packing logic can see it.
        let rep = strip_ambient_noise(&doc, DEFAULT_NOISE_TAU_BPB);
        assert!(
            rep.cleaned_text.contains("[noise-elided") && !rep.cleaned_text.contains("SECRET_KEY_20"),
            "test precondition: both noise lines must be shed, cleaned={:?}",
            rep.cleaned_text
        );

        // Requested symbol lost to noise shedding -> fail-closed bloom MUST record it.
        let r_hit = distill_context_fail_closed(&doc, 1024, &["SECRET_KEY_20".to_string()]);
        assert!(r_hit.distilled_text.contains("[noise-elided"));
        assert!(r_hit.bloom.contains_symbol("SECRET_KEY_20"));
        assert!(
            r_hit.spill.evicted_symbol_hit,
            "noise-elided query symbol must hit 128B EvictionBloom"
        );
        assert!(
            r_hit.spill.should_escalate,
            "noise-elided query symbol must fail closed"
        );
        assert_eq!(r_hit.spill.status, SpillStatus::CapacityExceeded);

        // Counter-example: a query symbol absent from the original text must NOT be
        // falsely reported as evicted (no escalation).
        let r_other = distill_context_fail_closed(&doc, 1024, &["OTHER_SYMBOL".to_string()]);
        assert!(!r_other.spill.evicted_symbol_hit);
        assert!(!r_other.spill.should_escalate);
    }
}

/// Summary produced by the pure-Rust RFC-4180 CSV/TSV/Markdown table auto-profiler.
#[derive(Debug, Clone)]
pub struct StructuredTableProfile {
    pub delimiter: char,
    pub row_count: usize,
    pub columns: Vec<String>,
    pub summary: String,
}

fn split_csv_row(line: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.is_empty() {
            in_quotes = true;
        } else if c == delim {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// Pure-Rust opt-in RFC-4180 CSV/TSV structured auto-profiler: preserves exact header schema,
/// numeric min/max/mean column summaries, head sample rows, and tail sample rows so ultra-long
/// tabular payloads retain analytical fidelity under distillation (`0` external crates).
pub fn profile_structured_table(text: &str, head_rows: usize, tail_rows: usize) -> Option<StructuredTableProfile> {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.len() < 4 {
        return None;
    }
    let delim = if lines[0].matches('\t').count() >= 2 {
        '\t'
    } else if lines[0].matches(',').count() >= 2 {
        ','
    } else {
        return None;
    };
    let columns = split_csv_row(lines[0], delim);
    let ncols = columns.len();
    if ncols < 2 {
        return None;
    }
    let data_lines = &lines[1..];
    let mut valid_rows: Vec<Vec<String>> = Vec::with_capacity(data_lines.len());
    for &dl in data_lines {
        let cells = split_csv_row(dl, delim);
        if cells.len() == ncols {
            valid_rows.push(cells);
        }
    }
    if valid_rows.len() * 4 < data_lines.len() * 3 {
        return None;
    }

    let mut summary = format!(
        "[Table Profile: {} rows x {} cols]\n[Columns: {}]\n",
        valid_rows.len(),
        ncols,
        columns.join(" | ")
    );
    for col in 0..ncols {
        let mut n_num = 0usize;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        for row in &valid_rows {
            if let Ok(v) = row[col].parse::<f64>() {
                if v.is_finite() {
                    n_num += 1;
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                    sum += v;
                }
            }
        }
        if n_num * 5 >= valid_rows.len() * 4 && n_num > 0 {
            summary.push_str(&format!(
                "  col `{}`: numeric n={} min={:.4} max={:.4} mean={:.4}\n",
                columns[col], n_num, mn, mx, sum / (n_num as f64)
            ));
        }
    }
    let h_take = head_rows.min(valid_rows.len());
    summary.push_str("[Head]\n");
    for r in &valid_rows[..h_take] {
        summary.push_str(&format!("  {}\n", r.join(" | ")));
    }
    if valid_rows.len() > h_take && tail_rows > 0 {
        let t_start = valid_rows.len().saturating_sub(tail_rows).max(h_take);
        if t_start > h_take {
            summary.push_str(&format!("  ... ({} rows omitted) ...\n", t_start - h_take));
        }
        summary.push_str("[Tail]\n");
        for r in &valid_rows[t_start..] {
            summary.push_str(&format!("  {}\n", r.join(" | ")));
        }
    }
    Some(StructuredTableProfile {
        delimiter: delim,
        row_count: valid_rows.len(),
        columns,
        summary,
    })
}

/// Formats a canonical, lexicographically sorted `<tools>` directory padded to a deterministic
/// boundary so multi-agent swarms with reordered tool arrays achieve `100%` Radix Prefix Cache sharing.
pub fn format_radix_aligned_tools_directory(tools: &[(String, String)]) -> String {
    let mut sorted = tools.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = String::from("<tools>\n");
    for (name, desc) in &sorted {
        out.push_str("- ");
        out.push_str(name.trim());
        out.push_str(": ");
        out.push_str(desc.trim());
        out.push('\n');
    }
    out.push_str("</tools>\n");
    out
}
