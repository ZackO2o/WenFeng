//! Dedicated Continuous-Batching GPU Coordinator Thread for `wenfeng serve --cluster`.
//! - Owns each active request's `SlotLease` so a slot ID is NEVER reused while GPU kernels run!
//! - Interleaves chunked SP4/TP4 prefill (with 0-ULP 40-layer SWA-128 + CSA2 Prefix KV Caching!)
//! and multi-slot batched decode (`B = 1..max_concurrency`) over our 4-Node CX-7 Ring4 engine.
//! - Dynamically reserves & syncs KV pages on decode growth, enforces `ThinkingGuard` anti-overthink,
//! and reclaims slots + wakes queued client waiters within `< 10 ms` on client TCP abort!

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{GuardTrigger, TOKEN_EOS};
use wenfeng_model::plugins::{LoadedGlpBundle, LoadedLoraBundle};
use wenfeng_model::resident::{PagedKvPool, PrefixMatch, INLINE_SWA_SNAP_SLOT, NUM_KV_SOURCES, PREFIX_BLOCK_TOKENS};
use wenfeng_model::resident_engine::{
    NllEvalResult, ResidentClusterEngine, SlotSampleCfg, DSPARK_BLOCK_SIZE, LM_HEAD_ALL, LM_HEAD_LAST_ONLY,
    LM_HEAD_SKIP, LM_HEAD_SLOT_ENDS,
};
use wenfeng_model::HIDDEN_SIZE;

use crate::grammar::{JsonGrammarFsm, JsonVocabTable};
use crate::scheduler::{PluginBinding, ServerMetrics, SlotLease};
use crate::swarm_ctrl::RequestPriority;
use crate::tokenizer::BpeTokenizer;
use crate::vision::PreparedImage;

const SHIELD_FLAG_OPEN: u16 = 1 << 0;
const SHIELD_FLAG_CLOSE: u16 = 1 << 1;
const SHIELD_FLAG_LBRACE: u16 = 1 << 2;
const SHIELD_FLAG_RBRACE: u16 = 1 << 3;
const SHIELD_FLAG_SVG_OPEN: u16 = 1 << 4;
const SHIELD_FLAG_SVG_CLOSE: u16 = 1 << 5;
const SHIELD_FLAG_ENDS_LT: u16 = 1 << 6;
const SHIELD_FLAG_ENDS_LT_SLASH: u16 = 1 << 7;
const SHIELD_FLAG_STARTS_SVG: u16 = 1 << 8;
const SHIELD_FLAG_STARTS_SLASH_SVG: u16 = 1 << 9;

/// O(1) Vocab Flag Table for Syntax-Exact DSML/JSON/SVG Auto-Shield (`alpha = 0.0` inside tool calls,
/// JSON spans, and `<svg>...</svg>` XML payloads so uncensored GLP preserves 100% lossless syntax).
/// Built once from `BpeTokenizer` (~256 KiB L2 resident); 0 allocations & < 50 ns/token on hot decode path!
pub struct GlpShieldVocab {
    flags: Vec<u16>,
}

impl GlpShieldVocab {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let n = tok.vocab_size();
        let mut flags = vec![0u16; n];
        for id in 0..n {
            let bytes = tok.decode_token_bytes_slice(id as i32);
            if bytes.is_empty() {
                continue;
            }
            let s = String::from_utf8_lossy(bytes);
            let low = s.to_ascii_lowercase();
            let mut f = 0u16;
            if s.contains("DSML")
                || s.contains("<tool_call")
                || s.contains("tool▁calls▁begin")
                || s.contains("<dsml:")
            {
                // Only treat OUTER closing wrapper tags (`calls>`, `function_calls>`, `tool_calls_end`,
                // `</tool_call>`) as closing the GLP DSML shield — NEVER drop the shield mid-call on
                // inner `</｜DSML｜parameter>` or `</｜DSML｜invoke>` tags!
                if s.contains("tool▁calls▁end")
                    || s.contains("</tool_call")
                    || ((s.contains("</") || s.contains("end｜"))
                        && (s.contains("calls") || s.contains("function_calls")))
                {
                    f |= SHIELD_FLAG_CLOSE;
                } else if !s.contains("</") {
                    f |= SHIELD_FLAG_OPEN;
                }
            }
            if s.contains("</tool_call") || s.contains("tool▁calls▁end")
                || (s.contains("</dsml:") && (s.contains("calls") || s.contains("function_calls")))
            {
                f |= SHIELD_FLAG_CLOSE;
            }
            if s.contains('{') {
                f |= SHIELD_FLAG_LBRACE;
            }
            if s.contains('}') {
                f |= SHIELD_FLAG_RBRACE;
            }
            if low.contains("<svg") {
                f |= SHIELD_FLAG_SVG_OPEN;
            }
            if low.contains("</svg") {
                f |= SHIELD_FLAG_SVG_CLOSE;
            }
            if low.ends_with("</") {
                f |= SHIELD_FLAG_ENDS_LT_SLASH;
            } else if low.ends_with('<') {
                f |= SHIELD_FLAG_ENDS_LT;
            }
            if low.starts_with("svg") {
                f |= SHIELD_FLAG_STARTS_SVG;
            } else if low.starts_with("/svg") {
                f |= SHIELD_FLAG_STARTS_SLASH_SVG;
            }
            flags[id] = f;
        }
        Self { flags }
    }

    #[inline]
    fn flags_for(&self, tok: i32) -> u16 {
        if tok >= 0 && (tok as usize) < self.flags.len() {
            self.flags[tok as usize]
        } else {
            0
        }
    }
}

const ENGRAM_PAD_TOK: i32 = 2;
const ENGRAM_IMAGE_TOK: i32 = 129_264;

#[inline]
fn vision_engram_mask_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WENFENG_VISION_ENGRAM_MASK").as_deref() != Ok("0"))
}

/// Official DeepSeek-V4.1-Flash `NgramHashState` lookback rule (#85): stops n-gram lookback at
/// start-of-sequence or any image token (`ENGRAM_IMAGE_TOK = 129264`), filling that shift and all
/// further shifts with `ENGRAM_PAD_TOK` (`2`) so n-grams never span an image token.
#[inline]
pub(crate) fn build_engram_toks4<F: Fn(isize) -> Option<i32>>(
    cur_pos: isize,
    mask_images: bool,
    fetch: F,
) -> [i32; 4] {
    let mut out = [ENGRAM_PAD_TOK; 4];
    for shift in 0..4usize {
        let p = cur_pos - shift as isize;
        if p < 0 {
            break;
        }
        match fetch(p) {
            Some(tok) if !(mask_images && tok == ENGRAM_IMAGE_TOK) => {
                out[shift] = tok;
            }
            _ => break,
        }
    }
    out
}
const DEFAULT_PREFILL_CHUNK: usize = 32768;
const INTERACTIVE_PREFILL_CHUNK: usize = 16384;
const INTERACTIVE_DECODE_BURST: usize = 2;
const MAX_SPEC_EXTEND_K: usize = 31; // C=1: CopySAM/PLD/Prediction up to K=31 (verify_len<=32 == kNMaxSpecVerify, 100% SEG_GRAPH); D-Spark stays <= slot_cap!
const MAX_SPEC_MULTI_K: usize = 15; // C>=2: D-Spark (blk=5/7) + 4-Way LFU SpecMem/Corpus -> verify_len <= 16 (B<=5 capped at 7 -> M<=40 BINV=1!)
const MAX_SPEC_MULTI_COPY_K: usize = 31; // C>=2: Confirmed verbatim / OpenAI prediction slots up to K=31 (verify_len<=32 == kNMaxSpecVerify)!
const _: () = assert!(MAX_SPEC_EXTEND_K + 1 <= 32 && MAX_SPEC_MULTI_COPY_K + 1 <= 32);
const SPECMEM_SETS: usize = 1 << 15; // 32,768 sets x 4 ways x 3 orders {5,8,12} = 393,216 entries (~24 MiB RAM, zero C=8/C=32 collision!)
const SPECMEM_MASK: usize = SPECMEM_SETS - 1;
const SPECMEM_TOKS: usize = 12;

#[derive(Clone, Copy, Default)]
struct SpecMemEntry {
    key: u64,
    len: u8,
    hits: u8,
    attempts: u8,
    accepts: u8,
    toks: [i32; SPECMEM_TOKS],
}

/// 0-ULP Lossless Confidence-Gated 4-Way LFU-Protected Set-Associative Multi-Order `{5, 8, 12}` Speculative Memory (`SpecMem`):
/// Learns 5/8/12-gram continuations (up to 12 tokens/entry!) across prompts & decoded outputs in O(1) (< 2 us)
/// with longest-match-first chaining up to K=15 + acceptance confidence gating + atomic persistence across restarts.
/// Lazily allocated only when enabled (0 B RAM when `WENFENG_SPEC_MEM=0`); dead `ways3` table removed (-8 MiB RAM, -25% writes).
struct SpecMem {
    ways5: Vec<[SpecMemEntry; 4]>,
    ways8: Vec<[SpecMemEntry; 4]>,
    ways12: Vec<[SpecMemEntry; 4]>,
    enabled: bool,
    persist_path: Option<String>,
    dirty_writes: u64,
    last_save: Instant,
    save_in_flight: Arc<AtomicBool>,
}

/// dispatch the offloaded SpecMem
/// persistence thread with an injectable spawner. On spawn failure (e.g. OS thread
/// limit reached) the in-flight flag MUST be released — otherwise `save_in_flight`
/// stays pinned true and every future save short-circuits on the `swap(true)` guard
/// in `save_if_dirty`, silently disabling SpecMem persistence for the process
/// lifetime. The spawned body owns the release on its normal-completion and
/// caught-panic paths, so exactly one dispatch path releases the flag (no double
/// release: the spawn-error branch only runs when the body never started).
fn dispatch_specmem_save<F, S>(flag: Arc<AtomicBool>, body: F, spawn: S)
where
    F: FnOnce() + Send + 'static,
    // Explicit io::Result<JoinHandle<()>> instead of the `thread::Result` alias:
    // on the pinned toolchain (1.100.1) the alias resolves unexpectedly here.
    S: FnOnce(F) -> std::io::Result<std::thread::JoinHandle<()>>,
{
    if let Err(e) = spawn(body) {
        eprintln!("[WenFeng SpecMem] specmem-save thread spawn failed: {e}; released save_in_flight so future saves are not permanently blocked");
        flag.store(false, Ordering::Release);
    }
}

impl SpecMem {
    fn load_default(model_dir: &str) -> Self {
        let enabled = std::env::var("WENFENG_SPEC_MEM").as_deref() != Ok("0");
        let persist_path = if enabled && std::env::var("WENFENG_SPEC_MEM_PERSIST").as_deref() == Ok("1") {
            Some(
                std::env::var("WENFENG_SPEC_MEM_PATH")
                    .unwrap_or_else(|_| format!("{}/wenfeng_spec_mem.bin", model_dir.trim_end_matches('/'))),
            )
        } else {
            None
        };
        let mut sm = Self {
            ways5: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            ways8: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            ways12: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            enabled,
            persist_path,
            dirty_writes: 0,
            last_save: Instant::now(),
            save_in_flight: Arc::new(AtomicBool::new(false)),
        };
        if sm.enabled {
            if let Some(ref p) = sm.persist_path.clone() {
                if let Ok(loaded) = sm.load_from_file(p) {
                    if loaded > 0 {
                        eprintln!("[WenFeng Spec] Loaded persistent native SpecMem '{}' ({} entries)", p, loaded);
                    }
                }
            }
        }
        sm
    }

    fn load_from_file(&mut self, path: &str) -> Result<usize, String> {
        let data = std::fs::read(path).map_err(|e| format!("{e}"))?;
        if data.len() < 12 || &data[0..8] != b"WFSPMEM2" {
            return Err("invalid magic".into());
        }
        let n = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        const REC: usize = 16 + SPECMEM_TOKS * 4;
        if 12 + n * REC != data.len() {
            return Err("size mismatch".into());
        }
        let mut loaded = 0usize;
        for i in 0..n {
            let o = 12 + i * REC;
            let ord = data[o];
            let len = data[o + 1].min(SPECMEM_TOKS as u8);
            let hits = data[o + 2];
            let attempts = data[o + 3];
            let accepts = data[o + 4];
            let key = u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap());
            if key == 0 || len == 0 {
                continue;
            }
            let mut toks = [0i32; SPECMEM_TOKS];
            for k in 0..SPECMEM_TOKS {
                let to = o + 16 + k * 4;
                toks[k] = i32::from_le_bytes(data[to..to + 4].try_into().unwrap());
            }
            let ways = match ord {
                5 => &mut self.ways5,
                8 => &mut self.ways8,
                12 => &mut self.ways12,
                _ => continue,
            };
            let set = &mut ways[(key as usize) & SPECMEM_MASK];
            let mut dst = 3usize;
            for w in 0..4 {
                if set[w].key == 0 || set[w].key == key {
                    dst = w;
                    break;
                }
                if set[w].hits < set[dst].hits {
                    dst = w;
                }
            }
            set[dst] = SpecMemEntry { key, len, hits, attempts, accepts, toks };
            loaded += 1;
        }
        Ok(loaded)
    }

    fn save_if_dirty(&mut self) {
        // Throttle & offload persistence off the GPU coordinator thread so NVMe writes NEVER stall incoming requests!
        if !self.enabled
            || self.dirty_writes < 8192
            || self.last_save.elapsed() < Duration::from_secs(60)
            || self.save_in_flight.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(path) = self.persist_path.clone() else {
            self.save_in_flight.store(false, Ordering::Release);
            return;
        };
        let mut entries: Vec<(u8, SpecMemEntry)> = Vec::new();
        for &(ord, ways) in &[(5u8, &self.ways5), (8u8, &self.ways8), (12u8, &self.ways12)] {
            let min_h = if ord >= 8 { 2u8 } else { 3u8 };
            for set in ways.iter() {
                for &e in set.iter() {
                    if e.key != 0 && e.len > 0 && e.hits >= min_h {
                        if e.attempts >= 4 && (e.accepts as u32) * 2 < (e.attempts as u32) {
                            continue;
                        }
                        entries.push((ord, e));
                    }
                }
            }
        }
        self.dirty_writes = 0;
        self.last_save = Instant::now();
        if entries.is_empty() {
            self.save_in_flight.store(false, Ordering::Release);
            return;
        }
        let flag = Arc::clone(&self.save_in_flight);
        // handle spawn failure — `let _ =` used to
        // swallow the Err and leave save_in_flight pinned true forever (every later
        // save short-circuits on the swap(true) guard, silently disabling SpecMem
        // persistence). The spawned closure remains the sole owner of the release on
        // its normal-completion and caught-panic paths, so exactly one path releases
        // the flag per dispatch (no double release).
        dispatch_specmem_save(
            Arc::clone(&flag),
            move || {
                // catch panics so a corrupt entry can neither kill the process
                // (release profile is panic="unwind", but a stuck save_in_flight would silently
                // disable all future SpecMem saves) nor leave save_in_flight pinned true.
                let __r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                const REC: usize = 16 + SPECMEM_TOKS * 4;
                let mut buf = Vec::with_capacity(12 + entries.len() * REC);
                buf.extend_from_slice(b"WFSPMEM2");
                buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
                for (ord, e) in entries {
                    buf.push(ord);
                    buf.push(e.len);
                    buf.push(e.hits);
                    buf.push(e.attempts);
                    buf.push(e.accepts);
                    buf.extend_from_slice(&[0u8; 3]);
                    buf.extend_from_slice(&e.key.to_le_bytes());
                    for &t in &e.toks {
                        buf.extend_from_slice(&t.to_le_bytes());
                    }
                }
                let tmp = format!("{path}.tmp");
                if std::fs::write(&tmp, &buf).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
                flag.store(false, Ordering::Release);
                }));
                if __r.is_err() {
                    eprintln!("[WenFeng SpecMem] RECOVERED panic in specmem-save thread; cache save skipped (save_in_flight released)");
                    flag.store(false, Ordering::Release);
                }
            },
            |body| thread::Builder::new().name("wenfeng-specmem-save".into()).spawn(body),
        );
    }

    #[inline]
    fn hash_slice(alias_salt: u64, s: &[i32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64
            ^ ((s.len() as u64) << 48)
            ^ alias_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h | 1
    }

    #[inline]
    fn insert_into(ways: &mut [[SpecMemEntry; 4]], key: u64, cont: &[i32], sticky_lfu: bool) -> bool {
        if cont.is_empty() {
            return false;
        }
        let take = cont.len().min(SPECMEM_TOKS);
        let set = &mut ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            if set[w].key == key {
                let same = set[w].len as usize >= 1 && set[w].toks[0] == cont[0];
                if same {
                    set[w].hits = set[w].hits.saturating_add(1);
                    set[w].len = take as u8;
                    set[w].toks[..take].copy_from_slice(&cont[..take]);
                } else if sticky_lfu && set[w].hits >= 3 {
                    set[w].hits -= 1;
                } else {
                    set[w].hits = 1;
                    set[w].attempts = 0;
                    set[w].accepts = 0;
                    set[w].len = take as u8;
                    set[w].toks[..take].copy_from_slice(&cont[..take]);
                }
                let promoted = set[w].hits >= 2;
                if w > 0 {
                    set.swap(0, w);
                }
                return promoted;
            }
        }
        let mut vic = 3usize;
        for w in (1..4).rev() {
            if set[w].key == 0 {
                vic = w;
                break;
            }
            if set[w].hits < set[vic].hits {
                vic = w;
            }
        }
        let mut entry = SpecMemEntry { key, len: take as u8, hits: 1, attempts: 0, accepts: 0, toks: [0; SPECMEM_TOKS] };
        entry.toks[..take].copy_from_slice(&cont[..take]);
        set[vic] = entry;
        set.swap(0, vic);
        true
    }

    #[inline]
    fn lookup_in(ways: &[[SpecMemEntry; 4]], key: u64) -> Option<(&[i32], u8)> {
        let set = &ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            let e = &set[w];
            if e.key == key && e.len > 0 {
                // Confidence gate: suppress entries with < 50% acceptance after >= 4 trials
                // (prevents cold/synthetic n-gram collisions from ever degrading D-Spark acceptance!).
                if e.attempts >= 4 && (e.accepts as u32) * 2 < (e.attempts as u32) {
                    return None;
                }
                return Some((&e.toks[..e.len as usize], e.hits));
            }
        }
        None
    }

    fn record_feedback(&mut self, order: u8, key: u64, accepted: bool) {
        if !self.enabled || key == 0 {
            return;
        }
        let ways = match order {
            5 => &mut self.ways5,
            8 => &mut self.ways8,
            12 => &mut self.ways12,
            _ => return,
        };
        let set = &mut ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            if set[w].key == key {
                if set[w].attempts >= 200 {
                    set[w].attempts >>= 1;
                    set[w].accepts >>= 1;
                }
                set[w].attempts = set[w].attempts.saturating_add(1);
                if accepted {
                    set[w].accepts = set[w].accepts.saturating_add(1);
                }
                return;
            }
        }
    }

    fn record_range(&mut self, alias_salt: u64, seq: &[i32], begin: usize, end: usize) {
        if !self.enabled {
            return;
        }
        for i in begin..end {
            let cont = &seq[i..end];
            if i >= 5 {
                let k5 = Self::hash_slice(alias_salt, &seq[i - 5..i]);
                if Self::insert_into(&mut self.ways5, k5, cont, true) {
                    self.dirty_writes += 1;
                }
            }
            if i >= 8 {
                let k8 = Self::hash_slice(alias_salt, &seq[i - 8..i]);
                if Self::insert_into(&mut self.ways8, k8, cont, false) {
                    self.dirty_writes += 1;
                }
            }
            if i >= 12 {
                let k12 = Self::hash_slice(alias_salt, &seq[i - 12..i]);
                if Self::insert_into(&mut self.ways12, k12, cont, false) {
                    self.dirty_writes += 1;
                }
            }
        }
    }

    #[inline]
    fn block_is_low_value_noise(block: &[i32]) -> bool {
        if block.len() < 64 {
            return false;
        }
        let mut tmp = [0i32; 128];
        let n = block.len().min(128);
        tmp[..n].copy_from_slice(&block[..n]);
        tmp[..n].sort_unstable();
        let mut uniq = 1usize;
        for i in 1..n {
            if tmp[i] != tmp[i - 1] {
                uniq += 1;
            }
        }
        // Skip sustained incompressible random hashes (`>= 94.5%` unique) or degenerate loops (`<= 8%` unique)
        uniq * 100 >= n * 95 || uniq * 100 <= n * 8
    }

    fn record_slice(&mut self, alias_salt: u64, seq: &[i32]) {
        if !self.enabled || seq.len() < 4 {
            return;
        }
        let start = seq.len().saturating_sub(4096);
        let slice = &seq[start..];
        // Group consecutive non-noise 128-token blocks into contiguous clean runs so
        // `cont = &slice[i..run_end]` is never truncated at 128-token boundaries and
        // prefixes never cross over a skipped noise block.
        let mut off = 0usize;
        while off < slice.len() {
            let blk_end = (off + 128).min(slice.len());
            if Self::block_is_low_value_noise(&slice[off..blk_end]) {
                off = blk_end;
                continue;
            }
            let run_start = off;
            let mut run_end = blk_end;
            while run_end < slice.len() {
                let next_end = (run_end + 128).min(slice.len());
                if Self::block_is_low_value_noise(&slice[run_end..next_end]) {
                    break;
                }
                run_end = next_end;
            }
            let run = &slice[run_start..run_end];
            if run.len() >= 4 {
                self.record_range(alias_salt, run, 3, run.len());
            }
            off = run_end;
        }
    }

    fn record_tail(&mut self, alias_salt: u64, seq: &[i32], new_count: usize) {
        if !self.enabled || seq.len() < 4 || new_count == 0 {
            return;
        }
        let last = seq.len();
        let begin = last.saturating_sub(new_count + SPECMEM_TOKS).max(3);
        self.record_range(alias_salt, seq, begin, last);
    }

    /// Longest-match-first multi-order `{12, 8, 5}` continuation chaining up to `max_out` tokens!
    fn propose_chain_tracked_cfg(
        &self,
        alias_salt: u64,
        hist: &[i32],
        tail: &[i32],
        max_out: usize,
        min_order: usize,
        min_hits8: u8,
        min_hits5: u8,
    ) -> (Vec<i32>, Option<(u8, u64)>) {
        if !self.enabled || max_out == 0 {
            return (Vec::new(), None);
        }
        let mut work = [0i32; 40];
        let total = hist.len() + tail.len();
        let take = total.min(20);
        let start = total - take;
        let mut wlen = 0usize;
        for i in start..total {
            work[wlen] = if i < hist.len() { hist[i] } else { tail[i - hist.len()] };
            wlen += 1;
        }
        let mut out = Vec::with_capacity(max_out);
        let mut first_key: Option<(u8, u64)> = None;
        while out.len() < max_out {
            let rem = max_out - out.len();
            let mut matched: Option<(u8, u64, &[i32])> = None;
            if wlen >= 12 && min_order <= 12 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 12..wlen]);
                if let Some((ext, _)) = Self::lookup_in(&self.ways12, k) {
                    matched = Some((12, k, ext));
                }
            }
            if matched.is_none() && wlen >= 8 && min_order <= 8 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 8..wlen]);
                if let Some((ext, h)) = Self::lookup_in(&self.ways8, k) {
                    if h >= min_hits8 {
                        matched = Some((8, k, ext));
                    }
                }
            }
            if matched.is_none() && wlen >= 5 && min_order <= 5 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 5..wlen]);
                if let Some((ext, h)) = Self::lookup_in(&self.ways5, k) {
                    if h >= min_hits5 {
                        matched = Some((5, k, ext));
                    }
                }
            }
            match matched {
                Some((ord, k, ext)) => {
                    if first_key.is_none() {
                        first_key = Some((ord, k));
                    }
                    let n = ext.len().min(rem);
                    out.extend_from_slice(&ext[..n]);
                    if wlen + n > work.len() {
                        break;
                    }
                    work[wlen..wlen + n].copy_from_slice(&ext[..n]);
                    wlen += n;
                }
                None => break,
            }
        }
        (out, first_key)
    }
}

const PLD_TABLE_LEN: usize = 16384;
const PLD_TABLE_MASK: usize = PLD_TABLE_LEN - 1;
const PLD_WINDOW: usize = 65_536; // Most-recent 64K tail indexed in <1 ms (covers full multi-file Agent diffs!)

/// Clean-Room O(1)-Amortized Linear-Time Suffix Automaton (`WF-CopySAM`) over the recent
/// active token window (`<= 16,384` tokens). Finds arbitrary-length exact longest suffix matches
/// (`len = 5..32`) for code/refactor/edit/copy acceleration with 0% false positives and 0% prose overhead.
const SAM_MAX_TOKENS: usize = 16_384;

#[derive(Clone)]
struct SamState {
    len: u32,
    link: i32,
    endpos_first: u32, // earliest occurrence (1-based endpos inside `history`)
    endpos_prev: u32,  // second-most-recent occurrence
    endpos_last: u32,  // latest occurrence (token right after match is `history[endpos_last]`)
    next: Vec<(i32, u32)>,
    next_map: Option<std::collections::HashMap<i32, u32>>,
}

impl SamState {
    #[inline]
    fn record_endpos(&mut self, pos: u32) {
        if pos > self.endpos_last {
            self.endpos_prev = self.endpos_last;
            self.endpos_last = pos;
        }
    }

    /// Selects whichever of the 3 stored anchors (`first`, `prev`, `last`) lies nearest ahead of
    /// `cursor_hint` within `[hint .. hint + 2048]`, falling back to `endpos_last`.
    #[inline]
    fn pick_endpos(&self, cursor_hint: Option<usize>) -> u32 {
        if let Some(hint) = cursor_hint {
            let h32 = hint as u32;
            let mut best: Option<(u32, u32)> = None;
            for &cand in &[self.endpos_first, self.endpos_prev, self.endpos_last] {
                if cand >= h32 && cand.saturating_sub(h32) <= 2048 {
                    let dist = cand - h32;
                    if best.map_or(true, |(bd, _)| dist < bd) {
                        best = Some((dist, cand));
                    }
                }
            }
            if let Some((_, c)) = best {
                return c;
            }
        }
        self.endpos_last
    }

    #[inline]
    fn get_edge(&self, tok: i32) -> Option<u32> {
        if let Some(ref m) = self.next_map {
            return m.get(&tok).copied();
        }
        for &(k, v) in &self.next {
            if k == tok {
                return Some(v);
            }
        }
        None
    }
    #[inline]
    fn set_edge(&mut self, tok: i32, to: u32) {
        if let Some(ref mut m) = self.next_map {
            m.insert(tok, to);
            return;
        }
        for pair in &mut self.next {
            if pair.0 == tok {
                pair.1 = to;
                return;
            }
        }
        if self.next.len() >= 16 {
            let mut m = std::collections::HashMap::with_capacity(self.next.len() * 2 + 1);
            for &(k, v) in &self.next {
                m.insert(k, v);
            }
            m.insert(tok, to);
            self.next.clear();
            self.next.shrink_to_fit();
            self.next_map = Some(m);
        } else {
            self.next.push((tok, to));
        }
    }
}

struct WfCopySam {
    states: Vec<SamState>,
    last: usize,
    base_pos: usize,
    fed_end: usize,
}

impl WfCopySam {
    fn new() -> Self {
        Self {
            states: Vec::new(),
            last: 0,
            base_pos: 0,
            fed_end: 0,
        }
    }

    fn reset(&mut self, base_pos: usize) {
        self.states.clear();
        let bp = base_pos as u32;
        self.states.push(SamState {
            len: 0,
            link: -1,
            endpos_first: bp,
            endpos_prev: bp,
            endpos_last: bp,
            next: Vec::new(),
            next_map: Some(std::collections::HashMap::with_capacity(256)),
        });
        self.last = 0;
        self.base_pos = base_pos;
        self.fed_end = base_pos;
    }

    fn extend(&mut self, tok: i32, endpos_after: u32) {
        let cur = self.states.len();
        let cur_len = self.states[self.last].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            endpos_first: endpos_after,
            endpos_prev: endpos_after,
            endpos_last: endpos_after,
            next: Vec::new(),
            next_map: None,
        });
        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].get_edge(tok).is_none() {
            self.states[p as usize].set_edge(tok, cur as u32);
            p = self.states[p as usize].link;
        }
        let link_target = if p == -1 {
            0usize
        } else {
            let q = self.states[p as usize].get_edge(tok).unwrap() as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                q
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.states[p as usize].get_edge(tok) == Some(q as u32) {
                    self.states[p as usize].set_edge(tok, clone as u32);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                clone
            }
        };
        self.states[cur].link = link_target as i32;
        // Refresh 3-anchor endpos along suffix-link ancestors so repeated structures retain
        // earliest, previous, and latest positions for near-aware file-edit cursor selection.
        const MAX_ENDPOS_WALK: usize = 64;
        let mut u = link_target as i32;
        let mut steps = 0usize;
        while u > 0 && steps < MAX_ENDPOS_WALK {
            let st = &mut self.states[u as usize];
            if st.endpos_last >= endpos_after {
                break;
            }
            st.record_endpos(endpos_after);
            u = st.link;
            steps += 1;
        }
        self.last = cur;
    }

    fn sync(&mut self, history: &[i32]) {
        let end = history.len().saturating_sub(1);
        if end < 5 {
            return;
        }
        let want_base = end.saturating_sub(SAM_MAX_TOKENS);
        if self.states.is_empty() || self.fed_end > end || (end.saturating_sub(self.base_pos) > SAM_MAX_TOKENS * 2) {
            self.reset(want_base);
        }
        let start = self.fed_end.max(self.base_pos);
        for (i, &tok) in history[start..end].iter().enumerate() {
            self.extend(tok, (start + i + 1) as u32);
        }
        self.fed_end = end;
    }

    /// Walks up to the last `32` tokens of `history + extra` through the SAM and returns
    /// `(match_len, endpos, continuation)` using 3-anchor near-aware cursor selection.
    fn query_longest_near(
        &self,
        history: &[i32],
        extra: &[i32],
        min_match: usize,
        max_out: usize,
        cursor_hint: Option<usize>,
    ) -> Option<(usize, usize, Vec<i32>)> {
        if self.states.is_empty() || max_out == 0 {
            return None;
        }
        let total = history.len() + extra.len();
        let want = total.min(32);
        if want < min_match {
            return None;
        }
        let mut v = 0usize;
        let mut l = 0usize;
        for i in 0..want {
            let gpos = total - want + i;
            let tok = if gpos < history.len() { history[gpos] } else { extra[gpos - history.len()] };
            loop {
                if let Some(nxt) = self.states[v].get_edge(tok) {
                    v = nxt as usize;
                    l += 1;
                    break;
                }
                let lk = self.states[v].link;
                if lk < 0 {
                    v = 0;
                    l = 0;
                    break;
                }
                v = lk as usize;
                l = self.states[v].len as usize;
            }
        }
        if l < min_match {
            return None;
        }
        let pos = self.states[v].pick_endpos(cursor_hint) as usize;
        if pos < l || pos >= history.len() {
            return None;
        }
        // Strict exact suffix check (0% false positive guarantee)
        for k in 0..l {
            let gpos = total - l + k;
            let expected = if gpos < history.len() { history[gpos] } else { extra[gpos - history.len()] };
            if history[pos - l + k] != expected {
                return None;
            }
        }
        let avail = (history.len() - pos).min(max_out);
        if avail == 0 {
            return None;
        }
        Some((l, pos, history[pos..pos + avail].to_vec()))
    }

    /// Walks up to the last `32` tokens of `query_a + query_b` through a cross-session corpus SAM
    /// (`corpus`), stopping continuations at `i32::MIN` session sentinels (0% cross-session bleed,
    /// 0-ULP target-verified).
    fn query_corpus(
        &self,
        corpus: &[i32],
        query_a: &[i32],
        query_b: &[i32],
        min_match: usize,
        max_out: usize,
    ) -> Option<(usize, Vec<i32>)> {
        if self.states.is_empty() || max_out == 0 {
            return None;
        }
        let total = query_a.len() + query_b.len();
        let want = total.min(32);
        if want < min_match {
            return None;
        }
        let mut v = 0usize;
        let mut l = 0usize;
        for i in 0..want {
            let gpos = total - want + i;
            let tok = if gpos < query_a.len() { query_a[gpos] } else { query_b[gpos - query_a.len()] };
            if tok == i32::MIN {
                v = 0;
                l = 0;
                continue;
            }
            loop {
                if let Some(nxt) = self.states[v].get_edge(tok) {
                    v = nxt as usize;
                    l += 1;
                    break;
                }
                let lk = self.states[v].link;
                if lk < 0 {
                    v = 0;
                    l = 0;
                    break;
                }
                v = lk as usize;
                l = self.states[v].len as usize;
            }
        }
        if l < min_match {
            return None;
        }
        let pos = self.states[v].endpos_last as usize;
        if pos < l || pos >= corpus.len() {
            return None;
        }
        for k in 0..l {
            let gpos = total - l + k;
            let expected = if gpos < query_a.len() { query_a[gpos] } else { query_b[gpos - query_a.len()] };
            let ctok = corpus[pos - l + k];
            if ctok == i32::MIN || ctok != expected {
                return None;
            }
        }
        let mut out = Vec::with_capacity(max_out);
        let mut cur = pos;
        while cur < corpus.len() && out.len() < max_out {
            let tok = corpus[cur];
            if tok == i32::MIN {
                break;
            }
            out.push(tok);
            cur += 1;
        }
        if out.is_empty() {
            None
        } else {
            Some((l, out))
        }
    }

    #[cfg(test)]
    fn query_longest(&self, history: &[i32], extra: &[i32], min_match: usize, max_out: usize) -> Option<(usize, Vec<i32>)> {
        self.query_longest_near(history, extra, min_match, max_out, None).map(|(l, _, c)| (l, c))
    }
}

/// Ultra-lightweight O(1) 4-Way Online 64K Tail Multi-Order Suffix Lookup (`n = 12, 8, 6, 4`)
/// backed by `WfCopySam` exact arbitrary-length Suffix Automaton (`len = 5..32`).
/// Parse a single record string into alternating non-integer skeleton segments and base-10 integer values.
/// Rejects zero-padded digit runs (e.g. "007") and records with 0 or >8 integers to avoid false matches.
fn parse_numeric_record(s: &str) -> Option<(Vec<&str>, Vec<i64>)> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut skels = Vec::new();
    let mut vals = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < n {
        let neg = bytes[i] == b'-'
            && i + 1 < n
            && bytes[i + 1].is_ascii_digit()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'));
        if neg || bytes[i].is_ascii_digit() {
            let num_start = i;
            if neg {
                i += 1;
            }
            let dig_start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let dig_len = i - dig_start;
            if dig_len > 15 || (dig_len > 1 && bytes[dig_start] == b'0') {
                return None;
            }
            let v = s[num_start..i].parse::<i64>().ok()?;
            skels.push(&s[seg_start..num_start]);
            vals.push(v);
            if vals.len() > 8 {
                return None;
            }
            seg_start = i;
        } else {
            i += 1;
        }
    }
    if vals.is_empty() {
        return None;
    }
    skels.push(&s[seg_start..]);
    Some((skels, vals))
}

/// 100% original, zero-VRAM structural finite-difference template predictor.
/// Detects repeating records (JSON objects, CSV/Markdown rows, SQL tuples, Go/Rust test tables)
/// sharing an identical non-numeric skeleton whose integer fields follow constant/linear/quadratic
/// progressions, and predicts the continuation bytes (100% target-verified, 0-ULP lossless).
fn predict_repeating_record_continuation(text: &str, max_bytes: usize) -> Option<String> {
    if text.len() < 24 || max_bytes == 0 {
        return None;
    }
    for delim in [b'{', b'\n', b'('] {
        let mut starts = Vec::new();
        for (idx, &b) in text.as_bytes().iter().enumerate() {
            if b == delim {
                starts.push(idx);
            }
        }
        if starts.len() < 3 {
            continue;
        }
        let mut recs: Vec<&str> = Vec::with_capacity(starts.len());
        for w in 0..starts.len() {
            let a = starts[w];
            let b = if w + 1 < starts.len() { starts[w + 1] } else { text.len() };
            recs.push(&text[a..b]);
        }
        // Try both: (a) last record is already complete (cur == ""), or (b) last record is partial.
        for partial in [false, true] {
            let need = if partial { 4 } else { 3 };
            if recs.len() < need {
                continue;
            }
            let end_complete = if partial { recs.len() - 1 } else { recs.len() };
            let cur = if partial { recs[recs.len() - 1] } else { "" };
            let r0 = recs[end_complete - 3];
            let r1 = recs[end_complete - 2];
            let r2 = recs[end_complete - 1];
            if r0.len() < 4 || r0.len() > 256 || r1.len() > 256 || r2.len() > 256 {
                continue;
            }
            let (Some((sk0, v0)), Some((sk1, v1)), Some((sk2, v2))) = (
                parse_numeric_record(r0),
                parse_numeric_record(r1),
                parse_numeric_record(r2),
            ) else {
                continue;
            };
            if sk0 != sk1 || sk1 != sk2 || v0.len() != v1.len() || v1.len() != v2.len() {
                continue;
            }
            let prev_opt = if end_complete >= 4 {
                parse_numeric_record(recs[end_complete - 4])
                    .filter(|(skp, vp)| *skp == sk0 && vp.len() == v0.len())
                    .map(|(_, vp)| vp)
            } else {
                None
            };
            let nf = v0.len();
            let mut cur_v = v2.clone();
            let mut d1 = Vec::with_capacity(nf);
            let mut d2 = Vec::with_capacity(nf);
            let mut valid = true;
            for f in 0..nf {
                let da = v1[f].checked_sub(v0[f]);
                let db = v2[f].checked_sub(v1[f]);
                let (Some(da), Some(db)) = (da, db) else {
                    valid = false;
                    break;
                };
                let dd = match db.checked_sub(da) {
                    Some(x) => x,
                    None => {
                        valid = false;
                        break;
                    }
                };
                if da.abs() > 1_000_000 || db.abs() > 1_000_000 || dd.abs() > 1_000_000 {
                    valid = false;
                    break;
                }
                if dd != 0 {
                    if let Some(ref vp) = prev_opt {
                        let dprev = v0[f].saturating_sub(vp[f]);
                        if da.saturating_sub(dprev) != dd {
                            valid = false;
                            break;
                        }
                    } else if dd.abs() > 128 {
                        valid = false;
                        break;
                    }
                }
                d1.push(db);
                d2.push(dd);
            }
            if !valid {
                continue;
            }
            let mut render_next = |out: &mut String| -> bool {
                for f in 0..nf {
                    let Some(nd1) = d1[f].checked_add(d2[f]) else { return false; };
                    let Some(nv) = cur_v[f].checked_add(nd1) else { return false; };
                    d1[f] = nd1;
                    cur_v[f] = nv;
                }
                for f in 0..nf {
                    out.push_str(sk0[f]);
                    out.push_str(&cur_v[f].to_string());
                }
                out.push_str(sk0[nf]);
                true
            };
            let mut first_rec = String::with_capacity(r2.len() + 16);
            if !render_next(&mut first_rec) || !first_rec.starts_with(cur) {
                continue;
            }
            let mut cont = String::with_capacity(max_bytes + r2.len());
            cont.push_str(&first_rec[cur.len()..]);
            while cont.len() < max_bytes {
                if !render_next(&mut cont) {
                    break;
                }
            }
            if !cont.is_empty() {
                return Some(cont);
            }
        }
    }
    None
}

/// Pure-CPU zero-VRAM structural template drafter with exact BPE token boundary verification.
fn propose_template_draft(tok: &BpeTokenizer, history: &[i32], max_out: usize) -> Option<Vec<i32>> {
    if max_out < 5 || history.len() < 24 {
        return None;
    }
    // Fast-reject (< 100 ns on prose): repeating numeric-record templates require at least one ASCII digit.
    let probe_start = history.len().saturating_sub(16);
    let mut has_digit = false;
    for &id in &history[probe_start..] {
        if tok.decode_token_bytes_slice(id).iter().any(|b| b.is_ascii_digit()) {
            has_digit = true;
            break;
        }
    }
    if !has_digit {
        return None;
    }
    let tail_start = history.len().saturating_sub(192);
    let tail_text = tok.decode(&history[tail_start..]);
    let cont = predict_repeating_record_continuation(&tail_text, (max_out * 10).max(96))?;
    let ctx_len = 8.min(history.len());
    let ctx_toks = &history[history.len() - ctx_len..];
    let ctx_text = tok.decode(ctx_toks);
    let mut combined = String::with_capacity(ctx_text.len() + cont.len());
    combined.push_str(&ctx_text);
    combined.push_str(&cont);
    let enc = tok.encode_literal(&combined);
    let mut draft = if enc.len() > ctx_len && enc[..ctx_len] == *ctx_toks {
        enc[ctx_len..].to_vec()
    } else if ctx_len >= 4 {
        // Fallback if left edge of ctx_toks split differently: verify exact suffix + byte boundary match.
        let tail4 = &ctx_toks[ctx_len - 4..];
        let mut found: Option<Vec<i32>> = None;
        for pos in 4..enc.len() {
            if &enc[pos - 4..pos] == tail4 && tok.decode(&enc[..pos]) == ctx_text {
                found = Some(enc[pos..].to_vec());
                break;
            }
        }
        found?
    } else {
        return None;
    };
    if draft.len() > max_out {
        draft.truncate(max_out);
    }
    if draft.len() >= 5 {
        Some(draft)
    } else {
        None
    }
}

/// Strips `read_file` / `cat -n` line-number gutters (`  123: `, `123| `, `  123\t`) when a text
/// snippet contains at least 3 consecutive or recurring gutter-numbered lines, so verbatim code
/// copying & JSON-escaped `write_file`/`edit_file` drafting match across line boundaries cleanly.
fn strip_line_number_gutters(text: &str) -> Option<String> {
    fn strip_one(line: &str) -> Option<&str> {
        let b = line.as_bytes();
        let mut i = 0usize;
        while i < b.len() && b[i] == b' ' {
            i += 1;
        }
        let d0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let dlen = i - d0;
        if dlen == 0 || dlen > 6 || i >= b.len() {
            return None;
        }
        match b[i] {
            b':' | b'|' => {
                let rest = if i + 1 < b.len() && b[i + 1] == b' ' {
                    &line[i + 2..]
                } else {
                    &line[i + 1..]
                };
                Some(rest)
            }
            b'\t' => Some(&line[i + 1..]),
            _ => None,
        }
    }
    let mut gutter_lines = 0usize;
    let mut total_lines = 0usize;
    for line in text.split('\n') {
        total_lines += 1;
        if strip_one(line).is_some() {
            gutter_lines += 1;
        }
    }
    if gutter_lines < 3 || total_lines == 0 {
        return None;
    }
    let mut out = String::with_capacity(text.len());
    for (li, line) in text.split('\n').enumerate() {
        if li > 0 {
            out.push('\n');
        }
        out.push_str(strip_one(line).unwrap_or(line));
    }
    Some(out)
}

/// Strictly scoped per request (0% cross-request leakage, 0% false positives, 0-ULP lossless).
struct PldIndex {
    t4: Vec<[u32; 4]>,
    t6: Vec<[u32; 4]>,
    t8: Vec<[u32; 4]>,
    t12: Vec<[u32; 4]>,
    indexed_end: usize,
    sam: WfCopySam,
    /// Last matched end position in `history` for 3-anchor near-aware lookup & 4-token edit-gap re-anchor.
    cursor_hint: Option<usize>,
    /// Optional OpenAI `prediction` (`{"type":"content","content":"..."}`) 0-ULP copy buffer.
    pred_ring: Vec<i32>,
    pt4: Vec<[u32; 2]>,
    pt6: Vec<[u32; 2]>,
    pt8: Vec<[u32; 2]>,
    pred_cursor: Option<usize>,
    // Agent JSON-Escaped + Gutter-Stripped Virtual PLD (lazily & incrementally built up to 64K
    // tokens ONLY when `has_tools || json_fsm.is_some()`, 0% overhead on normal prose; unlocks
    // 80-95% copy hits when rewriting code from `read_file` outputs or JSON-escaped tool args!)
    escaped_ring: Vec<i32>,
    et4: Vec<[u32; 2]>,
    et6: Vec<[u32; 2]>,
    et8: Vec<[u32; 2]>,
    stripped_ring: Vec<i32>,
    st4: Vec<[u32; 2]>,
    st6: Vec<[u32; 2]>,
    st8: Vec<[u32; 2]>,
    escaped_indexed_end: usize,
}

impl PldIndex {
    fn new() -> Self {
        Self {
            t4: Vec::new(),
            t6: Vec::new(),
            t8: Vec::new(),
            t12: Vec::new(),
            indexed_end: 0,
            sam: WfCopySam::new(),
            cursor_hint: None,
            pred_ring: Vec::new(),
            pt4: Vec::new(),
            pt6: Vec::new(),
            pt8: Vec::new(),
            pred_cursor: None,
            escaped_ring: Vec::new(),
            et4: Vec::new(),
            et6: Vec::new(),
            et8: Vec::new(),
            stripped_ring: Vec::new(),
            st4: Vec::new(),
            st6: Vec::new(),
            st8: Vec::new(),
            escaped_indexed_end: 0,
        }
    }

    #[inline]
    fn put2(tbl: &mut [[u32; 2]], bucket: usize, pos: u32) {
        let slot = &mut tbl[bucket];
        if slot[0] != pos {
            slot[1] = slot[0];
            slot[0] = pos;
        }
    }

    /// Lazily & incrementally constructs a JSON-escaped virtual token ring (plus a line-number
    /// gutter-stripped raw ring when `read_file` output is detected) covering up to the latest
    /// `65,536` prompt/history tokens so coding agents emitting `write_file`/`edit_file` args or
    /// rewriting code read earlier in long sessions match at O(1) cost (0-ULP target-verified!).
    fn seed_escaped_if_needed(&mut self, tok: &BpeTokenizer, history: &[i32]) {
        const ESCAPED_WINDOW: usize = 65_536;
        if history.len() < 16 {
            return;
        }
        // Rebuild initially, and incrementally extend whenever >= 256 new tokens accumulate.
        if self.escaped_indexed_end > 0 && history.len() < self.escaped_indexed_end + 256 {
            return;
        }
        let chunk_start = if self.escaped_indexed_end == 0 {
            history.len().saturating_sub(ESCAPED_WINDOW)
        } else {
            self.escaped_indexed_end.saturating_sub(16)
        };
        let raw_text = tok.decode(&history[chunk_start..]);
        self.escaped_indexed_end = history.len();
        if !raw_text.contains('\n') && !raw_text.contains('"') && !raw_text.contains('\\') {
            return;
        }
        let stripped_opt = strip_line_number_gutters(&raw_text);
        let source_for_esc = stripped_opt.as_deref().unwrap_or(&raw_text);
        if let Some(ref stripped) = stripped_opt {
            let stoks = tok.encode_literal(stripped);
            if stoks.len() >= 8 {
                if self.st4.is_empty() {
                    self.st4 = vec![[0u32; 2]; PLD_TABLE_LEN];
                    self.st6 = vec![[0u32; 2]; PLD_TABLE_LEN];
                    self.st8 = vec![[0u32; 2]; PLD_TABLE_LEN];
                }
                let base_off = self.stripped_ring.len();
                self.stripped_ring.extend_from_slice(&stoks);
                let end = self.stripped_ring.len().saturating_sub(1);
                let p0 = base_off.max(4);
                for p in p0..=end {
                    let p32 = p as u32;
                    Self::put2(&mut self.st4, Self::hash_n(&self.stripped_ring[p - 4..p]), p32);
                    if p >= 6 {
                        Self::put2(&mut self.st6, Self::hash_n(&self.stripped_ring[p - 6..p]), p32);
                    }
                    if p >= 8 {
                        Self::put2(&mut self.st8, Self::hash_n(&self.stripped_ring[p - 8..p]), p32);
                    }
                }
            }
        }
        let mut esc = String::with_capacity(source_for_esc.len() + source_for_esc.len() / 8);
        for ch in source_for_esc.chars() {
            match ch {
                '\n' => esc.push_str("\\n"),
                '\r' => esc.push_str("\\r"),
                '\t' => esc.push_str("\\t"),
                '"' => esc.push_str("\\\""),
                '\\' => esc.push_str("\\\\"),
                c => esc.push(c),
            }
        }
        let etoks = tok.encode_literal(&esc);
        if etoks.len() < 8 {
            return;
        }
        if self.et4.is_empty() {
            self.et4 = vec![[0u32; 2]; PLD_TABLE_LEN];
            self.et6 = vec![[0u32; 2]; PLD_TABLE_LEN];
            self.et8 = vec![[0u32; 2]; PLD_TABLE_LEN];
        }
        let base_off = self.escaped_ring.len();
        self.escaped_ring.extend_from_slice(&etoks);
        let end = self.escaped_ring.len().saturating_sub(1);
        let p0 = base_off.max(4);
        for p in p0..=end {
            let p32 = p as u32;
            Self::put2(&mut self.et4, Self::hash_n(&self.escaped_ring[p - 4..p]), p32);
            if p >= 6 {
                Self::put2(&mut self.et6, Self::hash_n(&self.escaped_ring[p - 6..p]), p32);
            }
            if p >= 8 {
                Self::put2(&mut self.et8, Self::hash_n(&self.escaped_ring[p - 8..p]), p32);
            }
        }
    }

    fn has_prediction(&self) -> bool {
        !self.pred_ring.is_empty()
    }

    fn seed_prediction(&mut self, toks: Vec<i32>) {
        if toks.len() < 8 {
            return;
        }
        self.pred_ring = toks;
        self.pt4 = vec![[0u32; 2]; PLD_TABLE_LEN];
        self.pt6 = vec![[0u32; 2]; PLD_TABLE_LEN];
        self.pt8 = vec![[0u32; 2]; PLD_TABLE_LEN];
        let end = self.pred_ring.len().saturating_sub(1);
        for p in 4..=end {
            let p32 = p as u32;
            Self::put2(&mut self.pt4, Self::hash_n(&self.pred_ring[p - 4..p]), p32);
            if p >= 6 {
                Self::put2(&mut self.pt6, Self::hash_n(&self.pred_ring[p - 6..p]), p32);
            }
            if p >= 8 {
                Self::put2(&mut self.pt8, Self::hash_n(&self.pred_ring[p - 8..p]), p32);
            }
        }
        self.pred_cursor = Some(0);
    }

    /// Probes a tight local edit-gap window `[cursor .. cursor + 16]` for a 3-token exact re-anchor
    /// so single-line/single-word edits immediately re-lock onto the very next token without a miss!
    fn probe_edit_gap(buf: &[i32], cursor: usize, history: &[i32], max_out: usize) -> Option<(usize, Vec<i32>)> {
        if history.len() < 3 || max_out == 0 || buf.len() <= 3 {
            return None;
        }
        let needle = &history[history.len() - 3..];
        let lo = cursor.max(3);
        let hi = (cursor + 16).min(buf.len().saturating_sub(1));
        if lo > hi {
            return None;
        }
        for pos in lo..=hi {
            if buf[pos - 3..pos] == *needle {
                let avail = (buf.len() - pos).min(max_out);
                if avail >= 4 {
                    return Some((pos, buf[pos..pos + avail].to_vec()));
                }
            }
        }
        None
    }

    fn advance_cursor(&mut self, emitted_len: usize, from_pred: bool) {
        if from_pred {
            if let Some(c) = self.pred_cursor {
                self.pred_cursor = Some(c.saturating_add(emitted_len).min(self.pred_ring.len()));
            }
        } else if let Some(c) = self.cursor_hint {
            self.cursor_hint = Some(c.saturating_add(emitted_len));
        }
    }

    fn match_prediction(
        &mut self,
        history: &[i32],
        extra: &[i32],
        min_order: usize,
        max_out: usize,
    ) -> Option<Vec<i32>> {
        if self.pred_ring.is_empty() || max_out == 0 {
            return None;
        }
        if extra.is_empty() {
            if let Some(cur) = self.pred_cursor {
                if let Some((pos, cont)) = Self::probe_edit_gap(&self.pred_ring, cur, history, max_out) {
                    self.pred_cursor = Some(pos);
                    return Some(cont);
                }
            }
        }
        if let Some((pos, cont)) = Self::match_ring_tables_with_pos(
            &self.pred_ring, &self.pt4, &self.pt6, &self.pt8,
            history, extra, min_order, max_out,
        ) {
            self.pred_cursor = Some(pos);
            return Some(cont);
        }
        None
    }

    fn match_ring_tables_with_pos(
        ring: &[i32],
        t4: &[[u32; 2]],
        t6: &[[u32; 2]],
        t8: &[[u32; 2]],
        history: &[i32],
        extra: &[i32],
        min_order: usize,
        max_out: usize,
    ) -> Option<(usize, Vec<i32>)> {
        if ring.is_empty() || max_out == 0 {
            return None;
        }
        let total = history.len() + extra.len();
        let mut tail = [0i32; 8];
        let want = total.min(8);
        for i in 0..want {
            let gpos = total - want + i;
            tail[i] = if gpos < history.len() {
                history[gpos]
            } else {
                extra[gpos - history.len()]
            };
        }
        let max_pos = ring.len().saturating_sub(1);
        for &(n, tbl) in &[(8usize, t8), (6usize, t6), (4usize, t4)] {
            if n < min_order || want < n {
                continue;
            }
            let needle = &tail[want - n..want];
            let slots = tbl[Self::hash_n(needle)];
            for &p32 in &slots {
                let pos = p32 as usize;
                if pos >= n && pos < max_pos && ring[pos - n..pos] == *needle {
                    let avail = (ring.len() - pos).min(max_out);
                    if avail > 0 {
                        return Some((pos, ring[pos..pos + avail].to_vec()));
                    }
                }
            }
        }
        None
    }

    fn match_ring_tables(
        ring: &[i32],
        t4: &[[u32; 2]],
        t6: &[[u32; 2]],
        t8: &[[u32; 2]],
        history: &[i32],
        extra: &[i32],
        min_order: usize,
        max_out: usize,
    ) -> Option<Vec<i32>> {
        Self::match_ring_tables_with_pos(ring, t4, t6, t8, history, extra, min_order, max_out)
            .map(|(_, cont)| cont)
    }

    fn match_stripped(
        &mut self,
        tok: &BpeTokenizer,
        history: &[i32],
        extra: &[i32],
        min_order: usize,
        max_out: usize,
    ) -> Option<Vec<i32>> {
        if max_out == 0 || history.len() < 4 {
            return None;
        }
        self.seed_escaped_if_needed(tok, history);
        Self::match_ring_tables(
            &self.stripped_ring, &self.st4, &self.st6, &self.st8,
            history, extra, min_order, max_out,
        )
    }

    fn match_escaped(
        &mut self,
        tok: &BpeTokenizer,
        history: &[i32],
        extra: &[i32],
        min_order: usize,
        max_out: usize,
    ) -> Option<Vec<i32>> {
        if max_out == 0 || history.len() < 4 {
            return None;
        }
        self.seed_escaped_if_needed(tok, history);
        Self::match_ring_tables(
            &self.escaped_ring, &self.et4, &self.et6, &self.et8,
            history, extra, min_order, max_out,
        )
    }

    #[inline]
    fn hash_n(s: &[i32]) -> usize {
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ ((s.len() as u64) << 48);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 29;
        }
        (h as usize) & PLD_TABLE_MASK
    }

    #[inline]
    fn put4(tbl: &mut [[u32; 4]], bucket: usize, pos: u32) {
        let slot = &mut tbl[bucket];
        if slot[0] != pos {
            slot[3] = slot[2];
            slot[2] = slot[1];
            slot[1] = slot[0];
            slot[0] = pos;
        }
    }

    #[inline]
    fn pld_block_is_noise(block: &[i32]) -> bool {
        if block.len() < 64 {
            return false;
        }
        let mut tmp = [0i32; 128];
        let n = block.len().min(128);
        tmp[..n].copy_from_slice(&block[..n]);
        tmp[..n].sort_unstable();
        let mut uniq = 1usize;
        for i in 1..n {
            if tmp[i] != tmp[i - 1] {
                uniq += 1;
            }
        }
        uniq * 100 >= n * 95
    }

    fn sync(&mut self, history: &[i32]) {
        let end = history.len().saturating_sub(1);
        if end < 4 || self.indexed_end >= end {
            return;
        }
        if self.t4.is_empty() {
            self.t4 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t6 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t8 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t12 = vec![[0u32; 4]; PLD_TABLE_LEN];
        }
        let tail_start = end.saturating_sub(PLD_WINDOW).max(4);
        // Full-1M Noise-Gated Long-Range Anchor Indexing (bounded <= 32K inserts -> < 1.5 ms even at 1M,
        // prevents FIFO bucket thrashing so early 0..800K anchors survive inside the 65K-slot table!).
        if self.indexed_end == 0 && tail_start > 12 {
            let step = (tail_start / 32_768).max(1);
            let mut blk = 0usize;
            while blk < tail_start {
                let blk_end = (blk + 128).min(tail_start);
                if !Self::pld_block_is_noise(&history[blk..blk_end]) {
                    let mut p = blk.max(8);
                    while p < blk_end {
                        let p32 = p as u32;
                        Self::put4(&mut self.t8, Self::hash_n(&history[p - 8..p]), p32);
                        if p >= 12 {
                            Self::put4(&mut self.t12, Self::hash_n(&history[p - 12..p]), p32);
                        }
                        p += step;
                    }
                }
                blk = blk_end;
            }
        }
        let start = if self.indexed_end == 0 {
            tail_start
        } else {
            (self.indexed_end + 1).max(tail_start)
        };
        for p in start..=end {
            let p32 = p as u32;
            Self::put4(&mut self.t4, Self::hash_n(&history[p - 4..p]), p32);
            if p >= 6 {
                Self::put4(&mut self.t6, Self::hash_n(&history[p - 6..p]), p32);
            }
            if p >= 8 {
                Self::put4(&mut self.t8, Self::hash_n(&history[p - 8..p]), p32);
            }
            if p >= 12 {
                Self::put4(&mut self.t12, Self::hash_n(&history[p - 12..p]), p32);
            }
        }
        self.indexed_end = end;
        self.sam.sync(history);
    }

    fn match_longest(&mut self, history: &[i32], extra: &[i32], min_order: usize, max_out: usize) -> Option<Vec<i32>> {
        if max_out == 0 || history.len() < 4 {
            return None;
        }
        self.sync(history);
        // Local 3-token edit-gap re-anchor right ahead of last verified verbatim cursor:
        // recovers immediately after 1..6 token inline edits without waiting for a 6-token suffix!
        if extra.is_empty() {
            if let Some(hint) = self.cursor_hint {
                if hint < history.len().saturating_sub(4) {
                    if let Some((pos, cont)) = Self::probe_edit_gap(history, hint, history, max_out) {
                        self.cursor_hint = Some(pos);
                        return Some(cont);
                    }
                }
            }
        }
        // WF-CopySAM: 3-anchor near-aware exact longest-suffix automaton match (arbitrary len 5..32);
        // allow deep verbatim drafts (up to `max_out`, e.g. 24..47 during confirmed verbatim runs) when
        // match_len >= 12, while keeping short/unconfirmed matches <= 10 so normal misses stay cheap!
        let mut best: Option<(usize, Vec<i32>)> = None;
        let sam_min = min_order.max(5);
        if let Some((mlen, endpos, mut cont)) = self.sam.query_longest_near(history, extra, sam_min, max_out, self.cursor_hint) {
            let eff_max = if mlen >= 12 { max_out } else { max_out.min(10) };
            cont.truncate(eff_max);
            if cont.len() >= eff_max || cont.len() >= 4 {
                self.cursor_hint = Some(endpos);
                return Some(cont);
            }
            best = Some((endpos, cont));
        }
        if self.t4.is_empty() {
            return best.map(|(p, c)| {
                self.cursor_hint = Some(p);
                c
            });
        }
        let total = history.len() + extra.len();
        let mut tail = [0i32; 12];
        let want = total.min(12);
        for i in 0..want {
            let gpos = total - want + i;
            tail[i] = if gpos < history.len() {
                history[gpos]
            } else {
                extra[gpos - history.len()]
            };
        }
        let max_pos = history.len().saturating_sub(1);
        for &(n, tbl) in &[
            (12usize, &self.t12),
            (8usize, &self.t8),
            (6usize, &self.t6),
            (4usize, &self.t4),
        ] {
            if n < min_order || want < n {
                continue;
            }
            let needle = &tail[want - n..want];
            let slots = tbl[Self::hash_n(needle)];
            for &p32 in &slots {
                let pos = p32 as usize;
                if pos >= n && pos < max_pos && history[pos - n..pos] == *needle {
                    let cap_n = if n >= 12 { max_out } else { max_out.min(10) };
                    let avail = (history.len() - pos).min(cap_n);
                    if avail == cap_n {
                        self.cursor_hint = Some(pos);
                        return Some(history[pos..pos + avail].to_vec());
                    }
                    if avail > 0 && best.as_ref().map_or(true, |(_, b)| avail > b.len()) {
                        best = Some((pos, history[pos..pos + avail].to_vec()));
                    }
                }
            }
            if best.as_ref().map_or(false, |(_, b)| b.len() >= 4) {
                return best.map(|(p, c)| {
                    self.cursor_hint = Some(p);
                    c
                });
            }
        }
        best.map(|(p, c)| {
            self.cursor_hint = Some(p);
            c
        })
    }
}

/// Zero-dependency O(1) Cross-Slot Live Fleet Suffix Index (`n = 8, 6, 4` hash + bounded 32K-token
/// cross-session Suffix Automaton `WfCopySam` for arbitrary `5..32`-token recall, `0 B` GPU VRAM).
/// Indexes committed tokens across all concurrent & recent sessions with `i32::MIN` sentinels and
/// half-ring compaction on overflow so fleet knowledge stays warm (0% false positives, 0-ULP lossless!).
const SHARED_PLD_BUCKETS: usize = 32768;
const SHARED_PLD_MASK: usize = SHARED_PLD_BUCKETS - 1;
const SHARED_PLD_CAP: usize = 65536;
const SHARED_PLD_KEEP_ON_COMPACT: usize = 32768;

struct SharedBatchPld {
    ring: Vec<i32>,
    t4: Vec<[u32; 2]>,
    t6: Vec<[u32; 2]>,
    t8: Vec<[u32; 2]>,
    sam: WfCopySam,
}

impl SharedBatchPld {
    fn new() -> Self {
        Self {
            ring: Vec::with_capacity(SHARED_PLD_CAP),
            t4: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
            t6: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
            t8: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
            sam: WfCopySam::new(),
        }
    }

    #[inline]
    fn hash_n(s: &[i32]) -> usize {
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ ((s.len() as u64) << 48);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 29;
        }
        (h as usize) & SHARED_PLD_MASK
    }

    #[inline]
    fn put2(tbl: &mut [[u32; 2]], bucket: usize, pos: u32) {
        let slot = &mut tbl[bucket];
        if slot[0] != pos {
            slot[1] = slot[0];
            slot[0] = pos;
        }
    }

    fn compact_half_ring(&mut self) {
        let keep = self.ring.len().min(SHARED_PLD_KEEP_ON_COMPACT);
        let drop_n = self.ring.len().saturating_sub(keep);
        if drop_n > 0 {
            self.ring.drain(0..drop_n);
        }
        self.t4.fill([0u32; 2]);
        self.t6.fill([0u32; 2]);
        self.t8.fill([0u32; 2]);
        let rlen = self.ring.len();
        let mut seg_start = 0usize;
        for p in 0..rlen {
            if self.ring[p] == i32::MIN {
                seg_start = p + 1;
                continue;
            }
            if p + 1 < rlen && self.ring[p + 1] != i32::MIN {
                let next_p = p + 1;
                let p32 = next_p as u32;
                if next_p >= seg_start + 4 {
                    Self::put2(&mut self.t4, Self::hash_n(&self.ring[next_p - 4..next_p]), p32);
                }
                if next_p >= seg_start + 6 {
                    Self::put2(&mut self.t6, Self::hash_n(&self.ring[next_p - 6..next_p]), p32);
                }
                if next_p >= seg_start + 8 {
                    Self::put2(&mut self.t8, Self::hash_n(&self.ring[next_p - 8..next_p]), p32);
                }
            }
        }
        self.sam.reset(0);
        self.sam.sync(&self.ring);
    }

    fn record_tail(&mut self, seq: &[i32], new_count: usize) {
        if new_count == 0 || seq.len() < 5 {
            return;
        }
        // Half-ring compaction on overflow preserves the latest 32,768 fleet tokens instead of
        // cold-wiping cross-session suffix recall!
        let take = (new_count + 12).min(seq.len()).min(256);
        if self.ring.len() + take + 2 > SHARED_PLD_CAP {
            self.compact_half_ring();
        }
        // Insert sentinel separator so cross-record n-grams never falsely glue unrelated sequences!
        if !self.ring.is_empty() {
            self.ring.push(i32::MIN);
        }
        let base = self.ring.len();
        let src_start = seq.len() - take;
        self.ring.extend_from_slice(&seq[src_start..]);
        let end = self.ring.len().saturating_sub(1);
        for p in (base + 4)..=end {
            let p32 = p as u32;
            Self::put2(&mut self.t4, Self::hash_n(&self.ring[p - 4..p]), p32);
            if p >= base + 6 {
                Self::put2(&mut self.t6, Self::hash_n(&self.ring[p - 6..p]), p32);
            }
            if p >= base + 8 {
                Self::put2(&mut self.t8, Self::hash_n(&self.ring[p - 8..p]), p32);
            }
        }
        self.sam.sync(&self.ring);
    }

    fn match_longest(&self, history: &[i32], extra: &[i32], min_order: usize, max_out: usize) -> Option<Vec<i32>> {
        if max_out == 0 || self.ring.len() < 6 {
            return None;
        }
        let total = history.len() + extra.len();
        if total < min_order {
            return None;
        }
        // 1. Arbitrary-length (5..32) Fleet Suffix Automaton recall first: captures long shared
        //    code/schema/boilerplate spans across sessions without 8-gram hash collisions.
        let sam_min = min_order.max(5);
        if let Some((mlen, cont)) = self.sam.query_corpus(&self.ring, history, extra, sam_min, max_out) {
            if mlen >= 8 || cont.len() >= 4 {
                return Some(cont);
            }
        }
        let mut tail = [0i32; 8];
        let want = total.min(8);
        for i in 0..want {
            let gpos = total - want + i;
            tail[i] = if gpos < history.len() {
                history[gpos]
            } else {
                extra[gpos - history.len()]
            };
        }
        let rlen = self.ring.len();
        let mut best: Option<Vec<i32>> = None;
        for &(n, tbl) in &[(8usize, &self.t8), (6usize, &self.t6), (4usize, &self.t4)] {
            if n < min_order || want < n {
                continue;
            }
            let needle = &tail[want - n..want];
            let cand = tbl[Self::hash_n(needle)];
            for &pos32 in &cand {
                let p = pos32 as usize;
                if p >= n && p < rlen && &self.ring[p - n..p] == needle {
                    let mut out = Vec::with_capacity(max_out);
                    let mut cur = p;
                    while cur < rlen && out.len() < max_out {
                        let tok = self.ring[cur];
                        if tok == i32::MIN {
                            break;
                        }
                        out.push(tok);
                        cur += 1;
                    }
                    if out.len() == max_out {
                        return Some(out);
                    }
                    if !out.is_empty() && best.as_ref().map_or(true, |b| out.len() > b.len()) {
                        best = Some(out);
                    }
                }
            }
            if best.as_ref().map_or(false, |b| b.len() >= 4) {
                return best;
            }
        }
        best
    }
}

fn prefill_chunk_size() -> usize {
    let sp4_on = std::env::var("WENFENG_SP4").map(|v| v != "0").unwrap_or(true);
    let max_chunk = if sp4_on { DEFAULT_PREFILL_CHUNK } else { 1024 };
    std::env::var("WENFENG_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(1, max_chunk))
        .unwrap_or(DEFAULT_PREFILL_CHUNK.min(max_chunk))
}

fn interactive_prefill_chunk_size() -> usize {
    let sp4_on = std::env::var("WENFENG_SP4").map(|v| v != "0").unwrap_or(true);
    let max_chunk = if sp4_on { DEFAULT_PREFILL_CHUNK } else { 1024 };
    std::env::var("WENFENG_INTERACTIVE_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(512.min(max_chunk), max_chunk))
        .unwrap_or(INTERACTIVE_PREFILL_CHUNK.min(max_chunk))
}

fn interactive_decode_burst_size() -> usize {
    std::env::var("WENFENG_INTERACTIVE_BURST")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(1, 16))
        .unwrap_or(INTERACTIVE_DECODE_BURST)
}

/// Lightweight structural mask used ONLY on `CrossTurnLoopGuard` `stabilize`/`pivot` turns
/// (zero overhead on normal traffic):
/// 1) During `<think>`, masks out `TOKEN_THINK_END` and `TOKEN_EOS` for the first `min_think_tokens`
///    tokens so a `thinking=false -> true` copy-head lock cannot escape at `thk=0`.
/// 2) Right after `</think>` closes (when `post_think_prefix` is non-empty on `Pivot` turns),
///    forces the canonical DSML tool opener (`<｜DSML｜ calls>\n<｜DSML｜ invoke name="`) token-by-token
///    so the model executes its new tool call instead of stopping mid-task with plain prose + EOS.
#[derive(Debug, Clone)]
pub struct ToolPivotMask {
    pub min_think_tokens: u32,
    pub post_think_prefix: Vec<i32>,
    pub prefix_cursor: usize,
}

impl ToolPivotMask {
    #[inline]
    pub fn new(min_think_tokens: u32, post_think_prefix: Vec<i32>) -> Self {
        Self {
            min_think_tokens,
            post_think_prefix,
            prefix_cursor: 0,
        }
    }

    #[inline]
    pub fn needs_mask_now(&self, in_thinking: bool, thinking_tokens: u32) -> bool {
        if in_thinking {
            thinking_tokens < self.min_think_tokens
        } else {
            self.prefix_cursor < self.post_think_prefix.len()
        }
    }

    #[inline]
    pub fn has_pending_prefix(&self) -> bool {
        self.prefix_cursor < self.post_think_prefix.len()
    }

    pub fn build_mask_words(
        &self,
        in_thinking: bool,
        thinking_tokens: u32,
        vocab: &JsonVocabTable,
    ) -> Vec<u32> {
        let n_words = (vocab.vocab_size + 31) / 32;
        let mut words = vec![0u32; n_words];
        if in_thinking && thinking_tokens < self.min_think_tokens {
            words.fill(u32::MAX);
            for ban in [TOKEN_EOS, wenfeng_guard::TOKEN_THINK_END] {
                if ban >= 0 {
                    let id = ban as usize;
                    if (id >> 5) < words.len() {
                        words[id >> 5] &= !(1u32 << (id & 31));
                    }
                }
            }
        } else if !in_thinking && self.prefix_cursor < self.post_think_prefix.len() {
            let forced = self.post_think_prefix[self.prefix_cursor];
            if forced >= 0 {
                let id = forced as usize;
                if (id >> 5) < words.len() {
                    words[id >> 5] |= 1u32 << (id & 31);
                }
            } else {
                words.fill(u32::MAX);
            }
        } else {
            words.fill(u32::MAX);
        }
        words
    }

    #[inline]
    pub fn advance_committed(&mut self, tok: i32, in_thinking_after: bool) {
        if !in_thinking_after
            && tok != wenfeng_guard::TOKEN_THINK_END
            && self.prefix_cursor < self.post_think_prefix.len()
            && tok == self.post_think_prefix[self.prefix_cursor]
        {
            self.prefix_cursor += 1;
        }
    }
}

/// Returns true when the job requires attaching the GPU JSON vocabulary bitmask,
/// including while `<think>` is open so `TOK_EOS` stays masked out.
#[inline]
pub(crate) fn should_attach_json_vocab_mask(
    prefill_only_state: bool,
    json_fsm: Option<&JsonGrammarFsm>,
) -> bool {
    !prefill_only_state && json_fsm.map_or(false, JsonGrammarFsm::has_vocab_mask)
}

/// Resolves the Arc-cached GPU vocabulary mask words for a job when masking is required.
#[inline]
pub(crate) fn resolve_job_vocab_mask(
    prefill_only_state: bool,
    json_fsm: Option<&JsonGrammarFsm>,
    vocab: &JsonVocabTable,
) -> Option<Arc<Vec<u32>>> {
    if should_attach_json_vocab_mask(prefill_only_state, json_fsm) {
        json_fsm.map(|f| f.build_mask_words_arc(vocab))
    } else {
        None
    }
}

/// Cached zero-allocation GPU vocab mask allowing every token EXCEPT `TOKEN_EOS`, used for
/// strictly 1 decode step immediately after `</think>` closes so the model can never emit a
/// zero-output `</think><EOS>` response (`ch=0, tc=0`).
fn no_eos_mask_arc(vocab_size: usize) -> Arc<Vec<u32>> {
    static CACHE: std::sync::OnceLock<(usize, Arc<Vec<u32>>)> = std::sync::OnceLock::new();
    let (cached_v, mask) = CACHE.get_or_init(|| {
        let n_words = (vocab_size + 31) / 32;
        let mut words = vec![u32::MAX; n_words];
        if TOKEN_EOS >= 0 {
            let id = TOKEN_EOS as usize;
            if (id >> 5) < words.len() {
                words[id >> 5] &= !(1u32 << (id & 31));
            }
        }
        (vocab_size, Arc::new(words))
    });
    if *cached_v == vocab_size {
        Arc::clone(mask)
    } else {
        let n_words = (vocab_size + 31) / 32;
        let mut words = vec![u32::MAX; n_words];
        if TOKEN_EOS >= 0 {
            let id = TOKEN_EOS as usize;
            if (id >> 5) < words.len() {
                words[id >> 5] &= !(1u32 << (id & 31));
            }
        }
        Arc::new(words)
    }
}

#[inline]
fn resolve_job_effective_mask(
    j: &ActiveJob,
    vocab: &JsonVocabTable,
) -> Option<Arc<Vec<u32>>> {
    if j.prefill_only_state {
        return None;
    }
    if let Some(mask) = resolve_job_vocab_mask(false, j.json_fsm.as_ref(), vocab) {
        return Some(mask);
    }
    if let Some(ref pm) = j.pivot_mask {
        let in_t = j.lease.in_thinking();
        let tt = j.lease.thinking_tokens();
        if pm.needs_mask_now(in_t, tt) {
            return Some(Arc::new(pm.build_mask_words(in_t, tt, vocab)));
        }
    }
    if j.need_nonempty_after_think {
        return Some(no_eos_mask_arc(vocab.vocab_size));
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefillSchedCand {
    pub idx: usize,
    pub rem: usize,
    pub fork_snap_pos: usize,
    pub has_vision: bool,
    pub has_json_fsm: bool,
    pub prefill_only_state: bool,
    pub needs_sys_split: bool,
    pub last_progress: Instant,
    pub srtf_wait_turns: u32,
    pub donor_waiters: usize,
    pub priority: u8,
}

/// Decides whether a deferred MemGuard VMM physical-slab `cuMemUnmap` should execute immediately.
/// Avoids stalling active decode streams with a 4-node `cuMemUnmap` unless host RAM falls below the
/// emergency floor (`emergency_floor_mib`, default 512 MiB). Runs immediately on idle gaps.
#[inline]
pub(crate) fn should_run_vmm_reclaim_now(
    has_active_jobs: bool,
    host_avail_mib: Option<u64>,
    emergency_floor_mib: u64,
) -> bool {
    if !has_active_jobs {
        return true;
    }
    host_avail_mib.is_some_and(|avail| avail < emergency_floor_mib)
}

/// Only evict hot unpinned prefix-cache tail blocks during routine 45s idle VMM trim when host
/// RAM is actually below the low-memory threshold (`WENFENG_VMM_IDLE_EVICT_MIB`, default 4096 MiB).
/// When RAM is healthy, `reclaim_memory_head(max_allocated_page(), false)` still unmaps genuinely
/// free tail VMM slabs with ZERO hot prefix cache destruction for sessions with >45s tool gaps!
#[inline]
pub(crate) fn should_evict_prefix_on_idle_trim(
    host_avail_mib: Option<u64>,
    idle_evict_floor_mib: u64,
) -> bool {
    host_avail_mib.is_some_and(|avail| avail < idle_evict_floor_mib)
}

/// Computes the exact common token prefix length between two prompt slices.
#[inline]
pub(crate) fn common_token_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Reconciles In-Flight Live-Donor Prefix Sharing across `active` jobs:
/// 1) Unparks any follower whose donor leader finished, committed `>= donor_target_pos`,
///    cancelled/exited, or exceeded `max_wait`, resetting `reattach_checked = false` so
///    Pass-1 immediately attaches the freshly committed Radix prefix + SWA-128 snapshot.
/// 2) Parks newly arrived long cold jobs (`>= min_shared_tokens`) behind an already in-flight
///    unparked leader sharing `>= min_shared_tokens` uncached block-aligned prefix tokens with
///    the same `kv_salt`, eliminating redundant cold prefills during simultaneous multi-agent bursts.
/// Guarantees acyclic depth <= 1 (leaders with parked followers are never parked).
fn reconcile_live_donor_waiters(
    active: &mut [ActiveJob],
    now: Instant,
    min_shared_tokens: usize,
    max_wait: Duration,
) {
    // 1. Unpark followers whose leader has satisfied the target, exited, or timed out.
    for i in 0..active.len() {
        let Some(leader_slot) = active[i].donor_leader_slot else {
            continue;
        };
        let target_pos = active[i].donor_target_pos;
        let waited_too_long = active[i]
            .donor_waited_since
            .is_some_and(|t0| now.saturating_duration_since(t0) >= max_wait);
        let leader_done_or_gone = match active.iter().find(|l| l.slot_id == leader_slot) {
            None => true,
            Some(l) => {
                l.cancel.load(Ordering::Acquire)
                    || l.ready_to_decode
                    || l.donor_leader_slot.is_some()
                    || l.prefill_cursor >= target_pos
            }
        };
        if leader_done_or_gone || waited_too_long {
            active[i].donor_leader_slot = None;
            active[i].donor_target_pos = 0;
            active[i].donor_waited_since = None;
            active[i].reattach_checked = false;
            active[i].last_prefill_progress = now;
        }
    }

    if min_shared_tokens == 0 || active.len() < 2 {
        return;
    }

    // 2. Park eligible fresh cold long prompts behind an already in-flight unparked leader.
    for i in 0..active.len() {
        let f_slot = active[i].slot_id;
        if active[i].ready_to_decode
            || active[i].cancel.load(Ordering::Acquire)
            || active[i].donor_leader_slot.is_some()
            || active[i].prefill_cursor != active[i].bridge_start_pos
            || !active[i].vision_spans.is_empty()
            || active[i].prefill_only_state
            || active[i].prompt_len < min_shared_tokens + PREFIX_BLOCK_TOKENS
        {
            continue;
        }
        // Never park a job that already serves as another job's donor leader.
        if active.iter().any(|w| w.donor_leader_slot == Some(f_slot)) {
            continue;
        }
        let f_cur = active[i].prefill_cursor;
        let f_salt = active[i].plugin.kv_salt;
        let f_ptarget = active[i].prefix_target;
        let mut best_leader: Option<(usize, usize, i32)> = None; // (shared_aligned, leader_cur, leader_slot)
        for l_idx in 0..active.len() {
            if l_idx == i {
                continue;
            }
            let l = &active[l_idx];
            if l.ready_to_decode
                || l.cancel.load(Ordering::Acquire)
                || l.donor_leader_slot.is_some()
                || !l.vision_spans.is_empty()
                || l.plugin.kv_salt != f_salt
                || l.prefix_target < min_shared_tokens
            {
                continue;
            }
            // Strict total order breaks symmetry when identical prompts arrive in the same burst:
            // job with higher prefill_cursor (or lower index on tie) is always the leader.
            if l.prefill_cursor < f_cur || (l.prefill_cursor == f_cur && l_idx > i) {
                continue;
            }
            let shared_raw = common_token_prefix_len(
                &l.history[..l.prompt_len],
                &active[i].history[..active[i].prompt_len],
            );
            let cap = shared_raw.min(l.prefix_target).min(f_ptarget);
            let shared_aligned = (cap / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
            if shared_aligned >= min_shared_tokens
                && shared_aligned > f_cur
                && l.prefill_cursor < shared_aligned
            {
                let cand = (shared_aligned, l.prefill_cursor, l.slot_id);
                if best_leader.map_or(true, |b| (cand.0, cand.1) > (b.0, b.1)) {
                    best_leader = Some(cand);
                }
            }
        }
        if let Some((shared_aligned, _, leader_slot)) = best_leader {
            active[i].donor_leader_slot = Some(leader_slot);
            active[i].donor_target_pos = shared_aligned;
            active[i].donor_waited_since = Some(now);
        }
    }
}

/// Returns true when a waiting prefill job is eligible for packed `LM_HEAD_SLOT_ENDS` batching
/// under the configured `max_pack_m` cap.
#[inline]
pub(crate) fn is_packable_short_prefill(c: &PrefillSchedCand, max_pack_m: usize) -> bool {
    c.rem > 0
        && c.rem <= max_pack_m.min(1024)
        && c.fork_snap_pos == 0
        && !c.has_vision
        && !c.has_json_fsm
        && !c.prefill_only_state
        && !c.needs_sys_split
}

/// Decides whether a single newly-arrived packable short/medium prefill (`rem <= 1024`) should
/// briefly defer while active decode streams are running so peer requests arriving within
/// `coalesce_wait_ms` can pack into one `LM_HEAD_SLOT_ENDS` batch instead of repeatedly interrupting
/// decode with serial 1-slot prefills. Returns `false` immediately when no decode is active, when
/// `>= 2` packable jobs are already ready, when any non-packable job is waiting, or once `coalesce_wait_ms` elapses.
#[inline]
pub(crate) fn should_defer_solo_short_prefill_for_pack(
    has_ready_decode: bool,
    sched_cands_len: usize,
    packed_jobs_len: usize,
    solo_rem: usize,
    solo_wait_elapsed: Duration,
    coalesce_wait_ms: u64,
) -> bool {
    has_ready_decode
        && coalesce_wait_ms > 0
        && sched_cands_len == 1
        && packed_jobs_len == 1
        && solo_rem > 128
        && solo_wait_elapsed < Duration::from_millis(coalesce_wait_ms)
}

/// Plans packed short prefill batching vs starvation-bounded SRTF rescue without leaving a `257..=1024`
/// starvation black hole when `max_pack_m` is 256. Promotes any non-packable job that exceeds either
/// `1200ms` wall-clock wait OR `srtf_starve_turns` scheduler turns (prioritizing active live-donor leaders).
pub(crate) fn plan_short_pack_and_starvation(
    cands: &[PrefillSchedCand],
    max_pack_m: usize,
    now: Instant,
    srtf_starve_turns: u32,
) -> (Vec<usize>, usize, Option<usize>) {
    let mut pack_cands: Vec<(Instant, usize, usize)> = Vec::new();
    for c in cands {
        if is_packable_short_prefill(c, max_pack_m) {
            pack_cands.push((c.last_progress, c.rem, c.idx));
        }
    }
    pack_cands.sort_by_key(|&(ts, rem, _)| (ts, rem));
    let mut packed_jobs = Vec::new();
    let mut packed_total_m = 0usize;
    for (_, rem, idx) in pack_cands {
        if packed_total_m + rem <= max_pack_m {
            packed_jobs.push(idx);
            packed_total_m += rem;
        }
    }
    // Break multi-long-prefill mutual-starvation livelock WITHOUT allowing infinite starvation (#67):
    // 1) Hard turn-bound rescue (`srtf_wait_turns >= srtf_starve_turns`) is ALWAYS honored for ANY
    //    candidate (short or long) so neither a long prefill under continuous short arrivals NOR a
    //    solo short chat behind a donor leader can ever starve indefinitely.
    // 2) Soft wall-clock rescue (`>= 1200ms` while `< srtf_starve_turns`) yields to an already-waiting
    //    short pack so 2+ huge prefills (600K+) cannot mutually livelock and delay interactive chats!
    let hard_starved_pidx = cands
        .iter()
        .filter(|c| c.srtf_wait_turns >= srtf_starve_turns)
        .max_by_key(|c| {
            (
                c.donor_waiters > 0,
                c.srtf_wait_turns,
                now.saturating_duration_since(c.last_progress),
            )
        })
        .map(|c| c.idx);
    let short_already_yielded = cands.iter().any(|c| {
        is_packable_short_prefill(c, max_pack_m)
            && (c.srtf_wait_turns >= 1
                || now.saturating_duration_since(c.last_progress) >= Duration::from_millis(1200))
    });
    let starved_pidx = hard_starved_pidx.or_else(|| {
        if short_already_yielded {
            None
        } else {
            cands
                .iter()
                .filter(|c| {
                    !is_packable_short_prefill(c, max_pack_m)
                        && now.saturating_duration_since(c.last_progress) >= Duration::from_millis(1200)
                })
                .max_by_key(|c| {
                    (
                        c.donor_waiters > 0,
                        c.srtf_wait_turns,
                        now.saturating_duration_since(c.last_progress),
                    )
                })
                .map(|c| c.idx)
        }
    });
    (packed_jobs, packed_total_m, starved_pidx)
}

/// Selects the next single-slot prefill candidate under Priority + Starvation-Bounded SRTF with Live-Donor boost:
/// 1) Rescued starved job first (`starved_pidx`)
/// 2) Short interactive prefills (`rem <= 1024`) and active live-donor leaders (`donor_waiters > 0`)
///    ahead of non-donor long prefills (so a 600K donor never starves a solo short chat!)
/// 3) Higher request priority (`Critical=0 < Interactive=1 < Worker=2 < Background=3`)
/// 4) Exact Shortest-Remaining-Tokens-First (`rem`), tie-broken by arrival index `idx`.
pub(crate) fn select_srtf_prefill_idx(
    cands: &[PrefillSchedCand],
    starved_pidx: Option<usize>,
) -> Option<usize> {
    starved_pidx.or_else(|| {
        cands
            .iter()
            .min_by_key(|c| (c.rem > 1024 && c.donor_waiters == 0, c.priority, c.rem, c.idx))
            .map(|c| c.idx)
    })
}

/// Pure-integer Q16 (1.0 == 65536) Multi-Slot Unequal Draft-Row Allocator (zero floats, NaN-immune).
/// Given each slot's geometric single-token acceptance probability `p_q16[i]` (in `[0, 65536]`)
/// and maximum available draft count `avail_k[i]`, greedily allocates draft rows up to `total_budget`
/// to whichever slot maximizes marginal expected acceptance `p_q16[i]^k`, stopping once marginal
/// gain falls below `min_marginal_q16` (default ~0.04 = 2621). Guarantees high-confidence code slots
/// keep full width while low-confidence prose slots in the same batch shed wasted verify rows.
pub(crate) fn allocate_batch_draft_widths_q16(
    p_q16: &[u32],
    avail_k: &[usize],
    total_budget: usize,
    min_marginal_q16: u32,
) -> Vec<usize> {
    let n = p_q16.len().min(avail_k.len());
    let mut alloc = vec![0usize; n];
    // surv[i] holds p_i^(alloc[i] + 1) in Q16: marginal expected tokens gained by adding 1 more draft to slot i.
    let mut surv: Vec<u32> = (0..n).map(|i| p_q16[i].min(65_536)).collect();
    let mut used = 0usize;
    while used < total_budget {
        let mut best_i: Option<usize> = None;
        let mut best_gain = min_marginal_q16;
        for i in 0..n {
            if alloc[i] >= avail_k[i] {
                continue;
            }
            let g = surv[i];
            let better = match best_i {
                None => g >= best_gain,
                Some(bi) => g > best_gain || (g == best_gain && alloc[i] < alloc[bi]),
            };
            if better {
                best_i = Some(i);
                best_gain = g;
            }
        }
        let Some(bi) = best_i else {
            break;
        };
        alloc[bi] += 1;
        used += 1;
        let next_s = ((surv[bi] as u64).saturating_mul(p_q16[bi].min(65_536) as u64)) >> 16;
        surv[bi] = next_s as u32;
    }
    alloc
}

/// Converts a slot's observed accepted-tokens-per-step EMA into a bounded Q16 single-token acceptance
/// probability `p_q16 = clamp((acc - 1) / acc, 0.25, 0.90)` without NaN propagation.
#[inline]
pub(crate) fn acc_ema_to_p_q16(acc_ema: f32, decoded: u32) -> u32 {
    if decoded < 6 || !acc_ema.is_finite() {
        return 45_875; // 0.70 Q16 neutral cold-start prior
    }
    let a = acc_ema.clamp(1.0, 10.0);
    let p = ((a - 1.0) / a).clamp(0.25, 0.90);
    (p * 65_536.0) as u32
}

/// Zero-allocation 32-bucket empirical-Bayes EWMA online verify-step cost calibrator (~1.1 KiB).
/// Upgrades in v1.29.0:
/// - **3-sample inline median filter** suppresses single-step RDMA/OS jitter spikes before EWMA.
/// - **Two-sided Page-Hinkley drift detector** detects persistent thermal/workload regime shifts
///   and boosts EWMA learning rate (`0.10 -> 0.35`) so cost slopes re-converge in ~3 steps.
/// - **1% safe exploration (`LOOK_SHARE`)** periodically relaxes the marginal threshold by `-10%`
///   so buckets never get permanently locked into conservative draft widths (100% 0-ULP lossless!).
pub(crate) struct StepCostCalibrator {
    cost_us: [f32; 32],
    samples: [u16; 32],
    med_ring: [[f32; 3]; 32],
    med_idx: [u8; 32],
    ph_mean: [f32; 32],
    ph_pos: [f32; 32],
    ph_neg: [f32; 32],
    drift_resets: u32,
    eval_ticks: u64,
}

impl StepCostCalibrator {
    #[inline]
    fn prior_us(b: usize) -> f32 {
        14_000.0 + (b as f32) * 1_650.0
    }

    pub(crate) fn new() -> Self {
        let mut cost_us = [0.0f32; 32];
        for (i, slot) in cost_us.iter_mut().enumerate() {
            *slot = Self::prior_us(i);
        }
        Self {
            cost_us,
            samples: [0u16; 32],
            med_ring: [[0.0f32; 3]; 32],
            med_idx: [0u8; 32],
            ph_mean: cost_us,
            ph_pos: [0.0f32; 32],
            ph_neg: [0.0f32; 32],
            drift_resets: 0,
            eval_ticks: 0,
        }
    }

    #[inline]
    fn bucket(m: usize) -> usize {
        m.saturating_sub(1).min(511) / 16
    }

    #[inline]
    fn median3(a: f32, b: f32, c: f32) -> f32 {
        a.max(b).min(a.min(b).max(c))
    }

    /// Observes a short/normal-context verify step (`max_pos < 8192`) so long-context (64K..1M)
    /// indexer/attention steps never contaminate short-context `C=4..C=32` cost slopes.
    pub(crate) fn observe(&mut self, m: usize, us: u64, max_pos: i32) {
        if m == 0 || max_pos >= 8192 || !(1_000..=500_000).contains(&us) {
            return;
        }
        let b = Self::bucket(m);
        let raw = us as f32;
        let slot_idx = (self.med_idx[b] as usize) % 3;
        self.med_ring[b][slot_idx] = raw;
        self.med_idx[b] = ((slot_idx + 1) % 3) as u8;

        let filtered = if self.samples[b] >= 2 {
            Self::median3(self.med_ring[b][0], self.med_ring[b][1], self.med_ring[b][2])
        } else {
            raw
        };

        let cur = self.cost_us[b];
        let mut drifted = false;
        if self.samples[b] >= 4 {
            let pm = self.ph_mean[b].max(1_000.0);
            let delta = pm * 0.06;
            let lambda = pm * 0.55;
            let diff = filtered - pm;
            self.ph_pos[b] = (self.ph_pos[b] + diff - delta).max(0.0);
            self.ph_neg[b] = (self.ph_neg[b] - diff - delta).max(0.0);
            if self.ph_pos[b] > lambda || self.ph_neg[b] > lambda {
                drifted = true;
                self.drift_resets = self.drift_resets.saturating_add(1);
                self.ph_pos[b] = 0.0;
                self.ph_neg[b] = 0.0;
                self.ph_mean[b] = filtered;
            } else {
                self.ph_mean[b] = pm * 0.92 + filtered * 0.08;
            }
        } else {
            self.ph_mean[b] = if self.samples[b] == 0 {
                filtered
            } else {
                self.ph_mean[b] * 0.65 + filtered * 0.35
            };
        }

        let obs = if drifted {
            filtered
        } else if self.samples[b] >= 2 {
            filtered.clamp(cur * 0.70, cur * 1.40)
        } else {
            filtered
        };
        let alpha = if drifted {
            0.35
        } else if self.samples[b] < 4 {
            0.30
        } else {
            0.10
        };
        self.cost_us[b] = cur * (1.0 - alpha) + obs * alpha;
        self.samples[b] = self.samples[b].saturating_add(1);
    }

    pub(crate) fn recommended_min_marginal_q16(&self, b_dec: usize, slot_k_cap: usize) -> u32 {
        // Monotonic per-tier marginal yield floor: avoids the legacy C=6..15 (0.18) double-pruning
        // cliff that starved C=8 down to K=1..2 and made C=8 slower than C=4!
        let base_q16: u32 = if b_dec >= 6 {
            6_554  // ~0.10
        } else {
            5_243  // ~0.08
        };
        let ref_k = slot_k_cap.clamp(1, 5);
        let b_lo = Self::bucket(b_dec.max(1));
        let b_hi = Self::bucket(b_dec.saturating_mul(ref_k + 1).max(1));
        // Skip cross-regime calibration when `b_lo == 0 && b_hi == 1` (`C<=5`): bucket 0 (`M<=16`)
        // runs FP4/FP6 small-M decode kernels while bucket 1 (`M=17..32`) runs 1-pass M32 BINV=1 TC,
        // so `c[1] - c[0]` reflects the precision-tier step rather than per-draft marginal cost!
        if b_hi <= b_lo
            || (b_lo == 0 && b_hi == 1)
            || self.samples[b_lo] < 3
            || self.samples[b_hi] < 3
        {
            return base_q16;
        }
        let c_lo = self.cost_us[b_lo].max(1_000.0);
        let c_hi = self.cost_us[b_hi].max(c_lo);
        let p_lo = Self::prior_us(b_lo);
        let p_hi = Self::prior_us(b_hi);
        let prior_rel = ((p_hi - p_lo) / p_lo).max(0.05);
        let meas_rel = (c_hi - c_lo) / c_lo;
        // Compare against this bucket pair's OWN prior relative slope (not a fixed 0.09/step),
        // keeping `C=4/8/16/32` immune to cross-bucket draft-width starvation!
        let scale = (meas_rel / prior_rel).clamp(0.80, 1.15);
        ((base_q16 as f32) * scale).round().clamp(4_096.0, 16_384.0) as u32
    }

    /// Live coordinator wrapper with 1% safe exploration (`LOOK_SHARE`): every 100th step gently
    /// relaxes the marginal threshold by `-10%` so draft widths can escape local minima.
    pub(crate) fn recommended_min_marginal_q16_live(&mut self, b_dec: usize, slot_k_cap: usize) -> u32 {
        let base = self.recommended_min_marginal_q16(b_dec, slot_k_cap);
        self.eval_ticks = self.eval_ticks.wrapping_add(1);
        if self.eval_ticks % 100 == 0 {
            ((base as u64 * 9) / 10).max(4_096) as u32
        } else {
            base
        }
    }

    #[cfg(test)]
    pub(crate) fn drift_resets(&self) -> u32 {
        self.drift_resets
    }
}

/// Zero-allocation 8-bin Monotonic Pool-Adjacent-Violators (PAV) Confidence Calibrator (~160 B).
/// Maps raw per-slot geometric survival estimate `p_q16` (`[0.25 .. 0.90]`) to empirically calibrated
/// monotonic acceptance probability using isotonic regression + empirical-Bayes shrinkage (`n / (n + 16)`)
/// so cold start equals exact raw `p_q16` and warm steps adapt to real workload acceptance (0-ULP!).
pub(crate) struct ConfidenceCalibrator {
    trials: [f32; 8],
    accepts: [f32; 8],
    iso_q16: [u32; 8],
    dirty: bool,
}

impl ConfidenceCalibrator {
    const P_MIN: f32 = 0.25;
    const P_SPAN: f32 = 0.65; // [0.25 .. 0.90]

    pub(crate) fn new() -> Self {
        let mut iso_q16 = [0u32; 8];
        for (i, slot) in iso_q16.iter_mut().enumerate() {
            let mid = Self::P_MIN + ((i as f32 + 0.5) / 8.0) * Self::P_SPAN;
            *slot = (mid * 65_536.0).round() as u32;
        }
        Self {
            trials: [0.0f32; 8],
            accepts: [0.0f32; 8],
            iso_q16,
            dirty: false,
        }
    }

    #[inline]
    fn bin_for(p_q16: u32) -> usize {
        let p = (p_q16 as f32) / 65_536.0;
        let norm = ((p - Self::P_MIN) / Self::P_SPAN).clamp(0.0, 0.999_999);
        (norm * 8.0) as usize
    }

    /// Observes a neural draft step (`k_draft` drafted tokens, `n_draft_acc` accepted draft tokens)
    /// with gentle exponential decay so the 8-bin isotonic curve tracks live workload shifts.
    pub(crate) fn observe(&mut self, raw_p_q16: u32, k_draft: usize, n_draft_acc: usize) {
        if k_draft == 0 {
            return;
        }
        let b = Self::bin_for(raw_p_q16);
        let decay = if self.trials[b] > 256.0 { 0.95 } else { 1.0 };
        self.trials[b] = self.trials[b] * decay + (k_draft as f32);
        self.accepts[b] = self.accepts[b] * decay + (n_draft_acc.min(k_draft) as f32);
        self.dirty = true;
    }

    fn recompute_pav(&mut self) {
        // Pool-Adjacent-Violators (PAV) with empirical-Bayes prior (weight 16.0 per bin):
        // guarantees non-decreasing calibrated acceptance probabilities across bins 0..7.
        let mut blk_sum = [0.0f32; 8];
        let mut blk_wt = [0.0f32; 8];
        let mut blk_len = [0usize; 8];
        let mut n_blk = 0usize;
        for i in 0..8 {
            let prior = Self::P_MIN + ((i as f32 + 0.5) / 8.0) * Self::P_SPAN;
            let prior_w = 16.0f32;
            let w = self.trials[i] + prior_w;
            let s = self.accepts[i] + prior * prior_w;
            blk_sum[n_blk] = s;
            blk_wt[n_blk] = w;
            blk_len[n_blk] = 1;
            n_blk += 1;
            while n_blk >= 2 {
                let prev_v = blk_sum[n_blk - 2] / blk_wt[n_blk - 2];
                let cur_v = blk_sum[n_blk - 1] / blk_wt[n_blk - 1];
                if prev_v > cur_v {
                    blk_sum[n_blk - 2] += blk_sum[n_blk - 1];
                    blk_wt[n_blk - 2] += blk_wt[n_blk - 1];
                    blk_len[n_blk - 2] += blk_len[n_blk - 1];
                    n_blk -= 1;
                } else {
                    break;
                }
            }
        }
        let mut dst = 0usize;
        for b in 0..n_blk {
            let val = (blk_sum[b] / blk_wt[b]).clamp(0.25, 0.90);
            let q16 = (val * 65_536.0).round() as u32;
            for _ in 0..blk_len[b] {
                self.iso_q16[dst] = q16;
                dst += 1;
            }
        }
        self.dirty = false;
    }

    pub(crate) fn calibrate_p_q16(&mut self, raw_p_q16: u32) -> u32 {
        let b = Self::bin_for(raw_p_q16);
        if self.trials[b] < 8.0 {
            return raw_p_q16;
        }
        if self.dirty {
            self.recompute_pav();
        }
        // Blend 70% raw per-slot EMA + 30% calibrated PAV bin so individual slots stay responsive
        // while systematic over/under-confidence is corrected monotonically.
        let iso = self.iso_q16[b];
        ((raw_p_q16 as u64 * 7 + iso as u64 * 3) / 10) as u32
    }

    #[cfg(test)]
    pub(crate) fn iso_bins_q16(&mut self) -> [u32; 8] {
        if self.dirty {
            self.recompute_pav();
        }
        self.iso_q16
    }
}

/// Bounds wide multi-slot copy/prediction verify width (`K <= 31`) when a freshly prefilled short
/// interactive sibling (`decoded <= 8`, non-copy) shares the batch, preventing head-of-line stalls.
#[inline]
pub(crate) fn adaptive_multi_copy_cap(
    max_verify_rows: usize,
    b_dec: usize,
    has_short_interactive_sibling: bool,
) -> usize {
    let b = b_dec.max(1);
    let raw = (max_verify_rows / b)
        .saturating_sub(1)
        .clamp(1, MAX_SPEC_MULTI_COPY_K);
    if has_short_interactive_sibling {
        let hol_cap = (192 / b).clamp(4, 15);
        raw.min(hol_cap)
    } else {
        raw
    }
}

/// Computes the optimal lossless D-Spark proposal `inv_temp` for a slot's `SlotSampleCfg` (Issue #40 #4).
/// - For `T <= 0` or `top_k == 1` (exact greedy), returns `0.0`.
/// - For full-vocab sampling (`top_p >= 0.9999 && top_k == 0`), returns exact `1.0 / T` for 0-KL Coupled Gumbel-Max.
/// - For truncated nucleus/top-k sampling (`top_p < 1.0 || top_k > 0`), sharpens the draft proposal
///   into the target's truncated support (target verification always draws from the exact target distribution,
///   preserving strict KL=0 losslessness while boosting draft hit rate).
#[inline]
pub(crate) fn draft_inv_temp_for_cfg(cfg: SlotSampleCfg) -> f32 {
    if cfg.temperature <= 0.0 || cfg.top_k == 1 {
        return 0.0f32;
    }
    if (cfg.top_k > 0 && cfg.top_k <= 2) || (cfg.top_p.is_finite() && cfg.top_p <= 0.15) {
        return 0.0f32;
    }
    let mut scale = 1.0f32;
    if cfg.top_p.is_finite() && cfg.top_p < 0.9999 {
        scale = scale.min(cfg.top_p.clamp(0.35, 1.0));
    }
    if cfg.top_k > 2 && cfg.top_k <= 32 {
        let k_scale = ((cfg.top_k as f32).ln() / 64.0f32.ln()).clamp(0.45, 0.95);
        scale = scale.min(k_scale);
    }
    1.0f32 / (cfg.temperature * scale).clamp(1e-4, 4.0)
}

/// Applies a prefix reattach result and synchronizes updated GPU page tables, optional exact-tail
/// KV pages, and optional SWA snapshot. Returns `Err` if reattach or GPU sync fails so the caller
/// handles it cleanly without keeping a dangling page-table alias.
fn apply_reattach_with<T>(
    job: &mut ActiveJob,
    reattach_res: Result<Option<PrefixMatch>, &'static str>,
    ctx: &mut T,
    sync_pt: fn(&mut T, i32, &[Vec<i32>; NUM_KV_SOURCES]) -> Result<(), String>,
    copy_kv: fn(&mut T, &[(i32, i32)]) -> Result<(), String>,
    load_snap: fn(&mut T, i32, i32) -> Result<(), String>,
) -> Result<(), String> {
    let maybe_pm = reattach_res.map_err(|e| e.to_string())?;
    let Some(new_pm) = maybe_pm else {
        return Ok(());
    };
    let pt = job.lease.snapshot_page_tables();
    sync_pt(ctx, job.slot_id, &pt)?;
    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
    let short_n = new_pm.short_kv_copy_len as usize;
    if short_n > 0 {
        copy_kv(ctx, &new_pm.short_kv_copy[..short_n])?;
    }
    if let Some(snap_id) = new_pm.swa_snap_id {
        load_snap(ctx, job.slot_id, snap_id)?;
        job.reattach_checked = true;
    }
    job.readonly_kv_end = new_pm.readonly_kv_end;
    job.fork_snap_pos = new_pm.fork_snap_pos;
    if new_pm.exact_hidden_replay && !job.prefill_only_state && new_pm.swa_snap_id.is_some() {
        job.exact_replay_snap_id = new_pm.swa_snap_id;
        job.bridge_start_pos = job.prompt_len;
        job.prefill_cursor = job.prompt_len;
    } else {
        job.exact_replay_snap_id = None;
        job.bridge_start_pos = new_pm.prefill_start_tokens.min(job.prompt_len.saturating_sub(1));
        job.prefill_cursor = job.bridge_start_pos;
    }
    let new_cur = job.prefill_cursor;
    job.vision_spans.retain(|(sp_start, sp_len, _)| {
        image_needs_vit_encoding(*sp_start, *sp_len, new_cur)
    });
    job.pending_vision_images.retain(|(sp_start, img)| {
        image_needs_vit_encoding(*sp_start, img.total_llm_tokens(), new_cur)
    });
    Ok(())
}

pub enum GpuCommand {
    Infer(GpuJob),
    StateSave {
        snap_name: String,
        slot: i32,
        snap_id: i32,
        page_tables: [Vec<i32>; NUM_KV_SOURCES],
        reply_tx: Sender<Result<u64, String>>,
    },
    StateLoad {
        snap_name: String,
        slot: i32,
        snap_id: i32,
        page_tables: [Vec<i32>; NUM_KV_SOURCES],
        reply_tx: Sender<Result<u64, String>>,
    },
    LoadLora {
        adapter_id: i32,
        bundle: LoadedLoraBundle,
        reply_tx: Sender<Result<(), String>>,
    },
    UnloadLora {
        adapter_id: i32,
        reply_tx: Sender<Result<(), String>>,
    },
    LoadGlp {
        profile_id: i32,
        bundle: LoadedGlpBundle,
        reply_tx: Sender<Result<(), String>>,
    },
    UnloadGlp {
        profile_id: i32,
        reply_tx: Sender<Result<(), String>>,
    },
    EvalNll {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        cont_ids: Vec<i32>,
        decode_ref: bool,
        use_ced: bool,
        reply_tx: Sender<Result<NllEvalResult, String>>,
    },
    ProbeHidden {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        reply_tx: Sender<Result<Vec<f32>, String>>,
    },
    EvalPromptLogprobs {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        plugin: PluginBinding,
        reply_tx: Sender<Result<(Vec<Option<f64>>, i32, f64), String>>,
    },
    /// Wakes an idle GPU coordinator immediately to run VMM physical-slab reclamation.
    ReclaimMemory,
    /// Initiates graceful drain: finishes all currently active requests, flushes SpecMem,
    /// broadcasts cluster shutdown, and signals `ack_tx` before returning.
    GracefulShutdown(Sender<()>),
}

const VALID_VOCAB_LIMIT: i32 = 129_280;
const RUNAWAY_SPEC_STREAK_LIMIT: u32 = 96;
const RUNAWAY_NGRAM_LEN: usize = 32;
const RUNAWAY_NGRAM_REPEAT_LIMIT: u16 = 24;
const RUNAWAY_NGRAM_WINDOW_GAP: u32 = 512;

static NUMERIC_INCIDENT_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_incident_hex() -> u64 {
    let seq = NUMERIC_INCIDENT_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = ts ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Checks for a soft word-trigram reasoning loop every 256 thinking tokens once `thinking_tokens >= 4096`.
/// If detected, rewrites `*tok = TOKEN_THINK_END` in-place (zero resubmit, zero hot-path overhead on
/// normal reasoning) so the model pivots cleanly into the final answer instead of looping indefinitely.
fn maybe_soft_pivot_reasoning_loop(
    j: &mut ActiveJob,
    tok: &mut i32,
    json_vocab: &JsonVocabTable,
    metrics: &ServerMetrics,
) -> bool {
    if j.force_close_think_next {
        j.force_close_think_next = false;
        if j.lease.in_thinking() {
            *tok = wenfeng_guard::TOKEN_THINK_END;
            j.lease.force_exit_thinking(metrics);
            return true;
        }
    }
    if !j.loop_guard || !j.lease.in_thinking() || *tok == wenfeng_guard::TOKEN_THINK_END || *tok == TOKEN_EOS {
        return false;
    }
    let tt = j.lease.thinking_tokens();
    let (min_tt, max_dup) = if j.prompt_len > 131_072 { (1536, 0.58) } else { (4096, 0.72) };
    if tt < min_tt || (tt & 255) != 0 {
        return false;
    }
    let start = j.history.len().saturating_sub(512).max(j.prompt_len);
    if j.history.len().saturating_sub(start) < 128 {
        return false;
    }
    let mut raw = Vec::with_capacity(2048);
    for &t in &j.history[start..] {
        if let Some(bytes) = json_vocab.tok_bytes.get(t as usize) {
            raw.extend_from_slice(bytes);
        }
    }
    let tail_text = String::from_utf8_lossy(&raw);
    if wenfeng_guard::check_reasoning_trigram_loop(&tail_text, 64, max_dup) {
        *tok = wenfeng_guard::TOKEN_THINK_END;
        j.lease.force_exit_thinking(metrics);
        eprintln!(
            "[WenFeng SoftLoopGuard] slot={} thinking_tokens={tt}: word-trigram loop pivoted in-place to </think>",
            j.slot_id
        );
        return true;
    }
    false
}

/// Handles a `RunawayDetector` hit without abruptly killing a request that is still inside `<think>`:
/// - If still in `<think>` (first time per request, with remaining token budget), schedules an immediate
///   in-place `</think>` soft-pivot on the next token and resets `RunawayDetector` so the model exits
///   thinking cleanly and emits its answer / tool call instead of an empty `out=0, tc=0` abort.
/// - If already in the answer phase (or after a thinking pivot already occurred), terminates cleanly.
/// Returns `true` iff the request must be terminated now (`LoopDetected`).
fn handle_runaway_or_pivot_think(j: &mut ActiveJob, metrics: &ServerMetrics, phase: &str) -> bool {
    if j.lease.in_thinking()
        && !j.runaway_pivoted_think
        && !j.ignore_eos
        && j.decoded + 4 < j.max_tokens
    {
        j.runaway_pivoted_think = true;
        j.force_close_think_next = true;
        j.runaway = RunawayDetector::default();
        eprintln!(
            "[WenFeng RunawayGuard] slot={} pos={}: thinking-phase loop ({phase}) -> soft-pivoting to </think> instead of empty abort",
            j.slot_id,
            j.history.len()
        );
        return false;
    }
    metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
    metrics.guard_loop_triggers_runaway.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "[WenFeng RunawayGuard] slot={} pos={}: terminating looping {phase}",
        j.slot_id,
        j.history.len()
    );
    true
}

/// Surgical per-request numerical fault isolation: if any decode/prefill/spec path emits an out-of-range
/// sentinel token (`-1` from GPU NaN/Inf/residual blowup guard), quarantine ONLY that request and purge
/// its shared prefix blocks without impacting other concurrent slots.
fn quarantine_if_corrupt_token(job: &mut ActiveJob, tok: i32, phase: &str) -> bool {
    if (0..VALID_VOCAB_LIMIT).contains(&tok) {
        return false;
    }
    let incident = next_incident_hex();
    let purged = job.lease.taint_and_purge_prefixes();
    eprintln!(
        "[WenFeng NumericGuard] incident={incident:016x} phase={phase} slot={} pos={} invalid_tok={tok}: quarantined request and purged {purged} prefix blocks",
        job.slot_id,
        job.history.len()
    );
    let _ = job.out_tx.send(GpuTokenEvent::Error);
    true
}

/// Lightweight per-request runaway loop detector (zero hot-path heap allocations).
/// Catches two degenerate generation loops before a single request pins a slot for hundreds of seconds:
/// 1) Sustained full-width speculative lock-in (`>= 96` consecutive full-accept steps of `>= 8` tokens)
///    on SELF-GENERATED repeated tokens (NEVER penalizing legitimate file rewrites copying any part of
///    the user's prompt, even after quoting the bottom of a file during `<think>`!).
/// 2) Tightly-clustered non-overlapping repetition of any 32-token fingerprint `>= 16` times within a
///    bounded sliding window (`gap <= 512`, `>= 512` looped tokens) — eliminating false positives on
///    multi-file or large-file code edits.
#[derive(Clone)]
pub(crate) struct RunawayDetector {
    full_spec_streak: u32,
    prompt_copy_cursor: usize,
    /// 32-set × 4-way associative heavy-hitter table `(fp, count, last_end_pos)` (2 KiB, zero heap).
    /// Replacing only the lowest-count (oldest on tie) way prevents transient hashes from evicting loops.
    ngram_table: [(u64, u16, u32); 128],
}

impl Default for RunawayDetector {
    fn default() -> Self {
        Self {
            full_spec_streak: 0,
            prompt_copy_cursor: 0,
            ngram_table: [(0, 0, 0); 128],
        }
    }
}

impl RunawayDetector {
    fn fingerprint_ngram(slice: &[i32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in slice {
            h ^= (t as u32) as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h | 1 // keep non-zero so 0 denotes empty slot
    }

    fn find_subslice(hay: &[i32], needle: &[i32]) -> Option<usize> {
        if needle.is_empty() || needle.len() > hay.len() {
            return None;
        }
        let first = needle[0];
        let limit = hay.len() - needle.len();
        for i in 0..=limit {
            if hay[i] == first && &hay[i..i + needle.len()] == needle {
                return Some(i);
            }
        }
        None
    }

    /// Returns `true` if `needle` appears in `prompt` (fast path from `prompt_copy_cursor`,
    /// falling back to scanning `prompt[..cursor]` so rewriting a read file from line 1 after
    /// quoting the end of the file in `<think>` is NEVER misclassified as a loop!).
    fn is_prompt_copy(&mut self, prompt: &[i32], needle: &[i32]) -> bool {
        if needle.len() < 4 || needle.len() > prompt.len() {
            return false;
        }
        if self.prompt_copy_cursor + needle.len() <= prompt.len() {
            if let Some(rel) = Self::find_subslice(&prompt[self.prompt_copy_cursor..], needle) {
                self.prompt_copy_cursor += rel + needle.len();
                return true;
            }
        }
        let prefix_end = (self.prompt_copy_cursor + needle.len().saturating_sub(1)).min(prompt.len());
        if let Some(pos) = Self::find_subslice(&prompt[..prefix_end], needle) {
            self.prompt_copy_cursor = pos + needle.len();
            return true;
        }
        false
    }

    /// Observes a committed decode step (1 or more tokens). Returns `true` if a runaway loop is detected.
    #[cfg(test)]
    pub(crate) fn observe_step(
        &mut self,
        history: &[i32],
        prompt_len: usize,
        emitted_len: usize,
        was_full_wide_spec: bool,
    ) -> bool {
        self.observe_step_with_escaped(history, prompt_len, &[], emitted_len, was_full_wide_spec)
    }

    /// Same as `observe_step`, also exempting JSON-escaped prompt copies (e.g., `read_file` raw text
    /// rewritten via JSON-escaped `write_file` / `edit_file` tool arguments).
    pub(crate) fn observe_step_with_escaped(
        &mut self,
        history: &[i32],
        prompt_len: usize,
        escaped_prompt: &[i32],
        emitted_len: usize,
        was_full_wide_spec: bool,
    ) -> bool {
        let p_len = prompt_len.min(history.len());
        if was_full_wide_spec && emitted_len >= 8 {
            let tail_start = history.len().saturating_sub(emitted_len);
            let prompt = &history[..p_len];
            let needle = &history[tail_start..];
            let recent_gen_start = tail_start.saturating_sub(2048).max(p_len);
            let repeats_recent_gen = tail_start > recent_gen_start
                && Self::find_subslice(&history[recent_gen_start..tail_start], needle).is_some();
            let in_escaped = !escaped_prompt.is_empty()
                && Self::find_subslice(escaped_prompt, needle).is_some();
            if self.is_prompt_copy(prompt, needle) || in_escaped || !repeats_recent_gen {
                self.full_spec_streak = 0;
            } else {
                self.full_spec_streak = self.full_spec_streak.saturating_add(1);
                if self.full_spec_streak >= RUNAWAY_SPEC_STREAK_LIMIT {
                    return true;
                }
            }
        } else {
            self.full_spec_streak = 0;
        }

        let gen_len = history.len().saturating_sub(p_len);
        if gen_len < RUNAWAY_NGRAM_LEN {
            return false;
        }
        let step_end = history.len();
        let step_start = step_end
            .saturating_sub(emitted_len)
            .saturating_add(1)
            .max(p_len + RUNAWAY_NGRAM_LEN);
        for end in step_start..=step_end {
            if end < RUNAWAY_NGRAM_LEN {
                continue;
            }
            let fp = Self::fingerprint_ngram(&history[end - RUNAWAY_NGRAM_LEN..end]);
            let set_base = ((((fp >> 1) ^ (fp >> 33)) as usize) & 31) * 4;
            let end_u32 = end.min(u32::MAX as usize) as u32;
            let mut hit_idx: Option<usize> = None;
            let mut victim_idx = set_base;
            let mut victim_key = (u16::MAX, u32::MAX);
            for w in 0..4 {
                let idx = set_base + w;
                let (cur_fp, cur_cnt, last_end) = self.ngram_table[idx];
                if cur_fp == fp {
                    hit_idx = Some(idx);
                    break;
                }
                let key = if cur_fp == 0 { (0u16, 0u32) } else { (cur_cnt, last_end) };
                if key < victim_key {
                    victim_key = key;
                    victim_idx = idx;
                }
            }
            if let Some(idx) = hit_idx {
                let (_, cur_cnt, last_end) = self.ngram_table[idx];
                if end_u32 >= last_end.saturating_add(RUNAWAY_NGRAM_LEN as u32) {
                    let gap = end_u32.saturating_sub(last_end);
                    let next_cnt = if gap > RUNAWAY_NGRAM_WINDOW_GAP {
                        1
                    } else {
                        cur_cnt.saturating_add(1)
                    };
                    self.ngram_table[idx] = (fp, next_cnt, end_u32);
                    if next_cnt >= RUNAWAY_NGRAM_REPEAT_LIMIT {
                        // Zero-false-positive prompt-copy guard: rewriting a large repetitive file,
                        // table, or test fixture read from the prompt (raw or JSON-escaped) must NEVER trigger!
                        let prompt = &history[..p_len];
                        let needle = &history[end - RUNAWAY_NGRAM_LEN..end];
                        let in_escaped = !escaped_prompt.is_empty()
                            && Self::find_subslice(escaped_prompt, needle).is_some();
                        if self.is_prompt_copy(prompt, needle) || in_escaped {
                            self.ngram_table[idx] = (fp, 1, end_u32);
                            continue;
                        }
                        return true;
                    }
                }
            } else {
                self.ngram_table[victim_idx] = (fp, 1, end_u32);
            }
        }
        false
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub struct GpuJob {
    pub lease: SlotLease,
    pub prompt_ids: Vec<i32>,
    /// Optional tokenized OpenAI `prediction` content seeded into per-request `PldIndex` (0-ULP verified).
    pub prediction_ids: Option<Vec<i32>>,
    pub vision_images: Vec<(usize, PreparedImage)>,
    pub max_tokens: u32,
    pub sample_cfg: SlotSampleCfg,
    pub cancel: Arc<AtomicBool>,
    pub out_tx: Sender<GpuTokenEvent>,
    pub json_fsm: Option<JsonGrammarFsm>,
    pub pivot_mask: Option<ToolPivotMask>,
    pub prefill_only_state: bool,
    pub plugin: PluginBinding,
    pub has_tools: bool,
    pub ignore_eos: bool,
    /// Optional 128-token-aligned leading system+tools prefix boundary to split & SWA-128 snapshot
    /// on first cold pass so subsequent Agent turns / concurrent peers hit ~95–100% prefix cache.
    pub sys_prefix_split_pos: usize,
    pub priority: RequestPriority,
    pub loop_guard: bool,
}

#[derive(Debug, Clone)]
pub enum GpuTokenEvent {
    Token(i32),
    StateReady(Vec<u64>),
    Done,
    LoopDetected,
    Error,
}

struct ActiveJob {
    lease: SlotLease,
    slot_id: i32,
    history: Vec<i32>,
    vision_spans: Vec<(usize, usize, Arc<Vec<u16>>)>, // (start_pos, n_tokens, shared bf16[n_tokens * 5120])
    /// Issue #85: uncached images queued for 4-rank DP micro-batch encoding (`<= 4` images/wave)
    /// interleaved with active text decode so multi-image bursts never stall streaming text!
    pending_vision_images: VecDeque<(usize, PreparedImage)>,
    prefill_cursor: usize,
    prompt_len: usize,
    prefix_target: usize,
    readonly_kv_end: usize,
    fork_snap_pos: usize,
    bridge_start_pos: usize,
    reattach_checked: bool,
    synced_pt_lens: [usize; NUM_KV_SOURCES],
    decoded: u32,
    max_tokens: u32,
    sample_cfg: SlotSampleCfg,
    cancel: Arc<AtomicBool>,
    out_tx: Sender<GpuTokenEvent>,
    json_fsm: Option<JsonGrammarFsm>,
    pivot_mask: Option<ToolPivotMask>,
    force_masked_next_step: bool,
    need_nonempty_after_think: bool,
    post_think_ws_steps: u8,
    force_close_think_next: bool,
    runaway_pivoted_think: bool,
    prefill_only_state: bool,
    exact_replay_snap_id: Option<i32>,
    ready_to_decode: bool,
    pending_next_tok: i32,
    last_spec_full_acc: bool,
    ngram_skip_cooldown: u8,
    verbatim_streak: u8,
    acc_ema: f32,
    pld: PldIndex,
    last_prefill_progress: Instant,
    srtf_wait_turns: u32,
    donor_leader_slot: Option<i32>,
    donor_target_pos: usize,
    donor_waited_since: Option<Instant>,
    plugin: PluginBinding,
    has_tools: bool,
    ignore_eos: bool,
    sys_prefix_split_pos: usize,
    priority: RequestPriority,
    loop_guard: bool,
    glp_shield_in_tag: bool,
    glp_json_depth: u16,
    glp_in_svg: bool,
    glp_svg_prev_lt: u8, // 0=none, 1=saw `<`, 2=saw `</`
    runaway: RunawayDetector,
    t_accept: Instant,
    t_first_tok: Option<Instant>,
    init_start_pos: usize,
    stat_steps: u32,
    stat_toks: u32,
    stat_m_sum: u64,
    stat_dsp_us: u64,
    stat_ver_us: u64,
    stat_pld: u32,
    stat_lt512_steps: u32,
    stat_lt512_toks: u32,
    stat_lt512_us: u64,
    stat_ge512_steps: u32,
    stat_ge512_toks: u32,
    stat_ge512_us: u64,
}

impl ActiveJob {
    fn log_spec_stats(&self, enabled: bool) {
        if !enabled {
            return;
        }
        let now = Instant::now();
        let ttft_ms = self.t_first_tok.map(|t| t.duration_since(self.t_accept).as_secs_f64() * 1e3).unwrap_or(0.0);
        let dec_s = self.t_first_tok.map(|t| now.duration_since(t).as_secs_f64()).unwrap_or(0.0);
        let st = self.stat_steps.max(1) as f64;
        let lt_st = self.stat_lt512_steps.max(1) as f64;
        let ge_st = self.stat_ge512_steps.max(1) as f64;
        let tps = if dec_s > 1e-4 { (self.decoded.saturating_sub(1) as f64) / dec_s } else { 0.0 };
        eprintln!(
            "[SPEC_STATS] slot={} plen={} start={} ttft={:.1}ms dec={:.2}s toks={} tps={:.1} steps={} acc={:.2} meanM={:.1} dsp={:.2}ms ver={:.2}ms pld={} lt512=({}st,{:.2}a,{:.2}ms) ge512=({}st,{:.2}a,{:.2}ms)",
            self.slot_id, self.prompt_len, self.init_start_pos, ttft_ms, dec_s, self.decoded, tps,
            self.stat_steps, (self.stat_toks as f64) / st, (self.stat_m_sum as f64) / st,
            (self.stat_dsp_us as f64) / (st * 1e3), (self.stat_ver_us as f64) / (st * 1e3),
            self.stat_pld,
            self.stat_lt512_steps, (self.stat_lt512_toks as f64) / lt_st, (self.stat_lt512_us as f64) / (lt_st * 1e3),
            self.stat_ge512_steps, (self.stat_ge512_toks as f64) / ge_st, (self.stat_ge512_us as f64) / (ge_st * 1e3),
        );
    }
    #[inline]
    fn alias_salt(&self) -> u64 {
        self.plugin.spec_alias_salt()
    }

    #[inline]
    fn effective_glp(&self) -> (i32, f32) {
        if self.plugin.glp_id <= 0
            || self.json_fsm.is_some()
            || self.glp_shield_in_tag
            || self.glp_in_svg
            || (self.has_tools && self.glp_json_depth > 0)
        {
            (0, 0.0)
        } else {
            (self.plugin.glp_id, self.plugin.glp_alpha)
        }
    }

    #[inline]
    fn observe_shield_token(&mut self, tok: i32, shield: &GlpShieldVocab) {
        if self.plugin.glp_id <= 0 {
            return;
        }
        let f = shield.flags_for(tok);
        // SVG XML syntax auto-shield works regardless of `has_tools` (prevents GLP residual steering
        // from corrupting long `<svg>...</svg>` path coordinates into `L  L  L` loops!).
        let prev_lt = self.glp_svg_prev_lt;
        if (f & SHIELD_FLAG_SVG_OPEN) != 0 || (prev_lt == 1 && (f & SHIELD_FLAG_STARTS_SVG) != 0) {
            self.glp_in_svg = true;
        }
        if (f & SHIELD_FLAG_SVG_CLOSE) != 0
            || (prev_lt == 2 && (f & SHIELD_FLAG_STARTS_SVG) != 0)
            || (prev_lt == 1 && (f & SHIELD_FLAG_STARTS_SLASH_SVG) != 0)
        {
            self.glp_in_svg = false;
        }
        self.glp_svg_prev_lt = if (f & SHIELD_FLAG_ENDS_LT_SLASH) != 0 {
            2
        } else if (f & SHIELD_FLAG_ENDS_LT) != 0 {
            1
        } else {
            0
        };
        if !self.has_tools || f == 0 {
            return;
        }
        if (f & SHIELD_FLAG_OPEN) != 0 {
            self.glp_shield_in_tag = true;
        }
        if (f & SHIELD_FLAG_CLOSE) != 0 {
            self.glp_shield_in_tag = false;
        }
        if (f & SHIELD_FLAG_LBRACE) != 0 {
            self.glp_json_depth = self.glp_json_depth.saturating_add(1);
        }
        if (f & SHIELD_FLAG_RBRACE) != 0 {
            self.glp_json_depth = self.glp_json_depth.saturating_sub(1);
        }
    }
    #[inline]
    fn needs_vocab_mask_now(&self) -> bool {
        if self.prefill_only_state {
            return false;
        }
        if should_attach_json_vocab_mask(false, self.json_fsm.as_ref()) {
            return true;
        }
        if self.need_nonempty_after_think {
            return true;
        }
        self.pivot_mask.as_ref().is_some_and(|pm| {
            pm.needs_mask_now(self.lease.in_thinking(), self.lease.thinking_tokens())
        })
    }

    #[inline]
    fn arm_nonempty_after_think_if_exited(&mut self, was_thinking: bool) -> bool {
        if was_thinking
            && !self.lease.in_thinking()
            && !self.ignore_eos
            && self.json_fsm.is_none()
            && !self.has_pending_pivot_prefix()
            && self.decoded + 2 < self.max_tokens
        {
            self.need_nonempty_after_think = true;
            self.post_think_ws_steps = 0;
            return true;
        }
        false
    }

    #[inline]
    fn should_rewrite_thinking_eos_to_think_end(&self, was_thinking: bool, tok: i32) -> bool {
        was_thinking && tok == TOKEN_EOS && !self.ignore_eos && self.decoded + 2 < self.max_tokens
    }

    #[inline]
    fn consume_post_think_token(&mut self, was_thinking: bool, tok: i32, json_vocab: &JsonVocabTable) {
        if !was_thinking && tok != TOKEN_EOS && self.need_nonempty_after_think {
            let has_non_ws = json_vocab
                .tok_bytes
                .get(tok as usize)
                .map(|b| b.iter().any(|c| !c.is_ascii_whitespace()))
                .unwrap_or(true);
            if has_non_ws || self.post_think_ws_steps >= 3 {
                self.need_nonempty_after_think = false;
                self.post_think_ws_steps = 0;
            } else {
                self.post_think_ws_steps = self.post_think_ws_steps.saturating_add(1);
            }
        }
    }

    #[inline]
    fn has_pending_pivot_prefix(&self) -> bool {
        self.pivot_mask.as_ref().is_some_and(ToolPivotMask::has_pending_prefix)
    }

    fn next_sample_cfg(&mut self) -> SlotSampleCfg {
        let cfg = self.sample_cfg;
        self.sample_cfg.seed = self.sample_cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        cfg
    }
    fn toks4_at(&self, pos: usize) -> [i32; 4] {
        build_engram_toks4(pos as isize, vision_engram_mask_enabled(), |p| {
            self.history.get(p as usize).copied()
        })
    }

    fn spec_toks4(&self, base_pos: usize, verify_toks: &[i32], k: usize) -> [i32; 4] {
        build_engram_toks4((base_pos + k) as isize, vision_engram_mask_enabled(), |p| {
            let pu = p as usize;
            if pu >= base_pos {
                verify_toks.get(pu - base_pos).copied()
            } else {
                self.history.get(pu).copied()
            }
        })
    }
}

/// Adaptive `W=128` sliding-window hot-vocab eligibility check (~40 ns in L1 cache):
/// returns `true` iff all of the most recent `<= 128` tokens lie within `[0..hot_limit) U [128768..129280)`.
/// Gives 2.6x faster D-Spark draft head on English/Code/JSON and instant full 129,280 vocab on CJK/rare tokens!
/// Issue #85: Pops up to `max_wave` (`4` with 4-rank Vision DP, `1` on Rank-0-only) distinct
/// uncached images from `pending`, satisfying any cache hits immediately into `vision_spans`
/// and collecting within-wave duplicates (`wave_dups`) so duplicate images are never encoded twice.
fn pop_vision_microbatch(
    pending: &mut VecDeque<(usize, PreparedImage)>,
    vision_spans: &mut Vec<(usize, usize, Arc<Vec<u16>>)>,
    max_wave: usize,
) -> (Vec<(usize, [u64; 2], PreparedImage)>, Vec<(usize, usize, [u64; 2])>) {
    let mut wave: Vec<(usize, [u64; 2], PreparedImage)> = Vec::with_capacity(max_wave);
    let mut wave_dups: Vec<(usize, usize, [u64; 2])> = Vec::new();
    while wave.len() < max_wave {
        let Some((pos, img)) = pending.pop_front() else {
            break;
        };
        let n_tok = img.total_llm_tokens();
        let hash = img.content_hash();
        if let Some(cached) = crate::vision::vision_embed_cache_get(hash, n_tok) {
            vision_spans.push((pos, n_tok, cached));
            continue;
        }
        if wave.iter().any(|(_, h, wimg)| *h == hash && wimg.total_llm_tokens() == n_tok) {
            wave_dups.push((pos, n_tok, hash));
            continue;
        }
        wave.push((pos, hash, img));
    }
    (wave, wave_dups)
}

/// Resolves within-wave duplicate image spans directly from the embeddings just pushed for this wave
/// (so `WENFENG_VISION_LRU_MB=0` never silently drops duplicates), falling back to the LRU only for
/// cross-request reuse and returning `Err` instead of silently dropping on miss.
fn append_wave_dup_spans(
    spans: &mut Vec<(usize, usize, Arc<Vec<u16>>)>,
    wave_start: usize,
    wave_keys: &[([u64; 2], usize)],
    dups: &[(usize, usize, [u64; 2])],
) -> Result<(), String> {
    for &(pos, n_tok, hash) in dups {
        let emb = wave_keys
            .iter()
            .position(|&(h, n)| h == hash && n == n_tok)
            .map(|i| Arc::clone(&spans[wave_start + i].2))
            .or_else(|| crate::vision::vision_embed_cache_get(hash, n_tok))
            .ok_or_else(|| format!("vision duplicate span pos={pos} n_tok={n_tok} missing from wave and LRU"))?;
        spans.push((pos, n_tok, emb));
    }
    Ok(())
}

pub fn spawn_gpu_coordinator(
    mut engine: ResidentClusterEngine,
    kv_pool: Arc<Mutex<PagedKvPool>>,
    metrics: Arc<ServerMetrics>,
    json_vocab: Arc<JsonVocabTable>,
    shield_vocab: Arc<GlpShieldVocab>,
    tok: Arc<BpeTokenizer>,
    model_dir: String,
) -> Sender<GpuCommand> {
    let (tx, rx): (Sender<GpuCommand>, Receiver<GpuCommand>) = mpsc::channel();
    let watchdog_secs: u64 = std::env::var("WENFENG_WATCHDOG_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(90);
    let wd_busy = Arc::new(AtomicBool::new(false));
    let wd_hb_ms = Arc::new(AtomicU64::new(now_epoch_ms()));
    if watchdog_secs > 0 {
        let m_wd = Arc::clone(&metrics);
        let b_wd = Arc::clone(&wd_busy);
        let h_wd = Arc::clone(&wd_hb_ms);
        let _ = thread::Builder::new().name("wenfeng-watchdog".into()).spawn(move || {
            let limit_ms = watchdog_secs.saturating_mul(1000);
            loop {
                thread::sleep(Duration::from_secs(2));
                if !b_wd.load(Ordering::Acquire) {
                    continue;
                }
                let last = h_wd.load(Ordering::Acquire);
                let now = now_epoch_ms();
                if now.saturating_sub(last) > limit_ms {
                    m_wd.watchdog_tripped.store(true, Ordering::Release);
                    let trips = m_wd.watchdog_total_trips.fetch_add(1, Ordering::AcqRel) + 1;
                    eprintln!(
                        "[WenFeng Watchdog] FATAL: GPU coordinator stalled for >{}s (trips={trips}); exiting(3) for clean cluster recovery!",
                        watchdog_secs
                    );
                    std::process::exit(3);
                }
            }
        });
    }
    thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let pinned = wenfeng_fabric::pin_fast_cpu(-1);
        if pinned >= 0 {
            eprintln!("[WenFeng GPU] Pinned coordinator hot loop to Cortex-X925 core {pinned}.");
        }
        let mut active: Vec<ActiveJob> = Vec::new();
        let mut deferred_cmds: VecDeque<GpuCommand> = VecDeque::new();
        let mut shutdown_ack: Option<Sender<()>> = None;
        let mut idle_reclaimed = false;
        let mut spec_mem = SpecMem::load_default(&model_dir);
        let mut shared_pld = SharedBatchPld::new();
        let mut step_cost_cal = StepCostCalibrator::new();
        let mut conf_cal = ConfidenceCalibrator::new();
        let max_verify_rows: usize = std::env::var("WENFENG_MAX_VERIFY_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(48, 512))
            .unwrap_or(512);
        let multi_max_k: usize = std::env::var("WENFENG_MULTI_MAX_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, MAX_SPEC_MULTI_K))
            .unwrap_or(15);
        let sm_hits5: u8 = 3;
        let sm_hits8: u8 = 2;
        let sm_ext_min_ord: usize = 5;
        let spec_stats_on: bool = std::env::var("WENFENG_SPEC_STATS").as_deref() == Ok("1");
        let mut short_prefill_streak = 0usize;
        let base_prefill_chunk = prefill_chunk_size();
        let interactive_chunk = interactive_prefill_chunk_size();
        let interactive_burst = interactive_decode_burst_size();
        let max_pack_m_env: usize = std::env::var("WENFENG_MAX_PACK_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096)
            .clamp(64, 8192);
        // Issue #85: In default `--mode lossless`, cap `LM_HEAD_SLOT_ENDS` packed short prefills
        // to `<= min(binv_max_m, 512)` (default 512) so C=1..16 concurrent short prefills NEVER fall
        // off the `M > 512` AllReduce/unsharded-Engram/sequential-Shared-Expert cliff AND stay
        // 100% 0-ULP batch-invariant (`3/3` exact repeatability across C=1, 2, 4, 8, 16!).
        let lossless_binv_cap: usize = std::env::var("WENFENG_BINV_MAX_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| if v == 0 { 512 } else { v.clamp(64, 512) })
            .unwrap_or(512);
        let max_pack_m: usize = if engine.is_lossless_mode() {
            max_pack_m_env.min(lossless_binv_cap)
        } else {
            max_pack_m_env
        };
        // Issue #85: Intra-image ViT layer quantum budget (ms) when active text decode is running
        // (`0` = full-image waves; default `40 ms` slices 32 ViT layers across 4 ranks in lockstep
        // so concurrent text chat sees <= ~50-80 ms gaps instead of 240-290 ms full-image pauses).
        let vision_quantum_ms: u64 = std::env::var("WENFENG_VISION_QUANTUM_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(40)
            .clamp(0, 1000);
        struct ActiveVisionWave {
            slot_id: i32,
            wave: Vec<(usize, [u64; 2], crate::vision::PreparedImage)>,
            wave_dups: Vec<(usize, usize, [u64; 2])>,
            layers_per_step: i32,
            ewma_layer_us: u64,
        }
        let mut active_vis_wave: Option<ActiveVisionWave> = None;
        let interactive_pack_wait_ms: u64 = std::env::var("WENFENG_INTERACTIVE_PACK_WAIT_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(15)
            .clamp(0, 500);
        let c1_max_k: usize = 11;
        let chain2_enabled: bool = std::env::var("WENFENG_CHAIN2").as_deref() != Ok("0");
        let spec_blk7_on: bool = std::env::var("WENFENG_SPEC_BLK7").as_deref() == Ok("1");
        let sp4_interleave_on: bool = std::env::var("WENFENG_SP4_INTERLEAVE").as_deref() != Ok("0");
        let sp4_interleave_min_rem: usize = std::env::var("WENFENG_INTERLEAVE_MIN_REM")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(4096, 65536))
            .unwrap_or(8192);
        let sp4_interleave_chunk: usize = std::env::var("WENFENG_INTERLEAVE_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| (v.clamp(8192, 32768)) & !3)
            .unwrap_or(16384);
        let vmm_emergency_mib: u64 = std::env::var("WENFENG_VMM_EMERGENCY_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(768)
            .clamp(128, 4096);
        let vmm_idle_evict_mib: u64 = std::env::var("WENFENG_VMM_IDLE_EVICT_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4096)
            .clamp(512, 32768);
        let burst_hold_ms: u64 = std::env::var("WENFENG_BURST_HOLD_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(3)
            .clamp(0, 20);
        let srtf_starve_turns: u32 = std::env::var("WENFENG_SRTF_STARVE_TURNS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(24)
            .clamp(4, 256);
        let live_donor_min_tokens: usize = std::env::var("WENFENG_LIVE_DONOR_MIN_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1024);
        let live_donor_max_wait = Duration::from_secs(
            std::env::var("WENFENG_LIVE_DONOR_MAX_WAIT_SECS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(180)
                .clamp(10, 600),
        );
        let mut pending_vmm_reclaim = false;
        let mut idle_clock_lowered = false;
        // Track worker-rank liveness so /health stops
        // reporting 200 when ranks are all dead (silent zombie head). The idle loop wakes at least
        // every 45 s via recv_timeout; the 2 s gate keeps the check fresh while busy.
        let mut last_peer_check = Instant::now() - Duration::from_secs(5);
        loop {
            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
            if last_peer_check.elapsed() >= Duration::from_secs(2) {
                last_peer_check = Instant::now();
                let alive = engine.cluster_workers_alive();
                let prev = metrics.cluster_workers_alive.swap(alive, Ordering::Relaxed);
                if prev != alive {
                    eprintln!("[WenFeng GPU] cluster worker liveness changed: {prev} -> {alive}/3 ranks alive");
                }
            }
            // 0. Drain any commands deferred during an SP4 layer-boundary interleave (prevents re-entrancy!)
            while let Some(cmd) = deferred_cmds.pop_front() {
                if let GpuCommand::GracefulShutdown(ack) = cmd {
                    shutdown_ack = Some(ack);
                } else if matches!(cmd, GpuCommand::ReclaimMemory) {
                    pending_vmm_reclaim = true;
                } else if let Err(e) = accept_job(&mut engine, &mut active, cmd) {
                    eprintln!("[WenFeng GPU] deferred accept_job error: {e}");
                    exit_if_fatal_cluster_err("deferred_accept_job", &e);
                }
            }
            // 0b. Active-Decode-Safe MemGuard VMM Reclamation:
            // Never stall active decode streams with a 4-node `cuMemUnmap` unless host RAM falls below
            // the emergency floor (`WENFENG_VMM_EMERGENCY_MIB`, default 512 MiB). Otherwise defer and run
            // immediately on the next idle gap (`active.is_empty()`).
            if metrics.mem_reclaim_requested.swap(false, Ordering::AcqRel) {
                pending_vmm_reclaim = true;
            }
            if pending_vmm_reclaim {
                let has_active = !active.is_empty();
                let avail_opt = if has_active {
                    let avail = crate::scheduler::BatchScheduler::host_mem_mib().0;
                    if avail > 0 { Some(avail) } else { None }
                } else {
                    None
                };
                if should_run_vmm_reclaim_now(has_active, avail_opt, vmm_emergency_mib) {
                    pending_vmm_reclaim = false;
                    let mlp = kv_pool.lock().ok().and_then(|mut p| {
                        let _ = p.evict_high_tail_unpinned(256);
                        p.max_allocated_page()
                    });
                    wd_busy.store(true, Ordering::Release);
                    match engine.reclaim_memory_head(mlp, true) {
                        Ok(freed) if freed > 0 => {
                            eprintln!(
                                "[WenFeng VMM] Reclaimed {freed} MiB physical UMA slabs (active={has_active}, avail_mib={avail_opt:?}, max_live_page={mlp:?})"
                            );
                        }
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("[WenFeng VMM] reclaim_memory_head error: {e}");
                            exit_if_fatal_cluster_err("reclaim_memory", &e);
                        }
                    }
                    wd_busy.store(false, Ordering::Release);
                }
            }
            // 1. Wait cleanly when completely idle (0% CPU/GPU burn!), persist SpecMem, and lazily shrink VMM slabs!
            let was_empty = active.is_empty();
            if was_empty {
                wd_busy.store(false, Ordering::Release);
                if let Some(ack) = shutdown_ack.take() {
                    spec_mem.save_if_dirty();
                    engine.shutdown_head();
                    // Drop CUDA/RDMA engine cleanly BEFORE acking main() so C atexit CUDA
                    // destructors never race with nr_engine_destroy (fixes exit status=11/SEGV).
                    drop(engine);
                    let _ = ack.send(());
                    return;
                }
                spec_mem.save_if_dirty();
                // 45s keepalive cadence lets workers settle into deep 10ms (100Hz) sleep after 5s
                // instead of resetting worker backoff every 15s, while staying well under the 120s ACK bound.
                match rx.recv_timeout(Duration::from_secs(45)) {
                    Ok(GpuCommand::GracefulShutdown(ack)) => {
                        spec_mem.save_if_dirty();
                        engine.shutdown_head();
                        let _ = ack.send(());
                        return;
                    }
                    Ok(GpuCommand::ReclaimMemory) => {
                        pending_vmm_reclaim = true;
                        continue;
                    }
                    Ok(job) => {
                        idle_reclaimed = false;
                        if idle_clock_lowered {
                            idle_clock_lowered = false;
                            let _ = engine.set_cluster_clock_idle_head(false);
                        }
                        wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
                        wd_busy.store(true, Ordering::Release);
                        if let Err(e) = accept_job(&mut engine, &mut active, job) {
                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                            exit_if_fatal_cluster_err("accept_job", &e);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        // First idle timeout (45s of 0 traffic): release min GPU clock to 300..2200 MHz
                        // asynchronously across all 4 nodes (saves 15-40W/node idle power while keeping the
                        // 2200 MHz thermal cap & doubling as the RDMA-level keepalive!).
                        let ka_res = if !idle_clock_lowered {
                            idle_clock_lowered = true;
                            engine.set_cluster_clock_idle_head(true)
                        } else {
                            engine.idle_keepalive_head()
                        };
                        if let Err(e) = ka_res {
                            eprintln!("[WenFeng GPU] idle keepalive error: {e}");
                            exit_if_fatal_cluster_err("idle_keepalive", &e);
                        }
                        if !idle_reclaimed {
                            let avail_raw = crate::scheduler::BatchScheduler::host_mem_mib().0;
                            let avail_opt = if avail_raw > 0 { Some(avail_raw) } else { None };
                            let evict_hot_tail = should_evict_prefix_on_idle_trim(avail_opt, vmm_idle_evict_mib);
                            let mlp = kv_pool.lock().ok().and_then(|mut p| {
                                if evict_hot_tail {
                                    let _ = p.evict_high_tail_unpinned(64);
                                }
                                p.max_allocated_page()
                            });
                            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
                            wd_busy.store(true, Ordering::Release);
                            if let Ok(freed) = engine.reclaim_memory_head(mlp, false) {
                                if freed > 0 {
                                    eprintln!("[WenFeng VMM] Idle trim reclaimed {freed} MiB physical UMA slabs (evict_hot_tail={evict_hot_tail}, avail_mib={avail_opt:?}, max_live_page={mlp:?})");
                                }
                            }
                            wd_busy.store(false, Ordering::Release);
                            idle_reclaimed = true;
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        spec_mem.save_if_dirty();
                        engine.shutdown_head();
                        return;
                    }
                }
            }
            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
            wd_busy.store(true, Ordering::Release);
            // Drain any additional burst arrivals immediately!
            while let Ok(job) = rx.try_recv() {
                if let GpuCommand::GracefulShutdown(ack) = job {
                    shutdown_ack = Some(ack);
                    continue;
                }
                if matches!(job, GpuCommand::ReclaimMemory) {
                    pending_vmm_reclaim = true;
                    continue;
                }
                if let Err(e) = accept_job(&mut engine, &mut active, job) {
                    eprintln!("[WenFeng GPU] accept_job error: {e}");
                    exit_if_fatal_cluster_err("accept_job", &e);
                }
            }
            // Event-driven adaptive idle-to-burst coalesce (`WENFENG_BURST_HOLD_MS`, default 3ms, 0=off):
            // Uses `rx.recv_timeout` so arriving peers wake immediately with zero fixed sleep waste,
            // coalescing C=2..C=32 bursts within `WENFENG_BURST_HOLD_MS` into one `LM_HEAD_SLOT_ENDS` batch.
            if was_empty
                && burst_hold_ms > 0
                && active.len() < 32
                && active
                    .iter()
                    .all(|j| j.prompt_len <= 1024 && j.pending_vision_images.is_empty())
            {
                let burst_start = Instant::now();
                let max_burst = Duration::from_millis(burst_hold_ms);
                let mut first_wait = true;
                while active.len() < 32 {
                    let elapsed = burst_start.elapsed();
                    if elapsed >= max_burst {
                        break;
                    }
                    let slice = if first_wait && active.len() == 1 {
                        Duration::from_millis(burst_hold_ms)
                    } else {
                        Duration::from_millis(2)
                    };
                    let wait = slice.min(max_burst.saturating_sub(elapsed));
                    first_wait = false;
                    match rx.recv_timeout(wait) {
                        Ok(GpuCommand::GracefulShutdown(ack)) => {
                            shutdown_ack = Some(ack);
                            break;
                        }
                        Ok(job) => {
                            if let Err(e) = accept_job(&mut engine, &mut active, job) {
                                eprintln!("[WenFeng GPU] accept_job error: {e}");
                                exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                            }
                            while active.len() < 32 {
                                match rx.try_recv() {
                                    Ok(GpuCommand::GracefulShutdown(ack)) => {
                                        shutdown_ack = Some(ack);
                                        break;
                                    }
                                    Ok(j2) => {
                                        if let Err(e) = accept_job(&mut engine, &mut active, j2) {
                                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                                            exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                                        }
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                // Canonical prompt-hash ordering eliminates TCP thread-arrival jitter in packed batches!
                if active.len() >= 2 {
                    active.sort_by_key(|j| (j.prompt_len, SpecMem::hash_slice(j.alias_salt(), &j.history)));
                }
            }

            // Drop cancelled jobs immediately (SlotLease Drop frees KV pages & wakes queued waiters!)
            active.retain(|j| !j.cancel.load(Ordering::Acquire));
            if active.is_empty() {
                continue;
            }

            // 2. Prefill Scheduler:
            // 2a. In-Flight Live-Donor Prefix Sharing: park cold followers behind an active leader
            //     sharing >=4096 uncached prefix tokens, and wake+reattach them on leader prefix commit!
            // 2b. Batched Concurrent Short Prefill: pack >=2 waiting short prompts into ONE
            //     `LM_HEAD_SLOT_ENDS` forward call (eliminates serial C=8/C=32 ramp-up!).
            // 2c. Starvation-Bounded SRTF with Live-Donor Priority Boost for chunked SP4 prefill!
            let now = Instant::now();
            reconcile_live_donor_waiters(&mut active, now, live_donor_min_tokens, live_donor_max_wait);

            let has_ready_decode = active
                .iter()
                .any(|j| j.ready_to_decode && !j.cancel.load(Ordering::Acquire));

            // 1.5. Issue #85: 4-Rank Distributed Vision Micro-Batching + Layer-Quantum Slicing!
            // When active text decode is running and `WENFENG_VISION_QUANTUM_MS > 0` (default 40 ms),
            // slice the 32-layer ViT across all 4 sparks in lockstep (~40 ms/turn) and yield back to
            // text decode after every slice! When idle (no active text decode), run the whole 4-image
            // wave in one shot at 100% peak throughput.
            let mut skip_prefill_this_tick = false;
            if let Some(mut avw) = active_vis_wave.take() {
                let job_pos = active
                    .iter()
                    .position(|j| j.slot_id == avw.slot_id && !j.cancel.load(Ordering::Acquire));
                let step_layers = if !has_ready_decode || vision_quantum_ms == 0 || job_pos.is_none() {
                    32
                } else {
                    avw.layers_per_step.clamp(1, 32)
                };
                let t_vs = Instant::now();
                match engine.step_vision_dp_wave_head(step_layers) {
                    Ok(done) => {
                        let elapsed_us = t_vs.elapsed().as_micros() as u64;
                        if step_layers > 0 && !done {
                            let per_l = (elapsed_us / (step_layers as u64)).clamp(500, 100_000);
                            avw.ewma_layer_us = (avw.ewma_layer_us * 3 + per_l) / 4;
                            let target_us = vision_quantum_ms.saturating_mul(1000).max(5_000);
                            avw.layers_per_step = ((target_us / avw.ewma_layer_us.max(1)).clamp(1, 16)) as i32;
                        }
                        if done {
                            let ntoks: Vec<usize> = avw.wave.iter().map(|(_, _, img)| img.total_llm_tokens()).collect();
                            match engine.finish_vision_dp_wave_head(&ntoks) {
                                Ok(encoded_list) => {
                                    if let Some(vidx) = job_pos {
                                        let j = &mut active[vidx];
                                        let wave_start = j.vision_spans.len();
                                        let mut wave_keys: Vec<([u64; 2], usize)> = Vec::with_capacity(avw.wave.len());
                                        for ((pos, hash, img), emb) in avw.wave.into_iter().zip(encoded_list.into_iter()) {
                                            let n_tok = img.total_llm_tokens();
                                            let arc_emb = Arc::new(emb);
                                            crate::vision::vision_embed_cache_put(hash, n_tok, Arc::clone(&arc_emb));
                                            wave_keys.push((hash, n_tok));
                                            j.vision_spans.push((pos, n_tok, arc_emb));
                                        }
                                        if let Err(e) = append_wave_dup_spans(&mut j.vision_spans, wave_start, &wave_keys, &avw.wave_dups) {
                                            eprintln!("[WenFeng GPU] vision DP dup attach error slot={}: {e}", j.slot_id);
                                            let _ = j.out_tx.send(GpuTokenEvent::Error);
                                            active.remove(vidx);
                                        } else {
                                            j.last_prefill_progress = Instant::now();
                                            if j.pending_vision_images.is_empty() {
                                                j.vision_spans.sort_by_key(|&(pos, _, _)| pos);
                                            }
                                            if has_ready_decode {
                                                skip_prefill_this_tick = true;
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    eprintln!("[WenFeng GPU] vision DP finish error slot={}: {e}", avw.slot_id);
                                    if let Some(vidx) = job_pos {
                                        let _ = active[vidx].out_tx.send(GpuTokenEvent::Error);
                                        active.remove(vidx);
                                    }
                                    exit_if_fatal_cluster_err("vision_dp_finish", &e);
                                }
                            }
                        } else {
                            if let Some(vidx) = job_pos {
                                active[vidx].last_prefill_progress = Instant::now();
                            }
                            active_vis_wave = Some(avw);
                            if has_ready_decode {
                                skip_prefill_this_tick = true;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] vision DP step error slot={}: {e}", avw.slot_id);
                        if let Some(vidx) = job_pos {
                            let _ = active[vidx].out_tx.send(GpuTokenEvent::Error);
                            active.remove(vidx);
                        }
                        exit_if_fatal_cluster_err("vision_dp_step", &e);
                    }
                }
            } else if let Some(vidx) = active
                .iter()
                .enumerate()
                .filter(|(_, j)| !j.pending_vision_images.is_empty() && !j.cancel.load(Ordering::Acquire))
                .min_by_key(|(_, j)| (j.priority as u8, j.t_accept))
                .map(|(i, _)| i)
            {
                let max_wave = if engine.has_vision_dp() { 4 } else { 1 };
                let slot_id = active[vidx].slot_id;
                let (wave, wave_dups) = {
                    let j = &mut active[vidx];
                    pop_vision_microbatch(&mut j.pending_vision_images, &mut j.vision_spans, max_wave)
                };
                let mut vis_failed: Option<String> = None;
                if !wave.is_empty() {
                    let refs: Vec<(&[u16], usize, usize, usize)> = wave
                        .iter()
                        .map(|(_, _, img)| {
                            (
                                img.patches_bf16.as_slice(),
                                img.n_vit_h,
                                img.n_vit_w,
                                img.total_llm_tokens(),
                            )
                        })
                        .collect();
                    if has_ready_decode && vision_quantum_ms > 0 {
                        let init_layers: i32 = ((vision_quantum_ms / 10).clamp(2, 8)) as i32;
                        let t_vb = Instant::now();
                        match engine.begin_vision_dp_wave_head(&refs) {
                            Ok(()) => match engine.step_vision_dp_wave_head(init_layers) {
                                Ok(done) => {
                                    let elapsed_us = t_vb.elapsed().as_micros() as u64;
                                    let ewma_l = (elapsed_us / (init_layers as u64).max(1)).clamp(1_000, 100_000);
                                    let next_k = ((vision_quantum_ms.saturating_mul(1000) / ewma_l).clamp(1, 16)) as i32;
                                    if done {
                                        let ntoks: Vec<usize> = wave.iter().map(|(_, _, img)| img.total_llm_tokens()).collect();
                                        match engine.finish_vision_dp_wave_head(&ntoks) {
                                            Ok(encoded_list) => {
                                                let j = &mut active[vidx];
                                                let wave_start = j.vision_spans.len();
                                                let mut wave_keys: Vec<([u64; 2], usize)> = Vec::with_capacity(wave.len());
                                                for ((pos, hash, img), emb) in wave.into_iter().zip(encoded_list.into_iter()) {
                                                    let n_tok = img.total_llm_tokens();
                                                    let arc_emb = Arc::new(emb);
                                                    crate::vision::vision_embed_cache_put(hash, n_tok, Arc::clone(&arc_emb));
                                                    wave_keys.push((hash, n_tok));
                                                    j.vision_spans.push((pos, n_tok, arc_emb));
                                                }
                                                if let Err(e) = append_wave_dup_spans(&mut j.vision_spans, wave_start, &wave_keys, &wave_dups) {
                                                    vis_failed = Some(e);
                                                } else {
                                                    j.last_prefill_progress = Instant::now();
                                                    skip_prefill_this_tick = true;
                                                }
                                            }
                                            Err(e) => vis_failed = Some(e),
                                        }
                                    } else {
                                        active[vidx].last_prefill_progress = Instant::now();
                                        active_vis_wave = Some(ActiveVisionWave {
                                            slot_id,
                                            wave,
                                            wave_dups,
                                            layers_per_step: next_k,
                                            ewma_layer_us: ewma_l,
                                        });
                                        skip_prefill_this_tick = true;
                                    }
                                }
                                Err(e) => vis_failed = Some(e),
                            },
                            Err(e) => vis_failed = Some(e),
                        }
                    } else {
                        match engine.encode_image_spans_dp_head(&refs) {
                            Ok(encoded_list) => {
                                let j = &mut active[vidx];
                                let wave_start = j.vision_spans.len();
                                let mut wave_keys: Vec<([u64; 2], usize)> = Vec::with_capacity(wave.len());
                                for ((pos, hash, img), emb) in wave.into_iter().zip(encoded_list.into_iter()) {
                                    let n_tok = img.total_llm_tokens();
                                    let arc_emb = Arc::new(emb);
                                    crate::vision::vision_embed_cache_put(hash, n_tok, Arc::clone(&arc_emb));
                                    wave_keys.push((hash, n_tok));
                                    j.vision_spans.push((pos, n_tok, arc_emb));
                                }
                                if let Err(e) = append_wave_dup_spans(&mut j.vision_spans, wave_start, &wave_keys, &wave_dups) {
                                    vis_failed = Some(e);
                                } else {
                                    j.last_prefill_progress = Instant::now();
                                    if has_ready_decode {
                                        skip_prefill_this_tick = true;
                                    }
                                }
                            }
                            Err(e) => {
                                vis_failed = Some(e);
                            }
                        }
                    }
                }
                if let Some(e) = vis_failed {
                    eprintln!("[WenFeng GPU] vision DP micro-batch error slot={}: {e}", active[vidx].slot_id);
                    let _ = active[vidx].out_tx.send(GpuTokenEvent::Error);
                    active.remove(vidx);
                    exit_if_fatal_cluster_err("vision_dp_encode", &e);
                } else if active_vis_wave.is_none() && active[vidx].pending_vision_images.is_empty() {
                    // Restore exact original prompt-order across cached + DP-encoded image spans.
                    active[vidx].vision_spans.sort_by_key(|&(pos, _, _)| pos);
                }
            }

            // In-Flight Cold-Burst Prefix Re-Attach (Pass 1: instant SWA-Snap upgrades ONLY across unparked waiting jobs!)
            let mut reattach_failed: Vec<(usize, String)> = Vec::new();
            for (idx, j) in active.iter_mut().enumerate() {
                if !j.ready_to_decode
                    && !j.prefill_only_state
                    && j.donor_leader_slot.is_none()
                    && !j.cancel.load(Ordering::Acquire)
                    && !j.reattach_checked
                    && j.prefill_cursor == j.bridge_start_pos
                    && j.prompt_len >= PREFIX_BLOCK_TOKENS * 2
                {
                    let res = j.lease.reattach_prefix_if_better(&j.history[..j.prompt_len], false);
                    let was_pool_err = res.is_err();
                    if let Err(e) = apply_reattach_with(
                        j,
                        res,
                        &mut engine,
                        |eng, sid, pt| eng.sync_slot_page_tables_head(sid, pt),
                        |eng, pairs| eng.copy_kv_pages_head(pairs),
                        |eng, sid, snap| eng.load_swa_snap_head(sid, snap),
                    ) {
                        if was_pool_err {
                            // Transactional preflight preserved existing pages intact; skip upgrade cleanly.
                            j.reattach_checked = true;
                            eprintln!("[WenFeng GPU] pass-1 prefix reattach skipped slot={}: {e}", j.slot_id);
                        } else {
                            eprintln!("[WenFeng GPU] pass-1 prefix reattach GPU sync error slot={}: {e}", j.slot_id);
                            let _ = j.out_tx.send(GpuTokenEvent::Error);
                            reattach_failed.push((idx, e));
                        }
                    }
                }
            }
            for (idx, e) in reattach_failed.into_iter().rev() {
                active.remove(idx);
                exit_if_fatal_cluster_err("pass1_reattach", &e);
            }
            // 2a-fast. 0-Layer `< 1.5 ms` Exact-Hit `LAST_HIDDEN_REPLAY`:
            // Any job whose full prompt matched an exact post-`final_norm` hidden snapshot skips all 40 layers!
            let mut replay_remove: Vec<usize> = Vec::new();
            for (idx, j) in active.iter_mut().enumerate() {
                let Some(snap_id) = j.exact_replay_snap_id.take() else {
                    continue;
                };
                if j.cancel.load(Ordering::Acquire) {
                    replay_remove.push(idx);
                    continue;
                }
                let mask_set = if let Some(ref fsm) = j.json_fsm {
                    let mask = fsm.build_mask_words_arc(&json_vocab);
                    if let Err(e) = engine.set_vocab_mask_head(Some(mask.as_slice())) {
                        eprintln!("[WenFeng GPU] exact_replay set_vocab_mask error slot={}: {e}", j.slot_id);
                        let _ = j.out_tx.send(GpuTokenEvent::Error);
                        replay_remove.push(idx);
                        continue;
                    }
                    true
                } else {
                    false
                };
                let scfg = j.next_sample_cfg();
                let replay_res = engine.replay_lm_head_snap_head(snap_id, scfg);
                if mask_set {
                    let _ = engine.set_vocab_mask_head(None);
                }
                match replay_res {
                    Ok(mut first_tok) => {
                        if quarantine_if_corrupt_token(j, first_tok, "exact_hidden_replay") {
                            replay_remove.push(idx);
                            continue;
                        }
                        let asalt = j.alias_salt();
                        if j.lease.image_spans().is_empty() {
                            let rec_start = j.history.len().saturating_sub(1024);
                            spec_mem.record_slice(asalt, &j.history[rec_start..]);
                            if !j.plugin.has_active() {
                                shared_pld.record_tail(&j.history, j.history.len().min(128));
                            }
                        }
                        j.lease.filter_committed_token(&mut first_tok, &metrics);
                        j.observe_shield_token(first_tok, &shield_vocab);
                        if let Some(ref mut fsm) = j.json_fsm {
                            fsm.advance_committed(first_tok, &json_vocab);
                        }
                        if (!j.ignore_eos && first_tok == TOKEN_EOS) || j.max_tokens == 0 {
                            let _ = j.out_tx.send(GpuTokenEvent::Done);
                            replay_remove.push(idx);
                        } else if j.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                            replay_remove.push(idx);
                        } else {
                            j.t_first_tok = Some(Instant::now());
                            j.decoded = 1;
                            if j.decoded >= j.max_tokens {
                                let _ = j.out_tx.send(GpuTokenEvent::Done);
                                replay_remove.push(idx);
                            } else {
                                j.history.push(first_tok);
                                spec_mem.record_tail(asalt, &j.history, 1);
                                j.pending_next_tok = first_tok;
                                j.ready_to_decode = true;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] exact_hidden_replay error slot={}: {e}", j.slot_id);
                        let _ = j.out_tx.send(GpuTokenEvent::Error);
                        replay_remove.push(idx);
                        exit_if_fatal_cluster_err("exact_hidden_replay", &e);
                    }
                }
            }
            for idx in replay_remove.into_iter().rev() {
                active.remove(idx);
            }
            // Pack concurrent short/medium prompts into ONE LM_HEAD_SLOT_ENDS forward pass (max_pack_m cached at boot).
            let sched_cands: Vec<PrefillSchedCand> = if skip_prefill_this_tick {
                Vec::new()
            } else {
                active
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| {
                        !j.ready_to_decode
                            && j.donor_leader_slot.is_none()
                            && j.pending_vision_images.is_empty()
                            && active_vis_wave.as_ref().map(|w| w.slot_id) != Some(j.slot_id)
                            && !j.cancel.load(Ordering::Acquire)
                    })
                    .map(|(idx, j)| {
                        let waiters = active
                            .iter()
                            .filter(|w| w.donor_leader_slot == Some(j.slot_id))
                            .count();
                        PrefillSchedCand {
                            idx,
                            rem: j.prompt_len.saturating_sub(j.prefill_cursor),
                            fork_snap_pos: j.fork_snap_pos,
                            has_vision: !j.vision_spans.is_empty(),
                            has_json_fsm: j.json_fsm.is_some() || j.pivot_mask.is_some(),
                            prefill_only_state: j.prefill_only_state,
                            needs_sys_split: j.sys_prefix_split_pos >= PREFIX_BLOCK_TOKENS
                                && j.sys_prefix_split_pos < j.prefix_target
                                && j.prefill_cursor < j.sys_prefix_split_pos,
                            last_progress: j.last_prefill_progress,
                            srtf_wait_turns: j.srtf_wait_turns,
                            donor_waiters: waiters,
                            priority: j.priority as u8,
                        }
                    })
                    .collect()
            };
            let (mut packed_jobs, mut packed_total_m, starved_pidx) =
                plan_short_pack_and_starvation(&sched_cands, max_pack_m, now, srtf_starve_turns);
            // #104.5: Keep full-vocab GPU Gumbel rows (`T>0, top_p>=1, top_k<=0`) homogeneous inside
            // packed `LM_HEAD_SLOT_ENDS` batches so a concurrent non-Gumbel request never forces a
            // Gumbel row onto the top-256 fallback (preserving 100% cold-vs-replay parity).
            let is_gumbel_row = |c: &SlotSampleCfg| -> bool {
                c.temperature > 0.0 && c.top_k <= 0 && (!c.top_p.is_finite() || c.top_p >= 0.9999)
            };
            if packed_jobs.len() >= 2 {
                let first_gumbel = is_gumbel_row(&active[packed_jobs[0]].sample_cfg);
                packed_jobs.retain(|&idx| is_gumbel_row(&active[idx].sample_cfg) == first_gumbel);
                packed_total_m = packed_jobs
                    .iter()
                    .map(|&idx| active[idx].prompt_len.saturating_sub(active[idx].prefill_cursor))
                    .sum();
            }
            // Also allow packing >=2 concurrent short GPU-masked `json_schema`/`json_object` prefills
            // into ONE batched `LM_HEAD_SLOT_ENDS` masked forward pass (eliminates 6x serial prefill ramp!).
            let (json_packed_jobs, json_packed_m) = if starved_pidx.is_none() && packed_jobs.len() < 2 {
                let mut jc: Vec<(Instant, usize, usize)> = sched_cands
                    .iter()
                    .filter(|c| {
                        c.has_json_fsm
                            && c.rem > 0
                            && c.rem <= max_pack_m.min(1024)
                            && c.fork_snap_pos == 0
                            && !c.has_vision
                            && !c.prefill_only_state
                    })
                    .map(|c| (c.last_progress, c.rem, c.idx))
                    .collect();
                jc.sort_by_key(|&(ts, rem, _)| (ts, rem));
                let mut pj = Vec::new();
                let mut pm = 0usize;
                for (_, rem, idx) in jc {
                    if pm + rem <= max_pack_m && pj.len() < 64 {
                        pj.push(idx);
                        pm += rem;
                    }
                }
                (pj, pm)
            } else {
                (Vec::new(), 0)
            };
            let defer_solo_pack = starved_pidx.is_none()
                && packed_jobs.len() == 1
                && should_defer_solo_short_prefill_for_pack(
                    has_ready_decode,
                    sched_cands.len(),
                    packed_jobs.len(),
                    packed_total_m,
                    now.saturating_duration_since(active[packed_jobs[0]].last_prefill_progress),
                    interactive_pack_wait_ms,
                );
            if defer_solo_pack {
                // Keep active decode streaming for up to `interactive_pack_wait_ms` so arriving
                // medium-prompt peers pack together into one `LM_HEAD_SLOT_ENDS` forward pass.
            } else if starved_pidx.is_none() && (packed_jobs.len() >= 2 || json_packed_jobs.len() >= 2) {
                let is_json_pack = packed_jobs.len() < 2;
                let batch_jobs = if is_json_pack { json_packed_jobs } else { packed_jobs };
                let batch_m = if is_json_pack { json_packed_m } else { packed_total_m };
                // Age non-selected unparked waiting prefill jobs for starvation-bounded SRTF
                for (i, j) in active.iter_mut().enumerate() {
                    if !j.ready_to_decode && j.donor_leader_slot.is_none() {
                        if batch_jobs.contains(&i) {
                            j.srtf_wait_turns = 0;
                        } else {
                            j.srtf_wait_turns = j.srtf_wait_turns.saturating_add(1);
                        }
                    }
                }
                let mut slots = Vec::with_capacity(batch_m);
                let mut toks = Vec::with_capacity(batch_m);
                let mut poss = Vec::with_capacity(batch_m);
                let mut et4 = Vec::with_capacity(batch_m);
                let mut row_lid = Vec::with_capacity(batch_m);
                let mut row_lsc = Vec::with_capacity(batch_m);
                let mut row_gid = Vec::with_capacity(batch_m);
                let mut row_gal = Vec::with_capacity(batch_m);
                let mut scfgs = Vec::with_capacity(batch_jobs.len());
                let mut row_words = 0usize;
                let mut packed_masks: Vec<u32> = Vec::new();
                for &idx in &batch_jobs {
                    if is_json_pack {
                        let mask_arc = active[idx]
                            .json_fsm
                            .as_ref()
                            .map(|f| f.build_mask_words_arc(&json_vocab));
                        if let Some(m) = mask_arc {
                            if row_words == 0 {
                                row_words = m.len();
                                packed_masks.reserve(batch_jobs.len() * row_words);
                            }
                            packed_masks.extend_from_slice(&m);
                        }
                    }
                    let j = &mut active[idx];
                    let (egid, egal) = j.effective_glp();
                    scfgs.push(j.next_sample_cfg());
                    for p in j.prefill_cursor..j.prompt_len {
                        slots.push(j.slot_id);
                        toks.push(j.history[p]);
                        poss.push(p as i32);
                        et4.push(j.toks4_at(p));
                        row_lid.push(j.plugin.lora_id);
                        row_lsc.push(j.plugin.lora_scale);
                        row_gid.push(egid);
                        row_gal.push(egal);
                    }
                }
                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                let fwd_res = if is_json_pack && row_words > 0 {
                    let mrc = engine.set_vocab_mask_batch_head(&packed_masks, batch_jobs.len(), row_words);
                    let r = match mrc {
                        Ok(()) => engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_SLOT_ENDS, &scfgs),
                        Err(e) => Err(e),
                    };
                    if let Err(e) = engine.set_vocab_mask_head(None) {
                        // A stale GPU vocab mask silently corrupts every later non-JSON request on
                        // this worker, so check (aligning with the other mask-clear sites) instead
                        // of swallowing the error, and propagate it to the batch as well.
                        let msg = format!("clear vocab mask: {e}");
                        exit_if_fatal_cluster_err("batched_short_prefill_clear_vocab_mask", &msg);
                        match r {
                            Err(prev) => Err(format!("{prev}; {msg}")),
                            Ok(_) => Err(msg),
                        }
                    } else {
                        r
                    }
                } else {
                    engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_SLOT_ENDS, &scfgs)
                };
                match fwd_res {
                    Ok(first_toks) => {
                        let mut to_remove = Vec::new();
                        for (bi, &idx) in batch_jobs.iter().enumerate() {
                            let j = &mut active[idx];
                            let prev_cur = j.prefill_cursor;
                            j.prefill_cursor = j.prompt_len;
                            if j.prefix_target > 0 && prev_cur < j.prefix_target {
                                // Save SWA-128 snapshot when prompt_len == prefix_target + 1 (exact 128-tok boundary!)
                                // so `129..1024t` batched short prefills achieve 100% prefix cache hit on follow-ups!
                                let save_snap = j.prompt_len == j.prefix_target + 1;
                                let (snap_opt, pt_swapped) =
                                    j.lease.commit_computed_prefix_ex(&j.history[..j.prompt_len], j.prefix_target, save_snap);
                                if pt_swapped {
                                    let pt = j.lease.snapshot_page_tables();
                                    if let Err(e) = engine.sync_slot_page_tables_head(j.slot_id, &pt) {
                                        eprintln!("[WenFeng GPU] batched_short_prefill pt_swapped sync FAILED: {e}");
                                        exit_if_fatal_cluster_err("batched_short_prefill_pt_swapped", &e);
                                        let _ = j.out_tx.send(GpuTokenEvent::Error);
                                        to_remove.push(idx);
                                        continue;
                                    }
                                    j.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                                if let Some(sid) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(j.slot_id, sid) {
                                        eprintln!("[WenFeng GPU] batched_short_prefill save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("batched_short_prefill_save_swa_snap", &e);
                                    }
                                }
                            } else if j.vision_spans.is_empty() && j.prompt_len > 16 && j.prompt_len <= PREFIX_BLOCK_TOKENS {
                                let target_short = (j.prompt_len - 1) & !1;
                                if prev_cur < target_short {
                                    if let Some((snap_id, pairs, n_pairs)) = j.lease.commit_short_prefix(&j.history[..j.prompt_len]) {
                                        finish_prefix_snapshot_commit(
                                            "batched_short_prefill_short_prefix",
                                            &mut engine,
                                            &kv_pool,
                                            j.slot_id,
                                            snap_id,
                                            &pairs[..n_pairs],
                                        );
                                    }
                                }
                            }
                            if !j.prefill_only_state {
                                if let Some((ex_sid, ex_pairs, ex_n)) = j.lease.commit_exact_replay(&j.history[..j.prompt_len]) {
                                    if finish_prefix_snapshot_commit(
                                        "batched_short_prefill_exact_replay",
                                        &mut engine,
                                        &kv_pool,
                                        j.slot_id,
                                        ex_sid,
                                        &ex_pairs[..ex_n],
                                    ) {
                                        if let Err(e) = engine.save_last_hidden_snap_head(ex_sid, bi as i32) {
                                            let _ = kv_pool.lock().map(|mut p| p.rollback_short_prefix(ex_sid));
                                            eprintln!("[WenFeng GPU] batched_short_prefill save_last_hidden FAILED: {e}");
                                            exit_if_fatal_cluster_err("batched_short_prefill_save_last_hidden", &e);
                                        }
                                    }
                                }
                            }
                            let asalt = j.alias_salt();
                            if j.lease.image_spans().is_empty() {
                                spec_mem.record_slice(asalt, &j.history);
                                if !j.plugin.has_active() {
                                    shared_pld.record_tail(&j.history, j.history.len().min(128));
                                }
                            }
                            let mut first_tok = first_toks.get(bi).copied().unwrap_or(TOKEN_EOS);
                            if quarantine_if_corrupt_token(j, first_tok, "batched_short_prefill") {
                                to_remove.push(idx);
                                continue;
                            }
                            j.lease.filter_committed_token(&mut first_tok, &metrics);
                            j.observe_shield_token(first_tok, &shield_vocab);
                            if let Some(ref mut fsm) = j.json_fsm {
                                fsm.advance_committed(first_tok, &json_vocab);
                            }
                            if (!j.ignore_eos && first_tok == TOKEN_EOS) || j.max_tokens == 0 {
                                let _ = j.out_tx.send(GpuTokenEvent::Done);
                                to_remove.push(idx);
                            } else if j.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                                to_remove.push(idx);
                            } else {
                                j.t_first_tok = Some(Instant::now());
                                j.decoded = 1;
                                if j.decoded >= j.max_tokens {
                                    let _ = j.out_tx.send(GpuTokenEvent::Done);
                                    to_remove.push(idx);
                                } else {
                                    j.history.push(first_tok);
                                    spec_mem.record_tail(asalt, &j.history, 1);
                                    j.pending_next_tok = first_tok;
                                    j.ready_to_decode = true;
                                }
                            }
                        }
                        to_remove.sort_unstable();
                        for &idx in to_remove.iter().rev() {
                            active.remove(idx);
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] batched short prefill error: {e}");
                        let mut to_remove = batch_jobs;
                        to_remove.sort_unstable();
                        for &idx in to_remove.iter().rev() {
                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                            active.remove(idx);
                        }
                        exit_if_fatal_cluster_err("batched_short_prefill", &e);
                    }
                }
            } else if let Some(pidx) = select_srtf_prefill_idx(&sched_cands, starved_pidx) {
                // Age other non-parked waiting prefill jobs so long prompts never starve under continuous bursts
                for (i, j) in active.iter_mut().enumerate() {
                    if !j.ready_to_decode && j.donor_leader_slot.is_none() {
                        if i == pidx {
                            j.srtf_wait_turns = 0;
                        } else {
                            j.srtf_wait_turns = j.srtf_wait_turns.saturating_add(1);
                        }
                    }
                }
                let base_chunk = base_prefill_chunk;
                let selected_slot_id = active[pidx].slot_id;
                let min_donor_split: Option<usize> = active
                    .iter()
                    .filter(|w| {
                        w.donor_leader_slot == Some(selected_slot_id)
                            && w.donor_target_pos >= PREFIX_BLOCK_TOKENS
                            && (w.donor_target_pos % PREFIX_BLOCK_TOKENS) == 0
                    })
                    .map(|w| w.donor_target_pos)
                    .min();
                let active_count = active.len();
                let n_dec_ready = active.iter().filter(|a| a.ready_to_decode).count();
                let job = &mut active[pidx];
                // Pass 2: lazily upgrade ONLY the ONE selected prefill job into SWA-Bridge
                // so it promotes the permanent fork snapshot ONCE for all other waiting agents!
                if !job.reattach_checked
                    && !job.prefill_only_state
                    && job.prefill_cursor == job.bridge_start_pos
                    && job.prompt_len >= PREFIX_BLOCK_TOKENS * 2
                {
                    let res = job.lease.reattach_prefix_if_better(&job.history[..job.prompt_len], true);
                    let was_pool_err = res.is_err();
                    if let Err(e) = apply_reattach_with(
                        job,
                        res,
                        &mut engine,
                        |eng, sid, pt| eng.sync_slot_page_tables_head(sid, pt),
                        |eng, pairs| eng.copy_kv_pages_head(pairs),
                        |eng, sid, snap| eng.load_swa_snap_head(sid, snap),
                    ) {
                        if was_pool_err {
                            job.reattach_checked = true;
                            eprintln!("[WenFeng GPU] pass-2 prefix reattach skipped slot={}: {e}", job.slot_id);
                        } else {
                            eprintln!("[WenFeng GPU] pass-2 prefix reattach GPU sync error slot={}: {e}", job.slot_id);
                            let _ = job.out_tx.send(GpuTokenEvent::Error);
                            active.remove(pidx);
                            exit_if_fatal_cluster_err("pass2_reattach", &e);
                            continue;
                        }
                    }
                    if job.exact_replay_snap_id.is_some() {
                        continue;
                    }
                }
                let start = job.prefill_cursor;
                let rem_total = job.prompt_len.saturating_sub(start);
                let in_swa_bridge = job.fork_snap_pos > 0 && start < job.fork_snap_pos;
                let job_has_plugins = job.plugin.has_active();
                // On-Demand Adaptive Layer-Boundary Interleaved SP4 Prefill + Prefill Bypass!
                // Active for ALL large SP4 prefills (>= sp4_interleave_min_rem), including solo prefills,
                // so newly arriving short/cached queries bypass at the next ~300ms layer boundary instead
                // of stalling behind a 1.85s non-interleaved 32K chunk! Solo keeps full `base_chunk` (32K).
                let has_other_active = has_ready_decode || active_count > 1;
                let eff_ilv_min_rem = if !job.vision_spans.is_empty() && has_ready_decode {
                    sp4_interleave_min_rem.min(2048)
                } else {
                    sp4_interleave_min_rem
                };
                let want_sp4_interleave = sp4_interleave_on
                    && !in_swa_bridge
                    && !job_has_plugins
                    && rem_total >= eff_ilv_min_rem;
                let pchunk = if in_swa_bridge {
                    if has_ready_decode { base_chunk.min(2048) } else { base_chunk }
                } else if want_sp4_interleave {
                    if has_other_active {
                        base_chunk.min(sp4_interleave_chunk).min(interactive_chunk.max(8192))
                    } else {
                        base_chunk
                    }
                } else if has_ready_decode {
                    // Concurrency-aware non-interleaved prefill slice (128-aligned): keeps decode
                    // ITL smooth under medium/high concurrency while preserving solo 32K throughput!
                    let dec_cap = if n_dec_ready > 8 {
                        1024
                    } else if n_dec_ready > 2 {
                        1536
                    } else {
                        2048
                    };
                    let ic = base_chunk.min(interactive_chunk).min(dec_cap);
                    if rem_total <= ic + 512 {
                        base_chunk.min(rem_total)
                    } else {
                        ic
                    }
                } else {
                    // Full 32K SP4 chunks now supported natively for BOTH base AND active LoRA/GLP plugins!
                    base_chunk
                };
                let mut end = (start + pchunk).min(job.prompt_len);
                // SWA-Bridge: end bridge chunk cleanly right at `fork_snap_pos` (exact 128-tok aligned SP4!)
                // so 40L SWA-128 ring lands bit-exact at `fork_snap_pos` and promotes a permanent fork snapshot!
                if in_swa_bridge && end > job.fork_snap_pos {
                    end = job.fork_snap_pos;
                }
                // Only split at prefix_target if it does NOT fit inside the final chunk; otherwise capture
                // the 0-ULP SWA-128 snapshot INLINE (eliminates the M=1..127 228ms remainder chunk!)
                if !in_swa_bridge && start < job.prefix_target && end > job.prefix_target && job.prompt_len - start > pchunk {
                    end = job.prefix_target;
                }
                // Shared System+Tools Prefix Split + Live-Donor SWA Fork:
                // When a 128-token-aligned system+tools boundary or parked follower `donor_target_pos`
                // falls strictly inside this chunk (with `start` 4-aligned), split right at that boundary
                // and save a 0-ULP SWA-128 snapshot so sequential Agent turns AND concurrent bursts get
                // ~95-100% prefix cache reuse even below 5,760 tokens!
                let mut hit_mid_swa_split = false;
                let first_vis_start = job.vision_spans.iter().map(|s| s.0).min().unwrap_or(usize::MAX);
                if !in_swa_bridge
                    && !job.prefill_only_state
                    && (start & 3) == 0
                {
                    let mut best_split: Option<usize> = None;
                    for cand in [
                        (job.sys_prefix_split_pos >= PREFIX_BLOCK_TOKENS
                            && (job.sys_prefix_split_pos % PREFIX_BLOCK_TOKENS) == 0)
                            .then_some(job.sys_prefix_split_pos),
                        min_donor_split,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        // Allow pre-image text prefix split even on multimodal requests (as long as
                        // `cand <= first_vis_start`, preserving 100% pre-image KV cache on image swaps!)
                        if cand > start && cand < job.prefix_target && cand < end && cand <= first_vis_start && cand - start >= PREFIX_BLOCK_TOKENS {
                            best_split = Some(best_split.map_or(cand, |b| b.min(cand)));
                        }
                    }
                    if let Some(split_pos) = best_split {
                        end = split_pos;
                        hit_mid_swa_split = true;
                    }
                }
                // WF-FrontAlign-CED: for long prompts (>= 4096) with even-aligned rem == 2 (prompt_len % 4 == 2),
                // emit the 2-token alignment sliver FIRST under CED (L0..L19 only, ~12 ms vs ~150 ms 40L tail pass)
                // while keeping subsequent chunk starts even (preserving 420B local CSA2 compression!).
                if !in_swa_bridge
                    && !hit_mid_swa_split
                    && !job.prefill_only_state
                    && job.vision_spans.is_empty()
                    && start == 0
                    && job.prompt_len >= 4096
                    && (job.prompt_len & 3) == 2
                {
                    end = 2;
                }
                // Keep large SP=4 prefill chunks (>= 1024) a multiple of 4 so M_sp = m / 4 hits Replicated-Dense SP=4;
                // for 512..1023 non-multiple-of-4 prompts (e.g. 509t / 755t), finish in ONE TP4 MXFP4-dbuf32 pass
                // instead of splitting off a slow 1..3-token remainder pass!
                if !hit_mid_swa_split && end - start >= 1024 && ((end - start) & 3) != 0 {
                    end = start + ((end - start) & !3);
                }
                // For medium prompts (`2048..4095`) whose final chunk lands exactly on `prompt_len` with a non-zero
                // sub-block remainder (`4..124` tokens past `prefix_target`), stop 4 tokens early (still % 4 == 0!)
                // so we capture a 0-ULP exact SWA-128 + KV tail snapshot right at `prompt_len - 4`!
                // For long prompts (`>= 4096`), inline SWA snapshotting already captures `prefix_target` (~99.8% of
                // prompt) with zero extra chunk, avoiding a wasteful trailing 40-layer M=4 TP4 pass (+120-160 ms!).
                if !in_swa_bridge
                    && !job.prefill_only_state
                    && job.vision_spans.is_empty()
                    && job.prompt_len >= 2048
                    && job.prompt_len < 4096
                    && end == job.prompt_len
                    && end > job.prefix_target + 4
                    && end - start >= 1028
                {
                    end -= 4;
                }
                let is_last_chunk = end == job.prompt_len;
                let hit_fork_snap = in_swa_bridge && end == job.fork_snap_pos;
                let crossed_ckpt = !in_swa_bridge && job.prefix_target > 0 && start < job.prefix_target && end > job.prefix_target;
                let hit_exact_ckpt = !in_swa_bridge && job.prefix_target > 0 && end == job.prefix_target;
                let m = end - start;
                let slots = vec![job.slot_id; m];
                let mut toks = Vec::with_capacity(m);
                let mut poss = Vec::with_capacity(m);
                let mut et4 = Vec::with_capacity(m);
                for p in start..end {
                    toks.push(job.history[p]);
                    poss.push(p as i32);
                    et4.push(job.toks4_at(p));
                }
                let lm_mode = if is_last_chunk { LM_HEAD_LAST_ONLY } else { LM_HEAD_SKIP };
                // 0-ULP Exact CED target: preserve [fork_snap_pos - 2541 .. fork_snap_pos) during SWA-Bridge,
                // or [prefix_target - 2541 .. end) when crossing prefix_target inline!
                let ced_target = if in_swa_bridge {
                    job.fork_snap_pos as i32
                } else if hit_mid_swa_split {
                    end as i32
                } else if crossed_ckpt || (end <= job.prefix_target && job.prefix_target > 0) {
                    job.prefix_target as i32
                } else {
                    job.prompt_len as i32
                };
                if in_swa_bridge {
                    let zero_swa = start == job.bridge_start_pos;
                    let _ = engine.set_kv_readonly_end_head(job.slot_id, job.readonly_kv_end as i32, zero_swa);
                }
                if crossed_ckpt {
                    let _ = engine.set_inline_swa_snap_head(job.slot_id, INLINE_SWA_SNAP_SLOT, job.prefix_target as i32);
                }
                // Cross-Chunk L1 Engram Prefetch: overlap next chunk's L1 NVMe fetch with current chunk's L2..L19!
                // Skip when vision spans are active so multi-chunk vision prefills always use exact `build_engram_toks4` masking (#85).
                if !is_last_chunk && !has_ready_decode && job.vision_spans.is_empty() {
                    let n_start = end;
                    let mut n_end = (n_start + pchunk).min(job.prompt_len);
                    if job.fork_snap_pos > 0 && n_start < job.fork_snap_pos && n_end > job.fork_snap_pos {
                        n_end = job.fork_snap_pos;
                    } else if n_start < job.prefix_target && n_end > job.prefix_target && job.prompt_len - n_start > pchunk {
                        n_end = job.prefix_target;
                    }
                    if n_end - n_start >= 512 && ((n_end - n_start) & 3) != 0 {
                        n_end = n_start + ((n_end - n_start) & !3);
                    }
                    if n_end - n_start >= 512 && ((n_end - n_start) & 3) == 0 {
                        let prev3 = [
                            if n_start >= 1 { job.history[n_start - 1] } else { ENGRAM_PAD_TOK },
                            if n_start >= 2 { job.history[n_start - 2] } else { ENGRAM_PAD_TOK },
                            if n_start >= 3 { job.history[n_start - 3] } else { ENGRAM_PAD_TOK },
                        ];
                        let _ = engine.queue_next_l1_engram_head(
                            job.slot_id,
                            n_start as i32,
                            prev3,
                            &job.history[n_start..n_end],
                        );
                    }
                }
                let scfg = if is_last_chunk { job.next_sample_cfg() } else { SlotSampleCfg::default() };
                let mut vis_err: Option<String> = None;
                let mut vis_set = false;
                if !job.vision_spans.is_empty() {
                    let (vis_rows, vis_bf16) =
                        collect_chunk_vision_inject(&job.vision_spans, start, end, HIDDEN_SIZE);
                    if !vis_rows.is_empty() {
                        if let Err(e) = engine.set_vision_inject_head(&vis_rows, &vis_bf16) {
                            vis_err = Some(e);
                        } else {
                            vis_set = true;
                        }
                    }
                }
                let use_json_mask = is_last_chunk && job.needs_vocab_mask_now();
                let job_slot_id = job.slot_id;
                let (job_egid, job_egal) = job.effective_glp();
                if vis_err.is_none() {
                    let plug_res = if job_has_plugins {
                        let row_lid = vec![job.plugin.lora_id; m];
                        let row_lsc = vec![job.plugin.lora_scale; m];
                        let row_gid = vec![job_egid; m];
                        let row_gal = vec![job_egal; m];
                        engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal)
                    } else {
                        engine.set_batch_plugins_head(&[], &[], &[], &[])
                    };
                    if let Err(e) = plug_res {
                        vis_err = Some(e);
                    }
                }
                let do_interleave = want_sp4_interleave && !use_json_mask && vis_err.is_none() && m >= 8192 && (m & 3) == 0;
                if use_json_mask && vis_err.is_none() {
                    if let Some(mask) = resolve_job_effective_mask(job, &json_vocab) {
                        if let Err(e) = engine.set_vocab_mask_head(Some(&mask)) {
                            exit_if_fatal_cluster_err("prefill_set_vocab_mask", &e);
                            vis_err = Some(e);
                        }
                    }
                }
                if vis_err.is_some() && vis_set {
                    let _ = engine.set_vision_inject_head(&[], &[]);
                }
                let _prefill_active_guard = if m >= 4096 {
                    metrics.active_prefills.fetch_add(1, Ordering::Relaxed);
                    struct PrefillGuard<'a>(&'a std::sync::atomic::AtomicUsize);
                    impl<'a> Drop for PrefillGuard<'a> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    Some(PrefillGuard(&metrics.active_prefills))
                } else {
                    None
                };
                let fwd_res = match vis_err {
                    Some(e) => Err(e),
                    None if use_json_mask => {
                        let cfgs = [scfg];
                        engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, lm_mode, &cfgs)
                    }
                    None if do_interleave => {
                        let hb_ref = &wd_hb_ms;
                        let mut cb = |eng: &mut ResidentClusterEngine| -> Result<(), String> {
                            hb_ref.store(now_epoch_ms(), Ordering::Release);
                            let did_dec = run_interleave_boundary_step(
                                eng,
                                &rx,
                                &mut deferred_cmds,
                                &mut active,
                                job_slot_id,
                                &mut spec_mem,
                                &metrics,
                                &json_vocab,
                                &shield_vocab,
                            )?;
                            if did_dec {
                                let _ = run_interleave_boundary_step(
                                    eng,
                                    &rx,
                                    &mut deferred_cmds,
                                    &mut active,
                                    job_slot_id,
                                    &mut spec_mem,
                                    &metrics,
                                    &json_vocab,
                                    &shield_vocab,
                                )?;
                            }
                            Ok(())
                        };
                        engine.forward_batch_head_ced_sampled_interleaved(
                            &slots, &toks, &poss, &et4, lm_mode, ced_target, scfg, &mut cb,
                        )
                    }
                    None => engine.forward_batch_head_ced_sampled(&slots, &toks, &poss, &et4, lm_mode, ced_target, scfg),
                };
                if use_json_mask {
                    if let Err(e) = engine.set_vocab_mask_head(None) {
                        exit_if_fatal_cluster_err("prefill_clear_vocab_mask", &format!("clear vocab mask: {e}"));
                    }
                }
                if in_swa_bridge {
                    let _ = engine.set_kv_readonly_end_head(job_slot_id, 0, false);
                }
                if crossed_ckpt && fwd_res.is_err() {
                    // Symmetric error-path cleanup: release the inline SWA-128 capture point set above
                    // so `c->inline_snap_id` cannot stay sticky on this slot (a sticky capture point
                    // disables the seg_graph fast path and can silently overwrite the snap slot on a
                    // later unrelated request reusing this slot_id).
                    if let Err(e) = engine.set_inline_swa_snap_head(job_slot_id, -1, 0) {
                        exit_if_fatal_cluster_err("prefill_clear_inline_swa_snap", &e);
                    }
                }
                let Some(pidx) = active.iter().position(|j| j.slot_id == job_slot_id) else {
                    continue;
                };
                let job = &mut active[pidx];
                match fwd_res {
                    Ok(out_toks) => {
                        job.prefill_cursor = end;
                        job.last_prefill_progress = Instant::now();
                        job.reattach_checked = true;
                        let mut pt_sync_failed = false;
                        if hit_fork_snap {
                            if let Some(fork_sid) = job.lease.attach_fork_swa_snap(job.fork_snap_pos) {
                                if let Err(e) = engine.save_swa_snap_head(job.slot_id, fork_sid) {
                                    eprintln!("[WenFeng GPU] fork save_swa_snap FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_fork_save_swa_snap", &e);
                                }
                            }
                            job.readonly_kv_end = 0;
                            job.fork_snap_pos = 0;
                        } else if hit_exact_ckpt || crossed_ckpt {
                            let (snap_opt, pt_swapped) =
                                job.lease.commit_computed_prefix(&job.history[..job.prompt_len], job.prefix_target);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill ckpt pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_ckpt_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                            if !pt_sync_failed {
                                if let Some(snap_id) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(job.slot_id, snap_id) {
                                        eprintln!("[WenFeng GPU] prefill ckpt save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("prefill_ckpt_save_swa_snap", &e);
                                    }
                                } else if crossed_ckpt {
                                    let _ = engine.set_inline_swa_snap_head(job.slot_id, -1, 0);
                                }
                            }
                            // Capture 0-ULP exact even-tail sub-block snapshot when crossing `prefix_target`
                            // at an even `end < prompt_len` (now also enabled for vision prompts via mm_hash!).
                            if !pt_sync_failed
                                && crossed_ckpt
                                && !job.prefill_only_state
                                && end > job.prefix_target
                                && (end & 1) == 0
                                && end < job.prompt_len
                            {
                                if let Some((tail_sid, pairs, n_pairs)) = job.lease.commit_tail_prefix(&job.history[..end]) {
                                    finish_prefix_snapshot_commit(
                                        "prefill_crossed_ckpt_tail_prefix",
                                        &mut engine,
                                        &kv_pool,
                                        job.slot_id,
                                        tail_sid,
                                        &pairs[..n_pairs],
                                    );
                                }
                            }
                        } else if hit_mid_swa_split {
                            // Commit Radix CSA2 blocks AND save an exact 0-ULP SWA-128 snapshot right at
                            // `sys_prefix_split_pos` / `donor_target_pos` so sequential Agent turns & parked
                            // Live-Donor peers attach instantly with zero redundant prefill!
                            let (snap_opt, pt_swapped) =
                                job.lease.commit_computed_prefix(&job.history[..job.prompt_len], end);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill mid_split pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_mid_split_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                            if !pt_sync_failed {
                                if let Some(snap_id) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(job.slot_id, snap_id) {
                                        eprintln!("[WenFeng GPU] prefill mid_split save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("prefill_mid_split_save_swa_snap", &e);
                                    }
                                }
                            }
                        } else if !in_swa_bridge && end >= PREFIX_BLOCK_TOKENS && (end % PREFIX_BLOCK_TOKENS) == 0 && end < job.prefix_target {
                            // Partial-Chunk CSA2 Commit: publish L0..L20 CSA2 blocks immediately after each 24K chunk
                            // so concurrent agents can SWA-Bridge off Chunk 1 while Agent 1 prefills Chunk 2!
                            let (_, pt_swapped) =
                                job.lease.commit_computed_prefix_ex(&job.history[..job.prompt_len], end, false);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill partial pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_partial_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                        }
                        if pt_sync_failed {
                            let _ = job.out_tx.send(GpuTokenEvent::Error);
                            active.remove(pidx);
                            continue;
                        }
                        if is_last_chunk {
                            let had_vision = !job.vision_spans.is_empty();
                            if !had_vision && job.prefix_target == 0 && job.prompt_len > 16 && job.prompt_len <= PREFIX_BLOCK_TOKENS {
                                let target_short = (job.prompt_len - 1) & !1;
                                if start < target_short {
                                    if let Some((snap_id, pairs, n_pairs)) = job.lease.commit_short_prefix(&job.history[..job.prompt_len]) {
                                        finish_prefix_snapshot_commit(
                                            "prefill_last_chunk_short_prefix",
                                            &mut engine,
                                            &kv_pool,
                                            job.slot_id,
                                            snap_id,
                                            &pairs[..n_pairs],
                                        );
                                    }
                                }
                            }
                            if !job.prefill_only_state {
                                if let Some((ex_sid, ex_pairs, ex_n)) = job.lease.commit_exact_replay(&job.history[..job.prompt_len]) {
                                    if finish_prefix_snapshot_commit(
                                        "prefill_last_chunk_exact_replay",
                                        &mut engine,
                                        &kv_pool,
                                        job.slot_id,
                                        ex_sid,
                                        &ex_pairs[..ex_n],
                                    ) {
                                        if let Err(e) = engine.save_last_hidden_snap_head(ex_sid, 0) {
                                            let _ = kv_pool.lock().map(|mut p| p.rollback_short_prefix(ex_sid));
                                            eprintln!("[WenFeng GPU] prefill_last_chunk save_last_hidden FAILED: {e}");
                                            exit_if_fatal_cluster_err("prefill_last_chunk_save_last_hidden", &e);
                                        }
                                    }
                                }
                            }
                            let asalt = job.alias_salt();
                            if had_vision {
                                job.vision_spans.clear();
                                job.vision_spans.shrink_to_fit();
                            } else if job.lease.image_spans().is_empty() {
                                let rec_start = job.history.len().saturating_sub(1024);
                                spec_mem.record_slice(asalt, &job.history[rec_start..]);
                            }
                            if job.prefill_only_state {
                                let hashes = job.lease.slot_prefix_hashes();
                                let _ = job.out_tx.send(GpuTokenEvent::StateReady(hashes));
                                active.remove(pidx);
                            } else {
                                let mut first_tok = *out_toks.last().unwrap_or(&TOKEN_EOS);
                                if quarantine_if_corrupt_token(job, first_tok, "chunked_prefill") {
                                    active.remove(pidx);
                                    continue;
                                }
                                let was_thinking = job.lease.in_thinking();
                                job.lease.filter_committed_token(&mut first_tok, &metrics);
                                job.observe_shield_token(first_tok, &shield_vocab);
                                if let Some(ref mut fsm) = job.json_fsm {
                                    fsm.advance_committed(first_tok, &json_vocab);
                                }
                                let in_t_after = job.lease.in_thinking();
                                if let Some(ref mut pm) = job.pivot_mask {
                                    pm.advance_committed(first_tok, in_t_after);
                                }
                                job.arm_nonempty_after_think_if_exited(was_thinking);
                                if (!job.ignore_eos && first_tok == TOKEN_EOS) || job.max_tokens == 0 {
                                    let _ = job.out_tx.send(GpuTokenEvent::Done);
                                    active.remove(pidx);
                                } else {
                                    if job.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                                        active.remove(pidx);
                                    } else {
                                        job.t_first_tok = Some(Instant::now());
                                        job.decoded = 1;
                                        if job.decoded >= job.max_tokens {
                                            let _ = job.out_tx.send(GpuTokenEvent::Done);
                                            active.remove(pidx);
                                        } else {
                                            job.history.push(first_tok);
                                            spec_mem.record_tail(asalt, &job.history, 1);
                                            job.pending_next_tok = first_tok;
                                            job.ready_to_decode = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] prefill error slot={}: {e}", job.slot_id);
                        let _ = job.out_tx.send(GpuTokenEvent::Error);
                        active.remove(pidx);
                        exit_if_fatal_cluster_err("prefill", &e);
                    }
                }
            }

            // 3. Short-Prefill Batch-Sync Drain:
            // When 2..5 short prompts (rem <= 256, e.g. C=4 in strict BINV=1 zone) arrive together,
            // drain up to 4 short single-slot prefills back-to-back before entering batched decode!
            // Preserves 100% bit-exact BINV=1 while cutting C=4 TTFT 4x (~0.84s -> ~0.20s) and boosting C=4 +25-35%!
            let has_short_pending_prefill = active.iter().any(|j| {
                !j.ready_to_decode
                    && j.donor_leader_slot.is_none()
                    && !j.cancel.load(Ordering::Acquire)
                    && j.fork_snap_pos == 0
                    && j.prompt_len.saturating_sub(j.prefill_cursor) <= 1024
            });
            let has_fresh_pending_prefill = !has_ready_decode
                && active.iter().any(|j| {
                    !j.ready_to_decode
                        && j.donor_leader_slot.is_none()
                        && !j.cancel.load(Ordering::Acquire)
                        && j.fork_snap_pos == 0
                        && j.prefill_cursor == j.bridge_start_pos
                });
            let short_streak_cap = if has_ready_decode { 1 } else { 8 };
            if !defer_solo_pack
                && starved_pidx.is_none()
                && (has_short_pending_prefill || has_fresh_pending_prefill)
                && short_prefill_streak < short_streak_cap
            {
                short_prefill_streak += 1;
                continue;
            }
            short_prefill_streak = 0;

            // 4. Run Continuous-Batched Decode Steps across ALL ready active slots (`B = 1..max_concurrency`)!
            // Under mixed short-prefill bursts (rem <= 512), yield after 1 decode step so C=8..C=32 TTFT stays tight;
            // under heavy long-prefill chunks, run `interactive_burst` steps between 4K/16K slices for fluent streaming!
            let has_pending_prefill = active
                .iter()
                .any(|j| !j.ready_to_decode && !j.cancel.load(Ordering::Acquire));
            let has_ultra_long_prefill = active.iter().any(|j| {
                !j.ready_to_decode
                    && !j.cancel.load(Ordering::Acquire)
                    && j.prompt_len > crate::scheduler::ULTRA_LONG_CTX_TOKENS
            });
            let decode_burst = if has_short_pending_prefill {
                1
            } else if has_ultra_long_prefill {
                interactive_burst.max(4)
            } else if has_pending_prefill {
                interactive_burst
            } else {
                1
            };
            for burst_i in 0..decode_burst {
                if burst_i > 0 {
                    let mut new_arrival = false;
                    while let Ok(job) = rx.try_recv() {
                        if let GpuCommand::GracefulShutdown(ack) = job {
                            shutdown_ack = Some(ack);
                            new_arrival = true;
                            break;
                        }
                        if let Err(e) = accept_job(&mut engine, &mut active, job) {
                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                            exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                        } else {
                            new_arrival = true;
                        }
                    }
                    active.retain(|j| !j.cancel.load(Ordering::Acquire));
                    if new_arrival || active.is_empty() {
                        break;
                    }
                }
            let mut dec_indices: Vec<usize> = Vec::new();
            let mut kv_oom_indices: Vec<usize> = Vec::new();
            for (idx, j) in active.iter_mut().enumerate() {
                if !j.ready_to_decode || j.cancel.load(Ordering::Acquire) {
                    continue;
                }
                let next_total = j.history.len();
                if j.lease.reserve(next_total).is_err() {
                    kv_oom_indices.push(idx);
                    continue;
                }
                let cur_lens = j.lease.page_table_lens();
                if cur_lens != j.synced_pt_lens {
                    let pt = j.lease.snapshot_page_tables();
                    if let Err(e) = engine.sync_slot_page_tables_delta_head(j.slot_id, j.synced_pt_lens, &pt) {
                        eprintln!("[WenFeng GPU] sync PT grow error slot={}: {e}", j.slot_id);
                        kv_oom_indices.push(idx);
                        continue;
                    }
                    j.synced_pt_lens = cur_lens;
                }
                dec_indices.push(idx);
            }
            if !kv_oom_indices.is_empty() {
                for &idx in kv_oom_indices.iter().rev() {
                    eprintln!(
                        "[WenFeng GPU] KV pool exhausted mid-decode slot={}; terminating request with Error (no silent truncation)",
                        active[idx].slot_id
                    );
                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                    active.remove(idx);
                }
                continue;
            }

            if !dec_indices.is_empty() {
                // Partition normal slots from GPU-masked JSON grammar slots so a single structured-output
                // tenant NEVER downgrades concurrent normal chat slots out of batched speculative decode.
                // 0-ULP Grammar-Guided Speculative Decode (C=1 AND C>=2!): for any greedy (`T=0` / `top_k=1`)
                // JSON/schema slot, run full batched D-Spark + SpecMem + PLD verification unmasked and validate
                // every accepted token against `JsonGrammarFsm::try_step_token` (`argmax_{Valid} == argmax_V`
                // whenever `argmax_V ∈ Valid` -> mathematically 100% 0-ULP bit-exact, ~2x faster on C=4 JSON
                // and zero 2x batch-split weight-read penalty when mixed with normal chat slots!), falling
                // back to a 1-token GPU-masked step ONLY on the rare (<1%) token where unconstrained argmax
                // leaves the JSON grammar!
                let mut normal_dec = Vec::with_capacity(dec_indices.len());
                let mut json_slot_ids: Vec<i32> = Vec::new();
                for &idx in &dec_indices {
                    let j = &active[idx];
                    let can_greedy_json_spec = engine.dspark_enabled()
                        && should_attach_json_vocab_mask(j.prefill_only_state, j.json_fsm.as_ref())
                        && j.pivot_mask.is_none()
                        && (j.sample_cfg.temperature <= 0.0 || j.sample_cfg.top_k == 1)
                        && !j.force_masked_next_step
                        && j.history.len() >= 2
                        && (j.decoded + 1 < j.max_tokens);
                    if !can_greedy_json_spec && j.needs_vocab_mask_now() {
                        json_slot_ids.push(j.slot_id);
                    } else {
                        normal_dec.push(idx);
                    }
                }
                // Track >256K admissions cleanly while batching <=256K and >256K decode slots
                // together in one pass: `np4_idx_paged_grouped_splitk_mxfp8_kernel` already splits
                // all 48 SMs proportionally by page count with Exact B&B pruning, so alternating
                // `tick % 2` only doubled 552B model weight reads and halved concurrent TPS!
                for &i in &normal_dec {
                    let hlen = active[i].history.len();
                    active[i].lease.mark_ultra_long_if_crossed(hlen);
                }
                let dec_indices = normal_dec;
                let mut ran_spec = false;
                if !dec_indices.is_empty() {
                // 100% Lossless 3-Layer D-Spark MTP Speculative Decode for BOTH T=0.0 (Argmax)
                // AND T>0.0 / Mixed Batches (Exact Leviathan Rejection Sampling over TP4 Top-256 logits)!
                let b_dec = dec_indices.len();
                let all_greedy = dec_indices.iter().all(|&idx| {
                    active[idx].sample_cfg.temperature <= 0.0 || active[idx].sample_cfg.top_k == 1
                });
                let can_spec = engine.dspark_enabled()
                    && b_dec <= 64
                    && if b_dec == 1 {
                        let j = &active[dec_indices[0]];
                        j.history.len() >= 2 && (j.decoded + 1 < j.max_tokens)
                    } else {
                        dec_indices.iter().all(|&idx| active[idx].history.len() >= 2)
                    };
                if can_spec && b_dec == 1 {
                    let idx = dec_indices[0];
                    let base_pos = active[idx].history.len() - 1;
                    let max_verify_len = MAX_SPEC_EXTEND_K + 1; // up to 16 (anchor + 15 drafts)
                    if active[idx].lease.reserve(base_pos + max_verify_len).is_ok() {
                        let cur_lens = active[idx].lease.page_table_lens();
                        let pt_ok = if cur_lens != active[idx].synced_pt_lens {
                            let pt = active[idx].lease.snapshot_page_tables();
                            match engine.sync_slot_page_tables_delta_head(active[idx].slot_id, active[idx].synced_pt_lens, &pt) {
                                Ok(()) => {
                                    active[idx].synced_pt_lens = cur_lens;
                                    true
                                }
                                Err(_) => false,
                            }
                        } else {
                            true
                        };
                        if pt_ok {
                            ran_spec = true;
                            let slot_id = active[idx].slot_id;
                            let anchor_tok = active[idx].pending_next_tok;
                            let anchor_pos = (base_pos as i32) - 1;
                            // Cap C=1 verify to M <= 12 (slot_cap <= 11) for FP16x2 GEMV + 100% T=0 determinism.
                            let rem_toks = (active[idx].max_tokens.saturating_sub(active[idx].decoded)) as usize;
                            let slot_cap = c1_max_k.min(MAX_SPEC_EXTEND_K).min(rem_toks.saturating_sub(1));
                            // Adaptive Verbatim Verify Depth: default <= 15 on first hit (fast miss recovery;
                            // 24 on OpenAI `prediction`), expanding dynamically to 24 (streak=1) and 31 (streak>=2)
                            // during confirmed verbatim rewrites (verify_len <= 32 == kNMaxSpecVerify, 0-ULP!).
                            let dyn_verbatim_cap = match active[idx].verbatim_streak {
                                0 => if active[idx].pld.has_prediction() { 24usize } else { 15usize },
                                1 => 24usize,
                                _ => MAX_SPEC_EXTEND_K,
                            };
                            let ngram_cap = dyn_verbatim_cap.min(MAX_SPEC_EXTEND_K).min(rem_toks.saturating_sub(1));
                            let mut used_ngram_skip = false;
                            let mut used_pred_draft = false;
                            let mut used_fsm_forced = false;
                            let mut sm_feedback: Option<(u8, u64)> = None;
                            let want_blk = if (!chain2_enabled || spec_blk7_on)
                                && (active[idx].decoded < 6 || active[idx].last_spec_full_acc || active[idx].acc_ema >= 2.4)
                            {
                                7usize
                            } else {
                                DSPARK_BLOCK_SIZE
                            };
                            let draft_inv_temp = draft_inv_temp_for_cfg(active[idx].sample_cfg);
                            let draft_base_seed = active[idx].sample_cfg.seed;
                            let allow_sm = true;
                            let in_json_or_tool_str = active[idx].glp_json_depth > 0
                                || active[idx].glp_shield_in_tag
                                || active[idx].json_fsm.is_some();
                            let t_dsp0 = if spec_stats_on { Some(Instant::now()) } else { None };
                            let fsm_forced_pre = if slot_cap > 0 {
                                active[idx]
                                    .json_fsm
                                    .as_ref()
                                    .and_then(|f| f.propose_forced_draft(&tok, &json_vocab, slot_cap))
                            } else {
                                None
                            };
                            let draft_res: Result<Vec<i32>, String> = if slot_cap == 0 {
                                used_ngram_skip = true;
                                Ok(Vec::new())
                            } else if let Some(forced) = fsm_forced_pre {
                                // 0-us 0-ULP JSON FSM Forced-Token Fast-Forward: skips D-Spark completely
                                // on deterministic schema keys/colons/enums/closers!
                                used_fsm_forced = true;
                                Ok(forced)
                            } else if slot_cap >= 4
                                && active[idx].ngram_skip_cooldown == 0
                                && active[idx].history.len() >= 10
                            {
                                // 0-ms OpenAI `prediction` copy buffer + Structural Template Progression Drafter
                                // + O(1) 3-Anchor SAM/PLD (n=12,8,6,4) + Agent Escaped PLD + Two-Tier SpecMem {8,5}.
                                let asalt = active[idx].alias_salt();
                                let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                let pred_hit = if active[idx].pld.has_prediction() {
                                    let job_ref = &mut active[idx];
                                    job_ref.pld.match_prediction(&job_ref.history, &[], 4, ngram_cap)
                                        .filter(|e| e.len() >= 4)
                                } else {
                                    None
                                };
                                if let Some(ext) = pred_hit {
                                    used_ngram_skip = true;
                                    used_pred_draft = true;
                                    Ok(ext)
                                } else {
                                // Require >=6-token verbatim suffix to skip D-Spark completely (prevents short 4-5 token
                                // prefixes like `{"size": ` on structured JSON or `if err != ` on code from hijacking
                                // D-Spark + CHAIN2!); short 4-5 token matches still extend D-Spark's tail below.
                                // Cross-request Fleet SAM (`shared_pld`) & `spec_mem` populate between repeat calls:
                                // on C=1 T=0 greedy, cap cross-request proposals to K<=7 (M<=8) so cold vs warm
                                // repeats stay strictly inside the exact M<=8 BINV=1 kernel regime (100% T=0 match=true),
                                // while same-request PLD / OpenAI prediction keep full K=15..31 (370+ tok/s)!
                                let cross_req_cap = if all_greedy { ngram_cap.min(7) } else { ngram_cap };
                                let pld_hit = propose_template_draft(&tok, &active[idx].history, ngram_cap)
                                    .or_else(|| {
                                        let job_ref = &mut active[idx];
                                        job_ref.pld.match_longest(&job_ref.history, &[], 6, ngram_cap)
                                    })
                                    .filter(|e| e.len() >= 5)
                                .or_else(|| {
                                    if (active[idx].has_tools || active[idx].json_fsm.is_some()) && in_json_or_tool_str {
                                        let job_ref = &mut active[idx];
                                        job_ref.pld.match_escaped(&tok, &job_ref.history, &[], 4, ngram_cap)
                                            .filter(|e| e.len() >= 4)
                                    } else if active[idx].has_tools {
                                        let job_ref = &mut active[idx];
                                        job_ref.pld.match_stripped(&tok, &job_ref.history, &[], 4, ngram_cap)
                                            .filter(|e| e.len() >= 4)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    if use_shared_pld && cross_req_cap >= 4 {
                                        shared_pld.match_longest(&active[idx].history, &[], 6, cross_req_cap)
                                            .filter(|e| e.len() >= 4)
                                    } else {
                                        None
                                    }
                                });
                                if let Some(ext) = pld_hit {
                                    used_ngram_skip = true;
                                    Ok(ext)
                                } else {
                                    let h = &active[idx].history;
                                    let (sm_hi, sm_hi_k) = if allow_sm && cross_req_cap >= 5 {
                                        spec_mem.propose_chain_tracked_cfg(asalt, h, &[], cross_req_cap, 8, sm_hits8, sm_hits5)
                                    } else {
                                        (Vec::new(), None)
                                    };
                                    if sm_hi.len() >= 5 {
                                        used_ngram_skip = true;
                                        sm_feedback = sm_hi_k;
                                        Ok(sm_hi)
                                    } else {
                                        let (sm_lo, sm_lo_k) = if allow_sm && cross_req_cap >= 5 {
                                            spec_mem.propose_chain_tracked_cfg(asalt, h, &[], cross_req_cap, 5, sm_hits8, sm_hits5)
                                        } else {
                                            (Vec::new(), None)
                                        };
                                        if sm_lo.len() >= 5 {
                                            used_ngram_skip = true;
                                            sm_feedback = sm_lo_k;
                                            Ok(sm_lo)
                                        } else {
                                            let hl = h.len();
                                            let t4 = [
                                                anchor_tok,
                                                if hl >= 2 { h[hl - 2] } else { 2 },
                                                if hl >= 3 { h[hl - 3] } else { 2 },
                                                if hl >= 4 { h[hl - 4] } else { 2 },
                                            ];
                                            engine.warm_engram_anchor_head(t4);
                                            engine.dspark_draft_head_k_sampled(slot_id, anchor_tok, anchor_pos, want_blk, draft_inv_temp, draft_base_seed)
                                        }
                                    }
                                }
                                }
                            } else {
                                let h = &active[idx].history;
                                let hl = h.len();
                                let t4 = [
                                    anchor_tok,
                                    if hl >= 2 { h[hl - 2] } else { 2 },
                                    if hl >= 3 { h[hl - 3] } else { 2 },
                                    if hl >= 4 { h[hl - 4] } else { 2 },
                                ];
                                engine.warm_engram_anchor_head(t4);
                                engine.dspark_draft_head_k_sampled(slot_id, anchor_tok, anchor_pos, want_blk, draft_inv_temp, draft_base_seed)
                            };
                            match draft_res {
                                Ok(mut drafts) => {
                                    let dsp_us = t_dsp0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                    let eff_cap = if used_ngram_skip { ngram_cap } else { slot_cap };
                                    if drafts.len() > eff_cap {
                                        drafts.truncate(eff_cap);
                                    }
                                    // 0-ms O(1) 131K 4-Way Suffix Extension (n=12,8,6,4,3) + Agent Escaped PLD + Two-Tier SpecMem {8,5}
                                    if !used_ngram_skip && !used_fsm_forced && drafts.len() < ngram_cap && drafts.len() >= 2 {
                                        let extra_cap = ngram_cap - drafts.len();
                                        let asalt = active[idx].alias_salt();
                                        let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                        let pld_ext = {
                                            let job_ref = &mut active[idx];
                                            job_ref.pld.match_longest(&job_ref.history, &drafts, 4, extra_cap)
                                        }
                                        .or_else(|| {
                                            if (active[idx].has_tools || active[idx].json_fsm.is_some()) && in_json_or_tool_str {
                                                let job_ref = &mut active[idx];
                                                job_ref.pld.match_escaped(&tok, &job_ref.history, &drafts, 4, extra_cap)
                                            } else {
                                                None
                                            }
                                        })
                                        .or_else(|| {
                                            let ext_cross = if all_greedy {
                                                7usize.saturating_sub(drafts.len())
                                            } else {
                                                extra_cap
                                            };
                                            if use_shared_pld && ext_cross > 0 {
                                                shared_pld.match_longest(&active[idx].history, &drafts, 6, ext_cross)
                                            } else {
                                                None
                                            }
                                        });
                                        if let Some(ext) = pld_ext {
                                            drafts.extend_from_slice(&ext);
                                        } else if allow_sm {
                                            let ext_cross = if all_greedy {
                                                7usize.saturating_sub(drafts.len())
                                            } else {
                                                extra_cap
                                            };
                                            if ext_cross > 0 {
                                                let (hi, _) = spec_mem.propose_chain_tracked_cfg(
                                                    asalt, &active[idx].history, &drafts, ext_cross, 8, 1, sm_hits5,
                                                );
                                                if !hi.is_empty() {
                                                    drafts.extend_from_slice(&hi);
                                                } else {
                                                    let (lo, _) = spec_mem.propose_chain_tracked_cfg(
                                                        asalt, &active[idx].history, &drafts, ext_cross.min(4), sm_ext_min_ord, 1, sm_hits5,
                                                    );
                                                    if !lo.is_empty() {
                                                        drafts.extend_from_slice(&lo);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // Grammar-Guided Draft Prefilter + Post-Boundary Forced-Token Fast-Forward (< 2 us):
                                    // keeps longest legal draft prefix AND immediately appends any forced schema
                                    // transition (e.g. `","next_key":"` or `"}<EOS>`) so one verify pass accepts both!
                                    if let Some(ref fsm) = active[idx].json_fsm {
                                        let mut sim = fsm.clone();
                                        let mut valid_len = 0usize;
                                        for &d in &drafts {
                                            if let Some(nxt) = sim.try_step_token(d, &json_vocab) {
                                                sim = nxt;
                                                valid_len += 1;
                                            } else {
                                                break;
                                            }
                                        }
                                        drafts.truncate(valid_len);
                                        if valid_len < ngram_cap {
                                            if let Some(tail_forced) = sim.propose_forced_draft(&tok, &json_vocab, ngram_cap - valid_len) {
                                                drafts.extend_from_slice(&tail_forced);
                                            }
                                        }
                                    }
                                    let k_draft = drafts.len();
                                    let verify_len = k_draft + 1;
                                    let verify_slots = vec![slot_id; verify_len];
                                    let mut verify_toks = Vec::with_capacity(verify_len);
                                    verify_toks.push(anchor_tok);
                                    verify_toks.extend_from_slice(&drafts);
                                    let mut verify_pos = Vec::with_capacity(verify_len);
                                    let mut verify_et4 = Vec::with_capacity(verify_len);
                                    for k in 0..verify_len {
                                        verify_pos.push((base_pos + k) as i32);
                                        verify_et4.push(active[idx].spec_toks4(base_pos, &verify_toks, k));
                                    }
                                    engine.prefire_engram_decode_pair_head(&verify_et4);
                                    {
                                        let (egid, egal) = active[idx].effective_glp();
                                        let r_lid = vec![active[idx].plugin.lora_id; verify_len];
                                        let r_lsc = vec![active[idx].plugin.lora_scale; verify_len];
                                        let r_gid = vec![egid; verify_len];
                                        let r_gal = vec![egal; verify_len];
                                        let _ = engine.set_batch_plugins_head(&r_lid, &r_lsc, &r_gid, &r_gal);
                                    }
                                    let t_ver0 = if spec_stats_on { Some(Instant::now()) } else { None };
                                    let verify_res = if all_greedy {
                                        engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)
                                    } else {
                                        let base_cfg = active[idx].sample_cfg;
                                        let mut row_cfgs = Vec::with_capacity(verify_len);
                                        let mut row_drafts = Vec::with_capacity(verify_len);
                                        for k in 0..verify_len {
                                            let mut c = base_cfg;
                                            c.seed = base_cfg.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            row_cfgs.push(c);
                                            row_drafts.push(if k < k_draft { drafts[k] } else { -1 });
                                        }
                                        engine.forward_spec_verify_head_sampled(
                                            &verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts,
                                        )
                                    };
                                    match verify_res {
                                        Ok(target_toks) => {
                                            let ver_us = t_ver0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                            // Ping-Pong 1-Step CPU-GPU Async Overlap (C=1):
                                            // 1) Pure-CPU pass computes accepted tokens & `n_keep` in < 2 us.
                                            // 2) Immediately launches async GPU spec_commit + 3L D-Spark tap seeding
                                            // (pinned Ping-Pong staging, zero stream sync!).
                                            // 3) While all 4 GPUs run rollback + 3L D-Spark projections in parallel,
                                            // CPU flushes SSE tokens, updates SpecMem, and prepares next step!
                                            let j = &mut active[idx];
                                            let mut emitted = Vec::with_capacity(verify_len);
                                            let mut finished = false;
                                            let mut loop_hit = false;
                                            let mut corrupt_raw: Option<i32> = None;
                                            let mut fsm_sim = j.json_fsm.clone();
                                            let mut need_masked_fallback = false;
                                            for k in 0..verify_len {
                                                let raw_y = target_toks[k];
                                                if !(0..VALID_VOCAB_LIMIT).contains(&raw_y) {
                                                    corrupt_raw = Some(raw_y);
                                                    finished = true;
                                                    break;
                                                }
                                                let mut tok = raw_y;
                                                let next_fsm_opt = if let Some(ref cur_fsm) = fsm_sim {
                                                    if cur_fsm.is_active() {
                                                        // Inside JSON body: verify unconstrained argmax is strictly legal
                                                        // under the byte-level JSON FSM BEFORE advancing guard/history!
                                                        // `argmax_{Valid} == argmax_V` whenever `argmax_V ∈ Valid` (0-ULP exact!).
                                                        match cur_fsm.try_step_token(raw_y, &json_vocab) {
                                                            Some(nxt) => Some(nxt),
                                                            None => {
                                                                if k == 0 {
                                                                    need_masked_fallback = true;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    } else if raw_y == TOKEN_EOS {
                                                        // Strict JSON forbids EOS while still inside `<think>`!
                                                        if k == 0 {
                                                            need_masked_fallback = true;
                                                        }
                                                        break;
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                };
                                                let was_thinking = j.lease.in_thinking();
                                                if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                                                    tok = wenfeng_guard::TOKEN_THINK_END;
                                                }
                                                let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                                                let _ = maybe_soft_pivot_reasoning_loop(j, &mut tok, &json_vocab, &metrics);
                                                if let Some(ref cur_fsm) = fsm_sim {
                                                    if let Some(nxt) = next_fsm_opt {
                                                        if tok == raw_y {
                                                            fsm_sim = Some(nxt);
                                                        } else if let Some(nxt2) = cur_fsm.try_step_token(tok, &json_vocab) {
                                                            fsm_sim = Some(nxt2);
                                                        } else if cur_fsm.is_active() && tok != TOKEN_EOS {
                                                            if k == 0 {
                                                                need_masked_fallback = true;
                                                            }
                                                            break;
                                                        }
                                                    } else if let Some(nxt) = cur_fsm.try_step_token(tok, &json_vocab) {
                                                        fsm_sim = Some(nxt);
                                                    } else if cur_fsm.is_active() && tok != TOKEN_EOS {
                                                        if k == 0 {
                                                            need_masked_fallback = true;
                                                        }
                                                        break;
                                                    }
                                                }
                                                if !j.ignore_eos && tok == TOKEN_EOS {
                                                    if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                                        loop_hit = true;
                                                    }
                                                    finished = true;
                                                    break;
                                                }
                                                emitted.push(tok);
                                                j.decoded += 1;
                                                if j.decoded >= j.max_tokens {
                                                    finished = true;
                                                    break;
                                                }
                                                if was_thinking && !j.lease.in_thinking() && (j.has_pending_pivot_prefix() || j.arm_nonempty_after_think_if_exited(true)) {
                                                    break;
                                                }
                                                if k >= k_draft || tok != raw_y || tok != drafts[k] {
                                                    break;
                                                }
                                            }
                                            if need_masked_fallback {
                                                // Unconstrained row-0 argmax left the JSON grammar: rollback all
                                                // `verify_len` rows (`n_keep = 0`) and immediately dispatch a single
                                                // exact GPU-masked M=1 step inside this same iteration!
                                                let _ = engine.spec_commit_head(slot_id, base_pos as i32, 0, verify_len as i32);
                                                j.force_masked_next_step = true;
                                                json_slot_ids.push(slot_id);
                                            } else {
                                            if j.json_fsm.is_some() {
                                                j.json_fsm = fsm_sim;
                                            }
                                            let n_keep = emitted.len().max(1) as i32;
                                            let _ = engine.spec_commit_head(slot_id, base_pos as i32, n_keep, verify_len as i32);
                                            // Overlap SSE channel delivery + SpecMem bookkeeping behind async GPU commit!
                                            let mut send_closed = false;
                                            let mut bad_tok = false;
                                            if let Some(bad_raw) = corrupt_raw {
                                                let _ = quarantine_if_corrupt_token(j, bad_raw, "spec_c1");
                                                bad_tok = true;
                                            } else {
                                                for &tok in &emitted {
                                                    if quarantine_if_corrupt_token(j, tok, "spec_c1") {
                                                        bad_tok = true;
                                                        break;
                                                    }
                                                    if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                                        send_closed = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if bad_tok || send_closed {
                                                finished = true;
                                            }
                                            if !all_greedy {
                                                j.sample_cfg.seed = j
                                                    .sample_cfg
                                                    .seed
                                                    .wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            }
                                            j.last_spec_full_acc = emitted.len() > k_draft;
                                            if !used_ngram_skip && !used_fsm_forced && k_draft > 0 {
                                                let raw_p = acc_ema_to_p_q16(j.acc_ema, j.decoded);
                                                let draft_acc = emitted.len().saturating_sub(1).min(k_draft);
                                                conf_cal.observe(raw_p, k_draft, draft_acc);
                                            }
                                            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
                                            if let Some((ord, key)) = sm_feedback {
                                                spec_mem.record_feedback(ord, key, emitted.len() >= 2);
                                            }
                                            if used_ngram_skip && !used_fsm_forced && k_draft > 0 {
                                                j.pld.advance_cursor(emitted.len(), used_pred_draft);
                                                if emitted.len() >= k_draft {
                                                    j.verbatim_streak = j.verbatim_streak.saturating_add(1).min(4);
                                                } else if emitted.len() >= 12 {
                                                    // Productive partial at a genuine edit boundary: keep warm
                                                    // width (24) instead of collapsing back to 15!
                                                    j.verbatim_streak = j.verbatim_streak.max(1).min(2);
                                                } else {
                                                    j.verbatim_streak = 0;
                                                }
                                                if emitted.len() < 4 {
                                                    j.ngram_skip_cooldown = 1;
                                                }
                                            } else {
                                                j.verbatim_streak = 0;
                                                if j.ngram_skip_cooldown > 0 {
                                                    j.ngram_skip_cooldown -= 1;
                                                }
                                            }
                                            if spec_stats_on {
                                                let step_us = dsp_us + ver_us;
                                                let n_em = emitted.len() as u32;
                                                j.stat_steps += 1;
                                                j.stat_toks += n_em;
                                                j.stat_m_sum += verify_len as u64;
                                                j.stat_dsp_us += dsp_us;
                                                j.stat_ver_us += ver_us;
                                                if used_ngram_skip { j.stat_pld += 1; }
                                                if base_pos + verify_len < 512 {
                                                    j.stat_lt512_steps += 1;
                                                    j.stat_lt512_toks += n_em;
                                                    j.stat_lt512_us += step_us;
                                                } else {
                                                    j.stat_ge512_steps += 1;
                                                    j.stat_ge512_toks += n_em;
                                                    j.stat_ge512_us += step_us;
                                                }
                                            }
                                            if finished {
                                                for &t in &emitted {
                                                    j.history.push(t);
                                                }
                                                if !bad_tok && !send_closed && !loop_hit {
                                                    commit_post_decode_prefix(
                                                        j,
                                                        base_pos + n_keep as usize,
                                                        &mut engine,
                                                        &kv_pool,
                                                    );
                                                }
                                                if !bad_tok && !send_closed {
                                                    let ev = if loop_hit { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                                                    let _ = j.out_tx.send(ev);
                                                }
                                                j.log_spec_stats(spec_stats_on);
                                                active.remove(idx);
                                            } else {
                                                for &t in &emitted {
                                                    j.observe_shield_token(t, &shield_vocab);
                                                    j.history.push(t);
                                                }
                                                if j.loop_guard
                                                    && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, emitted.len(), emitted.len() > k_draft && k_draft >= 8)
                                                    && handle_runaway_or_pivot_think(j, &metrics, "spec generation")
                                                {
                                                    let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                                    j.log_spec_stats(spec_stats_on);
                                                    active.remove(idx);
                                                } else {
                                                    let asalt = j.alias_salt();
                                                    spec_mem.record_tail(asalt, &j.history, emitted.len());
                                                    if !j.plugin.has_active() {
                                                        shared_pld.record_tail(&j.history, emitted.len());
                                                    }
                                                    j.pending_next_tok = *emitted.last().unwrap();
                                                }
                                            }
                                            }
                                        }
                                        Err(e) => {
                                            eprintln!("[WenFeng GPU] spec verify error: {e}");
                                            let _ = engine.spec_commit_head(slot_id, base_pos as i32, 1, verify_len as i32);
                                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                            active.remove(idx);
                                            exit_if_fatal_cluster_err("spec_verify", &e);
                                        }
                                    }
                                }
                                Err(e) => {
                                    eprintln!("[WenFeng GPU] dspark draft error: {e}");
                                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                    active.remove(idx);
                                    exit_if_fatal_cluster_err("dspark_draft", &e);
                                }
                            }
                        }
                    }
                } else if can_spec && b_dec >= 2 {
                    // Multi-Slot Batched D-Spark + Multi-Client Verbatim Copy/Prediction + SpecMem (B = 2..64)!
                    let any_multi_copy = dec_indices.iter().any(|&idx| {
                        active[idx].verbatim_streak >= 1 || active[idx].pld.has_prediction()
                    });
                    let has_short_interactive_sibling = any_multi_copy
                        && dec_indices.iter().any(|&idx| {
                            let j = &active[idx];
                            j.decoded <= 8 && !j.pld.has_prediction() && j.verbatim_streak == 0
                        });
                    let multi_copy_cap = adaptive_multi_copy_cap(
                        max_verify_rows,
                        b_dec,
                        has_short_interactive_sibling,
                    );
                    let est_k_cap = (max_verify_rows / b_dec).saturating_sub(1).clamp(1, multi_max_k);
                    let max_verify_len = if any_multi_copy {
                        (multi_copy_cap + 1).min(MAX_SPEC_MULTI_COPY_K + 1)
                    } else {
                        (est_k_cap + 1).min(MAX_SPEC_MULTI_K + 1)
                    };
                    let mut all_ready = true;
                    for &idx in &dec_indices {
                        let base_pos = active[idx].history.len() - 1;
                        if active[idx].lease.reserve(base_pos + max_verify_len).is_err() {
                            all_ready = false;
                            break;
                        }
                        let cur_lens = active[idx].lease.page_table_lens();
                        if cur_lens != active[idx].synced_pt_lens {
                            let pt = active[idx].lease.snapshot_page_tables();
                            match engine.sync_slot_page_tables_delta_head(active[idx].slot_id, active[idx].synced_pt_lens, &pt) {
                                Ok(()) => active[idx].synced_pt_lens = cur_lens,
                                Err(_) => {
                                    all_ready = false;
                                    break;
                                }
                            }
                        }
                    }
                    if all_ready {
                        ran_spec = true;
                        let mut b_slots = Vec::with_capacity(b_dec);
                        let mut b_anchor_toks = Vec::with_capacity(b_dec);
                        let mut b_anchor_pos = Vec::with_capacity(b_dec);
                        let mut b_base_pos = Vec::with_capacity(b_dec);
                        for &idx in &dec_indices {
                            let j = &active[idx];
                            let bp = j.history.len() - 1;
                            b_slots.push(j.slot_id);
                            b_anchor_toks.push(j.pending_next_tok);
                            b_anchor_pos.push((bp as i32) - 1);
                            b_base_pos.push(bp as i32);
                        }
                        let avg_acc_ema: f32 = dec_indices
                            .iter()
                            .map(|&idx| active[idx].acc_ema)
                            .sum::<f32>()
                            / (b_dec as f32);
                        let max_acc_ema: f32 = dec_indices
                            .iter()
                            .map(|&idx| active[idx].acc_ema)
                            .fold(0.0f32, f32::max);
                        // With 1-pass M32/M64 BINV=1 TC, M<=32 no longer pays a 2x weight-read penalty.
                        let max_b_pos: i32 = b_base_pos.iter().copied().max().unwrap_or(0);
                        // At long context (>= 4K), cap C=4 verify batch to M<=32 (K<=7) so it stays
                        // inside 1-pass M32 BINV=1 TC while `pre_widths` & `surv_tau` trim low-confidence rows!
                        let c4_long_cap = b_dec == 4 && max_b_pos >= 4096;
                        let slot_k_cap = if c4_long_cap {
                            7usize.min(multi_max_k)
                        } else {
                            (max_verify_rows / b_dec).saturating_sub(1).clamp(1, multi_max_k)
                        };
                        let high_acc_batch = if b_dec >= 16 {
                            avg_acc_ema >= 2.8 || max_acc_ema >= 3.6
                        } else if b_dec <= 4 {
                            avg_acc_ema >= 3.4
                        } else {
                            avg_acc_ema >= 2.8 || max_acc_ema >= 3.4
                        };
                        let def_blk = if b_dec <= 8 && avg_acc_ema >= 4.3 && slot_k_cap >= 9 {
                            9usize
                        } else if high_acc_batch && slot_k_cap >= 7 {
                            7usize
                        } else {
                            DSPARK_BLOCK_SIZE
                        };
                        let (eff_blk, eff_k) = (def_blk, def_blk);
                        let want_multi_blk = if slot_k_cap >= def_blk {
                            eff_blk
                        } else {
                            DSPARK_BLOCK_SIZE
                        };
                        let neural_k_cap = eff_k.min(want_multi_blk).min(slot_k_cap);
                        // True StragglerSync (for B>=6 outside BINV=1!) + High-Confidence SpecMem + Self-History!
                        // Throttle leading slots so stragglers run with smaller M & faster steps -> tight batch completion!
                        let max_rem: usize = dec_indices
                            .iter()
                            .map(|&idx| active[idx].max_tokens.saturating_sub(active[idx].decoded) as usize)
                            .max()
                            .unwrap_or(0);
                        let mut pre_drafts: Vec<Option<Vec<i32>>> = vec![None; b_dec];
                        let mut used_pred: Vec<bool> = vec![false; b_dec];
                        let mut slot_caps: Vec<usize> = vec![slot_k_cap; b_dec];
                        let mut sm_feedbacks: Vec<Option<(u8, u64)>> = vec![None; b_dec];
                        let mut neural_bi = Vec::with_capacity(b_dec);
                        let mut n_slots = Vec::with_capacity(b_dec);
                        let mut n_anchor_toks = Vec::with_capacity(b_dec);
                        let mut n_anchor_pos = Vec::with_capacity(b_dec);
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let j = &active[idx];
                            let rem_toks = (j.max_tokens.saturating_sub(j.decoded)) as usize;
                            let mut sc = slot_k_cap.min(rem_toks.saturating_sub(1));
                            if b_dec == 4 && max_b_pos >= 4096 && max_rem > rem_toks {
                                let lead = max_rem - rem_toks;
                                if lead >= 48 {
                                    sc = sc.min(2);
                                }
                            }
                            slot_caps[bi] = sc;
                            if sc == 0 {
                                pre_drafts[bi] = Some(Vec::new());
                                continue;
                            }
                            if let Some(forced) = j
                                .json_fsm
                                .as_ref()
                                .and_then(|f| f.propose_forced_draft(&tok, &json_vocab, sc))
                            {
                                pre_drafts[bi] = Some(forced);
                                continue;
                            }
                            // Multi-client 0-ULP copy/prediction width: confirmed verbatim or OpenAI
                            // `prediction` slots can safely take up to `multi_copy_cap` (<= 31) rows!
                            let pre_copy_cap = if j.verbatim_streak >= 1 || j.pld.has_prediction() {
                                multi_copy_cap.max(sc).min(rem_toks.saturating_sub(1))
                            } else {
                                sc
                            };
                            // Issue #40 #2: Decouple pre-draft PLD/SpecMem recall gate from c4_long_cap's
                            // K=3 prose cap so long-context C=4 batches still get 0-ms PLD/SpecMem hits!
                            let min_pre_len = if c4_long_cap { 3usize } else { 4usize };
                            if pre_copy_cap >= min_pre_len && active[idx].ngram_skip_cooldown == 0 && active[idx].history.len() >= 10 {
                                let asalt = active[idx].alias_salt();
                                let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                if active[idx].pld.has_prediction() {
                                    let pred_hit = {
                                        let job_ref = &mut active[idx];
                                        job_ref.pld.match_prediction(&job_ref.history, &[], 4, pre_copy_cap)
                                            .filter(|e| e.len() >= min_pre_len)
                                    };
                                    if let Some(ext) = pred_hit {
                                        pre_drafts[bi] = Some(ext);
                                        used_pred[bi] = true;
                                        continue;
                                    }
                                }
                                // Issue #40 #1: Filter local PLD hit BEFORE falling back to shared_pld!
                                let pld_hit = {
                                    let job_ref = &mut active[idx];
                                    job_ref.pld.match_longest(&job_ref.history, &[], 4, pre_copy_cap)
                                }
                                .filter(|e| e.len() >= min_pre_len)
                                .or_else(|| {
                                    if use_shared_pld {
                                        shared_pld.match_longest(&active[idx].history, &[], 4, sc)
                                            .filter(|e| e.len() >= min_pre_len)
                                    } else {
                                        None
                                    }
                                });
                                if let Some(ext) = pld_hit {
                                    pre_drafts[bi] = Some(ext);
                                    continue;
                                }
                                let h = &active[idx].history;
                                // Two-Tier Per-Alias SpecMem on both greedy & T>0 slots
                                {
                                    let (sm_hi, sm_hi_k) = spec_mem.propose_chain_tracked_cfg(asalt, h, &[], sc, 8, sm_hits8, sm_hits5);
                                    if sm_hi.len() >= min_pre_len {
                                        pre_drafts[bi] = Some(sm_hi);
                                        sm_feedbacks[bi] = sm_hi_k;
                                        continue;
                                    }
                                    let (sm_lo, sm_lo_k) = spec_mem.propose_chain_tracked_cfg(asalt, h, &[], sc.min(8), 5, sm_hits8, sm_hits5);
                                    if sm_lo.len() >= min_pre_len {
                                        pre_drafts[bi] = Some(sm_lo);
                                        sm_feedbacks[bi] = sm_lo_k;
                                        continue;
                                    }
                                }
                            }
                            neural_bi.push(bi);
                            n_slots.push(b_slots[bi]);
                            n_anchor_toks.push(b_anchor_toks[bi]);
                            n_anchor_pos.push(b_anchor_pos[bi]);
                        }
                        // Wave E: Pre-allocate unequal Q16 draft widths BEFORE launching D-Spark multi-slot Markov,
                        // scaling marginal survival threshold with b_dec so C=16..C=32 never wastes 7 draft steps
                        // or dead 0.05-yield tail rows inside compute-bound M=192..256 verify!
                        let pre_widths: Vec<usize> = if b_dec >= 4 && !neural_bi.is_empty() {
                            let p_vec: Vec<u32> = neural_bi
                                .iter()
                                .map(|&bi| {
                                    let jr = &active[dec_indices[bi]];
                                    let raw_p = acc_ema_to_p_q16(jr.acc_ema, jr.decoded);
                                    conf_cal.calibrate_p_q16(raw_p)
                                })
                                .collect();
                            let avail_vec: Vec<usize> = neural_bi
                                .iter()
                                .map(|&bi| slot_caps[bi].min(neural_k_cap))
                                .collect();
                            let sum_avail: usize = avail_vec.iter().sum();
                            let budget = sum_avail.min(neural_bi.len().saturating_mul(neural_k_cap));
                            // Closed-loop online silicon cost-calibrated marginal yield floor (0-ULP lossless!):
                            let min_marg_q16 = step_cost_cal.recommended_min_marginal_q16_live(b_dec, neural_k_cap);
                            allocate_batch_draft_widths_q16(&p_vec, &avail_vec, budget, min_marg_q16)
                        } else {
                            Vec::new()
                        };
                        let eff_neural_k = if !pre_widths.is_empty() {
                            pre_widths.iter().copied().max().unwrap_or(1).max(1).min(neural_k_cap)
                        } else {
                            neural_k_cap
                        };
                        // Tight D-Spark multi-slot block selection (`blk in {2, 3, 5, 7, 9}`): avoids running
                        // wider D-Spark passes than the maximum width requested by active slots!
                        let tight_multi_blk = if eff_neural_k <= 2 && neural_bi.len() >= 2 {
                            2usize
                        } else if eff_neural_k <= 3 && neural_bi.len() >= 2 {
                            3usize
                        } else if eff_neural_k <= DSPARK_BLOCK_SIZE {
                            DSPARK_BLOCK_SIZE
                        } else if eff_neural_k <= 7 {
                            7usize.min(want_multi_blk)
                        } else {
                            want_multi_blk
                        };
                        let t_mdsp0 = if spec_stats_on { Some(Instant::now()) } else { None };
                        let neural_res = if neural_bi.is_empty() {
                            Ok(Vec::new())
                        } else if all_greedy {
                            engine.dspark_draft_multi_head_k_steps(&n_slots, &n_anchor_toks, &n_anchor_pos, tight_multi_blk, eff_neural_k)
                        } else {
                            let mut n_inv_temps = Vec::with_capacity(neural_bi.len());
                            let mut n_base_seeds = Vec::with_capacity(neural_bi.len());
                            for &bi in &neural_bi {
                                let cfg = active[dec_indices[bi]].sample_cfg;
                                n_inv_temps.push(draft_inv_temp_for_cfg(cfg));
                                n_base_seeds.push(cfg.seed);
                            }
                            engine.dspark_draft_multi_head_k_sampled_steps(
                                &n_slots, &n_anchor_toks, &n_anchor_pos, tight_multi_blk, eff_neural_k,
                                Some(&n_inv_temps), Some(&n_base_seeds),
                            )
                        };
                        match neural_res {
                            Ok(base_drafts) => {
                                let mdsp_us = t_mdsp0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                let mut all_drafts: Vec<Vec<i32>> = vec![Vec::new(); b_dec];
                                let mut used_pre: Vec<bool> = vec![false; b_dec];
                                if !pre_widths.is_empty() {
                                    for (ni, &bi) in neural_bi.iter().enumerate() {
                                        let mut d = base_drafts[ni].clone();
                                        let max_av = d.len().min(slot_caps[bi]).min(eff_neural_k);
                                        let k_keep = pre_widths[ni].max(1.min(max_av)).min(max_av);
                                        if d.len() > k_keep {
                                            d.truncate(k_keep);
                                        }
                                        all_drafts[bi] = d;
                                    }
                                } else {
                                    for (ni, &bi) in neural_bi.iter().enumerate() {
                                        let mut d = base_drafts[ni].clone();
                                        let k_keep = eff_neural_k.min(slot_caps[bi]);
                                        if d.len() > k_keep {
                                            d.truncate(k_keep);
                                        }
                                        all_drafts[bi] = d;
                                    }
                                }
                                for bi in 0..b_dec {
                                    if let Some(pd) = pre_drafts[bi].take() {
                                        all_drafts[bi] = pd;
                                        used_pre[bi] = true;
                                    }
                                }
                                let mut b_verify_len = Vec::with_capacity(b_dec);
                                let mut total_m = 0usize;
                                for (bi, &idx) in dec_indices.iter().enumerate() {
                                    let drafts = &mut all_drafts[bi];
                                    let sc = slot_caps[bi];
                                    // O(1) 131K PLD + SpecMem tail extension for B >= 2.
                                    if b_dec >= 2 && !used_pre[bi] && drafts.len() < sc && drafts.len() >= 2 {
                                        let extra_cap = sc - drafts.len();
                                        let asalt = active[idx].alias_salt();
                                        let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                        let pld_ext = {
                                            let job_ref = &mut active[idx];
                                            job_ref.pld.match_longest(&job_ref.history, drafts, 4, extra_cap)
                                        }.or_else(|| {
                                            if use_shared_pld {
                                                shared_pld.match_longest(&active[idx].history, drafts, 6, extra_cap)
                                            } else {
                                                None
                                            }
                                        });
                                        if let Some(ext) = pld_ext {
                                            drafts.extend_from_slice(&ext);
                                        } else {
                                            let (hi, _) = spec_mem.propose_chain_tracked_cfg(
                                                asalt, &active[idx].history, drafts, extra_cap, 8, 1, sm_hits5,
                                            );
                                            if !hi.is_empty() {
                                                drafts.extend_from_slice(&hi);
                                            } else {
                                                let (lo, _) = spec_mem.propose_chain_tracked_cfg(
                                                    asalt, &active[idx].history, drafts, extra_cap.min(4), sm_ext_min_ord, 1, sm_hits5,
                                                );
                                                if !lo.is_empty() {
                                                    drafts.extend_from_slice(&lo);
                                                }
                                            }
                                        }
                                    }
                                    let vl = drafts.len() + 1;
                                    total_m += vl;
                                    b_verify_len.push(vl as i32);
                                }
                                // Wave E: Low-Waste Stride-16 SEG_BUCKETS + Bucket-Fit Tail Trimming (0 dummy pad rows!)
                                const SEG_BUCKETS: [usize; 32] = [
                                    16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 96, 112,
                                    128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512,
                                ];
                                if b_dec >= 4 && total_m > 32 && total_m <= 512 {
                                    if let Some(&prev_bkt) = SEG_BUCKETS.iter().rev().find(|&&bk| bk < total_m) {
                                        let overshoot = total_m - prev_bkt;
                                        if overshoot <= 3 {
                                            let trimmable: usize = all_drafts
                                                .iter()
                                                .enumerate()
                                                .filter(|&(bi, _)| !used_pre[bi])
                                                .map(|(_, d)| d.len().saturating_sub(1))
                                                .sum();
                                            if trimmable >= overshoot {
                                                for _ in 0..overshoot {
                                                    // Drop 1 tail draft from the lowest-acceptance neural slot with len >= 2
                                                    // (skip `used_pre` SpecMem/PLD slots so feedback/cooldown stays accurate!)
                                                    let mut worst_bi = None;
                                                    let mut worst_score = u64::MAX;
                                                    for bi in 0..b_dec {
                                                        if used_pre[bi] { continue; }
                                                        let dl = all_drafts[bi].len();
                                                        if dl >= 2 {
                                                            let jr = &active[dec_indices[bi]];
                                                            let pq = acc_ema_to_p_q16(jr.acc_ema, jr.decoded) as u64;
                                                            let mut surv = 65536u64;
                                                            for _ in 0..dl {
                                                                surv = (surv * pq) >> 16;
                                                            }
                                                            if surv < worst_score {
                                                                worst_score = surv;
                                                                worst_bi = Some(bi);
                                                            }
                                                        }
                                                    }
                                                    if let Some(bi) = worst_bi {
                                                        all_drafts[bi].pop();
                                                        b_verify_len[bi] -= 1;
                                                        total_m -= 1;
                                                    } else {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let mut verify_slots = Vec::with_capacity(total_m);
                                let mut verify_toks = Vec::with_capacity(total_m);
                                let mut verify_pos = Vec::with_capacity(total_m);
                                let mut verify_et4 = Vec::with_capacity(total_m);
                                let mut row_lid = Vec::with_capacity(total_m);
                                let mut row_lsc = Vec::with_capacity(total_m);
                                let mut row_gid = Vec::with_capacity(total_m);
                                let mut row_gal = Vec::with_capacity(total_m);
                                for (bi, &idx) in dec_indices.iter().enumerate() {
                                    let bp = b_base_pos[bi] as usize;
                                    let vl = b_verify_len[bi] as usize;
                                    let (egid, egal) = active[idx].effective_glp();
                                    let lid = active[idx].plugin.lora_id;
                                    let lsc = active[idx].plugin.lora_scale;
                                    let mut slot_toks = Vec::with_capacity(vl);
                                    slot_toks.push(b_anchor_toks[bi]);
                                    slot_toks.extend_from_slice(&all_drafts[bi]);
                                    for k in 0..vl {
                                        verify_slots.push(b_slots[bi]);
                                        verify_toks.push(slot_toks[k]);
                                        verify_pos.push((bp + k) as i32);
                                        verify_et4.push(active[idx].spec_toks4(bp, &slot_toks, k));
                                        row_lid.push(lid);
                                        row_lsc.push(lsc);
                                        row_gid.push(egid);
                                        row_gal.push(egal);
                                    }
                                }
                                if b_dec >= 2 && total_m >= 16 && total_m <= 512 {
                                    if let Some(&m_bkt) = SEG_BUCKETS.iter().find(|&&bk| bk >= total_m) {
                                        let pad_slot = engine.pad_slot_id();
                                        while verify_slots.len() < m_bkt {
                                            verify_slots.push(pad_slot);
                                            verify_toks.push(0);
                                            verify_pos.push(0);
                                            verify_et4.push([ENGRAM_PAD_TOK; 4]);
                                            row_lid.push(0);
                                            row_lsc.push(0.0);
                                            row_gid.push(0);
                                            row_gal.push(0.0);
                                        }
                                    }
                                }
                                // Wave E: Prefire L1/L14 Engram NVMe io_uring for b_dec >= 2 BEFORE CMD_OP_STEP RDMA!
                                engine.prefire_engram_decode_pair_head(&verify_et4);
                                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                                let t_mver0 = Instant::now();
                                let verify_res = if all_greedy {
                                    engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)
                                } else {
                                    let padded_m = verify_slots.len();
                                    let mut row_cfgs = Vec::with_capacity(padded_m);
                                    let mut row_drafts = Vec::with_capacity(padded_m);
                                    for (bi, &idx) in dec_indices.iter().enumerate() {
                                        let vl = b_verify_len[bi] as usize;
                                        let k_draft = all_drafts[bi].len();
                                        let base_cfg = active[idx].sample_cfg;
                                        for k in 0..vl {
                                            let mut c = base_cfg;
                                            c.seed = base_cfg.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            row_cfgs.push(c);
                                            row_drafts.push(if k < k_draft { all_drafts[bi][k] } else { -1 });
                                        }
                                    }
                                    while row_cfgs.len() < padded_m {
                                        row_cfgs.push(SlotSampleCfg::default());
                                        row_drafts.push(-1);
                                    }
                                    engine.forward_spec_verify_head_sampled(
                                        &verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts,
                                    )
                                };
                                match verify_res {
                                    Ok(target_toks) => {
                                        let mver_us = t_mver0.elapsed().as_micros() as u64;
                                        let m_tot_used = verify_slots.len() as u64;
                                        step_cost_cal.observe(verify_slots.len(), mver_us, max_b_pos);
                                        // Ping-Pong 1-Step CPU-GPU Async Overlap (C=2..32):
                                        // 1) Fast pure-CPU pass computes all `B` slots' accepted tokens & `b_n_keep` (< 5 us).
                                        // 2) Immediately launches async 4-node GPU rollback + 3L D-Spark tap seeding
                                        // (pinned Ping-Pong staging, zero stream sync!).
                                        // 3) Overlaps all 32 SSE channel notifications + SpecMem recording behind GPU work!
                                        let mut b_n_keep = Vec::with_capacity(b_dec);
                                        let mut per_slot_emitted: Vec<Vec<i32>> = Vec::with_capacity(b_dec);
                                        let mut per_slot_finished: Vec<bool> = Vec::with_capacity(b_dec);
                                        let mut per_slot_loop: Vec<bool> = Vec::with_capacity(b_dec);
                                        let mut per_slot_corrupt: Vec<Option<i32>> = Vec::with_capacity(b_dec);
                                        let mut per_slot_masked_fallback: Vec<bool> = Vec::with_capacity(b_dec);
                                        let mut row_off = 0usize;
                                        for (bi, &idx) in dec_indices.iter().enumerate() {
                                            let vl = b_verify_len[bi] as usize;
                                            let k_draft = all_drafts[bi].len();
                                            let j = &mut active[idx];
                                            let mut emitted = Vec::with_capacity(vl);
                                            let mut finished = false;
                                            let mut loop_hit = false;
                                            let mut corrupt_raw: Option<i32> = None;
                                            let mut fsm_sim = j.json_fsm.clone();
                                            let mut need_masked_fallback = false;
                                            for k in 0..vl {
                                                let raw_y = target_toks[row_off + k];
                                                if !(0..VALID_VOCAB_LIMIT).contains(&raw_y) {
                                                    corrupt_raw = Some(raw_y);
                                                    finished = true;
                                                    break;
                                                }
                                                let mut tok = raw_y;
                                                let next_fsm_opt = if let Some(ref cur_fsm) = fsm_sim {
                                                    if cur_fsm.is_active() {
                                                        match cur_fsm.try_step_token(raw_y, &json_vocab) {
                                                            Some(nxt) => Some(nxt),
                                                            None => {
                                                                if k == 0 {
                                                                    need_masked_fallback = true;
                                                                }
                                                                break;
                                                            }
                                                        }
                                                    } else if raw_y == TOKEN_EOS {
                                                        if k == 0 {
                                                            need_masked_fallback = true;
                                                        }
                                                        break;
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                };
                                                let was_thinking = j.lease.in_thinking();
                                                if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                                                    tok = wenfeng_guard::TOKEN_THINK_END;
                                                }
                                                let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                                                let _ = maybe_soft_pivot_reasoning_loop(j, &mut tok, &json_vocab, &metrics);
                                                if let Some(ref cur_fsm) = fsm_sim {
                                                    if let Some(nxt) = next_fsm_opt {
                                                        if tok == raw_y {
                                                            fsm_sim = Some(nxt);
                                                        } else if let Some(nxt2) = cur_fsm.try_step_token(tok, &json_vocab) {
                                                            fsm_sim = Some(nxt2);
                                                        } else if cur_fsm.is_active() && tok != TOKEN_EOS {
                                                            if k == 0 {
                                                                need_masked_fallback = true;
                                                            }
                                                            break;
                                                        }
                                                    } else if let Some(nxt) = cur_fsm.try_step_token(tok, &json_vocab) {
                                                        fsm_sim = Some(nxt);
                                                    } else if cur_fsm.is_active() && tok != TOKEN_EOS {
                                                        if k == 0 {
                                                            need_masked_fallback = true;
                                                        }
                                                        break;
                                                    }
                                                }
                                                if !j.ignore_eos && tok == TOKEN_EOS {
                                                    if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                                        loop_hit = true;
                                                    }
                                                    finished = true;
                                                    break;
                                                }
                                                emitted.push(tok);
                                                j.decoded += 1;
                                                if j.decoded >= j.max_tokens {
                                                    finished = true;
                                                    break;
                                                }
                                                if was_thinking && !j.lease.in_thinking() && (j.has_pending_pivot_prefix() || j.arm_nonempty_after_think_if_exited(true)) {
                                                    break;
                                                }
                                                if k >= k_draft || tok != raw_y || tok != all_drafts[bi][k] {
                                                    break;
                                                }
                                            }
                                            row_off += vl;
                                            if need_masked_fallback {
                                                b_n_keep.push(0);
                                            } else {
                                                if j.json_fsm.is_some() {
                                                    j.json_fsm = fsm_sim;
                                                }
                                                b_n_keep.push(emitted.len().max(1) as i32);
                                            }
                                            per_slot_emitted.push(emitted);
                                            per_slot_finished.push(finished);
                                            per_slot_loop.push(loop_hit);
                                            per_slot_corrupt.push(corrupt_raw);
                                            per_slot_masked_fallback.push(need_masked_fallback);
                                        }
                                        // Dispatch async GPU commit BEFORE CPU wakes HTTP SSE threads & updates SpecMem!
                                        let _ = engine.spec_commit_multi_head(&b_slots, &b_base_pos, &b_n_keep, &b_verify_len);

                                        let mut finished_indices = Vec::new();
                                        for (bi, &idx) in dec_indices.iter().enumerate() {
                                            if per_slot_masked_fallback[bi] {
                                                let j = &mut active[idx];
                                                j.force_masked_next_step = true;
                                                json_slot_ids.push(j.slot_id);
                                                continue;
                                            }
                                            let k_draft = all_drafts[bi].len();
                                            let emitted = &per_slot_emitted[bi];
                                            let mut finished = per_slot_finished[bi];
                                            let loop_hit = per_slot_loop[bi];
                                            let j = &mut active[idx];
                                            let mut send_closed = false;
                                            let mut bad_tok = false;
                                            if let Some(bad_raw) = per_slot_corrupt[bi] {
                                                let _ = quarantine_if_corrupt_token(j, bad_raw, "spec_multi");
                                                bad_tok = true;
                                            } else {
                                                for &tok in emitted {
                                                    if quarantine_if_corrupt_token(j, tok, "spec_multi") {
                                                        bad_tok = true;
                                                        break;
                                                    }
                                                    if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                                        send_closed = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if bad_tok || send_closed {
                                                finished = true;
                                            }
                                            if !all_greedy && j.sample_cfg.temperature > 0.0 {
                                                j.sample_cfg.seed = j
                                                    .sample_cfg
                                                    .seed
                                                    .wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            }
                                            j.last_spec_full_acc = emitted.len() > k_draft;
                                            if !used_pre[bi] && k_draft > 0 {
                                                let raw_p = acc_ema_to_p_q16(j.acc_ema, j.decoded);
                                                let draft_acc = emitted.len().saturating_sub(1).min(k_draft);
                                                conf_cal.observe(raw_p, k_draft, draft_acc);
                                            }
                                            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
                                            if used_pre[bi] {
                                                if let Some((ord, key)) = sm_feedbacks[bi] {
                                                    spec_mem.record_feedback(ord, key, emitted.len() >= 3);
                                                }
                                            }
                                            if used_pre[bi] && k_draft > 0 {
                                                j.pld.advance_cursor(emitted.len(), used_pred[bi]);
                                                if emitted.len() >= k_draft {
                                                    j.verbatim_streak = j.verbatim_streak.saturating_add(1).min(4);
                                                } else if emitted.len() >= 10 {
                                                    j.verbatim_streak = j.verbatim_streak.max(1).min(2);
                                                } else {
                                                    j.verbatim_streak = 0;
                                                }
                                                if emitted.len() < 3 {
                                                    j.ngram_skip_cooldown = 1;
                                                }
                                            } else {
                                                j.verbatim_streak = 0;
                                                if j.ngram_skip_cooldown > 0 {
                                                    j.ngram_skip_cooldown -= 1;
                                                }
                                            }
                                            if spec_stats_on {
                                                let step_us = mdsp_us + mver_us;
                                                let n_em = emitted.len() as u32;
                                                j.stat_steps += 1;
                                                j.stat_toks += n_em;
                                                j.stat_m_sum += m_tot_used;
                                                j.stat_dsp_us += mdsp_us;
                                                j.stat_ver_us += mver_us;
                                                if used_pre[bi] { j.stat_pld += 1; }
                                                if (b_base_pos[bi] as usize) + (b_verify_len[bi] as usize) < 512 {
                                                    j.stat_lt512_steps += 1;
                                                    j.stat_lt512_toks += n_em;
                                                    j.stat_lt512_us += step_us;
                                                } else {
                                                    j.stat_ge512_steps += 1;
                                                    j.stat_ge512_toks += n_em;
                                                    j.stat_ge512_us += step_us;
                                                }
                                            }
                                            if finished {
                                                for &t in emitted {
                                                    j.history.push(t);
                                                }
                                                if !bad_tok && !send_closed && !loop_hit {
                                                    commit_post_decode_prefix(
                                                        j,
                                                        (b_base_pos[bi] as usize) + (b_n_keep[bi] as usize),
                                                        &mut engine,
                                                        &kv_pool,
                                                    );
                                                }
                                                if !bad_tok && !send_closed {
                                                    let ev = if loop_hit { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                                                    let _ = j.out_tx.send(ev);
                                                }
                                                j.log_spec_stats(spec_stats_on);
                                                finished_indices.push(idx);
                                            } else {
                                                for &t in emitted {
                                                    j.observe_shield_token(t, &shield_vocab);
                                                    j.history.push(t);
                                                }
                                                if j.loop_guard
                                                    && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, emitted.len(), emitted.len() > k_draft && k_draft >= 8)
                                                    && handle_runaway_or_pivot_think(j, &metrics, "multi-spec generation")
                                                {
                                                    let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                                    j.log_spec_stats(spec_stats_on);
                                                    finished_indices.push(idx);
                                                } else {
                                                    let asalt = j.alias_salt();
                                                    spec_mem.record_tail(asalt, &j.history, emitted.len());
                                                    if !j.plugin.has_active() {
                                                        shared_pld.record_tail(&j.history, emitted.len());
                                                    }
                                                    j.pending_next_tok = *emitted.last().unwrap();
                                                }
                                            }
                                        }
                                        for &idx in finished_indices.iter().rev() {
                                            active.remove(idx);
                                        }
                                    }
                                    Err(e) => {
                                        eprintln!("[WenFeng GPU] multi-slot spec verify error: {e}");
                                        let ones = vec![1i32; b_dec];
                                        let _ = engine.spec_commit_multi_head(&b_slots, &b_base_pos, &ones, &b_verify_len);
                                        for &idx in dec_indices.iter().rev() {
                                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                            active.remove(idx);
                                        }
                                        exit_if_fatal_cluster_err("multi_spec_verify", &e);
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[WenFeng GPU] multi-slot dspark draft error: {e}");
                                for &idx in dec_indices.iter().rev() {
                                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                    active.remove(idx);
                                }
                                exit_if_fatal_cluster_err("multi_dspark_draft", &e);
                            }
                        }
                    }
                }
                if !ran_spec {
                let m = dec_indices.len();
                let mut slots = Vec::with_capacity(m);
                let mut toks = Vec::with_capacity(m);
                let mut poss = Vec::with_capacity(m);
                let mut et4 = Vec::with_capacity(m);
                let mut scfgs = Vec::with_capacity(m);
                let mut row_lid = Vec::with_capacity(m);
                let mut row_lsc = Vec::with_capacity(m);
                let mut row_gid = Vec::with_capacity(m);
                let mut row_gal = Vec::with_capacity(m);
                for &idx in &dec_indices {
                    let j = &mut active[idx];
                    let (egid, egal) = j.effective_glp();
                    scfgs.push(j.next_sample_cfg());
                    let pos = j.history.len() - 1;
                    slots.push(j.slot_id);
                    toks.push(j.pending_next_tok);
                    poss.push(pos as i32);
                    et4.push(j.toks4_at(pos));
                    row_lid.push(j.plugin.lora_id);
                    row_lsc.push(j.plugin.lora_scale);
                    row_gid.push(egid);
                    row_gal.push(egal);
                }
                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                match engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs) {
                    Ok(next_toks) => {
                        let mut finished = Vec::new();
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let j = &mut active[idx];
                            let mut tok = next_toks[bi];
                            if quarantine_if_corrupt_token(j, tok, "batched_decode") {
                                finished.push(idx);
                                continue;
                            }
                            let was_thinking = j.lease.in_thinking();
                            if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                                tok = wenfeng_guard::TOKEN_THINK_END;
                            }
                            let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                            let _ = maybe_soft_pivot_reasoning_loop(j, &mut tok, &json_vocab, &metrics);
                            j.observe_shield_token(tok, &shield_vocab);
                            j.arm_nonempty_after_think_if_exited(was_thinking);
                            if !j.ignore_eos && tok == TOKEN_EOS {
                                let is_loop = j.loop_guard && trig == GuardTrigger::LoopDetected;
                                if !is_loop {
                                    let committed_kv = j.history.len();
                                    commit_post_decode_prefix(j, committed_kv, &mut engine, &kv_pool);
                                }
                                let ev = if is_loop {
                                    GpuTokenEvent::LoopDetected
                                } else {
                                    GpuTokenEvent::Done
                                };
                                let _ = j.out_tx.send(ev);
                                finished.push(idx);
                            } else {
                                if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                    finished.push(idx);
                                    continue;
                                }
                                let committed_kv = j.history.len();
                                j.decoded += 1;
                                j.history.push(tok);
                                let hit_loop = j.loop_guard
                                    && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, 1, false)
                                    && handle_runaway_or_pivot_think(j, &metrics, "decode");
                                if j.decoded >= j.max_tokens || hit_loop {
                                    if hit_loop {
                                        let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                    } else {
                                        commit_post_decode_prefix(j, committed_kv, &mut engine, &kv_pool);
                                        let _ = j.out_tx.send(GpuTokenEvent::Done);
                                    }
                                    finished.push(idx);
                                } else {
                                    let asalt = j.alias_salt();
                                    spec_mem.record_tail(asalt, &j.history, 1);
                                    j.pending_next_tok = tok;
                                }
                            }
                        }
                        for &idx in finished.iter().rev() {
                            active.remove(idx);
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] batched decode error: {e}");
                        for &idx in dec_indices.iter().rev() {
                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                            active.remove(idx);
                        }
                        exit_if_fatal_cluster_err("batched_decode", &e);
                    }
                }
                }
                } // end normal_dec block
                if !json_slot_ids.is_empty() {
                    let json_dec: Vec<usize> = active
                        .iter()
                        .enumerate()
                        .filter_map(|(i, j)| json_slot_ids.contains(&j.slot_id).then_some(i))
                        .collect();
                    if !json_dec.is_empty() {
                        run_batched_masked_decode_step(
                            &mut engine,
                            &mut active,
                            &json_dec,
                            &mut spec_mem,
                            &metrics,
                            &json_vocab,
                            &shield_vocab,
                            Some(&kv_pool),
                        );
                    }
                }
            } else if active.iter().all(|j| j.ready_to_decode) {
                thread::sleep(Duration::from_micros(50));
                break;
            } else {
                break;
            }
            } // end decode_burst loop
        }
        }));
        if res.is_err() {
            eprintln!("[WenFeng FATAL] GPU coordinator thread panicked; exiting(2) so systemd cleanly restarts all 4 nodes!");
            std::process::exit(2);
        }
    });
    tx
}

/// Executes all GPU-masked structured-output (`json_object`/`json_schema`) slots in ONE batched
/// `M = json_dec.len()` forward pass using per-row GPU vocab bitmasks (`d_vocab_mask[m * stride]`),
/// delivering ~5x faster concurrent structured output without slowing down sibling normal chat slots.
const MAX_BATCHED_JSON_MASK_ROWS: usize = 64;

fn run_batched_masked_decode_step(
    engine: &mut ResidentClusterEngine,
    active: &mut Vec<ActiveJob>,
    json_dec: &[usize],
    spec_mem: &mut SpecMem,
    metrics: &Arc<ServerMetrics>,
    json_vocab: &Arc<JsonVocabTable>,
    shield_vocab: &Arc<GlpShieldVocab>,
    kv_pool: Option<&Arc<Mutex<PagedKvPool>>>,
) {
    // `d_vocab_mask` is 64 rows x 4096 words. The JSON prefill pack is already capped at 64,
    // but decode used to pass every ready JSON slot; overrunning the slab aborts the workers.
    // Process a rotating <=64-slot window so `max_concurrency > 64` remains safe *and* the
    // slots outside the window do not starve while the first 64 keep generating.
    static JSON_MASK_WINDOW: AtomicUsize = AtomicUsize::new(0);
    let window: Vec<usize> = if json_dec.len() <= MAX_BATCHED_JSON_MASK_ROWS {
        json_dec.to_vec()
    } else {
        let start = JSON_MASK_WINDOW.fetch_add(MAX_BATCHED_JSON_MASK_ROWS, Ordering::Relaxed)
            % json_dec.len();
        (0..MAX_BATCHED_JSON_MASK_ROWS)
            .map(|k| json_dec[(start + k) % json_dec.len()])
            .collect()
    };
    let json_dec = window.as_slice();
    let n = json_dec.len();
    if n == 0 {
        return;
    }
    let default_words = ((VALID_VOCAB_LIMIT as usize) + 31) / 32;
    let mut row_words = 0usize;
    let mut packed_masks: Vec<u32> = Vec::new();
    let mut slots = Vec::with_capacity(n);
    let mut toks = Vec::with_capacity(n);
    let mut poss = Vec::with_capacity(n);
    let mut et4 = Vec::with_capacity(n);
    let mut scfgs = Vec::with_capacity(n);
    let mut row_lid = Vec::with_capacity(n);
    let mut row_lsc = Vec::with_capacity(n);
    let mut row_gid = Vec::with_capacity(n);
    let mut row_gal = Vec::with_capacity(n);

    for &idx in json_dec {
        let mask_arc = resolve_job_effective_mask(&active[idx], json_vocab);
        let fallback_mask;
        let mask_slice: &[u32] = match mask_arc.as_deref() {
            Some(m) => m,
            None => {
                fallback_mask = vec![u32::MAX; row_words.max(default_words)];
                &fallback_mask
            }
        };
        if row_words == 0 {
            row_words = mask_slice.len();
            packed_masks.reserve(n * row_words);
        }
        packed_masks.extend_from_slice(mask_slice);
        let j = &mut active[idx];
        let (egid, egal) = j.effective_glp();
        scfgs.push(j.next_sample_cfg());
        let pos = j.history.len() - 1;
        slots.push(j.slot_id);
        toks.push(j.pending_next_tok);
        poss.push(pos as i32);
        et4.push(j.toks4_at(pos));
        row_lid.push(j.plugin.lora_id);
        row_lsc.push(j.plugin.lora_scale);
        row_gid.push(egid);
        row_gal.push(egal);
    }

    let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
    let mask_rc = engine.set_vocab_mask_batch_head(&packed_masks, n, row_words);
    let step_res = match mask_rc {
        Ok(()) => engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs),
        Err(e) => Err(e),
    };
    let clear_res = engine.set_vocab_mask_head(None);
    let step_res = match (step_res, clear_res) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(format!("clear vocab mask: {e}")),
        (Ok(v), Ok(())) => Ok(v),
    };

    match step_res {
        Ok(next_toks) => {
            let mut finished = Vec::new();
            for (bi, &idx) in json_dec.iter().enumerate() {
                let j = &mut active[idx];
                j.force_masked_next_step = false;
                let mut tok = next_toks[bi];
                if quarantine_if_corrupt_token(j, tok, "masked_decode_batch") {
                    finished.push(idx);
                    continue;
                }
                let was_thinking = j.lease.in_thinking();
                if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                    tok = wenfeng_guard::TOKEN_THINK_END;
                }
                let trig = j.lease.filter_committed_token(&mut tok, metrics);
                let _ = maybe_soft_pivot_reasoning_loop(j, &mut tok, json_vocab, metrics);
                j.observe_shield_token(tok, shield_vocab);
                if let Some(ref mut fsm) = j.json_fsm {
                    fsm.advance_committed(tok, json_vocab);
                }
                let in_t_after = j.lease.in_thinking();
                if let Some(ref mut pm) = j.pivot_mask {
                    pm.advance_committed(tok, in_t_after);
                }
                if !was_thinking && tok != TOKEN_EOS {
                    j.consume_post_think_token(was_thinking, tok, json_vocab);
                } else {
                    j.arm_nonempty_after_think_if_exited(was_thinking);
                }
                if !j.ignore_eos && tok == TOKEN_EOS {
                    let is_loop = j.loop_guard && trig == GuardTrigger::LoopDetected;
                    if !is_loop {
                        if let Some(pool) = kv_pool {
                            let committed_kv = j.history.len();
                            commit_post_decode_prefix(j, committed_kv, engine, pool);
                        }
                    }
                    let ev = if is_loop {
                        GpuTokenEvent::LoopDetected
                    } else {
                        GpuTokenEvent::Done
                    };
                    let _ = j.out_tx.send(ev);
                    finished.push(idx);
                } else if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                    finished.push(idx);
                } else {
                    let committed_kv = j.history.len();
                    j.decoded += 1;
                    j.history.push(tok);
                    let hit_loop = j.loop_guard
                        && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, 1, false)
                        && handle_runaway_or_pivot_think(j, metrics, "batched-masked decode");
                    if j.decoded >= j.max_tokens || hit_loop {
                        if hit_loop {
                            let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                        } else {
                            if let Some(pool) = kv_pool {
                                commit_post_decode_prefix(j, committed_kv, engine, pool);
                            }
                            let _ = j.out_tx.send(GpuTokenEvent::Done);
                        }
                        finished.push(idx);
                    } else {
                        let asalt = j.alias_salt();
                        spec_mem.record_tail(asalt, &j.history, 1);
                        j.pending_next_tok = tok;
                    }
                }
            }
            finished.sort_unstable();
            finished.dedup();
            for &idx in finished.iter().rev() {
                active.remove(idx);
            }
        }
        Err(e) => {
            eprintln!("[WenFeng GPU] batched masked decode error: {e}");
            let mut err_rm: Vec<usize> = json_dec.to_vec();
            err_rm.sort_unstable();
            err_rm.dedup();
            for &idx in err_rm.iter().rev() {
                let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                active.remove(idx);
            }
            exit_if_fatal_cluster_err("masked_decode_batch", &e);
        }
    }
}

fn run_interleave_boundary_step(
    engine: &mut ResidentClusterEngine,
    rx: &Receiver<GpuCommand>,
    deferred_cmds: &mut VecDeque<GpuCommand>,
    active: &mut Vec<ActiveJob>,
    suspended_slot_id: i32,
    spec_mem: &mut SpecMem,
    metrics: &Arc<ServerMetrics>,
    json_vocab: &Arc<JsonVocabTable>,
    shield_vocab: &Arc<GlpShieldVocab>,
) -> Result<bool, String> {
    // 1. Admit ONLY lightweight non-vision Infer requests during SP4 suspension!
    // Defer synchronous control/eval/plugin/state/vision commands until the suspended SP4 chunk completes
    // so they can never re-entrantly overwrite suspended GPU carry state (`d_h4`, `d_pre_mix`, CED SWA).
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            GpuCommand::Infer(j) if j.vision_images.is_empty() => {
                if let Err(e) = accept_job(engine, active, GpuCommand::Infer(j)) {
                    eprintln!("[WenFeng GPU] interleave accept_job error: {e}");
                }
            }
            other => deferred_cmds.push_back(other),
        }
    }
    active.retain(|j| j.slot_id == suspended_slot_id || !j.cancel.load(Ordering::Acquire));

    // 2. Prefill Bypass: drain up to 2 short queries (<= 511t / <= 256t, strictly pure-TP4 so suspended
    // outer SP4 state is never re-entered; excludes prefill_only_state snapshot jobs) inside the layer boundary!
    for bypass_i in 0..2 {
        let cap_rem = if bypass_i == 0 { 511 } else { 256 };
        let Some(pidx) = active.iter().enumerate()
            .filter(|(_, j)| j.slot_id != suspended_slot_id && !j.ready_to_decode
                && !j.prefill_only_state
                && j.donor_leader_slot.is_none()
                && j.fork_snap_pos == 0 && j.vision_spans.is_empty() && j.pending_vision_images.is_empty()
                && j.prompt_len.saturating_sub(j.prefill_cursor) <= cap_rem)
            .min_by_key(|(_, j)| j.prompt_len.saturating_sub(j.prefill_cursor))
            .map(|(i, _)| i)
        else {
            break;
        };
        let job = &mut active[pidx];
        let start = job.prefill_cursor;
        let end = job.prompt_len;
        let m = end.saturating_sub(start);
        if m > 0 {
            let slots = vec![job.slot_id; m];
            let mut toks = Vec::with_capacity(m);
            let mut poss = Vec::with_capacity(m);
            let mut et4 = Vec::with_capacity(m);
            for p in start..end {
                toks.push(job.history[p]);
                poss.push(p as i32);
                et4.push(job.toks4_at(p));
            }
            let (egid, egal) = job.effective_glp();
            let r_lid = vec![job.plugin.lora_id; m];
            let r_lsc = vec![job.plugin.lora_scale; m];
            let r_gid = vec![egid; m];
            let r_gal = vec![egal; m];
            let _ = engine.set_batch_plugins_head(&r_lid, &r_lsc, &r_gid, &r_gal);
            let scfg = job.next_sample_cfg();
            let use_json_mask = job.needs_vocab_mask_now();
            let mut mask_err: Option<String> = None;
            if use_json_mask {
                if let Some(mask) = resolve_job_effective_mask(job, json_vocab) {
                    if let Err(e) = engine.set_vocab_mask_head(Some(&mask)) {
                        exit_if_fatal_cluster_err("interleave_set_vocab_mask", &e);
                        mask_err = Some(e);
                    }
                }
            }
            let res = if let Some(e) = mask_err {
                Err(e)
            } else if use_json_mask {
                let cfgs = [scfg];
                engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_LAST_ONLY, &cfgs)
            } else {
                engine.forward_batch_head_ced_sampled(&slots, &toks, &poss, &et4, LM_HEAD_LAST_ONLY, end as i32, scfg)
            };
            if use_json_mask {
                if let Err(e) = engine.set_vocab_mask_head(None) {
                    exit_if_fatal_cluster_err("interleave_clear_vocab_mask", &format!("clear vocab mask: {e}"));
                }
            }
            match res {
                Ok(out_toks) => {
                    job.prefill_cursor = end;
                    job.last_prefill_progress = Instant::now();
                    let asalt = job.alias_salt();
                    if job.lease.image_spans().is_empty() {
                        spec_mem.record_slice(asalt, &job.history);
                    }
                    let mut first_tok = *out_toks.last().unwrap_or(&TOKEN_EOS);
                    if quarantine_if_corrupt_token(job, first_tok, "interleave_probe") {
                        active.remove(pidx);
                        continue;
                    }
                    let was_thinking = job.lease.in_thinking();
                    job.lease.filter_committed_token(&mut first_tok, metrics);
                    job.observe_shield_token(first_tok, shield_vocab);
                    if let Some(ref mut fsm) = job.json_fsm {
                        fsm.advance_committed(first_tok, json_vocab);
                    }
                    let in_t_after = job.lease.in_thinking();
                    if let Some(ref mut pm) = job.pivot_mask {
                        pm.advance_committed(first_tok, in_t_after);
                    }
                    job.arm_nonempty_after_think_if_exited(was_thinking);
                    if (!job.ignore_eos && first_tok == TOKEN_EOS) || job.max_tokens == 0 {
                        let _ = job.out_tx.send(GpuTokenEvent::Done);
                        active.remove(pidx);
                    } else if job.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                        active.remove(pidx);
                    } else {
                        job.decoded = 1;
                        if job.decoded >= job.max_tokens {
                            let _ = job.out_tx.send(GpuTokenEvent::Done);
                            active.remove(pidx);
                        } else {
                            job.history.push(first_tok);
                            spec_mem.record_tail(asalt, &job.history, 1);
                            job.pending_next_tok = first_tok;
                            job.ready_to_decode = true;
                        }
                    }
                }
                Err(e) => return Err(format!("interleave short probe error: {e}")),
            }
            if m > 256 {
                break;
            }
        }
    }

    // 3. Run 1 batched decode step (max_interleave_steps = 1) across all ready decode slots!
    let mut dec_indices: Vec<usize> = Vec::new();
    let mut kv_oom_indices: Vec<usize> = Vec::new();
    for (idx, j) in active.iter_mut().enumerate() {
        if j.slot_id == suspended_slot_id || !j.ready_to_decode || j.cancel.load(Ordering::Acquire) {
            continue;
        }
        let next_total = j.history.len();
        if j.lease.reserve(next_total + DSPARK_BLOCK_SIZE + 2).is_err() {
            kv_oom_indices.push(idx);
            continue;
        }
        let cur_lens = j.lease.page_table_lens();
        if cur_lens != j.synced_pt_lens {
            let pt = j.lease.snapshot_page_tables();
            if engine.sync_slot_page_tables_delta_head(j.slot_id, j.synced_pt_lens, &pt).is_err() {
                kv_oom_indices.push(idx);
                continue;
            }
            j.synced_pt_lens = cur_lens;
        }
        dec_indices.push(idx);
    }
    for &idx in kv_oom_indices.iter().rev() {
        eprintln!(
            "[WenFeng GPU] KV pool exhausted during interleave decode slot={}; terminating request with Error",
            active[idx].slot_id
        );
        let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
        active.remove(idx);
    }
    if dec_indices.is_empty() {
        return Ok(false);
    }
    // Re-collect indices cleanly if any OOM removal shifted indices
    if !kv_oom_indices.is_empty() {
        dec_indices.clear();
        for (idx, j) in active.iter().enumerate() {
            if j.slot_id != suspended_slot_id && j.ready_to_decode && !j.cancel.load(Ordering::Acquire) {
                dec_indices.push(idx);
            }
        }
        if dec_indices.is_empty() {
            return Ok(false);
        }
    }

    let mut normal_dec = Vec::with_capacity(dec_indices.len());
    let mut json_slot_ids: Vec<i32> = Vec::new();
    for &idx in &dec_indices {
        if active[idx].needs_vocab_mask_now() {
            json_slot_ids.push(active[idx].slot_id);
        } else {
            normal_dec.push(idx);
        }
    }
    let dec_indices = normal_dec;
    let b_dec = dec_indices.len();
    let all_greedy = dec_indices.iter().all(|&idx| active[idx].sample_cfg.temperature <= 0.0);
    let can_spec = b_dec > 0
        && engine.dspark_enabled()
        && b_dec <= 64
        && dec_indices.iter().all(|&idx| active[idx].history.len() >= 2 && active[idx].decoded + 1 < active[idx].max_tokens);

    if can_spec {
        let mut b_slots = Vec::with_capacity(b_dec);
        let mut b_anchor_toks = Vec::with_capacity(b_dec);
        let mut b_anchor_pos = Vec::with_capacity(b_dec);
        let mut b_base_pos = Vec::with_capacity(b_dec);
        let mut b_inv_temps = Vec::with_capacity(b_dec);
        let mut b_base_seeds = Vec::with_capacity(b_dec);
        for &idx in &dec_indices {
            let j = &active[idx];
            let bp = j.history.len() - 1;
            b_slots.push(j.slot_id);
            b_anchor_toks.push(j.pending_next_tok);
            b_anchor_pos.push((bp as i32) - 1);
            b_base_pos.push(bp as i32);
            b_inv_temps.push(draft_inv_temp_for_cfg(j.sample_cfg));
            b_base_seeds.push(j.sample_cfg.seed);
        }
        let all_drafts = if all_greedy {
            engine.dspark_draft_multi_head_k(&b_slots, &b_anchor_toks, &b_anchor_pos, DSPARK_BLOCK_SIZE)?
        } else {
            engine.dspark_draft_multi_head_k_sampled(
                &b_slots, &b_anchor_toks, &b_anchor_pos, DSPARK_BLOCK_SIZE,
                Some(&b_inv_temps), Some(&b_base_seeds),
            )?
        };
        let mut verify_slots = Vec::new();
        let mut verify_toks = Vec::new();
        let mut verify_pos = Vec::new();
        let mut verify_et4 = Vec::new();
        let mut row_lid = Vec::new();
        let mut row_lsc = Vec::new();
        let mut row_gid = Vec::new();
        let mut row_gal = Vec::new();
        let mut b_verify_len = Vec::with_capacity(b_dec);
        let mut row_cfgs = Vec::new();
        let mut row_drafts = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let j = &active[idx];
            let bp = b_base_pos[bi] as usize;
            let rem = (j.max_tokens.saturating_sub(j.decoded)) as usize;
            let k_draft = all_drafts[bi].len().min(rem.saturating_sub(1));
            let vl = k_draft + 1;
            let (egid, egal) = j.effective_glp();
            b_verify_len.push(vl as i32);
            let mut stoks = Vec::with_capacity(vl);
            stoks.push(b_anchor_toks[bi]);
            stoks.extend_from_slice(&all_drafts[bi][..k_draft]);
            for k in 0..vl {
                verify_slots.push(b_slots[bi]);
                verify_toks.push(stoks[k]);
                verify_pos.push((bp + k) as i32);
                verify_et4.push(j.spec_toks4(bp, &stoks, k));
                row_lid.push(j.plugin.lora_id);
                row_lsc.push(j.plugin.lora_scale);
                row_gid.push(egid);
                row_gal.push(egal);
                if !all_greedy {
                    let mut c = j.sample_cfg;
                    c.seed = c.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    row_cfgs.push(c);
                    row_drafts.push(if k < k_draft { all_drafts[bi][k] } else { -1 });
                }
            }
        }
        let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
        let target_toks = if all_greedy {
            engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)?
        } else {
            engine.forward_spec_verify_head_sampled(&verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts)?
        };
        let mut b_n_keep = Vec::with_capacity(b_dec);
        let mut emitted_per_slot: Vec<(Vec<i32>, bool, bool, usize)> = Vec::with_capacity(b_dec);
        let mut off = 0usize;
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let vl = b_verify_len[bi] as usize;
            let k_draft = vl - 1;
            let j = &mut active[idx];
            let mut emitted = Vec::with_capacity(vl);
            let mut finished = false;
            let mut corrupt = false;
            for k in 0..vl {
                let raw_y = target_toks[off + k];
                if quarantine_if_corrupt_token(j, raw_y, "interleave_spec_decode") {
                    corrupt = true;
                    finished = true;
                    break;
                }
                let mut tok = raw_y;
                let was_thinking = j.lease.in_thinking();
                if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                    tok = wenfeng_guard::TOKEN_THINK_END;
                }
                j.lease.filter_committed_token(&mut tok, metrics);
                if j.force_close_think_next {
                    j.force_close_think_next = false;
                    if j.lease.in_thinking() {
                        tok = wenfeng_guard::TOKEN_THINK_END;
                        j.lease.force_exit_thinking(metrics);
                    }
                }
                if !j.ignore_eos && tok == TOKEN_EOS {
                    finished = true;
                    break;
                }
                emitted.push(tok);
                j.decoded += 1;
                if j.decoded >= j.max_tokens {
                    finished = true;
                    break;
                }
                if was_thinking && !j.lease.in_thinking() && (j.has_pending_pivot_prefix() || j.arm_nonempty_after_think_if_exited(true)) {
                    break;
                }
                if k >= k_draft || tok != raw_y || tok != all_drafts[bi][k] {
                    break;
                }
            }
            off += vl;
            b_n_keep.push(emitted.len().max(1) as i32);
            emitted_per_slot.push((emitted, finished, corrupt, k_draft));
        }
        engine.spec_commit_multi_head(&b_slots, &b_base_pos, &b_n_keep, &b_verify_len)?;
        let mut finished_indices = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let (ref emitted, mut finished, corrupt, k_draft) = emitted_per_slot[bi];
            let j = &mut active[idx];
            if corrupt {
                finished_indices.push(idx);
                continue;
            }
            let mut closed = false;
            for &tok in emitted {
                if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                    closed = true;
                    break;
                }
            }
            if !finished && !closed && !emitted.is_empty() {
                for &t in emitted {
                    j.observe_shield_token(t, shield_vocab);
                    j.history.push(t);
                }
                let full_wide = emitted.len() > k_draft;
                if j.loop_guard
                    && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, emitted.len(), full_wide)
                    && handle_runaway_or_pivot_think(j, metrics, "interleave spec generation")
                {
                    finished = true;
                }
            }
            if finished && !closed {
                let _ = j.out_tx.send(GpuTokenEvent::Done);
            }
            if closed { finished = true; }
            if !all_greedy && j.sample_cfg.temperature > 0.0 {
                j.sample_cfg.seed = j.sample_cfg.seed.wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            }
            j.last_spec_full_acc = emitted.len() > k_draft;
            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
            if finished {
                finished_indices.push(idx);
            } else {
                let asalt = j.alias_salt();
                spec_mem.record_tail(asalt, &j.history, emitted.len());
                j.pending_next_tok = *emitted.last().unwrap();
            }
        }
        finished_indices.sort_unstable();
        for &idx in finished_indices.iter().rev() {
            active.remove(idx);
        }
    } else if b_dec > 0 {
        let mut slots = Vec::with_capacity(b_dec);
        let mut toks = Vec::with_capacity(b_dec);
        let mut poss = Vec::with_capacity(b_dec);
        let mut et4 = Vec::with_capacity(b_dec);
        let mut scfgs = Vec::with_capacity(b_dec);
        let mut row_lid = Vec::with_capacity(b_dec);
        let mut row_lsc = Vec::with_capacity(b_dec);
        let mut row_gid = Vec::with_capacity(b_dec);
        let mut row_gal = Vec::with_capacity(b_dec);
        for &idx in &dec_indices {
            let j = &mut active[idx];
            let (egid, egal) = j.effective_glp();
            scfgs.push(j.next_sample_cfg());
            let pos = j.history.len() - 1;
            slots.push(j.slot_id);
            toks.push(j.pending_next_tok);
            poss.push(pos as i32);
            et4.push(j.toks4_at(pos));
            row_lid.push(j.plugin.lora_id);
            row_lsc.push(j.plugin.lora_scale);
            row_gid.push(egid);
            row_gal.push(egal);
        }
        let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
        let next_toks = engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs)?;
        let mut finished = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let j = &mut active[idx];
            let mut tok = next_toks[bi];
            if quarantine_if_corrupt_token(j, tok, "interleave_decode") {
                finished.push(idx);
                continue;
            }
            let was_thinking = j.lease.in_thinking();
            if j.should_rewrite_thinking_eos_to_think_end(was_thinking, tok) {
                tok = wenfeng_guard::TOKEN_THINK_END;
            }
            j.lease.filter_committed_token(&mut tok, metrics);
            if j.force_close_think_next {
                j.force_close_think_next = false;
                if j.lease.in_thinking() {
                    tok = wenfeng_guard::TOKEN_THINK_END;
                    j.lease.force_exit_thinking(metrics);
                }
            }
            j.observe_shield_token(tok, shield_vocab);
            j.arm_nonempty_after_think_if_exited(was_thinking);
            if !j.ignore_eos && tok == TOKEN_EOS {
                let _ = j.out_tx.send(GpuTokenEvent::Done);
                finished.push(idx);
            } else if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                finished.push(idx);
            } else {
                j.decoded += 1;
                j.history.push(tok);
                let hit_loop = j.loop_guard
                    && j.runaway.observe_step_with_escaped(&j.history, j.prompt_len, &j.pld.escaped_ring, 1, false)
                    && handle_runaway_or_pivot_think(j, metrics, "interleave decode");
                if j.decoded >= j.max_tokens || hit_loop {
                    let ev = if hit_loop { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                    let _ = j.out_tx.send(ev);
                    finished.push(idx);
                } else {
                    let asalt = j.alias_salt();
                    spec_mem.record_tail(asalt, &j.history, 1);
                    j.pending_next_tok = tok;
                }
            }
        }
        for &idx in finished.iter().rev() {
            active.remove(idx);
        }
    }
    if !json_slot_ids.is_empty() {
        let json_dec: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, j)| json_slot_ids.contains(&j.slot_id).then_some(i))
            .collect();
        if !json_dec.is_empty() {
            run_batched_masked_decode_step(
                engine,
                active,
                &json_dec,
                spec_mem,
                metrics,
                json_vocab,
                shield_vocab,
                None,
            );
        }
    }
    // Restore clean plugin state (`off`) before resuming the suspended base SP4 prefill chunk!
    let _ = engine.set_batch_plugins_head(&[], &[], &[], &[]);
    Ok(b_dec > 0 || !json_slot_ids.is_empty())
}

/// Fatal GPU/RDMA error classifier (pure so it can be unit-tested; `exit_if_fatal_cluster_err`
/// performs the actual `exit(2)`).
fn is_fatal_cluster_err(err: &str) -> bool {
    err.contains("rc=-700")
        || err.contains("rc=-719")
        || err.contains("rc=-702")
        || err.contains("rc=-716")
        || err.contains("bcast_cmd")
        || err.contains("bcast")
        || err.contains("ced_gather")
        || err.contains("set_vocab_mask_batch")
        || err.contains("set_page_table")
        || err.contains("clear_vocab_mask")
        || err.contains("clear vocab mask")
        || err.contains("AG kv")
        || err.contains("AG moe")
        || err.contains("AG wqb")
        || err.contains("wait AG")
        || err.contains("wait A2A")
        || err.contains("async AG")
        || err.contains("async A2A")
        || err.contains("ring4")
        || err.contains("MB seg=")
        || err.contains("AG4 ")
        || err.contains("AR ")
        || err.contains("CED AG4")
        || err.contains("CED AR")
        || err.contains("dspark")
        || err.contains("allgather")
        || err.contains("allreduce")
        || err.contains("alltoall")
        || err.contains("mailbox")
        || err.contains("CUDA error")
        // Active v1.11.0 SP4/CED/Engram collective error strings that previously missed the
        // classifier and let the process keep reusing a desynced Ring4 session.
        || err.contains("A2A engram")
        || err.contains("AG sp4 head")
        || err.contains("AG ced head")
        || err.contains("ced_sp4")
        || err.contains("sp4_w2_wait_copy")
}

/// Commits newly decoded KV blocks + exact sub-block tail SWA-128 snapshot right before a slot
/// closes on clean completion so multi-turn follow-ups (Turn N+1 appending the assistant response
/// + next tool result) hit 100% of Turn N's output in the Radix prefix cache at 0-ULP!
fn commit_post_decode_prefix(
    j: &mut ActiveJob,
    committed_kv: usize,
    engine: &mut ResidentClusterEngine,
    kv_pool: &Arc<Mutex<PagedKvPool>>,
) {
    if j.prefill_only_state
        || committed_kv <= j.prompt_len.saturating_add(16)
        || committed_kv > j.history.len()
    {
        return;
    }
    let full_blocks_toks = (committed_kv / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    let exact_boundary = committed_kv == full_blocks_toks;
    if full_blocks_toks >= PREFIX_BLOCK_TOKENS && full_blocks_toks > j.prefix_target {
        let (snap_opt, _pt_swapped) = j.lease.commit_computed_prefix_ex(
            &j.history[..committed_kv],
            full_blocks_toks,
            exact_boundary,
        );
        if let Some(sid) = snap_opt {
            if let Err(e) = engine.save_swa_snap_head(j.slot_id, sid) {
                eprintln!("[WenFeng GPU] post_decode save_swa_snap FAILED: {e}");
                exit_if_fatal_cluster_err("post_decode_save_swa_snap", &e);
                return;
            }
        }
    }
    if !exact_boundary && full_blocks_toks >= PREFIX_BLOCK_TOKENS {
        if let Some((tail_sid, pairs, n_pairs)) = j.lease.commit_tail_prefix(&j.history[..committed_kv]) {
            finish_prefix_snapshot_commit(
                "post_decode_tail_prefix",
                engine,
                kv_pool,
                j.slot_id,
                tail_sid,
                &pairs[..n_pairs],
            );
        }
    }
}

/// Finishes a freshly committed short/tail prefix snapshot: copies its KV pages D2D into the
/// pool-allocated snapshot pages and saves the slot's exact SWA-128 ring into `snap_id`.
/// On any failure the just-published pool entry is rolled back (pages + SWA snapshot id freed, or
/// tainted if a reader already pinned it) so no future request can attach to uncopied/corrupt KV,
/// and `exit_if_fatal_cluster_err` decides whether the fault must restart the cluster.
/// Returns `true` iff both the KV page copy and the SWA snapshot save succeeded.
fn finish_prefix_snapshot_commit(
    ctx: &str,
    engine: &mut ResidentClusterEngine,
    kv_pool: &Arc<Mutex<PagedKvPool>>,
    slot_id: i32,
    snap_id: i32,
    pairs: &[(i32, i32)],
) -> bool {
    let res = engine
        .copy_kv_pages_head(pairs)
        .and_then(|()| engine.save_swa_snap_head(slot_id, snap_id));
    match res {
        Ok(()) => true,
        Err(e) => {
            let rolled_back = kv_pool
                .lock()
                .map(|mut p| p.rollback_short_prefix(snap_id))
                .unwrap_or(false);
            let msg = format!("prefix snapshot commit failed snap={snap_id}: {e}");
            eprintln!(
                "[WenFeng GPU] {ctx}: {msg}; pool entry rolled_back={rolled_back}"
            );
            exit_if_fatal_cluster_err(ctx, &msg);
            false
        }
    }
}

fn exit_if_fatal_cluster_err(ctx: &str, err: &str) {
    let fatal = is_fatal_cluster_err(err);
    if fatal {
        eprintln!(
            "[WenFeng FATAL] unrecoverable GPU/RDMA fault in {ctx}: {err}; exiting(2) so systemd cleanly restarts all 4 nodes!"
        );
        std::process::exit(2);
    }
}

/// Returns `true` iff an image occupying `[start_tok_pos, start_tok_pos + n_tok)` has at least one
/// token at or after `prefill_start_pos` and therefore requires GPU ViT encoding & embedding injection.
/// Historical images completely inside `[0..prefill_start_pos)` are already captured in cached KV + SWA-128.
#[inline]
pub(crate) fn image_needs_vit_encoding(start_tok_pos: usize, n_tok: usize, prefill_start_pos: usize) -> bool {
    n_tok > 0 && start_tok_pos.saturating_add(n_tok) > prefill_start_pos
}

/// Collects chunk-local `(vis_rows, vis_bf16)` slices for all `vision_spans` overlapping `[chunk_start, chunk_end)`.
/// Handles full images, multi-chunk splits, images straddling `prefill_start_pos`, and SWA-Bridge replay windows.
pub(crate) fn collect_chunk_vision_inject(
    vision_spans: &[(usize, usize, Arc<Vec<u16>>)],
    chunk_start: usize,
    chunk_end: usize,
    hidden_size: usize,
) -> (Vec<i32>, Vec<u16>) {
    let mut vis_rows: Vec<i32> = Vec::new();
    let mut vis_bf16: Vec<u16> = Vec::new();
    for (sp_start, sp_len, sp_buf) in vision_spans {
        let sp_end = sp_start.saturating_add(*sp_len);
        let ov_start = chunk_start.max(*sp_start);
        let ov_end = chunk_end.min(sp_end);
        if ov_start < ov_end {
            for p in ov_start..ov_end {
                vis_rows.push((p - chunk_start) as i32);
                let off = (p - *sp_start) * hidden_size;
                vis_bf16.extend_from_slice(&sp_buf[off..off + hidden_size]);
            }
        }
    }
    (vis_rows, vis_bf16)
}

fn accept_job(
    engine: &mut ResidentClusterEngine,
    active: &mut Vec<ActiveJob>,
    cmd: GpuCommand,
) -> Result<(), String> {
    let job = match cmd {
        GpuCommand::Infer(j) => j,
        GpuCommand::StateSave {
            snap_name,
            slot,
            snap_id,
            page_tables,
            reply_tx,
        } => {
            let res = engine.save_state_nvme_head(&snap_name, slot, snap_id, &page_tables);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::StateLoad {
            snap_name,
            slot,
            snap_id,
            page_tables,
            reply_tx,
        } => {
            let res = engine.load_state_nvme_head(&snap_name, slot, snap_id, &page_tables);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::LoadLora {
            adapter_id,
            bundle,
            reply_tx,
        } => {
            let res = engine.lora_load_bundle_head(adapter_id, &bundle);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::UnloadLora {
            adapter_id,
            reply_tx,
        } => {
            let res = engine.lora_unload_head(adapter_id);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::LoadGlp {
            profile_id,
            bundle,
            reply_tx,
        } => {
            let res = engine.glp_load_bundle_head(profile_id, &bundle);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::UnloadGlp {
            profile_id,
            reply_tx,
        } => {
            let res = engine.glp_unload_head(profile_id);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::EvalNll {
            lease,
            prompt_ids,
            cont_ids,
            decode_ref,
            use_ced,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.eval_nll_head(slot_id, &prompt_ids, &cont_ids, decode_ref, use_ced));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::ProbeHidden {
            lease,
            prompt_ids,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.probe_hidden_head(slot_id, &prompt_ids));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::EvalPromptLogprobs {
            lease,
            prompt_ids,
            plugin,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let plugin_tuple = if plugin.has_active() {
                Some((plugin.lora_id, plugin.lora_scale, plugin.glp_id, plugin.glp_alpha))
            } else {
                None
            };
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.eval_prompt_logprobs_head(slot_id, &prompt_ids, plugin_tuple));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::ReclaimMemory | GpuCommand::GracefulShutdown(_) => {
            return Ok(());
        }
    };
    if job.cancel.load(Ordering::Acquire) || job.prompt_ids.is_empty() {
        let _ = job.out_tx.send(GpuTokenEvent::Done);
        return Ok(());
    }
    let slot_id = job.lease.slot_id as i32;
    let pt = job.lease.snapshot_page_tables();
    let synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
    if let Err(e) = engine.sync_slot_page_tables_head(slot_id, &pt) {
        let _ = job.out_tx.send(GpuTokenEvent::Error);
        return Err(e);
    }

    let prompt_len = job.prompt_ids.len();
    let readonly_kv_end = job.lease.prefix_match.readonly_kv_end;
    let fork_snap_pos = job.lease.prefix_match.fork_snap_pos;
    let exact_replay_snap_id = if job.lease.prefix_match.exact_hidden_replay
        && !job.prefill_only_state
        && job.pivot_mask.is_none()
    {
        job.lease.prefix_match.swa_snap_id
    } else {
        None
    };
    let start_pos = if let Some(snap_id) = job.lease.prefix_match.swa_snap_id {
        let short_n = job.lease.prefix_match.short_kv_copy_len as usize;
        if short_n > 0 {
            if let Err(e) = engine.copy_kv_pages_head(&job.lease.prefix_match.short_kv_copy[..short_n]) {
                let _ = job.out_tx.send(GpuTokenEvent::Error);
                return Err(e);
            }
        }
        if let Err(e) = engine.load_swa_snap_head(slot_id, snap_id) {
            let _ = job.out_tx.send(GpuTokenEvent::Error);
            return Err(e);
        }
        if exact_replay_snap_id.is_some() {
            prompt_len
        } else {
            job.lease.prefix_match.prefill_start_tokens.min(prompt_len.saturating_sub(1))
        }
    } else if readonly_kv_end > 0 {
        job.lease.prefix_match.prefill_start_tokens.min(prompt_len.saturating_sub(1))
    } else {
        0
    };
    let prefix_target = (prompt_len.saturating_sub(1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;

    let mut vision_spans: Vec<(usize, usize, Arc<Vec<u16>>)> = Vec::new();
    let mut pending_vision_images: VecDeque<(usize, PreparedImage)> = VecDeque::new();
    for (start_tok_pos, img) in job.vision_images {
        let n_tok = img.total_llm_tokens();
        // Skip redundant GPU ViT encoding for historical images completely covered by [0..start_pos).
        if !image_needs_vit_encoding(start_tok_pos, n_tok, start_pos) {
            continue;
        }
        let img_hash = img.content_hash();
        if let Some(cached) = crate::vision::vision_embed_cache_get(img_hash, n_tok) {
            vision_spans.push((start_tok_pos, n_tok, cached));
        } else {
            pending_vision_images.push_back((start_tok_pos, img));
        }
    }

    active.push(ActiveJob {
        lease: job.lease,
        slot_id,
        history: job.prompt_ids,
        vision_spans,
        pending_vision_images,
        prefill_cursor: start_pos,
        prompt_len,
        prefix_target,
        readonly_kv_end,
        fork_snap_pos,
        bridge_start_pos: start_pos,
        reattach_checked: start_pos > 0 && fork_snap_pos == 0,
        synced_pt_lens,
        decoded: 0,
        max_tokens: job.max_tokens,
        sample_cfg: job.sample_cfg,
        cancel: job.cancel,
        out_tx: job.out_tx,
        json_fsm: job.json_fsm,
        pivot_mask: job.pivot_mask,
        force_masked_next_step: false,
        need_nonempty_after_think: false,
        post_think_ws_steps: 0,
        force_close_think_next: false,
        runaway_pivoted_think: false,
        prefill_only_state: job.prefill_only_state,
        exact_replay_snap_id,
        ready_to_decode: false,
        pending_next_tok: 0,
        last_spec_full_acc: false,
        ngram_skip_cooldown: 0,
        verbatim_streak: 0,
        acc_ema: 3.5,
        pld: {
            let mut p = PldIndex::new();
            if let Some(pred) = job.prediction_ids {
                p.seed_prediction(pred);
            }
            p
        },
        last_prefill_progress: Instant::now(),
        srtf_wait_turns: 0,
        donor_leader_slot: None,
        donor_target_pos: 0,
        donor_waited_since: None,
        plugin: job.plugin,
        has_tools: job.has_tools,
        ignore_eos: job.ignore_eos,
        sys_prefix_split_pos: job.sys_prefix_split_pos,
        priority: job.priority,
        loop_guard: job.loop_guard,
        glp_shield_in_tag: false,
        glp_json_depth: 0,
        glp_in_svg: false,
        glp_svg_prev_lt: 0,
        runaway: RunawayDetector::default(),
        t_accept: Instant::now(),
        t_first_tok: None,
        init_start_pos: start_pos,
        stat_steps: 0,
        stat_toks: 0,
        stat_m_sum: 0,
        stat_dsp_us: 0,
        stat_ver_us: 0,
        stat_pld: 0,
        stat_lt512_steps: 0,
        stat_lt512_toks: 0,
        stat_lt512_us: 0,
        stat_ge512_steps: 0,
        stat_ge512_toks: 0,
        stat_ge512_us: 0,
    });
    Ok(())
}

#[cfg(test)]
mod pld_tests {
    use super::{PldIndex, RunawayDetector};

    #[test]
    fn test_pld_index_20k_longest_suffix_exact() {
        let mut pld = PldIndex::new();
        let mut hist: Vec<i32> = (0..12_000).map(|i| (i * 17 + 3) % 997).collect();
        // Inject a unique 6-gram + continuation deep inside the 20K window
        let pattern = [10001, 10002, 10003, 10004, 10005, 10006];
        let cont = [20001, 20002, 20003, 20004, 20005];
        hist.extend_from_slice(&pattern);
        hist.extend_from_slice(&cont);
        hist.extend((0..3000).map(|i| 30000 + i));
        // Now append the same 6-gram at the tail
        hist.extend_from_slice(&pattern);
        let got = pld.match_longest(&hist, &[], 4, 8).expect("should match 6-gram");
        assert_eq!(&got[..5], &cont);
        // Also test tail extension with extra draft tokens
        let got_ext = pld.match_longest(&hist, &[20001, 20002], 4, 4).expect("should extend extra");
        assert_eq!(&got_ext[..3], &[20003, 20004, 20005]);
    }

    #[test]
    fn test_vit_skip_filter_and_straddling_slice_offsets() {
        use super::{collect_chunk_vision_inject, image_needs_vit_encoding};

        // 1. Historical images completely before `start_pos` skip GPU ViT encoding
        assert!(!image_needs_vit_encoding(100, 184, 384));
        assert!(!image_needs_vit_encoding(100, 156, 256)); // exact boundary [100..256) <= 256
        assert!(!image_needs_vit_encoding(100, 0, 50));    // zero-token edge case
        // 2. Straddling and future images MUST run ViT encoding
        assert!(image_needs_vit_encoding(200, 184, 256));  // straddles 256: [200..384)
        assert!(!image_needs_vit_encoding(255, 1, 256));   // [255..256) <= 256
        assert!(image_needs_vit_encoding(255, 2, 256));    // [255..257) > 256
        assert!(image_needs_vit_encoding(420, 184, 384));  // new Turn-2 image

        // 3. Exact chunk-local row & BF16 offset slicing for straddling + SWA-Bridge replay windows
        let h = 4usize;
        let make_span = |start: usize, n: usize, tag: u16| -> (usize, usize, std::sync::Arc<Vec<u16>>) {
            let mut buf = Vec::with_capacity(n * h);
            for t in 0..n {
                for d in 0..h {
                    buf.push(tag + (t as u16) * 10 + (d as u16));
                }
            }
            (start, n, std::sync::Arc::new(buf))
        };
        let hist_img = make_span(100, 10, 1000);   // completely before chunk
        let straddle = make_span(250, 10, 2000);   // straddles start_pos=256: uncovered [256..260) = local tok 6..10
        let in_bridge = make_span(300, 3, 3000);   // fully inside [256..320)
        let spans = vec![hist_img, straddle, in_bridge];

        let (rows, bf16) = collect_chunk_vision_inject(&spans, 256, 320, h);
        // Straddling image contributes local rows 0..4 (global 256..260) -> image token indices 6,7,8,9
        // Inside-bridge image contributes local rows 44,45,46 (global 300..303) -> image token indices 0,1,2
        assert_eq!(rows, vec![0, 1, 2, 3, 44, 45, 46]);
        assert_eq!(bf16.len(), rows.len() * h);
        // Verify exact payload values (zero off-by-one!)
        assert_eq!(&bf16[0..4], &[2060, 2061, 2062, 2063]); // straddle tok 6
        assert_eq!(&bf16[12..16], &[2090, 2091, 2092, 2093]); // straddle tok 9
        assert_eq!(&bf16[16..20], &[3000, 3001, 3002, 3003]); // in_bridge tok 0
        assert_eq!(&bf16[24..28], &[3020, 3021, 3022, 3023]); // in_bridge tok 2
    }

    #[test]
    fn test_grammar_vocab_mask_stays_attached_during_think_and_blocks_eos() {
        use super::{resolve_job_vocab_mask, should_attach_json_vocab_mask};
        use crate::grammar::{JsonGrammarFsm, JsonVocabTable};
        use wenfeng_guard::TOKEN_EOS;

        let vocab = JsonVocabTable::from_pieces(&["<s>", "</s>", "thought", "{", "}", "</think>"]);
        let fsm = JsonGrammarFsm::new(true, true);
        assert!(!fsm.is_active(), "is_active() semantics must stay !in_think");
        assert!(should_attach_json_vocab_mask(false, Some(&fsm)));
        let mask = resolve_job_vocab_mask(false, Some(&fsm), &vocab)
            .expect("worker gating helper must attach vocab_mask inside <think>");
        assert_eq!(
            (mask[TOKEN_EOS as usize >> 5] >> (TOKEN_EOS as usize & 31)) & 1,
            0,
            "TOK_EOS must be masked out during <think> when json_strict is enabled"
        );
        assert_eq!((mask[2 >> 5] >> (2 & 31)) & 1, 1);
        assert!(
            resolve_job_vocab_mask(true, Some(&fsm), &vocab).is_none(),
            "prefill_only_state jobs must not attach vocab mask"
        );
    }

    #[test]
    fn test_tool_pivot_mask_enforces_min_think_and_post_think_prefix() {
        use super::ToolPivotMask;
        use crate::grammar::JsonVocabTable;
        use wenfeng_guard::{TOKEN_EOS, TOKEN_THINK_END};

        let mut pieces = vec!["a"; 128_826];
        pieces[TOKEN_EOS as usize] = "</s>";
        pieces[TOKEN_THINK_END as usize] = "</think>";
        let vocab = JsonVocabTable::from_pieces(&pieces);

        let mut pm = ToolPivotMask::new(16, vec![30, 128_825, 42]);
        assert!(pm.needs_mask_now(true, 0));
        assert!(pm.needs_mask_now(true, 15));
        assert!(!pm.needs_mask_now(true, 16));

        let m_thk = pm.build_mask_words(true, 0, &vocab);
        assert_eq!((m_thk[TOKEN_EOS as usize >> 5] >> (TOKEN_EOS as usize & 31)) & 1, 0);
        assert_eq!(
            (m_thk[TOKEN_THINK_END as usize >> 5] >> (TOKEN_THINK_END as usize & 31)) & 1,
            0
        );
        assert_eq!((m_thk[30 >> 5] >> (30 & 31)) & 1, 1);

        // Closing </think> transitions to post-think forced prefix without advancing prefix_cursor.
        pm.advance_committed(TOKEN_THINK_END, false);
        assert!(pm.needs_mask_now(false, 20));
        let m0 = pm.build_mask_words(false, 20, &vocab);
        assert_eq!((m0[30 >> 5] >> (30 & 31)) & 1, 1);
        assert_eq!((m0[TOKEN_EOS as usize >> 5] >> (TOKEN_EOS as usize & 31)) & 1, 0);
        pm.advance_committed(30, false);
        let m1 = pm.build_mask_words(false, 20, &vocab);
        assert_eq!((m1[128_825 >> 5] >> (128_825 & 31)) & 1, 1);
        assert_eq!((m1[30 >> 5] >> (30 & 31)) & 1, 0);
        pm.advance_committed(128_825, false);
        pm.advance_committed(42, false);
        assert!(!pm.needs_mask_now(false, 20));
        assert!(!pm.has_pending_prefix());
    }

    #[test]
    fn test_medium_prompt_257_to_1024_not_starved_when_max_pack_m_is_256() {
        use super::{plan_short_pack_and_starvation, PrefillSchedCand};
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let old = now - Duration::from_millis(1500);
        let cands = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 128,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 512, // 257..=1024 medium prompt when max_pack_m == 256
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: old,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 2,
                rem: 64,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
        ];

        let (packed, packed_m, starved) = plan_short_pack_and_starvation(&cands, 256, now, 24);
        assert_eq!(packed, vec![2, 0]);
        assert_eq!(packed_m, 192);
        assert_eq!(
            starved,
            Some(1),
            "512t prompt exceeding max_pack_m=256 must be rescued by anti-starvation after 1.2s"
        );
    }

    #[test]
    fn test_srtf_turn_bound_donor_priority_and_vmm_active_deferral() {
        use super::{
            plan_short_pack_and_starvation, select_srtf_prefill_idx, should_run_vmm_reclaim_now,
            PrefillSchedCand,
        };
        use std::time::Instant;

        // 1. VMM active-decode deferral: skip during active decode unless below emergency floor
        assert!(should_run_vmm_reclaim_now(false, Some(16_000), 512));
        assert!(!should_run_vmm_reclaim_now(true, Some(16_000), 512));
        assert!(!should_run_vmm_reclaim_now(true, Some(512), 512));
        assert!(!should_run_vmm_reclaim_now(true, None, 512));
        assert!(should_run_vmm_reclaim_now(true, Some(480), 512));

        // 2. SRTF turn-bound rescues a 64K prompt at srtf_wait_turns >= 24 even if < 1.2s elapsed
        let now = Instant::now();
        let cands = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 2048,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 1,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 65536,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 24,
                donor_waiters: 0,
                priority: 1,
            },
        ];
        let (_, _, starved) = plan_short_pack_and_starvation(&cands, 512, now, 24);
        assert_eq!(starved, Some(1));

        // 2b. Multi-long-prefill anti-livelock: when 2+ huge 600K prefills are all >1.2s stale
        //     and a 24-token interactive chat has already yielded >=1 turn, `starved_pidx` must
        //     yield (`None`) so the short interactive chat runs immediately instead of waiting 30s+!
        let old = now - std::time::Duration::from_millis(2500);
        let cands_livelock = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 605_000,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: old,
                srtf_wait_turns: 2,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 605_000,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: old,
                srtf_wait_turns: 1,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 2,
                rem: 24,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 1,
                donor_waiters: 0,
                priority: 1,
            },
        ];
        let (packed_ll, _, starved_ll) = plan_short_pack_and_starvation(&cands_livelock, 4096, now, 24);
        assert_eq!(packed_ll, vec![2]);
        assert_eq!(starved_ll, None, "yielded 24-token short chat must break 600K mutual-starvation livelock");
        assert_eq!(select_srtf_prefill_idx(&cands_livelock, starved_ll), Some(2));

        // 2c. Bounded starvation guarantee (#67): once a long prefill reaches `srtf_starve_turns` (24),
        //     it MUST be rescued even when a waiting short prefill has `srtf_wait_turns >= 1`!
        let mut cands_turn_bound = cands_livelock.clone();
        cands_turn_bound[0].srtf_wait_turns = 24;
        let (_, _, starved_tb) = plan_short_pack_and_starvation(&cands_turn_bound, 4096, now, 24);
        assert_eq!(starved_tb, Some(0), "hard turn-bound (>=24) must rescue long prefill even under continuous short arrivals");

        // 3. Active live-donor leader (with parked followers) preempts non-donor shorter long prefill
        let cands_donor = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 4096,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 65536,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 3,
                priority: 1,
            },
        ];
        assert_eq!(select_srtf_prefill_idx(&cands_donor, None), Some(1));

        // 4. Solo medium prefill defers briefly during active decode to pack arriving peers, never when idle or expired
        assert!(super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 448, std::time::Duration::from_millis(40), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            false, 1, 1, 448, std::time::Duration::from_millis(40), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 448, std::time::Duration::from_millis(125), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 2, 2, 896, std::time::Duration::from_millis(10), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 64, std::time::Duration::from_millis(10), 120
        ));
    }

    #[test]
    fn test_reattach_error_and_sync_failure_terminate_without_dangling_alias() {
        use super::{apply_reattach_with, ActiveJob, GpuTokenEvent, PldIndex};
        use crate::scheduler::{BatchScheduler, PluginBinding, SamplingParams, ServerConfig};
        use std::sync::atomic::AtomicBool;
        use std::sync::{mpsc, Arc};
        use std::time::Instant;
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident::NUM_KV_SOURCES;
        use wenfeng_model::resident_engine::SlotSampleCfg;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 512;
        let sched = BatchScheduler::new(cfg);
        let params = SamplingParams::normalized(
            0.0,
            1.0,
            0,
            None,
            64,
            false,
            None,
            None,
            Vec::new(),
            &ThinkingGuardConfig::default(),
        );
        let prompt: Vec<i32> = (100..400).collect();
        let lease = sched.acquire_slot(&params, &prompt).unwrap();
        let slot_id = lease.slot_id as i32;
        let pt_init = lease.snapshot_page_tables();
        let (tx, _rx) = mpsc::channel::<GpuTokenEvent>();
        let mut job = ActiveJob {
            lease,
            slot_id,
            history: prompt.clone(),
            vision_spans: Vec::new(),
            pending_vision_images: std::collections::VecDeque::new(),
            prefill_cursor: 0,
            prompt_len: prompt.len(),
            prefix_target: 256,
            readonly_kv_end: 0,
            fork_snap_pos: 0,
            bridge_start_pos: 0,
            reattach_checked: false,
            synced_pt_lens: [pt_init[0].len(), pt_init[1].len(), pt_init[2].len(), pt_init[3].len()],
            decoded: 0,
            max_tokens: 64,
            sample_cfg: SlotSampleCfg::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            out_tx: tx,
            json_fsm: None,
            pivot_mask: None,
            force_masked_next_step: false,
        need_nonempty_after_think: false,
        post_think_ws_steps: 0,
        force_close_think_next: false,
        runaway_pivoted_think: false,
            prefill_only_state: false,
            exact_replay_snap_id: None,
            ready_to_decode: false,
            pending_next_tok: 0,
            last_spec_full_acc: false,
            ngram_skip_cooldown: 0,
            verbatim_streak: 0,
            acc_ema: 3.5,
            pld: PldIndex::new(),
            last_prefill_progress: Instant::now(),
            srtf_wait_turns: 0,
            donor_leader_slot: None,
            donor_target_pos: 0,
            donor_waited_since: None,
            plugin: PluginBinding::default(),
            has_tools: false,
            ignore_eos: false,
            sys_prefix_split_pos: 0,
            priority: crate::swarm_ctrl::RequestPriority::Interactive,
            loop_guard: true,
            glp_shield_in_tag: false,
            glp_json_depth: 0,
            glp_in_svg: false,
            glp_svg_prev_lt: 0,
            runaway: RunawayDetector::default(),
            t_accept: Instant::now(),
            t_first_tok: None,
            init_start_pos: 0,
            stat_steps: 0,
            stat_toks: 0,
            stat_m_sum: 0,
            stat_dsp_us: 0,
            stat_ver_us: 0,
            stat_pld: 0,
            stat_lt512_steps: 0,
            stat_lt512_toks: 0,
            stat_lt512_us: 0,
            stat_ge512_steps: 0,
            stat_ge512_toks: 0,
            stat_ge512_us: 0,
        };

        // Case 1: reattach returns Err -> propagated (never swallowed) and cursor untouched
        let mut dummy = ();
        let r1 = apply_reattach_with(
            &mut job,
            Err("KV pool capacity reached"),
            &mut dummy,
            |_, _, _| Ok(()),
            |_, _| Ok(()),
            |_, _, _| Ok(()),
        );
        assert!(r1.is_err());
        assert_eq!(job.prefill_cursor, 0);

        // Case 2: reattach returns Ok(Some) but sync_slot_page_tables_head fails -> Err propagated
        let mut fake_pm = job.lease.prefix_match;
        fake_pm.prefill_start_tokens = 128;
        let r2 = apply_reattach_with(
            &mut job,
            Ok(Some(fake_pm)),
            &mut dummy,
            |_, _, _: &[Vec<i32>; NUM_KV_SOURCES]| Err("RDMA sync failed".into()),
            |_, _| Ok(()),
            |_, _, _| Ok(()),
        );
        assert!(r2.is_err());
        assert_eq!(job.prefill_cursor, 0, "cursor must not advance when GPU page-table sync fails");

        // Case 3: reattach returns Ok(Some) with short_kv_copy -> copy_kv invoked before load_snap
        let mut tail_pm = job.lease.prefix_match;
        tail_pm.prefill_start_tokens = 140;
        tail_pm.swa_snap_id = Some(7);
        tail_pm.short_kv_copy = [(10, 20), (11, 21), (12, 22), (13, 23), (0, 0)];
        tail_pm.short_kv_copy_len = 4;
        let mut order: Vec<&'static str> = Vec::new();
        let r3 = apply_reattach_with(
            &mut job,
            Ok(Some(tail_pm)),
            &mut order,
            |o, _, _| { o.push("sync_pt"); Ok(()) },
            |o, pairs| { assert_eq!(pairs.len(), 4); o.push("copy_kv"); Ok(()) },
            |o, _, sid| { assert_eq!(sid, 7); o.push("load_snap"); Ok(()) },
        );
        assert!(r3.is_ok());
        assert_eq!(order, vec!["sync_pt", "copy_kv", "load_snap"]);
        assert_eq!(job.prefill_cursor, 140);
        assert_eq!(job.exact_replay_snap_id, None);

        // Case 4: reattach returns Ok(Some) with exact_hidden_replay=true -> sets exact_replay_snap_id,
        // advances prefill_cursor to full prompt_len (never prompt_len - 1), and prunes pending_vision_images.
        let mut exact_pm = job.lease.prefix_match;
        exact_pm.prefill_start_tokens = job.prompt_len;
        exact_pm.swa_snap_id = Some(9);
        exact_pm.exact_hidden_replay = true;
        exact_pm.short_kv_copy_len = 0;
        let fake_img = crate::vision::PreparedImage {
            patches_bf16: Arc::new(Vec::new()),
            n_vit_h: 2,
            n_vit_w: 2,
            n_llm_h: 1,
            n_llm_w: 1,
        };
        job.pending_vision_images.push_back((10, fake_img));
        order.clear();
        let r4 = apply_reattach_with(
            &mut job,
            Ok(Some(exact_pm)),
            &mut order,
            |o, _, _| { o.push("sync_pt"); Ok(()) },
            |o, _| { o.push("copy_kv"); Ok(()) },
            |o, _, sid| { assert_eq!(sid, 9); o.push("load_snap"); Ok(()) },
        );
        assert!(r4.is_ok());
        assert_eq!(order, vec!["sync_pt", "load_snap"]);
        assert_eq!(job.exact_replay_snap_id, Some(9));
        assert_eq!(job.prefill_cursor, job.prompt_len);
        assert!(job.pending_vision_images.is_empty());
    }

    #[test]
    fn test_fixed_point_draft_allocator_heterogeneous_and_nan_safe() {
        use super::{acc_ema_to_p_q16, allocate_batch_draft_widths_q16};

        // NaN / Inf / cold-start handling must never panic or return 0
        let p_nan = acc_ema_to_p_q16(f32::NAN, 20);
        let p_inf = acc_ema_to_p_q16(f32::INFINITY, 20);
        assert!(p_nan > 0 && p_nan <= 65_536);
        assert!(p_inf > 0 && p_inf <= 65_536);

        // Heterogeneous C=4 batch: 2 high-acceptance code slots (acc=5.0 -> p=0.80) + 2 prose slots (acc=1.5 -> p=0.33)
        let p = [
            acc_ema_to_p_q16(5.0, 20),
            acc_ema_to_p_q16(5.0, 20),
            acc_ema_to_p_q16(1.5, 20),
            acc_ema_to_p_q16(1.5, 20),
        ];
        let avail = [7, 7, 7, 7];
        let w = allocate_batch_draft_widths_q16(&p, &avail, 16, 6_554);
        assert_eq!(w.len(), 4);
        assert!(w.iter().sum::<usize>() <= 16);
        assert!(w[0] > w[2] && w[1] > w[3], "code slots must receive more drafts than prose slots: {:?}", w);
        for i in 0..4 {
            assert!(w[i] <= avail[i]);
        }
    }

    #[test]
    fn test_runaway_detector_catches_loop_and_exempts_forward_prompt_copy() {
        use super::{RunawayDetector, RUNAWAY_NGRAM_REPEAT_LIMIT, RUNAWAY_SPEC_STREAK_LIMIT};

        // 1. 32-token non-overlapping loop trips cleanly at limit
        let mut det = super::RunawayDetector::default();
        let mut hist: Vec<i32> = (1..=64).collect();
        let prompt_len = hist.len();
        let motif: Vec<i32> = (100..132).collect();
        let mut tripped = false;
        for _ in 0..(RUNAWAY_NGRAM_REPEAT_LIMIT + 2) {
            hist.extend_from_slice(&motif);
            if det.observe_step(&hist, prompt_len, motif.len(), false) {
                tripped = true;
                break;
            }
        }
        assert!(tripped, "repeated 32-token loop must trip RunawayDetector");

        // 1b. JSON-escaped prompt copy (e.g., write_file rewriting a repetitive file from read_file) must NEVER false-trip!
        let mut det_esc = super::RunawayDetector::default();
        let mut hist_esc: Vec<i32> = (1..=64).collect();
        let esc_row: Vec<i32> = (500..532).collect();
        let mut escaped_prompt: Vec<i32> = Vec::new();
        for _ in 0..3 {
            escaped_prompt.extend_from_slice(&esc_row);
        }
        for _ in 0..(RUNAWAY_NGRAM_REPEAT_LIMIT + 4) {
            hist_esc.extend_from_slice(&esc_row);
            assert!(
                !det_esc.observe_step_with_escaped(&hist_esc, 64, &escaped_prompt, esc_row.len(), false),
                "JSON-escaped prompt copy must be exempted"
            );
        }

        // 2. Forward-only prompt copy (e.g., long file echo/edit) must NOT false-trip full-spec lock-in!
        let mut det_copy = RunawayDetector::default();
        let prompt: Vec<i32> = (1000..3000).collect();
        let mut hist_copy = prompt.clone();
        for chunk in prompt.chunks(10).take((RUNAWAY_SPEC_STREAK_LIMIT as usize) + 10) {
            hist_copy.extend_from_slice(chunk);
            assert!(
                !det_copy.observe_step(&hist_copy, prompt.len(), chunk.len(), true),
                "forward prompt copy must be exempted"
            );
        }
    }

    #[test]
    fn test_live_donor_prefix_sharing_parks_followers_and_wakes_on_commit() {
        use super::{reconcile_live_donor_waiters, ActiveJob, GpuTokenEvent, PldIndex};
        use crate::scheduler::{BatchScheduler, PluginBinding, SamplingParams, ServerConfig};
        use std::sync::atomic::AtomicBool;
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident_engine::SlotSampleCfg;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 2048;
        let sched = BatchScheduler::new(cfg);
        let params = SamplingParams::normalized(
            0.0,
            1.0,
            0,
            None,
            64,
            false,
            None,
            None,
            Vec::new(),
            &ThinkingGuardConfig::default(),
        );
        let shared_prefix: Vec<i32> = (10..=4205).collect(); // 4196 tokens (>= 4096 aligned = 4096)
        let mut p0 = shared_prefix.clone();
        p0.extend(5000..5150);
        let mut p1 = shared_prefix.clone();
        p1.extend(6000..6150);
        let mut p2 = shared_prefix.clone();
        p2.extend(7000..7150);

        let make_job = |prompt: Vec<i32>, kv_salt: u64| -> ActiveJob {
            let lease = sched.acquire_slot(&params, &prompt).unwrap();
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let (tx, _rx) = mpsc::channel::<GpuTokenEvent>();
            let plen = prompt.len();
            let mut plugin = PluginBinding::default();
            plugin.kv_salt = kv_salt;
            ActiveJob {
                lease,
                slot_id,
                history: prompt,
                vision_spans: Vec::new(),
                pending_vision_images: std::collections::VecDeque::new(),
                prefill_cursor: 0,
                prompt_len: plen,
                prefix_target: ((plen - 1) / 128) * 128,
                readonly_kv_end: 0,
                fork_snap_pos: 0,
                bridge_start_pos: 0,
                reattach_checked: false,
                synced_pt_lens: [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()],
                decoded: 0,
                max_tokens: 64,
                sample_cfg: SlotSampleCfg::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                out_tx: tx,
                json_fsm: None,
                pivot_mask: None,
                force_masked_next_step: false,
        need_nonempty_after_think: false,
        post_think_ws_steps: 0,
        force_close_think_next: false,
        runaway_pivoted_think: false,
                prefill_only_state: false,
                exact_replay_snap_id: None,
                ready_to_decode: false,
                pending_next_tok: 0,
                last_spec_full_acc: false,
                ngram_skip_cooldown: 0,
                verbatim_streak: 0,
                acc_ema: 3.5,
                pld: PldIndex::new(),
                last_prefill_progress: Instant::now(),
                srtf_wait_turns: 0,
                donor_leader_slot: None,
                donor_target_pos: 0,
                donor_waited_since: None,
                plugin,
                has_tools: false,
                ignore_eos: false,
                sys_prefix_split_pos: 0,
                priority: crate::swarm_ctrl::RequestPriority::Interactive,
                loop_guard: true,
                glp_shield_in_tag: false,
                glp_json_depth: 0,
                glp_in_svg: false,
                glp_svg_prev_lt: 0,
                runaway: RunawayDetector::default(),
                t_accept: Instant::now(),
                t_first_tok: None,
                init_start_pos: 0,
                stat_steps: 0,
                stat_toks: 0,
                stat_m_sum: 0,
                stat_dsp_us: 0,
                stat_ver_us: 0,
                stat_pld: 0,
                stat_lt512_steps: 0,
                stat_lt512_toks: 0,
                stat_lt512_us: 0,
                stat_ge512_steps: 0,
                stat_ge512_toks: 0,
                stat_ge512_us: 0,
            }
        };

        let mut active = vec![make_job(p0, 0), make_job(p1, 0), make_job(p2, 999)];
        let leader_slot = active[0].slot_id;
        let now = Instant::now();
        reconcile_live_donor_waiters(&mut active, now, 4096, Duration::from_secs(90));

        // Job 0 is leader (unparked); Job 1 (same salt) parks behind Job 0; Job 2 (different salt) stays unparked!
        assert_eq!(active[0].donor_leader_slot, None);
        assert_eq!(active[1].donor_leader_slot, Some(leader_slot));
        assert_eq!(active[1].donor_target_pos, 4096);
        assert_eq!(active[2].donor_leader_slot, None);

        // Once leader commits >= 4096 tokens, Job 1 wakes immediately with reattach_checked = false!
        active[0].prefill_cursor = 4096;
        active[1].reattach_checked = true;
        reconcile_live_donor_waiters(&mut active, now, 4096, Duration::from_secs(90));
        assert_eq!(active[1].donor_leader_slot, None);
        assert!(!active[1].reattach_checked);
    }
}

#[cfg(test)]
mod specmem_save_tests {
    use super::dispatch_specmem_save;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// a failed thread spawn must release the
    /// in-flight flag, otherwise `save_if_dirty` would block all future saves.
    #[test]
    fn specmem_save_spawn_failure_releases_in_flight_flag() {
        let flag = Arc::new(AtomicBool::new(true)); // simulate swap(true) already taken
        dispatch_specmem_save(
            Arc::clone(&flag),
            || panic!("body must never run when spawn fails"),
            |_| Err(std::io::Error::new(std::io::ErrorKind::ResourceBusy, "injected spawn failure")),
        );
        assert!(!flag.load(Ordering::Acquire), "spawn failure must release save_in_flight");
    }

    /// Sanity: with a real spawn the body runs and releases the flag exactly once
    /// (the spawn-success path must NOT double-release from the error branch).
    #[test]
    fn specmem_save_spawn_success_runs_body_and_releases_once() {
        let flag = Arc::new(AtomicBool::new(true));
        let releases = Arc::new(AtomicBool::new(false));
        let f2 = Arc::clone(&flag);
        let r2 = Arc::clone(&releases);
        dispatch_specmem_save(
            Arc::clone(&flag),
            move || {
                f2.store(false, Ordering::Release);
                r2.store(true, Ordering::Release);
            },
            |body| std::thread::Builder::new().name("specmem-save-test".into()).spawn(body),
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while flag.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!flag.load(Ordering::Acquire), "spawned body must release save_in_flight");
        assert!(releases.load(Ordering::Acquire), "spawned body must have run");
    }
}

#[cfg(test)]
mod fatal_tests {
    use super::is_fatal_cluster_err;

    #[test]
    fn test_fatal_cluster_err_covers_ring4_rtr_ced_and_ag_errors() {
        // New v1.9.2 RTR/CED broadcast error shapes that previously missed the classifier.
        assert!(is_fatal_cluster_err("ced_gather bcast src=2: -91"));
        assert!(is_fatal_cluster_err("bcast tail: -91"));
        assert!(is_fatal_cluster_err("AG kv rc=-3"));
        assert!(is_fatal_cluster_err("AG moe rc=-3"));
        assert!(is_fatal_cluster_err("AG wqb rc=-3"));
        // Mask batch failures must restart the cluster instead of leaving workers desynced.
        assert!(is_fatal_cluster_err("worker set_vocab_mask_batch rc=-1"));
        assert!(is_fatal_cluster_err("head set_page_table rc=-1"));
        assert!(is_fatal_cluster_err("head set_vocab_mask_batch rc=-1"));
        assert!(is_fatal_cluster_err("bcast_bytes VOCAB_MASK body rc=-2"));
        assert!(is_fatal_cluster_err("clear vocab mask: head clear_vocab_mask rc=-1"));
        // Ordinary per-request / validation errors must not kill the engine.
        assert!(!is_fatal_cluster_err("vocab_mask_batch invalid rows=65 words=4040"));
        assert!(!is_fatal_cluster_err("context length exceeded"));
        assert!(!is_fatal_cluster_err("max_tokens is required"));
    }

    #[test]
    fn test_fatal_cluster_err_covers_active_sp4_ced_and_engram_collective_errors() {
        // Active v1.11.0 collective error strings emitted from the SP4/CED/Engram paths: an
        // unrecognised fault would leave the process serving on a desynced Ring4 session.
        assert!(is_fatal_cluster_err("A2A engram L3: -91"));
        assert!(is_fatal_cluster_err("A2A engram(ilv) L0: rc=-5"));
        assert!(is_fatal_cluster_err("AG sp4 head top64 rc=-3"));
        assert!(is_fatal_cluster_err("AG sp4 head rc=-3"));
        assert!(is_fatal_cluster_err("AG ced head top64 rc=-3"));
        assert!(is_fatal_cluster_err("AG ced head rc=-3"));
        assert!(is_fatal_cluster_err("ced_sp4 attn_kv L0 rc=-1"));
        assert!(is_fatal_cluster_err("ced_sp4 w2w(sb=1) L17 rc=-1"));
        assert!(is_fatal_cluster_err("ced_sp4 r4_all L19 rc=-4"));
        assert!(is_fatal_cluster_err("sp4_w2_wait_copy L17 sb=1 rc=-1"));
        assert!(is_fatal_cluster_err("sp4_w2_wait_copy(ilv) L3 sb=2 rc=-1"));
    }

    #[test]
    fn test_pld_full_long_range_anchor_recall_past_64k_window() {
        let mut pld = super::PldIndex::new();
        // Build an 80,000-token history (> 65,536 PLD_WINDOW) with a structured anchor buried at offset 200
        let mut hist = vec![0i32; 80_000];
        for i in 0..80_000 {
            // Structured repeating background (tier != noise)
            hist[i] = 100 + ((i % 48) as i32);
        }
        // Buried unique 12-token trigger + 8-token continuation at position 200 (far outside 64K window!)
        let trigger: [i32; 12] = [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012];
        let cont: [i32; 8] = [8801, 8802, 8803, 8804, 8805, 8806, 8807, 8808];
        hist[200..212].copy_from_slice(&trigger);
        hist[212..220].copy_from_slice(&cont);
        // Append the 12-token trigger at the very end of the 80K history
        hist.extend_from_slice(&trigger);

        let hit = pld.match_longest(&hist, &[], 8, 8);
        assert_eq!(hit.as_deref(), Some(&cont[..]), "long-range PLD must recall deep anchors past 64K");
    }

    #[test]
    fn test_wf_copysam_arbitrary_length_suffix_recall() {
        let mut pld = super::PldIndex::new();
        // Code-like prompt with a unique 7-token suffix (neither 4/6/8/12) followed by a 10-token continuation
        let mut hist = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let pat7 = [101, 102, 103, 104, 105, 106, 107];
        let cont10 = [201, 202, 203, 204, 205, 206, 207, 208, 209, 210];
        hist.extend_from_slice(&pat7);
        hist.extend_from_slice(&cont10);
        // Add unrelated filler + re-encounter exact 7-token suffix at end
        hist.extend_from_slice(&[500, 501, 502, 503, 504, 505]);
        hist.extend_from_slice(&pat7);
        let hit = pld.match_longest(&hist, &[], 5, 10);
        assert_eq!(hit.as_deref(), Some(&cont10[..]), "WF-CopySAM must recall exact arbitrary-length suffix continuation");
    }

    #[test]
    fn test_wf_copysam_refreshes_latest_endpos_and_clone() {
        let mut sam = super::WfCopySam::new();
        // Repeated structured pattern: first occurrence followed by old tokens, second by new tokens.
        let pat5 = [301, 302, 303, 304, 305];
        let old_cont = [401, 402, 403, 404, 405, 406];
        let new_cont = [501, 502, 503, 504, 505, 506];
        let mut hist = vec![900]; // distinct prefix so first state q has len 6 (900 + pat5)
        hist.extend_from_slice(&pat5);
        hist.extend_from_slice(&old_cont);
        hist.push(901); // distinct prefix forces clone of q -> clone(len=5) on second pat5
        hist.extend_from_slice(&pat5);
        hist.extend_from_slice(&new_cont);
        hist.push(902); // third query prefix matches clone (len=5), not q (len=6)
        hist.extend_from_slice(&pat5);

        sam.sync(&hist);
        let hit_clone = sam.query_longest(&hist, &[], 5, 6);
        assert_eq!(
            hit_clone.as_ref().map(|(l, v)| (*l, v.as_slice())),
            Some((5, &new_cont[..])),
            "cloned state must expose the latest endpos instead of the oldest first match"
        );

        // Distinct prefix matching q (len=6) must retain q's own latest endpos (old_cont).
        let mut hist_q = hist.clone();
        hist_q.push(900);
        hist_q.extend_from_slice(&pat5);
        sam.sync(&hist_q);
        let hit_q = sam.query_longest(&hist_q, &[], 5, 6);
        assert_eq!(
            hit_q.as_ref().map(|(l, v)| (*l, v.as_slice())),
            Some((6, &old_cont[..])),
            "unmerged longer state q must keep its own endpos"
        );
    }

    #[test]
    fn test_wf_copysam_third_occurrence_updates_existing_endpos() {
        let mut pld = super::PldIndex::new();
        let pat6 = [610, 611, 612, 613, 614, 615];
        let c1 = [701, 702, 703, 704, 705];
        let c2 = [801, 802, 803, 804, 805];
        let c3 = [901, 902, 903, 904, 905];
        let mut hist = vec![10, 11];
        hist.extend_from_slice(&pat6);
        hist.extend_from_slice(&c1);
        hist.extend_from_slice(&[20, 21]);
        hist.extend_from_slice(&pat6);
        hist.extend_from_slice(&c2);
        hist.extend_from_slice(&[30, 31]);
        hist.extend_from_slice(&pat6);
        hist.extend_from_slice(&c3);
        hist.extend_from_slice(&[40, 41]);
        hist.extend_from_slice(&pat6);

        let hit = pld.match_longest(&hist, &[], 4, 5);
        assert_eq!(
            hit.as_deref(),
            Some(&c3[..]),
            "repeated pattern must return latest continuation rather than earliest occurrence"
        );
    }

    #[test]
    fn test_pld_and_shared_pld_short_hit_does_not_shadow_longer_candidate() {
        // 1. PldIndex: bucket[0] (newer) matches pat4 near tail with only 2 tokens available,
        //    while bucket[1] (older) has a full 6-token continuation.
        let mut pld = super::PldIndex::new();
        let pat4 = [1101, 1102, 1103, 1104];
        let long_cont = [1201, 1202, 1203, 1204, 1205, 1206];
        let short_cont = [1301, 1302];
        let mut hist = vec![100, 101];
        hist.extend_from_slice(&pat4);
        hist.extend_from_slice(&long_cont);
        hist.extend_from_slice(&[200, 201, 202]);
        // Place the second occurrence at the tail of `history` (passing `pat4` via `extra`) so
        // bucket[0] only has 2 tokens remaining (`short_cont`) while bucket[1] has all 6 tokens.
        hist.extend_from_slice(&pat4);
        hist.extend_from_slice(&short_cont);

        let got_local = pld.match_longest(&hist, &pat4, 4, 6);
        assert_eq!(
            got_local.as_deref(),
            Some(&long_cont[..]),
            "short newer bucket hit must not shadow a longer continuation candidate in PldIndex"
        );

        // 2. SharedBatchPld: newer record ends with only 2 tokens after pat4 before sentinel,
        //    while older record has a full 6-token continuation.
        let mut shared = super::SharedBatchPld::new();
        let mut rec_long = vec![300, 301];
        rec_long.extend_from_slice(&pat4);
        rec_long.extend_from_slice(&long_cont);
        shared.record_tail(&rec_long, rec_long.len());

        let mut rec_short = vec![400, 401];
        rec_short.extend_from_slice(&pat4);
        rec_short.extend_from_slice(&short_cont);
        shared.record_tail(&rec_short, rec_short.len());
        // Append another unrelated record so `rec_short` is explicitly terminated by `i32::MIN`.
        shared.record_tail(&[500, 501, 502, 503, 504, 505], 6);

        let got_shared = shared.match_longest(&pat4, &[], 4, 6);
        assert_eq!(
            got_shared.as_deref(),
            Some(&long_cont[..]),
            "short sentinel-truncated hit must not shadow a longer candidate in SharedBatchPld"
        );
    }

    #[test]
    fn test_draft_inv_temp_for_cfg_truncation_sharpening() {
        use super::draft_inv_temp_for_cfg;
        use wenfeng_model::resident_engine::SlotSampleCfg;
        assert_eq!(draft_inv_temp_for_cfg(SlotSampleCfg::default()), 0.0);
        assert_eq!(
            draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 1.0, top_p: 1.0, top_k: 1, seed: 0 }),
            0.0
        );
        assert_eq!(
            draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 1.0, top_p: 0.1, top_k: 0, seed: 0 }),
            0.0
        );
        assert_eq!(
            draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 1.0, top_p: 1.0, top_k: 2, seed: 0 }),
            0.0
        );
        let full = draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 0.8, top_p: 1.0, top_k: 0, seed: 0 });
        assert!((full - 1.25).abs() < 1e-5, "full-vocab inv_temp must equal 1/T, got {full}");
        let sharp_p = draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 1.0, top_p: 0.5, top_k: 0, seed: 0 });
        assert!(sharp_p > 1.5 && sharp_p.is_finite(), "top_p=0.5 must sharpen proposal: {sharp_p}");
        let sharp_k = draft_inv_temp_for_cfg(SlotSampleCfg { temperature: 1.0, top_p: 1.0, top_k: 8, seed: 0 });
        assert!(sharp_k > 1.5 && sharp_k.is_finite(), "top_k=8 must sharpen proposal: {sharp_k}");
    }

    #[test]
    fn test_glp_svg_auto_shield_single_and_split_tokens() {
        use super::{
            GlpShieldVocab, SHIELD_FLAG_ENDS_LT, SHIELD_FLAG_ENDS_LT_SLASH,
            SHIELD_FLAG_STARTS_SLASH_SVG, SHIELD_FLAG_STARTS_SVG, SHIELD_FLAG_SVG_CLOSE,
            SHIELD_FLAG_SVG_OPEN,
        };
        // Synthetic vocab: 0=plain, 1="<svg", 2="</svg>", 3="<", 4="svg", 5="</", 6="/svg>"
        let shield = GlpShieldVocab {
            flags: vec![
                0,
                SHIELD_FLAG_SVG_OPEN,
                SHIELD_FLAG_SVG_CLOSE,
                SHIELD_FLAG_ENDS_LT,
                SHIELD_FLAG_STARTS_SVG,
                SHIELD_FLAG_ENDS_LT_SLASH,
                SHIELD_FLAG_STARTS_SLASH_SVG,
            ],
        };
        let mut in_svg = false;
        let mut prev_lt: u8 = 0;
        let mut step = |tok: i32| -> bool {
            let f = shield.flags_for(tok);
            let p = prev_lt;
            if (f & SHIELD_FLAG_SVG_OPEN) != 0 || (p == 1 && (f & SHIELD_FLAG_STARTS_SVG) != 0) {
                in_svg = true;
            }
            if (f & SHIELD_FLAG_SVG_CLOSE) != 0
                || (p == 2 && (f & SHIELD_FLAG_STARTS_SVG) != 0)
                || (p == 1 && (f & SHIELD_FLAG_STARTS_SLASH_SVG) != 0)
            {
                in_svg = false;
            }
            prev_lt = if (f & SHIELD_FLAG_ENDS_LT_SLASH) != 0 {
                2
            } else if (f & SHIELD_FLAG_ENDS_LT) != 0 {
                1
            } else {
                0
            };
            in_svg
        };
        // Single-token open/close
        assert!(!step(0));
        assert!(step(1));
        assert!(step(0));
        assert!(!step(2));
        // Split `<` + `svg` open, then `</` + `svg` close
        assert!(!step(3));
        assert!(step(4));
        assert!(step(0));
        assert!(step(5));
        assert!(!step(4));
        // Split `<` + `svg` open, then `<` + `/svg>` close
        assert!(!step(3));
        assert!(step(4));
        assert!(step(3));
        assert!(!step(6));
    }

    #[test]
    fn test_runaway_prompt_copy_32gram_no_false_positive() {
        // Rewriting a repetitive 32-token table/fixture that appears repetitively in the user prompt
        // (e.g. large table/fixture `write_file`) must NEVER false-trigger LoopDetected.
        let mut det = super::RunawayDetector::default();
        let block: Vec<i32> = (500..532).collect();
        let mut hist = Vec::new();
        // Prompt contains two consecutive copies of the repetitive fixture block
        hist.extend_from_slice(&[1, 2, 3, 4]);
        hist.extend_from_slice(&block);
        hist.extend_from_slice(&block);
        hist.extend_from_slice(&[5, 6, 7, 8]);
        let prompt_len = hist.len();
        // Model emits 40 copies of that prompt-present repetitive table (> RUNAWAY_NGRAM_REPEAT_LIMIT = 32)
        for _ in 0..40 {
            hist.extend_from_slice(&block);
            assert!(
                !det.observe_step(&hist, prompt_len, block.len(), false),
                "prompt-present repetitive table must NEVER false-trigger LoopDetected"
            );
        }
        // Conversely, a self-generated n-gram NOT in the prompt repeated >= 32 times MUST still trip!
        let synth_block: Vec<i32> = (900..932).collect();
        let mut tripped = false;
        for _ in 0..40 {
            hist.extend_from_slice(&synth_block);
            if det.observe_step(&hist, prompt_len, synth_block.len(), false) {
                tripped = true;
                break;
            }
        }
        assert!(tripped, "self-generated n-gram runaway loop must still be caught");
    }

    #[test]
    fn test_issue85_pop_vision_microbatch_bounds_wave_dedups_and_restores_order() {
        use std::collections::VecDeque;
        use std::sync::Arc;
        use super::pop_vision_microbatch;
        use crate::vision::PreparedImage;

        let make_img = |seed: u16| PreparedImage {
            patches_bf16: Arc::new(vec![seed; 3 * 3 * 3 * 14 * 14]),
            n_vit_h: 3,
            n_vit_w: 3,
            n_llm_h: 1,
            n_llm_w: 1,
        };
        let mut pending = VecDeque::new();
        // 6 images: pos 10 (A), pos 20 (B), pos 30 (dup A), pos 40 (C), pos 50 (D), pos 60 (E)
        pending.push_back((10, make_img(1001)));
        pending.push_back((20, make_img(1002)));
        pending.push_back((30, make_img(1001)));
        pending.push_back((40, make_img(1003)));
        pending.push_back((50, make_img(1004)));
        pending.push_back((60, make_img(1005)));

        let mut spans = Vec::new();
        let (wave1, dups1) = pop_vision_microbatch(&mut pending, &mut spans, 4);
        // Wave 1 encodes 4 distinct images (A, B, C, D) in parallel, captures dup A at pos 30,
        // and leaves E (pos 60) for wave 2 so decode can interleave after 4 images!
        assert_eq!(wave1.len(), 4);
        assert_eq!(dups1.len(), 1);
        assert_eq!(dups1[0].0, 30);
        assert_eq!(pending.len(), 1);

        for (pos, hash, img) in wave1 {
            let n_tok = img.total_llm_tokens();
            let emb = Arc::new(vec![pos as u16; n_tok * wenfeng_model::HIDDEN_SIZE]);
            crate::vision::vision_embed_cache_put(hash, n_tok, Arc::clone(&emb));
            spans.push((pos, n_tok, emb));
        }
        for (pos, n_tok, hash) in dups1 {
            let emb = crate::vision::vision_embed_cache_get(hash, n_tok).expect("dup must hit cache");
            spans.push((pos, n_tok, emb));
        }
        let (wave2, dups2) = pop_vision_microbatch(&mut pending, &mut spans, 4);
        assert_eq!(wave2.len(), 1);
        assert!(dups2.is_empty());
        assert!(pending.is_empty());
        for (pos, hash, img) in wave2 {
            let n_tok = img.total_llm_tokens();
            let emb = Arc::new(vec![pos as u16; n_tok * wenfeng_model::HIDDEN_SIZE]);
            crate::vision::vision_embed_cache_put(hash, n_tok, Arc::clone(&emb));
            spans.push((pos, n_tok, emb));
        }
        spans.sort_by_key(|&(pos, _, _)| pos);
        let positions: Vec<usize> = spans.iter().map(|&(p, _, _)| p).collect();
        assert_eq!(positions, vec![10, 20, 30, 40, 50, 60]);

        // Issue #86: duplicate spans must resolve from just-encoded wave without touching LRU cache.
        let mut s2 = vec![(10usize, 4usize, Arc::new(vec![7u16; 4]))];
        super::append_wave_dup_spans(&mut s2, 0, &[([11, 22], 4)], &[(30, 4, [11, 22]), (40, 4, [11, 22])]).unwrap();
        assert_eq!(s2.len(), 3);
        assert!(Arc::ptr_eq(&s2[0].2, &s2[1].2) && Arc::ptr_eq(&s2[0].2, &s2[2].2));
        assert!(super::append_wave_dup_spans(&mut s2, 0, &[([11, 22], 4)], &[(50, 4, [99, 88])]).is_err());
    }

    #[test]
    fn test_predict_repeating_record_continuation_json_csv_and_negative() {
        use super::predict_repeating_record_continuation;

        // 1. Compact JSON quadratic sequence at record boundary (cur == "")
        let s1 = r#"[{"size": 12, "area": 144}, {"size": 13, "area": 169}, {"size": 14, "area": 196}, "#;
        let c1 = predict_repeating_record_continuation(s1, 64).expect("must predict quadratic JSON");
        assert!(c1.starts_with(r#"{"size": 15, "area": 225}, {"size": 16, "area": 256}, "#), "got: {c1}");

        // 2. Partial mid-record JSON continuation
        let s2 = r#"[{"value": 1, "squared": 1}, {"value": 2, "squared": 4}, {"value": 3, "squared": 9}, {"value": 4, "squ"#;
        let c2 = predict_repeating_record_continuation(s2, 64).expect("must predict mid-record JSON");
        assert!(c2.starts_with(r#"ared": 16}, {"value": 5, "squared": 25}, "#), "got: {c2}");

        // 3. Pretty-printed multiline JSON objects
        let s3 = "[\n  {\"k\": 10, \"v\": 100},\n  {\"k\": 11, \"v\": 121},\n  {\"k\": 12, \"v\": 144},\n  {\"k\": ";
        let c3 = predict_repeating_record_continuation(s3, 64).expect("must predict multiline JSON");
        assert!(c3.starts_with("13, \"v\": 169},\n  {\"k\": 14, \"v\": 196},"), "got: {c3}");

        // 4. Line-oriented CSV / table with linear & quadratic columns
        let s4 = "id,x,y\n1,10,1\n2,20,4\n3,30,9\n4,";
        let c4 = predict_repeating_record_continuation(s4, 32).expect("must predict CSV");
        assert!(c4.starts_with("40,16\n5,50,25\n"), "got: {c4}");

        // 5. Reject non-polynomial / random numbers (4th record breaks d2)
        let s5 = r#"[{"id": 1, "v": 7}, {"id": 2, "v": 42}, {"id": 3, "v": 19}, {"id": 4, "v": 88}, "#;
        assert!(predict_repeating_record_continuation(s5, 64).is_none());

        // 6. Reject natural prose
        let s6 = "First we evaluated 10 options. Then we evaluated 20 options. Finally we evaluated 30 options.";
        assert!(predict_repeating_record_continuation(s6, 64).is_none());
    }

    #[test]
    fn test_idle_trim_evict_preserves_hot_prefix_cache_when_ram_healthy() {
        use super::should_evict_prefix_on_idle_trim;
        // Healthy host RAM (e.g. 26 GiB free on DGX Spark) must NEVER evict hot session prefix tails.
        assert!(!should_evict_prefix_on_idle_trim(Some(26081), 4096));
        assert!(!should_evict_prefix_on_idle_trim(Some(4096), 4096));
        assert!(!should_evict_prefix_on_idle_trim(None, 4096));
        // Only evict hot tail blocks during idle trim when host RAM actually drops below the floor.
        assert!(should_evict_prefix_on_idle_trim(Some(3500), 4096));
        assert!(should_evict_prefix_on_idle_trim(Some(512), 4096));
    }

    #[test]
    fn test_strip_line_number_gutters_handles_read_file_formats() {
        use super::strip_line_number_gutters;
        let numbered = "  1: fn main() {\n  2:     println!(\"hi\");\n  3: }\n";
        let stripped = strip_line_number_gutters(numbered).expect("must strip colon gutters");
        assert_eq!(stripped, "fn main() {\n    println!(\"hi\");\n}\n");

        let piped = "10| let a = 1;\n11| let b = 2;\n12| let c = a + b;";
        assert_eq!(
            strip_line_number_gutters(piped).as_deref(),
            Some("let a = 1;\nlet b = 2;\nlet c = a + b;")
        );

        // Plain prose / YAML without >= 3 numeric gutters must not be altered.
        let yaml = "host: localhost\nport: 8080\nmode: lossless\n";
        assert!(strip_line_number_gutters(yaml).is_none());
    }

    #[test]
    fn test_runaway_in_thinking_pivots_and_nonempty_waits_past_whitespace() {
        use super::{
            handle_runaway_or_pivot_think, maybe_soft_pivot_reasoning_loop, ActiveJob,
            GpuTokenEvent, JsonVocabTable, PldIndex, RunawayDetector,
        };
        use crate::scheduler::{BatchScheduler, PluginBinding, SamplingParams, ServerConfig, ServerMetrics};
        use std::sync::atomic::AtomicBool;
        use std::sync::{mpsc, Arc};
        use std::time::Instant;
        use wenfeng_guard::{ThinkingGuardConfig, TOKEN_EOS, TOKEN_THINK_END};
        use wenfeng_model::resident_engine::SlotSampleCfg;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 256;
        let sched = BatchScheduler::new(cfg);
        let params = SamplingParams::normalized(
            0.0,
            1.0,
            0,
            None,
            128,
            true,
            None,
            None,
            Vec::new(),
            &ThinkingGuardConfig::default(),
        );
        let prompt = vec![100, 101, 102, 103];
        let lease = sched.acquire_slot(&params, &prompt).unwrap();
        assert!(lease.in_thinking(), "thinking=true request must start inside <think>");
        let slot_id = lease.slot_id as i32;
        let pt = lease.snapshot_page_tables();
        let (tx, _rx) = mpsc::channel::<GpuTokenEvent>();
        let mut job = ActiveJob {
            lease,
            slot_id,
            history: prompt.clone(),
            vision_spans: Vec::new(),
            pending_vision_images: std::collections::VecDeque::new(),
            prefill_cursor: 0,
            prompt_len: prompt.len(),
            prefix_target: 0,
            readonly_kv_end: 0,
            fork_snap_pos: 0,
            bridge_start_pos: 0,
            reattach_checked: false,
            synced_pt_lens: [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()],
            decoded: 20,
            max_tokens: 128,
            sample_cfg: SlotSampleCfg::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            out_tx: tx,
            json_fsm: None,
            pivot_mask: None,
            force_masked_next_step: false,
            need_nonempty_after_think: false,
            post_think_ws_steps: 0,
            force_close_think_next: false,
            runaway_pivoted_think: false,
            prefill_only_state: false,
            exact_replay_snap_id: None,
            ready_to_decode: true,
            pending_next_tok: 42,
            last_spec_full_acc: false,
            ngram_skip_cooldown: 0,
            verbatim_streak: 0,
            acc_ema: 3.5,
            pld: PldIndex::new(),
            last_prefill_progress: Instant::now(),
            srtf_wait_turns: 0,
            donor_leader_slot: None,
            donor_target_pos: 0,
            donor_waited_since: None,
            plugin: PluginBinding::default(),
            has_tools: true,
            ignore_eos: false,
            sys_prefix_split_pos: 0,
            priority: crate::swarm_ctrl::RequestPriority::Interactive,
            loop_guard: true,
            glp_shield_in_tag: false,
            glp_json_depth: 0,
            glp_in_svg: false,
            glp_svg_prev_lt: 0,
            runaway: RunawayDetector::default(),
            t_accept: Instant::now(),
            t_first_tok: None,
            init_start_pos: 0,
            stat_steps: 0,
            stat_toks: 0,
            stat_m_sum: 0,
            stat_dsp_us: 0,
            stat_ver_us: 0,
            stat_pld: 0,
            stat_lt512_steps: 0,
            stat_lt512_toks: 0,
            stat_lt512_us: 0,
            stat_ge512_steps: 0,
            stat_ge512_toks: 0,
            stat_ge512_us: 0,
        };

        let metrics = ServerMetrics::default();
        let mut pieces = vec!["a"; 128_826];
        pieces[10] = "\n\n";
        pieces[11] = "   ";
        pieces[12] = "Hello";
        pieces[TOKEN_EOS as usize] = "</s>";
        pieces[TOKEN_THINK_END as usize] = "</think>";
        let vocab = JsonVocabTable::from_pieces(&pieces);

        // 1. Premature EOS inside <think> on a normal/stabilize turn must rewrite to </think>.
        assert!(job.should_rewrite_thinking_eos_to_think_end(true, TOKEN_EOS));
        assert!(!job.should_rewrite_thinking_eos_to_think_end(false, TOKEN_EOS));

        // 2. RunawayDetector firing inside <think> must soft-pivot to </think> instead of empty abort!
        assert!(!handle_runaway_or_pivot_think(&mut job, &metrics, "unit_test"));
        assert!(job.force_close_think_next);
        assert!(job.runaway_pivoted_think);
        let mut tok = 42i32;
        assert!(maybe_soft_pivot_reasoning_loop(&mut job, &mut tok, &vocab, &metrics));
        assert_eq!(tok, TOKEN_THINK_END);
        assert!(!job.lease.in_thinking());
        assert!(job.arm_nonempty_after_think_if_exited(true));
        assert!(job.need_nonempty_after_think);

        // 3. Whitespace tokens (`\n\n`, `   `) right after </think> must NOT disarm non-empty guard!
        job.consume_post_think_token(false, 10, &vocab);
        assert!(job.need_nonempty_after_think, "newline must not clear non-empty guard");
        job.consume_post_think_token(false, 11, &vocab);
        assert!(job.need_nonempty_after_think, "spaces must not clear non-empty guard");
        job.consume_post_think_token(false, 12, &vocab);
        assert!(!job.need_nonempty_after_think, "visible token must clear non-empty guard");

        // 4. Answer-phase runaway after exiting <think> MUST still terminate cleanly!
        assert!(handle_runaway_or_pivot_think(&mut job, &metrics, "unit_test"));
    }

    #[test]
    fn test_sam_3anchor_near_selection_edit_gap_prediction_and_calibrator() {
        use super::{PldIndex, StepCostCalibrator};

        // 1. 3-Anchor near-aware selection: identical 8-token header appears at offset 10 and 60
        //    with DIFFERENT continuations; cursor_hint near 10 MUST select occurrence #1, not #2!
        let mut hist = vec![1i32; 10];
        let hdr = [100, 101, 102, 103, 104, 105, 106, 107];
        hist.extend_from_slice(&hdr); // pos 10..18
        hist.extend_from_slice(&[200, 201, 202, 203, 204, 205, 206, 207]); // copy #1 body
        hist.extend(std::iter::repeat(2).take(34)); // spacer -> pos 60
        hist.extend_from_slice(&hdr); // pos 60..68
        hist.extend_from_slice(&[300, 301, 302, 303, 304, 305, 306, 307]); // copy #2 body
        // Now append the same 8-token header at the tail as the model starts rewriting copy #1:
        hist.extend_from_slice(&hdr);

        let mut pld = PldIndex::new();
        pld.cursor_hint = Some(12); // cursor currently walking near copy #1
        let got = pld.match_longest(&hist, &[], 6, 8).expect("must match near anchor #1");
        assert_eq!(&got[..4], &[200, 201, 202, 203], "3-anchor SAM must select copy #1 near cursor_hint");

        // 2. OpenAI prediction ring + local 3-token edit-gap recovery
        let mut pld2 = PldIndex::new();
        let pred: Vec<i32> = (500..540).collect();
        pld2.seed_prediction(pred);
        assert!(pld2.has_prediction());
        let h_start = vec![500, 501, 502, 503, 504, 505];
        let m0 = pld2.match_prediction(&h_start, &[], 4, 12).expect("must match prediction start");
        assert_eq!(&m0[..4], &[506, 507, 508, 509]);
        pld2.advance_cursor(4, true); // cursor near 10 (tok 510)
        // Skip 3 edited tokens (510..512) and emit 3 matching tokens (513, 514, 515) -> edit-gap re-anchors!
        let h_edit = vec![900, 901, 513, 514, 515];
        let m1 = pld2.match_prediction(&h_edit, &[], 4, 12).expect("3-token edit-gap must re-anchor");
        assert_eq!(&m1[..4], &[516, 517, 518, 519]);

        // 3. StepCostCalibrator outlier rejection + prior-relative slope scaling + long-ctx guard
        let mut cal = StepCostCalibrator::new();
        let cold = cal.recommended_min_marginal_q16(8, 5);
        assert_eq!(cold, 6_554);
        for _ in 0..8 {
            cal.observe(8, 15_000, 256);   // M=8 bucket (~15 ms)
            cal.observe(48, 16_500, 256);  // M=48 bucket (~16.5 ms -> very flat cost slope!)
        }
        cal.observe(48, 400_000, 256);   // single huge jitter spike must be outlier-clamped
        cal.observe(48, 120_000, 91_000); // long-context step must be ignored completely!
        let flat = cal.recommended_min_marginal_q16(8, 5);
        assert!(flat < cold && flat >= 4_096, "flat measured slope must lower marginal threshold (got {flat} vs {cold})");
        // Realistic C=16 & C=32 slopes must stay near base_q16 (never starving drafts by +35%!)
        for _ in 0..8 {
            cal.observe(16, 14_500, 256);
            cal.observe(96, 22_500, 256);
            cal.observe(32, 16_500, 256);
            cal.observe(192, 34_000, 256);
        }
        let c4_q16 = cal.recommended_min_marginal_q16(4, 5);
        let c16_q16 = cal.recommended_min_marginal_q16(16, 5);
        let c32_q16 = cal.recommended_min_marginal_q16(32, 5);
        assert_eq!(c4_q16, 5_243, "C=4 must not be penalized by M<=16 FP4 -> M=17..32 MXFP8 regime jump");
        assert!(c16_q16 <= 7_200, "C=16 prior-relative slope must not starve drafts (got {c16_q16})");
        assert!(c32_q16 <= 7_200, "C=32 prior-relative slope must not starve drafts (got {c32_q16})");

        // 4. Adaptive wide-verify HoL cap when a copy/prediction slot shares a step with a short interactive sibling
        assert_eq!(super::adaptive_multi_copy_cap(512, 4, false), 31);
        assert_eq!(super::adaptive_multi_copy_cap(512, 4, true), 15);
        assert_eq!(super::adaptive_multi_copy_cap(512, 16, true), 12);
        assert_eq!(super::adaptive_multi_copy_cap(512, 32, true), 6);
    }

    #[test]
    fn test_v129_median_drift_calibrator_pav_confidence_and_fleet_sam() {
        use super::{ConfidenceCalibrator, SharedBatchPld, StepCostCalibrator};

        // 1. Page-Hinkley drift detection + 1% safe exploration
        let mut cal = StepCostCalibrator::new();
        for _ in 0..8 {
            cal.observe(16, 15_000, 256);
            cal.observe(96, 22_000, 256);
        }
        assert_eq!(cal.drift_resets(), 0);
        // Persistent thermal/regime shift on M=96 -> Page-Hinkley triggers fast adaptation!
        for _ in 0..6 {
            cal.observe(96, 36_000, 256);
        }
        assert!(cal.drift_resets() >= 1, "persistent regime shift must trigger Page-Hinkley drift reset");
        let base = cal.recommended_min_marginal_q16(16, 5);
        let mut saw_explore = false;
        for _ in 0..100 {
            let v = cal.recommended_min_marginal_q16_live(16, 5);
            if v < base {
                saw_explore = true;
            }
        }
        assert!(saw_explore, "1% LOOK_SHARE exploration must relax threshold once per 100 steps");

        // 2. 8-bin Monotonic PAV ConfidenceCalibrator preserves monotonicity under noisy observations
        let mut cc = ConfidenceCalibrator::new();
        let cold = cc.calibrate_p_q16(45_000);
        assert_eq!(cold, 45_000, "cold bin must return exact raw p_q16");
        // Intentionally invert bin 5 (low acc) vs bin 3 (high acc) to test PAV isotonic pooling:
        for _ in 0..20 {
            cc.observe(35_000, 4, 4); // bin ~3: 100% acc
            cc.observe(46_000, 4, 1); // bin ~5: 25% acc
        }
        let bins = cc.iso_bins_q16();
        for i in 0..7 {
            assert!(bins[i] <= bins[i + 1], "PAV bins must be strictly non-decreasing: {bins:?}");
        }
        assert!(cc.calibrate_p_q16(46_000) < 46_000, "over-confident bin must be calibrated downward");

        // 3. SharedBatchPld Fleet Suffix Automaton: arbitrary 16-token cross-session recall + sentinel isolation
        let mut fleet = SharedBatchPld::new();
        let s1: Vec<i32> = (1000..1040).collect();
        let s2: Vec<i32> = (2000..2040).collect();
        fleet.record_tail(&s1, s1.len());
        fleet.record_tail(&s2, s2.len());
        // Query 16-token middle span from session 1 -> SAM must return exact continuation stopping at session end!
        let q1: Vec<i32> = (1010..1026).collect();
        let hit = fleet.match_longest(&q1, &[], 6, 12).expect("fleet SAM must recall 16-token cross-session span");
        assert_eq!(&hit[..8], &[1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033]);
        // Query across session boundary (tail of s1 + head of s2) MUST NOT match through sentinel!
        let mut cross = vec![1036, 1037, 1038, 1039, 2000, 2001, 2002, 2003];
        assert!(fleet.match_longest(&cross, &[], 6, 8).is_none(), "sentinel must prevent cross-session bleed");
        // Compact half-ring keeps recent session 2 warm
        fleet.compact_half_ring();
        cross.clear();
        cross.extend(2010..2022);
        let hit2 = fleet.match_longest(&cross, &[], 6, 8).expect("half-ring compaction must keep recent session warm");
        assert_eq!(&hit2[..4], &[2022, 2023, 2024, 2025]);
    }
}
