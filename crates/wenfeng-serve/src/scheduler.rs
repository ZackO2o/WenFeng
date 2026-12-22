//! Continuous Batching Slot Scheduler, Concurrency Profile Switch (`8 | 16 | 176`),
//! `PagedKvPool` 1M-Context Allocator, `ThinkingGuard` Integration & Live Metrics.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{GuardTrigger, RequestThinkingGuard, ThinkingGuardConfig, TOKEN_EOS, TOKEN_THINK_END};
use wenfeng_model::resident::{PagedKvPool, PrecisionMode, PrefixMatch, NUM_KV_SOURCES, PREFIX_BLOCK_TOKENS};
use wenfeng_model::resident_engine::ClusterNodeConfig;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_name: String,
    pub model_dir: String,
    pub mode: PrecisionMode,
    /// Dynamic concurrency switch: e.g. 8 (low-latency 8-user sweet spot), 16, 32, or 176!
    pub max_concurrency: usize,
    pub max_kv_pages: usize,
    pub guard_cfg: ThinkingGuardConfig,
    pub dry_verify: bool,
    pub cluster: Option<ClusterNodeConfig>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8299".into(),
            model_name: "DeepSeek-V4.1-Flash".into(),
            model_dir: "/data/models/ds41-pack-tp4".into(),
            mode: PrecisionMode::Turbo,
            max_concurrency: 16,
            max_kv_pages: 48_000,
            guard_cfg: ThinkingGuardConfig::default(),
            dry_verify: false,
            cluster: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: Option<u64>,
    pub max_tokens: u32,
    pub thinking: bool,
    pub effort: u32,
    pub explicit_think_budget: Option<u32>,
    pub stop: Vec<String>,
    /// Enforce strict RFC 8259 JSON grammar via zero-crate GPU bitmask FSM.
    pub json_strict: bool,
}

impl SamplingParams {
    /// Normalizes OpenAI/Anthropic sampling parameters without ever rejecting valid clients with HTTP 400!
    pub fn normalized(
        temperature: f32,
        top_p: f32,
        top_k: i32,
        seed: Option<u64>,
        max_tokens: u32,
        thinking: bool,
        effort: Option<u32>,
        explicit_think_budget: Option<u32>,
        stop: Vec<String>,
        guard_cfg: &ThinkingGuardConfig,
    ) -> Self {
        let temp = if temperature.is_finite() { temperature.clamp(0.0, 2.0) } else { 0.0 };
        let tp = if top_p.is_finite() { top_p.clamp(0.01, 1.0) } else { 1.0 };
        let tk = top_k.clamp(0, 64);
        let mt = if max_tokens == 0 { 4096 } else { max_tokens.min(131_072) };
        let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).take(8).collect();
        Self {
            temperature: temp,
            top_p: tp,
            top_k: tk,
            seed,
            max_tokens: mt,
            thinking,
            effort: effort.unwrap_or(guard_cfg.default_effort).min(100),
            explicit_think_budget,
            stop,
            json_strict: false,
        }
    }
}

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_completed: AtomicU64,
    pub requests_aborted: AtomicU64,
    pub requests_backpressured: AtomicU64,
    pub tokens_generated: AtomicU64,
    pub guard_budget_triggers: AtomicU64,
    pub guard_loop_triggers: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_aborted: AtomicU64::new(0),
            requests_backpressured: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            guard_budget_triggers: AtomicU64::new(0),
            guard_loop_triggers: AtomicU64::new(0),
        }
    }
}

/// RAII Owned Slot Lease (`'static + Send`): guarantees O(1) KV page & slot release AFTER
/// GPU kernels finish, AND wakes queued DS-Bot waiters even on panic or abrupt TCP disconnect!
pub struct SlotLease {
    pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    pub slot_id: usize,
    pub prefix_match: PrefixMatch,
    pub guard: RequestThinkingGuard,
}

impl SlotLease {
    pub fn reserve(&self, total_tokens: usize) -> Result<(), &'static str> {
        let mut p = self.pool.lock().unwrap();
        p.reserve_tokens(self.slot_id, total_tokens)
    }

    pub fn commit_computed_prefix(&self, prompt_tokens: &[i32], computed_tokens: usize) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix(self.slot_id, prompt_tokens, computed_tokens)
    }

    pub fn commit_computed_prefix_ex(&self, prompt_tokens: &[i32], computed_tokens: usize, save_snap: bool) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix_ex(self.slot_id, prompt_tokens, computed_tokens, save_snap)
    }

    pub fn reattach_prefix_if_better(&mut self, prompt_tokens: &[i32], allow_bridge: bool) -> Result<Option<PrefixMatch>, &'static str> {
        let mut p = self.pool.lock().unwrap();
        let res = p.reattach_prefix_if_better(self.slot_id, prompt_tokens, self.prefix_match, allow_bridge)?;
        if let Some(new_pm) = res {
            self.prefix_match = new_pm;
        }
        Ok(res)
    }

    pub fn attach_fork_swa_snap(&self, fork_tokens: usize) -> Option<i32> {
        let mut p = self.pool.lock().unwrap();
        p.attach_fork_swa_snap(self.slot_id, fork_tokens)
    }

    pub fn snapshot_page_tables(&self) -> [Vec<i32>; NUM_KV_SOURCES] {
        let p = self.pool.lock().unwrap();
        [
            p.slot_page_table(self.slot_id, 0),
            p.slot_page_table(self.slot_id, 1),
            p.slot_page_table(self.slot_id, 2),
            p.slot_page_table(self.slot_id, 3),
        ]
    }

    pub fn slot_prefix_hashes(&self) -> Vec<u64> {
        let p = self.pool.lock().unwrap();
        p.slot_prefix_hashes(self.slot_id)
    }

    pub fn filter_committed_token(&mut self, tok: &mut i32, metrics: &ServerMetrics) -> GuardTrigger {
        let trig = self.guard.filter_token(tok);
        match trig {
            GuardTrigger::BudgetReached => {
                metrics.guard_budget_triggers.fetch_add(1, Ordering::Relaxed);
            }
            GuardTrigger::LoopDetected => {
                metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
            }
            GuardTrigger::None => {}
        }
        trig
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if let Ok(mut p) = self.pool.lock() {
            p.free_slot(self.slot_id);
        }
        self.slot_cv.notify_one();
    }
}

pub const MAX_MODEL_CONTEXT: usize = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_context: usize,
    },
    Overloaded(&'static str),
}

#[derive(Debug, Clone)]
pub struct ResidentStateRecord {
    pub state_id: String,
    pub tokens: Vec<i32>,
    pub prefix_hashes: Vec<u64>,
    pub swa_snap_id: Option<i32>,
    pub created_ts: u64,
}

pub struct BatchScheduler {
    pub cfg: ServerConfig,
    pub kv_pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    pub metrics: Arc<ServerMetrics>,
    pub states: Mutex<HashMap<String, ResidentStateRecord>>,
    state_seq: AtomicU64,
}

impl BatchScheduler {
    pub fn new(cfg: ServerConfig) -> Self {
        let pool = PagedKvPool::new(cfg.max_concurrency, cfg.max_kv_pages);
        Self {
            cfg,
            kv_pool: Arc::new(Mutex::new(pool)),
            slot_cv: Arc::new(Condvar::new()),
            metrics: Arc::new(ServerMetrics::default()),
            states: Mutex::new(HashMap::new()),
            state_seq: AtomicU64::new(1),
        }
    }

    fn next_state_id(&self) -> String {
        let seq = self.state_seq.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("st_wenfeng_{ts}_{seq}")
    }

    /// Pins an already-computed aligned prefix chain from `tokens` as a named resident state handle.
    pub fn register_state_from_prefix(
        &self,
        prefix_hashes: Vec<u64>,
        aligned_tokens: Vec<i32>,
    ) -> Result<(String, usize, Option<i32>), String> {
        if prefix_hashes.is_empty() || aligned_tokens.len() < PREFIX_BLOCK_TOKENS {
            return Err("state snapshot requires at least 128 tokens (1 prefix block)".into());
        }
        let swa_snap_id = {
            let mut p = self.kv_pool.lock().unwrap();
            if !p.pin_prefix_chain(&prefix_hashes) {
                return Err("failed to pin prefix chain in KV pool".into());
            }
            p.collect_prefix_chain_pages(&prefix_hashes).and_then(|(_, sid)| sid)
        };
        let n_toks = aligned_tokens.len();
        let id = self.next_state_id();
        let created_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut st = self.states.lock().unwrap();
        // Bound resident state handles (evict oldest if > 64)
        if st.len() >= 64 {
            if let Some(oldest_k) = st.iter().min_by_key(|(_, v)| v.created_ts).map(|(k, _)| k.clone()) {
                if let Some(old) = st.remove(&oldest_k) {
                    let mut p = self.kv_pool.lock().unwrap();
                    p.unpin_prefix_chain(&old.prefix_hashes);
                }
            }
        }
        st.insert(
            id.clone(),
            ResidentStateRecord {
                state_id: id.clone(),
                tokens: aligned_tokens,
                prefix_hashes,
                swa_snap_id,
                created_ts,
            },
        );
        Ok((id, n_toks, swa_snap_id))
    }

    /// `< 0.1 ms` O(blocks) zero-copy CoW fork of an existing resident state!
    pub fn fork_state(&self, src_state_id: &str) -> Result<(String, usize, f64), String> {
        let t0 = Instant::now();
        let rec = {
            let st = self.states.lock().unwrap();
            st.get(src_state_id)
                .cloned()
                .ok_or_else(|| format!("unknown state_id '{src_state_id}'"))?
        };
        let (new_id, n_toks, _) = self.register_state_from_prefix(rec.prefix_hashes, rec.tokens)?;
        Ok((new_id, n_toks, t0.elapsed().as_secs_f64() * 1e3))
    }

    pub fn get_state_tokens(&self, state_id: &str) -> Option<Vec<i32>> {
        let st = self.states.lock().unwrap();
        st.get(state_id).map(|r| r.tokens.clone())
    }

    pub fn get_state_export_info(
        &self,
        state_id: &str,
    ) -> Result<(Vec<i32>, [Vec<i32>; NUM_KV_SOURCES], i32), String> {
        let rec = {
            let st = self.states.lock().unwrap();
            st.get(state_id)
                .cloned()
                .ok_or_else(|| format!("unknown state_id '{state_id}'"))?
        };
        let p = self.kv_pool.lock().unwrap();
        let (pts, snap_opt) = p
            .collect_prefix_chain_pages(&rec.prefix_hashes)
            .ok_or_else(|| "state prefix blocks no longer resident in KV pool".to_string())?;
        let snap_id = snap_opt.ok_or_else(|| "state does not own an SWA-128 snapshot".to_string())?;
        Ok((rec.tokens, pts, snap_id))
    }

    pub fn alloc_import_state_pages(&self, n_blocks: usize) -> Result<([Vec<i32>; NUM_KV_SOURCES], i32), String> {
        let mut p = self.kv_pool.lock().unwrap();
        p.alloc_import_pages(n_blocks).map_err(|e| e.to_string())
    }

    pub fn abort_import_state_pages(&self, pts: &[Vec<i32>; NUM_KV_SOURCES], snap_id: i32) {
        let mut p = self.kv_pool.lock().unwrap();
        p.abort_import_pages(pts, snap_id);
    }

    /// Commits 4-node NVMe-loaded KV pages into `prefix_cache` (`share_to_prefix_cache` dual-write!) and registers a `state_id`.
    pub fn commit_imported_state(
        &self,
        tokens: Vec<i32>,
        pts: &[Vec<i32>; NUM_KV_SOURCES],
        snap_id: i32,
        pin_state: bool,
    ) -> Result<(String, usize), String> {
        let hashes = {
            let mut p = self.kv_pool.lock().unwrap();
            p.install_imported_prefix_chain(&tokens, pts, snap_id, pin_state)
        };
        let n_toks = hashes.len() * PREFIX_BLOCK_TOKENS;
        let aligned = tokens[..n_toks].to_vec();
        let id = self.next_state_id();
        let created_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        if pin_state {
            let mut st = self.states.lock().unwrap();
            st.insert(
                id.clone(),
                ResidentStateRecord {
                    state_id: id.clone(),
                    tokens: aligned,
                    prefix_hashes: hashes,
                    swa_snap_id: Some(snap_id),
                    created_ts,
                },
            );
        }
        Ok((id, n_toks))
    }

    /// Emergency Linux host RAM / Swap safety check before admitting a new concurrent agent.
    /// Prevents OOM-killer & swap thrashing on unified-memory GB10 nodes!
    pub fn check_host_mem_safe(&self) -> Result<(), &'static str> {
        let (avail_mib, swap_mib) = Self::host_mem_mib();
        // On Linux (avail_mib > 0), enforce emergency admission floor (2048 MiB) & Swap guard (512 MiB)
        if avail_mib > 0 && (avail_mib < 2048 || swap_mib > 512) {
            if let Ok(mut p) = self.kv_pool.lock() {
                p.evict_lru_unpinned(4096);
            }
            let (avail2, swap2) = Self::host_mem_mib();
            if avail2 > 0 && (avail2 < 2048 || swap2 > 512) {
                return Err("host memory/swap safety floor active (try again shortly)");
            }
        }
        Ok(())
    }

    pub fn acquire_slot(&self, params: &SamplingParams, prompt_tokens: &[i32]) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_ex(params, prompt_tokens, true)
    }

    pub fn acquire_slot_ex(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
    ) -> Result<SlotLease, AcquireError> {
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if prompt_tokens.len() > MAX_MODEL_CONTEXT {
            return Err(AcquireError::ContextLengthExceeded {
                prompt_tokens: prompt_tokens.len(),
                max_context: MAX_MODEL_CONTEXT,
            });
        }
        if let Err(e) = self.check_host_mem_safe() {
            self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
            return Err(AcquireError::Overloaded(e));
        }
        let q_secs: u64 = std::env::var("WENFENG_QUEUE_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(180);
        let deadline = Instant::now() + Duration::from_secs(q_secs);
        let (slot_id, prefix_match) = {
            let mut p = self.kv_pool.lock().unwrap();
            let sid = loop {
                if let Some(s) = p.alloc_slot() {
                    break s;
                }
                let now = Instant::now();
                if now >= deadline {
                    self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                    return Err(AcquireError::Overloaded("max_concurrency queue wait timeout"));
                }
                let (guard_p, _) = self.slot_cv.wait_timeout(p, deadline - now).unwrap();
                p = guard_p;
            };
            let res = if allow_prefix_cache {
                p.attach_prefix_and_reserve(sid, prompt_tokens)
            } else {
                p.reserve_uncached_slot(sid, prompt_tokens.len())
            };
            match res {
                Ok(pm) => (sid, pm),
                Err(e) => {
                    p.free_slot(sid);
                    self.slot_cv.notify_one();
                    self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                    return Err(AcquireError::Overloaded(e));
                }
            }
        };
        let guard = RequestThinkingGuard::new(
            params.thinking,
            params.max_tokens,
            params.effort,
            params.explicit_think_budget,
            &self.cfg.guard_cfg,
        );
        Ok(SlotLease {
            pool: Arc::clone(&self.kv_pool),
            slot_cv: Arc::clone(&self.slot_cv),
            slot_id,
            prefix_match,
            guard,
        })
    }

    /// Reads live Linux `/proc/meminfo` (`MemAvailable` MiB & `SwapUsed` MiB) for health/metrics.
    pub fn host_mem_mib() -> (u64, u64) {
        let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
            return (0, 0);
        };
        let mut avail_kb = 0u64;
        let mut swap_tot_kb = 0u64;
        let mut swap_free_kb = 0u64;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
                swap_tot_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("SwapFree:") {
                swap_free_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
        }
        (avail_kb / 1024, swap_tot_kb.saturating_sub(swap_free_kb) / 1024)
    }

    /// Generates a deterministic token stream in `dry_verify` mode to exercise every protocol,
    /// SSE chunking, `ThinkingGuard` budget/loop-breaker, KV page reservation, and TCP-abort path!
    pub fn dry_verify_step_token(step: u32, thinking: bool, prompt_contains_loop_test: bool) -> i32 {
        if prompt_contains_loop_test {
            // Emit repeating 16-token thinking cycle to verify ThinkingGuard 3x loop-breaker live!
            if step < 64 {
                return 1000 + (step as i32 % 16);
            }
            return if step == 64 { 106239 } else { TOKEN_EOS };
        }
        if !thinking {
            return match step {
                0 => 106239, // "Tokyo"
                _ => TOKEN_EOS,
            };
        }
        // Normal clean short response: 2 thinking tokens -> </think> -> "Tokyo" -> EOS
        match step {
            0 => 2000,
            1 => 2001,
            2 => TOKEN_THINK_END,
            3 => 106239, // "Tokyo"
            _ => TOKEN_EOS,
        }
    }
}
