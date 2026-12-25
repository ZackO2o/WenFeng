//! Continuous Batching Slot Scheduler, Concurrency Profile Switch (`8 | 16 | 176`),
//! `PagedKvPool` 1M-Context Allocator, `ThinkingGuard` Integration & Live Metrics.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{GuardTrigger, RequestThinkingGuard, ThinkingGuardConfig, TOKEN_EOS, TOKEN_THINK_END};
use wenfeng_model::plugins::{LoadedGlpBundle, LoadedLoraBundle, MAX_GLP_PROFILES, MAX_LORA_ADAPTERS};
use wenfeng_model::resident::{ImageSpanHash, PagedKvPool, PrecisionMode, PrefixMatch, NUM_KV_SOURCES, PREFIX_BLOCK_TOKENS};
use wenfeng_model::resident_engine::ClusterNodeConfig;

/// Per-request hot-plug LoRA + GLP binding & 1M Late-Layer SWA-Fork KV routing tag.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PluginBinding {
    pub lora_id: i32,
    pub lora_scale: f32,
    pub glp_id: i32,
    pub glp_alpha: f32,
    /// `0` when base stock OR all active plugins have `first_layer > 20` (0-copy 1M CSA2 KV sharing!).
    /// Non-zero when any active plugin modifies layers `<= 20` (strictly isolated CSA2 KV tree).
    pub kv_salt: u64,
    /// Endpoint-specific SWA-128 snapshot tag (`0` = base stock).
    pub swa_tag: i32,
}

impl PluginBinding {
    #[inline]
    pub fn has_active(&self) -> bool {
        self.lora_id > 0 || self.glp_id > 0
    }

    #[inline]
    pub fn spec_alias_salt(&self) -> u64 {
        if !self.has_active() {
            0
        } else {
            (((self.lora_id as u64) & 0xFF) << 8) | ((self.glp_id as u64) & 0xFF)
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraMeta {
    pub id: i32,
    pub generation: u64,
    pub name: String,
    pub path: String,
    pub rank: i32,
    pub alpha: f32,
    pub default_scale: f32,
    pub first_layer: i32,
    pub last_layer: i32,
    pub late_layer_swa_fork: bool,
    pub gpu_bytes: usize,
    pub target_count: usize,
}

#[derive(Debug, Clone)]
pub struct GlpMeta {
    pub id: i32,
    pub generation: u64,
    pub name: String,
    pub path: String,
    pub version: u32,
    pub default_alpha: f32,
    pub relu_mode: bool,
    pub first_layer: i32,
    pub last_layer: i32,
    pub late_layer_swa_fork: bool,
    pub gpu_bytes: usize,
    pub layer_count: usize,
}

/// Thread-safe registry of hot-loaded PEFT LoRA adapters (slots `1..7`) and GLP v1-v4 profiles (`1..7`),
/// resolving dynamic model aliases (`-ultra`, `-uncensored`, `-ultra-uncensored`, `+lora:..+glp:..`).
#[derive(Debug, Default)]
pub struct PluginRegistry {
    loras: [Option<LoraMeta>; MAX_LORA_ADAPTERS],
    glps: [Option<GlpMeta>; MAX_GLP_PROFILES],
    next_gen: u64,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc_lora_slot(&self, name: &str) -> Result<i32, String> {
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Ok(slot as i32);
                }
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if self.loras[slot].is_none() {
                return Ok(slot as i32);
            }
        }
        Err(format!("maximum {} hot-loaded LoRA adapters reached; unload one first", MAX_LORA_ADAPTERS - 1))
    }

    pub fn register_lora(&mut self, id: i32, bundle: &LoadedLoraBundle) -> LoraMeta {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let meta = LoraMeta {
            id,
            generation: self.next_gen,
            name: bundle.name.clone(),
            path: bundle.path.clone(),
            rank: bundle.rank,
            alpha: bundle.alpha,
            default_scale: 1.0,
            first_layer: bundle.first_layer,
            last_layer: bundle.last_layer,
            late_layer_swa_fork: bundle.supports_late_layer_swa_fork(),
            gpu_bytes: bundle.total_bytes(),
            target_count: bundle.targets.len(),
        };
        if id > 0 && (id as usize) < MAX_LORA_ADAPTERS {
            self.loras[id as usize] = Some(meta.clone());
        }
        meta
    }

    pub fn lookup_lora(&self, name_or_id: &str) -> Option<LoraMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_LORA_ADAPTERS {
                return self.loras[id].clone();
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return Some(m.clone());
                }
            }
        }
        None
    }

    pub fn remove_lora(&mut self, name_or_id: &str) -> Option<LoraMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_LORA_ADAPTERS {
                return self.loras[id].take();
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return self.loras[slot].take();
                }
            }
        }
        None
    }

    pub fn alloc_glp_slot(&self, name: &str) -> Result<i32, String> {
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Ok(slot as i32);
                }
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if self.glps[slot].is_none() {
                return Ok(slot as i32);
            }
        }
        Err(format!("maximum {} hot-loaded GLP profiles reached; unload one first", MAX_GLP_PROFILES - 1))
    }

    pub fn register_glp(&mut self, id: i32, bundle: &LoadedGlpBundle, default_alpha: f32) -> GlpMeta {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let meta = GlpMeta {
            id,
            generation: self.next_gen,
            name: bundle.name.clone(),
            path: bundle.path.clone(),
            version: bundle.version,
            default_alpha,
            relu_mode: bundle.relu_mode,
            first_layer: bundle.first_layer,
            last_layer: bundle.last_layer,
            late_layer_swa_fork: bundle.first_layer > 20,
            gpu_bytes: bundle.total_bytes(),
            layer_count: bundle.layers.len(),
        };
        if id > 0 && (id as usize) < MAX_GLP_PROFILES {
            self.glps[id as usize] = Some(meta.clone());
        }
        meta
    }

    pub fn lookup_glp(&self, name_or_id: &str) -> Option<GlpMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_GLP_PROFILES {
                return self.glps[id].clone();
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return Some(m.clone());
                }
            }
        }
        None
    }

    pub fn remove_glp(&mut self, name_or_id: &str) -> Option<GlpMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_GLP_PROFILES {
                return self.glps[id].take();
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return self.glps[slot].take();
                }
            }
        }
        None
    }

    pub fn list_loras(&self) -> Vec<LoraMeta> {
        self.loras.iter().flatten().cloned().collect()
    }

    pub fn list_glps(&self) -> Vec<GlpMeta> {
        self.glps.iter().flatten().cloned().collect()
    }

    fn find_lora(&self, name: &str) -> Option<&LoraMeta> {
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Some(m);
                }
            }
        }
        None
    }

    fn first_lora(&self) -> Option<&LoraMeta> {
        (1..MAX_LORA_ADAPTERS).find_map(|s| self.loras[s].as_ref())
    }

    fn find_glp(&self, name: &str) -> Option<&GlpMeta> {
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Some(m);
                }
            }
        }
        None
    }

    fn first_glp(&self) -> Option<&GlpMeta> {
        (1..MAX_GLP_PROFILES).find_map(|s| self.glps[s].as_ref())
    }

    fn make_binding(&self, lora: Option<(&LoraMeta, f32)>, glp: Option<(&GlpMeta, f32)>) -> PluginBinding {
        let (lora_id, lora_gen, lora_scale, lora_late) = match lora {
            Some((m, sc)) => (m.id, m.generation, sc, m.late_layer_swa_fork),
            None => (0, 0, 0.0, true),
        };
        let (glp_id, glp_gen, glp_alpha, glp_late) = match glp {
            Some((m, al)) => (m.id, m.generation, al, m.late_layer_swa_fork),
            None => (0, 0, 0.0, true),
        };
        if lora_id == 0 && glp_id == 0 {
            return PluginBinding::default();
        }
        let sc_q = ((lora_scale * 100.0).round() as i32).clamp(-999, 999) as u64 & 0x3FF;
        let al_q = ((glp_alpha * 100.0).round() as i32).clamp(-999, 999) as u64 & 0x3FF;
        // Include monotonic weight generations so slot reuse after unload/reload NEVER collides with stale KV/SWA!
        let mut h = 0x517C_C1B7_2722_0A95u64
            ^ ((lora_id as u64 & 0xF) | ((glp_id as u64 & 0xF) << 4) | (sc_q << 8) | (al_q << 18));
        h = (h ^ lora_gen.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(27);
        h = (h ^ glp_gen.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let swa_tag = ((h as i32) & 0x7FFF_FFFF).max(1);
        let late_safe = lora_late && glp_late;
        let kv_salt = if late_safe { 0u64 } else { h.max(1) };
        PluginBinding {
            lora_id,
            lora_scale,
            glp_id,
            glp_alpha,
            kv_salt,
            swa_tag,
        }
    }

    fn base_matches(prefix: &str, configured: &str) -> bool {
        let req = prefix.trim();
        if req.is_empty()
            || req.eq_ignore_ascii_case(configured)
            || req.eq_ignore_ascii_case("default")
            || req.eq_ignore_ascii_case("wenfeng")
            || req.eq_ignore_ascii_case("stock")
        {
            return true;
        }
        let req_base = req.rsplit('/').next().unwrap_or(req);
        let cfg_base = configured.rsplit('/').next().unwrap_or(configured);
        req_base.eq_ignore_ascii_case(cfg_base)
    }

    /// Resolves a requested OpenAI/Anthropic `model` string into `(canonical_model, PluginBinding)`.
    /// Supports:
    /// - `<base>` / `default` / `wenfeng` -> pure lossless stock (`PluginBinding::default()`)
    /// - `<base>-ultra` / `<base>-uncensored` / `<base>-ultra-uncensored` (4-in-1 aliases!)
    /// - `<base>-<lora_name>` / `<base>-<glp_name>`
    /// - `<base>+lora:<name>[@scale]+glp:<name>[@alpha]` (arbitrary live plugin composition!)
    pub fn resolve_model(&self, requested: &str, configured: &str) -> Option<(String, PluginBinding)> {
        let req = requested.trim();
        if Self::base_matches(req, configured) {
            return Some((configured.to_string(), PluginBinding::default()));
        }

        // 1. Explicit `+lora:<name>[@scale]` / `+glp:<name>[@alpha]` composition syntax
        if let Some((base_part, rest)) = req.split_once('+') {
            if !Self::base_matches(base_part, configured) {
                return None;
            }
            let mut sel_lora: Option<(&LoraMeta, f32)> = None;
            let mut sel_glp: Option<(&GlpMeta, f32)> = None;
            for seg in rest.split('+') {
                let seg = seg.trim();
                if let Some(spec) = seg.strip_prefix("lora:") {
                    let (nm, sc) = if let Some((n, s)) = spec.split_once('@') {
                        let parsed = s.trim().parse::<f32>().ok()?;
                        if !parsed.is_finite() {
                            return None;
                        }
                        (n.trim(), parsed.clamp(-4.0, 4.0))
                    } else {
                        (spec.trim(), 1.0f32)
                    };
                    let meta = self.find_lora(nm)?;
                    sel_lora = Some((meta, sc));
                } else if let Some(spec) = seg.strip_prefix("glp:") {
                    let (nm, al) = if let Some((n, s)) = spec.split_once('@') {
                        let m = self.find_glp(n.trim())?;
                        let parsed = s.trim().parse::<f32>().ok()?;
                        if !parsed.is_finite() {
                            return None;
                        }
                        (m, parsed.clamp(-4.0, 4.0))
                    } else {
                        let m = self.find_glp(spec.trim())?;
                        (m, m.default_alpha)
                    };
                    sel_glp = Some((nm, al));
                } else {
                    return None;
                }
            }
            return Some((req.to_string(), self.make_binding(sel_lora, sel_glp)));
        }

        // 2. Suffix aliases: `<base>-ultra-uncensored`, `<base>-ultra`, `<base>-uncensored`, `<base>-<plugin_name>`
        let req_base = req.rsplit('/').next().unwrap_or(req);
        let cfg_base = configured.rsplit('/').next().unwrap_or(configured);
        let suffix = if req_base.len() > cfg_base.len()
            && req_base.as_bytes()[..cfg_base.len()].eq_ignore_ascii_case(cfg_base.as_bytes())
            && req_base.as_bytes()[cfg_base.len()] == b'-'
        {
            &req_base[cfg_base.len() + 1..]
        } else {
            req_base
        };

        if suffix.eq_ignore_ascii_case("ultra-uncensored") {
            let l = self.find_lora("ultra").or_else(|| self.first_lora())?;
            let g = self.find_glp("uncensored").or_else(|| self.first_glp())?;
            return Some((format!("{configured}-ultra-uncensored"), self.make_binding(Some((l, l.default_scale)), Some((g, g.default_alpha)))));
        }
        if suffix.eq_ignore_ascii_case("ultra") {
            let l = self.find_lora("ultra").or_else(|| self.first_lora())?;
            return Some((format!("{configured}-ultra"), self.make_binding(Some((l, l.default_scale)), None)));
        }
        if suffix.eq_ignore_ascii_case("uncensored") {
            let g = self.find_glp("uncensored").or_else(|| self.first_glp())?;
            return Some((format!("{configured}-uncensored"), self.make_binding(None, Some((g, g.default_alpha)))));
        }
        if let Some(l) = self.find_lora(suffix) {
            return Some((format!("{configured}-{}", l.name), self.make_binding(Some((l, l.default_scale)), None)));
        }
        if let Some(g) = self.find_glp(suffix) {
            return Some((format!("{configured}-{}", g.name), self.make_binding(None, Some((g, g.default_alpha)))));
        }
        None
    }

    pub fn active_model_ids(&self, configured: &str) -> Vec<String> {
        let mut out = vec![configured.to_string()];
        let loras = self.list_loras();
        let glps = self.list_glps();
        for l in &loras {
            let alias = format!("{configured}-{}", l.name);
            if !out.contains(&alias) {
                out.push(alias);
            }
        }
        for g in &glps {
            let alias = format!("{configured}-{}", g.name);
            if !out.contains(&alias) {
                out.push(alias);
            }
        }
        if !loras.is_empty() && !glps.is_empty() {
            let combo = format!("{configured}-ultra-uncensored");
            if !out.contains(&combo) {
                out.push(combo);
            }
        }
        out
    }
}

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
            bind_addr: "127.0.0.1:8199".into(),
            model_name: "DeepSeek-V4.1-Flash".into(),
            model_dir: "/data/models/DeepSeek-V4.1-Flash-1214".into(),
            mode: PrecisionMode::Lossless,
            max_concurrency: 32,
            max_kv_pages: 131_072,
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
    /// Optional compiled root-object JSON Schema constraints enforced directly on GPU.
    pub json_schema: Option<Arc<crate::grammar::JsonSchemaSpec>>,
    /// True when the request binds external tools (activates Syntax-Exact DSML/JSON GLP Auto-Shield).
    pub has_tools: bool,
    /// Standard `ignore_eos`: continue generating until `max_tokens` even on EOS.
    pub ignore_eos: bool,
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
            json_schema: None,
            has_tools: false,
            ignore_eos: false,
        }
    }
}

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_completed: AtomicU64,
    pub requests_aborted: AtomicU64,
    pub requests_backpressured: AtomicU64,
    pub waiting_requests: AtomicU64,
    pub tokens_generated: AtomicU64,
    pub guard_budget_triggers: AtomicU64,
    pub guard_loop_triggers: AtomicU64,
    pub watchdog_tripped: AtomicBool,
    pub watchdog_total_trips: AtomicU64,
    pub active_prefills: AtomicUsize,
    pub mem_reclaim_requested: AtomicBool,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_aborted: AtomicU64::new(0),
            requests_backpressured: AtomicU64::new(0),
            waiting_requests: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            guard_budget_triggers: AtomicU64::new(0),
            guard_loop_triggers: AtomicU64::new(0),
            watchdog_tripped: AtomicBool::new(false),
            watchdog_total_trips: AtomicU64::new(0),
            active_prefills: AtomicUsize::new(0),
            mem_reclaim_requested: AtomicBool::new(false),
        }
    }
}

struct WaitingGuard<'a>(&'a AtomicU64);
impl<'a> WaitingGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}
impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct GpuTelemetry {
    pub gpu_name: String,
    pub gpu_temp_c: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
}

impl Default for GpuTelemetry {
    fn default() -> Self {
        Self {
            gpu_name: "unknown".to_string(),
            gpu_temp_c: None,
            gpu_clock_mhz: None,
        }
    }
}

pub fn probe_gpu_telemetry_once() -> GpuTelemetry {
    let mut out = GpuTelemetry::default();
    if let Ok(o) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,temperature.gpu,clocks.gr", "--format=csv,noheader,nounits"])
        .output()
    {
        if o.status.success() {
            let s = String::from_utf8_lossy(&o.stdout);
            if let Some(first) = s.lines().next() {
                let parts: Vec<&str> = first.split(',').map(|x| x.trim()).collect();
                if !parts.is_empty() && !parts[0].is_empty() {
                    out.gpu_name = parts[0].to_string();
                }
                if parts.len() >= 2 {
                    if let Ok(t) = parts[1].parse::<f32>() {
                        if t.is_finite() {
                            out.gpu_temp_c = Some(t);
                        }
                    }
                }
                if parts.len() >= 3 {
                    if let Ok(c) = parts[2].parse::<u32>() {
                        out.gpu_clock_mhz = Some(c);
                    }
                }
            }
        }
    }
    if out.gpu_temp_c.is_none() {
        // Fallback: read Linux thermal_zone sysfs (non-blocking, zero external deps)
        if let Ok(rd) = std::fs::read_dir("/sys/class/thermal") {
            let mut fallback: Option<f32> = None;
            for ent in rd.flatten() {
                let p = ent.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !name.starts_with("thermal_zone") {
                    continue;
                }
                let ztype = std::fs::read_to_string(p.join("type")).unwrap_or_default();
                let temp_mc = std::fs::read_to_string(p.join("temp"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok());
                if let Some(mc) = temp_mc {
                    let c = if mc > 1000.0 { mc / 1000.0 } else { mc };
                    if ztype.trim().eq_ignore_ascii_case("TGPU") {
                        out.gpu_temp_c = Some(c);
                        break;
                    }
                    if fallback.is_none() && c > 0.0 && c < 130.0 {
                        fallback = Some(c);
                    }
                }
            }
            if out.gpu_temp_c.is_none() {
                out.gpu_temp_c = fallback;
            }
        }
    }
    out
}

/// RAII Owned Slot Lease (`'static + Send`): guarantees O(1) KV page & slot release AFTER
/// GPU kernels finish, AND wakes queued waiters even on panic or abrupt TCP disconnect!
pub struct SlotLease {
    pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    pub slot_id: usize,
    pub prefix_match: PrefixMatch,
    pub guard: RequestThinkingGuard,
    pub plugin: PluginBinding,
    image_spans: Vec<ImageSpanHash>,
}

impl SlotLease {
    #[inline]
    pub fn image_spans(&self) -> &[ImageSpanHash] {
        &self.image_spans
    }

    pub fn reserve(&self, total_tokens: usize) -> Result<(), &'static str> {
        let mut p = self.pool.lock().unwrap();
        p.reserve_tokens(self.slot_id, total_tokens)
    }

    pub fn commit_computed_prefix(&self, prompt_tokens: &[i32], computed_tokens: usize) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            computed_tokens,
            true,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn commit_computed_prefix_ex(&self, prompt_tokens: &[i32], computed_tokens: usize, save_snap: bool) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            computed_tokens,
            save_snap,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn commit_short_prefix(&self, prompt_tokens: &[i32]) -> Option<(i32, [(i32, i32); 5], usize)> {
        let mut p = self.pool.lock().unwrap();
        p.commit_short_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    /// Quarantines and purges any prefix/tail blocks pinned by this slot after a numerical fault.
    pub fn taint_and_purge_prefixes(&self) -> usize {
        let mut p = self.pool.lock().unwrap();
        p.taint_and_purge_slot_prefixes(self.slot_id)
    }

    pub fn commit_tail_prefix(&self, computed_prefix: &[i32]) -> Option<(i32, [(i32, i32); 5], usize)> {
        let mut p = self.pool.lock().unwrap();
        p.commit_tail_prefix_tagged_mm(
            self.slot_id,
            computed_prefix,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn reattach_prefix_if_better(&mut self, prompt_tokens: &[i32], allow_bridge: bool) -> Result<Option<PrefixMatch>, &'static str> {
        let mut p = self.pool.lock().unwrap();
        let res = p.reattach_prefix_if_better_tagged_mm(
            self.slot_id,
            prompt_tokens,
            self.prefix_match,
            allow_bridge,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )?;
        if let Some(new_pm) = res {
            self.prefix_match = new_pm;
        }
        Ok(res)
    }

    pub fn attach_fork_swa_snap(&self, fork_tokens: usize) -> Option<i32> {
        let mut p = self.pool.lock().unwrap();
        p.attach_fork_swa_snap_tagged(self.slot_id, fork_tokens, self.plugin.swa_tag)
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
        self.slot_cv.notify_all();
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

/// RAII lease that keeps physical KV pages and `swa_snap_id` pinned across an async `StateSave`.
pub struct StateExportLease {
    kv_pool: Arc<Mutex<PagedKvPool>>,
    pub tokens: Vec<i32>,
    pub page_tables: [Vec<i32>; NUM_KV_SOURCES],
    pub snap_id: i32,
    prefix_hashes: Vec<u64>,
}

impl Drop for StateExportLease {
    fn drop(&mut self) {
        if !self.prefix_hashes.is_empty() {
            if let Ok(mut p) = self.kv_pool.lock() {
                p.unpin_prefix_chain(&self.prefix_hashes);
            }
        }
    }
}

pub struct BatchScheduler {
    pub cfg: ServerConfig,
    pub kv_pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    pub metrics: Arc<ServerMetrics>,
    pub states: Mutex<HashMap<String, ResidentStateRecord>>,
    state_seq: AtomicU64,
    baseline_swap_mib: AtomicU64,
    mem_guard_last_log_s: AtomicU64,
}

#[cfg(target_os = "linux")]
#[inline]
pub fn trim_host_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::os::raw::c_int;
    }
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn trim_host_heap() {}

impl BatchScheduler {
    pub fn new(cfg: ServerConfig) -> Self {
        let pool = PagedKvPool::new(cfg.max_concurrency, cfg.max_kv_pages);
        let (_, init_swap) = Self::host_mem_mib();
        Self {
            cfg,
            kv_pool: Arc::new(Mutex::new(pool)),
            slot_cv: Arc::new(Condvar::new()),
            metrics: Arc::new(ServerMetrics::default()),
            states: Mutex::new(HashMap::new()),
            state_seq: AtomicU64::new(1),
            baseline_swap_mib: AtomicU64::new(init_swap),
            mem_guard_last_log_s: AtomicU64::new(0),
        }
    }

    /// Captures post-boot OS swap baseline after model weights finish loading and trims glibc arenas
    /// back to the OS so pre-existing desktop/boot swap never triggers false-positive HTTP 429s.
    pub fn record_post_boot_mem_baseline(&self) {
        trim_host_heap();
        let (avail, swap) = Self::host_mem_mib();
        self.baseline_swap_mib.store(swap, Ordering::Relaxed);
        if avail > 0 {
            eprintln!(
                "[WenFeng MemGuard] Post-boot baseline: MemAvailable={} MiB, SwapUsed={} MiB (floor={} MiB, max_swap_growth=+{} MiB)",
                avail,
                swap,
                Self::mem_min_avail_mib(),
                Self::mem_max_swap_growth_mib(),
            );
        }
    }

    fn mem_min_avail_mib() -> u64 {
        std::env::var("WENFENG_MIN_AVAIL_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(768)
    }

    fn mem_max_swap_growth_mib() -> u64 {
        std::env::var("WENFENG_MAX_SWAP_GROWTH_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1024)
    }

    #[inline]
    fn mem_pressure_exceeded(
        avail_mib: u64,
        swap_mib: u64,
        baseline_swap_mib: u64,
        active_slots: usize,
        min_avail_mib: u64,
        max_swap_growth_mib: u64,
    ) -> bool {
        if avail_mib == 0 {
            return false;
        }
        // When idle (active_slots == 0), cap floor at 512 MiB so a single request is only rejected
        // on imminent Linux OOM (GPU weights & KV pool are already 100% pre-allocated at boot!).
        let eff_min_avail = if min_avail_mib == 0 {
            0
        } else if active_slots == 0 {
            min_avail_mib.min(512)
        } else {
            min_avail_mib
        };
        let low_avail = eff_min_avail > 0 && avail_mib < eff_min_avail;
        let swap_growth_bad = max_swap_growth_mib > 0
            && swap_mib > baseline_swap_mib.saturating_add(max_swap_growth_mib);
        low_avail || swap_growth_bad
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

    /// Atomically reads export page tables and acquires a physical KV pin lease for async `StateSave`.
    pub fn get_state_export_lease(&self, state_id: &str) -> Result<StateExportLease, String> {
        let rec = {
            let st = self.states.lock().unwrap();
            st.get(state_id)
                .cloned()
                .ok_or_else(|| format!("unknown state_id '{state_id}'"))?
        };
        let mut p = self.kv_pool.lock().unwrap();
        let (pts, snap_opt) = p
            .collect_prefix_chain_pages(&rec.prefix_hashes)
            .ok_or_else(|| "state prefix blocks no longer resident in KV pool".to_string())?;
        let snap_id = snap_opt.ok_or_else(|| "state does not own an SWA-128 snapshot".to_string())?;
        if !p.pin_prefix_chain(&rec.prefix_hashes) {
            return Err("failed to pin state prefix blocks for export".to_string());
        }
        Ok(StateExportLease {
            kv_pool: Arc::clone(&self.kv_pool),
            tokens: rec.tokens,
            page_tables: pts,
            snap_id,
            prefix_hashes: rec.prefix_hashes,
        })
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
            // Enforce the same 64-handle cap as register_state_from_prefix so repeated /v1/state/load cannot exhaust KV!
            while st.len() >= 64 {
                if let Some(oldest_k) = st.iter().min_by_key(|(_, v)| v.created_ts).map(|(k, _)| k.clone()) {
                    if let Some(old) = st.remove(&oldest_k) {
                        let mut p = self.kv_pool.lock().unwrap();
                        p.unpin_prefix_chain(&old.prefix_hashes);
                    }
                } else {
                    break;
                }
            }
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

    /// Unpins and removes a resident state handle so its KV blocks return to LRU eviction.
    pub fn unload_state(&self, state_id: &str) -> Result<usize, String> {
        let removed = {
            let mut st = self.states.lock().unwrap();
            st.remove(state_id)
                .ok_or_else(|| format!("unknown state_id '{state_id}'"))?
        };
        let n_toks = removed.tokens.len();
        let mut p = self.kv_pool.lock().unwrap();
        p.unpin_prefix_chain(&removed.prefix_hashes);
        Ok(n_toks)
    }

    /// Emergency Linux host RAM / Swap safety check before admitting a new concurrent agent.
    /// Uses configurable `WENFENG_MIN_AVAIL_MIB` (default 768 MiB; <=512 MiB when idle) and
    /// relative swap growth `WENFENG_MAX_SWAP_GROWTH_MIB` (default +1024 MiB over post-boot baseline),
    /// calling `malloc_trim(0)` first so stale glibc arenas or pre-existing OS swap never cause 429 loops.
    pub fn check_host_mem_safe(&self) -> Result<(), &'static str> {
        let min_avail = Self::mem_min_avail_mib();
        let max_swap_growth = Self::mem_max_swap_growth_mib();
        let base_swap = self.baseline_swap_mib.load(Ordering::Relaxed);
        let active = self.kv_pool.lock().map(|p| p.active_slots()).unwrap_or(0);
        let (avail_mib, swap_mib) = Self::host_mem_mib();
        if Self::mem_pressure_exceeded(avail_mib, swap_mib, base_swap, active, min_avail, max_swap_growth) {
            crate::vision::clear_prep_image_cache();
            trim_host_heap();
            if let Ok(mut p) = self.kv_pool.lock() {
                p.evict_lru_unpinned(8192);
            }
            // Signal GPU coordinator to unmap unused VMM physical KV slabs & trim GPU scratch across all 4 ranks.
            self.metrics.mem_reclaim_requested.store(true, Ordering::Release);
            let (avail2, swap2) = Self::host_mem_mib();
            if Self::mem_pressure_exceeded(avail2, swap2, base_swap, active, min_avail, max_swap_growth) {
                let now_s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let prev = self.mem_guard_last_log_s.load(Ordering::Relaxed);
                if now_s >= prev.saturating_add(10)
                    && self.mem_guard_last_log_s.compare_exchange(prev, now_s, Ordering::Relaxed, Ordering::Relaxed).is_ok()
                {
                    eprintln!(
                        "[WenFeng MemGuard] 429 backpressure: avail={avail2} MiB (floor={min_avail} MiB, active={active}), swap={swap2} MiB (baseline={base_swap} + max_growth={max_swap_growth} MiB)"
                    );
                }
                return Err("host memory/swap safety floor active (try again shortly)");
            }
        }
        Ok(())
    }

    pub fn acquire_slot(&self, params: &SamplingParams, prompt_tokens: &[i32]) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged(params, prompt_tokens, true, PluginBinding::default())
    }

    pub fn acquire_slot_ex(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
    ) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged(params, prompt_tokens, allow_prefix_cache, PluginBinding::default())
    }

    pub fn acquire_slot_tagged(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
        plugin: PluginBinding,
    ) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged_mm(params, prompt_tokens, allow_prefix_cache, plugin, Vec::new())
    }

    pub fn acquire_slot_tagged_mm(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
        plugin: PluginBinding,
        image_spans: Vec<ImageSpanHash>,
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
            let mut wait_guard: Option<WaitingGuard<'_>> = None;
            loop {
                if let Some(sid) = p.alloc_slot() {
                    let res = if allow_prefix_cache {
                        p.attach_prefix_and_reserve_tagged_mm(
                            sid,
                            prompt_tokens,
                            plugin.kv_salt,
                            plugin.swa_tag,
                            &image_spans,
                        )
                    } else {
                        p.reserve_uncached_slot(sid, prompt_tokens.len())
                    };
                    match res {
                        Ok(pm) => break (sid, pm),
                        Err(e) => {
                            // Release slot and wait on `slot_cv` if KV pages are temporarily full
                            // (e.g., 7x1M cold sessions filling 6.71M pages while < max_concurrency slots active!)
                            p.free_slot(sid);
                            let now = Instant::now();
                            // If no other slots are active, waiting cannot free any more pages -> fail fast!
                            if p.active_slots() == 0 || now >= deadline {
                                self.slot_cv.notify_all();
                                self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                                return Err(AcquireError::Overloaded(e));
                            }
                            if wait_guard.is_none() {
                                wait_guard = Some(WaitingGuard::enter(&self.metrics.waiting_requests));
                            }
                            let wait_for = (deadline - now).min(Duration::from_millis(250));
                            let (guard_p, _) = self.slot_cv.wait_timeout(p, wait_for).unwrap();
                            p = guard_p;
                            continue;
                        }
                    }
                }
                let now = Instant::now();
                if now >= deadline {
                    self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                    return Err(AcquireError::Overloaded("max_concurrency queue wait timeout"));
                }
                if wait_guard.is_none() {
                    wait_guard = Some(WaitingGuard::enter(&self.metrics.waiting_requests));
                }
                let (guard_p, _) = self.slot_cv.wait_timeout(p, deadline - now).unwrap();
                p = guard_p;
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
            plugin,
            image_spans,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_full_smooth_wait_queue_zero_429() {
        // 4 concurrency slots, 30 KV pages total.
        // Slot 0 consumes 20 pages (400 tokens -> 4+4+4+8 = 20 pages), leaving only 10 pages free.
        // Request 2 also needs 20 pages -> 3 concurrency slots are still free, but KV pages are temporarily full!
        // Instead of instant HTTP 429, Request 2 MUST block smoothly on `slot_cv` and succeed
        // immediately once Slot 0 drops after 60 ms.
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 30;
        let sched = Arc::new(BatchScheduler::new(cfg));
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
        let prompt_a: Vec<i32> = (1..=400).collect(); // 20 pages total
        let prompt_b: Vec<i32> = (1001..=1400).collect(); // disjoint, also needs 20 pages

        let lease1 = sched
            .acquire_slot_tagged(&params, &prompt_a, false, PluginBinding::default())
            .expect("first slot should acquire 20/30 KV pages");
        assert_eq!(sched.metrics.requests_backpressured.load(Ordering::Relaxed), 0);

        let sched_bg = Arc::clone(&sched);
        let params_bg = params.clone();
        let t0 = Instant::now();
        let handle = std::thread::spawn(move || {
            sched_bg.acquire_slot_tagged(&params_bg, &prompt_b, false, PluginBinding::default())
        });

        // Wait briefly so Request 2 enters the KV-full `slot_cv` wait queue, then release Slot 0.
        std::thread::sleep(Duration::from_millis(60));
        drop(lease1);

        let lease2 = handle
            .join()
            .expect("worker thread must not panic")
            .expect("second slot must smoothly wake and succeed with zero 429");
        assert!(t0.elapsed() >= Duration::from_millis(45), "must have waited for Slot 0 release");
        assert_eq!(sched.metrics.requests_backpressured.load(Ordering::Relaxed), 0);
        assert_eq!(sched.metrics.waiting_requests.load(Ordering::Relaxed), 0);
        drop(lease2);
    }

    #[test]
    fn test_scheduler_vision_lease_commit_reattach_and_isolation() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 1024;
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
        let mut prompt: Vec<i32> = (100..228).collect();
        prompt.extend(std::iter::repeat(129_264i32).take(184));
        prompt.extend(500..596); // 408 tokens -> prefix_target = 384

        let span_a = vec![ImageSpanHash {
            start_tok: 128,
            n_tok: 184,
            content_hash: [0x11, 0x22],
        }];
        let span_b = vec![ImageSpanHash {
            start_tok: 128,
            n_tok: 184,
            content_hash: [0x33, 0x44],
        }];

        // Cold burst: lease_a and lease_a2 arrive together before commit
        let lease_a = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_a.clone())
            .unwrap();
        let mut lease_a2 = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_a.clone())
            .unwrap();
        let mut lease_b = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_b)
            .unwrap();
        assert_eq!(lease_a.prefix_match.matched_tokens, 0);
        assert_eq!(lease_a2.prefix_match.matched_tokens, 0);
        assert_eq!(lease_b.prefix_match.matched_tokens, 0);

        let (snap_a, _) = lease_a.commit_computed_prefix(&prompt, 384);
        assert!(snap_a.is_some());

        // Same-image cold-burst peer upgrades via reattach; different-image peer MUST NOT!
        let up_a2 = lease_a2.reattach_prefix_if_better(&prompt, false).unwrap();
        assert_eq!(up_a2.unwrap().matched_tokens, 384);
        assert_eq!(lease_a2.prefix_match.swa_snap_id, snap_a);
        assert!(lease_b.reattach_prefix_if_better(&prompt, false).unwrap().is_none());

        drop(lease_a);
        drop(lease_a2);
        drop(lease_b);
    }

    #[test]
    fn test_mem_guard_prevents_false_429_on_low_ram_and_preexisting_swap() {
        // Downstream report: 1344 MiB MemAvailable + pre-existing 600 MiB OS swap MUST NOT trigger 429!
        assert!(!BatchScheduler::mem_pressure_exceeded(1344, 600, 600, 0, 768, 1024));
        assert!(!BatchScheduler::mem_pressure_exceeded(1344, 600, 600, 4, 768, 1024));
        // Idle server (active=0) allows requests down to 512 MiB; busy server enforces configured 768 MiB floor.
        assert!(!BatchScheduler::mem_pressure_exceeded(600, 600, 600, 0, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(600, 600, 600, 2, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(400, 600, 600, 0, 768, 1024));
        // Only swap GROWTH > +1024 MiB over post-boot baseline triggers swap guard!
        assert!(!BatchScheduler::mem_pressure_exceeded(4096, 1600, 600, 1, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(4096, 1700, 600, 1, 768, 1024));
        // Explicit 0 disables guards cleanly.
        assert!(!BatchScheduler::mem_pressure_exceeded(256, 8000, 0, 8, 0, 0));
    }
}
