//! `wenfeng-serve`: Zero-Dependency Production HTTP/1.1 + SSE Inference Server
//! Supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/responses`),
//! Anthropic (`/v1/messages`), `/health`, and Prometheus `/metrics` with built-in `ThinkingGuard`,
//! 0-ULP GPU Prefix KV Caching, Fair Condvar FIFO Queue, and instant TCP-abort KV slot reclamation.

pub mod context_intel;
pub mod gpu_worker;
pub mod grammar;
pub mod img_decode;
pub mod json;
pub mod scheduler;
pub mod swarm_ctrl;
pub mod tokenizer;
pub mod tool_stream;
pub mod vision;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{TOKEN_EOS, TOKEN_THINK_END};
use wenfeng_model::plugins::{load_glp_safetensors, load_peft_lora_dir_with_clamp};
use wenfeng_model::resident::PREFIX_BLOCK_TOKENS;
use wenfeng_model::resident_engine::{
    default_state_snapshot_dir, validate_snapshot_name, ResidentClusterEngine, SlotSampleCfg,
};
use gpu_worker::{spawn_gpu_coordinator, GlpShieldVocab, GpuCommand, GpuJob, GpuTokenEvent};
use grammar::{JsonGrammarFsm, JsonVocabTable};
use json::{json_escape, parse_json, JsonObj, JsonVal};
use scheduler::{
    probe_gpu_telemetry_once, AcquireError, BatchScheduler, GpuTelemetry, PluginBinding, PluginRegistry,
    SamplingParams, ServerConfig, SlotLease, StatePinError, MAX_MODEL_CONTEXT,
};
use context_intel::{distill_context_fail_closed, strip_ambient_noise, DEFAULT_NOISE_TAU_BPB};
use swarm_ctrl::{
    build_confidence_audit, build_swarm_synthesis_prompt, ct_eq_bytes, hmac_sha256_hex,
    parse_swarm_slash_command, parse_swarm_slash_command_strict, redact_secrets, sha256_hex,
    swarm_slash_enabled, vision_box_2d_schema, ConfidenceAuditSummary, EventBus, PluginRoutingMeta,
    ProfilePreset, RequestPriority, SwarmSlashSpec,
};
use tokenizer::{BpeTokenizer, ChatMessage, Utf8StreamDecoder, IMG_SENTINEL};
use tool_stream::{strip_leading_dsml_closing_wrappers, StreamToolParser};
use vision::{
    prepare_image, prepare_image_bounded, ImageSource, PreparedImage, VisionConfig,
};

const DEFAULT_HTTP_BODY_MIB: usize = 256; // 256 MiB default (covers 1M+ prompts & 67-image multimodal payloads cleanly)
const MAX_HTTP_LINE_BYTES: usize = 8192;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_HEADER_BYTES: usize = 65536;
const HTTP_HEADER_TIMEOUT_SECS: u64 = 15;
const HTTP_BODY_TIMEOUT_SECS: u64 = 120;
const KEEP_ALIVE_MAX_REQS: usize = 128;
const KEEP_ALIVE_IDLE_SECS: u64 = 15;

fn http_max_body_bytes() -> usize {
    static LIM: OnceLock<usize> = OnceLock::new();
    *LIM.get_or_init(|| {
        let mib = std::env::var("WENFENG_MAX_HTTP_BODY_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(16, 1024))
            .unwrap_or(DEFAULT_HTTP_BODY_MIB);
        mib * 1024 * 1024
    })
}

/// TCP half-close (peer FIN) must not be treated as death by itself.
/// A client that shuts down its write side but keeps reading the response is legal HTTP/1.1;
/// only a peer whose write side is gone (no POLLOUT, or POLLERR/POLLHUP/POLLNVAL) counts as
/// dead here. Fully-gone peers that never RST are still caught promptly by the first response
/// write failing (EPIPE), which the SSE/token paths already abort on.
/// Minimal poll(2) FFI — this crate is deliberately dependency-free (offline builds).
#[cfg(unix)]
fn peer_write_side_open(stream: &TcpStream) -> bool {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    }
    const POLLOUT: i16 = 0x004;
    const POLLERR: i16 = 0x008;
    const POLLHUP: i16 = 0x010;
    const POLLNVAL: i16 = 0x020;
    let mut pfd = PollFd {
        fd: stream.as_raw_fd(),
        events: POLLOUT,
        revents: 0,
    };
    // SAFETY: `pfd` is a valid local struct living for the whole call; poll() only reads
    // fd/events and writes revents. Timeout 0 = non-blocking probe.
    let r = unsafe { poll(&mut pfd, 1, 0) };
    r > 0 && (pfd.revents & POLLOUT != 0) && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL) == 0)
}

#[cfg(not(unix))]
fn peer_write_side_open(_stream: &TcpStream) -> bool {
    false
}

/// Non-blocking TCP peer liveness probe used during non-streaming generation so disconnected
/// clients cancel GPU work promptly instead of burning full prefill + decode compute.
fn peer_socket_alive(stream: &TcpStream) -> bool {
    let _ = stream.set_nonblocking(true);
    let mut probe = [0u8; 1];
    let alive = match stream.peek(&mut probe) {
        // FIN received — half-close may still be readable; only declare dead when
        // the write side is gone too (was: `Ok(0) => false`, which aborted clients that
        // shut down the write side but kept reading the response).
        Ok(0) => peer_write_side_open(stream),
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::Interrupted => true,
        Err(_) => false, // RST / EPIPE / ECONNRESET
    };
    let _ = stream.set_nonblocking(false);
    alive
}

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);
static ACTIVE_HTTP_CONNS: AtomicUsize = AtomicUsize::new(0);
static IN_FLIGHT_HTTP_REQS: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

struct InFlightReqGuard;
impl Drop for InFlightReqGuard {
    fn drop(&mut self) {
        IN_FLIGHT_HTTP_REQS.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
fn install_shutdown_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_signal);
        let _ = signal(SIGTERM, handle_shutdown_signal);
    }
}

#[cfg(not(unix))]
fn install_shutdown_signal_handlers() {}

thread_local! {
    static CONN_KEEP_ALIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CONN_IS_HEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CONN_SSE_STARTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CONN_SSE_LAST_WRITE: std::cell::RefCell<Option<Instant>> = const { std::cell::RefCell::new(None) };
    static LAST_GEN_LOOP_DETECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_GEN_GPU_ERROR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_GEN_LOOP_GUARD_STAGE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("none") };
}

fn req_log_path() -> Option<&'static str> {
    static LOG_PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    LOG_PATH
        .get_or_init(|| {
            std::env::var("WENFENG_REQ_LOG")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .as_deref()
}

/// Compact privacy-free 8-hex FNV-1a fingerprint for normalized tool-call signatures.
fn fnv1a_hash8(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:08x}", (h ^ (h >> 32)) as u32)
}

/// Writes one JSONL telemetry record to `path` with bounded rotation at `max_log_bytes`.
/// Returns an `io::Error` if the parent directory cannot be created or the file cannot be opened/written (#152).
fn append_req_telemetry_jsonl_to_path(
    path: &str,
    max_log_bytes: u64,
    line: &str,
) -> std::io::Result<()> {
    static LOG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    if std::fs::metadata(path).map(|m| m.len() >= max_log_bytes).unwrap_or(false) {
        let _ = std::fs::rename(path, format!("{path}.1"));
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())
}

/// Optional privacy-free persistent per-request JSONL telemetry (`WENFENG_REQ_LOG=/tmp/wenfeng/requests.jsonl`
/// or a user-writable `/var/log/wenfeng/requests.jsonl`). Records ONLY numeric/metadata fields (never prompt,
/// command args, or completion text), auto-rotates at 32 MiB (<= 64 MiB bounded disk), warns once on stderr
/// if the configured path is unwritable (#152), and costs 0 ns when unset.
#[allow(clippy::too_many_arguments)]
fn append_req_telemetry_jsonl(
    slot: usize,
    prio: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    think_tokens: u32,
    comp_tokens: u32,
    ttft_ms: f64,
    wall_ms: f64,
    temp: f32,
    has_tools: bool,
    loop_guard_stage: &str,
    runaway: bool,
    aborted: bool,
    fin: &str,
    out_chars: usize,
    tc_n: usize,
    tc_names: &str,
    tc_hash: &str,
) {
    static WARN_ONCE: std::sync::Once = std::sync::Once::new();
    let Some(path) = req_log_path() else {
        return;
    };
    let dec_ms = (wall_ms - ttft_ms).max(0.0);
    let dec_tps = if comp_tokens > 1 && dec_ms > 0.5 {
        ((comp_tokens - 1) as f64) / (dec_ms / 1000.0)
    } else if comp_tokens > 0 && wall_ms > 0.5 {
        (comp_tokens as f64) / (wall_ms / 1000.0)
    } else {
        0.0
    };
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let tc_names_esc = json_escape(tc_names);
    let line = format!(
        "{{\"ts_ms\":{ts_ms},\"slot\":{slot},\"prio\":\"{prio}\",\"prompt\":{prompt_tokens},\"cached\":{cached_tokens},\"think\":{think_tokens},\"comp\":{comp_tokens},\"ttft_ms\":{ttft_ms:.1},\"wall_ms\":{wall_ms:.1},\"dec_tps\":{dec_tps:.1},\"temp\":{temp:.2},\"tools\":{has_tools},\"loop_guard\":\"{loop_guard_stage}\",\"runaway\":{runaway},\"aborted\":{aborted},\"fin\":\"{fin}\",\"out_chars\":{out_chars},\"tc_n\":{tc_n},\"tc_names\":\"{tc_names_esc}\",\"tc_hash\":\"{tc_hash}\"}}\n"
    );
    const MAX_LOG_BYTES: u64 = 32 * 1024 * 1024;
    if let Err(err) = append_req_telemetry_jsonl_to_path(path, MAX_LOG_BYTES, &line) {
        WARN_ONCE.call_once(|| {
            eprintln!(
                "[WenFeng Telemetry] WARNING: cannot write WENFENG_REQ_LOG='{path}': {err} (ensure parent directory exists and is writable by the service user)"
            );
        });
    }
}

fn next_unique_id(prefix: &str) -> String {
    let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq:06x}", unix_ts())
}

struct ActiveConnGuard;
impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        ACTIVE_HTTP_CONNS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Mixes optional request-level `cache_salt` or `prompt_cache_key` into `plugin.kv_salt`
/// so distinct salts isolate both Radix prefix cache lookups and short-prompt cache hits
/// with zero cross-contamination.
fn apply_request_cache_salt(val: &JsonVal, plugin: &mut PluginBinding) {
    let salt_str = val
        .get("cache_salt")
        .and_then(|v| v.as_str())
        .or_else(|| val.get("prompt_cache_key").and_then(|v| v.as_str()));
    if let Some(s) = salt_str {
        if !s.is_empty() {
            let mut h: u64 = 0xcbf29ce484222325 ^ plugin.kv_salt.wrapping_mul(0x9e3779b97f4a7c15);
            for &b in s.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51afd7ed558ccd);
            h ^= h >> 33;
            plugin.kv_salt = if h == 0 { 0x5A17_5A17_u64 } else { h };
        }
    }
}

fn extract_routing_query_text(val: &JsonVal) -> String {
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr.iter().rev() {
            if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                let s = extract_content_text(m.get("content"));
                if !s.trim().is_empty() {
                    return s;
                }
            }
        }
    }
    if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        return p.to_string();
    }
    if let Some(inp) = val.get("input") {
        let s = extract_content_text(Some(inp));
        if !s.trim().is_empty() {
            return s;
        }
    }
    String::new()
}

fn is_auto_route_model(req_m: &str, configured: &str) -> bool {
    let r = req_m.trim();
    r.eq_ignore_ascii_case("auto")
        || r.eq_ignore_ascii_case(&format!("{configured}:auto"))
        || r.to_ascii_lowercase().ends_with(":auto")
}

fn resolve_model_openai(
    stream: &mut TcpStream,
    state: &AppState,
    val: &JsonVal,
) -> Result<(String, PluginBinding), std::io::Result<()>> {
    let req_m = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
        let query = extract_routing_query_text(val);
        let reg = state.plugins.lock().unwrap();
        let (model, mut plugin, _) = reg.route_auto_model(&query, &state.sched.cfg.model_name, 0.24);
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let reg = state.plugins.lock().unwrap();
    if let Some((model, mut plugin)) = reg.resolve_model(req_m, &state.sched.cfg.model_name) {
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let avail = reg.active_model_ids(&state.sched.cfg.model_name).join("', '");
    drop(reg);
    let err = format!(
        "{{\"error\":{{\"message\":\"The model '{}' does not exist (available: '{}').\",\"type\":\"invalid_request_error\",\"param\":\"model\",\"code\":\"model_not_found\"}}}}",
        json_escape(req_m),
        json_escape(&avail)
    );
    Err(send_http(stream, "404 Not Found", "application/json", &err))
}

fn resolve_model_anthropic(
    stream: &mut TcpStream,
    state: &AppState,
    val: &JsonVal,
) -> Result<(String, PluginBinding), std::io::Result<()>> {
    let req_m = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
        let query = extract_routing_query_text(val);
        let reg = state.plugins.lock().unwrap();
        let (model, mut plugin, _) = reg.route_auto_model(&query, &state.sched.cfg.model_name, 0.24);
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let reg = state.plugins.lock().unwrap();
    if let Some((model, mut plugin)) = reg.resolve_model(req_m, &state.sched.cfg.model_name) {
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let avail = reg.active_model_ids(&state.sched.cfg.model_name).join("', '");
    drop(reg);
    let err = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":\"not_found_error\",\"message\":\"model: '{}' not found (available: '{}')\"}}}}",
        json_escape(req_m),
        json_escape(&avail)
    );
    Err(send_http(stream, "404 Not Found", "application/json", &err))
}

/// Bounded LRU history store for stateful `/v1/responses` (`previous_response_id`, `GET`, `DELETE`).
struct StoredResponseEntry {
    id: String,
    response_json: String,
    messages: Vec<ChatMessage>,
    byte_size: usize,
    last_used: u64,
}

struct ResponseHistoryStore {
    entries: HashMap<String, StoredResponseEntry>,
    total_bytes: usize,
    tick: u64,
    max_entries: usize,
    max_bytes: usize,
}

impl ResponseHistoryStore {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            tick: 0,
            max_entries: 256,
            max_bytes: 32 * 1024 * 1024,
        }
    }

    fn get_messages(&mut self, id: &str) -> Option<Vec<ChatMessage>> {
        if let Some(e) = self.entries.get_mut(id) {
            self.tick = self.tick.wrapping_add(1);
            e.last_used = self.tick;
            return Some(e.messages.clone());
        }
        None
    }

    fn get_json(&mut self, id: &str) -> Option<String> {
        if let Some(e) = self.entries.get_mut(id) {
            self.tick = self.tick.wrapping_add(1);
            e.last_used = self.tick;
            return Some(e.response_json.clone());
        }
        None
    }

    fn insert(&mut self, id: String, response_json: String, messages: Vec<ChatMessage>) {
        let msg_bytes: usize = messages
            .iter()
            .map(|m| {
                let img_b: usize = m.images.iter().map(|im| im.patches_bf16.len().saturating_mul(2)).sum();
                m.content.len().saturating_add(m.role.len()).saturating_add(img_b).saturating_add(64)
            })
            .sum();
        let sz = response_json.len().saturating_add(msg_bytes).saturating_add(id.len());
        if sz > self.max_bytes / 2 {
            return;
        }
        if let Some(old) = self.entries.remove(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
        }
        while (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(sz) > self.max_bytes)
            && !self.entries.is_empty()
        {
            if let Some(vk) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone()) {
                if let Some(old) = self.entries.remove(&vk) {
                    self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
                }
            } else {
                break;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.entries.insert(
            id.clone(),
            StoredResponseEntry {
                id,
                response_json,
                messages,
                byte_size: sz,
                last_used: self.tick,
            },
        );
    }

    fn delete(&mut self, id: &str) -> bool {
        if let Some(old) = self.entries.remove(id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
            let _ = old.id;
            true
        } else {
            false
        }
    }
}

struct AppState {
    sched: BatchScheduler,
    tok: Arc<BpeTokenizer>,
    gpu_tx: Option<Sender<GpuCommand>>,
    has_vision: bool,
    gpu_telemetry: Arc<std::sync::Mutex<GpuTelemetry>>,
    plugins: Arc<std::sync::Mutex<PluginRegistry>>,
    plugin_op_lock: Arc<std::sync::Mutex<()>>,
    response_store: Arc<std::sync::Mutex<ResponseHistoryStore>>,
    events: Arc<EventBus>,
}

fn cors_headers() -> String {
    match std::env::var("WENFENG_CORS_ORIGIN") {
        Ok(origin) if !origin.trim().is_empty() => format!(
            "Access-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, openai-beta, x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version\r\n",
            origin.trim().replace(['\r', '\n'], "")
        ),
        _ => String::new(),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_request_auth(path: &str, method: &str, presented: Option<&str>) -> bool {
    if method == "OPTIONS" || path == "/health" {
        return true;
    }
    let is_admin = path.starts_with("/v1/plugins")
        || path.starts_with("/v1/state")
        || path.starts_with("/v1/cache");
    let required = if is_admin {
        std::env::var("WENFENG_ADMIN_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty()))
    } else {
        std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty())
    };
    let Some(expected) = required else {
        return true;
    };
    let Some(tok) = presented else {
        return false;
    };
    constant_time_eq(tok.trim().as_bytes(), expected.trim().as_bytes())
}

fn validate_plugin_path_allowed(raw_path: &str) -> Result<String, String> {
    if raw_path.trim().is_empty() || raw_path.contains('\0') {
        return Err("invalid plugin path".into());
    }
    if let Ok(root) = std::env::var("WENFENG_PLUGIN_ROOT") {
        let root_trim = root.trim();
        if !root_trim.is_empty() {
            let root_canon = std::fs::canonicalize(root_trim)
                .map_err(|_| "configured WENFENG_PLUGIN_ROOT is not accessible".to_string())?;
            let path_canon = std::fs::canonicalize(raw_path)
                .map_err(|_| "plugin path not found or not accessible".to_string())?;
            if !path_canon.starts_with(&root_canon) {
                return Err("plugin path is outside WENFENG_PLUGIN_ROOT".into());
            }
            return Ok(path_canon.to_string_lossy().into_owned());
        }
    }
    Ok(raw_path.to_string())
}

fn default_chat_thinking() -> bool {
    // OpenAI /v1/chat/completions defaults to non-thinking (`false`) for instant TTFT and clean
    // compatibility with standard benchmarks & agents; clients opt-in via `enable_thinking: true`,
    // `thinking: true|{"type":"enabled"}`, `chat_template_kwargs.thinking: true`, or `reasoning_effort`,
    // or operators can set `WENFENG_DEFAULT_THINKING=1` for global default-on thinking.
    std::env::var("WENFENG_DEFAULT_THINKING").as_deref() == Ok("1")
}

/// Ensures GPU coordinator immediately cancels and frees `SlotLease` on ANY HTTP error or TCP abort!
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn unix_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) -> std::io::Result<()> {
    send_http_inner(stream, status, content_type, body, None)
}

/// `send_http` variant emitting `x-should-retry: false` (OpenAI/Anthropic SDK
/// convention): clients that honor the header will not retry the request even
/// though the status is 5xx. Used for deterministic tool-parse failures where
/// a retry would only re-sample the same broken generation.
fn send_http_no_retry(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) -> std::io::Result<()> {
    send_http_inner(stream, status, content_type, body, Some("x-should-retry: false"))
}

fn http_error_log_enabled() -> bool {
    std::env::var("WENFENG_HTTP_ERROR_LOG").as_deref() != Ok("0")
}

/// Redacts secrets BEFORE truncation and folds control chars to single spaces so 4xx/5xx
/// error log previews stay single-line and never leak tokens/keys crossing the 180-char boundary.
fn http_error_log_preview(body: &str) -> String {
    let redacted = crate::swarm_ctrl::redact_secrets(body);
    let mut out = String::with_capacity(redacted.len().min(180));
    let mut chars = 0usize;
    let mut prev_ws = false;
    for ch in redacted.chars() {
        if chars >= 180 {
            break;
        }
        if ch.is_control() {
            if !prev_ws {
                out.push(' ');
                chars += 1;
                prev_ws = true;
            }
        } else {
            out.push(ch);
            chars += 1;
            prev_ws = ch == ' ';
        }
    }
    out.trim_end().to_string()
}

fn log_http_error(status: &str, body: &str) {
    if (status.starts_with('4') || status.starts_with('5')) && http_error_log_enabled() {
        eprintln!("[WenFeng HTTP] status={status} body={}", http_error_log_preview(body));
    }
}

fn send_http_inner(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
    extra_header: Option<&str>,
) -> std::io::Result<()> {
    if status.starts_with('5') {
        CONN_KEEP_ALIVE.with(|c| c.set(false));
    }
    log_http_error(status, body);
    let ka = CONN_KEEP_ALIVE.with(|c| c.get());
    let conn_hdr = if ka {
        format!("Connection: keep-alive\r\nKeep-Alive: timeout={KEEP_ALIVE_IDLE_SECS}, max={KEEP_ALIVE_MAX_REQS}")
    } else {
        "Connection: close".to_string()
    };
    let cors = cors_headers();
    let is_head = CONN_IS_HEAD.with(|c| c.get());
    let extra = extra_header.map(|h| format!("{h}\r\n")).unwrap_or_default();
    let resp = if status.starts_with("204") {
        // RFC 9110 §8.6 / §15.3.5: 204 No Content must not include Content-Length or message body.
        format!("HTTP/1.1 {status}\r\n{conn_hdr}\r\n{cors}\r\n")
    } else if is_head {
        // RFC 9110 §9.3.2: HEAD responses MUST omit the message body on all statuses (including 401/404).
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}{conn_hdr}\r\n{cors}\r\n",
            body.len()
        )
    } else {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}{conn_hdr}\r\n{cors}\r\n{body}",
            body.len()
        )
    };
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_http_head_only(stream: &mut TcpStream, status: &str, content_type: &str) -> std::io::Result<()> {
    let ka = CONN_KEEP_ALIVE.with(|c| c.get());
    let conn_hdr = if ka {
        format!("Connection: keep-alive\r\nKeep-Alive: timeout={KEEP_ALIVE_IDLE_SECS}, max={KEEP_ALIVE_MAX_REQS}")
    } else {
        "Connection: close".to_string()
    };
    let cors = cors_headers();
    let resp = format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n{conn_hdr}\r\n{cors}\r\n");
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

/// Maximum raw byte slice per incremental SSE tool-argument delta frame.
/// Keeps every single `data: {...}` SSE line comfortably under ~10 KiB (well below
/// Go `bufio.Scanner` / Python `StreamReader.readline` / proxy 64 KiB line caps!).
const SSE_TOOL_ARGS_CHUNK_BYTES: usize = 4096;

/// Splits `s` into UTF-8-safe slices of at most `max_bytes` bytes each.
fn split_utf8_chunks(s: &str, max_bytes: usize) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let lim = max_bytes.max(4);
    let mut out = Vec::with_capacity((s.len() + lim - 1) / lim);
    let mut pos = 0usize;
    while pos < s.len() {
        let mut end = (pos + lim).min(s.len());
        while end > pos && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == pos {
            // Single char > lim (impossible for lim >= 4, defensive guard).
            let ch_len = s[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            end = (pos + ch_len).min(s.len());
        }
        out.push(&s[pos..end]);
        pos = end;
    }
    out
}

/// Ensures an SSE `data:` payload never contains unescaped raw `\r` or `\n` that would split
/// a single JSON event across multiple SSE lines.
fn sanitize_sse_single_line<'a>(s: &'a str) -> std::borrow::Cow<'a, str> {
    if !s.as_bytes().iter().any(|&b| b == b'\n' || b == b'\r') {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut clean = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\n' | '\r' => clean.push(' '),
            c => clean.push(c),
        }
    }
    std::borrow::Cow::Owned(clean)
}

/// Writes one atomic HTTP/1.1 chunked-transfer frame (`<hex>\r\n<bytes>\r\n`) in a single
/// contiguous `write_all` call, updating `CONN_SSE_LAST_WRITE`.
fn write_http_chunk(stream: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let hdr = format!("{:x}\r\n", bytes.len());
    let mut buf = Vec::with_capacity(hdr.len() + bytes.len() + 2);
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(bytes);
    buf.extend_from_slice(b"\r\n");
    stream.write_all(&buf)?;
    stream.flush()?;
    CONN_SSE_LAST_WRITE.with(|c| *c.borrow_mut() = Some(Instant::now()));
    Ok(())
}

fn start_sse(stream: &mut TcpStream) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    CONN_SSE_STARTED.with(|c| c.set(true));
    CONN_SSE_LAST_WRITE.with(|c| *c.borrow_mut() = Some(Instant::now()));
    let cors = cors_headers();
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n{cors}\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

/// Emits the terminating HTTP/1.1 chunked-transfer `0\r\n\r\n` ONLY on clean stream completion.
/// If a stream aborts or panics mid-flight, omitting `0\r\n\r\n` guarantees clients and proxies
/// detect an incomplete HTTP body instead of parsing a truncated SSE JSON line!
fn finish_sse(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    let safe = sanitize_sse_single_line(payload);
    let mut frame = Vec::with_capacity(safe.len() + 8);
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(safe.as_bytes());
    frame.extend_from_slice(b"\n\n");
    write_http_chunk(stream, &frame)
}

/// Wire-silence watermark before an Issue #73 data-level SSE heartbeat may fire: an actively
/// streaming connection (last `data:` write < 4.5s ago) never gets redundant heartbeats, so the
/// "0 heartbeats on an active stream" semantics of Issue #73 are preserved.
const SSE_WIRE_IDLE_THRESHOLD: Duration = Duration::from_millis(4500);

/// Issue #77: cadence at which streaming loops re-evaluate the SSE data-heartbeat idle check.
/// The check itself only emits when [`sse_wire_is_idle`] passes (>= `SSE_WIRE_IDLE_THRESHOLD` of
/// wire silence), so checking every 500ms costs nothing on active streams while guaranteeing the
/// first heartbeat after any silence onset lands within ~5.0s (`4.5s + 0.5s`) instead of ~9.5s.
const SSE_KEEPALIVE_CHECK_INTERVAL: Duration = Duration::from_millis(500);

/// Returns `true` when no SSE frame has been written on this connection for at least `4.5s`.
fn sse_wire_is_idle() -> bool {
    CONN_SSE_LAST_WRITE.with(|c| {
        c.borrow()
            .map(|t| t.elapsed() >= SSE_WIRE_IDLE_THRESHOLD)
            .unwrap_or(true)
    })
}

/// Issue #73: Spec-compliant data-level SSE heartbeat for OpenAI `/v1/chat/completions` & `/swarm`
/// streams. Emits an empty-delta `chat.completion.chunk` (`delta: {}`, `finish_reason: null`) only
/// after >= 4.5s of wire silence (e.g. long prefill or large DSML `write_file`/`apply_patch`
/// buffering), resetting client data-event idle watchdogs without injecting any text or partial tool args.
fn write_sse_keepalive_openai_chat(stream: &mut TcpStream, req_id: &str, model: &str) -> std::io::Result<()> {
    if !sse_wire_is_idle() {
        return Ok(());
    }
    let hb = format!(
        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":null}}]}}",
        unix_ts()
    );
    write_sse_data(stream, &hb)
}

/// Issue #73: Spec-compliant data-level SSE heartbeat for OpenAI legacy `/v1/completions` streams.
fn write_sse_keepalive_openai_text(stream: &mut TcpStream, req_id: &str, model: &str) -> std::io::Result<()> {
    if !sse_wire_is_idle() {
        return Ok(());
    }
    let hb = format!(
        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":null}}]}}",
        unix_ts()
    );
    write_sse_data(stream, &hb)
}

/// Issue #73: Official Anthropic Messages SSE heartbeat (`event: ping` / `{"type":"ping"}`).
fn write_sse_keepalive_anthropic(stream: &mut TcpStream) -> std::io::Result<()> {
    if !sse_wire_is_idle() {
        return Ok(());
    }
    write_anthropic_sse(stream, "ping", "{\"type\":\"ping\"}")
}

/// Issue #73: Official OpenAI Responses SSE heartbeat (`event: response.in_progress`) with a
/// strictly monotonic `sequence_number`.
fn write_sse_keepalive_responses(
    stream: &mut TcpStream,
    resp_id: &str,
    model: &str,
    seq_no: &std::cell::Cell<usize>,
) -> std::io::Result<()> {
    if !sse_wire_is_idle() {
        return Ok(());
    }
    let sno = seq_no.get();
    seq_no.set(sno + 1);
    let hb = format!(
        "{{\"type\":\"response.in_progress\",\"sequence_number\":{sno},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"{model}\",\"output\":[]}}}}"
    );
    write_anthropic_sse(stream, "response.in_progress", &hb)
}

/// Rolling stop-sequence filter for both SSE streaming (zero leaked stop prefixes) and non-streaming.
/// Deterministic & chunk-boundary invariant: earliest match position wins, ties broken by shortest stop.
struct StopFilter {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops: stops.to_vec(),
            max_len,
            buf: String::new(),
            stopped: false,
            matched: None,
        }
    }

    fn earliest_match(&self) -> Option<(usize, &str)> {
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                let better = match best {
                    None => true,
                    Some((bp, bs)) => pos < bp || (pos == bp && s.len() < bs.len()),
                };
                if better {
                    best = Some((pos, s.as_str()));
                }
            }
        }
        best
    }

    fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Pushes a decoded UTF-8 piece and returns `(safe_to_emit, hit_stop)`.
    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.buf.push_str(piece);
        if let Some((pos, stop_s)) = self.earliest_match() {
            let stop_owned = stop_s.to_string();
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            self.matched = Some(stop_owned);
            return (emit, true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.buf.len() <= hold {
            return (String::new(), false);
        }
        let mut split_at = self.buf.len() - hold;
        while split_at > 0 && !self.buf.is_char_boundary(split_at) {
            split_at -= 1;
        }
        if split_at == 0 {
            return (String::new(), false);
        }
        let emit = self.buf[..split_at].to_string();
        self.buf.drain(..split_at);
        (emit, false)
    }

    fn finish(&mut self) -> String {
        if self.stopped {
            self.buf.clear();
            return String::new();
        }
        if let Some((pos, stop_s)) = self.earliest_match() {
            let stop_owned = stop_s.to_string();
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            self.matched = Some(stop_owned);
            return emit;
        }
        std::mem::take(&mut self.buf)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedToolOutput {
    pub(crate) calls: Vec<ParsedToolCall>,
    pub(crate) residual_content: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Function(String),
}

fn parse_tool_choice(val: &JsonVal) -> ToolChoiceMode {
    let Some(tc) = val.get("tool_choice") else {
        return ToolChoiceMode::Auto;
    };
    if let Some(s) = tc.as_str() {
        return match s.to_ascii_lowercase().as_str() {
            "none" => ToolChoiceMode::None,
            "required" | "any" => ToolChoiceMode::Required,
            _ => ToolChoiceMode::Auto,
        };
    }
    if let Some(t) = tc.get("type").and_then(|v| v.as_str()) {
        match t.to_ascii_lowercase().as_str() {
            "none" => return ToolChoiceMode::None,
            "required" | "any" => return ToolChoiceMode::Required,
            "function" | "tool" => {
                if let Some(name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .or_else(|| tc.get("name").and_then(|v| v.as_str()))
                {
                    if !name.is_empty() {
                        return ToolChoiceMode::Function(name.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(name) = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .or_else(|| tc.get("name").and_then(|v| v.as_str()))
    {
        if !name.is_empty() {
            return ToolChoiceMode::Function(name.to_string());
        }
    }
    ToolChoiceMode::Auto
}

fn qualified_tool_name(name: &str, ns_val: Option<&JsonVal>) -> String {
    let ns_str = ns_val.and_then(|v| {
        v.as_str()
            .or_else(|| v.get("name").and_then(|n| n.as_str()))
    });
    if name.contains("::") {
        return name.to_string();
    }
    match ns_str {
        Some(ns) if !ns.is_empty() => format!("{ns}::{name}"),
        _ => name.to_string(),
    }
}

/// Returns true when a `tools` element is an allowlisted hosted/built-in tool descriptor
/// (OpenAI Responses / Chat / Anthropic server tools that legitimately identify themselves via
/// `"type"` rather than a callable function `"name"`). Unknown tool types fail closed with HTTP 400.
/// Dated server-tool families (`web_search_*`, `web_fetch_*`, `code_execution_*`, `bash_*`,
/// `text_editor_*`, `computer_*`, `memory_*`) are matched by prefix so new dated revisions do not
/// silently become local functions (#154).
#[inline]
fn is_builtin_typed_tool(item: &JsonVal) -> bool {
    if item.get("function").is_some() {
        return false;
    }
    let Some(t) = item.get("type").and_then(|v| v.as_str()) else {
        return false;
    };
    matches!(
        t,
        "web_search"
            | "web_fetch"
            | "file_search"
            | "code_execution"
            | "code_interpreter"
            | "bash"
            | "text_editor"
            | "computer"
            | "memory"
            | "image_generation"
            | "local_shell"
            | "shell"
            | "apply_patch"
            | "mcp"
    ) || [
        "web_search_",
        "web_fetch_",
        "code_execution_",
        "bash_",
        "text_editor_",
        "computer_",
        "memory_",
    ]
    .iter()
    .any(|p| t.starts_with(p))
}

/// Returns the non-empty function name of a locally callable tool descriptor.
/// Hosted/built-in typed descriptors (e.g. `{"type":"web_search","name":"web_search"}` or
/// Anthropic `{"type":"web_search_20250305","name":"web_search"}`) always return `None` so they
/// are never rendered into `## Tools` or counted as locally callable (#142).
#[inline]
fn tool_raw_name(item: &JsonVal) -> Option<&str> {
    if is_builtin_typed_tool(item) {
        return None;
    }
    item.get("function")
        .unwrap_or(item)
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|n| !n.is_empty())
}

fn extract_tool_names(tools_arr: &[JsonVal]) -> Vec<String> {
    let mut names = Vec::new();
    for item in tools_arr {
        let fn_obj = item.get("function").unwrap_or(item);
        let ns_val = item.get("namespace").or_else(|| fn_obj.get("namespace"));
        if let Some(raw_n) = tool_raw_name(item) {
            let qn = qualified_tool_name(raw_n, ns_val);
            if !names.contains(&qn) {
                names.push(qn);
            }
        }
    }
    names
}

fn val_contains_image_part(v: Option<&JsonVal>) -> bool {
    let Some(val) = v else { return false; };
    let parts: &[JsonVal] = if let Some(arr) = val.as_arr() {
        arr
    } else if matches!(val, JsonVal::Obj(_)) {
        std::slice::from_ref(val)
    } else {
        return false;
    };
    for part in parts {
        if let Some(t) = part.get("type").and_then(|x| x.as_str()) {
            if matches!(t, "image_url" | "input_image" | "image" | "video_url" | "input_video" | "video") {
                return true;
            }
        }
        if part.get("image_url").is_some() || part.get("video_url").is_some() {
            return true;
        }
        if val_contains_image_part(part.get("content")) || val_contains_image_part(part.get("output")) {
            return true;
        }
    }
    false
}

fn request_has_image_input(val: &JsonVal) -> bool {
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            if val_contains_image_part(m.get("content")) {
                return true;
            }
        }
    }
    val_contains_image_part(val.get("input"))
}

fn unescape_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn extract_xml_attr(header: &str, attr_name: &str) -> Option<String> {
    let bytes = header.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = header[pos..].find(attr_name) {
        let start = pos + rel;
        let boundary_ok = start == 0
            || bytes[start - 1].is_ascii_whitespace()
            || matches!(bytes[start - 1], b'<' | b':' | b'|');
        let after_name = start + attr_name.len();
        if boundary_ok && after_name < header.len() {
            let rest = header[after_name..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let v = after_eq.trim_start();
                if let Some(q) = v.chars().next() {
                    if q == '"' || q == '\'' {
                        let inner = &v[q.len_utf8()..];
                        let mut out = String::new();
                        let mut escaped = false;
                        for ch in inner.chars() {
                            if escaped {
                                out.push(ch);
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == q {
                                return Some(unescape_xml_entities(&out));
                            } else {
                                out.push(ch);
                            }
                        }
                    } else {
                        let end = v
                            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
                            .unwrap_or(v.len());
                        if end > 0 {
                            return Some(unescape_xml_entities(&v[..end]));
                        }
                    }
                }
            }
        }
        pos = after_name;
    }
    None
}

const DSML_OPEN_PREFIXES: [&str; 5] = ["<｜DSML｜", "<|DSML|", "< | DSML |", "< ｜ DSML ｜", "<dsml:"];
const DSML_CLOSE_PREFIXES: [&str; 5] = ["</｜DSML｜", "</|DSML|", "</ | DSML |", "</ ｜ DSML ｜", "</dsml:"];

pub(crate) fn find_next_dsml_tag(s: &str, from: usize, close: bool) -> Option<(usize, usize)> {
    let prefixes = if close { &DSML_CLOSE_PREFIXES } else { &DSML_OPEN_PREFIXES };
    let mut best: Option<(usize, usize)> = None;
    for p in prefixes {
        if let Some(rel) = s[from..].find(p) {
            let idx = from + rel;
            if best.map(|(b, _)| idx < b).unwrap_or(true) {
                best = Some((idx, idx + p.len()));
            }
        }
    }
    best
}

fn dsml_param_value_to_json(raw_val: &str, string_attr: Option<&str>) -> String {
    match string_attr.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("true") => format!("\"{}\"", json_escape(raw_val)),
        Some("false") => {
            let t = raw_val.trim();
            if !t.is_empty() {
                if let Ok(parsed) = parse_json(t) {
                    return parsed.to_json_string();
                }
            }
            format!("\"{}\"", json_escape(raw_val))
        }
        _ => {
            let t = raw_val.trim();
            if !t.is_empty()
                && (t.starts_with('{')
                    || t.starts_with('[')
                    || t == "true"
                    || t == "false"
                    || t == "null"
                    || t.parse::<i64>().is_ok()
                    || t.parse::<f64>().is_ok())
            {
                if let Ok(parsed) = parse_json(t) {
                    return parsed.to_json_string();
                }
            }
            format!("\"{}\"", json_escape(raw_val))
        }
    }
}

/// Strips all hallucinated DSML / `<tool_call>` / legacy `<｜tool▁call...｜>` tool-call blocks
/// and orphan opening/closing wrappers from **answer** output while preserving surrounding prose
/// and boundary whitespace verbatim. Uses the scope-aware `DsmlScanner` (R1/R2/R2a/R2b) so literal
/// tags inside parameter values never leak payloads, and guarantees ZERO DSML markup ever leaks
/// into prose (even inside backticks or truncated at EOS) while never swallowing unrelated
/// trailing prose after an isolated bare mention.
pub(crate) fn strip_dsml_tool_blocks_preserve_ws(s: &str) -> String {
    strip_dsml_markup(s, true)
}

/// Bounded DSML/tool-marker scrubber for **reasoning** (`<think>`) text that preserves
/// surrounding prose and boundary whitespace verbatim (for streaming `scrub_reasoning_tail`).
/// Complete blocks are dropped whole via the scope-aware `DsmlScanner`, while unmatched/inline
/// mentions neutralize only their own tag bytes instead of swallowing subsequent reasoning prose.
pub(crate) fn strip_reasoning_tool_blocks_preserve_ws(s: &str) -> String {
    strip_dsml_markup(s, false)
}

/// Non-streaming bounded DSML/tool-marker scrubber for **reasoning** (`<think>`) text: trims
/// outer whitespace when at least one span was removed so pure DSML + newlines becomes `""`
/// instead of `"\n\n"` (preventing blank thinking blocks in Messages/Responses handlers).
pub(crate) fn strip_reasoning_tool_blocks(s: &str) -> String {
    let out = strip_reasoning_tool_blocks_preserve_ws(s);
    if out.len() == s.len() {
        out
    } else {
        out.trim().to_string()
    }
}

/// Depth-matched closing DSML tag end offset (exclusive) for `matches_alias`, starting after an
/// opening tag's `>`. Used as a strip-mode fallback when `scan_param_value_one` rejects a
/// standalone closed parameter tag followed by ordinary prose.
fn find_depth_matched_dsml_end(s: &str, from: usize, matches_alias: fn(&str) -> bool) -> Option<usize> {
    let mut pos = from;
    let mut depth = 0usize;
    while let Some(ts) = find_next_dsml_tag_any(s, pos) {
        let Some(t) = dsml_tag_at(s, ts) else { break };
        if matches_alias(&t.word) {
            if !t.is_close {
                if !t.self_closing {
                    depth += 1;
                }
            } else if depth == 0 {
                return Some(t.header_end);
            } else {
                depth -= 1;
            }
        }
        pos = t.header_end;
    }
    None
}

fn strip_dsml_markup(s: &str, swallow_unclosed: bool) -> String {
    if !(s.contains("DSML")
        || s.contains("<dsml:")
        || s.contains("</dsml:")
        || s.contains("<tool_call")
        || s.contains("</tool_call")
        || s.contains("<function_calls")
        || s.contains("</function_calls")
        || s.contains("<invoke")
        || s.contains("</invoke")
        || s.contains("tool▁call")
        || s.contains("tool▁output")
        || s.contains("tool▁sep")
        || s.contains("tool_call")
        || s.contains("<｜")
        || s.contains("</｜")
        || s.contains("｜D")
        || s.contains("<|DS")
        || s.contains("</|DS")
        || s.contains("<|tool_"))
    {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    while pos < s.len() {
        // Find the earliest tool-call / DSML marker (open or orphan close) from `pos`.
        let mut best: Option<(usize, u8)> = None; // (idx, kind: 0=dsml_open, 1=dsml_close, 2=xml_tc_open, 3=xml_tc_close, 4=legacy)
        if let Some((i, _)) = find_next_dsml_tag(s, pos, false) {
            best = Some((i, 0));
        }
        if let Some((i, _)) = find_next_dsml_tag(s, pos, true) {
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 1));
            }
        }
        if let Some(rel) = s[pos..].find("<tool_call") {
            let i = pos + rel;
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 2));
            }
        }
        if let Some(rel) = s[pos..].find("</tool_call>") {
            let i = pos + rel;
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 3));
            }
        }
        for pat in [
            "<｜tool▁calls▁begin｜>",
            "<|tool_calls_begin|>",
            "<｜tool▁call▁begin｜>",
            "<|tool_call_begin|>",
            "<｜tool▁calls▁end｜>",
            "<|tool_calls_end|>",
            "<｜tool▁call▁end｜>",
            "<|tool_call_end|>",
            "<｜tool▁outputs▁begin｜>",
            "<｜tool▁outputs▁end｜>",
            "<｜tool▁output▁begin｜>",
            "<｜tool▁output▁end｜>",
            "<｜tool▁sep｜>",
        ] {
            if let Some(rel) = s[pos..].find(pat) {
                let i = pos + rel;
                if best.map_or(true, |(b, _)| i < b) {
                    best = Some((i, 4));
                }
            }
        }
        if let Some(rel) = s[pos..].find("｜DSML｜") {
            let i = pos + rel;
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 5));
            }
        }
        // Plain XML Anthropic/Claude-style tool tags (`<function_calls>`, `<invoke ...>`, `</invoke>`, `</function_calls>`)
        for (pat, k) in [
            ("<function_calls>", 6u8),
            ("<function_calls ", 6u8),
            ("</function_calls>", 7u8),
            ("<invoke ", 8u8),
            ("<invoke>", 8u8),
            ("</invoke>", 9u8),
        ] {
            if let Some(rel) = s[pos..].find(pat) {
                let i = pos + rel;
                if best.map_or(true, |(b, _)| i < b) {
                    best = Some((i, k));
                }
            }
        }
        let Some((idx, kind)) = best else {
            out.push_str(&s[pos..]);
            break;
        };
        out.push_str(&s[pos..idx]);
        match kind {
            0 => {
                // Open DSML tag: delegate closed invoke/container spans to scope-aware `DsmlScanner`
                // while keeping the 0%-leak / 0-prose-swallow guarantee for bare or truncated tags.
                let Some((_, after_pfx)) = find_next_dsml_tag(s, idx, false) else {
                    break;
                };
                let Some(gt_rel) = s[after_pfx..].find('>') else {
                    break;
                };
                let header_end = after_pfx + gt_rel;
                let body_start = header_end + 1;
                let trimmed_hdr = s[after_pfx..header_end].trim();
                let word_end = trimmed_hdr
                    .find(|c: char| c.is_whitespace() || c == '/')
                    .unwrap_or(trimmed_hdr.len());
                let tag_word = trimmed_hdr[..word_end].to_ascii_lowercase();
                let self_closing = trimmed_hdr.ends_with('/');
                let backtick_quoted = idx > 0
                    && s.as_bytes()[idx - 1] == b'`'
                    && s.as_bytes().get(body_start) == Some(&b'`');
                let after_ws = body_start + (s[body_start..].len() - s[body_start..].trim_start().len());
                let imm_dsml = find_next_dsml_tag(s, after_ws, false).map_or(false, |(i, _)| i == after_ws);
                if self_closing || backtick_quoted {
                    // Self-closing tag or inline Markdown backtick-quoted mention (e.g.
                    // `` `<｜DSML｜ parameter name="command">` ... `</｜DSML｜ parameter>` ``):
                    // strip only the tag header so prose between two quoted mentions is never swallowed.
                    pos = body_start;
                } else if is_container_alias(&tag_word) {
                    if let Some(end) = scan_dsml_block_end(s, idx) {
                        pos = end;
                    } else if swallow_unclosed && imm_dsml {
                        pos = s.len();
                    } else {
                        pos = body_start;
                    }
                } else if is_invoke_alias(&tag_word) {
                    if let Some(end) = scan_dsml_block_end(s, idx) {
                        pos = end;
                    } else if swallow_unclosed && (imm_dsml || s[after_ws..].starts_with('{')) {
                        pos = s.len();
                    } else {
                        pos = body_start;
                    }
                } else if is_param_alias(&tag_word) {
                    // Issue #50 parity: closed parameter blocks strip completely, while unmatched
                    // inline `<｜DSML｜ parameter ...>` mentions strip tag-only so non-streaming
                    // matches `StreamToolParser::new_suppress()` without swallowing trailing prose.
                    pos = if let Some(close_end) = find_depth_matched_dsml_end(s, body_start, is_param_alias) {
                        close_end
                    } else {
                        body_start
                    };
                } else {
                    pos = body_start;
                }
            }
            1 => {
                // Orphan DSML closing tag: always strip through '>'.
                let Some((_, after_pfx)) = find_next_dsml_tag(s, idx, true) else {
                    break;
                };
                if let Some(gt_rel) = s[after_pfx..].find('>') {
                    pos = after_pfx + gt_rel + 1;
                } else {
                    break;
                }
            }
            2 => {
                let open_end = s[idx..].find('>').map(|r| idx + r + 1);
                if let Some(rel_end) = s[idx..].find("</tool_call>") {
                    pos = idx + rel_end + "</tool_call>".len();
                } else if let Some(oe) = open_end {
                    let after = s[oe..].trim_start();
                    if swallow_unclosed && (after.starts_with('{') || after.starts_with('<')) {
                        break;
                    }
                    pos = oe;
                } else if swallow_unclosed {
                    break;
                } else {
                    pos = idx + "<tool_call".len();
                }
            }
            3 => {
                pos = idx + "</tool_call>".len();
            }
            5 => {
                // Bare DeepSeek token 128825 (`｜DSML｜`) without leading `<`: strip only the marker.
                pos = idx + "｜DSML｜".len();
            }
            6 => {
                // Plain XML `<function_calls>...</function_calls>` block: backtick-quoted
                // inline mentions strip tag-only; real XML/JSON blocks strip through the close
                // tag, while unclosed prose mentions never swallow trailing text.
                let open_end = s[idx..].find('>').map(|r| idx + r + 1);
                let backtick_quoted = open_end.map_or(false, |oe| {
                    idx > 0 && s.as_bytes()[idx - 1] == b'`' && s.as_bytes().get(oe) == Some(&b'`')
                });
                if backtick_quoted {
                    pos = open_end.unwrap();
                } else if let Some(oe) = open_end {
                    let after = s[oe..].trim_start();
                    let body_is_xml_or_json = after.is_empty() || after.starts_with('<') || after.starts_with('{');
                    if body_is_xml_or_json {
                        if let Some(rel_end) = s[oe..].find("</function_calls>") {
                            pos = oe + rel_end + "</function_calls>".len();
                        } else if swallow_unclosed && (after.starts_with("<invoke") || after.starts_with('{')) {
                            break;
                        } else {
                            pos = oe;
                        }
                    } else {
                        pos = oe;
                    }
                } else if swallow_unclosed {
                    break;
                } else {
                    pos = idx + "<function_calls".len();
                }
            }
            7 => {
                pos = idx + "</function_calls>".len();
            }
            8 => {
                // Plain XML `<invoke name="...">...</invoke>` tool call: backtick-quoted inline
                // mentions strip tag-only; real `<parameter>`/`{` blocks strip through `</invoke>`,
                // while unclosed inline prose mentions strip tag-only without truncating the answer.
                let open_end = s[idx..].find('>').map(|r| idx + r + 1);
                let backtick_quoted = open_end.map_or(false, |oe| {
                    idx > 0 && s.as_bytes()[idx - 1] == b'`' && s.as_bytes().get(oe) == Some(&b'`')
                });
                if backtick_quoted {
                    pos = open_end.unwrap();
                } else if let Some(oe) = open_end {
                    let after = s[oe..].trim_start();
                    let body_is_xml_or_json = after.is_empty() || after.starts_with('<') || after.starts_with('{');
                    if body_is_xml_or_json {
                        if let Some(rel_end) = s[oe..].find("</invoke>") {
                            pos = oe + rel_end + "</invoke>".len();
                        } else if swallow_unclosed && (after.starts_with("<parameter") || after.starts_with('{')) {
                            break;
                        } else {
                            pos = oe;
                        }
                    } else {
                        pos = oe;
                    }
                } else if swallow_unclosed {
                    break;
                } else {
                    pos = idx + "<invoke".len();
                }
            }
            9 => {
                pos = idx + "</invoke>".len();
            }
            _ => {
                // Legacy DeepSeek tool call/output block or marker: always strip (0% leak).
                let rest = &s[idx..];
                if rest.starts_with("<｜tool▁outputs▁begin｜>") {
                    if let Some(rel) = rest.find("<｜tool▁outputs▁end｜>") {
                        pos = idx + rel + "<｜tool▁outputs▁end｜>".len();
                    } else if let Some(gt) = rest.find('>') {
                        pos = idx + gt + 1;
                    } else {
                        break;
                    }
                } else if rest.starts_with("<｜tool▁output▁begin｜>") {
                    if let Some(rel) = rest.find("<｜tool▁output▁end｜>") {
                        pos = idx + rel + "<｜tool▁output▁end｜>".len();
                    } else if let Some(gt) = rest.find('>') {
                        pos = idx + gt + 1;
                    } else {
                        break;
                    }
                } else if rest.starts_with("<｜tool▁calls▁begin｜>") || rest.starts_with("<|tool_calls_begin|>") {
                    if let Some(rel) = rest.find("<｜tool▁calls▁end｜>") {
                        pos = idx + rel + "<｜tool▁calls▁end｜>".len();
                    } else if let Some(rel) = rest.find("<|tool_calls_end|>") {
                        pos = idx + rel + "<|tool_calls_end|>".len();
                    } else if let Some(gt) = rest.find('>') {
                        let after = rest[gt + 1..].trim_start();
                        if swallow_unclosed && (after.starts_with('{') || after.starts_with('<')) {
                            break;
                        }
                        pos = idx + gt + 1;
                    } else {
                        break;
                    }
                } else if rest.starts_with("<｜tool▁call▁begin｜>") || rest.starts_with("<|tool_call_begin|>") {
                    if let Some(rel) = rest.find("<｜tool▁call▁end｜>") {
                        pos = idx + rel + "<｜tool▁call▁end｜>".len();
                    } else if let Some(rel) = rest.find("<|tool_call_end|>") {
                        pos = idx + rel + "<|tool_call_end|>".len();
                    } else if let Some(gt) = rest.find('>') {
                        let after = rest[gt + 1..].trim_start();
                        if swallow_unclosed && (after.starts_with('{') || after.starts_with('<')) {
                            break;
                        }
                        pos = idx + gt + 1;
                    } else {
                        break;
                    }
                } else if let Some(gt) = rest.find('>') {
                    pos = idx + gt + 1;
                } else {
                    break;
                }
            }
        }
    }
    // Scrub any trailing partial DSML / legacy DeepSeek tool prefix truncated at EOS/max_tokens
    // (e.g. `<｜DS`, `</｜DS`, `<|DSML`, `<｜tool▁`, `<|tool_`) so partial markers NEVER leak.
    const PARTIAL_DSML_TAIL: &[&str] = &[
        "<｜DSML｜",
        "</｜DSML｜",
        "｜DSML｜",
        "<|DSML|",
        "</|DSML|",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁outputs▁begin｜>",
        "<｜tool▁outputs▁end｜>",
        "<｜tool▁output▁begin｜>",
        "<｜tool▁output▁end｜>",
        "<｜tool▁sep｜>",
        "<|tool_calls_begin|>",
        "<|tool_call_begin|>",
        "<|tool_calls_end|>",
        "<|tool_call_end|>",
        "<dsml:",
        "</dsml:",
        "<tool_call>",
        "</tool_call>",
        "<function_calls>",
        "</function_calls>",
        "<invoke ",
        "<invoke>",
        "</invoke>",
    ];
    let mut trim_end = out.len();
    let ob = out.as_bytes();
    for trig in PARTIAL_DSML_TAIL {
        let tb = trig.as_bytes();
        let min_k = if trig.starts_with("<｜") || trig.starts_with("</｜") || trig.starts_with("｜") { 4 } else { 3 };
        let max_k = trim_end.min(tb.len().saturating_sub(1));
        for k in (min_k..=max_k).rev() {
            let st = trim_end - k;
            if out.is_char_boundary(st) && &ob[st..trim_end] == &tb[..k] {
                trim_end = st;
                break;
            }
        }
    }
    out.truncate(trim_end);
    out
}

pub(crate) const NO_TOOLS_SUPPRESS_FALLBACK: &str =
    "No tools are enabled for this request, so I cannot execute tool calls directly. Please enable the required tools or run the command manually.";

/// Non-streaming `!has_tools` sanitizer: strips all hallucinated DSML / XML / legacy tool blocks
/// and degrades cleanly to a concise plain-text explanation whenever stripping either emptied the
/// answer or terminated the turn directly on a stripped tool call (no trailing prose after it).
pub(crate) fn strip_dsml_no_tools_content(s: &str) -> String {
    let cleaned = strip_dsml_tool_blocks(s);
    if cleaned.len() >= s.len() {
        return cleaned;
    }
    if cleaned.is_empty() && !s.trim().is_empty() {
        return NO_TOOLS_SUPPRESS_FALLBACK.to_string();
    }
    let orig_tr = s.trim_end();
    let cl_tr = cleaned.trim_end();
    let cl_last_word = cl_tr.split_whitespace().last().unwrap_or("");
    if !cl_last_word.is_empty() && !orig_tr.ends_with(cl_last_word) {
        format!("{cl_tr}\n\n{NO_TOOLS_SUPPRESS_FALLBACK}")
    } else {
        cleaned
    }
}

/// Non-streaming wrapper that strips DSML / tool-call blocks and trims outer whitespace when
/// at least one span was removed. Streaming paths must call `strip_dsml_tool_blocks_preserve_ws`.
pub(crate) fn strip_dsml_tool_blocks(s: &str) -> String {
    let out = strip_dsml_tool_blocks_preserve_ws(s);
    if out.len() == s.len() {
        out
    } else {
        out.trim().to_string()
    }
}

/// Non-streaming `hit_length` sanitizer (Issue #53): strips partial tool blocks AND scrubs a
/// trailing lone `<` at start-of-string or right after `\n`/`\r` (truncated first byte of a
/// `<｜DSML｜` / `<tool_call>` open tag at small `max_tokens`), collapsing whitespace-only residue
/// to `""` to match `StreamToolParser::finish_with_length(true)` byte-for-byte.
pub(crate) fn strip_dsml_tool_blocks_for_hit_length(s: &str) -> String {
    let mut out = strip_dsml_tool_blocks_preserve_ws(s);
    let mut scrubbed = out.len() != s.len();
    if out.ends_with('<') {
        let lt_pos = out.len() - 1;
        if lt_pos == 0 || matches!(out.as_bytes()[lt_pos - 1], b'\n' | b'\r') {
            out.truncate(lt_pos);
            scrubbed = true;
        }
    }
    if out.trim().is_empty() {
        String::new()
    } else if scrubbed {
        out.trim().to_string()
    } else {
        out
    }
}

// ===================== Scope-aware DSML block scanner =====================
//
// DSML has no escape syntax, so a parameter value may contain text that is
// byte-identical to structural tags (heredocs, tokenizer examples, ...). The
// old parsing treated every tag-shaped substring as structure, which truncated
// values at literal closing tags, silently dropped parameters, and leaked the
// remainder as prose. This module implements one scope-aware grammar shared by
// the streaming parser and the non-streaming parsers:
//
//  R1  Inside an invoke body only these tags occupy structural positions:
//      a `parameter` open tag, an `invoke`-family close tag, and a
//      `calls`-family close tag (defensive container end). Every other
//      tag-shaped span is value text.
//  R2  A parameter value ends at a `close parameter` candidate that passes a
//      structural-successor lookahead (next structural token after skipping
//      whitespace is a `parameter` open, an `invoke`-family close, or a
//      `calls`-family close, or end-of-text). Candidates failing lookahead are
//      literal value text.
//  R2a Depth counting: every `parameter`-shaped open tag inside a value bumps
//      a depth counter; a close candidate with depth > 0 is literal.
//  R2b Fallback: if the depth channel reaches the end of the value without an
//      accepted terminator, a pure-lookahead channel (ignoring open-tag depth)
//      re-runs over the value; the first candidate passing lookahead terminates
//      it and everything before it is kept byte-exact.
//  R2c Streaming "end of text" = current buffer end: a candidate whose
//      lookahead cannot be resolved yet stays pending until the next chunk.
//  R3  An invoke block is accepted only when its `invoke` close appears at a
//      structural position; a missing close, an unterminated value, or a
//      non-empty body yielding zero parameters is an explicit failure.

/// Explicit tool-parse failure. `code` is a stable machine-readable kind,
/// `detail` a human-readable one-liner. Surfaced to clients through each
/// protocol's standard error envelope (see `TOOL_PARSE_ERROR_CODE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolParseFailure {
    pub code: &'static str,
    pub detail: String,
}

impl ToolParseFailure {
    pub(crate) fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self { code, detail: detail.into() }
    }
}

// Structured DSML tool-call parse failure kinds:
pub(crate) const FAIL_PARAM_UNTERMINATED: &str = "dsml_param_unterminated"; // R2 dual-channel failure
pub(crate) const FAIL_INVOKE_UNCLOSED: &str = "dsml_invoke_unclosed"; // invoke close missing at end of text
pub(crate) const FAIL_BODY_NO_PARAMS: &str = "dsml_body_no_params"; // non-empty body, zero parameters
pub(crate) const FAIL_MALFORMED_STRUCTURE: &str = "dsml_malformed_structure"; // other structural damage / cap

/// Single wire code surfaced to clients when a tool-call parse fails.
pub(crate) const TOOL_PARSE_ERROR_CODE: &str = "tool_parse_error";

/// Three-state result of the unified tool-call parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolParseOutcome {
    Parsed { output: ParsedToolOutput },
    Failed { failure: ToolParseFailure },
    None,
}

/// Result of a one-shot DSML block scan from a known block start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DsmlBlockScan {
    Complete {
        block_end: usize,
        calls: Vec<ParsedToolCall>,
        hybrid_inner: Option<(usize, usize)>,
    },
    Incomplete,
    Ambiguous { failure: ToolParseFailure },
}

/// Whether "end of text" means the end of the whole string (non-streaming /
/// EOS re-scan) or merely the current buffer end (streaming, more chunks may
/// follow — R2c keeps ambiguous candidates pending instead of resolving them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DsmlScanMode {
    Eof,
    BufferEnd,
}

/// Incremental feed result of `DsmlScanner`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DsmlStep {
    /// Nothing final yet; more input required (the only legal waiting state is
    /// a pending R2c candidate or an unresolved tag header).
    Wait,
    /// Bytes `[..drain_to]` are final and may be drained; `calls` are newly
    /// completed calls; `block_done` signals the whole block finished.
    Step { drain_to: usize, calls: Vec<ParsedToolCall>, block_done: bool },
    /// Definitive structural failure (only possible in `Eof` mode).
    Failed { failure: ToolParseFailure },
}

const DSML_INVOKE_ALIASES: [&str; 3] = ["invoke", "call", "function"];
const DSML_CONTAINER_ALIASES: [&str; 3] = ["function_calls", "calls", "tool_calls"];
const DSML_PARAM_ALIASES: [&str; 3] = ["parameter", "param", "arg"];

pub(crate) fn is_invoke_alias(w: &str) -> bool {
    DSML_INVOKE_ALIASES.contains(&w)
}
pub(crate) fn is_container_alias(w: &str) -> bool {
    DSML_CONTAINER_ALIASES.contains(&w)
}
pub(crate) fn is_param_alias(w: &str) -> bool {
    DSML_PARAM_ALIASES.contains(&w)
}

/// A parsed DSML tag at a known offset.
#[derive(Debug, Clone)]
pub(crate) struct DsmlTag {
    /// Offset just after the tag's closing `>`.
    header_end: usize,
    /// Trimmed header text (between the tag-name prefix and `>`).
    header: String,
    word: String,
    self_closing: bool,
    is_close: bool,
}

/// Parses a DSML tag exactly at `pos` (must start with a DSML open/close
/// prefix). Returns `None` when `pos` is not a DSML tag or the tag header has
/// no `>` yet.
pub(crate) fn dsml_tag_at(s: &str, pos: usize) -> Option<DsmlTag> {
    let (is_close, pfx_len) = if let Some(p) = DSML_CLOSE_PREFIXES.iter().find(|p| s[pos..].starts_with(**p)) {
        (true, p.len())
    } else if let Some(p) = DSML_OPEN_PREFIXES.iter().find(|p| s[pos..].starts_with(**p)) {
        (false, p.len())
    } else {
        return None;
    };
    let after = pos + pfx_len;
    let gt_rel = s[after..].find('>')?;
    let hdr = s[after..after + gt_rel].trim();
    let word_end = hdr.find(|c: char| c.is_whitespace() || c == '/').unwrap_or(hdr.len());
    Some(DsmlTag {
        header_end: after + gt_rel + 1,
        header: hdr.to_string(),
        word: hdr[..word_end].to_ascii_lowercase(),
        self_closing: hdr.ends_with('/'),
        is_close,
    })
}

/// Earliest DSML tag (open or close) at/after `from`.
pub(crate) fn find_next_dsml_tag_any(s: &str, from: usize) -> Option<usize> {
    let o = find_next_dsml_tag(s, from, false).map(|(i, _)| i);
    let c = find_next_dsml_tag(s, from, true).map(|(i, _)| i);
    match (o, c) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// R2 structural-successor lookahead result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lookahead {
    /// Next structural token is a `parameter` open, `invoke`-family close, or
    /// `calls`-family close (or end-of-text in `Eof` mode): the close
    /// parameter candidate is a true terminator.
    Accept,
    /// Next token is plain text / any other tag: the candidate is literal.
    Reject,
    /// Buffer end reached before a structural token (streaming only): wait.
    NeedMore,
}

pub(crate) fn structural_lookahead(s: &str, after: usize, mode: DsmlScanMode) -> Lookahead {
    let mut p = after;
    while p < s.len() && s.as_bytes()[p].is_ascii_whitespace() {
        p += 1;
    }
    if p >= s.len() {
        return if mode == DsmlScanMode::Eof { Lookahead::Accept } else { Lookahead::NeedMore };
    }
    match dsml_tag_at(s, p) {
        Some(t) if t.is_close && (is_invoke_alias(&t.word) || is_container_alias(&t.word)) => Lookahead::Accept,
        Some(t) if !t.is_close && is_param_alias(&t.word) => Lookahead::Accept,
        Some(_) => Lookahead::Reject,
        // Not a complete tag here: in BufferEnd (streaming) mode, a partial prefix
        // such as `<`, `</`, or `<｜DS` (e.g. DeepSeek-V4.1 splitting `</` and `｜DSML｜`)
        // OR a full DSML prefix still awaiting `>` may resolve on the next chunk.
        None => {
            let tail = &s[p..];
            let starts_or_partial_dsml = DSML_OPEN_PREFIXES
                .iter()
                .chain(DSML_CLOSE_PREFIXES.iter())
                .any(|pfx| tail.starts_with(*pfx) || pfx.starts_with(tail));
            if starts_or_partial_dsml && mode == DsmlScanMode::BufferEnd {
                Lookahead::NeedMore
            } else {
                Lookahead::Reject
            }
        }
    }
}

/// R2b pure-lookahead channel over a closed value region: ignores open-tag
/// depth; the first close-parameter candidate whose structural lookahead
/// passes terminates the value. Returns `(value_end, after_candidate)` or
/// `None` when no candidate can be accepted.
fn r2b_scan_value(s: &str, from: usize) -> Option<(usize, usize)> {
    let mut pos = from;
    while let Some(ts) = find_next_dsml_tag_any(s, pos) {
        let t = dsml_tag_at(s, ts)?;
        if t.is_close && is_param_alias(&t.word) {
            if structural_lookahead(s, t.header_end, DsmlScanMode::Eof) == Lookahead::Accept {
                return Some((ts, t.header_end));
            }
        }
        pos = t.header_end;
    }
    None
}

/// One-shot R2 value scan (Eof semantics): returns the value end offset (the
/// start of the accepted close-parameter candidate) or `Err` when neither the
/// depth channel nor the R2b fallback finds a terminator.
fn scan_param_value_one(s: &str, from: usize) -> Result<usize, ()> {
    // R2a primary channel.
    let mut depth = 0usize;
    let mut pos = from;
    while let Some(ts) = find_next_dsml_tag_any(s, pos) {
        let Some(t) = dsml_tag_at(s, ts) else { break };
        if !t.is_close && is_param_alias(&t.word) && !t.self_closing {
            depth += 1;
            pos = t.header_end;
            continue;
        }
        if t.is_close && is_param_alias(&t.word) {
            if depth > 0 {
                depth -= 1;
                pos = t.header_end;
                continue;
            }
            if structural_lookahead(s, t.header_end, DsmlScanMode::Eof) == Lookahead::Accept {
                return Ok(ts);
            }
            pos = t.header_end;
            continue;
        }
        pos = t.header_end;
    }
    // R2b fallback channel.
    r2b_scan_value(s, from).map(|(ve, _)| ve).ok_or(())
}

/// True when `s[start..]` (after optional whitespace) begins with a DSML
/// invoke/container open tag — i.e. a real block start worth scanning.
pub(crate) fn dsml_block_startable(s: &str, start: usize) -> bool {
    let mut p = start;
    while p < s.len() && s.as_bytes()[p].is_ascii_whitespace() {
        p += 1;
    }
    match dsml_tag_at(s, p) {
        Some(t) if !t.is_close && (is_invoke_alias(&t.word) || is_container_alias(&t.word)) => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsmlPhase {
    BlockStart,
    InvokeBody,
    ParamValue,
    ContainerBody,
}

/// Incremental live tool-call stream events emitted by `DsmlScanner` / `StreamToolParser`
/// as `<｜DSML｜invoke>` parameters arrive token-by-token (so large `write_file` / `edit_file`
/// calls stream their header & JSON argument deltas live instead of buffering silently).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LiveToolEvent {
    Start { name: String },
    ArgsDelta(String),
    End(ParsedToolCall),
}

#[derive(Debug, Clone)]
struct LiveParamState {
    name: String,
    string_attr: Option<String>,
    /// True only for explicit `string="true"` where JSON value is unconditionally `"json_escape(raw)"`.
    streaming_string: bool,
    /// Absolute byte offset in the scanner buffer up to which raw value bytes have been emitted.
    emitted_to: usize,
}

/// Incremental, O(N) DSML block scanner (streaming integration). Mirrors the
/// one-shot rules above exactly; the chunk-invariance fuzz test pins the
/// equivalence: any chunking of a block yields the same calls as a whole-block
/// scan. All offsets are absolute into the fed buffer; after the caller drains
/// `k` leading bytes it must call `rebase(k)`.
#[derive(Debug, Clone)]
pub(crate) struct DsmlScanner {
    phase: DsmlPhase,
    in_container: bool,
    fname: String,
    body_start: usize,
    container_body_start: usize,
    value_start: usize,
    param_depth: usize,
    cursor: usize,
    /// R2c: close-parameter candidate awaiting lookahead resolution
    /// `(tag_start, header_end)`.
    pending_candidate: Option<(usize, usize)>,
    /// Tag header currently awaiting its `>` (`(tag_start, after_prefix)`).
    hdr_pending: Option<(usize, usize)>,
    hybrid_inner: Option<(usize, usize)>,
    container_emitted_structural: bool,
    /// When true, finds the scope-aware end offset of a DSML block without validating/parsing
    /// parameter bodies (used by `strip_dsml_tool_blocks_preserve_ws`).
    strip_mode: bool,
    /// Set in `strip_mode` when a block finishes only because `Eof` arrived without a matching
    /// closing tag, so `scan_dsml_block_end` can distinguish truncated/bare tags from real blocks.
    eof_unclosed: bool,
    /// Strip-mode nesting counters preventing repeated same-class opening tags (e.g.
    /// `<calls> keep <calls> inner </calls>`) from closing the outer tag early and swallowing prose.
    container_depth: usize,
    invoke_depth: usize,
    /// True once at least one nested DSML tag (e.g. `parameter`) was seen inside the current
    /// `InvokeBody`; distinguishes genuine truncated invokes from isolated inline prose mentions.
    saw_body_tag: bool,
    /// Opt-in live incremental tool-call streaming (used by SSE handlers).
    live_stream: bool,
    live_started: bool,
    live_param_count: usize,
    live_param: Option<LiveParamState>,
    live_events: Vec<LiveToolEvent>,
}

impl DsmlScanner {
    pub fn new() -> Self {
        Self {
            phase: DsmlPhase::BlockStart,
            in_container: false,
            fname: String::new(),
            body_start: 0,
            container_body_start: 0,
            value_start: 0,
            param_depth: 0,
            cursor: 0,
            pending_candidate: None,
            hdr_pending: None,
            hybrid_inner: None,
            container_emitted_structural: false,
            strip_mode: false,
            eof_unclosed: false,
            container_depth: 0,
            invoke_depth: 0,
            saw_body_tag: false,
            live_stream: false,
            live_started: false,
            live_param_count: 0,
            live_param: None,
            live_events: Vec::new(),
        }
    }

    pub(crate) fn new_live() -> Self {
        let mut sc = Self::new();
        sc.live_stream = true;
        sc
    }

    pub(crate) fn is_live_started(&self) -> bool {
        self.live_started
    }

    pub(crate) fn take_live_events(&mut self) -> Vec<LiveToolEvent> {
        std::mem::take(&mut self.live_events)
    }

    fn emit_live_open_invoke(&mut self) {
        if self.live_stream && !self.strip_mode && !self.live_started {
            self.live_started = true;
            self.live_param_count = 0;
            self.live_events.push(LiveToolEvent::Start { name: self.fname.clone() });
            self.live_events.push(LiveToolEvent::ArgsDelta("{".to_string()));
        }
    }

    fn flush_live_param_prefix(&mut self, s: &str, up_to: usize) {
        if !self.live_stream || self.strip_mode || self.param_depth > 0 {
            return;
        }
        let Some(lp) = self.live_param.as_mut() else { return };
        if !lp.streaming_string || up_to <= lp.emitted_to || up_to > s.len() {
            return;
        }
        let mut safe_end = up_to;
        while safe_end > lp.emitted_to && !s.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end > lp.emitted_to {
            let chunk = json_escape(&s[lp.emitted_to..safe_end]);
            lp.emitted_to = safe_end;
            if !chunk.is_empty() {
                self.live_events.push(LiveToolEvent::ArgsDelta(chunk));
            }
        }
    }

    fn finish_live_param(&mut self, s: &str, value_end: usize) {
        if !self.live_stream || self.strip_mode {
            self.live_param = None;
            return;
        }
        let Some(lp) = self.live_param.take() else { return };
        if lp.streaming_string {
            let mut tail = String::new();
            if value_end > lp.emitted_to && value_end <= s.len() {
                tail.push_str(&json_escape(&s[lp.emitted_to..value_end]));
            }
            tail.push('"');
            self.live_events.push(LiveToolEvent::ArgsDelta(tail));
        } else {
            let raw_val = if self.value_start <= value_end && value_end <= s.len() {
                &s[self.value_start..value_end]
            } else {
                ""
            };
            let json_v = dsml_param_value_to_json(raw_val, lp.string_attr.as_deref());
            let comma = if self.live_param_count > 0 { "," } else { "" };
            self.live_events.push(LiveToolEvent::ArgsDelta(format!(
                "{comma}\"{}\":{json_v}",
                json_escape(&lp.name)
            )));
            self.live_param_count += 1;
        }
    }

    /// Shift all absolute offsets after the caller drained `k` leading bytes.
    pub(crate) fn rebase(&mut self, k: usize) {
        self.cursor = self.cursor.saturating_sub(k);
        self.body_start = self.body_start.saturating_sub(k);
        self.container_body_start = self.container_body_start.saturating_sub(k);
        self.value_start = self.value_start.saturating_sub(k);
        if let Some(lp) = self.live_param.as_mut() {
            lp.emitted_to = lp.emitted_to.saturating_sub(k);
        }
        if let Some((a, b)) = self.pending_candidate.as_mut() {
            *a = a.saturating_sub(k);
            *b = b.saturating_sub(k);
        }
        if let Some((a, b)) = self.hdr_pending.as_mut() {
            *a = a.saturating_sub(k);
            *b = b.saturating_sub(k);
        }
        if let Some((a, b)) = self.hybrid_inner.as_mut() {
            *a = a.saturating_sub(k);
            *b = b.saturating_sub(k);
        }
    }

    /// R2c pending candidate position (observability + the "only waiting
    /// state" invariant asserted by tests).
    #[cfg(test)]
    pub(crate) fn pending_candidate(&self) -> Option<usize> {
        self.pending_candidate.map(|(a, _)| a)
    }

    /// Hybrid JSON body span inside a completed calls container (only when no
    /// structural invoke succeeded inside the container).
    pub(crate) fn hybrid_inner(&self) -> Option<(usize, usize)> {
        if self.container_emitted_structural {
            None
        } else {
            self.hybrid_inner
        }
    }

    /// Bytes accumulated in `buf_len` while waiting for a tag header's `>`
    /// (enforces the 16 KiB header-cap guard).
    pub(crate) fn hdr_pending_bytes(&self, buf_len: usize) -> Option<usize> {
        self.hdr_pending.map(|(start, _)| buf_len.saturating_sub(start))
    }

    /// Advances `self.cursor` near `s.len()` on a `None` scan in `BufferEnd` mode
    /// while preserving enough overlap for split DSML prefixes, keeping streaming O(N).
    #[inline]
    fn advance_wait_watermark(&mut self, s: &str) {
        const MAX_DSML_PREFIX_BYTES: usize = 16;
        let mut c = s.len().saturating_sub(MAX_DSML_PREFIX_BYTES - 1);
        while c > self.cursor && !s.is_char_boundary(c) {
            c -= 1;
        }
        if c > self.cursor {
            self.cursor = c;
        }
    }

    fn fail(&self, code: &'static str, detail: impl Into<String>) -> DsmlStep {
        DsmlStep::Failed { failure: ToolParseFailure::new(code, detail) }
    }

    #[cfg(test)]
    pub(crate) fn feed(&mut self, s: &str, mode: DsmlScanMode) -> DsmlStep {
        self.feed_allowed(s, mode, &[])
    }

    /// Feed the buffer (absolute offsets). `mode` selects Eof vs BufferEnd
    /// semantics (R2c). Unoffered tool names (when `valid_tool_names` is non-empty)
    /// are dropped silently instead of raising a fatal parse error.
    pub(crate) fn feed_allowed(&mut self, s: &str, mode: DsmlScanMode, valid_tool_names: &[String]) -> DsmlStep {
        // Resolve a pending R2c candidate first.
        if let Some((ts, he)) = self.pending_candidate {
            match structural_lookahead(s, he, mode) {
                Lookahead::NeedMore => return DsmlStep::Wait,
                Lookahead::Accept => {
                    // Value terminated at the candidate; resume structural scan.
                    self.finish_live_param(s, ts);
                    self.pending_candidate = None;
                    self.param_depth = 0;
                    self.phase = DsmlPhase::InvokeBody;
                    self.cursor = he;
                }
                Lookahead::Reject => {
                    // Literal value text; keep scanning for the next candidate.
                    self.pending_candidate = None;
                    self.cursor = he;
                }
            }
        }
        loop {
            match self.phase {
                DsmlPhase::BlockStart => {
                    // Skip leading whitespace, then require an invoke/container
                    // open tag (caller pre-checks with `dsml_block_startable`).
                    while self.cursor < s.len() && s.as_bytes()[self.cursor].is_ascii_whitespace() {
                        self.cursor += 1;
                    }
                    let t = match self.parse_tag_at_cursor(s, mode) {
                        Ok(Some(t)) => t,
                        // Not a DSML tag here despite the startability
                        // pre-check: wait rather than spin (defensive).
                        Ok(None) => return DsmlStep::Wait,
                        Err(step) => return step,
                    };
                    if t.is_close || (!is_invoke_alias(&t.word) && !is_container_alias(&t.word)) {
                        return self.fail(FAIL_MALFORMED_STRUCTURE, "DSML block does not start with an invoke/calls tag");
                    }
                    let name_attr = extract_xml_attr(&t.header, "name")
                        .or_else(|| extract_xml_attr(&t.header, "function"))
                        .unwrap_or_default();
                    if is_container_alias(&t.word) {
                        self.in_container = true;
                        self.container_emitted_structural = false;
                        self.container_body_start = t.header_end;
                        self.cursor = t.header_end;
                        self.phase = DsmlPhase::ContainerBody;
                        let _ = name_attr;
                        continue;
                    }
                    // Invoke open tag.
                    self.in_container = false;
                    self.fname = name_attr;
                    self.body_start = t.header_end;
                    self.cursor = t.header_end;
                    self.saw_body_tag = false;
                    if t.self_closing {
                        // Self-closing invoke: a complete zero-argument call.
                        let call = ParsedToolCall { name: self.fname.clone(), arguments_json: "{}".to_string() };
                        let block_done = !self.in_container;
                        self.phase = if self.in_container { DsmlPhase::ContainerBody } else { DsmlPhase::BlockStart };
                        return DsmlStep::Step { drain_to: t.header_end, calls: vec![call], block_done };
                    }
                    self.phase = DsmlPhase::InvokeBody;
                    continue;
                }
                DsmlPhase::InvokeBody => {
                    let Some(ts) = find_next_dsml_tag_any(s, self.cursor) else {
                        if mode == DsmlScanMode::Eof {
                            if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                                return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                            }
                            // Issue #49: an isolated inline `<｜DSML｜ invoke ...>` mention in ordinary
                            // prose (standalone, zero nested parameter/DSML tags seen, non-empty plain
                            // prose immediately after `>` rather than `{` JSON or `<` markup) is NOT a
                            // truncated tool call — drain only the tag header so prose survives without 500.
                            if !self.in_container && !self.saw_body_tag && !self.strip_mode {
                                let body_tr = s[self.body_start..].trim_start();
                                if !body_tr.is_empty() && !body_tr.starts_with('{') && !body_tr.starts_with('<') {
                                    return DsmlStep::Step {
                                        drain_to: self.body_start,
                                        calls: vec![],
                                        block_done: true,
                                    };
                                }
                            }
                            return self.fail(FAIL_INVOKE_UNCLOSED, "invoke block ended without a closing invoke tag");
                        }
                        self.advance_wait_watermark(s);
                        return DsmlStep::Wait;
                    };
                    let Some(t) = dsml_tag_at(s, ts) else {
                        // Tag header incomplete: wait for `>` (cap guards runaway).
                        self.hdr_pending = Some((ts, ts));
                        if mode == DsmlScanMode::Eof {
                            if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                                return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                            }
                            return self.fail(FAIL_INVOKE_UNCLOSED, "DSML tag header never closed at end of text");
                        }
                        return DsmlStep::Wait;
                    };
                    self.hdr_pending = None;
                    self.cursor = t.header_end;
                    if self.strip_mode && !t.is_close && !t.self_closing {
                        if is_invoke_alias(&t.word) {
                            self.invoke_depth += 1;
                            continue;
                        }
                        if is_container_alias(&t.word) && self.in_container {
                            self.container_depth += 1;
                            continue;
                        }
                    }
                    if t.is_close
                        && (is_invoke_alias(&t.word)
                            || (is_container_alias(&t.word) && !self.in_container && !self.strip_mode))
                    {
                        if self.strip_mode && is_invoke_alias(&t.word) && self.invoke_depth > 0 {
                            self.invoke_depth -= 1;
                            continue;
                        }
                        // R3: invoke close at a structural position -> complete.
                        if self.strip_mode {
                            self.invoke_depth = 0;
                            if self.in_container {
                                self.phase = DsmlPhase::ContainerBody;
                                return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: false };
                            }
                            return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: true };
                        }
                        if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                            if self.in_container {
                                self.phase = DsmlPhase::ContainerBody;
                                return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: false };
                            }
                            return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: true };
                        }
                        // Issue #49: if a standalone `<invoke>` was immediately followed by an inline
                        // Markdown backtick (`` `<｜DSML｜ invoke name="bash">` ... `</｜DSML｜ invoke>` ``)
                        // with zero nested parameters, treat it as an inline prose mention rather than
                        // raising `FAIL_BODY_NO_PARAMS` (chunk-invariant across stream & non-stream).
                        if !self.in_container
                            && !self.saw_body_tag
                            && s.as_bytes().get(self.body_start) == Some(&b'`')
                        {
                            return DsmlStep::Step {
                                drain_to: self.body_start,
                                calls: vec![],
                                block_done: true,
                            };
                        }
                        let body = &s[self.body_start..ts];
                        return match parse_dsml_invoke_body(body) {
                            Ok(args_json) => {
                                let call = ParsedToolCall { name: self.fname.clone(), arguments_json: args_json };
                                let step_calls = if self.live_started {
                                    self.live_events.push(LiveToolEvent::ArgsDelta("}".to_string()));
                                    self.live_events.push(LiveToolEvent::End(call));
                                    self.live_started = false;
                                    self.live_param_count = 0;
                                    self.live_param = None;
                                    vec![]
                                } else {
                                    vec![call]
                                };
                                if self.in_container {
                                    self.container_emitted_structural = true;
                                    self.phase = DsmlPhase::ContainerBody;
                                    DsmlStep::Step { drain_to: t.header_end, calls: step_calls, block_done: false }
                                } else {
                                    DsmlStep::Step { drain_to: t.header_end, calls: step_calls, block_done: true }
                                }
                            }
                            Err(failure) => {
                                self.live_started = false;
                                self.live_param_count = 0;
                                self.live_param = None;
                                DsmlStep::Failed { failure }
                            }
                        };
                    }
                    if t.is_close && is_container_alias(&t.word) && self.in_container {
                        if self.strip_mode && self.container_depth > 0 {
                            self.container_depth -= 1;
                            continue;
                        }
                        // Defensive container end while inside an invoke body:
                        // accept the invoke as complete and end the block.
                        if self.strip_mode {
                            self.invoke_depth = 0;
                            return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: true };
                        }
                        if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                            return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: true };
                        }
                        let body = &s[self.body_start..ts];
                        return match parse_dsml_invoke_body(body) {
                            Ok(args_json) => {
                                self.container_emitted_structural = true;
                                let call = ParsedToolCall { name: self.fname.clone(), arguments_json: args_json };
                                let step_calls = if self.live_started {
                                    self.live_events.push(LiveToolEvent::ArgsDelta("}".to_string()));
                                    self.live_events.push(LiveToolEvent::End(call));
                                    self.live_started = false;
                                    self.live_param_count = 0;
                                    self.live_param = None;
                                    vec![]
                                } else {
                                    vec![call]
                                };
                                DsmlStep::Step { drain_to: t.header_end, calls: step_calls, block_done: true }
                            }
                            Err(failure) => {
                                self.live_started = false;
                                self.live_param_count = 0;
                                self.live_param = None;
                                DsmlStep::Failed { failure }
                            }
                        };
                    }
                    if !t.is_close && is_param_alias(&t.word) {
                        // Issue #49: if a standalone invoke tag had ordinary prose before a later
                        // inline parameter mention (e.g. "The tag `<invoke name="bash">` is followed
                        // by `<parameter ...>`"), drain only the earlier invoke header rather than
                        // entering ParamValue and failing with `dsml_param_unterminated`.
                        if !self.in_container && !self.saw_body_tag && !self.strip_mode {
                            let before_param = s[self.body_start..ts].trim();
                            if !before_param.is_empty() && !before_param.starts_with('{') {
                                return DsmlStep::Step {
                                    drain_to: self.body_start,
                                    calls: vec![],
                                    block_done: true,
                                };
                            }
                        }
                        self.saw_body_tag = true;
                        let live_ok = self.live_stream
                            && !self.strip_mode
                            && !self.fname.is_empty()
                            && dsml_name_allowed(&self.fname, valid_tool_names);
                        let pname = if live_ok {
                            extract_xml_attr(&t.header, "name").unwrap_or_default()
                        } else {
                            String::new()
                        };
                        let string_attr = if live_ok {
                            extract_xml_attr(&t.header, "string")
                        } else {
                            None
                        };
                        if t.self_closing {
                            if live_ok && !pname.is_empty() {
                                self.emit_live_open_invoke();
                                let v = if string_attr.as_deref().is_some_and(|x| x.eq_ignore_ascii_case("false")) {
                                    "null"
                                } else {
                                    "\"\""
                                };
                                let comma = if self.live_param_count > 0 { "," } else { "" };
                                self.live_events.push(LiveToolEvent::ArgsDelta(format!(
                                    "{comma}\"{}\":{v}",
                                    json_escape(&pname)
                                )));
                                self.live_param_count += 1;
                            }
                            continue; // zero-value parameter; body parser handles semantics
                        }
                        if live_ok && !pname.is_empty() {
                            self.emit_live_open_invoke();
                            let streaming_string = string_attr
                                .as_deref()
                                .is_some_and(|x| x.eq_ignore_ascii_case("true"));
                            if streaming_string {
                                let comma = if self.live_param_count > 0 { "," } else { "" };
                                self.live_events.push(LiveToolEvent::ArgsDelta(format!(
                                    "{comma}\"{}\":\"",
                                    json_escape(&pname)
                                )));
                                self.live_param_count += 1;
                            }
                            self.live_param = Some(LiveParamState {
                                name: pname,
                                string_attr,
                                streaming_string,
                                emitted_to: t.header_end,
                            });
                        } else {
                            self.live_param = None;
                        }
                        // Enter value scan (R2).
                        self.value_start = t.header_end;
                        self.param_depth = 0;
                        self.phase = DsmlPhase::ParamValue;
                        continue;
                    }
                    // Any other tag in structural position is ignorable junk (R1).
                    continue;
                }
                DsmlPhase::ParamValue => {
                    let Some(ts) = find_next_dsml_tag_any(s, self.cursor) else {
                        if mode == DsmlScanMode::Eof {
                            // R2b rescue over the whole remainder, else explicit failure (unless tool name is unoffered).
                            match r2b_scan_value(s, self.value_start) {
                                Some((ve, _)) => {
                                    self.finish_live_param(s, ve);
                                    self.param_depth = 0;
                                    self.phase = DsmlPhase::InvokeBody;
                                    self.cursor = ve;
                                    continue;
                                }
                                None => {
                                    if self.strip_mode {
                                        self.eof_unclosed = true;
                                        return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                                    }
                                    if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                                        return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                                    }
                                    return self.fail(
                                        FAIL_PARAM_UNTERMINATED,
                                        "parameter value never terminated at end of text",
                                    );
                                }
                            }
                        }
                        self.advance_wait_watermark(s);
                        self.flush_live_param_prefix(s, self.cursor);
                        return DsmlStep::Wait;
                    };
                    let Some(t) = dsml_tag_at(s, ts) else {
                        self.flush_live_param_prefix(s, ts);
                        self.hdr_pending = Some((ts, ts));
                        if mode == DsmlScanMode::Eof {
                            match r2b_scan_value(s, self.value_start) {
                                Some((ve, _)) => {
                                    self.finish_live_param(s, ve);
                                    self.param_depth = 0;
                                    self.phase = DsmlPhase::InvokeBody;
                                    self.cursor = ve;
                                    continue;
                                }
                                None => {
                                    if self.strip_mode {
                                        self.eof_unclosed = true;
                                        return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                                    }
                                    if !valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names) {
                                        return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                                    }
                                    return self.fail(
                                        FAIL_PARAM_UNTERMINATED,
                                        "parameter value never terminated at end of text",
                                    );
                                }
                            }
                        }
                        return DsmlStep::Wait;
                    };
                    self.hdr_pending = None;
                    if !t.is_close && is_param_alias(&t.word) && !t.self_closing {
                        // R2a: literal (or structural) non-self-closing open tag inside the value.
                        self.param_depth += 1;
                        self.cursor = t.header_end;
                        continue;
                    }
                    if t.is_close && is_param_alias(&t.word) {
                        if self.param_depth > 0 {
                            // R2a: matching literal close inside the value.
                            self.param_depth -= 1;
                            self.cursor = t.header_end;
                            continue;
                        }
                        // R2 candidate: structural-successor lookahead.
                        match structural_lookahead(s, t.header_end, mode) {
                            Lookahead::NeedMore => {
                                // R2c: the only legal waiting state.
                                self.flush_live_param_prefix(s, ts);
                                self.pending_candidate = Some((ts, t.header_end));
                                return DsmlStep::Wait;
                            }
                            Lookahead::Accept => {
                                self.finish_live_param(s, ts);
                                self.param_depth = 0;
                                self.phase = DsmlPhase::InvokeBody;
                                self.cursor = t.header_end;
                                continue;
                            }
                            Lookahead::Reject => {
                                // Literal close tag inside the value (R2).
                                self.cursor = t.header_end;
                                continue;
                            }
                        }
                    }
                    // R1: an invoke/calls close inside an unresolved parameter
                    // value is value text (a literal), NOT a structural close —
                    // balanced DSML examples inside values must survive byte-for-byte.
                    // R2b rescue still runs at end-of-text (Eof mode) when the depth
                    // channel never found a terminator. Other tags inside a value are
                    // literal text.
                    self.cursor = t.header_end;
                    continue;
                }
                DsmlPhase::ContainerBody => {
                    while self.cursor < s.len() && s.as_bytes()[self.cursor].is_ascii_whitespace() {
                        self.cursor += 1;
                    }
                    let Some(ts) = find_next_dsml_tag_any(s, self.cursor) else {
                        if mode == DsmlScanMode::Eof {
                            // Lenient: a container whose close tag never arrived
                            // still yields whatever complete invokes it held
                            // (plus a hybrid JSON body), matching the legacy
                            // parser's tolerance.
                            self.eof_unclosed = true;
                            self.hybrid_inner = Some((self.container_body_start, s.len()));
                            return DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true };
                        }
                        self.advance_wait_watermark(s);
                        return DsmlStep::Wait;
                    };
                    self.cursor = ts;
                    let Some(t) = dsml_tag_at(s, ts) else {
                        self.hdr_pending = Some((ts, ts));
                        return if mode == DsmlScanMode::Eof {
                            self.eof_unclosed = true;
                            self.hybrid_inner = Some((self.container_body_start, s.len()));
                            DsmlStep::Step { drain_to: s.len(), calls: vec![], block_done: true }
                        } else {
                            DsmlStep::Wait
                        };
                    };
                    self.hdr_pending = None;
                    self.cursor = t.header_end;
                    if self.strip_mode && !t.is_close && !t.self_closing && is_container_alias(&t.word) {
                        self.container_depth += 1;
                        continue;
                    }
                    if t.is_close && is_container_alias(&t.word) {
                        if self.strip_mode && self.container_depth > 0 {
                            self.container_depth -= 1;
                            continue;
                        }
                        // Container complete.
                        let inner = (self.container_body_start, ts);
                        return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: true }
                            .with_hybrid(self, inner);
                    }
                    if !t.is_close && is_invoke_alias(&t.word) {
                        // Nested invoke inside the container.
                        let name_attr = extract_xml_attr(&t.header, "name")
                            .or_else(|| extract_xml_attr(&t.header, "function"))
                            .unwrap_or_default();
                        self.fname = name_attr;
                        self.body_start = t.header_end;
                        if t.self_closing {
                            if self.strip_mode
                                || (!valid_tool_names.is_empty() && !dsml_name_allowed(&self.fname, valid_tool_names))
                            {
                                return DsmlStep::Step { drain_to: t.header_end, calls: vec![], block_done: false };
                            }
                            self.container_emitted_structural = true;
                            let call = ParsedToolCall { name: self.fname.clone(), arguments_json: "{}".to_string() };
                            return DsmlStep::Step { drain_to: t.header_end, calls: vec![call], block_done: false };
                        }
                        self.invoke_depth = 0;
                        self.saw_body_tag = false;
                        self.phase = DsmlPhase::InvokeBody;
                        continue;
                    }
                    // Junk inside the container (stray closes, parameter opens,
                    // unknown tags): skip and keep scanning.
                    continue;
                }
            }
        }
    }

    /// Parse a tag at the cursor, handling the incomplete-header wait state.
    /// Returns `Ok(None)` when the caller should `continue` (Wait already
    /// returned), `Ok(Some(tag))` on success.
    fn parse_tag_at_cursor(&self, s: &str, _mode: DsmlScanMode) -> Result<Option<DsmlTag>, DsmlStep> {
        // Cursor points at a non-whitespace byte; a DSML tag may still lack `>`.
        let is_dsml_prefix = DSML_OPEN_PREFIXES.iter().any(|p| s[self.cursor..].starts_with(*p))
            || DSML_CLOSE_PREFIXES.iter().any(|p| s[self.cursor..].starts_with(*p));
        if !is_dsml_prefix {
            return Ok(None); // not a DSML tag here (caller pre-checked startability)
        }
        match dsml_tag_at(s, self.cursor) {
            Some(t) => Ok(Some(t)),
            None => Err(DsmlStep::Wait), // header awaiting `>`; cap guards it
        }
    }
}

impl DsmlStep {
    fn with_hybrid(self, sc: &mut DsmlScanner, inner: (usize, usize)) -> DsmlStep {
        sc.hybrid_inner = Some(inner);
        self
    }
}

/// Scope-aware end offset (exclusive) for stripping a closed DSML invoke/container block starting
/// at `start`. Reuses `DsmlScanner` (R1/R2/R2a/R2b) so literal tags inside parameter values never
/// truncate or swallow surrounding prose; returns `None` when no matching structural close tag was
/// found so callers can distinguish bare/truncated tags from real blocks.
fn scan_dsml_block_end(s: &str, start: usize) -> Option<usize> {
    let mut sc = DsmlScanner::new();
    sc.strip_mode = true;
    sc.cursor = start;
    loop {
        match sc.feed_allowed(s, DsmlScanMode::Eof, &[]) {
            DsmlStep::Wait | DsmlStep::Failed { .. } => return None,
            DsmlStep::Step { drain_to, block_done, .. } => {
                if block_done {
                    return if sc.eof_unclosed {
                        None
                    } else {
                        Some(drain_to.min(s.len()))
                    };
                }
            }
        }
    }
}

/// One-shot scope-aware scan of a DSML block starting at `start`.
pub(crate) fn scan_dsml_block(s: &str, start: usize, mode: DsmlScanMode, valid_tool_names: &[String]) -> DsmlBlockScan {
    let mut sc = DsmlScanner::new();
    sc.cursor = start;
    let mut all_calls: Vec<ParsedToolCall> = Vec::new();
    loop {
        match sc.feed_allowed(s, mode, valid_tool_names) {
            DsmlStep::Wait => return DsmlBlockScan::Incomplete,
            DsmlStep::Failed { failure } => return DsmlBlockScan::Ambiguous { failure },
            DsmlStep::Step { drain_to, calls, block_done } => {
                all_calls.extend(calls);
                if block_done {
                    return DsmlBlockScan::Complete {
                        block_end: drain_to,
                        calls: all_calls,
                        hybrid_inner: sc.hybrid_inner(),
                    };
                }
                // Mid-block (container invoke boundary): continue in place.
            }
        }
    }
}

/// True when a parsed call's tool name may execute (empty allow-list = all).
pub(crate) fn dsml_name_allowed(name: &str, valid_tool_names: &[String]) -> bool {
    !name.is_empty() && (valid_tool_names.is_empty() || valid_tool_names.iter().any(|n| n == name))
}

/// Split a canonical DSML block string into `(start, end, is_structural)` regions
/// for the tokenizer using the exact same R2a + R2b scanner (`scan_param_value_one`):
/// structural tags become `true` and encode as `TOK_DSML`, while parameter values
/// (including look-alike DSML literals and R2b-rescued unpaired opens) stay literal BPE.
pub(crate) fn dsml_token_regions(s: &str) -> Vec<(usize, usize, bool)> {
    let mut regions: Vec<(usize, usize, bool)> = Vec::new();
    let mut lit_start = 0usize;
    let mut cur = 0usize;
    loop {
        let Some(ts) = find_next_dsml_tag_any(s, cur) else { break };
        let Some(t) = dsml_tag_at(s, ts) else { break }; // header never closes: degrade
        if ts > lit_start {
            regions.push((lit_start, ts, false));
        }
        regions.push((ts, t.header_end, true));
        lit_start = t.header_end;
        cur = t.header_end;
        if !t.is_close && is_param_alias(&t.word) && !t.self_closing {
            // Single source of truth: scan_param_value_one runs R2a (with !self_closing) + R2b fallback!
            let Ok(ve) = scan_param_value_one(s, t.header_end) else { break };
            let Some(ct) = dsml_tag_at(s, ve) else { break };
            if ve > lit_start {
                regions.push((lit_start, ve, false));
            }
            regions.push((ve, ct.header_end, true));
            lit_start = ct.header_end;
            cur = ct.header_end;
        }
    }
    if lit_start < s.len() {
        regions.push((lit_start, s.len(), false));
    }
    regions
}

fn parse_dsml_invoke_body(body: &str) -> Result<String, ToolParseFailure> {
    let mut params: Vec<(String, String)> = Vec::new();
    let mut pos = 0usize;
    while let Some(ts) = find_next_dsml_tag_any(body, pos) {
        let Some(t) = dsml_tag_at(body, ts) else { break };
        pos = t.header_end;
        if t.is_close || !is_param_alias(&t.word) {
            continue; // stray close / junk open tag: ignore (structure pre-validated)
        }
        let pname = extract_xml_attr(&t.header, "name").unwrap_or_default();
        let string_attr = extract_xml_attr(&t.header, "string");
        if t.self_closing {
            if !pname.is_empty() {
                let v = if string_attr.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("false")) {
                    "null".to_string()
                } else {
                    "\"\"".to_string()
                };
                params.push((pname, v));
            }
            continue;
        }
        // R2 value scan over the body slice.
        let value_end = match scan_param_value_one(body, t.header_end) {
            Ok(ve) => ve,
            Err(()) => {
                return Err(ToolParseFailure::new(
                    FAIL_PARAM_UNTERMINATED,
                    "parameter value has no valid terminator",
                ));
            }
        };
        let raw_val = &body[t.header_end..value_end];
        if !pname.is_empty() {
            let json_v = dsml_param_value_to_json(raw_val, string_attr.as_deref());
            params.push((pname, json_v));
        }
        pos = value_end;
    }
    if !params.is_empty() {
        let mut obj = String::from("{");
        for (i, (k, v)) in params.into_iter().enumerate() {
            if i > 0 {
                obj.push(',');
            }
            obj.push('"');
            obj.push_str(&json_escape(&k));
            obj.push_str("\":");
            obj.push_str(&v);
        }
        obj.push('}');
        return Ok(obj);
    }
    // Zero parameters: `{}` is valid ONLY for a truly empty body.
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok("{}".to_string());
    }
    // JSON fallback only when the body contains no DSML tags at all.
    let has_dsml = find_next_dsml_tag(body, 0, false).is_some() || find_next_dsml_tag(body, 0, true).is_some();
    if !has_dsml {
        let candidate = if let Some(rest) = trimmed.strip_prefix("```") {
            let after_lang = rest.find('\n').map(|i| &rest[i + 1..]).unwrap_or(rest);
            after_lang.strip_suffix("```").unwrap_or(after_lang).trim()
        } else {
            trimmed
        };
        if candidate.starts_with('{') {
            if let Ok(parsed) = parse_json(candidate) {
                return Ok(parsed.to_json_string());
            }
        }
    }
    Err(ToolParseFailure::new(
        FAIL_BODY_NO_PARAMS,
        format!("invoke body ({} byte(s)) produced no parameters", body.trim().len()),
    ))
}

/// Scope-aware DSML tool-call parsing (three-state). Replaces the legacy
/// substring/depth heuristics: literal closing tags inside parameter values no
/// longer truncate blocks, and malformed structures fail explicitly instead of
/// degrading to `{}` / dropped parameters.
fn parse_dsml_tool_calls_ex(content: &str, valid_tool_names: &[String]) -> ToolParseOutcome {
    let Some((first_dsml, _)) = find_next_dsml_tag(content, 0, false) else {
        return ToolParseOutcome::None;
    };
    let mut calls: Vec<ParsedToolCall> = Vec::new();
    let mut hybrid_spans: Vec<(usize, usize)> = Vec::new();
    let mut last_block_end = first_dsml;
    let mut pos = first_dsml;
    loop {
        // Next block start at/after `pos` (skip text between blocks).
        let Some((tag_start, _)) = find_next_dsml_tag(content, pos, false) else { break };
        if !dsml_block_startable(content, tag_start) {
            // Not an invoke/calls open (e.g. stray parameter tag): skip past it.
            match dsml_tag_at(content, tag_start) {
                Some(t) => pos = t.header_end,
                None => break,
            }
            continue;
        }
        match scan_dsml_block(content, tag_start, DsmlScanMode::Eof, valid_tool_names) {
            DsmlBlockScan::Complete { block_end, calls: cs, hybrid_inner } => {
                for c in cs {
                    if dsml_name_allowed(&c.name, valid_tool_names) {
                        calls.push(c);
                    }
                }
                if let Some(h) = hybrid_inner {
                    hybrid_spans.push(h);
                }
                last_block_end = last_block_end.max(block_end);
                pos = block_end;
            }
            DsmlBlockScan::Ambiguous { failure } => return ToolParseOutcome::Failed { failure },
            DsmlBlockScan::Incomplete => break,
        }
    }
    // Hybrid fallback: model wrapped JSON tool_calls inside a calls container.
    if calls.is_empty() {
        for (s, e) in hybrid_spans {
            if let Some(parsed) = parse_json_tool_calls(&content[s..e], valid_tool_names) {
                calls.extend(parsed.calls);
            }
        }
    }
    if calls.is_empty() {
        return ToolParseOutcome::None;
    }
    let lead = content[..first_dsml].trim();
    let tail = if last_block_end < content.len() {
        strip_leading_dsml_closing_wrappers(&content[last_block_end..]).trim()
    } else {
        ""
    };
    let residual_content = match (lead.is_empty(), tail.is_empty()) {
        (true, true) => None,
        (false, true) => Some(lead.to_string()),
        (true, false) => Some(tail.to_string()),
        (false, false) => Some(format!("{lead}\n{tail}")),
    };
    ToolParseOutcome::Parsed {
        output: ParsedToolOutput { calls, residual_content },
    }
}

/// Legacy two-state wrapper (kept for existing callers/tests).
fn parse_dsml_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    match parse_dsml_tool_calls_ex(content, valid_tool_names) {
        ToolParseOutcome::Parsed { output } => Some(output),
        _ => None,
    }
}

fn parse_legacy_deepseek_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let call_begins = ["<｜tool▁call▁begin｜>", "<|tool_call_begin|>"];
    let call_ends = ["<｜tool▁call▁end｜>", "<|tool_call_end|>"];
    let seps = ["<｜tool▁sep｜>", "<|tool_sep|>"];
    let outer_begins = ["<｜tool▁calls▁begin｜>", "<|tool_calls_begin|>"];

    let mut first_pos: Option<usize> = None;
    for m in outer_begins.iter().chain(call_begins.iter()) {
        if let Some(p) = content.find(m) {
            first_pos = Some(first_pos.map(|b| b.min(p)).unwrap_or(p));
        }
    }
    let first_marker = first_pos?;
    let mut calls = Vec::new();
    let mut pos = first_marker;
    loop {
        let mut next_call: Option<(usize, usize)> = None;
        for b in &call_begins {
            if let Some(rel) = content[pos..].find(b) {
                let idx = pos + rel;
                if next_call.map(|(cur, _)| idx < cur).unwrap_or(true) {
                    next_call = Some((idx, idx + b.len()));
                }
            }
        }
        let Some((_, body_start)) = next_call else { break; };
        let mut end_match: Option<(usize, usize)> = None;
        for e in &call_ends {
            if let Some(rel) = content[body_start..].find(e) {
                let idx = body_start + rel;
                if end_match.map(|(cur, _)| idx < cur).unwrap_or(true) {
                    end_match = Some((idx, idx + e.len()));
                }
            }
        }
        let Some((body_end, next_pos)) = end_match else {
            // Never salvage an unclosed/truncated legacy tool call!
            break;
        };
        let blk = &content[body_start..body_end];
        let mut sep_after = None;
        for sp in &seps {
            if let Some(sp_i) = blk.find(sp) {
                sep_after = Some(&blk[sp_i + sp.len()..]);
                break;
            }
        }
        if let Some(after_sep) = sep_after {
            let nl = after_sep.find('\n').unwrap_or(after_sep.len());
            let name = after_sep[..nl].trim();
            let rest = after_sep[nl..].trim();
            let name_allowed = !name.is_empty()
                && (valid_tool_names.is_empty() || valid_tool_names.iter().any(|n| n == name));
            let args_json = if let (Some(a), Some(b)) = (rest.find('{'), rest.rfind('}')) {
                if b >= a {
                    match parse_json(&rest[a..=b]) {
                        Ok(parsed) => parsed.to_json_string(),
                        Err(_) => "{}".to_string(),
                    }
                } else {
                    "{}".to_string()
                }
            } else {
                "{}".to_string()
            };
            if name_allowed {
                calls.push(ParsedToolCall {
                    name: name.to_string(),
                    arguments_json: args_json,
                });
            }
        }
        pos = next_pos;
    }
    if calls.is_empty() {
        return None;
    }
    let lead = content[..first_marker].trim();
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

fn extract_calls_from_json_val(val: &JsonVal, valid_tool_names: &[String], out: &mut Vec<ParsedToolCall>) {
    let mut push_item = |item: &JsonVal, require_known_name: bool| {
        let Some(name) = item
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| item.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
        else {
            return;
        };
        if name.is_empty() {
            return;
        }
        if require_known_name
            && !valid_tool_names.is_empty()
            && !valid_tool_names.iter().any(|n| n == name)
        {
            return;
        }
        let args_val = item
            .get("arguments")
            .or_else(|| item.get("input"))
            .or_else(|| item.get("function").and_then(|f| f.get("arguments")));
        let arguments_json = match args_val {
            Some(JsonVal::Str(s)) => {
                let t = s.trim();
                match parse_json(t) {
                    Ok(parsed) => parsed.to_json_string(),
                    Err(_) => format!("{{\"value\":\"{}\"}}", json_escape(s)),
                }
            }
            Some(other) => other.to_json_string(),
            None => "{}".to_string(),
        };
        out.push(ParsedToolCall {
            name: name.to_string(),
            arguments_json,
        });
    };

    if let Some(arr) = val.get("tool_calls").and_then(|v| v.as_arr()) {
        for item in arr {
            push_item(item, !valid_tool_names.is_empty());
        }
    } else if val.get("name").and_then(|v| v.as_str()).is_some()
        && (val.get("arguments").is_some()
            || val.get("input").is_some()
            || valid_tool_names.is_empty()
            || val
                .get("name")
                .and_then(|v| v.as_str())
                .map(|n| valid_tool_names.iter().any(|vn| vn == n))
                .unwrap_or(false))
    {
        push_item(val, !valid_tool_names.is_empty());
    }
}

/// Balanced JSON object scanner: finds every top-level `{...}` span in `text` (handles prose + multiple objects).
pub(crate) fn find_top_level_json_objects(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    let mut obj_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = idx;
                }
                depth += 1;
            }
            '}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        spans.push((obj_start, idx + 1));
                    }
                }
            }
            _ => {}
        }
    }
    spans
}

pub(crate) fn parse_json_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let mut calls = Vec::new();
    let mut first_span_start: Option<usize> = None;
    for (s, e) in find_top_level_json_objects(content) {
        if let Ok(val) = parse_json(&content[s..e]) {
            let before = calls.len();
            extract_calls_from_json_val(&val, valid_tool_names, &mut calls);
            if calls.len() > before && first_span_start.is_none() {
                first_span_start = Some(s);
            }
        }
    }
    if calls.is_empty() {
        return None;
    }
    let lead_raw = &content[..first_span_start.unwrap_or(0)];
    // Strip trailing markdown fence/backtick openers (` ```json ` / ` ``` ` / `` ` ``) and
    // hallucinated Chinese invoke tags (`<｜调用｜>` / `<|调用|>`), repeating until stable so a
    // fence opener preceding the tag (` ```json\n<｜调用｜> `) is removed as well (#231).
    let mut lead = lead_raw.trim();
    loop {
        let before = lead;
        for sfx in ["```json", "```", "`", "<｜调用｜>", "<|调用|>", "<｜DSML｜ 调用>", "<｜DSML｜调用>"] {
            if let Some(stripped) = lead.strip_suffix(sfx) {
                lead = stripped.trim();
            }
        }
        if lead == before {
            break;
        }
    }
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

fn parse_xml_tool_call_tags(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let first = content.find("<tool_call>")?;
    let mut pos = first;
    let mut calls = Vec::new();
    while let Some(rel) = content[pos..].find("<tool_call>") {
        let s = pos + rel + "<tool_call>".len();
        let end = content[s..].find("</tool_call>").map(|e| s + e)?;
        let inner = content[s..end].trim();
        if let Ok(val) = parse_json(inner) {
            extract_calls_from_json_val(&val, valid_tool_names, &mut calls);
        }
        pos = end + "</tool_call>".len();
    }
    if calls.is_empty() {
        return None;
    }
    let lead = content[..first].trim();
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

/// Unified multi-format tool-call parser: handles `<tool_call>`, DeepSeek native DSML (`<｜DSML｜...>`, `<dsml:...>`,
/// `<｜DSML｜ calls>`), legacy `<｜tool▁calls▁begin｜>`, and JSON `{"tool_calls":[...]}` / multi-JSON!
pub(crate) fn parse_model_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    if let Some(xml) = parse_xml_tool_call_tags(content, valid_tool_names) {
        return Some(xml);
    }
    if let Some(dsml) = parse_dsml_tool_calls(content, valid_tool_names) {
        return Some(dsml);
    }
    if let Some(leg) = parse_legacy_deepseek_tool_calls(content, valid_tool_names) {
        return Some(leg);
    }
    parse_json_tool_calls(content, valid_tool_names)
}

/// Three-state unified tool-call parser: like `parse_model_tool_calls`, but a
/// malformed DSML structure surfaces as `Failed` (explicit tool-parse failure)
/// instead of silently degrading. Dispatch order is unchanged: xml -> dsml ->
/// legacy -> json.
pub(crate) fn parse_model_tool_calls_ex(content: &str, valid_tool_names: &[String]) -> ToolParseOutcome {
    if let Some(xml) = parse_xml_tool_call_tags(content, valid_tool_names) {
        return ToolParseOutcome::Parsed { output: xml };
    }
    match parse_dsml_tool_calls_ex(content, valid_tool_names) {
        ToolParseOutcome::None => {}
        other => return other,
    }
    if let Some(leg) = parse_legacy_deepseek_tool_calls(content, valid_tool_names) {
        return ToolParseOutcome::Parsed { output: leg };
    }
    match parse_json_tool_calls(content, valid_tool_names) {
        Some(output) => ToolParseOutcome::Parsed { output },
        None => ToolParseOutcome::None,
    }
}

/// Single-point human-readable detail for a tool-parse failure (used by every
/// protocol's error envelope, so wording changes touch one place).
fn tool_parse_error_message(f: &ToolParseFailure) -> String {
    format!("tool-call parse failed ({}): {}", f.code, f.detail)
}

/// OpenAI-compatible error envelope body for a tool-parse failure.
fn openai_tool_error_body(f: &ToolParseFailure) -> String {
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"code\":\"{}\"}}}}",
        json_escape(&tool_parse_error_message(f)),
        TOOL_PARSE_ERROR_CODE
    )
}

/// Anthropic messages error body for a tool-parse failure.
fn anthropic_tool_error_body(f: &ToolParseFailure) -> String {
    format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{}\",\"code\":\"{}\"}}}}",
        json_escape(&tool_parse_error_message(f)),
        TOOL_PARSE_ERROR_CODE
    )
}

/// Responses-API error body for a tool-parse failure.
fn responses_tool_error_body(f: &ToolParseFailure) -> String {
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"code\":\"{}\"}}}}",
        json_escape(&tool_parse_error_message(f)),
        TOOL_PARSE_ERROR_CODE
    )
}

/// Bounded 512-entry LRU recording the exact JSON object key order emitted by the model for each
/// `tool_call_id`. When downstream OpenAI/Anthropic SDKs parse & re-serialize `tool_calls` with
/// alphabetically sorted keys on Turn N+1, `format_dsml_assistant_calls` restores the model's
/// original key order (keeping the client's exact values!) so the 100K–1M KV prefix cache stays
/// 100% HIT instead of invalidating from the first tool call.
static TOOL_CALL_KEY_ORDER_CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::VecDeque<(String, Vec<String>)>>> =
    std::sync::OnceLock::new();

fn remember_tool_call_key_order(call_id: &str, arguments_json: &str) {
    if call_id.is_empty() {
        return;
    }
    let Ok(JsonVal::Obj(map)) = parse_json(arguments_json) else {
        return;
    };
    if map.len() < 2 {
        return;
    }
    let keys: Vec<String> = map.iter().map(|(k, _)| k.clone()).collect();
    let cache = TOOL_CALL_KEY_ORDER_CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::VecDeque::with_capacity(512)));
    if let Ok(mut q) = cache.lock() {
        if let Some(pos) = q.iter().position(|(id, _)| id == call_id) {
            q.remove(pos);
        }
        if q.len() >= 512 {
            q.pop_front();
        }
        q.push_back((call_id.to_string(), keys));
    }
}

fn lookup_tool_call_key_order(call_id: &str) -> Option<Vec<String>> {
    if call_id.is_empty() {
        return None;
    }
    let cache = TOOL_CALL_KEY_ORDER_CACHE.get()?;
    let q = cache.lock().ok()?;
    q.iter().rev().find(|(id, _)| id == call_id).map(|(_, ks)| ks.clone())
}

fn format_openai_tool_calls(calls: &[ParsedToolCall], call_prefix: &str, include_index: bool) -> String {
    let mut out = String::from("[");
    for (idx, c) in calls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let cid = format!("{call_prefix}_{idx}");
        remember_tool_call_key_order(&cid, &c.arguments_json);
        if include_index {
            out.push_str(&format!(
                "{{\"index\":{idx},\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                json_escape(&c.name),
                json_escape(&c.arguments_json)
            ));
        } else {
            out.push_str(&format!(
                "{{\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                json_escape(&c.name),
                json_escape(&c.arguments_json)
            ));
        }
    }
    out.push(']');
    out
}

fn template_marker_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for m in ["<｜DSML｜>", "<think>", "</think>"] {
        let mut from = 0usize;
        while let Some(p) = text[from..].find(m) {
            let a = from + p;
            out.push((a, a + m.len()));
            from = a + m.len();
        }
    }
    out.sort_unstable();
    out
}

fn inject_system_note_ex_ranges(
    messages: &mut Vec<ChatMessage>,
    note: &str,
    note_ranges: &[(usize, usize)],
    has_template_specials: bool,
) {
    if let Some(sys_msg) = messages.iter_mut().find(|m| m.role == "system" || m.role == "developer") {
        // The official template always separates the system text from an injected
        // `## Tools` / `## Response Format` block with a blank line; when there is no
        // system text at all this is a leading `\n\n` after `<｜System｜>`.
        sys_msg.content.push_str("\n\n");
        let note_start = sys_msg.content.len();
        sys_msg.content.push_str(note);
        for &(a, b) in note_ranges {
            let a = (note_start + a).min(sys_msg.content.len());
            let b = (note_start + b).min(sys_msg.content.len());
            if b > a {
                sys_msg.template_special_ranges.push((a, b));
            }
        }
        if has_template_specials {
            sys_msg.has_template_specials = true;
        }
    } else {
        let mut content = String::with_capacity(note.len() + 2);
        content.push_str("\n\n");
        content.push_str(note);
        let mut msg = ChatMessage::text("system", content);
        msg.has_template_specials = has_template_specials;
        msg.template_special_ranges = note_ranges
            .iter()
            .filter_map(|&(a, b)| {
                let a = a + 2;
                let b = b + 2;
                if b > a { Some((a, b)) } else { None }
            })
            .collect();
        messages.insert(0, msg);
    }
}

fn inject_system_note_ex(messages: &mut Vec<ChatMessage>, note: &str, has_template_specials: bool) {
    let ranges = if has_template_specials { template_marker_ranges(note) } else { Vec::new() };
    inject_system_note_ex_ranges(messages, note, &ranges, has_template_specials);
}

fn inject_system_note(messages: &mut Vec<ChatMessage>, note: &str) {
    inject_system_note_ex(messages, note, false);
}

fn prepend_system_note(messages: &mut Vec<ChatMessage>, note: &str, trailing_blank_if_solo: bool) {
    if let Some(sys_msg) = messages.iter_mut().find(|m| m.role == "system" || m.role == "developer") {
        if sys_msg.content.is_empty() {
            sys_msg.content = if trailing_blank_if_solo {
                format!("{note}\n\n")
            } else {
                note.to_string()
            };
            sys_msg.template_special_ranges.clear();
        } else {
            let prefix = format!("{note}\n\n");
            let shift = prefix.len();
            sys_msg.content = format!("{prefix}{}", sys_msg.content);
            for r in &mut sys_msg.template_special_ranges {
                r.0 += shift;
                r.1 += shift;
            }
        }
    } else {
        let content = if trailing_blank_if_solo {
            format!("{note}\n\n")
        } else {
            note.to_string()
        };
        messages.insert(0, ChatMessage::text("system", content));
    }
}

/// Renders assistant `tool_calls` history in official DeepSeek-V4.1 `<｜DSML｜ calls>` format,
/// preserving exact JSON key insertion order, Python `json.dumps` spacing, and `namespace::name`.
/// Also returns the ordered list of `tool_call` IDs so following `tool` results can be sorted to match.
fn format_dsml_assistant_calls(tc_arr: &[JsonVal]) -> (String, Vec<String>) {
    let mut blocks = Vec::new();
    let mut ids = Vec::new();
    for tc in tc_arr {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let id_str = tc
            .get("id")
            .and_then(|v| v.as_str())
            .or_else(|| fn_obj.get("id").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        ids.push(id_str);
        let Some(raw_name) = fn_obj.get("name").and_then(|v| v.as_str()) else { continue; };
        let ns_val = tc.get("namespace").or_else(|| fn_obj.get("namespace"));
        let name = qualified_tool_name(raw_name, ns_val);
        let args_parsed = match fn_obj.get("arguments") {
            Some(JsonVal::Str(s)) => {
                // Official template tolerates a JSON string that contains a JSON object
                // (double-encoded tool arguments); unwrap one extra layer.
                let first = parse_json(s).ok();
                match first {
                    Some(JsonVal::Str(inner)) => parse_json(&inner).ok().or(Some(JsonVal::Str(inner))),
                    other => other,
                }
            }
            Some(other) => Some(other.clone()),
            None => None,
        };
        let mut params = Vec::new();
        match args_parsed {
            Some(JsonVal::Obj(map)) => {
                // Restore original emitted key order when a client SDK re-serialized keys (e.g.
                // alphabetically), keeping the client's exact values intact for 100% KV prefix hits.
                let ordered_keys: Option<Vec<String>> = lookup_tool_call_key_order(ids.last().map(String::as_str).unwrap_or(""))
                    .filter(|ks| ks.len() == map.len() && ks.iter().all(|k| map.iter().any(|(mk, _)| mk == k)));
                if let Some(ks) = ordered_keys {
                    for k in &ks {
                        if let Some((_, v)) = map.iter().find(|(mk, _)| mk.as_str() == k.as_str()) {
                            let (is_str, rendered) = match v {
                                JsonVal::Str(s) => ("true", s.clone()),
                                other => ("false", other.to_python_json_string()),
                            };
                            params.push(format!(
                                "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                            ));
                        }
                    }
                } else {
                    for (k, v) in map.iter() {
                        let (is_str, rendered) = match v {
                            JsonVal::Str(s) => ("true", s.clone()),
                            other => ("false", other.to_python_json_string()),
                        };
                        params.push(format!(
                            "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                        ));
                    }
                }
            }
            Some(other) => {
                // Official fallback for non-object arguments (arrays/scalars): wrap the
                // parsed value under a single `arguments` parameter.
                let rendered = other.to_python_json_string();
                params.push(format!(
                    "<｜DSML｜ parameter name=\"arguments\" string=\"true\">{rendered}</｜DSML｜ parameter>"
                ));
            }
            None => {}
        }
        blocks.push(format!(
            "<｜DSML｜ invoke name=\"{name}\">\n{}\n</｜DSML｜ invoke>",
            params.join("\n")
        ));
    }
    if blocks.is_empty() {
        (String::new(), ids)
    } else {
        (format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", blocks.join("\n")), ids)
    }
}

/// Renders already-parsed tool calls into native `<｜DSML｜ calls>` for multi-turn state retention.
fn format_dsml_parsed_calls(calls: &[ParsedToolCall]) -> String {
    format_dsml_parsed_calls_with_ids(calls, &[])
}

fn format_dsml_parsed_calls_with_ids(calls: &[ParsedToolCall], call_ids: &[String]) -> String {
    let mut blocks = Vec::with_capacity(calls.len());
    for (ci, c) in calls.iter().enumerate() {
        let mut params = Vec::new();
        if let Ok(parsed) = parse_json(&c.arguments_json) {
            match parsed {
                JsonVal::Obj(map) => {
                    let cid = call_ids.get(ci).map(String::as_str).unwrap_or("");
                    let ordered_keys: Option<Vec<String>> = lookup_tool_call_key_order(cid)
                        .filter(|ks| ks.len() == map.len() && ks.iter().all(|k| map.iter().any(|(mk, _)| mk == k)));
                    if let Some(ks) = ordered_keys {
                        for k in &ks {
                            if let Some((_, v)) = map.iter().find(|(mk, _)| mk.as_str() == k.as_str()) {
                                let (is_str, rendered) = match v {
                                    JsonVal::Str(s) => ("true", s.clone()),
                                    other => ("false", other.to_python_json_string()),
                                };
                                params.push(format!(
                                    "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                                ));
                            }
                        }
                    } else {
                        for (k, v) in map.iter() {
                            let (is_str, rendered) = match v {
                                JsonVal::Str(s) => ("true", s.clone()),
                                other => ("false", other.to_python_json_string()),
                            };
                            params.push(format!(
                                "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                            ));
                        }
                    }
                }
                other => {
                    let rendered = other.to_python_json_string();
                    params.push(format!(
                        "<｜DSML｜ parameter name=\"arguments\" string=\"true\">{rendered}</｜DSML｜ parameter>"
                    ));
                }
            }
        }
        blocks.push(format!(
            "<｜DSML｜ invoke name=\"{}\">\n{}\n</｜DSML｜ invoke>",
            c.name,
            params.join("\n")
        ));
    }
    if blocks.is_empty() {
        String::new()
    } else {
        format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", blocks.join("\n"))
    }
}

/// Merges two `<｜DSML｜ calls>...</｜DSML｜ calls>` blocks into a single container so consecutive
/// `/v1/responses` `function_call` history items preserve official single-container DSML fidelity.
fn merge_dsml_calls(existing: &str, added: &str) -> String {
    let close = "</｜DSML｜ calls>";
    let open = "<｜DSML｜ calls>";
    if let (Some(left), Some(right)) = (
        existing.trim_end().strip_suffix(close),
        added.trim_start().strip_prefix(open),
    ) {
        format!("{}\n{}\n{close}", left.trim_end(), right.trim())
    } else {
        format!("{existing}\n{added}")
    }
}

/// Computes the 128-token-aligned split position right after the leading system+tools section
/// (before the first `<｜User｜>` token) so the first cold Agent pass saves a 0-ULP SWA-128
/// snapshot at that boundary for ~95-100% prefix cache reuse across turns & concurrent peers.
#[inline]
fn compute_sys_prefix_split_pos(prompt_ids: &[i32]) -> usize {
    let Some(user_pos) = prompt_ids.iter().position(|&id| id == tokenizer::TOK_USER) else {
        return 0;
    };
    let aligned = (user_pos / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    let max_prefix = (prompt_ids.len().saturating_sub(1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    if aligned >= PREFIX_BLOCK_TOKENS && aligned < max_prefix {
        aligned
    } else {
        0
    }
}

/// Detects `/swarm` on the last text-only user turn BEFORE tool prompt injection (PR #72 / #58 / #62).
/// When `/swarm` is active, skips injecting `## Tools` and `tool_choice` constraints so specialists
/// and the Coordinator never get trapped in tool-call refusals or DSML schemas. Invalid `/swarm`
/// flags (e.g. `--n=abc` or out-of-range `--n`) fail closed with `Err(reason)` -> HTTP 400.
fn configure_tools_unless_swarm(
    val: &JsonVal,
    messages: &mut Vec<ChatMessage>,
) -> Result<(bool, Vec<String>, Option<SwarmSlashSpec>), String> {
    if swarm_slash_enabled() {
        if let Some(last) = messages.last() {
            if last.role == "user" && last.images.is_empty() {
                if let Some(spec) = parse_swarm_slash_command_strict(&last.content)? {
                    return Ok((false, Vec::new(), Some(spec)));
                }
            }
        }
    }
    let (has_tools, valid_names) = configure_tools_for_request(val, messages);
    Ok((has_tools, valid_names, None))
}

fn inject_no_local_tools_note(
    messages: &mut Vec<ChatMessage>,
    tc_mode: &ToolChoiceMode,
    explicit_empty_tools: bool,
) {
    let had_prior_tools = messages
        .iter()
        .any(|m| m.role == "tool" || m.dsml_calls.is_some() || !m.tool_call_ids.is_empty());
    // #135: Check explicit `Required`/`Function` FIRST so `{"tools":[],"tool_choice":"required"}`
    // (and built-in-only follow-ups) never falsely claim `tool_choice="none"`.
    if matches!(tc_mode, ToolChoiceMode::Required | ToolChoiceMode::Function(_)) {
        inject_system_note(
            messages,
            "No locally callable tools are available for this request (hosted/built-in tools are not executed by this server). The requested tool_choice cannot be satisfied; do NOT call or simulate any tools, and explain in plain text that the requested tool is unavailable.",
        );
    } else if *tc_mode == ToolChoiceMode::None || had_prior_tools || explicit_empty_tools {
        inject_system_note(
            messages,
            "Tool calling is disabled for this turn (tool_choice=\"none\", no tools available). Do NOT call or simulate any tools and do NOT output tool_calls JSON, XML <invoke>, or DSML tags; directly explain in plain text if a requested action requires unavailable tools.",
        );
    }
}

fn configure_tools_for_request(
    val: &JsonVal,
    messages: &mut Vec<ChatMessage>,
) -> (bool, Vec<String>) {
    let tc_mode = parse_tool_choice(val);
    let explicit_empty_tools = val
        .get("tools")
        .and_then(|v| v.as_arr())
        .map_or(false, |a| a.is_empty());
    let tools_arr = val.get("tools").and_then(|v| v.as_arr()).filter(|a| !a.is_empty());
    let Some(arr) = tools_arr else {
        inject_no_local_tools_note(messages, &tc_mode, explicit_empty_tools);
        return (false, Vec::new());
    };
    let valid_names = extract_tool_names(arr);
    // Always render the exact same `## Tools` schemas in the system prompt even when
    // `tool_choice == "none"`, preserving 100% of the system+tools KV prefix cache across turns!
    // Exact Official DeepSeek-V4.1-Flash-1214 `chat_template.jinja` `## Tools` + `<｜DSML｜ calls>` schema format,
    // supporting tool/function `namespace` (string or `{name, description}` dict), Anthropic `input_schema` -> `parameters`,
    // and Python `json.dumps` formatting:
    let mut flat_schemas = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(raw_name) = tool_raw_name(item) else {
            // Skip nameless hosted/built-in tool descriptors (e.g. `{"type":"web_search"}`)
            // so they are never interpolated as broken nameless schemas into `## Tools`.
            continue;
        };
        let fn_val = item.get("function").unwrap_or(item);
        let ns_val = item.get("namespace").or_else(|| fn_val.get("namespace"));
        if let Some(fn_obj) = fn_val.as_obj() {
            let has_params = fn_obj.get("parameters").is_some();
            let mut schema = JsonObj::new();
            for (k, v) in fn_obj.iter() {
                if k == "namespace" {
                    continue;
                }
                if k == "input_schema" && !has_params {
                    schema.insert("parameters".to_string(), v.clone());
                } else {
                    schema.insert(k.clone(), v.clone());
                }
            }
            schema.insert("name".into(), JsonVal::Str(qualified_tool_name(raw_name, ns_val)));
            if let Some(ns_desc) = ns_val
                .and_then(|n| n.get("description"))
                .and_then(|d| d.as_str())
                .filter(|s| !s.is_empty())
            {
                let orig_desc = fn_obj.get("description").and_then(|d| d.as_str()).unwrap_or("");
                schema.insert("description".into(), JsonVal::Str(format!("{ns_desc}\n{orig_desc}")));
            }
            flat_schemas.push(JsonVal::Obj(schema).to_python_json_string());
        } else {
            flat_schemas.push(fn_val.to_python_json_string());
        }
    }
    if flat_schemas.is_empty() {
        inject_no_local_tools_note(messages, &tc_mode, false);
        return (false, Vec::new());
    }
    let directive = match &tc_mode {
        ToolChoiceMode::Required => {
            "You MUST strictly follow the above defined tool name and parameter schemas and MUST invoke at least one of the tools above inside a <｜DSML｜ calls> block."
                .to_string()
        }
        ToolChoiceMode::Function(fname) => {
            format!(
                "You MUST strictly follow the above defined tool name and parameter schemas and MUST invoke the exact tool \"{fname}\" inside a <｜DSML｜ calls> block."
            )
        }
        _ => "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls."
            .to_string(),
    };
    let header = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
    let schemas = flat_schemas.join("\n");
    let footer = format!("\n\n{directive}\n");
    let tool_sys = format!("{header}{schemas}{footer}");
    // Only the generated preamble/directive are template specials; user system text and
    // the embedded tool schemas (which may themselves mention <think>/</think>/｜DSML｜)
    // must stay literal.
    // Keep the `\n\n` separator glued to the preceding schema text so BPE can
    // merge across the boundary exactly like the official single-string encode.
    let footer_special_start = (header.len() + schemas.len() + 2).min(tool_sys.len());
    let ranges = vec![(0, header.len()), (footer_special_start, tool_sys.len())];
    inject_system_note_ex_ranges(messages, &tool_sys, &ranges, true);
    if tc_mode == ToolChoiceMode::None {
        // Keep the leading system+tools prefix 100% byte-identical for KV cache reuse; append the
        // per-turn no-tool reminder to the trailing user message (if present) and forbid tool calls.
        let note = "\n\n[Tool calling is disabled for this turn (tool_choice=\"none\"). Do NOT invoke any tools or output DSML tags; answer directly in plain text.]";
        if let Some(last_u) = messages.iter_mut().rev().find(|m| m.role == "user") {
            last_u.content.push_str(note);
        } else {
            inject_system_note(messages, note.trim());
        }
        return (false, Vec::new());
    }
    (true, valid_names)
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    query: String,
    body: String,
    keep_alive: bool,
    auth_token: Option<String>,
}

enum HttpReadResult {
    Ok(ParsedHttpRequest),
    BadRequest(&'static str),
    TooLarge,
    Closed,
}

fn read_line_bounded<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>, &'static str> {
    let mut buf = Vec::new();
    loop {
        let avail = reader.fill_buf().map_err(|_| "io")?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            return String::from_utf8(buf).map(Some).map_err(|_| "invalid utf-8 in HTTP header");
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if buf.len() + take > max_bytes {
                return Err("HTTP header line exceeds 8 KiB limit");
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return String::from_utf8(buf).map(Some).map_err(|_| "invalid utf-8 in HTTP header");
        }
        let len = avail.len();
        if buf.len() + len > max_bytes {
            return Err("HTTP header line exceeds 8 KiB limit");
        }
        buf.extend_from_slice(avail);
        reader.consume(len);
    }
}

fn read_chunked_body_bounded<R: BufRead, F: FnMut(Duration)>(
    reader: &mut R,
    max_body: usize,
    body_deadline: Option<Instant>,
    set_timeout: &mut F,
) -> Result<Vec<u8>, Result<&'static str, bool>> {
    let mut out = Vec::new();
    loop {
        if let Some(dl) = body_deadline {
            let now = Instant::now();
            if now >= dl {
                return Err(Err(false));
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        let sz_line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => return Err(Err(false)),
            Err("io") => return Err(Err(false)),
            Err(msg) => return Err(Ok(msg)),
        };
        let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Ok("invalid chunked transfer size"));
        }
        let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| Ok("chunk size overflow"))?;
        if chunk_len == 0 {
            // Drain all optional chunk trailers until empty CRLF line (bounded).
            let mut trailer_bytes = 0usize;
            for _ in 0..MAX_HTTP_HEADERS {
                if let Some(dl) = body_deadline {
                    let now = Instant::now();
                    if now >= dl {
                        return Err(Err(false));
                    }
                    set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
                }
                let trail = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
                    Ok(Some(l)) => l,
                    Ok(None) => return Err(Err(false)),
                    Err("io") => return Err(Err(false)),
                    Err(msg) => return Err(Ok(msg)),
                };
                trailer_bytes += trail.len();
                if trailer_bytes > MAX_HTTP_HEADER_BYTES {
                    return Err(Ok("chunked trailers exceed limit"));
                }
                let trail = trail.strip_suffix('\n').unwrap_or(&trail);
                let trail = trail.strip_suffix('\r').unwrap_or(trail);
                if trail.is_empty() {
                    return Ok(out);
                }
                if trail.starts_with(' ') || trail.starts_with('\t') {
                    return Err(Ok("obs-fold / leading whitespace in chunked trailer"));
                }
                let Some(colon) = trail.find(':') else {
                    return Err(Ok("malformed chunked trailer"));
                };
                let name = &trail[..colon];
                if name.is_empty()
                    || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
                {
                    return Err(Ok("invalid chunked trailer field name"));
                }
            }
            return Err(Ok("too many chunked trailer lines"));
        }
        if out.len().saturating_add(chunk_len) > max_body {
            return Err(Err(true));
        }
        // Incremental bounded chunk read (<= 64 KiB scratch) prevents pre-allocating 256 MiB before reading 1 byte.
        let mut scratch = [0u8; 65_536];
        let mut got = 0usize;
        while got < chunk_len {
            if let Some(dl) = body_deadline {
                let now = Instant::now();
                if now >= dl {
                    return Err(Err(false));
                }
                set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
            }
            let want = (chunk_len - got).min(scratch.len());
            match reader.read(&mut scratch[..want]) {
                Ok(0) => return Err(Err(false)),
                Ok(n) => {
                    out.extend_from_slice(&scratch[..n]);
                    got += n;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(Err(false)),
            }
        }
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| Err(false))?;
        if crlf != [b'\r', b'\n'] {
            return Err(Ok("malformed chunked terminator"));
        }
    }
}

#[cfg(test)]
fn read_http_request<R: BufRead>(reader: &mut R) -> HttpReadResult {
    read_http_request_bounded(reader, http_max_body_bytes(), None, None, &mut |_| {}, &mut || Ok(()))
}

fn read_http_request_bounded<R, F, C>(
    reader: &mut R,
    max_body: usize,
    header_deadline: Option<Instant>,
    body_timeout: Option<Duration>,
    set_timeout: &mut F,
    on_expect_continue: &mut C,
) -> HttpReadResult
where
    R: BufRead,
    F: FnMut(Duration),
    C: FnMut() -> std::io::Result<()>,
{
    if let Some(dl) = header_deadline {
        let now = Instant::now();
        if now >= dl {
            return HttpReadResult::Closed;
        }
        set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
    }
    let req_line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
        Ok(Some(l)) => l,
        Ok(None) => return HttpReadResult::Closed,
        Err("io") => return HttpReadResult::Closed,
        Err(msg) => return HttpReadResult::BadRequest(msg),
    };
    let mut parts = req_line.split_whitespace();
    let Some(method) = parts.next().map(str::to_string) else { return HttpReadResult::BadRequest("missing HTTP method"); };
    let Some(raw_target) = parts.next() else {
        return HttpReadResult::BadRequest("missing HTTP path");
    };
    let (path_s, query_s) = raw_target.split_once('?').unwrap_or((raw_target, ""));
    let path = path_s.to_string();
    let query = query_s.to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");
    if parts.next().is_some() || (!version.eq_ignore_ascii_case("HTTP/1.1") && !version.eq_ignore_ascii_case("HTTP/1.0")) {
        return HttpReadResult::BadRequest("malformed HTTP request line");
    }
    let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");

    let mut content_len: Option<usize> = None;
    let mut has_te = false;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut auth_token: Option<String> = None;
    let mut total_hdr_bytes = req_line.len();
    let mut hdr_count = 0usize;
    loop {
        if let Some(dl) = header_deadline {
            let now = Instant::now();
            if now >= dl {
                return HttpReadResult::Closed;
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        let line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => return HttpReadResult::Closed,
            Err("io") => return HttpReadResult::Closed,
            Err(msg) => return HttpReadResult::BadRequest(msg),
        };
        total_hdr_bytes += line.len();
        if total_hdr_bytes > MAX_HTTP_HEADER_BYTES {
            return HttpReadResult::BadRequest("HTTP headers exceed 64 KiB limit");
        }
        // RFC 9112 §5.2: reject obs-fold / leading whitespace instead of trimming it into a
        // normal header, and reject any field-name whitespace before ':' (e.g.
        // `Content-Length : 5` / `Transfer-Encoding\t: chunked`). Such variants otherwise
        // bypass the CL+TE / duplicate-header checks below and create a desync surface.
        let line = line.strip_suffix('\n').unwrap_or(&line);
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() { break; }
        if line.starts_with(' ') || line.starts_with('\t') {
            return HttpReadResult::BadRequest("obs-fold / leading whitespace in HTTP header");
        }
        hdr_count += 1;
        if hdr_count > MAX_HTTP_HEADERS {
            return HttpReadResult::BadRequest("too many HTTP headers");
        }
        let Some(colon) = line.find(':') else {
            return HttpReadResult::BadRequest("malformed HTTP header");
        };
        let k = &line[..colon];
        if k.is_empty()
            || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
        {
            return HttpReadResult::BadRequest("invalid HTTP header field name");
        }
        let v_trim = line[colon + 1..].trim_matches(|c| c == ' ' || c == '\t');
        if k.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() {
                return HttpReadResult::BadRequest("duplicate Content-Length header");
            }
            if v_trim.is_empty() || !v_trim.bytes().all(|b| b.is_ascii_digit()) {
                return HttpReadResult::BadRequest("invalid Content-Length header");
            }
            let Ok(parsed) = v_trim.parse::<usize>() else {
                return HttpReadResult::BadRequest("Content-Length overflow");
            };
            content_len = Some(parsed);
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            if has_te {
                return HttpReadResult::BadRequest("duplicate Transfer-Encoding header");
            }
            has_te = true;
            if v_trim.eq_ignore_ascii_case("chunked") {
                is_chunked = true;
            } else {
                return HttpReadResult::BadRequest("unsupported Transfer-Encoding");
            }
        } else if k.eq_ignore_ascii_case("expect") {
            if v_trim.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        } else if k.eq_ignore_ascii_case("connection") {
            let vl = v_trim.to_ascii_lowercase();
            if vl.contains("close") {
                keep_alive = false;
            } else if vl.contains("keep-alive") {
                keep_alive = true;
            }
        } else if k.eq_ignore_ascii_case("authorization") {
            if let Some(rest) = v_trim.strip_prefix("Bearer ").or_else(|| v_trim.strip_prefix("bearer ")) {
                auth_token = Some(rest.trim().to_string());
            } else {
                auth_token = Some(v_trim.to_string());
            }
        } else if k.eq_ignore_ascii_case("x-api-key") && auth_token.is_none() {
            auth_token = Some(v_trim.to_string());
        }
    }
    // RFC 9112 §6.3: strictly reject Content-Length + Transfer-Encoding coexistence (prevents CL.TE / TE.CL smuggling).
    if has_te && content_len.is_some() {
        return HttpReadResult::BadRequest("Content-Length and Transfer-Encoding cannot coexist");
    }
    if !is_chunked {
        let cl = content_len.unwrap_or(0);
        if cl > max_body {
            return HttpReadResult::TooLarge;
        }
    }
    if expect_continue && (is_chunked || content_len.unwrap_or(0) > 0) {
        if on_expect_continue().is_err() {
            return HttpReadResult::Closed;
        }
    }
    let body_deadline = body_timeout.map(|d| Instant::now() + d);
    if is_chunked {
        return match read_chunked_body_bounded(reader, max_body, body_deadline, set_timeout) {
            Ok(body) => {
                let body_str = String::from_utf8(body)
                    .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                HttpReadResult::Ok(ParsedHttpRequest {
                    method,
                    path,
                    query,
                    body: body_str,
                    keep_alive,
                    auth_token,
                })
            }
            Err(Ok(msg)) => HttpReadResult::BadRequest(msg),
            Err(Err(true)) => HttpReadResult::TooLarge,
            Err(Err(false)) => HttpReadResult::Closed,
        };
    }
    let cl = content_len.unwrap_or(0);
    // Incremental bounded read (<= 64 KiB initial cap) prevents slow-loris Content-Length memory amplification.
    let mut body = Vec::with_capacity(cl.min(65_536));
    let mut scratch = [0u8; 65_536];
    let mut got = 0usize;
    while got < cl {
        if let Some(dl) = body_deadline {
            let now = Instant::now();
            if now >= dl {
                return HttpReadResult::Closed;
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        let want = (cl - got).min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => return HttpReadResult::Closed,
            Ok(n) => {
                body.extend_from_slice(&scratch[..n]);
                got += n;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return HttpReadResult::Closed,
        }
    }
    let body_str = String::from_utf8(body)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    HttpReadResult::Ok(ParsedHttpRequest {
        method,
        path,
        query,
        body: body_str,
        keep_alive,
        auth_token,
    })
}

fn resolve_thinking_flag(
    explicit_thinking: Option<bool>,
    effort_str: Option<&str>,
    default_thinking: bool,
) -> bool {
    match explicit_thinking {
        Some(b) => b,
        None => match effort_str {
            Some("none" | "off" | "disabled" | "") => false,
            Some(_) => true,
            None => default_thinking,
        },
    }
}

fn map_reasoning_effort(s: &str) -> u32 {
    match s {
        "none" | "off" | "disabled" => 0,
        "minimal" => 10,
        "low" => 25,
        "medium" => 50,
        "high" | "xhigh" => 85,
        "max" => 100,
        _ => 50,
    }
}

/// Strict request-parameter validator shared across OpenAI & Anthropic endpoints.
/// Returns `Err((param, msg))` so callers emit a standards-compliant HTTP 400 instead of silently clamping.
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 200_000;

fn max_output_tokens_limit() -> u32 {
    static LIM: OnceLock<u32> = OnceLock::new();
    let base = *LIM.get_or_init(|| {
        std::env::var("WENFENG_MAX_OUTPUT_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v >= 1 && v <= MAX_MODEL_CONTEXT as u32)
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
    });
    base.min(crate::scheduler::effective_max_context_tokens() as u32)
}

fn validate_sampling_request(val: &JsonVal, require_max_tokens: bool) -> Result<(), (&'static str, &'static str)> {
    validate_sampling_request_ex(val, require_max_tokens, false)
}

/// Error code for a validation rejection: schema-shape failures on
/// `response_format` use `invalid_json_schema` (consistent with the explicit
/// response_format error paths in chat/responses/fanout); all other sampling
/// validation errors keep `invalid_parameter`.
fn validation_error_code(param: &str, msg: &str) -> &'static str {
    if param == "response_format"
        && (msg.contains("requires a schema object") || msg.contains("must be a JSON object"))
    {
        "invalid_json_schema"
    } else {
        "invalid_parameter"
    }
}

// Pure resolver for the `text.format` /
// `response_format` directive shared by the chat and responses handlers, so the
// schema-presence matrix is unit-testable. The two endpoints historically differ
// in schema-field precedence (chat: `json_schema.schema` first with top-level
// `schema` as fallback; responses: top-level `schema` first) — the resolver keeps
// both precedence orders, so unifying resolution affects only malformed requests
// carrying both fields; well-formed requests are byte-for-byte unchanged.
enum FormatDirective<'a> {
    /// No directive, or `type` missing/non-string/not a JSON type — callers do nothing.
    NotSet,
    /// `json_object`: strict generic JSON grammar; no schema involved.
    GenericJson(&'a JsonVal),
    /// `json_schema`: `schema` is `None` when no schema object is provided at all
    /// (the responses endpoint must reject that with 400; chat keeps its historical
    /// skip-and-degrade behavior). `schema: Some(_)` includes `null`/scalar values —
    /// those stay rejected downstream by the non-object schema check.
    JsonSchema {
        rf: &'a JsonVal,
        schema: Option<&'a JsonVal>,
    },
}

fn resolve_format_directive(val: &JsonVal, responses_endpoint: bool) -> FormatDirective<'_> {
    let rf = if responses_endpoint {
        val.get("text")
            .and_then(|t| t.get("format"))
            .or_else(|| val.get("response_format"))
    } else {
        val.get("response_format")
    };
    let Some(rf) = rf else {
        return FormatDirective::NotSet;
    };
    let Some(rft) = rf.get("type").and_then(|v| v.as_str()) else {
        return FormatDirective::NotSet;
    };
    match rft {
        "json_object" => FormatDirective::GenericJson(rf),
        "json_schema" => {
            let top = rf.get("schema");
            let inner = rf.get("json_schema").and_then(|js| js.get("schema"));
            let schema = if responses_endpoint {
                top.or(inner)
            } else {
                inner.or(top)
            };
            FormatDirective::JsonSchema { rf, schema }
        }
        _ => FormatDirective::NotSet,
    }
}

/// Error `param` for json_schema validation failures on `/v1/responses`: point at `text.format`
/// when that native field supplied the directive, otherwise `response_format` (legacy fallback).
fn responses_json_schema_error_param(val: &JsonVal) -> &'static str {
    let from_text_format = val
        .get("text")
        .and_then(|t| t.get("format"))
        .and_then(|f| f.get("type"))
        .and_then(|t| t.as_str())
        == Some("json_schema");
    if from_text_format {
        "text.format"
    } else {
        "response_format"
    }
}

fn validate_sampling_request_ex(
    val: &JsonVal,
    require_max_tokens: bool,
    allow_zero_max_tokens: bool,
) -> Result<(), (&'static str, &'static str)> {
    if let Some(tv) = val.get("temperature") {
        if !matches!(tv, JsonVal::Null) {
            let Some(t) = tv.as_f64() else {
                return Err(("temperature", "temperature must be a number between 0.0 and 2.0"));
            };
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(("temperature", "temperature must be a finite number between 0.0 and 2.0"));
            }
        }
    }
    if let Some(pv) = val.get("top_p") {
        if !matches!(pv, JsonVal::Null) {
            let Some(p) = pv.as_f64() else {
                return Err(("top_p", "top_p must be a number in [0.0, 1.0]"));
            };
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(("top_p", "top_p must be a finite number in [0.0, 1.0]"));
            }
        }
    }
    for (pk, def_v) in [
        ("presence_penalty", 0.0f64),
        ("frequency_penalty", 0.0f64),
        ("repetition_penalty", 1.0f64),
        ("min_p", 0.0f64),
    ] {
        if let Some(pv) = val.get(pk) {
            if !matches!(pv, JsonVal::Null) {
                let Some(v) = pv.as_f64() else {
                    return Err((pk, "sampling parameter must be a finite number"));
                };
                if !v.is_finite() || (v - def_v).abs() > 1e-6 {
                    return Err((pk, "non-default penalties/min_p are unsupported in lossless mode (pass default 0.0 / 1.0 or omit)"));
                }
            }
        }
    }
    if let Some(nv) = val.get("n").filter(|v| !matches!(v, JsonVal::Null)) {
        if !nv.as_f64().is_some_and(|n| n.is_finite() && n.fract() == 0.0 && n == 1.0) {
            return Err(("n", "n must be the integer 1 (multi-choice n>1 is not supported)"));
        }
    }
    if let Some(bv) = val.get("logit_bias").filter(|v| !matches!(v, JsonVal::Null)) {
        if !bv.as_obj().is_some_and(|o| o.is_empty()) {
            return Err(("logit_bias", "non-empty logit_bias is unsupported in lossless mode (pass {} or omit)"));
        }
    }
    for sk in ["stop", "stop_sequences"] {
        if let Some(sv) = val.get(sk).filter(|v| !matches!(v, JsonVal::Null)) {
            if sv.as_str().is_none() {
                let Some(arr) = sv.as_arr() else {
                    return Err((sk, "stop must be a string or an array of up to 8 strings"));
                };
                if arr.len() > 8 || arr.iter().any(|x| x.as_str().is_none()) {
                    return Err((sk, "stop array must contain at most 8 string entries"));
                }
            }
        }
    }
    // For Anthropic `/v1/messages` (`require_max_tokens=true`), require explicit `max_tokens` (do not allow
    // OpenAI-only aliases to bypass it). For OpenAI endpoints, pick the first non-null alias so
    // `{"max_tokens": null, "max_output_tokens": 64}` validates against the real limit.
    let mt_field = if require_max_tokens {
        val.get("max_tokens")
            .filter(|v| !matches!(v, JsonVal::Null))
            .map(|v| ("max_tokens", v))
    } else {
        ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .find_map(|k| val.get(*k).filter(|v| !matches!(v, JsonVal::Null)).map(|v| (*k, v)))
    };
    if let Some((pname, mv)) = mt_field {
        let Some(mf) = mv.as_f64() else {
            return Err((pname, "max_tokens must be a positive integer"));
        };
        let min_mt = if allow_zero_max_tokens { 0.0 } else { 1.0 };
        if !mf.is_finite() || mf.fract() != 0.0 || mf < min_mt || mf > (u32::MAX as f64) {
            let err_msg = if allow_zero_max_tokens {
                "max_tokens must be a non-negative integer >= 0"
            } else {
                "max_tokens must be a positive integer >= 1"
            };
            return Err((pname, err_msg));
        }
        if mf > (max_output_tokens_limit() as f64) {
            return Err((pname, "max_tokens exceeds maximum allowed output tokens"));
        }
    } else if require_max_tokens {
        return Err(("max_tokens", "max_tokens is required and must be a positive integer"));
    }
    if let Some(rf) = val.get("response_format") {
        if !matches!(rf, JsonVal::Null) {
            let Some(rft) = rf.get("type").and_then(|v| v.as_str()) else {
                return Err(("response_format", "response_format must be an object with string 'type'"));
            };
            if !matches!(rft, "text" | "json_object" | "json_schema" | "vision_box_2d") {
                return Err(("response_format", "unsupported response_format.type (expected text, json_object, json_schema, or vision_box_2d)"));
            }
            if rft == "json_schema" {
                // Fail-closed (issue #19): the schema must be present AND a JSON
                // object. `schema:null`/scalar used to pass this presence check and then
                // silently degrade to the generic JSON grammar (no 400).
                let schema_val = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .or_else(|| rf.get("schema"));
                match schema_val {
                    None => {
                        return Err(("response_format", "response_format type 'json_schema' requires a schema object"));
                    }
                    Some(sv) if !matches!(sv, JsonVal::Obj(_)) => {
                        return Err(("response_format", "response_format json_schema 'schema' must be a JSON object"));
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(tv) = val.get("tools") {
        if !matches!(tv, JsonVal::Null) {
            let Some(arr) = tv.as_arr() else {
                return Err(("tools", "tools must be an array"));
            };
            // Validation used to be array-only, so malformed elements
            // (scalars, or objects whose 'function'/top-level 'name' is missing,
            // empty or non-string) were interpolated verbatim into the "## Tools"
            // prompt block while silently missing from valid_tool_names. Fail
            // closed with 400 instead. Both accepted shapes stay accepted:
            // OpenAI {"type":"function","function":{...,"name":...}} and flat/
            // Anthropic-style {"name":..., ...} with a non-empty string name.
            for item in arr {
                if item.as_obj().is_none() {
                    return Err((
                        "tools",
                        "each tools element must be a JSON object",
                    ));
                }
                if tool_raw_name(item).is_none() && !is_builtin_typed_tool(item) {
                    return Err((
                        "tools",
                        "each tools element requires a non-empty string 'name' (inside 'function' or at top level)",
                    ));
                }
            }
        }
    }
    // #136/#141/#142: Fail closed with 400 when `tool_choice` forces a tool call (`required`/`any`/named)
    // but no matching locally callable tool exists (hosted/built-in tools are never locally callable).
    // `tool_choice: "auto"` / `"none"` with hosted built-in tools stays accepted (200 OK).
    match parse_tool_choice(val) {
        ToolChoiceMode::Required => {
            let has_callable = val
                .get("tools")
                .and_then(|v| v.as_arr())
                .is_some_and(|arr| arr.iter().any(|it| tool_raw_name(it).is_some()));
            if !has_callable {
                return Err((
                    "tool_choice",
                    "tool_choice 'required' or a named function requires at least one locally callable tool in 'tools' (hosted/built-in tools are not executed by this server)",
                ));
            }
        }
        ToolChoiceMode::Function(name) => {
            let matches_tool = val
                .get("tools")
                .and_then(|v| v.as_arr())
                .is_some_and(|arr| {
                    arr.iter().any(|it| {
                        let Some(raw_name) = tool_raw_name(it) else {
                            return false;
                        };
                        let fn_val = it.get("function").unwrap_or(it);
                        let ns_val = it.get("namespace").or_else(|| fn_val.get("namespace"));
                        name == raw_name || name == qualified_tool_name(raw_name, ns_val)
                    })
                });
            if !matches_tool {
                return Err((
                    "tool_choice",
                    "named tool_choice must match a locally callable tool in 'tools'",
                ));
            }
        }
        ToolChoiceMode::Auto | ToolChoiceMode::None => {}
    }
    Ok(())
}

fn extract_sampling(val: &JsonVal, state: &AppState, default_thinking: bool) -> (SamplingParams, Option<String>) {
    let profile_defaults = val
        .get("profile")
        .and_then(|v| v.as_str())
        .and_then(ProfilePreset::parse)
        .map(|p| p.defaults());
    let temp = val
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or_else(|| profile_defaults.map_or(0.0, |d| d.temperature));
    let top_p = val.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let top_k = val.get("top_k").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    let seed = val.get("seed").and_then(|v| v.as_i64()).map(|v| v as u64);
    // Match the validator: skip null aliases so `{"max_tokens": null, "max_output_tokens": 64}`
    // actually uses 64 instead of falling back to the default.
    let explicit_max_tokens = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .find_map(|k| val.get(*k).and_then(|v| v.as_i64()));
    let effort_str = val
        .get("reasoning_effort")
        .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_i64().map(|n| n.to_string())))
        .or_else(|| {
            val.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_i64().map(|n| n.to_string())))
        })
        .or_else(|| profile_defaults.map(|d| d.reasoning_effort.to_string()))
        .map(|s| s.to_ascii_lowercase());
    let explicit_thinking = val
        .get("chat_template_kwargs")
        .and_then(|k| {
            [k.get("thinking"), k.get("enable_thinking"), k.get("thinking_mode")]
                .into_iter()
                .flatten()
                .find(|v| !matches!(v, JsonVal::Null))
        })
        .and_then(|v| {
            v.as_bool().or_else(|| {
                v.as_str().and_then(|s| match s.to_ascii_lowercase().as_str() {
                    "thinking" | "enabled" | "adaptive" | "on" | "true" | "1" => Some(true),
                    "none" | "disabled" | "off" | "false" | "0" => Some(false),
                    _ => None,
                })
            })
        })
        .or_else(|| {
            val.get("thinking").and_then(|t| {
                t.as_bool().or_else(|| {
                    t.get("type")
                        .and_then(|s| s.as_str())
                        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "enabled" | "adaptive"))
                })
            })
        })
        .or_else(|| val.get("enable_thinking").and_then(|v| v.as_bool()))
        .or_else(|| {
            val.get("thinking_mode").and_then(|v| {
                v.as_bool().or_else(|| {
                    v.as_str().and_then(|s| match s.to_ascii_lowercase().as_str() {
                        "thinking" | "enabled" | "adaptive" | "on" | "true" | "1" => Some(true),
                        "none" | "disabled" | "off" | "false" | "0" => Some(false),
                        _ => None,
                    })
                })
            })
        })
        .or_else(|| profile_defaults.map(|d| d.thinking));
    let thinking = resolve_thinking_flag(explicit_thinking, effort_str.as_deref(), default_thinking);
    let explicit_budget = val
        .get("max_thinking_tokens")
        .and_then(|v| v.as_i64())
        .or_else(|| val.get("thinking_budget").and_then(|v| v.as_i64()))
        .or_else(|| {
            val.get("thinking")
                .and_then(|t| t.get("budget_tokens"))
                .and_then(|v| v.as_i64())
        })
        .map(|v| v.clamp(1, u32::MAX as i64) as u32)
        .or_else(|| profile_defaults.and_then(|d| d.max_thinking_tokens));
    let effort = effort_str.as_deref().map(map_reasoning_effort);
    // When max_tokens is omitted, scale the default ceiling with reasoning effort so high/medium
    // thinking requests (e.g. complex SVG/code generation) never truncate mid-answer at 4096 tokens.
    let default_max_tokens: i64 = if thinking {
        let eff = effort.unwrap_or(state.sched.cfg.guard_cfg.default_effort);
        if eff > 60 {
            16384
        } else if eff > 25 {
            8192
        } else {
            4096
        }
    } else {
        4096
    };
    let max_tokens = explicit_max_tokens
        .unwrap_or(default_max_tokens)
        .clamp(1, u32::MAX as i64) as u32;
    let mut stop = Vec::new();
    for key in ["stop", "stop_sequences"] {
        if let Some(sv) = val.get(key) {
            if let Some(s) = sv.as_str() {
                if !s.is_empty() { stop.push(s.to_string()); }
            } else if let Some(arr) = sv.as_arr() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() { stop.push(s.to_string()); }
                    }
                }
            }
        }
    }

    let ignore_eos = val.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let priority = val
        .get("priority")
        .and_then(|v| v.as_str().and_then(RequestPriority::parse))
        .unwrap_or_else(|| profile_defaults.map_or(RequestPriority::Interactive, |d| d.priority));
    let confidence_audit = val
        .get("confidence_audit")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| profile_defaults.map_or(false, |d| d.confidence_audit));
    let loop_guard = val.get("loop_guard").and_then(|v| v.as_bool()).unwrap_or(true);
    let prediction_text = extract_openai_prediction_text(val);
    let mut sp = SamplingParams::normalized(
        temp, top_p, top_k, seed, max_tokens, thinking, effort, explicit_budget, stop, &state.sched.cfg.guard_cfg,
    );
    sp.ignore_eos = ignore_eos;
    sp.priority = priority;
    sp.confidence_audit = confidence_audit;
    sp.loop_guard = loop_guard;
    sp.prediction_text = prediction_text;
    (sp, effort_str)
}

/// Parses optional OpenAI `prediction: {"type":"content","content":"..." | [{"type":"text","text":"..."}]}`
/// (capped at 256 KiB UTF-8) for 0-ULP target-verified copy drafting on file edits / rewrites.
fn extract_openai_prediction_text(val: &JsonVal) -> Option<String> {
    const MAX_PRED_BYTES: usize = 262_144;
    let pred = val.get("prediction")?;
    if let Some(s) = pred.as_str() {
        return (!s.is_empty()).then(|| s.chars().take(MAX_PRED_BYTES).collect());
    }
    let content = pred.get("content")?;
    if let Some(s) = content.as_str() {
        if s.is_empty() {
            return None;
        }
        let mut out = String::with_capacity(s.len().min(MAX_PRED_BYTES));
        for ch in s.chars() {
            if out.len() + ch.len_utf8() > MAX_PRED_BYTES {
                break;
            }
            out.push(ch);
        }
        return (!out.is_empty()).then_some(out);
    }
    if let Some(arr) = content.as_arr() {
        let mut out = String::new();
        for part in arr {
            if let Some(t) = part.get("text").and_then(|v| v.as_str()).or_else(|| part.as_str()) {
                for ch in t.chars() {
                    if out.len() + ch.len_utf8() > MAX_PRED_BYTES {
                        return (!out.is_empty()).then_some(out);
                    }
                    out.push(ch);
                }
            }
        }
        return (!out.is_empty()).then_some(out);
    }
    None
}

fn apply_explicit_effort_hint(effort_str: Option<&str>, thinking: bool, messages: &mut Vec<ChatMessage>) {
    if !thinking {
        return;
    }
    // Exact Official DeepSeek-V4.1-Flash-1214 native `Reasoning Effort:` header (`chat_template.jinja`)
    let budget: u32 = match effort_str {
        Some("minimal") | Some("low") => 50,
        Some("medium") | Some("high") | Some("xhigh") => 75,
        Some("max") => 100,
        Some(s) => s.parse::<u32>().ok().filter(|&n| (1..=100).contains(&n)).unwrap_or(75),
        None => 75,
    };
    prepend_system_note(
        messages,
        &format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)"),
        true,
    );
}

/// Extracts plain text from either a JSON string `"content": "..."` OR an OpenAI/Anthropic
/// multi-part array `"content": [{"type":"text","text":"..."}]`.
fn extract_content_text(v: Option<&JsonVal>) -> String {
    let Some(val) = v else { return String::new(); };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(t) = val.get("text").and_then(|x| x.as_str()) {
        return t.to_string();
    }
    if let Some(arr) = val.as_arr() {
        let mut out = String::new();
        for part in arr {
            if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                if !out.is_empty() { out.push('\n'); }
                out.push_str(t);
            } else if let Some(s) = part.as_str() {
                if !out.is_empty() { out.push('\n'); }
                out.push_str(s);
            }
        }
        return out;
    }
    String::new()
}

fn parse_image_url_str(url: &str) -> ImageSource {
    if url.starts_with("data:") {
        ImageSource::DataUrl(url.to_string())
    } else {
        ImageSource::HttpUrl(url.to_string())
    }
}

fn max_images_per_request() -> usize {
    std::env::var("WENFENG_MAX_IMAGES_PER_REQUEST")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(64)
}

/// Single source of truth for parsing OpenAI / Responses / Anthropic image content blocks.
/// Returns `Ok(None)` for non-image blocks, `Ok(Some(src))` for valid image blocks, and
/// `Err(...)` fail-closed when an image-typed block has a missing or non-string source (#88).
fn extract_image_source_from_part(part: &JsonVal) -> Result<Option<ImageSource>, String> {
    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let is_openai_img = ptype == "image_url" || ptype == "input_image" || part.get("image_url").is_some();
    if is_openai_img {
        if let Some(iu) = part.get("image_url") {
            if let Some(u) = iu.as_str() {
                return Ok(Some(parse_image_url_str(u)));
            }
            if let Some(u) = iu.get("url").and_then(|v| v.as_str()) {
                return Ok(Some(parse_image_url_str(u)));
            }
        }
        if let Some(u) = part.get("url").and_then(|v| v.as_str()) {
            return Ok(Some(parse_image_url_str(u)));
        }
        return Err(format!(
            "{} content block is missing a valid image source (expected image_url.url or data URI)",
            if ptype.is_empty() { "image_url" } else { ptype }
        ));
    }
    if ptype == "image" {
        if let Some(src) = part.get("source") {
            let stype = src.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if stype == "base64" {
                if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                    return Ok(Some(ImageSource::Base64(data.to_string())));
                }
            } else if stype == "url" {
                if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                    return Ok(Some(parse_image_url_str(u)));
                }
            }
        }
        if let Some(u) = part.get("url").and_then(|v| v.as_str()) {
            return Ok(Some(parse_image_url_str(u)));
        }
        return Err("image content block is missing a valid image source (expected 'source' base64/url or url)".into());
    }
    Ok(None)
}

/// Rejects only spoofed internal `IMG_SENTINEL` markers; ordinary user text containing literal
/// `"[图像]"` or `"<｜deepseek_image｜>"` is tokenized strictly as literal BPE text and never produces
/// `TOK_DEEPSEEK_IMAGE` (`129_264`).
fn has_image_special_token(s: &str) -> bool {
    s.contains(IMG_SENTINEL)
}

/// Issue #85, #137 & #145: Prepares multiple image sources while strictly enforcing the shared
/// request-level raw byte budget (`WENFENG_MAX_IMAGE_RAW_MB`). Any remote `http(s)://` sources
/// are fetched sequentially against `budget.remaining_raw_bytes()` first so concurrent fetches
/// can never transiently overshoot the budget; CPU decode/resize/BF16-packing still runs in
/// parallel across up to 8 scoped threads.
fn prepare_images_parallel_budget(
    srcs: &[ImageSource],
    vc: &VisionConfig,
    budget: &mut ImageBudget,
) -> Result<Vec<PreparedImage>, String> {
    prepare_images_parallel_budget_with(srcs, vc, budget, vision::fetch_image_bytes_bounded)
}

fn prepare_images_parallel_budget_with<F>(
    srcs: &[ImageSource],
    vc: &VisionConfig,
    budget: &mut ImageBudget,
    mut fetch_remote: F,
) -> Result<Vec<PreparedImage>, String>
where
    F: FnMut(&ImageSource, usize) -> Result<Vec<u8>, String>,
{
    let mut fetched_remote: Vec<Option<ImageSource>> = Vec::new();
    if srcs.iter().any(|s| matches!(s, ImageSource::HttpUrl(_))) {
        fetched_remote.resize_with(srcs.len(), || None);
        for (i, src) in srcs.iter().enumerate() {
            if matches!(src, ImageSource::HttpUrl(_)) {
                let raw = fetch_remote(src, budget.remaining_raw_bytes())?;
                budget.reserve_raw_bytes(raw.len())?;
                fetched_remote[i] = Some(ImageSource::RawBytes(raw));
            }
        }
    }
    let resolved = |i: usize| -> &ImageSource {
        fetched_remote.get(i).and_then(|o| o.as_ref()).unwrap_or(&srcs[i])
    };
    if srcs.len() <= 1 {
        let mut out = Vec::with_capacity(srcs.len());
        for i in 0..srcs.len() {
            out.push(prepare_image(resolved(i), vc)?);
        }
        return Ok(out);
    }
    let n = srcs.len();
    let n_threads = n.min(8);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<PreparedImage, String>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            let res_ref = &results;
            let resolved_ref = &resolved;
            s.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                *res_ref[i].lock().unwrap() = Some(prepare_image(resolved_ref(i), vc));
            });
        }
    });
    let mut out = Vec::with_capacity(n);
    for slot in results {
        match slot.into_inner().unwrap() {
            Some(Ok(img)) => out.push(img),
            Some(Err(e)) => return Err(e),
            None => return Err("parallel image preprocessing missing slot".into()),
        }
    }
    Ok(out)
}

/// Request-scoped multimodal admission budget shared across all messages / input items /
/// `tool_result` / `function_call_output` blocks in a single HTTP request (#104.1 / PR #107).
fn max_image_raw_bytes_per_request() -> usize {
    std::env::var("WENFENG_MAX_IMAGE_RAW_MB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|mb| mb.clamp(1, 1024) * 1024 * 1024)
        .unwrap_or(128 * 1024 * 1024)
}

fn estimate_image_source_raw_bytes(src: &ImageSource) -> usize {
    match src {
        ImageSource::RawBytes(b) => b.len(),
        ImageSource::Base64(s) => (s.len() / 4).saturating_mul(3),
        ImageSource::DataUrl(s) => {
            if let Some((meta, payload)) = s.split_once(',') {
                if meta.to_ascii_lowercase().contains(";base64") {
                    (payload.len() / 4).saturating_mul(3)
                } else {
                    payload.len()
                }
            } else {
                s.len()
            }
        }
        ImageSource::HttpUrl(_) => 0,
    }
}

/// Caps total image/frame count (`WENFENG_MAX_IMAGES_PER_REQUEST`, default 64), pre-decode
/// raw image payload bytes (`WENFENG_MAX_IMAGE_RAW_MB`, default 128 MiB), AND total decoded
/// LLM image tokens (`<= effective_max_context_tokens()`).
struct ImageBudget {
    used_images: usize,
    max_images: usize,
    used_raw_bytes: usize,
    max_raw_bytes: usize,
    used_tokens: usize,
    max_tokens: usize,
}

impl ImageBudget {
    fn new() -> Self {
        Self {
            used_images: 0,
            max_images: max_images_per_request(),
            used_raw_bytes: 0,
            max_raw_bytes: max_image_raw_bytes_per_request(),
            used_tokens: 0,
            max_tokens: crate::scheduler::effective_max_context_tokens(),
        }
    }

    #[cfg(test)]
    fn with_limits(max_images: usize, max_tokens: usize) -> Self {
        Self {
            used_images: 0,
            max_images,
            used_raw_bytes: 0,
            max_raw_bytes: 128 * 1024 * 1024,
            used_tokens: 0,
            max_tokens,
        }
    }

    #[cfg(test)]
    fn with_raw_byte_limit(mut self, max_raw_bytes: usize) -> Self {
        self.max_raw_bytes = max_raw_bytes;
        self
    }

    fn reserve_images(&mut self, count: usize) -> Result<(), String> {
        if self.used_images.saturating_add(count) > self.max_images {
            return Err(format!(
                "too many images in one request (max {}; set WENFENG_MAX_IMAGES_PER_REQUEST to raise)",
                self.max_images
            ));
        }
        self.used_images += count;
        Ok(())
    }

    fn remaining_raw_bytes(&self) -> usize {
        self.max_raw_bytes.saturating_sub(self.used_raw_bytes)
    }

    fn reserve_raw_bytes(&mut self, bytes: usize) -> Result<(), String> {
        let next = self.used_raw_bytes.saturating_add(bytes);
        if next > self.max_raw_bytes {
            return Err(format!(
                "total raw image bytes ({}) exceed request limit ({}; set WENFENG_MAX_IMAGE_RAW_MB to raise)",
                next, self.max_raw_bytes
            ));
        }
        self.used_raw_bytes = next;
        Ok(())
    }

    fn record_prepared(&mut self, imgs: &[PreparedImage]) -> Result<(), String> {
        for img in imgs {
            self.used_tokens = self.used_tokens.saturating_add(img.total_llm_tokens());
            if self.used_tokens > self.max_tokens {
                return Err(format!(
                    "decoded image tokens ({}) exceed effective context limit ({})",
                    self.used_tokens, self.max_tokens
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
fn extract_multimodal_content(
    v: Option<&JsonVal>,
    allow_vision: bool,
) -> Result<(String, Vec<PreparedImage>), String> {
    extract_multimodal_content_budget(v, allow_vision, &mut ImageBudget::new())
}

fn extract_multimodal_content_budget(
    v: Option<&JsonVal>,
    allow_vision: bool,
    budget: &mut ImageBudget,
) -> Result<(String, Vec<PreparedImage>), String> {
    let Some(val) = v else {
        return Ok((String::new(), Vec::new()));
    };
    if let Some(s) = val.as_str() {
        if has_image_special_token(s) {
            return Err("Message content contains image special token '[图像]'. Images should be provided as image content blocks.".into());
        }
        return Ok((s.to_string(), Vec::new()));
    }
    let arr: &[JsonVal] = if let Some(a) = val.as_arr() {
        a
    } else if matches!(val, JsonVal::Obj(_)) {
        std::slice::from_ref(val)
    } else {
        return Ok((String::new(), Vec::new()));
    };
    let vc = VisionConfig::default();
    let mut out = String::new();
    let mut pending_srcs: Vec<ImageSource> = Vec::new();
    for part in arr {
        if let Some(src) = extract_image_source_from_part(part)? {
            if !allow_vision {
                return Err("Image/vision inputs are not supported by this deployment (vision tensors not loaded).".into());
            }
            budget.reserve_images(1)?;
            budget.reserve_raw_bytes(estimate_image_source_raw_bytes(&src))?;
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(IMG_SENTINEL);
            pending_srcs.push(src);
            continue;
        }
        // Native Multi-Frame Video input (`video_url` / `input_video` / `{"type":"video","frames":[...]}`):
        // expands up to 16 keyframes (default 8) directly into the 32L BF16 Vision Engine pipeline!
        let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ptype == "video_url" || ptype == "input_video" || ptype == "video" || part.get("video_url").is_some() {
            if !allow_vision {
                return Err("Video/vision inputs are not supported by this deployment (vision tensors not loaded).".into());
            }
            let max_frames = part
                .get("max_frames")
                .or_else(|| part.get("video_url").and_then(|vu| vu.get("max_frames")))
                .and_then(|v| v.as_i64())
                .map(|n| n.clamp(1, 16) as usize)
                .unwrap_or(8);
            let frame_srcs: Vec<ImageSource> = if let Some(frames_arr) = part.get("frames").and_then(|v| v.as_arr()) {
                let mut srcs = Vec::new();
                for f in frames_arr.iter().take(max_frames) {
                    if let Some(u) = f.as_str() {
                        srcs.push(parse_image_url_str(u));
                    } else if let Some(s) = extract_image_source_from_part(f)? {
                        srcs.push(s);
                    }
                }
                if srcs.is_empty() {
                    return Err("video 'frames' array contains no valid image URLs or data URIs".into());
                }
                srcs
            } else {
                let vurl = part
                    .get("video_url")
                    .and_then(|vu| vu.as_str().or_else(|| vu.get("url").and_then(|x| x.as_str())))
                    .or_else(|| part.get("url").and_then(|x| x.as_str()))
                    .ok_or_else(|| "video content block missing 'video_url.url' or 'frames'".to_string())?;
                let vsrc = parse_image_url_str(vurl);
                // #144: Enforce request raw-byte budget & 32 MiB video cap BEFORE decoding/ffmpeg.
                if !matches!(vsrc, ImageSource::HttpUrl(_)) {
                    let est = estimate_image_source_raw_bytes(&vsrc).saturating_sub(2);
                    let cap = budget.remaining_raw_bytes().min(vision::MAX_VIDEO_RAW_BYTES);
                    if est > cap {
                        return Err(vision::media_raw_limit_message(
                            budget.used_raw_bytes.saturating_add(est),
                            cap,
                            vision::MAX_VIDEO_RAW_BYTES,
                        ));
                    }
                }
                let (frames, video_raw_len) = vision::extract_video_keyframes_bounded(
                    &vsrc,
                    max_frames,
                    budget.remaining_raw_bytes(),
                )?;
                budget.reserve_raw_bytes(video_raw_len)?;
                frames
            };
            budget.reserve_images(frame_srcs.len())?;
            for fsrc in frame_srcs {
                budget.reserve_raw_bytes(estimate_image_source_raw_bytes(&fsrc))?;
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(IMG_SENTINEL);
                pending_srcs.push(fsrc);
            }
            continue;
        }
        if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
            if has_image_special_token(t) {
                return Err("Text block contains image placeholder '[图像]': images must be provided as image content blocks.".into());
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(t);
        } else if let Some(s) = part.as_str() {
            if has_image_special_token(s) {
                return Err("Message content contains image special token '[图像]'. Images should be provided as image content blocks.".into());
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(s);
        }
    }
    let images = prepare_images_parallel_budget(&pending_srcs, &vc, budget)?;
    budget.record_prepared(&images)?;
    Ok((out, images))
}

fn send_http_retry(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    log_http_error("429 Too Many Requests", body);
    let cors = cors_headers();
    let resp = format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_http_503_retry(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    log_http_error("503 Service Unavailable", body);
    let cors = cors_headers();
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 2\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_acquire_error_openai(stream: &mut TcpStream, err: AcquireError) -> std::io::Result<()> {
    match err {
        AcquireError::ContextLengthExceeded { prompt_tokens, max_context } => {
            let body = format!(
                "{{\"error\":{{\"message\":\"This model's maximum context length is {max_context} tokens. However, your messages resulted in {prompt_tokens} tokens. Please reduce the length of the messages.\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"context_length_exceeded\"}}}}"
            );
            send_http(stream, "400 Bad Request", "application/json", &body)
        }
        AcquireError::Overloaded(msg) => {
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"param\":null,\"code\":\"rate_limit_exceeded\"}}}}",
                json_escape(msg)
            );
            send_http_retry(stream, &body)
        }
        AcquireError::MemoryUnavailable(msg) => {
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"param\":null,\"code\":\"insufficient_memory\"}}}}",
                json_escape(msg)
            );
            send_http_503_retry(stream, &body)
        }
    }
}

fn send_acquire_error_anthropic(stream: &mut TcpStream, err: AcquireError) -> std::io::Result<()> {
    match err {
        AcquireError::ContextLengthExceeded { prompt_tokens, max_context } => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: {prompt_tokens} tokens > {max_context} maximum\"}}}}"
            );
            send_http(stream, "400 Bad Request", "application/json", &body)
        }
        AcquireError::Overloaded(msg) => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"{}\"}}}}",
                json_escape(msg)
            );
            send_http_retry(stream, &body)
        }
        AcquireError::MemoryUnavailable(msg) => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"{}\"}}}}",
                json_escape(msg)
            );
            send_http_503_retry(stream, &body)
        }
    }
}

/// Unified token stream driver: runs either live 4-node GPU coordinator (`gpu_tx = Some`)
/// or deterministic `--dry-verify` mode (`gpu_tx = None`), calling `on_tok(tok)` for each emitted token,
/// `check_alive()` every 250ms/500ms for instant client-disconnect cancellation (including during `<think>`,
/// `StreamToolParser` buffering, and long prefills!), and `on_idle()` every 5s for SSE `: keepalive`.
fn run_generation_with_idle<F, I, A>(
    state: &AppState,
    lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    valid_tool_names: &[String],
    on_tok: F,
    on_idle: I,
    check_alive: A,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
    I: FnMut() -> bool,
    A: FnMut() -> bool,
{
    run_generation_with_idle_paced(
        state,
        lease,
        prompt_ids,
        vision_images,
        params,
        sys_prefix_split_pos,
        loop_test,
        true,
        valid_tool_names,
        on_tok,
        on_idle,
        check_alive,
    )
}

/// Summarizes raw model output for `WENFENG_REQ_LOG` as `(out_chars, tc_n, tc_names, tc_hash)`.
/// Filters DSML tool calls against `valid_tool_names` so unoffered/hallucinated DSML names are
/// never logged or counted as tool calls when the response path strips them (#163).
fn telemetry_tool_summary(
    ans_text: &str,
    has_tools: bool,
    valid_tool_names: &[String],
) -> (usize, usize, String, String) {
    let visible_chars = || strip_dsml_tool_blocks_preserve_ws(ans_text).trim().chars().count();
    if !has_tools {
        return (visible_chars(), 0, String::new(), String::new());
    }
    let Some(parsed) = parse_model_tool_calls(ans_text, valid_tool_names) else {
        return (visible_chars(), 0, String::new(), String::new());
    };
    if parsed.calls.is_empty() {
        return (visible_chars(), 0, String::new(), String::new());
    }
    let mut uniq_names: Vec<&str> = Vec::new();
    for c in &parsed.calls {
        if !c.name.is_empty() && !uniq_names.contains(&c.name.as_str()) {
            uniq_names.push(c.name.as_str());
        }
    }
    let mut names = uniq_names.join(",");
    if names.len() > 96 {
        let mut cut = 96;
        while cut > 0 && !names.is_char_boundary(cut) {
            cut -= 1;
        }
        names.truncate(cut);
    }
    let sig = normalize_loop_sig(&format_dsml_parsed_calls(&parsed.calls));
    let hash = fnv1a_hash8(&sig);
    let visible = parsed
        .residual_content
        .as_deref()
        .map(|s| strip_dsml_tool_blocks_preserve_ws(s).trim().chars().count())
        .unwrap_or(0);
    (visible, parsed.calls.len(), names, hash)
}

#[allow(clippy::too_many_arguments)]
fn run_generation_with_idle_paced<F, I, A>(
    state: &AppState,
    mut lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    pace_sse: bool,
    valid_tool_names: &[String],
    mut on_tok: F,
    mut on_idle: I,
    mut check_alive: A,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
    I: FnMut() -> bool,
    A: FnMut() -> bool,
{
    let mut comp_toks = 0u32;
    LAST_GEN_LOOP_DETECTED.with(|c| c.set(false));
    LAST_GEN_GPU_ERROR.with(|c| c.set(false));
    let slot_id_ev = lease.slot_id;
    let prompt_len_ev = prompt_ids.len();
    let cached_ev = lease.prefix_match.matched_tokens;
    let prio_ev = params.priority.as_str();
    let guard_stage_ev = LAST_GEN_LOOP_GUARD_STAGE.with(|c| c.replace("none"));
    state.events.publish(
        "slot_start",
        format!(
            "{{\"slot\":{slot_id_ev},\"prompt_tokens\":{prompt_len_ev},\"cached_tokens\":{cached_ev},\"priority\":\"{prio_ev}\"}}"
        ),
    );
    let log_enabled = req_log_path().is_some();
    let t_gen = Instant::now();
    let mut ttft_ms: f64 = 0.0;
    let mut think_toks_ev: u32 = 0;
    let mut in_think_ev = params.thinking;
    let mut ans_toks_ev: Vec<i32> = Vec::new();
    let finish_telemetry = |comp: u32, ttft: f64, think_n: u32, ans_toks: &[i32], aborted_flag: bool| {
        if !log_enabled {
            return;
        }
        let wall_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        let runaway = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
        let (out_chars, tc_n, tc_names, tc_hash) = if ans_toks.is_empty() {
            (0usize, 0usize, String::new(), String::new())
        } else {
            let ans_text = state.tok.decode(ans_toks);
            telemetry_tool_summary(&ans_text, params.has_tools, valid_tool_names)
        };
        let fin = if aborted_flag {
            "aborted"
        } else if runaway {
            "runaway"
        } else if tc_n > 0 {
            "tool_calls"
        } else if comp >= params.max_tokens {
            "length"
        } else {
            "stop"
        };
        append_req_telemetry_jsonl(
            slot_id_ev,
            prio_ev,
            prompt_len_ev,
            cached_ev,
            think_n,
            comp,
            if comp > 0 { ttft } else { wall_ms },
            wall_ms,
            params.temperature,
            params.has_tools,
            guard_stage_ev,
            runaway,
            aborted_flag,
            fin,
            out_chars,
            tc_n,
            &tc_names,
            &tc_hash,
        );
    };
    if let Some(ref gpu_tx) = state.gpu_tx {
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let (out_tx, out_rx) = mpsc::channel();
        let req_seed = params.seed.unwrap_or_else(|| {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x517C_C1B7_2722_0A95);
            let seq = state.sched.metrics.requests_total.load(Ordering::Relaxed);
            ns ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        });
        let plugin = lease.plugin;
        let prediction_ids = params.prediction_text.as_deref().and_then(|txt| {
            let mut toks = state.tok.encode_literal(txt);
            if toks.len() > 65_536 {
                toks.truncate(65_536);
            }
            (toks.len() >= 8).then_some(toks)
        });
        let job = GpuJob {
            lease,
            prompt_ids,
            prediction_ids,
            vision_images,
            max_tokens: params.max_tokens,
            sample_cfg: SlotSampleCfg {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k,
                seed: req_seed,
            },
            cancel,
            out_tx,
            json_fsm: if let Some(ref sc) = params.json_schema {
                Some(JsonGrammarFsm::with_schema(Arc::clone(sc), params.thinking))
            } else if params.json_strict {
                Some(JsonGrammarFsm::new(true, params.thinking))
            } else {
                None
            },
            pivot_mask: if params.min_think_tokens > 0
                || (params.force_tool_after_think && params.has_tools && !params.json_strict)
            {
                let prefix = if params.force_tool_after_think && params.has_tools && !params.json_strict {
                    state.tok.encode_assistant_text("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"", true)
                } else {
                    Vec::new()
                };
                Some(crate::gpu_worker::ToolPivotMask::new(params.min_think_tokens, prefix))
            } else {
                None
            },
            prefill_only_state: false,
            plugin,
            has_tools: params.has_tools,
            ignore_eos: params.ignore_eos,
            sys_prefix_split_pos,
            priority: params.priority,
            loop_guard: params.loop_guard,
        };
        if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
            LAST_GEN_GPU_ERROR.with(|c| c.set(true));
            finish_telemetry(0, 0.0, 0, &[], true);
            return (0, true);
        }
        let pace_ms: u64 = std::env::var("WENFENG_SSE_PACE_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4)
            .min(50);
        let mut pending_burst: std::collections::VecDeque<GpuTokenEvent> = std::collections::VecDeque::new();
        let mut last_alive_chk = Instant::now();
        let mut last_keepalive = Instant::now();
        loop {
            let ev = if let Some(queued) = pending_burst.pop_front() {
                if pace_sse
                    && pace_ms > 0
                    && matches!(queued, GpuTokenEvent::Token(_))
                    && state.sched.metrics.active_prefills.load(Ordering::Relaxed) > 0
                {
                    thread::sleep(Duration::from_millis(pace_ms));
                }
                Ok(queued)
            } else {
                out_rx.recv_timeout(Duration::from_millis(500))
            };
            match ev {
                Ok(GpuTokenEvent::Token(tok)) => {
                    if pace_sse
                        && pace_ms > 0
                        && pending_burst.is_empty()
                        && state.sched.metrics.active_prefills.load(Ordering::Relaxed) > 0
                    {
                        for _ in 0..5 {
                            match out_rx.try_recv() {
                                Ok(e) => {
                                    let is_end = !matches!(e, GpuTokenEvent::Token(_));
                                    pending_burst.push_back(e);
                                    if is_end {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    // Universal 250ms peer liveness check (both streaming and non-streaming!) so
                    // disconnected clients cancel GPU work immediately even during silent `<think>`
                    // or `StreamToolParser` buffering.
                    if last_alive_chk.elapsed() >= Duration::from_millis(250) {
                        last_alive_chk = Instant::now();
                        if !check_alive() {
                            finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                            return (comp_toks, true);
                        }
                    }
                    // Periodic SSE keepalive even while tokens arrive (prevents client/proxy idle
                    // timeouts during long buffered DSML tool calls or Responses-API buffering).
                    // 500ms cadence: silent on active wire (<4.5s), bounds first-gap to <= ~5.0s (Issue #77).
                    if last_keepalive.elapsed() >= SSE_KEEPALIVE_CHECK_INTERVAL {
                        last_keepalive = Instant::now();
                        if !on_idle() {
                            finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                            return (comp_toks, true);
                        }
                    }
                    if comp_toks == 0 {
                        ttft_ms = t_gen.elapsed().as_secs_f64() * 1e3;
                    }
                    if in_think_ev {
                        if tok == TOKEN_THINK_END {
                            in_think_ev = false;
                        } else {
                            think_toks_ev += 1;
                        }
                    } else if log_enabled && tok != TOKEN_EOS {
                        ans_toks_ev.push(tok);
                    }
                    comp_toks += 1;
                    state.sched.metrics.tokens_generated.fetch_add(1, Ordering::Relaxed);
                    if !on_tok(tok) {
                        finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                        return (comp_toks, true);
                    }
                }
                Ok(GpuTokenEvent::LoopDetected) => {
                    LAST_GEN_LOOP_DETECTED.with(|c| c.set(true));
                    state.events.publish(
                        "loop_detected",
                        format!("{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks}}}"),
                    );
                    break;
                }
                Ok(GpuTokenEvent::Done) | Ok(GpuTokenEvent::StateReady(_)) => break,
                Ok(GpuTokenEvent::Error) => {
                    LAST_GEN_GPU_ERROR.with(|c| c.set(true));
                    finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                    return (comp_toks, true);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    last_alive_chk = Instant::now();
                    if !check_alive() {
                        finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                        return (comp_toks, true);
                    }
                    if last_keepalive.elapsed() >= SSE_KEEPALIVE_CHECK_INTERVAL {
                        last_keepalive = Instant::now();
                        if !on_idle() {
                            finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                            return (comp_toks, true);
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    LAST_GEN_GPU_ERROR.with(|c| c.set(true));
                    finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                    return (comp_toks, true);
                }
            }
        }
        state.events.publish(
            "slot_done",
            format!(
                "{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks},\"wall_ms\":{:.1},\"loop_detected\":{}}}",
                t_gen.elapsed().as_secs_f64() * 1e3,
                LAST_GEN_LOOP_DETECTED.with(|c| c.get())
            ),
        );
        finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, false);
        (comp_toks, false)
    } else {
        for step in 0..params.max_tokens {
            if lease.reserve(prompt_ids.len() + step as usize + 1).is_err() {
                finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                return (comp_toks, true);
            }
            let mut tok = BatchScheduler::dry_verify_step_token(step, params.thinking, loop_test);
            let trig = lease.filter_committed_token(&mut tok, &state.sched.metrics);
            if !params.ignore_eos && tok == TOKEN_EOS {
                if params.loop_guard && trig == wenfeng_guard::GuardTrigger::LoopDetected {
                    LAST_GEN_LOOP_DETECTED.with(|c| c.set(true));
                }
                break;
            }
            if comp_toks == 0 {
                ttft_ms = t_gen.elapsed().as_secs_f64() * 1e3;
            }
            if in_think_ev {
                if tok == TOKEN_THINK_END {
                    in_think_ev = false;
                } else {
                    think_toks_ev += 1;
                }
            } else if log_enabled && tok != TOKEN_EOS {
                ans_toks_ev.push(tok);
            }
            comp_toks += 1;
            state.sched.metrics.tokens_generated.fetch_add(1, Ordering::Relaxed);
            if !on_tok(tok) {
                finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, true);
                return (comp_toks, true);
            }
            if loop_test {
                thread::sleep(Duration::from_millis(1));
            }
        }
        state.events.publish(
            "slot_done",
            format!(
                "{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks},\"wall_ms\":{:.1},\"loop_detected\":{}}}",
                t_gen.elapsed().as_secs_f64() * 1e3,
                LAST_GEN_LOOP_DETECTED.with(|c| c.get())
            ),
        );
        finish_telemetry(comp_toks, ttft_ms, think_toks_ev, &ans_toks_ev, false);
        (comp_toks, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generation<F>(
    stream: &TcpStream,
    state: &AppState,
    lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    valid_tool_names: &[String],
    on_tok: F,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
{
    run_generation_with_idle_paced(
        state,
        lease,
        prompt_ids,
        vision_images,
        params,
        sys_prefix_split_pos,
        loop_test,
        false,
        valid_tool_names,
        on_tok,
        || peer_socket_alive(stream),
        || peer_socket_alive(stream),
    )
}

/// Pure decision for `/health` status. A live-GPU
/// head with dead worker ranks must NOT report 200 (silent zombie head: all ranks dead but
/// /health 200). Non-cluster (dry-run/scheduler-only) mode has no ranks to check,
/// so it stays 200.
fn health_status(live_gpu: bool, workers_alive: usize) -> (&'static str, &'static str) {
    if live_gpu && workers_alive < 3 {
        ("503 Service Unavailable", "degraded")
    } else {
        ("200 OK", "ok")
    }
}

#[cfg(test)]
mod health_tests {
    use super::health_status;

    // /health must not report 200 while a
    // live-GPU head has dead worker ranks.
    #[test]
    fn test_health_status_degrades_when_workers_dead() {
        assert_eq!(health_status(true, 3).0, "200 OK");
        assert_eq!(health_status(true, 2).0, "503 Service Unavailable");
        assert_eq!(health_status(true, 0).0, "503 Service Unavailable");
        // Non-cluster (dry-run/scheduler-only) mode has no ranks to check: stays 200.
        assert_eq!(health_status(false, 0).0, "200 OK");
        assert_eq!(health_status(true, 3).1, "ok");
        assert_eq!(health_status(true, 0).1, "degraded");
    }
}

fn handle_health(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let (avail_mib, swap_mib) = BatchScheduler::host_mem_mib();
    let (active, used_p, free_p, cached_blks, p_hits, bridge_hits, p_saved, radix_leaves) = {
        let p = state.sched.kv_pool.lock().unwrap();
        (
            p.active_slots(), p.used_pages(), p.free_pages(),
            p.cached_prefix_blocks(), p.prefix_hits_total, p.swa_bridge_hits,
            p.prefix_tokens_saved, p.radix_leaf_count(),
        )
    };
    let live_gpu = state.gpu_tx.is_some();
    let m = &state.sched.metrics;
    let waiting = m.waiting_requests.load(Ordering::Relaxed);
    let wd_tripped = m.watchdog_tripped.load(Ordering::Relaxed);
    let wd_trips = m.watchdog_total_trips.load(Ordering::Relaxed);
    let total_pages = state.sched.cfg.max_kv_pages;
    let gt = state.gpu_telemetry.lock().map(|g| g.clone()).unwrap_or_default();
    let temp_json = match gt.gpu_temp_c {
        Some(t) => format!("{t:.1}"),
        None => "null".to_string(),
    };
    let clk_json = match gt.gpu_clock_mhz {
        Some(c) => format!("{c}"),
        None => "null".to_string(),
    };
    // Report worker-rank liveness; 503 when a
    // live-GPU head has dead ranks.
    let workers_alive = m.cluster_workers_alive.load(Ordering::Relaxed);
    let (status_line, status_word) = health_status(live_gpu, workers_alive);
    let pressure = state.sched.update_pressure_level(used_p, total_pages, active, waiting as usize);
    let body = format!(
        "{{\"status\":\"{status_word}\",\"engine\":\"WenFeng\",\"version\":\"{}\",\"live_gpu\":{},\"workers_alive\":{},\"gpu_name\":\"{}\",\"gpu_temp_c\":{},\"gpu_clock_mhz\":{},\"vision\":{},\"mode\":\"{}\",\"pressure_level\":\"{}\",\"max_concurrency\":{},\"active_slots\":{},\"waiting_requests\":{},\"kv_pages_used\":{},\"kv_pages_free\":{},\"kv_pool_used_pages\":{},\"kv_pool_total_pages\":{},\"prefix_cached_blocks\":{},\"prefix_hits\":{},\"swa_bridge_hits\":{},\"prefix_tokens_saved\":{},\"radix_leaves\":{},\"watchdog_tripped\":{},\"watchdog_total_trips\":{},\"mem_available_mib\":{},\"swap_used_mib\":{},\"vocab_size\":{}}}",
        env!("CARGO_PKG_VERSION"),
        live_gpu, workers_alive, json_escape(&gt.gpu_name), temp_json, clk_json,
        state.has_vision, state.sched.cfg.mode.label(), pressure.as_str(), state.sched.cfg.max_concurrency,
        active, waiting, used_p, free_p, used_p, total_pages, cached_blks, p_hits, bridge_hits, p_saved, radix_leaves,
        wd_tripped, wd_trips, avail_mib, swap_mib, state.tok.vocab_size()
    );
    send_http(stream, status_line, "application/json", &body)
}

/// Additional observability series appended to `/metrics` (additive; existing
/// series are unchanged): loop-trigger cause split + explicit tool-parse failures.
fn observability_metrics_lines(m: &crate::scheduler::ServerMetrics) -> String {
    format!(
        "wenfeng_guard_loop_triggers_runaway {}\nwenfeng_guard_loop_triggers_request {}\nwenfeng_tool_parse_errors {}\n",
        m.guard_loop_triggers_runaway.load(Ordering::Relaxed),
        m.guard_loop_triggers_request.load(Ordering::Relaxed),
        m.tool_parse_errors.load(Ordering::Relaxed),
    )
}

fn handle_metrics(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let (avail_mib, swap_mib) = BatchScheduler::host_mem_mib();
    let (active, used_p, free_p, cached_blks, p_hits, bridge_hits, p_saved, p_evict, radix_leaves) = {
        let p = state.sched.kv_pool.lock().unwrap();
        (
            p.active_slots(), p.used_pages(), p.free_pages(),
            p.cached_prefix_blocks(), p.prefix_hits_total, p.swa_bridge_hits,
            p.prefix_tokens_saved, p.prefix_evictions, p.radix_leaf_count(),
        )
    };
    let m = &state.sched.metrics;
    let waiting = m.waiting_requests.load(Ordering::Relaxed);
    let wd_tripped = usize::from(m.watchdog_tripped.load(Ordering::Relaxed));
    let wd_trips = m.watchdog_total_trips.load(Ordering::Relaxed);
    let total_pages = state.sched.cfg.max_kv_pages;
    let gt = state.gpu_telemetry.lock().map(|g| g.clone()).unwrap_or_default();
    let mut body = format!(
        concat!(
            "wenfeng_active_slots {}\n",
            "wenfeng_waiting_requests {}\n",
            "wenfeng_max_concurrency {}\n",
            "wenfeng_kv_pages_used {}\n",
            "wenfeng_kv_pages_free {}\n",
            "wenfeng_kv_pool_used_pages {}\n",
            "wenfeng_kv_pool_total_pages {}\n",
            "wenfeng_prefix_cached_blocks {}\n",
            "wenfeng_prefix_hits_total {}\n",
            "wenfeng_swa_bridge_hits_total {}\n",
            "wenfeng_prefix_tokens_saved {}\n",
            "wenfeng_prefix_evictions_total {}\n",
            "wenfeng_radix_leaves {}\n",
            "wenfeng_requests_total {}\n",
            "wenfeng_requests_completed {}\n",
            "wenfeng_requests_aborted {}\n",
            "wenfeng_requests_backpressured {}\n",
            "wenfeng_tokens_generated {}\n",
            "wenfeng_guard_budget_triggers {}\n",
            "wenfeng_guard_loop_triggers {}\n",
            "wenfeng_watchdog_tripped {}\n",
            "wenfeng_watchdog_total_trips {}\n",
            "wenfeng_mem_available_mib {}\n",
            "wenfeng_swap_used_mib {}\n"
        ),
        active, waiting, state.sched.cfg.max_concurrency, used_p, free_p, used_p, total_pages,
        cached_blks, p_hits, bridge_hits, p_saved, p_evict, radix_leaves,
        m.requests_total.load(Ordering::Relaxed),
        m.requests_completed.load(Ordering::Relaxed),
        m.requests_aborted.load(Ordering::Relaxed),
        m.requests_backpressured.load(Ordering::Relaxed),
        m.tokens_generated.load(Ordering::Relaxed),
        m.guard_budget_triggers.load(Ordering::Relaxed),
        m.guard_loop_triggers.load(Ordering::Relaxed),
        wd_tripped, wd_trips, avail_mib, swap_mib
    );
    body.push_str(&observability_metrics_lines(m));
    if let Some(t) = gt.gpu_temp_c {
        body.push_str(&format!("wenfeng_gpu_temp_celsius {t:.1}\n"));
    }
    if let Some(c) = gt.gpu_clock_mhz {
        body.push_str(&format!("wenfeng_gpu_clock_mhz {c}\n"));
    }
    send_http(stream, "200 OK", "text/plain; version=0.0.4", &body)
}

fn handle_models(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let modalities = if state.has_vision { "[\"text\",\"image\"]" } else { "[\"text\"]" };
    let vis_flag = if state.has_vision { "true" } else { "false" };
    let ids = state.plugins.lock().unwrap().active_model_ids(&state.sched.cfg.model_name);
    let eff_cap = crate::scheduler::effective_max_context_tokens();
    let max_out = max_output_tokens_limit();
    let kv_pages_total = state.sched.cfg.max_kv_pages;
    let kv_capacity_tokens = (kv_pages_total / 5) * 128;
    let eff_ctx = eff_cap.min(kv_capacity_tokens);
    let items: Vec<String> = ids
        .iter()
        .map(|id| {
            format!(
                "{{\"id\":\"{}\",\"object\":\"model\",\"created\":1766188800,\"owned_by\":\"WenFeng\",\"max_model_len\":{eff_cap},\"context_length\":{eff_cap},\"context_window\":{eff_cap},\"max_input_tokens\":{eff_cap},\"effective_context_tokens\":{eff_ctx},\"kv_pages_total\":{kv_pages_total},\"kv_capacity_tokens\":{kv_capacity_tokens},\"max_output_tokens\":{max_out},\"input_modalities\":{modalities},\"modalities\":{modalities},\"supported_thinking_params\":[\"enable_thinking\",\"thinking\",\"reasoning_effort\",\"max_thinking_tokens\",\"chat_template_kwargs.thinking\"],\"capabilities\":{{\"tools\":true,\"tool_choice\":[\"none\",\"auto\",\"required\",\"function\"],\"thinking\":true,\"reasoning\":true,\"vision\":{vis_flag},\"streaming\":true,\"json_mode\":true,\"vision_box_2d\":true,\"lora\":true,\"lora_trust_audit\":true,\"glp\":true,\"swarm_fanout\":true,\"swarm_slash\":true,\"priority_queue\":true,\"prefix_pin_ttl\":true,\"confidence_audit\":true,\"context_intel\":true,\"state_hmac_isolation\":true,\"events_sse\":true}}}}",
                json_escape(id)
            )
        })
        .collect();
    let body = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
    send_http(stream, "200 OK", "application/json", &body)
}

/// Strictly opt-in 3-Regime noise stripping (`context_guard: "strip_noise"`, OFF by default).
/// Skips any message carrying `template_special_ranges` (tool/system preambles) so byte offsets
/// recorded by `configure_tools_for_request` / `inject_system_note` are never invalidated.
fn apply_opt_in_context_guard(val: &JsonVal, messages: &mut [ChatMessage]) {
    if !matches!(
        val.get("context_guard").and_then(|v| v.as_str()),
        Some("strip_noise") | Some("regime3")
    ) {
        return;
    }
    for m in messages.iter_mut() {
        if m.images.is_empty() && m.template_special_ranges.is_empty() && m.content.len() >= 1024 {
            let rep = strip_ambient_noise(&m.content, DEFAULT_NOISE_TAU_BPB);
            if rep.removed_bytes > 0 {
                m.content = rep.cleaned_text;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CrossTurnLoopAction {
    None,
    Pivot { period: usize, cycles: usize, tools: String },
    Break { period: usize, cycles: usize, tools: String },
}

/// Returns true when `text` contains a concrete date/time payload (`2026-12-29`,
/// `2026-12-29T20:40:00Z`, `20:40:00`, `2026年12月29日`, `20时40分`, ...). Distinguishes
/// harness-injected time context (`time-context: 2026-12-29 20:40:00`) from genuine user
/// turns starting with those words (#138/#143).
fn has_time_payload(text: &str) -> bool {
    let b = text.as_bytes();
    let digit = |i: usize| b.get(i).is_some_and(|c| c.is_ascii_digit());
    for i in 0..b.len() {
        // YYYY-MM-DD or YYYY/MM/DD
        if i + 10 <= b.len()
            && digit(i)
            && digit(i + 1)
            && digit(i + 2)
            && digit(i + 3)
            && matches!(b[i + 4], b'-' | b'/')
            && digit(i + 5)
            && digit(i + 6)
            && b[i + 7] == b[i + 4]
            && digit(i + 8)
            && digit(i + 9)
        {
            return true;
        }
        // H:MM (also matches HH:MM at i+1)
        if digit(i) && b.get(i + 1) == Some(&b':') && digit(i + 2) && digit(i + 3) {
            return true;
        }
    }
    // #143: Tight zero-allocation CJK date (`M月D日`/`号`, covering `YYYY年M月D日`) & clock (`H时M分`/`H点M分`).
    // Keeps partial phrases (`3月发布`, `20时开会`) and durations (`等 2 分钟`) genuine.
    for (idx, ch) in text.char_indices() {
        let is_date = ch == '月';
        let is_clock = ch == '时' || ch == '点';
        if !is_date && !is_clock {
            continue;
        }
        let before = b[..idx].iter().rev().take_while(|c| c.is_ascii_digit()).count();
        let after_start = idx + ch.len_utf8();
        let after = b[after_start..].iter().take_while(|c| c.is_ascii_digit()).count();
        if !(1..=2).contains(&before) || !(1..=2).contains(&after) {
            continue;
        }
        let tail = &text[after_start + after..];
        if (is_date && (tail.starts_with('日') || tail.starts_with('号')))
            || (is_clock && tail.starts_with('分'))
        {
            return true;
        }
    }
    false
}

/// Bare time-context prefixes (including Markdown heading / newline / bracketed context wrappers)
/// are only treated as automated when followed by an actual timestamp (#138/#143).
fn starts_with_timestamped_context(tr: &str) -> bool {
    if tr.contains('?') || tr.contains('？') {
        return false;
    }
    let low = tr.to_ascii_lowercase();
    const ASCII_PREFIXES: [&str; 8] = [
        "current time:",
        "current time ",
        "current date:",
        "current date ",
        "local time:",
        "system time:",
        "current date/time:",
        "current datetime:",
    ];
    for prefix in ASCII_PREFIXES {
        if let Some(rest) = low.strip_prefix(prefix) {
            return has_time_payload(rest);
        }
    }
    for prefix in ["当前时间:", "当前时间：", "当前系统时间", "系统时间:", "系统时间：", "时间上下文"] {
        if let Some(rest) = tr.strip_prefix(prefix) {
            return has_time_payload(rest);
        }
    }
    let stripped_md = low
        .trim_start_matches(|c: char| matches!(c, '#' | '*' | '-' | ' ' | '\t'))
        .trim_start();
    for tag in ["time-context", "time_context", "time context"] {
        if let Some(rest) = stripped_md.strip_prefix(tag) {
            let sep = rest.chars().next();
            if matches!(sep, Some(':' | '：' | '\n' | '\r' | ' ' | '\t' | '·' | '-' | ']' | '>')) {
                return has_time_payload(rest);
            }
        }
    }
    if let Some(rest) = tr.strip_prefix("上下文注入") {
        let r = rest.trim_start();
        return r.starts_with('·')
            || r.starts_with(':')
            || r.starts_with('：')
            || r.starts_with('[')
            || r.starts_with('<')
            || has_time_payload(r);
    }
    if let Some(rest) = tr.strip_prefix("[上下文注入]") {
        let r_low = rest.to_ascii_lowercase();
        return r_low.contains("time-context")
            || r_low.contains("time_context")
            || r_low.contains("time context")
            || has_time_payload(rest);
    }
    if tr.starts_with("[上下文注入") && tr.contains(']') {
        let r_low = tr.to_ascii_lowercase();
        return r_low.contains("time-context")
            || r_low.contains("time_context")
            || r_low.contains("time context")
            || has_time_payload(tr);
    }
    if low.starts_with("context injection") || low.starts_with("[context injection") {
        return low.contains("time-context")
            || low.contains("time_context")
            || low.contains("time context")
            || has_time_payload(tr);
    }
    false
}

fn is_automated_context_injection(m: &ChatMessage) -> bool {
    if m.role != "user" || !m.images.is_empty() {
        return false;
    }
    let tr = m.content.trim();
    // Machine-structured harness injections (`<tool_result>`, `<tool_response>`, `<system-reminder>`,
    // `<environment_context>`, and client-side `Repeated tool call detected:` alerts that quote tool
    // arguments) legitimately exceed 2 KB in production; recognize them before the short length cap!
    if tr.starts_with("<tool_result")
        || tr.starts_with("<tool_response")
        || tr.starts_with("<system-reminder>")
        || tr.starts_with("<system-reminder ")
        || tr.starts_with("<environment_context>")
        || tr.starts_with("<environment_context ")
        || (tr.starts_with("Repeated tool call detected:")
            && (tr.contains("\n- tool:") || tr.contains("consecutive_calls:")))
    {
        return true;
    }
    if m.content.len() > 2048 {
        return false;
    }
    // Short client-harness loop reminders must NOT reset WenFeng's CrossTurnLoopGuard back to 0!
    if (tr.starts_with("You are repeating the exact same tool call")
        || tr.starts_with("You have repeated the exact same tool call"))
        && tr.contains("identical arguments")
        && !tr.contains('?')
        && !tr.contains('？')
    {
        return true;
    }
    if tr.contains('?') || tr.contains('？') {
        return false;
    }
    let low = tr.to_ascii_lowercase();
    low.starts_with("<time-context")
        || low.starts_with("<time_context")
        || low.starts_with("<time>")
        || low.starts_with("[time-context")
        || low.starts_with("[time_context")
        || low.starts_with("[time context")
        || starts_with_timestamped_context(tr)
        || tr.starts_with("[当前时间")
        || tr.starts_with("[系统时间")
        || ((low.starts_with("<context")
            || low.starts_with("<system_context")
            || low.starts_with("<runtime_context")
            || low.starts_with("<attached_context")
            || low.starts_with("<injected")
            || low.starts_with("[context")
            || low.starts_with("<!--")
            || low.starts_with("---")
            || low.starts_with("{\"type\":\"time-context")
            || low.starts_with("{\"type\": \"time-context"))
            && (low.contains("time-context")
                || low.contains("time_context")
                || low.contains("time context")))
}

/// Returns true only when ASCII digit run `bytes[start..end]` looks like a volatile timestamp,
/// date/time field, long epoch/UUID-style ID (>=10 digits), or rotating filename stem (`rdp62061.png`,
/// `shot-1234.png`, `file_20261229.log`). Keeps short numeric arguments (coordinates `x:100`, ports
/// `8001`, page/case indices `page_1`/`case_0001`) distinct so legitimate numeric iteration never trips.
fn loop_digit_run_is_volatile(bytes: &[u8], start: usize, end: usize) -> bool {
    let len = end - start;
    if len >= 10 {
        return true;
    }
    let prev = if start > 0 { Some(bytes[start - 1]) } else { None };
    let next = bytes.get(end).copied();
    // Clock time component (`HH:MM` / `HH:MM:SS` — requires a digit on the other side of `:`, never JSON `"x":100`).
    let is_time_sep = (prev == Some(b':') && start >= 2 && bytes[start - 2].is_ascii_digit())
        || (next == Some(b':') && end + 1 < bytes.len() && bytes[end + 1].is_ascii_digit());
    if is_time_sep && len <= 4 {
        return true;
    }
    // Date component (`YYYY-MM-DD` / `YYYY/MM/DD` — requires a digit neighbor across `-` or `/`).
    // #184: A 4-digit run is a year only when the neighboring month/day component is 1-2 digits,
    // so 4-digit progress counters (`1000/2000`) and ranges (`1000-2000`) stay distinct!
    let date_left = matches!(prev, Some(b'-' | b'/')) && start >= 2 && bytes[start - 2].is_ascii_digit();
    let date_right = matches!(next, Some(b'-' | b'/')) && end + 1 < bytes.len() && bytes[end + 1].is_ascii_digit();
    let left_run = if date_left {
        bytes[..start - 1].iter().rev().take_while(|b| b.is_ascii_digit()).count()
    } else {
        0
    };
    let right_run = if date_right {
        bytes[end + 1..].iter().take_while(|b| b.is_ascii_digit()).count()
    } else {
        0
    };
    let year_ok = len == 4 && ((date_left && left_run <= 2) || (date_right && right_run <= 2));
    // Require a 4-digit year neighbor or a 3-part date chain (`YYYY-MM-DD`, `12-30-26`) so
    // 2-part ranges/ratios (`rows 1-10..1-12`, `batch 1/10..1/12`, `pages 10-20`) stay distinct!
    let prev_date_chain = date_left
        && left_run <= 2
        && start >= left_run + 3
        && matches!(bytes[start - left_run - 2], b'-' | b'/')
        && bytes[start - left_run - 3].is_ascii_digit();
    let next_date_chain = date_right
        && right_run <= 2
        && end + right_run + 2 < bytes.len()
        && matches!(bytes[end + right_run + 1], b'-' | b'/')
        && bytes[end + right_run + 2].is_ascii_digit();
    let short_date_ok = len == 2
        && ((date_left && date_right)
            || (date_left && left_run == 4)
            || (date_right && right_run == 4)
            || prev_date_chain
            || next_date_chain);
    if year_ok || short_date_ok {
        return true;
    }
    // Compact timestamps / temp IDs inside filenames (`shot_20261229_203011.png`, `rdp-123456-click.png`).
    if len >= 6
        && (matches!(prev, Some(b'_' | b'-' | b'T' | b't'))
            || matches!(next, Some(b'_' | b'-' | b'T' | b't' | b'Z' | b'z')))
    {
        return true;
    }
    // Volatile timing durations (`125ms`, `45us`, `0.42s`, `12.34ms`) inside tool stdout/stderr
    // so identical commands whose only output delta is elapsed latency stay recognized as unchanged.
    let is_unit_after = |idx: usize| -> bool {
        let b0 = bytes.get(idx).copied();
        let b1 = bytes.get(idx + 1).copied();
        let b2 = bytes.get(idx + 2).copied();
        (matches!(b0, Some(b'm' | b'u' | b'n'))
            && b1 == Some(b's')
            && !b2.is_some_and(|c| c.is_ascii_alphanumeric()))
            || (b0 == Some(b's') && !b1.is_some_and(|c| c.is_ascii_alphanumeric()))
    };
    if is_unit_after(end)
        && (next != Some(b's') || (prev == Some(b'.') && start >= 2 && bytes[start - 2].is_ascii_digit()))
    {
        return true;
    }
    if next == Some(b'.') {
        let frac_end = end + 1 + bytes[end + 1..].iter().take_while(|b| b.is_ascii_digit()).count();
        if frac_end > end + 1 && is_unit_after(frac_end) {
            return true;
        }
    }
    // Rotating filename/stem counters (`rdp62061.png`, `shot-1234.png`, `file_20261229.log`, `tmp12345`).
    if len >= 4 {
        if prev.is_some_and(|b| b.is_ascii_alphabetic()) {
            return true;
        }
        if next == Some(b'.') {
            let ext_len = bytes[end + 1..].iter().take_while(|b| b.is_ascii_alphabetic()).count();
            if (2..=5).contains(&ext_len) {
                return true;
            }
        }
    }
    false
}

/// Normalizes a tool-call or assistant-reply signature for cross-turn loop comparison:
/// folds whitespace runs and volatile digit runs (timestamps, dates, long IDs, rotating filenames)
/// while preserving meaningful numeric arguments (coordinates, ports, page numbers).
fn normalize_loop_sig(s: &str) -> String {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let mut out = String::with_capacity(trimmed.len().min(2048));
    let mut i = 0usize;
    let mut in_ws = false;
    while i < bytes.len() && out.len() < 2048 {
        let b = bytes[i];
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if loop_digit_run_is_volatile(bytes, start, i) {
                out.push('#');
            } else {
                let take = (i - start).min(2048 - out.len());
                out.push_str(&trimmed[start..start + take]);
            }
            in_ws = false;
        } else if b.is_ascii_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
            i += 1;
        } else if let Some(ch) = trimmed[i..].chars().next() {
            if ch.is_whitespace() {
                if !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(ch);
                in_ws = false;
            }
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn summarize_dsml_tool_names(dsml_slices: &[&str]) -> String {
    let mut names: Vec<String> = Vec::new();
    for dsml in dsml_slices {
        let mut pos = 0usize;
        while let Some((ts, _)) = find_next_dsml_tag(dsml, pos, false) {
            let Some(t) = dsml_tag_at(dsml, ts) else { break };
            pos = t.header_end;
            if !t.is_close && is_invoke_alias(&t.word) {
                if let Some(nm) = extract_xml_attr(&t.header, "name")
                    .or_else(|| extract_xml_attr(&t.header, "function"))
                {
                    if !nm.is_empty() && !names.contains(&nm) {
                        names.push(nm);
                    }
                }
            }
        }
    }
    if names.is_empty() {
        "tool_call".to_string()
    } else {
        names.join(" -> ")
    }
}

/// Unified, lightweight classifier for synthetic `role: "user"` image follow-ups injected right
/// after `role: "tool"` (#147/#159/#160/#161). Matches ONLY empty captions, `<tool_result>`/`<tool_response>`,
/// bracketed machine tags (`[image]`/`[screenshot ...]`/`[tool ...]`), or a pure wrapper/path whose
/// entire remainder is empty, a short ack, a single path/URL token, or a case-insensitive filename
/// (with optional spaces) present in the preceding tool output/DSML. Any human prose/question resets!
fn is_synthetic_image_caption(tr: &str, tool_text: &str, asst_dsml: Option<&str>) -> bool {
    const EXTS: [&str; 6] = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"];
    const SIMPLE_ACKS: [&str; 17] = [
        "ok",
        "loaded",
        "done",
        "success",
        "ready",
        "saved",
        "tool",
        "the tool",
        "tool output",
        "the tool output",
        "tool result",
        "the tool result",
        "tool call",
        "the tool call",
        "read_image",
        "read_file",
        "read",
    ];
    const ASCII_WRAPPERS: [&str; 19] = [
        "image loaded",
        "image from",
        "attached image",
        "here is the image",
        "screenshot file:",
        "screenshot path:",
        "screenshot:",
        "tool image",
        "tool result:",
        "image file:",
        "image path:",
        "image:",
        "file:",
        "path:",
        "attachment:",
        "attached file:",
        "read image:",
        "loaded image:",
        "loaded:",
    ];
    const CJK_WRAPPERS: [&str; 14] = [
        "读取图片",
        "已读取图片",
        "图片文件:",
        "图片文件：",
        "图片:",
        "图片：",
        "文件:",
        "文件：",
        "路径:",
        "路径：",
        "附件:",
        "附件：",
        "已加载:",
        "已加载：",
    ];
    if tr.is_empty() || tr.starts_with("<tool_result") || tr.starts_with("<tool_response") {
        return true;
    }
    // Any question mark means a human question (consistent with every other wrapper below):
    // captions such as `[image] this looks blank, why?` must reset the guard (#173).
    if tr.contains('?') || tr.contains('？') || tr.len() > 256 {
        return false;
    }
    let low = tr.to_ascii_lowercase();
    if matches!(low.as_str(), "image" | "screenshot") {
        return true;
    }
    // #185: Bracketed wrappers (`[image]`, `[screenshot: /tmp/rdp.png]`, `[tool]`) are synthetic
    // only when properly closed, the bracket interior itself holds no human prose, and anything
    // after `]` is empty, a path, or a simple ack. Unclosed `[image...` or prose inside/after `]`
    // (`[image: this table is wrong, re-read row 5]`, `[image] this looks blank.`) resets the guard!
    let mut bracket_after: Option<&str> = None;
    for tag in ["[image", "[screenshot", "[tool"] {
        if low.starts_with(tag) {
            let Some(close) = tr.find(']') else {
                return false;
            };
            let inner = tr[tag.len()..close]
                .trim()
                .trim_start_matches(|c: char| matches!(c, ':' | '：' | '-' | '—' | '·' | '#'))
                .trim();
            if !inner.is_empty() {
                let inner_low = inner.to_ascii_lowercase();
                let inner_ok = inner.bytes().all(|b| b.is_ascii_digit())
                    || SIMPLE_ACKS.contains(&inner_low.as_str())
                    || (!inner.chars().any(char::is_whitespace)
                        && (inner.contains('/')
                            || inner.contains('\\')
                            || inner.contains('.')
                            || inner_low.starts_with("http")));
                if !inner_ok {
                    // Allow spaced image filename inside `[image: Screen Shot.png]` only if it matches tool output.
                    let base = inner.rsplit(['/', '\\']).next().unwrap_or(inner);
                    let base_low = base.to_ascii_lowercase();
                    let matches_tool = base.len() >= 5
                        && EXTS.iter().any(|e| base_low.ends_with(e))
                        && (tool_text.to_ascii_lowercase().contains(&base_low)
                            || asst_dsml.is_some_and(|d| d.to_ascii_lowercase().contains(&base_low)));
                    if !matches_tool {
                        return false;
                    }
                }
            }
            let after = tr[close + 1..].trim();
            if after.is_empty() {
                return true;
            }
            bracket_after = Some(after);
            break;
        }
    }
    let mut had_wrapper = false;
    let mut s = if let Some(after) = bracket_after {
        had_wrapper = true;
        after
            .trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | '<' | '>' | '"' | '\'' | '`'))
            .trim()
    } else {
        let mut s = tr
            .trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | '<' | '>' | '"' | '\'' | '`'))
            .trim();
        let s_low = s.to_ascii_lowercase();
        for pfx in ASCII_WRAPPERS {
            if s_low.starts_with(pfx) {
                s = &s[pfx.len()..];
                had_wrapper = true;
                break;
            }
        }
        if !had_wrapper {
            for pfx in CJK_WRAPPERS {
                if let Some(rest) = s.strip_prefix(pfx) {
                    s = rest;
                    had_wrapper = true;
                    break;
                }
            }
        }
        s
    };
    if had_wrapper {
        s = s
            .trim()
            .trim_start_matches(|c: char| matches!(c, ':' | '：' | ',' | '，' | ';' | '；' | '-' | '—' | '·'))
            .trim()
            .trim_end_matches(|c: char| matches!(c, ']' | ')' | '}' | '.' | '。' | '!' | '！'))
            .trim();
        if s.is_empty() {
            return true;
        }
        let s_low2 = s.to_ascii_lowercase();
        for prep in ["from ", "at "] {
            if s_low2.starts_with(prep) {
                s = s[prep.len()..].trim();
                break;
            }
        }
    }
    let path_tok = s
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '[' | ']' | '(' | ')' | '<' | '>' | '·'))
        .trim();
    if path_tok.is_empty() {
        return had_wrapper;
    }
    let tok_low = path_tok.to_ascii_lowercase();
    if had_wrapper {
        if SIMPLE_ACKS.contains(&tok_low.as_str()) {
            return true;
        }
        if !path_tok.chars().any(char::is_whitespace)
            && (path_tok.contains('/')
                || path_tok.contains('\\')
                || path_tok.contains('.')
                || tok_low.starts_with("http"))
        {
            return true;
        }
    }
    // Whole-caption case-insensitive basename correlation (supports spaced filenames like macOS screenshots).
    let base = path_tok.rsplit(['/', '\\']).next().unwrap_or(path_tok);
    let base_low = base.to_ascii_lowercase();
    if base.len() < 5 || !EXTS.iter().any(|e| base_low.ends_with(e)) {
        return false;
    }
    let tool_low = tool_text.to_ascii_lowercase();
    let dsml_low = asst_dsml.map(str::to_ascii_lowercase);
    tool_low.contains(&base_low) || dsml_low.as_deref().is_some_and(|d| d.contains(&base_low))
}

/// Recognizes synthetic `role: "user"` image follow-ups injected right after a `role: "tool"`
/// response (the standard OpenAI Chat Completions workaround for `read_image`/screenshot tools)
/// without misclassifying genuine human image uploads or short human image captions (#147/#159/#160/#161).
fn is_tool_image_followup(messages: &[ChatMessage], idx: usize) -> bool {
    let m = &messages[idx];
    if m.role != "user" || m.images.is_empty() {
        return false;
    }
    let mut prev_tool_idx: Option<usize> = None;
    for (pidx, prev) in messages[..idx].iter().enumerate().rev() {
        if matches!(prev.role.as_str(), "system" | "developer") || is_automated_context_injection(prev) {
            continue;
        }
        if prev.role == "tool" {
            prev_tool_idx = Some(pidx);
        }
        break;
    }
    let Some(tidx) = prev_tool_idx else {
        return false;
    };
    let clean = m.content.replace(IMG_SENTINEL, "");
    let prev_asst_dsml = messages[..tidx]
        .iter()
        .rev()
        .find(|p| p.role == "assistant")
        .and_then(|a| a.dsml_calls.as_deref());
    is_synthetic_image_caption(clean.trim(), &messages[tidx].content, prev_asst_dsml)
}

/// Intentional loop-guard contract (#147): recognizes pure zero-instruction continuation /
/// post-restart recovery nudges (`"继续"`, `"Please continue."`, harness interrupt notices) so
/// resuming an interrupted/auto-continued loop does not silently burn another 5+ identical cycles.
/// After a substantive plain-text assistant turn (e.g. a Break explanation), `"继续"` still grants
/// a fresh turn and only pivots if the model relapses; any message carrying new instructions resets.
fn is_resume_or_interrupt_nudge(m: &ChatMessage) -> bool {
    if m.role != "user" || !m.images.is_empty() {
        return false;
    }
    let tr = m.content.trim();
    if tr.is_empty() || tr.len() > 512 {
        return false;
    }
    let core = tr.trim_end_matches(|c: char| matches!(c, '.' | '!' | '。' | '！' | '~' | '…'));
    if core.len() <= 96 {
        if matches!(
            core,
            "继续"
                | "请继续"
                | "继续任务"
                | "继续执行"
                | "继续处理"
                | "继续吧"
                | "继续干"
                | "重试"
                | "重新尝试"
                | "再试一次"
                | "恢复"
                | "恢复任务"
        ) {
            return true;
        }
        let low = core.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "continue"
                | "please continue"
                | "continue please"
                | "continue task"
                | "continue working"
                | "continue from where you left off"
                | "resume"
                | "resume task"
                | "keep going"
                | "go on"
                | "proceed"
                | "retry"
                | "try again"
        ) {
            return true;
        }
    }
    let low = tr.to_ascii_lowercase();
    let looks_like_notice = low.starts_with("[system")
        || low.starts_with("<system")
        || low.starts_with("[notice")
        || low.starts_with("[retry")
        || low.starts_with("[interrupt")
        || low.starts_with("previous request")
        || low.starts_with("the previous ")
        || low.starts_with("request interrupted")
        || low.starts_with("connection ")
        || low.starts_with("stream ")
        || tr.starts_with("上一轮")
        || tr.starts_with("上次请求")
        || tr.starts_with("连接中断")
        || tr.starts_with("任务中断");
    looks_like_notice
        && (low.contains("interrupt")
            || low.contains("aborted")
            || low.contains("reset")
            || low.contains("disconnect")
            || low.contains("timeout")
            || low.contains("retry")
            || tr.contains("中断")
            || tr.contains("重试")
            || tr.contains("超时")
            || tr.contains("断开"))
}

/// Parses exit-code markers (`exit code`, `exit status`, `exited with code`, `returncode`,
/// `return code`, `退出码`) inside a short line/header/footer slice.
fn scan_exit_code_slice(low: &str) -> (bool, bool) {
    let mut exit_zero = false;
    let mut exit_nonzero = false;
    for marker in [
        "exit code",
        "exit status",
        "exited with code",
        "returncode",
        "return code",
        "退出码",
    ] {
        let mut from = 0usize;
        while let Some(rel) = low[from..].find(marker) {
            let after = from + rel + marker.len();
            from = after;
            let rest = low[after..].trim_start_matches(|c: char| matches!(c, ' ' | '\t' | ':' | '：' | '=' | '"'));
            let bytes = rest.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let (neg, dig_start) = if bytes[0] == b'-' { (true, 1usize) } else { (false, 0usize) };
            let dig_len = bytes[dig_start..].iter().take_while(|b| b.is_ascii_digit()).count();
            if dig_len == 0 {
                continue;
            }
            let num_str = &rest[dig_start..dig_start + dig_len];
            if !neg && num_str.bytes().all(|b| b == b'0') {
                exit_zero = true;
            } else {
                exit_nonzero = true;
            }
        }
    }
    (exit_zero, exit_nonzero)
}

const TIMEOUT_HEAD_MARKERS: [&str; 18] = [
    "command timed out",
    "timed out",
    "command timeout",
    "execution timeout",
    "request timed out",
    "the request timed out",
    "connection timed out",
    "operation timed out",
    "tool timed out",
    "deadline exceeded",
    "etimedout",
    "命令超时",
    "执行超时",
    "请求超时",
    "连接超时",
    "等待超时",
    "已超时",
    "超时退出",
];

/// Zero-allocation check whether the first sentence of a lowercased timeout-like header reads as
/// documentation/policy prose (`Timed out after 30s is the default…`, `Timed out: requests are
/// retried twice.`, `Deadline exceeded: retry twice.`, `Timed out: retry policy applies.`,
/// `命令超时：默认 30 秒`). Inspects only the first sentence so multi-sentence events like
/// `Connection timed out. The host is down.` stay matched, and uses explicit policy phrases rather
/// than bare operational words or copulas (`retry later`, `configuration reload failed`,
/// `server is not responding`, `connection was reset`, `default gateway unreachable` remain real
/// timeouts) (#195/#199/#203/#212/#221).
fn timeout_head_is_prose(head: &str) -> bool {
    let mut end = head.len();
    let mut chars = head.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        let sentence_end = match ch {
            '。' | '！' | '？' => true,
            '.' | '!' | '?' => chars.peek().is_none_or(|(_, n)| n.is_whitespace()),
            _ => false,
        };
        if sentence_end {
            end = i;
            break;
        }
    }
    let sentence = &head[..end];
    const DOC_CUES: [&str; 34] = [
        " is the default", "default)", "by default", "default is ", "default value is",
        "defaults are", "default retry is", "default timeout is", "default timeout of",
        "timeout defaults to", "defaults to", "default:", "default retry count",
        "default limit is", "use the default", " should be ", " must be ", "retried",
        "retries", "retry twice", "retry policy", "timeout policy", "configured timeout",
        "expected timeout", "默认", "策略", "配置", "设置", "预期", "超时时间",
        "重试两次", "重试策略", "重试次数", "说明",
    ];
    if DOC_CUES.iter().any(|cue| sentence.contains(cue)) {
        return true;
    }
    // Numeric default-policy statements (`default timeout 30s`, `default timeout: 30s`,
    // `default timeout = 30s`, `default 30s timeout`, `default 30 seconds timeout`,
    // `default 60 seconds limit`, `default value: 30s`, `default limit: 20 items`,
    // `default retry: 3 attempts`) are config documentation; operational phrases like
    // `default timeout exceeded` or `default gateway unreachable` stay real events (#241/#251).
    for key in [
        "default timeout", "default limit", "default retry", "default retries",
        "default value", "default delay", "default interval", "default window",
        "default backoff", "default ttl",
    ] {
        let mut from = 0usize;
        while let Some(rel) = sentence[from..].find(key) {
            let after_key = &sentence[from + rel + key.len()..];
            // Require a word boundary right after the key (`:` / `=` / whitespace).
            if after_key.as_bytes().first().is_some_and(|b| !b.is_ascii_alphanumeric()) {
                let mut rest = after_key.trim_start();
                if let Some(r) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('=')) {
                    rest = r.trim_start();
                } else {
                    for word in ["is ", "of ", "to ", "at "] {
                        if let Some(r) = rest.strip_prefix(word) {
                            rest = r.trim_start();
                            break;
                        }
                    }
                }
                if rest.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
            from += rel + key.len();
        }
    }
    // Qualified default-policy statements (`default request timeout is 30s`,
    // `default connect timeout: 5s`, `default retry limit is 3`, `default request limit: 20`,
    // `default request retry limit: 3`, ...) are config documentation; events such as
    // `default request timeout exceeded` stay real events (#257).
    const POLICY_NOUNS: [&str; 13] = [
        "timeout", "limit", "window", "delay", "interval", "backoff", "ttl", "cap", "budget",
        "retry", "retries", "attempts", "count",
    ];
    let mut scan_q = sentence;
    while let Some(pos) = scan_q.find("default ") {
        let mut rest = scan_q[pos + "default ".len()..].trim_start();
        let mut matched = false;
        // Up to three subject words (e.g. `maximum timeout`, `connection pool timeout`,
        // `per-request timeout`, `socket read timeout`) may precede the policy noun.
        for _ in 0..3 {
            let wlen = rest.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
            if wlen == 0 {
                break;
            }
            let word = &rest[..wlen];
            let mut after_word = rest[wlen..].trim_start();
            if let Some(x) = after_word.strip_prefix('-') {
                after_word = x.trim_start();
            }
            if POLICY_NOUNS.contains(&word) {
                let mut r = after_word;
                if let Some(x) = r.strip_prefix(':').or_else(|| r.strip_prefix('=')) {
                    r = x.trim_start();
                } else {
                    for sep in ["is ", "of ", "to ", "at "] {
                        if let Some(x) = r.strip_prefix(sep) {
                            r = x.trim_start();
                            break;
                        }
                    }
                }
                if r.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                    matched = true;
                    break;
                }
                // `retry`/`retries` may qualify another noun (`retry limit is 3`).
                if matches!(word, "retry" | "retries") {
                    rest = after_word;
                    continue;
                }
                break;
            }
            rest = after_word;
        }
        if matched {
            return true;
        }
        scan_q = &scan_q[pos + "default ".len()..];
    }
    let mut scan = sentence;
    while let Some(pos) = scan.find("default ") {
        let mut after = scan[pos + "default ".len()..].trim_start();
        if let Some(r) = after.strip_prefix("of ") {
            after = r.trim_start();
        }
        let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            let unit_rest = after[digits..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '-');
            let unit_len = unit_rest.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
            let unit = &unit_rest[..unit_len];
            let mut tail = unit_rest[unit_len..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '-');
            let mut tail_hit = false;
            for _ in 0..3 {
                if [
                    "timeout", "limit", "window", "delay", "interval", "backoff", "ttl",
                    "cap", "budget", "retry", "retries",
                ]
                .iter()
                .any(|noun| tail.starts_with(noun))
                {
                    tail_hit = true;
                    break;
                }
                let wlen = tail.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
                if wlen == 0 {
                    break;
                }
                tail = tail[wlen..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '-');
            }
            if matches!(
                unit,
                "ms" | "msec" | "msecs" | "millisecond" | "milliseconds"
                    | "s" | "sec" | "secs" | "second" | "seconds"
                    | "m" | "min" | "mins" | "minute" | "minutes"
                    | "h" | "hr" | "hrs" | "hour" | "hours"
                    | "attempt" | "attempts" | "retry" | "retries" | "item" | "items"
            ) && tail_hit
            {
                return true;
            }
        }
        scan = &scan[pos + "default ".len()..];
    }
    false
}

/// Zero-allocation matcher for a real timeout **event** at the start of a lowercased header/footer
/// line. Requires end-of-line, punctuation, a digit (`timed out 30s`), or an event adjunct
/// (`after`/`waiting`/`while`/...), and rejects doc/policy prose via `timeout_head_is_prose`
/// (#195/#199).
fn timeout_head_matches(head: &str) -> bool {
    const EVENT_ADJUNCTS: [&str; 32] = [
        "after", "while", "waiting", "for", "on", "at", "during", "when", "because", "with",
        "before", "trying", "connecting", "due", "receiving", "reading", "writing", "resolving",
        "getting", "fetching", "sending", "opening", "loading", "starting", "running",
        "processing", "contacting", "reaching", "establishing", "acquiring", "downloading",
        "uploading",
    ];
    for marker in TIMEOUT_HEAD_MARKERS {
        if let Some(rest) = head.strip_prefix(marker) {
            if !marker.is_ascii() {
                return !timeout_head_is_prose(head);
            }
            let rest = rest.trim_start();
            let Some(&b0) = rest.as_bytes().first() else {
                return true;
            };
            let event_shape = matches!(b0, b'.' | b',' | b'!' | b';' | b':' | b'(' | b'-' | b'[')
                || b0.is_ascii_digit()
                || {
                    let word_len = rest.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
                    EVENT_ADJUNCTS.contains(&&rest[..word_len])
                };
            return event_shape && !timeout_head_is_prose(head);
        }
    }
    false
}

/// Classifies a tool result into `(succeeded_zero_exit, failed, timed_out)` so
/// `CrossTurnLoopGuard` can break single-tool blind-retry timeout/error stagnation even when the
/// model varies shell flags each turn, while resetting immediately on any normal `exit code 0` turn.
/// Parses exit codes from structured header/footer lines (first 3 / last 3 non-empty lines) so a
/// succeeded (`Exit code: 0`) command inspecting error logs mentioning `"exit code 1"` is never
/// misclassified as failed, and doc prose mentioning timeout/error stays neutral (#162).
fn classify_tool_feedback(text: &str) -> (bool, bool, bool) {
    let low = text.to_ascii_lowercase();
    let non_empty: Vec<&str> = low.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let mut exit_zero = false;
    let mut exit_nonzero = false;
    if let Some(&last_line) = non_empty.last() {
        let (lz, lnz) = scan_exit_code_slice(last_line);
        if lz && !lnz {
            let head_nz = non_empty.iter().take(3).any(|l| scan_exit_code_slice(l).1);
            if !head_nz {
                return (true, false, false);
            }
        }
    }
    if let Some(&first_line_ne) = non_empty.first() {
        let (fz, fnz) = scan_exit_code_slice(first_line_ne);
        if fz && !fnz && non_empty.len() > 1 {
            // Check that no trailing footer line overrides the header with a non-zero exit code.
            let tail_nz = non_empty
                .iter()
                .rev()
                .take(3)
                .any(|l| scan_exit_code_slice(l).1);
            if !tail_nz {
                return (true, false, false);
            }
        }
    }
    for (idx, line) in non_empty.iter().enumerate() {
        if idx < 3 || idx + 3 >= non_empty.len() {
            let (z, nz) = scan_exit_code_slice(line);
            exit_zero |= z;
            exit_nonzero |= nz;
        }
    }
    if exit_zero && !exit_nonzero {
        return (true, false, false);
    }
    let first_line = non_empty.first().copied().unwrap_or("");
    // #170/#182/#183/#195: Unified timeout markers (without bare `"timeout"` and requiring event
    // structure on header lines so doc prose like `Timed out requests are retried...` stays neutral)
    // plus common prefixed network timeouts (`ssh:`, `curl:`, `dial tcp`, `ETIMEDOUT`).
    let timeout_marker = TIMEOUT_HEAD_MARKERS.iter().any(|m| low.contains(m))
        || ["timeout after", "timeout exceeded", "exceeded timeout", "i/o timeout"]
            .iter()
            .any(|m| low.contains(m));
    let timeout_head = non_empty.iter().enumerate().any(|(idx, line)| {
        if !(idx < 3 || idx + 3 >= non_empty.len()) {
            return false;
        }
        let mut head = *line;
        let mut err_pfx = false;
        for prefix in ["[error]", "error:", "error -", "tool error:", "tool error -", "exception:", "fatal:"] {
            if let Some(rest) = head.strip_prefix(prefix) {
                head = rest.trim_start();
                err_pfx = true;
                break;
            }
        }
        timeout_head_matches(head) || (err_pfx && head.starts_with("timeout"))
    });
    const FIRST_LINE_TIMEOUT_EVENTS: [&str; 4] = [
        "connection timed out",
        "operation timed out",
        "i/o timeout",
        "etimedout",
    ];
    let first_line_timeout_event = FIRST_LINE_TIMEOUT_EVENTS.iter().any(|m| first_line.contains(m))
        && !timeout_head_is_prose(first_line);
    let timed_out = timeout_marker && (timeout_head || first_line_timeout_event || exit_nonzero);

    const FAILURE_WORDS: &[&str] = &[
        "failed", "failure", "error", "denied", "refused", "not found", "cannot", "unable",
        "invalid", "corrupt", "missing", "unsupported", "traceback", "panic", "fatal",
        "exception", "wrong", "broken", "killed", "oom", "bad", "abort", "aborted", "crash",
        "segfault", "unreachable", "unavailable", "reset", "econnreset", "econnrefused",
        "hang up", "hangup", "timed out", "timeout", "etimedout", "enotfound", "eai_again",
        "econnaborted", "ehostunreach", "enetunreach", "epipe", "broken pipe", "i/o timeout",
        "no route to host", "失败",
        "错误", "拒绝", "无法", "找不到", "不存在", "异常", "崩溃", "无效", "超时",
    ];
    let prefixed_error = non_empty.iter().enumerate().any(|(idx, line)| {
        if !(idx < 3 || idx + 3 >= non_empty.len()) {
            return false;
        }
        if let Some(rest) = line.strip_prefix("[error]") {
            // Preserve unconditional first-line `[error]` (e.g. Anthropic `is_error=true`), while
            // later head/tail lines require an empty remainder or a failure word (#195).
            if idx == 0 {
                return true;
            }
            let r = rest.trim_start();
            return r.is_empty() || FAILURE_WORDS.iter().any(|w| r.contains(w));
        }
        for prefix in ["error:", "error -", "tool error:", "tool error -", "exception:", "fatal:"] {
            if let Some(rest) = line.strip_prefix(prefix) {
                let r = rest.trim_start();
                return FAILURE_WORDS.iter().any(|w| r.contains(w));
            }
        }
        false
    });
    const FIRST_LINE_NET_ERRS: [&str; 11] = [
        "command failed",
        "connection refused",
        "permission denied",
        "connection reset",
        "econnreset",
        "econnrefused",
        "enotfound",
        "eai_again",
        "econnaborted",
        "broken pipe",
        "hang up",
    ];
    let first_line_net_err =
        first_line_timeout_event || FIRST_LINE_NET_ERRS.iter().any(|m| first_line.contains(m));
    let head_err = prefixed_error || (text.len() <= 512 && first_line_net_err);
    let failed = timed_out || exit_nonzero || head_err;
    (false, failed, timed_out)
}

/// Returns the byte length of a standalone canonical `8-4-4-4-12` hex UUID starting at `start` (#181).
fn uuid_token_len(bytes: &[u8], start: usize) -> Option<usize> {
    const GROUPS: [usize; 5] = [8, 4, 4, 4, 12];
    let mut p = start;
    for (gi, &g) in GROUPS.iter().enumerate() {
        if gi > 0 {
            if bytes.get(p) != Some(&b'-') {
                return None;
            }
            p += 1;
        }
        let seg = bytes.get(p..p + g)?;
        if !seg.iter().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        p += g;
    }
    if bytes.get(p).is_some_and(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    Some(p - start)
}

/// Folds ALL ASCII digit runs, standalone canonical `8-4-4-4-12` UUIDs, and standalone `>=8`-char
/// mixed hex IDs into `#` and normalizes whitespace. Used ONLY by the conservative skeleton-cycle
/// guard (Section 4 of `detect_cross_turn_tool_loop`), never weakening `#114` short numeric iteration.
fn normalize_all_digits_sig(s: &str) -> String {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let mut out = String::with_capacity(trimmed.len().min(2048));
    let mut i = 0usize;
    let mut in_ws = false;
    while i < bytes.len() && out.len() < 2048 {
        let b = bytes[i];
        // Fold canonical UUIDs (`8-4-4-4-12`) as one `#` token before the generic >=8-char hex rule (#181).
        if b.is_ascii_hexdigit() && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
            if let Some(len) = uuid_token_len(bytes, i) {
                out.push('#');
                i += len;
                in_ws = false;
                continue;
            }
        }
        // Fold standalone >=8-char mixed hex tokens (UUID segments, random temp IDs/hashes like `a3f9c2d1`)
        // without touching normal English/code identifiers (which lack digits or contain non-hex letters).
        if b.is_ascii_hexdigit() && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
            let mut j = i;
            let mut has_dig = false;
            let mut has_hex_alpha = false;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                if bytes[j].is_ascii_digit() {
                    has_dig = true;
                } else {
                    has_hex_alpha = true;
                }
                j += 1;
            }
            if j - i >= 8
                && has_dig
                && has_hex_alpha
                && (j == bytes.len() || !bytes[j].is_ascii_alphanumeric())
            {
                out.push('#');
                i = j;
                in_ws = false;
                continue;
            }
        }
        if b.is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            out.push('#');
            in_ws = false;
        } else if b.is_ascii_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
            i += 1;
        } else if let Some(ch) = trimmed[i..].chars().next() {
            if ch.is_whitespace() {
                if !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(ch);
                in_ws = false;
            }
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Returns true when non-failing tool output carries an explicit pagination or progress indicator
/// next to a numeric counter (`page 2`, `page=2`, `offset=20`, `batch 3`, `chunk 4`, `第2页`,
/// `3/10`, `50%`). Used to distinguish numeric-only pagination (`Page 1: 1 item` -> `Page 2: 1 item`,
/// #186) from GUI coordinate echo (`clicked 642,416`) without weakening GUI-drift detection.
fn has_numeric_progress_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    let bytes = low.as_bytes();
    for kw in ["page", "offset", "batch", "chunk", "progress", "item", "cursor"] {
        let mut from = 0usize;
        while let Some(rel) = low[from..].find(kw) {
            let pos = from + rel;
            let after = pos + kw.len();
            from = after;
            if pos > 0 && bytes[pos - 1].is_ascii_alphanumeric() {
                continue;
            }
            let rest = low[after..].trim_start_matches(|c: char| matches!(c, ' ' | '\t' | ':' | '：' | '=' | '#' | '[' | '('));
            if rest.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    if text.contains('第') && (text.contains('页') || text.contains('批')) {
        return true;
    }
    // `<digits>/<digits>` ratio (excluding `YYYY/MM/DD` dates) or `<digits>%`.
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if bytes.get(i) == Some(&b'%') {
                return true;
            }
            // `<digits> of <digits>` (e.g. `step 2 of 10`, `file 3 of 20`)
            if bytes.get(i..i + 4) == Some(b" of ") && bytes.get(i + 4).is_some_and(|b| b.is_ascii_digit()) {
                return true;
            }
            if bytes.get(i) == Some(&b'/') && bytes.get(i + 1).is_some_and(|b| b.is_ascii_digit()) {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let is_date = (i - start == 4 && j - (i + 1) <= 2 && bytes.get(j) == Some(&b'/'))
                    || (start >= 2 && bytes[start - 1] == b'/' && bytes[start - 2].is_ascii_digit());
                if !is_date {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

/// Split an ASCII identifier into lowercase words across `_`, `-`, camelCase, and alpha/digit
/// boundaries (`prevPageToken` -> `["prev", "page", "token"]`, `page1` -> `["page", "1"]`).
fn split_ident_words(ident: &str) -> Vec<String> {
    let mut words = Vec::new();
    let bytes = ident.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'_' || b == b'-' || !b.is_ascii_alphanumeric() {
            if i > start {
                words.push(ident[start..i].to_ascii_lowercase());
            }
            start = i + 1;
        } else if i > start {
            let prev = bytes[i - 1];
            let next_lower = bytes.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if (prev.is_ascii_lowercase() && b.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && b.is_ascii_uppercase() && next_lower)
                || (prev.is_ascii_digit() && b.is_ascii_alphabetic())
                || (prev.is_ascii_alphabetic() && b.is_ascii_digit())
            {
                words.push(ident[start..i].to_ascii_lowercase());
                start = i;
            }
        }
        i += 1;
    }
    if bytes.len() > start {
        words.push(ident[start..].to_ascii_lowercase());
    }
    words
}

/// Exact DP partition of an all-lowercase concatenated identifier (`pagesize`, `nextpagetoken`,
/// `querystring`, `requestbody`) into >= 2 tokens drawn strictly from `vocab`. Returns `None`
/// if `word` cannot be covered 100% by `vocab` (so `webpage`/`homepage`/`pageant` stay unsplit).
fn decompose_compact_word<'a>(word: &'a str, vocab: &[&str]) -> Option<Vec<&'a str>> {
    let n = word.len();
    if n < 4 || n > 48 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let mut prev: Vec<Option<usize>> = vec![None; n + 1];
    let mut parts: Vec<usize> = vec![0; n + 1];
    prev[0] = Some(0);
    for i in 0..n {
        if prev[i].is_none() {
            continue;
        }
        let rem = &word[i..];
        for &tok in vocab {
            let tlen = tok.len();
            if tlen <= rem.len() && rem.as_bytes()[..tlen] == *tok.as_bytes() {
                let j = i + tlen;
                let cand_parts = parts[i] + 1;
                // Prefer fewer, longer tokens (`previous` over `prev` + ...; exact full match stays 1 part).
                if prev[j].is_none() || cand_parts < parts[j] {
                    prev[j] = Some(i);
                    parts[j] = cand_parts;
                }
            }
        }
    }
    if prev[n].is_none() || parts[n] < 2 {
        return None;
    }
    let mut out = Vec::with_capacity(parts[n]);
    let mut cur = n;
    while cur > 0 {
        let p = prev[cur]?;
        out.push(&word[p..cur]);
        cur = p;
    }
    out.reverse();
    Some(out)
}

/// True when a DSML invoke/parameter identifier or extracted value key carries pagination intent.
/// Combines camelCase/snake_case/kebab-case/digit splitting with exact DP decomposition of
/// all-lowercase concatenated spellings (`pagesize`, `nextpagetoken`, `continuationtoken`,
/// `afterid`, `startcursor`, `page1`, `page_1`, `nextPage1`, ...) while rejecting aggregates and
/// non-paging nouns (`webpage`, `pageCount`, `totalPages`, `pageId`, `startAt`, `endAt`,
/// `fromId`, `nextFrom`, `last`, `first`, `top`, `p1`) (#217/#228/#239/#243/#248).
fn is_paging_identifier(ident: &str, allow_short_param: bool) -> bool {
    const PAGING_VOCAB: [&str; 53] = [
        "page", "pages", "pageno", "pagenum", "pageidx", "cursor", "offset", "batch", "chunk",
        "paging", "pagination", "paginate", "token", "key", "id", "index", "idx", "size",
        "num", "number", "no", "limit", "start", "starting", "end", "ending", "next", "prev",
        "previous", "first", "last", "current", "curr", "after", "before", "from", "to", "per",
        "min", "max", "since", "until", "continuation", "scroll", "search", "item", "items",
        "record", "records", "byte", "count", "total", "step",
    ];
    let raw_words = split_ident_words(ident.trim());
    if raw_words.is_empty() {
        return false;
    }
    // Expand any all-lowercase concatenated token (`pagesize`, `nextpagetoken`, `afterid`) into
    // its structural sub-words via exact DP decomposition over `PAGING_VOCAB` (#248).
    let mut words: Vec<String> = Vec::with_capacity(raw_words.len() + 2);
    let mut had_digit_suffix = false;
    for w in &raw_words {
        if w.bytes().all(|b| b.is_ascii_digit()) {
            had_digit_suffix = true;
            continue;
        }
        if !PAGING_VOCAB.contains(&w.as_str()) {
            if let Some(parts) = decompose_compact_word(w, &PAGING_VOCAB) {
                for p in parts {
                    words.push(p.to_string());
                }
                continue;
            }
        }
        words.push(w.clone());
    }
    if words.is_empty() {
        return false;
    }
    if words.iter().any(|w| matches!(w.as_str(), "count" | "counts" | "total" | "totals")) {
        return false;
    }
    if words.len() == 1 {
        let w = words[0].as_str();
        if matches!(
            w,
            "page" | "pages" | "pageno" | "pagenum" | "pageidx" | "cursor" | "offset"
                | "batch" | "chunk" | "paging" | "pagination" | "paginate"
        ) {
            return true;
        }
        // Short single-word params (`p`, `start`, `limit`) must NOT match digit-suffixed forms like `p1`.
        return allow_short_param
            && !had_digit_suffix
            && matches!(w, "start" | "limit" | "skip" | "after" | "before" | "next" | "since" | "until" | "p");
    }
    // Unambiguous paging core nouns in any compound (`itemOffset`, `nextPageCursor`, `cursorFrom`).
    if words
        .iter()
        .any(|w| matches!(w.as_str(), "cursor" | "offset" | "batch" | "chunk" | "paging" | "pagination" | "paginate"))
    {
        return true;
    }
    // `page`/`pages` compounds where every other word is a paging modifier/noun (rejects `pageId`/`pageUrl`).
    if words.iter().any(|w| matches!(w.as_str(), "page" | "pages" | "pageno" | "pagenum" | "pageidx")) {
        return words.iter().all(|w| {
            matches!(
                w.as_str(),
                "page" | "pages" | "pageno" | "pagenum" | "pageidx"
                    | "next" | "prev" | "previous" | "first" | "last" | "current" | "curr"
                    | "start" | "end" | "from" | "to" | "after" | "before" | "per"
                    | "size" | "limit" | "num" | "number" | "no" | "index" | "idx"
                    | "token" | "max" | "min" | "step" | "range"
                    | "item" | "items" | "record" | "records" | "result" | "results"
                    | "list" | "get" | "fetch" | "load" | "read"
            )
        });
    }
    // Directional keyset / token / id / index compounds (`afterKey`, `prevToken`, `sinceId`, `startIndex`).
    let has_dir = |allow_from_to: bool| {
        words.iter().any(|w| {
            matches!(
                w.as_str(),
                "next" | "prev" | "previous" | "after" | "before" | "start" | "starting"
                    | "end" | "ending" | "first" | "last" | "min" | "max" | "since" | "until"
                    | "continuation" | "scroll" | "search"
            ) || (allow_from_to && matches!(w.as_str(), "from" | "to"))
        })
    };
    if words.iter().any(|w| matches!(w.as_str(), "key" | "token")) && has_dir(true) {
        return true;
    }
    if words.iter().any(|w| w == "id") && has_dir(false) {
        return true;
    }
    if words.iter().any(|w| matches!(w.as_str(), "index" | "idx")) && has_dir(true) {
        return true;
    }
    words.iter().any(|w| matches!(w.as_str(), "after" | "before"))
        && words
            .iter()
            .any(|w| matches!(w.as_str(), "starting" | "start" | "ending" | "end" | "search"))
}

/// True when a tool name denotes a GUI/input/screenshot/browser-automation action whose arguments
/// like `cursor`, `page` (tab/screen name), or `batch` are NOT API pagination (#223/#226/#242/#252).
fn is_gui_action_tool(tool_name: &str) -> bool {
    const GUI_TOOLS: [&str; 31] = [
        "click", "double_click", "right_click", "middle_click", "mouse", "mouse_move",
        "move_mouse", "drag", "scroll", "type", "type_text", "key", "hotkey", "press",
        "tap", "swipe", "screenshot", "read_image", "press_key", "key_press", "send_keys",
        "send_key", "type_keys", "key_combo", "keyboard", "navigate", "fill", "select_option",
        "key_tap", "type_into", "wheel",
    ];
    let tr = tool_name.trim();
    if GUI_TOOLS.iter().any(|g| tr.eq_ignore_ascii_case(g)) {
        return true;
    }
    // Any `browser_*` / `browser-*` automation tool is GUI unless its action contains a data-fetch
    // verb (`fetch`/`search`/`query`/`api`/`request`/`graphql`/`get`/`list`/`read`/`scrape`/
    // `extract`/`http`/`crawl`/`paginate`/`lookup`/`collect`/`export`). GUI actions like
    // `browser_download_file`, `browser_upload_file`, `browser_snapshot` stay GUI (#242/#252).
    let low = tr.to_ascii_lowercase();
    if let Some(rest) = low.strip_prefix("browser_").or_else(|| low.strip_prefix("browser-")) {
        // GUI-specific nouns win over data-verb segments: `browser_get_screenshot`,
        // `browser_read_image`, `browser_list_tabs`, `browser_export_pdf` take tab/screen/
        // coordinate args, not API pagination (#258).
        let has_gui_noun = rest.split(['_', '-']).any(|seg| {
            matches!(
                seg,
                "screenshot" | "image" | "tabs" | "tab" | "window" | "windows" | "pdf" | "print"
                    | "click" | "mouse" | "key" | "keyboard" | "press" | "type" | "fill"
                    | "drag" | "hover" | "scroll" | "swipe" | "tap" | "upload" | "download"
                    | "record" | "video"
            )
        });
        let is_data_verb = rest.split(['_', '-']).any(|seg| {
            matches!(
                seg,
                "fetch" | "search" | "query" | "api" | "request" | "graphql"
                    | "get" | "list" | "read" | "scrape" | "extract" | "http"
                    | "crawl" | "paginate" | "lookup" | "collect" | "export"
            )
        });
        return !rest.is_empty() && (has_gui_noun || !is_data_verb);
    }
    low.split(['_', '-']).any(|seg| {
        matches!(
            seg,
            "click"
                | "mouse"
                | "screenshot"
                | "hotkey"
                | "keystroke"
                | "press"
                | "keyboard"
                | "navigate"
                | "scroll"
                | "drag"
                | "hover"
                | "tap"
                | "swipe"
        )
    })
}

/// Single-pass O(N) scanner over URL/query/body-like parameter VALUES (never `cmd`/`command`/
/// `target`/`selector`/`path`/`file`) that extracts full identifier key names (camelCase,
/// snake_case, kebab-case) and matches query pairs (`?k=`/`&k=`/`;k=`/bare or spaced `? page=2`,
/// `page = 2`), JSON/YAML keys (`"k":`, `k: 2`), long CLI flags (`--k=`/`--k value` for `len>=4`),
/// and URL path segments (`/page/2`) (#217/#228/#237/#239/#243).
fn value_has_paging_key(val: &str) -> bool {
    let bytes = val.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        let is_long_flag_prefix = start >= 2
            && bytes[start - 1] == b'-'
            && bytes[start - 2] == b'-'
            && (start == 2 || bytes[start - 3].is_ascii_whitespace() || bytes[start - 3] == b'"' || bytes[start - 3] == b'\'');
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric()
                || bytes[i] == b'_'
                || (bytes[i] == b'-'
                    && bytes.get(i + 1).is_some_and(|b| b.is_ascii_alphanumeric())))
        {
            i += 1;
        }
        let end = i;
        let tok = &val[start..end];
        let prev_byte = start.checked_sub(1).map(|k| bytes[k]);
        let next_byte = bytes.get(end).copied();
        let prev_ws_trimmed = bytes[..start]
            .iter()
            .rposition(|b| !b.is_ascii_whitespace())
            .map(|k| bytes[k]);
        let prev_hws_trimmed = bytes[..start]
            .iter()
            .rposition(|b| !matches!(b, b' ' | b'\t'))
            .map(|k| bytes[k]);
        let next_hws_pos = bytes[end..]
            .iter()
            .position(|b| !matches!(b, b' ' | b'\t'))
            .map(|rel| end + rel);
        let next_hws = next_hws_pos.map(|k| bytes[k]);

        // 1. Query / key=value (`?page=2`, `? page=2`, `& page=2`, `; page=2`, `page = 2`, `next_page_token=2`).
        let is_query = matches!(prev_ws_trimmed, None | Some(b'?' | b'&' | b';' | b','))
            && next_hws == Some(b'=');
        // 2. Quoted JSON/object key (`"next_page_token":`, `'page':`).
        let is_json = matches!(prev_byte, Some(b'"' | b'\''))
            && next_byte == prev_byte
            && bytes[end + 1..]
                .iter()
                .find(|b| !b.is_ascii_whitespace())
                == Some(&b':');
        // 3. Unquoted YAML/KV key (`page: 2`, `next_page_token: abc`; rejects URL schemes `http://`).
        let is_yaml_kv = matches!(prev_hws_trimmed, None | Some(b'\n' | b'\r' | b'{' | b','))
            && next_hws == Some(b':')
            && next_hws_pos.is_some_and(|p| bytes.get(p + 1) != Some(&b'/'));
        // 4. Long CLI flag (`--page-size=10`, `--next-page-token 2`, `--item-offset 2`).
        let is_flag = is_long_flag_prefix
            && tok.len() >= 4
            && (next_byte == Some(b'=')
                || (next_byte == Some(b' ')
                    && bytes[end..]
                        .iter()
                        .find(|b| !b.is_ascii_whitespace())
                        .is_some_and(|b| *b != b'-')));
        // 5. URL path segment (`/page/2`, `/api/.../cursor/abc`).
        let is_url_path = prev_byte == Some(b'/')
            && matches!(next_byte, None | Some(b'/' | b'?' | b'#' | b'"' | b'\''));

        if (is_query || is_json || is_yaml_kv || is_flag) && is_paging_identifier(tok, true) {
            return true;
        }
        if is_url_path && is_paging_identifier(tok, false) {
            return true;
        }
    }
    false
}

/// Structural DSML detector for pagination intent: walks `<invoke name="...">` and
/// `<parameter name="...">VALUE</parameter>` blocks directly, checking only non-GUI tool names,
/// DSML parameter names, and values of URL/query/body-like parameters (`url`/`uri`/`endpoint`/
/// `href`/`link`/`api`/`query`/`params`/`body`/`json`/`data`/`payload`/`payloads`/`args`/
/// `arguments`/`kwargs`/`parameters`/`filter`/`filters`/`search`/`options`/`input`/`variables`/
/// `form`/`formData`/`formBody`/`bodyJson`/`jsonBody`/`request`/`queryParams`/`requestParams`/
/// `urlParams`/`searchParams`). Skips GUI/browser-automation tools and `cmd`/`command`/`target`/
/// `selector`/`path`/`file` values so GUI args never mask p=2 GUI loop detection (#193-#243).
fn has_paging_call_context(dsml: &str) -> bool {
    const CONTAINER_VOCAB: [&str; 55] = [
        "url", "uri", "endpoint", "href", "link", "http", "api", "request", "req", "query",
        "qs", "search", "filter", "filters", "form", "body", "json", "data", "payload",
        "payloads", "param", "params", "parameter", "parameters", "arg", "args", "argument",
        "arguments", "kwargs", "field", "fields", "input", "inputs", "option", "options",
        "opts", "variable", "variables", "vars", "string", "str", "map", "dict", "obj",
        "object", "raw", "post", "get", "extra", "graphql", "gql", "value", "values",
        "content", "text",
    ];
    let is_core_container = |w: &str| {
        matches!(
            w,
            "url" | "uri" | "endpoint" | "href" | "link" | "api" | "request" | "req" | "query"
                | "qs" | "search" | "filter" | "filters" | "form" | "body" | "json" | "data"
                | "payload" | "payloads" | "param" | "params" | "parameter" | "parameters"
                | "arg" | "args" | "argument" | "arguments" | "kwargs" | "fields" | "input"
                | "inputs" | "option" | "options" | "opts" | "variable" | "variables" | "vars"
        )
    };
    // Structural container recognition: covers single-word containers (`params`, `body`, `args`,
    // `arguments`, `kwargs`, `request`, `payloads`, ...) AND any camelCase/snake_case/kebab-case
    // or all-lowercase compound of container words (`requestBody`, `bodyParams`, `formFields`,
    // `queryString`, `inputParams`, `paramsJson`, `dataParams`, `body_json`, `formBody`, ...),
    // while strictly rejecting non-container wrappers (`metadata`, `context`, `config`, `headers`,
    // `cmd`, `command`, `target`, `selector`, `path`, `file`) (#240/#250).
    let is_scanned_container = |name: &str| {
        let raw = split_ident_words(name.trim());
        if raw.is_empty() {
            return false;
        }
        let mut words: Vec<String> = Vec::with_capacity(raw.len() + 2);
        for w in &raw {
            if !CONTAINER_VOCAB.contains(&w.as_str()) {
                if let Some(parts) = decompose_compact_word(w, &CONTAINER_VOCAB) {
                    for p in parts {
                        words.push(p.to_string());
                    }
                    continue;
                }
                return false;
            }
            words.push(w.clone());
        }
        words.iter().any(|w| is_core_container(w))
    };
    let mut pos = 0usize;
    let mut skip_gui_params = false;
    while let Some((ts, _)) = find_next_dsml_tag(dsml, pos, false) {
        let Some(t) = dsml_tag_at(dsml, ts) else { break };
        pos = t.header_end;
        if t.is_close {
            if is_invoke_alias(&t.word) {
                skip_gui_params = false;
            }
            continue;
        }
        if is_invoke_alias(&t.word) {
            skip_gui_params = false;
            if let Some(nm) = extract_xml_attr(&t.header, "name")
                .or_else(|| extract_xml_attr(&t.header, "function"))
            {
                if is_gui_action_tool(&nm) {
                    skip_gui_params = true;
                } else if is_paging_identifier(&nm, false) {
                    return true;
                }
            }
        } else if is_param_alias(&t.word) {
            let Some(nm) = extract_xml_attr(&t.header, "name") else {
                continue;
            };
            if !skip_gui_params && is_paging_identifier(&nm, true) {
                return true;
            }
            if !t.self_closing {
                let close_end = find_depth_matched_dsml_end(dsml, t.header_end, is_param_alias)
                    .unwrap_or(dsml.len());
                let val_end = dsml[t.header_end..close_end]
                    .rfind('<')
                    .map(|rel| t.header_end + rel)
                    .unwrap_or(close_end);
                if !skip_gui_params
                    && is_scanned_container(&nm)
                    && value_has_paging_key(&dsml[t.header_end..val_end])
                {
                    return true;
                }
                pos = close_end;
            }
        }
    }
    false
}

/// Returns the single invoked tool name when a DSML block invokes exactly one unique tool.
fn single_dsml_tool_name(dsml: &str) -> Option<String> {
    let mut found: Option<String> = None;
    let mut pos = 0usize;
    while let Some((ts, _)) = find_next_dsml_tag(dsml, pos, false) {
        let Some(t) = dsml_tag_at(dsml, ts) else { break };
        pos = t.header_end;
        if !t.is_close && is_invoke_alias(&t.word) {
            if let Some(nm) = extract_xml_attr(&t.header, "name")
                .or_else(|| extract_xml_attr(&t.header, "function"))
            {
                if nm.is_empty() {
                    continue;
                }
                match &found {
                    None => found = Some(nm),
                    Some(prev) if prev == &nm => {}
                    Some(_) => return None,
                }
            }
        }
    }
    found
}

/// Extracts a canonical `(tool_name, normalized_intent_label)` signature from a single-tool DSML
/// call when it carries a descriptive summary parameter (`description`, `toolSummary`, `summary`,
/// `title`, `explanation`, `reason`, `purpose`) of at least 12 bytes. Used ONLY for multi-step
/// periodic `p >= 2` intent cycles (`A -> B -> C -> D -> A -> B -> C -> D`) so slightly rephrased
/// shell scripts cycling through the exact same diagnostic intents cannot burn 20+ minutes.
fn extract_dsml_intent_sig(dsml: &str) -> String {
    let Some(tool_name) = single_dsml_tool_name(dsml) else {
        return String::new();
    };
    const INTENT_KEYS: [&str; 8] = [
        "toolsummary",
        "tool_summary",
        "description",
        "summary",
        "title",
        "explanation",
        "reason",
        "purpose",
    ];
    let mut pos = 0usize;
    while let Some((ts, _)) = find_next_dsml_tag(dsml, pos, false) {
        let Some(t) = dsml_tag_at(dsml, ts) else { break };
        pos = t.header_end;
        if !t.is_close && is_param_alias(&t.word) {
            if let Some(pname) = extract_xml_attr(&t.header, "name") {
                let p_low = pname.to_ascii_lowercase();
                if INTENT_KEYS.contains(&p_low.as_str()) {
                    if let Some((cs, _)) = find_next_dsml_tag(dsml, t.header_end, true) {
                        let raw_val = dsml[t.header_end..cs].trim();
                        if raw_val.len() >= 12 {
                            return format!("{tool_name}::{}", normalize_loop_sig(raw_val));
                        }
                    }
                }
            }
        }
    }
    String::new()
}

/// Detects cross-turn cyclic agent stagnation (both repeating tool calls with exact or
/// digit-normalized arguments, single-tool consecutive timeout/error stagnation, AND repeating
/// identical assistant replies across consecutive HTTP turns where single-turn guards cannot see).
fn detect_cross_turn_tool_loop(messages: &[ChatMessage]) -> CrossTurnLoopAction {
    // Only trigger when the conversation is awaiting the model after tool/automated/resume feedback
    // (never immediately after a fresh substantive human `user` turn).
    let mut saw_tool_or_auto = false;
    for idx in (0..messages.len()).rev() {
        let m = &messages[idx];
        if matches!(m.role.as_str(), "system" | "developer") {
            continue;
        }
        if m.role == "tool"
            || is_automated_context_injection(m)
            || is_tool_image_followup(messages, idx)
            || is_resume_or_interrupt_nudge(m)
        {
            saw_tool_or_auto = true;
            continue;
        }
        if m.role == "assistant" {
            break;
        }
        // Genuine human user message right at the tail resets any prior loop!
        return CrossTurnLoopAction::None;
    }
    if !saw_tool_or_auto {
        return CrossTurnLoopAction::None;
    }

    // (normalized_sig, raw_dsml_for_names, succeeded_zero, timed_out, failed, out_sig, out_skel_sig, out_has_progress)
    let mut rev_sigs: Vec<(String, &str, bool, bool, bool, String, String, bool)> = Vec::with_capacity(32);
    let mut skipped_short_asst = 0usize;
    let mut pending_ok = false;
    let mut pending_fail = false;
    let mut pending_to = false;
    let mut pending_out_sig = String::new();
    let mut pending_out_skel = String::new();
    let mut pending_out_prog = false;
    let record_tool_out = |text: &str, ok: bool, fail: bool, to: bool,
                               p_ok: &mut bool, p_fail: &mut bool, p_to: &mut bool,
                               p_sig: &mut String, p_skel: &mut String, p_prog: &mut bool| {
        *p_ok |= ok;
        *p_fail |= fail;
        *p_to |= to;
        if !text.trim().is_empty() {
            if !p_sig.is_empty() {
                p_sig.push('|');
                p_skel.push('|');
            }
            p_sig.push_str(&fnv1a_hash8(&normalize_loop_sig(text)));
            p_skel.push_str(&fnv1a_hash8(&normalize_all_digits_sig(text)));
            *p_prog |= !fail && !to && has_numeric_progress_marker(text);
        }
    };
    for idx in (0..messages.len()).rev() {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" | "developer" => continue,
            "tool" => {
                let (ok, fail, to) = classify_tool_feedback(&m.content);
                record_tool_out(
                    &m.content, ok, fail, to,
                    &mut pending_ok, &mut pending_fail, &mut pending_to,
                    &mut pending_out_sig, &mut pending_out_skel, &mut pending_out_prog,
                );
                continue;
            }
            "user"
                if is_automated_context_injection(m)
                    || is_tool_image_followup(messages, idx)
                    || is_resume_or_interrupt_nudge(m) =>
            {
                let tr = m.content.trim();
                if tr.starts_with("<tool_result") || tr.starts_with("<tool_response") {
                    let (ok, fail, to) = classify_tool_feedback(tr);
                    record_tool_out(
                        tr, ok, fail, to,
                        &mut pending_ok, &mut pending_fail, &mut pending_to,
                        &mut pending_out_sig, &mut pending_out_skel, &mut pending_out_prog,
                    );
                }
                continue;
            }
            "assistant" => {
                let turn_to = pending_to;
                let turn_fail = pending_to || pending_fail;
                let turn_ok = pending_ok && !turn_fail;
                let turn_out_sig = std::mem::take(&mut pending_out_sig);
                let turn_out_skel = std::mem::take(&mut pending_out_skel);
                let turn_out_prog = pending_out_prog && !turn_fail;
                pending_ok = false;
                pending_fail = false;
                pending_to = false;
                pending_out_prog = false;
                if let Some(dsml) = m.dsml_calls.as_deref() {
                    let trimmed = dsml.trim();
                    if !trimmed.is_empty() {
                        rev_sigs.push((
                            normalize_loop_sig(trimmed),
                            trimmed,
                            turn_ok,
                            turn_to,
                            turn_fail,
                            turn_out_sig,
                            turn_out_skel,
                            turn_out_prog,
                        ));
                        if rev_sigs.len() >= 32 {
                            break;
                        }
                        continue;
                    }
                }
                let c_trim = m.content.trim();
                if c_trim.len() >= 48 {
                    rev_sigs.push((
                        format!("TXT:{}", normalize_loop_sig(c_trim)),
                        "",
                        false,
                        false,
                        false,
                        String::new(),
                        String::new(),
                        false,
                    ));
                    if rev_sigs.len() >= 32 {
                        break;
                    }
                } else if skipped_short_asst < 2 {
                    // Empty or short truncated assistant turn left behind by a mid-stream restart
                    // must not erase the preceding tool-call loop history.
                    skipped_short_asst += 1;
                    continue;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    if rev_sigs.len() < 3 {
        return CrossTurnLoopAction::None;
    }
    rev_sigs.reverse();
    // If a prior plain-text assistant turn (e.g. a previous Break summary) was followed by a user
    // resume nudge (`"继续"`), only keep pre-TXT history when post-TXT calls actually relapse into
    // a pre-TXT signature. Moving on to genuinely NEW commands after resuming starts cleanly!
    if let Some(last_txt) = rev_sigs.iter().rposition(|s| s.0.starts_with("TXT:")) {
        let pre = &rev_sigs[..last_txt];
        let post = &rev_sigs[last_txt + 1..];
        if !post.is_empty() {
            let relapsed = post
                .iter()
                .any(|p| !p.0.starts_with("TXT:") && pre.iter().any(|q| q.0 == p.0));
            if !relapsed {
                rev_sigs.drain(..=last_txt);
            }
        }
    }
    let n = rev_sigs.len();
    if n < 3 {
        return CrossTurnLoopAction::None;
    }

    // 1. Exact periodic cycle detection for periods p = 1..=8 (catches p=2 `cmd <-> read_image`
    //    and p=4+ `A->B->C->D` greedy limit cycles under CSA2/SWA-128 long contexts).
    //    Progress-aware: succeeded (`exit code 0`) long-task calls with actively changing text
    //    output or steady polling get generous runway, while failing/unchanged loops receive 2
    //    Micro-Thinking Pivot turns before hard Break so autonomous tasks self-heal without stopping.
    for p in 1..=8usize {
        if n <= p {
            continue;
        }
        // Only evaluate each repeating sequence at its fundamental (primitive) period so a p=1
        // or p=2 long-task progression deferred for exit-0 progress can never be hijacked by p=3..8.
        if p >= 2
            && (1..p).any(|d| {
                p % d == 0
                    && (0..p - d).all(|i| rev_sigs[n - p + i].0 == rev_sigs[n - p + i + d].0)
            })
        {
            continue;
        }
        let mut matched = 0usize;
        while n > p + matched
            && rev_sigs[n - 1 - matched].0 == rev_sigs[n - 1 - p - matched].0
        {
            matched += 1;
        }
        if matched < p.min(3) {
            continue;
        }
        let tail_start = n - p - matched;
        let tail_all_ok = rev_sigs[tail_start..n].iter().all(|t| t.2);
        let tail_any_fail = rev_sigs[tail_start..n].iter().any(|t| t.3 || t.4);
        // #171: Numeric-only progress (`progress: 1/10`..`9/10`) has distinct `out_sig` (which
        // preserves short numbers while folding timestamps/IDs), strictly refining `out_skel`.
        let all_same_out_sig = (0..matched).all(|k| {
            let a = &rev_sigs[n - 1 - k].5;
            let b = &rev_sigs[n - 1 - p - k].5;
            a.is_empty() || b.is_empty() || a == b
        });
        let all_same_out_skel = (0..matched).all(|k| {
            let a = &rev_sigs[n - 1 - k].6;
            let b = &rev_sigs[n - 1 - p - k].6;
            a.is_empty() || b.is_empty() || a == b
        });
        let any_out_prog = rev_sigs[tail_start..n].iter().any(|t| t.7);
        let (min_matched, break_matched) = if p == 1 {
            if tail_all_ok && !tail_any_fail && !all_same_out_sig && (!all_same_out_skel || any_out_prog) {
                (13usize, 17usize) // Explicit exit-0 with genuinely changing text or numeric progress: Pivot @ 14, Break @ 18
            } else if tail_all_ok && !tail_any_fail {
                (5usize, 8usize) // Explicit exit-0 steady polling (or digit-only volatile stdout w/o progress): Pivot @ 6, Break @ 9
            } else {
                (3usize, 5usize) // Failing/unchanged repeat: Micro-Think Pivot @ 4 & 5, Break @ 6
            }
        } else if p == 2 {
            if tail_all_ok && !tail_any_fail && !all_same_out_sig {
                (8usize, 12usize) // Explicit exit-0 changing output: Pivot @ 5 cyc, Break @ 7 cyc
            } else {
                (4usize, 6usize) // Micro-Think Pivot @ 3 cyc (6,7 calls), Break @ 4 cyc (8 calls)
            }
        } else {
            (p, p + 2) // Micro-Think Pivot @ 2*p & 2*p+1 calls, Break @ 2*p+2 calls
        };
        if matched >= min_matched {
            let cycles = matched / p + 1;
            let raw_tail: Vec<&str> = rev_sigs[n - p..n].iter().map(|t| t.1).collect();
            let tools = summarize_dsml_tool_names(&raw_tail);
            return if matched >= break_matched {
                CrossTurnLoopAction::Break { period: p, cycles, tools }
            } else {
                CrossTurnLoopAction::Pivot { period: p, cycles, tools }
            };
        }
    }

    // 2. Shuffled-cycle / post-Break relapse detector: catches stuck agents cycling through <=4
    //    identical tool calls in varying order (or immediately relapsing after a prior `Break`
    //    plain-text turn + `"继续"`), while requiring genuine non-contiguous interleaving
    //    (`A ... B ... A`) so linear multi-stage long tasks (`AAA BBB CCC DDD` or `... C D D`)
    //    and distinct numeric iteration stay 100% false-positive free.
    if !rev_sigs[n - 1].0.starts_with("TXT:") {
        let tool_sigs: Vec<&(String, &str, bool, bool, bool, String, String, bool)> =
            rev_sigs.iter().filter(|t| !t.0.starts_with("TXT:")).collect();
        let tn = tool_sigs.len();
        for (win, is_break) in [(12usize, true), (10usize, false)] {
            if tn < win {
                continue;
            }
            let slice = &tool_sigs[tn - win..tn];
            let mut uniq: Vec<(&str, usize)> = Vec::new();
            for t in slice {
                if let Some(entry) = uniq.iter_mut().find(|(s, _)| *s == t.0.as_str()) {
                    entry.1 += 1;
                } else {
                    uniq.push((t.0.as_str(), 1));
                }
            }
            uniq.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let top4_hits: usize = uniq.iter().take(4).map(|(_, c)| *c).sum();
            let last_sig = slice[win - 1].0.as_str();
            let last_cnt = uniq
                .iter()
                .find(|(u, _)| *u == last_sig)
                .map(|(_, c)| *c)
                .unwrap_or(0);
            let tail_run_start = (0..win)
                .rev()
                .take_while(|&i| slice[i].0.as_str() == last_sig)
                .last()
                .unwrap_or(win - 1);
            let last_interleaved_recur = slice[..tail_run_start]
                .iter()
                .any(|t| t.0.as_str() == last_sig);
            let min_last_cnt = if is_break { 3usize } else { 2usize };
            let tail4_repeated_cnt = slice[win - 4..]
                .iter()
                .filter(|t| uniq.iter().any(|(u, cnt)| *u == t.0.as_str() && *cnt >= 2))
                .count();
            let prev_is_repeated = uniq
                .iter()
                .any(|(u, cnt)| *u == slice[win - 2].0.as_str() && *cnt >= 2);
            // Allow at most 1 single outlier call inside a 10/12-turn window (e.g. a one-off
            // Pivot-tweaked command before immediately relapsing back into the exact same <=4 cycle).
            // Require true cyclic recurrence (`last_interleaved_recur`), sufficient occurrences of
            // the latest call, and >=3 of the last 4 calls repeated so sequential stages never trip.
            // Never hard-Break on the very first relapse immediately after a novel Pivot command
            // (`slice[win - 2]` unique) — let it Pivot cleanly while keeping tools active!
            if top4_hits >= win - 1
                && last_interleaved_recur
                && last_cnt >= min_last_cnt
                && tail4_repeated_cnt >= 3
                && (!is_break || prev_is_repeated)
            {
                let p = uniq.len().min(4).max(1);
                let cycles = win / p;
                let raw_tail: Vec<&str> = slice.iter().map(|t| t.1).collect();
                let tools = summarize_dsml_tool_names(&raw_tail);
                return if is_break {
                    CrossTurnLoopAction::Break { period: p, cycles, tools }
                } else {
                    CrossTurnLoopAction::Pivot { period: p, cycles, tools }
                };
            }
        }

        // 3. Single-tool consecutive timeout / failure stagnation detector: catches agents burning
        //    hours rephrasing commands against the same blocking timeout or failing tool even when
        //    arguments vary every turn. Any intervening success (`exit code 0`) resets immediately.
        if let Some(last_tool) = single_dsml_tool_name(rev_sigs[n - 1].1) {
            let mut consec_to = 0usize;
            for t in rev_sigs.iter().rev() {
                if !t.0.starts_with("TXT:")
                    && t.3
                    && single_dsml_tool_name(t.1).as_deref() == Some(last_tool.as_str())
                {
                    consec_to += 1;
                } else {
                    break;
                }
            }
            if consec_to >= 5 {
                return CrossTurnLoopAction::Break {
                    period: 1,
                    cycles: consec_to,
                    tools: format!("{last_tool} (consecutive timeouts)"),
                };
            }
            if consec_to >= 3 {
                return CrossTurnLoopAction::Pivot {
                    period: 1,
                    cycles: consec_to,
                    tools: format!("{last_tool} (consecutive timeouts)"),
                };
            }
            let mut consec_fail = 0usize;
            for t in rev_sigs.iter().rev() {
                if !t.0.starts_with("TXT:")
                    && (t.3 || t.4)
                    && single_dsml_tool_name(t.1).as_deref() == Some(last_tool.as_str())
                {
                    consec_fail += 1;
                } else {
                    break;
                }
            }
            if consec_fail >= 8 {
                return CrossTurnLoopAction::Break {
                    period: 1,
                    cycles: consec_fail,
                    tools: format!("{last_tool} (consecutive errors)"),
                };
            }
            if consec_fail >= 6 {
                return CrossTurnLoopAction::Pivot {
                    period: 1,
                    cycles: consec_fail,
                    tools: format!("{last_tool} (consecutive errors)"),
                };
            }
        }

        // 4. Unified digit/hex-folded periodic cycle detector (`p = 1..=8`, evaluated strictly at
        //    the fundamental skeleton period): catches BOTH `p=1` counter-incrementing polling
        //    loops, `p=2` GUI coordinate-drift (`click(x±Δ, y±Δ) <-> read(same.png)`) / wait-poll
        //    pairs, AND `p=3..=8` multi-step script cycles (`A(i) -> B(i) -> C(i)`) where only
        //    step counters/numbers/hex IDs drift while tool outputs stay stagnant or failing.
        //    Leaves `#114` short numeric iteration (`fetch(page=i) -> save(page_i.json)`) and
        //    real iterative coding (`edit_file <-> cargo test`) 100% untouched.
        for p in 1..=8usize {
            let min_cyc = if p == 1 {
                8usize
            } else if p == 2 {
                4usize
            } else {
                3usize
            };
            if n < p * min_cyc {
                continue;
            }
            if rev_sigs[n - p..n].iter().any(|t| t.0.starts_with("TXT:")) {
                continue;
            }
            let skels: Vec<String> = rev_sigs[n - p..n]
                .iter()
                .map(|t| normalize_all_digits_sig(t.1))
                .collect();
            if p >= 2
                && (1..p).any(|d| p % d == 0 && (0..p - d).all(|i| skels[i] == skels[i + d]))
            {
                continue;
            }
            // Substantial script threshold (`>=260B` incl. ~160B DSML wrapper => >=100B real script
            // payload) cleanly separates short #114 numeric calls (`fetch(page=1)` ~164B) from real
            // multi-clause polling/retry scripts (`300B..2500B`). Short non-paging p=1 polling loops
            // without progress markers still get a conservative (16, 22) cap (#214).
            let all_substantial = rev_sigs[n - p..n].iter().all(|t| t.1.len() >= 260);
            if p == 1 && !all_substantial && has_paging_call_context(rev_sigs[n - 1].1) {
                continue;
            }
            let leg_paging: Vec<bool> = if p >= 2 && !all_substantial {
                rev_sigs[n - p..n].iter().map(|t| has_paging_call_context(t.1)).collect()
            } else {
                Vec::new()
            };
            let mut leg_exact = vec![true; p];
            let mut all_same_out_exact = rev_sigs[n - p..n].iter().all(|t| !t.5.is_empty());
            let mut all_same_out_skel = rev_sigs[n - p..n].iter().all(|t| !t.6.is_empty());
            let mut all_same_out_skel_lenient = true;
            let mut all_have_prog = rev_sigs[n - p..n].iter().all(|t| t.7);
            let mut any_fail = rev_sigs[n - p..n].iter().any(|t| t.3 || t.4);
            let mut exact_fail_cyc = 1usize;
            let mut exact_fail_open = true;
            let mut cyc = 1usize;
            while n >= (cyc + 1) * p {
                let ia = n - (cyc + 1) * p;
                let mut skel_ok = true;
                for j in 0..p {
                    let cur = &rev_sigs[ia + j];
                    if cur.0.starts_with("TXT:")
                        || (p == 1 && all_substantial && cur.1.len() < 260)
                        || normalize_all_digits_sig(cur.1) != skels[j]
                    {
                        skel_ok = false;
                        break;
                    }
                }
                if !skel_ok {
                    break;
                }
                let mut next_same_exact = all_same_out_exact;
                let mut next_same_skel = all_same_out_skel;
                let mut next_fail = any_fail;
                let stagnant = if p == 1 {
                    let cur = &rev_sigs[ia];
                    let tail = &rev_sigs[n - 1];
                    next_same_exact &= cur.5 == tail.5;
                    next_same_skel &= cur.6 == tail.6;
                    all_have_prog &= cur.7;
                    next_fail |= cur.3 || cur.4;
                    if exact_fail_open && (next_same_exact || next_fail) {
                        exact_fail_cyc = cyc + 1;
                    } else {
                        exact_fail_open = false;
                    }
                    // #180/#214 + live p=1 digit-echoing loop: substantial scripts keep (8, 12) for
                    // unchanged/failing, (14, 18) for counter-echoing without progress markers, and
                    // (24, 30) cap for explicit numeric progress; short (<260B) non-paging counter-
                    // echoing loops without progress markers cap conservatively at (16, 22).
                    next_same_exact || next_fail || next_same_skel
                } else {
                    let mut next_leg_exact = leg_exact.clone();
                    let mut next_same_skel_lenient = all_same_out_skel_lenient;
                    let mut drifting_numeric_progress = false;
                    for j in 0..p {
                        let cur = &rev_sigs[ia + j];
                        let tail = &rev_sigs[n - p + j];
                        next_leg_exact[j] &= cur.0 == tail.0;
                        next_same_exact &= cur.5 == tail.5;
                        next_same_skel_lenient &= cur.6.is_empty() || tail.6.is_empty() || cur.6 == tail.6;
                        next_fail |= cur.3 || cur.4;
                        // #186/#193: A non-substantial drifting leg whose exact output changes across
                        // cycles AND carries explicit pagination/progress markers (`Page 1: 1 item`,
                        // `1/10`) is advancing through pages only when the drifting call itself has
                        // paging intent (`page`/`offset`/`cursor`/...), never GUI coordinate echoes!
                        if !all_substantial
                            && !next_leg_exact[j]
                            && !cur.5.is_empty()
                            && !tail.5.is_empty()
                            && cur.5 != tail.5
                            && cur.7
                            && tail.7
                            && leg_paging[j]
                        {
                            drifting_numeric_progress = true;
                        }
                    }
                    let ok = !(drifting_numeric_progress && !next_fail)
                        && (next_same_skel_lenient || next_fail)
                        && (next_leg_exact.iter().any(|&e| e)
                            || next_same_exact
                            || all_substantial);
                    if ok {
                        leg_exact = next_leg_exact;
                        all_same_out_skel_lenient = next_same_skel_lenient;
                    }
                    ok
                };
                if !stagnant {
                    break;
                }
                all_same_out_exact = next_same_exact;
                all_same_out_skel = next_same_skel;
                any_fail = next_fail;
                cyc += 1;
            }
            let (eff_cyc, pivot_cyc, break_cyc) = if p == 1 {
                if all_substantial {
                    if exact_fail_cyc >= 8 {
                        (exact_fail_cyc, 8usize, 12usize) // Unchanged/failing >=260B polling: Pivot @ 8, Break @ 12
                    } else if all_have_prog {
                        (cyc, 24usize, 30usize) // Exit-0 numeric-progress >=260B script: cap @ 24/30 (#180 safe!)
                    } else {
                        (cyc, 14usize, 18usize) // Exit-0 digit-echoing >=260B polling: Pivot @ 14, Break @ 18
                    }
                } else if !all_have_prog {
                    (cyc, 16usize, 22usize) // #214: Short (<260B) non-paging counter-echoing cap: Pivot @ 16, Break @ 22
                } else {
                    (cyc, 24usize, 30usize) // #218: Short (<260B) non-paging numeric-progress cap mirrors >=260B (24, 30)
                }
            } else if p == 2 {
                (cyc, 4usize, 6usize) // Period-2 drift/wait-poll: Pivot @ 4 cyc (8 turns), Break @ 6 cyc (12 turns)
            } else {
                (cyc, 3usize, 5usize) // Period-3..8 script drift (e.g. 555->794->628): Pivot @ 3 cyc, Break @ 5 cyc
            };
            if eff_cyc >= pivot_cyc {
                let raw_tail: Vec<&str> = rev_sigs[n - p..n].iter().map(|t| t.1).collect();
                let tools = summarize_dsml_tool_names(&raw_tail);
                return if eff_cyc >= break_cyc {
                    CrossTurnLoopAction::Break {
                        period: p,
                        cycles: eff_cyc,
                        tools: format!("{tools} (unchanged polling)"),
                    }
                } else {
                    CrossTurnLoopAction::Pivot {
                        period: p,
                        cycles: eff_cyc,
                        tools: format!("{tools} (unchanged polling)"),
                    }
                };
            }
            // Conservative Pivot-only safety net for >=260B identical-skeleton script loops whose
            // stdout changes slightly each turn (e.g. live log tails / Get-Process) without any
            // explicit numeric progress markers (catches 120-turn blind pwsh loops at turn 16
            // while keeping tools enabled so legitimate long-running scripts are never aborted).
            if p == 1 && all_substantial && !all_have_prog {
                let mut raw_skel_cyc = 1usize;
                while n >= raw_skel_cyc + 1 {
                    let cur = &rev_sigs[n - 1 - raw_skel_cyc];
                    if cur.0.starts_with("TXT:")
                        || cur.1.len() < 260
                        || cur.7
                        || normalize_all_digits_sig(cur.1) != skels[0]
                    {
                        break;
                    }
                    raw_skel_cyc += 1;
                }
                if raw_skel_cyc >= 16 {
                    let raw_tail: Vec<&str> = rev_sigs[n - 1..n].iter().map(|t| t.1).collect();
                    let tools = summarize_dsml_tool_names(&raw_tail);
                    return CrossTurnLoopAction::Pivot {
                        period: 1,
                        cycles: raw_skel_cyc,
                        tools: format!("{tools} (unchanged polling)"),
                    };
                }
            }
        }

        // 5. Multi-step periodic & relapse intent-cycle detector (`p = 2..=6`, strictly requiring
        //    >=2 distinct non-empty intent labels so p=1 generic summaries like "Run tests" NEVER
        //    false-positive): catches `A -> B -> C -> D` diagnostic loops even when the underlying
        //    shell script is slightly rephrased between cycles while repeating identical tool intents.
        let intents: Vec<String> = rev_sigs
            .iter()
            .map(|t| if t.0.starts_with("TXT:") { String::new() } else { extract_dsml_intent_sig(t.1) })
            .collect();
        for p in 2..=6usize {
            let pivot_cyc = if p == 2 { 3usize } else { 2usize };
            let break_cyc = if p == 2 { 5usize } else { 3usize };
            if n < p * pivot_cyc {
                continue;
            }
            if intents[n - p..n].iter().any(String::is_empty) {
                continue;
            }
            // Fundamental period check (requires >=2 distinct intents so p=1 never maps here).
            let mut distinct: Vec<&str> = Vec::new();
            for s in &intents[n - p..n] {
                if !distinct.contains(&s.as_str()) {
                    distinct.push(s.as_str());
                }
            }
            if distinct.len() < 2 {
                continue;
            }
            if (1..p).any(|d| p % d == 0 && (0..p - d).all(|i| intents[n - p + i] == intents[n - p + i + d])) {
                continue;
            }
            let mut matched = 0usize;
            while n > p + matched
                && !intents[n - 1 - p - matched].is_empty()
                && intents[n - 1 - matched] == intents[n - 1 - p - matched]
            {
                matched += 1;
            }
            let cycles = matched / p + 1;
            if cycles >= pivot_cyc {
                let tail_start = n - p - matched;
                let any_paging = rev_sigs[tail_start..n].iter().any(|t| has_paging_call_context(t.1));
                let all_ok_prog = rev_sigs[tail_start..n].iter().all(|t| t.2 && t.7 && !t.3 && !t.4);
                // Require genuine output stagnation or failure across the latest cycle: distinct
                // commands that merely reuse generic short description labels while succeeding with
                // genuinely different outputs are real multi-step progress, NOT a loop!
                let latest_cycle_stagnant = (0..p).any(|j| {
                    let cur = &rev_sigs[n - p + j];
                    let prev = &rev_sigs[n - 2 * p + j];
                    cur.3
                        || cur.4
                        || cur.6.is_empty()
                        || prev.6.is_empty()
                        || cur.6 == prev.6
                });
                if !any_paging && !all_ok_prog && latest_cycle_stagnant {
                    let raw_tail: Vec<&str> = rev_sigs[n - p..n].iter().map(|t| t.1).collect();
                    let tools = summarize_dsml_tool_names(&raw_tail);
                    return if cycles >= break_cyc {
                        CrossTurnLoopAction::Break { period: p, cycles, tools }
                    } else {
                        CrossTurnLoopAction::Pivot { period: p, cycles, tools }
                    };
                }
            }
        }
        // Shuffled/relapse intent window (Pivot-only, NEVER hard-Break): catches agents cycling
        // through <=4 recurring intent labels with stagnant/failing outputs across 10 tool turns
        // without ever stripping tools (`*has_tools = false`) when the actual commands are changing!
        let intent_tools: Vec<(usize, &str)> = rev_sigs
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.0.starts_with("TXT:"))
            .map(|(i, _)| (i, intents[i].as_str()))
            .collect();
        let itn = intent_tools.len();
        let win = 10usize;
        if itn >= win {
            let slice = &intent_tools[itn - win..itn];
            let last_idx = slice[win - 1].0;
            let last_int = slice[win - 1].1;
            if !last_int.is_empty() {
                let mut uniq: Vec<(&str, usize)> = Vec::new();
                for &(_, s) in slice {
                    if s.is_empty() {
                        continue;
                    }
                    if let Some(e) = uniq.iter_mut().find(|(u, _)| *u == s) {
                        e.1 += 1;
                    } else {
                        uniq.push((s, 1));
                    }
                }
                if uniq.len() >= 2 {
                    uniq.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                    let top4_hits: usize = uniq.iter().take(4).map(|(_, c)| *c).sum();
                    let last_cnt = uniq.iter().find(|(u, _)| *u == last_int).map(|(_, c)| *c).unwrap_or(0);
                    let tail_run_start = (0..win)
                        .rev()
                        .take_while(|&i| slice[i].1 == last_int)
                        .last()
                        .unwrap_or(win - 1);
                    let last_interleaved_recur = slice[..tail_run_start].iter().any(|&(_, s)| s == last_int);
                    let tail4_repeated_cnt = slice[win - 4..]
                        .iter()
                        .filter(|&&(_, s)| !s.is_empty() && uniq.iter().any(|(u, cnt)| *u == s && *cnt >= 2))
                        .count();
                    let last_t = &rev_sigs[last_idx];
                    let last_stagnant = last_t.3
                        || last_t.4
                        || slice[..win - 1].iter().any(|&(idx, s)| {
                            s == last_int
                                && (last_t.6.is_empty()
                                    || rev_sigs[idx].6.is_empty()
                                    || last_t.6 == rev_sigs[idx].6)
                        });
                    if top4_hits >= win - 1
                        && last_interleaved_recur
                        && last_cnt >= 2
                        && tail4_repeated_cnt >= 3
                        && last_stagnant
                    {
                        let any_paging = slice.iter().any(|&(idx, _)| has_paging_call_context(rev_sigs[idx].1));
                        let all_ok_prog = slice.iter().all(|&(idx, _)| {
                            let t = &rev_sigs[idx];
                            t.2 && t.7 && !t.3 && !t.4
                        });
                        if !any_paging && !all_ok_prog {
                            let p = uniq.len().min(4).max(2);
                            let cycles = win / p;
                            let raw_tail: Vec<&str> = slice.iter().map(|&(idx, _)| rev_sigs[idx].1).collect();
                            let tools = summarize_dsml_tool_names(&raw_tail);
                            return CrossTurnLoopAction::Pivot { period: p, cycles, tools };
                        }
                    }
                }
            }
        }
    }
    CrossTurnLoopAction::None
}

/// Detects an incipient greedy copy-head lock (`thinking=false, T≈0.0`) right as a tool call
/// starts repeating (turn #2 of an identical failing/unchanged call, or any exact repeat inside
/// Detects early greedy copy-head / tool-loop onset BEFORE the full Pivot threshold (`cycles=4`)
/// and 2-turn post-Pivot relapse windows so `apply_cross_turn_tool_loop_guard` can silently
/// diversify sampling without invalidating KV prefix cache:
/// - `0`: no stabilization needed
/// - `1`: mild stabilize (`temp=0.45`: 2-in-a-row repeat, p=2..4 cycle onset, or tail recurrence)
/// - `2`: escalated stabilize (`temp=0.70`, `budget<=512`: `>= 3` consecutive identical stagnant calls)
/// - `3`: post-pivot 2-turn cooldown (`temp=0.55`, `budget<=512`: new call right after an adjacent
///        stagnant repeat 1–2 turns ago, preventing immediate `T=0.0` relapse)
fn greedy_copy_lock_stabilize_level(messages: &[ChatMessage]) -> u8 {
    let mut saw_tool_or_auto = false;
    for idx in (0..messages.len()).rev() {
        let m = &messages[idx];
        if matches!(m.role.as_str(), "system" | "developer") {
            continue;
        }
        if m.role == "tool"
            || is_automated_context_injection(m)
            || is_tool_image_followup(messages, idx)
            || is_resume_or_interrupt_nudge(m)
        {
            saw_tool_or_auto = true;
            continue;
        }
        if m.role == "assistant" {
            break;
        }
        return 0;
    }
    if !saw_tool_or_auto {
        return 0;
    }
    // (sig, intent_sig, skel_sig, failed, out_sig, out_skel, has_prog)
    let mut rev: Vec<(String, String, String, bool, String, String, bool)> = Vec::with_capacity(12);
    let mut p_fail = false;
    let mut p_sig = String::new();
    let mut p_skel = String::new();
    let mut p_prog = false;
    for idx in (0..messages.len()).rev() {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" | "developer" => continue,
            "tool" => {
                let (_, fail, to) = classify_tool_feedback(&m.content);
                p_fail |= fail || to;
                if !m.content.trim().is_empty() {
                    if !p_sig.is_empty() {
                        p_sig.push('|');
                        p_skel.push('|');
                    }
                    p_sig.push_str(&fnv1a_hash8(&normalize_loop_sig(&m.content)));
                    p_skel.push_str(&fnv1a_hash8(&normalize_all_digits_sig(&m.content)));
                    p_prog |= !fail && !to && has_numeric_progress_marker(&m.content);
                }
            }
            "user"
                if is_automated_context_injection(m)
                    || is_tool_image_followup(messages, idx)
                    || is_resume_or_interrupt_nudge(m) =>
            {
                let tr = m.content.trim();
                if tr.starts_with("<tool_result") || tr.starts_with("<tool_response") {
                    let (_, fail, to) = classify_tool_feedback(tr);
                    p_fail |= fail || to;
                    if !p_sig.is_empty() {
                        p_sig.push('|');
                        p_skel.push('|');
                    }
                    p_sig.push_str(&fnv1a_hash8(&normalize_loop_sig(tr)));
                    p_skel.push_str(&fnv1a_hash8(&normalize_all_digits_sig(tr)));
                    p_prog |= !fail && !to && has_numeric_progress_marker(tr);
                }
            }
            "assistant" => {
                let fail = p_fail;
                let osig = std::mem::take(&mut p_sig);
                let oskel = std::mem::take(&mut p_skel);
                let prog = p_prog && !fail;
                p_fail = false;
                p_prog = false;
                let Some(dsml) = m.dsml_calls.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                    break;
                };
                rev.push((
                    normalize_loop_sig(dsml),
                    extract_dsml_intent_sig(dsml),
                    normalize_all_digits_sig(dsml),
                    fail,
                    osig,
                    oskel,
                    prog,
                ));
                if rev.len() >= 10 {
                    break;
                }
            }
            _ => break,
        }
    }
    if rev.len() < 2 {
        return 0;
    }
    let stagnant_pair = |a: &(String, String, String, bool, String, String, bool),
                         b: &(String, String, String, bool, String, String, bool)| {
        let same_out = a.4.is_empty()
            || b.4.is_empty()
            || a.4 == b.4
            || (a.5 == b.5 && !a.6 && !b.6);
        a.3 || b.3 || same_out
    };
    let last = &rev[0];
    let prev = &rev[1];
    // Immediate 2+ in-a-row exact repeat on a failing or unchanged-output call.
    if last.0 == prev.0 && stagnant_pair(last, prev) {
        let consec = rev.iter().take_while(|t| t.0 == last.0).count();
        return if consec >= 3 { 2 } else { 1 };
    }
    // Immediate onset of a p=2..4 cycle (`A -> B -> C -> D -> A` by exact call OR non-empty
    // intent label) on failing or unchanged output — breaks the cycle before Cycle 2 finishes!
    for lag in 2..=4usize {
        if lag < rev.len() {
            let prior = &rev[lag];
            let exact_hit = last.0 == prior.0;
            let intent_hit = !last.1.is_empty() && last.1 == prior.1 && rev[1..lag].iter().any(|t| t.1 != last.1);
            if (exact_hit || intent_hit) && stagnant_pair(last, prior) {
                return 1;
            }
        }
    }
    // Relapse into a recent p=2..4 exact call when the last 10 turns already contain a repeat.
    let tail_recurs = rev[1..rev.len().min(5)].iter().any(|t| t.0 == last.0);
    if tail_recurs {
        for i in 1..rev.len() {
            if rev[i + 1..].iter().any(|t| t.0 == rev[i].0) {
                return 1;
            }
        }
    }
    // Post-pivot 2-turn cooldown: the latest call broke out (`rev[0] != rev[1]`), but 1–2 turns
    // ago (`k in 1..=2`) there was a stagnant exact, digit-skeleton, or intent-cycle repeat.
    // Keep mild temperature diversity + micro-thinking for 2 turns so greedy `T=0.0` / `thinking=false`
    // induction-head attention does not immediately drag the model back into the old loop!
    for k in 1..=2usize {
        if k + 1 < rev.len()
            && (rev[k].0 == rev[k + 1].0 || rev[k].2 == rev[k + 1].2)
            && stagnant_pair(&rev[k], &rev[k + 1])
        {
            return 3;
        }
        for lag in 2..=4usize {
            if k + lag < rev.len() {
                let a = &rev[k];
                let b = &rev[k + lag];
                let exact_or_skel = a.0 == b.0 || a.2 == b.2;
                let intent_rep = !a.1.is_empty() && a.1 == b.1 && rev[k + 1..k + lag].iter().any(|t| t.1 != a.1);
                if (exact_or_skel || intent_rep) && stagnant_pair(a, b) {
                    return 3;
                }
            }
        }
    }
    0
}

/// Two-stage cross-turn anti-stagnation guard (enabled by default; disable with
/// `WENFENG_CROSS_TURN_LOOP_GUARD=0`). Appends the directive to the **tail** of the last
/// `tool`/`user` message so 99.9% of the KV prefix cache stays intact!
fn apply_cross_turn_tool_loop_guard(
    messages: &mut [ChatMessage],
    has_tools: &mut bool,
    params: &mut SamplingParams,
    metrics: &crate::scheduler::ServerMetrics,
) -> CrossTurnLoopAction {
    if !*has_tools
        || !params.loop_guard
        || std::env::var("WENFENG_CROSS_TURN_LOOP_GUARD").as_deref() == Ok("0")
    {
        return CrossTurnLoopAction::None;
    }
    let action = detect_cross_turn_tool_loop(messages);
    match &action {
        CrossTurnLoopAction::None => {
            let stab_lvl = if params.temperature < 0.20 && params.max_tokens >= 128 && !params.json_strict {
                greedy_copy_lock_stabilize_level(messages)
            } else {
                0
            };
            if stab_lvl > 0 {
                let (stab_temp, think_cap, stage_tag) = match stab_lvl {
                    2 => (0.70f32, 512u32, "stabilize_escalated"),
                    3 => (0.55f32, 512u32, "post_pivot_cooldown"),
                    _ => (0.45f32, 1024u32, "stabilize"),
                };
                if !params.thinking {
                    for m in messages.iter_mut() {
                        if m.role == "assistant" {
                            m.reasoning_content = None;
                        }
                    }
                    params.thinking = true;
                    params.min_think_tokens = 16;
                    params.explicit_think_budget = Some((params.max_tokens / 3).clamp(64, 512));
                } else if params.explicit_think_budget.is_none() {
                    // Greedy thinking copy-lock (`thinking=true, T=0.0`): diversify temperature
                    // and bound thinking before it spirals into repeated tool calls.
                    params.explicit_think_budget = Some((params.max_tokens / 3).clamp(128, think_cap));
                }
                params.temperature = stab_temp;
                if params.top_p < 0.95 {
                    params.top_p = 0.95;
                }
                if params.top_k == 1 {
                    params.top_k = 0;
                }
                LAST_GEN_LOOP_GUARD_STAGE.with(|c| c.set(stage_tag));
                eprintln!(
                    "[WenFeng CrossTurnLoopGuard] stage={stage_tag} micro_think=true min_think={} budget={} temp={stab_temp:.2}",
                    params.min_think_tokens,
                    params.explicit_think_budget.unwrap_or(0)
                );
            } else {
                LAST_GEN_LOOP_GUARD_STAGE.with(|c| c.set("none"));
            }
        }
        CrossTurnLoopAction::Pivot { period, cycles, tools } => {
            LAST_GEN_LOOP_GUARD_STAGE.with(|c| c.set("pivot"));
            if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "tool" || m.role == "user") {
                let notice = if tools.contains("(consecutive ") {
                    format!(
                        "\n\n[WenFeng Loop Guard] Notice: {cycles} consecutive `{tools}` calls have failed or timed out without progress. Inside <think>, briefly identify the root cause and pick a materially DIFFERENT command, tool, or workaround. After </think>, do NOT stop, summarize, or narrate your next step in plain text — IMMEDIATELY emit ONLY a <｜DSML｜ calls> tool call to keep executing the remaining task steps."
                    )
                } else if tools.contains("(unchanged polling)") {
                    format!(
                        "\n\n[WenFeng Loop Guard] Notice: You have polled `{tools}` {cycles} consecutive times with unchanged state. Inside <think>, verify whether the condition is already met or pick a materially DIFFERENT diagnostic/recovery command. After </think>, do NOT stop, summarize, or narrate your next step in plain text — IMMEDIATELY emit ONLY a <｜DSML｜ calls> tool call to keep executing the remaining task steps."
                    )
                } else {
                    format!(
                        "\n\n[WenFeng Loop Guard] Notice: You have repeated the exact same tool-call sequence ({tools}) {cycles} consecutive times without resolving the issue. Do NOT emit the same command/arguments again. Inside <think>, briefly choose a materially DIFFERENT command, tool, or workaround; after </think>, do NOT stop, summarize, or narrate your next step in plain text — IMMEDIATELY emit ONLY a <｜DSML｜ calls> tool call to keep executing the remaining task steps."
                    )
                };
                last.content.push_str(&notice);
            }
            // Shatter non-thinking induction-head copy locks (`<|Assistant|></think><|DSML|...>`)
            // by activating a bounded micro-thinking turn (<=512 tok; raised from 320 after live
            // telemetry proved hitting the 319-tok cap raised premature fin=stop 5x: 18.3% vs 3.6%)
            // while keeping `*has_tools = true` so the model immediately emits a DIFFERENT tool call!
            // Clear historical `reasoning_content` (already omitted by preceding `thinking=false`
            // turns in the hot KV cache) so flipping `params.thinking = true` ONLY changes the final
            // generation token `</think>` -> `<think>` (100% KV prefix hit, 0 re-prefill on 2nd+ Pivot!).
            if !params.thinking && params.max_tokens >= 128 && !params.json_strict {
                for m in messages.iter_mut() {
                    if m.role == "assistant" {
                        m.reasoning_content = None;
                    }
                }
                params.thinking = true;
                params.min_think_tokens = 16;
                params.explicit_think_budget = Some((params.max_tokens / 3).clamp(64, 512));
            } else if params.thinking && params.explicit_think_budget.is_none() && params.max_tokens >= 128 {
                params.min_think_tokens = 16;
                params.explicit_think_budget = Some((params.max_tokens / 2).clamp(128, 512));
            }
            if *has_tools && !params.json_strict && params.max_tokens >= 128 {
                params.force_tool_after_think = true;
            }
            if params.temperature < 0.75 {
                params.temperature = 0.75;
            }
            if params.top_p < 0.95 {
                params.top_p = 0.95;
            }
            // #155: top_k=1 forces exact greedy argmax, making temperature/top_p diversification a no-op.
            if params.top_k == 1 {
                params.top_k = 0;
            }
            metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
            metrics.guard_loop_triggers_request.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "[WenFeng CrossTurnLoopGuard] stage=pivot period={period} cycles={cycles} tools={tools} micro_think={} min_think={} force_tool={}",
                params.thinking, params.min_think_tokens, params.force_tool_after_think
            );
        }
        CrossTurnLoopAction::Break { period, cycles, tools } => {
            LAST_GEN_LOOP_GUARD_STAGE.with(|c| c.set("break"));
            if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "tool" || m.role == "user") {
                let notice = if tools.contains("(consecutive ") {
                    format!(
                        "\n\n[WenFeng Loop Guard] Circuit breaker triggered: {cycles} consecutive `{tools}` calls failed or timed out without progress. Tool execution is paused for this turn. Do NOT attempt another tool call; clearly summarize what failed, the root blocker, and what the user should verify or adjust."
                    )
                } else if tools.contains("(unchanged polling)") {
                    format!(
                        "\n\n[WenFeng Loop Guard] Circuit breaker triggered: `{tools}` polled {cycles} consecutive times with identical unchanged output and no state transition. Tool execution is paused for this turn; summarize the current status and ask the user whether to continue waiting or stop."
                    )
                } else {
                    format!(
                        "\n\n[WenFeng Loop Guard] Circuit breaker triggered: the exact same tool-call sequence ({tools}) has repeated {cycles} consecutive times without progress. Tool execution is paused for this turn. Do NOT attempt another tool call; clearly summarize what you tried, why it is stuck, and what the user should verify or adjust."
                    )
                };
                last.content.push_str(&notice);
            }
            *has_tools = false;
            params.has_tools = false;
            if params.temperature < 0.55 {
                params.temperature = 0.55;
            }
            if params.top_p < 0.95 {
                params.top_p = 0.95;
            }
            if params.top_k == 1 {
                params.top_k = 0;
            }
            metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
            metrics.guard_loop_triggers_request.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "[WenFeng CrossTurnLoopGuard] stage=break period={period} cycles={cycles} tools={tools} (tools paused for this turn)"
            );
        }
    }
    action
}

/// Strictly opt-in fail-closed overflow distillation (`context_overflow: "distill"`, OFF by default).
/// Iteratively tightens byte budget (up to 3 rounds, handling dense CJK/code token ratios) while
/// never touching messages that hold `template_special_ranges` or images.
fn apply_opt_in_context_overflow(
    val: &JsonVal,
    state: &AppState,
    messages: &mut [ChatMessage],
    prompt_ids: &mut Vec<i32>,
    vision_images: &mut Vec<(usize, PreparedImage)>,
    thinking: bool,
    reserved_prefix_tokens: usize,
) {
    if !vision_images.is_empty()
        || !matches!(
            val.get("context_overflow").and_then(|v| v.as_str()),
            Some("distill") | Some("fail_closed")
        )
    {
        return;
    }
    let max_body_tokens = crate::scheduler::effective_max_context_tokens().saturating_sub(reserved_prefix_tokens);
    let mut bytes_per_tok_est = 3.0f64;
    for _round in 0..3 {
        if prompt_ids.len() <= max_body_tokens {
            break;
        }
        let eligible_bytes: usize = messages
            .iter()
            .filter(|m| m.template_special_ranges.is_empty() && m.content.len() > 2048)
            .map(|m| m.content.len())
            .sum();
        if eligible_bytes == 0 {
            break;
        }
        let target_total_bytes = ((max_body_tokens.saturating_sub(4096)) as f64 * bytes_per_tok_est) as usize;
        for m in messages.iter_mut() {
            if m.template_special_ranges.is_empty() && m.content.len() > 2048 {
                let share = ((m.content.len() as u128 * target_total_bytes as u128) / eligible_bytes as u128) as usize;
                let rep = distill_context_fail_closed(&m.content, share.max(1024), &[]);
                m.content = rep.distilled_text;
            }
        }
        let (d_ids, d_imgs) = state.tok.apply_chat_template_multimodal(messages, thinking);
        *prompt_ids = d_ids;
        *vision_images = d_imgs;
        bytes_per_tok_est *= 0.65;
    }
}

/// Concatenates resident `state_id` tokens ahead of `prompt_ids` without duplicating leading BOS (`0`).
fn prepend_state_tokens_dedup_bos(
    st_toks: &[i32],
    prompt_ids: &mut Vec<i32>,
    vision_images: &mut [(usize, PreparedImage)],
) {
    if !prompt_ids.starts_with(st_toks) {
        let drop_bos = if !st_toks.is_empty() && prompt_ids.first() == Some(&0) { 1 } else { 0 };
        let shift = st_toks.len().saturating_sub(drop_bos);
        let mut combined = Vec::with_capacity(st_toks.len() + prompt_ids.len() - drop_bos);
        combined.extend_from_slice(st_toks);
        combined.extend_from_slice(&prompt_ids[drop_bos..]);
        *prompt_ids = combined;
        for (pos, _) in vision_images.iter_mut() {
            *pos = pos.saturating_add(shift);
        }
    }
}

fn handle_chat_completions(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid json\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_json\"}}");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"unsupported_modality\"}}",
        );
    }
    let mut messages = Vec::new();
    let mut img_budget = ImageBudget::new();
    let mut loop_test = false;
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let (content, images) = match extract_multimodal_content_budget(m.get("content"), state.has_vision, &mut img_budget) {
                Ok(x) => x,
                Err(e) => {
                    let err_body = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"invalid_image\"}}}}",
                        json_escape(&e)
                    );
                    return send_http(stream, "400 Bad Request", "application/json", &err_body);
                }
            };
            let reasoning_content = if role == "assistant" {
                m.get("reasoning_content")
                    .or_else(|| m.get("thinking"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            } else {
                None
            };
            if let Some(ref rc) = reasoning_content {
                if has_image_special_token(rc) {
                    return send_http(
                        stream,
                        "400 Bad Request",
                        "application/json",
                        "{\"error\":{\"message\":\"reasoning_content contains image special token '[图像]'\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"image_special_token\"}}",
                    );
                }
            }
            let tool_call_id = if role == "tool" {
                m.get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            } else {
                None
            };
            let mut dsml_calls = None;
            let mut tool_call_ids = Vec::new();
            // Preserve multi-turn `assistant.tool_calls` in native `<｜DSML｜ calls>` format!
            if role == "assistant" {
                if let Some(tc_val) = m.get("tool_calls") {
                    if let Some(tc_arr) = tc_val.as_arr() {
                        let (dsml, ids) = format_dsml_assistant_calls(tc_arr);
                        tool_call_ids = ids;
                        if !dsml.is_empty() {
                            dsml_calls = Some(dsml);
                        }
                    }
                }
            }
            if content.contains("__LOOP_TEST__") { loop_test = true; }
            messages.push(ChatMessage {
                role,
                content,
                images,
                reasoning_content,
                tool_call_id,
                tool_call_ids,
                dsml_calls,
                has_template_specials: false,
                template_special_ranges: Vec::new(),
            });
        }
    } else if let Some(prompt_s) = val.get("prompt").and_then(|v| v.as_str()) {
        if !prompt_s.is_empty() {
            messages.push(ChatMessage::text("user", prompt_s));
        }
    }
    if messages.is_empty() {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"messages must be a non-empty array\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"empty_messages\"}}",
        );
    }
    // `/swarm` is a meta-command: its specialists and Coordinator must not inherit the request's
    // tool directive (#58 / PR #72), and invalid `/swarm` option values fail closed with 400 (#62).
    let (mut has_tools, valid_tool_names, swarm_slash_early) = match configure_tools_unless_swarm(&val, &mut messages) {
        Ok(triple) => triple,
        Err(reason) => {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"invalid_parameter\"}}}}",
                json_escape(&reason)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if let Err((param, msg)) = validate_sampling_request(&val, false) {
        let code = validation_error_code(param, msg);
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"{code}\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let (want_chat_logprobs, top_logprobs_n) = match validate_chat_logprobs_params(&val) {
        Ok(pair) => pair,
        Err((param, msg)) => {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"invalid_parameter\"}}}}",
                json_escape(msg)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    if want_chat_logprobs && is_stream {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"logprobs=true is currently supported on non-streaming /v1/chat/completions requests only; set stream=false or omit logprobs\",\"type\":\"invalid_request_error\",\"param\":\"logprobs\",\"code\":\"invalid_parameter\"}}",
        );
    }
    let (mut params, effort_str) = extract_sampling(&val, state, default_chat_thinking());
    params.has_tools = has_tools;
    // Parse OpenAI `response_format` (`json_object` / `json_schema` / `vision_box_2d`) and align to official `## Response Format:` section!
    // v1.14.1 added `vision_box_2d` — handled before the shared resolver below
    // (resolve_format_directive returns NotSet for any other type, so the two
    // branches never both fire).
    // (Directive/schema resolution shared with the responses endpoint via
    // `resolve_format_directive`; chat behavior unchanged, including the historical
    // skip when a `json_schema` request carries no schema.)
    if let Some(rf) = val.get("response_format") {
        if rf.get("type").and_then(|v| v.as_str()) == Some("vision_box_2d") {
            params.json_strict = true;
            params.json_schema = vision_box_2d_schema();
            let note = "## Response Format:\n\nReturn ONLY a JSON object with fields {\"status\":\"DETECTED\"|\"NOT_DETECTED\",\"summary\":string,\"items\":[{\"label\":string,\"box_2d\":[y_min,x_min,y_max,x_max],\"confidence\":number}]}. Coordinates MUST be integers normalized to 0..1000 (top-left origin). If the target is absent, return status=\"NOT_DETECTED\" and items=[].";
            inject_system_note(&mut messages, note);
        }
    }
    match resolve_format_directive(&val, false) {
        FormatDirective::NotSet => {}
        FormatDirective::GenericJson(rf) => {
            params.json_strict = true;
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
        FormatDirective::JsonSchema { rf, schema } => {
            params.json_strict = true;
            let Some(sv) = schema else {
                let err_body = "{\"error\":{\"message\":\"response_format.type='json_schema' requires a non-empty 'json_schema.schema' object.\",\"type\":\"invalid_request_error\",\"param\":\"response_format\",\"code\":\"invalid_json_schema\"}}";
                return send_http(stream, "400 Bad Request", "application/json", err_body);
            };
            // Fail-closed (issue #19): schemas the byte-level constraint
            // FSM cannot faithfully enforce are rejected with 400 instead of
            // silently degrading to the generic JSON grammar.
            match crate::grammar::JsonSchemaSpec::validate_strict(sv) {
                Ok(compiled) => params.json_schema = Some(Arc::new(compiled)),
                Err(reason) => {
                    let err_body = format!(
                        "{{\"error\":{{\"message\":\"Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.\",\"type\":\"invalid_request_error\",\"param\":\"response_format\",\"code\":\"invalid_json_schema\"}}}}",
                        json_escape(&reason)
                    );
                    return send_http(stream, "400 Bad Request", "application/json", &err_body);
                }
            }
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
    }
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    apply_cross_turn_tool_loop_guard(&mut messages, &mut has_tools, &mut params, &state.sched.metrics);
    if let Some(swarm_spec) = swarm_slash_early.or_else(|| detect_swarm_slash_request(&messages)) {
        if want_chat_logprobs {
            return send_http(
                stream,
                "400 Bad Request",
                "application/json",
                "{\"error\":{\"message\":\"logprobs=true is not supported on /swarm requests; omit logprobs when invoking /swarm\",\"type\":\"invalid_request_error\",\"param\":\"logprobs\",\"code\":\"invalid_parameter\"}}",
            );
        }
        return handle_chat_completions_swarm_slash(
            stream,
            state,
            &resolved_model,
            plugin,
            &messages,
            &swarm_spec,
            &params,
            is_stream,
            include_usage,
        );
    }
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    if want_chat_logprobs && !vision_images.is_empty() {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"logprobs=true is not supported on multimodal image/video inputs yet\",\"type\":\"invalid_request_error\",\"param\":\"logprobs\",\"code\":\"invalid_parameter\"}}",
        );
    }
    let state_toks_opt = if let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) {
        if let Some(st_toks) = state.sched.get_state_tokens(sid) {
            Some(st_toks)
        } else {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"Unknown state_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"state_id\",\"code\":\"state_not_found\"}}}}",
                json_escape(sid)
            );
            return send_http(stream, "404 Not Found", "application/json", &err_body);
        }
    } else {
        None
    };
    let reserved_prefix = state_toks_opt.as_ref().map(|v| v.len()).unwrap_or(0);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        reserved_prefix,
    );
    if let Some(ref st_toks) = state_toks_opt {
        prepend_state_tokens_dedup_bos(st_toks, &mut prompt_ids, &mut vision_images);
    }
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);

    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;
    let req_id = next_unique_id("chatcmpl-wenfeng");
    let call_prefix = next_unique_id("call_wenfeng");
    let model = json_escape(&resolved_model);

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut in_think = params.thinking;
        let mut reasoning_toks = 0u32;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let io_failed = std::cell::Cell::new(false);
        let mut tool_parser = if has_tools {
            StreamToolParser::new_live_streaming(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut tool_calls_emitted = false;
        let mut role_sent = false;
        let mut live_openai_idx: Option<usize> = None;
        let stream_cell = std::cell::RefCell::new(stream);

        let emit_openai_live = |st: &mut TcpStream,
                                events: Vec<LiveToolEvent>,
                                next_idx: &mut usize,
                                role_sent: &mut bool,
                                live_idx: &mut Option<usize>,
                                tc_emitted: &mut bool|
         -> bool {
            for ev in events {
                match ev {
                    LiveToolEvent::Start { name } => {
                        let idx = *next_idx;
                        *next_idx += 1;
                        let role_pfx = if !*role_sent {
                            *role_sent = true;
                            "\"role\":\"assistant\",\"content\":null,"
                        } else {
                            ""
                        };
                        let hdr_chunk = format!(
                            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":\"{call_prefix}_{idx}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}",
                            unix_ts(),
                            json_escape(&name)
                        );
                        if write_sse_data(st, &hdr_chunk).is_err() {
                            return false;
                        }
                        *live_idx = Some(idx);
                    }
                    LiveToolEvent::ArgsDelta(delta) => {
                        if let Some(idx) = *live_idx {
                            for slice in split_utf8_chunks(&delta, SSE_TOOL_ARGS_CHUNK_BYTES) {
                                let arg_chunk = format!(
                                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"function\":{{\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}",
                                    unix_ts(),
                                    json_escape(slice)
                                );
                                if write_sse_data(st, &arg_chunk).is_err() {
                                    return false;
                                }
                            }
                        }
                    }
                    LiveToolEvent::End(call) => {
                        if let Some(idx) = live_idx.take() {
                            remember_tool_call_key_order(&format!("{call_prefix}_{idx}"), &call.arguments_json);
                        }
                        *tc_emitted = true;
                    }
                }
            }
            true
        };

        let emit_openai_calls = |st: &mut TcpStream, calls: &[ParsedToolCall], next_idx: &mut usize, role_sent: &mut bool| -> bool {
            if calls.is_empty() {
                return true;
            }
            for c in calls {
                let idx = *next_idx;
                *next_idx += 1;
                let role_pfx = if !*role_sent {
                    *role_sent = true;
                    "\"role\":\"assistant\",\"content\":null,"
                } else {
                    ""
                };
                let cid = format!("{call_prefix}_{idx}");
                remember_tool_call_key_order(&cid, &c.arguments_json);
                // 1. Standard OpenAI header delta (name + id + empty arguments)
                let hdr_chunk = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}",
                    unix_ts(),
                    json_escape(&c.name)
                );
                if write_sse_data(st, &hdr_chunk).is_err() {
                    return false;
                }
                // 2. Stream arguments in <= 4 KiB UTF-8-safe delta chunks so NO single SSE line
                //    ever exceeds downstream 64 KiB line scanners (even for 256 KiB write_file calls!).
                for slice in split_utf8_chunks(&c.arguments_json, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    let arg_chunk = format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"function\":{{\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}",
                        unix_ts(),
                        json_escape(slice)
                    );
                    if write_sse_data(st, &arg_chunk).is_err() {
                        return false;
                    }
                }
            }
            true
        };

        let emit_openai_text = |st: &mut TcpStream, field: &str, text: &str, role_sent: &mut bool| -> bool {
            if text.is_empty() {
                return true;
            }
            // Split large buffered text/reasoning flushes into <= 4 KiB UTF-8-safe SSE chunks so NO
            // single `data: {...}` line ever exceeds downstream 64 KiB line scanners!
            for slice in split_utf8_chunks(text, SSE_TOOL_ARGS_CHUNK_BYTES) {
                let role_pfx = if !*role_sent {
                    *role_sent = true;
                    "\"role\":\"assistant\","
                } else {
                    ""
                };
                let chunk = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"{field}\":\"{}\"}},\"finish_reason\":null}}]}}",
                    unix_ts(),
                    json_escape(slice)
                );
                if write_sse_data(st, &chunk).is_err() {
                    return false;
                }
            }
            true
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            loop_test,
            &valid_tool_names,
            |tok| {
                if tok == TOKEN_THINK_END {
                    if !in_think {
                        return true;
                    }
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    let mut combined = t_emit;
                    combined.push_str(&tool_parser.flush_reasoning_boundary());
                    if !combined.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "reasoning_content", &combined, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    in_think = false;
                    return true;
                }
                if tok == tokenizer::TOK_THINK_START && !in_think {
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                if in_think { reasoning_toks += 1; }
                let piece_s = if in_think { think_dec.push_bytes(raw_b) } else { ans_dec.push_bytes(raw_b) };
                if piece_s.is_empty() { return true; }
                if in_think {
                    let (t_emit, calls) = tool_parser.push_reasoning(&piece_s);
                    if !t_emit.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "reasoning_content", &t_emit, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    true
                } else {
                    let (emit, stopped) = stop_flt.push(&piece_s);
                    if stopped { hit_stop = true; }
                    let (prose_now, calls_now) = tool_parser.push_content(&emit);
                    let live_now = tool_parser.take_live_tool_events();
                    if !prose_now.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "content", &prose_now, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !live_now.is_empty()
                        && !emit_openai_live(
                            &mut stream_cell.borrow_mut(),
                            live_now,
                            &mut tool_parser.next_call_idx,
                            &mut role_sent,
                            &mut live_openai_idx,
                            &mut tool_calls_emitted,
                        )
                    {
                        io_failed.set(true);
                        return false;
                    }
                    if !calls_now.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls_now, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    !stopped
                }
            },
            || {
                if write_sse_keepalive_openai_chat(&mut stream_cell.borrow_mut(), &req_id, &model).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() && LAST_GEN_GPU_ERROR.with(|c| c.get()) {
                let _ = write_sse_data(
                    stream,
                    "{\"error\":{\"message\":\"inference aborted due to GPU/vision engine error\",\"type\":\"server_error\",\"param\":null,\"code\":\"engine_error\"}}",
                );
                let _ = finish_sse(stream);
            } else {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let mut wire_ok = true;
        if in_think {
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let raw_tail = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_tail);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            let tail = format!("{t1}{t2}");
            if wire_ok && !tail.is_empty() {
                wire_ok = emit_openai_text(stream, "reasoning_content", &tail, &mut role_sent);
            }
            let mut all_c = c1;
            all_c.extend(c2);
            if wire_ok && !all_c.is_empty() {
                tool_calls_emitted = true;
                wire_ok = emit_openai_calls(stream, &all_c, &mut tool_parser.next_call_idx, &mut role_sent);
            }
        } else {
            let dec_tail = ans_dec.finish();
            if wire_ok && !dec_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&dec_tail);
                if st1 { hit_stop = true; }
                let (p1, c1) = tool_parser.push_content(&e1);
                let l1 = tool_parser.take_live_tool_events();
                if wire_ok && !p1.is_empty() {
                    wire_ok = emit_openai_text(stream, "content", &p1, &mut role_sent);
                }
                if wire_ok && !l1.is_empty() {
                    wire_ok = emit_openai_live(stream, l1, &mut tool_parser.next_call_idx, &mut role_sent, &mut live_openai_idx, &mut tool_calls_emitted);
                }
                if wire_ok && !c1.is_empty() {
                    tool_calls_emitted = true;
                    wire_ok = emit_openai_calls(stream, &c1, &mut tool_parser.next_call_idx, &mut role_sent);
                }
            }
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let flt_tail = stop_flt.finish();
            let (p1, c1) = tool_parser.push_content(&flt_tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let l_rem = tool_parser.take_live_tool_events();
            let rem_prose = format!("{p1}{p2}");
            if wire_ok && !rem_prose.is_empty() {
                wire_ok = emit_openai_text(stream, "content", &rem_prose, &mut role_sent);
            }
            if wire_ok && !l_rem.is_empty() {
                wire_ok = emit_openai_live(stream, l_rem, &mut tool_parser.next_call_idx, &mut role_sent, &mut live_openai_idx, &mut tool_calls_emitted);
            }
            let mut rem_calls = c1;
            rem_calls.extend(c2);
            if wire_ok && !rem_calls.is_empty() {
                tool_calls_emitted = true;
                wire_ok = emit_openai_calls(stream, &rem_calls, &mut tool_parser.next_call_idx, &mut role_sent);
            }
        }
        // Explicit tool-parse failure: a single standard OpenAI SSE error frame,
        // then a clean chunked close — no finish_reason chunk and no [DONE] (the
        // SDK throws on the error frame; zero non-standard finish_reason values).
        if let Some(f) = tool_parser.take_parse_error() {
            state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[WenFeng] req={req_id} tool-parse failure: {}", tool_parse_error_message(&f));
            if wire_ok {
                wire_ok = write_sse_data(stream, &openai_tool_error_body(&f)).is_ok();
            }
            if wire_ok {
                let _ = finish_sse(stream);
            }
            state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let loop_detected = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
        // Strict OpenAI finish_reason enum: NEVER emit non-standard "loop_detected" (which breaks
        // coding-agent SDKs!). Tool calls take priority; loop_detected is recorded in events/metrics/logs.
        let fin_reason = if tool_calls_emitted {
            "tool_calls"
        } else if !hit_stop && comp_toks >= params.max_tokens {
            "length"
        } else {
            "stop"
        };
        if loop_detected {
            eprintln!("[WenFeng Guard] req={req_id} loop_detected mapped to standard finish_reason={fin_reason} (comp_toks={comp_toks})");
        }
        if wire_ok && !role_sent {
            let init_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}",
                unix_ts()
            );
            wire_ok = write_sse_data(stream, &init_chunk).is_ok();
        }
        if wire_ok {
            let fin = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin_reason}\"}}]}}",
                unix_ts()
            );
            wire_ok = write_sse_data(stream, &fin).is_ok();
        }
        if wire_ok && include_usage {
            let usage_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}",
                unix_ts(), prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
            );
            wire_ok = write_sse_data(stream, &usage_chunk).is_ok();
        }
        if wire_ok && write_sse_data(stream, "[DONE]").is_ok() {
            let _ = finish_sse(stream);
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut in_think = params.thinking;
        let mut reasoning_toks = 0u32;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut reasoning = String::new();
        let mut content = String::new();
        let want_audit = params.confidence_audit;
        let want_lp_obj = want_chat_logprobs && vision_images.is_empty();
        let need_post_lp = want_audit || want_lp_obj;
        let prompt_ids_for_lp = if need_post_lp { Some(prompt_ids.clone()) } else { None };
        let mut gen_tokens_for_lp: Vec<i32> = if need_post_lp { Vec::with_capacity(256) } else { Vec::new() };
        let mut ans_tok_indices: Vec<usize> = if want_lp_obj { Vec::with_capacity(128) } else { Vec::new() };
        let (comp_toks, aborted) = run_generation(
            stream,
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            loop_test,
            &valid_tool_names,
            |tok| {
                let gen_idx = if need_post_lp {
                    let idx = gen_tokens_for_lp.len();
                    gen_tokens_for_lp.push(tok);
                    Some(idx)
                } else {
                    None
                };
                if tok == TOKEN_THINK_END {
                    if in_think {
                        reasoning.push_str(&think_dec.finish());
                        in_think = false;
                    }
                    return true;
                }
                if tok == tokenizer::TOK_THINK_START && !in_think {
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                if in_think {
                    reasoning_toks += 1;
                    reasoning.push_str(&think_dec.push_bytes(raw_b));
                    true
                } else {
                    let piece = ans_dec.push_bytes(raw_b);
                    if piece.is_empty() {
                        if let Some(idx) = gen_idx {
                            if want_lp_obj {
                                ans_tok_indices.push(idx);
                            }
                        }
                        return true;
                    }
                    let (emit, stopped) = stop_flt.push(&piece);
                    content.push_str(&emit);
                    if !stopped || !emit.is_empty() {
                        if let Some(idx) = gen_idx {
                            if want_lp_obj {
                                ans_tok_indices.push(idx);
                            }
                        }
                    }
                    if stopped {
                        hit_stop = true;
                        return false;
                    }
                    true
                }
            },
        );
        if aborted && !hit_stop {
            let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
            if !gpu_err {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return send_structured_error(
                stream,
                "500 Internal Server Error",
                "server_error",
                "",
                if gpu_err { "engine_error" } else { "inference_aborted" },
                if gpu_err { "inference failed due to GPU/vision engine error" } else { "inference aborted" },
            );
        }
        reasoning.push_str(&think_dec.finish());
        let rem_ans = ans_dec.finish();
        if !rem_ans.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem_ans);
            content.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        content.push_str(&stop_flt.finish());
        let cleaned_content = strip_leading_dsml_closing_wrappers(&content).to_string();
        if cleaned_content.len() != content.len() {
            content = cleaned_content;
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        if has_tools {
            // Reasoning (think) region is strip-only: never extract executable tool calls from <think>.
            if !reasoning.is_empty() {
                reasoning = strip_reasoning_tool_blocks(&reasoning);
            }
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let mut all_calls: Vec<ParsedToolCall> = Vec::new();
            let mut final_content: Option<String> = Some(content.clone());
            match parse_model_tool_calls_ex(&content, &valid_tool_names) {
                ToolParseOutcome::Parsed { output: parsed } => {
                    final_content = parsed
                        .residual_content
                        .map(|s| strip_leading_dsml_closing_wrappers(&s).to_string());
                    all_calls.extend(parsed.calls);
                }
                ToolParseOutcome::Failed { failure } => {
                    if hit_length {
                        // max_tokens truncation exemption: strip truncated tail and return standard `length`.
                        final_content = Some(strip_dsml_tool_blocks_for_hit_length(&content));
                    } else {
                        state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                        eprintln!("[WenFeng] req={req_id} tool-parse failure: {}", tool_parse_error_message(&failure));
                        return send_http_no_retry(
                            stream,
                            "500 Internal Server Error",
                            "application/json",
                            &openai_tool_error_body(&failure),
                        );
                    }
                }
                ToolParseOutcome::None => {}
            }
            if !all_calls.is_empty() {
                let tc_json = format_openai_tool_calls(&all_calls, &call_prefix, false);
                let content_field = match final_content {
                    Some(ref s) if !s.trim().is_empty() => format!("\"{}\"", json_escape(s)),
                    _ => "null".to_string(),
                };
                let loop_det = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
                let tc_finish = "tool_calls";
                if loop_det {
                    eprintln!("[WenFeng Guard] req={req_id} loop_detected mapped to standard finish_reason={tc_finish} (comp_toks={comp_toks})");
                }
                let resp = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_field},\"reasoning_content\":\"{}\",\"tool_calls\":{tc_json}}},\"logprobs\":null,\"finish_reason\":\"{tc_finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}",
                    unix_ts(), json_escape(&reasoning),
                    prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
                );
                return send_http(stream, "200 OK", "application/json", &resp);
            }
            // No complete valid tool calls (e.g., truncated or rejected DSML): scrub raw DSML tags!
            content = if hit_length {
                strip_dsml_tool_blocks_for_hit_length(&content)
            } else {
                strip_dsml_tool_blocks(&content)
            };
            reasoning = strip_reasoning_tool_blocks(&reasoning);
        } else {
            // Suppress-mode zero-leak guard: strip any hallucinated DSML/<tool_call>/<invoke> blocks
            // when no tools are active, and emit a clean plain-text fallback if stripping emptied the answer.
            content = strip_dsml_no_tools_content(&content);
            reasoning = strip_reasoning_tool_blocks(&reasoning);
        }
        let loop_detected = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
        let fin_reason = if !hit_stop && comp_toks >= params.max_tokens {
            "length"
        } else {
            "stop"
        };
        if loop_detected {
            eprintln!("[WenFeng Guard] req={req_id} loop_detected mapped to standard finish_reason={fin_reason} (comp_toks={comp_toks})");
        }
        let post_lps = if need_post_lp {
            prompt_ids_for_lp
                .as_deref()
                .and_then(|pids| eval_reply_token_logprobs(state, pids, &gen_tokens_for_lp, plugin))
        } else {
            None
        };
        let logprobs_field = if want_lp_obj {
            if let Some(ref lps) = post_lps {
                let aligned_idx = align_logprob_indices_to_content(
                    &gen_tokens_for_lp,
                    &ans_tok_indices,
                    content.as_bytes(),
                    |tid| state.tok.decode_token_bytes_slice(tid),
                );
                format_chat_logprobs_json(
                    &state.tok,
                    &gen_tokens_for_lp,
                    lps,
                    &aligned_idx,
                    content.as_bytes(),
                    top_logprobs_n,
                )
            } else {
                "null".to_string()
            }
        } else {
            "null".to_string()
        };
        let audit_suffix = if want_audit {
            if let Some(ref lps) = post_lps {
                let rep = build_confidence_audit(&gen_tokens_for_lp, lps, 0.25, 8, |sl| {
                    let mut b = Vec::new();
                    for &t in sl {
                        b.extend_from_slice(state.tok.decode_token_bytes_slice(t));
                    }
                    String::from_utf8_lossy(&b).into_owned()
                });
                format!(",\"confidence_audit\":{}", rep.to_json())
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let resp = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\",\"reasoning_content\":\"{}\"}},\"logprobs\":{logprobs_field},\"finish_reason\":\"{fin_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}{audit_suffix}}}",
            unix_ts(), json_escape(&content), json_escape(&reasoning),
            prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

/// Fail-closed parser for `POST /v1/tokenize` (#105 / PR #111): accepts `prompt`, `content`,
/// or `text` (string or content-block array), rejects missing/empty/non-string input and
/// non-boolean `add_special_tokens`.
fn parse_tokenize_input(val: &JsonVal) -> Result<(String, bool), (&'static str, &'static str, &'static str)> {
    let add_special = match val.get("add_special_tokens") {
        None | Some(JsonVal::Null) => false,
        Some(JsonVal::Bool(b)) => *b,
        Some(_) => {
            return Err((
                "add_special_tokens",
                "invalid_parameter",
                "add_special_tokens must be a boolean",
            ));
        }
    };
    let raw = val
        .get("prompt")
        .or_else(|| val.get("content"))
        .or_else(|| val.get("text"));
    let Some(v) = raw else {
        return Err((
            "prompt",
            "missing_parameter",
            "missing required 'prompt' (or 'content'/'text') field",
        ));
    };
    let prompt = match v {
        JsonVal::Str(s) => s.clone(),
        JsonVal::Arr(_) => extract_content_text(Some(v)),
        _ => {
            return Err((
                "prompt",
                "invalid_parameter",
                "prompt must be a non-empty string or content array",
            ));
        }
    };
    if prompt.is_empty() {
        return Err(("prompt", "invalid_parameter", "prompt must be non-empty"));
    }
    Ok((prompt, add_special))
}

fn handle_tokenize(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let (prompt, add_special) = match parse_tokenize_input(&val) {
        Ok(x) => x,
        Err((param, code, msg)) => {
            return send_structured_error(stream, "400 Bad Request", "invalid_request_error", param, code, msg);
        }
    };
    let ids = state.tok.encode(&prompt, add_special);
    let mut arr = String::with_capacity(ids.len() * 7 + 2);
    arr.push('[');
    for (i, id) in ids.iter().enumerate() {
        if i > 0 { arr.push(','); }
        use std::fmt::Write as _;
        let _ = write!(arr, "{id}");
    }
    arr.push(']');
    let eff_cap = crate::scheduler::effective_max_context_tokens();
    let resp = format!(
        "{{\"count\":{},\"max_model_len\":{eff_cap},\"tokens\":{arr}}}",
        ids.len()
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_completions(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let want_echo = val.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_logprobs = val
        .get("logprobs")
        .and_then(|v| v.as_i64().map(|n| n > 0).or_else(|| v.as_bool()))
        .unwrap_or(false);
    let want_prompt_lp = val
        .get("prompt_logprobs")
        .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|n| n > 0)))
        .unwrap_or(false);
    let add_special = val
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let allow_zero_mt = want_echo || want_prompt_lp;
    if let Err((param, msg)) = validate_sampling_request_ex(&val, false, allow_zero_mt) {
        let code = validation_error_code(param, msg);
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"{code}\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let explicit_zero_mt = allow_zero_mt
        && ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .find_map(|k| val.get(*k).and_then(|v| v.as_i64()))
            == Some(0);
    let (params, _) = extract_sampling(&val, state, false);
    let (prompt_ids, raw_prompt_text) = if let Some(arr) = val.get("prompt").and_then(|v| v.as_arr()) {
        if let Some(first) = arr.first() {
            if first.as_i64().is_some() {
                (
                    arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect::<Vec<i32>>(),
                    None,
                )
            } else if let Some(inner) = first.as_arr() {
                if inner.first().and_then(|x| x.as_i64()).is_some() {
                    (
                        inner.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect::<Vec<i32>>(),
                        None,
                    )
                } else {
                    let s = extract_content_text(val.get("prompt"));
                    (state.tok.encode(&s, add_special), Some(s))
                }
            } else {
                let s = extract_content_text(val.get("prompt"));
                (state.tok.encode(&s, add_special), Some(s))
            }
        } else {
            (Vec::new(), Some(String::new()))
        }
    } else {
        let s = extract_content_text(val.get("prompt"));
        (state.tok.encode(&s, add_special), Some(s))
    };
    let prompt_len = prompt_ids.len();
    if prompt_len == 0 {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt", "invalid_parameter", "empty prompt");
    }
    let vocab_limit = state.tok.vocab_size() as i32;
    if prompt_ids.iter().any(|&id| id < 0 || id >= vocab_limit) {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt", "invalid_parameter", "prompt contains out-of-range token id");
    }
    let req_id = next_unique_id("cmpl-wenfeng");
    let model = json_escape(&resolved_model);

    // OpenAI exact prompt-logprob evaluation (`echo: true, logprobs: 1` or `prompt_logprobs`, including `max_tokens: 0`)
    if !is_stream && ((want_echo && want_logprobs) || want_prompt_lp) {
        let Some(ref gpu_tx) = state.gpu_tx else {
            return send_structured_error(stream, "503 Service Unavailable", "server_error", "", "service_unavailable", "live GPU cluster required");
        };
        let mut lp_params = params.clone();
        lp_params.max_tokens = if explicit_zero_mt { 1 } else { params.max_tokens.min(16) };
        // Private cold slot lease (0 prefix-cache mutation for exact teacher-forced NLL, exact length!)
        let mut cold_alloc = vec![-1i32; prompt_len];
        cold_alloc[0] = -999_998;
        let lease = match state.sched.acquire_slot_tagged(&lp_params, &cold_alloc, false, plugin) {
            Ok(l) => l,
            Err(e) => return send_acquire_error_openai(stream, e),
        };
        let prompt_ids_copy = prompt_ids.clone();
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx
            .send(GpuCommand::EvalPromptLogprobs {
                lease,
                prompt_ids,
                plugin,
                reply_tx,
            })
            .is_err()
        {
            return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", "gpu channel closed");
        }
        return match reply_rx.recv_timeout(Duration::from_secs(900)) {
            Ok(Ok((lps, next_tok, next_tok_lp))) => {
                use std::fmt::Write as _;
                let include_next = !explicit_zero_mt;
                let mut tok_pieces: Vec<String> = Vec::with_capacity(prompt_len + usize::from(include_next));
                let mut lp_vals: Vec<Option<f64>> = Vec::with_capacity(prompt_len + usize::from(include_next));
                for (i, &tid) in prompt_ids_copy.iter().enumerate() {
                    tok_pieces.push(state.tok.decode_token(tid));
                    lp_vals.push(lps.get(i).copied().flatten());
                }
                let mut gen_dec = Utf8StreamDecoder::default();
                let gen_b = state.tok.decode_token_bytes_slice(next_tok);
                let mut gen_txt = gen_dec.push_bytes(gen_b);
                gen_txt.push_str(&gen_dec.finish());
                if include_next {
                    tok_pieces.push(state.tok.decode_token(next_tok));
                    lp_vals.push(next_tok_lp.is_finite().then_some(next_tok_lp));
                }
                let mut toks_arr = String::with_capacity(tok_pieces.len() * 8 + 2);
                let mut lp_arr = String::with_capacity(lp_vals.len() * 12 + 2);
                let mut top_arr = String::with_capacity(lp_vals.len() * 24 + 2);
                let mut off_arr = String::with_capacity(tok_pieces.len() * 6 + 2);
                toks_arr.push('[');
                lp_arr.push('[');
                top_arr.push('[');
                off_arr.push('[');
                let mut char_off = 0usize;
                for (i, (piece, lp)) in tok_pieces.iter().zip(lp_vals.iter()).enumerate() {
                    if i > 0 {
                        toks_arr.push(',');
                        lp_arr.push(',');
                        top_arr.push(',');
                        off_arr.push(',');
                    }
                    let esc = json_escape(piece);
                    let _ = write!(toks_arr, "\"{esc}\"");
                    let _ = write!(off_arr, "{char_off}");
                    char_off += piece.chars().count();
                    match lp {
                        Some(v) if v.is_finite() => {
                            let _ = write!(lp_arr, "{v:.6}");
                            let _ = write!(top_arr, "{{\"{esc}\":{v:.6}}}");
                        }
                        _ => {
                            lp_arr.push_str("null");
                            top_arr.push_str("null");
                        }
                    }
                }
                toks_arr.push(']');
                lp_arr.push(']');
                top_arr.push(']');
                off_arr.push(']');
                let echo_txt = match raw_prompt_text {
                    Some(p) => p,
                    None => state.tok.decode(&prompt_ids_copy),
                };
                let full_text = if want_echo {
                    if include_next {
                        format!("{echo_txt}{gen_txt}")
                    } else {
                        echo_txt
                    }
                } else if include_next {
                    gen_txt
                } else {
                    String::new()
                };
                let comp_toks = usize::from(include_next);
                state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                let resp = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":{{\"tokens\":{toks_arr},\"token_logprobs\":{lp_arr},\"top_logprobs\":{top_arr},\"text_offset\":{off_arr}}},\"finish_reason\":\"length\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":0}}}}}}",
                    unix_ts(), json_escape(&full_text), prompt_len, comp_toks, prompt_len + comp_toks
                );
                send_http(stream, "200 OK", "application/json", &resp)
            }
            Ok(Err(e)) => send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", &e),
            Err(_) => send_structured_error(stream, "504 Gateway Timeout", "server_error", "", "timeout", "prompt logprobs timeout"),
        };
    }

    let lease = match state.sched.acquire_slot_tagged(&params, &prompt_ids, true, plugin) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);
        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            Vec::new(),
            &params,
            0,
            false,
            &[],
            |tok| {
                if tok == TOKEN_THINK_END { return true; }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                let piece = dec.push_bytes(raw_b);
                if piece.is_empty() { return true; }
                let (emit, stopped) = stop_flt.push(&piece);
                if stopped { hit_stop = true; }
                if !emit.is_empty() {
                    let chunk = format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                        unix_ts(), json_escape(&emit)
                    );
                    if write_sse_data(&mut stream_cell.borrow_mut(), &chunk).is_err() {
                        io_failed.set(true);
                        return false;
                    }
                }
                !stopped
            },
            || {
                if write_sse_keepalive_openai_text(&mut stream_cell.borrow_mut(), &req_id, &model).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() && LAST_GEN_GPU_ERROR.with(|c| c.get()) {
                let _ = write_sse_data(
                    stream,
                    "{\"error\":{\"message\":\"inference aborted due to GPU/vision engine error\",\"type\":\"server_error\",\"param\":null,\"code\":\"engine_error\"}}",
                );
                let _ = finish_sse(stream);
            } else {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let mut wire_ok = true;
        let dec_tail = dec.finish();
        if wire_ok && !dec_tail.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&dec_tail);
            if st1 { hit_stop = true; }
            if !e1.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                    unix_ts(), json_escape(&e1)
                );
                wire_ok = write_sse_data(stream, &chunk).is_ok();
            }
        }
        let flt_tail = stop_flt.finish();
        if wire_ok && !flt_tail.is_empty() {
            let chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                unix_ts(), json_escape(&flt_tail)
            );
            wire_ok = write_sse_data(stream, &chunk).is_ok();
        }
        let fin_reason = if !hit_stop && comp_toks >= params.max_tokens { "length" } else { "stop" };
        if wire_ok {
            let fin = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{fin_reason}\"}}]}}",
                unix_ts()
            );
            wire_ok = write_sse_data(stream, &fin).is_ok();
        }
        if wire_ok && include_usage {
            let usage_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}",
                unix_ts(), prompt_len, comp_toks, prompt_len + comp_toks as usize, cached_toks
            );
            wire_ok = write_sse_data(stream, &usage_chunk).is_ok();
        }
        if wire_ok && write_sse_data(stream, "[DONE]").is_ok() {
            let _ = finish_sse(stream);
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut text = String::new();
        let (comp_toks, aborted) = run_generation(stream, state, lease, prompt_ids, Vec::new(), &params, 0, false, &[], |tok| {
            if tok == TOKEN_THINK_END { return true; }
            let raw_b = state.tok.decode_token_bytes_slice(tok);
            let piece = dec.push_bytes(raw_b);
            if piece.is_empty() { return true; }
            let (emit, stopped) = stop_flt.push(&piece);
            text.push_str(&emit);
            if stopped {
                hit_stop = true;
                return false;
            }
            true
        });
        if aborted && !hit_stop {
            let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
            if !gpu_err {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return send_structured_error(
                stream,
                "500 Internal Server Error",
                "server_error",
                "",
                if gpu_err { "engine_error" } else { "inference_aborted" },
                if gpu_err { "inference failed due to GPU/vision engine error" } else { "inference aborted" },
            );
        }
        let rem = dec.finish();
        if !rem.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem);
            text.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        text.push_str(&stop_flt.finish());
        let fin_reason = if !hit_stop && comp_toks >= params.max_tokens { "length" } else { "stop" };
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        let resp = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{fin_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}",
            unix_ts(), json_escape(&text), prompt_len, comp_toks, prompt_len + comp_toks as usize, cached_toks
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    let safe_ev = sanitize_sse_single_line(event);
    let safe_data = sanitize_sse_single_line(data);
    let payload = format!("event: {safe_ev}\ndata: {safe_data}\n\n");
    write_http_chunk(stream, payload.as_bytes())
}

/// Parses Anthropic `system` + `messages` array into `Vec<ChatMessage>` (shared by both
/// `/v1/messages` and `/v1/messages/count_tokens` so token counts include `tool_use`, `tool_result`
/// with `is_error` / multimodal images, `thinking`, and `image` blocks accurately).
fn parse_anthropic_messages(val: &JsonVal, has_vision: bool) -> Result<Vec<ChatMessage>, String> {
    let mut img_budget = ImageBudget::new();
    parse_anthropic_messages_with_budget(val, has_vision, &mut img_budget)
}

fn parse_anthropic_messages_with_budget(
    val: &JsonVal,
    has_vision: bool,
    img_budget: &mut ImageBudget,
) -> Result<Vec<ChatMessage>, String> {
    let mut messages = Vec::new();
    if let Some(sys_s) = val.get("system") {
        let stxt = extract_content_text(Some(sys_s));
        if !stxt.is_empty() {
            messages.push(ChatMessage::text("system", stxt));
        }
    }
    let vc = VisionConfig::default();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let mut content = String::new();
            let mut images: Vec<PreparedImage> = Vec::new();
            let mut reasoning_parts: Vec<String> = Vec::new();
            let mut tool_use_calls: Vec<ParsedToolCall> = Vec::new();
            let mut tool_use_ids: Vec<String> = Vec::new();
            let mut tool_result_msgs: Vec<ChatMessage> = Vec::new();
            if let Some(carr) = m.get("content").and_then(|v| v.as_arr()) {
                for blk in carr {
                    let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                    if let Some(src) = extract_image_source_from_part(blk)? {
                        if !has_vision {
                            return Err("Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\"text\"]).".into());
                        }
                        img_budget.reserve_images(1)?;
                        let prep = if matches!(src, ImageSource::HttpUrl(_)) {
                            let (p, raw_len) = prepare_image_bounded(&src, &vc, img_budget.remaining_raw_bytes())?;
                            img_budget.reserve_raw_bytes(raw_len)?;
                            p
                        } else {
                            img_budget.reserve_raw_bytes(estimate_image_source_raw_bytes(&src))?;
                            prepare_image(&src, &vc)?
                        };
                        img_budget.record_prepared(std::slice::from_ref(&prep))?;
                        if !content.is_empty() {
                            content.push_str("\n\n");
                        }
                        content.push_str(IMG_SENTINEL);
                        images.push(prep);
                        continue;
                    }
                    match btype {
                        "thinking" => {
                            if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    reasoning_parts.push(t.to_string());
                                }
                            }
                        }
                        "tool_use" => {
                            let id = blk.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let name = blk.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let inp = blk.get("input").map(|v| v.to_json_string()).unwrap_or_else(|| "{}".into());
                            if !name.is_empty() {
                                tool_use_ids.push(id);
                                tool_use_calls.push(ParsedToolCall { name, arguments_json: inp });
                            }
                        }
                        "tool_result" => {
                            let tid = blk.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let is_err = blk.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false);
                            let (mut body_txt, tr_imgs) = extract_multimodal_content_budget(blk.get("content"), has_vision, img_budget)?;
                            if is_err {
                                if body_txt.is_empty() {
                                    body_txt = "[Error] Tool execution failed.".to_string();
                                } else if !body_txt.starts_with("[Error]") {
                                    body_txt = format!("[Error] {body_txt}");
                                }
                            }
                            let mut tm = ChatMessage::multimodal("tool", body_txt, tr_imgs);
                            if !tid.is_empty() {
                                tm.tool_call_id = Some(tid);
                            }
                            tool_result_msgs.push(tm);
                        }
                        "text" => {
                            let piece = blk.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            if !piece.is_empty() {
                                if !content.is_empty() {
                                    content.push_str("\n\n");
                                }
                                content.push_str(piece);
                            }
                        }
                        _ => {
                            let piece = blk
                                .get("text")
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| extract_content_text(Some(blk)));
                            if !piece.is_empty() {
                                if !content.is_empty() {
                                    content.push_str("\n\n");
                                }
                                content.push_str(&piece);
                            }
                        }
                    }
                }
            } else {
                content = extract_content_text(m.get("content"));
            }
            let had_tool_results = !tool_result_msgs.is_empty();
            if had_tool_results {
                messages.extend(tool_result_msgs);
            }
            if !had_tool_results
                || !content.is_empty()
                || !images.is_empty()
                || !reasoning_parts.is_empty()
                || !tool_use_calls.is_empty()
                || role != "user"
            {
                let mut msg = ChatMessage::multimodal(role, content, images);
                if !reasoning_parts.is_empty() {
                    msg.reasoning_content = Some(reasoning_parts.join("\n"));
                }
                if !tool_use_calls.is_empty() {
                    let dsml = format_dsml_parsed_calls_with_ids(&tool_use_calls, &tool_use_ids);
                    if !dsml.is_empty() {
                        msg.dsml_calls = Some(dsml);
                        msg.tool_call_ids = tool_use_ids;
                    }
                }
                messages.push(msg);
            }
        }
    }
    Ok(messages)
}

fn ensure_json_object_args(args_json: &str) -> String {
    let t = args_json.trim();
    if t.starts_with('{') {
        if let Ok(parsed) = parse_json(t) {
            return parsed.to_json_string();
        }
    } else if !t.is_empty() {
        if let Ok(parsed) = parse_json(t) {
            return format!("{{\"value\":{}}}", parsed.to_json_string());
        }
    }
    "{}".to_string()
}

/// Splits `live_events` when a live tool block is already open:
/// returns `(closing_events_for_open_tool, remaining_events_after_close)`.
/// Leading `ArgsDelta` events up to and including the first `End` belong to the
/// currently open tool block and must flush/close BEFORE trailing prose opens a new text block.
fn split_closing_live_events(
    events: Vec<LiveToolEvent>,
) -> (Vec<LiveToolEvent>, Vec<LiveToolEvent>) {
    if let Some(pos) = events.iter().position(|e| matches!(e, LiveToolEvent::End(_))) {
        let mut head = events;
        let tail = head.split_off(pos + 1);
        (head, tail)
    } else if let Some(pos) = events.iter().position(|e| matches!(e, LiveToolEvent::Start { .. })) {
        let mut head = events;
        let tail = head.split_off(pos);
        (head, tail)
    } else {
        (events, Vec::new())
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"invalid json\"}}");
    };
    let (resolved_model, plugin) = match resolve_model_anthropic(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\"}}",
        );
    }
    let mut messages = match parse_anthropic_messages(&val, state.has_vision) {
        Ok(m) => m,
        Err(e) => {
            let err_body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    if !messages.iter().any(|m| m.role != "system") {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages: must be a non-empty array\"}}",
        );
    }
    if let Err((_param, msg)) = validate_sampling_request(&val, true) {
        let err_body = format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{msg}\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let (mut has_tools, valid_tool_names, swarm_slash_early) = match configure_tools_unless_swarm(&val, &mut messages) {
        Ok(triple) => triple,
        Err(reason) => {
            let err_body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}",
                json_escape(&reason)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mut params, effort_str) = extract_sampling(&val, state, false);
    params.has_tools = has_tools;
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    apply_cross_turn_tool_loop_guard(&mut messages, &mut has_tools, &mut params, &state.sched.metrics);
    let msg_id = next_unique_id("msg_wenfeng");
    let toolu_prefix = next_unique_id("toolu_wenfeng");
    let sig_prefix = next_unique_id("wenfeng_sig");
    let model = json_escape(&resolved_model);
    let mut swarm_worker_tokens: u32 = 0;
    let mut sse_already_started = false;
    let mut pre_block_idx: usize = 0;
    if let Some(swarm_spec) = swarm_slash_early.or_else(|| detect_swarm_slash_request(&messages)) {
        if is_stream {
            // Issue #59: Start SSE and emit `message_start` + live `thinking_delta` progress
            // BEFORE specialists run so HTTP headers arrive in <10ms and proxies never idle-timeout!
            if start_sse(stream).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            sse_already_started = true;
            let msg_start = format!(
                "{{\"type\":\"message_start\",\"message\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"{model}\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0}}}}}}"
            );
            if write_anthropic_sse(stream, "message_start", &msg_start).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let open_blk = "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}";
            if write_anthropic_sse(stream, "content_block_start", open_blk).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let stream_ref = std::cell::RefCell::new(&mut *stream);
            let swarm_io_failed = std::cell::Cell::new(false);
            let wres = match run_swarm_slash_workers(state, plugin, &messages, &swarm_spec, &params, |line| {
                if swarm_io_failed.get() {
                    return;
                }
                for slice in split_utf8_chunks(line, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    let ev = format!(
                        "{{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                        json_escape(slice)
                    );
                    if write_anthropic_sse(&mut stream_ref.borrow_mut(), "content_block_delta", &ev).is_err() {
                        swarm_io_failed.set(true);
                        break;
                    }
                }
            }) {
                Ok(r) => r,
                Err(e) => {
                    let _ = write_anthropic_sse(stream, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");
                    let err_ev = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"Swarm dispatch failed: {}\"}}}}",
                        json_escape(&format!("{e:?}"))
                    );
                    let _ = write_anthropic_sse(stream, "error", &err_ev);
                    let _ = finish_sse(stream);
                    return Ok(());
                }
            };
            if swarm_io_failed.get() || !peer_socket_alive(stream) {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let sig_ev = format!(
                "{{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig_prefix}_0\"}}}}"
            );
            if write_anthropic_sse(stream, "content_block_delta", &sig_ev).is_err()
                || write_anthropic_sse(stream, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}").is_err()
            {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            pre_block_idx = 1;
            swarm_worker_tokens = wres.worker_comp_tokens;
            messages = wres.synth_messages;
            params.priority = RequestPriority::Critical;
            params.thinking = false;
            params.has_tools = false;
        } else {
            match run_swarm_slash_workers(state, plugin, &messages, &swarm_spec, &params, |_| {}) {
                Ok(wres) => {
                    swarm_worker_tokens = wres.worker_comp_tokens;
                    messages = wres.synth_messages;
                    params.priority = RequestPriority::Critical;
                    params.thinking = false;
                    params.has_tools = false;
                }
                Err(e) => return send_acquire_error_anthropic(stream, e),
            }
        }
    }
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        0,
    );
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);
    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => {
            if sse_already_started {
                let err_ev = format!(
                    "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"Coordinator slot unavailable: {}\"}}}}",
                    json_escape(&format!("{e:?}"))
                );
                let _ = write_anthropic_sse(stream, "error", &err_ev);
                let _ = finish_sse(stream);
                return Ok(());
            }
            return send_acquire_error_anthropic(stream, e);
        }
    };
    let cached_toks = lease.prefix_match.matched_tokens;

    if is_stream {
        if !sse_already_started {
            if start_sse(stream).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let msg_start = format!(
                "{{\"type\":\"message_start\",\"message\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"{model}\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_toks},\"output_tokens\":0}}}}}}"
            );
            if write_anthropic_sse(stream, "message_start", &msg_start).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut block_idx = pre_block_idx;
        let mut block_open = false;
        let mut block_is_tool = false;
        let mut in_think = params.thinking;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut tool_parser = if has_tools {
            StreamToolParser::new_live_streaming(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut emitted_tool_use = false;
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);

        let emit_anth_live = |st: &mut TcpStream,
                              events: Vec<LiveToolEvent>,
                              bidx: &mut usize,
                              bopen: &mut bool,
                              btool: &mut bool,
                              next_cid: &mut usize,
                              emitted_tu: &mut bool|
         -> bool {
            for ev in events {
                match ev {
                    LiveToolEvent::Start { name } => {
                        if *bopen {
                            if write_anthropic_sse(st, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx)).is_err() {
                                return false;
                            }
                            *bidx += 1;
                            *bopen = false;
                            *btool = false;
                        }
                        let cid = *next_cid;
                        *next_cid += 1;
                        let tid = format!("{toolu_prefix}_{cid}");
                        let start_ev = format!(
                            "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{{}}}}}}",
                            *bidx, json_escape(&tid), json_escape(&name)
                        );
                        if write_anthropic_sse(st, "content_block_start", &start_ev).is_err() {
                            return false;
                        }
                        *bopen = true;
                        *btool = true;
                    }
                    LiveToolEvent::ArgsDelta(delta) => {
                        if *bopen && *btool {
                            for slice in split_utf8_chunks(&delta, SSE_TOOL_ARGS_CHUNK_BYTES) {
                                let delta_ev = format!(
                                    "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}",
                                    *bidx, json_escape(slice)
                                );
                                if write_anthropic_sse(st, "content_block_delta", &delta_ev).is_err() {
                                    return false;
                                }
                            }
                        }
                    }
                    LiveToolEvent::End(call) => {
                        let tid = format!("{toolu_prefix}_{}", next_cid.saturating_sub(1));
                        remember_tool_call_key_order(&tid, &call.arguments_json);
                        if *bopen {
                            let stop_ev = format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx);
                            if write_anthropic_sse(st, "content_block_stop", &stop_ev).is_err() {
                                return false;
                            }
                            *bidx += 1;
                            *bopen = false;
                            *btool = false;
                        }
                        *emitted_tu = true;
                    }
                }
            }
            true
        };

        let open_block = |st: &mut TcpStream, bidx: usize, is_t: bool| -> std::io::Result<()> {
            let blk = if is_t {
                format!("{{\"type\":\"content_block_start\",\"index\":{bidx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}")
            } else {
                format!("{{\"type\":\"content_block_start\",\"index\":{bidx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}")
            };
            write_anthropic_sse(st, "content_block_start", &blk)
        };

        let emit_anth_text = |st: &mut TcpStream, bidx: usize, is_t: bool, text: &str| -> std::io::Result<()> {
            for slice in split_utf8_chunks(text, SSE_TOOL_ARGS_CHUNK_BYTES) {
                let ev = if is_t {
                    format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{bidx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                        json_escape(slice)
                    )
                } else {
                    format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{bidx},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}",
                        json_escape(slice)
                    )
                };
                write_anthropic_sse(st, "content_block_delta", &ev)?;
            }
            Ok(())
        };

        // Single deduplicated Anthropic prose + live-tool dispatcher: always flushes/closes an open
        // `tool_use` block BEFORE emitting trailing prose so `text_delta` never enters a `tool_use` block.
        let emit_anth_prose_and_live = |st: &mut TcpStream,
                                        prose: &str,
                                        live_events: Vec<LiveToolEvent>,
                                        bidx: &mut usize,
                                        bopen: &mut bool,
                                        btool: &mut bool,
                                        next_cid: &mut usize,
                                        emitted_tu: &mut bool|
         -> bool {
            let (closing, remaining) = if *bopen && *btool {
                split_closing_live_events(live_events)
            } else {
                (Vec::new(), live_events)
            };
            if !closing.is_empty()
                && !emit_anth_live(st, closing, bidx, bopen, btool, next_cid, emitted_tu)
            {
                return false;
            }
            if !prose.is_empty() {
                if *bopen && *btool {
                    if write_anthropic_sse(st, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx)).is_err() {
                        return false;
                    }
                    *bidx += 1;
                    *bopen = false;
                    *btool = false;
                }
                if !*bopen {
                    if open_block(st, *bidx, false).is_err() {
                        return false;
                    }
                    *bopen = true;
                    *btool = false;
                }
                if emit_anth_text(st, *bidx, false, prose).is_err() {
                    return false;
                }
            }
            if !remaining.is_empty()
                && !emit_anth_live(st, remaining, bidx, bopen, btool, next_cid, emitted_tu)
            {
                return false;
            }
            true
        };

        let emit_anth_calls = |st: &mut TcpStream,
                               calls: &[ParsedToolCall],
                               bidx: &mut usize,
                               bopen: &mut bool,
                               next_cid: &mut usize|
         -> bool {
            if calls.is_empty() {
                return true;
            }
            if *bopen {
                if write_anthropic_sse(st, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx)).is_err() {
                    return false;
                }
                *bidx += 1;
                *bopen = false;
            }
            for c in calls {
                let cid = *next_cid;
                *next_cid += 1;
                let tid = format!("{toolu_prefix}_{cid}");
                let obj_args = ensure_json_object_args(&c.arguments_json);
                remember_tool_call_key_order(&tid, &obj_args);
                let start_ev = format!(
                    "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{{}}}}}}",
                    *bidx, json_escape(&tid), json_escape(&c.name)
                );
                if write_anthropic_sse(st, "content_block_start", &start_ev).is_err() {
                    return false;
                }
                for slice in split_utf8_chunks(&obj_args, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    let delta_ev = format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}",
                        *bidx, json_escape(slice)
                    );
                    if write_anthropic_sse(st, "content_block_delta", &delta_ev).is_err() {
                        return false;
                    }
                }
                let stop_ev = format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx);
                if write_anthropic_sse(st, "content_block_stop", &stop_ev).is_err() {
                    return false;
                }
                *bidx += 1;
            }
            true
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            &valid_tool_names,
            |tok| {
                if tok == TOKEN_THINK_END {
                    if !in_think {
                        return true;
                    }
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    let mut combined = t_emit;
                    combined.push_str(&tool_parser.flush_reasoning_boundary());
                    if !combined.is_empty() {
                        if !block_open {
                            if open_block(&mut stream_cell.borrow_mut(), block_idx, true).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                            block_open = true;
                        }
                        if emit_anth_text(&mut stream_cell.borrow_mut(), block_idx, true, &combined).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if block_open {
                        let sig = format!("{sig_prefix}_{block_idx}");
                        let sig_ev = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                        );
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &sig_ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                        let stop_ev = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_stop", &stop_ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                        block_idx += 1;
                        block_open = false;
                    }
                    if !calls.is_empty() {
                        emitted_tool_use = true;
                        if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    in_think = false;
                    return true;
                }
                if tok == tokenizer::TOK_THINK_START && !in_think {
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                if in_think {
                    let piece = think_dec.push_bytes(raw_b);
                    if !piece.is_empty() {
                        let (t_emit, calls) = tool_parser.push_reasoning(&piece);
                        if !t_emit.is_empty() {
                            if !block_open {
                                if open_block(&mut stream_cell.borrow_mut(), block_idx, true).is_err() {
                                    io_failed.set(true);
                                    return false;
                                }
                                block_open = true;
                            }
                            if emit_anth_text(&mut stream_cell.borrow_mut(), block_idx, true, &t_emit).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                        }
                        if !calls.is_empty() {
                            if block_open {
                                let sig = format!("{sig_prefix}_{block_idx}");
                                let sig_ev = format!(
                                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                                );
                                if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &sig_ev).is_err()
                                    || write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}")).is_err()
                                {
                                    io_failed.set(true);
                                    return false;
                                }
                                block_idx += 1;
                                block_open = false;
                            }
                            emitted_tool_use = true;
                            if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                                io_failed.set(true);
                                return false;
                            }
                        }
                    }
                    true
                } else {
                    let piece = ans_dec.push_bytes(raw_b);
                    if piece.is_empty() { return true; }
                    let (emit, stopped) = stop_flt.push(&piece);
                    if stopped { hit_stop = true; }
                    let (prose_now, calls_now) = tool_parser.push_content(&emit);
                    let live_now = tool_parser.take_live_tool_events();
                    if !emit_anth_prose_and_live(
                        &mut stream_cell.borrow_mut(),
                        &prose_now,
                        live_now,
                        &mut block_idx,
                        &mut block_open,
                        &mut block_is_tool,
                        &mut tool_parser.next_call_idx,
                        &mut emitted_tool_use,
                    ) {
                        io_failed.set(true);
                        return false;
                    }
                    if !calls_now.is_empty() {
                        emitted_tool_use = true;
                        block_is_tool = false;
                        if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls_now, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    !stopped
                }
            },
            || {
                if write_sse_keepalive_anthropic(&mut stream_cell.borrow_mut()).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
            if aborted && !hit_stop && !io_failed.get() {
                if block_open {
                    let _ = write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}"));
                }
                let (_, msg) = abort_error_info(gpu_err);
                let _ = write_anthropic_sse(
                    stream,
                    "error",
                    &format!("{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{msg}\"}}}}"),
                );
                let _ = finish_sse(stream);
            }
            if !gpu_err {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let mut wire_ok = true;
        if in_think {
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let raw_tail = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_tail);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            let think_tail = format!("{t1}{t2}");
            let mut think_calls = c1;
            think_calls.extend(c2);
            if wire_ok && !think_tail.is_empty() && !hit_stop {
                if !block_open {
                    wire_ok = open_block(stream, block_idx, true).is_ok();
                    block_open = true;
                }
                if wire_ok {
                    wire_ok = emit_anth_text(stream, block_idx, true, &think_tail).is_ok();
                }
            }
            if wire_ok && block_open {
                let sig = format!("{sig_prefix}_{block_idx}");
                let sig_ev = format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                );
                wire_ok = write_anthropic_sse(stream, "content_block_delta", &sig_ev).is_ok()
                    && write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}")).is_ok();
                block_idx += 1;
                block_open = false;
            }
            if wire_ok && !think_calls.is_empty() {
                emitted_tool_use = true;
                wire_ok = emit_anth_calls(stream, &think_calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
            }
        } else {
            let ans_tail = ans_dec.finish();
            if wire_ok && !ans_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&ans_tail);
                if st1 { hit_stop = true; }
                let (p1, c1) = tool_parser.push_content(&e1);
                let l1 = tool_parser.take_live_tool_events();
                if wire_ok {
                    wire_ok = emit_anth_prose_and_live(stream, &p1, l1, &mut block_idx, &mut block_open, &mut block_is_tool, &mut tool_parser.next_call_idx, &mut emitted_tool_use);
                }
                if wire_ok && !c1.is_empty() {
                    emitted_tool_use = true;
                    block_is_tool = false;
                    wire_ok = emit_anth_calls(stream, &c1, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
                }
            }
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let flt_tail = stop_flt.finish();
            let (p1, c1) = tool_parser.push_content(&flt_tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let l_rem = tool_parser.take_live_tool_events();
            let rem_prose = format!("{p1}{p2}");
            if wire_ok {
                wire_ok = emit_anth_prose_and_live(stream, &rem_prose, l_rem, &mut block_idx, &mut block_open, &mut block_is_tool, &mut tool_parser.next_call_idx, &mut emitted_tool_use);
            }
            let mut rem_calls = c1;
            rem_calls.extend(c2);
            if wire_ok && !rem_calls.is_empty() {
                emitted_tool_use = true;
                wire_ok = emit_anth_calls(stream, &rem_calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
            }
            if wire_ok && block_open {
                wire_ok = write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}")).is_ok();
                block_open = false;
            }
        }
        // Explicit tool-parse failure: standard anthropic `event: error` (same
        // wire shape as the existing inference-abort precedent), then clean close.
        if let Some(f) = tool_parser.take_parse_error() {
            state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[WenFeng] req={msg_id} tool-parse failure: {}", tool_parse_error_message(&f));
            if wire_ok && block_open {
                wire_ok = write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}")).is_ok();
            }
            if wire_ok && write_anthropic_sse(stream, "error", &anthropic_tool_error_body(&f)).is_ok() {
                let _ = finish_sse(stream);
            }
            state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let stop_reason = if hit_stop {
            "stop_sequence"
        } else if emitted_tool_use {
            "tool_use"
        } else if comp_toks >= params.max_tokens {
            "max_tokens"
        } else {
            "end_turn"
        };
        let stop_seq_json = match stop_flt.matched_stop() {
            Some(s) if stop_reason == "stop_sequence" => format!("\"{}\"", json_escape(s)),
            _ => "null".to_string(),
        };
        let total_out_toks = comp_toks.saturating_add(swarm_worker_tokens);
        let delta_ev = if sse_already_started {
            format!(
                "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{stop_reason}\",\"stop_sequence\":{stop_seq_json}}},\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_toks},\"output_tokens\":{total_out_toks}}}}}"
            )
        } else {
            format!(
                "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{stop_reason}\",\"stop_sequence\":{stop_seq_json}}},\"usage\":{{\"output_tokens\":{total_out_toks}}}}}"
            )
        };
        if wire_ok
            && write_anthropic_sse(stream, "message_delta", &delta_ev).is_ok()
            && write_anthropic_sse(stream, "message_stop", "{\"type\":\"message_stop\"}").is_ok()
        {
            let _ = finish_sse(stream);
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut think_text = String::new();
        let mut out_text = String::new();
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut in_think = params.thinking;
        let (comp_toks, aborted) = run_generation(
            stream,
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            &valid_tool_names,
            |tok| {
                if tok == TOKEN_THINK_END {
                    if in_think {
                        think_text.push_str(&think_dec.finish());
                        in_think = false;
                    }
                    return true;
                }
                if tok == tokenizer::TOK_THINK_START && !in_think {
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                if in_think {
                    think_text.push_str(&think_dec.push_bytes(raw_b));
                    true
                } else {
                    let piece = ans_dec.push_bytes(raw_b);
                    if piece.is_empty() { return true; }
                    let (emit, stopped) = stop_flt.push(&piece);
                    out_text.push_str(&emit);
                    if stopped {
                        hit_stop = true;
                        return false;
                    }
                    true
                }
            },
        );
        if aborted && !hit_stop {
            let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
            if !gpu_err {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            let (_, msg) = abort_error_info(gpu_err);
            return send_http(
                stream,
                "500 Internal Server Error",
                "application/json",
                &format!("{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{msg}\"}}}}"),
            );
        }
        think_text.push_str(&think_dec.finish());
        let rem = ans_dec.finish();
        if !rem.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem);
            out_text.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        out_text.push_str(&stop_flt.finish());
        let cleaned_out = strip_leading_dsml_closing_wrappers(&out_text).to_string();
        if cleaned_out.len() != out_text.len() {
            out_text = cleaned_out;
        }

        let mut blocks = Vec::new();
        let mut all_calls: Vec<ParsedToolCall> = Vec::new();
        // Reasoning (think) region is strictly strip-only: never extract tool calls from <think>.
        if !think_text.is_empty() {
            think_text = strip_reasoning_tool_blocks(&think_text);
        }
        if !has_tools {
            out_text = strip_dsml_no_tools_content(&out_text);
        }
        if !think_text.is_empty() {
            let sig = format!("{sig_prefix}_0");
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":\"{}\",\"signature\":\"{sig}\"}}",
                json_escape(&think_text)
            ));
        }
        let hit_length = !hit_stop && comp_toks >= params.max_tokens;
        let mut tool_parse_failure: Option<ToolParseFailure> = None;
        let parsed_tools = if has_tools {
            match parse_model_tool_calls_ex(&out_text, &valid_tool_names) {
                ToolParseOutcome::Parsed { output } => Some(output),
                ToolParseOutcome::Failed { failure } => {
                    if hit_length {
                        out_text = strip_dsml_tool_blocks_for_hit_length(&out_text);
                    } else {
                        tool_parse_failure = Some(failure);
                    }
                    None
                }
                ToolParseOutcome::None => None,
            }
        } else {
            None
        };
        if let Some(f) = tool_parse_failure {
            state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[WenFeng] req={msg_id} tool-parse failure: {}", tool_parse_error_message(&f));
            state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
            return send_http_no_retry(
                stream,
                "500 Internal Server Error",
                "application/json",
                &anthropic_tool_error_body(&f),
            );
        }
        if let Some(ref parsed) = parsed_tools {
            if let Some(ref pre_txt) = parsed.residual_content {
                let pre_clean = strip_leading_dsml_closing_wrappers(pre_txt);
                if !pre_clean.is_empty() {
                    blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(pre_clean)));
                }
            }
            all_calls.extend(parsed.calls.clone());
        } else {
            if has_tools {
                out_text = if hit_length {
                    strip_dsml_tool_blocks_for_hit_length(&out_text)
                } else {
                    strip_dsml_tool_blocks(&out_text)
                };
            }
            if !out_text.is_empty() || all_calls.is_empty() {
                blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(&out_text)));
            }
        }
        for (idx, c) in all_calls.iter().enumerate() {
            let tid = format!("{toolu_prefix}_{idx}");
            let obj_args = ensure_json_object_args(&c.arguments_json);
            remember_tool_call_key_order(&tid, &obj_args);
            blocks.push(format!(
                "{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{obj_args}}}",
                json_escape(&tid), json_escape(&c.name)
            ));
        }
        let stop_reason = if hit_stop {
            "stop_sequence"
        } else if !all_calls.is_empty() {
            "tool_use"
        } else if comp_toks >= params.max_tokens {
            "max_tokens"
        } else {
            "end_turn"
        };
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        let stop_seq_json = match stop_flt.matched_stop() {
            Some(s) if stop_reason == "stop_sequence" => format!("\"{}\"", json_escape(s)),
            _ => "null".to_string(),
        };
        let content_json = blocks.join(",");
        let total_out_toks = comp_toks.saturating_add(swarm_worker_tokens);
        let resp = format!(
            "{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model}\",\"content\":[{content_json}],\"stop_reason\":\"{stop_reason}\",\"stop_sequence\":{stop_seq_json},\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_toks},\"output_tokens\":{total_out_toks}}}}}"
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

fn append_responses_input_messages(
    input_val: &JsonVal,
    has_vision: bool,
    messages: &mut Vec<ChatMessage>,
) -> Result<(), String> {
    let mut img_budget = ImageBudget::new();
    if let Some(arr) = input_val.as_arr() {
        if arr.is_empty() {
            return Ok(());
        }
        let is_structured_array = arr.iter().any(|it| {
            it.get("role").is_some()
                || matches!(
                    it.get("type").and_then(|v| v.as_str()),
                    Some("function_call_output" | "function_call" | "message" | "reasoning")
                )
        });
        if is_structured_array {
            let mut pending_reasoning: Option<String> = None;
            for item in arr {
                let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if itype == "reasoning" {
                    // Preserve Responses API `reasoning` items on the upcoming assistant turn
                    // instead of letting them fall through as bogus `role: "user"` messages
                    // (which corrupt multi-turn templates and blind CrossTurnLoopGuard on replay!).
                    let rtxt = extract_content_text(item.get("content"));
                    let rtxt = if !rtxt.is_empty() {
                        rtxt
                    } else {
                        extract_content_text(item.get("summary"))
                    };
                    if !rtxt.is_empty() {
                        match pending_reasoning {
                            Some(ref mut prev) => {
                                prev.push('\n');
                                prev.push_str(&rtxt);
                            }
                            None => pending_reasoning = Some(rtxt),
                        }
                    }
                    continue;
                } else if itype == "function_call_output" {
                    pending_reasoning = None;
                    let call_id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let (out_txt, out_imgs) = match item.get("output") {
                        Some(JsonVal::Str(s)) => (s.clone(), Vec::new()),
                        Some(other) => {
                            let (txt, imgs) = extract_multimodal_content_budget(Some(other), has_vision, &mut img_budget)?;
                            if !txt.is_empty() || !imgs.is_empty() {
                                (txt, imgs)
                            } else {
                                (other.to_json_string(), Vec::new())
                            }
                        }
                        None => (String::new(), Vec::new()),
                    };
                    let mut m = if out_imgs.is_empty() {
                        ChatMessage::text("tool", out_txt)
                    } else {
                        ChatMessage::multimodal("tool", out_txt, out_imgs)
                    };
                    if !call_id.is_empty() {
                        m.tool_call_id = Some(call_id);
                    }
                    messages.push(m);
                } else if itype == "function_call" {
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = match item.get("arguments") {
                        Some(JsonVal::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    if !name.is_empty() {
                        let pc = ParsedToolCall {
                            name,
                            arguments_json: args,
                        };
                        let dsml = format_dsml_parsed_calls(&[pc]);
                        if !dsml.is_empty() {
                            // Merge consecutive `function_call` items (and attach to a preceding assistant
                            // message turn!) inside ONE `<｜DSML｜ calls>` container for exact template fidelity.
                            if let Some(prev) = messages.last_mut().filter(|m| m.role == "assistant") {
                                if let Some(rc) = pending_reasoning.take() {
                                    match prev.reasoning_content {
                                        Some(ref mut existing) => {
                                            existing.push('\n');
                                            existing.push_str(&rc);
                                        }
                                        None => prev.reasoning_content = Some(rc),
                                    }
                                }
                                prev.dsml_calls = Some(match prev.dsml_calls.take() {
                                    Some(existing) => merge_dsml_calls(&existing, &dsml),
                                    None => dsml,
                                });
                                if !call_id.is_empty() {
                                    prev.tool_call_ids.push(call_id);
                                }
                            } else {
                                let mut m = ChatMessage::text("assistant", "");
                                m.reasoning_content = pending_reasoning.take();
                                m.dsml_calls = Some(dsml);
                                if !call_id.is_empty() {
                                    m.tool_call_ids.push(call_id);
                                }
                                messages.push(m);
                            }
                        }
                    }
                } else {
                    let explicit_role = item.get("role").and_then(|v| v.as_str());
                    let (txt, imgs) = extract_multimodal_content_budget(item.get("content"), has_vision, &mut img_budget)?;
                    // Skip unknown non-role metadata items (e.g. `item_reference`) with no content/images.
                    if explicit_role.is_none() && txt.is_empty() && imgs.is_empty() {
                        continue;
                    }
                    let role = explicit_role.unwrap_or("user").to_string();
                    let mut m = ChatMessage::multimodal(role.clone(), txt, imgs);
                    if role == "assistant" {
                        m.reasoning_content = pending_reasoning.take();
                    } else {
                        pending_reasoning = None;
                    }
                    messages.push(m);
                }
            }
        } else {
            let (txt, imgs) = extract_multimodal_content_budget(Some(input_val), has_vision, &mut img_budget)?;
            if !txt.is_empty() || !imgs.is_empty() {
                messages.push(ChatMessage::multimodal("user", txt, imgs));
            }
        }
    } else {
        let (txt, imgs) = extract_multimodal_content_budget(Some(input_val), has_vision, &mut img_budget)?;
        if !txt.is_empty() || !imgs.is_empty() {
            messages.push(ChatMessage::multimodal("user", txt, imgs));
        }
    }
    Ok(())
}

fn handle_responses_api(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"unsupported_modality\"}}",
        );
    }
    let mut messages = Vec::new();
    let should_store = val.get("store").and_then(|v| v.as_bool()).unwrap_or(true);
    if let Some(prev_id) = val.get("previous_response_id").and_then(|v| v.as_str()) {
        if !prev_id.is_empty() {
            let prev_msgs = state
                .response_store
                .lock()
                .ok()
                .and_then(|mut s| s.get_messages(prev_id));
            if let Some(pm) = prev_msgs {
                messages.extend(pm);
            } else {
                let err_body = format!(
                    "{{\"error\":{{\"message\":\"Unknown previous_response_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"previous_response_id\",\"code\":\"response_not_found\"}}}}",
                    json_escape(prev_id)
                );
                return send_http(stream, "404 Not Found", "application/json", &err_body);
            }
        }
    }
    if let Some(inst) = val.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
                sys.content = inst.to_string();
            } else {
                messages.insert(0, ChatMessage::text("system", inst));
            }
        }
    }
    if let Some(inp) = val.get("input") {
        if let Err(e) = append_responses_input_messages(inp, state.has_vision, &mut messages) {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"invalid_input\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    }
    if !messages.iter().any(|m| m.role != "system") {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"input must be non-empty\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"empty_input\"}}",
        );
    }
    if let Err((param, msg)) = validate_sampling_request(&val, false) {
        let code = validation_error_code(param, msg);
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"{code}\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let clean_messages = if should_store { Some(messages.clone()) } else { None };
    let (mut has_tools, valid_tool_names, swarm_slash_early) = match configure_tools_unless_swarm(&val, &mut messages) {
        Ok(triple) => triple,
        Err(reason) => {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"invalid_parameter\"}}}}",
                json_escape(&reason)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mut params, effort_str) = extract_sampling(&val, state, false);
    params.has_tools = has_tools;
    // Support OpenAI Responses native `text.format` AND `response_format` (`json_object` / `json_schema`)!
    // (Directive/schema resolution shared with the chat endpoint via
    // `resolve_format_directive`.)
    match resolve_format_directive(&val, true) {
        FormatDirective::NotSet => {}
        FormatDirective::GenericJson(rf) => {
            params.json_strict = true;
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
        FormatDirective::JsonSchema { rf, schema } => {
            params.json_strict = true;
            match schema {
                Some(sv) => {
                    // Fail-closed here too (issue #19): this responses-path
                    // call site used the silent from_json_val fallback;
                    // same strict validation + 400 as the chat path above.
                    match crate::grammar::JsonSchemaSpec::validate_strict(sv) {
                        Ok(compiled) => params.json_schema = Some(Arc::new(compiled)),
                        Err(reason) => {
                            let param = responses_json_schema_error_param(&val);
                            let err_body = format!(
                                "{{\"error\":{{\"message\":\"Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.\",\"type\":\"invalid_request_error\",\"param\":\"{}\",\"code\":\"invalid_json_schema\"}}}}",
                                json_escape(&reason),
                                param
                            );
                            return send_http(stream, "400 Bad Request", "application/json", &err_body);
                        }
                    }
                }
                None => {
                    // Fail-closed (issue #19 / PR #54): `json_schema` without any schema object
                    // cannot enforce any schema; align `error.param` with the caller's field.
                    let param = responses_json_schema_error_param(&val);
                    let err_body = format!(
                        "{{\"error\":{{\"message\":\"Missing json_schema: format type 'json_schema' requires a schema object; rejecting rather than silently degrading to the generic JSON grammar.\",\"type\":\"invalid_request_error\",\"param\":\"{}\",\"code\":\"invalid_json_schema\"}}}}",
                        param
                    );
                    return send_http(stream, "400 Bad Request", "application/json", &err_body);
                }
            }
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
    }
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    apply_cross_turn_tool_loop_guard(&mut messages, &mut has_tools, &mut params, &state.sched.metrics);
    let resp_id = next_unique_id("resp_wenfeng");
    let item_id = next_unique_id("msg_resp");
    let call_prefix = next_unique_id("fc_wenfeng");
    let model = json_escape(&resolved_model);
    let resp_state_toks = if let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) {
        if let Some(st_toks) = state.sched.get_state_tokens(sid) {
            Some(st_toks)
        } else {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"Unknown state_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"state_id\",\"code\":\"state_not_found\"}}}}",
                json_escape(sid)
            );
            return send_http(stream, "404 Not Found", "application/json", &err_body);
        }
    } else {
        None
    };
    let mut swarm_worker_tokens: u32 = 0;
    let mut resp_sse_started = false;
    let mut pre_seq_no: usize = 0;
    let mut swarm_reasoning_item_json: Option<String> = None;
    if let Some(swarm_spec) = swarm_slash_early.or_else(|| detect_swarm_slash_request(&messages)) {
        if is_stream {
            // Issue #59 + v1.20.0 strict Responses SSE lifecycle:
            // Emit `response.created` + `output_item.added` (output_index: 0, reasoning) +
            // `reasoning_summary_part.added` BEFORE workers run so TTFB is <25ms and `output_index`
            // never collides with Coordinator's `message` item (which starts at `output_index: 1`).
            if start_sse(stream).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            resp_sse_started = true;
            let swarm_item_id = format!("{item_id}_swarm");
            let created_ev = format!(
                "{{\"type\":\"response.created\",\"sequence_number\":{pre_seq_no},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"{model}\",\"output\":[]}}}}"
            );
            pre_seq_no += 1;
            let add_reason_ev = format!(
                "{{\"type\":\"response.output_item.added\",\"sequence_number\":{pre_seq_no},\"output_index\":0,\"item\":{{\"id\":\"{swarm_item_id}\",\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[]}}}}"
            );
            pre_seq_no += 1;
            let add_part_ev = format!(
                "{{\"type\":\"response.reasoning_summary_part.added\",\"sequence_number\":{pre_seq_no},\"item_id\":\"{swarm_item_id}\",\"output_index\":0,\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"\"}}}}"
            );
            pre_seq_no += 1;
            if write_anthropic_sse(stream, "response.created", &created_ev).is_err()
                || write_anthropic_sse(stream, "response.output_item.added", &add_reason_ev).is_err()
                || write_anthropic_sse(stream, "response.reasoning_summary_part.added", &add_part_ev).is_err()
            {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let stream_ref = std::cell::RefCell::new(&mut *stream);
            let seq_cell = std::cell::Cell::new(pre_seq_no);
            let swarm_io_failed = std::cell::Cell::new(false);
            let wres = match run_swarm_slash_workers(state, plugin, &messages, &swarm_spec, &params, |line| {
                if swarm_io_failed.get() {
                    return;
                }
                for slice in split_utf8_chunks(line, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    let sno = seq_cell.get();
                    seq_cell.set(sno + 1);
                    let prog_ev = format!(
                        "{{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":{sno},\"item_id\":\"{swarm_item_id}\",\"output_index\":0,\"summary_index\":0,\"delta\":\"{}\"}}",
                        json_escape(slice)
                    );
                    if write_anthropic_sse(&mut stream_ref.borrow_mut(), "response.reasoning_summary_text.delta", &prog_ev).is_err() {
                        swarm_io_failed.set(true);
                        break;
                    }
                }
            }) {
                Ok(r) => r,
                Err(e) => {
                    let sno = seq_cell.get();
                    let fail_ev = format!(
                        "{{\"type\":\"response.failed\",\"sequence_number\":{sno},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"failed\",\"error\":{{\"code\":\"swarm_error\",\"message\":\"Swarm dispatch failed: {}\"}},\"model\":\"{model}\",\"output\":[],\"usage\":{{\"input_tokens\":0,\"output_tokens\":0,\"total_tokens\":0}}}}}}",
                        unix_ts(),
                        json_escape(&format!("{e:?}"))
                    );
                    let _ = write_anthropic_sse(stream, "response.failed", &fail_ev);
                    let _ = finish_sse(stream);
                    return Ok(());
                }
            };
            pre_seq_no = seq_cell.get();
            if swarm_io_failed.get() || !peer_socket_alive(stream) {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let escaped_trace = json_escape(&wres.progress_trace);
            let done_txt_ev = format!(
                "{{\"type\":\"response.reasoning_summary_text.done\",\"sequence_number\":{pre_seq_no},\"item_id\":\"{swarm_item_id}\",\"output_index\":0,\"summary_index\":0,\"text\":\"{escaped_trace}\"}}"
            );
            pre_seq_no += 1;
            let done_part_ev = format!(
                "{{\"type\":\"response.reasoning_summary_part.done\",\"sequence_number\":{pre_seq_no},\"item_id\":\"{swarm_item_id}\",\"output_index\":0,\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"{escaped_trace}\"}}}}"
            );
            pre_seq_no += 1;
            let completed_reason_item = format!(
                "{{\"id\":\"{swarm_item_id}\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[{{\"type\":\"summary_text\",\"text\":\"{escaped_trace}\"}}]}}"
            );
            let done_item_ev = format!(
                "{{\"type\":\"response.output_item.done\",\"sequence_number\":{pre_seq_no},\"output_index\":0,\"item\":{completed_reason_item}}}"
            );
            pre_seq_no += 1;
            if write_anthropic_sse(stream, "response.reasoning_summary_text.done", &done_txt_ev).is_err()
                || write_anthropic_sse(stream, "response.reasoning_summary_part.done", &done_part_ev).is_err()
                || write_anthropic_sse(stream, "response.output_item.done", &done_item_ev).is_err()
            {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            swarm_reasoning_item_json = Some(completed_reason_item);
            swarm_worker_tokens = wres.worker_comp_tokens;
            messages = wres.synth_messages;
            params.priority = RequestPriority::Critical;
            params.thinking = false;
            params.has_tools = false;
        } else {
            match run_swarm_slash_workers(state, plugin, &messages, &swarm_spec, &params, |_| {}) {
                Ok(wres) => {
                    swarm_worker_tokens = wres.worker_comp_tokens;
                    messages = wres.synth_messages;
                    params.priority = RequestPriority::Critical;
                    params.thinking = false;
                    params.has_tools = false;
                }
                Err(e) => return send_acquire_error_openai(stream, e),
            }
        }
    }
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    let resp_reserved = resp_state_toks.as_ref().map(|v| v.len()).unwrap_or(0);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        resp_reserved,
    );
    if let Some(ref st_toks) = resp_state_toks {
        prepend_state_tokens_dedup_bos(st_toks, &mut prompt_ids, &mut vision_images);
    }
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);
    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => {
            if resp_sse_started {
                let fail_ev = format!(
                    "{{\"type\":\"response.failed\",\"sequence_number\":{pre_seq_no},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"failed\",\"error\":{{\"code\":\"swarm_error\",\"message\":\"Coordinator slot unavailable: {}\"}},\"model\":\"{model}\",\"output\":[],\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{swarm_worker_tokens},\"total_tokens\":{}}}}}}}",
                    unix_ts(),
                    json_escape(&format!("{e:?}")),
                    prompt_len + swarm_worker_tokens as usize
                );
                let _ = write_anthropic_sse(stream, "response.failed", &fail_ev);
                let _ = finish_sse(stream);
                return Ok(());
            }
            return send_acquire_error_openai(stream, e);
        }
    };
    let cached_toks = lease.prefix_match.matched_tokens;

    if is_stream {
        let seq_no = std::cell::Cell::new(pre_seq_no);
        let next_seq = |s: &std::cell::Cell<usize>| -> usize {
            let cur = s.get();
            s.set(cur + 1);
            cur
        };
        if !resp_sse_started {
            if start_sse(stream).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let created_ev = format!(
                "{{\"type\":\"response.created\",\"sequence_number\":{},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"{model}\",\"output\":[]}}}}",
                next_seq(&seq_no)
            );
            if write_anthropic_sse(stream, "response.created", &created_ev).is_err() {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut think_dec = Utf8StreamDecoder::default();
        let mut think_text = String::new();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut in_think = params.thinking;
        let mut full_text = String::new();
        let mut tool_parser = if has_tools {
            StreamToolParser::new_live_streaming(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut emitted_calls: Vec<(usize, usize, ParsedToolCall)> = Vec::new(); // (out_idx, cid, call)
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);
        let reason_item_id = format!("{item_id}_rs");
        let mut reason_output_idx: Option<usize> = None;
        let mut reason_closed = false;
        let mut msg_output_idx: Option<usize> = None;
        let mut live_resp_tool: Option<(usize, usize)> = None; // (out_idx, cid)
        let mut next_output_idx: usize = if swarm_reasoning_item_json.is_some() { 1 } else { 0 };

        let emit_resp_reasoning = |s_ref: &mut TcpStream,
                                   delta: &str,
                                   r_oidx: &mut Option<usize>,
                                   next_oidx: &mut usize,
                                   seq_ref: &std::cell::Cell<usize>,
                                   t_acc: &mut String|
         -> bool {
            if delta.is_empty() {
                return true;
            }
            let ridx = match *r_oidx {
                Some(i) => i,
                None => {
                    let i = *next_oidx;
                    *next_oidx += 1;
                    *r_oidx = Some(i);
                    let s_ra = next_seq(seq_ref);
                    let r_added = format!(
                        "{{\"type\":\"response.output_item.added\",\"sequence_number\":{s_ra},\"output_index\":{i},\"item\":{{\"id\":\"{reason_item_id}\",\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[],\"content\":[]}}}}"
                    );
                    if write_anthropic_sse(s_ref, "response.output_item.added", &r_added).is_err() {
                        return false;
                    }
                    i
                }
            };
            t_acc.push_str(delta);
            for slice in split_utf8_chunks(delta, SSE_TOOL_ARGS_CHUNK_BYTES) {
                let s_rd = next_seq(seq_ref);
                let d_ev = format!(
                    "{{\"type\":\"response.reasoning_text.delta\",\"sequence_number\":{s_rd},\"item_id\":\"{reason_item_id}\",\"output_index\":{ridx},\"content_index\":0,\"delta\":\"{}\"}}",
                    json_escape(slice)
                );
                if write_anthropic_sse(s_ref, "response.reasoning_text.delta", &d_ev).is_err() {
                    return false;
                }
            }
            true
        };

        let close_resp_reasoning = |s_ref: &mut TcpStream,
                                    r_oidx: Option<usize>,
                                    r_closed: &mut bool,
                                    seq_ref: &std::cell::Cell<usize>,
                                    t_acc: &str|
         -> bool {
            let Some(ridx) = r_oidx else { return true; };
            if *r_closed {
                return true;
            }
            *r_closed = true;
            let esc = json_escape(t_acc);
            let s_rdn = next_seq(seq_ref);
            let r_txt_done = format!(
                "{{\"type\":\"response.reasoning_text.done\",\"sequence_number\":{s_rdn},\"item_id\":\"{reason_item_id}\",\"output_index\":{ridx},\"content_index\":0,\"text\":\"{esc}\"}}"
            );
            let s_idn = next_seq(seq_ref);
            let r_item_done = format!(
                "{{\"type\":\"response.output_item.done\",\"sequence_number\":{s_idn},\"output_index\":{ridx},\"item\":{{\"id\":\"{reason_item_id}\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[],\"content\":[{{\"type\":\"reasoning_text\",\"text\":\"{esc}\"}}]}}}}"
            );
            write_anthropic_sse(s_ref, "response.reasoning_text.done", &r_txt_done).is_ok()
                && write_anthropic_sse(s_ref, "response.output_item.done", &r_item_done).is_ok()
        };

        let emit_resp_live = |s_ref: &mut TcpStream,
                              events: Vec<LiveToolEvent>,
                              next_cid: &mut usize,
                              next_oidx: &mut usize,
                              seq_ref: &std::cell::Cell<usize>,
                              live_tool: &mut Option<(usize, usize)>,
                              emitted: &mut Vec<(usize, usize, ParsedToolCall)>|
         -> bool {
            for ev in events {
                match ev {
                    LiveToolEvent::Start { name } => {
                        let cid = *next_cid;
                        *next_cid += 1;
                        let out_idx = *next_oidx;
                        *next_oidx += 1;
                        let s_add = next_seq(seq_ref);
                        let added_ev = format!(
                            "{{\"type\":\"response.output_item.added\",\"sequence_number\":{s_add},\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"\",\"status\":\"in_progress\"}}}}",
                            json_escape(&name)
                        );
                        if write_anthropic_sse(s_ref, "response.output_item.added", &added_ev).is_err() {
                            return false;
                        }
                        *live_tool = Some((out_idx, cid));
                    }
                    LiveToolEvent::ArgsDelta(delta) => {
                        if let Some((out_idx, cid)) = *live_tool {
                            for slice in split_utf8_chunks(&delta, SSE_TOOL_ARGS_CHUNK_BYTES) {
                                let s_del = next_seq(seq_ref);
                                let delta_ev = format!(
                                    "{{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":{s_del},\"item_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"delta\":\"{}\"}}",
                                    json_escape(slice)
                                );
                                if write_anthropic_sse(s_ref, "response.function_call_arguments.delta", &delta_ev).is_err() {
                                    return false;
                                }
                            }
                        }
                    }
                    LiveToolEvent::End(c) => {
                        if let Some((out_idx, cid)) = live_tool.take() {
                            remember_tool_call_key_order(&format!("{call_prefix}_{cid}"), &c.arguments_json);
                            let s_fc = next_seq(seq_ref);
                            let fc_ev = format!(
                                "{{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":{s_fc},\"item_id\":\"{call_prefix}_{cid}\",\"call_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"name\":\"{}\",\"arguments\":\"{}\"}}",
                                json_escape(&c.name), json_escape(&c.arguments_json)
                            );
                            let s_dn = next_seq(seq_ref);
                            let done_ev = format!(
                                "{{\"type\":\"response.output_item.done\",\"sequence_number\":{s_dn},\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}}}",
                                json_escape(&c.name), json_escape(&c.arguments_json)
                            );
                            if write_anthropic_sse(s_ref, "response.function_call_arguments.done", &fc_ev).is_err()
                                || write_anthropic_sse(s_ref, "response.output_item.done", &done_ev).is_err()
                            {
                                return false;
                            }
                            emitted.push((out_idx, cid, c));
                        }
                    }
                }
            }
            true
        };

        let emit_resp_calls = |s_ref: &mut TcpStream,
                               calls: Vec<ParsedToolCall>,
                               next_cid: &mut usize,
                               next_oidx: &mut usize,
                               seq_ref: &std::cell::Cell<usize>,
                               emitted: &mut Vec<(usize, usize, ParsedToolCall)>|
         -> bool {
            for c in calls {
                let cid = *next_cid;
                *next_cid += 1;
                let out_idx = *next_oidx;
                *next_oidx += 1;
                let s_add = next_seq(seq_ref);
                let added_ev = format!(
                    "{{\"type\":\"response.output_item.added\",\"sequence_number\":{s_add},\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"\",\"status\":\"in_progress\"}}}}",
                    json_escape(&c.name)
                );
                if write_anthropic_sse(s_ref, "response.output_item.added", &added_ev).is_err() {
                    return false;
                }
                for slice in split_utf8_chunks(&c.arguments_json, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    let s_del = next_seq(seq_ref);
                    let delta_ev = format!(
                        "{{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":{s_del},\"item_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"delta\":\"{}\"}}",
                        json_escape(slice)
                    );
                    if write_anthropic_sse(s_ref, "response.function_call_arguments.delta", &delta_ev).is_err() {
                        return false;
                    }
                }
                let s_fc = next_seq(seq_ref);
                let fc_ev = format!(
                    "{{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":{s_fc},\"item_id\":\"{call_prefix}_{cid}\",\"call_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"name\":\"{}\",\"arguments\":\"{}\"}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                );
                let s_dn = next_seq(seq_ref);
                let done_ev = format!(
                    "{{\"type\":\"response.output_item.done\",\"sequence_number\":{s_dn},\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                );
                if write_anthropic_sse(s_ref, "response.function_call_arguments.done", &fc_ev).is_err()
                    || write_anthropic_sse(s_ref, "response.output_item.done", &done_ev).is_err()
                {
                    return false;
                }
                emitted.push((out_idx, cid, c));
            }
            true
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            &valid_tool_names,
            |tok| {
                if tok == TOKEN_THINK_END {
                    if !in_think {
                        return true;
                    }
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    let mut combined = t_emit;
                    combined.push_str(&tool_parser.flush_reasoning_boundary());
                    if !combined.is_empty()
                        && !emit_resp_reasoning(
                            &mut stream_cell.borrow_mut(),
                            &combined,
                            &mut reason_output_idx,
                            &mut next_output_idx,
                            &seq_no,
                            &mut think_text,
                        )
                    {
                        io_failed.set(true);
                        return false;
                    }
                    if !close_resp_reasoning(
                        &mut stream_cell.borrow_mut(),
                        reason_output_idx,
                        &mut reason_closed,
                        &seq_no,
                        &think_text,
                    ) {
                        io_failed.set(true);
                        return false;
                    }
                    if !calls.is_empty()
                        && !emit_resp_calls(
                            &mut stream_cell.borrow_mut(),
                            calls,
                            &mut tool_parser.next_call_idx,
                            &mut next_output_idx,
                            &seq_no,
                            &mut emitted_calls,
                        )
                    {
                        io_failed.set(true);
                        return false;
                    }
                    in_think = false;
                    return true;
                }
                if tok == tokenizer::TOK_THINK_START && !in_think {
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes_slice(tok);
                if in_think {
                    let piece = think_dec.push_bytes(raw_b);
                    if !piece.is_empty() {
                        let (t_emit, calls) = tool_parser.push_reasoning(&piece);
                        if !t_emit.is_empty()
                            && !emit_resp_reasoning(
                                &mut stream_cell.borrow_mut(),
                                &t_emit,
                                &mut reason_output_idx,
                                &mut next_output_idx,
                                &seq_no,
                                &mut think_text,
                            )
                        {
                            io_failed.set(true);
                            return false;
                        }
                        if !calls.is_empty()
                            && !emit_resp_calls(
                                &mut stream_cell.borrow_mut(),
                                calls,
                                &mut tool_parser.next_call_idx,
                                &mut next_output_idx,
                                &seq_no,
                                &mut emitted_calls,
                            )
                        {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    return true;
                }
                let piece = ans_dec.push_bytes(raw_b);
                if piece.is_empty() { return true; }
                let (emit, stopped) = stop_flt.push(&piece);
                if stopped { hit_stop = true; }
                let (prose, calls) = tool_parser.push_content(&emit);
                let live_ev = tool_parser.take_live_tool_events();
                let (closing_live, remaining_live) = if live_resp_tool.is_some() {
                    split_closing_live_events(live_ev)
                } else {
                    (Vec::new(), live_ev)
                };
                if !closing_live.is_empty()
                    && !emit_resp_live(
                        &mut stream_cell.borrow_mut(),
                        closing_live,
                        &mut tool_parser.next_call_idx,
                        &mut next_output_idx,
                        &seq_no,
                        &mut live_resp_tool,
                        &mut emitted_calls,
                    )
                {
                    io_failed.set(true);
                    return false;
                }
                if !prose.is_empty() {
                    let midx = match msg_output_idx {
                        Some(i) => i,
                        None => {
                            let i = next_output_idx;
                            next_output_idx += 1;
                            msg_output_idx = Some(i);
                            let s_ma = next_seq(&seq_no);
                            let m_added = format!(
                                "{{\"type\":\"response.output_item.added\",\"sequence_number\":{s_ma},\"output_index\":{i},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}"
                            );
                            if write_anthropic_sse(&mut stream_cell.borrow_mut(), "response.output_item.added", &m_added).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                            i
                        }
                    };
                    full_text.push_str(&prose);
                    for slice in split_utf8_chunks(&prose, SSE_TOOL_ARGS_CHUNK_BYTES) {
                        let s_td = next_seq(&seq_no);
                        let d_ev = format!(
                            "{{\"type\":\"response.output_text.delta\",\"sequence_number\":{s_td},\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"delta\":\"{}\"}}",
                            json_escape(slice)
                        );
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "response.output_text.delta", &d_ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                    }
                }
                if !remaining_live.is_empty()
                    && !emit_resp_live(
                        &mut stream_cell.borrow_mut(),
                        remaining_live,
                        &mut tool_parser.next_call_idx,
                        &mut next_output_idx,
                        &seq_no,
                        &mut live_resp_tool,
                        &mut emitted_calls,
                    )
                {
                    io_failed.set(true);
                    return false;
                }
                if !calls.is_empty()
                    && !emit_resp_calls(
                        &mut stream_cell.borrow_mut(),
                        calls,
                        &mut tool_parser.next_call_idx,
                        &mut next_output_idx,
                        &seq_no,
                        &mut emitted_calls,
                    )
                {
                    io_failed.set(true);
                    return false;
                }
                !stopped
            },
            || {
                if write_sse_keepalive_responses(&mut stream_cell.borrow_mut(), &resp_id, &model, &seq_no).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
            if aborted && !hit_stop && !io_failed.get() {
                let (code, msg) = abort_error_info(gpu_err);
                let _ = write_anthropic_sse(
                    stream,
                    "error",
                    &format!("{{\"type\":\"error\",\"code\":\"{code}\",\"message\":\"{msg}\"}}"),
                );
                let _ = finish_sse(stream);
            }
            if !gpu_err {
                state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let mut wire_ok = true;
        let ensure_msg_idx = |msg_idx: &mut Option<usize>, next_idx: &mut usize, seq_ref: &std::cell::Cell<usize>, s: &mut TcpStream, ok: &mut bool| -> usize {
            if let Some(i) = *msg_idx {
                return i;
            }
            let i = *next_idx;
            *next_idx += 1;
            *msg_idx = Some(i);
            let s_ma = next_seq(seq_ref);
            let m_added = format!(
                "{{\"type\":\"response.output_item.added\",\"sequence_number\":{s_ma},\"output_index\":{i},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}"
            );
            if *ok && write_anthropic_sse(s, "response.output_item.added", &m_added).is_err() {
                *ok = false;
            }
            i
        };
        if in_think {
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            let raw_t = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_t);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            let rem_think = format!("{t1}{t2}");
            if wire_ok && !rem_think.is_empty() {
                wire_ok = emit_resp_reasoning(stream, &rem_think, &mut reason_output_idx, &mut next_output_idx, &seq_no, &mut think_text);
            }
            if wire_ok {
                wire_ok = close_resp_reasoning(stream, reason_output_idx, &mut reason_closed, &seq_no, &think_text);
            }
            let mut all_c = c1;
            all_c.extend(c2);
            if wire_ok && !all_c.is_empty() {
                wire_ok = emit_resp_calls(stream, all_c, &mut tool_parser.next_call_idx, &mut next_output_idx, &seq_no, &mut emitted_calls);
            }
        } else {
            let mut tail = String::new();
            let dec_tail = ans_dec.finish();
            if !dec_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&dec_tail);
                if st1 { hit_stop = true; }
                tail.push_str(&e1);
            }
            let hit_length = !hit_stop && comp_toks >= params.max_tokens;
            tail.push_str(&stop_flt.finish());
            let (p1, c1) = tool_parser.push_content(&tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let l_rem = tool_parser.take_live_tool_events();
            let (closing_rem, remaining_rem) = if live_resp_tool.is_some() {
                split_closing_live_events(l_rem)
            } else {
                (Vec::new(), l_rem)
            };
            if wire_ok && !closing_rem.is_empty() {
                wire_ok = emit_resp_live(stream, closing_rem, &mut tool_parser.next_call_idx, &mut next_output_idx, &seq_no, &mut live_resp_tool, &mut emitted_calls);
            }
            let rem = format!("{p1}{p2}");
            if wire_ok && !rem.is_empty() {
                let midx = ensure_msg_idx(&mut msg_output_idx, &mut next_output_idx, &seq_no, stream, &mut wire_ok);
                full_text.push_str(&rem);
                for slice in split_utf8_chunks(&rem, SSE_TOOL_ARGS_CHUNK_BYTES) {
                    if !wire_ok { break; }
                    let s_td = next_seq(&seq_no);
                    let d_ev = format!(
                        "{{\"type\":\"response.output_text.delta\",\"sequence_number\":{s_td},\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"delta\":\"{}\"}}",
                        json_escape(slice)
                    );
                    if write_anthropic_sse(stream, "response.output_text.delta", &d_ev).is_err() {
                        wire_ok = false;
                        break;
                    }
                }
            }
            if wire_ok && !remaining_rem.is_empty() {
                wire_ok = emit_resp_live(stream, remaining_rem, &mut tool_parser.next_call_idx, &mut next_output_idx, &seq_no, &mut live_resp_tool, &mut emitted_calls);
            }
            let mut all_c = c1;
            all_c.extend(c2);
            if wire_ok && !all_c.is_empty() {
                wire_ok = emit_resp_calls(stream, all_c, &mut tool_parser.next_call_idx, &mut next_output_idx, &seq_no, &mut emitted_calls);
            }
        }
        // Explicit tool-parse failure: standard `response.failed` event (same
        // family as the existing `response.incomplete`), then clean close.
        if let Some(f) = tool_parser.take_parse_error() {
            state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[WenFeng] req={resp_id} tool-parse failure: {}", tool_parse_error_message(&f));
            let s_f = next_seq(&seq_no);
            let fail_out_toks = comp_toks.saturating_add(swarm_worker_tokens);
            let fail_ev = format!(
                "{{\"type\":\"response.failed\",\"sequence_number\":{s_f},\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"failed\",\"error\":{{\"code\":\"{}\",\"message\":\"{}\"}},\"model\":\"{model}\",\"output\":[],\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{fail_out_toks},\"total_tokens\":{}}}}}}}",
                unix_ts(), TOOL_PARSE_ERROR_CODE, json_escape(&tool_parse_error_message(&f)), prompt_len + fail_out_toks as usize
            );
            if wire_ok && write_anthropic_sse(stream, "response.failed", &fail_ev).is_ok() {
                let _ = finish_sse(stream);
            }
            state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        if wire_ok && (msg_output_idx.is_some() || emitted_calls.is_empty()) {
            let midx = ensure_msg_idx(&mut msg_output_idx, &mut next_output_idx, &seq_no, stream, &mut wire_ok);
            let s_tdn = next_seq(&seq_no);
            let done_txt = format!(
                "{{\"type\":\"response.output_text.done\",\"sequence_number\":{s_tdn},\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"text\":\"{}\"}}",
                json_escape(&full_text)
            );
            let s_mdn = next_seq(&seq_no);
            let m_done = format!(
                "{{\"type\":\"response.output_item.done\",\"sequence_number\":{s_mdn},\"output_index\":{midx},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}}}",
                json_escape(&full_text)
            );
            if wire_ok && write_anthropic_sse(stream, "response.output_text.done", &done_txt).is_err() {
                wire_ok = false;
            }
            if wire_ok && write_anthropic_sse(stream, "response.output_item.done", &m_done).is_err() {
                wire_ok = false;
            }
        }
        // Build `output` array in exact streamed `output_index` order!
        let mut ordered_items: Vec<(usize, String)> = Vec::new();
        if let Some(reason_json) = swarm_reasoning_item_json {
            ordered_items.push((0, reason_json));
        }
        if let Some(ridx) = reason_output_idx {
            ordered_items.push((
                ridx,
                format!(
                    "{{\"id\":\"{reason_item_id}\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[],\"content\":[{{\"type\":\"reasoning_text\",\"text\":\"{}\"}}]}}",
                    json_escape(&think_text)
                ),
            ));
        }
        if let Some(midx) = msg_output_idx {
            ordered_items.push((
                midx,
                format!(
                    "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
                    json_escape(&full_text)
                ),
            ));
        }
        for (out_idx, cid, c) in &emitted_calls {
            ordered_items.push((
                *out_idx,
                format!(
                    "{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                ),
            ));
        }
        ordered_items.sort_by_key(|(oidx, _)| *oidx);
        let out_items: Vec<String> = ordered_items.into_iter().map(|(_, s)| s).collect();
        let (status_str, incomplete_details) =
            if !hit_stop && comp_toks >= params.max_tokens {
                ("incomplete", "{\"reason\":\"max_output_tokens\"}")
            } else {
                ("completed", "null")
            };
        let stream_out_toks = comp_toks.saturating_add(swarm_worker_tokens);
        let now_ts = unix_ts();
        let out_joined = out_items.join(",");
        let total_toks = prompt_len + stream_out_toks as usize;
        // Omit redundant `output_text` duplication on the streamed `response.completed` SSE line
        // (the full message text is already inside `output[i].content[0].text` per OpenAI wire spec),
        // halving worst-case SSE line length for large outputs so 64 KiB line scanners never truncate!
        let stream_resp_json = format!(
            "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{now_ts},\"status\":\"{status_str}\",\"incomplete_details\":{incomplete_details},\"model\":\"{model}\",\"output\":[{out_joined}],\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{stream_out_toks},\"total_tokens\":{total_toks},\"input_tokens_details\":{{\"cached_tokens\":{cached_toks}}}}}}}"
        );
        if let Some(mut stored_msgs) = clean_messages {
            let stored_resp_json = format!(
                "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{now_ts},\"status\":\"{status_str}\",\"incomplete_details\":{incomplete_details},\"model\":\"{model}\",\"output\":[{out_joined}],\"output_text\":\"{}\",\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{stream_out_toks},\"total_tokens\":{total_toks},\"input_tokens_details\":{{\"cached_tokens\":{cached_toks}}}}}}}",
                json_escape(&full_text)
            );
            let mut asst = ChatMessage::text("assistant", &full_text);
            if !think_text.is_empty() {
                asst.reasoning_content = Some(think_text);
            }
            if !emitted_calls.is_empty() {
                let calls_only: Vec<ParsedToolCall> = emitted_calls.iter().map(|(_, _, c)| c.clone()).collect();
                let dsml = format_dsml_parsed_calls(&calls_only);
                if !dsml.is_empty() {
                    asst.dsml_calls = Some(dsml);
                    asst.tool_call_ids = emitted_calls.iter().map(|(_, cid, _)| format!("{call_prefix}_{cid}")).collect();
                }
            }
            stored_msgs.push(asst);
            if let Ok(mut st) = state.response_store.lock() {
                st.insert(resp_id.clone(), stored_resp_json, stored_msgs);
            }
        }
        let done_ev_name = if status_str == "incomplete" { "response.incomplete" } else { "response.completed" };
        let s_cmp = next_seq(&seq_no);
        let comp_ev = format!("{{\"type\":\"{done_ev_name}\",\"sequence_number\":{s_cmp},\"response\":{stream_resp_json}}}");
        if wire_ok && write_anthropic_sse(stream, done_ev_name, &comp_ev).is_ok() {
            let _ = finish_sse(stream);
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }

    let mut think_text = String::new();
    let mut out_text = String::new();
    let mut think_dec = Utf8StreamDecoder::default();
    let mut ans_dec = Utf8StreamDecoder::default();
    let mut stop_flt = StopFilter::new(&params.stop);
    let mut hit_stop = false;
    let mut in_think = params.thinking;
    let (comp_toks, aborted) = run_generation(
        stream,
        state,
        lease,
        prompt_ids,
        vision_images,
        &params,
        sys_prefix_split_pos,
        false,
        &valid_tool_names,
        |tok| {
            if tok == TOKEN_THINK_END {
                if in_think {
                    think_text.push_str(&think_dec.finish());
                    in_think = false;
                }
                return true;
            }
            if tok == tokenizer::TOK_THINK_START && !in_think {
                return true;
            }
            let raw_b = state.tok.decode_token_bytes_slice(tok);
            if in_think {
                think_text.push_str(&think_dec.push_bytes(raw_b));
            } else {
                let piece = ans_dec.push_bytes(raw_b);
                if !piece.is_empty() {
                    let (e, st) = stop_flt.push(&piece);
                    out_text.push_str(&e);
                    if st { hit_stop = true; return false; }
                }
            }
            true
        },
    );
    if aborted && !hit_stop {
        let gpu_err = LAST_GEN_GPU_ERROR.with(|c| c.get());
        if !gpu_err {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
        }
        let (code, msg) = abort_error_info(gpu_err);
        return send_structured_error(stream, "500 Internal Server Error", "server_error", "", code, msg);
    }
    think_text.push_str(&think_dec.finish());
    let dec_tail = ans_dec.finish();
    if !dec_tail.is_empty() && !hit_stop {
        let (e1, st1) = stop_flt.push(&dec_tail);
        if st1 { hit_stop = true; }
        out_text.push_str(&e1);
    }
    out_text.push_str(&stop_flt.finish());
    let cleaned_resp_out = strip_leading_dsml_closing_wrappers(&out_text).to_string();
    if cleaned_resp_out.len() != out_text.len() {
        out_text = cleaned_resp_out;
    }
    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
    let mut out_items = Vec::new();
    let mut stored_calls: Vec<ParsedToolCall> = Vec::new();
    let final_txt;
    if has_tools {
        // Reasoning (think) region is strictly strip-only: never extract tool calls from <think>.
        if !think_text.is_empty() {
            think_text = strip_reasoning_tool_blocks(&think_text);
        }
        let hit_length = !hit_stop && comp_toks >= params.max_tokens;
        let mut tool_parse_failure: Option<ToolParseFailure> = None;
        match parse_model_tool_calls_ex(&out_text, &valid_tool_names) {
            ToolParseOutcome::Parsed { output: parsed } => {
                final_txt = parsed
                    .residual_content
                    .as_deref()
                    .map(strip_leading_dsml_closing_wrappers)
                    .unwrap_or("")
                    .to_string();
                stored_calls.extend(parsed.calls);
            }
            ToolParseOutcome::Failed { failure } => {
                if hit_length {
                    final_txt = strip_dsml_tool_blocks_for_hit_length(&out_text);
                } else {
                    tool_parse_failure = Some(failure);
                    final_txt = String::new();
                }
            }
            ToolParseOutcome::None => {
                final_txt = if hit_length {
                    strip_dsml_tool_blocks_for_hit_length(&out_text)
                } else {
                    strip_dsml_tool_blocks(&out_text)
                };
            }
        }
        if let Some(f) = tool_parse_failure {
            state.sched.metrics.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[WenFeng] tool-parse failure: {}", tool_parse_error_message(&f));
            return send_http_no_retry(
                stream,
                "500 Internal Server Error",
                "application/json",
                &responses_tool_error_body(&f),
            );
        }
        if !final_txt.is_empty() || stored_calls.is_empty() {
            out_items.push(format!(
                "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
                json_escape(&final_txt)
            ));
        }
        for (idx, c) in stored_calls.iter().enumerate() {
            out_items.push(format!(
                "{{\"id\":\"{call_prefix}_{idx}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{idx}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}",
                json_escape(&c.name), json_escape(&c.arguments_json)
            ));
        }
    } else {
        think_text = strip_reasoning_tool_blocks(&think_text);
        final_txt = strip_dsml_no_tools_content(&out_text);
        out_items.push(format!(
            "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
            json_escape(&final_txt)
        ));
    }
    if !think_text.is_empty() {
        out_items.insert(
            0,
            format!(
                "{{\"id\":\"{item_id}_rs\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[],\"content\":[{{\"type\":\"reasoning_text\",\"text\":\"{}\"}}]}}",
                json_escape(&think_text)
            ),
        );
    }
    let (status_str, incomplete_details) =
        if !hit_stop && comp_toks >= params.max_tokens {
            ("incomplete", "{\"reason\":\"max_output_tokens\"}")
        } else {
            ("completed", "null")
        };
    let final_out_toks = comp_toks.saturating_add(swarm_worker_tokens);
    let resp = format!(
        "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"{status_str}\",\"incomplete_details\":{incomplete_details},\"model\":\"{model}\",\"output\":[{}],\"output_text\":\"{}\",\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{final_out_toks},\"total_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{cached_toks}}}}}}}",
        unix_ts(), out_items.join(","), json_escape(&final_txt), prompt_len + final_out_toks as usize
    );
    if let Some(mut stored_msgs) = clean_messages {
        let mut asst = ChatMessage::text("assistant", &final_txt);
        if !think_text.is_empty() {
            asst.reasoning_content = Some(think_text);
        }
        if !stored_calls.is_empty() {
            let dsml = format_dsml_parsed_calls(&stored_calls);
            if !dsml.is_empty() {
                asst.dsml_calls = Some(dsml);
                asst.tool_call_ids = (0..stored_calls.len()).map(|i| format!("{call_prefix}_{i}")).collect();
            }
        }
        stored_msgs.push(asst);
        if let Ok(mut st) = state.response_store.lock() {
            st.insert(resp_id, resp.clone(), stored_msgs);
        }
    }
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_responses_get(stream: &mut TcpStream, state: &AppState, resp_id: &str) -> std::io::Result<()> {
    let found = state.response_store.lock().ok().and_then(|mut s| s.get_json(resp_id));
    if let Some(json) = found {
        send_http(stream, "200 OK", "application/json", &json)
    } else {
        let err = format!(
            "{{\"error\":{{\"message\":\"Response '{}' not found\",\"type\":\"invalid_request_error\",\"code\":\"response_not_found\"}}}}",
            json_escape(resp_id)
        );
        send_http(stream, "404 Not Found", "application/json", &err)
    }
}

fn handle_responses_delete(stream: &mut TcpStream, state: &AppState, resp_id: &str) -> std::io::Result<()> {
    let deleted = state.response_store.lock().ok().map(|mut s| s.delete(resp_id)).unwrap_or(false);
    if deleted {
        let body = format!("{{\"id\":\"{}\",\"object\":\"response\",\"deleted\":true}}", json_escape(resp_id));
        send_http(stream, "200 OK", "application/json", &body)
    } else {
        let err = format!(
            "{{\"error\":{{\"message\":\"Response '{}' not found\",\"type\":\"invalid_request_error\",\"code\":\"response_not_found\"}}}}",
            json_escape(resp_id)
        );
        send_http(stream, "404 Not Found", "application/json", &err)
    }
}

fn handle_anthropic_count_tokens(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"invalid json\"}}",
        );
    };
    if let Err(res) = resolve_model_anthropic(stream, state, &val) {
        return res;
    }
    let mut messages = match parse_anthropic_messages(&val, state.has_vision) {
        Ok(m) => m,
        Err(e) => {
            let err_body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    if !messages.iter().any(|m| m.role != "system") {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages: must be a non-empty array\"}}",
        );
    }
    if let Err((param, msg)) = validate_sampling_request(&val, false) {
        let err_body = format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{param}: {}\"}}}}",
            json_escape(msg)
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let _ = configure_tools_for_request(&val, &mut messages);
    let (params, effort_str) = extract_sampling(&val, state, false);
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    let (prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    let resp = format!("{{\"input_tokens\":{}}}", prompt_ids.len());
    send_http(stream, "200 OK", "application/json", &resp)
}

/// `POST /v1/nll` — Exact 129,280-vocab FP64 LogSumExp NLL / Perplexity verification endpoint.
/// Supports both `decode_ref: true` (pure M=1 sequential native decode gold reference) and
/// `decode_ref: false` (production chunked SP=4/TP=4 prefill) so precision deltas (`ΔNLL`) are 100% auditable!
fn handle_nll(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let prompt_ids: Vec<i32> = if let Some(arr) = val.get("prompt_ids").and_then(|v| v.as_arr()) {
        arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect()
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        state.tok.encode(p, true)
    } else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt", "missing_parameter", "missing prompt or prompt_ids");
    };
    let cont_ids: Vec<i32> = if let Some(arr) = val.get("continuation_ids").and_then(|v| v.as_arr()) {
        arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect()
    } else if let Some(c) = val.get("continuation").and_then(|v| v.as_str()) {
        state.tok.encode(c, false)
    } else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "continuation", "missing_parameter", "missing continuation or continuation_ids");
    };
    if prompt_ids.is_empty() || cont_ids.is_empty() {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt", "invalid_parameter", "prompt and continuation must be non-empty");
    }
    let vocab_limit = state.tok.vocab_size() as i32;
    if prompt_ids.iter().chain(cont_ids.iter()).any(|&id| id < 0 || id >= vocab_limit) {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt_ids", "invalid_parameter", "prompt_ids or continuation_ids contain out-of-range token id");
    }
    let decode_ref = val.get("decode_ref").and_then(|v| v.as_bool()).unwrap_or(false);
    let use_ced = val.get("ced").and_then(|v| v.as_bool()).unwrap_or(true);
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_structured_error(stream, "503 Service Unavailable", "server_error", "", "service_unavailable", "live GPU cluster required");
    };
    let (mut params, _) = extract_sampling(&val, state, false);
    params.max_tokens = (cont_ids.len() + 16) as u32;
    // Use unique non-matching sentinel token ids so acquire_slot_ex allocates 100% private cold KV pages (0 prefix-cache mutation!)
    let mut cold_alloc = vec![-1i32; prompt_ids.len() + cont_ids.len()];
    cold_alloc[0] = -999_999;
    let lease = match state.sched.acquire_slot_ex(&params, &cold_alloc, false) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::EvalNll {
            lease,
            prompt_ids,
            cont_ids,
            decode_ref,
            use_ced,
            reply_tx,
        })
        .is_err()
    {
        return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", "gpu channel closed");
    }
    match reply_rx.recv_timeout(Duration::from_secs(900)) {
        Ok(Ok(r)) => {
            let resp = format!(
                "{{\"prompt_tokens\":{},\"cont_tokens\":{},\"decode_ref\":{},\"ced\":{},\"prefill_ms\":{:.2},\"prefill_tok_s\":{:.1},\"mean_nll\":{:.6},\"ppl\":{:.6},\"first_tok_nll\":{:.6},\"top1_acc\":{:.6},\"first_pred_id\":{},\"first_target_id\":{}}}",
                r.prompt_tokens,
                r.cont_tokens,
                r.decode_ref,
                r.use_ced,
                r.prefill_ms,
                r.prefill_tok_s,
                r.mean_nll,
                r.ppl,
                r.first_tok_nll,
                r.top1_acc,
                r.first_pred_id,
                r.first_target_id
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Ok(Err(e)) => send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", &e),
        Err(_) => send_structured_error(stream, "504 Gateway Timeout", "server_error", "", "timeout", "nll eval timeout"),
    }
}

fn encode_base64_std(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(TBL[((n >> 6) & 63) as usize] as char);
        out.push(TBL[(n & 63) as usize] as char);
        i += 3;
    }
    match data.len() - i {
        1 => {
            let n = (data[i] as u32) << 16;
            out.push(TBL[((n >> 18) & 63) as usize] as char);
            out.push(TBL[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
            out.push(TBL[((n >> 18) & 63) as usize] as char);
            out.push(TBL[((n >> 12) & 63) as usize] as char);
            out.push(TBL[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// `POST /v1/probe/hidden` — Captures exact `[40, 5120]` last-token 4-stream mean residual
/// activations on the unmodified base model for analytical LoRA/GLP subspace baking.
fn handle_probe_hidden(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let (mut params, effort_str) = extract_sampling(&val, state, default_chat_thinking());
    let prompt_ids: Vec<i32> = if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        let mut messages = Vec::with_capacity(arr.len());
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            messages.push(ChatMessage::text(&role, &content));
        }
        if messages.is_empty() {
            return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "messages", "invalid_parameter", "messages must be non-empty");
        }
        apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
        let (ids, _) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
        ids
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        state.tok.encode(p, true)
    } else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "messages", "missing_parameter", "missing messages or prompt");
    };
    if prompt_ids.is_empty() || prompt_ids.len() > 512 {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "prompt", "invalid_parameter", "probe prompt length must be in 1..=512 tokens");
    }
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_structured_error(stream, "503 Service Unavailable", "server_error", "", "service_unavailable", "live GPU cluster required");
    };
    params.max_tokens = 1;
    let mut cold_alloc = vec![-1i32; prompt_ids.len()];
    cold_alloc[0] = -999_998;
    let lease = match state.sched.acquire_slot_ex(&params, &cold_alloc, false) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let plen = prompt_ids.len();
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::ProbeHidden {
            lease,
            prompt_ids,
            reply_tx,
        })
        .is_err()
    {
        return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", "gpu channel closed");
    }
    match reply_rx.recv_timeout(Duration::from_secs(120)) {
        Ok(Ok(vec_f32)) => {
            let mut bytes = Vec::with_capacity(vec_f32.len() * 4);
            for v in &vec_f32 {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let b64 = encode_base64_std(&bytes);
            let resp = format!(
                "{{\"layers\":40,\"hidden_dim\":5120,\"prompt_tokens\":{plen},\"hidden_f32_b64\":\"{b64}\"}}"
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Ok(Err(e)) => send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", &e),
        Err(_) => send_structured_error(stream, "504 Gateway Timeout", "server_error", "", "timeout", "probe_hidden timeout"),
    }
}

/// Maps state-pin admission errors to clean HTTP statuses:
/// malformed requests -> 400, unknown state -> 404, pinned-state budget / handle-cap / KV
/// capacity rejection -> 503 (never 500 or a panic for budget exhaustion).
fn state_pin_http_status(err: &StatePinError) -> &'static str {
    match err {
        StatePinError::InvalidRequest(_) => "400 Bad Request",
        StatePinError::NotFound(_) => "404 Not Found",
        StatePinError::StateExceedsBudget { .. }
        | StatePinError::BudgetExhausted { .. }
        | StatePinError::TooManyHandles { .. }
        | StatePinError::KvPool(_) => "503 Service Unavailable",
    }
}

/// Maps `StatePinError` to `(http_status, error_type, param, code, message)` for the unified
/// OpenAI-style structured error envelope (Issue #79).
fn state_pin_error_envelope(err: &StatePinError) -> (&'static str, &'static str, &'static str, &'static str, String) {
    let status = state_pin_http_status(err);
    match err {
        StatePinError::InvalidRequest(m) => {
            let param = if m.contains("state_id") { "state_id" } else { "messages" };
            (status, "invalid_request_error", param, "invalid_parameter", m.clone())
        }
        StatePinError::NotFound(_) => (
            status,
            "invalid_request_error",
            "state_id",
            "state_not_found",
            err.to_string(),
        ),
        StatePinError::StateExceedsBudget { .. } | StatePinError::BudgetExhausted { .. } => (
            status,
            "server_error",
            "state_id",
            "state_budget_exceeded",
            err.to_string(),
        ),
        StatePinError::TooManyHandles { .. } => (
            status,
            "server_error",
            "state_id",
            "state_handle_limit",
            err.to_string(),
        ),
        StatePinError::KvPool(_) => (
            status,
            "server_error",
            "",
            "kv_pool_unavailable",
            err.to_string(),
        ),
    }
}

fn send_state_pin_error(stream: &mut TcpStream, err: &StatePinError) -> std::io::Result<()> {
    let (status, err_type, param, code, msg) = state_pin_error_envelope(err);
    send_structured_error(stream, status, err_type, param, code, &msg)
}

/// `POST /v1/state/snapshot` — prefills prompt (aligned to 128-tok prefix blocks),
/// commits GPU KV + SWA-128 into `prefix_cache` (`share_to_prefix_cache` dual-write!),
/// pins a resident `state_id`, and optionally persists immediately to 4-node parallel NVMe.
fn handle_state_snapshot(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "",
            "invalid_json",
            "invalid json",
        );
    };
    let t0 = Instant::now();
    let mut messages = Vec::new();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = extract_content_text(m.get("content"));
            messages.push(ChatMessage::text(role, content));
        }
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        messages.push(ChatMessage::text("user", p));
    } else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "messages",
            "missing_parameter",
            "missing messages or prompt",
        );
    }
    let (params, _) = extract_sampling(&val, state, false);
    let (mut prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, false);
    let n_blocks = prompt_ids.len() / PREFIX_BLOCK_TOKENS;
    if n_blocks == 0 {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "messages",
            "invalid_parameter",
            "state snapshot requires at least 128 prompt tokens (1 prefix block)",
        );
    }
    let aligned_len = n_blocks * PREFIX_BLOCK_TOKENS;
    let aligned_tokens = prompt_ids[..aligned_len].to_vec();
    // Fail fast before acquiring a slot / running prefill if this single state can never fit the
    // pinned-state budget (budget rejection -> clean 503, no GPU work or pin leak).
    if let Err(e) = state.sched.precheck_state_pin_budget(aligned_len) {
        return send_state_pin_error(stream, &e);
    }
    // Trim cleanly to `aligned_len + 1` so `prefix_target == aligned_len` with zero wasted tail tokens!
    if prompt_ids.len() > aligned_len {
        prompt_ids.truncate(aligned_len + 1);
    } else {
        prompt_ids.push(tokenizer::TOK_BOS);
    }
    let lease = match state.sched.acquire_slot_ex(&params, &prompt_ids, true) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_structured_error(
            stream,
            "503 Service Unavailable",
            "server_error",
            "",
            "gpu_unavailable",
            "live GPU cluster required",
        );
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    let (out_tx, out_rx) = mpsc::channel();
    let job = GpuJob {
        lease,
        prompt_ids,
        prediction_ids: None,
        vision_images: Vec::new(),
        max_tokens: 0,
        sample_cfg: SlotSampleCfg::default(),
        cancel,
        out_tx,
        json_fsm: None,
        pivot_mask: None,
        prefill_only_state: true,
        plugin: PluginBinding::default(),
        has_tools: false,
        ignore_eos: false,
        sys_prefix_split_pos: 0,
        priority: RequestPriority::Interactive,
        loop_guard: true,
    };
    if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
        return send_structured_error(
            stream,
            "500 Internal Server Error",
            "server_error",
            "",
            "gpu_channel_closed",
            "gpu channel closed",
        );
    }
    let prefix_hashes = match out_rx.recv_timeout(Duration::from_secs(300)) {
        Ok(GpuTokenEvent::StateReady(h)) => h,
        _ => {
            return send_structured_error(
                stream,
                "500 Internal Server Error",
                "server_error",
                "",
                "state_prefill_failed",
                "state snapshot prefill failed",
            );
        }
    };
    let (state_id, n_toks, swa_snap_id) = match state.sched.register_state_from_prefix(prefix_hashes, aligned_tokens) {
        Ok(x) => x,
        Err(e) => return send_state_pin_error(stream, &e),
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut persisted_bytes = 0u64;
    let mut persist_ms = 0.0f64;
    let mut persisted_hmac: Option<String> = None;
    if let Some(pname) = val.get("persist_name").and_then(|v| v.as_str()) {
        let tenant_id = val
            .get("tenant_id")
            .or_else(|| val.get("cache_salt"))
            .or_else(|| val.get("repo_id"))
            .and_then(|v| v.as_str());
        let ts = Instant::now();
        match persist_resident_state_to_nvme(state, &state_id, pname, tenant_id) {
            Ok((b, mac_opt)) => {
                persisted_bytes = b;
                persist_ms = ts.elapsed().as_secs_f64() * 1e3;
                persisted_hmac = mac_opt;
            }
            Err(e) => {
                return send_structured_error(
                    stream,
                    "500 Internal Server Error",
                    "server_error",
                    "persist_name",
                    "state_persist_failed",
                    &e,
                );
            }
        }
    }
    let mac_j = persisted_hmac
        .as_deref()
        .map(|m| format!(",\"tenant_hmac_sha256\":\"{m}\""))
        .unwrap_or_default();
    let resp = format!(
        "{{\"state_id\":\"{}\",\"tokens\":{},\"blocks\":{},\"swa_snap_id\":{},\"shared_to_prefix_cache\":true,\"prefill_ms\":{:.2},\"persisted_bytes\":{},\"persist_ms\":{:.2}{mac_j}}}",
        json_escape(&state_id),
        n_toks,
        n_toks / PREFIX_BLOCK_TOKENS,
        swa_snap_id.unwrap_or(-1),
        prefill_ms,
        persisted_bytes,
        persist_ms
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn dispatch_state_save_command(
    mut export_lease: crate::scheduler::StateExportLease,
    gpu_tx: &std::sync::mpsc::Sender<GpuCommand>,
    snap_name: &str,
    timeout: Duration,
) -> Result<(Vec<i32>, u64), String> {
    let (reply_tx, reply_rx) = mpsc::channel();
    gpu_tx
        .send(GpuCommand::StateSave {
            snap_name: snap_name.to_string(),
            slot: -1,
            snap_id: export_lease.snap_id,
            page_tables: export_lease.page_tables.clone(),
            reply_tx,
        })
        .map_err(|_| "gpu coordinator channel closed".to_string())?;
    let total_bytes = match reply_rx.recv_timeout(timeout) {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            // Keep physical KV pages and swa_snap_id pinned until GPU worker completes StateSave.
            std::thread::spawn(move || {
                // reaper threads must not die silently on panic —
                // a panic here would leak the pinned export lease (KV pages + swa_snap_id) forever.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _pinned_guard = export_lease;
                    let _ = reply_rx.recv();
                }));
            });
            return Err("4-node state save timeout".to_string());
        }
    };
    let tokens = std::mem::take(&mut export_lease.tokens);
    drop(export_lease);
    Ok((tokens, total_bytes))
}

fn state_hmac_secret_key() -> &'static [u8] {
    static KEY: OnceLock<Vec<u8>> = OnceLock::new();
    KEY.get_or_init(|| {
        if let Ok(s) = std::env::var("WENFENG_STATE_HMAC_KEY") {
            if !s.is_empty() {
                return s.into_bytes();
            }
        }
        // Generate an ephemeral CSPRNG 32-byte key from OS entropy (never a hardcoded repo literal!)
        let mut buf = [0u8; 32];
        let mut ok = false;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            use std::io::Read;
            if f.read_exact(&mut buf).is_ok() {
                ok = true;
            }
        }
        if !ok {
            let seed = format!(
                "{}:{}:{}",
                std::process::id(),
                unix_ts(),
                Instant::now().elapsed().as_nanos()
            );
            buf = swarm_ctrl::sha256_bytes(seed.as_bytes());
        }
        eprintln!(
            "[WenFeng Security] WENFENG_STATE_HMAC_KEY unset; using ephemeral process HMAC key (set WENFENG_STATE_HMAC_KEY for cross-restart tenant snapshots)."
        );
        buf.to_vec()
    })
}

fn state_hmac_env_configured() -> bool {
    std::env::var("WENFENG_STATE_HMAC_KEY")
        .ok()
        .map(|s| !s.is_empty())
        .unwrap_or(false)
}

fn compute_state_tenant_hmac(
    snap_name: &str,
    model_name: &str,
    tokens_sha256: &str,
    tenant_id: &str,
) -> (String, String) {
    let tid_sha = sha256_hex(tenant_id.as_bytes());
    let payload = format!("WFST2|{snap_name}|{model_name}|{tokens_sha256}|{tid_sha}");
    let mac = hmac_sha256_hex(state_hmac_secret_key(), payload.as_bytes());
    (tid_sha, mac)
}

fn persist_resident_state_to_nvme(
    state: &AppState,
    state_id: &str,
    snap_name: &str,
    tenant_id: Option<&str>,
) -> Result<(u64, Option<String>), String> {
    validate_snapshot_name(snap_name)?;
    let export_lease = state.sched.get_state_export_lease(state_id)?;
    let Some(ref gpu_tx) = state.gpu_tx else {
        return Err("live GPU cluster required".into());
    };
    let (tokens, total_bytes) =
        dispatch_state_save_command(export_lease, gpu_tx, snap_name, Duration::from_secs(120))?;
    // Write Rank 0 manifest.json + tokens.bin atomically
    let dir = format!("{}/{snap_name}", default_state_snapshot_dir());
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
    let mut tok_bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in &tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let tok_tmp = format!("{dir}/tokens.bin.tmp");
    let tok_final = format!("{dir}/tokens.bin");
    std::fs::write(&tok_tmp, &tok_bytes).map_err(|e| format!("write {tok_tmp}: {e}"))?;
    std::fs::rename(&tok_tmp, &tok_final).map_err(|e| format!("rename {tok_final}: {e}"))?;
    let tokens_sha256 = sha256_hex(&tok_bytes);
    let (tenant_fields, returned_hmac) = if let Some(tid) = tenant_id.filter(|s| !s.is_empty()) {
        let (tid_sha, mac) =
            compute_state_tenant_hmac(snap_name, &state.sched.cfg.model_name, &tokens_sha256, tid);
        (
            format!(",\"tenant_id_sha256\":\"{tid_sha}\",\"tenant_hmac_sha256\":\"{mac}\""),
            Some(mac),
        )
    } else {
        (String::new(), None)
    };
    let manifest = format!(
        "{{\"name\":\"{}\",\"model\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"tokens_sha256\":\"{}\"{},\"created_ts\":{}}}",
        json_escape(snap_name),
        json_escape(&state.sched.cfg.model_name),
        tokens.len(),
        tokens.len() / PREFIX_BLOCK_TOKENS,
        total_bytes,
        tokens_sha256,
        tenant_fields,
        unix_ts()
    );
    let man_tmp = format!("{dir}/manifest.json.tmp");
    let man_final = format!("{dir}/manifest.json");
    std::fs::write(&man_tmp, manifest.as_bytes()).map_err(|e| format!("write {man_tmp}: {e}"))?;
    std::fs::rename(&man_tmp, &man_final).map_err(|e| format!("rename {man_final}: {e}"))?;
    Ok((total_bytes, returned_hmac))
}

fn handle_state_save(stream: &mut TcpStream, state: &AppState, state_id: &str, body: &str) -> std::io::Result<()> {
    let val = parse_json(body).unwrap_or(JsonVal::Null);
    let snap_name = val
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(state_id);
    let tenant_id = val
        .get("tenant_id")
        .or_else(|| val.get("cache_salt"))
        .or_else(|| val.get("repo_id"))
        .and_then(|v| v.as_str());
    let t0 = Instant::now();
    match persist_resident_state_to_nvme(state, state_id, snap_name, tenant_id) {
        Ok((total_bytes, mac_opt)) => {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let mac_j = mac_opt
                .as_deref()
                .map(|m| format!(",\"tenant_hmac_sha256\":\"{m}\""))
                .unwrap_or_default();
            let resp = format!(
                "{{\"state_id\":\"{}\",\"name\":\"{}\",\"cluster_bytes\":{},\"save_ms\":{:.2}{mac_j}}}",
                json_escape(state_id),
                json_escape(snap_name),
                total_bytes,
                ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let (status, code) = if e.contains("unknown state_id") {
                ("404 Not Found", "state_not_found")
            } else {
                ("400 Bad Request", "invalid_parameter")
            };
            send_structured_error(stream, status, "invalid_request_error", "state_id", code, &e)
        }
    }
}

fn handle_state_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "",
            "invalid_json",
            "invalid json",
        );
    };
    let Some(snap_name) = val.get("name").and_then(|v| v.as_str()) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "name",
            "missing_parameter",
            "missing snapshot name",
        );
    };
    if let Err(e) = validate_snapshot_name(snap_name) {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "name",
            "invalid_parameter",
            &e,
        );
    }
    let req_tenant = val
        .get("tenant_id")
        .or_else(|| val.get("cache_salt"))
        .or_else(|| val.get("repo_id"))
        .and_then(|v| v.as_str());
    let t0 = Instant::now();
    let dir = format!("{}/{snap_name}", default_state_snapshot_dir());
    let tok_raw = match std::fs::read(format!("{dir}/tokens.bin")) {
        Ok(b) if !b.is_empty() && (b.len() % (PREFIX_BLOCK_TOKENS * 4) == 0) => b,
        Ok(_) => {
            return send_structured_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "name",
                "invalid_snapshot",
                "invalid tokens.bin length",
            );
        }
        Err(e) => {
            return send_structured_error(
                stream,
                "404 Not Found",
                "invalid_request_error",
                "name",
                "snapshot_not_found",
                &format!("snapshot not found: {e}"),
            );
        }
    };
    // Strictly fail-closed RFC 2104 HMAC-SHA256 tenant isolation & manifest integrity check:
    // Missing/corrupt manifest.json or missing tokens_sha256 ALWAYS rejects with 403 Forbidden.
    let man_str = match std::fs::read_to_string(format!("{dir}/manifest.json")) {
        Ok(s) => s,
        Err(_) => {
            return send_structured_error(
                stream,
                "403 Forbidden",
                "invalid_request_error",
                "name",
                "integrity_error",
                "snapshot manifest.json missing (fail-closed integrity check)",
            );
        }
    };
    let Ok(man_val) = parse_json(&man_str) else {
        return send_structured_error(
            stream,
            "403 Forbidden",
            "invalid_request_error",
            "name",
            "integrity_error",
            "snapshot manifest.json malformed (fail-closed integrity check)",
        );
    };
    let actual_tok_sha = sha256_hex(&tok_raw);
    let Some(exp_tok_sha) = man_val.get("tokens_sha256").and_then(|v| v.as_str()) else {
        return send_structured_error(
            stream,
            "403 Forbidden",
            "invalid_request_error",
            "name",
            "integrity_error",
            "snapshot manifest missing tokens_sha256",
        );
    };
    if !ct_eq_bytes(actual_tok_sha.as_bytes(), exp_tok_sha.as_bytes()) {
        return send_structured_error(
            stream,
            "403 Forbidden",
            "invalid_request_error",
            "name",
            "integrity_error",
            "snapshot tokens_sha256 integrity mismatch",
        );
    }
    let man_model = man_val
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.sched.cfg.model_name);
    let exp_hmac_opt = man_val.get("tenant_hmac_sha256").and_then(|v| v.as_str());
    let req_tid_clean = req_tenant.filter(|s| !s.is_empty());
    if exp_hmac_opt.is_some() || req_tid_clean.is_some() || state_hmac_env_configured() {
        let Some(exp_hmac) = exp_hmac_opt else {
            return send_structured_error(
                stream,
                "403 Forbidden",
                "invalid_request_error",
                "tenant_id",
                "tenant_isolation_error",
                "snapshot lacks tenant_hmac_sha256 (fail-closed isolation)",
            );
        };
        let Some(tid) = req_tid_clean else {
            return send_structured_error(
                stream,
                "403 Forbidden",
                "invalid_request_error",
                "tenant_id",
                "tenant_isolation_error",
                "tenant_id required for HMAC-isolated snapshot",
            );
        };
        let (got_tid_sha, got_hmac) =
            compute_state_tenant_hmac(snap_name, man_model, &actual_tok_sha, tid);
        let tid_ok = man_val
            .get("tenant_id_sha256")
            .and_then(|v| v.as_str())
            .map(|exp_tid| ct_eq_bytes(got_tid_sha.as_bytes(), exp_tid.as_bytes()))
            .unwrap_or(false);
        if !tid_ok || !ct_eq_bytes(got_hmac.as_bytes(), exp_hmac.as_bytes()) {
            return send_structured_error(
                stream,
                "403 Forbidden",
                "invalid_request_error",
                "tenant_id",
                "tenant_isolation_error",
                "cross-tenant HMAC-SHA256 isolation verification failed",
            );
        }
    }
    let tokens: Vec<i32> = tok_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n_blocks = tokens.len() / PREFIX_BLOCK_TOKENS;
    // Budget pre-flight: reject a single over-budget snapshot with a clean 503 *before*
    // allocating imported pages or interrupting the GPU cluster with a state load.
    if let Err(e) = state.sched.precheck_state_pin_budget(tokens.len()) {
        return send_state_pin_error(stream, &e);
    }
    let (pts, snap_id) = match state.sched.alloc_import_state_pages(n_blocks) {
        Ok(x) => x,
        Err(e) => {
            return send_structured_error(
                stream,
                "503 Service Unavailable",
                "server_error",
                "",
                "kv_pool_unavailable",
                &e,
            );
        }
    };
    let Some(ref gpu_tx) = state.gpu_tx else {
        state.sched.abort_import_state_pages(&pts, snap_id);
        return send_structured_error(
            stream,
            "503 Service Unavailable",
            "server_error",
            "",
            "gpu_unavailable",
            "live GPU cluster required",
        );
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::StateLoad {
            snap_name: snap_name.to_string(),
            slot: -1,
            snap_id,
            page_tables: pts.clone(),
            reply_tx,
        })
        .is_err()
    {
        state.sched.abort_import_state_pages(&pts, snap_id);
        return send_structured_error(
            stream,
            "500 Internal Server Error",
            "server_error",
            "",
            "gpu_channel_closed",
            "gpu channel closed",
        );
    }
    let total_bytes = match reply_rx.recv_timeout(Duration::from_secs(120)) {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => {
            state.sched.abort_import_state_pages(&pts, snap_id);
            return send_structured_error(
                stream,
                "500 Internal Server Error",
                "server_error",
                "name",
                "state_load_failed",
                &e,
            );
        }
        Err(_) => {
            // Do NOT abort/free KV pages while GpuCommand::StateLoad may still be queued or running on GPU
            // (avoids UAF race on pages/snap_id); spawn a tiny reaper to release pages once the worker finishes.
            let kv_pool_c = Arc::clone(&state.sched.kv_pool);
            let pts_c = pts;
            std::thread::spawn(move || {
                // reaper threads must not die silently on panic —
                // a panic between recv() and abort_import_pages would leak the imported KV pages.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _ = reply_rx.recv();
                    kv_pool_c.lock().unwrap().abort_import_pages(&pts_c, snap_id);
                }));
            });
            return send_structured_error(
                stream,
                "504 Gateway Timeout",
                "server_error",
                "name",
                "state_load_timeout",
                "4-node state load timeout",
            );
        }
    };
    let (state_id, n_toks) = match state.sched.commit_imported_state(tokens, &pts, snap_id, true) {
        Ok(x) => x,
        // `commit_imported_state` reclaims imported pages/snap on budget/handle rejection, so a
        // clean 503 is returned with zero leaked pinned or imported KV pages.
        Err(e) => return send_state_pin_error(stream, &e),
    };
    let reload_ms = t0.elapsed().as_secs_f64() * 1e3;
    let resp = format!(
        "{{\"state_id\":\"{}\",\"name\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"shared_to_prefix_cache\":true,\"reload_ms\":{:.2}}}",
        json_escape(&state_id),
        json_escape(snap_name),
        n_toks,
        n_toks / PREFIX_BLOCK_TOKENS,
        total_bytes,
        reload_ms
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_state_saved(stream: &mut TcpStream) -> std::io::Result<()> {
    let base = default_state_snapshot_dir();
    let mut items = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&base) {
        for ent in rd.flatten() {
            let p = ent.path().join("manifest.json");
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if let Ok(v) = parse_json(&raw) {
                    let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("");
                    let model = v.get("model").and_then(|x| x.as_str()).unwrap_or("");
                    let tokens = v.get("tokens").and_then(|x| x.as_i64()).unwrap_or(0);
                    let blocks = v.get("blocks").and_then(|x| x.as_i64()).unwrap_or(0);
                    let cluster_bytes = v.get("cluster_bytes").and_then(|x| x.as_i64()).unwrap_or(0);
                    let created_ts = v.get("created_ts").and_then(|x| x.as_i64()).unwrap_or(0);
                    let tenant_isolated = v.get("tenant_hmac_sha256").and_then(|x| x.as_str()).is_some();
                    items.push(format!(
                        "{{\"name\":\"{}\",\"model\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"tenant_isolated\":{},\"created_ts\":{}}}",
                        json_escape(name),
                        json_escape(model),
                        tokens,
                        blocks,
                        cluster_bytes,
                        tenant_isolated,
                        created_ts
                    ));
                }
            }
        }
    }
    let resp = format!("{{\"snapshots\":[{}]}}", items.join(","));
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_state_fork(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "",
            "invalid_json",
            "invalid json",
        );
    };
    let Some(src_id) = val.get("state_id").and_then(|v| v.as_str()) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "state_id",
            "missing_parameter",
            "missing state_id",
        );
    };
    match state.sched.fork_state(src_id) {
        Ok((new_id, n_toks, fork_ms)) => {
            let resp = format!(
                "{{\"state_id\":\"{}\",\"parent_state_id\":\"{}\",\"tokens\":{},\"fork_ms\":{:.3}}}",
                json_escape(&new_id),
                json_escape(src_id),
                n_toks,
                fork_ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            send_state_pin_error(stream, &e)
        }
    }
}

fn handle_state_unload(stream: &mut TcpStream, state: &AppState, state_id_arg: Option<&str>, body: &str) -> std::io::Result<()> {
    let sid = if let Some(s) = state_id_arg {
        s.to_string()
    } else {
        let Ok(val) = parse_json(body) else {
            return send_structured_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "",
                "invalid_json",
                "invalid json",
            );
        };
        let Some(s) = val.get("state_id").and_then(|v| v.as_str()) else {
            return send_structured_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "state_id",
                "missing_parameter",
                "missing state_id",
            );
        };
        s.to_string()
    };
    if sid.is_empty() {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "state_id",
            "invalid_parameter",
            "empty state_id",
        );
    }
    match state.sched.unload_state(&sid) {
        Ok(n_toks) => {
            let resp = format!(
                "{{\"status\":\"unloaded\",\"state_id\":\"{}\",\"unpinned_tokens\":{}}}",
                json_escape(&sid),
                n_toks
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_structured_error(
            stream,
            "404 Not Found",
            "invalid_request_error",
            "state_id",
            "state_not_found",
            &e,
        ),
    }
}

fn load_lora_into_state(
    state: &AppState,
    name: &str,
    path: &str,
    scale_override: Option<f32>,
) -> Result<(scheduler::LoraMeta, f64), String> {
    load_lora_into_state_with_clamp(state, name, path, scale_override, None)
}

fn load_lora_into_state_with_clamp(
    state: &AppState,
    name: &str,
    path: &str,
    scale_override: Option<f32>,
    max_fro_norm: Option<f32>,
) -> Result<(scheduler::LoraMeta, f64), String> {
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let safe_path = validate_plugin_path_allowed(path)?;
    let t0 = Instant::now();
    let bundle = load_peft_lora_dir_with_clamp(name, &safe_path, scale_override, max_fro_norm)?;
    let adapter_id = {
        let reg = state.plugins.lock().unwrap();
        reg.alloc_lora_slot(name)?
    };
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        gpu_tx
            .send(GpuCommand::LoadLora {
                adapter_id,
                bundle: bundle.clone(),
                reply_tx,
            })
            .map_err(|_| "gpu coordinator channel closed".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(120))
            .map_err(|_| "4-node LoRA hot-load timeout".to_string())??;
    }
    let meta = state.plugins.lock().unwrap().register_lora(adapter_id, &bundle);
    Ok((meta, t0.elapsed().as_secs_f64() * 1e3))
}

fn load_glp_into_state(
    state: &AppState,
    name: &str,
    path: &str,
    alpha_override: Option<f32>,
) -> Result<(scheduler::GlpMeta, f64), String> {
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let safe_path = validate_plugin_path_allowed(path)?;
    let t0 = Instant::now();
    let bundle = load_glp_safetensors(name, &safe_path, alpha_override)?;
    let eff_alpha = alpha_override.unwrap_or(bundle.default_alpha);
    let profile_id = {
        let reg = state.plugins.lock().unwrap();
        reg.alloc_glp_slot(name)?
    };
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        gpu_tx
            .send(GpuCommand::LoadGlp {
                profile_id,
                bundle: bundle.clone(),
                reply_tx,
            })
            .map_err(|_| "gpu coordinator channel closed".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(60))
            .map_err(|_| "4-node GLP hot-load timeout".to_string())??;
    }
    let meta = state.plugins.lock().unwrap().register_glp(profile_id, &bundle, eff_alpha);
    Ok((meta, t0.elapsed().as_secs_f64() * 1e3))
}

/// Computes exact 0-ULP FP32 per-token logprobs for a completed reply.
/// On live GPU, reuses the already-resident Radix KV prefix cache via `GpuCommand::EvalPromptLogprobs`
/// so only the generated tokens are scored (~20–50ms) with ZERO impact on hot decode CUDA graphs.
fn eval_reply_token_logprobs(
    state: &AppState,
    prompt_ids: &[i32],
    gen_tokens: &[i32],
    plugin: PluginBinding,
) -> Option<Vec<Option<f64>>> {
    if gen_tokens.is_empty() {
        return None;
    }
    let Some(ref gpu_tx) = state.gpu_tx else {
        // Deterministic synthetic logprobs in --dry-verify mode for end-to-end protocol testing.
        let lps: Vec<Option<f64>> = gen_tokens
            .iter()
            .enumerate()
            .map(|(i, _)| Some(if i % 5 == 3 { -1.8 } else { -0.05 }))
            .collect();
        return Some(lps);
    };
    let mut full = Vec::with_capacity(prompt_ids.len() + gen_tokens.len());
    full.extend_from_slice(prompt_ids);
    full.extend_from_slice(gen_tokens);
    let sp = SamplingParams::normalized(
        0.0,
        1.0,
        0,
        None,
        1,
        false,
        None,
        None,
        Vec::new(),
        &state.sched.cfg.guard_cfg,
    );
    let lease = state.sched.acquire_slot_tagged(&sp, &full, true, plugin).ok()?;
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::EvalPromptLogprobs {
            lease,
            prompt_ids: full,
            plugin,
            reply_tx,
        })
        .is_err()
    {
        return None;
    }
    let (all_lps, _, _) = reply_rx.recv_timeout(Duration::from_secs(60)).ok()?.ok()?;
    let start = prompt_ids.len().min(all_lps.len());
    Some(all_lps[start..].to_vec())
}

/// Formats OpenAI-standard `choices[0].logprobs` JSON object from exact 0-ULP per-token logprobs.
fn format_chat_logprobs_json(
    tok: &BpeTokenizer,
    gen_tokens: &[i32],
    gen_lps: &[Option<f64>],
    ans_indices: &[usize],
    content_bytes: &[u8],
    top_logprobs_n: usize,
) -> String {
    format_chat_logprobs_json_with(
        gen_tokens,
        gen_lps,
        ans_indices,
        content_bytes,
        top_logprobs_n,
        |tid| tok.decode_token_bytes_slice(tid),
    )
}

/// Strictly validates OpenAI `logprobs` and `top_logprobs` parameters (Issue #56).
/// - `logprobs` must be a boolean (or omitted/null).
/// - `top_logprobs` must be an integer in `0..=20` and requires `logprobs=true`.
/// - `top_logprobs > 0` fails closed with HTTP 400 rather than silently returning only 1 entry
///   when full top-K alternative vocabulary logprobs are not collected.
fn validate_chat_logprobs_params(val: &JsonVal) -> Result<(bool, usize), (&'static str, &'static str)> {
    let want_logprobs = match val.get("logprobs") {
        None | Some(JsonVal::Null) => false,
        Some(JsonVal::Bool(b)) => *b,
        Some(_) => return Err(("logprobs", "logprobs must be a boolean")),
    };
    if let Some(tlp) = val.get("top_logprobs") {
        if !matches!(tlp, JsonVal::Null) {
            let k = match tlp {
                JsonVal::Int(n) => {
                    if *n < 0 || *n > 20 {
                        return Err(("top_logprobs", "top_logprobs must be an integer between 0 and 20"));
                    }
                    *n as usize
                }
                JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 => {
                    if *n < 0.0 || *n > 20.0 {
                        return Err(("top_logprobs", "top_logprobs must be an integer between 0 and 20"));
                    }
                    *n as usize
                }
                _ => return Err(("top_logprobs", "top_logprobs must be an integer between 0 and 20")),
            };
            if !want_logprobs {
                return Err(("top_logprobs", "top_logprobs requires logprobs=true"));
            }
            if k > 0 {
                return Err((
                    "top_logprobs",
                    "top_logprobs > 0 is not supported yet; pass logprobs=true with top_logprobs=0 (or omit top_logprobs) for exact 0-ULP sampled-token logprobs",
                ));
            }
        }
    }
    Ok((want_logprobs, 0))
}

/// Aligns candidate answer token indices to the final emitted `message.content` bytes (Issue #57)
/// so matched `stop` sequence tokens (e.g. `["\n\n"]`) and stripped DSML wrappers never leak into
/// `logprobs.content`, preserving `concat(logprobs.content[*].bytes) == message.content.as_bytes()`.
/// Issue #74: a final token straddling the content/stop boundary (e.g. `".\n\n"` with `stop: ["\n\n"]`)
/// is retained here and clamped to the remaining content prefix in `format_chat_logprobs_json_with`.
fn align_logprob_indices_to_content<'a, F>(
    gen_tokens: &[i32],
    ans_indices: &[usize],
    content_bytes: &[u8],
    decode_bytes: F,
) -> Vec<usize>
where
    F: Fn(i32) -> &'a [u8],
{
    if content_bytes.is_empty() || ans_indices.is_empty() {
        return Vec::new();
    }
    let mut full_bytes: Vec<u8> = Vec::with_capacity(content_bytes.len() + 32);
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(ans_indices.len());
    for &idx in ans_indices {
        let Some(&tid) = gen_tokens.get(idx) else { continue };
        let start = full_bytes.len();
        full_bytes.extend_from_slice(decode_bytes(tid));
        spans.push((start, full_bytes.len(), idx));
    }
    // Fast path 1: `content_bytes` is an exact prefix of decoded answer tokens (normal + `stop` + trailing strip).
    if full_bytes.starts_with(content_bytes) {
        let target_len = content_bytes.len();
        return spans
            .into_iter()
            .filter(|&(start, _, _)| start < target_len)
            .map(|(_, _, idx)| idx)
            .collect();
    }
    // Fast path 2: `content_bytes` appears contiguously after a stripped leading wrapper (e.g. `</｜DSML｜ calls>`).
    // Include any leading token that straddles `off` (`start < off && end > off`, e.g. `"\nHello"` after `...\n`)
    // so `format_chat_logprobs_json_with` can trim the leading prefix instead of dropping the first content token.
    if let Some(off) = full_bytes
        .windows(content_bytes.len())
        .position(|w| w == content_bytes)
    {
        let end_off = off + content_bytes.len();
        return spans
            .into_iter()
            .filter(|&(start, end, _)| end > off && start < end_off)
            .map(|(_, _, idx)| idx)
            .collect();
    }
    // Fallback (interior DSML scrub): greedy subsequence match bounded by `content_bytes`,
    // accepting a straddling final token when it starts with the remaining content prefix.
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(spans.len());
    for (start, end, idx) in spans {
        let tok_b = &full_bytes[start..end];
        if tok_b.is_empty() {
            continue;
        }
        let remaining = &content_bytes[pos..];
        if remaining.is_empty() {
            break;
        }
        if remaining.starts_with(tok_b) {
            out.push(idx);
            pos += tok_b.len();
        } else if tok_b.starts_with(remaining) {
            out.push(idx);
            break;
        }
    }
    out
}

fn format_chat_logprobs_json_with<'a, F>(
    gen_tokens: &[i32],
    gen_lps: &[Option<f64>],
    ans_indices: &[usize],
    content_bytes: &[u8],
    top_logprobs_n: usize,
    decode_bytes: F,
) -> String
where
    F: Fn(i32) -> &'a [u8],
{
    use std::fmt::Write as _;
    let mut out = String::with_capacity(ans_indices.len() * 64 + 24);
    out.push_str("{\"content\":[");
    let mut emitted = 0usize;
    let mut consumed = 0usize;
    for &idx in ans_indices {
        let Some(&tid) = gen_tokens.get(idx) else { continue };
        if consumed >= content_bytes.len() {
            break;
        }
        let remaining = content_bytes.len() - consumed;
        let raw_full = decode_bytes(tid);
        let raw_slice = if consumed == 0
            && !content_bytes.starts_with(&raw_full[..raw_full.len().min(remaining)])
        {
            let mut lead = 0usize;
            for skip in 1..raw_full.len() {
                let tail = &raw_full[skip..];
                let cmp_len = tail.len().min(remaining);
                if cmp_len > 0 && content_bytes[..cmp_len] == tail[..cmp_len] {
                    lead = skip;
                    break;
                }
            }
            &raw_full[lead..]
        } else {
            raw_full
        };
        let raw_b = &raw_slice[..raw_slice.len().min(remaining)];
        let Some(raw_lp) = gen_lps.get(idx).copied().flatten() else { continue };
        if raw_lp.is_nan() {
            continue;
        }
        consumed += raw_b.len();
        let lp = if raw_lp.is_infinite() { -100.0 } else { raw_lp.min(0.0) };
        let tok_s = json_escape(&String::from_utf8_lossy(raw_b));
        if emitted > 0 {
            out.push(',');
        }
        emitted += 1;
        let _ = write!(out, "{{\"token\":\"{tok_s}\",\"logprob\":{lp:.6},\"bytes\":[");
        for (bi, &b) in raw_b.iter().enumerate() {
            if bi > 0 {
                out.push(',');
            }
            let _ = write!(out, "{b}");
        }
        out.push_str("],\"top_logprobs\":[");
        if top_logprobs_n > 0 {
            let _ = write!(out, "{{\"token\":\"{tok_s}\",\"logprob\":{lp:.6},\"bytes\":[");
            for (bi, &b) in raw_b.iter().enumerate() {
                if bi > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{b}");
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

/// Computes exact 0-ULP per-token logprob confidence audit for a completed reply.
/// On live GPU, reuses the already-resident Radix KV prefix cache via `GpuCommand::EvalPromptLogprobs`
/// so only the generated answer tokens are scored (~20–50ms) with ZERO impact on hot decode CUDA graphs.
fn compute_confidence_audit_for_reply(
    state: &AppState,
    prompt_ids: &[i32],
    gen_tokens: &[i32],
    plugin: PluginBinding,
) -> Option<ConfidenceAuditSummary> {
    let gen_lps = eval_reply_token_logprobs(state, prompt_ids, gen_tokens, plugin)?;
    Some(build_confidence_audit(gen_tokens, &gen_lps, 0.25, 8, |sl| {
        let mut b = Vec::new();
        for &t in sl {
            b.extend_from_slice(state.tok.decode_token_bytes_slice(t));
        }
        String::from_utf8_lossy(&b).into_owned()
    }))
}

fn parse_routing_meta_from_json(val: &JsonVal) -> Option<PluginRoutingMeta> {
    let src = val.get("routing").unwrap_or(val);
    let desc = src.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let triggers: Vec<String> = src
        .get("triggers")
        .and_then(|v| v.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .filter(|s| !s.trim().is_empty())
                .collect()
        })
        .unwrap_or_default();
    let do_not_use_for: Vec<String> = src
        .get("do_not_use_for")
        .and_then(|v| v.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .filter(|s| !s.trim().is_empty())
                .collect()
        })
        .unwrap_or_default();
    if desc.is_empty() && triggers.is_empty() && do_not_use_for.is_empty() {
        None
    } else {
        Some(PluginRoutingMeta {
            description: desc,
            triggers,
            do_not_use_for,
        })
    }
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

/// `GET /v1/events` — Real-time SSE telemetry stream (`?history=N`, `?once=1` for JSON snapshot).
fn handle_events_sse(stream: &mut TcpStream, state: &AppState, query: &str) -> std::io::Result<()> {
    let history = query_param(query, "history")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32)
        .min(512);
    let once = query_param(query, "once")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let (recent, snapshot_cursor) = state.events.recent_with_cursor(history);
    if once {
        let items: Vec<String> = recent
            .iter()
            .map(|e| {
                format!(
                    "{{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}",
                    e.seq,
                    e.ts_ms,
                    json_escape(&e.kind),
                    e.payload_json
                )
            })
            .collect();
        let body = format!("{{\"latest_seq\":{},\"events\":[{}]}}", snapshot_cursor, items.join(","));
        return send_http(stream, "200 OK", "application/json", &body);
    }
    start_sse(stream)?;
    // Use the atomic snapshot cursor so events published between snapshot and `wait_after` are never skipped!
    let mut last_seq = snapshot_cursor;
    for ev in recent {
        last_seq = last_seq.max(ev.seq);
        let safe_kind = sanitize_sse_single_line(&ev.kind);
        let safe_payload = sanitize_sse_single_line(&ev.payload_json);
        let msg = format!(
            "id: {}\nevent: {}\ndata: {{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}\n\n",
            ev.seq,
            safe_kind,
            ev.seq,
            ev.ts_ms,
            json_escape(&ev.kind),
            safe_payload
        );
        if write_http_chunk(stream, msg.as_bytes()).is_err() {
            return Ok(());
        }
    }
    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) || !peer_socket_alive(stream) {
            let _ = finish_sse(stream);
            return Ok(());
        }
        let batch = state.events.wait_after(last_seq, Duration::from_secs(10));
        if batch.is_empty() {
            if write_http_chunk(stream, b": keepalive\n\n").is_err() {
                return Ok(());
            }
            continue;
        }
        for ev in batch {
            last_seq = last_seq.max(ev.seq);
            let safe_kind = sanitize_sse_single_line(&ev.kind);
            let safe_payload = sanitize_sse_single_line(&ev.payload_json);
            let msg = format!(
                "id: {}\nevent: {}\ndata: {{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}\n\n",
                ev.seq,
                safe_kind,
                ev.seq,
                ev.ts_ms,
                json_escape(&ev.kind),
                safe_payload
            );
            if write_http_chunk(stream, msg.as_bytes()).is_err() {
                return Ok(());
            }
        }
    }
}

/// Shared helper: prefills & pins a >=128-token prefix into a resident `state_id` (both live GPU and `--dry-verify`).
fn create_resident_state_from_tokens(
    state: &AppState,
    mut prompt_ids: Vec<i32>,
    params: &SamplingParams,
    plugin: PluginBinding,
) -> Result<(String, usize, Option<i32>, f64), StatePinError> {
    let t0 = Instant::now();
    let n_blocks = prompt_ids.len() / PREFIX_BLOCK_TOKENS;
    if n_blocks == 0 {
        return Err(StatePinError::InvalidRequest(
            "prefix pinning requires at least 128 tokens (1 prefix block)".into(),
        ));
    }
    let aligned_len = n_blocks * PREFIX_BLOCK_TOKENS;
    let aligned_tokens = prompt_ids[..aligned_len].to_vec();
    state.sched.precheck_state_pin_budget(aligned_len)?;
    if prompt_ids.len() > aligned_len {
        prompt_ids.truncate(aligned_len + 1);
    } else {
        prompt_ids.push(tokenizer::TOK_BOS);
    }
    let lease = state
        .sched
        .acquire_slot_tagged(params, &prompt_ids, true, plugin)
        .map_err(|e| StatePinError::KvPool(format!("{e:?}")))?;
    let prefix_hashes = if let Some(ref gpu_tx) = state.gpu_tx {
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let (out_tx, out_rx) = mpsc::channel();
        let job = GpuJob {
            lease,
            prompt_ids,
            prediction_ids: None,
            vision_images: Vec::new(),
            max_tokens: 0,
            sample_cfg: SlotSampleCfg::default(),
            cancel,
            out_tx,
            json_fsm: None,
            pivot_mask: None,
            prefill_only_state: true,
            plugin,
            has_tools: false,
            ignore_eos: false,
            sys_prefix_split_pos: 0,
            priority: params.priority,
            loop_guard: false,
        };
        if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
            return Err(StatePinError::KvPool("gpu channel closed".into()));
        }
        match out_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(GpuTokenEvent::StateReady(h)) => h,
            _ => return Err(StatePinError::KvPool("state snapshot prefill failed".into())),
        }
    } else {
        // `--dry-verify` mode: commit directly to KV pool so pin/TTL/fanout work cleanly in unit tests!
        let _ = lease.commit_computed_prefix(&aligned_tokens, aligned_len);
        lease.slot_prefix_hashes()
    };
    let (sid, n_toks, swa) = state.sched.register_state_from_prefix(prefix_hashes, aligned_tokens)?;
    Ok((sid, n_toks, swa, t0.elapsed().as_secs_f64() * 1e3))
}

/// `POST /v1/cache/pin` — TTL-backed named prefix pinning for dormant Swarm coordinators & skill cartridges.
fn handle_cache_pin(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "",
            "invalid_json",
            "invalid json",
        );
    };
    // Issue #78: strict validation — out-of-range / non-integer TTL returns 400 invalid_parameter,
    // never a silent clamp or fallback default.
    let ttl_secs = match resolve_cache_pin_ttl_secs(&val) {
        Ok(v) => v,
        Err((param, msg)) => {
            return send_structured_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                &param,
                "invalid_parameter",
                &msg,
            );
        }
    };
    let label = val
        .get("label")
        .or_else(|| val.get("name"))
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(s));
    if let Some(existing_sid) = val.get("state_id").and_then(|v| v.as_str()) {
        match state
            .sched
            .set_state_ttl_and_label(existing_sid, Some(ttl_secs), label.clone())
        {
            Ok(exp) => {
                state.events.publish(
                    "cache_pin",
                    format!(
                        "{{\"state_id\":\"{}\",\"label\":\"{}\",\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                        json_escape(existing_sid),
                        json_escape(label.as_deref().unwrap_or("")),
                        ttl_secs,
                        exp.unwrap_or(0)
                    ),
                );
                let resp = format!(
                    "{{\"status\":\"pinned\",\"state_id\":\"{}\",\"label\":\"{}\",\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                    json_escape(existing_sid),
                    json_escape(label.as_deref().unwrap_or("")),
                    ttl_secs,
                    exp.unwrap_or(0)
                );
                return send_http(stream, "200 OK", "application/json", &resp);
            }
            Err(e) => {
                return send_structured_error(
                    stream,
                    "404 Not Found",
                    "invalid_request_error",
                    "state_id",
                    "state_not_found",
                    &e,
                );
            }
        }
    }
    let mut messages = Vec::new();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = extract_content_text(m.get("content"));
            messages.push(ChatMessage::text(role, content));
        }
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        messages.push(ChatMessage::text("user", p));
    } else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "messages",
            "missing_parameter",
            "provide state_id, messages, or prompt",
        );
    }
    let (params, _) = extract_sampling(&val, state, false);
    let mut pin_plugin = PluginBinding::default();
    apply_request_cache_salt(&val, &mut pin_plugin);
    let (prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, false);
    match create_resident_state_from_tokens(state, prompt_ids, &params, pin_plugin) {
        Ok((sid, n_toks, swa, prefill_ms)) => {
            let exp = state
                .sched
                .set_state_ttl_and_label(&sid, Some(ttl_secs), label.clone())
                .ok()
                .flatten();
            state.events.publish(
                "cache_pin",
                format!(
                    "{{\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                    json_escape(&sid),
                    json_escape(label.as_deref().unwrap_or("")),
                    n_toks,
                    ttl_secs,
                    exp.unwrap_or(0)
                ),
            );
            let resp = format!(
                "{{\"status\":\"pinned\",\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"blocks\":{},\"swa_snap_id\":{},\"ttl_secs\":{},\"expires_at_ts\":{},\"prefill_ms\":{:.2}}}",
                json_escape(&sid),
                json_escape(label.as_deref().unwrap_or("")),
                n_toks,
                n_toks / PREFIX_BLOCK_TOKENS,
                swa.unwrap_or(-1),
                ttl_secs,
                exp.unwrap_or(0),
                prefill_ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_state_pin_error(stream, &e),
    }
}

fn handle_cache_unpin(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "",
            "invalid_json",
            "invalid json",
        );
    };
    let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) else {
        return send_structured_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "state_id",
            "missing_parameter",
            "missing state_id",
        );
    };
    match state.sched.unload_state(sid) {
        Ok(n_toks) => {
            state.events.publish(
                "cache_unpin",
                format!("{{\"state_id\":\"{}\",\"unpinned_tokens\":{}}}", json_escape(sid), n_toks),
            );
            let resp = format!(
                "{{\"status\":\"unpinned\",\"state_id\":\"{}\",\"unpinned_tokens\":{}}}",
                json_escape(sid),
                n_toks
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_structured_error(
            stream,
            "404 Not Found",
            "invalid_request_error",
            "state_id",
            "state_not_found",
            &e,
        ),
    }
}

fn handle_cache_pins_list(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let pins = state.sched.list_pinned_states();
    let now = unix_ts();
    let items: Vec<String> = pins
        .iter()
        .map(|(sid, lbl, toks, created, exp)| {
            let rem = exp.map(|e| e.saturating_sub(now));
            let exp_j = exp.map(|e| e.to_string()).unwrap_or_else(|| "null".to_string());
            let rem_j = rem.map(|r| r.to_string()).unwrap_or_else(|| "null".to_string());
            format!(
                "{{\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"blocks\":{},\"created_ts\":{},\"expires_at_ts\":{},\"ttl_remaining_secs\":{}}}",
                json_escape(sid),
                json_escape(lbl.as_deref().unwrap_or("")),
                toks,
                toks / PREFIX_BLOCK_TOKENS,
                created,
                exp_j,
                rem_j
            )
        })
        .collect();
    let resp = format!("{{\"count\":{},\"pins\":[{}]}}", items.len(), items.join(","));
    send_http(stream, "200 OK", "application/json", &resp)
}

/// Fail-closed `json_schema` resolution for one fanout branch's
/// `response_format` — the same strict validator (`validate_strict`) already used
/// by the chat and responses entry points. Pure and unit-testable: the fanout
/// handler itself needs a live `TcpStream`/`AppState`, so the schema decision
/// (and its whole accept/reject matrix) lives here.
///
/// - `Ok(None)` — not a `json_schema` directive (e.g. `json_object`): no schema,
///   generic strict JSON grammar, behaviour unchanged.
/// - `Ok(Some(spec))` — schema passed the strict flat-subset validation
///   (incl. local `$ref`/`$defs` and the keyword allowlists).
/// - `Err(reason)` — fail-closed rejection: missing schema, `null`/scalar schema,
///   or any keyword outside the strict allowlist. The old code path used
///   `from_json_val`, which silently ignored unenforced keywords and degraded to
///   the generic JSON grammar with no signal (fail-open).
fn resolve_fanout_json_schema(
    rf: &JsonVal,
) -> Result<Option<crate::grammar::JsonSchemaSpec>, String> {
    let rft = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if rft != "json_schema" {
        return Ok(None);
    }
    // Fanout precedence (unchanged): `json_schema.schema` first, top-level
    // `schema` as fallback — same order `validate_sampling_request` validates.
    let sv = rf
        .get("json_schema")
        .and_then(|js| js.get("schema"))
        .or_else(|| rf.get("schema"));
    let Some(sv) = sv else {
        return Err(
            "Missing json_schema: response_format type 'json_schema' requires a schema object; rejecting rather than silently degrading to the generic JSON grammar."
                .into(),
        );
    };
    crate::grammar::JsonSchemaSpec::validate_strict(sv)
        .map_err(|reason| {
            format!(
                "Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.",
                reason
            )
        })
        .map(Some)
}

/// Issue #78: documented numeric bounds (`docs/SWARM_INTEGRATION.md`): pin TTL
/// `1..=604800` seconds (7 days) and fanout wave concurrency `1..=32`.
const PIN_TTL_MAX_SECS: u64 = 86_400 * 7;
const DEFAULT_CACHE_PIN_TTL_SECS: u64 = 1_800;
const FANOUT_MAX_WAVE_CONCURRENCY: u64 = 32;

/// Issue #78: strict, no-silent-clamp validation for bounded positive integer parameters.
fn parse_bounded_positive_int(
    val: Option<&JsonVal>,
    param: &str,
    max: u64,
) -> Result<Option<u64>, (String, String)> {
    match val {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Int(v)) if *v >= 1 && (*v as u64) <= max => Ok(Some(*v as u64)),
        Some(JsonVal::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= 1.0 && *n <= max as f64 =>
        {
            Ok(Some(*n as u64))
        }
        Some(_) => Err((
            param.to_string(),
            format!("{param} must be a positive integer in 1..={max}"),
        )),
    }
}

/// Issue #78: resolves `/v1/cache/pin` TTL (`ttl_secs` / `pin_ttl_secs`) strictly; missing/null keeps 1800s default.
fn resolve_cache_pin_ttl_secs(val: &JsonVal) -> Result<u64, (String, String)> {
    let (found, param) = if val.get("ttl_secs").is_some() {
        (val.get("ttl_secs"), "ttl_secs")
    } else {
        (val.get("pin_ttl_secs"), "pin_ttl_secs")
    };
    Ok(parse_bounded_positive_int(found, param, PIN_TTL_MAX_SECS)?
        .unwrap_or(DEFAULT_CACHE_PIN_TTL_SECS))
}

/// Classifies an aborted generation into `(code, message)` consistently across all four HTTP
/// protocols (#104.2 / PR #108), distinguishing GPU/vision engine faults from KV/client aborts.
fn abort_error_info(gpu_err: bool) -> (&'static str, &'static str) {
    if gpu_err {
        ("engine_error", "inference aborted due to GPU/vision engine error")
    } else {
        ("inference_aborted", "inference aborted (KV/resource limit)")
    }
}

/// Builds the unified OpenAI-style structured error JSON body; empty `param` serializes as `null` (#104.3 / PR #109).
fn structured_error_body(err_type: &str, param: &str, code: &str, message: &str) -> String {
    let param_json = if param.is_empty() {
        "null".to_string()
    } else {
        format!("\"{}\"", json_escape(param))
    };
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"param\":{param_json},\"code\":\"{}\"}}}}",
        json_escape(message),
        err_type,
        json_escape(code),
    )
}

/// Unified OpenAI-style structured error envelope (Issues #65, #78, #79, #104):
/// `{"error":{"message":...,"type":...,"param":...,"code":...}}`.
fn send_structured_error(
    stream: &mut TcpStream,
    status: &str,
    err_type: &str,
    param: &str,
    code: &str,
    message: &str,
) -> std::io::Result<()> {
    let body = structured_error_body(err_type, param, code, message);
    send_http(stream, status, "application/json", &body)
}

fn send_fanout_error(
    stream: &mut TcpStream,
    status: &str,
    err_type: &str,
    param: &str,
    code: &str,
    message: &str,
) -> std::io::Result<()> {
    send_structured_error(stream, status, err_type, param, code, message)
}

/// `POST /v1/state/fanout` (and `/v1/swarm/fanout`) — Prefill Once, CoW Fork N, Decode Parallel!
/// Automatically applies waterline-aware wave batching so large N-way fanouts never 429/OOM.
fn handle_state_fanout(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_fanout_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "body",
            "invalid_json",
            "invalid json",
        );
    };
    let Some(branches_arr) = val.get("branches").and_then(|v| v.as_arr()) else {
        return send_fanout_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "branches",
            "missing_branches",
            "missing 'branches' array",
        );
    };
    if branches_arr.is_empty() || branches_arr.len() > 32 {
        return send_fanout_error(
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "branches",
            "invalid_parameter",
            "branches must contain 1..=32 entries",
        );
    }
    // Issue #65: Validate every branch object, sampling params, strict json_schema, and model
    // BEFORE running any shared prefill so invalid requests fail fast with 0 GPU work & 0 KV leaks!
    let default_model_str = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let mut parsed_branch_schemas: Vec<Option<Arc<crate::grammar::JsonSchemaSpec>>> =
        Vec::with_capacity(branches_arr.len());
    let mut resolved_branch_models: Vec<(String, PluginBinding)> = Vec::with_capacity(branches_arr.len());

    for (bi, bval) in branches_arr.iter().enumerate() {
        if !matches!(bval, JsonVal::Obj(_)) {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "branches",
                "invalid_parameter",
                &format!("branches[{bi}] must be a JSON object"),
            );
        }
        let bid = bval
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("branch-{bi}"));
        // Check strict `json_schema` FIRST so missing/unsupported schemas always return
        // `code: "invalid_json_schema"` (Issue #65) before generic sampling validation.
        let mut compiled_schema: Option<Arc<crate::grammar::JsonSchemaSpec>> = None;
        if let Some(rf) = bval.get("response_format") {
            if rf.get("type").and_then(|v| v.as_str()) == Some("json_schema") {
                match resolve_fanout_json_schema(rf) {
                    Ok(Some(compiled)) => compiled_schema = Some(Arc::new(compiled)),
                    Ok(None) => {}
                    Err(reason) => {
                        return send_fanout_error(
                            stream,
                            "400 Bad Request",
                            "invalid_request_error",
                            "response_format",
                            "invalid_json_schema",
                            &reason,
                        );
                    }
                }
            }
        }
        // Validate per-branch `suffix_messages` / `messages` are arrays of JSON objects when supplied.
        if let Some(bmsgs_val) = bval.get("suffix_messages").or_else(|| bval.get("messages")) {
            if !matches!(bmsgs_val, JsonVal::Null) {
                let Some(arr) = bmsgs_val.as_arr() else {
                    return send_fanout_error(
                        stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        "branches",
                        "invalid_parameter",
                        &format!("branch '{}' messages/suffix_messages must be an array", bid),
                    );
                };
                if arr.iter().any(|m| !matches!(m, JsonVal::Obj(_))) {
                    return send_fanout_error(
                        stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        "branches",
                        "invalid_parameter",
                        &format!("branch '{}' messages entries must be JSON objects", bid),
                    );
                }
            }
        }
        if let Err((param, msg)) = validate_sampling_request(bval, false) {
            let code = validation_error_code(param, msg);
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                param,
                code,
                &format!("branch '{}' invalid {}: {}", bid, param, msg),
            );
        }
        let req_m = bval
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(default_model_str);
        let (resolved_model, mut plugin) = if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
            let q = extract_routing_query_text(bval);
            let reg = state.plugins.lock().unwrap();
            let (m, p, _) = reg.route_auto_model(&q, &state.sched.cfg.model_name, 0.24);
            (m, p)
        } else {
            let reg = state.plugins.lock().unwrap();
            match reg.resolve_model(req_m, &state.sched.cfg.model_name) {
                Some(pair) => pair,
                None => {
                    return send_fanout_error(
                        stream,
                        "404 Not Found",
                        "not_found_error",
                        "model",
                        "model_not_found",
                        &format!("branch '{}' unknown model '{}'", bid, req_m),
                    );
                }
            }
        };
        if bval.get("cache_salt").is_some() || bval.get("prompt_cache_key").is_some() {
            apply_request_cache_salt(bval, &mut plugin);
        } else if val.get("cache_salt").is_some() || val.get("prompt_cache_key").is_some() {
            apply_request_cache_salt(&val, &mut plugin);
        }
        parsed_branch_schemas.push(compiled_schema);
        resolved_branch_models.push((resolved_model, plugin));
    }

    // Issue #65: Require either `state_id` or a non-empty shared `messages`/`prompt` input.
    let mut shared_messages: Vec<ChatMessage> = Vec::new();
    let req_state_id = match val.get("state_id") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) if !s.trim().is_empty() => Some(s.as_str()),
        Some(_) => {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "state_id",
                "invalid_parameter",
                "state_id must be a non-empty string",
            );
        }
    };
    if req_state_id.is_none() {
        if let Some(mval) = val.get("messages") {
            if !matches!(mval, JsonVal::Null) {
                let Some(arr) = mval.as_arr() else {
                    return send_fanout_error(
                        stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        "messages",
                        "invalid_parameter",
                        "messages must be an array of message objects",
                    );
                };
                for m in arr {
                    if !matches!(m, JsonVal::Obj(_)) {
                        return send_fanout_error(
                            stream,
                            "400 Bad Request",
                            "invalid_request_error",
                            "messages",
                            "invalid_parameter",
                            "every element of messages must be a JSON object",
                        );
                    }
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                    let content = extract_content_text(m.get("content"));
                    shared_messages.push(ChatMessage::text(role, content));
                }
            }
        } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
            if !p.is_empty() {
                shared_messages.push(ChatMessage::text("user", p));
            }
        }
        if shared_messages.is_empty() {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "messages",
                "missing_shared_input",
                "fanout requires either 'state_id' or a non-empty 'messages' / 'prompt' shared prefix",
            );
        }
    }

    let t_total = Instant::now();
    let fanout_id = next_unique_id("fanout-wenfeng");
    // Issue #78: strict TTL validation — `> 604800` is rejected with 400 invalid_parameter
    // (preserving the exact caller key name `pin_ttl_secs` vs `ttl_secs`).
    let (ttl_val, ttl_param) = if val.get("pin_ttl_secs").is_some() {
        (val.get("pin_ttl_secs"), "pin_ttl_secs")
    } else {
        (val.get("ttl_secs"), "ttl_secs")
    };
    let pin_ttl_secs = match parse_bounded_positive_int(ttl_val, ttl_param, PIN_TTL_MAX_SECS) {
        Ok(v) => v,
        Err((param, msg)) => {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                &param,
                "invalid_parameter",
                &msg,
            );
        }
    };
    let mut top_salt_probe = PluginBinding::default();
    apply_request_cache_salt(&val, &mut top_salt_probe);
    let req_kv_salt = top_salt_probe.kv_salt;
    let req_label = val
        .get("label")
        .and_then(|v| v.as_str())
        .map(redact_secrets);
    // Issue #78: strict wave-concurrency validation — 0 / >32 / non-integer returns 400 invalid_parameter.
    let requested_wave = match parse_bounded_positive_int(
        val.get("max_wave_concurrency"),
        "max_wave_concurrency",
        FANOUT_MAX_WAVE_CONCURRENCY,
    ) {
        Ok(v) => v.map(|v| v as usize),
        Err((param, msg)) => {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                &param,
                "invalid_parameter",
                &msg,
            );
        }
    };

    // RAII guard ensures ANY state created by this request (whether temporary or TTL-pinned!) is
    // unloaded on error/panic (PR #70 / Issue #63). It is only disarmed right before returning 200
    // when `pin_ttl_secs.is_some()`.
    struct CreatedStateGuard<'a> {
        sched: &'a BatchScheduler,
        sid: Option<String>,
    }
    impl<'a> Drop for CreatedStateGuard<'a> {
        fn drop(&mut self) {
            if let Some(ref sid) = self.sid {
                let _ = self.sched.unload_state(sid);
            }
        }
    }
    let mut temp_guard = CreatedStateGuard {
        sched: &state.sched,
        sid: None,
    };

    // 1. Resolve or prefill the shared prefix ONCE!
    let mut shared_state_id: Option<String> = None;
    let mut shared_state_toks: Option<Vec<i32>> = None;
    let mut shared_tail_toks: Vec<i32> = Vec::new();
    let mut temp_state_created = false;
    let mut shared_tokens_count: usize;
    let mut shared_prefill_ms = 0.0f64;

    if let Some(sid) = req_state_id {
        // Issue #64 + tenant salt isolation: recover aligned Radix tokens, unaligned `< 128`-token tail,
        // and verify `kv_salt` matches before reusing the state or renewing TTL/label!
        let Some((toks, tail, stored_salt)) = state.sched.get_state_tokens_tail_and_salt(sid) else {
            return send_fanout_error(
                stream,
                "404 Not Found",
                "not_found_error",
                "state_id",
                "state_not_found",
                &format!("unknown state_id '{sid}'"),
            );
        };
        if stored_salt != req_kv_salt {
            return send_fanout_error(
                stream,
                "403 Forbidden",
                "invalid_request_error",
                "cache_salt",
                "cache_salt_mismatch",
                "state_id belongs to a different cache_salt / tenant isolation scope",
            );
        }
        if pin_ttl_secs.is_some() || req_label.is_some() {
            let _ = state.sched.renew_state_pin(sid, pin_ttl_secs, req_label.clone());
        }
        shared_tokens_count = toks.len() + tail.len();
        shared_tail_toks = tail;
        shared_state_toks = Some(toks);
        shared_state_id = Some(sid.to_string());
    } else {
        apply_opt_in_context_guard(&val, &mut shared_messages);
        let (mut shared_ids, _) = state.tok.apply_chat_template_multimodal(&shared_messages, false);
        // Strip trailing generation prompt (`<｜Assistant｜></think>` or `<｜Assistant｜><think>`)
        // when `shared_messages` ends with a user turn so branch suffixes don't create an
        // unterminated phantom assistant turn mid-prompt.
        if shared_messages.last().map(|m| m.role == "user").unwrap_or(false) && shared_ids.len() >= 2 {
            let tail2 = &shared_ids[shared_ids.len() - 2..];
            if tail2[0] == 128804 && (tail2[1] == 128822 || tail2[1] == 128821) {
                shared_ids.truncate(shared_ids.len() - 2);
            }
        }
        shared_tokens_count = shared_ids.len();
        if shared_ids.len() < PREFIX_BLOCK_TOKENS && pin_ttl_secs.is_some() {
            return send_fanout_error(
                stream,
                "400 Bad Request",
                "invalid_request_error",
                "pin_ttl_secs",
                "prefix_too_short",
                &format!(
                    "pin_ttl_secs requires a shared prefix of at least {} tokens (got {})",
                    PREFIX_BLOCK_TOKENS,
                    shared_ids.len()
                ),
            );
        }
        // When shared context >= 128 tokens, prefill & pin ONCE into Radix/SWA CoW snapshot!
        // Preserve the unaligned `< 128`-token tail (`shared_tail_toks`) and `kv_salt` on the
        // pinned `ResidentStateRecord` so subsequent `state_id` reuses stay lossless and isolated!
        if shared_ids.len() >= PREFIX_BLOCK_TOKENS {
            let (mut sp, _) = extract_sampling(&val, state, false);
            sp.priority = RequestPriority::Critical;
            let mut shared_plugin = PluginBinding::default();
            apply_request_cache_salt(&val, &mut shared_plugin);
            let orig_shared_ids = shared_ids.clone();
            match create_resident_state_from_tokens(state, shared_ids, &sp, shared_plugin) {
                Ok((sid, n_toks, _, pms)) => {
                    temp_guard.sid = Some(sid.clone());
                    state.sched.set_state_kv_salt(&sid, shared_plugin.kv_salt);
                    if let Some(ttl) = pin_ttl_secs {
                        let _ = state.sched.set_state_ttl_and_label(&sid, Some(ttl), req_label.clone());
                    } else {
                        temp_state_created = true;
                    }
                    if n_toks < orig_shared_ids.len() {
                        shared_tail_toks = orig_shared_ids[n_toks..].to_vec();
                        let _ = state.sched.set_state_unaligned_tail(&sid, shared_tail_toks.clone());
                    }
                    shared_tokens_count = orig_shared_ids.len();
                    shared_prefill_ms = pms;
                    shared_state_toks = state.sched.get_state_tokens(&sid);
                    shared_state_id = Some(sid);
                }
                Err(e) => return send_state_pin_error(stream, &e),
            }
        }
    }

    // 2. Build tokenized branch specs (all inputs were already pre-validated above).
    struct BranchSpec {
        id: String,
        role: String,
        model: String,
        plugin: PluginBinding,
        params: SamplingParams,
        prompt_ids: Vec<i32>,
    }
    let mut specs: Vec<BranchSpec> = Vec::with_capacity(branches_arr.len());
    let mut max_delta_toks = 512usize;

    for (bi, bval) in branches_arr.iter().enumerate() {
        let bid = bval
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("branch-{bi}"));
        let role = bval
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("worker")
            .to_string();
        let (mut params, effort_str) = extract_sampling(bval, state, default_chat_thinking());
        if bval.get("priority").is_none() && bval.get("profile").is_none() {
            params.priority = RequestPriority::parse(&role).unwrap_or(RequestPriority::Worker);
        }
        let mut branch_msgs: Vec<ChatMessage> = if shared_state_toks.is_some() {
            Vec::new()
        } else {
            shared_messages.clone()
        };
        if let Some(arr) = bval
            .get("suffix_messages")
            .or_else(|| bval.get("messages"))
            .and_then(|v| v.as_arr())
        {
            for m in arr {
                let r = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let c = extract_content_text(m.get("content"));
                branch_msgs.push(ChatMessage::text(r, c));
            }
        } else if let Some(p) = bval
            .get("suffix_prompt")
            .or_else(|| bval.get("prompt"))
            .and_then(|v| v.as_str())
        {
            branch_msgs.push(ChatMessage::text("user", p));
        }
        if branch_msgs.is_empty() {
            branch_msgs.push(ChatMessage::text("user", "Proceed with your assigned role."));
        }
        if let Some(rf) = bval.get("response_format") {
            if let Some(rft) = rf.get("type").and_then(|v| v.as_str()) {
                if rft == "vision_box_2d" {
                    params.json_strict = true;
                    params.json_schema = vision_box_2d_schema();
                } else if rft == "json_object" || rft == "json_schema" {
                    params.json_strict = true;
                    if let Some(compiled) = parsed_branch_schemas[bi].clone() {
                        params.json_schema = Some(compiled);
                    }
                    let note = format!(
                        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                        rf.to_python_json_string()
                    );
                    inject_system_note(&mut branch_msgs, &note);
                }
            }
        }
        apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut branch_msgs);
        let (mut prompt_ids, _) = state.tok.apply_chat_template_multimodal(&branch_msgs, params.thinking);
        let delta_len = prompt_ids.len() + params.max_tokens as usize;
        if delta_len > max_delta_toks {
            max_delta_toks = delta_len;
        }
        if let Some(ref st_toks) = shared_state_toks {
            // Avoid duplicating BOS token `0` when appending branch suffix after shared prefix + tail.
            let suffix_slice = if prompt_ids.first() == Some(&0) && !st_toks.is_empty() {
                &prompt_ids[1..]
            } else {
                &prompt_ids[..]
            };
            let mut combined =
                Vec::with_capacity(st_toks.len() + shared_tail_toks.len() + suffix_slice.len());
            combined.extend_from_slice(st_toks);
            combined.extend_from_slice(&shared_tail_toks);
            combined.extend_from_slice(suffix_slice);
            prompt_ids = combined;
        }
        let (resolved_model, plugin) = resolved_branch_models[bi].clone();
        specs.push(BranchSpec {
            id: bid,
            role,
            model: resolved_model,
            plugin,
            params,
            prompt_ids,
        });
    }

    // 3. Waterline-aware wave planning: gracefully step down concurrency under tight KV/RAM.
    let wave_size = state
        .sched
        .recommended_fanout_wave_size(specs.len(), max_delta_toks, requested_wave);
    let num_waves = specs.len().div_ceil(wave_size);
    state.events.publish(
        "fanout_start",
        format!(
            "{{\"fanout_id\":\"{}\",\"branches\":{},\"wave_size\":{},\"waves\":{},\"shared_tokens\":{},\"shared_prefill_ms\":{:.2}}}",
            json_escape(&fanout_id),
            specs.len(),
            wave_size,
            num_waves,
            shared_tokens_count,
            shared_prefill_ms
        ),
    );

    let mut branch_jsons: Vec<String> = Vec::with_capacity(specs.len());
    let mut total_comp_tokens = 0u64;

    for (wave_idx, chunk) in specs.chunks(wave_size).enumerate() {
        state.events.publish(
            "fanout_wave",
            format!(
                "{{\"fanout_id\":\"{}\",\"wave\":{},\"total_waves\":{},\"size\":{}}}",
                json_escape(&fanout_id),
                wave_idx + 1,
                num_waves,
                chunk.len()
            ),
        );
        let wave_results: Vec<(String, u64)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunk.len());
            for sp in chunk {
                let fid_ref = fanout_id.as_str();
                handles.push(s.spawn(move || {
                    let tb = Instant::now();
                    let prompt_len = sp.prompt_ids.len();
                    let sys_split = compute_sys_prefix_split_pos(&sp.prompt_ids);
                    let lease = match state.sched.acquire_slot_tagged(&sp.params, &sp.prompt_ids, true, sp.plugin) {
                        Ok(l) => l,
                        Err(e) => {
                            let j = format!(
                                "{{\"id\":\"{}\",\"role\":\"{}\",\"model\":\"{}\",\"error\":\"{:?}\",\"wall_ms\":{:.2}}}",
                                json_escape(&sp.id),
                                json_escape(&sp.role),
                                json_escape(&sp.model),
                                e,
                                tb.elapsed().as_secs_f64() * 1e3
                            );
                            return (j, 0u64);
                        }
                    };
                    let cached_toks = lease.prefix_match.matched_tokens;
                    let mut in_think = sp.params.thinking;
                    let mut reasoning_toks = 0u32;
                    let mut think_dec = Utf8StreamDecoder::default();
                    let mut ans_dec = Utf8StreamDecoder::default();
                    let mut stop_flt = StopFilter::new(&sp.params.stop);
                    let mut hit_stop = false;
                    let mut reasoning = String::new();
                    let mut content = String::new();
                    let want_audit = sp.params.confidence_audit;
                    let mut gen_toks: Vec<i32> = if want_audit { Vec::with_capacity(256) } else { Vec::new() };
                    let (comp_toks, aborted) = run_generation_with_idle_paced(
                        state,
                        lease,
                        sp.prompt_ids.clone(),
                        Vec::new(),
                        &sp.params,
                        sys_split,
                        false,
                        false,
                        &[],
                        |tok| {
                            if want_audit {
                                gen_toks.push(tok);
                            }
                            if tok == TOKEN_THINK_END {
                                reasoning.push_str(&think_dec.finish());
                                in_think = false;
                                return true;
                            }
                            let raw_b = state.tok.decode_token_bytes_slice(tok);
                            if in_think {
                                reasoning_toks += 1;
                                reasoning.push_str(&think_dec.push_bytes(raw_b));
                                true
                            } else {
                                let piece = ans_dec.push_bytes(raw_b);
                                if piece.is_empty() {
                                    return true;
                                }
                                let (emit, stopped) = stop_flt.push(&piece);
                                content.push_str(&emit);
                                if stopped {
                                    hit_stop = true;
                                    return false;
                                }
                                true
                            }
                        },
                        || true,
                        || true,
                    );
                    reasoning.push_str(&think_dec.finish());
                    let rem_ans = ans_dec.finish();
                    if !rem_ans.is_empty() && !hit_stop {
                        let (e1, st1) = stop_flt.push(&rem_ans);
                        content.push_str(&e1);
                        if st1 {
                            hit_stop = true;
                        }
                    }
                    content.push_str(&stop_flt.finish());
                    content = strip_dsml_tool_blocks(strip_leading_dsml_closing_wrappers(&content));
                    reasoning = strip_reasoning_tool_blocks(&reasoning);
                    let loop_det = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
                    let fin_reason = if aborted && !hit_stop {
                        "error"
                    } else if !hit_stop && comp_toks >= sp.params.max_tokens {
                        "length"
                    } else {
                        "stop"
                    };
                    if loop_det {
                        eprintln!("[WenFeng Guard] fanout={fid_ref} id={} loop_detected mapped to finish_reason={fin_reason}", sp.id);
                    }
                    let audit_suffix = if want_audit {
                        compute_confidence_audit_for_reply(state, &sp.prompt_ids, &gen_toks, sp.plugin)
                            .map(|rep| format!(",\"confidence_audit\":{}", rep.to_json()))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let wall_ms = tb.elapsed().as_secs_f64() * 1e3;
                    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                    state.events.publish(
                        "fanout_branch_done",
                        format!(
                            "{{\"fanout_id\":\"{}\",\"id\":\"{}\",\"role\":\"{}\",\"priority\":\"{}\",\"cached_tokens\":{},\"completion_tokens\":{},\"finish_reason\":\"{}\",\"wall_ms\":{:.1}}}",
                            json_escape(fid_ref),
                            json_escape(&sp.id),
                            json_escape(&sp.role),
                            sp.params.priority.as_str(),
                            cached_toks,
                            comp_toks,
                            fin_reason,
                            wall_ms
                        ),
                    );
                    let j = format!(
                        "{{\"id\":\"{}\",\"role\":\"{}\",\"model\":\"{}\",\"priority\":\"{}\",\"content\":\"{}\",\"reasoning_content\":\"{}\",\"finish_reason\":\"{}\",\"wall_ms\":{:.2},\"usage\":{{\"prompt_tokens\":{},\"cached_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{}}}{audit_suffix}}}",
                        json_escape(&sp.id),
                        json_escape(&sp.role),
                        json_escape(&sp.model),
                        sp.params.priority.as_str(),
                        json_escape(&content),
                        json_escape(&reasoning),
                        fin_reason,
                        wall_ms,
                        prompt_len,
                        cached_toks,
                        comp_toks,
                        reasoning_toks
                    );
                    (j, comp_toks as u64)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        ("{\"id\":\"unknown\",\"error\":\"branch worker thread panicked\"}".to_string(), 0u64)
                    })
                })
                .collect()
        });
        for (bj, ct) in wave_results {
            branch_jsons.push(bj);
            total_comp_tokens += ct;
        }
    }

    // Release temporary shared snapshot immediately via RAII guard.
    let returned_sid = if temp_state_created {
        drop(temp_guard);
        None
    } else {
        temp_guard.sid = None;
        shared_state_id
    };

    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let agg_tok_s = if total_wall_ms > 1.0 {
        (total_comp_tokens as f64) * 1000.0 / total_wall_ms
    } else {
        0.0
    };
    state.events.publish(
        "fanout_done",
        format!(
            "{{\"fanout_id\":\"{}\",\"branches\":{},\"waves\":{},\"total_completion_tokens\":{},\"total_wall_ms\":{:.1},\"aggregate_tok_s\":{:.1}}}",
            json_escape(&fanout_id),
            specs.len(),
            num_waves,
            total_comp_tokens,
            total_wall_ms,
            agg_tok_s
        ),
    );
    let sid_json = returned_sid
        .as_deref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let resp = format!(
        "{{\"fanout_id\":\"{}\",\"shared_state_id\":{sid_json},\"shared_tokens\":{},\"shared_prefill_ms\":{:.2},\"wave_size\":{},\"waves\":{},\"total_wall_ms\":{:.2},\"total_completion_tokens\":{},\"aggregate_tok_s\":{:.2},\"branches\":[{}]}}",
        json_escape(&fanout_id),
        shared_tokens_count,
        shared_prefill_ms,
        wave_size,
        num_waves,
        total_wall_ms,
        total_comp_tokens,
        agg_tok_s,
        branch_jsons.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

/// Detects an opt-in engine-native `/swarm ...` slash command on the final text-only user turn.
fn detect_swarm_slash_request(messages: &[ChatMessage]) -> Option<SwarmSlashSpec> {
    if !swarm_slash_enabled() {
        return None;
    }
    let last = messages.last()?;
    if last.role != "user" || !last.images.is_empty() {
        return None;
    }
    parse_swarm_slash_command(&last.content)
}

struct SwarmSlashWorkersResult {
    synth_messages: Vec<ChatMessage>,
    progress_trace: String,
    worker_comp_tokens: u32,
}

/// Executes Stage 1 (1x CoW shared KV prefill) + Stage 2 (N-way parallel specialist waves)
/// for an engine-native `/swarm` command, emitting real-time progress lines to `on_progress`
/// and returning Coordinator synthesis messages for Stage 3.
fn run_swarm_slash_workers<F>(
    state: &AppState,
    plugin: PluginBinding,
    messages: &[ChatMessage],
    spec: &SwarmSlashSpec,
    base_params: &SamplingParams,
    mut on_progress: F,
) -> Result<SwarmSlashWorkersResult, AcquireError>
where
    F: FnMut(&str),
{
    let t0 = Instant::now();
    let swarm_id = next_unique_id("swarm-slash");
    let role_names: Vec<&str> = spec.roles.iter().map(|r| r.id.as_str()).collect();
    let mut progress_trace = String::new();
    let mut emit_prog = |line: &str| {
        progress_trace.push_str(line);
        on_progress(line);
    };

    emit_prog(&format!(
        "[WenFeng Swarm] Dispatching {} specialists ({}) via 1x CoW shared KV...\n",
        spec.roles.len(),
        role_names.join(", ")
    ));

    // Build shared conversation prefix with `/swarm ...` stripped from the last user turn.
    let mut shared_messages: Vec<ChatMessage> = messages.to_vec();
    if let Some(last) = shared_messages.last_mut() {
        last.content = spec.task.clone();
    }

    let (mut shared_ids, _) = state.tok.apply_chat_template_multimodal(&shared_messages, false);
    if shared_messages.last().map(|m| m.role == "user").unwrap_or(false) && shared_ids.len() >= 2 {
        let tail2 = &shared_ids[shared_ids.len() - 2..];
        if tail2[0] == 128804 && (tail2[1] == 128822 || tail2[1] == 128821) {
            shared_ids.truncate(shared_ids.len() - 2);
        }
    }

    // RAII guard ensures the temporary CoW shared snapshot is always unloaded even on error/panic.
    struct TempSwarmGuard<'a> {
        sched: &'a BatchScheduler,
        sid: Option<String>,
    }
    impl<'a> Drop for TempSwarmGuard<'a> {
        fn drop(&mut self) {
            if let Some(ref sid) = self.sid {
                let _ = self.sched.unload_state(sid);
            }
        }
    }
    let mut temp_guard = TempSwarmGuard {
        sched: &state.sched,
        sid: None,
    };
    let mut shared_tail_toks: Vec<i32> = Vec::new();
    let mut shared_tokens_count = shared_ids.len();

    if shared_ids.len() >= PREFIX_BLOCK_TOKENS {
        let mut sp = base_params.clone();
        sp.priority = RequestPriority::Critical;
        sp.thinking = false;
        let orig_ids = shared_ids.clone();
        if let Ok((sid, n_toks, _, pms)) = create_resident_state_from_tokens(state, shared_ids, &sp, plugin) {
            if n_toks < orig_ids.len() {
                shared_tail_toks = orig_ids[n_toks..].to_vec();
            }
            shared_tokens_count = n_toks;
            temp_guard.sid = Some(sid);
            emit_prog(&format!(
                "[WenFeng Swarm] Shared prefix cached ({n_toks} tok in {pms:.0}ms)\n"
            ));
        }
    }

    let shared_state_toks = temp_guard
        .sid
        .as_deref()
        .and_then(|sid| state.sched.get_state_tokens(sid));
    // Issue #61: Scale worker token budget proportionally for tight caller `max_tokens` (<= 768)
    // so `/swarm` with e.g. `max_tokens=64` stays snappy instead of forcing 384-token workers.
    let worker_max_tokens = if base_params.max_tokens <= 768 {
        base_params.max_tokens.clamp(32, 384)
    } else {
        (base_params.max_tokens / 2).clamp(384, 1536)
    };

    struct WorkerTask {
        idx: usize,
        id: String,
        title: String,
        params: SamplingParams,
        prompt_ids: Vec<i32>,
    }
    let mut tasks: Vec<WorkerTask> = Vec::with_capacity(spec.roles.len());
    for (idx, role) in spec.roles.iter().enumerate() {
        let mut wp = base_params.clone();
        wp.max_tokens = worker_max_tokens;
        wp.thinking = false;
        wp.has_tools = false;
        wp.json_strict = false;
        wp.json_schema = None;
        wp.priority = role.priority;

        let mut wmsgs: Vec<ChatMessage> = if shared_state_toks.is_some() {
            Vec::new()
        } else {
            shared_messages.clone()
        };
        wmsgs.push(ChatMessage::text(
            "user",
            format!(
                "[Swarm Specialist: {}]\n{}\nGive a focused, concise analysis for the shared task above (respond in the user's language).",
                role.title, role.instruction
            ),
        ));
        let (mut pids, _) = state.tok.apply_chat_template_multimodal(&wmsgs, false);
        if let Some(ref st_toks) = shared_state_toks {
            let suffix = if pids.first() == Some(&0) && !st_toks.is_empty() {
                &pids[1..]
            } else {
                &pids[..]
            };
            let mut combined = Vec::with_capacity(st_toks.len() + shared_tail_toks.len() + suffix.len());
            combined.extend_from_slice(st_toks);
            combined.extend_from_slice(&shared_tail_toks);
            combined.extend_from_slice(suffix);
            pids = combined;
        }
        tasks.push(WorkerTask {
            idx,
            id: role.id.clone(),
            title: role.title.clone(),
            params: wp,
            prompt_ids: pids,
        });
    }

    let wave_size = state
        .sched
        .recommended_fanout_wave_size(tasks.len(), worker_max_tokens as usize + 256, None);
    state.events.publish(
        "swarm_slash_start",
        format!(
            "{{\"swarm_id\":\"{}\",\"specialists\":{},\"wave_size\":{},\"shared_tokens\":{}}}",
            json_escape(&swarm_id),
            tasks.len(),
            wave_size,
            shared_tokens_count
        ),
    );

    let mut ordered_outputs: Vec<Option<(String, String, String)>> = vec![None; tasks.len()];
    let mut worker_comp_tokens: u32 = 0;

    for chunk in tasks.chunks(wave_size) {
        let (tx, rx) = mpsc::channel::<(usize, String, String, String, u32, usize, f64)>();
        thread::scope(|s| {
            for wt in chunk {
                let tx_w = tx.clone();
                let sid_ref = swarm_id.as_str();
                s.spawn(move || {
                    let tb = Instant::now();
                    let sys_split = compute_sys_prefix_split_pos(&wt.prompt_ids);
                    let lease = match state.sched.acquire_slot_tagged(&wt.params, &wt.prompt_ids, true, plugin) {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = tx_w.send((
                                wt.idx,
                                wt.id.clone(),
                                wt.title.clone(),
                                format!("(worker unavailable: {:?})", e),
                                0,
                                0,
                                tb.elapsed().as_secs_f64() * 1e3,
                            ));
                            return;
                        }
                    };
                    let cached = lease.prefix_match.matched_tokens;
                    let mut dec = Utf8StreamDecoder::default();
                    let mut raw_text = String::new();
                    let (ct, _) = run_generation_with_idle(
                        state,
                        lease,
                        wt.prompt_ids.clone(),
                        Vec::new(),
                        &wt.params,
                        sys_split,
                        false,
                        &[],
                        |tok| {
                            if tok == TOKEN_THINK_END || tok == tokenizer::TOK_THINK_START {
                                return true;
                            }
                            let piece = dec.push_bytes(state.tok.decode_token_bytes_slice(tok));
                            if !piece.is_empty() {
                                raw_text.push_str(&piece);
                            }
                            true
                        },
                        || true,
                        || true,
                    );
                    raw_text.push_str(&dec.finish());
                    let cleaned = strip_dsml_no_tools_content(&raw_text);
                    let ms = tb.elapsed().as_secs_f64() * 1e3;
                    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                    state.events.publish(
                        "swarm_slash_branch_done",
                        format!(
                            "{{\"swarm_id\":\"{}\",\"id\":\"{}\",\"cached_tokens\":{},\"completion_tokens\":{},\"wall_ms\":{:.1}}}",
                            json_escape(sid_ref),
                            json_escape(&wt.id),
                            cached,
                            ct,
                            ms
                        ),
                    );
                    let _ = tx_w.send((wt.idx, wt.id.clone(), wt.title.clone(), cleaned, ct, cached, ms));
                });
            }
            drop(tx);
            while let Ok((idx, id, title, content, ct, cached, ms)) = rx.recv() {
                worker_comp_tokens = worker_comp_tokens.saturating_add(ct);
                emit_prog(&format!(
                    "[WenFeng Swarm] ✓ [{title}] done ({ct} tok, {cached} cached, {ms:.0}ms)\n"
                ));
                if idx < ordered_outputs.len() {
                    ordered_outputs[idx] = Some((id, title, content));
                }
            }
        });
    }

    // Release temporary shared KV snapshot before Coordinator synthesis runs.
    drop(temp_guard);

    let worker_results: Vec<(String, String, String)> = ordered_outputs
        .into_iter()
        .flatten()
        .collect();
    let workers_ms = t0.elapsed().as_secs_f64() * 1e3;
    emit_prog(&format!(
        "[WenFeng Swarm] Synthesizing final answer ({} specialists completed in {workers_ms:.0}ms)...\n",
        worker_results.len()
    ));
    state.events.publish(
        "swarm_slash_done",
        format!(
            "{{\"swarm_id\":\"{}\",\"specialists\":{},\"worker_completion_tokens\":{},\"workers_wall_ms\":{:.1}}}",
            json_escape(&swarm_id),
            worker_results.len(),
            worker_comp_tokens,
            workers_ms
        ),
    );

    // Build Coordinator messages: retain prior conversation context + replace final user turn with synthesis prompt.
    let mut synth_messages: Vec<ChatMessage> = if messages.len() > 1 {
        messages[..messages.len() - 1].to_vec()
    } else {
        Vec::new()
    };
    synth_messages.push(ChatMessage::text(
        "user",
        build_swarm_synthesis_prompt(&spec.task, &worker_results),
    ));

    Ok(SwarmSlashWorkersResult {
        synth_messages,
        progress_trace,
        worker_comp_tokens,
    })
}

/// Handles `POST /v1/chat/completions` when the user invokes `/swarm ...` directly in chat.
/// Streams live specialist progress in `reasoning_content` and streams the Coordinator's
/// synthesized final answer into `content` (both SSE `stream=true` and JSON `stream=false`).
fn handle_chat_completions_swarm_slash(
    stream: &mut TcpStream,
    state: &AppState,
    resolved_model: &str,
    plugin: PluginBinding,
    messages: &[ChatMessage],
    spec: &SwarmSlashSpec,
    base_params: &SamplingParams,
    is_stream: bool,
    include_usage: bool,
) -> std::io::Result<()> {
    let req_id = next_unique_id("chatcmpl-swarm");
    let model = json_escape(resolved_model);

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut role_sent = false;
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);

        let emit_delta = |field: &str, text: &str, role_sent: &mut bool| -> bool {
            if text.is_empty() || io_failed.get() {
                return !io_failed.get();
            }
            for slice in split_utf8_chunks(text, SSE_TOOL_ARGS_CHUNK_BYTES) {
                let role_pfx = if !*role_sent {
                    *role_sent = true;
                    "\"role\":\"assistant\","
                } else {
                    ""
                };
                let chunk = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"{field}\":\"{}\"}},\"finish_reason\":null}}]}}",
                    unix_ts(),
                    json_escape(slice)
                );
                if write_sse_data(&mut stream_cell.borrow_mut(), &chunk).is_err() {
                    io_failed.set(true);
                    return false;
                }
            }
            true
        };

        let wres = match run_swarm_slash_workers(state, plugin, messages, spec, base_params, |line| {
            let _ = emit_delta("reasoning_content", line, &mut role_sent);
        }) {
            Ok(r) => r,
            Err(e) => {
                let err_ev = format!(
                    "{{\"error\":{{\"message\":\"Swarm dispatch failed: {}\",\"type\":\"server_error\",\"code\":\"swarm_error\"}}}}",
                    json_escape(&format!("{e:?}"))
                );
                let _ = write_sse_data(&mut stream_cell.borrow_mut(), &err_ev);
                let _ = finish_sse(&mut stream_cell.borrow_mut());
                return Ok(());
            }
        };
        if io_failed.get() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        let mut synth_params = base_params.clone();
        synth_params.priority = RequestPriority::Critical;
        synth_params.thinking = false;
        synth_params.has_tools = false;
        let (synth_ids, _) = state.tok.apply_chat_template_multimodal(&wres.synth_messages, false);
        let prompt_len = synth_ids.len();
        let sys_split = compute_sys_prefix_split_pos(&synth_ids);
        let lease = match state.sched.acquire_slot_tagged(&synth_params, &synth_ids, true, plugin) {
            Ok(l) => l,
            Err(e) => {
                let err_ev = format!(
                    "{{\"error\":{{\"message\":\"Coordinator slot unavailable: {}\",\"type\":\"server_error\",\"code\":\"swarm_error\"}}}}",
                    json_escape(&format!("{e:?}"))
                );
                let _ = write_sse_data(&mut stream_cell.borrow_mut(), &err_ev);
                let _ = finish_sse(&mut stream_cell.borrow_mut());
                return Ok(());
            }
        };
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&synth_params.stop);
        let mut hit_stop = false;
        let mut tool_parser = StreamToolParser::new_suppress();

        let (synth_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            synth_ids,
            Vec::new(),
            &synth_params,
            sys_split,
            false,
            &[],
            |tok| {
                if tok == TOKEN_THINK_END || tok == tokenizer::TOK_THINK_START {
                    return true;
                }
                let piece = ans_dec.push_bytes(state.tok.decode_token_bytes_slice(tok));
                if piece.is_empty() {
                    return true;
                }
                let (emit, stopped) = stop_flt.push(&piece);
                if stopped {
                    hit_stop = true;
                }
                let (prose, _) = tool_parser.push_content(&emit);
                if !prose.is_empty() && !emit_delta("content", &prose, &mut role_sent) {
                    return false;
                }
                !stopped
            },
            || {
                if write_sse_keepalive_openai_chat(&mut stream_cell.borrow_mut(), &req_id, &model).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || !io_failed.get() && peer_socket_alive(&stream_cell.borrow()),
        );
        if aborted || io_failed.get() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut wire_ok = true;
        let mut tail = ans_dec.finish();
        tail.push_str(&stop_flt.finish());
        if wire_ok && !tail.is_empty() {
            let (prose, _) = tool_parser.push_content(&tail);
            wire_ok = emit_delta("content", &prose, &mut role_sent);
        }
        let hit_length = !hit_stop && synth_toks >= synth_params.max_tokens;
        let (f_prose, _) = tool_parser.finish_with_length(hit_length);
        if wire_ok {
            wire_ok = emit_delta("content", &f_prose, &mut role_sent);
        }

        let finish_reason = if hit_length { "length" } else { "stop" };
        let done_chunk = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}",
            unix_ts()
        );
        if wire_ok {
            wire_ok = write_sse_data(&mut stream_cell.borrow_mut(), &done_chunk).is_ok();
        }
        if wire_ok && include_usage {
            let total_comp = wres.worker_comp_tokens.saturating_add(synth_toks);
            let usage_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{total_comp},\"total_tokens\":{}}}}}",
                unix_ts(),
                prompt_len + total_comp as usize
            );
            wire_ok = write_sse_data(&mut stream_cell.borrow_mut(), &usage_chunk).is_ok();
        }
        if wire_ok && write_sse_data(&mut stream_cell.borrow_mut(), "[DONE]").is_ok() {
            let _ = finish_sse(&mut stream_cell.borrow_mut());
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }

    // Non-streaming `/swarm` response (standard OpenAI JSON)
    let wres = match run_swarm_slash_workers(state, plugin, messages, spec, base_params, |_| {}) {
        Ok(r) => r,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let mut synth_params = base_params.clone();
    synth_params.priority = RequestPriority::Critical;
    synth_params.thinking = false;
    synth_params.has_tools = false;
    let (synth_ids, _) = state.tok.apply_chat_template_multimodal(&wres.synth_messages, false);
    let prompt_len = synth_ids.len();
    let sys_split = compute_sys_prefix_split_pos(&synth_ids);
    let lease = match state.sched.acquire_slot_tagged(&synth_params, &synth_ids, true, plugin) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let mut ans_dec = Utf8StreamDecoder::default();
    let mut stop_flt = StopFilter::new(&synth_params.stop);
    let mut hit_stop = false;
    let mut raw_content = String::new();
    let (synth_toks, _) = run_generation_with_idle(
        state,
        lease,
        synth_ids,
        Vec::new(),
        &synth_params,
        sys_split,
        false,
        &[],
        |tok| {
            if tok == TOKEN_THINK_END || tok == tokenizer::TOK_THINK_START {
                return true;
            }
            let piece = ans_dec.push_bytes(state.tok.decode_token_bytes_slice(tok));
            if piece.is_empty() {
                return true;
            }
            let (emit, stopped) = stop_flt.push(&piece);
            if stopped {
                hit_stop = true;
            }
            raw_content.push_str(&emit);
            !stopped
        },
        || true,
        || true,
    );
    raw_content.push_str(&ans_dec.finish());
    raw_content.push_str(&stop_flt.finish());
    let content = strip_dsml_no_tools_content(&raw_content);
    let hit_length = !hit_stop && synth_toks >= synth_params.max_tokens;
    let finish_reason = if hit_length { "length" } else { "stop" };
    let total_comp = wres.worker_comp_tokens.saturating_add(synth_toks);
    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
    let resp = format!(
        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\",\"reasoning_content\":\"{}\"}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{total_comp},\"total_tokens\":{}}}}}",
        unix_ts(),
        json_escape(&content),
        json_escape(wres.progress_trace.trim_end()),
        prompt_len + total_comp as usize
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_context_analyze(stream: &mut TcpStream, _state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "text", "missing_parameter", "missing 'text'");
    };
    let tau = val
        .get("tau_noise_bpb")
        .and_then(|v| v.as_f64())
        .map(|x| (x as f32).clamp(2.5, 7.8))
        .unwrap_or(DEFAULT_NOISE_TAU_BPB);
    let include_cleaned = val
        .get("include_cleaned")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rep = strip_ambient_noise(text, tau);
    let resp = if include_cleaned {
        let eval = rep.bloom.evaluate(&[]);
        format!(
            "{{\"original_bytes\":{},\"cleaned_bytes\":{},\"removed_bytes\":{},\"noise_shed_ratio\":{:.4},\"structured_ratio\":{:.4},\"noise_spans_removed\":{},\"spill\":{},\"cleaned_text\":\"{}\"}}",
            rep.original_bytes,
            rep.cleaned_bytes,
            rep.removed_bytes,
            rep.noise_shed_ratio,
            rep.structured_ratio,
            rep.noise_spans_removed,
            eval.to_json(),
            json_escape(&rep.cleaned_text)
        )
    } else {
        rep.to_summary_json()
    };
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_context_distill(stream: &mut TcpStream, _state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "text", "missing_parameter", "missing 'text'");
    };
    let target_bytes = val
        .get("target_bytes")
        .and_then(|v| v.as_f64())
        .map(|x| (x.max(256.0) as usize).min(16 * 1024 * 1024))
        .unwrap_or(65536);
    let include_text = val
        .get("include_text")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let mut query_symbols = Vec::new();
    if let Some(arr) = val.get("query_symbols").and_then(|v| v.as_arr()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                query_symbols.push(s.to_string());
            }
        }
    }
    let rep = distill_context_fail_closed(text, target_bytes, &query_symbols);
    send_http(stream, "200 OK", "application/json", &rep.to_json(include_text))
}

fn handle_plugins_route(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let query = val
        .get("query")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| extract_routing_query_text(&val));
    let min_score = val
        .get("threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.24)
        .clamp(0.0, 2.0);
    let reg = state.plugins.lock().unwrap();
    let (selected, _, ranked) = reg.route_auto_model(&query, &state.sched.cfg.model_name, min_score);
    let overlaps = reg.overlap_warnings(0.42);
    drop(reg);
    let cands_j: Vec<String> = ranked
        .iter()
        .map(|c| {
            let mt: Vec<String> = c.matched_terms.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let nh: Vec<String> = c.negative_hits.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            format!(
                "{{\"name\":\"{}\",\"score\":{:.4},\"matched_terms\":[{}],\"negative_hits\":[{}]}}",
                json_escape(&c.name),
                c.score,
                mt.join(","),
                nh.join(",")
            )
        })
        .collect();
    let ov_j: Vec<String> = overlaps
        .iter()
        .map(|w| {
            format!(
                "{{\"plugin_a\":\"{}\",\"plugin_b\":\"{}\",\"jaccard\":{:.3}}}",
                json_escape(&w.plugin_a),
                json_escape(&w.plugin_b),
                w.jaccard
            )
        })
        .collect();
    let resp = format!(
        "{{\"selected_model\":\"{}\",\"threshold\":{:.2},\"candidates\":[{}],\"overlap_warnings\":[{}]}}",
        json_escape(&selected),
        min_score,
        cands_j.join(","),
        ov_j.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugins_list(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let reg = state.plugins.lock().unwrap();
    let loras_json: Vec<String> = reg
        .list_loras()
        .iter()
        .map(|m| {
            let ta = &m.trust_audit;
            format!(
                "{{\"id\":{},\"name\":\"{}\",\"path\":\"{}\",\"rank\":{},\"alpha\":{:.3},\"first_layer\":{},\"last_layer\":{},\"targets\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"trust_audit\":{{\"max_fro_norm\":{:.4},\"mean_fro_norm\":{:.4},\"p95_fro_norm\":{:.4},\"max_layer\":{},\"max_tgt_id\":{},\"clamped_targets\":{},\"risk_level\":\"{}\"}},\"description\":\"{}\"}}",
                m.id, json_escape(&m.name), json_escape(&m.path), m.rank, m.alpha,
                m.first_layer, m.last_layer, m.target_count, m.late_layer_swa_fork, m.gpu_bytes,
                ta.max_fro_norm, ta.mean_fro_norm, ta.p95_fro_norm, ta.max_layer, ta.max_tgt_id, ta.clamped_targets, ta.risk_level,
                json_escape(&m.routing.description)
            )
        })
        .collect();
    let glps_json: Vec<String> = reg
        .list_glps()
        .iter()
        .map(|m| {
            format!(
                "{{\"id\":{},\"name\":\"{}\",\"path\":\"{}\",\"version\":{},\"default_alpha\":{:.3},\"relu_mode\":{},\"first_layer\":{},\"last_layer\":{},\"layers\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"description\":\"{}\"}}",
                m.id, json_escape(&m.name), json_escape(&m.path), m.version, m.default_alpha,
                m.relu_mode, m.first_layer, m.last_layer, m.layer_count, m.late_layer_swa_fork, m.gpu_bytes,
                json_escape(&m.routing.description)
            )
        })
        .collect();
    let models_json: Vec<String> = reg
        .active_model_ids(&state.sched.cfg.model_name)
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let ov_json: Vec<String> = reg
        .overlap_warnings(0.42)
        .iter()
        .map(|w| {
            format!(
                "{{\"plugin_a\":\"{}\",\"plugin_b\":\"{}\",\"jaccard\":{:.3}}}",
                json_escape(&w.plugin_a),
                json_escape(&w.plugin_b),
                w.jaccard
            )
        })
        .collect();
    let resp = format!(
        "{{\"loras\":[{}],\"glps\":[{}],\"active_models\":[{}],\"overlap_warnings\":[{}]}}",
        loras_json.join(","),
        glps_json.join(","),
        models_json.join(","),
        ov_json.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugin_lora_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let Some(path) = val.get("path").and_then(|v| v.as_str()) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "path", "missing_parameter", "missing 'path'");
    };
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("ultra");
    let scale = match val.get("scale") {
        None | Some(JsonVal::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && (x as f32).is_finite() => Some(x as f32),
            _ => return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "scale", "invalid_parameter", "scale must be a finite number"),
        },
    };
    let max_fro_norm = match val.get("max_fro_norm") {
        None | Some(JsonVal::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x > 0.0 && (x as f32).is_finite() && (x as f32) > 0.0 => Some(x as f32),
            _ => return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "max_fro_norm", "invalid_parameter", "max_fro_norm must be a finite number > 0"),
        },
    };
    match load_lora_into_state_with_clamp(state, name, path, scale, max_fro_norm) {
        Ok((m, ms)) => {
            if let Some(rm) = parse_routing_meta_from_json(&val) {
                state.plugins.lock().unwrap().set_lora_routing_meta(&m.name, rm);
            }
            let ta = &m.trust_audit;
            let resp = format!(
                "{{\"status\":\"loaded\",\"id\":{},\"name\":\"{}\",\"rank\":{},\"alpha\":{:.3},\"first_layer\":{},\"last_layer\":{},\"targets\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"trust_audit\":{{\"max_fro_norm\":{:.4},\"mean_fro_norm\":{:.4},\"p95_fro_norm\":{:.4},\"max_layer\":{},\"max_tgt_id\":{},\"clamped_targets\":{},\"risk_level\":\"{}\"}},\"load_ms\":{:.2}}}",
                m.id, json_escape(&m.name), m.rank, m.alpha, m.first_layer, m.last_layer,
                m.target_count, m.late_layer_swa_fork, m.gpu_bytes,
                ta.max_fro_norm, ta.mean_fro_norm, ta.p95_fro_norm, ta.max_layer, ta.max_tgt_id, ta.clamped_targets, ta.risk_level,
                ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_structured_error(stream, "400 Bad Request", "invalid_request_error", "path", "plugin_load_error", &e),
    }
}

fn handle_plugin_lora_unload(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let key = val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| val.get("id").and_then(|v| v.as_f64()).map(|n| (n as i32).to_string()))
        .unwrap_or_default();
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let Some(target) = state.plugins.lock().unwrap().lookup_lora(&key) else {
        return send_structured_error(stream, "404 Not Found", "invalid_request_error", "name", "plugin_not_found", "lora adapter not found");
    };
    // #24: Gracefully wait up to 2s for active requests holding this LoRA to finish; reject with
    // 409 Conflict if still in-flight so no running request ever silently falls back mid-generation.
    let drain_dl = Instant::now() + Duration::from_secs(2);
    while state.sched.inflight_lora_count(target.id) > 0 && Instant::now() < drain_dl {
        thread::sleep(Duration::from_millis(25));
    }
    let active = state.sched.inflight_lora_count(target.id);
    if active > 0 {
        let msg = format!("lora '{}' has {} active in-flight request(s); retry unload once drained", target.name, active);
        return send_structured_error(stream, "409 Conflict", "invalid_request_error", "name", "plugin_in_use", &msg);
    }
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx.send(GpuCommand::UnloadLora { adapter_id: target.id, reply_tx }).is_err() {
            return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", "gpu coordinator channel closed");
        }
        match reply_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", &e),
            Err(_) => return send_structured_error(stream, "504 Gateway Timeout", "server_error", "", "timeout", "4-node LoRA unload timeout"),
        }
    }
    let removed = state.plugins.lock().unwrap().remove_lora(&target.id.to_string()).unwrap_or(target);
    let resp = format!(
        "{{\"status\":\"unloaded\",\"id\":{},\"name\":\"{}\",\"freed_bytes\":{}}}",
        removed.id, json_escape(&removed.name), removed.gpu_bytes
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugin_glp_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let Some(path) = val.get("path").and_then(|v| v.as_str()) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "path", "missing_parameter", "missing 'path'");
    };
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("uncensored");
    let alpha = match val.get("alpha").and_then(|v| v.as_f64()) {
        Some(x) if !x.is_finite() => {
            return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "alpha", "invalid_parameter", "alpha must be finite");
        }
        Some(x) => Some(x as f32),
        None => None,
    };
    match load_glp_into_state(state, name, path, alpha) {
        Ok((m, ms)) => {
            if let Some(rm) = parse_routing_meta_from_json(&val) {
                state.plugins.lock().unwrap().set_glp_routing_meta(&m.name, rm);
            }
            let resp = format!(
                "{{\"status\":\"loaded\",\"id\":{},\"name\":\"{}\",\"version\":{},\"default_alpha\":{:.3},\"relu_mode\":{},\"first_layer\":{},\"last_layer\":{},\"layers\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"load_ms\":{:.2}}}",
                m.id, json_escape(&m.name), m.version, m.default_alpha, m.relu_mode,
                m.first_layer, m.last_layer, m.layer_count, m.late_layer_swa_fork, m.gpu_bytes, ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_structured_error(stream, "400 Bad Request", "invalid_request_error", "path", "plugin_load_error", &e),
    }
}

fn handle_plugin_glp_unload(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_structured_error(stream, "400 Bad Request", "invalid_request_error", "body", "invalid_json", "invalid json");
    };
    let key = val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| val.get("id").and_then(|v| v.as_f64()).map(|n| (n as i32).to_string()))
        .unwrap_or_default();
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let Some(target) = state.plugins.lock().unwrap().lookup_glp(&key) else {
        return send_structured_error(stream, "404 Not Found", "invalid_request_error", "name", "plugin_not_found", "glp profile not found");
    };
    // #24: Gracefully wait up to 2s for active requests holding this GLP profile to finish; reject
    // with 409 Conflict if still in-flight so no running request silently falls back mid-generation.
    let drain_dl = Instant::now() + Duration::from_secs(2);
    while state.sched.inflight_glp_count(target.id) > 0 && Instant::now() < drain_dl {
        thread::sleep(Duration::from_millis(25));
    }
    let active = state.sched.inflight_glp_count(target.id);
    if active > 0 {
        let msg = format!("glp '{}' has {} active in-flight request(s); retry unload once drained", target.name, active);
        return send_structured_error(stream, "409 Conflict", "invalid_request_error", "name", "plugin_in_use", &msg);
    }
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx.send(GpuCommand::UnloadGlp { profile_id: target.id, reply_tx }).is_err() {
            return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", "gpu coordinator channel closed");
        }
        match reply_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return send_structured_error(stream, "500 Internal Server Error", "server_error", "", "engine_error", &e),
            Err(_) => return send_structured_error(stream, "504 Gateway Timeout", "server_error", "", "timeout", "4-node GLP unload timeout"),
        }
    }
    let removed = state.plugins.lock().unwrap().remove_glp(&target.id.to_string()).unwrap_or(target);
    let resp = format!(
        "{{\"status\":\"unloaded\",\"id\":{},\"name\":\"{}\",\"freed_bytes\":{}}}",
        removed.id, json_escape(&removed.name), removed.gpu_bytes
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn dispatch_http_request(
    write_stream: &mut TcpStream,
    state: &AppState,
    req: &ParsedHttpRequest,
) -> std::io::Result<()> {
    let method = req.method.as_str();
    let path = req.path.as_str();
    let body = req.body.as_str();
    if !check_request_auth(path, method, req.auth_token.as_deref()) {
        return send_http(
            write_stream,
            "401 Unauthorized",
            "application/json",
            "{\"error\":{\"message\":\"Missing or invalid API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
        );
    }
    match (method, path) {
        ("HEAD", "/health") => {
            // HEAD must agree with GET on liveness degradation.
            let workers_alive = state.sched.metrics.cluster_workers_alive.load(Ordering::Relaxed);
            let (status_line, _) = health_status(state.gpu_tx.is_some(), workers_alive);
            send_http_head_only(write_stream, status_line, "application/json")
        }
        ("HEAD", "/v1/models") => send_http_head_only(write_stream, "200 OK", "application/json"),
        ("HEAD", "/metrics") => send_http_head_only(write_stream, "200 OK", "text/plain; version=0.0.4"),
        ("GET", "/health") => handle_health(write_stream, state),
        ("GET", "/metrics") => handle_metrics(write_stream, state),
        ("GET", "/v1/models") => handle_models(write_stream, state),
        ("GET", "/v1/plugins") => handle_plugins_list(write_stream, state),
        ("POST", "/v1/plugins/route") => handle_plugins_route(write_stream, state, body),
        ("POST", "/v1/context/analyze") => handle_context_analyze(write_stream, state, body),
        ("POST", "/v1/context/distill") => handle_context_distill(write_stream, state, body),
        ("GET", "/v1/events") => handle_events_sse(write_stream, state, &req.query),
        ("GET", "/v1/cache/pins") => handle_cache_pins_list(write_stream, state),
        ("POST", "/v1/cache/pin") => handle_cache_pin(write_stream, state, body),
        ("POST", "/v1/cache/unpin") => handle_cache_unpin(write_stream, state, body),
        ("POST", "/v1/state/fanout") | ("POST", "/v1/swarm/fanout") => {
            handle_state_fanout(write_stream, state, body)
        }
        ("GET", "/v1/state/saved") => handle_state_saved(write_stream),
        ("POST", "/v1/chat/completions") => handle_chat_completions(write_stream, state, body),
        ("POST", "/v1/completions") => handle_completions(write_stream, state, body),
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => handle_tokenize(write_stream, state, body),
        ("POST", "/v1/messages") => handle_anthropic_messages(write_stream, state, body),
        ("POST", "/v1/messages/count_tokens") => handle_anthropic_count_tokens(write_stream, state, body),
        ("POST", "/v1/responses") => handle_responses_api(write_stream, state, body),
        ("GET", p) if p.starts_with("/v1/responses/") => {
            let rid = &p["/v1/responses/".len()..];
            if rid.is_empty() || rid.contains('/') {
                send_structured_error(write_stream, "400 Bad Request", "invalid_request_error", "response_id", "invalid_parameter", "invalid response id")
            } else {
                handle_responses_get(write_stream, state, rid)
            }
        }
        ("DELETE", p) if p.starts_with("/v1/responses/") => {
            let rid = &p["/v1/responses/".len()..];
            if rid.is_empty() || rid.contains('/') {
                send_structured_error(write_stream, "400 Bad Request", "invalid_request_error", "response_id", "invalid_parameter", "invalid response id")
            } else {
                handle_responses_delete(write_stream, state, rid)
            }
        }
        ("POST", "/v1/nll") => handle_nll(write_stream, state, body),
        ("POST", "/v1/probe/hidden") => handle_probe_hidden(write_stream, state, body),
        ("POST", "/v1/plugins/lora/load") => handle_plugin_lora_load(write_stream, state, body),
        ("POST", "/v1/plugins/lora/unload") => handle_plugin_lora_unload(write_stream, state, body),
        ("POST", "/v1/plugins/glp/load") => handle_plugin_glp_load(write_stream, state, body),
        ("POST", "/v1/plugins/glp/unload") => handle_plugin_glp_unload(write_stream, state, body),
        ("POST", "/v1/state/snapshot") => handle_state_snapshot(write_stream, state, body),
        ("POST", "/v1/state/fork") => handle_state_fork(write_stream, state, body),
        ("POST", "/v1/state/load") => handle_state_load(write_stream, state, body),
        ("POST", "/v1/state/unload") => handle_state_unload(write_stream, state, None, body),
        ("DELETE", p) if p.starts_with("/v1/state/") => {
            let sid = &p["/v1/state/".len()..];
            handle_state_unload(write_stream, state, Some(sid), body)
        }
        ("POST", p) if p.starts_with("/v1/state/") && p.ends_with("/save") => {
            match p.strip_prefix("/v1/state/").and_then(|s| s.strip_suffix("/save")) {
                Some(sid) if !sid.is_empty() && !sid.contains('/') => {
                    handle_state_save(write_stream, state, sid, body)
                }
                _ => send_structured_error(
                    write_stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "state_id",
                    "invalid_parameter",
                    "missing or invalid state_id in /v1/state/{state_id}/save",
                ),
            }
        }
        ("OPTIONS", _) => send_http(write_stream, "204 No Content", "text/plain", ""),
        _ => send_structured_error(write_stream, "404 Not Found", "invalid_request_error", "", "not_found", "not found"),
    }
}

fn handle_connection(stream: TcpStream, state: Arc<AppState>, _guard: ActiveConnGuard) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        handle_connection_inner(stream, state);
    }))
    .map_err(|_| {
        CONN_IS_HEAD.with(|c| c.set(false));
        CONN_KEEP_ALIVE.with(|c| c.set(false));
        eprintln!("[WenFeng Serve] RECOVERED outer panic in HTTP connection worker");
    });
}

fn handle_connection_inner(stream: TcpStream, state: Arc<AppState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));
    let Ok(mut write_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let max_body = http_max_body_bytes();
    for req_idx in 0..KEEP_ALIVE_MAX_REQS {
        CONN_IS_HEAD.with(|c| c.set(false));
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            return;
        }
        let idle_secs = if req_idx == 0 { HTTP_HEADER_TIMEOUT_SECS } else { KEEP_ALIVE_IDLE_SECS };
        let header_deadline = Instant::now() + Duration::from_secs(idle_secs);
        let Ok(timeout_stream) = reader.get_ref().try_clone() else {
            return;
        };
        let mut set_timeout = |dur: Duration| {
            let _ = timeout_stream.set_read_timeout(Some(dur));
        };
        let mut send_continue = || -> std::io::Result<()> {
            write_stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            write_stream.flush()
        };
        let req = match read_http_request_bounded(
            &mut reader,
            max_body,
            Some(header_deadline),
            Some(Duration::from_secs(HTTP_BODY_TIMEOUT_SECS)),
            &mut set_timeout,
            &mut send_continue,
        ) {
            HttpReadResult::Ok(mut r) => {
                r.keep_alive = r.keep_alive
                    && (req_idx + 1 < KEEP_ALIVE_MAX_REQS)
                    && !SHUTDOWN_REQUESTED.load(Ordering::Relaxed);
                r
            }
            HttpReadResult::BadRequest(msg) => {
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                let body = structured_error_body("invalid_request_error", "", "invalid_request", msg);
                let _ = send_http(&mut write_stream, "400 Bad Request", "application/json", &body);
                return;
            }
            HttpReadResult::TooLarge => {
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                let msg = format!("payload exceeds {} MiB limit", max_body / (1024 * 1024));
                let body = structured_error_body("invalid_request_error", "body", "payload_too_large", &msg);
                let _ = send_http(&mut write_stream, "413 Payload Too Large", "application/json", &body);
                return;
            }
            HttpReadResult::Closed => return,
        };
        CONN_KEEP_ALIVE.with(|c| c.set(req.keep_alive));
        CONN_IS_HEAD.with(|c| c.set(req.method == "HEAD"));
        CONN_SSE_STARTED.with(|c| c.set(false));
        let dispatched = {
            IN_FLIGHT_HTTP_REQS.fetch_add(1, Ordering::AcqRel);
            let _req_guard = InFlightReqGuard;
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch_http_request(&mut write_stream, &state, &req)
            }))
        };
        match dispatched {
            Ok(Ok(())) => {
                if !CONN_KEEP_ALIVE.with(|c| c.get()) {
                    break;
                }
            }
            Ok(Err(_)) => break,
            Err(_) => {
                eprintln!("[WenFeng Serve] RECOVERED panic in HTTP handler ({} {})", req.method, req.path);
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                if !CONN_SSE_STARTED.with(|c| c.get()) {
                    let body = structured_error_body("server_error", "", "internal_error", "internal server error");
                    let _ = send_http(&mut write_stream, "500 Internal Server Error", "application/json", &body);
                }
                break;
            }
        }
    }
}

pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let tok_path = format!("{}/tokenizer.json", cfg.model_dir);
    let tok = Arc::new(BpeTokenizer::from_file(&tok_path)?);
    let json_vocab = Arc::new(JsonVocabTable::from_tokenizer(&tok));
    let shield_vocab = Arc::new(GlpShieldVocab::from_tokenizer(&tok));
    let bind = cfg.bind_addr.clone();
    let mode_lbl = cfg.mode.label();
    let max_c = cfg.max_concurrency;
    let dry = cfg.dry_verify;
    let cluster_cfg = cfg.cluster.clone();

    let model_dir_for_gpu = cfg.model_dir.clone();
    let sched = BatchScheduler::new(cfg);
    let (gpu_tx, has_vision) = if !dry {
        if let Some(cc) = cluster_cfg {
            let engine = ResidentClusterEngine::boot(&cc)?;
            sched.record_post_boot_mem_baseline();
            let hv = engine.has_vision();
            let tx = spawn_gpu_coordinator(
                engine,
                Arc::clone(&sched.kv_pool),
                Arc::clone(&sched.metrics),
                Arc::clone(&json_vocab),
                Arc::clone(&shield_vocab),
                Arc::clone(&tok),
                model_dir_for_gpu,
            );
            let tx_wake = tx.clone();
            sched.set_reclaim_waker(Arc::new(move || {
                let _ = tx_wake.send(GpuCommand::ReclaimMemory);
            }));
            (Some(tx), hv)
        } else {
            return Err("Live serve requires --cluster (or pass --dry-verify for scheduler-only tests)".into());
        }
    } else {
        (None, false)
    };

    let gpu_telemetry = Arc::new(std::sync::Mutex::new(probe_gpu_telemetry_once()));
    {
        let gt_bg = Arc::clone(&gpu_telemetry);
        let metrics_bg = Arc::clone(&sched.metrics);
        let _ = thread::Builder::new().name("wenfeng-telemetry".into()).spawn(move || {
            let mut stuck_clk_streak = 0u32;
            let mut last_relock = Instant::now() - Duration::from_secs(60);
            let mut idle_ticks = 0u32;
            loop {
                let sleep_secs = if idle_ticks >= 5 { 60 } else { 2 };
                thread::sleep(Duration::from_secs(sleep_secs));
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let tot = metrics_bg.requests_total.load(Ordering::Relaxed);
                    let fin = metrics_bg
                        .requests_completed
                        .load(Ordering::Relaxed)
                        .saturating_add(metrics_bg.requests_aborted.load(Ordering::Relaxed));
                    let active_now = tot.saturating_sub(fin);
                    if active_now > 0 {
                        idle_ticks = 0;
                    } else {
                        idle_ticks = idle_ticks.saturating_add(1).min(100);
                    }
                    let snap = probe_gpu_telemetry_once();
                    // Detect GB10 EC-mailbox stuck GPU clock bug (500-850 MHz under active load) & auto-relock!
                    if active_now > 0 {
                        if let Some(clk) = snap.gpu_clock_mhz {
                            if clk > 0 && clk <= 900 {
                                stuck_clk_streak = stuck_clk_streak.saturating_add(1);
                                if stuck_clk_streak >= 3 && last_relock.elapsed() >= Duration::from_secs(30) {
                                    last_relock = Instant::now();
                                    let max_c = std::env::var("WENFENG_GPU_MAX_CLK_MHZ")
                                        .ok()
                                        .and_then(|s| s.parse::<u32>().ok())
                                        .unwrap_or(2200)
                                        .clamp(300, 2200);
                                    eprintln!("[WenFeng ClockGuard] WARN: GPU clock stuck at {clk} MHz under load — re-applying -lgc {max_c},{max_c}");
                                    let _ = std::process::Command::new("nvidia-smi")
                                        .env("LC_ALL", "C")
                                        .args(["-lgc", &format!("{max_c},{max_c}")])
                                        .stdout(std::process::Stdio::null())
                                        .stderr(std::process::Stdio::null())
                                        .status();
                                }
                            } else {
                                stuck_clk_streak = 0;
                            }
                        }
                    } else {
                        stuck_clk_streak = 0;
                    }
                    if let Some(temp) = snap.gpu_temp_c {
                        if temp >= 85.0 {
                            eprintln!("[WenFeng ThermalGuard] WARN: GPU temperature {:.1}C >= 85C — check GB10 airflow/fan curve!", temp);
                        }
                    }
                    if let Ok(mut g) = gt_bg.lock() {
                        *g = snap;
                    }
                }));
            }
        });
    }

    let state = Arc::new(AppState {
        sched,
        tok,
        gpu_tx,
        has_vision,
        gpu_telemetry,
        plugins: Arc::new(std::sync::Mutex::new(PluginRegistry::new())),
        plugin_op_lock: Arc::new(std::sync::Mutex::new(())),
        response_store: Arc::new(std::sync::Mutex::new(ResponseHistoryStore::new())),
        events: Arc::new(EventBus::new(1024)),
    });

    // Optional startup auto-load of PEFT LoRAs (`WENFENG_LORA_DIR=ultra=/path[,name2=/path2]`)
    // and GLP v1-v4 steering vectors (`WENFENG_GLP_PATH=uncensored=/path.safetensors[@0.7]`).
    if let Ok(spec) = std::env::var("WENFENG_LORA_DIR") {
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, rest) = item.split_once('=').unwrap_or(("ultra", item));
            let (path, sc) = if let Some((p, s)) = rest.rsplit_once('@') {
                (p.trim(), s.trim().parse::<f32>().ok())
            } else {
                (rest.trim(), None)
            };
            match load_lora_into_state(&state, name.trim(), path, sc) {
                Ok((m, ms)) => eprintln!(
                    "[WenFeng Plugin] Auto-loaded LoRA '{}' (id={}, r={}, L{}..L{}, late_swa_fork={}, {:.2} MiB in {:.1} ms)",
                    m.name, m.id, m.rank, m.first_layer, m.last_layer, m.late_layer_swa_fork,
                    m.gpu_bytes as f64 / 1_048_576.0, ms
                ),
                Err(e) => eprintln!("[WenFeng Plugin] WARN: failed to auto-load LoRA '{item}': {e}"),
            }
        }
    }
    if let Ok(spec) = std::env::var("WENFENG_GLP_PATH") {
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, rest) = item.split_once('=').unwrap_or(("uncensored", item));
            let (path, al) = if let Some((p, s)) = rest.rsplit_once('@') {
                (p.trim(), s.trim().parse::<f32>().ok())
            } else {
                (rest.trim(), None)
            };
            match load_glp_into_state(&state, name.trim(), path, al) {
                Ok((m, ms)) => eprintln!(
                    "[WenFeng Plugin] Auto-loaded GLP '{}' (id={}, v{}, relu={}, alpha={:.2}, L{}..L{}, {:.2} MiB in {:.1} ms)",
                    m.name, m.id, m.version, m.relu_mode, m.default_alpha, m.first_layer, m.last_layer,
                    m.gpu_bytes as f64 / 1_048_576.0, ms
                ),
                Err(e) => eprintln!("[WenFeng Plugin] WARN: failed to auto-load GLP '{item}': {e}"),
            }
        }
    }
    let max_http_conns = std::env::var("WENFENG_MAX_HTTP_CONNS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(16, 4096))
        .unwrap_or(256);
    SHUTDOWN_REQUESTED.store(false, Ordering::Relaxed);
    install_shutdown_signal_handlers();
    let listener = TcpListener::bind(&bind).map_err(|e| format!("bind {bind}: {e}"))?;
    let _ = listener.set_nonblocking(true);
    println!(
        "[WenFeng Serve] listening on http://{bind} | mode={mode_lbl} | max_concurrency={max_c} | max_http_conns={max_http_conns} | keep_alive=on | vocab={} | live_gpu={} | vision={} | dry_verify={dry}",
        state.tok.vocab_size(), state.gpu_tx.is_some(), state.has_vision
    );
    // #25: Explicit startup warning when listening on a non-loopback interface without auth / plugin root
    let is_loopback = bind.starts_with("127.0.0.1:")
        || bind.starts_with("[::1]:")
        || bind.starts_with("localhost:");
    if !is_loopback {
        let has_api = std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty()).is_some();
        let has_adm = std::env::var("WENFENG_ADMIN_KEY").ok().filter(|s| !s.trim().is_empty()).is_some();
        let has_root = std::env::var("WENFENG_PLUGIN_ROOT").ok().filter(|s| !s.trim().is_empty()).is_some();
        if !has_api || !has_adm || !has_root {
            eprintln!(
                "[WenFeng Security WARN] Non-loopback bind ({bind}) with open defaults: WENFENG_API_KEY={} WENFENG_ADMIN_KEY={} WENFENG_PLUGIN_ROOT={}. For untrusted networks, bind 127.0.0.1 or set WENFENG_API_KEY, WENFENG_ADMIN_KEY, and WENFENG_PLUGIN_ROOT.",
                if has_api { "set" } else { "UNSET" },
                if has_adm { "set" } else { "UNSET" },
                if has_root { "set" } else { "UNSET" },
            );
        }
    }
    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            let drain_secs = std::env::var("WENFENG_SHUTDOWN_DRAIN_SECS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(45)
                .clamp(5, 300);
            eprintln!("[WenFeng Serve] Shutdown signal received; stopping new accepts and draining in-flight HTTP requests (up to {drain_secs}s)...");
            let drain_dl = Instant::now() + Duration::from_secs(drain_secs);
            while IN_FLIGHT_HTTP_REQS.load(Ordering::Acquire) > 0 && Instant::now() < drain_dl {
                thread::sleep(Duration::from_millis(50));
            }
            if let Some(ref tx) = state.gpu_tx {
                let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
                let _ = tx.send(GpuCommand::GracefulShutdown(ack_tx));
                let _ = ack_rx.recv_timeout(Duration::from_secs(10));
            }
            eprintln!(
                "[WenFeng Serve] Graceful drain finished (in_flight_reqs={}, open_conns={}); exiting cleanly.",
                IN_FLIGHT_HTTP_REQS.load(Ordering::Acquire),
                ACTIVE_HTTP_CONNS.load(Ordering::Acquire)
            );
            break;
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let prev = ACTIVE_HTTP_CONNS.fetch_add(1, Ordering::AcqRel);
                if prev >= max_http_conns {
                    ACTIVE_HTTP_CONNS.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let cors = cors_headers();
                    let body = structured_error_body("server_error", "", "connection_limit", "http connection limit reached, retry shortly");
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
                let st = Arc::clone(&state);
                let guard = ActiveConnGuard;
                if let Err(e) = thread::Builder::new()
                    .name("wenfeng-http".into())
                    .spawn(move || handle_connection(stream, st, guard))
                {
                    eprintln!("[WenFeng Serve] thread spawn err: {e}");
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => eprintln!("[WenFeng Serve] accept err: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stop_filter_streaming_and_exact_trim() {
        let stops = vec!["STOP_HERE".to_string(), "END".to_string()];
        let mut f = StopFilter::new(&stops);
        let mut out = String::new();
        for tok in ["Hello ", "wor", "ld ", "STO", "P_HE", "RE extra"] {
            let (e, hit) = f.push(tok);
            out.push_str(&e);
            if hit { break; }
        }
        out.push_str(&f.finish());
        assert_eq!(out, "Hello world ");
    }

    // ---- Validator fail-closed + top_p=0 (issue #19) ----

    #[test]
    fn test_validate_sampling_top_p_and_json_schema() {
        // top_p=0 is valid OpenAI ([0,1]); out-of-range still rejected.
        let ok0 = crate::json::parse_json(r#"{"top_p":0}"#).unwrap();
        assert!(validate_sampling_request(&ok0, false).is_ok());
        let ok1 = crate::json::parse_json(r#"{"top_p":1}"#).unwrap();
        assert!(validate_sampling_request(&ok1, false).is_ok());
        for bad in [r#"{"top_p":-0.1}"#, r#"{"top_p":1.5}"#, r#"{"top_p":"0.5"}"#] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
        // json_schema: schema:null / scalar / missing now rejected at validation time.
        for bad in [
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":null}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":"nope"}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s"}}}"#,
        ] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
        // A supported flat schema still passes validation.
        let ok = crate::json::parse_json(
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}}}"#,
        ).unwrap();
        assert!(validate_sampling_request(&ok, false).is_ok());
    }

    // ---- Fanout `json_schema` fail-closed via the strict validator ----

    #[test]
    fn test_resolve_fanout_json_schema_fail_closed() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        // Non-json_schema directive: unchanged — no schema, generic strict JSON.
        assert!(resolve_fanout_json_schema(&p(r#"{"type":"json_object"}"#))
            .unwrap()
            .is_none());
        // Missing schema → fail-closed Err (never silently degrades).
        let e = resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"name":"s"}}"#,
        ))
        .unwrap_err();
        assert!(e.starts_with("Missing json_schema"), "{e}");
        // `schema:null` / scalar schema → Err (validate_strict non-object check).
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":null}}"#
        ))
        .is_err());
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","schema":"nope"}"#
        ))
        .is_err());
        // Allowlist: unenforced keyword (`pattern`) → Err naming the keyword.
        let e = resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"string","pattern":"^x"}},"required":["a"]}}}"#,
        ))
        .unwrap_err();
        assert!(e.contains("'pattern' is not supported"), "{e}");
        // Supported flat schema → Ok(Some) with the strict engine active;
        // top-level `schema` fallback (fanout precedence) accepted identically.
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"integer"}},"required":["a"]}}}"#
        ))
        .unwrap()
        .is_some());
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}"#
        ))
        .unwrap()
        .is_some());
        // Root `$ref` into a local `$defs` subtree stays accepted (target is
        // strictly validated, not just dereferenced).
        assert!(resolve_fanout_json_schema(&p(
            r##"{"type":"json_schema","json_schema":{"schema":{"$ref":"#/$defs/S","$defs":{"S":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}}}}"##
        ))
        .unwrap()
        .is_some());
        // External/unresolvable `$ref` → Err.
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"$ref":"https://example.com/s.json"}}}"#
        ))
        .is_err());
    }

    // ---- Issues #78 & #79: strict pin TTL / wave concurrency & unified state/cache error envelope ----

    #[test]
    fn test_parse_bounded_positive_int_and_cache_pin_ttl_strict() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        assert_eq!(parse_bounded_positive_int(None, "ttl_secs", PIN_TTL_MAX_SECS).unwrap(), None);
        assert_eq!(parse_bounded_positive_int(Some(&p("null")), "pin_ttl_secs", PIN_TTL_MAX_SECS).unwrap(), None);
        assert_eq!(parse_bounded_positive_int(Some(&p("1")), "ttl_secs", PIN_TTL_MAX_SECS).unwrap(), Some(1));
        assert_eq!(parse_bounded_positive_int(Some(&p("604800")), "ttl_secs", PIN_TTL_MAX_SECS).unwrap(), Some(604800));
        assert_eq!(parse_bounded_positive_int(Some(&p("600.0")), "ttl_secs", PIN_TTL_MAX_SECS).unwrap(), Some(600));
        assert_eq!(parse_bounded_positive_int(Some(&p("32")), "max_wave_concurrency", FANOUT_MAX_WAVE_CONCURRENCY).unwrap(), Some(32));
        for bad in ["0", "-5", "604801", "999999999999", "\"abc\"", "1.5", "true", "[]", "{}"] {
            let v = p(bad);
            let (param, msg) = parse_bounded_positive_int(Some(&v), "ttl_secs", PIN_TTL_MAX_SECS).unwrap_err();
            assert_eq!(param, "ttl_secs", "{bad}");
            assert!(msg.contains("1..=604800"), "{bad} -> {msg}");
        }
        for bad in ["0", "33", "-1", "32.5", "1.5"] {
            let v = p(bad);
            let (param, msg) = parse_bounded_positive_int(Some(&v), "max_wave_concurrency", FANOUT_MAX_WAVE_CONCURRENCY).unwrap_err();
            assert_eq!(param, "max_wave_concurrency", "{bad}");
            assert!(msg.contains("1..=32"), "{bad} -> {msg}");
        }
        assert_eq!(resolve_cache_pin_ttl_secs(&p("{}")).unwrap(), 1800);
        assert_eq!(resolve_cache_pin_ttl_secs(&p(r#"{"ttl_secs":null}"#)).unwrap(), 1800);
        assert_eq!(resolve_cache_pin_ttl_secs(&p(r#"{"ttl_secs":600}"#)).unwrap(), 600);
        assert_eq!(resolve_cache_pin_ttl_secs(&p(r#"{"pin_ttl_secs":604800}"#)).unwrap(), 604800);
        for (body, param) in [
            (r#"{"ttl_secs":0}"#, "ttl_secs"),
            (r#"{"ttl_secs":-5}"#, "ttl_secs"),
            (r#"{"ttl_secs":604801}"#, "ttl_secs"),
            (r#"{"ttl_secs":"abc"}"#, "ttl_secs"),
            (r#"{"ttl_secs":1.5}"#, "ttl_secs"),
            (r#"{"pin_ttl_secs":604801}"#, "pin_ttl_secs"),
        ] {
            let (got_param, msg) = resolve_cache_pin_ttl_secs(&p(body)).unwrap_err();
            assert_eq!(got_param, param, "{body}");
            assert!(msg.contains("1..=604800"), "{body} -> {msg}");
        }
    }

    #[test]
    fn test_issue79_state_pin_error_envelope_structured_shape() {
        let (st1, ty1, p1, c1, m1) = state_pin_error_envelope(&StatePinError::InvalidRequest(
            "prefix pinning requires at least 128 tokens (1 prefix block)".into(),
        ));
        assert_eq!((st1, ty1, p1, c1), ("400 Bad Request", "invalid_request_error", "messages", "invalid_parameter"));
        assert_eq!(m1, "prefix pinning requires at least 128 tokens (1 prefix block)");

        let (st2, ty2, p2, c2, m2) = state_pin_error_envelope(&StatePinError::NotFound("st_nope".into()));
        assert_eq!((st2, ty2, p2, c2), ("404 Not Found", "invalid_request_error", "state_id", "state_not_found"));
        assert!(m2.contains("st_nope"));

        let (st3, ty3, p3, c3, _) = state_pin_error_envelope(&StatePinError::TooManyHandles {
            max_handles: 64,
            protected_states: 64,
        });
        assert_eq!((st3, ty3, p3, c3), ("503 Service Unavailable", "server_error", "state_id", "state_handle_limit"));
    }

    // ---- Responses `text.format` fail-closed matrix (issue #19) ----

    #[test]
    fn test_resolve_format_directive_matrix() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        // Missing text / format:null / non-object text / non-JSON type — callers do
        // nothing (behavior unchanged on both endpoints).
        for s in [
            "{}",
            r#"{"text":null}"#,
            r#"{"text":{"format":null}}"#,
            r#"{"text":42}"#,
            r#"{"text":{"format":{"type":"text"}}}"#,
            r#"{"text":{"format":{}}}"#,
        ] {
            assert!(
                matches!(resolve_format_directive(&p(s), true), FormatDirective::NotSet),
                "{s} must be NotSet"
            );
        }
        // json_object — strict generic JSON, no schema involved (unchanged).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_object"}}}"#), true),
            FormatDirective::GenericJson(_)
        ));
        // json_schema with the schema key missing entirely — schema None (the exact
        // input that used to silently serve generic JSON 200; responses now 400s).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_schema"}}}"#), true),
            FormatDirective::JsonSchema { schema: None, .. }
        ));
        // json_schema wrapper present but inner schema missing — also None.
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","json_schema":{"name":"s"}}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: None, .. }
        ));
        // schema:null / scalar must still resolve to Some (rejected downstream as a
        // non-object schema — existing 400 behavior preserved).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":null}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Null), .. }
        ));
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":"nope"}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Str(_)), .. }
        ));
        // A valid flat schema resolves to Some(object).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}}}}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        // Precedence when both fields are present (malformed coexistence): responses
        // prefers top-level `schema`; chat prefers `json_schema.schema`. Both endpoints
        // read `response_format`, so the coexistence fixture lives there.
        let both = p(
            r#"{"response_format":{"type":"json_schema","schema":{"type":"object"},"json_schema":{"name":"s","schema":"inner"}}}"#,
        );
        assert!(matches!(
            resolve_format_directive(&both, true),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        assert!(matches!(
            resolve_format_directive(&both, false),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Str(_)), .. }
        ));
        // Responses falls back to `response_format` when `text.format` is absent
        // (alias behavior unchanged).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"response_format":{"type":"json_schema","schema":{"type":"object"}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        // Chat endpoint never looks at `text.format` (unchanged).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_object"}}}"#), false),
            FormatDirective::NotSet
        ));
    }

    // ---- Tools element shape validation (issue #19) ----

    #[test]
    fn test_validate_tools_element_shape() {
        // Accepted shapes: OpenAI wrapped, flat, and Anthropic-style (name at top level).
        for ok in [
            r#"{"tools":[{"type":"function","function":{"name":"f1","parameters":{"type":"object"}}}]}"#,
            r#"{"tools":[{"name":"f1","description":"d"}]}"#,
            r#"{"tools":[{"type":"function","namespace":{"name":"ns"},"function":{"name":"f1"}}]}"#,
            r#"{"tools":[]}"#,
            r#"{"tools":null}"#,
        ] {
            let v = crate::json::parse_json(ok).unwrap();
            assert!(validate_sampling_request(&v, false).is_ok(), "{ok} must be accepted");
        }
        // Malformed elements must fail closed (400), not be interpolated into the prompt.
        for bad in [
            r#"{"tools":[1,2]}"#,
            r#"{"tools":["get_weather"]}"#,
            r#"{"tools":[{}]}"#,
            r#"{"tools":[{"type":"function"}]}"#,
            r#"{"tools":[{"type":"function","function":{}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":""}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":42}}]}"#,
            r#"{"tools":[{"type":"function","function":null,"name":"x"}]}"#,
            r#"{"tools":[{"name":"ok"},{"description":"missing name"}]}"#,
        ] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn test_parse_structured_tool_calls() {
        let raw = r#"{"tool_calls":[{"name":"get_cluster_temp","arguments":{"rank":2}}]}"#;
        let parsed = parse_model_tool_calls(raw, &[]).expect("should parse JSON");
        let formatted = format_openai_tool_calls(&parsed.calls, "call_test", true);
        assert!(formatted.contains("\"index\":0"));
        assert!(formatted.contains("\"id\":\"call_test_0\""));
        assert!(formatted.contains("\"name\":\"get_cluster_temp\""));
        assert!(formatted.contains("\"arguments\":\"{\\\"rank\\\":2}\""));
        assert_eq!(parsed.residual_content, None);
    }

    #[test]
    fn test_parse_dsml_all_variants_and_residual() {
        // Variant 1: `<｜DSML｜ calls>` with leading prose + parallel invokes + typed params
        let raw1 = concat!(
            "好的，我先执行命令。\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜invoke name=\"run_pwsh\">\n",
            "<｜DSML｜parameter name=\"command\" string=\"true\">echo hello</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"timeout\" string=\"false\">30</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"read_file\">\n",
            "<｜DSML｜parameter name=\"path\" string=\"true\">/etc/hostname</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜ calls>"
        );
        let p1 = parse_model_tool_calls(raw1, &[]).expect("should parse fullwidth DSML calls");
        assert_eq!(p1.calls.len(), 2);
        assert_eq!(p1.calls[0].name, "run_pwsh");
        assert_eq!(p1.calls[0].arguments_json, r#"{"command":"echo hello","timeout":30}"#);
        assert_eq!(p1.calls[1].name, "read_file");
        assert_eq!(p1.calls[1].arguments_json, r#"{"path":"/etc/hostname"}"#);
        assert_eq!(p1.residual_content.as_deref(), Some("好的，我先执行命令。"));

        // Variant 2: `<dsml:function_calls>` + self-closing invoke
        let raw2 = r#"<dsml:function_calls><dsml:invoke name="get_status" /></dsml:function_calls>"#;
        let p2 = parse_model_tool_calls(raw2, &[]).expect("should parse <dsml:>");
        assert_eq!(p2.calls.len(), 1);
        assert_eq!(p2.calls[0].name, "get_status");
        assert_eq!(p2.calls[0].arguments_json, "{}");

        // Variant 3: Hybrid `<｜DSML｜ calls>{"tool_calls":[...]}</｜DSML｜ calls>`
        let raw3 = r#"<｜DSML｜ calls>{"tool_calls":[{"name":"query_db","arguments":{"sql":"SELECT 1"}}]}</｜DSML｜ calls>"#;
        let p3 = parse_model_tool_calls(raw3, &[]).expect("should parse hybrid DSML+JSON");
        assert_eq!(p3.calls.len(), 1);
        assert_eq!(p3.calls[0].name, "query_db");

        // Variant 4: Legacy `<｜tool▁calls▁begin｜>`
        let raw4 = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>ping\n```json\n{\"host\":\"127.0.0.1\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let p4 = parse_model_tool_calls(raw4, &[]).expect("should parse legacy tool_calls_begin");
        assert_eq!(p4.calls.len(), 1);
        assert_eq!(p4.calls[0].name, "ping");
        assert_eq!(p4.calls[0].arguments_json, r#"{"host":"127.0.0.1"}"#);
    }

    #[test]
    fn test_reasoning_effort_opt_in_and_explicit_override() {
        assert!(!resolve_thinking_flag(None, None, false));
        assert!(!resolve_thinking_flag(None, Some(""), false));
        assert!(!resolve_thinking_flag(None, Some("none"), false));
        assert!(!resolve_thinking_flag(None, Some("off"), false));
        assert!(!resolve_thinking_flag(None, Some("disabled"), false));
        assert!(resolve_thinking_flag(None, Some("minimal"), false));
        assert!(resolve_thinking_flag(None, Some("low"), false));
        assert!(resolve_thinking_flag(None, Some("medium"), false));
        assert!(resolve_thinking_flag(None, Some("high"), false));
        assert!(resolve_thinking_flag(None, Some("xhigh"), false));
        assert!(resolve_thinking_flag(None, Some("max"), false));

        assert!(!resolve_thinking_flag(Some(false), Some("high"), false));
        assert!(resolve_thinking_flag(Some(true), Some("none"), false));

        assert_eq!(map_reasoning_effort("none"), 0);
        assert_eq!(map_reasoning_effort("low"), 25);
        assert_eq!(map_reasoning_effort("medium"), 50);
        assert_eq!(map_reasoning_effort("high"), 85);
        assert_eq!(map_reasoning_effort("xhigh"), 85);
        assert_eq!(map_reasoning_effort("max"), 100);
    }

    #[test]
    fn test_tool_choice_and_image_detection() {
        let v_none = parse_json(r#"{"tool_choice":"none","tools":[{"type":"function","function":{"name":"f1"}}]}"#).unwrap();
        assert_eq!(parse_tool_choice(&v_none), ToolChoiceMode::None);
        let mut msgs = vec![ChatMessage::text("user", "hi")];
        let (has_t, _) = configure_tools_for_request(&v_none, &mut msgs);
        assert!(!has_t);
        assert!(msgs[0].role == "system" && msgs[0].content.contains("## Tools") && msgs[0].content.contains("f1"));
        assert!(msgs[1].role == "user" && msgs[1].content.contains("tool_choice=\"none\""));

        let v_fn = parse_json(r#"{"tool_choice":{"type":"function","function":{"name":"run_pwsh"}}}"#).unwrap();
        assert_eq!(parse_tool_choice(&v_fn), ToolChoiceMode::Function("run_pwsh".into()));

        let v_img = parse_json(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"desc"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}]}"#).unwrap();
        assert!(request_has_image_input(&v_img));
        let v_txt = parse_json(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#).unwrap();
        assert!(!request_has_image_input(&v_txt));
    }

    #[test]
    fn test_plugin_registry_aliases_and_late_layer_swa_fork_salts() {
        let mut reg = PluginRegistry::new();
        let base = "DeepSeek-V4.1-Flash";
        // Base stock resolves with kv_salt=0, swa_tag=0
        let (m0, b0) = reg.resolve_model(base, base).expect("base stock");
        assert_eq!(m0, base);
        assert_eq!(b0, PluginBinding::default());
        assert!(reg.resolve_model("DeepSeek-V4.1-Flash-ultra", base).is_none());

        // Register a Late-Layer LoRA (L30..L37 -> first_layer=30 > 20 -> kv_salt MUST be 0!)
        let lora_bundle = wenfeng_model::plugins::LoadedLoraBundle {
            name: "ultra".into(),
            path: "/tmp/ultra".into(),
            rank: 32,
            alpha: 32.0,
            scale: 1.0,
            first_layer: 30,
            last_layer: 37,
            targets: Vec::new(),
            trust_audit: wenfeng_model::plugins::LoraTrustAudit::default(),
        };
        let lid = reg.alloc_lora_slot("ultra").unwrap();
        assert_eq!(lid, 1);
        reg.register_lora(lid, &lora_bundle);

        let (_, bu) = reg.resolve_model("DeepSeek-V4.1-Flash-ultra", base).expect("ultra alias");
        assert_eq!(bu.lora_id, 1);
        assert_eq!(bu.glp_id, 0);
        assert_eq!(bu.kv_salt, 0, "Late-layer LoRA L30..37 must share 100% of 1M CSA2 KV!");
        assert_ne!(bu.swa_tag, 0);

        // Register an Early-Layer GLP (L12..L35 -> first_layer=12 <= 20 -> kv_salt MUST be non-zero!)
        let glp_bundle = wenfeng_model::plugins::LoadedGlpBundle {
            name: "uncensored".into(),
            path: "/tmp/glp.safetensors".into(),
            version: 4,
            default_alpha: 0.7,
            relu_mode: true,
            first_layer: 12,
            last_layer: 35,
            layers: Vec::new(),
        };
        let gid = reg.alloc_glp_slot("uncensored").unwrap();
        reg.register_glp(gid, &glp_bundle, 0.7);

        let (_, bg) = reg.resolve_model("DeepSeek-V4.1-Flash-uncensored", base).expect("uncensored alias");
        assert_eq!(bg.lora_id, 0);
        assert_eq!(bg.glp_id, 1);
        assert_ne!(bg.kv_salt, 0, "Early-layer GLP L12..35 must isolate CSA2 KV tree!");

        // Combined 4-in-1 alias + explicit composition syntax
        let (_, bc) = reg.resolve_model("DeepSeek-V4.1-Flash-ultra-uncensored", base).expect("combo alias");
        assert_eq!(bc.lora_id, 1);
        assert_eq!(bc.glp_id, 1);
        assert_ne!(bc.kv_salt, 0);

        let (_, be) = reg.resolve_model("DeepSeek-V4.1-Flash+lora:ultra@0.5+glp:uncensored@0.9", base).expect("explicit");
        assert_eq!(be.lora_id, 1);
        assert!((be.lora_scale - 0.5).abs() < 1e-5);
        assert_eq!(be.glp_id, 1);
        assert!((be.glp_alpha - 0.9).abs() < 1e-5);
        assert_ne!(be.swa_tag, bc.swa_tag);

        let models = reg.active_model_ids(base);
        assert!(models.contains(&"DeepSeek-V4.1-Flash".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-ultra".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-uncensored".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-ultra-uncensored".to_string()));

        // LoRA-only `uncensored` (no GLP loaded) must resolve `<base>-uncensored` instead of 404!
        let mut reg_lora_only = PluginRegistry::default();
        let unc_lora = wenfeng_model::plugins::LoadedLoraBundle {
            name: "uncensored".to_string(),
            path: "/tmp/dwm-v2-prod".to_string(),
            rank: 10,
            alpha: 10.0,
            scale: 1.0,
            first_layer: 10,
            last_layer: 35,
            targets: Vec::new(),
            trust_audit: wenfeng_model::plugins::LoraTrustAudit::default(),
        };
        let ulid = reg_lora_only.alloc_lora_slot("uncensored").unwrap();
        reg_lora_only.register_lora(ulid, &unc_lora);
        let (canon, bl_only) = reg_lora_only
            .resolve_model("DeepSeek-V4.1-Flash-uncensored", base)
            .expect("LoRA-only uncensored alias must resolve");
        assert_eq!(canon, "DeepSeek-V4.1-Flash-uncensored");
        assert_eq!(bl_only.lora_id, 1);
        assert_eq!(bl_only.glp_id, 0);
        assert_ne!(bl_only.kv_salt, 0);
    }

    #[test]
    fn test_request_cache_salt_isolation() {
        let v_none = parse_json(r#"{"model":"DeepSeek-V4.1-Flash"}"#).unwrap();
        let v_a = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","cache_salt":"run-a-001"}"#).unwrap();
        let v_b = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","cache_salt":"run-b-002"}"#).unwrap();
        let v_k = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","prompt_cache_key":"tenant-42"}"#).unwrap();
        let mut p_none = PluginBinding::default();
        let mut p_a1 = PluginBinding::default();
        let mut p_a2 = PluginBinding::default();
        let mut p_b = PluginBinding::default();
        let mut p_k = PluginBinding::default();
        apply_request_cache_salt(&v_none, &mut p_none);
        apply_request_cache_salt(&v_a, &mut p_a1);
        apply_request_cache_salt(&v_a, &mut p_a2);
        apply_request_cache_salt(&v_b, &mut p_b);
        apply_request_cache_salt(&v_k, &mut p_k);
        assert_eq!(p_none.kv_salt, 0);
        assert_ne!(p_a1.kv_salt, 0);
        assert_eq!(p_a1.kv_salt, p_a2.kv_salt, "identical cache_salt must match for warm replay");
        assert_ne!(p_a1.kv_salt, p_b.kv_salt, "distinct cache_salt must isolate prefix cache");
        assert_ne!(p_a1.kv_salt, p_k.kv_salt);
    }

    #[test]
    fn test_p0_security_hardening_regression() {
        // P0 #2: Multi-byte UTF-8 model names straddling byte 19 must NEVER panic!
        let reg = PluginRegistry::new();
        assert!(reg.resolve_model("aaaaaaaaaaaaaaaaaa中", "DeepSeek-V4.1-Flash").is_none());
        assert!(reg.resolve_model("中中中中中中中", "DeepSeek-V4.1-Flash").is_none());

        // P0 #3: 20,000 nested '[' must cleanly return Err instead of stack-overflowing!
        let deep = "[".repeat(20_000) + &"]".repeat(20_000);
        assert!(parse_json(&deep).is_err());

        // P0 #4a: PNG invalid bit_depth=255 rejected cleanly
        let mut bad_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bad_png.extend_from_slice(&13u32.to_be_bytes());
        bad_png.extend_from_slice(b"IHDR");
        bad_png.extend_from_slice(&1000u32.to_be_bytes());
        bad_png.extend_from_slice(&1000u32.to_be_bytes());
        bad_png.extend_from_slice(&[255, 6, 0, 0, 0]);
        bad_png.extend_from_slice(&[0, 0, 0, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_png).is_err());

        // P0 #4b: GIF oversized 65535x65535 frame rejected cleanly before LZW alloc
        let mut bad_gif = b"GIF89a".to_vec();
        bad_gif.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0]); // 1x1 logical screen
        bad_gif.push(0x2C); // Image Descriptor
        bad_gif.extend_from_slice(&[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0]); // 65535x65535 frame!
        bad_gif.extend_from_slice(&[2, 0, 0x3B]);
        assert!(img_decode::decode_image_rgb8(&bad_gif).is_err());

        // P0 #4c: Progressive JPEG with ns=0 or se=64 rejected cleanly without panic
        let mut bad_jpg = vec![0xFF, 0xD8];
        // SOF2 (progressive) 8x8 1 component
        bad_jpg.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // SOS with ns=0
        bad_jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x06, 0, 0, 0, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_jpg).is_err());
        let mut bad_jpg_se = vec![0xFF, 0xD8];
        bad_jpg_se.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        bad_jpg_se.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 1, 64, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_jpg_se).is_err());

        // P1 #26: HTTP smuggling (CL+TE), duplicate CL, invalid CL rejected as BadRequest
        let cl_te = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&cl_te[..])), HttpReadResult::BadRequest(_)));
        let dup_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&dup_cl[..])), HttpReadResult::BadRequest(_)));
        let bad_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&bad_cl[..])), HttpReadResult::BadRequest(_)));
        // RFC 9112 field-name whitespace / obs-fold / trailing-garbage variants must not bypass CL+TE checks.
        let ws_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length : 5\r\n\r\nhello";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&ws_cl[..])), HttpReadResult::BadRequest(_)));
        let ws_te = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding : chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&ws_te[..])), HttpReadResult::BadRequest(_)));
        let obs_fold = b"GET /v1/models HTTP/1.1\r\nX-A: 1\r\n Content-Length: 5\r\n\r\nhello";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&obs_fold[..])), HttpReadResult::BadRequest(_)));
        let bad_trailer = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nnot-a-header\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&bad_trailer[..])), HttpReadResult::BadRequest(_)));
        // Valid chunked with multiple trailers drains cleanly
        let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\nX-Trailer-1: a\r\nX-Trailer-2: b\r\n\r\n";
        match read_http_request(&mut std::io::Cursor::new(&chunked[..])) {
            HttpReadResult::Ok(req) => assert_eq!(req.body, "{}"),
            _ => panic!("valid chunked request with trailers must succeed"),
        }

        // P1 #24: Plugin slot reuse produces distinct generation-mixed swa_tag & kv_salt
        let mut preg = PluginRegistry::new();
        let b1 = wenfeng_model::plugins::LoadedLoraBundle {
            name: "a1".into(), path: "/tmp/a1".into(), rank: 8, alpha: 8.0, scale: 1.0,
            first_layer: 10, last_layer: 30, targets: Vec::new(),
            trust_audit: wenfeng_model::plugins::LoraTrustAudit::default(),
        };
        let id1 = preg.alloc_lora_slot("a1").unwrap();
        preg.register_lora(id1, &b1);
        let (_, bind1) = preg.resolve_model("DeepSeek-V4.1-Flash-a1", "DeepSeek-V4.1-Flash").unwrap();
        preg.remove_lora("a1");
        let id2 = preg.alloc_lora_slot("a2").unwrap();
        assert_eq!(id1, id2);
        let b2 = wenfeng_model::plugins::LoadedLoraBundle { name: "a2".into(), ..b1 };
        preg.register_lora(id2, &b2);
        let (_, bind2) = preg.resolve_model("DeepSeek-V4.1-Flash-a2", "DeepSeek-V4.1-Flash").unwrap();
        assert_ne!(bind1.swa_tag, bind2.swa_tag, "reused plugin slot must get fresh swa_tag");
        assert_ne!(bind1.kv_salt, bind2.kv_salt, "reused plugin slot must get fresh kv_salt");

        // P1 #27: JsonGrammarFsm blocks TOK_EOS while inside `<think>`
        let vtab = JsonVocabTable::from_pieces(&["<s>", "</s>", "{", "}", "</think>"]);
        let fsm = JsonGrammarFsm::new(true, true);
        assert!(fsm.try_step_token(TOKEN_EOS, &vtab).is_none());
        let mask = fsm.build_mask_words(&vtab);
        assert_eq!((mask[0] >> (TOKEN_EOS as usize)) & 1, 0);

        // P1 #28: ThinkingGuard clamps budget_tokens=0 and budget_tokens>=max_tokens (never unlimited!)
        let gcfg = wenfeng_guard::ThinkingGuardConfig::default();
        let mut g_zero = wenfeng_guard::RequestThinkingGuard::new(true, 128, 50, Some(0), &gcfg);
        assert!(g_zero.effective_budget() > 0 && g_zero.effective_budget() < 128);
        let mut tok = 42;
        assert_eq!(g_zero.filter_token(&mut tok), wenfeng_guard::GuardTrigger::BudgetReached);
        assert_eq!(tok, TOKEN_THINK_END);
        let mut g_over = wenfeng_guard::RequestThinkingGuard::new(true, 10, 50, Some(999), &gcfg);
        assert!(g_over.effective_budget() > 0 && g_over.effective_budget() < 10);
        let mut triggered = false;
        for _ in 0..10 {
            let mut t = 42;
            if g_over.filter_token(&mut t) == wenfeng_guard::GuardTrigger::BudgetReached {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "budget_tokens >= max_tokens must still enforce bounded thinking");
    }

    #[test]
    fn test_official_template_parity_tools_namespace_order_and_effort() {
        // P1 #9 & #10: No-system thinking has trailing `\n\n` and `minimal` -> 50
        let mut msgs = vec![ChatMessage::text("user", "hi")];
        apply_explicit_effort_hint(Some("minimal"), true, &mut msgs);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(
            msgs[0].content,
            "Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        );

        // P1 #13 & #14 & #17: Insertion-order JSON, Python spacing, namespace::name + dict description, trailing `\n`
        let req = parse_json(
            r#"{"tools":[{"type":"function","namespace":{"name":"inventory","description":"Warehouse API"},"function":{"name":"lookup","description":"Find SKU","parameters":{"type":"object","properties":{"sku":{"type":"string"},"qty":{"type":"integer"}}}}}]}"#,
        ).unwrap();
        let mut tmsgs = vec![ChatMessage::text("user", "check sku")];
        let (has_t, names) = configure_tools_for_request(&req, &mut tmsgs);
        assert!(has_t);
        assert_eq!(names, vec!["inventory::lookup"]);
        assert!(tmsgs[0].content.ends_with("to invoke tool calls.\n"));
        assert!(tmsgs[0].content.contains("\"name\": \"inventory::lookup\""));
        assert!(tmsgs[0].content.contains("\"description\": \"Warehouse API\\nFind SKU\""));
        // Verify insertion order preserved (`sku` before `qty`)
        let p_sku = tmsgs[0].content.find("\"sku\"").unwrap();
        let p_qty = tmsgs[0].content.find("\"qty\"").unwrap();
        assert!(p_sku < p_qty);

        // Assistant tool_calls preserve exact arg insertion order (`unit` before `city`) and Python spacing
        let tc = parse_json(r#"[{"id":"c1","namespace":"inventory","function":{"name":"lookup","arguments":{"unit":"kg","city":"Tokyo","meta":{"z":1,"a":2}}}}]"#).unwrap();
        let (dsml, ids) = format_dsml_assistant_calls(tc.as_arr().unwrap());
        assert_eq!(ids, vec!["c1"]);
        assert!(dsml.contains("invoke name=\"inventory::lookup\""));
        assert!(dsml.find("name=\"unit\"").unwrap() < dsml.find("name=\"city\"").unwrap());
        assert!(dsml.contains("{\"z\": 1, \"a\": 2}"));
    }

    #[test]
    fn test_state_save_pins_physical_pages_against_concurrent_unload_and_timeout() {
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident::PREFIX_BLOCK_TOKENS;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 64;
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
        let prompt: Vec<i32> = (1000..1000 + (PREFIX_BLOCK_TOKENS as i32) + 16).collect();
        let lease = sched.acquire_slot(&params, &prompt).unwrap();
        let (snap_id, _) = lease.commit_computed_prefix(&prompt, PREFIX_BLOCK_TOKENS);
        assert!(snap_id.is_some());
        let hashes = lease.slot_prefix_hashes();
        let (state_id, _, _) = sched
            .register_state_from_prefix(hashes, prompt[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        drop(lease);

        let used_before = sched.kv_pool.lock().unwrap().used_pages();
        assert!(used_before > 0);

        // Case 1: While StateSave is in-flight, unloading state_id must NOT unpin pages for LRU eviction!
        let export_lease = sched.get_state_export_lease(&state_id).unwrap();
        let (gpu_tx, gpu_rx) = mpsc::channel::<GpuCommand>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let saver = std::thread::spawn(move || {
            let res = dispatch_state_save_command(export_lease, &gpu_tx, "snap_pin_test", Duration::from_secs(5));
            let _ = done_tx.send(());
            res
        });

        let cmd = gpu_rx.recv().unwrap();
        // Concurrently unload the state handle while GPU save is still running!
        assert_eq!(sched.unload_state(&state_id).unwrap(), PREFIX_BLOCK_TOKENS);
        let evicted_during_save = sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
        assert_eq!(evicted_during_save, 0, "physical pages must remain pinned while StateSave is in flight");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), used_before);

        match cmd {
            GpuCommand::StateSave { reply_tx, .. } => {
                let _ = reply_tx.send(Ok(4096));
            }
            _ => panic!("expected StateSave command"),
        }
        done_rx.recv().unwrap();
        let (saved_toks, saved_bytes) = saver.join().unwrap().unwrap();
        assert_eq!(saved_toks.len(), PREFIX_BLOCK_TOKENS);
        assert_eq!(saved_bytes, 4096);

        // Once StateSave finishes, pages are unpinned and cleanly evictable.
        let evicted_after_save = sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
        assert!(evicted_after_save > 0, "pages must unpin after StateSave completes");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 0);

        // Case 2: On StateSave timeout, pages remain pinned until GPU worker finishes, then reaper unpins!
        let lease2 = sched.acquire_slot(&params, &prompt).unwrap();
        let (snap2, _) = lease2.commit_computed_prefix(&prompt, PREFIX_BLOCK_TOKENS);
        assert!(snap2.is_some());
        let hashes2 = lease2.slot_prefix_hashes();
        let (state_id2, _, _) = sched
            .register_state_from_prefix(hashes2, prompt[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        drop(lease2);

        let export_lease2 = sched.get_state_export_lease(&state_id2).unwrap();
        let (gpu_tx2, gpu_rx2) = mpsc::channel::<GpuCommand>();
        let err = dispatch_state_save_command(export_lease2, &gpu_tx2, "snap_timeout_test", Duration::from_millis(20))
            .unwrap_err();
        assert!(err.contains("timeout"));

        let cmd2 = gpu_rx2.recv().unwrap();
        assert_eq!(sched.unload_state(&state_id2).unwrap(), PREFIX_BLOCK_TOKENS);
        assert_eq!(
            sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000),
            0,
            "timed-out StateSave must stay pinned until GPU worker finishes"
        );
        match cmd2 {
            GpuCommand::StateSave { reply_tx, .. } => {
                let _ = reply_tx.send(Ok(1024));
            }
            _ => panic!("expected StateSave command"),
        }
        // Wait briefly for reaper thread to unpin.
        let mut reclaimed = 0usize;
        for _ in 0..50 {
            reclaimed += sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
            if reclaimed > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(reclaimed > 0, "reaper must unpin pages after timed-out StateSave finishes");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 0);
    }

    #[test]
    fn test_property_fuzz_stop_filter_chunk_invariance_and_response_store() {
        let stops = vec!["END".to_string(), "END_LONG".to_string(), "\n\nUser:".to_string()];
        let full_text = "Alpha beta gamma END_LONG trailing text";
        let mut whole = StopFilter::new(&stops);
        let (mut w_out, w_hit) = whole.push(full_text);
        if !w_hit {
            w_out.push_str(&whole.finish());
        }
        assert!(w_hit);
        assert_eq!(w_out, "Alpha beta gamma ");
        assert_eq!(whole.matched_stop(), Some("END"), "tie at same offset must pick shortest stop");

        // Verify 100% chunk-boundary invariance across step sizes 1..=9
        for step in 1..=9usize {
            let mut f = StopFilter::new(&stops);
            let mut acc = String::new();
            let mut hit = false;
            let bytes = full_text.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() {
                let end = (pos + step).min(bytes.len());
                let (e, st) = f.push(&full_text[pos..end]);
                acc.push_str(&e);
                if st {
                    hit = true;
                    break;
                }
                pos = end;
            }
            if !hit {
                acc.push_str(&f.finish());
            }
            assert_eq!(hit, w_hit);
            assert_eq!(acc, w_out, "StopFilter diverged at chunk size {step}");
            assert_eq!(f.matched_stop(), Some("END"));
        }

        // Verify ResponseHistoryStore chaining, GET, DELETE, and LRU cap
        let mut store = ResponseHistoryStore::new();
        store.insert(
            "resp_1".into(),
            "{\"id\":\"resp_1\"}".into(),
            vec![ChatMessage::text("user", "hi"), ChatMessage::text("assistant", "hello")],
        );
        assert_eq!(store.get_json("resp_1").as_deref(), Some("{\"id\":\"resp_1\"}"));
        assert_eq!(store.get_messages("resp_1").unwrap().len(), 2);
        assert!(store.delete("resp_1"));
        assert!(store.get_json("resp_1").is_none());
    }

    #[test]
    fn test_img_decode_malformed_fuzz_and_deflate_block_cap() {
        // 200 seeded malformed PNG/JPEG/GIF/BMP payloads must NEVER panic
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let headers: [&[u8]; 4] = [
            b"\x89PNG\r\n\x1a\n",
            b"\xFF\xD8\xFF\xE0",
            b"GIF89a",
            b"BM",
        ];
        for i in 0..200usize {
            let hdr = headers[i % 4];
            let mut buf = hdr.to_vec();
            let extra = ((rng >> 16) as usize % 96) + 4;
            for _ in 0..extra {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                buf.push((rng & 0xFF) as u8);
            }
            let _ = crate::img_decode::decode_image_rgb8(&buf);
        }
    }

    #[test]
    fn test_http_expect_continue_deadline_and_literal_image_text_allowed() {
        // 1. Ordinary Chinese text mentioning `[图像]` or `<｜deepseek_image｜>` must NOT trigger 400!
        assert!(!has_image_special_token("这是一个包含 [图像] 标签的中文技术文档"));
        assert!(!has_image_special_token("code referencing <｜deepseek_image｜> literally"));
        assert!(has_image_special_token(&format!("spoofed {IMG_SENTINEL} marker")));

        // 2. Expect: 100-continue triggers callback before reading body
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 11\r\n\r\n{\"a\":\"bcd\"}";
        let mut cur = std::io::Cursor::new(&raw[..]);
        let mut sent_100 = false;
        let res = read_http_request_bounded(
            &mut cur,
            http_max_body_bytes(),
            Some(Instant::now() + Duration::from_secs(5)),
            Some(Duration::from_secs(5)),
            &mut |_| {},
            &mut || {
                sent_100 = true;
                Ok(())
            },
        );
        assert!(sent_100, "Expect: 100-continue must invoke continuation callback");
        match res {
            HttpReadResult::Ok(req) => assert_eq!(req.body, "{\"a\":\"bcd\"}"),
            _ => panic!("expected HttpReadResult::Ok"),
        }

        // 3. Expired Slowloris header wall-clock deadline closes immediately
        let mut cur2 = std::io::Cursor::new(&raw[..]);
        let expired = Instant::now() - Duration::from_millis(1);
        let res2 = read_http_request_bounded(
            &mut cur2,
            http_max_body_bytes(),
            Some(expired),
            Some(Duration::from_secs(5)),
            &mut |_| {},
            &mut || Ok(()),
        );
        assert!(matches!(res2, HttpReadResult::Closed), "expired header deadline must fail closed");
    }

    #[test]
    fn test_responses_function_call_output_and_empty_input() {
        let mut msgs = Vec::new();
        let empty = parse_json("[]").unwrap();
        append_responses_input_messages(&empty, false, &mut msgs).unwrap();
        assert!(msgs.is_empty(), "empty array input must leave messages empty for 400 rejection");

        let empty_s = parse_json("\"\"").unwrap();
        append_responses_input_messages(&empty_s, false, &mut msgs).unwrap();
        assert!(msgs.is_empty(), "empty string input must leave messages empty for 400 rejection");

        let items = parse_json(
            r#"[
                {"role": "user", "content": "Check Tokyo weather"},
                {"type": "function_call", "call_id": "call_99", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": "call_99", "output": "Sunny 24C"}
            ]"#,
        )
        .unwrap();
        append_responses_input_messages(&items, false, &mut msgs).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].dsml_calls.as_deref().unwrap_or("").contains("get_weather"));
        assert_eq!(msgs[1].tool_call_ids, vec!["call_99".to_string()]);
        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("call_99"));
        assert_eq!(msgs[2].content, "Sunny 24C");

        // Multimodal `function_call_output` (array & single-object `input_image`) must decode via
        // Vision Engine rather than dumping raw base64 JSON as literal text (fixes blind tool loops).
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let mm_req = parse_json(&format!(
            r#"{{"input":[
                {{"role":"user","content":"Click login"}},
                {{"type":"function_call","call_id":"call_img","name":"read_image","arguments":"{{\"path\":\"a.png\"}}"}},
                {{"type":"function_call_output","call_id":"call_img","output":[
                    {{"type":"input_text","text":"screenshot captured"}},
                    {{"type":"input_image","image_url":"data:image/png;base64,{png_b64}"}}
                ]}},
                {{"type":"function_call_output","call_id":"call_img2","output":{{"type":"input_image","image_url":"data:image/png;base64,{png_b64}"}}}}
            ]}}"#
        ))
        .unwrap();
        assert!(request_has_image_input(&mm_req), "request_has_image_input must detect images inside function_call_output");
        let mut mm_msgs = Vec::new();
        append_responses_input_messages(mm_req.get("input").unwrap(), true, &mut mm_msgs).unwrap();
        assert_eq!(mm_msgs.len(), 4);
        assert_eq!(mm_msgs[2].role, "tool");
        assert_eq!(mm_msgs[2].images.len(), 1, "array function_call_output must decode 1 image");
        assert!(mm_msgs[2].content.contains("screenshot captured") && mm_msgs[2].content.contains(IMG_SENTINEL));
        assert!(!mm_msgs[2].content.contains("iVBORw0KGgo"), "base64 must NEVER leak as literal text");
        assert_eq!(mm_msgs[3].role, "tool");
        assert_eq!(mm_msgs[3].images.len(), 1, "single-object function_call_output must decode 1 image");
        assert!(mm_msgs[3].content.contains(IMG_SENTINEL));
        // Vision-disabled deployment must fail closed with an error rather than silently blinding the model
        let mut mm_no_vis = Vec::new();
        assert!(append_responses_input_messages(mm_req.get("input").unwrap(), false, &mut mm_no_vis).is_err());

        // Cross-turn cyclic tool-call loop guard (catches `Click RDP` <-> `read_image` death spirals!)
        let click_dsml = "<｜DSML｜function_calls><｜DSML｜invoke name=\"run_command\"><｜DSML｜parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>";
        let img_dsml = "<｜DSML｜function_calls><｜DSML｜invoke name=\"read_image\"><｜DSML｜parameter name=\"path\" string=\"true\">rdp.png</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>";
        let mk_asst = |d: &str| {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(d.to_string());
            a
        };
        let mut loop_msgs = vec![ChatMessage::text("user", "Log into RDP")];
        for cycle in 0..3 {
            loop_msgs.push(mk_asst(click_dsml));
            loop_msgs.push(ChatMessage::text("tool", "ok"));
            if cycle == 1 {
                // Automated time-context injection mid-loop must NOT mask detection!
                loop_msgs.push(ChatMessage::text("user", "<time-context>15:59</time-context>"));
            }
            loop_msgs.push(mk_asst(img_dsml));
            loop_msgs.push(ChatMessage::text("tool", "same screenshot"));
        }
        assert!(matches!(
            detect_cross_turn_tool_loop(&loop_msgs),
            CrossTurnLoopAction::Pivot { period: 2, cycles: 3, .. }
        ));
        // 2 more cycles -> Stage 2 circuit breaker!
        for _ in 0..2 {
            loop_msgs.push(mk_asst(click_dsml));
            loop_msgs.push(ChatMessage::text("tool", "ok"));
            loop_msgs.push(mk_asst(img_dsml));
            loop_msgs.push(ChatMessage::text("tool", "same screenshot"));
        }
        assert!(matches!(
            detect_cross_turn_tool_loop(&loop_msgs),
            CrossTurnLoopAction::Break { period: 2, cycles: 5, .. }
        ));
        // Genuine human user turn immediately resets the guard
        let mut reset_msgs = loop_msgs.clone();
        reset_msgs.push(ChatMessage::text("user", "Please try pressing Enter instead"));
        assert_eq!(detect_cross_turn_tool_loop(&reset_msgs), CrossTurnLoopAction::None);
        // Rotating numeric filenames + plain-text `Current time:` + user-wrapped `<tool_result>` must still trigger!
        let mut rot_msgs = vec![ChatMessage::text("user", "Click RDP")];
        for k in 1..=4 {
            let d = format!("<｜DSML｜function_calls><｜DSML｜invoke name=\"run_command\"><｜DSML｜parameter name=\"cmd\" string=\"true\">click --out rdp6206{k}.png</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>");
            rot_msgs.push(mk_asst(&d));
            rot_msgs.push(ChatMessage::text("user", format!("<tool_result>saved rdp6206{k}.png</tool_result>")));
            rot_msgs.push(ChatMessage::text("user", format!("Current time: 2026-12-29 16:3{k}:00")));
        }
        assert!(matches!(
            detect_cross_turn_tool_loop(&rot_msgs),
            CrossTurnLoopAction::Pivot { period: 1, cycles: 4, .. }
        ));
        // Normal iterative coding (different args each turn) must NEVER trigger
        let norm_msgs = vec![
            ChatMessage::text("user", "Fix tests"),
            mk_asst("<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\"><｜DSML｜parameter name=\"cmd\" string=\"true\">cargo test</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"),
            ChatMessage::text("tool", "1 failed"),
            mk_asst("<｜DSML｜function_calls><｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a.rs</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"),
            ChatMessage::text("tool", "edited"),
            mk_asst("<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\"><｜DSML｜parameter name=\"cmd\" string=\"true\">cargo test</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"),
            ChatMessage::text("tool", "ok"),
        ];
        assert_eq!(detect_cross_turn_tool_loop(&norm_msgs), CrossTurnLoopAction::None);

        // Strict sampling validation rejects out-of-range / wrong-type params cleanly
        let bad_temp = parse_json(r#"{"temperature": 2.5}"#).unwrap();
        assert!(validate_sampling_request(&bad_temp, false).is_err());
        let bad_top_p = parse_json(r#"{"top_p": -0.1}"#).unwrap();
        assert!(validate_sampling_request(&bad_top_p, false).is_err());
        let zero_top_p = parse_json(r#"{"top_p": 0.0}"#).unwrap();
        assert!(validate_sampling_request(&zero_top_p, false).is_ok());
        let bad_mt = parse_json(r#"{"max_tokens": 0}"#).unwrap();
        assert!(validate_sampling_request(&bad_mt, false).is_err());
        let missing_an_mt = parse_json(r#"{"messages": [{"role":"user","content":"hi"}]}"#).unwrap();
        assert!(validate_sampling_request(&missing_an_mt, true).is_err());
        let bad_rf = parse_json(r#"{"response_format": {"type": "xml"}}"#).unwrap();
        assert!(validate_sampling_request(&bad_rf, false).is_err());
        let ok_req = parse_json(r#"{"temperature": 0.7, "top_p": 0.95, "max_tokens": 200000}"#).unwrap();
        assert!(validate_sampling_request(&ok_req, true).is_ok());
        let over_mt = parse_json(r#"{"max_tokens": 200001}"#).unwrap();
        assert!(validate_sampling_request(&over_mt, false).is_err());
        let huge_mt = parse_json(r#"{"max_tokens": 999999}"#).unwrap();
        assert!(validate_sampling_request(&huge_mt, false).is_err());
        let over_mct = parse_json(r#"{"max_completion_tokens": 200001}"#).unwrap();
        assert!(validate_sampling_request(&over_mct, false).is_err());
        // OpenAI `/v1/responses`: max tokens optional; null `max_tokens` must not shadow valid alias.
        let responses_no_max = parse_json(r#"{"model": "base", "input": "hi"}"#).unwrap();
        assert!(validate_sampling_request(&responses_no_max, false).is_ok());
        assert!(validate_sampling_request(&responses_no_max, true).is_err());
        let null_alias = parse_json(r#"{"max_tokens": null, "max_output_tokens": 64}"#).unwrap();
        assert!(validate_sampling_request(&null_alias, false).is_ok());
        // Anthropic `/v1/messages` (`require_max_tokens=true`) must not be bypassed by OpenAI-only aliases.
        assert!(validate_sampling_request(&null_alias, true).is_err());
        let only_null = parse_json(r#"{"max_tokens": null}"#).unwrap();
        assert!(validate_sampling_request(&only_null, true).is_err());
    }

    #[test]
    fn test_state_pin_error_http_mapping_never_500_on_budget_rejection() {
        assert_eq!(
            state_pin_http_status(&StatePinError::InvalidRequest("bad".into())),
            "400 Bad Request"
        );
        assert_eq!(
            state_pin_http_status(&StatePinError::NotFound("st_missing".into())),
            "404 Not Found"
        );
        for err in [
            StatePinError::StateExceedsBudget { requested_tokens: 1_048_576, budget_tokens: 524_288 },
            StatePinError::BudgetExhausted {
                requested_tokens: 128,
                projected_tokens: 256,
                budget_tokens: 128,
                protected_states: 2,
                evicted_states: 0,
            },
            StatePinError::TooManyHandles { max_handles: 64, protected_states: 64 },
            StatePinError::KvPool("KV pool capacity reached during snapshot import".into()),
        ] {
            assert_eq!(
                state_pin_http_status(&err),
                "503 Service Unavailable",
                "budget/capacity rejection must be a clean 503, got: {err}"
            );
        }
        let msg = StatePinError::StateExceedsBudget {
            requested_tokens: 1_048_576,
            budget_tokens: 524_288,
        }
        .to_string();
        assert!(msg.contains("1048576") && msg.contains("524288"));
        assert!(msg.contains("WENFENG_MAX_STATE_PIN_TOKENS"));
    }

    #[test]
    fn test_dsml_scanner_r2c_pending_candidate_only_waiting_state() {
        use crate::{DsmlScanMode, DsmlScanner, DsmlStep};
        let cp_close = format!("<{}｜DSML｜ parameter>", "/");
        let inv_close = format!("<{}｜DSML｜ invoke>", "/");
        let msg = format!("<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">v{cp_close}");
        let mut sc = DsmlScanner::new();
        // Buffer ends exactly at the close-parameter candidate: R2c keeps it
        // pending (the only legal waiting state) instead of guessing.
        match sc.feed(&msg, DsmlScanMode::BufferEnd) {
            DsmlStep::Wait => assert!(
                sc.pending_candidate().is_some(),
                "R2c candidate must be pending at buffer end"
            ),
            other => panic!("expected Wait, got {other:?}"),
        }
        // The structural successor arrives: the candidate resolves and the block
        // completes with the full value intact.
        let full = format!("{msg}{inv_close}");
        match sc.feed(&full, DsmlScanMode::BufferEnd) {
            DsmlStep::Step { calls, block_done, .. } => {
                assert!(block_done);
                assert_eq!(calls.len(), 1);
            }
            other => panic!("expected Step, got {other:?}"),
        }
    }

    #[test]
    fn test_tool_parse_error_wire_envelopes_and_no_retry_header() {
        let f = ToolParseFailure::new(FAIL_BODY_NO_PARAMS, "test detail");
        // OpenAI envelope shape (chat streaming error frame + non-streaming 500 body).
        let body = openai_tool_error_body(&f);
        assert!(body.contains("\"code\":\"tool_parse_error\""));
        assert!(body.contains("server_error"));
        assert!(body.contains(&tool_parse_error_message(&f)));
        let val = parse_json(&body).expect("valid JSON envelope");
        assert!(val.get("error").is_some());
        // Anthropic + responses envelopes carry the same wire code.
        assert!(anthropic_tool_error_body(&f).contains("\"code\":\"tool_parse_error\""));
        assert!(responses_tool_error_body(&f).contains("\"code\":\"tool_parse_error\""));
        // x-should-retry: false header emission over a real socket.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let _ = send_http_no_retry(&mut stream, "500 Internal Server Error", "application/json", "{}");
        });
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        use std::io::Read as _;
        let mut buf = Vec::new();
        conn.read_to_end(&mut buf).unwrap();
        handle.join().unwrap();
        let raw = String::from_utf8_lossy(&buf);
        assert!(raw.starts_with("HTTP/1.1 500"), "status line: {raw}");
        assert!(raw.contains("x-should-retry: false"), "no-retry header missing: {raw}");
    }

    #[test]
    fn test_parse_model_tool_calls_rejects_unclosed_truncated_invoke_and_keeps_tool_choice_none_prefix() {
        let valid = vec!["write_file".to_string()];
        let trunc = "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/a.svg</｜DSML｜ parameter><｜DSML｜ parameter name=\"content\" string=\"true\"><svg>";
        assert!(parse_model_tool_calls(trunc, &valid).is_none(), "unclosed invoke must not produce partial tool calls");

        let full = "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/a.svg</｜DSML｜ parameter><｜DSML｜ parameter name=\"content\" string=\"true\"><svg><rect/></svg></｜DSML｜ parameter></｜DSML｜ invoke>";
        let p = parse_model_tool_calls(full, &valid).expect("complete invoke parses");
        assert_eq!(p.calls.len(), 1);
        let v = parse_json(&p.calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("content").and_then(|x| x.as_str()), Some("<svg><rect/></svg>"));

        // Verify tool_choice="none" preserves `## Tools` in system prompt for 100% KV cache hit!
        let req = parse_json(r#"{"tool_choice":"none","tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]}"#).unwrap();
        let mut msgs = vec![ChatMessage::text("system", "You are helpful."), ChatMessage::text("user", "hi")];
        let (has_tools, names) = configure_tools_for_request(&req, &mut msgs);
        assert!(!has_tools && names.is_empty());
        assert!(msgs[0].content.contains("## Tools") && msgs[0].content.contains("read_file"));
        assert!(msgs[1].content.contains("tool_choice=\"none\""));
    }

    #[test]
    fn test_v1_11_dsml_zero_leak_suppress_and_agent_parity() {
        // 1. Non-streaming strip_dsml_tool_blocks strips full, self-closing, truncated DSML & <tool_call>, keeping prose
        let leaked = "Sure, here is the result.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run_shell\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\nDone!";
        let cleaned = strip_dsml_tool_blocks(leaked);
        assert!(!cleaned.contains("DSML") && !cleaned.contains("run_shell"));
        assert!(cleaned.contains("Sure, here is the result.") && cleaned.contains("Done!"));

        let trunc = "Answer:\n<｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"x\" string=\"true\">echo hi";
        let cleaned_trunc = strip_dsml_tool_blocks(trunc);
        assert_eq!(cleaned_trunc, "Answer:");

        let self_close = "OK <｜DSML｜ invoke name=\"ping\"/> </｜DSML｜ calls> ready.";
        let cleaned_sc = strip_dsml_tool_blocks(self_close);
        assert!(!cleaned_sc.contains("DSML") && cleaned_sc.contains("OK") && cleaned_sc.contains("ready."));

        // 1b. Zero DSML tag leak even inside backticks, while NEVER swallowing trailing prose!
        let doc_prose = "Engines scan for `<tool_call>` or `<｜DSML｜function_calls>` and `<｜DSML｜invoke>` markers. DONE_OK";
        let cleaned_doc = strip_dsml_tool_blocks(doc_prose);
        assert!(!cleaned_doc.contains("<｜DSML｜") && !cleaned_doc.contains("<tool_call>"), "DSML tag leaked: {cleaned_doc}");
        assert!(cleaned_doc.contains("DONE_OK"), "trailing prose swallowed: {cleaned_doc}");
        let bare_prose = "Explain <tool_call> and <｜DSML｜function_calls> without tools. DONE_OK";
        let cleaned_bare = strip_dsml_tool_blocks(bare_prose);
        assert!(!cleaned_bare.contains("<｜DSML｜") && !cleaned_bare.contains("<tool_call>"), "DSML tag leaked: {cleaned_bare}");
        assert!(cleaned_bare.contains("DONE_OK"), "bare prose mention must not eat trailing text: {cleaned_bare}");
        assert_eq!(strip_dsml_tool_blocks("Truncated mid-tag<｜DS"), "Truncated mid-tag");
        assert_eq!(strip_dsml_tool_blocks("Bare ｜DSML｜ token and <｜tool▁sep｜> stay clean. DONE_OK"), "Bare  token and  stay clean. DONE_OK");
        assert_eq!(strip_dsml_tool_blocks("Truncated bare｜DS"), "Truncated bare");
        assert_eq!(strip_dsml_tool_blocks("中文分隔符｜"), "中文分隔符｜");
        // Plain XML `<invoke name="...">...</invoke>` and `<function_calls>...</function_calls>` without tools
        let xml_pwsh = "我来帮你检查工作区。\n\n<invoke name=\"pwsh\">\n<parameter name=\"command\">Get-ChildItem</parameter>\n</invoke>";
        assert_eq!(strip_dsml_tool_blocks(xml_pwsh), "我来帮你检查工作区。");
        let xml_fc = "Lead <function_calls><invoke name=\"bash\"><parameter name=\"cmd\">ls</parameter></invoke></function_calls> Tail";
        assert_eq!(strip_dsml_tool_blocks(xml_fc), "Lead  Tail");
        let bare_inv = "Discuss <invoke> and <function_calls> tags safely. DONE_OK";
        let cleaned_bi = strip_dsml_tool_blocks(bare_inv);
        assert!(!cleaned_bi.contains("<invoke") && !cleaned_bi.contains("<function_calls"), "{cleaned_bi}");
        assert!(cleaned_bi.contains("DONE_OK"), "bare xml mention swallowed prose: {cleaned_bi}");

        // 2. Streaming suppress-mode StreamToolParser strips DSML cleanly with zero delay on plain prose/fences
        let mut sp = StreamToolParser::new_suppress();
        let (p1, c1) = sp.push_content("Hello ```rust\nfn main() {}\n```\n<｜DSML｜ calls>\n");
        let (p2, c2) = sp.push_content("<｜DSML｜ invoke name=\"exec\"/></｜DSML｜ calls>\nWorld");
        let (p3, c3) = sp.finish();
        assert!(c1.is_empty() && c2.is_empty() && c3.is_empty());
        let all_p = format!("{p1}{p2}{p3}");
        assert!(!all_p.contains("DSML") && !all_p.contains("exec"));
        assert!(all_p.contains("fn main()") && all_p.contains("World"));

        // 3. RFC 8259 strict json.rs rejects leading zeros, trailing dots, incomplete exponents, and raw control chars
        assert!(parse_json("{\"a\": 01}").is_err());
        assert!(parse_json("{\"a\": 1.}").is_err());
        assert!(parse_json("{\"a\": 1e+}").is_err());
        assert!(parse_json("{\"a\": \"bad\nline\"}").is_err());
        assert!(parse_json("{\"a\": \"ok\\nline\", \"n\": -0.25e+2}").is_ok());

        // 4. validate_sampling_request_ex allows max_tokens=0 ONLY when allow_zero_max_tokens=true
        let mt0 = parse_json(r#"{"max_tokens": 0}"#).unwrap();
        assert!(validate_sampling_request_ex(&mt0, false, false).is_err());
        assert!(validate_sampling_request_ex(&mt0, false, true).is_ok());

        // 5. tool_choice="none" without tools still injects no-tools directive; Anthropic input_schema -> parameters
        let mut msgs_none = vec![ChatMessage::text("user", "hi")];
        let req_none = parse_json(r#"{"tool_choice": "none"}"#).unwrap();
        let (ht_none, _) = configure_tools_for_request(&req_none, &mut msgs_none);
        assert!(!ht_none);
        assert!(msgs_none[0].content.contains("tool_choice=\"none\""));

        let mut msgs_anth = vec![ChatMessage::text("user", "hi")];
        let req_anth = parse_json(
            r#"{"tools": [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]}"#,
        )
        .unwrap();
        let (ht_anth, names_anth) = configure_tools_for_request(&req_anth, &mut msgs_anth);
        assert!(ht_anth && names_anth == vec!["read_file".to_string()]);
        assert!(msgs_anth[0].content.contains("\"parameters\""));
        assert!(!msgs_anth[0].content.contains("\"input_schema\""));

        // 6. /v1/responses merges consecutive function_call into ONE DSML container attached to preceding assistant message
        let mut rmsgs = Vec::new();
        let r_inp = parse_json(
            r#"[
                {"role": "user", "content": "Run two tools"},
                {"role": "assistant", "content": "Checking both now."},
                {"type": "function_call", "call_id": "c1", "name": "t1", "arguments": "{\"a\":1}"},
                {"type": "function_call", "call_id": "c2", "name": "t2", "arguments": "{\"b\":2}"},
                {"type": "function_call_output", "call_id": "c1", "output": {"ok": true, "rows": 3}}
            ]"#,
        )
        .unwrap();
        append_responses_input_messages(&r_inp, false, &mut rmsgs).unwrap();
        assert_eq!(rmsgs.len(), 3, "assistant message + 2 function_calls must collapse into 1 assistant turn");
        let dsml = rmsgs[1].dsml_calls.as_deref().unwrap();
        assert_eq!(dsml.matches("<｜DSML｜ calls>").count(), 1);
        assert_eq!(dsml.matches("<｜DSML｜ invoke ").count(), 2);
        assert_eq!(rmsgs[1].tool_call_ids, vec!["c1".to_string(), "c2".to_string()]);
        assert!(rmsgs[2].content.contains("\"ok\":true") && rmsgs[2].content.contains("\"rows\":3"));

        // 7. Anthropic tool_result is_error=true prefixes [Error]
        let anth_err = parse_json(
            r#"{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","is_error":true,"content":"Permission denied"}]}]}"#,
        )
        .unwrap();
        let amsgs = parse_anthropic_messages(&anth_err, false).unwrap();
        assert_eq!(amsgs.len(), 1);
        assert_eq!(amsgs[0].role, "tool");
        assert!(amsgs[0].content.starts_with("[Error] Permission denied"));

        // 8. compute_sys_prefix_split_pos aligns to 128-token boundary before first TOK_USER
        let mut pids = vec![tokenizer::TOK_BOS];
        pids.extend(std::iter::repeat(100i32).take(300)); // system+tools = 301 toks -> aligned 256
        pids.push(tokenizer::TOK_USER);
        pids.extend(std::iter::repeat(200i32).take(260)); // total = 562 -> max_prefix = 512
        assert_eq!(compute_sys_prefix_split_pos(&pids), 256);
    }

    // a panic inside a guarded background thread must be caught,
    // logged, and must not take down the process or leave a stuck in-flight flag.
    // This mirrors the exact pattern used by the specmem-save / reaper guards (the upstream
    // connection/dispatch/telemetry/coordinator boundaries use the same catch primitive;
    // the coordinator additionally exits non-zero on panic, which cannot be unit-tested
    // in-process).
    #[test]
    fn test_guarded_thread_catches_panic_and_releases_flag() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let flag = Arc::new(AtomicBool::new(true));
        let f2 = Arc::clone(&flag);
        let h = std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                panic!("injected panic for guard test");
            }));
            if r.is_err() {
                f2.store(false, Ordering::Release);
            }
        });
        // The guard catches the panic, so the thread completes normally and the test
        // process survives (under panic="abort" or an uncaught panic this would die).
        h.join().expect("guarded thread must survive: panic caught, process not aborted");
        assert!(!flag.load(Ordering::Acquire), "guard must release the in-flight flag after a panic");
        // Reaching this point proves the process survived the panic (panic="unwind" + catch_unwind).
    }

    #[test]
    fn test_wave0_sse_chunking_canonical_args_and_runaway_file_rewrite() {
        // 1. UTF-8-safe 4 KiB chunking across multibyte CJK/emoji boundaries
        let big = format!("{{\"content\":\"{}\"}}", "你好世界🚀abcdef".repeat(1200));
        let chunks = split_utf8_chunks(&big, SSE_TOOL_ARGS_CHUNK_BYTES);
        assert!(chunks.len() >= 4);
        for c in &chunks {
            assert!(c.len() <= SSE_TOOL_ARGS_CHUNK_BYTES);
        }
        assert_eq!(chunks.concat(), big);

        // 2. Canonical compact JSON re-serialization (no raw newlines, illegal escapes quoted safely)
        let compact = dsml_param_value_to_json("{\n  \"a\": 1,\n  \"b\": [2, 3]\n}", Some("false"));
        assert!(!compact.contains('\n') && !compact.contains('\r'));
        assert!(parse_json(&compact).is_ok());
        let bad_esc = dsml_param_value_to_json(r#"{"re": "\d+"}"#, Some("false"));
        assert!(parse_json(&bad_esc).is_ok(), "invalid JSON escape must be safely quoted: {bad_esc}");

        // 3. RunawayDetector: read_file -> quote end of file in <think> -> rewrite from line 1 must NOT false-positive!
        let mut det = gpu_worker::RunawayDetector::default();
        let prompt: Vec<i32> = (10_000..12_000).collect(); // 2000-token file in prompt
        let mut hist = prompt.clone();
        // Step 1: <think> quotes end of prompt (11900..11916) -> previously jumped cursor to 1916!
        hist.extend_from_slice(&prompt[1900..1916]);
        assert!(!det.observe_step(&hist, prompt.len(), 16, true));
        // Step 2: write_file rewrites file from line 1 across 120 full-accept spec steps of 10 tokens each
        for step in 0..120usize {
            let s = step * 10;
            hist.extend_from_slice(&prompt[s..s + 10]);
            assert!(
                !det.observe_step(&hist, prompt.len(), 10, true),
                "rewriting read file from line 1 must NEVER trigger loop_detected at step {step}"
            );
        }

        // 4. Genuine self-generated runaway loop MUST still be caught!
        let mut det_loop = gpu_worker::RunawayDetector::default();
        let mut hist_loop: Vec<i32> = (1..200).collect();
        let p_len = hist_loop.len();
        let phrase: Vec<i32> = (50_000..50_032).collect();
        let mut caught = false;
        for _ in 0..36 {
            hist_loop.extend_from_slice(&phrase);
            if det_loop.observe_step(&hist_loop, p_len, phrase.len(), false) {
                caught = true;
                break;
            }
        }
        assert!(caught, "genuine tight 32-token loop must be caught");
    }

    #[test]
    fn test_dsml_token_regions_r2b_and_self_closing_parity() {
        // An unpaired literal open-parameter tag (R2b rescue) and a self-closing
        // literal parameter tag inside a value must both remain non-structural
        // (`is_structural == false`) in `dsml_token_regions`, while the real
        // closing tags stay structural (`is_structural == true`).
        let ghost_open = "<｜DSML｜ parameter name=\"ghost\">";
        let self_close = "<｜DSML｜ parameter name=\"sc\" />";
        let cp_close = format!("<{}｜DSML｜ parameter>", "/");
        let block = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"a\" string=\"true\">lead {ghost_open} mid{cp_close}<｜DSML｜ parameter name=\"b\" string=\"true\">x {self_close} y{cp_close}</｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let regions = dsml_token_regions(&block);
        let struct_tags: Vec<&str> = regions
            .iter()
            .filter(|r| r.2)
            .map(|r| &block[r.0..r.1])
            .collect();
        // Expect exactly 8 structural tags:
        // <calls>, <invoke>, <param a>, </param>, <param b>, </param>, </invoke>, </calls>
        assert_eq!(struct_tags.len(), 8, "unexpected structural tags: {struct_tags:?}");
        assert!(!struct_tags.iter().any(|t| t.contains("ghost") || t.contains("sc")));
        // Regions must partition the entire string byte-for-byte
        let mut cursor = 0usize;
        for (s, e, _) in &regions {
            assert_eq!(*s, cursor);
            cursor = *e;
        }
        assert_eq!(cursor, block.len());
    }

    #[test]
    fn test_observability_metrics_lines_split_guard_and_parse_errors() {
        use crate::scheduler::ServerMetrics;
        use std::sync::atomic::Ordering;
        let m = ServerMetrics::default();
        assert_eq!(m.guard_loop_triggers_runaway.load(Ordering::Relaxed), 0);
        assert_eq!(m.guard_loop_triggers_request.load(Ordering::Relaxed), 0);
        assert_eq!(m.tool_parse_errors.load(Ordering::Relaxed), 0);
        m.guard_loop_triggers_runaway.fetch_add(1, Ordering::Relaxed);
        m.guard_loop_triggers_request.fetch_add(2, Ordering::Relaxed);
        m.tool_parse_errors.fetch_add(3, Ordering::Relaxed);
        let lines = observability_metrics_lines(&m);
        assert!(lines.contains("wenfeng_guard_loop_triggers_runaway 1\n"), "{lines}");
        assert!(lines.contains("wenfeng_guard_loop_triggers_request 2\n"), "{lines}");
        assert!(lines.contains("wenfeng_tool_parse_errors 3\n"), "{lines}");
        assert_eq!(m.guard_loop_triggers.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_validation_error_code_json_schema() {
        assert_eq!(
            validation_error_code("response_format", "response_format type 'json_schema' requires a schema object"),
            "invalid_json_schema"
        );
        assert_eq!(
            validation_error_code("response_format", "response_format json_schema 'schema' must be a JSON object"),
            "invalid_json_schema"
        );
        assert_eq!(
            validation_error_code("response_format", "unsupported response_format.type (expected text, json_object, json_schema, or vision_box_2d)"),
            "invalid_parameter"
        );
        assert_eq!(
            validation_error_code("max_tokens", "max_tokens exceeds maximum allowed output tokens"),
            "invalid_parameter"
        );
    }

    #[test]
    fn test_strip_dsml_scope_aware_and_preserves_boundary_whitespace() {
        // 1. Literal close-invoke tag inside a parameter value must NOT leak trailing payload text.
        let lit_close = "Before <｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter name=\"doc\">example </｜DSML｜ invoke> payload</｜DSML｜ parameter></｜DSML｜ invoke> After";
        let cleaned_ws = strip_dsml_tool_blocks_preserve_ws(lit_close);
        assert_eq!(cleaned_ws, "Before  After");
        assert!(!cleaned_ws.contains("payload"));

        // 2. Unpaired literal open-invoke tag inside a parameter value must NOT swallow trailing prose.
        let lit_open = "Start <｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter name=\"doc\">```xml\n<｜DSML｜ invoke name=\"ghost\">\n```</｜DSML｜ parameter></｜DSML｜ invoke> End";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(lit_open), "Start  End");

        // 3. Nested parameter tags inside a parameter value are scoped cleanly by R2a.
        let nested_param = "A <｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter name=\"doc\"><｜DSML｜ parameter name=\"inner\">v</｜DSML｜ parameter></｜DSML｜ parameter></｜DSML｜ invoke> B";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(nested_param), "A  B");

        // 4. Streaming boundary whitespace is preserved (no `.trim()` gluing across chunks).
        assert_eq!(
            strip_dsml_tool_blocks_preserve_ws("hello <｜DSML｜ invoke name=\"ping\"/>"),
            "hello "
        );
        assert_eq!(
            strip_dsml_tool_blocks_preserve_ws("<｜DSML｜ invoke name=\"ping\"/> world"),
            " world"
        );
        // Non-streaming wrapper still trims outer whitespace when markup was stripped.
        assert_eq!(
            strip_dsml_tool_blocks("hello <｜DSML｜ invoke name=\"ping\"/>"),
            "hello"
        );

        // 5. Truncated unclosed invoke consumes cleanly to end of input.
        let trunc = "Prefix:\n<｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter name=\"p\">partial";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(trunc), "Prefix:\n");
        assert_eq!(strip_dsml_tool_blocks(trunc), "Prefix:");

        // 6. Malformed-but-closed invoke still stops at its real closing tag.
        let malformed_closed = "Head <｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter>missing name</｜DSML｜ parameter></｜DSML｜ invoke> Tail";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(malformed_closed), "Head  Tail");
    }

    #[test]
    fn test_strip_dsml_mf1_mf2_mf3_reasoning_equivalence() {
        // MF-1: standalone closed parameter followed by prose (including a later invoke/parameter).
        let standalone_param = "Use <｜DSML｜ parameter name=\"x\">secret</｜DSML｜ parameter> to set x. Done.";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(standalone_param), "Use  to set x. Done.");
        assert_eq!(strip_dsml_tool_blocks(standalone_param), "Use  to set x. Done.");
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(standalone_param), "Use  to set x. Done.");
        assert_eq!(strip_reasoning_tool_blocks(standalone_param), "Use  to set x. Done.");
        // MF-1b: standalone closed parameter followed by prose AND a later closed invoke with parameter
        // must stop at the first depth-matched closing parameter tag (never jump across boundaries via r2b).
        let standalone_then_invoke = "Use <｜DSML｜ parameter name=\"x\">secret</｜DSML｜ parameter> to set x. Ex: <｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"y\">v</｜DSML｜ parameter></｜DSML｜ invoke> End.";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(standalone_then_invoke), "Use  to set x. Ex:  End.");
        assert_eq!(strip_dsml_tool_blocks(standalone_then_invoke), "Use  to set x. Ex:  End.");
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(standalone_then_invoke), "Use  to set x. Ex:  End.");
        assert_eq!(strip_reasoning_tool_blocks(standalone_then_invoke), "Use  to set x. Ex:  End.");
        // Issue #50 parity: unmatched open parameter tag strips tag-only in BOTH answer & reasoning
        // modes (matching StreamToolParser::new_suppress) without swallowing trailing prose.
        let unclosed_param = "Use <｜DSML｜ parameter name=\"x\">partial";
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(unclosed_param), "Use partial");
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(unclosed_param), "Use partial");

        // Issue #49 & #50 natural-prompt regression tests:
        let inline_param_q = "The opening tag `<｜DSML｜ parameter name=\"command\" string=\"true\">` means X. Follow.";
        assert_eq!(
            strip_dsml_tool_blocks_preserve_ws(inline_param_q),
            "The opening tag `` means X. Follow."
        );
        assert_eq!(
            strip_dsml_no_tools_content(inline_param_q),
            "The opening tag `` means X. Follow."
        );
        // Backtick-quoted open + close parameter mention in two-sentence prose MUST NOT swallow middle prose!
        let quoted_pair = "The opening tag `<｜DSML｜ parameter name=\"command\">` starts a param. Ends with `</｜DSML｜ parameter>` tag.";
        assert_eq!(
            strip_dsml_tool_blocks_preserve_ws(quoted_pair),
            "The opening tag `` starts a param. Ends with `` tag."
        );
        assert_eq!(
            strip_dsml_no_tools_content(quoted_pair),
            "The opening tag `` starts a param. Ends with `` tag."
        );
        let inline_invoke_q = "The opening tag `<｜DSML｜ invoke name=\"bash\">` means X. Follow.";
        assert!(matches!(
            parse_model_tool_calls_ex(inline_invoke_q, &["bash".to_string()]),
            ToolParseOutcome::None
        ));
        assert_eq!(
            strip_dsml_tool_blocks(inline_invoke_q),
            "The opening tag `` means X. Follow."
        );
        // Combined inline invoke + inline parameter mention in prose must NOT fail with 500!
        let inline_both_q = "The opening tag `<｜DSML｜ invoke name=\"bash\">` is followed by `<｜DSML｜ parameter name=\"command\">` and a close tag.";
        assert!(matches!(
            parse_model_tool_calls_ex(inline_both_q, &["bash".to_string()]),
            ToolParseOutcome::None
        ));
        assert_eq!(
            strip_dsml_tool_blocks(inline_both_q),
            "The opening tag `` is followed by `` and a close tag."
        );
        // Backtick-quoted open + close invoke mention in prose with tools enabled must NOT fail!
        let quoted_invoke_pair = "The opening tag `<｜DSML｜ invoke name=\"bash\">` starts a call. Closed with `</｜DSML｜ invoke>` tag.";
        assert!(matches!(
            parse_model_tool_calls_ex(quoted_invoke_pair, &["bash".to_string()]),
            ToolParseOutcome::None
        ));
        assert_eq!(
            strip_dsml_tool_blocks(quoted_invoke_pair),
            "The opening tag `` starts a call. Closed with `` tag."
        );
        // Genuine truncated invoke with parameter body MUST still fail with FAIL_INVOKE_UNCLOSED!
        let genuine_trunc = "<｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>";
        match parse_model_tool_calls_ex(genuine_trunc, &["bash".to_string()]) {
            ToolParseOutcome::Failed { failure } => assert_eq!(failure.code, FAIL_INVOKE_UNCLOSED),
            other => panic!("expected FAIL_INVOKE_UNCLOSED for truncated invoke with param, got {other:?}"),
        }

        // MF-2a: strip_mode must not cross-pair an inline `<invoke>` with an unrelated later `</calls>`.
        let cross_close = "Before <｜DSML｜ invoke> keep prose </｜DSML｜ calls> after.";
        let cross_out = strip_reasoning_tool_blocks_preserve_ws(cross_close);
        assert_eq!(cross_out, "Before  keep prose  after.");
        assert!(!cross_out.contains("DSML"));

        // MF-2b: repeated same-class opening tags without matching outer close must not swallow `keep`.
        let dup_calls = "<｜DSML｜ calls> keep <｜DSML｜ calls> inner </｜DSML｜ calls>";
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(dup_calls), " keep ");
        assert_eq!(strip_reasoning_tool_blocks(dup_calls), "keep");
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(dup_calls), " keep ");
        let dup_invokes = "<｜DSML｜ invoke> keep <｜DSML｜ invoke> inner </｜DSML｜ invoke>";
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(dup_invokes), " keep ");
        assert_eq!(strip_reasoning_tool_blocks(dup_invokes), "keep");
        // MF-2d: outer container close inside repeated unclosed invokes must still close the container
        // (matching v1.18.6) instead of swallowing trailing prose `B`.
        let calls_dup_invokes_close = "<｜DSML｜ calls><｜DSML｜ invoke name=\"a\"><｜DSML｜ invoke name=\"b\"></｜DSML｜ calls> B";
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(calls_dup_invokes_close), " B");
        assert_eq!(strip_reasoning_tool_blocks(calls_dup_invokes_close), "B");
        assert_eq!(strip_dsml_tool_blocks_preserve_ws(calls_dup_invokes_close), " B");
        assert_eq!(strip_dsml_tool_blocks(calls_dup_invokes_close), "B");

        // MF-2c: properly nested same-class container still strips cleanly end-to-end.
        let nested_calls = "A <｜DSML｜ calls> x <｜DSML｜ calls> inner </｜DSML｜ calls> y </｜DSML｜ calls> B";
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(nested_calls), "A  B");

        // MF-3: non-streaming `strip_reasoning_tool_blocks` trims when stripped so pure DSML + newlines
        // becomes `""` (no blank thinking block), while `strip_reasoning_tool_blocks_preserve_ws` keeps ws.
        let pure_dsml_nl = "\n<｜DSML｜ invoke name=\"ping\"/>\n";
        assert_eq!(strip_reasoning_tool_blocks(pure_dsml_nl), "");
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws(pure_dsml_nl), "\n\n");
        assert_eq!(strip_reasoning_tool_blocks_preserve_ws("hi <｜DSML｜ invoke name=\"ping\"/>"), "hi ");
        assert_eq!(strip_reasoning_tool_blocks("hi <｜DSML｜ invoke name=\"ping\"/>"), "hi");
        // Untouched whitespace-padded reasoning without DSML is returned verbatim.
        assert_eq!(strip_reasoning_tool_blocks("  plain thought  "), "  plain thought  ");
    }

    #[test]
    fn test_format_chat_logprobs_json_openai_schema() {
        let toks = [101, 102, 103];
        let lps = [Some(-0.0125), Some(-0.5), Some(f64::NEG_INFINITY)];
        let ans_idx = [0usize, 1, 2];
        let decode = |tid: i32| -> &'static [u8] {
            match tid {
                101 => b"ALPHA",
                102 => "你好".as_bytes(),
                _ => b"\"ok\"",
            }
        };
        let mut full_content = Vec::new();
        full_content.extend_from_slice(b"ALPHA");
        full_content.extend_from_slice("你好".as_bytes());
        full_content.extend_from_slice(b"\"ok\"");
        let s0 = format_chat_logprobs_json_with(&toks, &lps, &ans_idx, &full_content, 0, decode);
        let j0 = parse_json(&s0).expect("valid logprobs json (top=0)");
        let c0 = j0.get("content").and_then(|v| v.as_arr()).expect("content array");
        assert_eq!(c0.len(), 3);
        assert_eq!(c0[0].get("token").and_then(|v| v.as_str()), Some("ALPHA"));
        assert_eq!(c0[0].get("bytes").and_then(|v| v.as_arr()).map(|a| a.len()), Some(5));
        assert_eq!(c0[0].get("top_logprobs").and_then(|v| v.as_arr()).map(|a| a.len()), Some(0));
        assert_eq!(c0[1].get("token").and_then(|v| v.as_str()), Some("你好"));
        assert_eq!(c0[1].get("bytes").and_then(|v| v.as_arr()).map(|a| a.len()), Some(6));
        assert_eq!(c0[2].get("token").and_then(|v| v.as_str()), Some("\"ok\""));
        assert_eq!(c0[2].get("logprob").and_then(|v| v.as_f64()), Some(-100.0));

        let s2 = format_chat_logprobs_json_with(&toks, &lps, &ans_idx, &full_content, 2, decode);
        let j2 = parse_json(&s2).expect("valid logprobs json (top=2)");
        let c2 = j2.get("content").and_then(|v| v.as_arr()).expect("content array");
        assert_eq!(c2[0].get("top_logprobs").and_then(|v| v.as_arr()).map(|a| a.len()), Some(1));
        assert_eq!(
            c2[0].get("top_logprobs").and_then(|v| v.as_arr()).and_then(|a| a[0].get("token")).and_then(|v| v.as_str()),
            Some("ALPHA")
        );
    }

    #[test]
    fn test_responses_json_schema_error_param_matches_directive_source() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        assert_eq!(
            responses_json_schema_error_param(&p(r#"{"text":{"format":{"type":"json_schema"}}}"#)),
            "text.format"
        );
        assert_eq!(
            responses_json_schema_error_param(&p(
                r#"{"text":{"format":{"type":"json_schema","schema":"nope"}}}"#
            )),
            "text.format"
        );
        assert_eq!(
            responses_json_schema_error_param(&p(
                r#"{"response_format":{"type":"json_schema","schema":"nope"}}"#
            )),
            "response_format"
        );
        assert_eq!(
            responses_json_schema_error_param(&p(
                r#"{"response_format":{"type":"json_schema"}}"#
            )),
            "response_format"
        );
        assert_eq!(
            responses_json_schema_error_param(&p(r#"{"text":{"format":{"type":"json_object"}}}"#)),
            "response_format"
        );
        assert_eq!(responses_json_schema_error_param(&p("{}")), "response_format");
    }

    #[test]
    fn test_sse_large_text_chunking_and_video_frames_expansion() {
        // 1. Verify 128 KiB UTF-8 text chunks cleanly into <= 4 KiB slices with lossless reassembly
        let big = "中文测试ABC\n".repeat(12_000);
        assert!(big.len() > 100_000);
        let chunks = split_utf8_chunks(&big, SSE_TOOL_ARGS_CHUNK_BYTES);
        assert!(chunks.len() > 20);
        for c in &chunks {
            assert!(c.len() <= SSE_TOOL_ARGS_CHUNK_BYTES);
            let payload = format!(r#"{{"delta":{{"content":"{}"}}}}"#, json_escape(c));
            assert!(payload.len() < 16_384, "every SSE JSON line must stay well under 64 KiB");
            assert!(parse_json(&payload).is_ok(), "every chunked SSE payload must be valid JSON");
        }
        assert_eq!(chunks.concat(), big);

        // 2. Verify native multi-frame video (`{"type":"video","frames":[...]}`) expands into Vision frames
        // 1x1 valid PNG (67 bytes, red pixel) base64
        const PNG_1X1: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
        let msg = parse_json(&format!(
            r#"[{{"type":"text","text":"Describe motion"}},{{"type":"video","max_frames":2,"frames":["{PNG_1X1}","{PNG_1X1}","{PNG_1X1}"]}}]"#
        ))
        .unwrap();
        let (txt, imgs) = extract_multimodal_content(Some(&msg), true).expect("video frames must expand");
        assert_eq!(imgs.len(), 2, "max_frames=2 must cap expanded video frames");
        assert_eq!(txt.matches(IMG_SENTINEL).count(), 2);
        // When vision is disabled, video blocks fail closed with a clear error
        assert!(extract_multimodal_content(Some(&msg), false).is_err());

        // Issue #88: malformed image content blocks fail closed across Chat, Responses & Anthropic
        for bad in [
            r#"{"type":"image_url","image_url":{}}"#,
            r#"{"type":"image_url"}"#,
            r#"{"type":"image_url","image_url":{"url":null}}"#,
            r#"{"type":"image_url","image_url":{"url":123}}"#,
            r#"{"type":"input_image"}"#,
            r#"{"type":"image","source":{}}"#,
            r#"{"type":"image"}"#,
        ] {
            let arr = parse_json(&format!("[{bad}]")).unwrap();
            assert!(extract_multimodal_content(Some(&arr), true).is_err(), "must reject {bad}");
        }
        let anth = parse_json(r#"{"messages":[{"role":"user","content":[{"type":"image"}]}]}"#).unwrap();
        assert!(parse_anthropic_messages(&anth, true).is_err());

        // Issue #92: per-request image cap triggers before decoding
        let too_many = format!("[{}]", vec![format!(r#"{{"type":"image_url","image_url":{{"url":"{PNG_1X1}"}}}}"#); 65].join(","));
        let err = extract_multimodal_content(Some(&parse_json(&too_many).unwrap()), true).unwrap_err();
        assert!(err.contains("too many images"), "unexpected err: {err}");

        // Issue #90 & #97: fail closed on n>1, non-empty logit_bias, non-zero min_p, invalid/overlong stop
        let v = |s: &str| parse_json(s).unwrap();
        assert!(validate_sampling_request(&v(r#"{"n":1,"logit_bias":{},"min_p":0,"stop":["a","b"]}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"n":2}"#), false).unwrap_err().0, "n");
        assert_eq!(validate_sampling_request(&v(r#"{"logit_bias":{"1":5}}"#), false).unwrap_err().0, "logit_bias");
        assert_eq!(validate_sampling_request(&v(r#"{"min_p":0.1}"#), false).unwrap_err().0, "min_p");
        assert_eq!(validate_sampling_request(&v(r#"{"stop":[123]}"#), false).unwrap_err().0, "stop");
        assert_eq!(validate_sampling_request(&v(r#"{"stop":["1","2","3","4","5","6","7","8","9"]}"#), false).unwrap_err().0, "stop");
    }

    #[test]
    fn test_validate_chat_logprobs_and_stop_alignment() {
        // Issue #56: strict validation of `logprobs` & `top_logprobs`
        assert_eq!(validate_chat_logprobs_params(&parse_json("{}").unwrap()), Ok((false, 0)));
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":true}"#).unwrap()),
            Ok((true, 0))
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":true,"top_logprobs":0}"#).unwrap()),
            Ok((true, 0))
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":1}"#).unwrap()).unwrap_err().0,
            "logprobs"
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":false,"top_logprobs":0}"#).unwrap()).unwrap_err().0,
            "top_logprobs"
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":true,"top_logprobs":-1}"#).unwrap()).unwrap_err().0,
            "top_logprobs"
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":true,"top_logprobs":21}"#).unwrap()).unwrap_err().0,
            "top_logprobs"
        );
        assert_eq!(
            validate_chat_logprobs_params(&parse_json(r#"{"logprobs":true,"top_logprobs":3}"#).unwrap()).unwrap_err().0,
            "top_logprobs"
        );

        // Issue #57: `align_logprob_indices_to_content` strips stop-sequence tokens (`["\n\n"]`)
        // and leading scrubbed DSML wrappers so `concat(bytes) == message.content.as_bytes()`.
        let toks = [10, 11, 12, 13];
        let ans_idx = [0usize, 1, 2, 3];
        let decode = |tid: i32| -> &'static [u8] {
            match tid {
                10 => b"Hello",
                11 => b" world",
                12 => b"\n",
                _ => b"\n",
            }
        };
        let aligned = align_logprob_indices_to_content(&toks, &ans_idx, b"Hello world", decode);
        assert_eq!(aligned, vec![0, 1]);

        let lead_toks = [20, 10, 11, 12];
        let decode_lead = |tid: i32| -> &'static [u8] {
            match tid {
                20 => "</｜DSML｜ calls>".as_bytes(),
                10 => b"Hello",
                11 => b" world",
                _ => b"\n\n",
            }
        };
        let aligned_lead = align_logprob_indices_to_content(&lead_toks, &ans_idx, b"Hello world", decode_lead);
        assert_eq!(aligned_lead, vec![1, 2]);
    }

    #[test]
    fn test_chat_logprobs_straddling_stop_token_keeps_content_prefix() {
        let toks = [10, 11, 12];
        let ans_idx = [0usize, 1, 2];
        let decode = |tid: i32| -> &'static [u8] {
            match tid {
                10 => b"Hello",
                11 => b" world",
                _ => b".\n\n",
            }
        };
        let aligned = align_logprob_indices_to_content(&toks, &ans_idx, b"Hello world.", decode);
        assert_eq!(aligned, vec![0, 1, 2]);

        let parse_content = |s: &str| {
            let j = parse_json(s).expect("valid logprobs json");
            let arr = j.get("content").and_then(|v| v.as_arr()).expect("content array").to_vec();
            let mut concat = Vec::new();
            for c in &arr {
                for b in c.get("bytes").and_then(|v| v.as_arr()).expect("bytes array") {
                    concat.push(b.as_i64().expect("byte int") as u8);
                }
            }
            (arr, concat)
        };

        let lps = [Some(-0.05), Some(-0.10), Some(-0.20)];
        let json = format_chat_logprobs_json_with(&toks, &lps, &aligned, b"Hello world.", 2, decode);
        let (content, concat) = parse_content(&json);
        assert_eq!(content.len(), 3);
        assert_eq!(concat, b"Hello world.".to_vec());
        assert_eq!(content[2].get("token").and_then(|v| v.as_str()), Some("."));
        let top = content[2].get("top_logprobs").and_then(|v| v.as_arr()).expect("top_logprobs");
        assert_eq!(top[0].get("token").and_then(|v| v.as_str()), Some("."));

        let lead_toks = [20, 10, 11, 12];
        let lead_idx = [0usize, 1, 2, 3];
        let decode_lead = |tid: i32| -> &'static [u8] {
            match tid {
                20 => b"WRAP",
                10 => b"Hello",
                11 => b" world",
                _ => b".\n\n",
            }
        };
        let aligned_lead = align_logprob_indices_to_content(&lead_toks, &lead_idx, b"Hello world.", decode_lead);
        assert_eq!(aligned_lead, vec![1, 2, 3]);
        let lead_lps = [Some(-0.01), Some(-0.05), Some(-0.10), Some(-0.20)];
        let (_, lead_concat) = parse_content(&format_chat_logprobs_json_with(&lead_toks, &lead_lps, &aligned_lead, b"Hello world.", 0, decode_lead));
        assert_eq!(lead_concat, b"Hello world.".to_vec());

        let scrub_toks = [10, 30, 11, 12];
        let decode_scrub = |tid: i32| -> &'static [u8] {
            match tid {
                10 => b"Hello",
                30 => b"JUNK",
                11 => b" world",
                _ => b".\n\n",
            }
        };
        let aligned_scrub = align_logprob_indices_to_content(&scrub_toks, &lead_idx, b"Hello world.", decode_scrub);
        assert_eq!(aligned_scrub, vec![0, 2, 3]);
        let (_, scrub_concat) = parse_content(&format_chat_logprobs_json_with(&scrub_toks, &lead_lps, &aligned_scrub, b"Hello world.", 0, decode_scrub));
        assert_eq!(scrub_concat, b"Hello world.".to_vec());
    }

    #[test]
    fn test_swarm_slash_skips_tools_prompt_and_rejects_bad_flags() {
        // Issue #58 / PR #72: `/swarm` + `tools` + forced `tool_choice` must NOT inject `## Tools`
        let req = parse_json(
            r#"{
                "tools": [{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}}],
                "tool_choice": {"type":"function","function":{"name":"get_weather"}}
            }"#,
        )
        .unwrap();
        let mut msgs = vec![ChatMessage::text("user", "/swarm --n=2 analyze caching")];
        let (has_tools, names, spec) = configure_tools_unless_swarm(&req, &mut msgs).expect("valid /swarm");
        assert!(!has_tools);
        assert!(names.is_empty());
        assert_eq!(spec.expect("swarm spec").roles.len(), 2);
        assert!(
            msgs.iter().all(|m| !m.content.contains("## Tools") && !m.content.contains("get_weather")),
            "swarm request must not receive ## Tools or forced tool_choice system prompt"
        );

        // Normal (non-swarm) request still receives tool injection cleanly
        let mut normal_msgs = vec![ChatMessage::text("user", "what is the weather in Tokyo?")];
        let (has_tools_n, names_n, spec_n) = configure_tools_unless_swarm(&req, &mut normal_msgs).expect("normal");
        assert!(has_tools_n);
        assert_eq!(names_n, vec!["get_weather".to_string()]);
        assert!(spec_n.is_none());

        // Issue #62: invalid `--n` flag fails closed with Err (HTTP 400)
        let mut bad_msgs = vec![ChatMessage::text("user", "/swarm --n=abc analyze caching")];
        assert!(configure_tools_unless_swarm(&req, &mut bad_msgs).is_err());
    }

    #[test]
    fn test_issue73_large_dsml_buffering_emits_data_heartbeat_before_close() {
        // Simulates a large streaming `<｜DSML｜ invoke name="write_file">` call chunked across
        // many flushes: while `StreamToolParser` buffers the unclosed tool block, data-level SSE
        // heartbeats MUST emit valid JSON `data:` frames (NOT comment-only `: keepalive`) before
        // the closing tag arrives, and the final parsed tool call must remain 100% intact.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let client_t = std::thread::spawn(move || {
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            let mut buf = String::new();
            let _ = std::io::Read::read_to_string(&mut s, &mut buf);
            buf
        });
        let (mut srv, _) = listener.accept().unwrap();

        let mut parser = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let open_chunk = "Writing file now.\n<｜DSML｜ function_calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/big.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"content\" string=\"true\">";
        let (p0, c0) = parser.push_content(open_chunk);
        assert_eq!(p0, "Writing file now.\n");
        assert!(c0.is_empty(), "tool call must still be buffering before close tag");

        // Feed many body chunks while simulating >4.5s wire idle between flushes
        for i in 0..8 {
            let line = format!("fn line_{i}() -> usize {{ {i} }}\n");
            let (pi, ci) = parser.push_content(&line);
            assert!(pi.is_empty() && ci.is_empty());
            if i == 3 {
                // Force wire idle watermark > 5s so heartbeat fires mid-tool-block
                CONN_SSE_LAST_WRITE.with(|c| {
                    *c.borrow_mut() = Some(Instant::now() - Duration::from_secs(6));
                });
                write_sse_keepalive_openai_chat(&mut srv, "chatcmpl-test-73", "DeepSeek-V4.1-Flash").unwrap();
                CONN_SSE_LAST_WRITE.with(|c| {
                    *c.borrow_mut() = Some(Instant::now() - Duration::from_secs(6));
                });
                write_sse_keepalive_anthropic(&mut srv).unwrap();
                CONN_SSE_LAST_WRITE.with(|c| {
                    *c.borrow_mut() = Some(Instant::now() - Duration::from_secs(6));
                });
                let seq = std::cell::Cell::new(7usize);
                write_sse_keepalive_responses(&mut srv, "resp-test-73", "DeepSeek-V4.1-Flash", &seq).unwrap();
                assert_eq!(seq.get(), 8, "response.in_progress heartbeat must advance sequence_number");
            }
        }
        // Active wire (<4.5s since last write) must emit ZERO redundant heartbeats
        write_sse_keepalive_openai_chat(&mut srv, "chatcmpl-test-73", "DeepSeek-V4.1-Flash").unwrap();

        // Now close the DSML tool call and verify 100% intact arguments
        let close_chunk = "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ function_calls>";
        let (pf, cf) = parser.push_content(close_chunk);
        assert!(pf.is_empty());
        assert_eq!(cf.len(), 1);
        assert_eq!(cf[0].name, "write_file");
        let args = parse_json(&cf[0].arguments_json).expect("valid tool arguments JSON");
        assert_eq!(args.get("path").and_then(|v| v.as_str()), Some("/tmp/big.rs"));
        assert!(args.get("content").and_then(|v| v.as_str()).unwrap().contains("fn line_7()"));

        drop(srv);
        let wire = client_t.join().unwrap();
        let data_lines: Vec<&str> = wire.lines().filter(|l| l.starts_with("data: ")).collect();
        assert_eq!(data_lines.len(), 3, "expected 3 data heartbeats (chat, anthropic ping, responses in_progress), got: {wire}");
        let j_chat = parse_json(&data_lines[0]["data: ".len()..]).expect("valid OpenAI heartbeat JSON");
        assert_eq!(j_chat.get("object").and_then(|v| v.as_str()), Some("chat.completion.chunk"));
        let j_anth = parse_json(&data_lines[1]["data: ".len()..]).expect("valid Anthropic ping JSON");
        assert_eq!(j_anth.get("type").and_then(|v| v.as_str()), Some("ping"));
        let j_resp = parse_json(&data_lines[2]["data: ".len()..]).expect("valid Responses in_progress JSON");
        assert_eq!(j_resp.get("type").and_then(|v| v.as_str()), Some("response.in_progress"));
        assert_eq!(j_resp.get("sequence_number").and_then(|v| v.as_i64()), Some(7));
    }

    #[test]
    fn test_issue77_heartbeat_cadence_bounds_first_data_gap() {
        assert_eq!(SSE_KEEPALIVE_CHECK_INTERVAL, Duration::from_millis(500));
        assert_eq!(SSE_WIRE_IDLE_THRESHOLD, Duration::from_millis(4500));
        assert!(SSE_WIRE_IDLE_THRESHOLD + SSE_KEEPALIVE_CHECK_INTERVAL <= Duration::from_millis(5_000));
        CONN_SSE_LAST_WRITE.with(|c| {
            let prev = c.borrow_mut().replace(Instant::now());
            assert!(!sse_wire_is_idle(), "active stream must emit zero redundant heartbeats");
            *c.borrow_mut() = prev;
        });
    }

    #[test]
    fn test_issues_104_105_106_113_fixes() {
        // #104.1: Shared per-request ImageBudget caps count across messages AND decoded token budget
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let two_imgs = parse_json(&format!(
            r#"[{{"type":"image_url","image_url":{{"url":"{png}"}}}},{{"type":"image_url","image_url":{{"url":"{png}"}}}}]"#
        ))
        .unwrap();
        let one_img = parse_json(&format!(r#"[{{"type":"image_url","image_url":{{"url":"{png}"}}}}]"#)).unwrap();
        let mut budget = ImageBudget::with_limits(3, 1_000_000);
        let (_, i1) = extract_multimodal_content_budget(Some(&two_imgs), true, &mut budget).unwrap();
        assert_eq!(i1.len(), 2);
        let (_, i2) = extract_multimodal_content_budget(Some(&one_img), true, &mut budget).unwrap();
        assert_eq!(i2.len(), 1);
        assert!(
            extract_multimodal_content_budget(Some(&one_img), true, &mut budget)
                .unwrap_err()
                .contains("too many images"),
            "4th image across messages must fail closed"
        );
        let mut tok_budget = ImageBudget::with_limits(10, 1);
        assert!(
            extract_multimodal_content_budget(Some(&one_img), true, &mut tok_budget)
                .unwrap_err()
                .contains("decoded image tokens"),
            "exceeding decoded image token budget must fail closed"
        );

        // #104.2 & #104.3: GPU error classification + structured_error_body null param
        assert_eq!(abort_error_info(true).0, "engine_error");
        assert_eq!(abort_error_info(false).0, "inference_aborted");
        let eb_null = parse_json(&structured_error_body("server_error", "", "engine_error", "gpu \"err\"")).unwrap();
        assert!(matches!(eb_null.get("error").unwrap().get("param"), Some(JsonVal::Null)));
        assert_eq!(eb_null.get("error").unwrap().get("code").and_then(|v| v.as_str()), Some("engine_error"));
        let eb_param = parse_json(&structured_error_body("invalid_request_error", "prompt", "missing_parameter", "missing")).unwrap();
        assert_eq!(eb_param.get("error").unwrap().get("param").and_then(|v| v.as_str()), Some("prompt"));

        // #105: /v1/tokenize fail-closed & text alias
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"prompt":"hi"}"#).unwrap()).unwrap(), ("hi".to_string(), false));
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"text":"hi","add_special_tokens":true}"#).unwrap()).unwrap(), ("hi".to_string(), true));
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"content":[{"type":"text","text":"ok"}]}"#).unwrap()).unwrap(), ("ok".to_string(), false));
        assert_eq!(parse_tokenize_input(&parse_json("{}").unwrap()).unwrap_err().1, "missing_parameter");
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"prompt":""}"#).unwrap()).unwrap_err().1, "invalid_parameter");
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"prompt":123}"#).unwrap()).unwrap_err().1, "invalid_parameter");
        assert_eq!(parse_tokenize_input(&parse_json(r#"{"prompt":"hi","add_special_tokens":"yes"}"#).unwrap()).unwrap_err().0, "add_special_tokens");

        // #106: effective_max_context_tokens_from clamping & fallback
        assert_eq!(crate::scheduler::effective_max_context_tokens_from(None), 1_048_576);
        assert_eq!(crate::scheduler::effective_max_context_tokens_from(Some("65536")), 65_536);
        assert_eq!(crate::scheduler::effective_max_context_tokens_from(Some("100")), 4_096);
        assert_eq!(crate::scheduler::effective_max_context_tokens_from(Some("99999999")), 1_048_576);
        assert_eq!(crate::scheduler::effective_max_context_tokens_from(Some("abc")), 1_048_576);
    }

    #[test]
    fn test_tools_validation_accepts_builtin_typed_and_flat_responses_tools() {
        let v = |s: &str| parse_json(s).unwrap();
        // Built-in typed server/Responses tools without `name` are accepted and skipped in local ## Tools.
        let req_builtin = v(r#"{"tools":[{"type":"web_search"},{"type":"web_search_preview"},{"type":"local_shell"},{"type":"function","name":"run_cmd","parameters":{"type":"object"}}]}"#);
        assert!(validate_sampling_request(&req_builtin, false).is_ok());
        let mut msgs = vec![ChatMessage::text("user", "check status")];
        let (has_t, names) = configure_tools_for_request(&req_builtin, &mut msgs);
        assert!(has_t);
        assert_eq!(names, vec!["run_cmd".to_string()]);
        assert!(msgs[0].content.contains("run_cmd") && !msgs[0].content.contains("web_search"));

        // Built-in-only tools array stays valid (no 400) and cleanly disables local tool calling.
        let req_only_bi = v(r#"{"tools":[{"type":"web_search"}]}"#);
        assert!(validate_sampling_request(&req_only_bi, false).is_ok());
        let mut msgs2 = vec![ChatMessage::text("user", "hi")];
        let (has_t2, names2) = configure_tools_for_request(&req_only_bi, &mut msgs2);
        assert!(!has_t2 && names2.is_empty());
        // #128: unsatisfiable tool_choice:"required" with built-in-only or empty tools injects explicit guidance.
        let req_bi_req = v(r#"{"tools":[{"type":"web_search"}],"tool_choice":"required"}"#);
        let mut msgs3 = vec![ChatMessage::text("user", "search")];
        let (has_t3, _) = configure_tools_for_request(&req_bi_req, &mut msgs3);
        assert!(!has_t3 && msgs3[0].content.contains("No locally callable tools are available"));
        let req_empty_req = v(r#"{"tool_choice":"required"}"#);
        let mut msgs4 = vec![ChatMessage::text("user", "search")];
        let (has_t4, _) = configure_tools_for_request(&req_empty_req, &mut msgs4);
        assert!(!has_t4 && msgs4[0].content.contains("No locally callable tools are available"));
        // #135: `tools: []` + required/named must get the "cannot be satisfied" note, never `tool_choice="none"`.
        let req_empty_arr_req = v(r#"{"tools":[],"tool_choice":"required"}"#);
        let mut msgs5 = vec![ChatMessage::text("user", "search")];
        let (has_t5, _) = configure_tools_for_request(&req_empty_arr_req, &mut msgs5);
        assert!(!has_t5 && msgs5[0].content.contains("No locally callable tools are available") && !msgs5[0].content.contains("tool_choice=\"none\""));
        let req_empty_arr_named = v(r#"{"tools":[],"tool_choice":{"type":"function","function":{"name":"get_weather"}}}"#);
        let mut msgs6 = vec![ChatMessage::text("user", "weather")];
        let (has_t6, _) = configure_tools_for_request(&req_empty_arr_named, &mut msgs6);
        assert!(!has_t6 && msgs6[0].content.contains("No locally callable tools are available") && !msgs6[0].content.contains("tool_choice=\"none\""));
        let req_empty_arr_auto = v(r#"{"tools":[]}"#);
        let mut msgs7 = vec![ChatMessage::text("user", "hi")];
        let (has_t7, _) = configure_tools_for_request(&req_empty_arr_auto, &mut msgs7);
        assert!(!has_t7 && msgs7[0].content.contains("Tool calling is disabled for this turn"));
        // #136: `validate_sampling_request` fails closed (400) when `tool_choice` is required/named
        // and no locally callable tool exists (absent, empty, or built-in-only), while keeping auto/none 200.
        assert_eq!(validate_sampling_request(&req_empty_req, false).unwrap_err().0, "tool_choice");
        assert_eq!(validate_sampling_request(&req_empty_arr_req, false).unwrap_err().0, "tool_choice");
        assert_eq!(validate_sampling_request(&req_empty_arr_named, false).unwrap_err().0, "tool_choice");
        assert_eq!(validate_sampling_request(&req_bi_req, false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search"}],"tool_choice":"auto"}"#), false).is_ok());

        // #141 & #142: named tool_choice must match a locally callable tool (raw or namespace::name),
        // and named hosted/built-in descriptors (incl. Anthropic web_search_20250305) are never local.
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","function":{"name":"get_weather"}}],"tool_choice":{"type":"function","function":{"name":"get_weather"}}}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","function":{"name":"get_weather"}}],"tool_choice":{"type":"function","function":{"name":"delete_file"}}}"#), false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"name":"get_weather"}],"tool_choice":{"type":"tool","name":"get_weather"}}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"name":"get_weather"}],"tool_choice":{"type":"tool","name":"delete_file"}}"#), false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","namespace":{"name":"inventory"},"function":{"name":"lookup"}}],"tool_choice":{"type":"function","function":{"name":"inventory::lookup"}}}"#), false).is_ok());
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","namespace":{"name":"inventory"},"function":{"name":"lookup"}}],"tool_choice":{"type":"function","function":{"name":"lookup"}}}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","namespace":{"name":"inventory"},"function":{"name":"lookup"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}}"#), false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}],"tool_choice":{"type":"function","name":"get_weather"}}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}],"tool_choice":{"type":"function","name":"delete_file"}}"#), false).unwrap_err().0, "tool_choice");
        let req_named_bi = v(r#"{"tools":[{"type":"web_search","name":"web_search"}]}"#);
        let mut msgs_nbi = vec![ChatMessage::text("user", "search")];
        let (has_t_nbi, names_nbi) = configure_tools_for_request(&req_named_bi, &mut msgs_nbi);
        assert!(!has_t_nbi && names_nbi.is_empty() && !msgs_nbi[0].content.contains("web_search"));
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search","name":"web_search"}],"tool_choice":"required"}"#), false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search","name":"web_search"}],"tool_choice":"auto"}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"local_shell","name":"local_shell"}],"tool_choice":"required"}"#), false).unwrap_err().0, "tool_choice");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}],"tool_choice":{"type":"any"}}"#), false).unwrap_err().0, "tool_choice");
        assert!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}],"tool_choice":"auto"}"#), false).is_ok());
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","function":{"name":"get_weather"}},{"type":"web_search","name":"web_search"}],"tool_choice":{"type":"function","function":{"name":"web_search"}}}"#), false).unwrap_err().0, "tool_choice");
        // #154: remaining Anthropic server-tool families are hosted too, even when carrying a name.
        for (typ, name) in [
            ("web_fetch_20250910", "web_fetch"),
            ("code_execution_20250522", "code_execution"),
            ("bash_20250124", "bash"),
            ("text_editor_20250429", "text_editor"),
            ("computer_20250124", "computer"),
            ("memory_20250818", "memory"),
        ] {
            let req_required = v(&format!(
                r#"{{"tools":[{{"type":"{typ}","name":"{name}"}}],"tool_choice":"required"}}"#
            ));
            assert_eq!(validate_sampling_request(&req_required, false).unwrap_err().0, "tool_choice");
            let req_auto = v(&format!(
                r#"{{"tools":[{{"type":"{typ}","name":"{name}"}}],"tool_choice":"auto"}}"#
            ));
            assert!(validate_sampling_request(&req_auto, false).is_ok());
        }
        let req_other_bi = v(r#"{"tools":[{"type":"web_fetch_20250910","name":"web_fetch"}]}"#);
        let mut msgs_other = vec![ChatMessage::text("user", "fetch")];
        let (has_t_other, names_other) = configure_tools_for_request(&req_other_bi, &mut msgs_other);
        assert!(!has_t_other && names_other.is_empty() && !msgs_other[0].content.contains("web_fetch"));

        // Malformed & unknown typed tools fail closed with 400 (#118).
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[123]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{}]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"bogus"}]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"web_search","function":{}}]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","function":{}}]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"function","function":null,"name":"x"}]}"#), false).unwrap_err().0, "tools");
        assert_eq!(validate_sampling_request(&v(r#"{"tools":[{"type":"custom"}]}"#), false).unwrap_err().0, "tools");
    }

    #[test]
    fn test_issues_114_to_120_guard_redaction_and_image_raw_budget() {
        // #114: context-aware digit normalization keeps coordinates/ports/pages distinct, folds rotating filenames/timestamps.
        assert_ne!(
            normalize_loop_sig(r#"click {"x":100,"y":200}"#),
            normalize_loop_sig(r#"click {"x":110,"y":200}"#)
        );
        assert_ne!(normalize_loop_sig("read page_1 port=8001 case_0001"), normalize_loop_sig("read page_2 port=8002 case_0002"));
        assert_eq!(
            normalize_loop_sig("click --out rdp62061.png --at 2026-12-29 16:31:00 id=1798531116"),
            normalize_loop_sig("click --out rdp62062.png --at 2026-12-29 16:32:05 id=1798539999")
        );
        assert_eq!(normalize_loop_sig("save shot-1234.png file_20261229.log"), normalize_loop_sig("save shot-9876.png file_20261230.log"));

        // #115: genuine user mentioning time_context / time-context resets loop guard.
        let mut loop_msgs = vec![ChatMessage::text("user", "start")];
        for k in 1..=6 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">snap rdp6206{k}.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            loop_msgs.push(a);
            // #116: long (>2 KB) user-wrapped <tool_result> still recognized as automated feedback.
            loop_msgs.push(ChatMessage::text("user", &format!("<tool_result>saved rdp6206{k}.png {}</tool_result>", "x".repeat(2400))));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&loop_msgs), CrossTurnLoopAction::Break { .. }));
        let mut human_reset = loop_msgs.clone();
        human_reset.push(ChatMessage::text("user", "Please explain how time_context and time-context work here."));
        assert_eq!(detect_cross_turn_tool_loop(&human_reset), CrossTurnLoopAction::None);

        // #138: bare time-context / Current time / 当前时间 / bare 上下文注入 prefixes must NOT
        // swallow genuine user turns unless a real date/time payload or structured separator is present.
        for genuine in [
            "当前时间: 为什么这个请求会报错？",
            "当前时间：解释一下这个项目",
            "当前时间: 等 2 分钟",
            "当前时间: 3月发布",
            "当前时间：20时开会",
            "当前时间：12345月29日",
            "time-context: please explain this project.",
            "time_context: please explain this project.",
            "Time context: please explain this project.",
            "Current time: please explain this project.",
            "current time: please explain this project.",
            "Current time please explain this project.",
            "上下文注入是什么原理？",
        ] {
            let m = ChatMessage::text("user", genuine);
            assert!(!is_automated_context_injection(&m), "genuine user turn must not be automated: {genuine:?}");
            let mut human = loop_msgs.clone();
            human.push(m);
            assert_eq!(detect_cross_turn_tool_loop(&human), CrossTurnLoopAction::None);
        }
        for injected in [
            "time-context: 2026-12-29 20:40:00",
            "time_context: 2026-12-29 20:40:00",
            "Time context: 2026-12-29 20:40:00",
            "Current time: 2026-12-29 20:40:00",
            "current time: 20:40",
            "Current time 2026-12-29T20:40:00Z",
            "当前时间: 2026-12-29 20:40:00",
            "当前时间：2026-12-29 20:40:00",
            "当前时间：2026年12月29日",
            "当前时间: 2026年12月29日",
            "time-context: 2026年12月29日",
            "当前时间：12月29日",
            "当前时间：20时40分",
            "当前时间：20点40分",
            "time-context: 2026年12月29日 20时40分",
            "上下文注入 · time-context 2026-12-29 20:40:00",
            "[time-context] 2026-12-29 20:10:00",
            "<time-context>2026-12-29 20:10:00</time-context>",
        ] {
            assert!(is_automated_context_injection(&ChatMessage::text("user", injected)));
        }

        // #114 end-to-end: 5 distinct click coordinates do NOT trigger loop guard.
        let mut coord_msgs = vec![ChatMessage::text("user", "scan row")];
        for k in 0..5 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"click\"><｜DSML｜ parameter name=\"x\" string=\"false\">{}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                100 + k * 10
            ));
            coord_msgs.push(a);
            coord_msgs.push(ChatMessage::text("tool", "ok"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&coord_msgs), CrossTurnLoopAction::None);

        // #117 & #129: HTTP error preview redacts secrets, Bearer tokens, and JWTs BEFORE truncation (UTF-8 safe).
        let secret_body = "{\"error\":\"模型不存在 'sk-live-FAKE1234567890abcdef' Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.FAKEsignature1234567890 does not exist\nline2\"}";
        let prev = http_error_log_preview(secret_body);
        assert!(!prev.contains("sk-live-FAKE1234567890abcdef"), "secret leaked: {prev}");
        assert!(!prev.contains("FAKEsignature1234567890"), "Bearer/JWT leaked: {prev}");
        assert!(!prev.contains('\n') && !prev.contains('\r'), "control char leaked: {prev}");
        let jwt_only = http_error_log_preview("bad id eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.SIG9876543210");
        assert!(!jwt_only.contains("SIG9876543210"), "standalone JWT leaked: {jwt_only}");

        // Period-4..8 & shuffled-cycle cross-turn loop breaker (production 31-min A->B->C->D loop!).
        let cmds4 = [
            "check_node",
            "check_playwright",
            "check_local_pkg",
            "check_test_deps",
        ];
        let mut p4_msgs = vec![ChatMessage::text("user", "verify browser UI")];
        for cyc in 0..3 {
            for (k, cmd) in cmds4.iter().enumerate() {
                if cyc == 1 && k == 3 {
                    p4_msgs.push(ChatMessage::text("user", "[time-context] 2026-12-29 20:10:00"));
                }
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                p4_msgs.push(a);
                p4_msgs.push(ChatMessage::text("tool", "not found"));
            }
            if cyc == 1 {
                assert!(
                    matches!(detect_cross_turn_tool_loop(&p4_msgs), CrossTurnLoopAction::Pivot { period: 4, cycles: 2, .. }),
                    "period-4 cycle must Pivot after 2 cycles"
                );
            }
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&p4_msgs), CrossTurnLoopAction::Break { period: 4, cycles: 3, .. }),
            "period-4 cycle must Break at 3 cycles"
        );
        // Shuffled 4-command stagnation (A,B,C,D -> A,C,B,D -> B,A,D,C -> C,D) must Break at 14 turns.
        let shuf = [0, 1, 2, 3, 0, 2, 1, 3, 1, 0, 3, 2, 2, 3];
        let mut shuf_msgs = vec![ChatMessage::text("user", "verify ui")];
        for &idx in &shuf {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">{}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                cmds4[idx]
            ));
            shuf_msgs.push(a);
            shuf_msgs.push(ChatMessage::text("tool", "not found"));
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&shuf_msgs), CrossTurnLoopAction::Break { .. }),
            "shuffled 4-command stagnation must Break at 14 turns"
        );

        // Post-restart recovery & multimodal `read_image` follow-up loop-guard regression tests:
        // 1) `/v1/responses` stateless replay with `type: "reasoning"` must attach to `assistant.reasoning_content`
        //    (NEVER emit fake `role: "user"` turns) so 2-command loops are still caught.
        let mut resp_items = Vec::new();
        resp_items.push(r#"{"role":"user","content":"Log into RDP"}"#.to_string());
        for c in 0..3 {
            resp_items.push(format!(r#"{{"type":"reasoning","id":"rs_{c}a","content":[{{"type":"reasoning_text","text":"click arrow"}}]}}"#));
            resp_items.push(format!(r#"{{"type":"function_call","call_id":"c_{c}a","name":"run_command","arguments":"{{\"cmd\":\"click_arrow\"}}"}}"#));
            resp_items.push(format!(r#"{{"type":"function_call_output","call_id":"c_{c}a","output":"ok"}}"#));
            resp_items.push(format!(r#"{{"type":"reasoning","id":"rs_{c}b","summary":[{{"type":"summary_text","text":"inspect screenshot"}}]}}"#));
            resp_items.push(format!(r#"{{"type":"function_call","call_id":"c_{c}b","name":"read_image","arguments":"{{\"path\":\"rdp62061.png\"}}"}}"#));
            resp_items.push(format!(r#"{{"type":"function_call_output","call_id":"c_{c}b","output":"loaded"}}"#));
        }
        let resp_replay = parse_json(&format!(r#"{{"input":[{}]}}"#, resp_items.join(","))).unwrap();
        let mut replay_msgs = Vec::new();
        append_responses_input_messages(resp_replay.get("input").unwrap(), true, &mut replay_msgs).unwrap();
        assert_eq!(replay_msgs.iter().filter(|m| m.role == "user").count(), 1, "reasoning items must NEVER become fake user messages");
        assert_eq!(replay_msgs[1].reasoning_content.as_deref(), Some("click arrow"));
        assert!(matches!(
            detect_cross_turn_tool_loop(&replay_msgs),
            CrossTurnLoopAction::Pivot { period: 2, cycles: 3, .. }
        ));
        // 2) Chat Completions `read_image` user-image follow-up + mid-restart empty assistant + `"继续"` nudge
        let tiny_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let (_, sample_imgs) = extract_multimodal_content_budget(
            Some(&parse_json(&format!(r#"[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{tiny_png}"}}}}]"#)).unwrap()),
            true,
            &mut ImageBudget::new(),
        ).unwrap();
        let mut rdp_msgs = vec![ChatMessage::text("user", "Log into RDP")];
        for c in 0..4 {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            rdp_msgs.push(a1);
            rdp_msgs.push(ChatMessage::text("tool", "ok"));
            if c == 2 {
                // Simulate mid-restart aborted empty assistant turn + user clicking "继续"
                rdp_msgs.push(ChatMessage::text("assistant", ""));
                rdp_msgs.push(ChatMessage::text("user", "继续"));
            }
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">rdp62061.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            rdp_msgs.push(a2);
            rdp_msgs.push(ChatMessage::text("tool", "Image loaded"));
            rdp_msgs.push(ChatMessage::multimodal("user", IMG_SENTINEL, sample_imgs.clone()));
        }
        rdp_msgs.push(ChatMessage::text("user", "继续"));
        assert!(
            matches!(detect_cross_turn_tool_loop(&rdp_msgs), CrossTurnLoopAction::Break { period: 2, cycles: 4, .. }),
            "2-command read_image + restart + 继续 must trigger Break at 4 cycles"
        );
        // 3) Post-Break relapse (`TXT` explanation -> `"继续"` -> repeats `A, B` again) + compact timestamp filenames + `上下文注入`
        let mut relapse = rdp_msgs.clone();
        relapse.push(ChatMessage::text("assistant", "I am stuck on the RDP screen after 4 identical attempts; please verify credentials."));
        relapse.push(ChatMessage::text("user", "继续"));
        relapse.push(ChatMessage::text("user", "上下文注入 · time-context 2026-12-29 20:40:00"));
        let mut ra1 = ChatMessage::text("assistant", "");
        ra1.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
        relapse.push(ra1);
        relapse.push(ChatMessage::text("tool", "ok"));
        let mut ra2 = ChatMessage::text("assistant", "");
        ra2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">rdp62061.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
        relapse.push(ra2);
        relapse.push(ChatMessage::text("tool", "Image loaded"));
        assert!(
            matches!(detect_cross_turn_tool_loop(&relapse), CrossTurnLoopAction::Pivot { .. }),
            "post-Break relapse after 继续 must Pivot immediately on 1 repeated cycle"
        );
        assert_eq!(
            normalize_loop_sig("shot_20261229_203011.png rdp-123456-click.png"),
            normalize_loop_sig("shot_20261230_204559.png rdp-987654-click.png")
        );

        // Genuine human image question after assistant still resets!
        let mut human_img = rdp_msgs.clone();
        human_img.push(ChatMessage::text("assistant", "I am stuck on the RDP screen."));
        human_img.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} What error is shown here?"), sample_imgs.clone()));
        assert_eq!(detect_cross_turn_tool_loop(&human_img), CrossTurnLoopAction::None);
        // #147: genuine short human image replies right after a tool turn (even without `?`) reset,
        // and `"继续"` right after a substantive plain-text Break explanation grants a fresh turn.
        for short_caption in ["看看这个", "see attached screenshot", "Image looks blurry"] {
            let mut m_img = loop_msgs.clone();
            m_img.push(ChatMessage::text("tool", "ok"));
            m_img.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} {short_caption}"), sample_imgs.clone()));
            assert_eq!(detect_cross_turn_tool_loop(&m_img), CrossTurnLoopAction::None, "human image reply must reset: {short_caption}");
        }
        let mut after_break_txt = rdp_msgs.clone();
        after_break_txt.push(ChatMessage::text("assistant", "I am stuck on the RDP screen after 4 identical attempts; please verify credentials."));
        after_break_txt.push(ChatMessage::text("user", "继续"));
        assert_eq!(detect_cross_turn_tool_loop(&after_break_txt), CrossTurnLoopAction::None);

        // New hardening regressions:
        // 1) Variant time-context wrappers (`## time-context\n...`, `time-context\n...`, `[context: time-context]`)
        //    must be recognized when timestamped, while bare non-timestamped headings still reset.
        for injected_var in [
            "## time-context\n2026-12-30 08:30:00",
            "time-context\n2026-12-30 08:30",
            "[context: time-context] 2026-12-30 08:30:00",
            "[上下文注入] time-context 2026-12-30 08:30:00",
        ] {
            assert!(is_automated_context_injection(&ChatMessage::text("user", injected_var)), "must match: {injected_var}");
        }
        assert!(!is_automated_context_injection(&ChatMessage::text("user", "## time-context\nExplain how this works")));

        // 2) Client-wrapped read_image user follow-ups sharing the exact preceding filename (`File: ...rdp62061-click-arrow.png`)
        //    must NOT blind period-2 loop detection, while human questions mentioning the filename still reset!
        let mut rdp_wrapped = vec![ChatMessage::text("user", "Log into RDP")];
        for _ in 0..4 {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            rdp_wrapped.push(a1);
            rdp_wrapped.push(ChatMessage::text("tool", "ok"));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\rdp62061-click-arrow.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            rdp_wrapped.push(a2);
            rdp_wrapped.push(ChatMessage::text("tool", "loaded HyattToken\\runtime\\rdp62061-click-arrow.png"));
            rdp_wrapped.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} File: HyattToken\\runtime\\rdp62061-click-arrow.png"), sample_imgs.clone()));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&rdp_wrapped), CrossTurnLoopAction::Break { period: 2, cycles: 4, .. }));
        // Bare matching path also stays synthetic, while genuine human statements without `?` MUST reset (#159)!
        let mut rdp_bare = rdp_wrapped.clone();
        rdp_bare.pop();
        rdp_bare.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} HyattToken\\runtime\\rdp62061-click-arrow.png"), sample_imgs.clone()));
        assert!(matches!(detect_cross_turn_tool_loop(&rdp_bare), CrossTurnLoopAction::Break { period: 2, cycles: 4, .. }));
        for human_img_stmt in [
            "Why is rdp62061-click-arrow.png blank?",
            "rdp62061-click-arrow.png is blank.",
            "Please inspect rdp62061-click-arrow.png",
        ] {
            let mut rdp_q = rdp_wrapped.clone();
            rdp_q.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} {human_img_stmt}"), sample_imgs.clone()));
            assert_eq!(detect_cross_turn_tool_loop(&rdp_q), CrossTurnLoopAction::None, "human statement must reset: {human_img_stmt}");
        }

        // #151 & #152: WENFENG_REQ_LOG writes JSONL cleanly, auto-rotates at max_log_bytes, and surfaces I/O errors.
        let tmp_dir = std::env::temp_dir().join(format!("wenfeng_telemetry_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let log_file = tmp_dir.join("requests.jsonl");
        let log_str = log_file.to_string_lossy().to_string();
        append_req_telemetry_jsonl_to_path(&log_str, 64, "{\"ok\":1,\"fin\":\"stop\"}\n").unwrap();
        assert!(std::fs::read_to_string(&log_file).unwrap().contains("\"fin\":\"stop\""));
        append_req_telemetry_jsonl_to_path(&log_str, 64, "{\"ok\":2,\"fin\":\"tool_calls\",\"tc_hash\":\"deadbeef\"}\n").unwrap();
        // Exceeding 64-byte rotation cap rolls previous log to `.1` before writing next record.
        append_req_telemetry_jsonl_to_path(&log_str, 64, "{\"ok\":3,\"fin\":\"aborted\"}\n").unwrap();
        let rotated = format!("{log_str}.1");
        assert!(std::path::Path::new(&rotated).exists(), "rotation must create .1 archive");
        assert!(std::fs::read_to_string(&log_file).unwrap().contains("\"ok\":3"));
        // Unwritable path (parent is an existing regular file) returns explicit Err instead of silent drop (#152).
        let blocked = format!("{log_str}/nested.jsonl");
        assert!(append_req_telemetry_jsonl_to_path(&blocked, 64, "{\"ok\":4}\n").is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 3) Period-4 faster Break at 2*p+2 = 10 calls (after 2 ignored Pivot steps, not 12!).
        let mut p4_fast = vec![ChatMessage::text("user", "verify browser UI")];
        for step in 0..10usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">{}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                cmds4[step % 4]
            ));
            p4_fast.push(a);
            p4_fast.push(ChatMessage::text("tool", "not found"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&p4_fast), CrossTurnLoopAction::Break { period: 4, .. }));

        // 4) Single-tool consecutive timeout & failure stagnation (varied commands hitting repeated timeouts/errors),
        //    resetting cleanly when any turn succeeds with exit code 0!
        let mut to_msgs = vec![ChatMessage::text("user", "deploy app")];
        for k in 1..=5 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">curl -s http://host/step_{k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            to_msgs.push(a);
            to_msgs.push(ChatMessage::text("tool", "Command timed out after 300s"));
            if k == 2 {
                assert_eq!(detect_cross_turn_tool_loop(&to_msgs), CrossTurnLoopAction::None);
            } else if k == 3 {
                assert!(matches!(detect_cross_turn_tool_loop(&to_msgs), CrossTurnLoopAction::Pivot { cycles: 3, .. }));
            } else if k == 5 {
                assert!(matches!(detect_cross_turn_tool_loop(&to_msgs), CrossTurnLoopAction::Break { cycles: 5, .. }));
            }
        }
        // One exit-code-0 turn resets the timeout streak immediately!
        let mut ok_turn = ChatMessage::text("assistant", "");
        ok_turn.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">echo ok</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
        to_msgs.push(ok_turn);
        to_msgs.push(ChatMessage::text("tool", "Exit code: 0\nok"));
        assert_eq!(detect_cross_turn_tool_loop(&to_msgs), CrossTurnLoopAction::None);

        let mut fail_msgs = vec![ChatMessage::text("user", "build app")];
        for k in 1..=8 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">make target_{k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            fail_msgs.push(a);
            fail_msgs.push(ChatMessage::text("tool", "Exit code: 1\nbuild error"));
            if k == 5 {
                assert_eq!(detect_cross_turn_tool_loop(&fail_msgs), CrossTurnLoopAction::None);
            } else if k == 6 {
                assert!(matches!(detect_cross_turn_tool_loop(&fail_msgs), CrossTurnLoopAction::Pivot { cycles: 6, .. }));
            } else if k == 8 {
                assert!(matches!(detect_cross_turn_tool_loop(&fail_msgs), CrossTurnLoopAction::Break { cycles: 8, .. }));
            }
        }

        // #155: Pivot and Break must release exact-greedy top_k=1 so the 0.55/0.95 sampling override can act.
        let mut p2_msgs = vec![ChatMessage::text("user", "start")];
        for _ in 0..3 {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            p2_msgs.push(a1);
            p2_msgs.push(ChatMessage::text("tool", "ok"));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">rdp.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            p2_msgs.push(a2);
            p2_msgs.push(ChatMessage::text("tool", "same screenshot"));
        }
        let mut p2_params = SamplingParams::normalized(
            0.0, 0.9, 1, None, 32, false, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        p2_params.has_tools = true;
        let mut p2_has_tools = true;
        let p2_metrics = crate::scheduler::ServerMetrics::default();
        let p2_action = apply_cross_turn_tool_loop_guard(&mut p2_msgs, &mut p2_has_tools, &mut p2_params, &p2_metrics);
        assert!(matches!(p2_action, CrossTurnLoopAction::Pivot { period: 2, cycles: 3, .. }));
        assert_eq!(p2_params.top_k, 0, "Pivot must release exact-greedy top_k=1");
        assert_eq!(p2_params.temperature, 0.75);
        assert_eq!(p2_params.top_p, 0.95);
        assert!(!p2_params.thinking, "tiny max_tokens=32 skips micro-thinking");
        // Production max_tokens>=128 activates bounded micro-thinking while keeping tools enabled!
        let mut p2_mt_msgs = p2_msgs.clone();
        let mut p2_mt_params = SamplingParams::normalized(
            0.0, 0.9, 1, None, 4096, false, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        p2_mt_params.has_tools = true;
        let mut p2_mt_tools = true;
        let p2_mt_act = apply_cross_turn_tool_loop_guard(&mut p2_mt_msgs, &mut p2_mt_tools, &mut p2_mt_params, &p2_metrics);
        assert!(matches!(p2_mt_act, CrossTurnLoopAction::Pivot { period: 2, cycles: 3, .. }));
        assert!(p2_mt_tools && p2_mt_params.has_tools, "Pivot must keep tools enabled for autonomous continuation");
        assert!(p2_mt_params.thinking, "Pivot must activate micro-thinking to break non-thinking copy-head locks");
        assert_eq!(p2_mt_params.explicit_think_budget, Some(512));
        assert_eq!(p2_mt_params.temperature, 0.75);
        // Break also releases top_k=1 consistently.
        let mut brk_msgs = rdp_msgs.clone();
        let mut brk_params = SamplingParams::normalized(
            0.0, 0.9, 1, None, 32, false, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        brk_params.has_tools = true;
        let mut brk_has_tools = true;
        let brk_action = apply_cross_turn_tool_loop_guard(&mut brk_msgs, &mut brk_has_tools, &mut brk_params, &p2_metrics);
        assert!(matches!(brk_action, CrossTurnLoopAction::Break { .. }));
        assert!(!brk_has_tools && !brk_params.has_tools && brk_params.top_k == 0 && brk_params.temperature == 0.55 && brk_params.top_p == 0.95);

        // #120 & #126: pre-decode raw byte budget rejects oversized payload on BOTH chat and Anthropic image paths.
        let big_b64 = "A".repeat(4000); // ~3000 estimated raw bytes
        let part = parse_json(&format!(r#"[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{big_b64}"}}}}]"#)).unwrap();
        let mut tiny_raw_budget = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(1024);
        assert!(
            extract_multimodal_content_budget(Some(&part), true, &mut tiny_raw_budget)
                .unwrap_err()
                .contains("raw image bytes")
        );
        let anth_req = parse_json(&format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{big_b64}"}}}}]}}]}}"#
        )).unwrap();
        let mut tiny_anth_budget = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(1024);
        assert!(
            parse_anthropic_messages_with_budget(&anth_req, true, &mut tiny_anth_budget)
                .unwrap_err()
                .contains("raw image bytes")
        );
        // #137: mixed data-URL + HttpUrl enforces request-level raw byte budget BEFORE any network fetch.
        let tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let mixed_req = parse_json(&format!(
            r#"[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{tiny_png_b64}"}}}},{{"type":"image_url","image_url":{{"url":"https://example.com/big.png"}}}}]"#
        )).unwrap();
        let mut exact_budget = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(
            estimate_image_source_raw_bytes(&ImageSource::DataUrl(format!("data:image/png;base64,{tiny_png_b64}")))
        );
        assert!(
            extract_multimodal_content_budget(Some(&mixed_req), true, &mut exact_budget)
                .unwrap_err()
                .contains("raw image bytes")
        );
        // Fetch-path bound also enforces cap on inline RawBytes directly.
        assert!(
            vision::fetch_image_bytes_bounded(&ImageSource::RawBytes(vec![0u8; 2048]), 1024)
                .unwrap_err()
                .contains("raw image bytes")
        );
        // #144: `video_url` enforces request-level raw byte budget before decoding/ffmpeg.
        let vid_part = parse_json(&format!(
            r#"[{{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{big_b64}"}}}}]"#
        )).unwrap();
        let mut tiny_vid_budget = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(1024);
        assert!(
            extract_multimodal_content_budget(Some(&vid_part), true, &mut tiny_vid_budget)
                .unwrap_err()
                .contains("raw image bytes")
        );
        // #145: multi-remote-image preparation fetches sequentially with strictly shrinking caps so
        // concurrent workers can never transiently overshoot `WENFENG_MAX_IMAGE_RAW_MB`.
        let tiny_png_raw = vision::decode_base64(tiny_png_b64).unwrap();
        let png_len = tiny_png_raw.len();
        let remote_srcs = vec![
            ImageSource::HttpUrl("https://example.com/1.png".into()),
            ImageSource::HttpUrl("https://example.com/2.png".into()),
            ImageSource::HttpUrl("https://example.com/3.png".into()),
        ];
        let mut seen_caps = Vec::new();
        let mut b_ok = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(png_len * 2);
        let ok_imgs = prepare_images_parallel_budget_with(
            &remote_srcs[..2],
            &VisionConfig::default(),
            &mut b_ok,
            |_, cap| {
                seen_caps.push(cap);
                if png_len > cap {
                    Err(format!("downloaded raw image bytes ({png_len}) exceed limit ({cap})"))
                } else {
                    Ok(tiny_png_raw.clone())
                }
            },
        ).unwrap();
        assert_eq!(ok_imgs.len(), 2);
        assert_eq!(b_ok.used_raw_bytes, png_len * 2);
        assert_eq!(seen_caps, vec![png_len * 2, png_len]);

        let mut seen_caps_err = Vec::new();
        let mut b_err = ImageBudget::with_limits(64, 1_000_000).with_raw_byte_limit(png_len * 2);
        let err = prepare_images_parallel_budget_with(
            &remote_srcs,
            &VisionConfig::default(),
            &mut b_err,
            |_, cap| {
                seen_caps_err.push(cap);
                if png_len > cap {
                    Err(format!("downloaded raw image bytes ({png_len}) exceed limit ({cap})"))
                } else {
                    Ok(tiny_png_raw.clone())
                }
            },
        ).unwrap_err();
        assert!(err.contains("raw image bytes"));
        assert_eq!(seen_caps_err, vec![png_len * 2, png_len, 0]);
    }

    #[test]
    fn test_live_tool_closing_split_before_trailing_prose() {
        let mut stop_flt = StopFilter::new(&["Z".repeat(22)]);
        let mut parser = StreamToolParser::new_live_streaming(true, vec!["f".to_string()]);
        let raw = r#"<｜DSML｜invoke name="f"><｜DSML｜parameter name="x" string="true"/></｜DSML｜invoke>OK"#;
        let (e1, stopped) = stop_flt.push(raw);
        assert!(!stopped);
        let (p1, _) = parser.push_content(&e1);
        assert!(p1.is_empty());
        let l1 = parser.take_live_tool_events();
        assert!(matches!(l1.first(), Some(LiveToolEvent::Start { name }) if name == "f"));
        assert!(!l1.iter().any(|e| matches!(e, LiveToolEvent::End(_))));

        let flt_tail = stop_flt.finish();
        let (p2, _) = parser.push_content(&flt_tail);
        let (p3, _) = parser.finish_with_length(false);
        assert_eq!(format!("{p2}{p3}"), "OK");
        let (closing, remaining) = split_closing_live_events(parser.take_live_tool_events());
        assert!(closing.iter().any(|e| matches!(e, LiveToolEvent::End(_))));
        assert!(remaining.is_empty());
    }

    #[test]
    fn test_align_logprobs_retains_straddling_leading_token_after_stripped_wrapper() {
        let toks = [10i32, 11, 12];
        let lps = [Some(-0.1), Some(-0.2), Some(-0.3)];
        let decode = |tid: i32| -> &'static [u8] {
            match tid {
                10 => "</｜DSML｜ calls>".as_bytes(),
                11 => b"\nHello",
                12 => b" world",
                _ => b"",
            }
        };
        let aligned = align_logprob_indices_to_content(&toks, &[0, 1, 2], b"Hello world", decode);
        assert_eq!(aligned, vec![1, 2]);
        let json = format_chat_logprobs_json_with(&toks, &lps, &aligned, b"Hello world", 0, decode);
        let parsed = parse_json(&json).expect("valid logprobs json");
        let arr = parsed.get("content").and_then(|v| v.as_arr()).expect("content array");
        assert_eq!(arr.len(), 2);
        let concat_bytes: Vec<u8> = arr
            .iter()
            .flat_map(|it| it.get("bytes").and_then(|v| v.as_arr()).unwrap().iter())
            .map(|b| b.as_i64().unwrap() as u8)
            .collect();
        assert_eq!(concat_bytes, b"Hello world");

        let toks2 = [10i32, 13];
        let lps2 = [Some(-0.1), Some(-0.25)];
        let decode2 = |tid: i32| -> &'static [u8] {
            match tid {
                10 => "</｜DSML｜ calls>".as_bytes(),
                13 => b"\nHello\n\n",
                _ => b"",
            }
        };
        let aligned2 = align_logprob_indices_to_content(&toks2, &[0, 1], b"Hello", decode2);
        assert_eq!(aligned2, vec![1]);
        let json2 = format_chat_logprobs_json_with(&toks2, &lps2, &aligned2, b"Hello", 0, decode2);
        let parsed2 = parse_json(&json2).expect("valid double-straddle logprobs json");
        let arr2 = parsed2.get("content").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(arr2.len(), 1);
        assert_eq!(arr2[0].get("token").and_then(|v| v.as_str()), Some("Hello"));
    }

    #[test]
    fn test_issues_160_to_163_image_captions_doc_prose_and_telemetry_filter() {
        let tiny_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let (_, sample_imgs) = extract_multimodal_content_budget(
            Some(&parse_json(&format!(r#"[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{tiny_png}"}}}}]"#)).unwrap()),
            true,
            &mut ImageBudget::new(),
        ).unwrap();
        let make_loop = |tool_path: &str, caption: &str| -> Vec<ChatMessage> {
            let mut msgs = vec![ChatMessage::text("user", "Log into RDP")];
            for _ in 0..4 {
                let mut a1 = ChatMessage::text("assistant", "");
                a1.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click_arrow</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
                msgs.push(a1);
                msgs.push(ChatMessage::text("tool", "ok"));
                let mut a2 = ChatMessage::text("assistant", "");
                a2.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">{tool_path}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
                msgs.push(a2);
                msgs.push(ChatMessage::text("tool", format!("loaded {tool_path}")));
                msgs.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} {caption}"), sample_imgs.clone()));
            }
            msgs
        };
        // #160: spaced & case-variant filenames stay synthetic.
        assert!(matches!(detect_cross_turn_tool_loop(&make_loop("C:\\Users\\me\\Screenshot 2026-12-30 at 14.35.12.png", "File: C:\\Users\\me\\Screenshot 2026-12-30 at 14.35.12.png")), CrossTurnLoopAction::Break { period: 2, .. }));
        assert!(matches!(detect_cross_turn_tool_loop(&make_loop("C:\\Users\\me\\Screenshot 2026-12-30 at 14.35.12.png", "C:\\Users\\me\\Screenshot 2026-12-30 at 14.35.12.png")), CrossTurnLoopAction::Break { period: 2, .. }));
        assert!(matches!(detect_cross_turn_tool_loop(&make_loop("HyattToken\\runtime\\RDP62061-Click-Arrow.PNG", "File: HyattToken\\runtime\\rdp62061-click-arrow.png")), CrossTurnLoopAction::Break { period: 2, .. }));
        // #161: human captions starting with wrapper phrases reset, while pure wrappers stay synthetic.
        for human in [
            "attached image is blank. What should I do?",
            "image loaded from the path looks wrong, why?",
            "screenshot: nothing changed, why?",
            "已读取图片，但它是空白的，为什么？",
            "图片：这是报错截图，请分析一下",
            "Screenshot 2026-12-30 at 14.35.12.png is blank.",
            "[image] this looks blank, why?",
            "[screenshot] nothing changed, why?",
            "[tool] the output looks wrong, why?",
            "[image] this looks blank.",
            "[screenshot] the screen is still red.",
            "[tool] the output looks wrong.",
        ] {
            assert_eq!(detect_cross_turn_tool_loop(&make_loop("C:\\Users\\me\\Screenshot 2026-12-30 at 14.35.12.png", human)), CrossTurnLoopAction::None, "must reset: {human}");
        }
        for wrapper in ["attached image", "[image]", "[screenshot: /tmp/rdp.png]", "[image] rdp.png", "[image]: rdp.png", "image loaded", "screenshot: /tmp/rdp.png", "已读取图片", "图片: rdp.png"] {
            assert!(matches!(detect_cross_turn_tool_loop(&make_loop("rdp.png", wrapper)), CrossTurnLoopAction::Break { period: 2, .. }), "must stay synthetic: {wrapper}");
        }
        // #162, #170, #182, #183: doc/source prose stays neutral (including bare `Timeout ...`),
        // while prefixed network errors, timeouts after leading output, and error-prefixed lines match.
        assert_eq!(classify_tool_feedback("Connecting to host...\nCommand timed out after 300s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Error: connection reset\nCommand timed out after 300s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Error: connection reset"), (false, true, false));
        assert_eq!(classify_tool_feedback("Error: ECONNRESET"), (false, true, false));
        assert_eq!(classify_tool_feedback("ssh: connect to host 10.0.0.1 port 22: Connection timed out"), (false, true, true));
        assert_eq!(classify_tool_feedback("curl: (28) Operation timed out after 30001 milliseconds"), (false, true, true));
        assert_eq!(classify_tool_feedback("dial tcp 10.0.0.1:443: i/o timeout"), (false, true, true));
        assert_eq!(classify_tool_feedback("Error: connect ETIMEDOUT 10.0.0.1:443"), (false, true, true));
        assert_eq!(classify_tool_feedback("Error: getaddrinfo ENOTFOUND host.example"), (false, true, false));
        assert_eq!(classify_tool_feedback("Connecting to host...\nError: connection reset"), (false, true, false));
        assert_eq!(classify_tool_feedback("Error: Timeout after 30s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Config snapshot 1\nTimeout after 30s is the default for requests.\nStatus: OK"), (false, false, false));
        assert_eq!(classify_tool_feedback("Timeout after 30s is the default for requests."), (false, false, false));
        assert_eq!(classify_tool_feedback("Error: documentation example\nThis section explains connection refused."), (false, false, false));
        assert_eq!(classify_tool_feedback("# Timeout Policy\nRequests timeout after 30 seconds by default.\nRetries: 2."), (false, false, false));
        let mut to_hdr_msgs = vec![ChatMessage::text("user", "Deploy service")];
        for k in 1..=5 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">deploy step {k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            to_hdr_msgs.push(a);
            to_hdr_msgs.push(ChatMessage::text("tool", "Connecting to host...\nCommand timed out after 300s"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&to_hdr_msgs), CrossTurnLoopAction::Break { period: 1, cycles: 5, .. }));
        let mut reset_msgs = vec![ChatMessage::text("user", "Deploy service")];
        for k in 1..=6 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">deploy step {k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            reset_msgs.push(a);
            reset_msgs.push(ChatMessage::text("tool", "Error: connection reset"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&reset_msgs), CrossTurnLoopAction::Pivot { cycles: 6, .. }));
        assert_eq!(classify_tool_feedback("Exit code: 0\n# Timeout Policy\nRequests timeout after 30 seconds by default."), (true, false, false));
        assert_eq!(classify_tool_feedback("# Timeout Policy\nRequests timeout after 30 seconds by default."), (false, false, false));
        assert_eq!(classify_tool_feedback("Error: documentation example\nThis section explains connection refused."), (false, false, false));
        assert_eq!(classify_tool_feedback("Command timed out after 300s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Exit code: 124\nCommand timed out after 300s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Error: file not found"), (false, true, false));
        // #195: doc prose starting with timeout noun phrases or line-2+ `[error] example` stays
        // neutral while real timeout events and `[error]` failures still match.
        assert_eq!(classify_tool_feedback("Config snapshot 1\nTimed out requests are retried twice.\nStatus: OK"), (false, false, false));
        assert_eq!(classify_tool_feedback("Config snapshot 1\nDeadline exceeded errors are retried.\nStatus: OK"), (false, false, false));
        assert_eq!(classify_tool_feedback("Timed out requests are retried twice.\nConfig snapshot 1\nStatus: OK"), (false, false, false));
        assert_eq!(classify_tool_feedback("Config snapshot 1\n[error] example only\nStatus: OK"), (false, false, false));
        assert_eq!(classify_tool_feedback("Timed out after 30s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Timed out 30s"), (false, true, true));
        assert_eq!(classify_tool_feedback("Deadline exceeded"), (false, true, true));
        assert_eq!(classify_tool_feedback("Timed out: retrying"), (false, true, true));
        assert_eq!(classify_tool_feedback("Connection timed out. The host is down."), (false, true, true));
        assert_eq!(classify_tool_feedback("命令超时"), (false, true, true));
        assert_eq!(classify_tool_feedback("命令超时，正在重试"), (false, true, true));
        assert_eq!(classify_tool_feedback("[error] connection reset"), (false, true, false));
        assert_eq!(classify_tool_feedback("Config snapshot 1\n[error] connection reset\nStatus: OK"), (false, true, false));
        assert_eq!(classify_tool_feedback("Config snapshot 1\n[error]\nStatus: OK"), (false, true, false));
        assert_eq!(classify_tool_feedback("[error]"), (false, true, false));
        // #199: doc prose with adjunct/colon/digit/parenthesis/CJK forms stays neutral.
        for doc in [
            "Config snapshot 1\nTimed out after 30s is the default for requests.\nStatus: OK",
            "Config snapshot 1\nTimed out: requests are retried twice.\nStatus: OK",
            "Config snapshot 1\nTimed out 30s is the default for requests.\nStatus: OK",
            "Config snapshot 1\nTimed out (30s default) for requests.\nStatus: OK",
            "Config snapshot 1\nDeadline exceeded: retry twice.\nStatus: OK",
            "Config snapshot 1\nDeadline exceeded after 30s is the default.\nStatus: OK",
            "Connection timed out is the default for requests.",
            "Config snapshot 1\n命令超时：默认 30 秒\nStatus: OK",
            "Config snapshot 1\n请求超时：默认 30 秒\nStatus: OK",
        ] {
            assert_eq!(classify_tool_feedback(doc), (false, false, false), "doc prose must stay neutral: {doc}");
        }
        let mut doc_msgs = vec![ChatMessage::text("user", "Read docs")];
        for k in 1..=6 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            doc_msgs.push(a);
            doc_msgs.push(ChatMessage::text("tool", "Exit code: 0\nRequests timeout after 30 seconds. Error: example."));
        }
        assert_eq!(detect_cross_turn_tool_loop(&doc_msgs), CrossTurnLoopAction::None);
        for doc_body in [
            "Config snapshot\nTimed out requests are retried twice.\nStatus: OK",
            "Config snapshot\nDeadline exceeded errors are retried.\nStatus: OK",
            "Config snapshot\n[error] example only\nStatus: OK",
            "Config snapshot\nTimed out after 30s is the default for requests.\nStatus: OK",
            "Config snapshot\nTimed out: requests are retried twice.\nStatus: OK",
            "Config snapshot\nDeadline exceeded: retry twice.\nStatus: OK",
            "Config snapshot\n命令超时：默认 30 秒\nStatus: OK",
        ] {
            let mut dmsgs = vec![ChatMessage::text("user", "Read docs")];
            for k in 1..=6 {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
                dmsgs.push(a);
                dmsgs.push(ChatMessage::text("tool", doc_body));
            }
            assert_eq!(detect_cross_turn_tool_loop(&dmsgs), CrossTurnLoopAction::None, "doc prose must stay neutral: {doc_body}");
        }
        // #203: real timeout events containing common words (`retry later`, `config reload failed`,
        // `setting up connection`, `must`/`should retry`) must stay timed_out.
        for event in [
            "Config snapshot 1\nTimed out: retry later\nStatus: OK",
            "Config snapshot 1\nDeadline exceeded: retry after 5s\nStatus: OK",
            "Config snapshot 1\nTimed out: config reload failed\nStatus: OK",
            "Config snapshot 1\nTimed out: setting up connection\nStatus: OK",
            "Config snapshot 1\nTimed out: must retry after reconnect\nStatus: OK",
            "Config snapshot 1\nTimed out: should retry\nStatus: OK",
        ] {
            assert_eq!(classify_tool_feedback(event), (false, true, true), "real timeout event must stay timed_out: {event}");
        }
        let mut retry_later_msgs = vec![ChatMessage::text("user", "Run the check")];
        for k in 1..=6 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            retry_later_msgs.push(a);
            retry_later_msgs.push(ChatMessage::text("tool", "Config snapshot 1\nTimed out: retry later\nStatus: OK"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&retry_later_msgs), CrossTurnLoopAction::Break { period: 1, cycles: 6, .. }));
        // #212: operational events containing configuration/settings/expected/policy/configured stay timeouts.
        for event in [
            "Config snapshot 1\nTimed out: configuration reload failed\nStatus: OK",
            "Config snapshot 1\nTimed out: settings sync failed\nStatus: OK",
            "Config snapshot 1\nTimed out: expected response not received\nStatus: OK",
            "Config snapshot 1\nTimed out: policy check failed\nStatus: OK",
            "Config snapshot 1\nTimed out: configured endpoint unreachable\nStatus: OK",
        ] {
            assert_eq!(classify_tool_feedback(event), (false, true, true), "real timeout event must stay timed_out: {event}");
        }
        for doc in [
            "Config snapshot 1\nTimed out: requests are configured to retry twice.\nStatus: OK",
            "Config snapshot 1\nTimed out: retry policy applies.\nStatus: OK",
            "Config snapshot 1\nTimed out: timeout policy is 30s.\nStatus: OK",
            "Config snapshot 1\nTimed out: configured timeout is 30s.\nStatus: OK",
            "Config snapshot 1\nTimed out: expected timeout 30s.\nStatus: OK",
        ] {
            assert_eq!(classify_tool_feedback(doc), (false, false, false), "doc prose with policy phrases must stay neutral: {doc}");
        }
        // #163: telemetry only counts/logs offered tool names.
        let offered = vec!["get_weather".to_string()];
        let unoffered = "BEFORE <｜DSML｜ calls><｜DSML｜ invoke name=\"SECRET_USER_TOKEN_123\"><｜DSML｜ parameter name=\"p\" string=\"true\">x</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls> AFTER";
        let (_out, tc_n, names, hash) = telemetry_tool_summary(unoffered, true, &offered);
        assert_eq!(tc_n, 0);
        assert!(names.is_empty() && hash.is_empty());
        let offered_ans = "BEFORE <｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls> AFTER";
        let (out3, tc_n3, names3, hash3) = telemetry_tool_summary(offered_ans, true, &offered);
        assert_eq!(tc_n3, 1);
        assert_eq!(names3, "get_weather");
        assert!(!hash3.is_empty() && out3 > 0);

        // Production harness-injection regressions:
        // 1) Client-side loop warnings (`You are repeating the exact same tool call...` and
        //    `Repeated tool call detected:\n- tool: pwsh\n- consecutive_calls: 5...`) AND
        //    >2 KB `<system-reminder>` blocks must NEVER reset WenFeng's CrossTurnLoopGuard!
        let mut harness_loop = vec![ChatMessage::text("user", "verify api")];
        for k in 1..=6 {
            if k == 2 {
                harness_loop.push(ChatMessage::text(
                    "user",
                    format!("<system-reminder>\nThe available skill catalog changed. {}\n</system-reminder>", "s".repeat(3800)),
                ));
            }
            if k == 4 {
                harness_loop.push(ChatMessage::text(
                    "user",
                    "You are repeating the exact same tool call with identical arguments. Carefully analyze the previous result before continuing.",
                ));
            }
            if k == 5 {
                harness_loop.push(ChatMessage::text(
                    "user",
                    format!("Repeated tool call detected:\n- tool: pwsh\n- consecutive_calls: 5\n- arguments: {{\"command\":\"{}\"}}", "x".repeat(2500)),
                ));
            }
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">check_status</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            harness_loop.push(a);
            harness_loop.push(ChatMessage::text("tool", "same output"));
            if k == 4 || k == 5 {
                assert!(matches!(detect_cross_turn_tool_loop(&harness_loop), CrossTurnLoopAction::Pivot { period: 1, cycles: c, .. } if c == k));
            }
        }
        assert!(matches!(detect_cross_turn_tool_loop(&harness_loop), CrossTurnLoopAction::Break { period: 1, cycles: 6, .. }));
        // Genuine human question starting with the same words still resets!
        let mut human_q = harness_loop.clone();
        human_q.push(ChatMessage::text("user", "Repeated tool call detected: why did this happen?"));
        assert_eq!(detect_cross_turn_tool_loop(&human_q), CrossTurnLoopAction::None);

        // 2) 1-outlier Pivot relapse tolerance: A,B,C,D -> A,B',C,D -> A,B,C,D triggers Break at 12 turns!
        let relapse_cmds = ["c1", "c2", "c3", "c4", "c1", "c2_tweaked", "c3", "c4", "c1", "c2", "c3", "c4"];
        let mut rel_msgs = vec![ChatMessage::text("user", "debug")];
        for (idx, cmd) in relapse_cmds.iter().enumerate() {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            rel_msgs.push(a);
            rel_msgs.push(ChatMessage::text("tool", "same"));
            if idx == 9 {
                assert!(matches!(detect_cross_turn_tool_loop(&rel_msgs), CrossTurnLoopAction::Pivot { .. }), "10-turn 1-outlier relapse must Pivot");
            }
        }
        assert!(matches!(detect_cross_turn_tool_loop(&rel_msgs), CrossTurnLoopAction::Break { .. }), "12-turn 1-outlier relapse must Break");

        // 3) Unbounded counter-incrementing unchanged-state polling (Pivot @ 8, Break @ 12),
        //    resetting immediately on ANY state change and never firing on short numeric iteration!
        let mut poll_msgs = vec![ChatMessage::text("user", "monitor order")];
        let body_pad = "Invoke-RestMethod -Uri https://api.example.com/order/status -Headers @{Accept='application/json'} | ConvertTo-Json -Compress";
        for step in 1..=12 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'step={step}'; {body_pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            poll_msgs.push(a);
            poll_msgs.push(ChatMessage::text("tool", r#"before: {"no":"20261230181403426105","status":"已关闭","proc":"MAKE_ANOTHER_PURCHASE"}"#));
            if step == 7 {
                assert_eq!(detect_cross_turn_tool_loop(&poll_msgs), CrossTurnLoopAction::None);
            } else if step == 8 {
                assert!(matches!(detect_cross_turn_tool_loop(&poll_msgs), CrossTurnLoopAction::Pivot { period: 1, cycles: 8, .. }));
            } else if step == 12 {
                assert!(matches!(detect_cross_turn_tool_loop(&poll_msgs), CrossTurnLoopAction::Break { period: 1, cycles: 12, .. }));
            }
        }
        // Live p=1 >=260B counter-drifting script echoing its own counter with Exit code 0:
        // stays None through 13 turns (preserving #180's 10-turn progress runway), Pivots @ 14, Breaks @ 18!
        let mut echo_poll = vec![ChatMessage::text("user", "monitor remote runner")];
        for step in 1..=18usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'round={step}'; {body_pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            echo_poll.push(a);
            echo_poll.push(ChatMessage::text("tool", format!("Exit code: 0\nround={step} elapsed={step}s status=WAITING")));
            if step == 10 || step == 13 {
                assert_eq!(detect_cross_turn_tool_loop(&echo_poll), CrossTurnLoopAction::None);
            } else if step == 14 {
                assert!(matches!(detect_cross_turn_tool_loop(&echo_poll), CrossTurnLoopAction::Pivot { period: 1, cycles: 14, .. }));
            } else if step == 18 {
                assert!(matches!(detect_cross_turn_tool_loop(&echo_poll), CrossTurnLoopAction::Break { period: 1, cycles: 18, .. }));
            }
        }
        // #214: Short (<260B) non-paging p=1 counter-echoing polling caps at Pivot@16 / Break@22,
        // while short paging (`fetch(page=1..25)`) stays None!
        let mut short_echo = vec![ChatMessage::text("user", "poll short command")];
        for step in 1..=25usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'round={step}'</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            short_echo.push(a);
            short_echo.push(ChatMessage::text("tool", format!("Exit code: 0\nround={step} status=WAITING")));
            if step == 15 {
                assert_eq!(detect_cross_turn_tool_loop(&short_echo), CrossTurnLoopAction::None);
            } else if step == 18 {
                assert!(matches!(detect_cross_turn_tool_loop(&short_echo), CrossTurnLoopAction::Pivot { period: 1, cycles: 18, .. }));
            } else if step == 25 {
                assert!(matches!(detect_cross_turn_tool_loop(&short_echo), CrossTurnLoopAction::Break { period: 1, cycles: 25, .. }));
            }
        }
        // Any real state transition in tool output immediately resets the polling streak!
        let mut poll_changed = poll_msgs.clone();
        let mut a16 = ChatMessage::text("assistant", "");
        a16.dsml_calls = Some(format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'step=16'; {body_pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        ));
        poll_changed.push(a16);
        poll_changed.push(ChatMessage::text("tool", r#"before: {"no":"20261230181403426105","status":"PAID","proc":"DONE"}"#));
        assert_eq!(detect_cross_turn_tool_loop(&poll_changed), CrossTurnLoopAction::None);

        // 4) Period-4 gets 2 Micro-Thinking Pivot turns (8, 9 calls) before Break at 10 calls,
        //    AND outlier-relapse recovery still catches A,B,C,D,A,B,C,D,A,B',C,D!
        let mut p4_9 = vec![ChatMessage::text("user", "check browser")];
        let p4_cmds = ["c1", "c2", "c3", "c4", "c1", "c2", "c3", "c4", "c1"];
        for cmd in p4_cmds {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            p4_9.push(a);
            p4_9.push(ChatMessage::text("tool", "none"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&p4_9), CrossTurnLoopAction::Pivot { period: 4, .. }));
        let mut p4_10 = p4_9.clone();
        let mut a10 = ChatMessage::text("assistant", "");
        a10.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">c2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
        p4_10.push(a10);
        p4_10.push(ChatMessage::text("tool", "none"));
        assert!(matches!(detect_cross_turn_tool_loop(&p4_10), CrossTurnLoopAction::Break { period: 4, .. }));
        // If turn 10 emits B' (novel), guard yields None; the VERY NEXT relapse (C) Pivots immediately, and D Breaks!
        let mut p4_rel = p4_9.clone();
        for (k, cmd) in ["c2_tweaked", "c3", "c4"].iter().enumerate() {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            p4_rel.push(a);
            p4_rel.push(ChatMessage::text("tool", "none"));
            if k == 0 {
                assert_eq!(detect_cross_turn_tool_loop(&p4_rel), CrossTurnLoopAction::None);
            } else if k == 1 {
                assert!(matches!(detect_cross_turn_tool_loop(&p4_rel), CrossTurnLoopAction::Pivot { .. }));
            } else {
                assert!(matches!(detect_cross_turn_tool_loop(&p4_rel), CrossTurnLoopAction::Break { .. }));
            }
        }

        // 5) Period-2 digit-drifting GUI click <-> identical-screenshot loop (e.g. `Click(x±Δ, y±Δ)`
        //    alternating with `read_image(rdp62061-click-arrow.png)` + `"Here is the image from the tool output."`),
        //    while legitimate `#114` numeric pair iteration (`fetch(page=k) -> save(out_k.json)`) stays None!
        let mut gui_loop = vec![ChatMessage::text("user", "submit RDP password")];
        for step in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Click-Arrow -X {} -Y {}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                640 + step * 2,
                415 + step
            ));
            gui_loop.push(a1);
            gui_loop.push(ChatMessage::text("tool", format!("clicked {},{}", 640 + step * 2, 415 + step)));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\rdp62061-click-arrow.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            gui_loop.push(a2);
            gui_loop.push(ChatMessage::text("tool", "Image loaded"));
            gui_loop.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} Here is the image from the tool output."), sample_imgs.clone()));
            if step == 3 {
                assert_eq!(detect_cross_turn_tool_loop(&gui_loop), CrossTurnLoopAction::None);
            } else if step == 4 {
                assert!(matches!(detect_cross_turn_tool_loop(&gui_loop), CrossTurnLoopAction::Pivot { period: 2, cycles: 4, .. }));
            } else if step == 6 {
                assert!(matches!(detect_cross_turn_tool_loop(&gui_loop), CrossTurnLoopAction::Break { period: 2, cycles: 6, .. }));
            }
        }
        let mut legit_pair = vec![ChatMessage::text("user", "export 6 pages")];
        for page in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"page\" string=\"false\">{page}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            legit_pair.push(a1);
            legit_pair.push(ChatMessage::text("tool", format!("items for page {page}")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"save\"><｜DSML｜ parameter name=\"file\" string=\"true\">page_{page}.json</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            legit_pair.push(a2);
            legit_pair.push(ChatMessage::text("tool", format!("saved page_{page}.json")));
        }
        assert_eq!(detect_cross_turn_tool_loop(&legit_pair), CrossTurnLoopAction::None);
        // #172: Progressing pagination paired with a constant read must NOT trip Section 4!
        let mut static_pair = vec![ChatMessage::text("user", "Process the pages.")];
        for (idx, topic) in [
            "invoice totals and tax lines",
            "shipping address validation",
            "payment retry audit",
            "customer notes and refunds",
            "warehouse stock reservation",
            "fraud review checklist",
        ]
        .iter()
        .enumerate()
        {
            let page = idx + 1;
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"page\" string=\"false\">{page}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            static_pair.push(a1);
            static_pair.push(ChatMessage::text("tool", format!("Page {page} content: {topic} (unique paragraph {page}).")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            static_pair.push(a2);
            static_pair.push(ChatMessage::text("tool", "Image loaded"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&static_pair), CrossTurnLoopAction::None);
        // #186: p=2 pagination whose page output differs only in numbers (`Page {k}: 1 item`)
        // paired with a constant `read_image(logo.png)` must stay None, while GUI coordinate echo
        // (`clicked 642,416` tested in `gui_loop` above) still Pivots@4 / Breaks@6!
        let mut static_pair_num = vec![ChatMessage::text("user", "Process numeric pages.")];
        for page in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"page\" string=\"false\">{page}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            static_pair_num.push(a1);
            static_pair_num.push(ChatMessage::text("tool", format!("Page {page}: 1 item")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            static_pair_num.push(a2);
            static_pair_num.push(ChatMessage::text("tool", "Image loaded"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&static_pair_num), CrossTurnLoopAction::None);
        // #193: numeric-progress exemption requires paging call intent; GUI loops echoing x/y
        // coordinates, progress, percent, item, or page words must still Break@6!
        assert!(has_paging_call_context("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"page\" string=\"false\">2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
        assert!(!has_paging_call_context("<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
        assert!(!has_paging_call_context("<｜DSML｜ calls><｜DSML｜ invoke name=\"open_webpage\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://example.com</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
        // #200: common paging parameter keys qualify while command prose & quoted GUI labels do not!
        for paging_call in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"start\" string=\"false\">10</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter><｜DSML｜ parameter name=\"after\" string=\"true\">tok-1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"skip\" string=\"false\">20</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items?p=2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items?start=10&limit=10&since=2026-12-01&until=2026-12-31</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"body\" string=\"true\">{\"after\": \"tok-2\"}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"pageSize\" string=\"false\">10</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"pageToken\" string=\"true\">tok-1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"nextPageToken\" string=\"true\">tok-2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"perPage\" string=\"false\">25</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            // #207: paging words still qualify as DSML argument/tool names, URL path/query keys, or --flags.
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"cursor\" string=\"true\">tok-1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items/page/2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items?page=2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"query\" string=\"true\">items --page=2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch_pages\"><｜DSML｜ parameter name=\"id\" string=\"false\">2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            // #209/#211: remaining CamelCase/prefixed pagination keys, --k value flags, long/relative URL paths.
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"currentPage\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"nextCursor\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"startCursor\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"endCursor\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"continuationToken\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"starting_after\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"ending_before\" string=\"true\">tok-3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"since_id\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"max_id\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"query\" string=\"true\">items --limit 10 --start 20</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"query\" string=\"true\">items --after tok-1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/items/page/2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">/api/items/page/2</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ] {
            assert!(has_paging_call_context(paging_call), "paging call must qualify: {paging_call}");
        }
        for non_paging in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416 after 1s</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click text=Start; skip intro; limit fps</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -Title \"Start\" -Btn 'Next'</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">read_image /tmp/start.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            // #207/#211/#213: paging words, markup, JSON, URLs, flags, or local paths inside cmd/path/target values must NOT qualify!
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; Page Down</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; move cursor</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; batch step</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; chunk 1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">click text=Page Down; click \"Page Down\"</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -Title \"Page Down\" -Btn '[data-cursor]'</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"click\"><｜DSML｜ parameter name=\"target\" string=\"true\">Page Down (642,416)</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">read_image /tmp/page/1.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/page/1.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; click button[name=\"page\"]</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; echo '{\"page\":1}'</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; open http://x/?page=1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; fetch --start=0</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X 642 -Y 416; curl http://x/?start=0</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ] {
            assert!(!has_paging_call_context(non_paging), "GUI/command text must NOT qualify: {non_paging}");
        }
        for out in ["clicked {x}/{y}", "progress: {step}/10", "CPU {pct}%", "item {step}", "page {step}"] {
            let mut gui_marker = vec![ChatMessage::text("user", "submit RDP password")];
            for step in 1..=6usize {
                let (x, y) = (640 + step * 2, 415 + step);
                let text = out
                    .replace("{x}", &x.to_string())
                    .replace("{y}", &y.to_string())
                    .replace("{step}", &step.to_string())
                    .replace("{pct}", &(step * 10).to_string());
                let mut a1 = ChatMessage::text("assistant", "");
                a1.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X {x} -Y {y}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                gui_marker.push(a1);
                gui_marker.push(ChatMessage::text("tool", text));
                let mut a2 = ChatMessage::text("assistant", "");
                a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\rdp62061-click-arrow.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
                gui_marker.push(a2);
                gui_marker.push(ChatMessage::text("tool", "Image loaded"));
                gui_marker.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} Here is the image from the tool output."), sample_imgs.clone()));
                if step == 6 {
                    assert!(matches!(detect_cross_turn_tool_loop(&gui_marker), CrossTurnLoopAction::Break { period: 2, cycles: 6, .. }), "GUI marker loop must still Break: {out}");
                }
            }
        }
        // #207/#213: GUI p2 loop with paging words, markup, JSON, URLs, or flags inside `cmd` must still Break!
        for suffix in [
            "; Page Down",
            "; move cursor",
            "; batch step",
            "; chunk 1",
            "; click button[name=\"page\"]",
            "; echo '{\"page\":1}'",
            "; open http://x/?page=1",
            "; fetch --start=0",
        ] {
            let mut gui_page = vec![ChatMessage::text("user", "submit RDP password")];
            for step in 1..=6usize {
                let (x, y) = (640 + step * 2, 415 + step);
                let mut a1 = ChatMessage::text("assistant", "");
                a1.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Click-Arrow -X {x} -Y {y}{suffix}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                gui_page.push(a1);
                gui_page.push(ChatMessage::text("tool", format!("clicked {x}/{y}")));
                let mut a2 = ChatMessage::text("assistant", "");
                a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\rdp62061-click-arrow.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
                gui_page.push(a2);
                gui_page.push(ChatMessage::text("tool", "Image loaded"));
                gui_page.push(ChatMessage::multimodal("user", format!("{IMG_SENTINEL} Here is the image from the tool output."), sample_imgs.clone()));
                if step == 6 {
                    assert!(matches!(detect_cross_turn_tool_loop(&gui_page), CrossTurnLoopAction::Break { period: 2, cycles: 6, .. }), "GUI command prose must not mask p2 loop: {suffix}");
                }
            }
        }
        for (out, expect_none) in [("Page {k}: 1 item", true), ("{k}/10 done", true), ("Count {k}", false)] {
            let mut paging = vec![ChatMessage::text("user", "Process the pages.")];
            for page in 1..=6usize {
                let text = out.replace("{k}", &page.to_string());
                let mut a1 = ChatMessage::text("assistant", "");
                a1.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"page\" string=\"false\">{page}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
                paging.push(a1);
                paging.push(ChatMessage::text("tool", text));
                let mut a2 = ChatMessage::text("assistant", "");
                a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
                paging.push(a2);
                paging.push(ChatMessage::text("tool", "Image loaded"));
                if page == 6 {
                    let action = detect_cross_turn_tool_loop(&paging);
                    if expect_none {
                        assert_eq!(action, CrossTurnLoopAction::None, "paging progress must stay None: {out}");
                    } else {
                        assert!(matches!(action, CrossTurnLoopAction::Break { period: 2, cycles: 6, .. }), "paging without marker must Break: {out}");
                    }
                }
            }
        }
        for (args, label) in [
            ("<｜DSML｜ parameter name=\"start\" string=\"false\">{page_x}</｜DSML｜ parameter>", "start"),
            ("<｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter><｜DSML｜ parameter name=\"after\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "limit+after"),
            ("<｜DSML｜ parameter name=\"skip\" string=\"false\">{page_x}</｜DSML｜ parameter>", "skip"),
            ("<｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items?p={page}</｜DSML｜ parameter>", "url?p"),
            ("<｜DSML｜ parameter name=\"pageSize\" string=\"false\">{page_x}</｜DSML｜ parameter>", "pageSize"),
            ("<｜DSML｜ parameter name=\"pageToken\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "pageToken"),
            ("<｜DSML｜ parameter name=\"nextPageToken\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "nextPageToken"),
            ("<｜DSML｜ parameter name=\"perPage\" string=\"false\">{page_x}</｜DSML｜ parameter>", "perPage"),
            ("<｜DSML｜ parameter name=\"currentPage\" string=\"false\">{page}</｜DSML｜ parameter>", "currentPage"),
            ("<｜DSML｜ parameter name=\"nextCursor\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "nextCursor"),
            ("<｜DSML｜ parameter name=\"startCursor\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "startCursor"),
            ("<｜DSML｜ parameter name=\"endCursor\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "endCursor"),
            ("<｜DSML｜ parameter name=\"continuationToken\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "continuationToken"),
            ("<｜DSML｜ parameter name=\"starting_after\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "starting_after"),
            ("<｜DSML｜ parameter name=\"ending_before\" string=\"true\">tok-{page}</｜DSML｜ parameter>", "ending_before"),
            ("<｜DSML｜ parameter name=\"since_id\" string=\"false\">{page}</｜DSML｜ parameter>", "since_id"),
            ("<｜DSML｜ parameter name=\"max_id\" string=\"false\">{page}</｜DSML｜ parameter>", "max_id"),
            ("<｜DSML｜ parameter name=\"query\" string=\"true\">items --limit 10 --start {page_x}</｜DSML｜ parameter>", "flag space --limit/--start"),
            ("<｜DSML｜ parameter name=\"query\" string=\"true\">items --after tok-{page}</｜DSML｜ parameter>", "flag space --after"),
            ("<｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/items/page/{page}</｜DSML｜ parameter>", "long url path"),
            ("<｜DSML｜ parameter name=\"url\" string=\"true\">/api/items/page/{page}</｜DSML｜ parameter>", "relative url path"),
        ] {
            let mut paging = vec![ChatMessage::text("user", "Process the pages.")];
            for page in 1..=6usize {
                let params = args
                    .replace("{page}", &page.to_string())
                    .replace("{page_x}", &(page * 10).to_string());
                let mut a1 = ChatMessage::text("assistant", "");
                a1.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\">{params}</｜DSML｜ invoke></｜DSML｜ calls>"));
                paging.push(a1);
                paging.push(ChatMessage::text("tool", format!("Page {page}: 1 item")));
                let mut a2 = ChatMessage::text("assistant", "");
                a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">HyattToken\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
                paging.push(a2);
                paging.push(ChatMessage::text("tool", "Image loaded"));
                if page == 6 {
                    assert_eq!(detect_cross_turn_tool_loop(&paging), CrossTurnLoopAction::None, "paging progress must stay None ({label})");
                }
            }
        }

        // 6) Regression for 2026-12-30 #1321 / #1347 / #1360 long-task false breaks:
        //    a) Linear multi-stage long task (AAA -> BBB -> CCC -> DDD) has zero cyclic interleaving -> None!
        let mut linear_task = vec![ChatMessage::text("user", "deploy full stack")];
        for stage in ["stage_a", "stage_b", "stage_c", "stage_d"] {
            for _ in 0..3 {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{stage}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
                linear_task.push(a);
                linear_task.push(ChatMessage::text("tool", "Exit code: 0\nok"));
            }
        }
        assert_eq!(detect_cross_turn_tool_loop(&linear_task), CrossTurnLoopAction::None);

        //    b) Post-Break resume (`"继续"`) with brand-new command (`10738043` x2, #1347) must NOT
        //       inherit pre-Break stale tool history and trigger Break!
        let mut resumed_new = vec![ChatMessage::text("user", "setup win55")];
        for (i, cmd) in ["old_a", "old_a", "old_a", "old_a", "old_b", "old_b", "old_a", "old_a", "old_c", "old_d", "old_d"].iter().enumerate() {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"));
            resumed_new.push(a);
            resumed_new.push(ChatMessage::text("tool", if i < 9 { "Exit code: 0\nok" } else { "Exit code: 1\nerr" }));
        }
        // Even BEFORE Break (#1321): switching to `old_d` x2 must NOT trigger Section 2 Break!
        assert_eq!(detect_cross_turn_tool_loop(&resumed_new), CrossTurnLoopAction::None);
        // After a plain-text Break summary + user `"继续"` + brand-new command x2 (#1347) -> None!
        resumed_new.push(ChatMessage::text("assistant", "Previous step stalled; switching to global pip installation next."));
        resumed_new.push(ChatMessage::text("user", "继续"));
        for _ in 0..2 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">new_pip_install</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            resumed_new.push(a);
            resumed_new.push(ChatMessage::text("tool", "Exit code: 0\ninstalling..."));
        }
        assert_eq!(detect_cross_turn_tool_loop(&resumed_new), CrossTurnLoopAction::None);
        // True post-Break relapse into `old_a` right after `"继续"` is STILL caught!
        let mut resumed_relapse = vec![ChatMessage::text("user", "setup win55")];
        for _ in 0..5 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">old_a</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            resumed_relapse.push(a);
            resumed_relapse.push(ChatMessage::text("tool", "Exit code: 1\nerr"));
        }
        resumed_relapse.push(ChatMessage::text("assistant", "Previous step stalled after 5 identical failed attempts; please advise."));
        resumed_relapse.push(ChatMessage::text("user", "继续"));
        for _ in 0..4 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">old_a</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            resumed_relapse.push(a);
            resumed_relapse.push(ChatMessage::text("tool", "Exit code: 1\nerr"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&resumed_relapse), CrossTurnLoopAction::Pivot { period: 1, .. }));

        //    c) Exit-code-0 long-task command with actively changing text output (growing logs)
        //       must NEVER break at 5 calls; steady exit-0 polling gets 6/9 runway!
        let mut growing_log = vec![ChatMessage::text("user", "watch build")];
        let stages = ["compiling core", "compiling net", "compiling serve", "compiling cli", "linking bin", "running unit tests", "packaging"];
        for st in stages {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">tail_build_log</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            growing_log.push(a);
            growing_log.push(ChatMessage::text("tool", format!("Exit code: 0\nprogress: {st}")));
        }
        assert_eq!(detect_cross_turn_tool_loop(&growing_log), CrossTurnLoopAction::None);
        // #171: Numeric-only progress (`progress: 1/10`..`9/10`) with Exit code 0 is real progress!
        let mut numeric_progress = vec![ChatMessage::text("user", "watch build")];
        for k in 1..=9 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">tail_build_log</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            numeric_progress.push(a);
            numeric_progress.push(ChatMessage::text("tool", format!("Exit code: 0\nprogress: {k}/10")));
        }
        assert_eq!(detect_cross_turn_tool_loop(&numeric_progress), CrossTurnLoopAction::None);
        // #180 & #184: long scripts (>=260B DSML) with exit-0 numeric progress (incl. 4-digit
        // `1000/2000`) stay None at 8/12 calls; static args hit Section 1 at 14/18; real dates still fold!
        assert_ne!(normalize_loop_sig("progress: 1000/2000"), normalize_loop_sig("progress: 1001/2000"));
        assert_eq!(normalize_loop_sig("2026/12/30"), "#/#/#");
        assert_eq!(normalize_loop_sig("2026-12-30"), "#-#-#");
        assert_eq!(normalize_loop_sig("range: 1000-2000"), "range: 1000-2000");
        let mut long_static_num = vec![ChatMessage::text("user", "watch build")];
        for k in 1..=18 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">{body_pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            long_static_num.push(a);
            long_static_num.push(ChatMessage::text("tool", format!("Exit code: 0\nprogress: {}/2000", 1000 + k)));
            match k {
                8 | 12 | 13 => assert_eq!(detect_cross_turn_tool_loop(&long_static_num), CrossTurnLoopAction::None),
                14 => assert!(matches!(detect_cross_turn_tool_loop(&long_static_num), CrossTurnLoopAction::Pivot { period: 1, cycles: 14, .. })),
                18 => assert!(matches!(detect_cross_turn_tool_loop(&long_static_num), CrossTurnLoopAction::Break { period: 1, cycles: 18, .. })),
                _ => {}
            }
        }
        let mut long_changing_num = vec![ChatMessage::text("user", "watch build")];
        for k in 1..=18 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'progress={k}/20'; {body_pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            long_changing_num.push(a);
            long_changing_num.push(ChatMessage::text("tool", format!("Exit code: 0\nprogress: {k}/20")));
            if matches!(k, 8 | 12 | 14 | 18) {
                assert_eq!(detect_cross_turn_tool_loop(&long_changing_num), CrossTurnLoopAction::None);
            }
        }

        //    d) `classify_tool_feedback`: a succeeded (`Exit code: 0`) command reading error logs
        //       that mention `"exit code 1"` in their body must classify as succeeded, NOT failed!
        let log_read = "Reading /var/log/app.log\nline 1\nline 2\nline 3\n2026-12-30 previous child exited with code 1\nline 5\nline 6\nline 7\nExit code: 0";
        assert_eq!(classify_tool_feedback(log_read), (true, false, false));

        // 7) Regression for 2026-12-30 52-min `555->794->628` Period-3 digit/hex-drifting cycle
        //    AND 2nd micro-thinking Pivot zero-KV-cache-invalidation!
        let mut p3_drift = vec![ChatMessage::text("user", "verify remote service")];
        let pad_a = "Invoke-Command -ComputerName win55 -ScriptBlock { Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,Name,CPU; Get-NetTCPConnection -LocalPort 8080 }";
        let pad_b = "Invoke-Command -ComputerName win55 -ScriptBlock { Get-Content C:\\HyattToken\\runtime\\service.log -Tail 40; Test-Path C:\\HyattToken\\.venv\\Scripts\\python.exe }";
        let pad_c = "Invoke-Command -ComputerName win55 -ScriptBlock { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health -TimeoutSec 5 | Select-Object StatusCode }";
        for cyc in 1..=5usize {
            let hex_id = format!("{:08x}", 0xa1b2_c300u32 + cyc as u32);
            for (leg, (pad, tag)) in [(pad_a, "check_proc"), (pad_b, "check_log"), (pad_c, "check_http")].iter().enumerate() {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host '{tag} round={cyc} id={hex_id}'; {pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                p3_drift.push(a);
                // Even when tool output echoes the incrementing counter `round={cyc}` and hex id,
                // substantial scripts (`>=160B`) with identical digit/hex-folded outputs are caught!
                p3_drift.push(ChatMessage::text("tool", format!("Exit code: 0\n{tag} round={cyc} id={hex_id}: status=WAITING")));
                if leg == 2 {
                    if cyc == 2 {
                        assert_eq!(detect_cross_turn_tool_loop(&p3_drift), CrossTurnLoopAction::None);
                    } else if cyc == 3 || cyc == 4 {
                        assert!(matches!(detect_cross_turn_tool_loop(&p3_drift), CrossTurnLoopAction::Pivot { period: 3, cycles: c, .. } if c == cyc));
                    } else if cyc == 5 {
                        assert!(matches!(detect_cross_turn_tool_loop(&p3_drift), CrossTurnLoopAction::Break { period: 3, cycles: 5, .. }));
                    }
                }
            }
        }
        // #181: canonical 8-4-4-4-12 UUIDs fold cleanly to `#` in skeleton signatures so real-UUID
        // p3 drift Pivots at 3 cycles and Breaks at 5.
        assert_eq!(
            normalize_all_digits_sig("id a1b2c3d4-e5f0-4a7b-8c9d-0123456789ab ok"),
            normalize_all_digits_sig("id b2c3d4e5-f6a1-4b8c-9d0e-123456789abc ok")
        );
        let mut p3_uuid = vec![ChatMessage::text("user", "verify remote service")];
        for (cyc, uuid) in [
            "a1b2c3d4-e5f0-4a7b-8c9d-0123456789ab",
            "b2c3d4e5-f6a1-4b8c-9d0e-123456789abc",
            "c3d4e5f6-a7b2-4c9d-0e1f-23456789abcd",
            "d4e5f6a7-b8c3-4d0e-1f2a-3456789abcde",
            "e5f6a7b8-c9d4-4e1f-2a3b-456789abcdef",
        ]
        .iter()
        .enumerate()
        {
            let cyc = cyc + 1;
            for (leg, (pad, tag)) in [(pad_a, "check_proc"), (pad_b, "check_log"), (pad_c, "check_http")].iter().enumerate() {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host '{tag} round={cyc} id={uuid}'; {pad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                p3_uuid.push(a);
                p3_uuid.push(ChatMessage::text("tool", format!("Exit code: 0\n{tag} round={cyc} id={uuid}: status=WAITING")));
                if leg == 2 {
                    if cyc == 2 {
                        assert_eq!(detect_cross_turn_tool_loop(&p3_uuid), CrossTurnLoopAction::None);
                    } else if cyc == 3 {
                        assert!(matches!(detect_cross_turn_tool_loop(&p3_uuid), CrossTurnLoopAction::Pivot { period: 3, cycles: 3, .. }));
                    } else if cyc == 5 {
                        assert!(matches!(detect_cross_turn_tool_loop(&p3_uuid), CrossTurnLoopAction::Break { period: 3, cycles: 5, .. }));
                    }
                }
            }
        }
        // 2nd Micro-Thinking Pivot on a `thinking=false` session must strip prior historical
        // `reasoning_content` so the hot KV prefix remains 100% aligned (0 tokens invalidated)!
        let mut mt2_msgs = p3_drift[..p3_drift.len() - 12].to_vec(); // 3 full p=3 cycles -> Pivot!
        mt2_msgs[1].reasoning_content = Some("old micro-think from 23K tokens earlier".into());
        let mut mt2_params = SamplingParams::normalized(
            0.0, 0.9, 0, None, 4096, false, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        mt2_params.has_tools = true;
        let mut mt2_tools = true;
        let mt2_act = apply_cross_turn_tool_loop_guard(
            &mut mt2_msgs,
            &mut mt2_tools,
            &mut mt2_params,
            &crate::scheduler::ServerMetrics::default(),
        );
        assert!(matches!(mt2_act, CrossTurnLoopAction::Pivot { period: 3, cycles: 3, .. }));
        assert!(mt2_params.thinking && mt2_tools && mt2_params.has_tools);
        assert!(mt2_msgs[1].reasoning_content.is_none(), "2nd micro-think Pivot must clear prior reasoning_content to preserve 100% KV cache hit");
    }

    #[test]
    fn test_cross_turn_loop_guard_p1_edge_cases() {
        // 1. 2-part ranges & ratios stay distinct while full dates still fold to `#`.
        assert_ne!(normalize_loop_sig("read rows 1-10"), normalize_loop_sig("read rows 1-12"));
        assert_ne!(normalize_loop_sig("process batch 1/10"), normalize_loop_sig("process batch 1/12"));
        assert_ne!(normalize_loop_sig("pages 10-20"), normalize_loop_sig("pages 21-30"));
        assert_eq!(normalize_loop_sig("log 2026-12-30 ok"), normalize_loop_sig("log 2026-12-31 ok"));
        assert_eq!(normalize_loop_sig("log 12-30-26 ok"), normalize_loop_sig("log 12-31-26 ok"));

        // 2. Bracketed prose & unclosed `[image...` reset the guard; machine tags remain synthetic.
        assert!(is_synthetic_image_caption("[image]", "saved /tmp/a.png", None));
        assert!(is_synthetic_image_caption("[image: /tmp/a.png]", "saved /tmp/a.png", None));
        assert!(is_synthetic_image_caption("[screenshot #1]", "saved /tmp/a.png", None));
        assert!(!is_synthetic_image_caption("[image: this table is wrong, re-read row 5]", "saved /tmp/a.png", None));
        assert!(!is_synthetic_image_caption("[image unclosed caption", "saved /tmp/a.png", None));

        // 3. Last-line exit-0 symmetry: header non-zero exit code is not erased by trailing exit-0 text.
        assert_eq!(classify_tool_feedback("Exit code: 1\nchild process returned exit code 0"), (false, true, false));
        assert_eq!(classify_tool_feedback("ok\nExit code: 0"), (true, false, false));

        // 4. Parallel tool calls: sibling failure is not masked by sibling exit-0, and changing
        //    first tool output is not hidden by a constant second tool output.
        let dsml_par = "<｜DSML｜ calls><｜DSML｜ invoke name=\"check\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">poll_status</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut par_fail = vec![ChatMessage::text("user", "run checks")];
        for _ in 0..4 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(dsml_par.into());
            par_fail.push(a);
            par_fail.push(ChatMessage::text("tool", "Exit code: 0\nservice A healthy"));
            par_fail.push(ChatMessage::text("tool", "Exit code: 1\nservice B failed"));
        }
        assert!(matches!(detect_cross_turn_tool_loop(&par_fail), CrossTurnLoopAction::Pivot { period: 1, .. }));

        let mut par_prog = vec![ChatMessage::text("user", "run checks")];
        for i in 1..=7 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(dsml_par.into());
            par_prog.push(a);
            par_prog.push(ChatMessage::text("tool", format!("Exit code: 0\nprocessed step {i} of 10")));
            par_prog.push(ChatMessage::text("tool", "Exit code: 0\nheartbeat steady"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&par_prog), CrossTurnLoopAction::None);

        // 5. Pivot on small max_tokens (< 128) with thinking=true must NOT set think budget > max_tokens.
        let mut small_params = SamplingParams::normalized(
            0.0, 0.9, 0, None, 64, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        small_params.has_tools = true;
        let mut small_tools = true;
        let mut small_msgs = par_fail.clone();
        let act = apply_cross_turn_tool_loop_guard(
            &mut small_msgs,
            &mut small_tools,
            &mut small_params,
            &crate::scheduler::ServerMetrics::default(),
        );
        assert!(matches!(act, CrossTurnLoopAction::Pivot { .. }));
        assert_eq!(small_params.explicit_think_budget, None);
    }

    #[test]
    fn test_hallucinated_cn_invoke_tag_recovery() {
        let offered = vec!["get_weather".to_string()];
        let raw = "Checking now.\n<｜调用｜>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Beijing\"}}<｜DSML｜ parameter name=\"x\">junk</｜DSML｜ parameter>";
        match parse_model_tool_calls_ex(raw, &offered) {
            ToolParseOutcome::Parsed { output } => {
                assert_eq!(output.calls.len(), 1);
                assert_eq!(output.calls[0].name, "get_weather");
                assert!(output.calls[0].arguments_json.contains("Beijing"));
                assert_eq!(output.residual_content.as_deref(), Some("Checking now."));
            }
            other => panic!("expected Parsed, got {other:?}"),
        }
    }

    #[test]
    fn test_guard_issues_217_218_221_222_223() {
        // #217 & #222: camelCase compound/cursor keys, bare first query keys, and args/filter/search/options containers
        for dsml in [
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"nextPage\">2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"prevCursor\">c2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"afterId\">42</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">page=2&sort=asc</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"args\">items --page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"filter\">{\"page\":2}</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"search\">page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"options\">--page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
        ] {
            assert!(has_paging_call_context(dsml), "expected paging context for {dsml}");
        }
        // #223: GUI click tools with cursor/page/batch args must NOT trigger pagination exemption
        for gui_dsml in [
            "<｜DSML｜ invoke name=\"click\"><｜DSML｜ parameter name=\"x\">100</｜DSML｜ parameter><｜DSML｜ parameter name=\"cursor\">pointer</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"click\"><｜DSML｜ parameter name=\"x\">100</｜DSML｜ parameter><｜DSML｜ parameter name=\"page\">login</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"click\"><｜DSML｜ parameter name=\"x\">100</｜DSML｜ parameter><｜DSML｜ parameter name=\"batch\">b1</｜DSML｜ parameter></｜DSML｜ invoke>",
        ] {
            assert!(!has_paging_call_context(gui_dsml), "GUI tool must not match paging: {gui_dsml}");
        }
        // #221: operational copula/default timeout messages must remain real timeout events
        for ev in [
            "timed out: server is not responding",
            "timed out: connection was reset",
            "timed out: endpoints are down",
            "timed out: default gateway unreachable",
        ] {
            assert!(!timeout_head_is_prose(ev), "real timeout misclassified as prose: {ev}");
        }
        assert!(timeout_head_is_prose("timed out after 30s is the default for requests."));
        assert!(timeout_head_is_prose("timed out (30s default) for requests."));

        // #218: short (<260B) non-paging p=1 numeric-progress loops cap at Pivot@24 / Break@30
        let mut short_prog = vec![ChatMessage::text("user", "poll short progress")];
        for step in 1..=30usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Write-Host 'progress: {step}/20'</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            short_prog.push(a);
            short_prog.push(ChatMessage::text("tool", format!("Exit code: 0\nprogress: {step}/20 done")));
            if step == 23 {
                assert_eq!(detect_cross_turn_tool_loop(&short_prog), CrossTurnLoopAction::None);
            } else if step == 24 {
                assert!(matches!(detect_cross_turn_tool_loop(&short_prog), CrossTurnLoopAction::Pivot { period: 1, cycles: 24, .. }));
            } else if step == 30 {
                assert!(matches!(detect_cross_turn_tool_loop(&short_prog), CrossTurnLoopAction::Break { period: 1, cycles: 30, .. }));
            }
        }
    }

    #[test]
    fn test_greedy_copy_lock_stabilize_and_case_insensitive_time_context() {
        // 1. Case-insensitive & variant time-context wrappers must NOT reset a period-4 loop!
        for injected in [
            "[Time-Context] 2026-12-31 22:00:00",
            "[Time Context] 2026-12-31 22:00:00",
            "<TIME-CONTEXT>2026-12-31 22:00:00</TIME-CONTEXT>",
            "Current date: 2026-12-31 22:00:00",
            "系统时间：2026-12-31 22:00:00",
            "时间上下文: 2026-12-31 22:00:00",
        ] {
            assert!(is_automated_context_injection(&ChatMessage::text("user", injected)), "must match: {injected}");
        }
        // Genuine human questions must still reset!
        for human in [
            "Current date: why did this fail?",
            "系统时间：为什么超时？",
            "[Time Context] how does this work?",
        ] {
            assert!(!is_automated_context_injection(&ChatMessage::text("user", human)), "must reset: {human}");
        }

        // 2. Volatile latency durations (`0.42s`, `125ms`) fold in `normalize_loop_sig`, while
        //    coordinates, ports, ranges, and ratios stay distinct.
        assert_eq!(
            normalize_loop_sig("Exit code: 0\nfinished in 0.42s (125ms)"),
            normalize_loop_sig("Exit code: 0\nfinished in 1.89s (342ms)")
        );
        assert_ne!(normalize_loop_sig("port 8080"), normalize_loop_sig("port 8081"));
        assert_ne!(normalize_loop_sig("rows 1-10"), normalize_loop_sig("rows 1-12"));

        // 3. Exact p=1 exit-0 repeat whose stdout differs ONLY by volatile duration/PID triggers
        //    Pivot at 6 calls (NOT 14 calls!).
        let dsml_cmd = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">npm test</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut dur_msgs = vec![ChatMessage::text("user", "run tests")];
        for i in 1..=6 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(dsml_cmd.into());
            dur_msgs.push(a);
            dur_msgs.push(ChatMessage::text("tool", format!("Exit code: 0\npid={} took 0.{}s", 4100 + i, 20 + i)));
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&dur_msgs), CrossTurnLoopAction::Pivot { period: 1, cycles: 6, .. }),
            "volatile-latency identical exit-0 loop must Pivot at 6 calls, not 14"
        );

        // 4. Anti-relapse silent micro-think stabilization on turn #2 of a greedy (thk=0, T=0.0)
        //    identical repeat: activates bounded micro_think (<=256, T=0.45), keeps tools enabled,
        //    injects ZERO warning text, and leaves thinking=true / non-repeating calls untouched!
        let mut rep2 = vec![ChatMessage::text("user", "check env")];
        for _ in 0..2 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(dsml_cmd.into());
            rep2.push(a);
            rep2.push(ChatMessage::text("tool", "Exit code: 0\nnot found"));
        }
        let orig_tool_len = rep2.last().unwrap().content.len();
        let mut st_params = SamplingParams::normalized(
            0.0, 0.9, 1, None, 4096, false, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        st_params.has_tools = true;
        let mut st_tools = true;
        let act = apply_cross_turn_tool_loop_guard(
            &mut rep2,
            &mut st_tools,
            &mut st_params,
            &crate::scheduler::ServerMetrics::default(),
        );
        assert_eq!(act, CrossTurnLoopAction::None, "turn #2 stabilize must not escalate to Pivot/Break");
        assert!(st_tools && st_params.has_tools, "stabilize must keep tools enabled");
        assert!(st_params.thinking, "stabilize must wake up micro-thinking on greedy repeat #2");
        assert_eq!(st_params.explicit_think_budget, Some(512));
        assert_eq!(st_params.temperature, 0.45);
        assert_eq!(st_params.top_k, 0);
        assert_eq!(rep2.last().unwrap().content.len(), orig_tool_len, "stabilize must inject ZERO warning text");

        // 5. >=260B substantial script repeating 16 times with drifting non-progress stdout triggers
        //    Pivot-only (never Break) so 124-turn blind pwsh loops wake up cleanly!
        let long_body = "x".repeat(220);
        let mut pwsh_drift = vec![ChatMessage::text("user", "monitor cluster")];
        for i in 1..=16 {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">Write-Host 'step {i}'; {long_body}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            pwsh_drift.push(a);
            pwsh_drift.push(ChatMessage::text("tool", format!("Exit code: 0\nworker_{i} status_{}_ok", if i % 2 == 0 { "alpha" } else { "beta" })));
            if i == 15 {
                assert_eq!(detect_cross_turn_tool_loop(&pwsh_drift), CrossTurnLoopAction::None);
            }
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&pwsh_drift), CrossTurnLoopAction::Pivot { period: 1, cycles: 16, .. }),
            "16 identical-skeleton >=260B scripts with drifting stdout must Pivot (never Break)"
        );
    }

    #[test]
    fn test_issues_85_226_228_229_230_231() {
        // #85: Exact DeepSeek NgramHashState vision masking (image token 129264 stops n-gram lookback)
        let hist = [10, 11, 129_264, 129_264, 20, 21, 22, 23];
        let at = |p: usize| gpu_worker::build_engram_toks4(p as isize, true, |i| hist.get(i as usize).copied());
        assert_eq!(at(1), [11, 10, 2, 2]);
        assert_eq!(at(2), [2, 2, 2, 2], "image position itself must emit all PAD");
        assert_eq!(at(3), [2, 2, 2, 2], "second image position must emit all PAD");
        assert_eq!(at(4), [20, 2, 2, 2], "1st text token after image must not span image");
        assert_eq!(at(5), [21, 20, 2, 2], "2nd text token after image must stop at image");
        assert_eq!(at(6), [22, 21, 20, 2], "3rd text token after image must stop at image");
        assert_eq!(at(7), [23, 22, 21, 20], "4th text token after image sees full 4-gram");

        // #226: Keyboard / navigation / browser-automation GUI tools are recognized as GUI (not pagination)
        for gui in [
            "press_key", "key_press", "send_keys", "type_keys", "keyboard", "browser_navigate",
            "browser_scroll", "browser_drag", "browser_hover", "browser_select_option",
            "browser_goto", "browser_open", "fill", "select_option", "key_tap", "type_into",
            "hover", "web_scroll", "long_press",
        ] {
            assert!(is_gui_action_tool(gui), "expected GUI tool: {gui}");
        }
        for non_gui in ["fetch", "run_command", "pwsh", "browser_fetch", "api_key_lookup"] {
            assert!(!is_gui_action_tool(non_gui), "non-GUI tool misclassified: {non_gui}");
        }

        // #228 & #229: Cursor/token/keyset paging keys, whitespace-led bare query, and new containers
        for dsml in [
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"afterCursor\">c2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"nextToken\">t2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"start-after\">id2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"scroll_id\">s2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\"> page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">\npage=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"input\">{\"page\":2}</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"variables\">{\"afterCursor\":\"c2\"}</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"queryParams\">page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"formData\">page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"request\">{\"scroll_id\":2}</｜DSML｜ parameter></｜DSML｜ invoke>",
        ] {
            assert!(has_paging_call_context(dsml), "expected paging context: {dsml}");
        }
        assert!(!has_paging_call_context(
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"config\">{\"page\":2}</｜DSML｜ parameter></｜DSML｜ invoke>"
        ));
        assert!(!has_paging_call_context(
            "<｜DSML｜ invoke name=\"browser_scroll\"><｜DSML｜ parameter name=\"page\">tab-1</｜DSML｜ parameter></｜DSML｜ invoke>"
        ));

        // #230: Default-config timeout doc cues stay neutral while operational timeouts stay real events
        for doc in [
            "timed out: default timeout is 30s.",
            "timed out: the default is 30s.",
            "timed out: default: 30s.",
            "timed out: requests use the default 30s timeout.",
            "timed out: timeout defaults to 30s.",
            "timed out: default retry count is 3.",
            "timed out: default limit is 20 items.",
        ] {
            assert!(timeout_head_is_prose(doc), "doc prose misclassified as event: {doc}");
        }
        for ev in [
            "timed out: retrying",
            "timed out: server is not responding",
            "timed out: default gateway unreachable",
            "timed out: default timeout exceeded",
        ] {
            assert!(!timeout_head_is_prose(ev), "real event misclassified as prose: {ev}");
        }

        // #231: Fence/backtick openers before hallucinated CN invoke tags are stripped cleanly
        let offered = vec!["get_weather".to_string()];
        let fenced = "Let me check.\n```json\n<｜调用｜>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Beijing\"}}\n```";
        let ToolParseOutcome::Parsed { output } = parse_model_tool_calls_ex(fenced, &offered) else {
            panic!("expected fenced CN invoke parse");
        };
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.residual_content.as_deref(), Some("Let me check."));
        let inline_bt = "Checking now.\n`<｜调用｜>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Beijing\"}}`";
        let ToolParseOutcome::Parsed { output: out2 } = parse_model_tool_calls_ex(inline_bt, &offered) else {
            panic!("expected backtick CN invoke parse");
        };
        assert_eq!(out2.residual_content.as_deref(), Some("Checking now."));
    }

    #[test]
    fn test_p4_rephrased_intent_cycle_time_context_and_structural_pivot_enforcement() {
        let intents = [
            "Check local browser automation packages and Node version",
            "Check local browser automation availability for UI verification",
            "Check browser automation packages in existing local projects",
            "Check existing browser test dependencies in local projects",
        ];
        // Build 3 cycles where the shell command varies slightly every cycle (defeating exact &
        // digit-folded signatures) AND `[上下文注入 · time-context]` appears mid-cycle!
        let mut msgs = vec![ChatMessage::text("user", "Verify local UI automation setup and finish all tasks.")];
        for cyc in 0..3usize {
            for (step, intent) in intents.iter().enumerate() {
                if cyc == 1 && step == 3 {
                    msgs.push(ChatMessage::text("user", "[上下文注入 · time-context] 2027-01-01 00:15:00"));
                }
                let mut a = ChatMessage::text("assistant", "");
                let varied_cmd = match cyc {
                    0 => format!("node -v && npm ls --depth=0 # s{step}"),
                    1 => format!("node --version; pnpm list --depth 0 # alt{step}"),
                    _ => format!("which node; Get-ChildItem package.json # check{step}"),
                };
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"CommandLine\" string=\"true\">{varied_cmd}</｜DSML｜ parameter><｜DSML｜ parameter name=\"toolSummary\" string=\"true\">{intent}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                msgs.push(a);
                msgs.push(ChatMessage::text("tool", format!("exit code 0\nv22.12.{cyc}\nnone")));
            }
            if cyc == 0 {
                assert_eq!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::None);
            } else if cyc == 1 {
                // At 2 full cycles (8 calls, surviving mid-cycle time-context injection): Pivot!
                let mut p = SamplingParams::normalized(
                    0.0, 1.0, 0, None, 4096, false, None, None, Vec::new(),
                    &wenfeng_guard::ThinkingGuardConfig::default(),
                );
                p.has_tools = true;
                let mut ht = true;
                let mut m2 = msgs.clone();
                let act = apply_cross_turn_tool_loop_guard(&mut m2, &mut ht, &mut p, &crate::scheduler::ServerMetrics::default());
                assert!(matches!(act, CrossTurnLoopAction::Pivot { period: 4, cycles: 2, .. }), "got {act:?}");
                assert!(ht && p.has_tools, "Pivot must keep tools active");
                assert_eq!(p.min_think_tokens, 16, "Pivot must prevent thk=0 escape");
                assert!(p.force_tool_after_think, "Pivot must structurally force post-</think> DSML tool opener");
            }
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::Break { period: 4, cycles: 3, .. }),
            "3 full rephrased p=4 intent cycles must Break"
        );

        // Turn 5 onset (`A -> B -> C -> D -> A`) triggers early stabilize for BOTH thinking=false
        // AND greedy thinking=true (T=0.0) sessions!
        let mut onset = vec![ChatMessage::text("user", "Inspect browser packages.")];
        for step in 0..5usize {
            let intent = intents[step % 4];
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"CommandLine\" string=\"true\">cmd_{step}</｜DSML｜ parameter><｜DSML｜ parameter name=\"toolSummary\" string=\"true\">{intent}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            onset.push(a);
            onset.push(ChatMessage::text("tool", "exit code 0\nnone"));
        }
        let mut p_nothk = SamplingParams::normalized(
            0.0, 1.0, 0, None, 4096, false, None, None, Vec::new(),
            &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        p_nothk.has_tools = true;
        let mut ht1 = true;
        let mut o1 = onset.clone();
        let _ = apply_cross_turn_tool_loop_guard(&mut o1, &mut ht1, &mut p_nothk, &crate::scheduler::ServerMetrics::default());
        assert!(p_nothk.thinking && p_nothk.min_think_tokens == 16 && (p_nothk.temperature - 0.45).abs() < 1e-5);

        let mut p_thk = SamplingParams::normalized(
            0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(),
            &wenfeng_guard::ThinkingGuardConfig::default(),
        );
        p_thk.has_tools = true;
        let mut ht2 = true;
        let mut o2 = onset.clone();
        let _ = apply_cross_turn_tool_loop_guard(&mut o2, &mut ht2, &mut p_thk, &crate::scheduler::ServerMetrics::default());
        assert!((p_thk.temperature - 0.45).abs() < 1e-5 && p_thk.explicit_think_budget == Some(1024));

        // False-positive guard: single generic p=1 toolSummary ("Run unit tests") on distinct
        // commands with distinct outputs must NEVER trip Section 5!
        let mut p1_generic = vec![ChatMessage::text("user", "Run all tests.")];
        for i in 0..8usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"CommandLine\" string=\"true\">cargo test module_{i}</｜DSML｜ parameter><｜DSML｜ parameter name=\"toolSummary\" string=\"true\">Run workspace unit test suite</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            p1_generic.push(a);
            p1_generic.push(ChatMessage::text("tool", format!("exit code 0\nmodule_{i} passed ({i}/8)")));
        }
        assert_eq!(detect_cross_turn_tool_loop(&p1_generic), CrossTurnLoopAction::None);
    }

    #[test]
    fn test_guard_whitespace_after_query_separator() {
        // #237: whitespace between a query separator (?/&/;) and the bare first key is still a boundary.
        for value in [
            "? page=2",
            "?  page=2",
            "sort=asc& page=2",
            "sort=asc; page=2",
            " page=2",
            "\npage=2",
            "\tpage=2",
            "?page=2",
            "?  afterCursor=c2",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">{value}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "expected paging context for params={value:?}");
        }
        // Non-paging prose, metadata, and cmd values must remain negative.
        for dsml in [
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">set page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">note: page=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">pageCount=2</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"body\">{\"pageCount\":2}</｜DSML｜ parameter></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"run_command\"><｜DSML｜ parameter name=\"cmd\">curl \"https://x? page=2\"</｜DSML｜ parameter></｜DSML｜ invoke>",
        ] {
            assert!(!has_paging_call_context(dsml), "unexpected paging context for {dsml}");
        }
        // End-to-end p=2 paging loop with "? page=k" must stay exempt from Break.
        let mut msgs = vec![ChatMessage::text("user", "Fetch pages and inspect images.")];
        for k in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"params\">? page={k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            msgs.push(a1);
            msgs.push(ChatMessage::text("tool", format!("Page {k}: 1 item")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\">/tmp/p.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".to_string(),
            );
            msgs.push(a2);
            msgs.push(ChatMessage::text("tool", "ok"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::None);

        // #239: camelCase / snake_case paging compounds + keyset/token pairs & strict negatives.
        for key in [
            "prevPageToken", "lastPageToken", "firstPageToken", "pageCursor", "nextPageCursor",
            "prevPageCursor", "itemOffset", "recordOffset", "endOffset", "minOffset", "maxOffset",
            "byteOffset", "lastOffset", "pageStart", "pageEnd", "pageFrom", "pageTo", "cursorFrom",
            "cursorTo", "afterKey", "after_key", "beforeKey", "before_key", "firstKey", "first_key",
            "fromKey", "from_key", "toKey", "to_key", "prevToken", "prev_token",
        ] {
            assert!(is_paging_identifier(key, true), "expected paging identifier: {key}");
        }
        for neg in [
            "pageCount", "totalPages", "startAt", "endAt", "pageId", "fromId", "nextFrom",
            "last", "first", "top", "webpage", "pageTitle", "pageUrl",
        ] {
            assert!(!is_paging_identifier(neg, true), "non-paging identifier matched: {neg}");
        }

        // #243 & #237: snake_case keys, spaced `=`, YAML `k: v`, and long flags inside values.
        for val in [
            "next_page_token=tok2",
            "start_cursor=c2",
            "item_offset=20",
            "page_size=50",
            "current_page=3",
            "page_start=10",
            "after_page=2",
            "page = 2",
            "page: 2",
            "next_page_token: tok2",
            "{\"next_page_token\": \"tok2\"}",
            "--page-size=10",
            "--next-page-token 2",
            "--item-offset 2",
        ] {
            assert!(value_has_paging_key(val), "expected value paging key: {val:?}");
        }
        for neg_val in [
            "http://example.com/status",
            "pageCount: 2",
            "page_id=99",
            "set page = 2",
        ] {
            assert!(!value_has_paging_key(neg_val), "unexpected value paging key: {neg_val:?}");
        }

        // #240: extra paging containers (`arguments`, `kwargs`, `parameters`, `payloads`, `body_json`, `jsonBody`, `formBody`).
        for container in [
            "arguments", "kwargs", "parameters", "payloads", "body_json", "json_body", "jsonBody",
            "formBody", "form_body",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{container}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "expected container scan: {container}");
        }
        for skipped in ["metadata", "context", "config", "headers"] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{skipped}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(!has_paging_call_context(&dsml), "container should stay unscanned: {skipped}");
        }

        // #241: numeric default-config prose stays neutral; operational timeouts stay real events.
        for doc in [
            "timed out: default 30s timeout.",
            "timed out: the default 30s timeout.",
            "timed out: default 60s timeout.",
            "timed out: default timeout 30s.",
            "timed out: default timeout 60s.",
            "timed out: default value is 30s.",
            "timed out: defaults are 30s.",
            "timed out: default retry is 3.",
            "timed out: default limit 20 items.",
        ] {
            assert!(timeout_head_is_prose(doc), "default-config prose misclassified: {doc}");
        }
        for ev in [
            "timed out: default timeout exceeded",
            "timed out: default gateway unreachable",
            "timed out: retrying",
        ] {
            assert!(!timeout_head_is_prose(ev), "real timeout event misclassified: {ev}");
        }

        // #242: browser_* automation tools recognized structurally while browser_fetch/search stay non-GUI.
        for tool in [
            "browser_back", "browser_forward", "browser_reload", "browser_close", "browser_wait",
            "browser_evaluate", "browser_snapshot", "browser_fill_form", "browser_check",
            "browser_uncheck", "browser_upload_file", "browser_download_file", "browser_new_tab",
            "browser_switch_tab", "browser_close_tab", "browser_tab", "browser_open_tab",
            "browser_send_keys", "browser_type_text", "browser_wheel",
        ] {
            assert!(is_gui_action_tool(tool), "expected browser GUI tool: {tool}");
            let dsml = format!(
                "<｜DSML｜ invoke name=\"{tool}\"><｜DSML｜ parameter name=\"page\">tab-1</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(!has_paging_call_context(&dsml), "GUI tool masked by page arg: {tool}");
        }
        for non_gui in ["browser_fetch", "browser_search", "browser_query", "browser_api", "browser_request"] {
            assert!(!is_gui_action_tool(non_gui), "data tool misclassified as GUI: {non_gui}");
        }
    }

    #[test]
    fn test_guard_compact_paging_containers_prose_and_browser_data() {
        // #248: all-lowercase concatenated spellings & digit-suffixed page keys via structural DP.
        for key in [
            "pagesize", "perpage", "pagetoken", "nextpagetoken", "prevpagetoken", "lastpagetoken",
            "firstpagetoken", "currentpage", "pageindex", "pagenumber", "nextpagenumber",
            "pagelimit", "nextpage", "prevpage", "previouspage", "firstpage", "lastpage",
            "startpage", "endpage", "afterpage", "beforepage", "pagestart", "pageend",
            "pagefrom", "pageto", "startcursor", "endcursor", "nextcursor", "prevcursor",
            "previouscursor", "aftercursor", "beforecursor", "pagecursor", "nextpagecursor",
            "prevpagecursor", "cursorafter", "cursorbefore", "cursorfrom", "cursorto",
            "continuationtoken", "nexttoken", "prevtoken", "aftertoken", "beforetoken",
            "afterid", "beforeid", "sinceid", "maxid", "minid", "lastid", "firstid", "untilid",
            "scrollid", "afterkey", "beforekey", "firstkey", "lastkey", "nextkey", "startkey",
            "fromkey", "tokey", "startafter", "startingafter", "endbefore", "endingbefore",
            "searchafter", "startindex", "itemoffset", "recordoffset", "endoffset", "minoffset",
            "maxoffset", "byteoffset", "lastoffset", "nextoffset", "pageoffset", "startoffset",
            "page1", "page2", "page0", "page10", "page_1", "page_2", "page_10", "nextPage1",
            "nextpage1", "cursor2", "offset0",
        ] {
            assert!(is_paging_identifier(key, true), "expected compact/digit paging key: {key}");
            assert!(value_has_paging_key(&format!("{key}=2")), "expected query value match: {key}=2");
            assert!(value_has_paging_key(&format!("{{\"{key}\": 2}}")), "expected JSON value match: {key}");
        }
        for neg in [
            "webpage", "homepage", "rampage", "pageant", "pagecount", "totalpages", "pageid",
            "fromid", "startat", "endat", "nextfrom", "p1", "p2", "start1", "limit1", "next1",
            "last", "first", "top",
        ] {
            assert!(!is_paging_identifier(neg, true), "non-paging word matched: {neg}");
        }

        // #250: structural request/body/form/query wrapper containers.
        for container in [
            "requestBody", "request_body", "requestbody", "bodyParams", "body_params",
            "formFields", "form_fields", "queryString", "query_string", "querystring",
            "inputParams", "input_params", "paramsJson", "params_json", "dataParams",
            "data_params", "httpParams", "apiBody", "postData", "gqlVariables",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{container}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "expected wrapper container scan: {container}");
        }
        for skipped in [
            "metadata", "context", "config", "headers", "requestHeaders", "bodyMetadata",
            "requestContext", "configOptions", "cmd", "command", "path", "file", "target",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{skipped}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(!has_paging_call_context(&dsml), "container should stay unscanned: {skipped}");
        }

        // #251: numeric default-policy docs with colon/equals and spelled-out time units.
        for doc in [
            "timed out: default timeout: 30s.",
            "timed out: default timeout = 30s.",
            "timed out: default 30 seconds timeout.",
            "timed out: default 60 seconds limit.",
            "timed out: default value: 30s.",
            "timed out: default limit: 20 items.",
            "timed out: default retry: 3 attempts.",
            "timed out: default 500 milliseconds delay.",
            "timed out: default 2-minute timeout.",
        ] {
            assert!(timeout_head_is_prose(doc), "default-policy doc misclassified: {doc}");
        }
        for ev in [
            "timed out: default timeout exceeded",
            "timed out: default gateway unreachable",
            "timed out: retrying",
        ] {
            assert!(!timeout_head_is_prose(ev), "real timeout event misclassified: {ev}");
        }

        // #252: browser_* data-fetch verbs stay non-GUI so paging args are preserved; browser_download stays GUI.
        for data_tool in [
            "browser_get", "browser_list", "browser_read", "browser_get_page", "browser_scrape",
            "browser_extract", "browser_http", "browser_http_get",
        ] {
            assert!(!is_gui_action_tool(data_tool), "browser data tool misclassified as GUI: {data_tool}");
            let dsml = format!(
                "<｜DSML｜ invoke name=\"{data_tool}\"><｜DSML｜ parameter name=\"page\">2</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "browser data tool paging masked: {data_tool}");
        }
        assert!(is_gui_action_tool("browser_download"));
        assert!(is_gui_action_tool("browser_download_file"));
    }

    #[test]
    fn test_guard_stabilize_escalation_and_post_pivot_cooldown() {
        let mk_call = |cmd: &str| -> ChatMessage {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"execute_code\"><｜DSML｜ parameter name=\"code\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            a
        };
        let mut msgs = vec![ChatMessage::text("user", "Fix deployment.")];
        for _ in 0..2 {
            msgs.push(mk_call("run_old_script()"));
            msgs.push(ChatMessage::text("tool", "Exit code: 1\nerr"));
        }
        // 2 consecutive identical failing calls -> level 1 mild stabilize (temp=0.45, budget=1024).
        let mut p1 = SamplingParams::normalized(0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default());
        p1.has_tools = true;
        let mut ht1 = true;
        let mut m1 = msgs.clone();
        assert_eq!(apply_cross_turn_tool_loop_guard(&mut m1, &mut ht1, &mut p1, &crate::scheduler::ServerMetrics::default()), CrossTurnLoopAction::None);
        assert!((p1.temperature - 0.45).abs() < 1e-5 && p1.explicit_think_budget == Some(1024));

        // 3 consecutive identical failing calls -> level 2 escalated stabilize (temp=0.70, budget=512).
        msgs.push(mk_call("run_old_script()"));
        msgs.push(ChatMessage::text("tool", "Exit code: 1\nerr"));
        let mut p2 = SamplingParams::normalized(0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default());
        p2.has_tools = true;
        let mut ht2 = true;
        let mut m2 = msgs.clone();
        assert_eq!(apply_cross_turn_tool_loop_guard(&mut m2, &mut ht2, &mut p2, &crate::scheduler::ServerMetrics::default()), CrossTurnLoopAction::None);
        assert!((p2.temperature - 0.70).abs() < 1e-5 && p2.explicit_think_budget == Some(512));

        // Post-pivot Turn +1 (`[NEW, OLD, OLD, OLD]`) -> level 3 post-pivot cooldown (temp=0.55, budget=512), NOT T=0.0!
        msgs.push(mk_call("try_new_approach()"));
        msgs.push(ChatMessage::text("tool", "Exit code: 0\npartial progress"));
        let mut p3 = SamplingParams::normalized(0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default());
        p3.has_tools = true;
        let mut ht3 = true;
        let mut m3 = msgs.clone();
        assert_eq!(apply_cross_turn_tool_loop_guard(&mut m3, &mut ht3, &mut p3, &crate::scheduler::ServerMetrics::default()), CrossTurnLoopAction::None);
        assert!((p3.temperature - 0.55).abs() < 1e-5 && p3.explicit_think_budget == Some(512));

        // Post-pivot Turn +2 (`[NEW2, NEW, OLD, OLD, OLD]`) -> still in 2-turn cooldown!
        msgs.push(mk_call("verify_new_approach()"));
        msgs.push(ChatMessage::text("tool", "Exit code: 0\nstep 2 ok"));
        let mut p4 = SamplingParams::normalized(0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default());
        p4.has_tools = true;
        let mut ht4 = true;
        let mut m4 = msgs.clone();
        assert_eq!(apply_cross_turn_tool_loop_guard(&mut m4, &mut ht4, &mut p4, &crate::scheduler::ServerMetrics::default()), CrossTurnLoopAction::None);
        assert!((p4.temperature - 0.55).abs() < 1e-5);

        // Turn +3 (`[NEW3, NEW2, NEW, OLD, OLD]`) -> cleanly back to greedy T=0.0!
        msgs.push(mk_call("finish_task()"));
        msgs.push(ChatMessage::text("tool", "Exit code: 0\nall done"));
        let mut p5 = SamplingParams::normalized(0.0, 1.0, 0, None, 4096, true, None, None, Vec::new(), &wenfeng_guard::ThinkingGuardConfig::default());
        p5.has_tools = true;
        let mut ht5 = true;
        let mut m5 = msgs.clone();
        assert_eq!(apply_cross_turn_tool_loop_guard(&mut m5, &mut ht5, &mut p5, &crate::scheduler::ServerMetrics::default()), CrossTurnLoopAction::None);
        assert!(p5.temperature.abs() < 1e-5);
    }

    #[test]
    fn test_cross_turn_loop_guard_no_false_break_on_pwsh_intent_or_post_pivot_relapse() {
        // 1. Live incident regression: 12 distinct `pwsh` commands reusing 4 short setup
        //    descriptions with genuinely changing state outputs (kill ensurepip -> venv --without-pip
        //    -> check pip -> install via global pip) must NEVER trigger Break or even Pivot!
        let labels = [
            "诊断目标机器依赖安装状态",
            "清理卡住的 Python 安装进程",
            "重建项目虚拟环境目录结构",
            "检查目标虚拟环境 pip 可用性",
        ];
        let mut progressing = vec![ChatMessage::text("user", "完成环境部署并启动采集工作台")];
        for i in 0..12usize {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Step-Setup -Action action_{i}</｜DSML｜ parameter><｜DSML｜ parameter name=\"description\" string=\"true\">{}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                labels[i % 4]
            ));
            progressing.push(a);
            let distinct_out = match i % 4 {
                0 => format!("Exit code: 0\nstate_alpha_{i} venv_dir_checked=true"),
                1 => format!("Exit code: 0\nkilled_ensurepip_pid_phase_{i}"),
                2 => format!("Exit code: 0\ncreated_venv_without_pip_rev_{i}"),
                _ => format!("Exit code: 0\nglobal_pip_ready_stage_{i}"),
            };
            // Vary lexical structure every cycle so out_skel genuinely changes across cycles
            let extra = match i / 4 {
                0 => "initial_probe",
                1 => "after_cleanup_rebuild_ok",
                _ => "ready_for_global_pip_install",
            };
            progressing.push(ChatMessage::text("tool", format!("{distinct_out} {extra}")));
        }
        assert_eq!(
            detect_cross_turn_tool_loop(&progressing),
            CrossTurnLoopAction::None,
            "distinct succeeding pwsh commands with changing state must never trigger Pivot/Break"
        );

        // 2. Shuffled intent window with stagnant outputs must cap at Pivot (keeping tools active)
        //    and NEVER hard-Break (`*has_tools = false`) when commands are distinct!
        let shuffled_idx = [0, 1, 2, 0, 3, 1, 2, 0, 1, 3, 2, 0];
        let mut shuf_intent = vec![ChatMessage::text("user", "完成环境部署")];
        for (turn, &li) in shuffled_idx.iter().enumerate() {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">Invoke-Check -RunTag unique_tag_{turn}</｜DSML｜ parameter><｜DSML｜ parameter name=\"description\" string=\"true\">{}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                labels[li]
            ));
            shuf_intent.push(a);
            shuf_intent.push(ChatMessage::text("tool", "Exit code: 0\nvenv_state=ready_without_pip"));
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&shuf_intent), CrossTurnLoopAction::Pivot { .. }),
            "shuffled intent window with distinct commands must cap at Pivot, never hard-Break"
        );

        // 3. Post-pivot cooldown must ALSO stay active right after a skeleton/intent Pivot so
        //    `thinking=false, T=0.0` clients do not immediately relapse on the next turn!
        let mut after_skel_pivot = shuf_intent[..1 + 2 * 6].to_vec();
        let mut brand_new = ChatMessage::text("assistant", "");
        brand_new.dsml_calls = Some(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">python -m venv --without-pip C:\\App\\.venv</｜DSML｜ parameter><｜DSML｜ parameter name=\"description\" string=\"true\">用无pip模式重建虚拟环境成功</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into()
        );
        after_skel_pivot.push(brand_new);
        after_skel_pivot.push(ChatMessage::text("tool", "Exit code: 0\nvenv created"));
        assert_eq!(
            greedy_copy_lock_stabilize_level(&after_skel_pivot),
            3,
            "turn immediately after an intent-cycle Pivot must stay in post_pivot_cooldown"
        );

        // 4. Section 2 exact shuffled window: 1st relapse immediately after a novel Pivot command
        //    (`slice[win - 2]` unique) must Pivot (keep tools enabled), NOT hard-Break!
        let mk_term = |cmd: &str| {
            let mut a = ChatMessage::text("assistant", "");
            a.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"terminal\"><｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            a
        };
        let seq = ["old", "old", "old", "old", "alt1", "alt2", "old", "old", "old", "old", "novel_pivot", "old"];
        let mut dgx_case = vec![ChatMessage::text("user", "keep running")];
        for c in seq {
            dgx_case.push(mk_term(c));
            dgx_case.push(ChatMessage::text("tool", "Exit code: 0\nstatus=running"));
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&dgx_case), CrossTurnLoopAction::Pivot { .. }),
            "single relapse immediately after a novel Pivot command must Pivot, not hard-Break"
        );
    }

    #[test]
    fn test_extract_openai_prediction_text_string_and_parts() {
        let v1 = parse_json(r#"{"model":"wf","prediction":{"type":"content","content":"fn main() { println!(\"ok\"); }"}}"#).unwrap();
        assert_eq!(extract_openai_prediction_text(&v1).as_deref(), Some("fn main() { println!(\"ok\"); }"));
        let v2 = parse_json(r#"{"prediction":{"type":"content","content":[{"type":"text","text":"part1\n"},{"type":"text","text":"part2"}]}}"#).unwrap();
        assert_eq!(extract_openai_prediction_text(&v2).as_deref(), Some("part1\npart2"));
        let v3 = parse_json(r#"{"prediction":{"type":"content","content":""}}"#).unwrap();
        assert_eq!(extract_openai_prediction_text(&v3), None);
    }

    #[test]
    fn test_tool_call_key_order_restored_for_kv_prefix_cache() {
        let cid = "call_key_order_test_001";
        // Model originally emitted keys in non-alphabetical order: path, command, timeout
        remember_tool_call_key_order(cid, r#"{"path":"/tmp","command":"ls","timeout":30}"#);
        // Client SDK re-serialized keys alphabetically AND updated a value -> order restored, values preserved!
        let tc = parse_json(
            r#"[{"id":"call_key_order_test_001","type":"function","function":{"name":"run_cmd","arguments":"{\"command\":\"pwd\",\"path\":\"/work\",\"timeout\":60}"}}]"#,
        )
        .unwrap();
        let (dsml, _) = format_dsml_assistant_calls(tc.as_arr().unwrap());
        let p_path = dsml.find("name=\"path\"").unwrap();
        let p_cmd = dsml.find("name=\"command\"").unwrap();
        let p_to = dsml.find("name=\"timeout\"").unwrap();
        assert!(p_path < p_cmd && p_cmd < p_to, "must restore original key order: {dsml}");
        assert!(dsml.contains(">/work<") && dsml.contains(">pwd<") && dsml.contains(">60<"));

        // Anthropic `format_dsml_parsed_calls_with_ids` restores the same order too!
        let aid = "toolu_key_order_test_002";
        remember_tool_call_key_order(aid, r#"{"z_key":"a","a_key":"b"}"#);
        let calls = vec![ParsedToolCall {
            name: "edit_file".into(),
            arguments_json: r#"{"a_key":"b2","z_key":"a2"}"#.into(),
        }];
        let anth_dsml = format_dsml_parsed_calls_with_ids(&calls, &[aid.to_string()]);
        assert!(anth_dsml.find("name=\"z_key\"").unwrap() < anth_dsml.find("name=\"a_key\"").unwrap());
        assert!(anth_dsml.contains(">a2<") && anth_dsml.contains(">b2<"));
    }

    #[test]
    fn test_guard_container_singular_and_derived_vocab() {
        // #256: singular parameter/argument/variable/option and value/content/text compounds.
        for container in [
            "queryParameter", "requestParameter", "bodyParameter", "formArgument",
            "queryVariable", "queryOption", "parameterJson", "argumentJson", "variableJson",
            "optionJson", "bodyContent", "requestContent", "inputText", "queryValues",
            "bodyValues", "formValues", "dataValues", "parameter", "argument", "variable",
            "option",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{container}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "expected container scan: {container}");
        }
        for container in [
            "requestParameters", "queryVariables", "bodyFields", "httpParams", "apiBody",
            "postData", "gqlVariables", "queryParams", "inputParams", "argsJson",
            "argumentsJson",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{container}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "expected existing container scan: {container}");
        }
        for container in [
            "metadata", "context", "config", "headers", "requestHeaders", "bodyMetadata",
            "requestContext", "configOptions", "cmd", "path", "file", "target", "selector",
            "value", "values", "content", "text", "responseBody",
        ] {
            let dsml = format!(
                "<｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"{container}\">{{\"page\":2}}</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(!has_paging_call_context(&dsml), "container should stay unscanned: {container}");
        }
        // A p2 loop through a singular wrapper stays None.
        let mut msgs = vec![ChatMessage::text("user", "Process the pages.")];
        for page in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"fetch\"><｜DSML｜ parameter name=\"url\" string=\"true\">https://api.example.com/items</｜DSML｜ parameter><｜DSML｜ parameter name=\"queryParameter\" string=\"true\">{{\"page\":{page}}}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            msgs.push(a1);
            msgs.push(ChatMessage::text("tool", format!("Page {page}: 1 item")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">assets\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            msgs.push(a2);
            msgs.push(ChatMessage::text("tool", "Image loaded"));
        }
        assert_eq!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::None);
    }

    #[test]
    fn test_guard_qualified_default_policy_docs() {
        // #257: subject-qualified default-policy statements are config documentation.
        for doc in [
            "timed out: default request timeout is 30s.",
            "timed out: default connect timeout: 5s.",
            "timed out: default connection timeout = 60s.",
            "timed out: default idle timeout: 60s.",
            "timed out: default read timeout = 10s.",
            "timed out: default write timeout: 15s.",
            "timed out: default 30s request timeout.",
            "timed out: default 5s connect timeout.",
            "timed out: default retry limit is 3.",
            "timed out: default retry attempts: 3.",
            "timed out: default request limit: 20.",
            "timed out: default idle limit = 20.",
            "timed out: default max timeout: 30s.",
            "timed out: default request retry limit: 3.",
            "timed out: default connect retry count is 3.",
            // existing controls
            "timed out: default timeout is 30s.",
            "timed out: default timeout: 30s.",
            "timed out: default value: 30s.",
            "timed out: default 30 seconds timeout.",
            "timed out: default 2-minute timeout.",
            "timed out: default 500 milliseconds delay.",
        ] {
            assert_eq!(
                classify_tool_feedback(doc),
                (false, false, false),
                "qualified default doc must stay neutral: {doc}"
            );
            assert!(timeout_head_is_prose(doc.lines().next().unwrap()), "doc misclassified: {doc}");
        }
        for ev in [
            "timed out: default timeout exceeded",
            "timed out: default request timeout exceeded",
            "timed out: default connect timeout: connection refused",
            "timed out: default gateway unreachable",
            "timed out: retrying",
        ] {
            assert_eq!(classify_tool_feedback(ev), (false, true, true), "real timeout event must stay timed_out: {ev}");
            assert!(!timeout_head_is_prose(ev.lines().next().unwrap()), "real timeout event misclassified as prose: {ev}");
        }
        // 6-turn doc read loop stays None for qualified docs; event loops still Break p1 c6.
        for mid in [
            "Timed out: default request timeout is 30s.",
            "Timed out: default retry limit is 3.",
            "Timed out: default 30s request timeout.",
            "Timed out: default request retry limit: 3.",
        ] {
            let mut msgs = vec![ChatMessage::text("user", "Read the docs.")];
            for k in 1..=6usize {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                msgs.push(a);
                msgs.push(ChatMessage::text("tool", format!("Config snapshot {k}\n{mid}\nStatus: OK")));
            }
            assert_eq!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::None, "doc loop must stay None: {mid}");
        }
        for mid in ["Timed out: default request timeout exceeded", "Timed out: retrying"] {
            let mut msgs = vec![ChatMessage::text("user", "Read the docs.")];
            for k in 1..=6usize {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                msgs.push(a);
                msgs.push(ChatMessage::text("tool", format!("Config snapshot {k}\n{mid}\nStatus: OK")));
            }
            assert!(
                matches!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::Break { period: 1, cycles: 6, .. }),
                "event loop must Break: {mid}"
            );
        }
    }

    #[test]
    fn test_guard_browser_gui_noun_override() {
        // #258: GUI nouns (screenshot/image/tab/pdf/...) win over data-verb segments.
        for tool in [
            "browser_get_screenshot", "browser-get-screenshot", "browser_read_image",
            "browser_list_tabs", "browser_export_pdf", "browser_download_file",
            "browser_upload_file", "browser_snapshot", "browser_click",
        ] {
            assert!(is_gui_action_tool(tool), "expected GUI tool: {tool}");
            let dsml = format!(
                "<｜DSML｜ invoke name=\"{tool}\"><｜DSML｜ parameter name=\"page\">tab-1</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(!has_paging_call_context(&dsml), "GUI tool masked by page arg: {tool}");
        }
        for tool in [
            "browser_get_page", "browser_scrape", "browser_get_text", "browser_get_html",
            "browser_get_title", "browser_get_url", "browser_fetch", "browser_search",
            "browser_query", "browser_api", "browser_request", "browser_graphql",
            "browser_http", "browser_http_get", "browser_crawl", "browser_lookup",
            "browser_collect", "browser_paginate",
        ] {
            assert!(!is_gui_action_tool(tool), "data tool misclassified as GUI: {tool}");
            let dsml = format!(
                "<｜DSML｜ invoke name=\"{tool}\"><｜DSML｜ parameter name=\"page\" string=\"false\">2</｜DSML｜ parameter></｜DSML｜ invoke>"
            );
            assert!(has_paging_call_context(&dsml), "data tool paging arg masked: {tool}");
        }
        // A p2 GUI loop (screenshot with tab page id) still Breaks.
        let mut msgs = vec![ChatMessage::text("user", "Check the screen pages.")];
        for k in 1..=6usize {
            let mut a1 = ChatMessage::text("assistant", "");
            a1.dsml_calls = Some(format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"browser_get_screenshot\"><｜DSML｜ parameter name=\"page\" string=\"true\">tab-{k}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ));
            msgs.push(a1);
            msgs.push(ChatMessage::text("tool", format!("Page {k}: 1 item")));
            let mut a2 = ChatMessage::text("assistant", "");
            a2.dsml_calls = Some("<｜DSML｜ calls><｜DSML｜ invoke name=\"read_image\"><｜DSML｜ parameter name=\"path\" string=\"true\">assets\\runtime\\logo.png</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into());
            msgs.push(a2);
            msgs.push(ChatMessage::text("tool", "Image loaded"));
        }
        assert!(
            matches!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::Break { period: 2, cycles: 6, .. }),
            "screenshot GUI loop must Break"
        );
    }

    #[test]
    fn test_guard_qualified_default_policy_subjects() {
        // #263: subject-qualified default-policy docs (maximum/per-request/upstream/keepalive/...).
        for doc in [
            "timed out: default maximum timeout is 30s.",
            "timed out: default minimum timeout is 5s.",
            "timed out: default per-request timeout is 30s.",
            "timed out: default per request timeout is 30s.",
            "timed out: default upstream timeout is 5s.",
            "timed out: default downstream timeout is 5s.",
            "timed out: default server timeout is 30s.",
            "timed out: default client timeout is 30s.",
            "timed out: default keepalive timeout is 30s.",
            "timed out: default handshake timeout is 5s.",
            "timed out: default proxy timeout is 30s.",
            "timed out: default gateway timeout is 5s.",
            "timed out: default dns timeout is 5s.",
            "timed out: default tls timeout is 5s.",
            "timed out: default 30s keepalive timeout.",
            "timed out: default 5s handshake timeout.",
            "timed out: default 30s server timeout.",
            "timed out: default 30s upstream timeout.",
            "timed out: default 5s client timeout.",
            "timed out: default connection pool timeout is 30s.",
            "timed out: default minimum retry interval is 1s.",
            "timed out: default socket read timeout is 5s.",
            "timed out: default connect retry count is 3.",
            "timed out: default request retry limit: 3.",
            "timed out: default retry limit is 3.",
            "timed out: default timeout is 30s.",
            "timed out: default timeout: 30s.",
            "timed out: default value: 30s.",
        ] {
            assert_eq!(classify_tool_feedback(doc), (false, false, false), "doc must stay neutral: {doc}");
            assert!(timeout_head_is_prose(doc.lines().next().unwrap()), "doc misclassified: {doc}");
        }
        for ev in [
            "timed out: default timeout exceeded",
            "timed out: default request timeout exceeded",
            "timed out: default connect timeout: connection refused",
            "timed out: default gateway unreachable",
            "timed out: default gateway unreachable after timeout 30s",
            "timed out: default request failed with timeout 30s",
            "timed out: retrying",
        ] {
            assert_eq!(classify_tool_feedback(ev), (false, true, true), "real timeout event must stay timed_out: {ev}");
            assert!(!timeout_head_is_prose(ev.lines().next().unwrap()), "real event misclassified as prose: {ev}");
        }
        for mid in [
            "Timed out: default maximum timeout is 30s.",
            "Timed out: default connection pool timeout is 30s.",
            "Timed out: default 30s keepalive timeout.",
        ] {
            let mut msgs = vec![ChatMessage::text("user", "Read the docs.")];
            for k in 1..=6usize {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                msgs.push(a);
                msgs.push(ChatMessage::text("tool", format!("Config snapshot {k}\n{mid}\nStatus: OK")));
            }
            assert_eq!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::None, "doc loop must stay None: {mid}");
        }
        for mid in ["Timed out: default request timeout exceeded", "Timed out: retrying"] {
            let mut msgs = vec![ChatMessage::text("user", "Read the docs.")];
            for k in 1..=6usize {
                let mut a = ChatMessage::text("assistant", "");
                a.dsml_calls = Some(format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">doc-{k}.md</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
                ));
                msgs.push(a);
                msgs.push(ChatMessage::text("tool", format!("Config snapshot {k}\n{mid}\nStatus: OK")));
            }
            assert!(
                matches!(detect_cross_turn_tool_loop(&msgs), CrossTurnLoopAction::Break { period: 1, cycles: 6, .. }),
                "event loop must Break: {mid}"
            );
        }
    }
}
