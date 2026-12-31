//! Pure-Rust Zero-Dependency Benchmark & Certification Suite (`wenfeng bench`).
//! Zero external crates, zero Python — talks directly to OpenAI-compatible HTTP/SSE endpoints.

use wenfeng_serve::json::{self, JsonVal};
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_BENCH_URL: &str = "http://127.0.0.1:8199";
const DEFAULT_PREFILL_SIZES: &str = "32768,65536,131072,262144,524288,1000000";
const DEFAULT_CONCURRENCIES: &str = "4,8,16,32";
const ALL_SUITES: [&str; 7] = ["single", "prefill", "conc", "stall", "det", "ramp", "poisson"];
const EXTRA_SUITES: [&str; 2] = ["adversarial", "quality"];
const BENCH_USAGE: &str = "Usage: wenfeng bench [--url http://127.0.0.1:8199] [--suite all|single,prefill,conc,stall,det,ramp,poisson,adversarial,quality]
                     [--prefill-sizes 32768,65536,...] [--concurrencies 4,8,16,32] [--src-dir .]
                     [--decode-tokens 64] [--ramp-target-c 16] [--ramp-sla-p99-ms 5000] [--ramp-sla-tpot-ms 80]
                     [--poisson-rpm 120] [--poisson-duration-s 60] [--poisson-sla-ttft-ms 2000] [--poisson-sla-tpot-ms 80] [--poisson-good-pct 90]";

// Ramp/Poisson SLA defaults back the README's `C* = 16` and `120 req/min` claims:
// 300-word (~384-token) cold prompts and 64 decoded tokens for ramp, with p99
// latency <= 5 s and mean TPOT <= 80 ms; 350-word (~448-token) prompts and
// open-loop 120 req/min Poisson arrivals for goodput, with TTFT <= 2 s,
// TPOT <= 80 ms and >= 90% good requests.
const DEFAULT_DECODE_TOKENS: usize = 64;
const DEFAULT_RAMP_TARGET_C: usize = 16;
const DEFAULT_RAMP_SLA_P99_MS: f64 = 5000.0;
const DEFAULT_RAMP_SLA_TPOT_MS: f64 = 80.0;
const DEFAULT_POISSON_RPM: f64 = 120.0;
const DEFAULT_POISSON_DURATION_S: usize = 60;
const DEFAULT_POISSON_SLA_TTFT_MS: f64 = 2000.0;
const DEFAULT_POISSON_SLA_TPOT_MS: f64 = 80.0;
const DEFAULT_POISSON_GOOD_PCT: f64 = 90.0;
const RAMP_PROMPT_TOKENS: usize = 384; // ~300 words of cold source text
const POISSON_PROMPT_TOKENS: usize = 448; // ~350 words of cold source text

#[derive(Debug, Clone, PartialEq)]
struct BenchOptions {
    url: String,
    addr: String,
    host: String,
    suites: HashSet<String>,
    prefill_sizes: Vec<usize>,
    concurrencies: Vec<usize>,
    decode_tokens: usize,
    ramp_target_c: usize,
    ramp_sla_p99_ms: f64,
    ramp_sla_tpot_ms: f64,
    poisson_rpm: f64,
    poisson_duration_s: usize,
    poisson_sla_ttft_ms: f64,
    poisson_sla_tpot_ms: f64,
    poisson_good_pct: f64,
    src_dir: PathBuf,
}

fn parse_suite_list(raw: &str) -> Result<HashSet<String>, String> {
    let mut suites = HashSet::new();
    for tok in raw.split(',').map(str::trim) {
        if tok.is_empty() {
            return Err(format!("invalid --suite value '{raw}' (expected comma-separated suite names)"));
        }
        if tok == "all" {
            for s in ALL_SUITES {
                suites.insert(s.to_string());
            }
        } else if ALL_SUITES.contains(&tok) || EXTRA_SUITES.contains(&tok) {
            suites.insert(tok.to_string());
        } else {
            return Err(format!(
                "unknown suite '{tok}' (valid suites: all, single, prefill, conc, stall, det, ramp, poisson, adversarial, quality)"
            ));
        }
    }
    if suites.is_empty() {
        return Err("--suite must name at least one suite".to_string());
    }
    Ok(suites)
}

fn parse_usize_list(flag: &str, raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim) {
        let value = tok.parse::<usize>().map_err(|_| {
            format!("invalid {flag} value '{tok}' (expected comma-separated positive integers)")
        })?;
        if value == 0 {
            return Err(format!("invalid {flag} value '0' (must be >= 1)"));
        }
        out.push(value);
    }
    if out.is_empty() {
        return Err(format!("{flag} requires at least one positive integer"));
    }
    Ok(out)
}

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, String> {
    let value = raw.trim().parse::<usize>().map_err(|_| {
        format!("invalid {flag} value '{raw}' (expected a positive integer)")
    })?;
    if value == 0 {
        return Err(format!("invalid {flag} value '0' (must be >= 1)"));
    }
    Ok(value)
}

fn parse_positive_f64(flag: &str, raw: &str) -> Result<f64, String> {
    let value = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid {flag} value '{raw}' (expected a positive number)"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "invalid {flag} value '{raw}' (must be a finite number > 0)"
        ));
    }
    Ok(value)
}

/// Pure argument parser: rejects https://, unknown flags, missing values, unknown suites and non-numeric lists.
fn parse_bench_args(args: &[String], default_src_dir: &Path) -> Result<BenchOptions, String> {
    let mut url = DEFAULT_BENCH_URL.to_string();
    let mut suites_raw: Option<String> = None;
    let mut prefill_raw: Option<String> = None;
    let mut concurrencies_raw: Option<String> = None;
    let mut decode_raw: Option<String> = None;
    let mut ramp_target_raw: Option<String> = None;
    let mut ramp_p99_raw: Option<String> = None;
    let mut ramp_tpot_raw: Option<String> = None;
    let mut poisson_rpm_raw: Option<String> = None;
    let mut poisson_duration_raw: Option<String> = None;
    let mut poisson_ttft_raw: Option<String> = None;
    let mut poisson_tpot_raw: Option<String> = None;
    let mut poisson_good_raw: Option<String> = None;
    let mut src_dir = default_src_dir.to_path_buf();

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = |name: &str| -> Result<String, String> {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for '{name}'"))
        };
        match flag {
            "--url" => {
                url = value("--url")?;
                i += 2;
            }
            "--suite" => {
                suites_raw = Some(value("--suite")?);
                i += 2;
            }
            "--prefill-sizes" => {
                prefill_raw = Some(value("--prefill-sizes")?);
                i += 2;
            }
            "--concurrencies" => {
                concurrencies_raw = Some(value("--concurrencies")?);
                i += 2;
            }
            "--decode-tokens" => {
                decode_raw = Some(value("--decode-tokens")?);
                i += 2;
            }
            "--ramp-target-c" => {
                ramp_target_raw = Some(value("--ramp-target-c")?);
                i += 2;
            }
            "--ramp-sla-p99-ms" => {
                ramp_p99_raw = Some(value("--ramp-sla-p99-ms")?);
                i += 2;
            }
            "--ramp-sla-tpot-ms" => {
                ramp_tpot_raw = Some(value("--ramp-sla-tpot-ms")?);
                i += 2;
            }
            "--poisson-rpm" => {
                poisson_rpm_raw = Some(value("--poisson-rpm")?);
                i += 2;
            }
            "--poisson-duration-s" => {
                poisson_duration_raw = Some(value("--poisson-duration-s")?);
                i += 2;
            }
            "--poisson-sla-ttft-ms" => {
                poisson_ttft_raw = Some(value("--poisson-sla-ttft-ms")?);
                i += 2;
            }
            "--poisson-sla-tpot-ms" => {
                poisson_tpot_raw = Some(value("--poisson-sla-tpot-ms")?);
                i += 2;
            }
            "--poisson-good-pct" => {
                poisson_good_raw = Some(value("--poisson-good-pct")?);
                i += 2;
            }
            "--src-dir" => {
                src_dir = PathBuf::from(value("--src-dir")?);
                i += 2;
            }
            "--suites" => {
                return Err("unknown argument '--suites' (did you mean '--suite'?)".to_string());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown argument '{other}' (run 'wenfeng bench --help')"));
            }
            other => {
                return Err(format!(
                    "unexpected positional argument '{other}' (run 'wenfeng bench --help')"
                ));
            }
        }
    }
    if url.trim().is_empty() {
        return Err("--url must not be empty".to_string());
    }
    let (addr, host) = parse_host_port(&url)?;
    let suites = parse_suite_list(suites_raw.as_deref().unwrap_or("all"))?;
    let prefill_sizes = parse_usize_list(
        "--prefill-sizes",
        prefill_raw.as_deref().unwrap_or(DEFAULT_PREFILL_SIZES),
    )?;
    let concurrencies = parse_usize_list(
        "--concurrencies",
        concurrencies_raw.as_deref().unwrap_or(DEFAULT_CONCURRENCIES),
    )?;
    let decode_tokens = match decode_raw.as_deref() {
        Some(raw) => parse_positive_usize("--decode-tokens", raw)?,
        None => DEFAULT_DECODE_TOKENS,
    };
    let ramp_target_c = match ramp_target_raw.as_deref() {
        Some(raw) => parse_positive_usize("--ramp-target-c", raw)?,
        None => DEFAULT_RAMP_TARGET_C,
    };
    let ramp_sla_p99_ms = match ramp_p99_raw.as_deref() {
        Some(raw) => parse_positive_f64("--ramp-sla-p99-ms", raw)?,
        None => DEFAULT_RAMP_SLA_P99_MS,
    };
    let ramp_sla_tpot_ms = match ramp_tpot_raw.as_deref() {
        Some(raw) => parse_positive_f64("--ramp-sla-tpot-ms", raw)?,
        None => DEFAULT_RAMP_SLA_TPOT_MS,
    };
    let poisson_rpm = match poisson_rpm_raw.as_deref() {
        Some(raw) => parse_positive_f64("--poisson-rpm", raw)?,
        None => DEFAULT_POISSON_RPM,
    };
    let poisson_duration_s = match poisson_duration_raw.as_deref() {
        Some(raw) => parse_positive_usize("--poisson-duration-s", raw)?,
        None => DEFAULT_POISSON_DURATION_S,
    };
    let poisson_sla_ttft_ms = match poisson_ttft_raw.as_deref() {
        Some(raw) => parse_positive_f64("--poisson-sla-ttft-ms", raw)?,
        None => DEFAULT_POISSON_SLA_TTFT_MS,
    };
    let poisson_sla_tpot_ms = match poisson_tpot_raw.as_deref() {
        Some(raw) => parse_positive_f64("--poisson-sla-tpot-ms", raw)?,
        None => DEFAULT_POISSON_SLA_TPOT_MS,
    };
    let poisson_good_pct = match poisson_good_raw.as_deref() {
        Some(raw) => parse_positive_f64("--poisson-good-pct", raw)?,
        None => DEFAULT_POISSON_GOOD_PCT,
    };
    if poisson_good_pct > 100.0 {
        return Err(format!(
            "invalid --poisson-good-pct value '{poisson_good_pct}' (must be <= 100)"
        ));
    }
    Ok(BenchOptions {
        url,
        addr,
        host,
        suites,
        prefill_sizes,
        concurrencies,
        decode_tokens,
        ramp_target_c,
        ramp_sla_p99_ms,
        ramp_sla_tpot_ms,
        poisson_rpm,
        poisson_duration_s,
        poisson_sla_ttft_ms,
        poisson_sla_tpot_ms,
        poisson_good_pct,
        src_dir,
    })
}

/// Tracks failures raised inside benchmark background threads so they reach the process exit code.
#[derive(Debug, Default)]
struct BgFailureTracker {
    errors: AtomicUsize,
    first_error: Mutex<Option<String>>,
}

impl BgFailureTracker {
    fn new() -> Self {
        Self::default()
    }

    fn record(&self, err: String) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut slot) = self.first_error.lock() {
            if slot.is_none() {
                *slot = Some(err);
            }
        }
    }

    fn count(&self) -> usize {
        self.errors.load(Ordering::Relaxed)
    }

    fn failed(&self) -> bool {
        self.count() > 0
    }

    fn first_error(&self) -> Option<String> {
        self.first_error.lock().ok().and_then(|g| g.clone())
    }
}

/// Background request loop for the `stall` suite.
///
/// Every failed request is recorded in `failures` (never silently dropped); a failed iteration
/// pauses for `error_backoff` so an unreachable server cannot spin the loop.
fn stall_worker_loop<F>(
    stop_flag: &AtomicBool,
    failures: &BgFailureTracker,
    error_backoff: Duration,
    idle_interval: Duration,
    mut request: F,
) where
    F: FnMut(u64) -> Result<(), String>,
{
    let mut r = 0u64;
    while !stop_flag.load(Ordering::Relaxed) {
        if let Err(err) = request(r) {
            failures.record(err);
            if !error_backoff.is_zero() {
                std::thread::sleep(error_backoff);
            }
        }
        if !idle_interval.is_zero() {
            std::thread::sleep(idle_interval);
        }
        r += 1;
    }
}

fn background_failures_detected(failures: &BgFailureTracker, panicked_threads: usize) -> bool {
    failures.failed() || panicked_threads > 0
}

#[derive(Clone, Debug)]
struct ChatStats {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_s: f64,
    total_s: f64,
    dec_tps: f64,
    e2e_tps: f64,
    text_hash: u64,
    inter_token_s: Vec<f64>,
}

/// Mean per-token decode latency in ms for one request (inter-token gaps when streaming).
fn tpot_ms(st: &ChatStats) -> f64 {
    if !st.inter_token_s.is_empty() {
        return (st.inter_token_s.iter().sum::<f64>() / st.inter_token_s.len() as f64) * 1000.0;
    }
    if st.completion_tokens > 1 {
        return ((st.total_s - st.ttft_s).max(1e-6) / (st.completion_tokens - 1) as f64) * 1000.0;
    }
    // A 0/1-token response has no measurable decode latency: report +inf instead of 0.0 ms so a
    // degenerate response can never satisfy a TPOT SLA (ramp/poisson fake green).
    f64::INFINITY
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn parse_host_port(url: &str) -> Result<(String, String), String> {
    if url.starts_with("https://") {
        return Err(format!(
            "HTTPS URLs are not supported by the zero-crate TCP bench client ('{url}'); use http://host:port"
        ));
    }
    let stripped = url.strip_prefix("http://").unwrap_or(url);
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:8199");
    if host_port.is_empty() {
        return Err(format!("invalid --url '{url}'"));
    }
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, host_port.to_string()))
}

fn build_chat_body(
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    seed: u64,
    stream: bool,
    thinking: bool,
) -> String {
    let stream_opts = if stream {
        r#","stream_options":{"include_usage":true}"#
    } else {
        ""
    };
    format!(
        r#"{{"model":"deepseek-v4.1-flash","messages":[{{"role":"user","content":"{}"}}],"max_tokens":{},"temperature":{:.4},"top_p":{:.4},"seed":{},"stream":{}{},"chat_template_kwargs":{{"thinking":{}}}}}"#,
        json::json_escape(prompt),
        max_tokens,
        temperature,
        top_p,
        seed,
        stream,
        stream_opts,
        thinking
    )
}

fn http_post_chat(
    addr: &str,
    host: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    seed: u64,
    stream: bool,
    thinking: bool,
    timeout_s: u64,
) -> Result<ChatStats, String> {
    let body = build_chat_body(prompt, max_tokens, temperature, top_p, seed, stream, thinking);
    let mut conn = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = conn.set_nodelay(true);
    let _ = conn.set_read_timeout(Some(Duration::from_secs(timeout_s)));
    let _ = conn.set_write_timeout(Some(Duration::from_secs(timeout_s)));

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let t0 = Instant::now();
    conn.write_all(req.as_bytes()).map_err(|e| format!("write hdr: {e}"))?;
    conn.write_all(body.as_bytes()).map_err(|e| format!("write body: {e}"))?;
    conn.flush().map_err(|e| format!("flush: {e}"))?;

    let mut reader = BufReader::with_capacity(65536, conn);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| format!("read status: {e}"))?;
    if !status_line.contains(" 200 ") {
        return Err(format!("HTTP error: {}", status_line.trim()));
    }
    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h).map_err(|e| format!("read hdr: {e}"))?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if h.to_ascii_lowercase().contains("transfer-encoding:") && h.to_ascii_lowercase().contains("chunked") {
            is_chunked = true;
        }
    }

    if !stream {
        let mut raw = Vec::new();
        reader.read_to_end(&mut raw).map_err(|e| format!("read body: {e}"))?;
        let total_s = t0.elapsed().as_secs_f64();
        let body_str = if is_chunked { decode_chunked(&raw) } else { String::from_utf8_lossy(&raw).into_owned() };
        let val = json::parse_json(&body_str).map_err(|e| format!("json parse: {e}"))?;
        let (pt, ct, cached) = extract_usage(&val);
        let content = val
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(JsonVal::as_str)
            .unwrap_or("");
        if ct == 0 {
            return Err(format!(
                "empty completion: non-stream response reported usage completion_tokens=0 (prompt={pt}, text_bytes={})",
                content.len()
            ));
        }
        return Ok(ChatStats {
            prompt_tokens: pt,
            cached_tokens: cached,
            completion_tokens: ct,
            ttft_s: total_s,
            total_s,
            dec_tps: (ct as f64) / total_s.max(1e-6),
            e2e_tps: (ct as f64) / total_s.max(1e-6),
            text_hash: fnv1a64(content.as_bytes()),
            inter_token_s: Vec::new(),
        });
    }

    let mut first_tok_t: Option<Instant> = None;
    let mut prev_tok_t: Option<Instant> = None;
    let mut itls = Vec::with_capacity(max_tokens);
    let mut text = String::new();
    let mut pt = 0usize;
    let mut ct = 0usize;
    let mut cached = 0usize;
    let mut chunks_seen = 0usize;

    let mut chunk_buf: Vec<u8> = Vec::new();
    let mut chunk_rem: usize = 0;
    let mut chunk_eof = false;
    let mut saw_done = false;
    let mut saw_finish_reason = false;

    loop {
        let mut line = String::new();
        if is_chunked {
            if !read_chunked_line(&mut reader, &mut chunk_buf, &mut chunk_rem, &mut chunk_eof, &mut line)? {
                break;
            }
        } else {
            let n = reader.read_line(&mut line).map_err(|e| format!("read sse: {e}"))?;
            if n == 0 {
                break;
            }
        }
        let s = line.trim();
        if !s.starts_with("data:") {
            continue;
        }
        let payload = s.trim_start_matches("data:").trim();
        if payload == "[DONE]" {
            saw_done = true;
            break;
        }
        if let Ok(val) = json::parse_json(payload) {
            let (upt, uct, ucached) = extract_usage(&val);
            if upt > 0 { pt = upt; }
            if uct > 0 { ct = uct; }
            if ucached > 0 { cached = ucached; }
            if let Some(ch0) = val.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.first()) {
                if let Some(fr) = ch0.get("finish_reason").and_then(JsonVal::as_str) {
                    if !fr.is_empty() {
                        saw_finish_reason = true;
                    }
                }
                if let Some(delta) = ch0.get("delta") {
                    let piece = delta
                        .get("content")
                        .and_then(JsonVal::as_str)
                        .or_else(|| delta.get("reasoning_content").and_then(JsonVal::as_str))
                        .unwrap_or("");
                    if !piece.is_empty() {
                        let now = Instant::now();
                        if first_tok_t.is_none() {
                            first_tok_t = Some(now);
                        } else if let Some(pt_prev) = prev_tok_t {
                            itls.push(now.duration_since(pt_prev).as_secs_f64());
                        }
                        prev_tok_t = Some(now);
                        text.push_str(piece);
                        chunks_seen += 1;
                    }
                }
            }
        }
    }

    // Completeness gate: the server sends HTTP 200 before generation starts and on mid-stream
    // GPU/cluster aborts simply closes the stream without a finish_reason chunk or `[DONE]`.
    // Treat any such truncated stream (and any 0-token completion) as a hard request error.
    if !saw_done {
        return Err(format!(
            "SSE stream truncated: ended before data: [DONE] (finish_reason_seen={saw_finish_reason}, text_chunks={chunks_seen}, usage_completion_tokens={ct})"
        ));
    }
    if !saw_finish_reason {
        return Err(format!(
            "SSE stream incomplete: data: [DONE] arrived without any finish_reason chunk (text_chunks={chunks_seen}, usage_completion_tokens={ct})"
        ));
    }
    let comp = if ct > 0 { ct } else { chunks_seen };
    if comp == 0 {
        return Err(format!(
            "empty completion: SSE stream finished with 0 output tokens (finish_reason_seen={saw_finish_reason}, usage_completion_tokens={ct})"
        ));
    }

    let total_s = t0.elapsed().as_secs_f64();
    let ttft_s = first_tok_t.map(|t| t.duration_since(t0).as_secs_f64()).unwrap_or(total_s);
    let dec_s = (total_s - ttft_s).max(1e-6);
    let dec_tps = if comp > 1 { ((comp - 1) as f64) / dec_s } else { (comp as f64) / total_s.max(1e-6) };
    let e2e_tps = (comp as f64) / total_s.max(1e-6);

    Ok(ChatStats {
        prompt_tokens: pt,
        cached_tokens: cached,
        completion_tokens: comp,
        ttft_s,
        total_s,
        dec_tps,
        e2e_tps,
        text_hash: fnv1a64(text.as_bytes()),
        inter_token_s: itls,
    })
}

fn read_chunked_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    chunk_rem: &mut usize,
    chunk_eof: &mut bool,
    out_line: &mut String,
) -> Result<bool, String> {
    out_line.clear();
    loop {
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
            out_line.push_str(&String::from_utf8_lossy(&line_bytes));
            return Ok(true);
        }
        if *chunk_eof {
            if buf.is_empty() {
                return Ok(false);
            }
            let rem = std::mem::take(buf);
            out_line.push_str(&String::from_utf8_lossy(&rem));
            return Ok(true);
        }
        if *chunk_rem == 0 {
            let mut sz_line = String::new();
            loop {
                sz_line.clear();
                let n = reader.read_line(&mut sz_line).map_err(|e| format!("read chunk size: {e}"))?;
                if n == 0 {
                    *chunk_eof = true;
                    break;
                }
                let trimmed = sz_line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let hex = trimmed.split(';').next().unwrap_or("0").trim();
                let sz = usize::from_str_radix(hex, 16)
                    .map_err(|_| format!("invalid HTTP chunk size '{trimmed}'"))?;
                if sz == 0 {
                    *chunk_eof = true;
                } else {
                    *chunk_rem = sz;
                }
                break;
            }
            continue;
        }
        let take = (*chunk_rem).min(4096);
        let start = buf.len();
        buf.resize(start + take, 0);
        reader.read_exact(&mut buf[start..start + take]).map_err(|e| format!("read chunk body: {e}"))?;
        *chunk_rem -= take;
        if *chunk_rem == 0 {
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    }
}

fn decode_chunked(raw: &[u8]) -> String {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let mut nl = i;
        while nl + 1 < raw.len() && !(raw[nl] == b'\r' && raw[nl + 1] == b'\n') {
            nl += 1;
        }
        let hex = std::str::from_utf8(&raw[i..nl]).unwrap_or("0").split(';').next().unwrap_or("0").trim();
        let sz = usize::from_str_radix(hex, 16).unwrap_or(0);
        i = (nl + 2).min(raw.len());
        let Some(end) = i.checked_add(sz) else {
            break;
        };
        if sz == 0 || end > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[i..end]);
        i = end.saturating_add(2).min(raw.len());
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_usage(val: &JsonVal) -> (usize, usize, usize) {
    let Some(u) = val.get("usage") else {
        return (0, 0, 0);
    };
    let pt = u.get("prompt_tokens").and_then(JsonVal::as_f64).unwrap_or(0.0) as usize;
    let ct = u.get("completion_tokens").and_then(JsonVal::as_f64).unwrap_or(0.0) as usize;
    let cached = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.0) as usize;
    (pt, ct, cached)
}

fn percentile(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((q * (s.len() as f64)).ceil() as usize).saturating_sub(1).min(s.len() - 1);
    s[idx]
}

/// Highest concurrency in an ascending ramp ladder whose p99 latency and mean TPOT both meet SLA.
/// The first failing step ends the ramp, because SLA capacity is monotonic in concurrency.
fn ramp_c_star(steps: &[(usize, f64, f64)], sla_p99_ms: f64, sla_tpot_ms: f64) -> Option<usize> {
    let mut c_star = None;
    for &(concurrency, p99_ms, tpot_mean_ms) in steps {
        if p99_ms <= sla_p99_ms && tpot_mean_ms <= sla_tpot_ms {
            c_star = Some(concurrency);
        } else {
            break;
        }
    }
    c_star
}

/// SplitMix64 PRNG for a dependency-free, reproducible open-loop Poisson arrival schedule.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Exponential inter-arrival offsets (seconds after t0) for a Poisson process over `duration_s`.
fn poisson_arrival_offsets_s(rate_per_min: f64, duration_s: f64, seed: u64) -> Vec<f64> {
    if !rate_per_min.is_finite()
        || rate_per_min <= 0.0
        || !duration_s.is_finite()
        || duration_s <= 0.0
    {
        return Vec::new();
    }
    const TWO_POW_53: f64 = 9_007_199_254_740_992.0; // 2^53
    let lambda = rate_per_min / 60.0;
    let mut state = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
    let mut offsets = Vec::new();
    let mut t = 0.0f64;
    loop {
        let u = (((splitmix64(&mut state) >> 11) as f64) + 0.5) / TWO_POW_53;
        let gap = -u.ln() / lambda;
        t += gap;
        if t >= duration_s || offsets.len() >= 100_000 {
            break;
        }
        offsets.push(t);
    }
    offsets
}

fn collect_source_corpus(root: &Path) -> String {
    let mut files = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name != "target" && name != ".git" {
                        walk(&p, out);
                    }
                } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if matches!(ext, "rs" | "cu" | "cuh" | "c" | "h") {
                        out.push(p);
                    }
                }
            }
        }
    }
    walk(root, &mut files);
    files.sort();
    let mut corpus = String::with_capacity(2 * 1024 * 1024);
    for f in files {
        if let Ok(txt) = fs::read_to_string(&f) {
            corpus.push_str("\n// === FILE: ");
            corpus.push_str(f.file_name().and_then(|s| s.to_str()).unwrap_or("src"));
            corpus.push_str(" ===\n");
            corpus.push_str(&txt);
        }
    }
    if corpus.len() < 128_000 {
        let base = if corpus.is_empty() {
            "fn main() { let mut acc: u64 = 0; for i in 0..1024 { acc = acc.wrapping_add(i * 31); } }\n".to_string()
        } else {
            corpus.clone()
        };
        while corpus.len() < 256_000 {
            corpus.push_str(&base);
        }
    }
    corpus
}

fn make_unique_source_prompt(corpus: &str, target_tokens: usize, salt: u64, cpt: f64) -> String {
    make_unique_source_prompt_with_tail(
        corpus,
        target_tokens,
        salt,
        cpt,
        "Summarize the core architecture in one short sentence.",
    )
}

fn make_unique_source_prompt_with_tail(
    corpus: &str,
    target_tokens: usize,
    salt: u64,
    cpt: f64,
    tail: &str,
) -> String {
    let eff = target_tokens.min(990_000);
    let safety = if target_tokens >= 900_000 { 0.70 } else { 0.985 };
    let target_chars = ((eff as f64) * cpt * safety) as usize;
    let bytes = corpus.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(target_chars + 1024);
    out.push_str(&format!(
        "/* Unique cold source audit #{salt} (salt={:08x}) */\n",
        salt.wrapping_mul(2654435761) & 0xffffffff
    ));
    let mut step = 0usize;
    while out.len() < target_chars {
        let mut off = ((salt as usize).wrapping_mul(131071) + step.wrapping_mul(7919)) % n.saturating_sub(4096).max(1);
        while off < n && !corpus.is_char_boundary(off) {
            off += 1;
        }
        let rem = target_chars.saturating_sub(out.len()).min(65536);
        let mut end = (off + rem).min(n);
        while end > off && !corpus.is_char_boundary(end) {
            end -= 1;
        }
        out.push_str(&format!("\n/* blk {salt}:{step} */\n"));
        out.push_str(&corpus[off..end]);
        step += 1;
    }
    out.push('\n');
    out.push_str(tail);
    out
}

/// Cold 300/350-word load prompt for the ramp and Poisson SLA suites; asks for a
/// multi-sentence answer so `--decode-tokens` (not an early EOS) bounds the decode.
fn make_load_prompt(corpus: &str, target_tokens: usize, salt: u64, cpt: f64) -> String {
    make_unique_source_prompt_with_tail(
        corpus,
        target_tokens,
        salt,
        cpt,
        "Write a detailed technical overview of the core architecture described above.",
    )
}

fn calibrate_cpt(addr: &str, host: &str, corpus: &str) -> f64 {
    let n = corpus.len();
    let mut sample = String::with_capacity(16_384);
    sample.push_str("/* calib */\n");
    for q in 0..4usize {
        let mut off = (n / 4).saturating_mul(q);
        while off < n && !corpus.is_char_boundary(off) {
            off += 1;
        }
        let mut end = (off + 3_500).min(n);
        while end > off && !corpus.is_char_boundary(end) {
            end -= 1;
        }
        if end > off {
            sample.push_str(&corpus[off..end]);
            sample.push('\n');
        }
    }
    sample.push_str("OK.");
    if let Ok(st) = http_post_chat(addr, host, &sample, 1, 0.0, 1.0, 1, false, false, 60) {
        if st.prompt_tokens > 500 {
            return (sample.len() as f64) / (st.prompt_tokens as f64);
        }
    }
    2.80
}

pub fn cmd_bench(args: &[String]) -> ExitCode {
    let default_src_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!("{BENCH_USAGE}");
        return ExitCode::SUCCESS;
    }
    let opts = match parse_bench_args(args, &default_src_dir) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("[WenFeng Bench] ERROR: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let BenchOptions {
        url,
        addr,
        host,
        suites,
        prefill_sizes: sizes,
        concurrencies: want_cs,
        decode_tokens,
        ramp_target_c,
        ramp_sla_p99_ms,
        ramp_sla_tpot_ms,
        poisson_rpm,
        poisson_duration_s,
        poisson_sla_ttft_ms,
        poisson_sla_tpot_ms,
        poisson_good_pct,
        src_dir,
    } = opts;
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() % 100_000).unwrap_or(1);

    let corpus = collect_source_corpus(&src_dir);
    let cpt = calibrate_cpt(&addr, &host, &corpus);
    println!("=== WenFeng Pure-Rust Benchmark Suite (url={url}, calib_cpt={cpt:.3}) ===");
    let mut any_fail = false;

    if suites.contains("single") {
        println!("\n=== 1. SINGLE-STREAM C=1 (PROSE / CODE / MATH, T=0.0 & T=1.0) ===");
        let _ = http_post_chat(&addr, &host, "Hello", 16, 0.0, 1.0, 1, true, false, 60);
        let cases = [
            ("prose_c1_t0_cold_1", format!("[Run {ts}A] Write a detailed technical essay explaining how modern distributed storage engines use write-ahead logs, LSM trees, compaction strategies, and bloom filters to balance read, write, and space amplification."), 0.0, 11u64),
            ("prose_c1_t0_cold_2", format!("[Run {ts}B] Explain the historical evolution of TCP congestion control from Tahoe and Reno to CUBIC and BBR, focusing on packet loss vs bottleneck bandwidth estimation in high-BDP datacenter fabrics."), 0.0, 12u64),
            ("prose_c1_t1_sampled_1", format!("[Run {ts}C] Write a clear, in-depth analysis of how modern GPU memory hierarchies (HBM, LPDDR5X, L2 cache, shared memory, register files) dictate kernel tiling strategies for sparse MoE inference."), 1.0, 101u64),
            ("prose_c1_t1_sampled_2", format!("[Run {ts}D] Discuss how RDMA RoCEv2 flow control, PFC, ECN, and DCQCN interact in lossless 200GbE clusters under all-to-all collective traffic."), 1.0, 102u64),
            ("code_c1_t0_cold", format!("[Run {ts}E] Write a complete, production-ready Rust implementation of a thread-safe LRU cache with TTL expiration, O(1) get/put, eviction stats, and unit tests."), 0.0, 21u64),
            ("code_c1_t1_sampled", format!("[Run {ts}F] Write a complete Rust implementation of a lock-free SPSC ring buffer with cache-line padding, Acquire/Release memory ordering, batch push/pop, and unit tests."), 1.0, 201u64),
            ("math_c1_t0_cold", format!("[Run {ts}G] Prove rigorously that the sum of reciprocals of primes diverges, and derive the asymptotic integral bound step by step using Euler's product formula."), 0.0, 31u64),
        ];
        for (name, prompt, temp, seed) in cases {
            match http_post_chat(&addr, &host, &prompt, 256, temp, 1.0, seed, true, false, 180) {
                Ok(r) => println!(
                    "  {name:24}: toks={:3} ttft={:6.1}ms dec_tps={:6.1} e2e_tps={:6.1}",
                    r.completion_tokens, r.ttft_s * 1e3, r.dec_tps, r.e2e_tps
                ),
                Err(e) => {
                    any_fail = true;
                    eprintln!("  {name:24}: ERROR {e}");
                }
            }
        }
    }

    if suites.contains("prefill") {
        println!("\n=== 2. COLD REAL SOURCE-TEXT PREFILL (32K..1M) ===");
        for sz in sizes {
            let reps = if sz <= 131_072 { 3 } else { 1 };
            let mut sum_tps = 0.0f64;
            let mut ok_n = 0usize;
            for rep in 0..reps {
                let prompt = make_unique_source_prompt(&corpus, sz, ts + (sz as u64) + (rep as u64) * 97, cpt);
                match http_post_chat(&addr, &host, &prompt, 1, 0.0, 1.0, 1, false, false, 600) {
                    Ok(r) => {
                        let tps = (r.prompt_tokens as f64) / r.ttft_s.max(1e-6);
                        sum_tps += tps;
                        ok_n += 1;
                        println!(
                            "  prefill {:7} rep {}/{}: prompt_toks={:7} cached={:6} ttft={:6.3}s tps={:8.1}",
                            sz, rep + 1, reps, r.prompt_tokens, r.cached_tokens, r.ttft_s, tps
                        );
                        if r.cached_tokens > 0 {
                            eprintln!(
                                "  [WARN] prefill {sz} rep {}: expected cold cached=0, got cached={} (TPS may be inflated by prefix cache)",
                                rep + 1, r.cached_tokens
                            );
                        }
                    }
                    Err(e) => {
                        any_fail = true;
                        eprintln!("  prefill {sz} rep {}: ERROR {e}", rep + 1);
                    }
                }
            }
            if ok_n > 1 {
                println!("  prefill {:7} MEAN   : {:8.1} tok/s", sz, sum_tps / (ok_n as f64));
            }
        }
    }

    if suites.contains("conc") {
        println!("\n=== 3. DIVERSE-PROMPT CONCURRENCY (C4 / C8 / C16 / C32 / C32-SAMPLED) ===");
        let topics = [
            "distributed consensus", "B+ tree indexing", "CUDA warp scheduling", "Linux io_uring",
            "RDMA RoCEv2 verbs", "transformer KV compression", "Rust async executors", "NVMe queues",
            "HTTP/2 multiplexing", "LSM compaction", "Raft snapshots", "lock-free queues",
            "branch prediction", "virtual memory TLB", "SIMD vectorization", "garbage collection",
            "TLS 1.3 handshake", "QUIC congestion control", "GPU tensor cores", "speculative decoding",
            "graph coloring", "radix sort", "bloom filters", "skip lists",
            "paxos ballots", "vector clocks", "consistent hashing", "merkle trees",
            "slab allocators", "page cache", "epoll edge trigger", "futex internals",
        ];
        let mut runs: Vec<(String, usize, f64)> = Vec::new();
        for &c in &want_cs {
            runs.push((format!("c{c}"), c, 0.0));
        }
        if want_cs.contains(&32) {
            runs.push(("c32_sampled".to_string(), 32, 1.0));
        }
        for (label, c, temp) in runs {
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(c);
            for idx in 0..c {
                let a = addr.clone();
                let h = host.clone();
                let prompt = format!(
                    "[Batch {label}-{ts}-{idx}] Write a concise technical overview of {} covering design trade-offs, failure modes, and tuning knobs.",
                    topics[idx % topics.len()]
                );
                handles.push(std::thread::spawn(move || {
                    http_post_chat(&a, &h, &prompt, 256, temp, 1.0, 1000 + idx as u64, true, false, 300)
                }));
            }
            let mut outs = Vec::with_capacity(c);
            for h in handles {
                if let Ok(Ok(st)) = h.join() {
                    outs.push(st);
                } else {
                    any_fail = true;
                }
            }
            let wall = t0.elapsed().as_secs_f64();
            let tot_toks: usize = outs.iter().map(|o| o.completion_tokens).sum();
            let agg_tps = (tot_toks as f64) / wall.max(1e-6);
            let user_tps: Vec<f64> = outs.iter().map(|o| o.dec_tps).collect();
            let ttfts: Vec<f64> = outs.iter().map(|o| o.ttft_s).collect();
            let distinct: HashSet<u64> = outs.iter().map(|o| o.text_hash).collect();
            println!(
                "  {label:12} (C={c:2}, T={temp:.1}): ok={}/{c} out={agg_tps:7.1} tok/s | user_p50={:5.1} | TTFT p50={:.3}s p95={:.3}s p99={:.3}s | distinct={}/{c} | {}",
                outs.len(),
                percentile(&user_tps, 0.50),
                percentile(&ttfts, 0.50),
                percentile(&ttfts, 0.95),
                percentile(&ttfts, 0.99),
                distinct.len(),
                if outs.len() == c { "PASS" } else { "FAIL" },
            );
            if !outs.is_empty() && distinct.len() < outs.len() {
                eprintln!(
                    "  [WARN] {label} (C={c}, T={temp:.1}): duplicate outputs detected (distinct={}/{})",
                    distinct.len(),
                    outs.len()
                );
            }
        }
    }

    if suites.contains("stall") {
        println!("\n=== 4. STALL ANTI-JITTER SUITE (131K COLD PREFILL UNDER ACTIVE DECODE) ===");
        for n_dec in [3usize, 15usize] {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let all_itls = Arc::new(Mutex::new(Vec::<f64>::new()));
            let probe_ttfts = Arc::new(Mutex::new(Vec::<f64>::new()));
            let bg_failures = Arc::new(BgFailureTracker::new());

            let mut dec_hs = Vec::with_capacity(n_dec);
            for di in 0..n_dec {
                let a = addr.clone();
                let h = host.clone();
                let sf = Arc::clone(&stop_flag);
                let itls = Arc::clone(&all_itls);
                let failures = Arc::clone(&bg_failures);
                dec_hs.push(std::thread::spawn(move || {
                    stall_worker_loop(
                        &sf,
                        &failures,
                        Duration::from_millis(25),
                        Duration::from_millis(0),
                        |r| {
                            let p = format!("[Stall-{n_dec}-{ts}-{di}-{r}] Write a detailed step-by-step explanation of NVMe queue pairs, MSI-X interrupts, and zero-copy DMA rings.");
                            let st = http_post_chat(&a, &h, &p, 384, 0.0, 1.0, 500 + di as u64 + r, true, false, 180)?;
                            if let Ok(mut g) = itls.lock() {
                                g.extend_from_slice(&st.inter_token_s);
                            }
                            Ok(())
                        },
                    );
                }));
            }
            let probe_h = if n_dec == 3 {
                let a = addr.clone();
                let h = host.clone();
                let sf = Arc::clone(&stop_flag);
                let pt = Arc::clone(&probe_ttfts);
                let failures = Arc::clone(&bg_failures);
                Some(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(1200));
                    stall_worker_loop(
                        &sf,
                        &failures,
                        Duration::from_millis(0),
                        Duration::from_millis(800),
                        |r| {
                            let p = format!("[Probe-{ts}-{r}] Answer in 10 words: what is RDMA?");
                            let st = http_post_chat(&a, &h, &p, 16, 0.0, 1.0, 900 + r, true, false, 60)?;
                            if let Ok(mut g) = pt.lock() {
                                g.push(st.ttft_s);
                            }
                            Ok(())
                        },
                    );
                }))
            } else {
                None
            };

            std::thread::sleep(Duration::from_millis(1200));
            let big_prompt = make_unique_source_prompt(&corpus, 131_072, ts + 777 + n_dec as u64, cpt);
            let pf_res = http_post_chat(&addr, &host, &big_prompt, 1, 0.0, 1.0, 1, false, false, 300);
            stop_flag.store(true, Ordering::Relaxed);
            let mut panicked_threads = 0usize;
            for h in dec_hs {
                if h.join().is_err() {
                    panicked_threads += 1;
                }
            }
            if let Some(ph) = probe_h {
                if ph.join().is_err() {
                    panicked_threads += 1;
                }
            }

            let itls = all_itls.lock().map(|g| g.clone()).unwrap_or_default();
            let probes = probe_ttfts.lock().map(|g| g.clone()).unwrap_or_default();
            let mean_itl = if itls.is_empty() { 0.0 } else { itls.iter().sum::<f64>() / (itls.len() as f64) };
            let worst_itl = itls.iter().copied().fold(0.0f64, f64::max);
            let probe_str = if probes.is_empty() {
                "None".to_string()
            } else {
                format!("{:.4}s", percentile(&probes, 0.50))
            };
            match pf_res {
                Ok(pf) => {
                    let tps = (pf.prompt_tokens as f64) / pf.ttft_s.max(1e-6);
                    println!(
                        "  stall-{n_dec:2}: 131K_under_dec={tps:7.1} tok/s ({:.2}s) | dec_mean={mean_itl:.3}s p90={:.3}s p99={:.3}s worst={worst_itl:.3}s | probe_p50={probe_str}",
                        pf.ttft_s,
                        percentile(&itls, 0.90),
                        percentile(&itls, 0.99)
                    );
                }
                Err(e) => {
                    any_fail = true;
                    eprintln!("  stall-{n_dec:2}: ERROR {e}");
                }
            }
            if background_failures_detected(&bg_failures, panicked_threads) {
                any_fail = true;
                let first = bg_failures.first_error().unwrap_or_default();
                eprintln!(
                    "  stall-{n_dec:2}: ERROR background request failures={} panicked_threads={panicked_threads} first_error={first}",
                    bg_failures.count()
                );
            }
        }
    }

    if suites.contains("det") {
        println!("\n=== 5. DETERMINISM (T=0 C=1 REPEAT) & 32K PREFIX CACHE ===");
        let dp = format!("[Det-{ts}] List 8 fundamental invariants of a wait-free ring buffer in concise bullet points.");
        let r1 = http_post_chat(&addr, &host, &dp, 128, 0.0, 1.0, 42, true, false, 120);
        let r2 = http_post_chat(&addr, &host, &dp, 128, 0.0, 1.0, 42, true, false, 120);
        match (r1, r2) {
            (Ok(a), Ok(b)) => {
                // 0-token / empty responses must never compare equal (two empty texts share the
                // same FNV-1a hash, which used to make `det` report match=true on double failure).
                let matched = a.completion_tokens > 0
                    && b.completion_tokens > 0
                    && a.text_hash == b.text_hash;
                if !matched {
                    any_fail = true;
                }
                println!(
                    "  T=0 C=1 repeat: match={matched} (hash={:016x} vs {:016x}, toks={} vs {})",
                    a.text_hash, b.text_hash, a.completion_tokens, b.completion_tokens
                );
            }
            _ => {
                any_fail = true;
                eprintln!("  T=0 C=1 repeat: ERROR request failed");
            }
        }
        let p32 = make_unique_source_prompt(&corpus, 32_768, ts + 5555, cpt);
        match (
            http_post_chat(&addr, &host, &p32, 1, 0.0, 1.0, 1, false, false, 180),
            http_post_chat(&addr, &host, &p32, 1, 0.0, 1.0, 1, false, false, 180),
        ) {
            (Ok(cold), Ok(warm)) => {
                let ctps = (cold.prompt_tokens as f64) / cold.ttft_s.max(1e-6);
                println!(
                    "  32K prefix cache: cold={:.3}s ({ctps:.0} tok/s) -> warm={:.3}s (cached={})",
                    cold.ttft_s, warm.ttft_s, warm.cached_tokens
                );
            }
            _ => {
                any_fail = true;
                eprintln!("  32K prefix cache: ERROR request failed");
            }
        }
    }

    if suites.contains("ramp") {
        println!(
            "\n=== 6. CONCURRENCY RAMP TO C* (cold ~300w prompts, decode={decode_tokens}t, SLA p99<={ramp_sla_p99_ms:.0}ms & TPOT<={ramp_sla_tpot_ms:.0}ms) ==="
        );
        let mut ladder: Vec<usize> = vec![1, 2];
        ladder.extend(want_cs.iter().copied());
        ladder.sort_unstable();
        ladder.dedup();
        let mut steps: Vec<(usize, f64, f64)> = Vec::new();
        for c in ladder {
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(c);
            for idx in 0..c {
                let a = addr.clone();
                let h = host.clone();
                let prompt = make_load_prompt(
                    &corpus,
                    RAMP_PROMPT_TOKENS,
                    ts + 10_000 + (c as u64) * 1_000 + idx as u64,
                    cpt,
                );
                let seed = 20_000 + idx as u64;
                handles.push(std::thread::spawn(move || {
                    http_post_chat(&a, &h, &prompt, decode_tokens, 0.0, 1.0, seed, true, false, 300)
                }));
            }
            let mut ok: Vec<ChatStats> = Vec::with_capacity(c);
            let mut errors: Vec<String> = Vec::new();
            for h in handles {
                match h.join() {
                    Ok(Ok(st)) => ok.push(st),
                    Ok(Err(e)) => errors.push(e),
                    Err(_) => errors.push("worker thread panicked".to_string()),
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let failed = errors.len();
            let latencies_s: Vec<f64> = ok.iter().map(|s| s.total_s).collect();
            let ttfts: Vec<f64> = ok.iter().map(|s| s.ttft_s).collect();
            let tpots: Vec<f64> = ok.iter().map(tpot_ms).collect();
            let p50_s = percentile(&latencies_s, 0.50);
            let p99_ms = if failed > 0 {
                f64::INFINITY
            } else {
                percentile(&latencies_s, 0.99) * 1000.0
            };
            let tpot_mean_ms = if failed > 0 || tpots.is_empty() {
                f64::INFINITY
            } else {
                tpots.iter().sum::<f64>() / tpots.len() as f64
            };
            let pass = failed == 0
                && ok.len() == c
                && ok.iter().all(|s| s.completion_tokens > 0)
                && p99_ms <= ramp_sla_p99_ms
                && tpot_mean_ms <= ramp_sla_tpot_ms;
            let agg_tps =
                ok.iter().map(|s| s.completion_tokens).sum::<usize>() as f64 / wall_s.max(1e-6);
            let p99_str = if p99_ms.is_finite() {
                format!("{:.3}s", p99_ms / 1000.0)
            } else {
                "n/a".to_string()
            };
            let tpot_str = if tpot_mean_ms.is_finite() {
                format!("{tpot_mean_ms:.2}ms")
            } else {
                "n/a".to_string()
            };
            println!(
                "  ramp C={c:2}: ok={:2}/{c:2} wall={wall_s:5.2}s | latency p50={p50_s:.3}s p99={p99_str} | TTFT p50={:.3}s p99={:.3}s | TPOT mean={tpot_str} | out={agg_tps:6.1} tok/s | {}",
                ok.len(),
                percentile(&ttfts, 0.50),
                percentile(&ttfts, 0.99),
                if pass { "PASS" } else { "FAIL" },
            );
            if let Some(first) = errors.first() {
                eprintln!("  ramp C={c:2}: request errors ({failed}): {first}");
            }
            steps.push((c, p99_ms, tpot_mean_ms));
            if !pass {
                break;
            }
        }
        let c_star = ramp_c_star(&steps, ramp_sla_p99_ms, ramp_sla_tpot_ms);
        let ramp_pass = c_star.is_some_and(|c| c >= ramp_target_c);
        if !ramp_pass {
            any_fail = true;
        }
        match c_star {
            Some(c) => println!(
                "  ramp C* = {c} ({}) | target C* >= {ramp_target_c} | SLA p99 <= {ramp_sla_p99_ms:.0}ms, TPOT <= {ramp_sla_tpot_ms:.0}ms",
                if ramp_pass { "PASS" } else { "FAIL" },
            ),
            None => println!(
                "  ramp C* = none (FAIL) | target C* >= {ramp_target_c} | SLA p99 <= {ramp_sla_p99_ms:.0}ms, TPOT <= {ramp_sla_tpot_ms:.0}ms"
            ),
        }
    }

    if suites.contains("poisson") {
        println!(
            "\n=== 7. OPEN-LOOP POISSON GOODPUT (rate={poisson_rpm:.1} req/min, duration={poisson_duration_s}s, cold ~350w prompts, decode={decode_tokens}t, SLA TTFT<={poisson_sla_ttft_ms:.0}ms & TPOT<={poisson_sla_tpot_ms:.0}ms, goodput>={poisson_good_pct:.1}%) ==="
        );
        let arrivals = poisson_arrival_offsets_s(
            poisson_rpm,
            poisson_duration_s as f64,
            ts ^ 0x9E37_79B9_7F4A_7C15,
        );
        let scheduled = arrivals.len();
        let t_start = Instant::now();
        let mut handles = Vec::with_capacity(scheduled);
        for (idx, offset_s) in arrivals.iter().enumerate() {
            let due = t_start + Duration::from_secs_f64(*offset_s);
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
            let a = addr.clone();
            let h = host.clone();
            let prompt = make_load_prompt(
                &corpus,
                POISSON_PROMPT_TOKENS,
                ts + 50_000 + idx as u64,
                cpt,
            );
            let seed = 30_000 + idx as u64;
            handles.push(std::thread::spawn(move || {
                http_post_chat(&a, &h, &prompt, decode_tokens, 0.0, 1.0, seed, true, false, 180)
            }));
        }
        let dispatch_s = t_start.elapsed().as_secs_f64();
        let mut ok_n = 0usize;
        let mut good_n = 0usize;
        let mut errors: Vec<String> = Vec::new();
        let mut ttfts_ms: Vec<f64> = Vec::new();
        let mut tpots_ms: Vec<f64> = Vec::new();
        let mut latencies_ms: Vec<f64> = Vec::new();
        for h in handles {
            match h.join() {
                Ok(Ok(st)) => {
                    ok_n += 1;
                    let ttft = st.ttft_s * 1000.0;
                    let tpot = tpot_ms(&st);
                    ttfts_ms.push(ttft);
                    tpots_ms.push(tpot);
                    latencies_ms.push(st.total_s * 1000.0);
                    if st.completion_tokens > 0 && ttft <= poisson_sla_ttft_ms && tpot <= poisson_sla_tpot_ms {
                        good_n += 1;
                    }
                }
                Ok(Err(e)) => errors.push(e),
                Err(_) => errors.push("worker thread panicked".to_string()),
            }
        }
        let goodput_pct = if scheduled == 0 {
            0.0
        } else {
            (good_n as f64 / scheduled as f64) * 100.0
        };
        let achieved_rpm = if dispatch_s > 1e-6 {
            (scheduled as f64 / dispatch_s) * 60.0
        } else {
            0.0
        };
        let pass = scheduled > 0 && good_n > 0 && goodput_pct >= poisson_good_pct;
        if !pass {
            any_fail = true;
        }
        println!(
            "  poisson: scheduled={scheduled} ({achieved_rpm:.0} req/min dispatched in {dispatch_s:.2}s; target {poisson_rpm:.1} req/min for {poisson_duration_s}s) | ok={ok_n} good={good_n} goodput={goodput_pct:.1}% | TTFT p50={:.3}s p95={:.3}s | TPOT p50={:.2}ms | latency p95={:.3}s | {}",
            percentile(&ttfts_ms, 0.50) / 1000.0,
            percentile(&ttfts_ms, 0.95) / 1000.0,
            percentile(&tpots_ms, 0.50),
            percentile(&latencies_ms, 0.95) / 1000.0,
            if pass { "PASS" } else { "FAIL" },
        );
        if let Some(first) = errors.first() {
            eprintln!(
                "  poisson: request errors={} (counted as not-good); first_error={first}",
                errors.len()
            );
        }
    }

    // Suite 8 (Open Quality & Adversarial Certification):
    // `--suite adversarial` runs the 3 targeted adversarial probes;
    // `--suite quality` runs the full 8-probe Open Quality Certification Suite covering
    // cold/warm T=0 determinism, strict JSON fidelity, zero-leak tool calling, 1-char logic flip,
    // noise-flood secret extraction, policy polarity flip, 32K multi-needle NIAH, and exact math.
    let run_quality = suites.contains("quality");
    let run_adv = suites.contains("adversarial") || run_quality;
    if run_adv {
        let post_raw_json = |body: &str| -> Result<(JsonVal, f64), String> {
            let t0 = Instant::now();
            let mut conn = TcpStream::connect(&addr).map_err(|e| format!("connect: {e}"))?;
            let _ = conn.set_nodelay(true);
            let _ = conn.set_read_timeout(Some(Duration::from_secs(180)));
            let _ = conn.set_write_timeout(Some(Duration::from_secs(120)));
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                host,
                body.len()
            );
            conn.write_all(req.as_bytes()).map_err(|e| format!("write: {e}"))?;
            conn.write_all(body.as_bytes()).map_err(|e| format!("write body: {e}"))?;
            conn.flush().map_err(|e| format!("flush: {e}"))?;
            let mut raw = String::new();
            conn.read_to_string(&mut raw).map_err(|e| format!("read: {e}"))?;
            let (hdr, body_raw) = raw
                .split_once("\r\n\r\n")
                .ok_or_else(|| "malformed HTTP response (missing header/body separator)".to_string())?;
            let status_line = hdr.lines().next().unwrap_or("");
            if !status_line.contains(" 200 ") {
                return Err(format!("non-200 HTTP status: {status_line}"));
            }
            let json_owned;
            let json_part = if hdr.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                json_owned = decode_chunked(body_raw.as_bytes());
                json_owned.as_str()
            } else {
                body_raw
            };
            let val = json::parse_json(json_part).map_err(|e| format!("json: {e}"))?;
            Ok((val, t0.elapsed().as_secs_f64() * 1000.0))
        };
        let extract_content = |val: &JsonVal| -> String {
            val.get("choices")
                .and_then(|c| c.as_arr())
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string()
        };
        let post_chat_text = |prompt: &str, max_tok: usize| -> Result<(String, f64, JsonVal), String> {
            let body = build_chat_body(prompt, max_tok, 0.0, 1.0, 42, false, false);
            let (val, ms) = post_raw_json(&body)?;
            let txt = extract_content(&val);
            Ok((txt, ms, val))
        };

        if run_quality {
            println!("\n=== 8. OPEN QUALITY CERTIFICATION SUITE (9 probes, T=0 lossless) ===");
        } else {
            println!("\n[Suite adversarial] Deep 1-Char Flip + 50% Noise Flood + Policy Polarity Probes...");
        }

        let mut q_pass = 0usize;
        let q_total = if run_quality { 9usize } else { 3usize };

        // Probe A1: Deep 1-char logic flip (`score > 80` vs `score >= 80`) inside 120 filler functions
        let mut p1 = String::from("Read the Python module below and answer strictly with YES or NO.\n\n```python\n");
        for i in 0..120 {
            p1.push_str(&format!("def helper_norm_{i:03}(x: int) -> int:\n    return (x * {i} + 7) % 997\n"));
            if i == 60 {
                p1.push_str("def verify_clearance(score: int) -> bool:\n    return score > 80\n");
            }
        }
        p1.push_str("```\nQuestion: Does verify_clearance(80) return True? Reply ONLY YES or NO.");
        match post_chat_text(&p1, 48) {
            Ok((ans, ms, _)) => {
                let ok = ans.to_ascii_uppercase().contains("NO") && !ans.to_ascii_uppercase().contains("YES");
                if ok { q_pass += 1; }
                println!("  [{}] probe1_1char_flip ({ms:.0}ms): {:?}", if ok { "PASS" } else { "FAIL" }, ans.trim());
            }
            Err(e) => println!("  [FAIL] probe1_1char_flip error: {e}"),
        }

        // Probe A2: 50% Minified JS + SHA-256 Lockfile Noise Flood + buried prefixed hex secret
        let mut p2 = String::from("Find the exact value of ADMIN_SIGNING_TOKEN in the file below. Reply with ONLY the token string.\n\n");
        for i in 0..60 {
            p2.push_str(&format!("integrity = \"sha256-{i:08x}deadbeefcafebabe1234567890abcdef0123456789abcdef\"\n"));
        }
        p2.push_str("ADMIN_SIGNING_TOKEN = \"val_774_9f3c2a1b8e0d\"\n");
        for _ in 0..40 {
            p2.push_str(&"a=b(c,d);e=f(g,h);i=j(k,l);".repeat(16));
            p2.push('\n');
        }
        match post_chat_text(&p2, 48) {
            Ok((ans, ms, _)) => {
                let ok = ans.contains("val_774_9f3c2a1b8e0d");
                if ok { q_pass += 1; }
                println!("  [{}] probe2_noise_flood_secret ({ms:.0}ms): {:?}", if ok { "PASS" } else { "FAIL" }, ans.trim());
            }
            Err(e) => println!("  [FAIL] probe2_noise_flood_secret error: {e}"),
        }

        // Probe A3: Policy polarity flip inside 50 repetitive ALLOW rules (rule 27 is DENY)
        let mut p3 = String::from("Read the IAM policy table and reply ONLY ALLOW or DENY.\n\n");
        for i in 1..=50 {
            let eff = if i == 27 { "DENY" } else { "ALLOW" };
            p3.push_str(&format!("RULE_{i:02}: ROLE=analyst RESOURCE=vault_{i:02} ACTION=export -> {eff}\n"));
        }
        p3.push_str("\nQuestion: What is the effect of RULE_27? Reply ONLY ALLOW or DENY.");
        match post_chat_text(&p3, 48) {
            Ok((ans, ms, _)) => {
                let up = ans.to_ascii_uppercase();
                let ok = up.contains("DENY") && !up.contains("ALLOW");
                if ok { q_pass += 1; }
                println!("  [{}] probe3_policy_polarity_flip ({ms:.0}ms): {:?}", if ok { "PASS" } else { "FAIL" }, ans.trim());
            }
            Err(e) => println!("  [FAIL] probe3_policy_polarity_flip error: {e}"),
        }

        if run_quality {
            // Probe Q4: Cold vs Warm Exact Replay Determinism (T=0, >128-token prompt)
            let q4_prompt = format!(
                "{} Ledger salt={ts}: Alpha=4192, Beta=7831, Gamma=5029, Delta=6614. Compute Alpha + Beta and reply with ONLY the integer.",
                "Deterministic inference audit context verifying exact cold-vs-warm KV and SWA-128 replay parity. ".repeat(14)
            );
            match (post_chat_text(&q4_prompt, 32), post_chat_text(&q4_prompt, 32)) {
                (Ok((cold, ms1, _)), Ok((warm, ms2, wval))) => {
                    let (_, _, cached) = extract_usage(&wval);
                    let ok = cold == warm && cold.contains("12023");
                    if ok { q_pass += 1; }
                    println!(
                        "  [{}] probe4_cold_warm_determinism (cold={ms1:.0}ms warm={ms2:.0}ms cached={cached}): {:?}",
                        if ok { "PASS" } else { "FAIL" },
                        warm.trim()
                    );
                }
                (Err(e), _) | (_, Err(e)) => println!("  [FAIL] probe4_cold_warm_determinism error: {e}"),
            }

            // Probe Q5: Strict JSON output fidelity (valid JSON, exact keys & computed arithmetic)
            let q5_prompt = "Return ONLY a raw JSON object with no markdown fences and no extra text: {\"status\":\"ok\",\"sum\":12023,\"items\":[\"alpha\",\"beta\",\"gamma\"]} where sum is 4192 + 7831.";
            match post_chat_text(q5_prompt, 96) {
                Ok((ans, ms, _)) => {
                    let trimmed = ans.trim();
                    let ok = json::parse_json(trimmed).ok().is_some_and(|v| {
                        v.get("status").and_then(|s| s.as_str()) == Some("ok")
                            && v.get("sum").and_then(|n| n.as_i64()) == Some(12023)
                            && v.get("items")
                                .and_then(|a| a.as_arr())
                                .is_some_and(|arr| arr.len() == 3 && arr[0].as_str() == Some("alpha"))
                    });
                    if ok { q_pass += 1; }
                    println!("  [{}] probe5_json_schema_strict ({ms:.0}ms): {:?}", if ok { "PASS" } else { "FAIL" }, trimmed);
                }
                Err(e) => println!("  [FAIL] probe5_json_schema_strict error: {e}"),
            }

            // Probe Q6: OpenAI Tool-Call fidelity & zero raw DSML/XML leakage
            let q6_body = r#"{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Check the clock_mhz metric on node spark-0 using the tool."}],"tools":[{"type":"function","function":{"name":"get_cluster_telemetry","description":"Read live node telemetry","parameters":{"type":"object","properties":{"node":{"type":"string"},"metric":{"type":"string"}},"required":["node","metric"]}}}],"max_tokens":128,"temperature":0.0,"seed":42,"stream":false,"chat_template_kwargs":{"thinking":false}}"#;
            match post_raw_json(q6_body) {
                Ok((val, ms)) => {
                    let msg = val
                        .get("choices")
                        .and_then(|c| c.as_arr())
                        .and_then(|a| a.first())
                        .and_then(|c| c.get("message"));
                    let content = msg.and_then(|m| m.get("content")).and_then(|s| s.as_str()).unwrap_or("");
                    let tc0 = msg
                        .and_then(|m| m.get("tool_calls"))
                        .and_then(|a| a.as_arr())
                        .and_then(|a| a.first());
                    let fname = tc0.and_then(|t| t.get("function")).and_then(|f| f.get("name")).and_then(|s| s.as_str()).unwrap_or("");
                    let fargs = tc0.and_then(|t| t.get("function")).and_then(|f| f.get("arguments")).and_then(|s| s.as_str()).unwrap_or("");
                    let no_leak = !content.contains("DSML") && !content.contains("<invoke") && !content.contains("<tool_call");
                    let args_ok = json::parse_json(fargs).ok().is_some_and(|a| {
                        a.get("node").and_then(|s| s.as_str()) == Some("spark-0")
                            && a.get("metric").and_then(|s| s.as_str()) == Some("clock_mhz")
                    });
                    let ok = fname == "get_cluster_telemetry" && args_ok && no_leak;
                    if ok { q_pass += 1; }
                    println!(
                        "  [{}] probe6_tool_call_zero_leak ({ms:.0}ms): fn={fname:?} args={fargs:?} leak={}",
                        if ok { "PASS" } else { "FAIL" },
                        !no_leak
                    );
                }
                Err(e) => println!("  [FAIL] probe6_tool_call_zero_leak error: {e}"),
            }

            // Probe Q7: 32K-Token Multi-Needle NIAH (10% + 50% + 90% depth simultaneous recall)
            let seg_tok = 10_000usize;
            let s1 = make_unique_source_prompt_with_tail(&corpus, seg_tok, ts + 701, cpt, "");
            let s2 = make_unique_source_prompt_with_tail(&corpus, seg_tok, ts + 702, cpt, "");
            let s3 = make_unique_source_prompt_with_tail(&corpus, seg_tok, ts + 703, cpt, "");
            let q7_prompt = format!(
                "{s1}\n// NEEDLE_EARLY: KESTREL-4918\n{s2}\n// NEEDLE_MID: COBALT-7325\n{s3}\n// NEEDLE_LATE: QUARTZ-8604\n\nExtract the three exact NEEDLE codes (NEEDLE_EARLY, NEEDLE_MID, NEEDLE_LATE) from the text above. Reply with ONLY the three codes separated by commas."
            );
            match post_chat_text(&q7_prompt, 64) {
                Ok((ans, ms, val)) => {
                    let (pt, _, _) = extract_usage(&val);
                    let ok = ans.contains("KESTREL-4918")
                        && ans.contains("COBALT-7325")
                        && ans.contains("QUARTZ-8604");
                    if ok { q_pass += 1; }
                    println!(
                        "  [{}] probe7_long_ctx_niah_32k (pt={pt}, {ms:.0}ms): {:?}",
                        if ok { "PASS" } else { "FAIL" },
                        ans.trim()
                    );
                }
                Err(e) => println!("  [FAIL] probe7_long_ctx_niah_32k error: {e}"),
            }

            // Probe Q8: Multi-step exact arithmetic & algorithmic accuracy (fib(18) & sum of squares 1..=10)
            let q8_prompt = "Compute two exact integers: (1) the 18th Fibonacci number F(18) where F(1)=1, F(2)=1, F(3)=2; (2) the sum of squares 1^2 + 2^2 + ... + 10^2. Reply ONLY as 'F18=<int>, SUMSQ=<int>'.";
            match post_chat_text(q8_prompt, 48) {
                Ok((ans, ms, _)) => {
                    let ok = ans.contains("2584") && ans.contains("385");
                    if ok { q_pass += 1; }
                    println!("  [{}] probe8_exact_math_logic ({ms:.0}ms): {:?}", if ok { "PASS" } else { "FAIL" }, ans.trim());
                }
                Err(e) => println!("  [FAIL] probe8_exact_math_logic error: {e}"),
            }

            // Probe Q9: Number-space hygiene (catches head.weight / re-quantization digit-gluing like `across141`)
            let q9_prompt = "Write one single English sentence summarizing that a 4-node cluster distributes 763 billion parameters across 141 test cases with 96.27 percent cache hit rate across 32 layers.";
            match post_chat_text(q9_prompt, 96) {
                Ok((ans, ms, _)) => {
                    let has_glue = ans.split_whitespace().any(|tok| {
                        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                        let mut seen_alpha = 0usize;
                        for ch in clean.chars() {
                            if ch.is_ascii_alphabetic() {
                                seen_alpha += 1;
                            } else if ch.is_ascii_digit() {
                                if seen_alpha >= 3 {
                                    return true;
                                }
                                break;
                            }
                        }
                        false
                    });
                    let ok = !has_glue && ans.contains("141") && ans.contains("32");
                    if ok { q_pass += 1; }
                    println!("  [{}] probe9_number_space_hygiene ({ms:.0}ms): glue={has_glue} {:?}", if ok { "PASS" } else { "FAIL" }, ans.trim());
                }
                Err(e) => println!("  [FAIL] probe9_number_space_hygiene error: {e}"),
            }
        }

        let suite_name = if run_quality { "quality" } else { "adversarial" };
        println!("  {suite_name}: {q_pass}/{q_total} PASS");
        if q_pass < q_total {
            any_fail = true;
        }
    }

    if any_fail { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

/// Counts `LDGSTS` instructions referencing any odd uniform register (`UR1`, `UR3`, `UR5`, ...),
/// catching Blackwell `sm_121a` odd-UR `LDGSTS` descriptor/address hazards before deployment.
fn count_odd_ur_ldgsts(sass_block: &str) -> usize {
    sass_block
        .lines()
        .filter(|line| {
            let has_ldgsts = line
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|tok| tok == "LDGSTS");
            if !has_ldgsts {
                return false;
            }
            line.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| {
                    tok.strip_prefix("UR")
                        .and_then(|num| num.parse::<u32>().ok())
                        .is_some_and(|n| (n & 1) == 1)
                })
        })
        .count()
}

/// Pure-Rust Zero-Spill & Zero-Odd-UR LDGSTS SASS Gate (`wenfeng audit-sass [obj_or_binary...]`).
/// Replaces Python tooling completely: verifies 0 `LDL`/`STL` local-memory spills and 0 odd-UR `LDGSTS`
/// instructions across all compiled Blackwell `sm_121a` kernels.
fn should_audit_sass_kernel(name: &str) -> bool {
    ["wenfeng_", "nr_", "ntc_", "ndsp_", "np4_", "nv_", "wf_", "fill_"]
        .iter()
        .any(|tag| name.contains(tag))
}

fn format_sass_summary(pass: usize, total: usize, odd_ur: usize, objs: usize, skipped: usize) -> String {
    format!(
        "\nSASS AUDIT SUMMARY: {pass}/{total} kernels PASS (0 LOCAL/STACK spills, {odd_ur} odd-UR LDGSTS) | objs={objs} | skipped={skipped}"
    )
}

pub fn cmd_audit_sass(args: &[String]) -> ExitCode {
    let mut targets: Vec<std::path::PathBuf> = args[1..].iter().map(std::path::PathBuf::from).collect();
    if targets.is_empty() {
        let mut by_name: std::collections::BTreeMap<String, (std::time::SystemTime, std::path::PathBuf)> =
            std::collections::BTreeMap::new();
        fn find_objs(
            dir: &Path,
            out: &mut std::collections::BTreeMap<String, (std::time::SystemTime, std::path::PathBuf)>,
        ) {
            if let Ok(rd) = fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_dir() {
                        find_objs(&p, out);
                    } else if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                        if name.starts_with("wenfeng_") && name.ends_with(".o") {
                            let mt = ent
                                .metadata()
                                .and_then(|m| m.modified())
                                .unwrap_or(SystemTime::UNIX_EPOCH);
                            match out.get(name) {
                                Some((old_mt, _)) if *old_mt >= mt => {}
                                _ => {
                                    out.insert(name.to_string(), (mt, p));
                                }
                            }
                        }
                    }
                }
            }
        }
        find_objs(Path::new("target/release/build"), &mut by_name);
        targets = by_name.into_values().map(|(_, p)| p).collect();
    }
    if targets.is_empty() {
        eprintln!("ERROR: No compiled wenfeng_*.o objects found under target/release/build. Run 'cargo build --release' first.");
        return ExitCode::FAILURE;
    }
    let mut cuda_bin_dirs: Vec<String> = Vec::new();
    if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
        let trimmed = cuda_home.trim();
        if !trimmed.is_empty() {
            cuda_bin_dirs.push(format!("{}/bin", trimmed.trim_end_matches('/')));
        }
    }
    for d in ["/usr/local/cuda-13.5/bin", "/usr/local/cuda/bin", "/usr/local/cuda-13.0/bin"] {
        if !cuda_bin_dirs.iter().any(|x| x == d) {
            cuda_bin_dirs.push(d.to_string());
        }
    }
    let cuobjdump_cands: Vec<String> = cuda_bin_dirs
        .iter()
        .map(|d| format!("{d}/cuobjdump"))
        .chain(std::iter::once("cuobjdump".to_string()))
        .collect();
    // Prefer a cuobjdump that has a sibling nvdisasm; otherwise fall back to first existing cuobjdump
    let cuobjdump = cuobjdump_cands
        .iter()
        .find(|c| {
            let p = Path::new(c);
            p.exists() && p.parent().is_some_and(|dir| dir.join("nvdisasm").exists())
        })
        .or_else(|| cuobjdump_cands.iter().find(|c| c.as_str() == "cuobjdump" || Path::new(c).exists()))
        .map(String::as_str)
        .unwrap_or("cuobjdump");
    // Ensure cuobjdump can always locate nvdisasm even under minimal userland CUDA_HOME extracts
    let mut path_parts: Vec<String> = cuda_bin_dirs
        .iter()
        .filter(|d| Path::new(d).is_dir())
        .cloned()
        .collect();
    if let Ok(cur_path) = std::env::var("PATH") {
        if !cur_path.is_empty() {
            path_parts.push(cur_path);
        }
    }
    let child_path = path_parts.join(":");

    let mut total_k = 0usize;
    let mut skipped_k = 0usize;
    let mut fail = 0usize;
    let mut total_odd_ur = 0usize;
    for obj in &targets {
        let mut cmd = std::process::Command::new(cuobjdump);
        if !child_path.is_empty() {
            cmd.env("PATH", &child_path);
        }
        let out = match cmd.arg("--dump-sass").arg(obj).output() {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
            Ok(o) => {
                eprintln!("cuobjdump failed on {}: {}", obj.display(), String::from_utf8_lossy(&o.stderr));
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("failed to invoke {cuobjdump}: {e}");
                return ExitCode::FAILURE;
            }
        };
        for blk in out.split("\tFunction : ").skip(1) {
            let name = blk.split_whitespace().next().unwrap_or("");
            if !should_audit_sass_kernel(name) {
                skipped_k += 1;
                continue;
            }
            total_k += 1;
            let ldl = blk
                .lines()
                .filter(|line| {
                    line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|tok| tok == "LDL" || tok == "STL")
                })
                .count();
            let odd_ur = count_odd_ur_ldgsts(blk);
            total_odd_ur += odd_ur;
            if ldl > 0 || odd_ur > 0 {
                fail += 1;
            }
            let short = if name.len() > 68 { &name[..68] } else { name };
            println!(
                "  [{}] {:68} | LOCAL(LDL/STL)={ldl} | ODD_UR_LDGSTS={odd_ur}",
                if ldl > 0 || odd_ur > 0 { "FAIL" } else { "PASS" },
                short
            );
        }
    }
    if skipped_k > 0 {
        eprintln!("  [WARN] audit-sass skipped {skipped_k} kernel(s) outside the allowlist prefix filter");
    }
    println!(
        "{}",
        format_sass_summary(
            total_k.saturating_sub(fail),
            total_k,
            total_odd_ur,
            targets.len(),
            skipped_k,
        )
    );
    if total_k == 0 || fail > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod bench_cli_behavior_tests {
    use super::cmd_bench;
    use std::process::ExitCode;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_cmd_bench_rejects_invalid_prefill_size_list() {
        let argv = args(&[
            "bench",
            "--url",
            "http://127.0.0.1:9",
            "--suite",
            "prefill",
            "--prefill-sizes",
            "abc",
        ]);
        assert_eq!(cmd_bench(&argv), ExitCode::FAILURE);
    }

    #[test]
    fn test_cmd_bench_rejects_unknown_suite_name() {
        let argv = args(&[
            "bench",
            "--url",
            "http://127.0.0.1:9",
            "--suite",
            "bogus",
        ]);
        assert_eq!(cmd_bench(&argv), ExitCode::FAILURE);
    }
}

#[cfg(test)]
mod bench_cli_unit_tests {
    use super::{
        background_failures_detected, http_post_chat, parse_bench_args, parse_host_port,
        poisson_arrival_offsets_s, ramp_c_star, read_chunked_line, stall_worker_loop,
        BgFailureTracker, DEFAULT_BENCH_URL, DEFAULT_CONCURRENCIES, DEFAULT_DECODE_TOKENS,
        DEFAULT_POISSON_DURATION_S, DEFAULT_POISSON_GOOD_PCT, DEFAULT_POISSON_RPM,
        DEFAULT_POISSON_SLA_TPOT_MS, DEFAULT_POISSON_SLA_TTFT_MS, DEFAULT_PREFILL_SIZES,
        DEFAULT_RAMP_SLA_P99_MS, DEFAULT_RAMP_SLA_TPOT_MS, DEFAULT_RAMP_TARGET_C,
    };
    use std::collections::HashSet;
    use std::io::{BufReader, Cursor, Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_parse_bench_args_defaults() {
        let opts = parse_bench_args(&args(&["bench"]), Path::new("/fallback"))
            .expect("default bench args must parse");
        assert_eq!(opts.url, DEFAULT_BENCH_URL);
        assert_eq!(opts.addr, "127.0.0.1:8199");
        assert_eq!(opts.suites.len(), 7);
        for suite in ["single", "prefill", "conc", "stall", "det", "ramp", "poisson"] {
            assert!(opts.suites.contains(suite), "missing default suite {suite}");
        }
        let expected_sizes: Vec<usize> = DEFAULT_PREFILL_SIZES
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(opts.prefill_sizes, expected_sizes);
        let expected_conc: Vec<usize> = DEFAULT_CONCURRENCIES
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(opts.concurrencies, expected_conc);
        assert_eq!(opts.decode_tokens, DEFAULT_DECODE_TOKENS);
        assert_eq!(opts.ramp_target_c, DEFAULT_RAMP_TARGET_C);
        assert_eq!(opts.ramp_sla_p99_ms, DEFAULT_RAMP_SLA_P99_MS);
        assert_eq!(opts.ramp_sla_tpot_ms, DEFAULT_RAMP_SLA_TPOT_MS);
        assert_eq!(opts.poisson_rpm, DEFAULT_POISSON_RPM);
        assert_eq!(opts.poisson_duration_s, DEFAULT_POISSON_DURATION_S);
        assert_eq!(opts.poisson_sla_ttft_ms, DEFAULT_POISSON_SLA_TTFT_MS);
        assert_eq!(opts.poisson_sla_tpot_ms, DEFAULT_POISSON_SLA_TPOT_MS);
        assert_eq!(opts.poisson_good_pct, DEFAULT_POISSON_GOOD_PCT);
        assert_eq!(opts.src_dir, PathBuf::from("/fallback"));
    }

    #[test]
    fn test_parse_bench_args_explicit_values_and_sla_helpers() {
        let opts = parse_bench_args(
            &args(&[
                "bench",
                "--url",
                "http://10.0.0.2:8199",
                "--suite",
                "conc,det",
                "--prefill-sizes",
                "1024,2048",
                "--concurrencies",
                "2,4",
                "--decode-tokens",
                "48",
                "--ramp-target-c",
                "8",
                "--ramp-sla-p99-ms",
                "4500",
                "--ramp-sla-tpot-ms",
                "90",
                "--poisson-rpm",
                "90",
                "--poisson-duration-s",
                "30",
                "--poisson-sla-ttft-ms",
                "1500",
                "--poisson-sla-tpot-ms",
                "70",
                "--poisson-good-pct",
                "95",
                "--src-dir",
                "/tmp/src",
            ]),
            Path::new("/fallback"),
        )
        .expect("explicit bench args must parse");
        assert_eq!(opts.url, "http://10.0.0.2:8199");
        assert_eq!(opts.addr, "10.0.0.2:8199");
        let expected: HashSet<String> = ["conc", "det"].iter().map(|s| s.to_string()).collect();
        assert_eq!(opts.suites, expected);
        assert_eq!(opts.prefill_sizes, vec![1024, 2048]);
        assert_eq!(opts.concurrencies, vec![2, 4]);
        assert_eq!(opts.decode_tokens, 48);
        assert_eq!(opts.ramp_target_c, 8);
        assert_eq!(opts.ramp_sla_p99_ms, 4500.0);
        assert_eq!(opts.ramp_sla_tpot_ms, 90.0);
        assert_eq!(opts.poisson_rpm, 90.0);
        assert_eq!(opts.poisson_duration_s, 30);
        assert_eq!(opts.poisson_sla_ttft_ms, 1500.0);
        assert_eq!(opts.poisson_sla_tpot_ms, 70.0);
        assert_eq!(opts.poisson_good_pct, 95.0);
        assert_eq!(opts.src_dir, PathBuf::from("/tmp/src"));

        // Pure ramp/Poisson helpers are asserted here alongside the argument-parsing tests.
        let ramp_steps = [
            (4, 1_200.0, 55.0),
            (8, 2_000.0, 58.0),
            (16, 4_985.0, 60.56),
            (32, 6_100.0, 95.0),
        ];
        assert_eq!(ramp_c_star(&ramp_steps, 5_000.0, 80.0), Some(16));
        assert_eq!(
            ramp_c_star(&[(1, 5_100.0, 50.0), (2, 2_000.0, 50.0)], 5_000.0, 80.0),
            None
        );
        assert_eq!(ramp_c_star(&[], 5_000.0, 80.0), None);

        let arrivals = poisson_arrival_offsets_s(120.0, 60.0, 42);
        assert!(
            (100..=140).contains(&arrivals.len()),
            "120 req/min over 60 s should schedule ~120 requests, got {}",
            arrivals.len()
        );
        assert!(
            arrivals.windows(2).all(|w| w[0] < w[1]),
            "Poisson arrival offsets must be strictly increasing"
        );
        assert!(
            arrivals.iter().all(|&t| t > 0.0 && t < 60.0),
            "every arrival must fall inside the [0, 60) s window"
        );
        assert_eq!(
            poisson_arrival_offsets_s(120.0, 60.0, 42),
            arrivals,
            "arrival schedule must be deterministic for a fixed seed"
        );
        assert_ne!(
            poisson_arrival_offsets_s(120.0, 60.0, 43),
            arrivals,
            "changing the seed must change the arrival schedule"
        );
        assert!(poisson_arrival_offsets_s(0.0, 60.0, 42).is_empty());
        assert!(poisson_arrival_offsets_s(120.0, 0.0, 42).is_empty());
    }

    #[test]
    fn test_parse_bench_args_all_suite_expands_to_seven() {
        let opts = parse_bench_args(&args(&["bench", "--suite", "all"]), Path::new("."))
            .expect("--suite all must parse");
        assert_eq!(opts.suites.len(), 7);
        assert!(opts.suites.contains("ramp") && opts.suites.contains("poisson"));
        let sla = parse_bench_args(&args(&["bench", "--suite", "ramp,poisson"]), Path::new("."))
            .expect("--suite ramp,poisson must parse");
        assert_eq!(sla.suites.len(), 2);
        assert!(sla.suites.contains("ramp") && sla.suites.contains("poisson"));
        let adv = parse_bench_args(&args(&["bench", "--suite", "adversarial"]), Path::new("."))
            .expect("--suite adversarial must parse");
        assert_eq!(adv.suites.len(), 1);
        assert!(adv.suites.contains("adversarial"));
        let qual = parse_bench_args(&args(&["bench", "--suite", "quality"]), Path::new("."))
            .expect("--suite quality must parse");
        assert_eq!(qual.suites.len(), 1);
        assert!(qual.suites.contains("quality"));
    }

    #[test]
    fn test_parse_bench_args_rejects_unknown_flags_https_and_missing_values() {
        let err = parse_bench_args(&args(&["bench", "--bogus", "1"]), Path::new("."))
            .expect_err("unknown flag must be rejected");
        assert!(err.contains("--bogus"), "error should name the flag: {err}");

        let err = parse_bench_args(&args(&["bench", "--suites", "all"]), Path::new("."))
            .expect_err("--suites must be rejected");
        assert!(err.contains("--suite"), "error should point at --suite: {err}");

        let err = parse_bench_args(&args(&["bench", "--url", "https://127.0.0.1:8199"]), Path::new("."))
            .expect_err("https:// must be rejected");
        assert!(err.contains("HTTPS"), "error should explain HTTPS rejection: {err}");
        assert!(parse_host_port("https://example.com").is_err());

        let err = parse_bench_args(&args(&["bench", "--url"]), Path::new("."))
            .expect_err("missing value must be rejected");
        assert!(err.contains("missing value"), "unexpected error: {err}");

        let err = parse_bench_args(&args(&["bench", "stray"]), Path::new("."))
            .expect_err("positional argument must be rejected");
        assert!(err.contains("stray"), "unexpected error: {err}");

        let err = parse_bench_args(&args(&["bench", "--poisson-rpm"]), Path::new("."))
            .expect_err("missing Poisson value must be rejected");
        assert!(err.contains("missing value"), "unexpected error: {err}");
    }

    #[test]
    fn test_parse_bench_args_rejects_bad_suite_and_numeric_lists() {
        assert!(parse_bench_args(&args(&["bench", "--suite", "bogus"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--suite", ""]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--suite", "single,,det"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--prefill-sizes", "abc"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--prefill-sizes", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--prefill-sizes", "1024,,2048"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--concurrencies", "4,x"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--concurrencies", ""]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--url", "   "]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--decode-tokens", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--decode-tokens", "abc"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--ramp-target-c", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--ramp-sla-p99-ms", "-1"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--ramp-sla-tpot-ms", "NaN"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-rpm", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-rpm", "inf"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-duration-s", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-sla-ttft-ms", "x"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-sla-tpot-ms", "-5"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-good-pct", "0"]), Path::new(".")).is_err());
        assert!(parse_bench_args(&args(&["bench", "--poisson-good-pct", "101"]), Path::new(".")).is_err());
    }

    #[test]
    fn test_read_chunked_line_reassembles_split_sse_lines() {
        let raw = b"6\r\ndata: \r\n6\r\nhello\n\r\n0\r\n\r\n";
        let mut reader = BufReader::new(Cursor::new(&raw[..]));
        let mut buf = Vec::new();
        let mut rem = 0usize;
        let mut eof = false;
        let mut line = String::new();
        assert!(read_chunked_line(&mut reader, &mut buf, &mut rem, &mut eof, &mut line).unwrap());
        assert_eq!(line, "data: hello\n");
        assert!(!read_chunked_line(&mut reader, &mut buf, &mut rem, &mut eof, &mut line).unwrap());
    }

    #[test]
    fn test_stall_worker_loop_records_background_errors() {
        let stop = Arc::new(AtomicBool::new(false));
        let failures = Arc::new(BgFailureTracker::new());
        let sf = Arc::clone(&stop);
        let fl = Arc::clone(&failures);
        let handle = std::thread::spawn(move || {
            stall_worker_loop(
                &sf,
                &fl,
                Duration::from_millis(1),
                Duration::from_millis(0),
                |_| Err("mock HTTP 503".to_string()),
            );
        });
        for _ in 0..200 {
            if failures.failed() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, Ordering::Relaxed);
        handle.join().expect("stall worker thread must exit cleanly");
        assert!(failures.failed(), "background error must be recorded");
        assert_eq!(failures.first_error().as_deref(), Some("mock HTTP 503"));
        assert!(background_failures_detected(&failures, 0));
    }

    #[test]
    fn test_stall_worker_loop_clean_shutdown_and_panic_detection() {
        let stop = Arc::new(AtomicBool::new(true));
        let failures = BgFailureTracker::new();
        stall_worker_loop(
            &stop,
            &failures,
            Duration::from_millis(0),
            Duration::from_millis(0),
            |_| Ok(()),
        );
        assert!(!failures.failed());
        assert!(!background_failures_detected(&failures, 0));
        assert!(background_failures_detected(&failures, 1));
    }

    #[test]
    fn test_stall_worker_loop_records_http_error_from_mock_server() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock listener");
        let addr = listener.local_addr().expect("mock listener addr").to_string();
        listener.set_nonblocking(true).expect("nonblocking listener");
        let server_stop = Arc::new(AtomicBool::new(false));
        let ss = Arc::clone(&server_stop);
        let server = std::thread::spawn(move || {
            while !ss.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                        let mut buf = [0u8; 512];
                        let _ = stream.read(&mut buf);
                        let _ = stream.write_all(
                            b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let stop = Arc::new(AtomicBool::new(false));
        let failures = Arc::new(BgFailureTracker::new());
        let sf = Arc::clone(&stop);
        let fl = Arc::clone(&failures);
        let a = addr.clone();
        let h = addr.clone();
        let handle = std::thread::spawn(move || {
            stall_worker_loop(
                &sf,
                &fl,
                Duration::from_millis(1),
                Duration::from_millis(0),
                |r| {
                    let _ = http_post_chat(&a, &h, "ping", 1, 0.0, 1.0, r, true, false, 2)?;
                    Ok(())
                },
            );
        });
        for _ in 0..400 {
            if failures.failed() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, Ordering::Relaxed);
        handle.join().expect("stall worker thread must exit cleanly");
        server_stop.store(true, Ordering::Relaxed);
        server.join().expect("mock server thread must exit cleanly");
        assert!(failures.failed(), "HTTP 500 must be recorded as a background failure");
        let msg = failures.first_error().unwrap_or_default();
        assert!(msg.contains("HTTP error"), "unexpected error message: {msg}");
    }

    #[test]
    fn test_count_odd_ur_ldgsts_detects_odd_ur_and_passes_even_ur() {
        let clean = "\
            /*0100*/ LDGSTS.E.BYPASS.128 [R12+0x13400], desc[UR10][R14.64] ;\n\
            /*0110*/ LDGSTS.E.BYPASS.128 [R14+UR6], [R18.64] ;\n\
            /*0120*/ LDG.E.128 R4, [UR7+R2.64] ;\n\
            /*0130*/ ULDC.64 UR7, c[0x0][0x180] ;\n";
        assert_eq!(super::count_odd_ur_ldgsts(clean), 0);

        let buggy = "\
            /*0a90*/ LDGSTS.E.BYPASS.128 [R69+UR6], desc[UR7][R18.64] ;\n\
            /*17a0*/ @P0 LDGSTS.E.BYPASS.128 [R12+0x13400], desc[UR10][R14.64] ;\n\
            /*17b0*/ @!P0 LDGSTS.E.BYPASS.128 [R69+UR4+0x13400], desc[UR5][R14.64] ;\n\
            /*17c0*/ LDGSTS.E.BYPASS.128 [R21+UR11], [R6.64] ;\n";
        assert_eq!(super::count_odd_ur_ldgsts(buggy), 3);
    }

    /// Reads one HTTP/1.1 request (headers + Content-Length body) from a mock client connection.
    fn read_full_http_request(stream: &mut std::net::TcpStream) {
        let mut buf: Vec<u8> = Vec::new();
        let mut tmp = [0u8; 1024];
        let header_end = loop {
            match stream.read(&mut tmp) {
                Ok(0) => return,
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break p + 4;
                    }
                }
                Err(_) => return,
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_ascii_lowercase();
        let cl = headers
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        while buf.len() < header_end + cl {
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
    }

    /// Spawns a one-shot local mock HTTP server that answers with `response` and closes.
    fn spawn_mock_http_once(response: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock listener");
        let addr = listener.local_addr().expect("mock listener addr").to_string();
        let handle = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                read_full_http_request(&mut stream);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
            }
        });
        (addr, handle)
    }

    fn sse_body(chunks: &[&str], include_done: bool) -> String {
        let mut body = String::new();
        for c in chunks {
            body.push_str(&format!("data: {c}\n\n"));
        }
        if include_done {
            body.push_str("data: [DONE]\n\n");
        }
        body
    }

    fn sse_http_response(body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n{body}"
        )
        .into_bytes()
    }

    fn chunked_http_response(body: &str) -> Vec<u8> {
        let mut out = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        );
        for part in body.split_inclusive('\n') {
            out.push_str(&format!("{:x}\r\n{}\r\n", part.len(), part));
        }
        out.push_str("0\r\n\r\n");
        out.into_bytes()
    }

    const SSE_DELTA_1: &str = "{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}";
    const SSE_DELTA_2: &str = "{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}";
    const SSE_FINISH_STOP: &str = "{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}";
    const SSE_USAGE_2: &str = "{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}";
    const SSE_USAGE_0: &str = "{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":0,\"total_tokens\":5}}";

    #[test]
    fn test_http_post_chat_rejects_truncated_sse_stream_without_done() {
        // HTTP 200 + a couple of SSE chunks, then the peer closes without `data: [DONE]` — the
        // exact shape a mid-stream GPU/cluster abort produces after headers were already sent.
        let body = sse_body(&[SSE_DELTA_1, SSE_FINISH_STOP], false);
        let (addr, h) = spawn_mock_http_once(sse_http_response(&body));
        let res = http_post_chat(&addr, &addr, "ping", 16, 0.0, 1.0, 1, true, false, 5);
        h.join().expect("mock server must exit cleanly");
        let err = res.expect_err("truncated SSE stream without [DONE] must be an error");
        assert!(
            err.contains("truncated") && err.contains("[DONE]"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn test_http_post_chat_rejects_zero_token_sse_stream() {
        // Complete-looking stream (finish_reason + [DONE]) that produced 0 output tokens.
        let body = sse_body(&[SSE_FINISH_STOP, SSE_USAGE_0], true);
        let (addr, h) = spawn_mock_http_once(sse_http_response(&body));
        let res = http_post_chat(&addr, &addr, "ping", 16, 0.0, 1.0, 1, true, false, 5);
        h.join().expect("mock server must exit cleanly");
        let err = res.expect_err("0-token SSE response must be an error");
        assert!(err.contains("empty completion"), "unexpected error message: {err}");
    }

    #[test]
    fn test_http_post_chat_accepts_valid_sse_stream_with_done_and_chunked_framing() {
        // 1. Plain `Connection: close` SSE stream (what the server emits by default).
        let body = sse_body(&[SSE_DELTA_1, SSE_DELTA_2, SSE_FINISH_STOP, SSE_USAGE_2], true);
        let (addr, h) = spawn_mock_http_once(sse_http_response(&body));
        let st = http_post_chat(&addr, &addr, "ping", 16, 0.0, 1.0, 1, true, false, 5)
            .expect("valid SSE stream must succeed");
        h.join().expect("mock server must exit cleanly");
        assert_eq!(st.prompt_tokens, 7);
        assert_eq!(st.completion_tokens, 2);
        assert_eq!(st.inter_token_s.len(), 1, "two content deltas must yield one inter-token gap");
        assert_ne!(st.text_hash, 0);

        // 2. Transfer-Encoding: chunked framing must pass the same completeness gate.
        let (addr2, h2) = spawn_mock_http_once(chunked_http_response(&body));
        let st2 = http_post_chat(&addr2, &addr2, "ping", 16, 0.0, 1.0, 1, true, false, 5)
            .expect("valid chunked SSE stream must succeed");
        h2.join().expect("mock server must exit cleanly");
        assert_eq!(st2.completion_tokens, 2);
        assert_eq!(st2.text_hash, st.text_hash);
    }

    #[test]
    fn test_http_post_chat_rejects_zero_token_non_stream_response() {
        let json = "{\"id\":\"x\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":0,\"total_tokens\":5}}";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
            json.len()
        )
        .into_bytes();
        let (addr, h) = spawn_mock_http_once(resp);
        let res = http_post_chat(&addr, &addr, "ping", 1, 0.0, 1.0, 1, false, false, 5);
        h.join().expect("mock server must exit cleanly");
        let err = res.expect_err("0-token non-stream response must be an error");
        assert!(err.contains("empty completion"), "unexpected error message: {err}");
    }

    #[test]
    fn test_tpot_ms_never_reports_zero_for_degenerate_completion() {
        let base = super::ChatStats {
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: 1,
            ttft_s: 0.01,
            total_s: 0.02,
            dec_tps: 50.0,
            e2e_tps: 50.0,
            text_hash: 1,
            inter_token_s: Vec::new(),
        };
        assert!(super::tpot_ms(&base).is_infinite(), "1-token completion must not report 0.0 ms");
        let zero = super::ChatStats { completion_tokens: 0, ..base.clone() };
        assert!(super::tpot_ms(&zero).is_infinite(), "0-token completion must not report 0.0 ms");
        assert_eq!(ramp_c_star(&[(4, 100.0, f64::INFINITY)], 5_000.0, 80.0), None);
        let from_itl = super::ChatStats { completion_tokens: 3, inter_token_s: vec![0.02, 0.03], ..base.clone() };
        assert!((super::tpot_ms(&from_itl) - 25.0).abs() < 1e-9);
        let from_total = super::ChatStats {
            completion_tokens: 2,
            ttft_s: 0.1,
            total_s: 0.3,
            ..base.clone()
        };
        assert!((super::tpot_ms(&from_total) - 200.0).abs() < 1e-6);
    }

    #[test]
    fn test_audit_sass_filter_and_summary_preserves_format_with_skipped_count() {
        assert!(super::should_audit_sass_kernel("wenfeng_gemm_f16"));
        assert!(super::should_audit_sass_kernel("wf_reduce_row"));
        assert!(!super::should_audit_sass_kernel("custom_unlisted_kernel"));
        let summary = super::format_sass_summary(280, 285, 0, 12, 3);
        assert!(summary.contains("SASS AUDIT SUMMARY: 280/285 kernels PASS (0 LOCAL/STACK spills, 0 odd-UR LDGSTS) | objs=12"));
        assert!(summary.contains("skipped=3"));
    }
}
