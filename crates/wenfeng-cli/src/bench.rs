//! Pure-Rust Zero-Dependency Benchmark & Certification Suite (`wenfeng bench`).
//! Zero external crates, zero Python — talks directly to OpenAI-compatible HTTP/SSE endpoints.

use wenfeng_serve::json::{self, JsonVal};
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
struct ChatStats {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_s: f64,
    #[allow(dead_code)]
    total_s: f64,
    dec_tps: f64,
    e2e_tps: f64,
    text_hash: u64,
    inter_token_s: Vec<f64>,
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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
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
        json_escape(prompt),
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
        return Ok(ChatStats {
            prompt_tokens: pt,
            cached_tokens: cached,
            completion_tokens: ct.max(1),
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
            break;
        }
        if let Ok(val) = json::parse_json(payload) {
            let (upt, uct, ucached) = extract_usage(&val);
            if upt > 0 { pt = upt; }
            if uct > 0 { ct = uct; }
            if ucached > 0 { cached = ucached; }
            if let Some(ch0) = val.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.first()) {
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

    let total_s = t0.elapsed().as_secs_f64();
    let ttft_s = first_tok_t.map(|t| t.duration_since(t0).as_secs_f64()).unwrap_or(total_s);
    let comp = if ct > 0 { ct } else { chunks_seen };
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
    let eff = target_tokens.min(990_000);
    let safety = if target_tokens >= 900_000 { 0.94 } else { 0.985 };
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
    out.push_str("\nSummarize the core architecture in one short sentence.");
    out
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
    let mut url = String::from("http://127.0.0.1:8199");
    let mut suites_raw = String::from("all");
    let mut prefill_raw = String::from("32768,65536,131072,262144,524288,1000000");
    let mut conc_raw = String::from("4,8,16,32");
    let mut src_dir = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--url" if i + 1 < args.len() => { url = args[i + 1].clone(); i += 2; }
            "--suite" if i + 1 < args.len() => { suites_raw = args[i + 1].clone(); i += 2; }
            "--prefill-sizes" if i + 1 < args.len() => { prefill_raw = args[i + 1].clone(); i += 2; }
            "--concurrencies" if i + 1 < args.len() => { conc_raw = args[i + 1].clone(); i += 2; }
            "--src-dir" if i + 1 < args.len() => { src_dir = std::path::PathBuf::from(&args[i + 1]); i += 2; }
            "-h" | "--help" => {
                println!("Usage: wenfeng bench [--url http://127.0.0.1:8199] [--suite all|single,prefill,conc,stall,det] [--prefill-sizes 32768,65536,...] [--concurrencies 4,8,16,32] [--src-dir .]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[WenFeng Bench] ERROR: unknown or incomplete argument '{other}' (run 'wenfeng bench --help')");
                return ExitCode::FAILURE;
            }
        }
    }

    let (addr, host) = match parse_host_port(&url) {
        Ok(hp) => hp,
        Err(e) => {
            eprintln!("[WenFeng Bench] ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };
    let suites: HashSet<String> = if suites_raw == "all" {
        ["single", "prefill", "conc", "stall", "det"].iter().map(|s| s.to_string()).collect()
    } else {
        suites_raw.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    };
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
        let sizes: Vec<usize> = prefill_raw.split(',').filter_map(|s| s.trim().parse().ok()).collect();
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
        let want_cs: Vec<usize> = conc_raw.split(',').filter_map(|s| s.trim().parse().ok()).collect();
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
                "  {label:12} (C={c:2}, T={temp:.1}): out={agg_tps:7.1} tok/s | user_p50={:5.1} | TTFT p50={:.3}s p99={:.3}s | distinct={}/{c}",
                percentile(&user_tps, 0.50),
                percentile(&ttfts, 0.50),
                percentile(&ttfts, 0.99),
                distinct.len()
            );
        }
    }

    if suites.contains("stall") {
        println!("\n=== 4. STALL ANTI-JITTER SUITE (131K COLD PREFILL UNDER ACTIVE DECODE) ===");
        for n_dec in [3usize, 15usize] {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let all_itls = Arc::new(Mutex::new(Vec::<f64>::new()));
            let probe_ttfts = Arc::new(Mutex::new(Vec::<f64>::new()));

            let mut dec_hs = Vec::with_capacity(n_dec);
            for di in 0..n_dec {
                let a = addr.clone();
                let h = host.clone();
                let sf = Arc::clone(&stop_flag);
                let itls = Arc::clone(&all_itls);
                dec_hs.push(std::thread::spawn(move || {
                    let mut r = 0u64;
                    while !sf.load(Ordering::Relaxed) {
                        let p = format!("[Stall-{n_dec}-{ts}-{di}-{r}] Write a detailed step-by-step explanation of NVMe queue pairs, MSI-X interrupts, and zero-copy DMA rings.");
                        if let Ok(st) = http_post_chat(&a, &h, &p, 384, 0.0, 1.0, 500 + di as u64 + r, true, false, 180) {
                            if let Ok(mut g) = itls.lock() {
                                g.extend_from_slice(&st.inter_token_s);
                            }
                        }
                        r += 1;
                    }
                }));
            }
            let probe_h = if n_dec == 3 {
                let a = addr.clone();
                let h = host.clone();
                let sf = Arc::clone(&stop_flag);
                let pt = Arc::clone(&probe_ttfts);
                Some(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(1200));
                    let mut r = 0u64;
                    while !sf.load(Ordering::Relaxed) {
                        let p = format!("[Probe-{ts}-{r}] Answer in 10 words: what is RDMA?");
                        if let Ok(st) = http_post_chat(&a, &h, &p, 16, 0.0, 1.0, 900 + r, true, false, 60) {
                            if let Ok(mut g) = pt.lock() {
                                g.push(st.ttft_s);
                            }
                        }
                        std::thread::sleep(Duration::from_millis(800));
                        r += 1;
                    }
                }))
            } else {
                None
            };

            std::thread::sleep(Duration::from_millis(1200));
            let big_prompt = make_unique_source_prompt(&corpus, 131_072, ts + 777 + n_dec as u64, cpt);
            let pf_res = http_post_chat(&addr, &host, &big_prompt, 1, 0.0, 1.0, 1, false, false, 300);
            stop_flag.store(true, Ordering::Relaxed);
            for h in dec_hs { let _ = h.join(); }
            if let Some(ph) = probe_h { let _ = ph.join(); }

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
        }
    }

    if suites.contains("det") {
        println!("\n=== 5. DETERMINISM (T=0 C=1 REPEAT) & 32K PREFIX CACHE ===");
        let dp = format!("[Det-{ts}] List 8 fundamental invariants of a wait-free ring buffer in concise bullet points.");
        let r1 = http_post_chat(&addr, &host, &dp, 128, 0.0, 1.0, 42, true, false, 120);
        let r2 = http_post_chat(&addr, &host, &dp, 128, 0.0, 1.0, 42, true, false, 120);
        match (r1, r2) {
            (Ok(a), Ok(b)) => {
                let matched = a.text_hash == b.text_hash;
                if !matched {
                    any_fail = true;
                }
                println!(
                    "  T=0 C=1 repeat: match={matched} (hash={:016x} vs {:016x})",
                    a.text_hash, b.text_hash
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

    if any_fail { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

/// Pure-Rust Zero-Spill SASS Gate (`wenfeng audit-sass [obj_or_binary...]`).
/// Replaces Python tooling completely: verifies 0 `LDL`/`STL` local-memory spills across all sm_121a kernels.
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
    let mut fail = 0usize;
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
            if !["wenfeng_", "nr_", "ntc_", "ndsp_", "np4_", "nv_", "fill_"]
                .iter()
                .any(|tag| name.contains(tag))
            {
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
            if ldl > 0 {
                fail += 1;
            }
            let short = if name.len() > 68 { &name[..68] } else { name };
            println!("  [{}] {:68} | LOCAL(LDL/STL)={ldl}", if ldl > 0 { "FAIL" } else { "PASS" }, short);
        }
    }
    println!(
        "\nSASS AUDIT SUMMARY: {}/{} kernels PASS (0 LOCAL/STACK spills) | objs={}",
        total_k.saturating_sub(fail),
        total_k,
        targets.len()
    );
    if total_k == 0 || fail > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
