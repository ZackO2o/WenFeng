//! `swarm_ctrl`: 100% Original Zero-Dependency Swarm-Native Engine Control Plane for `WenFeng`.
//!
//! Provides zero-overhead, zero-precision-loss primitives for multi-agent swarms & enterprise serving:
//! - `RequestPriority` (`Critical | Interactive | Worker | Background`) with anti-starvation aging
//! - `ProfilePreset` (`fast | deep | code | verify | chill`) opt-in parameter bundles
//! - `EventBus` bounded broadcast ring buffer backing `GET /v1/events` SSE live telemetry
//! - `ConfidenceAudit` exact low-confidence / high-uncertainty span extractor (from 0-ULP FP32 logprobs)
//! - `PluginRouter` zero-GPU BM25 + bigram + negative-boundary (`do_not_use_for`) LoRA/GLP selector
//!   and Jaccard overlap auditor
//! - `SecretRedactor` + pure-Rust `sha256_hex` for leak-free telemetry, snapshots, and handoffs
//! - `vision_box_2d_schema()` strict normalized 0..1000 bounding-box JSON schema for `grammar.rs`

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::grammar::JsonSchemaSpec;
use crate::json::{json_escape, parse_json};

// ============================================================================
// 1. Request Priority & Anti-Starvation Queue Ranking
// ============================================================================

/// Four-tier request priority for swarm critical-path scheduling.
/// Lower numeric rank = higher urgency (`Critical = 0`, `Background = 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RequestPriority {
    Critical = 0,
    Interactive = 1,
    Worker = 2,
    Background = 3,
}

impl Default for RequestPriority {
    #[inline]
    fn default() -> Self {
        Self::Interactive
    }
}

impl RequestPriority {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "critical" | "coordinator" | "verifier" | "monitor" | "0" => Some(Self::Critical),
            "interactive" | "high" | "normal" | "1" => Some(Self::Interactive),
            "worker" | "batch" | "low" | "2" => Some(Self::Worker),
            "background" | "idle" | "bulk" | "3" => Some(Self::Background),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::Interactive => "interactive",
            Self::Worker => "worker",
            Self::Background => "background",
        }
    }

    /// Computes effective scheduling rank after anti-starvation aging:
    /// every `aging_secs` spent waiting promotes the ticket by 1 tier (down to `0 = Critical`)
    /// so lower-priority workers can never starve indefinitely under sustained interactive load.
    #[inline]
    pub fn effective_rank(&self, waited: Duration, aging_secs: u64) -> u8 {
        let base = *self as u8;
        if aging_secs == 0 || base == 0 {
            return base;
        }
        let boost = (waited.as_secs() / aging_secs).min(base as u64) as u8;
        base.saturating_sub(boost)
    }
}

// ============================================================================
// 2. Opt-In Profile Presets (`profile: "fast" | "deep" | "code" | "verify" | "chill"`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilePreset {
    Fast,
    Deep,
    Code,
    Verify,
    Chill,
}

#[derive(Debug, Clone, Copy)]
pub struct ProfileDefaults {
    pub temperature: f32,
    pub thinking: bool,
    pub reasoning_effort: &'static str,
    pub max_thinking_tokens: Option<u32>,
    pub priority: RequestPriority,
    pub confidence_audit: bool,
}

impl ProfilePreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "quick" | "ultra" => Some(Self::Fast),
            "deep" | "architect" | "research" => Some(Self::Deep),
            "code" | "build" | "debug" => Some(Self::Code),
            "verify" | "verifier" | "audit" => Some(Self::Verify),
            "chill" | "human" | "chat" => Some(Self::Chill),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Deep => "deep",
            Self::Code => "code",
            Self::Verify => "verify",
            Self::Chill => "chill",
        }
    }

    pub fn defaults(&self) -> ProfileDefaults {
        match self {
            Self::Fast => ProfileDefaults {
                temperature: 0.0,
                thinking: true,
                reasoning_effort: "minimal",
                max_thinking_tokens: Some(128),
                priority: RequestPriority::Interactive,
                confidence_audit: false,
            },
            Self::Deep => ProfileDefaults {
                temperature: 0.0,
                thinking: true,
                reasoning_effort: "high",
                max_thinking_tokens: None,
                priority: RequestPriority::Interactive,
                confidence_audit: false,
            },
            Self::Code => ProfileDefaults {
                temperature: 0.0,
                thinking: true,
                reasoning_effort: "medium",
                max_thinking_tokens: Some(2048),
                priority: RequestPriority::Worker,
                confidence_audit: false,
            },
            Self::Verify => ProfileDefaults {
                temperature: 0.0,
                thinking: true,
                reasoning_effort: "medium",
                max_thinking_tokens: Some(1536),
                priority: RequestPriority::Critical,
                confidence_audit: true,
            },
            Self::Chill => ProfileDefaults {
                temperature: 0.6,
                thinking: false,
                reasoning_effort: "low",
                max_thinking_tokens: None,
                priority: RequestPriority::Interactive,
                confidence_audit: false,
            },
        }
    }
}

// ============================================================================
// 3. Live SSE Telemetry Event Bus (`GET /v1/events`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct TelemetryEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub kind: String,
    pub payload_json: String,
}

/// Bounded thread-safe broadcast ring buffer backing `GET /v1/events` SSE streams.
/// Zero background threads, bounded memory (`cap` events max), instant wake via `Condvar`.
pub struct EventBus {
    inner: Mutex<VecDeque<TelemetryEvent>>,
    cv: Condvar,
    next_seq: AtomicU64,
    cap: usize,
}

impl EventBus {
    pub fn new(cap: usize) -> Self {
        let cap = cap.clamp(64, 4096);
        Self {
            inner: Mutex::new(VecDeque::with_capacity(cap)),
            cv: Condvar::new(),
            next_seq: AtomicU64::new(1),
            cap,
        }
    }

    pub fn publish(&self, kind: &str, payload_json: String) -> u64 {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let safe_payload = redact_secrets(&payload_json);
        let seq = if let Ok(mut q) = self.inner.lock() {
            // Allocate `seq` strictly inside the mutex so event sequence numbers are monotonic
            // and concurrent publishers can never cause SSE listeners to skip an event.
            let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
            if q.len() >= self.cap {
                q.pop_front();
            }
            q.push_back(TelemetryEvent {
                seq,
                ts_ms,
                kind: kind.to_string(),
                payload_json: safe_payload,
            });
            seq
        } else {
            self.next_seq.fetch_add(1, Ordering::Relaxed)
        };
        self.cv.notify_all();
        seq
    }

    /// Returns up to `limit` most recent events (ordered oldest -> newest).
    pub fn recent(&self, limit: usize) -> Vec<TelemetryEvent> {
        self.recent_with_cursor(limit).0
    }

    /// Atomically returns up to `limit` most recent events AND the exact sequence cursor
    /// at the moment of the snapshot under the same lock, eliminating missed events between
    /// initial snapshot and `wait_after(cursor, ...)`.
    pub fn recent_with_cursor(&self, limit: usize) -> (Vec<TelemetryEvent>, u64) {
        let Ok(q) = self.inner.lock() else {
            return (Vec::new(), self.latest_seq());
        };
        let n = limit.min(q.len());
        let events: Vec<TelemetryEvent> = q.iter().skip(q.len() - n).cloned().collect();
        let cursor = q
            .back()
            .map(|e| e.seq)
            .unwrap_or_else(|| self.next_seq.load(Ordering::Relaxed).saturating_sub(1));
        (events, cursor)
    }

    /// Blocks up to `timeout` waiting for any event with `seq > after_seq`.
    pub fn wait_after(&self, after_seq: u64, timeout: Duration) -> Vec<TelemetryEvent> {
        let Ok(mut q) = self.inner.lock() else {
            return Vec::new();
        };
        let deadline = Instant::now() + timeout;
        loop {
            let out: Vec<TelemetryEvent> = q.iter().filter(|e| e.seq > after_seq).cloned().collect();
            if !out.is_empty() {
                return out;
            }
            let now = Instant::now();
            if now >= deadline {
                return Vec::new();
            }
            let Ok((guard, _)) = self.cv.wait_timeout(q, deadline - now) else {
                return Vec::new();
            };
            q = guard;
        }
    }

    pub fn latest_seq(&self) -> u64 {
        self.next_seq.load(Ordering::Relaxed).saturating_sub(1)
    }
}

// ============================================================================
// 4. Exact 0-ULP Logprob Confidence Audit (for Adversarial Verifiers)
// ============================================================================

#[derive(Debug, Clone)]
pub struct LowConfidenceSpan {
    pub token_start: usize,
    pub token_end: usize,
    pub min_logprob: f64,
    pub mean_logprob: f64,
    pub min_prob: f64,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct ConfidenceAuditSummary {
    pub scored_tokens: usize,
    pub mean_logprob: f64,
    pub min_logprob: f64,
    pub mean_prob: f64,
    pub low_conf_threshold_prob: f64,
    pub low_conf_token_count: usize,
    pub low_confidence_spans: Vec<LowConfidenceSpan>,
}

/// Extracts exact per-response uncertainty statistics & contiguous low-confidence spans
/// from 0-ULP FP32 per-token logprobs over the generated tokens.
pub fn build_confidence_audit<F>(
    gen_tokens: &[i32],
    gen_logprobs: &[Option<f64>],
    low_prob_threshold: f64,
    max_spans: usize,
    mut decode_slice: F,
) -> ConfidenceAuditSummary
where
    F: FnMut(&[i32]) -> String,
{
    let n = gen_tokens.len().min(gen_logprobs.len());
    let thr_prob = if low_prob_threshold.is_finite() {
        low_prob_threshold.clamp(0.01, 0.90)
    } else {
        0.25
    };
    let thr_lp = thr_prob.ln();
    let mut scored = 0usize;
    let mut sum_lp = 0.0f64;
    let mut sum_prob = 0.0f64;
    let mut global_min_lp = 0.0f64;
    let mut low_count = 0usize;

    let mut spans: Vec<LowConfidenceSpan> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_min_lp = 0.0f64;
    let mut cur_sum_lp = 0.0f64;
    let mut cur_cnt = 0usize;

    let flush_span = |spans: &mut Vec<LowConfidenceSpan>,
                      start: usize,
                      end: usize,
                      min_lp: f64,
                      sum_lp_s: f64,
                      cnt_s: usize,
                      decode_fn: &mut F| {
        if cnt_s == 0 || end <= start {
            return;
        }
        // Include +/- 2 context tokens around the uncertain span so a verifier sees the exact phrase.
        let ctx_s = start.saturating_sub(2);
        let ctx_e = (end + 2).min(n);
        let snippet = decode_fn(&gen_tokens[ctx_s..ctx_e]);
        let trimmed = snippet.chars().take(120).collect::<String>();
        spans.push(LowConfidenceSpan {
            token_start: start,
            token_end: end,
            min_logprob: min_lp,
            mean_logprob: sum_lp_s / (cnt_s as f64),
            min_prob: min_lp.exp(),
            text: redact_secrets(&trimmed),
        });
    };

    for i in 0..n {
        if let Some(raw_lp) = gen_logprobs[i] {
            if !raw_lp.is_nan() && raw_lp <= 0.0 {
                let lp = if raw_lp == f64::NEG_INFINITY { -100.0 } else { raw_lp };
                scored += 1;
                sum_lp += lp;
                sum_prob += if raw_lp == f64::NEG_INFINITY { 0.0 } else { lp.exp().clamp(0.0, 1.0) };
                if scored == 1 || lp < global_min_lp {
                    global_min_lp = lp;
                }
                if lp < thr_lp {
                    low_count += 1;
                    match cur_start {
                        None => {
                            cur_start = Some(i);
                            cur_min_lp = lp;
                            cur_sum_lp = lp;
                            cur_cnt = 1;
                        }
                        Some(_) => {
                            if lp < cur_min_lp {
                                cur_min_lp = lp;
                            }
                            cur_sum_lp += lp;
                            cur_cnt += 1;
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(s) = cur_start.take() {
            flush_span(&mut spans, s, i, cur_min_lp, cur_sum_lp, cur_cnt, &mut decode_slice);
            cur_cnt = 0;
        }
    }
    if let Some(s) = cur_start.take() {
        flush_span(&mut spans, s, n, cur_min_lp, cur_sum_lp, cur_cnt, &mut decode_slice);
    }

    // Rank spans by lowest min_logprob (most uncertain first) and cap to `max_spans`.
    spans.sort_by(|a, b| a.min_logprob.total_cmp(&b.min_logprob));
    spans.truncate(max_spans.max(1));

    ConfidenceAuditSummary {
        scored_tokens: scored,
        mean_logprob: if scored > 0 { sum_lp / (scored as f64) } else { 0.0 },
        min_logprob: if scored > 0 { global_min_lp } else { 0.0 },
        mean_prob: if scored > 0 { sum_prob / (scored as f64) } else { 1.0 },
        low_conf_threshold_prob: thr_prob,
        low_conf_token_count: low_count,
        low_confidence_spans: spans,
    }
}

impl ConfidenceAuditSummary {
    pub fn to_json(&self) -> String {
        let mut spans_j = Vec::with_capacity(self.low_confidence_spans.len());
        for s in &self.low_confidence_spans {
            spans_j.push(format!(
                "{{\"token_start\":{},\"token_end\":{},\"min_logprob\":{:.4},\"mean_logprob\":{:.4},\"min_prob\":{:.4},\"text\":\"{}\"}}",
                s.token_start,
                s.token_end,
                s.min_logprob,
                s.mean_logprob,
                s.min_prob,
                json_escape(&s.text)
            ));
        }
        format!(
            "{{\"scored_tokens\":{},\"mean_logprob\":{:.4},\"min_logprob\":{:.4},\"mean_prob\":{:.4},\"low_conf_threshold_prob\":{:.2},\"low_conf_token_count\":{},\"low_confidence_spans\":[{}]}}",
            self.scored_tokens,
            self.mean_logprob,
            self.min_logprob,
            self.mean_prob,
            self.low_conf_threshold_prob,
            self.low_conf_token_count,
            spans_j.join(",")
        )
    }
}

// ============================================================================
// 5. Zero-GPU BM25 + Negative-Boundary Plugin Router & Overlap Auditor
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct PluginRoutingMeta {
    pub description: String,
    pub triggers: Vec<String>,
    pub do_not_use_for: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PluginRouteCandidate {
    pub name: String,
    pub score: f64,
    pub matched_terms: Vec<String>,
    pub negative_hits: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PluginOverlapWarning {
    pub plugin_a: String,
    pub plugin_b: String,
    pub jaccard: f64,
}

const ROUTER_STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "you", "are", "was",
    "were", "have", "has", "had", "not", "but", "can", "will", "use", "when", "what", "how",
    "why", "please", "help", "make", "need", "want", "about", "just", "only", "also", "some",
];

fn light_stem(w: &str) -> String {
    let t = w.to_ascii_lowercase();
    if t.len() <= 4 {
        return t;
    }
    for suf in ["ation", "izing", "ising", "ment", "ness", "ing", "ied", "ies", "ers", "ed", "es", "ly", "s"] {
        if let Some(stem) = t.strip_suffix(suf) {
            if stem.len() >= 3 {
                return if suf == "ies" || suf == "ied" {
                    format!("{stem}y")
                } else {
                    stem.to_string()
                };
            }
        }
    }
    t
}

pub fn tokenize_routing_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if cur.is_empty() {
            return;
        }
        let raw = std::mem::take(cur).to_ascii_lowercase();
        for part in raw.split(|c: char| c == '-' || c == '_') {
            if part.len() >= 2 && !ROUTER_STOPWORDS.contains(&part) {
                out.push(light_stem(part));
            }
        }
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
            // Preserve CJK unigrams/bigrams by emitting individual CJK ideographs directly.
            if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                out.push(ch.to_string());
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn term_bigrams(tokens: &[String]) -> HashSet<String> {
    let mut bg = HashSet::new();
    for w in tokens.windows(2) {
        bg.insert(format!("{} {}", w[0], w[1]));
    }
    bg
}

/// Deterministic zero-GPU BM25 (`k1=1.2, b=0.75`) + bigram + negative-boundary plugin router.
/// Returns candidates sorted by score descending; callers pick top-1 iff `score >= min_threshold` (default `0.24`).
pub fn route_plugins_bm25(
    query: &str,
    plugins: &[(String, PluginRoutingMeta)],
) -> Vec<PluginRouteCandidate> {
    if plugins.is_empty() {
        return Vec::new();
    }
    let q_toks = tokenize_routing_terms(query);
    if q_toks.is_empty() {
        return Vec::new();
    }
    let q_set: HashSet<String> = q_toks.iter().cloned().collect();
    let q_bg = term_bigrams(&q_toks);

    // Build positive and exclusively-negative term representations per plugin.
    struct Doc {
        name: String,
        pos_counts: HashMap<String, usize>,
        pos_len: usize,
        pos_bg: HashSet<String>,
        neg_only: HashSet<String>,
    }

    let mut docs: Vec<Doc> = Vec::with_capacity(plugins.len());
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut total_len = 0usize;

    for (name, meta) in plugins {
        let mut pos_src = format!("{name} {name} {}", meta.description);
        for tr in &meta.triggers {
            pos_src.push(' ');
            pos_src.push_str(tr);
            pos_src.push(' ');
            pos_src.push_str(tr);
        }
        let pos_toks = tokenize_routing_terms(&pos_src);
        let pos_bg = term_bigrams(&pos_toks);
        let mut pos_counts: HashMap<String, usize> = HashMap::new();
        for t in &pos_toks {
            *pos_counts.entry(t.clone()).or_insert(0) += 1;
        }
        for uniq in pos_counts.keys() {
            *df.entry(uniq.clone()).or_insert(0) += 1;
        }
        let neg_src = meta.do_not_use_for.join(" ");
        let neg_toks = tokenize_routing_terms(&neg_src);
        let neg_only: HashSet<String> = neg_toks
            .into_iter()
            .filter(|t| !pos_counts.contains_key(t))
            .collect();
        total_len += pos_toks.len();
        docs.push(Doc {
            name: name.clone(),
            pos_counts,
            pos_len: pos_toks.len().max(1),
            pos_bg,
            neg_only,
        });
    }

    let n_docs = docs.len() as f64;
    let avg_dl = (total_len as f64 / n_docs).max(1.0);
    const K1: f64 = 1.2;
    const B: f64 = 0.75;

    let mut results = Vec::with_capacity(docs.len());
    for doc in &docs {
        let mut bm25 = 0.0f64;
        let mut max_possible = 0.0f64;
        let mut matched = Vec::new();
        for qt in &q_set {
            let doc_freq = *df.get(qt).unwrap_or(&0) as f64;
            let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln().max(0.1);
            max_possible += idf;
            if let Some(&tf_u) = doc.pos_counts.get(qt) {
                let tf = tf_u as f64;
                let denom = tf + K1 * (1.0 - B + B * (doc.pos_len as f64 / avg_dl));
                bm25 += idf * ((tf * (K1 + 1.0)) / denom);
                matched.push(qt.clone());
            }
        }
        let norm_bm25 = if max_possible > 0.0 { bm25 / max_possible } else { 0.0 };
        let bg_hits = q_bg.intersection(&doc.pos_bg).count() as f64;
        let bg_bonus = if !q_bg.is_empty() { 0.25 * (bg_hits / (q_bg.len() as f64)) } else { 0.0 };

        let mut neg_hits: Vec<String> = q_set.intersection(&doc.neg_only).cloned().collect();
        neg_hits.sort();
        let neg_penalty = 0.30 * (neg_hits.len() as f64);

        matched.sort();
        let score = (norm_bm25 + bg_bonus - neg_penalty).max(0.0);
        results.push(PluginRouteCandidate {
            name: doc.name.clone(),
            score,
            matched_terms: matched,
            negative_hits: neg_hits,
        });
    }
    results.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.name.cmp(&b.name)));
    results
}

/// Audits sibling plugin routing metadata for trigger collision (Jaccard similarity > `threshold`).
pub fn audit_plugin_overlaps(
    plugins: &[(String, PluginRoutingMeta)],
    threshold: f64,
) -> Vec<PluginOverlapWarning> {
    let sets: Vec<(String, HashSet<String>)> = plugins
        .iter()
        .map(|(name, meta)| {
            let mut s = format!("{name} {}", meta.description);
            for t in &meta.triggers {
                s.push(' ');
                s.push_str(t);
            }
            (name.clone(), tokenize_routing_terms(&s).into_iter().collect())
        })
        .collect();
    let mut warnings = Vec::new();
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            let inter = sets[i].1.intersection(&sets[j].1).count();
            let union = sets[i].1.union(&sets[j].1).count();
            if union > 0 {
                let jac = (inter as f64) / (union as f64);
                if jac >= threshold {
                    warnings.push(PluginOverlapWarning {
                        plugin_a: sets[i].0.clone(),
                        plugin_b: sets[j].0.clone(),
                        jaccard: jac,
                    });
                }
            }
        }
    }
    warnings
}

// ============================================================================
// 6. Secret Redaction & Pure-Rust SHA-256 Artifact Integrity
// ============================================================================

const SECRET_PREFIXES: &[(&str, usize)] = &[
    ("sk-ant-", 20),
    ("sk_live_", 16),
    ("sk_test_", 16),
    ("sk-", 20),
    ("ghp_", 20),
    ("gho_", 20),
    ("ghu_", 20),
    ("ghs_", 20),
    ("ghr_", 20),
    ("github_pat_", 20),
    ("hf_", 20),
    ("AKIA", 16),
    ("AIza", 30),
    ("xoxb-", 16),
    ("xoxp-", 16),
    ("xoxa-", 16),
    ("xoxr-", 16),
    ("xoxs-", 16),
];

#[inline]
fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Zero-dependency credential scanner/redactor for telemetry, state manifests, and handoffs.
/// Preserves short placeholder words while scrubbing live API keys and PEM private key blocks.
pub fn redact_secrets(input: &str) -> String {
    let mut s = input.to_string();
    // 1. Scrub PEM private key blocks without matching non-private CERTIFICATE headers
    //    or eating closing JSON quotes on unclosed strings.
    let mut search_from = 0usize;
    while let Some(rel) = s[search_from..].find("-----BEGIN ") {
        let start = search_from + rel;
        let line_end = s[start..].find('\n').map(|o| start + o).unwrap_or(s.len());
        if !s[start..line_end].contains("PRIVATE KEY-----") {
            search_from = line_end.max(start + 11);
            continue;
        }
        let after_hdr = start + s[start..line_end].find("PRIVATE KEY-----").unwrap() + "PRIVATE KEY-----".len();
        let end_pos = s[after_hdr..]
            .find("-----END ")
            .and_then(|e| {
                let e_abs = after_hdr + e;
                s[e_abs..]
                    .find("PRIVATE KEY-----")
                    .map(|k| e_abs + k + "PRIVATE KEY-----".len())
            })
            .unwrap_or_else(|| {
                // Unclosed PEM: stop at first quote or newline so JSON envelopes stay valid
                s[start..]
                    .find(|c| c == '"' || c == '\n')
                    .map(|o| start + o)
                    .unwrap_or(s.len())
            });
        s.replace_range(start..end_pos, "[REDACTED_PRIVATE_KEY]");
        search_from = start + "[REDACTED_PRIVATE_KEY]".len();
    }
    // 2. Scrub prefixed bearer/API tokens, `Bearer <token>`, and standalone JWTs (`eyJ... . ... . ...`)
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let boundary_ok = i == 0 || !is_token_char(bytes[i - 1]);
        // 2a. `Bearer <token>` (case-insensitive, token >= 8 URL/JWT-safe chars; byte-slice to avoid UTF-8 boundary panic)
        if boundary_ok
            && bytes.len().saturating_sub(i) >= 15
            && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer")
            && bytes[i + 6].is_ascii_whitespace()
        {
            let mut ts = i + 6;
            while ts < bytes.len() && bytes[ts].is_ascii_whitespace() {
                ts += 1;
            }
            let mut te = ts;
            while te < bytes.len() && (is_token_char(bytes[te]) || matches!(bytes[te], b'.' | b'~' | b'+' | b'/' | b'=')) {
                te += 1;
            }
            if te - ts >= 8 {
                out.push_str(&s[i..ts]);
                out.push_str("[REDACTED_SECRET]");
                i = te;
                continue;
            }
        }
        // 2b. Standalone JWT-shaped token (`eyJ` + >= 2 dots + >= 16 chars)
        if boundary_ok && bytes[i..].starts_with(b"eyJ") {
            let mut te = i + 3;
            let mut dots = 0usize;
            while te < bytes.len() && (is_token_char(bytes[te]) || bytes[te] == b'.') {
                if bytes[te] == b'.' {
                    dots += 1;
                }
                te += 1;
            }
            if dots >= 2 && te - i >= 16 {
                out.push_str("[REDACTED_SECRET]");
                i = te;
                continue;
            }
        }
        let mut matched: Option<usize> = None;
        for &(pref, min_tail) in SECRET_PREFIXES {
            if bytes[i..].starts_with(pref.as_bytes()) {
                if !boundary_ok {
                    continue;
                }
                let mut j = i + pref.len();
                while j < bytes.len() && is_token_char(bytes[j]) {
                    j += 1;
                }
                let tail_len = j - (i + pref.len());
                if tail_len >= min_tail {
                    let lower = s[i..j].to_ascii_lowercase();
                    let is_placeholder = lower.contains("example")
                        || lower.contains("dummy")
                        || lower.contains("placeholder")
                        || lower.contains("xxxx");
                    if !is_placeholder {
                        matched = Some(j);
                        break;
                    }
                }
            }
        }
        if let Some(end_j) = matched {
            out.push_str("[REDACTED_SECRET]");
            i = end_j;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 returning raw 32-byte digest (zero external crates).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex (zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Pure-Rust RFC 2104 `HMAC-SHA256` returning lowercase 64-char hex (zero external crates).
pub fn hmac_sha256_hex(key: &[u8], data: &[u8]) -> String {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256_bytes(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    for &b in &k_block {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(data);
    let inner_hash = sha256_bytes(&inner);

    let mut outer = [0u8; 96];
    for i in 0..64 {
        outer[i] = k_block[i] ^ 0x5c;
    }
    outer[64..96].copy_from_slice(&inner_hash);
    let mac = sha256_bytes(&outer);
    k_block.fill(0);
    let mut hex = String::with_capacity(64);
    for b in mac {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Constant-time equality check over byte slices (prevents timing leaks on HMAC checks).
pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= std::hint::black_box(a[i]) ^ std::hint::black_box(b[i]);
    }
    std::hint::black_box(diff) == 0
}

// ============================================================================
// 7. Built-In Multimodal Vision `box_2d` 0..1000 Strict Schema Contract
// ============================================================================

/// Returns a compiled `grammar.rs` `JsonSchemaSpec` enforcing normalized `0..1000`
/// `[y_min, x_min, y_max, x_max]` bounding-box detections with `NOT_DETECTED` honesty fallback.
pub fn vision_box_2d_schema() -> Option<Arc<JsonSchemaSpec>> {
    const SCHEMA: &str = r#"{
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["DETECTED", "NOT_DETECTED"] },
            "summary": { "type": "string" },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": { "type": "string" },
                        "box_2d": { "type": "array", "items": { "type": "integer" } },
                        "confidence": { "type": "number" }
                    },
                    "required": ["label", "box_2d"]
                }
            }
        },
        "required": ["status", "items"]
    }"#;
    let val = parse_json(SCHEMA).ok()?;
    JsonSchemaSpec::from_json_val(&val).map(Arc::new)
}

// ============================================================================
// 8. Engine-Native `/swarm` Slash Command Parser & Synthesis Builder
// ============================================================================

/// Minimum and maximum specialist branches allowed via the inline `/swarm` chat command.
pub const SWARM_SLASH_MIN_ROLES: usize = 2;
pub const SWARM_SLASH_MAX_ROLES: usize = 6;

/// One specialist worker branch in an inline `/swarm` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmSlashRole {
    pub id: String,
    pub title: String,
    pub instruction: String,
    pub priority: RequestPriority,
}

/// Parsed specification of a user prompt beginning with `/swarm ...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmSlashSpec {
    pub task: String,
    pub roles: Vec<SwarmSlashRole>,
}

/// Returns `true` when engine-native `/swarm` command interception is enabled
/// (enabled by default; disable with `WENFENG_SWARM_SLASH=0|false|off`).
pub fn swarm_slash_enabled() -> bool {
    match std::env::var("WENFENG_SWARM_SLASH") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Constructs a focused specialist role definition from a role key (built-in or Unicode custom).
/// Built-in aliases are canonicalized to their primary `id` before deduplication (`#62`).
pub fn build_swarm_role(raw_key: &str) -> Option<SwarmSlashRole> {
    let key: String = raw_key
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    if key.is_empty() {
        return None;
    }
    let (canon_id, title, instruction, priority) = match key.as_str() {
        "architect" | "arch" | "planner" | "design" => (
            "architect",
            "Architect",
            "Act as the Principal Architect. Focus on system decomposition, design trade-offs, data flow, and clean structural decisions. Be concise, concrete, and structured.",
            RequestPriority::Worker,
        ),
        "builder" | "impl" | "engineer" | "code" | "dev" => (
            "builder",
            "Builder",
            "Act as the Senior Implementation Engineer. Provide concrete step-by-step solutions, exact code/commands/formulas, and actionable details. Avoid fluff.",
            RequestPriority::Worker,
        ),
        "verifier" | "review" | "audit" | "critic" => (
            "verifier",
            "Verifier",
            "Act as the Adversarial Verifier. Actively hunt for hidden edge cases, bugs, security risks, failure modes, and faulty assumptions. State exact fixes for every issue found.",
            RequestPriority::Critical,
        ),
        "security" | "sec" => (
            "security",
            "Security",
            "Act as the Security Auditor. Inspect auth boundaries, injection vectors, privilege escalation, secret handling, and abuse resistance with concrete mitigations.",
            RequestPriority::Critical,
        ),
        "perf" | "performance" | "opt" => (
            "perf",
            "Performance",
            "Act as the Performance Engineer. Analyze latency, memory footprint, lock contention, algorithmic complexity, caching, and throughput bottlenecks with concrete optimizations.",
            RequestPriority::Worker,
        ),
        "qa" | "test" | "tests" => (
            "qa",
            "QA",
            "Act as the QA & Reliability Lead. Identify boundary conditions, regression vectors, failure recovery paths, and the minimal high-signal verification test matrix.",
            RequestPriority::Worker,
        ),
        _ => {
            return Some(SwarmSlashRole {
                title: key.clone(),
                instruction: format!(
                    "Act as the '{}' specialist on a multi-agent engineering swarm. Analyze the task strictly from your '{}' perspective and deliver concise, concrete, high-signal findings.",
                    key, key
                ),
                id: key,
                priority: RequestPriority::Worker,
            });
        }
    };
    Some(SwarmSlashRole {
        id: canon_id.to_string(),
        title: title.to_string(),
        instruction: instruction.to_string(),
        priority,
    })
}

/// Curated default roster ordered by complementary perspective diversity.
const DEFAULT_SWARM_ROSTER: [&str; 6] = [
    "architect",
    "builder",
    "verifier",
    "perf",
    "security",
    "qa",
];

/// Parses an inline `/swarm` chat command from a user message, returning `Err(reason)` on invalid
/// `--n` / `-n` option values instead of silently falling back to defaults (`#62`).
///
/// Supports Unicode whitespace (including full-width `\u{3000}`) after `/swarm`, Unicode custom role
/// names (`--roles=安全,性能`), canonical alias deduplication, and `--n=K` / `--n K` / `-n K` (`2..=6`).
pub fn parse_swarm_slash_command_strict(user_text: &str) -> Result<Option<SwarmSlashSpec>, String> {
    let trimmed = user_text.trim_start();
    let Some(after_cmd) = trimmed.strip_prefix("/swarm") else {
        return Ok(None);
    };
    let Some(first) = after_cmd.chars().next() else {
        return Ok(None);
    };
    if !first.is_whitespace() {
        return Ok(None);
    }
    let mut rest = after_cmd.trim_start();
    let mut requested_n: Option<usize> = None;
    let mut requested_roles: Vec<String> = Vec::new();

    let parse_n_token = |raw: &str| -> Result<usize, String> {
        let k = raw.parse::<usize>().map_err(|_| {
            format!(
                "invalid /swarm --n value '{raw}': expected integer in {}..={}",
                SWARM_SLASH_MIN_ROLES, SWARM_SLASH_MAX_ROLES
            )
        })?;
        if !(SWARM_SLASH_MIN_ROLES..=SWARM_SLASH_MAX_ROLES).contains(&k) {
            return Err(format!(
                "invalid /swarm --n value {k}: expected integer in {}..={}",
                SWARM_SLASH_MIN_ROLES, SWARM_SLASH_MAX_ROLES
            ));
        }
        Ok(k)
    };

    // Parse optional leading flags before the task description.
    let mut saw_roles_flag = false;
    loop {
        if let Some(after) = rest.strip_prefix("--roles=") {
            saw_roles_flag = true;
            let end = after.find(char::is_whitespace).unwrap_or(after.len());
            for r in after[..end].split(',') {
                if !r.trim().is_empty() {
                    requested_roles.push(r.trim().to_string());
                }
            }
            rest = after[end..].trim_start();
        } else if let Some(after) = rest.strip_prefix("--roles") {
            if after.chars().next().is_some_and(char::is_whitespace) {
                saw_roles_flag = true;
                let after_ws = after.trim_start();
                let end = after_ws.find(char::is_whitespace).unwrap_or(after_ws.len());
                for r in after_ws[..end].split(',') {
                    if !r.trim().is_empty() {
                        requested_roles.push(r.trim().to_string());
                    }
                }
                rest = after_ws[end..].trim_start();
            } else {
                break;
            }
        } else if let Some(after) = rest.strip_prefix("--n=") {
            let end = after.find(char::is_whitespace).unwrap_or(after.len());
            requested_n = Some(parse_n_token(&after[..end])?);
            rest = after[end..].trim_start();
        } else if let Some(after) = rest.strip_prefix("--n") {
            if after.chars().next().is_some_and(char::is_whitespace) {
                let after_ws = after.trim_start();
                let end = after_ws.find(char::is_whitespace).unwrap_or(after_ws.len());
                requested_n = Some(parse_n_token(&after_ws[..end])?);
                rest = after_ws[end..].trim_start();
            } else {
                break;
            }
        } else if let Some(after) = rest.strip_prefix("-n") {
            if after.chars().next().is_some_and(char::is_whitespace) {
                let after_ws = after.trim_start();
                let end = after_ws.find(char::is_whitespace).unwrap_or(after_ws.len());
                requested_n = Some(parse_n_token(&after_ws[..end])?);
                rest = after_ws[end..].trim_start();
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let task = rest.trim().to_string();
    if task.is_empty() {
        return Ok(None);
    }

    let mut roles: Vec<SwarmSlashRole> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if saw_roles_flag {
        if requested_roles.is_empty() {
            return Err("invalid /swarm --roles value: expected comma-separated role names".into());
        }
        let target_n = requested_n
            .map(|n| n.clamp(SWARM_SLASH_MIN_ROLES, SWARM_SLASH_MAX_ROLES))
            .unwrap_or(SWARM_SLASH_MAX_ROLES);
        for raw in requested_roles {
            if roles.len() >= target_n {
                break;
            }
            if let Some(role) = build_swarm_role(&raw) {
                if seen.insert(role.id.clone()) {
                    roles.push(role);
                }
            }
        }
        if roles.is_empty() {
            return Err("invalid /swarm --roles value: no valid role names found".into());
        }
        let min_needed = requested_n
            .map(|n| n.clamp(SWARM_SLASH_MIN_ROLES, SWARM_SLASH_MAX_ROLES))
            .unwrap_or(SWARM_SLASH_MIN_ROLES);
        if roles.len() < min_needed {
            for fallback in ["verifier", "architect", "builder", "perf", "security", "qa"] {
                if roles.len() >= min_needed {
                    break;
                }
                if let Some(role) = build_swarm_role(fallback) {
                    if seen.insert(role.id.clone()) {
                        roles.push(role);
                    }
                }
            }
        }
    } else {
        let count = requested_n
            .unwrap_or(3)
            .clamp(SWARM_SLASH_MIN_ROLES, SWARM_SLASH_MAX_ROLES);
        for key in DEFAULT_SWARM_ROSTER.iter().take(count) {
            if let Some(role) = build_swarm_role(key) {
                roles.push(role);
            }
        }
    }

    Ok(Some(SwarmSlashSpec { task, roles }))
}

/// Compatibility wrapper returning `Option<SwarmSlashSpec>` (maps strict option errors to `None`).
pub fn parse_swarm_slash_command(user_text: &str) -> Option<SwarmSlashSpec> {
    parse_swarm_slash_command_strict(user_text).ok().flatten()
}

/// Builds the Coordinator synthesis prompt combining all parallel specialist reports
/// into one crisp, deduplicated, conflict-resolved final response in the user's language.
pub fn build_swarm_synthesis_prompt(
    task: &str,
    worker_outputs: &[(String, String, String)], // (role_id, role_title, content)
) -> String {
    let mut out = String::with_capacity(1024 + task.len() + worker_outputs.len() * 512);
    out.push_str("You are the Swarm Coordinator. Multiple specialist agents analyzed the user's task in parallel.\n");
    out.push_str("Synthesize their findings into ONE clear, authoritative, well-structured final response:\n");
    out.push_str("- Respond in the EXACT same language as the user's task.\n");
    out.push_str("- Cross-check specialist findings, resolve any contradictions, and drop fluff/duplication.\n");
    out.push_str("- Preserve exact code, commands, numbers, and concrete edge-case fixes.\n\n");
    out.push_str("### User Task\n");
    out.push_str(task);
    out.push_str("\n\n### Parallel Specialist Findings\n");
    for (role_id, title, content) in worker_outputs {
        out.push_str(&format!("\n#### [{title} ({role_id})]\n"));
        let trimmed = content.trim();
        if trimmed.is_empty() {
            out.push_str("(no output)\n");
        } else {
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.push_str("\n### Final Synthesized Answer\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_priority_parsing_and_anti_starvation_aging() {
        assert_eq!(RequestPriority::parse("critical"), Some(RequestPriority::Critical));
        assert_eq!(RequestPriority::parse("verifier"), Some(RequestPriority::Critical));
        assert_eq!(RequestPriority::parse("worker"), Some(RequestPriority::Worker));
        assert_eq!(RequestPriority::parse("background"), Some(RequestPriority::Background));
        assert_eq!(RequestPriority::Background.effective_rank(Duration::from_secs(0), 15), 3);
        assert_eq!(RequestPriority::Background.effective_rank(Duration::from_secs(15), 15), 2);
        assert_eq!(RequestPriority::Background.effective_rank(Duration::from_secs(45), 15), 0);
    }

    #[test]
    fn test_event_bus_publish_recent_and_redaction() {
        let bus = EventBus::new(64);
        let s1 = bus.publish("slot_start", "{\"key\":\"ghp_1234567890abcdefghijklmno\"}".into());
        assert_eq!(s1, 1);
        let rec = bus.recent(5);
        assert_eq!(rec.len(), 1);
        assert!(!rec[0].payload_json.contains("ghp_1234567890"));
        assert!(rec[0].payload_json.contains("[REDACTED_SECRET]"));
    }

    #[test]
    fn test_confidence_audit_extracts_low_prob_spans() {
        let toks = vec![10, 11, 12, 13, 14, 15];
        let lps = vec![
            Some(-0.05),
            Some(-0.10),
            Some(-2.50), // prob ~0.082 < 0.25
            Some(-3.00), // prob ~0.050 < 0.25
            Some(-0.02),
            Some(-0.01),
        ];
        let rep = build_confidence_audit(&toks, &lps, 0.25, 4, |sl| format!("toks={:?}", sl));
        assert_eq!(rep.scored_tokens, 6);
        assert_eq!(rep.low_conf_token_count, 2);
        assert_eq!(rep.low_confidence_spans.len(), 1);
        assert_eq!(rep.low_confidence_spans[0].token_start, 2);
        assert_eq!(rep.low_confidence_spans[0].token_end, 4);
        assert!(rep.to_json().contains("\"low_conf_token_count\":2"));
    }

    #[test]
    fn test_bm25_plugin_router_negative_boundary_and_overlap() {
        let plugins = vec![
            (
                "near-cyber".into(),
                PluginRoutingMeta {
                    description: "Defensive cybersecurity, vulnerability triage, and exploit analysis".into(),
                    triggers: vec!["cve".into(), "pentest".into(), "malware".into(), "firewall".into()],
                    do_not_use_for: vec!["creative".into(), "story".into(), "poem".into()],
                },
            ),
            (
                "tiny-erc3".into(),
                PluginRoutingMeta {
                    description: "Enterprise tool calling, JSON workflow automation, and CRM actions".into(),
                    triggers: vec!["erc3".into(), "tool".into(), "workflow".into(), "crm".into()],
                    do_not_use_for: vec!["malware".into(), "cve".into()],
                },
            ),
        ];
        let r1 = route_plugins_bm25("triage this CVE malware vulnerability in our firewall", &plugins);
        assert_eq!(r1[0].name, "near-cyber");
        assert!(r1[0].score > 0.24);
        assert!(r1[1].negative_hits.contains(&"malware".to_string()));

        let r2 = route_plugins_bm25("write a creative story poem about cats", &plugins);
        assert!(r2[0].score < 0.24, "negative boundary must block unrelated query: {:?}", r2);

        let ov = audit_plugin_overlaps(&plugins, 0.42);
        assert!(ov.is_empty());
    }

    #[test]
    fn test_sha256_nist_vector_and_vision_schema() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert!(ct_eq_bytes(b"wenfeng", b"wenfeng"));
        assert!(!ct_eq_bytes(b"wenfeng", b"wenfenx"));
        assert!(vision_box_2d_schema().is_some());
    }

    #[test]
    fn test_event_bus_recent_with_cursor_no_missed_events() {
        let bus = EventBus::new(64);
        let (recent, cursor) = bus.recent_with_cursor(32);
        assert!(recent.is_empty());
        assert_eq!(cursor, 0);

        bus.publish("test", "{}".into());
        let batch = bus.wait_after(cursor, Duration::ZERO);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].seq, 1);

        let (empty, cur2) = bus.recent_with_cursor(0);
        assert!(empty.is_empty());
        assert_eq!(cur2, 1);
        assert!(bus.wait_after(cur2, Duration::ZERO).is_empty());
    }

    #[test]
    fn test_parse_swarm_slash_command_and_synthesis() {
        // Non-matching cases must never hijack normal prompts
        assert!(parse_swarm_slash_command("Please explain /swarm mode").is_none());
        assert!(parse_swarm_slash_command("/swarm-extra test").is_none());
        assert!(parse_swarm_slash_command("/swarm").is_none());
        assert!(parse_swarm_slash_command("/swarm   --n=3   ").is_none());

        // Default 3-role roster
        let s1 = parse_swarm_slash_command("/swarm 审查这段代码的并发隐患").unwrap();
        assert_eq!(s1.task, "审查这段代码的并发隐患");
        let ids1: Vec<&str> = s1.roles.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids1, vec!["architect", "builder", "verifier"]);

        // Explicit --roles= and deduplication + clamping
        let s2 = parse_swarm_slash_command("  /swarm --roles=security,perf,security,qa Audit API").unwrap();
        assert_eq!(s2.task, "Audit API");
        let ids2: Vec<&str> = s2.roles.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids2, vec!["security", "perf", "qa"]);
        assert_eq!(s2.roles[0].priority, RequestPriority::Critical);

        // Single role pads with verifier for multi-perspective coverage
        let s3 = parse_swarm_slash_command("/swarm --roles perf Optimize GEMM").unwrap();
        assert_eq!(s3.task, "Optimize GEMM");
        assert_eq!(s3.roles.len(), 2);
        assert_eq!(s3.roles[0].id, "perf");
        assert_eq!(s3.roles[1].id, "verifier");

        // --n / -n strict range validation (2..=6) + Unicode roles + alias dedup + full-width space (#62)
        assert!(parse_swarm_slash_command_strict("/swarm --n=99 Design rate limiter").is_err());
        assert!(parse_swarm_slash_command_strict("/swarm -n 1 Tiny task").is_err());
        assert!(parse_swarm_slash_command_strict("/swarm --n=abc Bad num").is_err());
        assert!(parse_swarm_slash_command_strict("/swarm --roles= Design API").is_err());
        assert!(parse_swarm_slash_command_strict("/swarm --roles=,,, Design API").is_err());
        assert!(parse_swarm_slash_command_strict("/swarm --roles=!!! Design API").is_err());
        let s4 = parse_swarm_slash_command_strict("/swarm --n 4 Space separated").unwrap().unwrap();
        assert_eq!(s4.roles.len(), 4);
        assert_eq!(s4.task, "Space separated");
        let s_cn = parse_swarm_slash_command_strict("/swarm\u{3000}--roles=安全,性能 审计系统").unwrap().unwrap();
        let ids_cn: Vec<&str> = s_cn.roles.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids_cn, vec!["安全", "性能"]);
        assert_eq!(s_cn.task, "审计系统");
        let s_alias = parse_swarm_slash_command_strict("/swarm --roles=arch,architect,review,verifier Dedup").unwrap().unwrap();
        let ids_alias: Vec<&str> = s_alias.roles.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids_alias, vec!["architect", "verifier"]);
        let s_cap = parse_swarm_slash_command_strict("/swarm --roles=architect,builder,verifier --n=2 Cap").unwrap().unwrap();
        assert_eq!(s_cap.roles.len(), 2);

        // Synthesis prompt embeds task and specialist reports cleanly
        let synth = build_swarm_synthesis_prompt(
            "Fix race",
            &[("verifier".into(), "Verifier".into(), "Lock order bug".into())],
        );
        assert!(synth.contains("Fix race") && synth.contains("Verifier") && synth.contains("Lock order bug"));
    }
}
