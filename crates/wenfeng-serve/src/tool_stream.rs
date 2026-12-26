//! Incremental Lookahead Streaming Tool-Call Parser (`StreamToolParser`).
//!
//! Eliminates full-response buffering when `tools` are bound:
//! - Normal prose streams with **0-token delay** (preserving native TTFT).
//! - Holds back only the minimal byte tail that could be the start of a tool trigger
//! (`<tool_call>`, `<｜DSML｜`, `<|DSML|`, `<dsml:`, `<｜tool▁calls▁begin｜>`, ```` ```json ````, `{"tool_calls":`).
//! - Switches into local tool-buffer mode ONLY when a real tool tag begins, and emits
//! structured tool calls incrementally as each call completes.

use crate::{find_top_level_json_objects, parse_model_tool_calls, ParsedToolCall};

const TRIGGERS_BASE: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
];

const TRIGGERS_WITH_JSON: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "```json",
    "{\"tool_calls\"",
    "{ \"tool_calls\"",
];

/// Reasoning (think-region) trigger set: superset of the base set plus fenced-JSON /
/// bare-JSON tool examples and legacy tool-call markers. Reasoning is strip-only:
/// when any of these triggers appears, the whole example block is buffered and then
/// discarded verbatim — never parsed into a tool call, raw markup never leaked.
const TRIGGERS_REASONING: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<|tool_calls_begin|>",
    "<｜tool▁call▁begin｜>",
    "<|tool_call_begin|>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "<|tool_calls_end|>",
    "<｜tool▁call▁end｜>",
    "<|tool_call_end|>",
    "```json",
    "{\"tool_calls\"",
    "{ \"tool_calls\"",
];

const DSML_INVOKE_CLOSES: &[&str] = &[
    "</｜DSML｜invoke>",
    "</｜DSML｜ invoke>",
    "</｜DSML｜call>",
    "</｜DSML｜ call>",
    "</｜DSML｜function>",
    "</｜DSML｜ function>",
    "</|DSML|invoke>",
    "</|DSML| invoke>",
    "</|DSML|call>",
    "</|DSML| call>",
    "</|DSML|function>",
    "</|DSML| function>",
    "</ | DSML | invoke>",
    "</ | DSML | call>",
    "</ ｜ DSML ｜ invoke>",
    "</dsml:invoke>",
    "</dsml: invoke>",
    "</dsml:call>",
    "</dsml:function>",
];

/// Additional block-end markers recognised while draining the reasoning buffer
/// (legacy ASCII tool-call end tokens not present in the DSML closing-wrapper set).
const REASONING_EXTRA_CLOSES: &[&str] = &[
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
    "＜|tool▁call▁end｜>",
];

pub(crate) const DSML_CLOSING_WRAPPERS: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜function_calls>",
    "</｜DSML｜ function_calls>",
    "</|DSML| calls>",
    "</|DSML|calls>",
    "</|DSML|function_calls>",
    "</|DSML| function_calls>",
    "</ | DSML | calls>",
    "</ | DSML | function_calls>",
    "</ ｜ DSML ｜ calls>",
    "</dsml:function_calls>",
    "</dsml:calls>",
    "<｜tool▁calls▁end｜>",
];

/// Strips any stray/orphan leading DSML closing wrapper tag(s) (and at most one trailing `\r\n` or `\n`
/// per stripped tag) without altering normal prose, markdown, or fenced code blocks.
pub(crate) fn strip_leading_dsml_closing_wrappers(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_start();
        let Some(&tag) = DSML_CLOSING_WRAPPERS.iter().find(|&&t| trimmed.starts_with(t)) else {
            return s;
        };
        let rest = &trimmed[tag.len()..];
        s = if let Some(r) = rest.strip_prefix("\r\n") {
            r
        } else if let Some(r) = rest.strip_prefix('\n') {
            r
        } else {
            rest
        };
    }
}

/// Finds the closing ``` fence offset (exclusive) for a buffered ` ```json ` block.
/// Ignores backticks inside JSON string literals and tracks `{}` / `[]` depth so
/// real JSON tool calls containing code snippets are never split prematurely.
fn find_closed_json_fence(buf: &str) -> Option<usize> {
    let rest = buf.strip_prefix("```json")?;
    let bytes = rest.as_bytes();
    let mut in_str = false;
    let mut escaped = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"```") {
            let balanced = brace_depth == 0 && bracket_depth == 0;
            let line_closed = i > 0
                && bytes[i - 1] == b'\n'
                && (bytes[i + 3..].starts_with(b"\n") || bytes[i + 3..].starts_with(b"\r\n"));
            if balanced || line_closed {
                return Some("```json".len() + i + 3);
            }
        }
        match b {
            b'"' => in_str = true,
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    None
}

fn triggers(watch_json: bool) -> &'static [&'static str] {
    if watch_json {
        TRIGGERS_WITH_JSON
    } else {
        TRIGGERS_BASE
    }
}

fn find_earliest_trigger_in(s: &str, trigs: &[&str]) -> Option<usize> {
    trigs.iter().filter_map(|t| s.find(t)).min()
}

fn find_earliest_trigger(s: &str, watch_json: bool) -> Option<usize> {
    find_earliest_trigger_in(s, triggers(watch_json))
}

/// Returns the length (in bytes) of the longest non-empty suffix of `s` that is a strict prefix
/// of any tool trigger string, guaranteed to land on a valid UTF-8 char boundary.
fn longest_trigger_suffix_in(s: &str, trigs: &[&str]) -> usize {
    let mut best = 0usize;
    let sb = s.as_bytes();
    for trig in trigs {
        let tb = trig.as_bytes();
        let max_k = sb.len().min(tb.len().saturating_sub(1));
        for k in (best + 1..=max_k).rev() {
            let start = sb.len() - k;
            if s.is_char_boundary(start) && &sb[start..] == &tb[..k] {
                best = k;
                break;
            }
        }
    }
    best
}

fn longest_trigger_suffix(s: &str, watch_json: bool) -> usize {
    longest_trigger_suffix_in(s, triggers(watch_json))
}

/// Scrub a reasoning-region residue: remove complete tool-markup blocks, then drop any
/// trailing partial trigger fragment so raw/partial markup never leaks.
fn scrub_reasoning_tail(s: &str) -> String {
    let mut out = crate::strip_dsml_tool_blocks(s);
    let keep = longest_trigger_suffix_in(&out, TRIGGERS_REASONING);
    if keep > 0 {
        let cut = out.len().saturating_sub(keep);
        if out.is_char_boundary(cut) {
            out.truncate(cut);
        }
    }
    out
}

/// End offset (exclusive) of the first complete tool-markup block in the reasoning buffer,
/// or `None` while the block is still incomplete (keep buffering; never parse in think).
fn reasoning_block_end(buf: &str) -> Option<usize> {
    if buf.starts_with("```json") {
        return find_closed_json_fence(buf);
    }
    if buf.starts_with("{\"tool_calls\"") || buf.starts_with("{ \"tool_calls\"") {
        return find_top_level_json_objects(buf)
            .first()
            .and_then(|&(s, e)| if s == 0 { Some(e) } else { None });
    }
    // Legacy begin/end tokens: end marker may close the block without a DSML opener.
    let mut best: Option<usize> = None;
    for tag in REASONING_EXTRA_CLOSES {
        if let Some(rel) = buf.find(tag) {
            if best.map_or(true, |b| rel < b) {
                best = Some(rel + tag.len());
            }
        }
    }
    let opener = find_earliest_trigger_in(buf, TRIGGERS_REASONING)?;
    for tag in DSML_CLOSING_WRAPPERS.iter().chain(DSML_INVOKE_CLOSES.iter()).chain(REASONING_EXTRA_CLOSES.iter()) {
        if let Some(rel) = buf[opener..].find(tag) {
            let p = opener + rel;
            if best.map_or(true, |b| p < b) {
                best = Some(p + tag.len());
            }
        }
    }
    best
}

/// Upper bounds preventing malformed or looping tool markup from holding an SSE stream silent indefinitely.
const MAX_TOOL_HEADER_BUFFER_BYTES: usize = 16 * 1024;
const MAX_TOOL_BLOCK_BUFFER_BYTES: usize = 256 * 1024;
/// Longest closing tag byte length across `</tool_call>` and `DSML_INVOKE_CLOSES` (used for O(N) scan cursor).
const MAX_CLOSE_TAG_BYTES: usize = 48;

pub struct StreamToolParser {
    watch_json: bool,
    suppress_mode: bool,
    valid_names: Vec<String>,
    buffering_tools: bool,
    eat_one_leading_nl: bool,
    pending: String,
    tool_buf: String,
    /// O(N) watermark tracking the furthest byte offset already scanned for closing tool tags.
    scan_pos: usize,
    /// Tracks whether we already checked the first `>` after `invoke` for self-closing `/>`.
    self_close_checked: bool,
    /// Set while the buffered markup came from the reasoning (think) region: the buffer is
    /// strip-only there (never parsed into tool calls). Defensive reset before answer mode.
    reasoning_buffering: bool,
    pub next_call_idx: usize,
}

impl StreamToolParser {
    pub fn new(watch_json: bool, valid_names: Vec<String>) -> Self {
        Self {
            watch_json,
            suppress_mode: false,
            valid_names,
            buffering_tools: false,
            eat_one_leading_nl: false,
            pending: String::new(),
            tool_buf: String::new(),
            scan_pos: 0,
            self_close_checked: false,
            reasoning_buffering: false,
            next_call_idx: 0,
        }
    }

    /// Suppress-only mode for requests with NO declared tools (or `tool_choice: "none"`):
    /// streams prose and normal ```json fences with zero delay while silently stripping
    /// any hallucinated `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<tool_call>` markup.
    pub fn new_suppress() -> Self {
        Self {
            watch_json: false,
            suppress_mode: true,
            valid_names: Vec::new(),
            buffering_tools: false,
            eat_one_leading_nl: false,
            pending: String::new(),
            tool_buf: String::new(),
            scan_pos: 0,
            self_close_checked: false,
            reasoning_buffering: false,
            next_call_idx: 0,
        }
    }

    fn drain_complete_xml_calls(
        &mut self,
        emit_text: &mut String,
        emit_calls: &mut Vec<ParsedToolCall>,
        watch_json: bool,
    ) {
        loop {
            // O(N) scan window start: advance past already-scanned prefix while retaining enough
            // overlap (`MAX_CLOSE_TAG_BYTES`) to catch any closing tag split across chunks.
            let mut win_start = self.scan_pos.saturating_sub(MAX_CLOSE_TAG_BYTES).min(self.tool_buf.len());
            while win_start > 0 && !self.tool_buf.is_char_boundary(win_start) {
                win_start -= 1;
            }
            let scan_slice = &self.tool_buf[win_start..];

            // 1. Complete `<tool_call>...</tool_call>` block
            if let Some(rel) = scan_slice.find("</tool_call>") {
                let close_rel = win_start + rel;
                if self.tool_buf[..close_rel].contains("<tool_call>") {
                    let seg_end = close_rel + "</tool_call>".len();
                    let seg = self.tool_buf[..seg_end].to_string();
                    if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                        if !parsed.calls.is_empty() {
                            if let Some(res) = parsed.residual_content {
                                emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                            }
                            if !self.suppress_mode {
                                emit_calls.extend(parsed.calls);
                            }
                            self.tool_buf.drain(..seg_end);
                            self.scan_pos = 0;
                            self.self_close_checked = false;
                            continue;
                        }
                    }
                    if self.suppress_mode {
                        if let Some(tc_pos) = seg.find("<tool_call>") {
                            emit_text.push_str(&seg[..tc_pos]);
                        }
                        self.tool_buf.drain(..seg_end);
                        self.scan_pos = 0;
                        self.self_close_checked = false;
                        continue;
                    }
                }
            }
            // 2. Complete DSML `<...invoke/call/function ...>...</...invoke/call/function>` block
            let dsml_close = DSML_INVOKE_CLOSES
                .iter()
                .filter_map(|t| scan_slice.find(t).map(|p| (win_start + p, t.len())))
                .min_by_key(|&(p, _)| p);
            if let Some((close_rel, clen)) = dsml_close {
                let prefix = &self.tool_buf[..close_rel];
                if prefix.contains("invoke") || prefix.contains("call") || prefix.contains("function") {
                    let seg_end = close_rel + clen;
                    let seg = self.tool_buf[..seg_end].to_string();
                    if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                        if !parsed.calls.is_empty() {
                            if let Some(res) = parsed.residual_content {
                                emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                            }
                            if !self.suppress_mode {
                                emit_calls.extend(parsed.calls);
                            }
                            self.tool_buf.drain(..seg_end);
                            self.scan_pos = 0;
                            self.self_close_checked = false;
                            continue;
                        }
                    }
                    // Complete DSML invoke/call/function block rejected (e.g., unknown tool name or malformed args):
                    // drop the DSML markup cleanly instead of stalling up to 256 KiB!
                    if let Some(inv_pos) = seg.find("<｜DSML｜")
                        .or_else(|| seg.find("< ｜ DSML ｜"))
                        .or_else(|| seg.find("<|DSML|"))
                        .or_else(|| seg.find("< | DSML |"))
                        .or_else(|| seg.find("<dsml:"))
                    {
                        let pre = strip_leading_dsml_closing_wrappers(&seg[..inv_pos]);
                        if !pre.is_empty() {
                            emit_text.push_str(pre);
                        }
                    }
                    self.tool_buf.drain(..seg_end);
                    self.scan_pos = 0;
                    self.self_close_checked = false;
                    continue;
                }
            }
            // 2b. Self-closing `<｜DSML｜ invoke name="..."/>` without a separate closing tag.
            // Only the first `>` after `invoke` can close the opening tag: once seen without `/>`,
            // mark `self_close_checked = true` so subsequent tokens never rescan the header!
            if !self.self_close_checked {
                if let Some(inv_start) = self.tool_buf.find("invoke") {
                    if let Some(gt_rel) = self.tool_buf[inv_start..].find('>') {
                        let seg_end = inv_start + gt_rel + 1;
                        self.self_close_checked = true;
                        if self.tool_buf[..seg_end].ends_with("/>") {
                            let seg = self.tool_buf[..seg_end].to_string();
                            if seg.contains("name=") {
                                if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                                    if !parsed.calls.is_empty() {
                                        if let Some(res) = parsed.residual_content {
                                            emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                                        }
                                        if !self.suppress_mode {
                                            emit_calls.extend(parsed.calls);
                                        }
                                        self.tool_buf.drain(..seg_end);
                                        self.scan_pos = 0;
                                        self.self_close_checked = false;
                                        continue;
                                    }
                                }
                                // Rejected self-closing invoke (unoffered tool name or suppress mode):
                                // strip the DSML tag cleanly instead of stranding it until finish()!
                                if let Some(inv_pos) = seg.find("<｜DSML｜")
                                    .or_else(|| seg.find("< ｜ DSML ｜"))
                                    .or_else(|| seg.find("<|DSML|"))
                                    .or_else(|| seg.find("< | DSML |"))
                                    .or_else(|| seg.find("<dsml:"))
                                {
                                    let pre = strip_leading_dsml_closing_wrappers(&seg[..inv_pos]);
                                    if !pre.is_empty() {
                                        emit_text.push_str(pre);
                                    }
                                }
                                self.tool_buf.drain(..seg_end);
                                self.scan_pos = 0;
                                self.self_close_checked = false;
                                continue;
                            }
                        }
                    }
                }
            }
            // 3. Stray or post-invoke closing DSML wrapper (`</｜DSML｜ calls>`, `</dsml:function_calls>`, etc.):
            // strip the wrapper (+ optional single newline) and immediately return to 0-delay prose streaming!
            let ws_len = self.tool_buf.len() - self.tool_buf.trim_start().len();
            let after_ws = &self.tool_buf[ws_len..];
            if let Some(&tag) = DSML_CLOSING_WRAPPERS.iter().find(|&&t| after_ws.starts_with(t)) {
                let mut drain_end = ws_len + tag.len();
                if self.tool_buf[drain_end..].starts_with("\r\n") {
                    drain_end += 2;
                    self.eat_one_leading_nl = false;
                } else if self.tool_buf[drain_end..].starts_with('\n') {
                    drain_end += 1;
                    self.eat_one_leading_nl = false;
                } else if drain_end == self.tool_buf.len() {
                    self.eat_one_leading_nl = true;
                } else {
                    self.eat_one_leading_nl = false;
                }
                self.tool_buf.drain(..drain_end);
                self.scan_pos = 0;
                self.self_close_checked = false;
                self.buffering_tools = false;
                if !self.tool_buf.is_empty() {
                    let rest = std::mem::take(&mut self.tool_buf);
                    self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                }
                return;
            }
            // 4. Complete fenced ```json ... ``` or top-level {"tool_calls": ...} block when watching JSON:
            // parse tool calls if valid, otherwise flush non-tool prose immediately and resume 0-delay streaming.
            if watch_json {
                let closed_end = if self.tool_buf.starts_with("```json") {
                    find_closed_json_fence(&self.tool_buf)
                } else if self.tool_buf.starts_with("{\"tool_calls\"")
                    || self.tool_buf.starts_with("{ \"tool_calls\"")
                {
                    find_top_level_json_objects(&self.tool_buf)
                        .first()
                        .and_then(|&(s, e)| if s == 0 { Some(e) } else { None })
                } else {
                    None
                };
                if let Some(seg_end) = closed_end {
                    let seg = self.tool_buf[..seg_end].to_string();
                    if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                        if !parsed.calls.is_empty() {
                            if let Some(res) = parsed.residual_content {
                                emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                            }
                            emit_calls.extend(parsed.calls);
                        } else {
                            emit_text.push_str(strip_leading_dsml_closing_wrappers(&seg));
                        }
                    } else {
                        emit_text.push_str(strip_leading_dsml_closing_wrappers(&seg));
                    }
                    self.tool_buf.drain(..seg_end);
                    self.scan_pos = 0;
                    self.self_close_checked = false;
                    self.buffering_tools = false;
                    if !self.tool_buf.is_empty() {
                        let rest = std::mem::take(&mut self.tool_buf);
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                    }
                    return;
                }
            }
            // 5. Silent-buffer runaway cap: if buffered markup exceeds limits without closing cleanly,
            // release buffered text and return to 0-delay streaming so SSE streams never appear frozen.
            let has_known_open = self.self_close_checked
                || self.tool_buf.contains("invoke")
                || self.tool_buf.contains("call")
                || self.tool_buf.contains("function")
                || self.tool_buf.contains("<tool_call>")
                || self.tool_buf.contains('{');
            let over_header_cap = !has_known_open && self.tool_buf.len() > MAX_TOOL_HEADER_BUFFER_BYTES;
            let over_block_cap = self.tool_buf.len() > MAX_TOOL_BLOCK_BUFFER_BYTES;
            if over_header_cap || over_block_cap {
                let raw = std::mem::take(&mut self.tool_buf);
                if self.suppress_mode {
                    let cleaned = crate::strip_dsml_tool_blocks(&raw);
                    if !cleaned.is_empty() {
                        emit_text.push_str(&cleaned);
                    }
                } else {
                    emit_text.push_str(strip_leading_dsml_closing_wrappers(&raw));
                }
                self.scan_pos = 0;
                self.self_close_checked = false;
                self.buffering_tools = false;
                return;
            }
            self.scan_pos = self.tool_buf.len();
            break;
        }
    }

    fn push_non_buffering(
        &mut self,
        mut delta: &str,
        watch_json: bool,
        emit_text: &mut String,
        emit_calls: &mut Vec<ParsedToolCall>,
    ) {
        if self.eat_one_leading_nl {
            if let Some(r) = delta.strip_prefix("\r\n") {
                delta = r;
                self.eat_one_leading_nl = false;
            } else if let Some(r) = delta.strip_prefix('\n') {
                delta = r;
                self.eat_one_leading_nl = false;
            } else if delta == "\r" {
                return;
            } else {
                self.eat_one_leading_nl = false;
            }
        }
        if delta.is_empty() {
            return;
        }
        self.pending.push_str(delta);
        if let Some(pos) = find_earliest_trigger(&self.pending, watch_json) {
            emit_text.push_str(&self.pending[..pos]);
            self.tool_buf.push_str(&self.pending[pos..]);
            self.pending.clear();
            self.scan_pos = 0;
            self.self_close_checked = false;
            self.buffering_tools = true;
            self.drain_complete_xml_calls(emit_text, emit_calls, watch_json);
        } else {
            let keep = longest_trigger_suffix(&self.pending, watch_json);
            let flush_len = self.pending.len().saturating_sub(keep);
            if flush_len > 0 && self.pending.is_char_boundary(flush_len) {
                emit_text.push_str(&self.pending[..flush_len]);
                self.pending.drain(..flush_len);
            }
        }
    }

    /// Push a chunk of assistant answer text; returns `(safe_prose_to_stream_now, newly_completed_calls)`.
    pub fn push_content(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        if delta.is_empty() {
            return (emit_text, emit_calls);
        }
        if self.reasoning_buffering {
            // Defensive: think-region markup still buffered; scrub before answer mode.
            let flushed = self.flush_reasoning_boundary();
            emit_text.push_str(&flushed);
        }
        if !self.buffering_tools {
            self.push_non_buffering(delta, self.watch_json, &mut emit_text, &mut emit_calls);
        } else {
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_calls(&mut emit_text, &mut emit_calls, self.watch_json);
        }
        (emit_text, emit_calls)
    }

    /// Push a chunk of reasoning text. The think region is strip-only: any tool markup
    /// (DSML / legacy / fenced-JSON examples) is buffered and then discarded verbatim -
    /// reasoning NEVER produces tool calls and raw or partial markup never leaks.
    /// Normal reasoning tokens stream immediately with zero delay.
    pub fn push_reasoning(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_think = String::new();
        if delta.is_empty() {
            return (emit_think, Vec::new());
        }
        if !self.reasoning_buffering {
            self.pending.push_str(delta);
            if let Some(pos) = find_earliest_trigger_in(&self.pending, TRIGGERS_REASONING) {
                emit_think.push_str(&self.pending[..pos]);
                self.tool_buf.push_str(&self.pending[pos..]);
                self.pending.clear();
                self.scan_pos = 0;
                self.self_close_checked = false;
                self.buffering_tools = true;
                self.reasoning_buffering = true;
                self.drain_reasoning_buffer(&mut emit_think);
            } else {
                let keep = longest_trigger_suffix_in(&self.pending, TRIGGERS_REASONING);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 && self.pending.is_char_boundary(flush_len) {
                    emit_think.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                }
            }
        } else {
            self.tool_buf.push_str(delta);
            self.drain_reasoning_buffer(&mut emit_think);
        }
        (emit_think, Vec::new())
    }

    /// Strip-only drain of the reasoning buffer: complete tool-markup blocks are dropped
    /// wholesale (never parsed), plain text before the next trigger is released as think
    /// text, and a trailing partial-trigger fragment stays buffered so no raw markup leaks.
    fn drain_reasoning_buffer(&mut self, emit_think: &mut String) {
        loop {
            let Some(end) = reasoning_block_end(&self.tool_buf) else {
                // No complete block yet: release only text before the (first) trigger and
                // hold everything from the trigger onward — an incomplete block may still
                // complete on a later chunk, and raw/partial markup must never leak.
                match find_earliest_trigger_in(&self.tool_buf, TRIGGERS_REASONING) {
                    Some(pos) => {
                        if pos > 0 {
                            let plain = self.tool_buf[..pos].to_string();
                            emit_think.push_str(&plain);
                            self.tool_buf.drain(..pos);
                        }
                    }
                    None => {
                        // No markup at all: release the whole buffer as think text.
                        let rest = std::mem::take(&mut self.tool_buf);
                        emit_think.push_str(&rest);
                    }
                }
                break;
            };
            self.tool_buf.drain(..end);
            if let Some(pos) = find_earliest_trigger_in(&self.tool_buf, TRIGGERS_REASONING) {
                if pos > 0 {
                    let plain = self.tool_buf[..pos].to_string();
                    emit_think.push_str(&plain);
                    self.tool_buf.drain(..pos);
                }
            }
        }
        if self.tool_buf.len() > MAX_TOOL_BLOCK_BUFFER_BYTES {
            let raw = std::mem::take(&mut self.tool_buf);
            let cleaned = scrub_reasoning_tail(&raw);
            if !cleaned.is_empty() {
                emit_think.push_str(&cleaned);
            }
            self.buffering_tools = false;
            self.reasoning_buffering = false;
            self.scan_pos = 0;
            self.self_close_checked = false;
        }
    }

    /// Flush any buffered reasoning residue at the think/answer boundary: complete blocks
    /// were already dropped during buffering; whatever remains (unclosed markup, partial
    /// trigger fragments) is scrubbed so raw markup never crosses into the answer region.
    pub fn flush_reasoning_boundary(&mut self) -> String {
        self.eat_one_leading_nl = false;
        let mut out = String::new();
        if self.reasoning_buffering {
            if !self.tool_buf.is_empty() {
                let rem = std::mem::take(&mut self.tool_buf);
                let cleaned = scrub_reasoning_tail(&rem);
                if !cleaned.is_empty() {
                    out.push_str(&cleaned);
                }
            }
        } else if self.buffering_tools {
            if !self.tool_buf.is_empty() {
                let rem = std::mem::take(&mut self.tool_buf);
                if self.suppress_mode {
                    let cleaned = crate::strip_dsml_tool_blocks(&rem);
                    if !cleaned.is_empty() {
                        out.push_str(&cleaned);
                    }
                } else {
                    out.push_str(&rem);
                }
            }
        }
        self.buffering_tools = false;
        self.reasoning_buffering = false;
        self.scan_pos = 0;
        self.self_close_checked = false;
        if !self.pending.is_empty() {
            let p = std::mem::take(&mut self.pending);
            let cleaned = scrub_reasoning_tail(&p);
            if !cleaned.is_empty() {
                out.push_str(&cleaned);
            }
        }
        out
    }

    /// Flush everything remaining at EOS: parses trailing complete JSON/XML tool calls or falls
    /// back to prose while scrubbing any truncated/rejected DSML fragments so raw markup never leaks.
    pub fn finish(&mut self) -> (String, Vec<ParsedToolCall>) {
        self.finish_with_length(false)
    }

    pub fn finish_with_length(&mut self, hit_length: bool) -> (String, Vec<ParsedToolCall>) {
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        let reasoning = self.reasoning_buffering;
        self.reasoning_buffering = false;
        self.buffering_tools = false;
        self.eat_one_leading_nl = false;
        if !self.pending.is_empty() {
            let p = std::mem::take(&mut self.pending);
            if reasoning || self.suppress_mode || hit_length || p.contains("DSML") || p.contains("<dsml:") {
                emit_text.push_str(&scrub_reasoning_tail(&p));
            } else {
                emit_text.push_str(&p);
            }
        }
        if !self.tool_buf.is_empty() {
            let rem = std::mem::take(&mut self.tool_buf);
            // Even when hitting max_tokens, parse any complete tool call already closed in tool_buf first!
            // (Never from the reasoning region: think markup is strip-only.)
            if !self.suppress_mode && !reasoning {
                if let Some(parsed) = parse_model_tool_calls(&rem, &self.valid_names) {
                    if !parsed.calls.is_empty() {
                        if let Some(res) = parsed.residual_content {
                            let cleaned = crate::strip_dsml_tool_blocks(&res);
                            if !cleaned.is_empty() {
                                emit_text.push_str(&cleaned);
                            }
                        }
                        emit_calls.extend(parsed.calls);
                        return (emit_text, emit_calls);
                    }
                }
            }
            if reasoning || self.suppress_mode || hit_length {
                let cleaned = if reasoning {
                    scrub_reasoning_tail(&rem)
                } else {
                    crate::strip_dsml_tool_blocks(&rem)
                };
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
            } else if let Some(parsed) = parse_model_tool_calls(&rem, &self.valid_names) {
                if let Some(res) = parsed.residual_content {
                    emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                }
                emit_calls.extend(parsed.calls);
            } else {
                // Not a complete valid tool call (incomplete/rejected DSML tail at EOS, or normal ```json fence).
                // Never leak incomplete/rejected DSML markup into streamed content while keeping normal prose untouched.
                let cleaned = if rem.contains("DSML") || rem.contains("<dsml:") || rem.contains("<tool_call") {
                    crate::strip_dsml_tool_blocks(&rem)
                } else {
                    strip_leading_dsml_closing_wrappers(&rem).to_string()
                };
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
            }
        }
        (emit_text, emit_calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_tool_parser_write_file_with_self_closing_svg_never_truncates_or_leaks() {
        let file_path = "/tmp/part_svg_a.html";
        let svg = "<html><body><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 200\"><defs><linearGradient id=\"g\"><stop offset=\"0\" stop-color=\"red\"/></linearGradient></defs><rect x=\"10\" y=\"10\" width=\"80\" height=\"80\" fill=\"url(#g)\"/><circle cx=\"50\" cy=\"50\" r=\"20\"/><path d=\"M0 0 L10 10\"/></svg></body></html>";
        let msg = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"file_path\" string=\"true\">{file_path}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"content\" string=\"true\">{svg}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n"
        );
        let valid = vec!["write_file".to_string()];

        let mut chunk_sets: Vec<Vec<String>> = Vec::new();
        chunk_sets.push(vec![msg.clone()]);
        chunk_sets.push(msg.chars().map(|c| c.to_string()).collect());
        let mut irregular = Vec::new();
        let chars: Vec<char> = msg.chars().collect();
        let mut i = 0usize;
        let sizes = [3usize, 17, 1, 29, 5, 43, 2, 11];
        let mut si = 0usize;
        while i < chars.len() {
            let e = (i + sizes[si % sizes.len()]).min(chars.len());
            irregular.push(chars[i..e].iter().collect::<String>());
            i = e;
            si += 1;
        }
        chunk_sets.push(irregular);

        for chunks in chunk_sets {
            let mut p = StreamToolParser::new(true, valid.clone());
            let mut prose = String::new();
            let mut calls = Vec::new();
            for ch in &chunks {
                let (t, c) = p.push_content(ch);
                prose.push_str(&t);
                calls.extend(c);
            }
            let (tf, cf) = p.finish();
            prose.push_str(&tf);
            calls.extend(cf);

            assert!(!prose.contains("DSML") && !prose.contains("<rect") && !prose.contains("<circle"), "leaked content: {prose}");
            assert_eq!(calls.len(), 1, "expected exactly 1 tool call");
            assert_eq!(calls[0].name, "write_file");
            let v = crate::parse_json(&calls[0].arguments_json).expect("arguments must be valid JSON");
            assert_eq!(v.get("file_path").and_then(|x| x.as_str()), Some(file_path));
            assert_eq!(v.get("content").and_then(|x| x.as_str()), Some(svg));
        }
    }

    #[test]
    fn test_stream_tool_parser_true_self_closing_invoke_still_works() {
        let mut p = StreamToolParser::new(true, vec!["ping".to_string()]);
        let (t1, c1) = p.push_content("<｜DSML｜ invoke name=\"ping\"/>");
        let (t2, c2) = p.finish();
        assert_eq!(t1.len() + t2.len(), 0);
        let mut calls = c1;
        calls.extend(c2);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
    }

    #[test]
    fn test_stream_tool_parser_truncated_invoke_never_emits_partial_call_or_raw_dsml() {
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let mut prose = String::new();
        let mut calls = Vec::new();
        for piece in [
            "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/a.svg</｜DSML｜ parameter>",
            "<｜DSML｜ parameter name=\"content\" string=\"true\"><svg><rect x=\"1\"",
        ] {
            let (t, c) = p.push_content(piece);
            prose.push_str(&t);
            calls.extend(c);
        }
        let (tf, cf) = p.finish_with_length(true);
        prose.push_str(&tf);
        calls.extend(cf);
        assert!(calls.is_empty(), "truncated invoke must not emit partial tool calls");
        assert!(!prose.contains("DSML") && !prose.contains("parameter"), "truncated DSML leaked: {prose}");
    }

    #[test]
    fn test_stream_tool_parser_spaced_ascii_dsml_and_unoffered_never_leak() {
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, c1) = p.push_content("OK < | DSML | calls>< | DSML | invoke name=\"tool_call\">< | DSML | parameter name=\"x\">1</ | DSML | parameter></ | DSML | invoke></ | DSML | calls> done.");
        let (t2, c2) = p.finish();
        let prose = format!("{t1}{t2}");
        assert!(c1.is_empty() && c2.is_empty());
        assert!(!prose.contains("DSML") && !prose.contains("tool_call"), "spaced DSML leaked: {prose}");
        assert!(prose.contains("OK") && prose.contains("done."));
    }

    #[test]
    fn test_stream_tool_parser_zero_delay_prose() {
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let (t1, c1) = p.push_content("Hello, ");
        assert_eq!(t1, "Hello, ");
        assert!(c1.is_empty());
        let (t2, c2) = p.push_content("the sky is blue today.");
        assert_eq!(t2, "the sky is blue today.");
        assert!(c2.is_empty());
        let (tf, cf) = p.finish();
        assert!(tf.is_empty());
        assert!(cf.is_empty());
    }

    #[test]
    fn test_stream_tool_parser_split_dsml_and_prose() {
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let mut prose = String::new();
        let mut calls = Vec::new();
        for tok in [
            "Let me check. ",
            "<｜DS",
            "ML｜function_calls><｜DSML｜invoke name=\"get_weather\">",
            "<｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜function_calls>",
        ] {
            let (t, c) = p.push_content(tok);
            prose.push_str(&t);
            if !c.is_empty() {
                p.next_call_idx += c.len();
                calls.extend(c);
            }
        }
        let (tf, cf) = p.finish();
        prose.push_str(&tf);
        calls.extend(cf);
        assert_eq!(prose, "Let me check. ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].arguments_json.contains("Tokyo"));
    }

    #[test]
    fn test_stream_tool_parser_non_tool_json_fence_preserved() {
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let mut prose = String::new();
        let mut calls = Vec::new();
        for tok in ["Here is config:\n", "```json\n", "{\"port\": 8080}\n", "```"] {
            let (t, c) = p.push_content(tok);
            prose.push_str(&t);
            calls.extend(c);
        }
        let (tf, cf) = p.finish();
        prose.push_str(&tf);
        calls.extend(cf);
        assert!(calls.is_empty());
        assert_eq!(prose, "Here is config:\n```json\n{\"port\": 8080}\n```");
    }

    #[test]
    fn test_stream_tool_parser_strips_orphan_leading_dsml_closing_wrapper() {
        // Case 1: Stray `</｜DSML｜ calls>\n正文` emitted at start of turn (`next_call_idx == 0`)
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let (t1, c1) = p.push_content("</｜DSML｜ calls>\n正文第一句。");
        assert!(c1.is_empty());
        assert_eq!(t1, "正文第一句。");
        let (t2, c2) = p.push_content("第二句。");
        assert!(c2.is_empty());
        assert_eq!(t2, "第二句。");
        let (tf, cf) = p.finish();
        assert!(tf.is_empty());
        assert!(cf.is_empty());

        // Non-streaming helper also strips orphan closing wrappers while preserving normal prose
        assert_eq!(strip_leading_dsml_closing_wrappers("</｜DSML｜ calls>\n正文"), "正文");
        assert_eq!(strip_leading_dsml_closing_wrappers("</dsml:function_calls>\r\nOK"), "OK");
        assert_eq!(strip_leading_dsml_closing_wrappers("```json\n{\"a\":1}\n```"), "```json\n{\"a\":1}\n```");
    }

    #[test]
    fn test_stream_tool_parser_strips_post_invoke_closing_wrapper_before_prose() {
        // Case 2: `invoke` followed by `</｜DSML｜ calls>\n后续正文` streams `后续正文` immediately with 0 delay
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let mut calls = Vec::new();
        let (t1, c1) = p.push_content(
            "<｜DSML｜ calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter></｜DSML｜invoke>",
        );
        assert!(t1.is_empty());
        p.next_call_idx += c1.len();
        calls.extend(c1);
        assert_eq!(calls.len(), 1);

        let (t2, c2) = p.push_content("</｜DSML｜ calls>\n后续正文");
        assert!(c2.is_empty());
        assert_eq!(t2, "后续正文");
        let (tf, cf) = p.finish();
        assert!(tf.is_empty());
        assert!(cf.is_empty());
    }

    #[test]
    fn test_stream_tool_parser_strips_split_chunk_dsml_closing_wrapper() {
        // Case 3: Cross-chunk split `</｜DSML｜` + ` calls>\n正文` (and even finer splits)
        let mut p = StreamToolParser::new(false, Vec::new());
        let mut out = String::new();
        for tok in ["</｜DS", "ML｜", " calls>", "\n", "正文继续", "输出"] {
            let (t, c) = p.push_content(tok);
            assert!(c.is_empty());
            out.push_str(&t);
        }
        let (tf, cf) = p.finish();
        assert!(cf.is_empty());
        out.push_str(&tf);
        assert_eq!(out, "正文继续输出");
    }

    #[test]
    fn test_stream_tool_parser_non_tool_json_fence_releases_subsequent_stream() {
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let (t1, c1) = p.push_content("Config:\n```json\n{\"port\": 8080}\n```");
        assert!(c1.is_empty());
        assert_eq!(t1, "Config:\n```json\n{\"port\": 8080}\n```");

        // Subsequent prose must stream immediately BEFORE finish()!
        let (t2, c2) = p.push_content("\nNext line streams immediately.");
        assert!(c2.is_empty());
        assert_eq!(t2, "\nNext line streams immediately.");

        let (tf, cf) = p.finish();
        assert!(tf.is_empty());
        assert!(cf.is_empty());
    }

    #[test]
    fn test_stream_tool_parser_real_fenced_json_tool_call_with_nested_backticks() {
        let mut p = StreamToolParser::new(true, vec!["run_snippet".into()]);
        let (t1, c1) = p.push_content(
            "Calling tool:\n```json\n{\"tool_calls\":[{\"name\":\"run_snippet\",\"arguments\":{\"code\":\"```rust\\nfn main() {}\\n```\"}}]}\n```",
        );
        assert_eq!(t1, "Calling tool:\n");
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].name, "run_snippet");
        assert!(c1[0].arguments_json.contains("fn main()"));

        let (t2, c2) = p.push_content("\nDone!");
        assert!(c2.is_empty());
        assert_eq!(t2, "\nDone!");
    }

    #[test]
    fn test_stream_tool_parser_silent_buffer_cap_releases_malformed_markup() {
        let mut p = StreamToolParser::new(true, vec!["run".into()]);
        let big_bad = format!("<｜DSML｜{}", "x".repeat(MAX_TOOL_HEADER_BUFFER_BYTES + 256));
        let (t1, c1) = p.push_content(&big_bad);
        assert!(c1.is_empty());
        assert!(t1.len() > MAX_TOOL_HEADER_BUFFER_BYTES, "oversized malformed tool tag must flush immediately");
        let (t2, c2) = p.push_content(" normal text");
        assert!(c2.is_empty());
        assert_eq!(t2, " normal text");
    }
}


#[cfg(test)]
mod reasoning_gate_tests {
    use super::*;

    const LT: char = '<';

    fn dopen(tag: &str, attrs: &str) -> String {
        format!("{LT}\u{ff5c}DSML\u{ff5c} {tag}{attrs}>")
    }
    fn dclose(tag: &str) -> String {
        format!("{LT}/\u{ff5c}DSML\u{ff5c} {tag}>")
    }

    fn sample_dsml_calls(tool: &str) -> String {
        let mut s = String::new();
        s.push_str(&dopen("calls", ""));
        s.push_str(&dopen("invoke", &format!(" name=\"{tool}\"")));
        s.push_str(&dopen("parameter", " name=\"q\" string=\"true\""));
        s.push_str("hello world");
        s.push_str(&dclose("parameter"));
        s.push_str(&dclose("invoke"));
        s.push_str(&dclose("calls"));
        s
    }

    fn assert_no_markup_leak(s: &str) {
        assert!(!s.contains("DSML"), "DSML markup leaked: {s:?}");
        assert!(!s.contains("invoke"), "invoke markup leaked: {s:?}");
        assert!(!s.contains("tool_calls"), "tool_calls markup leaked: {s:?}");
        assert!(!s.contains("```"), "fence markup leaked: {s:?}");
    }

    fn full_call_block(tool: &str) -> String {
        format!(
            "{}{}{}hello{}{}{}",
            dopen("calls", ""),
            dopen("invoke", &format!(" name=\"{tool}\"")),
            dopen("parameter", " name=\"q\" string=\"true\""),
            dclose("parameter"),
            dclose("invoke"),
            dclose("calls")
        )
    }

    #[test]
    fn think_fenced_dsml_example_yields_zero_calls_and_no_leak() {
        let block = sample_dsml_calls("write_file");
        let text = format!("Let me think about this.\n{block}\nNow continue.");
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, c1) = p.push_reasoning(&text);
        let (t2, c2) = p.push_reasoning("\nmore thinking");
        let t3 = p.flush_reasoning_boundary();
        let (t4, c4) = p.finish_with_length(false);
        assert!(c1.is_empty() && c2.is_empty() && c4.is_empty(), "think must never emit calls");
        let all = format!("{t1}{t2}{t3}{t4}");
        assert_no_markup_leak(&all);
        assert!(all.contains("Let me think about this."), "safe think prefix lost: {all:?}");
        assert!(all.contains("Now continue."), "think text after block lost: {all:?}");
    }

    #[test]
    fn think_bare_invoke_example_yields_zero_calls_and_no_leak() {
        let mut block = String::new();
        block.push_str(&dopen("invoke", " name=\"write_file\""));
        block.push_str(&dopen("parameter", " name=\"path\" string=\"true\""));
        block.push_str("/tmp/x");
        block.push_str(&dclose("parameter"));
        block.push_str(&dclose("invoke"));
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, c1) = p.push_reasoning(&format!("reasoning {block} done"));
        let t2 = p.flush_reasoning_boundary();
        assert!(c1.is_empty(), "bare invoke in think must not emit calls");
        let all = format!("{t1}{t2}");
        assert_no_markup_leak(&all);
        assert!(all.contains("reasoning"), "think prefix lost: {all:?}");
        assert!(all.contains("done"), "think suffix lost: {all:?}");
    }

    #[test]
    fn think_fenced_json_example_yields_zero_calls_and_no_leak() {
        let fence_open = format!("{}json", "```");
        let fence_close = "```";
        let body = format!("{{\"tool_calls\": [{{\"name\": \"write_file\", \"arguments\": {{}}}}]}}");
        let block = format!("{fence_open}\n{body}\n{fence_close}");
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, c1) = p.push_reasoning(&format!("example: {block} end"));
        let t2 = p.flush_reasoning_boundary();
        assert!(c1.is_empty(), "fenced json in think must not emit calls");
        let all = format!("{t1}{t2}");
        assert_no_markup_leak(&all);
        assert!(all.contains("example:"), "think prefix lost: {all:?}");
        assert!(all.contains("end"), "think suffix lost: {all:?}");
    }

    #[test]
    fn think_boundary_flush_of_unclosed_markup_does_not_leak() {
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (_t1, c1) = p.push_reasoning("thinking ");
        let partial = format!("{}{} partial", dopen("calls", ""), dopen("invoke", " name=\"write_file\""));
        let (_t2, c2) = p.push_reasoning(&partial);
        let flushed = p.flush_reasoning_boundary();
        assert!(c1.is_empty() && c2.is_empty());
        assert_no_markup_leak(&flushed);
        // Answer region still works after the boundary flush.
        let (t3, c3) = p.push_content(&full_call_block("write_file"));
        assert_eq!(c3.len(), 1, "answer call after boundary flush must parse");
        assert_eq!(c3[0].name, "write_file");
        assert!(!t3.contains("DSML"));
        let (t4, c4) = p.finish_with_length(false);
        assert!(c4.is_empty());
        assert_no_markup_leak(&format!("{t3}{t4}"));
    }

    #[test]
    fn think_unclosed_markup_at_finish_does_not_leak() {
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let partial = format!("reason {}{} truncated", dopen("calls", ""), dopen("invoke", " name=\"write_file\""));
        let (t1, c1) = p.push_reasoning(&partial);
        let (t2, c2) = p.finish_with_length(false);
        assert!(c1.is_empty() && c2.is_empty());
        assert_no_markup_leak(&format!("{t1}{t2}"));
    }

    #[test]
    fn think_chunked_by_char_no_leak_and_answer_call_still_parses() {
        let block = sample_dsml_calls("write_file");
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let mut leak_free = true;
        for ch in format!("pre {block} post").chars() {
            let (t, c) = p.push_reasoning(&ch.to_string());
            assert!(c.is_empty(), "chunked think must not emit calls");
            if t.contains("DSML") || t.contains("invoke") {
                leak_free = false;
            }
        }
        let flushed = p.flush_reasoning_boundary();
        assert!(leak_free, "chunked think leaked markup");
        assert_no_markup_leak(&flushed);
        let (_, c) = p.push_content(&full_call_block("write_file"));
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].name, "write_file");
    }

    #[test]
    fn think_real_call_after_boundary_flush_parses_normally() {
        let mut p = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, c1) = p.push_reasoning(&format!("I should call a tool like {} but only as an example", sample_dsml_calls("write_file")));
        let t2 = p.flush_reasoning_boundary();
        assert!(c1.is_empty());
        assert_no_markup_leak(&format!("{t1}{t2}"));
        let (_t3, c3) = p.push_content(&full_call_block("write_file"));
        assert_eq!(c3.len(), 1, "real answer call must still parse");
        assert_eq!(c3[0].name, "write_file");
        assert!(c3[0].arguments_json.contains("hello"), "args lost: {}", c3[0].arguments_json);
        let (t4, _) = p.finish_with_length(false);
        assert!(!t4.contains("DSML"));
    }
}
