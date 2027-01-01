//! Incremental Lookahead Streaming Tool-Call Parser (`StreamToolParser`).
//!
//! Eliminates full-response buffering when `tools` are bound:
//! - Normal prose streams with **0-token delay** (preserving native TTFT).
//! - Holds back only the minimal byte tail that could be the start of a tool trigger
//! (`<tool_call>`, `<｜DSML｜`, `<|DSML|`, `<dsml:`, `<｜tool▁calls▁begin｜>`, ```` ```json ````, `{"tool_calls":`).
//! - Switches into local tool-buffer mode ONLY when a real tool tag begins, and emits
//! structured tool calls incrementally as each call completes.

use crate::{
    dsml_block_startable, dsml_name_allowed, dsml_tag_at, find_next_dsml_tag,
    find_top_level_json_objects, parse_json_tool_calls, parse_model_tool_calls,
    parse_model_tool_calls_ex, strip_dsml_tool_blocks_preserve_ws, DsmlScanMode, DsmlScanner,
    DsmlStep, FAIL_MALFORMED_STRUCTURE, LiveToolEvent, ParsedToolCall, ToolParseFailure,
    ToolParseOutcome,
};

const TRIGGERS_BASE: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>",
    "<|tool_calls_begin|>",
    "<|tool_call_begin|>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
    "<function_calls>",
    "<function_calls ",
    "</function_calls>",
    "<invoke ",
    "<invoke>",
    "</invoke>",
];

const TRIGGERS_WITH_JSON: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>",
    "<|tool_calls_begin|>",
    "<|tool_call_begin|>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
    "<function_calls>",
    "<function_calls ",
    "</function_calls>",
    "<invoke ",
    "<invoke>",
    "</invoke>",
    "```json",
    "{\"tool_calls\"",
    "{ \"tool_calls\"",
];

const TRIGGERS_SUPPRESS: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>",
    "<|tool_calls_begin|>",
    "<|tool_call_begin|>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
    "<function_calls>",
    "<function_calls ",
    "</function_calls>",
    "<invoke ",
    "<invoke>",
    "</invoke>",
];

const TRIGGERS_REASONING: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜ DSML ｜",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>",
    "<|tool_calls_begin|>",
    "<|tool_call_begin|>",
    "</｜DSML｜",
    "</|DSML|",
    "</ | DSML |",
    "</ ｜ DSML ｜",
    "</dsml:",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
    "<function_calls>",
    "<function_calls ",
    "</function_calls>",
    "<invoke ",
    "<invoke>",
    "</invoke>",
    "```json",
    "{\"tool_calls\"",
    "{ \"tool_calls\"",
];

const REASONING_CLOSES: &[&str] = &[
    "</tool_call>",
    "</function_calls>",
    "</invoke>",
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜function_calls>",
    "</｜DSML｜ function_calls>",
    "</｜DSML｜ invoke>",
    "</｜DSML｜invoke>",
    "</｜DSML｜ call>",
    "</｜DSML｜call>",
    "</｜DSML｜ function>",
    "</｜DSML｜function>",
    "</|DSML| calls>",
    "</|DSML|calls>",
    "</|DSML|function_calls>",
    "</|DSML| function_calls>",
    "</|DSML| invoke>",
    "</|DSML|invoke>",
    "</|DSML| call>",
    "</|DSML|call>",
    "</|DSML| function>",
    "</|DSML|function>",
    "</ | DSML | calls>",
    "</ | DSML | function_calls>",
    "</ | DSML | invoke>",
    "</ ｜ DSML ｜ calls>",
    "</ ｜ DSML ｜ invoke>",
    "</dsml:function_calls>",
    "</dsml:calls>",
    "</dsml:invoke>",
    "</dsml:call>",
    "</dsml:function>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁end｜>",
    "<|tool_calls_end|>",
    "<|tool_call_end|>",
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

fn triggers_for(watch_json: bool, suppress_mode: bool) -> &'static [&'static str] {
    if suppress_mode {
        TRIGGERS_SUPPRESS
    } else if watch_json {
        TRIGGERS_WITH_JSON
    } else {
        TRIGGERS_BASE
    }
}

fn triggers(watch_json: bool) -> &'static [&'static str] {
    triggers_for(watch_json, false)
}

fn find_earliest_trigger_in(s: &str, trigs: &[&str]) -> Option<usize> {
    trigs.iter().filter_map(|t| s.find(t)).min()
}

fn find_earliest_trigger(s: &str, watch_json: bool) -> Option<usize> {
    find_earliest_trigger_in(s, triggers(watch_json))
}

/// Returns the length (in bytes) of the longest non-empty suffix of `s` that is a strict prefix
/// of any trigger string in `trigs`, guaranteed to land on a valid UTF-8 char boundary.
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

/// Scrubs reasoning residue (`strip_reasoning_tool_blocks_preserve_ws` + strip any trailing
/// partial reasoning trigger so fragments like `<｜DS` never leak at `</think>` or EOS while
/// preserving lone `｜` and boundary whitespace across streaming chunks).
fn scrub_reasoning_tail(s: &str) -> String {
    let cleaned = crate::strip_reasoning_tool_blocks_preserve_ws(s);
    let keep = longest_trigger_suffix_in(&cleaned, TRIGGERS_REASONING);
    let end = cleaned.len().saturating_sub(keep);
    let tail = if end <= cleaned.len() && cleaned.is_char_boundary(end) {
        &cleaned[end..]
    } else {
        ""
    };
    if end < cleaned.len() && cleaned.is_char_boundary(end) && tail != "｜" {
        cleaned[..end].to_string()
    } else {
        cleaned
    }
}

/// Strips a split DSML closing-wrapper fragment (e.g. `/｜DSML｜ calls>`, `｜DSML｜ calls>`,
/// `DSML｜ calls>`, `L｜ calls>`, `calls>`, `function_calls>`) ONLY when it appears at the
/// very start of a post-DSML residual buffer (never scanning prose or eating legitimate `>`
/// in `</svg>`, `</div>`, `Vec<String>`, etc.).
fn strip_leading_dsml_wrapper_fragment(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_start();
        let mut matched_len = 0usize;
        for &w in DSML_CLOSING_WRAPPERS {
            let base = &w[1..]; // drop leading '<'
            for k in (5..=base.len()).rev() {
                let start = base.len() - k;
                if !base.is_char_boundary(start) {
                    continue;
                }
                let frag = &base[start..];
                if trimmed.starts_with(frag) {
                    let after = &trimmed[frag.len()..];
                    if after.is_empty() || after.starts_with('\n') || after.starts_with('\r') {
                        matched_len = frag.len();
                        break;
                    }
                }
            }
            if matched_len > 0 {
                break;
            }
        }
        if matched_len == 0 {
            return s;
        }
        let rest = &trimmed[matched_len..];
        s = rest
            .strip_prefix("\r\n")
            .or_else(|| rest.strip_prefix('\n'))
            .unwrap_or(rest);
    }
}

/// Finds the end offset (exclusive) of a complete strip-only block starting at byte 0 of `s`
/// inside `<think>`. Returns `(end, is_benign_json)` so normal ` ```json ` blocks without
/// `"tool_calls"` are preserved in reasoning while tool-call markup is stripped verbatim.
fn reasoning_block_end(s: &str) -> Option<(usize, bool)> {
    if s.starts_with("```json") {
        let end = find_closed_json_fence(s)?;
        let inner = &s[..end];
        let is_tool_json = inner.contains("\"tool_calls\"");
        return Some((end, !is_tool_json));
    }
    if s.starts_with("{\"tool_calls\"") || s.starts_with("{ \"tool_calls\"") {
        return find_top_level_json_objects(s)
            .first()
            .and_then(|&(st, en)| if st == 0 { Some((en, false)) } else { None });
    }
    // Bare DeepSeek token 128825 (`｜DSML｜`) or lone tool output/sep markers inside `<think>`
    for &tok in &[
        "｜DSML｜",
        "<｜tool▁sep｜>",
        "<｜tool▁outputs▁end｜>",
        "<｜tool▁output▁end｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁end｜>",
        "<|tool_calls_end|>",
        "<|tool_call_end|>",
    ] {
        if s.starts_with(tok) {
            return Some((tok.len(), false));
        }
    }
    if s.starts_with("<｜tool▁outputs▁begin｜>") {
        return s.find("<｜tool▁outputs▁end｜>").map(|p| (p + "<｜tool▁outputs▁end｜>".len(), false));
    }
    if s.starts_with("<｜tool▁output▁begin｜>") {
        return s.find("<｜tool▁output▁end｜>").map(|p| (p + "<｜tool▁output▁end｜>".len(), false));
    }
    // Check self-closing DSML tag at byte 0 (e.g. `<｜DSML｜ invoke name="x"/>`)
    if let Some(t) = dsml_tag_at(s, 0) {
        if t.self_closing || t.is_close {
            return Some((t.header_end, false));
        }
        // Inline mention guard: a tag at byte 0 whose word is not a structural
        // DSML alias must not anchor an unbounded strip block — let `scrub_reasoning_tail`
        // neutralize it boundedly without swallowing subsequent reasoning prose.
        if !matches!(
            t.word.as_str(),
            "function_calls" | "calls" | "tool_calls" | "invoke" | "call" | "function" | "parameter" | "param" | "arg"
        ) {
            return None;
        }
    }
    // Check earliest closing tag by (start_pos, end_pos) comparator (fixed min-by-start!)
    let mut best: Option<(usize, usize)> = None;
    for &tag in REASONING_CLOSES {
        if let Some(p) = s.find(tag) {
            let end = p + tag.len();
            if best.map_or(true, |(bs, _)| p < bs) {
                best = Some((p, end));
            }
        }
    }
    best.map(|(_, end)| (end, false))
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
    reasoning_buffering: bool,
    in_reasoning_region: bool,
    eat_one_leading_nl: bool,
    /// A lone `\r` held while `eat_one_leading_nl` waits for a possible `\n` across chunk boundaries.
    held_leading_cr: bool,
    pending: String,
    tool_buf: String,
    /// O(N) watermark tracking the furthest byte offset already scanned for closing tool tags.
    scan_pos: usize,
    /// O(N) watermark for the DSML block-start gate (see `next_dsml_block_start`).
    dsml_gate: usize,
    /// Active scope-aware DSML block scan (None = no block in progress).
    dsml_scan: Option<DsmlScanner>,
    /// First explicit tool-parse failure (set once; drained by the protocol
    /// layer via `take_parse_error`).
    parse_error: Option<ToolParseFailure>,
    /// Latched after a definitive in-stream DSML structural failure: the turn is
    /// terminal (`tool_parse_error`), so trailing close-wrapper chunks are discarded
    /// rather than streamed out as fragmented prose.
    discard_tail: bool,
    /// Chunk-invariance for reasoning strip blocks: if a stripped block ends exactly
    /// at a chunk boundary, the newline that whole-buffer stripping consumes after
    /// the block arrives in the next chunk and is consumed here instead.
    eat_one_reasoning_nl: bool,
    /// A lone `\r` held while `eat_one_reasoning_nl` waits for a possible `\n`.
    held_reasoning_cr: bool,
    /// Suppress-mode (`!has_tools`) accounting: tracks whether any hallucinated tool block was
    /// stripped, whether any visible non-whitespace answer text was emitted, and whether any
    /// visible prose arrived after the last stripped tool block, holding up to 32 bytes of
    /// leading pure whitespace so `"\n\n<｜DSML｜ calls>..."` never leaks stray `"\n\n"`.
    suppress_stripped_any: bool,
    emitted_visible_content: bool,
    emitted_after_last_strip: bool,
    leading_ws_buf: String,
    last_prose_byte: Option<u8>,
    live_tool_streaming: bool,
    live_tool_events: Vec<LiveToolEvent>,
    pub next_call_idx: usize,
}

impl StreamToolParser {
    pub fn new(watch_json: bool, valid_names: Vec<String>) -> Self {
        Self {
            watch_json,
            suppress_mode: false,
            valid_names,
            buffering_tools: false,
            reasoning_buffering: false,
            in_reasoning_region: false,
            eat_one_leading_nl: false,
            held_leading_cr: false,
            pending: String::new(),
            tool_buf: String::new(),
            scan_pos: 0,
            dsml_gate: 0,
            dsml_scan: None,
            parse_error: None,
            discard_tail: false,
            eat_one_reasoning_nl: false,
            held_reasoning_cr: false,
            suppress_stripped_any: false,
            emitted_visible_content: false,
            emitted_after_last_strip: false,
            leading_ws_buf: String::new(),
            last_prose_byte: None,
            live_tool_streaming: false,
            live_tool_events: Vec::new(),
            next_call_idx: 0,
        }
    }

    /// Opt-in live incremental tool-call streaming mode for SSE endpoints: streams valid DSML
    /// tool-call headers & JSON argument deltas token-by-token via `take_live_tool_events()`.
    pub(crate) fn new_live_streaming(watch_json: bool, valid_names: Vec<String>) -> Self {
        let mut p = Self::new(watch_json, valid_names);
        p.live_tool_streaming = true;
        p
    }

    pub(crate) fn take_live_tool_events(&mut self) -> Vec<LiveToolEvent> {
        std::mem::take(&mut self.live_tool_events)
    }

    /// Suppress-only mode for requests with NO declared tools (or `tool_choice: "none"`):
    /// streams prose and normal ```json fences with zero delay while guaranteeing 100% ZERO
    /// DSML / `<tool_call>` / legacy `<｜tool▁call...｜>` markup ever leaks into prose.
    pub fn new_suppress() -> Self {
        Self {
            watch_json: false,
            suppress_mode: true,
            valid_names: Vec::new(),
            buffering_tools: false,
            reasoning_buffering: false,
            in_reasoning_region: false,
            eat_one_leading_nl: false,
            held_leading_cr: false,
            pending: String::new(),
            tool_buf: String::new(),
            scan_pos: 0,
            dsml_gate: 0,
            dsml_scan: None,
            parse_error: None,
            discard_tail: false,
            eat_one_reasoning_nl: false,
            held_reasoning_cr: false,
            suppress_stripped_any: false,
            emitted_visible_content: false,
            emitted_after_last_strip: false,
            leading_ws_buf: String::new(),
            last_prose_byte: None,
            live_tool_streaming: false,
            live_tool_events: Vec::new(),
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
            // Bare DeepSeek token 128825 (`｜DSML｜` without leading `<`), stray `<｜tool▁sep｜>` /
            // `<｜tool▁output[s]▁end｜>`, or plain-XML `<function_calls>` / `<invoke>` blocks & mentions:
            // unified across BOTH suppress mode AND tools mode so inline plain-XML never leaks (Issue #52).
            if self.dsml_scan.is_none() {
                if let Some(&btag) = [
                    "｜DSML｜",
                    "<｜tool▁sep｜>",
                    "<｜tool▁outputs▁end｜>",
                    "<｜tool▁output▁end｜>",
                    "</function_calls>",
                    "</invoke>",
                ]
                .iter()
                .find(|&&p| self.tool_buf.starts_with(p))
                {
                    self.tool_buf.drain(..btag.len());
                    self.scan_pos = 0;
                    self.dsml_gate = 0;
                    if self.tool_buf.is_empty() {
                        self.buffering_tools = false;
                        break;
                    }
                    let rest = std::mem::take(&mut self.tool_buf);
                    self.buffering_tools = false;
                    self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                    return;
                }
                if let Some((_open_t, close_t)) = [
                    ("<function_calls>", "</function_calls>"),
                    ("<function_calls ", "</function_calls>"),
                    ("<invoke ", "</invoke>"),
                    ("<invoke>", "</invoke>"),
                ]
                .iter()
                .copied()
                .find(|&(o, _)| self.tool_buf.starts_with(o))
                {
                    let Some(gt) = self.tool_buf.find('>') else {
                        self.scan_pos = self.tool_buf.len();
                        break;
                    };
                    let after = &self.tool_buf[gt + 1..];
                    if after.is_empty() {
                        // Wait for at least 1 trailing byte to distinguish backtick-quoted or prose
                        // mentions from a real `<parameter>` / `<invoke>` / `{` XML body.
                        self.scan_pos = self.tool_buf.len();
                        break;
                    }
                    // Inline Markdown backtick-quoted mention (e.g. `` `<invoke name="bash">` ``):
                    // strip ONLY the open tag so prose up to a later `` `</invoke>` `` is never swallowed.
                    if after.starts_with('`') {
                        self.tool_buf.drain(..=gt);
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        let rest = std::mem::take(&mut self.tool_buf);
                        self.buffering_tools = false;
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                        return;
                    }
                    let tr = after.trim_start();
                    if tr.is_empty() {
                        self.scan_pos = self.tool_buf.len();
                        break;
                    }
                    if !tr.starts_with('<') && !tr.starts_with('{') {
                        // Unclosed inline mention followed by plain prose: strip tag-only and resume.
                        self.tool_buf.drain(..=gt);
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        let rest = std::mem::take(&mut self.tool_buf);
                        self.buffering_tools = false;
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                        return;
                    }
                    if let Some(rel) = after.find(close_t) {
                        self.tool_buf.drain(..gt + 1 + rel + close_t.len());
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        if self.tool_buf.is_empty() {
                            self.buffering_tools = false;
                            break;
                        }
                        let rest = std::mem::take(&mut self.tool_buf);
                        self.buffering_tools = false;
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                        return;
                    }
                    self.scan_pos = self.tool_buf.len();
                    break;
                }
            }
            // 0. Suppress-mode 0-leak + 0-prose-swallow guards:
            //    (a) If a lone unclosed DSML tag (e.g. `<｜DSML｜function_calls>` or `<｜DSML｜invoke>`
            //        without `name=` or nested `<｜DSML｜...>` tag) is followed by plain prose, strip
            //        ONLY the DSML tag itself and immediately resume 0-delay prose streaming.
            //    (b) Same for a stray non-startable DSML tag (e.g. `<｜DSML｜parameter ...>` or unknown
            //        `<｜DSML｜...>`) or bare `<tool_call>` / legacy begin tag followed by plain prose.
            if self.suppress_mode && self.dsml_scan.is_none() {
                if let Some(t) = dsml_tag_at(&self.tool_buf, 0) {
                    let is_startable = !t.is_close
                        && !t.self_closing
                        && dsml_block_startable(&self.tool_buf, 0);
                    if !is_startable {
                        // Orphan close, self-closing, or non-startable DSML tag: strip tag immediately.
                        self.tool_buf.drain(..t.header_end);
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        if self.tool_buf.is_empty() {
                            self.buffering_tools = false;
                            break;
                        }
                        if find_earliest_trigger(&self.tool_buf, watch_json).is_none() {
                            let rest = std::mem::take(&mut self.tool_buf);
                            self.buffering_tools = false;
                            self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                            return;
                        }
                        continue;
                    }
                    // Startable DSML tag (`function_calls`/`calls`/`invoke`) without `name=` attribute:
                    // wait briefly to see if a nested `<` or `{` tool body starts; if plain prose follows,
                    // strip ONLY this single DSML tag so ZERO DSML leaks and ZERO prose is swallowed!
                    let hdr = &self.tool_buf[..t.header_end];
                    if !hdr.contains('=') {
                        let after = &self.tool_buf[t.header_end..];
                        let tr = after.trim_start();
                        if tr.len() >= 8 && !tr.starts_with('<') && !tr.starts_with('{') {
                            self.tool_buf.drain(..t.header_end);
                            self.scan_pos = 0;
                            self.dsml_gate = 0;
                            let rest = std::mem::take(&mut self.tool_buf);
                            self.buffering_tools = false;
                            self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                            return;
                        }
                        if tr.is_empty() || (tr.len() < 8 && !tr.starts_with('<') && !tr.starts_with('{')) {
                            // Need a few more bytes to distinguish `<｜DSML｜calls>\n<｜DSML｜invoke...` from prose.
                            self.scan_pos = self.tool_buf.len();
                            break;
                        }
                    }
                } else if self.tool_buf.starts_with("<tool_call>") {
                    let after = &self.tool_buf["<tool_call>".len()..];
                    if !after.contains("</tool_call>") && after.len() >= 16 {
                        let tr = after.trim_start();
                        if !tr.is_empty() && !tr.starts_with('{') && !tr.starts_with('<') {
                            self.tool_buf.drain(.."<tool_call>".len());
                            self.scan_pos = 0;
                            self.dsml_gate = 0;
                            self.buffering_tools = false;
                            let rest = std::mem::take(&mut self.tool_buf);
                            self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                            return;
                        }
                    }
                } else if let Some(&ltag) = [
                    "｜DSML｜",
                    "<｜tool▁calls▁end｜>",
                    "<｜tool▁call▁end｜>",
                    "<｜tool▁outputs▁end｜>",
                    "<｜tool▁output▁end｜>",
                    "<｜tool▁sep｜>",
                    "<|tool_calls_end|>",
                    "<|tool_call_end|>",
                ]
                .iter()
                .find(|&&p| self.tool_buf.starts_with(p))
                {
                    self.tool_buf.drain(..ltag.len());
                    self.scan_pos = 0;
                    self.dsml_gate = 0;
                    if self.tool_buf.is_empty() {
                        self.buffering_tools = false;
                        break;
                    }
                    let rest = std::mem::take(&mut self.tool_buf);
                    self.buffering_tools = false;
                    self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                    return;
                } else if let Some((_open_t, close_t)) = [
                    ("<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>"),
                    ("<｜tool▁output▁begin｜>", "<｜tool▁output▁end｜>"),
                ]
                .iter()
                .copied()
                .find(|&(o, _)| self.tool_buf.starts_with(o))
                {
                    if let Some(rel) = self.tool_buf.find(close_t) {
                        self.tool_buf.drain(..rel + close_t.len());
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        if self.tool_buf.is_empty() {
                            self.buffering_tools = false;
                            break;
                        }
                        let rest = std::mem::take(&mut self.tool_buf);
                        self.buffering_tools = false;
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                        return;
                    }
                    self.scan_pos = self.tool_buf.len();
                    break;
                }
            }
            // Active scope-aware DSML block scan owns the buffer until the block
            // completes (R1/R2/R2a/R2b/R2c/R3 via `DsmlScanner`); literal close
            // tags inside parameter values never truncate the block, and malformed
            // structures fail explicitly instead of leaking or silently degrading.
            if let Some(mut sc) = self.dsml_scan.take() {
                let block_over = self.tool_buf.len() > MAX_TOOL_BLOCK_BUFFER_BYTES;
                let hdr_over = sc
                    .hdr_pending_bytes(self.tool_buf.len())
                    .map_or(false, |b| b > MAX_TOOL_HEADER_BUFFER_BYTES);
                let step = sc.feed_allowed(&self.tool_buf, DsmlScanMode::BufferEnd, &self.valid_names);
                if self.live_tool_streaming && !self.suppress_mode {
                    self.live_tool_events.extend(sc.take_live_events());
                }
                match step {
                    DsmlStep::Failed { failure } => {
                        // Definitive structural damage: drop the whole block (never
                        // leak raw markup) and surface the failure once. A failed turn
                        // is terminal (`tool_parse_error`), so latch `discard_tail` to
                        // drop any split closing-wrapper chunks rather than leaking them.
                        self.tool_buf.clear();
                        if !self.suppress_mode {
                            self.set_parse_error(failure);
                            self.discard_tail = true;
                        }
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        self.buffering_tools = false;
                        return;
                    }
                    DsmlStep::Wait if block_over || hdr_over => {
                        // Cap guard: release the buffered block sanitized so SSE
                        // streams never freeze; surface the failure once.
                        let raw = std::mem::take(&mut self.tool_buf);
                        let cleaned = strip_dsml_tool_blocks_preserve_ws(&raw);
                        if !cleaned.is_empty() {
                            emit_text.push_str(&cleaned);
                        }
                        if !self.suppress_mode {
                            self.set_parse_error(ToolParseFailure::new(
                                FAIL_MALFORMED_STRUCTURE,
                                "DSML block exceeded the silent-buffer cap without closing",
                            ));
                        }
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        self.buffering_tools = false;
                        return;
                    }
                    DsmlStep::Wait => {
                        // The only legal waiting state: a pending R2c candidate or
                        // an unresolved tag header. Wait for the next chunk.
                        self.dsml_scan = Some(sc);
                        break;
                    }
                    DsmlStep::Step { drain_to, calls, block_done } => {
                        if !self.suppress_mode {
                            let allowed: Vec<ParsedToolCall> = calls
                                .into_iter()
                                .filter(|c| dsml_name_allowed(&c.name, &self.valid_names))
                                .collect();
                            if !allowed.is_empty() {
                                emit_calls.extend(allowed);
                            } else if let Some((hs, he)) = sc.hybrid_inner() {
                                // Hybrid JSON body inside a completed calls container:
                                // try it when no structural call survived (mirrors the
                                // one-shot parser's fallback).
                                if hs < he && he <= self.tool_buf.len() {
                                    if let Some(parsed) =
                                        parse_json_tool_calls(&self.tool_buf[hs..he], &self.valid_names)
                                    {
                                        emit_calls.extend(parsed.calls);
                                    }
                                }
                            }
                        }
                        let k = drain_to.min(self.tool_buf.len());
                        self.tool_buf.drain(..k);
                        sc.rebase(k);
                        self.scan_pos = 0;
                        if block_done {
                            self.dsml_scan = None;
                            self.dsml_gate = 0;
                            if self.tool_buf.is_empty() {
                                self.buffering_tools = false;
                                self.eat_one_leading_nl = true;
                                break;
                            }
                            // Residual after the block: if it cannot start a new
                            // block or a JSON fence, flush it as plain prose with
                            // zero delay — mirrors the old path-3 wrapper-release
                            // semantics (including eating one newline directly
                            // after the block close). Otherwise loop on so paths
                            // 3/4/5 and the next block gate get their chance.
                            if find_earliest_trigger(&self.tool_buf, watch_json).is_none()
                                && self.next_dsml_block_start().is_none()
                            {
                                let mut rest = std::mem::take(&mut self.tool_buf);
                                if let Some(r) = rest.strip_prefix("\r\n") {
                                    rest = r.to_string();
                                } else if let Some(r) = rest.strip_prefix('\n') {
                                    rest = r.to_string();
                                }
                                self.buffering_tools = false;
                                self.scan_pos = 0;
                                let rest = strip_leading_dsml_wrapper_fragment(&rest).to_string();
                                self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                                return;
                            }
                            continue;
                        }
                        // Container mid-block (invoke boundary): keep feeding the
                        // same scanner.
                        self.dsml_scan = Some(sc);
                        continue;
                    }
                }
            }
            // O(N) scan window start: advance past already-scanned prefix while retaining enough
            // overlap (`MAX_CLOSE_TAG_BYTES`) to catch any closing tag split across chunks.
            let mut win_start = self.scan_pos.saturating_sub(MAX_CLOSE_TAG_BYTES).min(self.tool_buf.len());
            while win_start > 0 && !self.tool_buf.is_char_boundary(win_start) {
                win_start -= 1;
            }

            // Precompute earliest competing block start positions so closing tags inside
            // DSML parameters or JSON strings never preempt an earlier block in the same chunk.
            let dsml_start = self.next_dsml_block_start();
            let scan_slice = &self.tool_buf[win_start..];
            let json_start = if watch_json {
                ["```json", "{\"tool_calls\"", "{ \"tool_calls\""]
                    .iter()
                    .filter_map(|p| self.tool_buf.find(p))
                    .min()
            } else {
                None
            };
            let tc_start = self.tool_buf.find("<tool_call>");
            const LEGACY_BLOCK_PAIRS: [(&str, &str); 4] = [
                ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
                ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
                ("<|tool_calls_begin|>", "<|tool_calls_end|>"),
                ("<|tool_call_begin|>", "<|tool_call_end|>"),
            ];
            let legacy_start = LEGACY_BLOCK_PAIRS
                .iter()
                .filter_map(|&(open_t, _)| self.tool_buf.find(open_t))
                .min();

            // 1. Complete `<tool_call>...</tool_call>` block (exits buffering immediately so
            //    subsequent prose streams with 0 delay in both tool and suppress/no-tools modes)
            if let Some(rel) = scan_slice.find("</tool_call>") {
                let close_rel = win_start + rel;
                if let Some(tc_pos) = self.tool_buf[..close_rel].find("<tool_call>") {
                    let blocked_by_earlier = dsml_start.map_or(false, |d| d < tc_pos)
                        || json_start.map_or(false, |j| j < tc_pos)
                        || legacy_start.map_or(false, |l| l < tc_pos);
                    if !blocked_by_earlier {
                        let seg_end = close_rel + "</tool_call>".len();
                        let seg = self.tool_buf[..seg_end].to_string();
                        let mut handled = false;
                        if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                            if !parsed.calls.is_empty() {
                                if let Some(res) = parsed.residual_content {
                                    emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                                }
                                if !self.suppress_mode {
                                    emit_calls.extend(parsed.calls);
                                }
                                handled = true;
                            }
                        }
                        if !handled {
                            // Suppress mode or invalid/unoffered `<tool_call>` block: strip the tag
                            // span while preserving any leading prose before `<tool_call>`.
                            if let Some(open_pos) = seg.find("<tool_call>") {
                                emit_text.push_str(&seg[..open_pos]);
                            }
                        }
                        self.tool_buf.drain(..seg_end);
                        self.scan_pos = 0;
                        self.dsml_gate = 0;
                        if self.tool_buf.is_empty() {
                            self.buffering_tools = false;
                            self.eat_one_leading_nl = true;
                            break;
                        }
                        if find_earliest_trigger(&self.tool_buf, watch_json).is_none()
                            && self.next_dsml_block_start().is_none()
                        {
                            let mut rest = std::mem::take(&mut self.tool_buf);
                            if let Some(r) = rest.strip_prefix("\r\n") {
                                rest = r.to_string();
                            } else if let Some(r) = rest.strip_prefix('\n') {
                                rest = r.to_string();
                            }
                            self.buffering_tools = false;
                            self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                            return;
                        }
                        continue;
                    }
                }
            }
            // 1b. Complete legacy DeepSeek `<｜tool▁call[s]▁begin｜>...<｜tool▁call[s]▁end｜>` (and ASCII pipe) blocks
            let legacy_hit = LEGACY_BLOCK_PAIRS
                .iter()
                .filter_map(|&(open_t, close_t)| {
                    let rel = scan_slice.find(close_t)?;
                    let close_rel = win_start + rel;
                    let open_pos = self.tool_buf[..close_rel].find(open_t)?;
                    Some((open_pos, open_t, close_t, close_rel))
                })
                .min_by_key(|&(open_pos, ..)| open_pos);
            if let Some((legacy_pos, open_t, close_t, close_rel)) = legacy_hit {
                let blocked_by_earlier = dsml_start.map_or(false, |d| d < legacy_pos)
                    || json_start.map_or(false, |j| j < legacy_pos)
                    || tc_start.map_or(false, |t| t < legacy_pos);
                if !blocked_by_earlier {
                    let seg_end = close_rel + close_t.len();
                    let seg = self.tool_buf[..seg_end].to_string();
                    let mut handled = false;
                    if !self.suppress_mode {
                        if let Some(parsed) = parse_model_tool_calls(&seg, &self.valid_names) {
                            if !parsed.calls.is_empty() {
                                if let Some(res) = parsed.residual_content {
                                    emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                                }
                                emit_calls.extend(parsed.calls);
                                handled = true;
                            }
                        }
                    }
                    if !handled {
                        if let Some(open_pos) = seg.find(open_t) {
                            emit_text.push_str(&seg[..open_pos]);
                        }
                    }
                    self.tool_buf.drain(..seg_end);
                    self.scan_pos = 0;
                    self.dsml_gate = 0;
                    if self.tool_buf.is_empty() {
                        self.buffering_tools = false;
                        self.eat_one_leading_nl = true;
                        break;
                    }
                    if find_earliest_trigger(&self.tool_buf, watch_json).is_none()
                        && self.next_dsml_block_start().is_none()
                    {
                        let mut rest = std::mem::take(&mut self.tool_buf);
                        if let Some(r) = rest.strip_prefix("\r\n") {
                            rest = r.to_string();
                        } else if let Some(r) = rest.strip_prefix('\n') {
                            rest = r.to_string();
                        }
                        self.buffering_tools = false;
                        self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                        return;
                    }
                    continue;
                }
            }
            // 2. Scope-aware DSML block start gate: activate the incremental
            // scanner at the first startable invoke/calls open tag. Self-closing
            // invokes (PR #25 path 2b) are handled by the scanner itself; the old
            // `self_close_checked` gate is absorbed into the scanner's pending
            // header state. Text before the block streams out immediately.
            if let Some(pos) = dsml_start {
                let blocked_by_earlier = tc_start.map_or(false, |t| t < pos)
                    || legacy_start.map_or(false, |l| l < pos)
                    || json_start.map_or(false, |j| j < pos);
                if !blocked_by_earlier {
                    let pre = strip_leading_dsml_closing_wrappers(&self.tool_buf[..pos]);
                    if !pre.is_empty() {
                        emit_text.push_str(pre);
                    }
                    self.tool_buf.drain(..pos);
                    self.scan_pos = 0;
                    self.dsml_scan = Some(if self.live_tool_streaming && !self.suppress_mode {
                        DsmlScanner::new_live()
                    } else {
                        DsmlScanner::new()
                    });
                    continue;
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
                self.dsml_gate = 0;
                self.buffering_tools = false;
                if !self.tool_buf.is_empty() {
                    let rest = std::mem::take(&mut self.tool_buf);
                    self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                }
                return;
            }
            // 4. Complete fenced ```json ... ``` or top-level {"tool_calls": ...} block when watching JSON:
            // reuse `json_start` (when leftmost) so a JSON block after a drained block never deadlocks
            // behind Path 1/1b, parse tool calls if valid, otherwise flush non-tool prose immediately.
            if watch_json {
                if let Some(jpos) = json_start {
                    let json_is_leftmost = dsml_start.map_or(true, |d| jpos < d)
                        && tc_start.map_or(true, |t| jpos < t)
                        && legacy_start.map_or(true, |l| jpos < l);
                    if json_is_leftmost {
                        let jslice = &self.tool_buf[jpos..];
                        let closed_end = if jslice.starts_with("```json") {
                            find_closed_json_fence(jslice)
                        } else if jslice.starts_with("{\"tool_calls\"")
                            || jslice.starts_with("{ \"tool_calls\"")
                        {
                            find_top_level_json_objects(jslice)
                                .first()
                                .and_then(|&(s, e)| if s == 0 { Some(e) } else { None })
                        } else {
                            None
                        };
                        if let Some(rel_end) = closed_end {
                            if jpos > 0 {
                                let pre = strip_leading_dsml_closing_wrappers(&self.tool_buf[..jpos]);
                                if !pre.is_empty() {
                                    emit_text.push_str(pre);
                                }
                            }
                            let seg_end = jpos + rel_end;
                            let seg = self.tool_buf[jpos..seg_end].to_string();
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
                            self.dsml_gate = 0;
                            self.buffering_tools = false;
                            if !self.tool_buf.is_empty() {
                                let rest = std::mem::take(&mut self.tool_buf);
                                self.push_non_buffering(&rest, watch_json, emit_text, emit_calls);
                            }
                            return;
                        } else {
                            // Early-release ordinary Markdown ```json code blocks so streaming never
                            // freezes for 3-10s waiting for closing ``` when the first >=96 body bytes
                            // contain none of the tool-call schema keys!
                            let early_non_tool_fence = if jslice.starts_with("```json") {
                                if let Some(nl) = jslice.find('\n') {
                                    let body = &jslice[nl + 1..];
                                    body.len() >= 96
                                        && !body.contains("\"tool_calls\"")
                                        && !body.contains("\"name\"")
                                        && !body.contains("\"function\"")
                                        && !body.contains("\"arguments\"")
                                        && !body.contains("\"parameters\"")
                                        && !body.contains("\"calls\"")
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if early_non_tool_fence {
                                let all = std::mem::take(&mut self.tool_buf);
                                emit_text.push_str(strip_leading_dsml_closing_wrappers(&all));
                                self.scan_pos = 0;
                                self.dsml_gate = 0;
                                self.buffering_tools = false;
                                return;
                            }
                            if jpos > 0 {
                                // Unclosed JSON block after leading prose: flush the prefix immediately
                                // and realign the JSON block at offset 0 so buffering stays bounded.
                                let pre = strip_leading_dsml_closing_wrappers(&self.tool_buf[..jpos]);
                                if !pre.is_empty() {
                                    emit_text.push_str(pre);
                                }
                                self.tool_buf.drain(..jpos);
                                self.scan_pos = 0;
                                self.dsml_gate = 0;
                            }
                        }
                    }
                }
            }
            // 5. Silent-buffer runaway cap: if buffered markup exceeds limits without closing cleanly,
            // release buffered text and return to 0-delay streaming so SSE streams never appear frozen.
            let has_known_open = self.tool_buf.contains("invoke")
                || self.tool_buf.contains("call")
                || self.tool_buf.contains("function")
                || self.tool_buf.contains("<tool_call>")
                || self.tool_buf.contains('{');
            let over_header_cap = !has_known_open && self.tool_buf.len() > MAX_TOOL_HEADER_BUFFER_BYTES;
            let over_block_cap = self.tool_buf.len() > MAX_TOOL_BLOCK_BUFFER_BYTES;
            if over_header_cap || over_block_cap {
                let raw = std::mem::take(&mut self.tool_buf);
                // Sanitize instead of releasing raw markup, and surface the
                // failure once (deliberate semantic upgrade over the old
                // release-raw behavior).
                let cleaned = strip_dsml_tool_blocks_preserve_ws(&raw);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
                if !self.suppress_mode
                    && (raw.contains("DSML") || raw.contains("<dsml:") || raw.contains("<tool_call"))
                {
                    self.set_parse_error(ToolParseFailure::new(
                        FAIL_MALFORMED_STRUCTURE,
                        "tool markup exceeded the silent-buffer cap without closing",
                    ));
                }
                self.scan_pos = 0;
                self.dsml_gate = 0;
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
        let held_cr = std::mem::take(&mut self.held_leading_cr);
        if self.eat_one_leading_nl {
            if !held_cr && delta.starts_with("\r\n") {
                delta = &delta[2..];
                self.eat_one_leading_nl = false;
            } else if let Some(r) = delta.strip_prefix('\n') {
                delta = r;
                self.eat_one_leading_nl = false;
            } else if delta == "\r" && !held_cr {
                self.held_leading_cr = true;
                return;
            } else {
                self.eat_one_leading_nl = false;
                if held_cr {
                    emit_text.push('\r');
                }
            }
        } else if held_cr {
            emit_text.push('\r');
        }
        if delta.is_empty() {
            return;
        }
        self.pending.push_str(delta);
        let trigs = triggers_for(watch_json, self.suppress_mode);
        if let Some(pos) = find_earliest_trigger_in(&self.pending, trigs) {
            emit_text.push_str(&self.pending[..pos]);
            self.tool_buf.push_str(&self.pending[pos..]);
            self.pending.clear();
            self.scan_pos = 0;
            self.dsml_gate = 0;
            self.buffering_tools = true;
            if self.suppress_mode {
                self.suppress_stripped_any = true;
                self.emitted_after_last_strip = false;
            }
            if !self.emitted_visible_content && emit_text.trim().is_empty() {
                emit_text.clear();
                self.leading_ws_buf.clear();
            }
            self.drain_complete_xml_calls(emit_text, emit_calls, watch_json);
        } else {
            let keep = longest_trigger_suffix_in(&self.pending, trigs);
            let flush_len = self.pending.len().saturating_sub(keep);
            if flush_len > 0 && self.pending.is_char_boundary(flush_len) {
                let slice = &self.pending[..flush_len];
                if self.suppress_mode && self.suppress_stripped_any && !slice.trim().is_empty() {
                    self.emitted_after_last_strip = true;
                }
                emit_text.push_str(slice);
                if let Some(&b) = slice.as_bytes().last() {
                    self.last_prose_byte = Some(b);
                }
                self.pending.drain(..flush_len);
            }
        }
    }

    /// Push a chunk of assistant answer text; returns `(safe_prose_to_stream_now, newly_completed_calls)`.
    pub fn push_content(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        self.eat_one_reasoning_nl = false;
        self.held_reasoning_cr = false;
        if self.discard_tail {
            return (emit_text, emit_calls);
        }
        if self.reasoning_buffering || self.in_reasoning_region {
            // Defensively clear any leftover reasoning-only state before answer mode begins.
            let _ = self.flush_reasoning_boundary();
        }
        if delta.is_empty() {
            return (emit_text, emit_calls);
        }
        if !self.buffering_tools {
            self.push_non_buffering(delta, self.watch_json, &mut emit_text, &mut emit_calls);
        } else {
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_calls(&mut emit_text, &mut emit_calls, self.watch_json);
        }
        if !self.emitted_visible_content && !emit_text.is_empty() {
            if emit_text.trim().is_empty() && self.leading_ws_buf.len() + emit_text.len() <= 32 {
                self.leading_ws_buf.push_str(&emit_text);
                emit_text.clear();
            } else {
                if !self.leading_ws_buf.is_empty() {
                    let mut pref = std::mem::take(&mut self.leading_ws_buf);
                    pref.push_str(&emit_text);
                    emit_text = pref;
                }
                self.emitted_visible_content = true;
            }
        }
        (emit_text, emit_calls)
    }

    /// Drains complete strip-only blocks from `tool_buf` during `<think>` (never emits calls,
    /// never sets `parse_error`, resets `reasoning_buffering` cleanly with partial-trigger holdback).
    fn drain_reasoning_buffer(&mut self, emit_think: &mut String) {
        loop {
            let Some(trig_pos) = find_earliest_trigger_in(&self.tool_buf, TRIGGERS_REASONING) else {
                // No full trigger left: release safe prefix, hold back any trailing partial trigger
                // in `self.pending`, and exit reasoning_buffering cleanly so a 2nd split block cannot leak!
                let rem = std::mem::take(&mut self.tool_buf);
                let keep = longest_trigger_suffix_in(&rem, TRIGGERS_REASONING);
                let flush_len = rem.len().saturating_sub(keep);
                if flush_len > 0 && rem.is_char_boundary(flush_len) {
                    emit_think.push_str(&rem[..flush_len]);
                }
                if flush_len < rem.len() && rem.is_char_boundary(flush_len) {
                    self.pending.push_str(&rem[flush_len..]);
                }
                self.reasoning_buffering = false;
                self.buffering_tools = false;
                self.scan_pos = 0;
                return;
            };
            if trig_pos > 0 {
                emit_think.push_str(&self.tool_buf[..trig_pos]);
                self.tool_buf.drain(..trig_pos);
                self.scan_pos = 0;
            }
            if let Some((end, is_benign_json)) = reasoning_block_end(&self.tool_buf) {
                if is_benign_json {
                    emit_think.push_str(&self.tool_buf[..end]);
                }
                let mut drain_end = end;
                if !is_benign_json {
                    if self.tool_buf[drain_end..].starts_with("\r\n") {
                        drain_end += 2;
                    } else if self.tool_buf[drain_end..].starts_with('\n') {
                        drain_end += 1;
                    }
                }
                self.tool_buf.drain(..drain_end);
                self.scan_pos = 0;
                // If the block ended exactly at the chunk boundary, the optional
                // newline after it arrives in the next chunk; remember to consume
                // it there so whole-input and chunked-input stripping agree.
                if !is_benign_json && self.tool_buf.is_empty() {
                    self.eat_one_reasoning_nl = true;
                }
                continue;
            }
            if self.tool_buf.len() > MAX_TOOL_BLOCK_BUFFER_BYTES {
                let raw = std::mem::take(&mut self.tool_buf);
                let cleaned = scrub_reasoning_tail(&raw);
                if !cleaned.is_empty() {
                    emit_think.push_str(&cleaned);
                }
                self.reasoning_buffering = false;
                self.buffering_tools = false;
                self.scan_pos = 0;
                return;
            }
            self.scan_pos = self.tool_buf.len();
            break;
        }
    }

    /// Push a chunk of reasoning (`<think>`) text: **strip-only** — tool-call examples inside
    /// reasoning are stripped cleanly and NEVER parsed or emitted as executable tool calls.
    pub fn push_reasoning(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_think = String::new();
        self.in_reasoning_region = true;
        let mut delta = delta;
        if delta.is_empty() {
            return (emit_think, Vec::new());
        }
        let held_cr = std::mem::take(&mut self.held_reasoning_cr);
        if self.eat_one_reasoning_nl {
            if !held_cr && delta.starts_with("\r\n") {
                // `\r\n` arriving intact after the block.
                self.eat_one_reasoning_nl = false;
                delta = &delta[2..];
            } else if delta.starts_with('\n') {
                // `\r\n` split across chunks: the held `\r` + this `\n` is the single
                // newline that whole-buffer stripping consumes after the block.
                self.eat_one_reasoning_nl = false;
                delta = &delta[1..];
            } else if delta == "\r" && !held_cr {
                // Lone `\r` at chunk end: wait one chunk for a possible `\n`.
                self.held_reasoning_cr = true;
                return (emit_think, Vec::new());
            } else {
                // Next chunk is not a newline: nothing to consume; release any held `\r`.
                self.eat_one_reasoning_nl = false;
                if held_cr {
                    emit_think.push('\r');
                }
            }
        } else if held_cr {
            emit_think.push('\r');
        }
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
                self.reasoning_buffering = true;
                self.buffering_tools = true;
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

    /// Flush any buffered reasoning suffix at the `</think>` boundary (strip-only; resets state for answer mode).
    pub fn flush_reasoning_boundary(&mut self) -> String {
        self.eat_one_leading_nl = false;
        self.held_leading_cr = false;
        self.eat_one_reasoning_nl = false;
        self.in_reasoning_region = false;
        let mut out = String::new();
        if std::mem::take(&mut self.held_reasoning_cr) {
            out.push('\r');
        }
        if self.reasoning_buffering || self.buffering_tools {
            self.reasoning_buffering = false;
            self.buffering_tools = false;
            self.scan_pos = 0;
            self.dsml_scan = None;
            self.dsml_gate = 0;
            if !self.tool_buf.is_empty() {
                let rem = std::mem::take(&mut self.tool_buf);
                let cleaned = scrub_reasoning_tail(&rem);
                if !cleaned.is_empty() {
                    out.push_str(&cleaned);
                }
            }
        }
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
        let reasoning = self.reasoning_buffering || self.in_reasoning_region;
        self.reasoning_buffering = false;
        self.in_reasoning_region = false;
        self.buffering_tools = false;
        self.eat_one_reasoning_nl = false;
        self.eat_one_leading_nl = false;
        if reasoning && std::mem::take(&mut self.held_reasoning_cr) {
            emit_text.push('\r');
        }
        if !reasoning && std::mem::take(&mut self.held_leading_cr) {
            emit_text.push('\r');
        }
        if !self.pending.is_empty() {
            let p = std::mem::take(&mut self.pending);
            if reasoning {
                let cleaned = scrub_reasoning_tail(&p);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
            } else if self.suppress_mode || hit_length || p.contains("DSML") || p.contains("<dsml:") {
                let cleaned = crate::strip_dsml_tool_blocks_preserve_ws(&p);
                // Also scrub any trailing partial DSML/tool trigger prefix (e.g. `<｜DS`, `<|tool_`,
                // or under `hit_length` a lone `<` at start-of-string / right after `\n`/`\r`)
                // while preserving legitimate single-char endings like lone Chinese `｜` (3 bytes).
                let keep = longest_trigger_suffix_in(&cleaned, triggers_for(false, self.suppress_mode));
                let tail_start = cleaned.len().saturating_sub(keep);
                let tail = if tail_start <= cleaned.len() && cleaned.is_char_boundary(tail_start) {
                    &cleaned[tail_start..]
                } else {
                    ""
                };
                let prev_b = if tail_start > 0 {
                    Some(cleaned.as_bytes()[tail_start - 1])
                } else {
                    self.last_prose_byte
                };
                let lone_line_start_lt = hit_length
                    && tail == "<"
                    && matches!(prev_b, None | Some(b'\n' | b'\r'));
                let scrub = (keep >= 2 && tail != "｜") || lone_line_start_lt;
                let end = if scrub { tail_start } else { cleaned.len() };
                if end > 0 && cleaned.is_char_boundary(end) {
                    emit_text.push_str(&cleaned[..end]);
                }
            } else {
                emit_text.push_str(&p);
            }
        }
        if !self.tool_buf.is_empty() {
            let mut rem = std::mem::take(&mut self.tool_buf);
            if reasoning {
                let cleaned = scrub_reasoning_tail(&rem);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
            } else {
                // If an active live-streaming DSML invoke was already started, finish it through
                // the live scanner with Eof semantics first so we never duplicate or drop its tail!
                if !self.suppress_mode {
                    if let Some(mut sc) = self.dsml_scan.take() {
                        if sc.is_live_started() {
                            loop {
                                let step = sc.feed_allowed(&rem, DsmlScanMode::Eof, &self.valid_names);
                                self.live_tool_events.extend(sc.take_live_events());
                                match step {
                                    DsmlStep::Step { drain_to, calls, block_done } => {
                                        let allowed: Vec<ParsedToolCall> = calls
                                            .into_iter()
                                            .filter(|c| dsml_name_allowed(&c.name, &self.valid_names))
                                            .collect();
                                        emit_calls.extend(allowed);
                                        let k = drain_to.min(rem.len());
                                        rem.drain(..k);
                                        sc.rebase(k);
                                        if block_done || rem.is_empty() {
                                            break;
                                        }
                                    }
                                    DsmlStep::Failed { failure } => {
                                        if !hit_length {
                                            self.set_parse_error(failure);
                                        }
                                        rem.clear();
                                        break;
                                    }
                                    DsmlStep::Wait => break,
                                }
                            }
                        }
                    }
                }
                if rem.is_empty() {
                    self.dsml_scan = None;
                    self.dsml_gate = 0;
                    self.scan_pos = 0;
                    return (emit_text, emit_calls);
                }
                // Even when hitting max_tokens in answer mode, salvage any complete tool call already closed in tool_buf!
                if !self.suppress_mode {
                    if let Some(parsed) = parse_model_tool_calls(&rem, &self.valid_names) {
                        if !parsed.calls.is_empty() {
                            if let Some(res) = parsed.residual_content {
                                let cleaned = crate::strip_dsml_tool_blocks_preserve_ws(&res);
                                if !cleaned.is_empty() {
                                    emit_text.push_str(&cleaned);
                                }
                            }
                            emit_calls.extend(parsed.calls);
                            if !self.emitted_visible_content && emit_text.trim().is_empty() {
                                emit_text.clear();
                                self.leading_ws_buf.clear();
                            }
                            self.dsml_scan = None;
                            self.dsml_gate = 0;
                            self.scan_pos = 0;
                            return (emit_text, emit_calls);
                        }
                    }
                }
                if self.suppress_mode || hit_length {
                    // Truncation / suppress: strip silently. `hit_length` must NOT
                    // set a parse error (standard length/max_tokens semantics).
                    let cleaned = if hit_length {
                        crate::strip_dsml_tool_blocks_for_hit_length(&rem)
                    } else {
                        crate::strip_dsml_tool_blocks_preserve_ws(&rem)
                    };
                    if !cleaned.is_empty() {
                        emit_text.push_str(&cleaned);
                    }
                } else {
                    // EOS: re-scan the remainder with Eof semantics (R2c candidates
                    // and unclosed invokes resolve at end of text).
                    match parse_model_tool_calls_ex(&rem, &self.valid_names) {
                        ToolParseOutcome::Parsed { output } => {
                            if let Some(res) = output.residual_content {
                                emit_text.push_str(strip_leading_dsml_closing_wrappers(&res));
                            }
                            emit_calls.extend(output.calls);
                        }
                        ToolParseOutcome::Failed { failure } => {
                            // Unclosed / malformed DSML at EOS: strip and surface once.
                            emit_text.push_str(&crate::strip_dsml_tool_blocks_preserve_ws(&rem));
                            self.set_parse_error(failure);
                        }
                        ToolParseOutcome::None => {
                            // Not a complete valid tool call (incomplete/rejected DSML or plain-XML
                            // tail at EOS, or normal ```json fence). Never leak incomplete/rejected
                            // tool markup into streamed content while keeping normal prose.
                            let cleaned = if rem.contains("DSML")
                                || rem.contains("<dsml:")
                                || rem.contains("<tool_call")
                                || rem.contains("<invoke")
                                || rem.contains("<function_calls")
                            {
                                crate::strip_dsml_tool_blocks_preserve_ws(&rem)
                            } else {
                                strip_leading_dsml_closing_wrappers(&rem).to_string()
                            };
                            if !cleaned.is_empty() {
                                emit_text.push_str(&cleaned);
                            }
                        }
                    }
                }
            }
        }
        if self.suppress_mode && !reasoning {
            if !emit_text.trim().is_empty() && self.suppress_stripped_any {
                self.emitted_after_last_strip = true;
            }
            if !self.emitted_visible_content {
                if !emit_text.trim().is_empty() {
                    if !self.leading_ws_buf.is_empty() && !self.suppress_stripped_any {
                        let mut pref = std::mem::take(&mut self.leading_ws_buf);
                        pref.push_str(&emit_text);
                        emit_text = pref;
                    } else {
                        self.leading_ws_buf.clear();
                    }
                    self.emitted_visible_content = true;
                } else if self.suppress_stripped_any {
                    self.leading_ws_buf.clear();
                    emit_text = crate::NO_TOOLS_SUPPRESS_FALLBACK.to_string();
                    self.emitted_visible_content = true;
                } else if !self.leading_ws_buf.is_empty() {
                    let mut pref = std::mem::take(&mut self.leading_ws_buf);
                    pref.push_str(&emit_text);
                    emit_text = pref;
                }
            } else if self.suppress_stripped_any && !self.emitted_after_last_strip {
                if !emit_text.ends_with("\n\n") {
                    emit_text.push_str("\n\n");
                }
                emit_text.push_str(crate::NO_TOOLS_SUPPRESS_FALLBACK);
            }
        }
        if !self.suppress_mode && !reasoning && !self.emitted_visible_content {
            if (hit_length || !emit_calls.is_empty()) && emit_text.trim().is_empty() {
                emit_text.clear();
                self.leading_ws_buf.clear();
            } else if !self.leading_ws_buf.is_empty() {
                let mut pref = std::mem::take(&mut self.leading_ws_buf);
                pref.push_str(&emit_text);
                emit_text = pref;
            }
        }
        self.dsml_scan = None;
        self.dsml_gate = 0;
        self.scan_pos = 0;
        self.discard_tail = false;
        self.eat_one_reasoning_nl = false;
        self.held_reasoning_cr = false;
        (emit_text, emit_calls)
    }

    /// Record the first explicit tool-parse failure (later failures are dropped;
    /// the protocol layer drains this once at the turn terminal).
    fn set_parse_error(&mut self, failure: ToolParseFailure) {
        if self.parse_error.is_none() {
            self.parse_error = Some(failure);
        }
    }

    /// Drain the first explicit tool-parse failure (set once per turn).
    pub(crate) fn take_parse_error(&mut self) -> Option<ToolParseFailure> {
        self.parse_error.take()
    }

    /// Next offset of a startable DSML invoke/calls open tag, or `None`. O(N)
    /// watermark: complete non-startable tags are skipped past; an incomplete
    /// header pins the gate until it resolves; a clean scan advances the gate to
    /// near the buffer end (minus the longest open-prefix length) so prefixes
    /// split across chunks are re-checked.
    fn next_dsml_block_start(&mut self) -> Option<usize> {
        const MAX_DSML_OPEN_PREFIX_BYTES: usize = 14;
        let mut p = self.dsml_gate.min(self.tool_buf.len());
        while p > 0 && !self.tool_buf.is_char_boundary(p) {
            p -= 1;
        }
        loop {
            let (pos, _) = match find_next_dsml_tag(&self.tool_buf, p, false) {
                Some(x) => x,
                None => {
                    let mut g = self.tool_buf.len().saturating_sub(MAX_DSML_OPEN_PREFIX_BYTES - 1);
                    while g > 0 && !self.tool_buf.is_char_boundary(g) {
                        g -= 1;
                    }
                    self.dsml_gate = g;
                    return None;
                }
            };
            match dsml_tag_at(&self.tool_buf, pos) {
                Some(_) if dsml_block_startable(&self.tool_buf, pos) => return Some(pos),
                Some(t) => p = t.header_end,
                None => {
                    self.dsml_gate = pos;
                    return None;
                }
            }
        }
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
    fn test_stream_tool_parser_large_non_tool_json_fence_streams_before_close() {
        let mut p = StreamToolParser::new(true, vec!["get_weather".into()]);
        let mut emitted = String::new();
        let (t0, c0) = p.push_content("Example:\n```json\n");
        emitted.push_str(&t0);
        assert!(c0.is_empty());
        let body = "{\"status\":\"ok\",\"cluster_nodes\":4,\"memory_available_mib\":29000,\"throughput_tps\":402.6,\"cache_hit_pct\":99.4}\n";
        let (t1, c1) = p.push_content(body);
        emitted.push_str(&t1);
        assert!(c1.is_empty());
        assert!(
            emitted.contains("\"memory_available_mib\":29000"),
            "ordinary ```json code blocks must release immediately once >=96 non-tool bytes arrive, without waiting for closing ```"
        );
        let (t2, c2) = p.push_content("```");
        emitted.push_str(&t2);
        assert!(c2.is_empty());
        let (tf, cf) = p.finish();
        emitted.push_str(&tf);
        assert!(cf.is_empty());
        assert_eq!(emitted, format!("Example:\n```json\n{body}```"));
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
        // Deliberate semantic upgrade over the old release-raw behavior: the
        // oversized malformed tag is released SANITIZED (never raw) and surfaces
        // one explicit parse failure; the stream still never freezes.
        assert!(!t1.contains("DSML"), "oversized malformed tag must not leak raw markup: {t1}");
        assert!(p.take_parse_error().is_some(), "cap release must surface a parse failure");
        let (t2, c2) = p.push_content(" normal text");
        assert!(c2.is_empty());
        assert_eq!(t2, " normal text");
    }

    // ---- Scope-aware DSML scanner & reasoning-strip regression tests ----

    /// Build a DSML closing tag without emitting the literal angle-bracket form
    /// in source: `dclose("parameter")` yields `<` + `/｜DSML｜ parameter>`.
    fn dclose(word: &str) -> String {
        format!("<{}｜DSML｜ {}>", "/", word)
    }

    fn run_parser(
        chunks: &[&str],
        valid: &[&str],
        watch_json: bool,
    ) -> (String, Vec<ParsedToolCall>, Option<ToolParseFailure>) {
        let valid: Vec<String> = valid.iter().map(|s| s.to_string()).collect();
        let mut p = StreamToolParser::new(watch_json, valid);
        let mut prose = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let (t, cc) = p.push_content(c);
            prose.push_str(&t);
            calls.extend(cc);
        }
        let (tf, cf) = p.finish();
        prose.push_str(&tf);
        calls.extend(cf);
        let err = p.take_parse_error();
        (prose, calls, err)
    }

    #[test]
    fn test_dsml_literal_close_inside_value_never_truncates() {
        // Balanced DSML example inside a parameter value must survive
        // byte-for-byte; literal close tags never end the block.
        let cp_open = "<｜DSML｜ parameter name=\"n\">";
        let cp_close = dclose("parameter");
        let inv_close = dclose("invoke");
        let val = format!("before {cp_open}e{cp_close} after {inv_close} tail");
        let msg = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">{val}{cp_close}</｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let (prose, calls, err) = run_parser(&[&msg], &["run"], true);
        assert!(err.is_none(), "balanced example must not fail: {err:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "run");
        let v = crate::parse_json(&calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("x").and_then(|x| x.as_str()), Some(val.as_str()));
        assert!(!prose.contains("DSML"));
        // Char-boundary chunk splits must agree (chunk invariance).
        for split in [msg.len() / 3, msg.len() / 2, msg.len() - 1] {
            let mut s = split;
            while !msg.is_char_boundary(s) {
                s += 1;
            }
            let (_, calls2, err2) = run_parser(&[&msg[..s], &msg[s..]], &["run"], true);
            assert!(err2.is_none(), "split at {s}");
            assert_eq!(calls2.len(), 1, "split at {s}");
            let v2 = crate::parse_json(&calls2[0].arguments_json).expect("valid JSON");
            assert_eq!(v2.get("x").and_then(|x| x.as_str()), Some(val.as_str()), "split at {s}");
        }
    }

    #[test]
    fn test_dsml_unclosed_invoke_at_eos_surfaces_error_and_strips() {
        // Missing invoke close at end of text -> explicit failure,
        // sanitized output, no partial call.
        let cp_close = dclose("parameter");
        let msg = format!("<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">v{cp_close}");
        let (prose, calls, err) = run_parser(&[&msg], &["run"], true);
        assert!(calls.is_empty());
        let e = err.expect("unclosed invoke at EOS must surface a parse failure");
        assert_eq!(e.code, crate::FAIL_INVOKE_UNCLOSED);
        assert!(!prose.contains("DSML"));
    }

    #[test]
    fn test_dsml_unpaired_open_param_r2b_rescue() {
        // R2b: an unpaired open-param literal inflates depth and swallows the
        // real close; the end-of-text lookahead channel still finds it.
        let po = "<｜DSML｜ parameter name=\"ghost\">";
        let cp_close = dclose("parameter");
        let msg = format!(
            "<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">lead {po} middle{cp_close}</｜DSML｜ invoke>"
        );
        let (prose, calls, err) = run_parser(&[&msg], &["run"], true);
        assert!(err.is_none(), "R2b must rescue: {err:?}");
        assert_eq!(calls.len(), 1);
        let v = crate::parse_json(&calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("x").and_then(|x| x.as_str()), Some(format!("lead {po} middle").as_str()));
        assert!(!prose.contains("DSML"));
    }

    #[test]
    fn test_dsml_valid_block_then_malformed_body_fails_once() {
        // `{}` tightening: non-empty body with zero parameters fails explicitly;
        // a truly empty body stays a valid zero-argument call.
        let cp_close = dclose("parameter");
        let good = format!("<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">1{cp_close}</｜DSML｜ invoke>");
        let bad = "<｜DSML｜ invoke name=\"run\">oops, no parameters at all</｜DSML｜ invoke>";
        let (prose, calls, err) = run_parser(&[&good, bad], &["run"], true);
        assert_eq!(calls.len(), 1, "the valid block before the malformed one must still emit");
        let e = err.expect("malformed body must surface");
        assert_eq!(e.code, crate::FAIL_BODY_NO_PARAMS);
        assert!(!prose.contains("DSML"));
        let empty = "<｜DSML｜ invoke name=\"ping\"></｜DSML｜ invoke>";
        let (_, calls2, err2) = run_parser(&[empty], &["ping"], true);
        assert!(err2.is_none());
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].arguments_json, "{}");
    }

    #[test]
    fn test_dsml_suppress_and_hit_length_never_surface_parse_error() {
        let cp_close = dclose("parameter");
        let bad = format!("<｜DSML｜ invoke name=\"run\">oops{cp_close}");
        // Suppress mode: malformed hallucinated markup strips silently.
        let mut p = StreamToolParser::new_suppress();
        let (t1, c1) = p.push_content(&bad);
        let (t2, c2) = p.finish();
        assert!(c1.is_empty() && c2.is_empty());
        assert!(p.take_parse_error().is_none(), "suppress must not surface parse errors");
        assert!(!format!("{t1}{t2}").contains("DSML"));
        // hit_length truncation: standard length semantics, no parse error.
        let mut p2 = StreamToolParser::new(true, vec!["run".to_string()]);
        p2.push_content(&bad);
        let (t3, c3) = p2.finish_with_length(true);
        assert!(c3.is_empty());
        assert!(p2.take_parse_error().is_none(), "hit_length must not surface parse errors");
        assert!(!t3.contains("DSML"));
    }

    #[test]
    fn test_dsml_split_close_prefix_streaming_deepseek_v41() {
        // Real DeepSeek-V4.1 BPE token stream emits `"\n</"` as one token and
        // `"｜DSML｜"` as the next token. `structural_lookahead` MUST return NeedMore
        // when the buffer ends at `"\n</"` instead of rejecting the close tag!
        let chunks = [
            "<",
            "｜DSML｜",
            " calls>\n<",
            "｜DSML｜",
            " invoke name=\"write_file\">\n<",
            "｜DSML｜",
            " parameter name=\"content\" string=\"true\">hello world\n</",
            "｜DSML｜",
            " parameter>\n</",
            "｜DSML｜",
            " invoke>\n</",
            "｜DSML｜",
            " calls>",
        ];
        let (prose, calls, err) = run_parser(&chunks, &["write_file"], true);
        assert!(err.is_none(), "split `</` + `｜DSML｜` streaming must succeed: {err:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let v = crate::parse_json(&calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("content").and_then(|x| x.as_str()), Some("hello world\n"));
        assert!(!prose.contains("DSML"));
    }

    #[test]
    fn test_dsml_multibyte_cjk_emoji_boundary_no_panic() {
        // Multi-byte UTF-8 prose right before `<｜DSML｜` must never panic on
        // backward UTF-8 char-boundary scanning in `next_dsml_block_start`.
        let cp_close = dclose("parameter");
        let msg = format!(
            "你好世界🚀测试前缀<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"q\" string=\"true\">中文🚀{cp_close}</｜DSML｜ invoke>结束🎉"
        );
        // Feed 1 char at a time to stress every possible UTF-8 boundary
        let chars: Vec<String> = msg.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(|s| s.as_str()).collect();
        let (prose, calls, err) = run_parser(&refs, &["run"], true);
        assert!(err.is_none(), "multibyte CJK/emoji stream failed: {err:?}");
        assert_eq!(calls.len(), 1);
        let v = crate::parse_json(&calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("q").and_then(|x| x.as_str()), Some("中文🚀"));
        assert_eq!(prose, "你好世界🚀测试前缀结束🎉");
    }

    #[test]
    fn test_dsml_post_block_prose_streams_immediately() {
        // After a completed DSML block, `buffering_tools` must reset to `false`
        // so subsequent prose streams out immediately before `finish()`.
        let cp_close = dclose("parameter");
        let block = format!(
            "<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">1{cp_close}</｜DSML｜ invoke>"
        );
        let mut p = StreamToolParser::new(true, vec!["run".to_string()]);
        let (_t1, c1) = p.push_content(&block);
        assert_eq!(c1.len(), 1);
        let (t2, c2) = p.push_content("\nAll done now!");
        assert!(c2.is_empty());
        assert_eq!(t2, "All done now!", "post-block prose must stream immediately without waiting for finish()");
        let (tf, cf) = p.finish();
        assert!(tf.is_empty() && cf.is_empty());
        assert!(p.take_parse_error().is_none());
    }

    #[test]
    fn test_dsml_unoffered_tool_malformed_block_drops_silently() {
        // Malformed DSML for a tool name that was NOT offered must drop silently
        // without surfacing a 500 `tool_parse_error`.
        let bad = "<｜DSML｜ invoke name=\"hallucinated_tool\">no params here</｜DSML｜ invoke>";
        let (prose, calls, err) = run_parser(&[bad], &["run"], true);
        assert!(calls.is_empty());
        assert!(err.is_none(), "unoffered tool malformed block must drop silently: {err:?}");
        assert!(!prose.contains("DSML"));
    }

    #[test]
    fn test_reasoning_strip_only_split_second_block_benign_json_and_tool_call_tags() {
        // Reasoning (`<think>`) is strictly strip-only:
        // 1. Two separate DSML blocks where the 2nd starts with split `<` + `｜DSML｜` -> zero leak
        // 2. Benign ```json``` block preserved; ```json``` containing `"tool_calls"` stripped
        // 3. `<tool_call>...</tool_call>` and `<｜tool▁calls▁begin｜>...<｜tool▁call▁end｜>` stripped
        // 4. Zero tool calls ever extracted from reasoning
        let mut p = StreamToolParser::new(true, vec!["run".to_string()]);
        let chunks = [
            "Step 1 ",
            "<｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">1</｜DSML｜ parameter></｜DSML｜ invoke>",
            " middle ",
            "<",
            "｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">2</｜DSML｜ parameter></｜DSML｜ invoke>",
            " benign: ```json\n{\"ok\": true}\n``` ",
            " badjson: ```json\n{\"tool_calls\": [{\"name\": \"run\"}]}\n``` ",
            " legacy1: <tool_call>{\"name\":\"run\"}</tool_call> ",
            " legacy2: <｜tool▁calls▁begin｜>foo<｜tool▁call▁end｜> end",
        ];
        let mut out = String::new();
        for c in chunks {
            let (t, rc) = p.push_reasoning(c);
            assert!(rc.is_empty(), "push_reasoning must never emit executable tool calls");
            out.push_str(&t);
        }
        out.push_str(&p.flush_reasoning_boundary());
        let (tf, cf) = p.finish();
        assert!(tf.is_empty() && cf.is_empty(), "reasoning must never produce executable tool calls");
        assert!(p.take_parse_error().is_none(), "reasoning strip-only must never emit tool_parse_error");
        assert!(!out.contains("DSML"), "2nd split DSML block leaked into reasoning: {out}");
        assert!(!out.contains("tool_calls"), "JSON tool_calls leaked into reasoning: {out}");
        assert!(!out.contains("tool_call"), "<tool_call> leaked into reasoning: {out}");
        assert!(!out.contains("tool▁calls▁begin"), "legacy deepseek tag leaked into reasoning: {out}");
        assert!(out.contains("{\"ok\": true}"), "benign ```json block inside reasoning must be preserved: {out}");
        assert!(out.contains("Step 1") && out.contains("middle") && out.contains("end"), "prose lost: {out}");
    }

    #[test]
    fn test_tool_call_xml_and_legacy_post_block_prose_streams_immediately() {
        // 1. Suppress (no-tools) mode: `<tool_call>...</tool_call>` followed by incremental prose
        //    must NEVER freeze prose in `tool_buf` until `finish()`.
        let mut sp = StreamToolParser::new_suppress();
        let (t0, c0) = sp.push_content("<tool_call>{\"name\":\"ping\"}</tool_call>");
        assert!(t0.is_empty() && c0.is_empty());
        let (t1, c1) = sp.push_content("\nTCP uses ");
        let (t2, c2) = sp.push_content("a three-way handshake.");
        assert!(c1.is_empty() && c2.is_empty());
        assert_eq!(t1, "TCP uses ", "post-<tool_call> prose must stream immediately on chunk 1");
        assert_eq!(t2, "a three-way handshake.", "post-<tool_call> prose must stream immediately on chunk 2");
        let (tf, cf) = sp.finish();
        assert!(tf.is_empty() && cf.is_empty());

        // 2. Normal tool mode: valid `<tool_call>` + immediate prose, plus unoffered `<tool_call>` + immediate prose
        let mut p = StreamToolParser::new(true, vec!["ping".to_string()]);
        let (_a0, ca0) = p.push_content("<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>");
        assert_eq!(ca0.len(), 1);
        let (a1, _) = p.push_content("\nDone!");
        assert_eq!(a1, "Done!", "normal-mode prose after <tool_call> must stream immediately");
        let (_b0, cb0) = p.push_content("<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>");
        assert!(cb0.is_empty());
        let (b1, _) = p.push_content("\nStill streaming!");
        assert_eq!(b1, "Still streaming!", "prose after rejected <tool_call> must stream immediately");

        // 3. Legacy `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>` in suppress mode + immediate prose
        let mut sl = StreamToolParser::new_suppress();
        let (l0, lc0) = sl.push_content("<｜tool▁calls▁begin｜>payload<｜tool▁calls▁end｜>");
        assert!(l0.is_empty() && lc0.is_empty());
        let (l1, _) = sl.push_content("\nAfter legacy.");
        assert_eq!(l1, "After legacy.", "prose after legacy tool block must stream immediately");
    }

    #[test]
    fn test_dsml_no_tools_zero_leak_and_zero_prose_swallow() {
        // 1. Backtick/bare DSML mentions without `tools`: 0% DSML leak AND 0% trailing prose loss!
        let mut sp = StreamToolParser::new_suppress();
        let chunks = [
            "Engines scan for `",
            "<tool_call>` or DeepSeek DSML markers like `",
            "<｜DSML｜function_calls>` and `",
            "<｜DSML｜invoke>` in the stream. ",
            "DONE_OK",
        ];
        let mut out = String::new();
        for ch in chunks {
            let (t, c) = sp.push_content(ch);
            assert!(c.is_empty());
            out.push_str(&t);
        }
        let (tf, cf) = sp.finish();
        assert!(cf.is_empty());
        out.push_str(&tf);
        assert!(
            !out.contains("<｜DSML｜") && !out.contains("<|DSML|") && !out.contains("<tool_call>"),
            "DSML tag leaked in suppress mode: {out}"
        );
        assert!(out.contains("DONE_OK"), "trailing prose swallowed: {out}");

        // 2. Truncated partial DSML prefix at EOS/max_tokens (`<｜DS`, `<|tool_`) MUST NEVER leak!
        let mut sp_trunc = StreamToolParser::new_suppress();
        let (t1, _) = sp_trunc.push_content("Final answer is 42.<｜DS");
        let (t2, _) = sp_trunc.finish_with_length(true);
        let full_t = format!("{t1}{t2}");
        assert_eq!(full_t, "Final answer is 42.");

        // 3. Legacy singular `<｜tool▁call▁begin｜>` and ASCII `<|tool_calls_begin|>` MUST NEVER leak!
        let mut sp_leg = StreamToolParser::new_suppress();
        let (a, _) = sp_leg.push_content("Before <｜tool▁call▁begin｜>bash<｜tool▁call▁end｜> middle <|tool_calls_begin|>x<|tool_calls_end|> after.");
        let (b, _) = sp_leg.finish();
        let full_l = format!("{a}{b}");
        assert!(!full_l.contains("tool▁call") && !full_l.contains("tool_calls_begin"), "legacy marker leaked: {full_l}");
        assert!(full_l.contains("Before") && full_l.contains("middle") && full_l.contains("after."));

        // 4. Bare DeepSeek token 128825 (`｜DSML｜`) split across chunks, `<｜tool▁outputs▁begin｜>...`,
        //    and legitimate Chinese lone `｜` at EOS MUST all behave cleanly!
        let mut sp_bare = StreamToolParser::new_suppress();
        let (b1, _) = sp_bare.push_content("Alpha ｜DS");
        let (b2, _) = sp_bare.push_content("ML｜ Beta <｜tool▁outputs▁begin｜>secret<｜tool▁outputs▁end｜> Gamma｜");
        let (b3, _) = sp_bare.finish();
        let full_b = format!("{b1}{b2}{b3}");
        assert!(!full_b.contains("DSML") && !full_b.contains("secret") && !full_b.contains("tool▁outputs"), "bare DSML/output leaked: {full_b}");
        assert!(full_b.contains("Alpha") && full_b.contains("Beta") && full_b.ends_with("Gamma｜"), "prose or lone ｜ corrupted: {full_b}");

        // 5. Plain XML `<invoke name="pwsh">...</invoke>` and `<function_calls>...</function_calls>`
        //    without `tools` MUST be 100% stripped even when streamed char-by-char, while keeping
        //    surrounding prose and `<svg></svg>` / `Vec<String>` intact!
        let pwsh_leak = "我来帮你检查工作区。\n\n<invoke name=\"pwsh\">\n<parameter name=\"command\">Get-ChildItem</parameter>\n</invoke>\n完成 <svg><circle/></svg> Vec<String>";
        let mut sp_xml = StreamToolParser::new_suppress();
        let mut out_xml = String::new();
        for ch in pwsh_leak.chars() {
            let (t, c) = sp_xml.push_content(&ch.to_string());
            assert!(c.is_empty());
            out_xml.push_str(&t);
        }
        let (tf, cf) = sp_xml.finish();
        assert!(cf.is_empty());
        out_xml.push_str(&tf);
        assert!(!out_xml.contains("<invoke") && !out_xml.contains("</invoke>") && !out_xml.contains("Get-ChildItem"), "plain XML invoke leaked: {out_xml:?}");
        assert!(out_xml.contains("我来帮你检查工作区。") && out_xml.contains("完成 <svg><circle/></svg> Vec<String>"), "prose/svg corrupted: {out_xml:?}");

        // 6. Streaming `"\n\n<｜DSML｜ calls>..."` without tools MUST NOT emit stray `"\n\n"`
        //    or empty body — degrades cleanly to `NO_TOOLS_SUPPRESS_FALLBACK` with zero DSML!
        let only_dsml = "\n\n<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut sp_only = StreamToolParser::new_suppress();
        let mut out_only = String::new();
        for ch in only_dsml.chars() {
            let (t, c) = sp_only.push_content(&ch.to_string());
            assert!(c.is_empty());
            out_only.push_str(&t);
        }
        let (tf_o, cf_o) = sp_only.finish();
        assert!(cf_o.is_empty());
        out_only.push_str(&tf_o);
        assert!(!out_only.contains("DSML") && !out_only.contains("pwsh"), "DSML leaked: {out_only:?}");
        assert_eq!(out_only, crate::NO_TOOLS_SUPPRESS_FALLBACK);

        // 7. Short prelude followed by a trailing stripped DSML call (no prose after) MUST append
        //    a clean plain-text explanation instead of stopping abruptly mid-promise, in both
        //    streaming and non-streaming modes!
        let prelude_dsml = "我先查看工作区结构。\n<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut sp_pre = StreamToolParser::new_suppress();
        let mut out_pre = String::new();
        for ch in prelude_dsml.chars() {
            let (t, c) = sp_pre.push_content(&ch.to_string());
            assert!(c.is_empty());
            out_pre.push_str(&t);
        }
        let (tf_p, cf_p) = sp_pre.finish();
        assert!(cf_p.is_empty());
        out_pre.push_str(&tf_p);
        assert!(!out_pre.contains("DSML") && !out_pre.contains("pwsh"), "DSML leaked: {out_pre:?}");
        assert!(out_pre.contains("我先查看工作区结构。") && out_pre.contains(crate::NO_TOOLS_SUPPRESS_FALLBACK), "expected fallback after trailing stripped call: {out_pre:?}");
        let ns_pre = crate::strip_dsml_no_tools_content(prelude_dsml);
        assert!(ns_pre.contains("我先查看工作区结构。") && ns_pre.contains(crate::NO_TOOLS_SUPPRESS_FALLBACK), "non-stream expected fallback: {ns_pre:?}");
    }

    #[test]
    fn test_reasoning_inline_dsml_mentions_do_not_swallow_prose() {
        let dopen_calls = format!("<{}DSML{} calls>", "\u{ff5c}", "\u{ff5c}");
        let text = format!(
            "DSML special tokens: `｜DSML｜` = TOK_DSML. {dopen_calls} maybe tokens. Let's run a script that tokenizes: We need /tokenize via SSH; let's write a helper. Let's test. Closing mention: {}",
            dclose("...")
        );
        let mut p = StreamToolParser::new(true, Vec::new());
        let mut out = String::new();
        let (t, c) = p.push_reasoning(&text);
        out.push_str(&t);
        assert!(c.is_empty());
        out.push_str(&p.flush_reasoning_boundary());
        let (t2, c2) = p.finish();
        out.push_str(&t2);
        assert!(c2.is_empty());
        assert!(p.take_parse_error().is_none(), "reasoning strip-only must never set a parse error");
        assert!(out.contains("Let's run a script that tokenizes:"), "analysis prose lost: {out:?}");
        assert!(out.contains("We need /tokenize via SSH"), "analysis prose lost: {out:?}");
        assert!(out.contains("Let's test."), "tail prose swallowed: {out:?}");
        assert!(!out.contains(" calls>") && !out.contains(" invoke>"), "structural marker leaked: {out:?}");
        // Per-char chunking must produce identical output.
        let mut q = StreamToolParser::new(true, Vec::new());
        let mut out2 = String::new();
        for ch in text.chars() {
            let s = ch.to_string();
            let (t, c) = q.push_reasoning(&s);
            assert!(c.is_empty());
            out2.push_str(&t);
        }
        out2.push_str(&q.flush_reasoning_boundary());
        let (t2, c2) = q.finish();
        out2.push_str(&t2);
        assert!(c2.is_empty());
        assert_eq!(out2, out, "reasoning strip must be chunk-invariant");
        // Non-streaming reasoning path preserves the same analysis prose.
        let nonstream = crate::strip_reasoning_tool_blocks(&text);
        assert!(nonstream.contains("Let's run a script that tokenizes:"), "non-stream analysis prose lost: {nonstream:?}");
        assert!(nonstream.contains("We need /tokenize via SSH"), "non-stream analysis prose lost: {nonstream:?}");
        assert!(nonstream.contains("Let's test."), "non-stream tail prose swallowed: {nonstream:?}");
        assert!(!nonstream.contains(" calls>") && !nonstream.contains(" invoke>"), "non-stream structural marker leaked: {nonstream:?}");
        // Unclosed `<tool_call>` inside reasoning must not leave a stray `>`.
        let tc_reason = crate::strip_reasoning_tool_blocks("Mention <tool_call> in thinking. Keep going.");
        assert!(!tc_reason.contains("<tool_call") && !tc_reason.contains('>'), "stray '>' left: {tc_reason:?}");
        assert!(tc_reason.contains("Keep going."), "reasoning prose swallowed: {tc_reason:?}");
    }

    #[test]
    fn test_failed_body_no_params_split_no_leak_and_svg_generics_intact() {
        let dopen = |w: &str| format!("<{}DSML{} {}>", "\u{ff5c}", "\u{ff5c}", w);
        let msg = format!(
            "Checking.\n{}{}oops{}{}",
            dopen("calls"),
            dopen("invoke name=\"bash\""),
            dclose("invoke"),
            dclose("calls")
        );
        for sz in [1usize, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 17, 23, 31] {
            let mut p = StreamToolParser::new(true, vec!["bash".into()]);
            let mut out = String::new();
            let mut calls = Vec::new();
            let chars: Vec<char> = msg.chars().collect();
            for chunk in chars.chunks(sz) {
                let s: String = chunk.iter().collect();
                let (t, c) = p.push_content(&s);
                out.push_str(&t);
                calls.extend(c);
            }
            let (t, c) = p.finish();
            out.push_str(&t);
            calls.extend(c);
            let err = p.take_parse_error();
            assert!(calls.is_empty(), "sz={sz}: body-no-params must emit no calls");
            assert_eq!(err.map(|e| e.code), Some(crate::FAIL_BODY_NO_PARAMS), "sz={sz}: expected body-no-params failure");
            for frag in ["DSML", "calls>", "invoke>", ">"] {
                assert!(!out.contains(frag), "sz={sz}: leaked wrapper fragment {frag:?} in {out:?}");
            }
            assert_eq!(out.trim_end_matches('\n'), "Checking.", "sz={sz}: prose distorted: {out:?}");
        }
        // Legitimate `>` endings (`</svg>`, `</div>`, `Vec<String>`) must NEVER be truncated!
        for sample in [
            "<svg viewBox=\"0 0 100 100\"><circle r=\"5\"/></svg>",
            "fn f() -> Vec<String>\n<div>ok</div>",
        ] {
            let mut sp = StreamToolParser::new_suppress();
            let mut out = String::new();
            for ch in sample.chars() {
                let (t, _) = sp.push_content(&ch.to_string());
                out.push_str(&t);
            }
            let (tf, _) = sp.finish();
            out.push_str(&tf);
            assert_eq!(out, sample, "legitimate '>' truncated in suppress mode: {out:?}");
        }
    }

    #[test]
    fn test_path1_and_path1b_do_not_preempt_dsml_json_or_xml_in_same_chunk() {
        // 1. Single-chunk DSML invoke whose parameter literally contains `<tool_call>...</tool_call>`.
        let dsml_chunk = "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"content\" string=\"true\">demo <tool_call>x</tool_call></｜DSML｜ parameter></｜DSML｜ invoke>";
        let mut p1 = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t1, mut c1) = p1.push_content(dsml_chunk);
        let (t1f, c1f) = p1.finish();
        c1.extend(c1f);
        let prose1 = format!("{t1}{t1f}");
        assert!(p1.take_parse_error().is_none());
        assert_eq!(c1.len(), 1, "DSML block with literal <tool_call> must not be truncated");
        assert_eq!(c1[0].name, "write_file");
        assert!(c1[0].arguments_json.contains("<tool_call>x</tool_call>"));
        assert!(!prose1.contains("DSML"), "DSML header must not leak as prose: {prose1}");

        // 2. Single-chunk JSON tool call containing literal `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>`.
        let json_chunk = r#"{"tool_calls":[{"name":"write_file","arguments":{"content":"<｜tool▁calls▁begin｜>x<｜tool▁calls▁end｜>"}}]}"#;
        let mut p2 = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t2, mut c2) = p2.push_content(json_chunk);
        let (t2f, c2f) = p2.finish();
        c2.extend(c2f);
        let prose2 = format!("{t2}{t2f}");
        assert_eq!(c2.len(), 1, "JSON call with literal legacy end tag must not be truncated");
        assert_eq!(c2[0].name, "write_file");
        assert!(c2[0].arguments_json.contains("<｜tool▁calls▁end｜>"));
        assert!(!prose2.contains("tool_calls"), "JSON prefix must not leak: {prose2}");

        // 3. Single-chunk XML `<tool_call>` containing literal legacy end tag.
        let xml_chunk = r#"<tool_call>{"name":"write_file","arguments":{"content":"<｜tool▁calls▁begin｜>x<｜tool▁calls▁end｜>"}}</tool_call>"#;
        let mut p3 = StreamToolParser::new(true, vec!["write_file".to_string()]);
        let (t3, mut c3) = p3.push_content(xml_chunk);
        let (t3f, c3f) = p3.finish();
        c3.extend(c3f);
        let prose3 = format!("{t3}{t3f}");
        assert_eq!(c3.len(), 1, "XML tool_call with literal legacy end tag must not be truncated");
        assert_eq!(c3[0].name, "write_file");
        assert!(c3[0].arguments_json.contains("<｜tool▁calls▁end｜>"));
        assert!(!prose3.contains("<tool_call>"));

        // 4. Standalone Path 1 and Path 1b blocks still complete and drain normally.
        let mut p4 = StreamToolParser::new(true, vec!["ping".to_string()]);
        let (t4, mut c4) = p4.push_content("<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>\nOK");
        let (t4f, c4f) = p4.finish();
        c4.extend(c4f);
        assert_eq!(c4.len(), 1);
        assert_eq!(c4[0].name, "ping");
        assert_eq!(format!("{t4}{t4f}"), "OK");

        let mut p5 = StreamToolParser::new_suppress();
        let (t5, c5) = p5.push_content("<｜tool▁calls▁begin｜>legacy<｜tool▁calls▁end｜>\nDone");
        let (t5f, c5f) = p5.finish();
        assert!(c5.is_empty() && c5f.is_empty());
        assert_eq!(format!("{t5}{t5f}"), "Done");
    }

    #[test]
    fn test_json_fence_after_drained_tool_call_never_deadlocks() {
        let input = "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>\n```json\n{\"demo\":1}\n```\n<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>\nHello";
        let mut p = StreamToolParser::new(true, vec!["ping".to_string()]);
        let (t, mut calls) = p.push_content(input);
        let (tf, cf) = p.finish();
        calls.extend(cf);
        let prose = format!("{t}{tf}");
        assert!(p.take_parse_error().is_none());
        assert_eq!(calls.len(), 2, "both ping calls must emit without deadlocking behind json fence");
        assert!(calls.iter().all(|c| c.name == "ping"));
        assert!(prose.contains("```json\n{\"demo\":1}\n```"), "benign json fence must be preserved: {prose:?}");
        assert!(prose.ends_with("Hello"), "trailing prose must stream cleanly: {prose:?}");
        assert!(!prose.contains("<tool_call>"));
    }
    #[test]
    fn test_reasoning_stripped_block_newline_is_chunk_invariant() {
        let dopen = |w: &str| format!("<{}DSML{} {}>", "\u{ff5c}", "\u{ff5c}", w);
        let block = format!(
            "{}{}echo hi{}{}",
            dopen("invoke name=\"bash\""),
            dopen("parameter name=\"command\" string=\"true\">"),
            dclose("parameter"),
            dclose("invoke")
        );
        let run = |chunks: Vec<String>| -> String {
            let mut p = StreamToolParser::new(true, vec!["bash".into()]);
            let mut out = String::new();
            for ch in chunks {
                let (t, c) = p.push_reasoning(&ch);
                assert!(c.is_empty());
                out.push_str(&t);
            }
            out.push_str(&p.flush_reasoning_boundary());
            let (t, c) = p.finish();
            out.push_str(&t);
            assert!(c.is_empty());
            assert!(p.take_parse_error().is_none(), "reasoning strip must not set a parse error");
            out
        };
        for (label, nl) in [("LF", "\n"), ("CRLF", "\r\n")] {
            let text = format!("Before:{nl}{block}{nl}After block.{nl}Tail.{nl}");
            let whole = run(vec![text.clone()]);
            let per_char = run(text.chars().map(|c| c.to_string()).collect());
            let chars: Vec<char> = text.chars().collect();
            let per7 = run(chars.chunks(7).map(|c| c.iter().collect()).collect());
            assert_eq!(per_char, whole, "{label}: per-char output must match whole input: whole={whole:?} per_char={per_char:?}");
            assert_eq!(per7, whole, "{label}: 7-char output must match whole input: whole={whole:?} per7={per7:?}");
            assert_eq!(whole, format!("Before:{nl}After block.{nl}Tail.{nl}"), "{label}: unexpected strip result");
            assert!(!whole.contains("DSML"), "{label}: DSML markup leaked: {whole:?}");
        }
        // A stripped block ending exactly at the think boundary must not make the
        // trailing-newline hold eat the first answer newline.
        let mut p = StreamToolParser::new(true, vec!["bash".into()]);
        let (t0, c0) = p.push_reasoning(&block);
        let t1 = p.flush_reasoning_boundary();
        let (t2, c2) = p.push_content("\nAnswer");
        assert!(c0.is_empty() && c2.is_empty());
        assert!(p.take_parse_error().is_none());
        assert_eq!(format!("{t0}{t1}{t2}"), "\nAnswer", "answer newline must be preserved after think boundary");
    }

    #[test]
    fn test_content_stripped_block_cr_is_chunk_invariant() {
        let block = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>";
        let run = |chunks: &[&str]| -> (String, usize) {
            let mut p = StreamToolParser::new(false, vec!["bash".into()]);
            let mut out = String::new();
            let mut n_calls = 0usize;
            for ch in chunks {
                let (t, c) = p.push_content(ch);
                out.push_str(&t);
                n_calls += c.len();
            }
            let (t, c) = p.finish();
            out.push_str(&t);
            n_calls += c.len();
            (out, n_calls)
        };
        assert_eq!(run(&[block, "\rhello"]), ("\rhello".to_string(), 1));
        assert_eq!(run(&[block, "\r", "hello"]), ("\rhello".to_string(), 1));
        assert_eq!(run(&[block, "\r"]), ("\r".to_string(), 1));
        assert_eq!(run(&[block, "\r\nAfter"]), ("After".to_string(), 1));
        assert_eq!(run(&[block, "\r", "\nAfter"]), ("After".to_string(), 1));
        // Double-CR + LF (`\r\r\n`) must also be chunk-invariant!
        assert_eq!(run(&[block, "\r\r\nAfter"]), ("\r\r\nAfter".to_string(), 1));
        assert_eq!(run(&[block, "\r", "\r\nAfter"]), ("\r\r\nAfter".to_string(), 1));
    }

    #[test]
    fn test_issue_49_and_50_inline_dsml_mentions_stream_nonstream_parity() {
        // Issue #49: tools-enabled inline `<｜DSML｜ invoke name="bash">` mention (with or without
        // a later `<｜DSML｜ parameter ...>` mention) must NOT raise tool_parse_error and must
        // preserve all prose identically in streaming & non-streaming modes!
        for sample in [
            "The opening tag `<｜DSML｜ invoke name=\"bash\">` means X. Follow.",
            "The opening tag `<｜DSML｜ invoke name=\"bash\">` is followed by `<｜DSML｜ parameter name=\"command\">` and a close tag.",
        ] {
            let mut p = StreamToolParser::new(true, vec!["bash".into()]);
            let mut out = String::new();
            let mut calls = Vec::new();
            for ch in sample.chars() {
                let (t, c) = p.push_content(&ch.to_string());
                out.push_str(&t);
                calls.extend(c);
            }
            let (tf, cf) = p.finish();
            out.push_str(&tf);
            calls.extend(cf);
            assert!(calls.is_empty(), "inline mention must emit 0 calls");
            assert!(p.take_parse_error().is_none(), "inline mention must not set parse_error: {sample}");
            let nonstream = crate::strip_dsml_tool_blocks(sample);
            assert_eq!(out, nonstream, "stream/non-stream mismatch for {sample}");
            assert!(!out.contains("DSML"));
        }

        // Issue #50: no-tools inline `<｜DSML｜ parameter name="command">` mention must preserve
        // trailing prose identically in both streaming suppress & non-streaming paths.
        let p_sample = "The opening tag `<｜DSML｜ parameter name=\"command\" string=\"true\">` means X. Follow.";
        let mut sp = StreamToolParser::new_suppress();
        let mut s_out = String::new();
        for ch in p_sample.chars() {
            let (t, c) = sp.push_content(&ch.to_string());
            assert!(c.is_empty());
            s_out.push_str(&t);
        }
        let (tf, cf) = sp.finish();
        assert!(cf.is_empty());
        s_out.push_str(&tf);
        let ns_out = crate::strip_dsml_no_tools_content(p_sample);
        assert_eq!(s_out, "The opening tag `` means X. Follow.");
        assert_eq!(ns_out, s_out, "Issue #50 stream/non-stream parity failed");
    }

    #[test]
    fn test_issue_52_plain_xml_tools_and_no_tools_stream_nonstream_parity() {
        let cases = [
            "LINE1: markers like <invoke name=\"bash\"><parameter name=\"command\">echo hi</parameter></invoke> in the stream.\nLINE2: trailing prose.\nThen DONE_X.",
            "LINE1: markers like <function_calls><invoke name=\"bash\"><parameter name=\"command\">echo hi</parameter></invoke></function_calls> in the stream.\nLINE2: trailing prose.\nThen DONE_X.",
            "LINE1: markers like <invoke name=\"bash\"> in the stream.\nLINE2: trailing prose.\nThen DONE_X.",
            "The opening tag `<invoke name=\"bash\">` introduces a tool call, and it is usually followed by parameter tags and closed with `</invoke>` tag.",
            "The opening tag `<function_calls>` wraps invocations and closes with `</function_calls>` tag.",
        ];
        for sample in cases {
            // 1. Tools-enabled streaming vs non-streaming (0 plain-XML leak, 0 truncation, exact parity).
            let ns_tools = crate::strip_dsml_tool_blocks(sample);
            assert!(!ns_tools.contains("<invoke") && !ns_tools.contains("</invoke>"));
            assert!(!ns_tools.contains("<function_calls") && !ns_tools.contains("</function_calls>"));
            for chunk_sz in [1usize, 3, 7, sample.len()] {
                let mut p = StreamToolParser::new(true, vec!["bash".into()]);
                let mut out = String::new();
                let mut calls = Vec::new();
                let mut i = 0;
                while i < sample.len() {
                    let mut end = (i + chunk_sz).min(sample.len());
                    while end < sample.len() && !sample.is_char_boundary(end) {
                        end += 1;
                    }
                    let (t, c) = p.push_content(&sample[i..end]);
                    out.push_str(&t);
                    calls.extend(c);
                    i = end;
                }
                let (tf, cf) = p.finish();
                out.push_str(&tf);
                calls.extend(cf);
                assert!(calls.is_empty(), "inline plain-XML must emit 0 calls for {sample:?}");
                assert!(p.take_parse_error().is_none(), "inline plain-XML must not raise parse error");
                assert_eq!(out, ns_tools, "Issue #52 tools parity failed (chunk={chunk_sz}) for {sample:?}");
            }

            // 2. No-tools streaming suppress vs non-streaming (exact parity, 0 truncation).
            let ns_notools = crate::strip_dsml_no_tools_content(sample);
            let mut sp = StreamToolParser::new_suppress();
            let mut s_out = String::new();
            for ch in sample.chars() {
                let (t, c) = sp.push_content(&ch.to_string());
                assert!(c.is_empty());
                s_out.push_str(&t);
            }
            let (tf, cf) = sp.finish();
            assert!(cf.is_empty());
            s_out.push_str(&tf);
            assert_eq!(s_out, ns_notools, "Issue #52 no-tools parity failed for {sample:?}");
            assert!(!s_out.contains("<invoke") && !s_out.contains("<function_calls"));
        }
    }

    #[test]
    fn test_issue_53_hit_length_mid_tool_block_parity_and_no_trailing_lt() {
        let trunc_samples = [
            "\n\n",
            "\n\n\n",
            "\n\n\n<",
            "\n\n<｜DS",
            "<｜DSML｜ function_calls>\n<",
            "\n\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"command\" string=\"true\">echo",
        ];
        for sample in trunc_samples {
            let ns = crate::strip_dsml_tool_blocks_for_hit_length(sample);
            assert_eq!(ns, "", "non-stream hit_length must be empty for {sample:?}");
            for chunk_sz in [1usize, 2, sample.len()] {
                let mut p = StreamToolParser::new(true, vec!["bash".into()]);
                let mut out = String::new();
                let mut calls = Vec::new();
                let mut i = 0;
                while i < sample.len() {
                    let mut end = (i + chunk_sz).min(sample.len());
                    while end < sample.len() && !sample.is_char_boundary(end) {
                        end += 1;
                    }
                    let (t, c) = p.push_content(&sample[i..end]);
                    out.push_str(&t);
                    calls.extend(c);
                    i = end;
                }
                let (tf, cf) = p.finish_with_length(true);
                out.push_str(&tf);
                calls.extend(cf);
                assert!(calls.is_empty());
                assert!(p.take_parse_error().is_none(), "hit_length must never set parse_error");
                assert_eq!(out, ns, "Issue #53 stream/non-stream mismatch (chunk={chunk_sz}) for {sample:?}");
            }
        }
        // Legitimate inline math `<` (not line-initial) must NOT be scrubbed!
        assert_eq!(crate::strip_dsml_tool_blocks_for_hit_length("a <"), "a <");
        let mut p_math = StreamToolParser::new(true, vec!["bash".into()]);
        let (t1, _) = p_math.push_content("a <");
        let (t2, _) = p_math.finish_with_length(true);
        assert_eq!(format!("{t1}{t2}"), "a <");
    }

    #[test]
    fn test_live_incremental_dsml_tool_streaming_exact_parity() {
        let payload = concat!(
            "Sure, writing the file now.\n\n",
            "<｜DSML｜function_calls>\n",
            "<｜DSML｜invoke name=\"write_file\">\n",
            "<｜DSML｜parameter name=\"path\" string=\"true\">src/app.rs</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"overwrite\" string=\"false\">true</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"content\" string=\"true\">fn main() {\n",
            "    // 中文注释 & \"quotes\" & literal </｜DSML｜parameter> inside code\n",
            "    println!(\"hello\\nworld\");\n",
            "}\n",
            "</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"empty_note\" string=\"true\"/>\n",
            "</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"bash\">\n",
            "<｜DSML｜parameter name=\"command\" string=\"true\">cargo check</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜function_calls>"
        );
        let valid = vec!["write_file".to_string(), "bash".to_string()];
        let close_invoke_pos = payload.find("</｜DSML｜invoke>").unwrap();

        for chunk_sz in [1usize, 5, 13, 64] {
            let mut p = StreamToolParser::new_live_streaming(true, valid.clone());
            let mut prose = String::new();
            let mut live_before_close = 0usize;
            let mut started_before_close = false;
            let mut cur_name: Option<String> = None;
            let mut cur_args = String::new();
            let mut finished_calls: Vec<(String, String, ParsedToolCall)> = Vec::new();
            let mut fallback_calls = Vec::new();

            let mut i = 0;
            while i < payload.len() {
                let mut end = (i + chunk_sz).min(payload.len());
                while end < payload.len() && !payload.is_char_boundary(end) {
                    end += 1;
                }
                let (t, c) = p.push_content(&payload[i..end]);
                prose.push_str(&t);
                fallback_calls.extend(c);
                for ev in p.take_live_tool_events() {
                    match ev {
                        LiveToolEvent::Start { name } => {
                            assert!(cur_name.is_none());
                            if end <= close_invoke_pos {
                                started_before_close = true;
                            }
                            cur_name = Some(name);
                            cur_args.clear();
                        }
                        LiveToolEvent::ArgsDelta(d) => {
                            if end <= close_invoke_pos {
                                live_before_close += 1;
                            }
                            cur_args.push_str(&d);
                        }
                        LiveToolEvent::End(call) => {
                            let nm = cur_name.take().expect("End without Start");
                            finished_calls.push((nm, std::mem::take(&mut cur_args), call));
                        }
                    }
                }
                i = end;
            }
            let (tf, cf) = p.finish();
            prose.push_str(&tf);
            fallback_calls.extend(cf);
            for ev in p.take_live_tool_events() {
                match ev {
                    LiveToolEvent::Start { name } => {
                        cur_name = Some(name);
                        cur_args.clear();
                    }
                    LiveToolEvent::ArgsDelta(d) => cur_args.push_str(&d),
                    LiveToolEvent::End(call) => {
                        let nm = cur_name.take().expect("End without Start");
                        finished_calls.push((nm, std::mem::take(&mut cur_args), call));
                    }
                }
            }

            assert!(p.take_parse_error().is_none(), "chunk={chunk_sz} unexpected parse error");
            assert!(fallback_calls.is_empty(), "live-streamed calls must not duplicate in fallback_calls");
            assert!(cur_name.is_none(), "unclosed live call");
            assert_eq!(prose, "Sure, writing the file now.\n\n");
            assert!(started_before_close, "chunk={chunk_sz}: Start must fire BEFORE </invoke>");
            assert!(live_before_close >= 4, "chunk={chunk_sz}: ArgsDelta must stream incrementally before </invoke> (got {live_before_close})");
            assert_eq!(finished_calls.len(), 2);

            for (nm, streamed_json, call) in &finished_calls {
                assert_eq!(nm, &call.name);
                assert_eq!(streamed_json, &call.arguments_json, "chunk={chunk_sz}: streamed JSON must match ParsedToolCall byte-for-byte");
                assert!(crate::json::parse_json(streamed_json).is_ok(), "streamed JSON must be valid JSON: {streamed_json}");
            }
        }

        // Invalid tool name, inline prose mention, and suppress mode must NEVER emit live events!
        let guard_cases = [
            ("Use `<｜DSML｜invoke name=\"bash\">` in docs only.", false),
            ("<｜DSML｜function_calls><｜DSML｜invoke name=\"unoffered_tool\"><｜DSML｜parameter name=\"x\" string=\"true\">abc</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>", false),
            ("<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\"><｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>", true),
        ];
        for (sample, suppress) in guard_cases {
            let mut p = if suppress {
                StreamToolParser::new_suppress()
            } else {
                StreamToolParser::new_live_streaming(true, valid.clone())
            };
            let _ = p.push_content(sample);
            let _ = p.finish();
            assert!(p.take_live_tool_events().is_empty(), "must emit 0 live events for {sample:?} (suppress={suppress})");
        }
    }
}
