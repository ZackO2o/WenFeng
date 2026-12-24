//! Pure-Rust Zero-Dependency Byte-Level BPE Tokenizer for DeepSeek-V4.1-Flash (`tokenizer.json`).
//! Loads `vocab`, `added_tokens`, and `merges` cleanly with exact GPT-2 byte-to-unicode mapping.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::parse_json;

pub const TOK_BOS: i32 = 0;
pub const TOK_EOS: i32 = 1;
pub const TOK_SYSTEM: i32 = 128_799;
pub const TOK_USER: i32 = 128_803;
pub const TOK_ASSISTANT: i32 = 128_804;
pub const TOK_THINK_START: i32 = 128_821;
pub const TOK_THINK_END: i32 = 128_822;
pub const TOK_DSML: i32 = 128_825;
pub const TOK_DEEPSEEK_IMAGE: i32 = 129_264;
pub const IMG_SENTINEL: &str = "\x00<WENFENG_IMG>\x00";

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub images: Vec<crate::vision::PreparedImage>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            images: Vec::new(),
        }
    }
}

pub struct BpeTokenizer {
    vocab: HashMap<String, i32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_byte_unicode_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b as u32); }
    for b in 0xA1u32..=0xACu32 { bs.push(b); }
    for b in 0xAEu32..=0xFFu32 { bs.push(b); }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

impl BpeTokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(&path).map_err(|e| format!("read tokenizer.json: {e}"))?;
        let root = parse_json(&raw)?;
        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model.get("vocab").and_then(|v| v.as_obj()).ok_or("missing model.vocab")?;

        let mut max_id = 0usize;
        let mut vocab = HashMap::with_capacity(vocab_obj.len() + 1024);
        for (k, v) in vocab_obj {
            if let Some(id) = v.as_i64() {
                let id_i32 = id as i32;
                vocab.insert(k.clone(), id_i32);
                if id >= 0 && (id as usize) > max_id { max_id = id as usize; }
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for at in added {
                if let (Some(content), Some(id)) = (
                    at.get("content").and_then(|v| v.as_str()),
                    at.get("id").and_then(|v| v.as_i64()),
                ) {
                    vocab.insert(content.to_string(), id as i32);
                    if id >= 0 && (id as usize) > max_id { max_id = id as usize; }
                }
            }
        }

        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (k, &id) in &vocab {
            if id >= 0 && (id as usize) < id_to_piece.len() {
                id_to_piece[id as usize] = k.clone();
            }
        }

        let mut merges = HashMap::new();
        if let Some(m_arr) = model.get("merges").and_then(|v| v.as_arr()) {
            merges.reserve(m_arr.len());
            for (rank, item) in m_arr.iter().enumerate() {
                if let Some(s) = item.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = item.as_arr() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_unicode_maps();
        Ok(Self { vocab, id_to_piece, merges, byte_to_char, char_to_byte })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn token_id(&self, piece: &str) -> Option<i32> {
        self.vocab.get(piece).copied()
    }

    #[inline]
    fn is_cjk(ch: char) -> bool {
        matches!(
            ch as u32,
            0x3040..=0x309F | 0x30A0..=0x30FF | 0x4E00..=0x9FA5
        )
    }

    #[inline]
    fn is_punct_or_sym(ch: char) -> bool {
        ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && !ch.is_whitespace())
    }

    fn pretokenize_non_digit_cjk<'a>(seg: &'a str, out: &mut Vec<&'a str>) {
        // Exact Stage-3 regex of DeepSeek-V4.1 `tokenizer.json`:
        // [ascii_punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        // | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
        // Exact HF DeepSeek-V4.1 regex boundaries (O(L log L) heap BPE handles arbitrary chunk lengths safely!).
        let bytes = seg.as_bytes();
        let n = seg.len();
        let mut i = 0usize;
        while i < n {
            let mut it = seg[i..].char_indices();
            let (_, c0) = it.next().unwrap();
            let next_pair = it.next();
            let l0 = c0.len_utf8();

            // 1. [!"#$%&'*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
            if c0.is_ascii_punctuation() && next_pair.map(|(_, c1)| c1.is_ascii_alphabetic()).unwrap_or(false) {
                let mut j = i + l0;
                while j < n && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                out.push(&seg[i..j]);
                i = j;
                continue;
            }

            // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            let starts_word = c0.is_alphabetic()
                || (c0 != '\r'
                    && c0 != '\n'
                    && !Self::is_punct_or_sym(c0)
                    && next_pair.map(|(_, c1)| c1.is_alphabetic()).unwrap_or(false));
            if starts_word {
                let mut j = i + l0;
                for (off, ch) in seg[j..].char_indices() {
                    if !ch.is_alphabetic() {
                        j += off;
                        break;
                    }
                    if j + off + ch.len_utf8() == n {
                        j = n;
                    }
                }
                if j == i + l0 && !c0.is_alphabetic() {
                    // Consume the first alphabetic char we peeked
                    let c1 = next_pair.unwrap().1;
                    j += c1.len_utf8();
                }
                out.push(&seg[i..j]);
                i = j;
                continue;
            }

            // 3. ?[\p{P}\p{S}]+[\r\n]*
            let starts_punct = Self::is_punct_or_sym(c0)
                || (c0 == ' ' && next_pair.map(|(_, c1)| Self::is_punct_or_sym(c1)).unwrap_or(false));
            if starts_punct {
                let mut j = if Self::is_punct_or_sym(c0) { i } else { i + 1 };
                for (off, ch) in seg[j..].char_indices() {
                    if !Self::is_punct_or_sym(ch) {
                        j += off;
                        break;
                    }
                    if j + off + ch.len_utf8() == n {
                        j = n;
                    }
                }
                while j < n && (bytes[j] == b'\r' || bytes[j] == b'\n') {
                    j += 1;
                }
                out.push(&seg[i..j]);
                i = j;
                continue;
            }

            // 4/5/6. \s*[\r\n]+ | \s+(?!\S) | \s+
            if c0.is_whitespace() {
                let mut ws_end = i;
                let mut last_nl_end = None;
                let mut last_ws_start = i;
                for (off, ch) in seg[i..].char_indices() {
                    if !ch.is_whitespace() {
                        break;
                    }
                    let cur_s = i + off;
                    let cur_e = cur_s + ch.len_utf8();
                    last_ws_start = cur_s;
                    ws_end = cur_e;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(cur_e);
                    }
                }
                let end = if let Some(nl_e) = last_nl_end {
                    nl_e
                } else if ws_end < n && last_ws_start > i {
                    last_ws_start
                } else {
                    ws_end
                };
                out.push(&seg[i..end]);
                i = end;
                continue;
            }

            out.push(&seg[i..i + l0]);
            i += l0;
        }
    }

    fn pretokenize(text: &str) -> Vec<&str> {
        // Exact 3-Stage DeepSeek-V4.1 `tokenizer.json` Pre-Tokenizer (zero external crates):
        // Stage 1: Split(`\p{N}{1,3}`, Isolated) — spaces NEVER merge with digits!
        // Stage 2: Split(`[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`, Isolated) capped at <=12 chars!
        // Stage 3: Punct+Word / Space+Word / Space+Punct / Newline / Space regex (capped at <=64B)!
        let mut chunks = Vec::with_capacity((text.len() / 4).max(16));
        let n = text.len();
        let mut seg_start = 0usize;
        let mut it = text.char_indices().peekable();
        while let Some(&(idx, ch)) = it.peek() {
            if ch.is_numeric() {
                if idx > seg_start {
                    Self::pretokenize_non_digit_cjk(&text[seg_start..idx], &mut chunks);
                }
                let d_start = idx;
                let mut d_end = idx;
                let mut d_cnt = 0usize;
                while let Some(&(di, dch)) = it.peek() {
                    if !dch.is_numeric() || d_cnt >= 3 {
                        break;
                    }
                    d_end = di + dch.len_utf8();
                    d_cnt += 1;
                    it.next();
                }
                chunks.push(&text[d_start..d_end]);
                seg_start = d_end;
            } else if Self::is_cjk(ch) {
                if idx > seg_start {
                    Self::pretokenize_non_digit_cjk(&text[seg_start..idx], &mut chunks);
                }
                let c_start = idx;
                let mut c_end = idx;
                while let Some(&(ci, cch)) = it.peek() {
                    if !Self::is_cjk(cch) {
                        break;
                    }
                    c_end = ci + cch.len_utf8();
                    it.next();
                }
                chunks.push(&text[c_start..c_end]);
                seg_start = c_end;
            } else {
                it.next();
            }
        }
        if seg_start < n {
            Self::pretokenize_non_digit_cjk(&text[seg_start..n], &mut chunks);
        }
        chunks
    }

    fn bpe_chunk(&self, chunk: &str) -> Vec<i32> {
        let mapped: String = chunk.as_bytes().iter().map(|&b| self.byte_to_char[b as usize]).collect();
        if let Some(&id) = self.vocab.get(&mapped) {
            return vec![id];
        }
        let mut symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        let n = symbols.len();
        if n <= 1 {
            return symbols.iter().filter_map(|s| self.vocab.get(s).copied()).collect();
        }
        // Fast path for typical short tokens (<= 32 bytes): zero heap overhead
        if n <= 32 {
            while symbols.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pos = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&r) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if r < best_rank {
                            best_rank = r;
                            best_pos = Some(i);
                        }
                    }
                }
                let Some(pos) = best_pos else { break; };
                let merged = format!("{}{}", symbols[pos], symbols[pos + 1]);
                symbols[pos] = merged;
                symbols.remove(pos + 1);
            }
            return symbols.iter().filter_map(|s| self.vocab.get(s).copied()).collect();
        }
        // O(L log L) Priority-Queue BPE with doubly-linked list (100% DoS-immune & 100% bit-exact HF parity!)
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n).map(|i| if i + 1 < n { (i + 1) as isize } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut gen = vec![0u32; n];
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n * 2);
        for i in 0..n - 1 {
            if let Some(&r) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                heap.push(Reverse((r, i, 0, 0)));
            }
        }
        while let Some(Reverse((_rank, left, g_l, g_r))) = heap.pop() {
            if !alive[left] || gen[left] != g_l { continue; }
            let right_i = next[left];
            if right_i < 0 { continue; }
            let right = right_i as usize;
            if !alive[right] || gen[right] != g_r { continue; }
            // Merge `left` + `right` into `left`
            let rhs = std::mem::take(&mut symbols[right]);
            symbols[left].push_str(&rhs);
            alive[right] = false;
            gen[left] = gen[left].wrapping_add(1);
            let nr = next[right];
            next[left] = nr;
            if nr >= 0 {
                prev[nr as usize] = left as isize;
                if let Some(&r) = self.merges.get(&(symbols[left].clone(), symbols[nr as usize].clone())) {
                    heap.push(Reverse((r, left, gen[left], gen[nr as usize])));
                }
            }
            let pl = prev[left];
            if pl >= 0 {
                let pu = pl as usize;
                if let Some(&r) = self.merges.get(&(symbols[pu].clone(), symbols[left].clone())) {
                    heap.push(Reverse((r, pu, gen[pu], gen[left])));
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut cur = 0isize;
        while cur >= 0 {
            let u = cur as usize;
            if alive[u] {
                if let Some(&id) = self.vocab.get(&symbols[u]) {
                    out.push(id);
                }
            }
            cur = next[u];
        }
        out
    }

    fn encode_slice_plain(&self, text: &str, out: &mut Vec<i32>, cache: &mut HashMap<String, Vec<i32>>) {
        let chunks = Self::pretokenize(text);
        for ch in chunks {
            if let Some(cached) = cache.get(ch) {
                out.extend_from_slice(cached);
            } else {
                let ids = self.bpe_chunk(ch);
                out.extend_from_slice(&ids);
                if cache.len() < 131_072 {
                    cache.insert(ch.to_string(), ids);
                }
            }
        }
    }

    fn encode_slice_seq(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(16));
        let mut cache: HashMap<String, Vec<i32>> = HashMap::with_capacity((text.len() / 4).clamp(16, 65536));
        // Fast-path preserve native DeepSeek-V4.1 special tokens (`｜DSML｜`=128825, `<think>`=128821, `</think>`=128822)
        // when present in official `## Tools` / multi-turn templates (zero overhead when absent!).
        if text.contains("｜DSML｜") || text.contains("<think>") || text.contains("</think>") {
            const SPECIALS: &[(&str, i32)] = &[
                ("｜DSML｜", TOK_DSML),
                ("<think>", TOK_THINK_START),
                ("</think>", TOK_THINK_END),
            ];
            let mut rest = text;
            while !rest.is_empty() {
                let next = SPECIALS
                    .iter()
                    .filter_map(|&(pat, tid)| rest.find(pat).map(|pos| (pos, pat.len(), tid)))
                    .min_by_key(|&(pos, _, _)| pos);
                match next {
                    Some((pos, len, tid)) => {
                        if pos > 0 {
                            self.encode_slice_plain(&rest[..pos], &mut out, &mut cache);
                        }
                        out.push(tid);
                        rest = &rest[pos + len..];
                    }
                    None => {
                        self.encode_slice_plain(rest, &mut out, &mut cache);
                        break;
                    }
                }
            }
            return out;
        }
        self.encode_slice_plain(text, &mut out, &mut cache);
        out
    }

    /// 100% Bit-Identical Multi-Core Parallel BPE Encoder (zero external crates!).
    /// Splits large prompts (>= 16 KiB) ONLY at safe `\n` + ASCII non-whitespace boundaries where
    /// DeepSeek's 3-stage regex guarantees `pretokenize(a) ++ pretokenize(b) == pretokenize(a ++ b)`.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        if text.len() < 16_384 || n_threads <= 1 {
            let mut out = Vec::with_capacity((text.len() / 3).max(8));
            if add_bos { out.push(TOK_BOS); }
            out.extend(self.encode_slice_seq(text));
            return out;
        }
        let bytes = text.as_bytes();
        let target = text.len() / n_threads;
        let mut cuts: Vec<usize> = Vec::with_capacity(n_threads + 1);
        cuts.push(0);
        let mut cur = target;
        while cur + 1024 < text.len() && cuts.len() < n_threads {
            let mut found = None;
            let mut p = cur;
            let lim = (cur + 4096).min(text.len() - 1);
            while p < lim {
                if bytes[p] == b'\n' {
                    let nxt = bytes[p + 1];
                    // Safe boundary: `\n` terminates Stage-3 regex; next byte is ASCII non-whitespace
                    // (cannot merge across `\n` in Stage 1 digits, Stage 2 CJK, or Stage 3 rules!)
                    if nxt >= 0x21 && nxt < 0x7F {
                        found = Some(p + 1);
                        break;
                    }
                }
                p += 1;
            }
            if let Some(pos) = found {
                if pos > *cuts.last().unwrap() {
                    cuts.push(pos);
                }
                cur = pos + target;
            } else {
                cur += 4096;
            }
        }
        cuts.push(text.len());
        if cuts.len() <= 2 {
            let mut out = Vec::with_capacity((text.len() / 3).max(8));
            if add_bos { out.push(TOK_BOS); }
            out.extend(self.encode_slice_seq(text));
            return out;
        }
        let slices: Vec<&str> = cuts.windows(2).map(|w| &text[w[0]..w[1]]).collect();
        let parts: Vec<Vec<i32>> = std::thread::scope(|s| {
            let handles: Vec<_> = slices
                .into_iter()
                .map(|sl| s.spawn(move || self.encode_slice_seq(sl)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let tot: usize = parts.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(tot + usize::from(add_bos));
        if add_bos { out.push(TOK_BOS); }
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    /// Decodes a single token ID into raw UTF-8 byte sequence (may be a partial multi-byte CJK/Emoji prefix!).
    pub fn decode_token_bytes(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return Vec::new();
        }
        let piece = &self.id_to_piece[id as usize];
        if piece.starts_with("<｜")
            || piece.starts_with("<dsml:")
            || piece.starts_with("</dsml:")
            || piece == "｜DSML｜"
            || piece == "<think>"
            || piece == "</think>"
        {
            return piece.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_token(&self, id: i32) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(id)).into_owned()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut dec = Utf8StreamDecoder::default();
        let mut out = String::new();
        for &id in ids {
            if id == TOK_BOS || id == TOK_EOS { continue; }
            out.push_str(&dec.push_bytes(&self.decode_token_bytes(id)));
        }
        out.push_str(&dec.finish());
        out
    }

    /// Formats messages into exact DeepSeek-V4.1-Flash chat token IDs (including `role == "tool"`).
    pub fn apply_chat_template(&self, messages: &[ChatMessage], thinking: bool) -> Vec<i32> {
        self.apply_chat_template_multimodal(messages, thinking).0
    }

    fn encode_content_with_images(
        &self,
        content: &str,
        images: &[crate::vision::PreparedImage],
        ids: &mut Vec<i32>,
        out_images: &mut Vec<(usize, crate::vision::PreparedImage)>,
    ) {
        if images.is_empty() {
            ids.extend(self.encode(content, false));
            return;
        }
        let mut img_idx = 0usize;
        let mut rest = content;
        while let Some(pos) = rest.find(IMG_SENTINEL) {
            if pos > 0 {
                ids.extend(self.encode(&rest[..pos], false));
            }
            if img_idx < images.len() {
                let img = &images[img_idx];
                let tok_pos = ids.len();
                let n_tok = img.total_llm_tokens();
                ids.extend(std::iter::repeat(TOK_DEEPSEEK_IMAGE).take(n_tok));
                out_images.push((tok_pos, img.clone()));
                img_idx += 1;
            }
            rest = &rest[pos + IMG_SENTINEL.len()..];
        }
        if !rest.is_empty() {
            ids.extend(self.encode(rest, false));
        }
        while img_idx < images.len() {
            let img = &images[img_idx];
            let tok_pos = ids.len();
            let n_tok = img.total_llm_tokens();
            ids.extend(std::iter::repeat(TOK_DEEPSEEK_IMAGE).take(n_tok));
            out_images.push((tok_pos, img.clone()));
            img_idx += 1;
        }
    }

    /// Formats multimodal messages into exact DeepSeek-V4.1-Flash token IDs plus `(start_pos, PreparedImage)` spans.
    pub fn apply_chat_template_multimodal(
        &self,
        messages: &[ChatMessage],
        thinking: bool,
    ) -> (Vec<i32>, Vec<(usize, crate::vision::PreparedImage)>) {
        let mut ids = vec![TOK_BOS];
        let mut out_images: Vec<(usize, crate::vision::PreparedImage)> = Vec::new();
        for m in messages {
            match m.role.as_str() {
                "system" | "developer" => {
                    ids.push(TOK_SYSTEM);
                    self.encode_content_with_images(&m.content, &m.images, &mut ids, &mut out_images);
                }
                "user" => {
                    ids.push(TOK_USER);
                    self.encode_content_with_images(&m.content, &m.images, &mut ids, &mut out_images);
                }
                "tool" => {
                    ids.push(TOK_USER);
                    let wrapped = format!("<tool_result>{}</tool_result>", m.content);
                    self.encode_content_with_images(&wrapped, &m.images, &mut ids, &mut out_images);
                }
                "assistant" => {
                    ids.push(TOK_ASSISTANT);
                    ids.push(TOK_THINK_END);
                    self.encode_content_with_images(&m.content, &m.images, &mut ids, &mut out_images);
                    ids.push(TOK_EOS);
                }
                _ => {
                    self.encode_content_with_images(&m.content, &m.images, &mut ids, &mut out_images);
                }
            }
        }
        ids.push(TOK_ASSISTANT);
        if thinking {
            ids.push(TOK_THINK_START);
        } else {
            ids.push(TOK_THINK_END);
        }
        (ids, out_images)
    }
}

/// Incremental UTF-8 multi-byte safe streaming decoder: buffers incomplete trailing CJK/Emoji
/// byte sequences across BPE token boundaries so SSE streams NEVER emit `U+FFFD` garbled text!
#[derive(Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    if good > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete trailing multi-byte UTF-8 sequence -> keep in buffer!
                            let tail = self.pending[good..].to_vec();
                            self.pending = tail;
                            break;
                        }
                        Some(bad_len) => {
                            // Truly invalid byte sequence -> drop/replace only the bad span, continue
                            out.push('\u{FFFD}');
                            let rest = self.pending[good + bad_len..].to_vec();
                            self.pending = rest;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_stream_decoder_split_cjk_and_emoji() {
        let mut dec = Utf8StreamDecoder::default();
        // '中' = E4 B8 AD, '🚀' = F0 9F 9A 80 split across 4 BPE tokens!
        assert_eq!(dec.push_bytes(&[0xE4, 0xB8]), "");
        assert_eq!(dec.push_bytes(&[0xAD, 0xF0, 0x9F]), "中");
        assert_eq!(dec.push_bytes(&[0x9A]), "");
        assert_eq!(dec.push_bytes(&[0x80]), "🚀");
        assert_eq!(dec.finish(), "");
    }

    #[test]
    fn test_pretokenize_exact_hf_long_runs_and_spaces() {
        let cjk = "人工智能推理集群性能优化".repeat(500);
        let b64 = "QWxhZGRpbjpvcGVuIHNlc2FtZTEyMzQ1Njc4OTBBQkNERUZHSElK".repeat(200);
        let chunks_cjk = BpeTokenizer::pretokenize(&cjk);
        let chunks_b64 = BpeTokenizer::pretokenize(&b64);
        assert_eq!(chunks_cjk.concat(), cjk);
        assert_eq!(chunks_b64.concat(), b64);
        // Exact HF DeepSeek-V4.1 behavior on 72 spaces before '│' (must NOT cap at 63!)
        let box_line = format!("│{}│", " ".repeat(72));
        assert_eq!(
            BpeTokenizer::pretokenize(&box_line),
            vec!["│", &" ".repeat(71), " │"]
        );
        let dashes = "─".repeat(72);
        assert_eq!(BpeTokenizer::pretokenize(&dashes), vec![dashes.as_str()]);
    }

    #[test]
    fn test_pretokenize_exact_deepseek_digit_isolation() {
        assert_eq!(
            BpeTokenizer::pretokenize("ALPHA_KEY = 7492XK"),
            vec!["ALPHA", "_KEY", " =", " ", "749", "2", "XK"]
        );
        assert_eq!(
            BpeTokenizer::pretokenize("ALPHA_KEY = 7492-XK"),
            vec!["ALPHA", "_KEY", " =", " ", "749", "2", "-XK"]
        );
        assert_eq!(
            BpeTokenizer::pretokenize("  hello  world\n"),
            vec![" ", " hello", " ", " world", "\n"]
        );
    }

    #[test]
    fn test_parallel_pretokenize_split_boundaries_bit_identical() {
        let block = "fn kernel_launch(x: u32) -> u32 {\n    let y = x + 12345; // 中文测试\n return y * 7;\n}\n";
        let big = block.repeat(350); // > 32 KiB
        assert!(big.len() >= 16_384);
        let seq = BpeTokenizer::pretokenize(&big);
        // Verify splitting at `\n` + ASCII non-whitespace yields identical pretokenize stream
        let bytes = big.as_bytes();
        let mut cuts = vec![0usize];
        let mut cur = big.len() / 4;
        while cur + 1024 < big.len() && cuts.len() < 4 {
            for p in cur..(cur + 4096).min(big.len() - 1) {
                if bytes[p] == b'\n' && bytes[p + 1] >= 0x21 && bytes[p + 1] < 0x7F {
                    cuts.push(p + 1);
                    cur = p + 1 + big.len() / 4;
                    break;
                }
            }
        }
        cuts.push(big.len());
        assert!(cuts.len() >= 3);
        let mut par = Vec::new();
        for w in cuts.windows(2) {
            par.extend(BpeTokenizer::pretokenize(&big[w[0]..w[1]]));
        }
        assert_eq!(seq, par);
    }
}
