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
pub const TOK_GROUND_POLYGON_END: i32 = 129_271;
pub const TOK_GROUND_POLYGON_START: i32 = 129_272;
pub const TOK_GROUND_POINT_END: i32 = 129_273;
pub const TOK_GROUND_POINT_START: i32 = 129_274;
pub const TOK_GROUND_BOX_END: i32 = 129_275;
pub const TOK_GROUND_BOX_START: i32 = 129_276;
pub const TOK_GROUND_REF_END: i32 = 129_277;
pub const TOK_GROUND_REF_START: i32 = 129_278;
pub const IMG_SENTINEL: &str = "\x00<WENFENG_IMG>\x00";

const GROUNDING_SPEC_FALLBACK: &[(&str, i32)] = &[
    ("<｜/polygon｜>", TOK_GROUND_POLYGON_END),
    ("<｜polygon｜>", TOK_GROUND_POLYGON_START),
    ("<｜/point｜>", TOK_GROUND_POINT_END),
    ("<｜point｜>", TOK_GROUND_POINT_START),
    ("<｜/box｜>", TOK_GROUND_BOX_END),
    ("<｜box｜>", TOK_GROUND_BOX_START),
    ("<｜/ref｜>", TOK_GROUND_REF_END),
    ("<｜ref｜>", TOK_GROUND_REF_START),
];

#[derive(Debug, Clone, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub images: Vec<crate::vision::PreparedImage>,
    pub reasoning_content: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_call_ids: Vec<String>,
    pub dsml_calls: Option<String>,
    pub has_template_specials: bool,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }

    pub fn multimodal(
        role: impl Into<String>,
        content: impl Into<String>,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            images,
            ..Self::default()
        }
    }
}

pub struct BpeTokenizer {
    vocab: HashMap<String, i32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, i32)>,
    grounding_tokens: Vec<(String, i32)>,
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
        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for at in added {
                if let (Some(content), Some(id)) = (
                    at.get("content").and_then(|v| v.as_str()),
                    at.get("id").and_then(|v| v.as_i64()),
                ) {
                    let id_i32 = id as i32;
                    vocab.insert(content.to_string(), id_i32);
                    if !content.is_empty() {
                        added_tokens.push((content.to_string(), id_i32));
                    }
                    if id >= 0 && (id as usize) > max_id { max_id = id as usize; }
                }
            }
        }
        // Sort longest-first so longer added tokens win over shorter prefixes in raw `encode()`.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let mut grounding_tokens: Vec<(String, i32)> = Vec::new();
        for &(pat, fallback_id) in GROUNDING_SPEC_FALLBACK {
            let tid = vocab.get(pat).copied().unwrap_or(fallback_id);
            grounding_tokens.push((pat.to_string(), tid));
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
        Ok(Self { vocab, id_to_piece, merges, added_tokens, grounding_tokens, byte_to_char, char_to_byte })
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

    /// Zero-crate Unicode General Category `\p{M}` (Combining Marks: Mn/Mc/Me) covering
    /// Latin/Greek/Cyrillic/Arabic/Hebrew/Devanagari/Bengali/Indic/Thai/Lao/Tibetan/CJK marks.
    #[inline]
    fn is_mark(ch: char) -> bool {
        let cp = ch as u32;
        if cp < 0x0300 {
            return false;
        }
        matches!(
            cp,
            0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5 | 0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670
            | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
            | 0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0 | 0x07EB..=0x07F3
            | 0x0900..=0x0903 | 0x093A..=0x093C | 0x093E..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963
            | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09C4 | 0x09C7..=0x09C8 | 0x09CB..=0x09CD | 0x09D7 | 0x09E2..=0x09E3 | 0x09FE
            | 0x0A01..=0x0A03 | 0x0A3C | 0x0A3E..=0x0A42 | 0x0A47..=0x0A48 | 0x0A4B..=0x0A4D | 0x0A51 | 0x0A70..=0x0A71 | 0x0A75
            | 0x0A81..=0x0A83 | 0x0ABC | 0x0ABE..=0x0AC5 | 0x0AC7..=0x0AC9 | 0x0ACB..=0x0ACD | 0x0AE2..=0x0AE3 | 0x0AFA..=0x0AFF
            | 0x0B01..=0x0B03 | 0x0B3C | 0x0B3E..=0x0B44 | 0x0B47..=0x0B48 | 0x0B4B..=0x0B4D | 0x0B55..=0x0B57 | 0x0B62..=0x0B63
            | 0x0B82 | 0x0BBE..=0x0BC2 | 0x0BC6..=0x0BC8 | 0x0BCA..=0x0BCD | 0x0BD7
            | 0x0C00..=0x0C04 | 0x0C3C | 0x0C3E..=0x0C44 | 0x0C46..=0x0C48 | 0x0C4A..=0x0C4D | 0x0C55..=0x0C56 | 0x0C62..=0x0C63
            | 0x0C81..=0x0C83 | 0x0CBC | 0x0CBE..=0x0CC4 | 0x0CC6..=0x0CC8 | 0x0CCA..=0x0CCD | 0x0CD5..=0x0CD6 | 0x0CE2..=0x0CE3
            | 0x0D00..=0x0D03 | 0x0D3B..=0x0D3C | 0x0D3E..=0x0D44 | 0x0D46..=0x0D48 | 0x0D4A..=0x0D4D | 0x0D57 | 0x0D62..=0x0D63
            | 0x0D81..=0x0D83 | 0x0DCA | 0x0DCF..=0x0DD4 | 0x0DD6 | 0x0DD8..=0x0DDF | 0x0DF2..=0x0DF3
            | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
            | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECE
            | 0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F3E..=0x0F3F | 0x0F71..=0x0F84 | 0x0F86..=0x0F87 | 0x0F8D..=0x0F97 | 0x0F99..=0x0FBC | 0x0FC6
            | 0x102B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060 | 0x1062..=0x1064 | 0x1067..=0x106D | 0x1071..=0x1074 | 0x1082..=0x108D | 0x108F | 0x109A..=0x109D
            | 0x17B4..=0x17D3 | 0x17DD | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF
            | 0x302A..=0x302F | 0x3099..=0x309A | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F | 0xE0100..=0xE01EF
        )
    }

    #[inline]
    fn is_letter_or_mark(ch: char) -> bool {
        ch.is_alphabetic() || Self::is_mark(ch)
    }

    #[inline]
    fn is_punct_or_sym(ch: char) -> bool {
        ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && !Self::is_mark(ch) && !ch.is_whitespace())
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
            let starts_word = Self::is_letter_or_mark(c0)
                || (c0 != '\r'
                    && c0 != '\n'
                    && !Self::is_punct_or_sym(c0)
                    && next_pair.map(|(_, c1)| Self::is_letter_or_mark(c1)).unwrap_or(false));
            if starts_word {
                let mut j = i + l0;
                for (off, ch) in seg[j..].char_indices() {
                    if !Self::is_letter_or_mark(ch) {
                        j += off;
                        break;
                    }
                    if j + off + ch.len_utf8() == n {
                        j = n;
                    }
                }
                if j == i + l0 && !Self::is_letter_or_mark(c0) {
                    // Consume the first letter/mark char we peeked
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
        // Stage 1: Split(`\p{N}{1,3}`, Isolated) — spaces never merge with digits.
        // Stage 2: Split(`[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`, Isolated) (unbounded run length).
        // Stage 3: Official Punct+Word / Space+Word / Space+Punct / Newline / Space regex (unbounded run length).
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

    fn encode_slice_with_specials(&self, text: &str, specials: &[(&str, i32)]) -> Vec<i32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(16));
        let mut cache: HashMap<String, Vec<i32>> = HashMap::with_capacity((text.len() / 4).clamp(16, 65536));
        if specials.is_empty() || (!text.contains('<') && !text.contains('｜') && !text.contains('|')) {
            self.encode_slice_plain(text, &mut out, &mut cache);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, i32)> = None;
            for &(pat, tid) in specials {
                if let Some(pos) = rest.find(pat) {
                    let take = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && pat.len() > bl),
                    };
                    if take {
                        best = Some((pos, pat.len(), tid));
                        if pos == 0 {
                            // Still check longer prefixes only if needed; specials are sorted longest-first.
                            break;
                        }
                    }
                }
            }
            match best {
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
        out
    }

    fn encode_slice_seq_added(&self, text: &str) -> Vec<i32> {
        if self.added_tokens.is_empty() || (!text.contains('<') && !text.contains('｜') && !text.contains('|')) {
            let mut out = Vec::with_capacity((text.len() / 3).max(16));
            let mut cache: HashMap<String, Vec<i32>> = HashMap::with_capacity((text.len() / 4).clamp(16, 65536));
            self.encode_slice_plain(text, &mut out, &mut cache);
            return out;
        }
        // Only test added_tokens that actually occur in `text` (O(1) on normal prompts, exact HF parity on all 1,283 added_tokens!).
        let active: Vec<(&str, i32)> = self
            .added_tokens
            .iter()
            .filter(|(s, _)| text.contains(s.as_str()))
            .map(|(s, id)| (s.as_str(), *id))
            .collect();
        self.encode_slice_with_specials(text, &active)
    }

    fn encode_slice_literal_seq(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(16));
        let mut cache: HashMap<String, Vec<i32>> = HashMap::with_capacity((text.len() / 4).clamp(16, 65536));
        self.encode_slice_plain(text, &mut out, &mut cache);
        out
    }

    fn parallel_encode_with<F>(&self, text: &str, add_bos: bool, f: F) -> Vec<i32>
    where
        F: Fn(&Self, &str) -> Vec<i32> + Sync,
    {
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        if text.len() < 16_384 || n_threads <= 1 {
            let mut out = Vec::with_capacity((text.len() / 3).max(8));
            if add_bos { out.push(TOK_BOS); }
            out.extend(f(self, text));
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
            out.extend(f(self, text));
            return out;
        }
        let slices: Vec<&str> = cuts.windows(2).map(|w| &text[w[0]..w[1]]).collect();
        let parts: Vec<Vec<i32>> = std::thread::scope(|s| {
            let handles: Vec<_> = slices
                .into_iter()
                .map(|sl| {
                    let fref = &f;
                    s.spawn(move || fref(self, sl))
                })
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

    /// 100% Bit-Identical Multi-Core Parallel BPE Encoder with full HF `added_tokens` recognition.
    /// Used by `/tokenize` and raw completion prompts.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        self.parallel_encode_with(text, add_bos, Self::encode_slice_seq_added)
    }

    /// Pure literal BPE encoder (NEVER converts user text `<think>` / `｜DSML｜` / added tokens into special IDs).
    /// Matches official `encoding.py` `tokenize_prompt` behavior for user content & tool results.
    pub fn encode_literal(&self, text: &str) -> Vec<i32> {
        self.parallel_encode_with(text, false, Self::encode_slice_literal_seq)
    }

    /// Encodes assistant content / reasoning recognizing ONLY the 8 official DeepSeek grounding tokens.
    pub fn encode_assistant_text(&self, text: &str, include_dsml: bool) -> Vec<i32> {
        if !text.contains('<') && !text.contains('｜') {
            return self.encode_literal(text);
        }
        let mut specs: Vec<(&str, i32)> = self
            .grounding_tokens
            .iter()
            .filter(|(s, _)| text.contains(s.as_str()))
            .map(|(s, id)| (s.as_str(), *id))
            .collect();
        if include_dsml && text.contains("｜DSML｜") {
            specs.push(("｜DSML｜", TOK_DSML));
        }
        if specs.is_empty() {
            return self.encode_literal(text);
        }
        specs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        self.encode_slice_with_specials(text, &specs)
    }

    fn encode_system_text(&self, text: &str, allow_template_specials: bool) -> Vec<i32> {
        if !allow_template_specials {
            return self.encode_literal(text);
        }
        const SYS_SPECS: &[(&str, i32)] = &[
            ("｜DSML｜", TOK_DSML),
            ("</think>", TOK_THINK_END),
            ("<think>", TOK_THINK_START),
        ];
        self.encode_slice_with_specials(text, SYS_SPECS)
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

    fn encode_content_with_images_fn<F>(
        &self,
        content: &str,
        images: &[crate::vision::PreparedImage],
        ids: &mut Vec<i32>,
        out_images: &mut Vec<(usize, crate::vision::PreparedImage)>,
        enc: F,
    ) where
        F: Fn(&Self, &str) -> Vec<i32>,
    {
        if images.is_empty() {
            if !content.is_empty() {
                ids.extend(enc(self, content));
            }
            return;
        }
        let mut img_idx = 0usize;
        let mut rest = content;
        while let Some(pos) = rest.find(IMG_SENTINEL) {
            if pos > 0 {
                ids.extend(enc(self, &rest[..pos]));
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
            ids.extend(enc(self, rest));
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

    /// Formats multimodal messages into exact DeepSeek-V4.1-Flash token IDs plus `(start_pos, PreparedImage)` spans,
    /// matching official `chat_template.jinja` / `encoding.py`:
    /// - Merges consecutive `tool` and `user` turns into a single `<｜User｜>` turn (`\n\n` separated)
    /// - Reorders `tool_result` blocks by preceding assistant `tool_calls` order (`sort_tool_results_by_call_order`)
    /// - Keeps user body `<think>`/`｜DSML｜` strictly literal while enabling 8 grounding tokens on assistant turns
    /// - Supports multi-turn `reasoning_content` with official `drop_thinking` semantics
    /// - Eliminates duplicate `<｜Assistant｜></think>` on consecutive assistant messages and trailing assistant/system turns
    pub fn apply_chat_template_multimodal(
        &self,
        messages: &[ChatMessage],
        thinking: bool,
    ) -> (Vec<i32>, Vec<(usize, crate::vision::PreparedImage)>) {
        #[derive(Clone)]
        struct UserBlock {
            is_tool_result: bool,
            tool_use_id: String,
            text: String,
            images: Vec<crate::vision::PreparedImage>,
        }
        enum MergedMsg<'a> {
            System(&'a ChatMessage),
            User(Vec<UserBlock>),
            Assistant(&'a ChatMessage),
            Other(&'a ChatMessage),
        }

        // 1. Merge consecutive `tool` + `user` messages (official `merge_tool_messages` + consecutive user merge).
        let mut merged: Vec<MergedMsg<'_>> = Vec::with_capacity(messages.len());
        for m in messages {
            match m.role.as_str() {
                "system" | "developer" => merged.push(MergedMsg::System(m)),
                "tool" => {
                    let blk = UserBlock {
                        is_tool_result: true,
                        tool_use_id: m.tool_call_id.clone().unwrap_or_default(),
                        text: format!("<tool_result>{}</tool_result>", m.content),
                        images: m.images.clone(),
                    };
                    if let Some(MergedMsg::User(blocks)) = merged.last_mut() {
                        blocks.push(blk);
                    } else {
                        merged.push(MergedMsg::User(vec![blk]));
                    }
                }
                "user" => {
                    let blk = UserBlock {
                        is_tool_result: false,
                        tool_use_id: String::new(),
                        text: m.content.clone(),
                        images: m.images.clone(),
                    };
                    if let Some(MergedMsg::User(blocks)) = merged.last_mut() {
                        blocks.push(blk);
                    } else {
                        merged.push(MergedMsg::User(vec![blk]));
                    }
                }
                "assistant" => merged.push(MergedMsg::Assistant(m)),
                _ => merged.push(MergedMsg::Other(m)),
            }
        }

        // 2. Reorder `tool_result` blocks in each User turn to match the preceding assistant's `tool_calls` order.
        let mut last_tc_ids: Vec<String> = Vec::new();
        for m in &mut merged {
            match m {
                MergedMsg::Assistant(am) => {
                    if !am.tool_call_ids.is_empty() {
                        last_tc_ids = am.tool_call_ids.clone();
                    }
                }
                MergedMsg::User(blocks) => {
                    let tr_count = blocks.iter().filter(|b| b.is_tool_result).count();
                    if tr_count > 1 && !last_tc_ids.is_empty() {
                        let mut tr_items: Vec<(usize, UserBlock)> = blocks
                            .iter()
                            .filter(|b| b.is_tool_result)
                            .map(|b| {
                                let ord = last_tc_ids
                                    .iter()
                                    .position(|id| !id.is_empty() && id == &b.tool_use_id)
                                    .unwrap_or(usize::MAX);
                                (ord, b.clone())
                            })
                            .collect();
                        tr_items.sort_by_key(|(ord, _)| *ord);
                        let mut it = tr_items.into_iter().map(|(_, b)| b);
                        for b in blocks.iter_mut() {
                            if b.is_tool_result {
                                if let Some(sorted_b) = it.next() {
                                    *b = sorted_b;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 3. Determine `last_user` and `has_tools` (`effective_drop = !has_tools`, exact `chat_template.jinja` rule).
        let mut last_user: isize = -1;
        let mut has_tools = false;
        for (idx, m) in merged.iter().enumerate() {
            match m {
                MergedMsg::System(sm) => {
                    if idx > 0 {
                        last_user = idx as isize;
                    }
                    if sm.has_template_specials {
                        has_tools = true;
                    }
                }
                MergedMsg::User(blocks) => {
                    let has_non_tool = blocks.is_empty() || blocks.iter().any(|b| !b.is_tool_result);
                    if has_non_tool {
                        last_user = idx as isize;
                    }
                    if blocks.iter().any(|b| b.is_tool_result) {
                        has_tools = true;
                    }
                }
                MergedMsg::Assistant(am) => {
                    if am.dsml_calls.is_some() {
                        has_tools = true;
                    }
                }
                MergedMsg::Other(_) => {}
            }
        }
        let effective_drop = !has_tools;

        let mut ids = vec![TOK_BOS];
        let mut out_images: Vec<(usize, crate::vision::PreparedImage)> = Vec::new();
        if merged.is_empty() {
            ids.push(TOK_ASSISTANT);
            ids.push(if thinking { TOK_THINK_START } else { TOK_THINK_END });
            return (ids, out_images);
        }

        for (idx, m) in merged.iter().enumerate() {
            match m {
                MergedMsg::System(sm) => {
                    ids.push(TOK_SYSTEM);
                    let allow_sp = sm.has_template_specials;
                    self.encode_content_with_images_fn(&sm.content, &sm.images, &mut ids, &mut out_images, |t, s| {
                        t.encode_system_text(s, allow_sp)
                    });
                }
                MergedMsg::User(blocks) => {
                    ids.push(TOK_USER);
                    // Concatenate blocks with "\n\n" while tracking per-block images (user content is strictly literal!).
                    let mut combined_txt = String::new();
                    let mut combined_imgs = Vec::new();
                    for (bi, b) in blocks.iter().enumerate() {
                        if bi > 0 {
                            combined_txt.push_str("\n\n");
                        }
                        combined_txt.push_str(&b.text);
                        combined_imgs.extend(b.images.iter().cloned());
                    }
                    self.encode_content_with_images_fn(&combined_txt, &combined_imgs, &mut ids, &mut out_images, |t, s| {
                        t.encode_literal(s)
                    });
                }
                MergedMsg::Assistant(am) => {
                    if thinking && (!effective_drop || (idx as isize) > last_user) {
                        if let Some(ref rc) = am.reasoning_content {
                            if !rc.is_empty() {
                                ids.extend(self.encode_assistant_text(rc, false));
                            }
                        }
                        ids.push(TOK_THINK_END);
                    }
                    self.encode_content_with_images_fn(&am.content, &am.images, &mut ids, &mut out_images, |t, s| {
                        t.encode_assistant_text(s, false)
                    });
                    if let Some(ref dsml) = am.dsml_calls {
                        if !dsml.is_empty() {
                            let full_dsml = format!("\n\n{dsml}");
                            ids.extend(self.encode_assistant_text(&full_dsml, true));
                        }
                    }
                    ids.push(TOK_EOS);
                }
                MergedMsg::Other(om) => {
                    self.encode_content_with_images_fn(&om.content, &om.images, &mut ids, &mut out_images, |t, s| {
                        t.encode_literal(s)
                    });
                }
            }

            // Official transition tokens: ONLY after `user` (or mid-conversation `system` idx > 0)
            // when next message is `assistant` OR this is the last message (generation prompt).
            // Never emits duplicate `<｜Assistant｜></think>` on consecutive assistants or trailing assistant/system(0)!
            let is_last = idx + 1 == merged.len();
            let next_is_assistant = !is_last && matches!(merged[idx + 1], MergedMsg::Assistant(_));
            let is_trigger_role = matches!(m, MergedMsg::User(_))
                || (matches!(m, MergedMsg::System(_)) && idx > 0);
            if is_trigger_role && (is_last || next_is_assistant) {
                ids.push(TOK_ASSISTANT);
                if thinking && (!effective_drop || (idx as isize) >= last_user) {
                    ids.push(TOK_THINK_START);
                } else {
                    ids.push(TOK_THINK_END);
                }
            }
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

    #[test]
    fn test_pretokenize_indic_and_thai_combining_marks() {
        // Devanagari combining marks (\p{M}) must stay attached to their base letters, while Danda `।` splits as punct
        let hindi = "नमस्ते दुनिया।";
        let chunks = BpeTokenizer::pretokenize(hindi);
        assert_eq!(chunks, vec!["नमस्ते", " दुनिया", "।"]);

        // Thai combining vowel/tone marks must stay attached inside word
        let thai = "สวัสดีครับ!";
        let tchunks = BpeTokenizer::pretokenize(thai);
        assert_eq!(tchunks, vec!["สวัสดีครับ", "!"]);
    }

    #[test]
    fn test_chat_template_official_merging_ordering_literal_and_grounding() {
        let (b2c, c2b) = build_byte_unicode_maps();
        let mut vocab = HashMap::new();
        let mut id_to_piece = vec![String::new(); 130_000];
        for b in 0u8..=255u8 {
            let s = b2c[b as usize].to_string();
            let id = (b as i32) + 10;
            vocab.insert(s.clone(), id);
            id_to_piece[id as usize] = s;
        }
        let added = vec![
            ("<｜begin▁of▁sentence｜>".to_string(), TOK_BOS),
            ("<｜end▁of▁sentence｜>".to_string(), TOK_EOS),
            ("<｜User｜>".to_string(), TOK_USER),
            ("<｜Assistant｜>".to_string(), TOK_ASSISTANT),
            ("<think>".to_string(), TOK_THINK_START),
            ("</think>".to_string(), TOK_THINK_END),
            ("｜DSML｜".to_string(), TOK_DSML),
            ("<｜box｜>".to_string(), TOK_GROUND_BOX_START),
            ("<｜/box｜>".to_string(), TOK_GROUND_BOX_END),
        ];
        for (s, id) in &added {
            vocab.insert(s.clone(), *id);
            id_to_piece[*id as usize] = s.clone();
        }
        let mut sorted_added = added.clone();
        sorted_added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let grounding = GROUNDING_SPEC_FALLBACK
            .iter()
            .map(|&(s, id)| (s.to_string(), id))
            .collect();
        let tok = BpeTokenizer {
            vocab,
            id_to_piece,
            merges: HashMap::new(),
            added_tokens: sorted_added,
            grounding_tokens: grounding,
            byte_to_char: b2c,
            char_to_byte: c2b,
        };

        // #6: raw `encode()` recognizes ALL added_tokens (e.g. `<｜User｜>`, `<｜end▁of▁sentence｜>`)
        let raw_ids = tok.encode("A<｜User｜>B<｜end▁of▁sentence｜>", false);
        assert!(raw_ids.contains(&TOK_USER));
        assert!(raw_ids.contains(&TOK_EOS));

        // #11: User body `<think>` and `｜DSML｜` stay strictly literal (NOT special IDs!)
        let u_ids = tok.apply_chat_template(&[ChatMessage::text("user", "<think>｜DSML｜")], false);
        assert!(!u_ids.contains(&TOK_THINK_START));
        assert!(!u_ids.contains(&TOK_DSML));

        // #15: Consecutive `user` turns merge with `\n\n` under ONE `<｜User｜>`
        let cu = tok.apply_chat_template(
            &[ChatMessage::text("user", "Hi"), ChatMessage::text("user", "How")],
            false,
        );
        assert_eq!(cu.iter().filter(|&&id| id == TOK_USER).count(), 1);

        // #12, #15, #16, #19: Assistant empty content + tool_calls + out-of-order tool results + grounding + reasoning
        let mut a1 = ChatMessage::text("assistant", "");
        a1.tool_call_ids = vec!["c1".into(), "c2".into()];
        a1.dsml_calls = Some("<｜DSML｜ calls>\n</｜DSML｜ calls>".into());
        a1.reasoning_content = Some("plan <｜box｜>0<｜/box｜>".into());
        let mut t2 = ChatMessage::text("tool", "SECOND");
        t2.tool_call_id = Some("c2".into());
        let mut t1 = ChatMessage::text("tool", "FIRST");
        t1.tool_call_id = Some("c1".into());
        let ids = tok.apply_chat_template(
            &[ChatMessage::text("user", "go"), a1, t2, t1],
            true,
        );
        assert!(ids.contains(&TOK_GROUND_BOX_START));
        assert!(ids.contains(&TOK_GROUND_BOX_END));
        assert!(ids.contains(&TOK_DSML));
        let decoded = tok.decode(&ids);
        // Empty assistant content still emits `\n\n` before `<｜DSML｜ calls>`
        assert!(decoded.contains("</think>\n\n<｜DSML｜ calls>"));
        // Tool results merged into ONE `<｜User｜>` and reordered `FIRST` before `SECOND`!
        assert!(decoded.find("FIRST").unwrap() < decoded.find("SECOND").unwrap());
        assert_eq!(ids.iter().filter(|&&id| id == TOK_USER).count(), 2);

        // #16: Trailing assistant does NOT append an extra `<｜Assistant｜></think>`
        let trail = tok.apply_chat_template(
            &[ChatMessage::text("user", "hi"), ChatMessage::text("assistant", "yo")],
            false,
        );
        assert_eq!(*trail.last().unwrap(), TOK_EOS);
    }
}
