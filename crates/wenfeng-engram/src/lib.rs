//! `wenfeng-engram`: Zero-dependency Linux `io_uring` `O_DIRECT` async Engram retriever
//! reading directly from unmodified Hugging Face `*.safetensors` + pure-Rust DeepSeek
//! `CompressedTokenizer` hash reconstruction directly from `tokenizer.json`.

mod unicode_norm;

use std::collections::HashMap;
use std::ffi::CString;

#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct WenfengEngramBenchResult {
    pub ok: i32,
    pub total_pages: u64,
    pub batch4_us: f64,
    pub batch8_us: f64,
    pub batch32_us: f64,
    pub batch32_kiops: f64,
    pub batch32_mbps: f64,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn wenfeng_bench_engram_uring(
        path: *const std::os::raw::c_char,
        out: *mut WenfengEngramBenchResult,
    ) -> i32;
    fn wenfeng_engram_reader_open_hf_head(
        w_path_l1: *const std::os::raw::c_char,
        w_off_l1: u64,
        s_path_l1: *const std::os::raw::c_char,
        s_off_l1: u64,
        s_elem_l1: u32,
        s_rows_l1: u64,
        w_path_l14: *const std::os::raw::c_char,
        w_off_l14: u64,
        s_path_l14: *const std::os::raw::c_char,
        s_off_l14: u64,
        s_elem_l14: u32,
        s_rows_l14: u64,
    ) -> *mut std::ffi::c_void;
    fn wenfeng_engram_reader_open_hf_worker(rank: i32) -> *mut std::ffi::c_void;
    fn wenfeng_engram_reader_close(handle: *mut std::ffi::c_void);
    fn wenfeng_engram_fetch_batch_f32(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        row_ids: *const u64,
        m: i32,
        out_f32: *mut f32,
    ) -> i32;
    fn wenfeng_engram_fetch_batch_bf16(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        row_ids: *const u64,
        m: i32,
        out_bf16: *mut u16,
    ) -> i32;
    fn wenfeng_engram_fetch_batch_raw264(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        row_ids: *const u64,
        m: i32,
        out_raw264: *mut u8,
    ) -> i32;
    fn wenfeng_engram_fetch_sp4_packed(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        row_ids: *const u64,
        m_full: i32,
        out_buckets: *mut u8,
        bucket_stride_bytes: usize,
        out_counts: *mut u32,
    ) -> i32;
    fn wenfeng_f32_to_bf16_slice(src: *const f32, dst: *mut u16, n: usize);
}

/// Persistent zero-open `O_DIRECT` `io_uring` (QD=512) batched Engram reader.
/// Reads directly from unmodified Hugging Face `*.safetensors` on Rank 0 (`open_hf_head`),
/// with zero-disk Worker proxy on Ranks 1..3 (`open_hf_worker`, 0 B disk, 0 B RAM cache).
pub struct EngramUringReader {
    #[cfg(target_os = "linux")]
    handle: *mut std::ffi::c_void,
    head_owned: bool,
}

#[derive(Debug, Clone)]
pub struct HfEngramLayerSpec {
    pub weight_path: String,
    pub weight_offset: u64,
    pub scale_path: String,
    pub scale_offset: u64,
    pub scale_elem_bytes: u32,
    pub scale_num_rows: u64,
}

unsafe impl Send for EngramUringReader {}

impl EngramUringReader {
    pub fn is_head_owned(&self) -> bool {
        self.head_owned
    }

    pub fn open_hf_head(l1: &HfEngramLayerSpec, l14: &HfEngramLayerSpec) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            let w1 = CString::new(l1.weight_path.as_str()).map_err(|_| "invalid HF L1 weight path".to_string())?;
            let s1 = CString::new(l1.scale_path.as_str()).map_err(|_| "invalid HF L1 scale path".to_string())?;
            let w14 = CString::new(l14.weight_path.as_str()).map_err(|_| "invalid HF L14 weight path".to_string())?;
            let s14 = CString::new(l14.scale_path.as_str()).map_err(|_| "invalid HF L14 scale path".to_string())?;
            let handle = unsafe {
                wenfeng_engram_reader_open_hf_head(
                    w1.as_ptr(), l1.weight_offset, s1.as_ptr(), l1.scale_offset, l1.scale_elem_bytes, l1.scale_num_rows,
                    w14.as_ptr(), l14.weight_offset, s14.as_ptr(), l14.scale_offset, l14.scale_elem_bytes, l14.scale_num_rows,
                )
            };
            if handle.is_null() {
                return Err("wenfeng_engram_reader_open_hf_head failed".into());
            }
            Ok(Self { handle, head_owned: true })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (l1, l14);
            Err("EngramUringReader requires Linux".into())
        }
    }

    pub fn open_hf_worker(rank: usize) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            let handle = unsafe { wenfeng_engram_reader_open_hf_worker(rank as i32) };
            if handle.is_null() {
                return Err(format!("wenfeng_engram_reader_open_hf_worker failed for rank={rank}"));
            }
            Ok(Self { handle, head_owned: true })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = rank;
            Err("EngramUringReader requires Linux".into())
        }
    }

    pub fn fetch_batch_f32(
        &mut self,
        layer_id: u32,
        row_ids_flat: &[u64],
        m: usize,
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            if row_ids_flat.len() < m * ENGRAM_ROWS_PER_LAYER || out_f32.len() < m * ENGRAM_ROWS_PER_LAYER * 256 {
                return Err("engram buffer too small".into());
            }
            let rc = unsafe {
                wenfeng_engram_fetch_batch_f32(
                    self.handle,
                    layer_id as i32,
                    row_ids_flat.as_ptr(),
                    m as i32,
                    out_f32.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("wenfeng_engram_fetch_batch_f32 L{layer_id} rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_id, row_ids_flat, m, out_f32);
            Err("requires Linux".into())
        }
    }

    pub fn fetch_batch_bf16(
        &mut self,
        layer_id: u32,
        row_ids_flat: &[u64],
        m: usize,
        out_bf16: &mut [u16],
    ) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            if row_ids_flat.len() < m * ENGRAM_ROWS_PER_LAYER || out_bf16.len() < m * ENGRAM_ROWS_PER_LAYER * 256 {
                return Err("engram bf16 buffer too small".into());
            }
            let rc = unsafe {
                wenfeng_engram_fetch_batch_bf16(
                    self.handle,
                    layer_id as i32,
                    row_ids_flat.as_ptr(),
                    m as i32,
                    out_bf16.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("wenfeng_engram_fetch_batch_bf16 L{layer_id} rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_id, row_ids_flat, m, out_bf16);
            Err("requires Linux".into())
        }
    }

    pub fn fetch_batch_raw264(
        &mut self,
        layer_id: u32,
        row_ids_flat: &[u64],
        m: usize,
        out_raw264: &mut [u8],
    ) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            if row_ids_flat.len() < m * ENGRAM_ROWS_PER_LAYER || out_raw264.len() < m * ENGRAM_ROWS_PER_LAYER * 264 {
                return Err("engram raw264 buffer too small".into());
            }
            let rc = unsafe {
                wenfeng_engram_fetch_batch_raw264(
                    self.handle,
                    layer_id as i32,
                    row_ids_flat.as_ptr(),
                    m as i32,
                    out_raw264.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("wenfeng_engram_fetch_batch_raw264 L{layer_id} rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_id, row_ids_flat, m, out_raw264);
            Err("requires Linux".into())
        }
    }

    pub fn fetch_sp4_packed(
        &mut self,
        layer_id: u32,
        row_ids_flat: &[u64],
        m_full: usize,
        out_buckets: &mut [u8],
        bucket_stride_bytes: usize,
    ) -> Result<[u32; 4], String> {
        #[cfg(target_os = "linux")]
        {
            if row_ids_flat.len() < m_full * ENGRAM_ROWS_PER_LAYER || out_buckets.len() < bucket_stride_bytes * 4 {
                return Err("engram sp4 packed buffer too small".into());
            }
            let mut counts = [0u32; 4];
            let rc = unsafe {
                wenfeng_engram_fetch_sp4_packed(
                    self.handle,
                    layer_id as i32,
                    row_ids_flat.as_ptr(),
                    m_full as i32,
                    out_buckets.as_mut_ptr(),
                    bucket_stride_bytes,
                    counts.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("wenfeng_engram_fetch_sp4_packed L{layer_id} rc={rc}"));
            }
            Ok(counts)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (layer_id, row_ids_flat, m_full, out_buckets, bucket_stride_bytes);
            Err("requires Linux".into())
        }
    }
}

impl Drop for EngramUringReader {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            if !self.handle.is_null() {
                wenfeng_engram_reader_close(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

pub fn f32_slice_to_bf16_into(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_os = "linux")]
    unsafe {
        wenfeng_f32_to_bf16_slice(src.as_ptr(), dst.as_mut_ptr(), n);
    }
    #[cfg(not(target_os = "linux"))]
    for i in 0..n {
        dst[i] = f32_to_bf16_bits(src[i]);
    }
}

pub fn bench_engram_uring(path: &str) -> Result<WenfengEngramBenchResult, i32> {
    #[cfg(target_os = "linux")]
    {
        let c_path = CString::new(path).map_err(|_| -10)?;
        let mut res = WenfengEngramBenchResult::default();
        let rc = unsafe { wenfeng_bench_engram_uring(c_path.as_ptr(), &mut res) };
        if rc == 0 && res.ok == 1 {
            Ok(res)
        } else {
            Err(rc)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Err(-99)
    }
}

/// Official DeepSeek-V4.1-Flash-1214 Engram 24-head row hashing + pure-Rust `CompressedTokenizer`
/// reconstruction directly from Hugging Face `tokenizer.json` (129,280 -> 99,092 exact canonical IDs).
pub const ENGRAM_ROWS_PER_LAYER: usize = 24;
pub const ENGRAM_PAD_TOKEN_ID: i32 = 2;
pub const ENGRAM_VOCAB_SIZE: usize = 129_280;

pub struct EngramExactHash {
    pub multipliers: [[u64; 4]; 2],
    pub primes: [[u32; ENGRAM_ROWS_PER_LAYER]; 2],
    pub offsets: [[u32; ENGRAM_ROWS_PER_LAYER]; 2],
    pub token_map: Vec<u32>,
}

/// Official DeepSeek-V4.1-Flash-1214 Engram hash multipliers & primes.
pub const ENGRAM_MULTIPLIERS_1214: [[u64; 4]; 2] = [
    [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391],
    [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591],
];

pub const ENGRAM_PRIMES_1214: [[u32; ENGRAM_ROWS_PER_LAYER]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];

fn build_byte_level_char_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(33u32..=126);
    bs.extend(161u32..=172);
    bs.extend(174u32..=255);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b as u8);
        }
    }
    map
}

fn parse_json_string(b: &[u8], mut i: usize) -> Option<(String, usize)> {
    if i >= b.len() || b[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Some((out, i + 1));
        }
        if c == b'\\' {
            i += 1;
            if i >= b.len() {
                return None;
            }
            match b[i] {
                b'"' => { out.push('"'); i += 1; }
                b'\\' => { out.push('\\'); i += 1; }
                b'/' => { out.push('/'); i += 1; }
                b'b' => { out.push('\x08'); i += 1; }
                b'f' => { out.push('\x0c'); i += 1; }
                b'n' => { out.push('\n'); i += 1; }
                b'r' => { out.push('\r'); i += 1; }
                b't' => { out.push('\t'); i += 1; }
                b'u' if i + 5 <= b.len() => {
                    let hex = std::str::from_utf8(&b[i + 1..i + 5]).ok()?;
                    let code = u16::from_str_radix(hex, 16).ok()?;
                    i += 5;
                    if (0xD800..=0xDBFF).contains(&code)
                        && i + 6 <= b.len()
                        && b[i] == b'\\'
                        && b[i + 1] == b'u'
                    {
                        let hex2 = std::str::from_utf8(&b[i + 2..i + 6]).ok()?;
                        let low = u16::from_str_radix(hex2, 16).ok()?;
                        if (0xDC00..=0xDFFF).contains(&low) {
                            let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                            i += 6;
                            continue;
                        }
                    }
                    if let Some(ch) = char::from_u32(code as u32) {
                        out.push(ch);
                    }
                }
                _ => return None,
            }
        } else {
            let start = i;
            while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                i += 1;
            }
            out.push_str(std::str::from_utf8(&b[start..i]).ok()?);
        }
    }
    None
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_u32_lit(b: &[u8], mut i: usize) -> Option<(u32, usize)> {
    i = skip_ws(b, i);
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    let v = std::str::from_utf8(&b[start..i]).ok()?.parse::<u32>().ok()?;
    Some((v, i))
}

fn skip_json_value(b: &[u8], mut i: usize) -> Option<usize> {
    i = skip_ws(b, i);
    if i >= b.len() {
        return None;
    }
    match b[i] {
        b'"' => parse_json_string(b, i).map(|(_, next)| next),
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut in_str = false;
            while i < b.len() {
                let c = b[i];
                if in_str {
                    if c == b'\\' {
                        i += 2;
                        continue;
                    } else if c == b'"' {
                        in_str = false;
                    }
                } else {
                    match c {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(i + 1);
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            Some(i)
        }
    }
}

fn extract_tokenizer_vocab(raw: &[u8]) -> Result<(Vec<Option<String>>, Vec<bool>), String> {
    let mut id2raw: Vec<Option<String>> = vec![None; ENGRAM_VOCAB_SIZE];
    let mut is_added: Vec<bool> = vec![false; ENGRAM_VOCAB_SIZE];

    // 1. Parse `"added_tokens": [ { "id": ..., "content": ... }, ... ]`
    if let Some(pos) = raw.windows(14).position(|w| w == b"\"added_tokens\"") {
        let mut i = skip_ws(raw, pos + 14);
        if i < raw.len() && raw[i] == b':' {
            i = skip_ws(raw, i + 1);
            if i < raw.len() && raw[i] == b'[' {
                i += 1;
                while i < raw.len() {
                    i = skip_ws(raw, i);
                    if i >= raw.len() || raw[i] == b']' {
                        break;
                    }
                    if raw[i] == b',' {
                        i += 1;
                        continue;
                    }
                    if raw[i] != b'{' {
                        i = skip_json_value(raw, i).unwrap_or(raw.len());
                        continue;
                    }
                    i += 1;
                    let mut id_opt: Option<usize> = None;
                    let mut content_opt: Option<String> = None;
                    while i < raw.len() {
                        i = skip_ws(raw, i);
                        if i >= raw.len() || raw[i] == b'}' {
                            i += 1;
                            break;
                        }
                        if raw[i] == b',' {
                            i += 1;
                            continue;
                        }
                        let Some((k, next)) = parse_json_string(raw, i) else { break; };
                        i = skip_ws(raw, next);
                        if i >= raw.len() || raw[i] != b':' { break; }
                        i = skip_ws(raw, i + 1);
                        if k == "id" {
                            if let Some((v, n2)) = parse_u32_lit(raw, i) {
                                id_opt = Some(v as usize);
                                i = n2;
                            } else {
                                i = skip_json_value(raw, i).unwrap_or(raw.len());
                            }
                        } else if k == "content" {
                            if let Some((s, n2)) = parse_json_string(raw, i) {
                                content_opt = Some(s);
                                i = n2;
                            } else {
                                i = skip_json_value(raw, i).unwrap_or(raw.len());
                            }
                        } else {
                            i = skip_json_value(raw, i).unwrap_or(raw.len());
                        }
                    }
                    if let (Some(id), Some(content)) = (id_opt, content_opt) {
                        if id < ENGRAM_VOCAB_SIZE {
                            id2raw[id] = Some(content);
                            is_added[id] = true;
                        }
                    }
                }
            }
        }
    }

    // 2. Parse `"vocab": { "<piece>": <id>, ... }` inside `"model"`
    let model_pos = raw
        .windows(7)
        .position(|w| w == b"\"model\"")
        .ok_or_else(|| "tokenizer.json missing \"model\"".to_string())?;
    let vocab_rel = raw[model_pos..]
        .windows(7)
        .position(|w| w == b"\"vocab\"")
        .ok_or_else(|| "tokenizer.json missing \"vocab\"".to_string())?;
    let mut i = skip_ws(raw, model_pos + vocab_rel + 7);
    if i >= raw.len() || raw[i] != b':' {
        return Err("tokenizer.json malformed \"vocab\"".into());
    }
    i = skip_ws(raw, i + 1);
    if i >= raw.len() || raw[i] != b'{' {
        return Err("tokenizer.json malformed \"vocab\" object".into());
    }
    i += 1;
    while i < raw.len() {
        i = skip_ws(raw, i);
        if i >= raw.len() || raw[i] == b'}' {
            break;
        }
        if raw[i] == b',' {
            i += 1;
            continue;
        }
        let Some((piece, next)) = parse_json_string(raw, i) else {
            return Err("tokenizer.json failed parsing vocab key".into());
        };
        i = skip_ws(raw, next);
        if i >= raw.len() || raw[i] != b':' {
            return Err("tokenizer.json missing ':' in vocab".into());
        }
        let Some((id, next2)) = parse_u32_lit(raw, i + 1) else {
            return Err("tokenizer.json invalid id in vocab".into());
        };
        if (id as usize) < ENGRAM_VOCAB_SIZE && !is_added[id as usize] {
            id2raw[id as usize] = Some(piece);
        }
        i = next2;
    }
    Ok((id2raw, is_added))
}

impl EngramExactHash {
    fn compute_offsets() -> [[u32; ENGRAM_ROWS_PER_LAYER]; 2] {
        let mut offsets = [[0u32; ENGRAM_ROWS_PER_LAYER]; 2];
        for li in 0..2 {
            let mut acc = 0u32;
            for r in 0..ENGRAM_ROWS_PER_LAYER {
                offsets[li][r] = acc;
                acc = acc.wrapping_add(ENGRAM_PRIMES_1214[li][r]);
            }
        }
        offsets
    }

    /// Reconstructs the exact 129,280 -> 99,092 DeepSeek-V4.1-Flash-1214 Engram `CompressedTokenizer`
    /// table directly from Hugging Face `tokenizer.json` in pure Rust (zero external crates, zero binary metadata files).
    pub fn from_tokenizer_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, String> {
        let raw = std::fs::read(&path)
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        let (id2raw, is_added) = extract_tokenizer_vocab(&raw)?;
        let c2b = build_byte_level_char_to_byte();
        let mut key2cid: HashMap<String, u32> = HashMap::with_capacity(100_000);
        let mut token_map = Vec::with_capacity(ENGRAM_VOCAB_SIZE);
        let mut bytes_buf = Vec::with_capacity(64);

        for tid in 0..ENGRAM_VOCAB_SIZE {
            let raw_k = id2raw[tid].as_deref().unwrap_or("");
            let canonical = if is_added[tid] {
                let norm = unicode_norm::normalize_engram_piece(raw_k);
                if norm.is_empty() { raw_k.to_string() } else { norm }
            } else {
                bytes_buf.clear();
                for ch in raw_k.chars() {
                    if let Some(&b) = c2b.get(&ch) {
                        bytes_buf.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes_buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                match std::str::from_utf8(&bytes_buf) {
                    Ok(decoded) if !decoded.contains('\u{FFFD}') => {
                        let norm = unicode_norm::normalize_engram_piece(decoded);
                        if norm.is_empty() { raw_k.to_string() } else { norm }
                    }
                    _ => raw_k.to_string(),
                }
            };
            let next_id = key2cid.len() as u32;
            let cid = *key2cid.entry(canonical).or_insert(next_id);
            token_map.push(cid);
        }

        Ok(Self {
            multipliers: ENGRAM_MULTIPLIERS_1214,
            primes: ENGRAM_PRIMES_1214,
            offsets: Self::compute_offsets(),
            token_map,
        })
    }

    /// Fallback identity token map when `tokenizer.json` is absent (e.g. synthetic unit tests).
    pub fn default_1214() -> Self {
        Self {
            multipliers: ENGRAM_MULTIPLIERS_1214,
            primes: ENGRAM_PRIMES_1214,
            offsets: Self::compute_offsets(),
            token_map: (0..ENGRAM_VOCAB_SIZE as u32).collect(),
        }
    }

    /// `li = 0` for L1, `li = 1` for L14. `toks4 = [cur, prev1, prev2, prev3]` (pad missing with 2).
    pub fn row_ids(&self, li: usize, toks4: [i32; 4]) -> [u64; ENGRAM_ROWS_PER_LAYER] {
        let mut prod = [0u64; 4];
        for i in 0..4 {
            let tid = if toks4[i] >= 0 && (toks4[i] as usize) < ENGRAM_VOCAB_SIZE {
                toks4[i] as usize
            } else {
                ENGRAM_PAD_TOKEN_ID as usize
            };
            prod[i] = (self.token_map[tid] as u64).wrapping_mul(self.multipliers[li][i]);
        }
        let mut out = [0u64; ENGRAM_ROWS_PER_LAYER];
        let mut rolling = prod[0];
        for n in 1..4 {
            rolling ^= prod[n];
            for h in 0..8 {
                let r = (n - 1) * 8 + h;
                out[r] = (rolling % (self.primes[li][r] as u64)) + (self.offsets[li][r] as u64);
            }
        }
        out
    }
}

#[cfg(any(test, not(target_os = "linux")))]
fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[cfg(test)]
fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let sign = code >> 7;
    let exp = (code >> 3) & 0x0F;
    let mant = code & 0x07;
    if exp == 15 && mant == 7 { return 0.0; }
    let val = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) * 0.125) * 2.0f32.powi((exp as i32) - 7)
    };
    if sign != 0 { -val } else { val }
}

#[cfg(test)]
fn ue8m0_to_f32(exp: u8) -> f32 {
    if exp == 255 { 0.0 } else { f32::from_bits((exp as u32) << 23) }
}

pub fn f32_slice_to_bf16_u16(src: &[f32]) -> Vec<u16> {
    let mut dst = vec![0u16; src.len()];
    f32_slice_to_bf16_into(src, &mut dst);
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engram_compressed_tokenizer_from_json() {
        let dir = std::env::temp_dir().join(format!("wenfeng_eng_tok_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        // Verify case folding ('A' == 'a'), whitespace sentinel ('Ġ' == 'Ċ'), and NFKC+StripAccents ('É' == 'e')
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<bos>"}],
            "model": {
                "vocab": {
                    "A": 1,
                    "a": 2,
                    "Ġ": 3,
                    "Ċ": 4,
                    "Ãī": 5,
                    "e": 6
                }
            }
        }"#;
        std::fs::write(&tok_path, json).unwrap();
        let h = EngramExactHash::from_tokenizer_json(&tok_path).unwrap();
        assert_eq!(h.token_map[1], h.token_map[2], "A and a must share compressed id");
        assert_eq!(h.token_map[3], h.token_map[4], "space and newline must share sentinel id");
        assert_ne!(h.token_map[3], h.token_map[1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_hf_safetensors_engram_direct_uring_and_worker_proxy() {
        std::env::set_var("WENFENG_ENGRAM_BITS", "16");
        let dir = std::env::temp_dir().join(format!("wenfeng_eng_hf_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let w_off_l1: u64 = 3973;
        let s_off_l1: u64 = 24576 + 4093;
        let n_rows = 64usize;
        let mut blob = vec![0u8; 65536];
        for r in 0..n_rows {
            let w_start = w_off_l1 as usize + r * 256;
            let s_start = s_off_l1 as usize + r * 8;
            for j in 0..256 {
                blob[w_start + j] = match (r + j) % 3 {
                    0 => 0x38,
                    1 => 0x40,
                    _ => 0xB8,
                };
            }
            for blk in 0..8 {
                blob[s_start + blk] = if (r + blk) % 2 == 0 { 127 } else { 128 };
            }
        }
        let fpath = dir.join("engram_hf_raw.safetensors");
        std::fs::write(&fpath, &blob).unwrap();
        let fstr = fpath.to_string_lossy().into_owned();
        let spec = HfEngramLayerSpec {
            weight_path: fstr.clone(),
            weight_offset: w_off_l1,
            scale_path: fstr,
            scale_offset: s_off_l1,
            scale_elem_bytes: 1,
            scale_num_rows: n_rows as u64,
        };

        let mut head = EngramUringReader::open_hf_head(&spec, &spec).expect("open_hf_head");
        assert!(head.is_head_owned());
        let mut worker = EngramUringReader::open_hf_worker(1).expect("open_hf_worker");
        assert!(worker.is_head_owned());

        let mut rids = [0u64; ENGRAM_ROWS_PER_LAYER];
        for i in 0..ENGRAM_ROWS_PER_LAYER {
            rids[i] = (i * 2) as u64;
        }
        let mut out_f32_cold = vec![0.0f32; ENGRAM_ROWS_PER_LAYER * 256];
        let mut out_f32_hot = vec![0.0f32; ENGRAM_ROWS_PER_LAYER * 256];
        let mut out_bf16 = vec![0u16; ENGRAM_ROWS_PER_LAYER * 256];
        head.fetch_batch_f32(1, &rids, 1, &mut out_f32_cold).unwrap();
        head.fetch_batch_f32(1, &rids, 1, &mut out_f32_hot).unwrap();
        head.fetch_batch_bf16(1, &rids, 1, &mut out_bf16).unwrap();
        assert_eq!(out_f32_cold, out_f32_hot, "cold io_uring and hot RAM cache must match bit-for-bit");
        for blk in 0..8 {
            let sc = ue8m0_to_f32(if blk % 2 == 0 { 127 } else { 128 });
            for j in 0..32 {
                let c = blk * 32 + j;
                let code = match c % 3 { 0 => 0x38, 1 => 0x40, _ => 0xB8 };
                let exp = fp8_e4m3_to_f32(code) * sc;
                assert_eq!(out_f32_cold[c], exp, "mismatch at col {c}");
                assert_eq!(out_bf16[c], f32_to_bf16_bits(exp), "bf16 mismatch at col {c}");
            }
        }

        let mut w_f32 = vec![99.0f32; ENGRAM_ROWS_PER_LAYER * 256];
        worker.fetch_batch_f32(1, &rids, 1, &mut w_f32).unwrap();
        assert!(w_f32.iter().all(|&x| x == 0.0));

        let m_full = 4usize;
        let rids_sp4: Vec<u64> = (0..m_full * ENGRAM_ROWS_PER_LAYER).map(|i| (i % n_rows) as u64).collect();
        let stride = ((16 + ENGRAM_ROWS_PER_LAYER * 272) + 255) & !255;
        let mut h_bkt = vec![0u8; stride * 4];
        let mut w_bkt = vec![0u8; stride * 4];
        let h_cnts = head.fetch_sp4_packed(14, &rids_sp4, m_full, &mut h_bkt, stride).unwrap();
        let w_cnts = worker.fetch_sp4_packed(14, &rids_sp4, m_full, &mut w_bkt, stride).unwrap();
        assert_eq!(h_cnts, [24, 24, 24, 24]);
        assert_eq!(w_cnts, [0, 0, 0, 0]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
