//! Zero-Dependency Pure-Rust Hugging Face Safetensors Reader, `DS41PACK` Writer,
//! `CertInt8Head` (`DS41CI8H`) Generator, and `NZVIS1` Vision Packer.
//!
//! Enables external developers to:
//! 1. Boot `wenfeng serve` directly from unmodified Hugging Face `*.safetensors` (with 0-disk 200GbE
//! streaming from Head rank 0 to Workers rank 1..3), OR
//! 2. Run `wenfeng pack --hf-dir <hf> --out-dir <out>` to generate `.ds41` + `DS41CI8H` + `engram` + `vision_bf16.bin`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::{
    sha256_bytes, CertInt8Head, SectionKind, TensorDType, CERT_INT8_MAGIC, ENGRAM_PAGE_BYTES,
    ENGRAM_ROWS_PER_PAGE, ENGRAM_ROW_BYTES, PACK_ALIGN, PACK_HEADER_BYTES, PACK_MAGIC, PACK_VERSION,
    TENSOR_ENTRY_BYTES,
};

#[derive(Debug, Clone)]
pub struct StTensorMeta {
    pub shard_file: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_start: u64, // absolute byte offset inside shard file
    pub data_len: u64,
}

#[derive(Debug)]
pub struct SafetensorsIndex {
    pub dir: PathBuf,
    pub tensors: HashMap<String, StTensorMeta>,
    open_files: HashMap<String, File>,
}

// Minimal zero-crate JSON parser specifically for safetensors & index.json headers.
#[derive(Debug, Clone)]
enum MiniJson {
    Null,
    Bool,
    Num(i64),
    Str(String),
    Arr(Vec<MiniJson>),
    Obj(Vec<(String, MiniJson)>),
}

impl MiniJson {
    fn get(&self, key: &str) -> Option<&MiniJson> {
        if let MiniJson::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn as_str(&self) -> Option<&str> {
        if let MiniJson::Str(s) = self { Some(s.as_str()) } else { None }
    }
    fn as_u64(&self) -> Option<u64> {
        if let MiniJson::Num(n) = self { Some(*n as u64) } else { None }
    }
    fn as_arr(&self) -> Option<&[MiniJson]> {
        if let MiniJson::Arr(a) = self { Some(a.as_slice()) } else { None }
    }
    fn as_obj(&self) -> Option<&[(String, MiniJson)]> {
        if let MiniJson::Obj(o) = self { Some(o.as_slice()) } else { None }
    }
}

struct MiniParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> MiniParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse_val(&mut self) -> Result<MiniJson, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF in safetensors JSON".into());
        }
        match self.b[self.i] {
            b'"' => self.parse_str().map(MiniJson::Str),
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(MiniJson::Bool)
                } else {
                    Err("invalid token".into())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(MiniJson::Bool)
                } else {
                    Err("invalid token".into())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(MiniJson::Null)
                } else {
                    Err("invalid token".into())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected JSON byte 0x{c:02x} at {}", self.i)),
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap_or("0");
                        let code = u32::from_str_radix(hex, 16).unwrap_or(0xFFFD);
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        self.i += 4;
                    }
                    other => out.push(other as char),
                }
            } else {
                let start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                out.push_str(&String::from_utf8_lossy(&self.b[start..self.i]));
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<MiniJson, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len()
            && (self.b[self.i].is_ascii_digit() || matches!(self.b[self.i], b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap_or("0");
        if let Ok(v) = s.parse::<i64>() {
            Ok(MiniJson::Num(v))
        } else {
            let f = s.parse::<f64>().unwrap_or(0.0);
            Ok(MiniJson::Num(f as i64))
        }
    }
    fn parse_arr(&mut self) -> Result<MiniJson, String> {
        self.i += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b']' {
            self.i += 1;
            return Ok(MiniJson::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("unterminated array".into());
            }
            if self.b[self.i] == b',' {
                self.i += 1;
            } else if self.b[self.i] == b']' {
                self.i += 1;
                return Ok(MiniJson::Arr(arr));
            } else {
                return Err("expected ',' or ']'".into());
            }
        }
    }
    fn parse_obj(&mut self) -> Result<MiniJson, String> {
        self.i += 1;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b'}' {
            self.i += 1;
            return Ok(MiniJson::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b'"' {
                return Err("expected object key".into());
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let v = self.parse_val()?;
            pairs.push((k, v));
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("unterminated object".into());
            }
            if self.b[self.i] == b',' {
                self.i += 1;
            } else if self.b[self.i] == b'}' {
                self.i += 1;
                return Ok(MiniJson::Obj(pairs));
            } else {
                return Err("expected ',' or '}'".into());
            }
        }
    }
}

fn parse_mini_json(raw: &[u8]) -> Result<MiniJson, String> {
    let mut p = MiniParser { b: raw, i: 0 };
    p.parse_val()
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn fadvise_dontneed(_f: &File, _off: u64, _len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        unsafe {
            let _ = posix_fadvise(_f.as_raw_fd(), _off as i64, _len as i64, 4);
        }
    }
}

impl SafetensorsIndex {
    /// Returns true if `dir` looks like a Hugging Face safetensors directory.
    pub fn is_safetensors_dir<P: AsRef<Path>>(dir: P) -> bool {
        let d = dir.as_ref();
        if d.join("model.safetensors.index.json").exists() || d.join("model.safetensors").exists() {
            return true;
        }
        if let Ok(rd) = fs::read_dir(d) {
            for ent in rd.flatten() {
                if ent.path().extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    return true;
                }
            }
        }
        false
    }

    /// Opens either a single `.safetensors` file OR a directory of shards.
    pub fn open_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        if p.is_file() {
            let dir = p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let sname = p
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| format!("invalid safetensors file name: {}", p.display()))?
                .to_string();
            return Self::open_shards(dir, vec![sname]);
        }
        Self::open(p)
    }

    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let mut shard_names: Vec<String> = Vec::new();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let raw = fs::read(&idx_path).map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let j = parse_mini_json(&raw)?;
            let wm = j
                .get("weight_map")
                .and_then(|v| v.as_obj())
                .ok_or("model.safetensors.index.json missing weight_map")?;
            let mut uniq: BTreeMap<String, ()> = BTreeMap::new();
            for (_, v) in wm {
                if let Some(sn) = v.as_str() {
                    uniq.insert(sn.to_string(), ());
                }
            }
            shard_names.extend(uniq.into_keys());
        } else {
            let rd = fs::read_dir(&dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    if name.ends_with(".safetensors") {
                        shard_names.push(name.to_string());
                    }
                }
            }
            shard_names.sort();
        }
        if shard_names.is_empty() {
            return Err(format!("no .safetensors files found in {}", dir.display()));
        }
        Self::open_shards(dir, shard_names)
    }

    fn open_shards(dir: PathBuf, shard_names: Vec<String>) -> Result<Self, String> {

        let mut tensors = HashMap::new();
        for sname in &shard_names {
            let spath = dir.join(sname);
            let mut f = File::open(&spath).map_err(|e| format!("open {}: {e}", spath.display()))?;
            let mut len_b = [0u8; 8];
            f.read_exact(&mut len_b).map_err(|e| format!("read header len {sname}: {e}"))?;
            let hdr_len = u64::from_le_bytes(len_b) as usize;
            if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 {
                return Err(format!("invalid safetensors header length {hdr_len} in {sname}"));
            }
            let mut hdr_raw = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_raw).map_err(|e| format!("read header {sname}: {e}"))?;
            let j = parse_mini_json(&hdr_raw)?;
            let data_base = 8u64 + hdr_len as u64;
            if let Some(pairs) = j.as_obj() {
                for (tname, meta) in pairs {
                    if tname == "__metadata__" {
                        continue;
                    }
                    let dtype = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("U8").to_string();
                    let shape = meta
                        .get("shape")
                        .and_then(|v| v.as_arr())
                        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                        .unwrap_or_default();
                    let offs = meta.get("data_offsets").and_then(|v| v.as_arr()).ok_or("missing data_offsets")?;
                    if offs.len() < 2 {
                        continue;
                    }
                    let s = offs[0].as_u64().unwrap_or(0);
                    let e = offs[1].as_u64().unwrap_or(0);
                    tensors.insert(
                        tname.clone(),
                        StTensorMeta {
                            shard_file: sname.clone(),
                            dtype,
                            shape,
                            data_start: data_base + s,
                            data_len: e.saturating_sub(s),
                        },
                    );
                }
            }
        }
        Ok(Self {
            dir,
            tensors,
            open_files: HashMap::new(),
        })
    }

    /// Resolves a canonical WenFeng/DeepSeek tensor name against common Hugging Face prefixes/aliases
    /// (`model.*`, `self_attn.*`, `mlp.*`, `input_layernorm`, `weight_scale_inv`, `scale_inv`, `lm_head.weight`, etc.).
    pub fn resolve_name(&self, name: &str) -> Option<String> {
        if self.tensors.contains_key(name) {
            return Some(name.to_string());
        }
        let hf_style = name
            .replace(".attn.", ".self_attn.")
            .replace(".ffn.", ".mlp.")
            .replace(".attn_norm.", ".input_layernorm.")
            .replace(".ffn_norm.", ".post_attention_layernorm.");
        let cands = [
            format!("model.{name}"),
            hf_style.clone(),
            format!("model.{hf_style}"),
            name.replace("embed.weight", "model.embed_tokens.weight"),
            name.replace("norm.weight", "model.norm.weight"),
            name.replace("head.weight", "lm_head.weight"),
            name.replace(".markov_head.embed.weight", ".markov_head.markov_w1.weight"),
            name.replace(".markov_head.head.weight", ".markov_head.markov_w2.weight"),
            name.replace(".confidence_head.weight", ".confidence_head.proj.weight"),
            name.replace(".confidence_head.bias", ".confidence_head.proj.bias"),
            name.replace(".scale", ".weight_scale_inv"),
            name.replace(".scale", ".scale_inv"),
            format!("model.{}", name.replace(".scale", ".weight_scale_inv")),
            format!("model.{}", name.replace(".scale", ".scale_inv")),
            hf_style.replace(".scale", ".weight_scale_inv"),
            format!("model.{}", hf_style.replace(".scale", ".weight_scale_inv")),
            format!("model.{}", hf_style.replace(".scale", ".scale_inv")),
        ];
        for c in cands {
            if self.tensors.contains_key(&c) {
                return Some(c);
            }
        }
        None
    }

    pub fn has(&self, name: &str) -> bool {
        self.resolve_name(name).is_some()
    }

    pub fn meta(&self, name: &str) -> Result<StTensorMeta, String> {
        let key = self
            .resolve_name(name)
            .ok_or_else(|| format!("tensor not found in safetensors: {name}"))?;
        Ok(self.tensors[&key].clone())
    }

    fn read_range(&mut self, shard: &str, abs_off: u64, len: usize) -> Result<Vec<u8>, String> {
        if !self.open_files.contains_key(shard) {
            let f = File::open(self.dir.join(shard)).map_err(|e| format!("open shard {shard}: {e}"))?;
            self.open_files.insert(shard.to_string(), f);
        }
        let f = self.open_files.get_mut(shard).unwrap();
        f.seek(SeekFrom::Start(abs_off)).map_err(|e| format!("seek {shard}: {e}"))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| format!("read {shard}: {e}"))?;
        fadvise_dontneed(f, abs_off, len as u64);
        Ok(buf)
    }

    pub fn evict_open_shards(&mut self) {
        for f in self.open_files.values() {
            fadvise_dontneed(f, 0, 0);
        }
        self.open_files.clear();
    }

    pub fn read_raw(&mut self, name: &str) -> Result<(Vec<u8>, StTensorMeta), String> {
        let m = self.meta(name)?;
        let buf = self.read_range(&m.shard_file, m.data_start, m.data_len as usize)?;
        Ok((buf, m))
    }

    pub fn read_slice(&mut self, name: &str, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let m = self.meta(name)?;
        if off.saturating_add(len as u64) > m.data_len {
            return Err(format!("slice OOB for {name}: off={off} len={len} total={}", m.data_len));
        }
        self.read_range(&m.shard_file, m.data_start + off, len)
    }

    /// Reads tensor as tightly-packed BF16 bytes (auto-converting F16/F32 if needed).
    pub fn read_bf16(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let (raw, m) = self.read_raw(name)?;
        match m.dtype.as_str() {
            "BF16" => Ok(raw),
            "F16" => {
                let mut out = Vec::with_capacity(raw.len());
                for ch in raw.chunks_exact(2) {
                    let h = u16::from_le_bytes([ch[0], ch[1]]);
                    out.extend_from_slice(&f32_to_bf16(f16_to_f32(h)).to_le_bytes());
                }
                Ok(out)
            }
            "F32" => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                Ok(out)
            }
            other => Err(format!("cannot convert dtype {other} to BF16 for {name}")),
        }
    }

    /// Reads tensor as F32 Vec (auto-converting BF16/F16 if needed).
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (raw, m) = self.read_raw(name)?;
        match m.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            other => Err(format!("cannot convert dtype {other} to F32 for {name}")),
        }
    }

    /// Reads UE8M0 scale bytes (pass-through if U8/F8_E8M0, or exact exponent extraction if F32/BF16).
    pub fn read_scale_ue8m0(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let (raw, m) = self.read_raw(name)?;
        match m.dtype.as_str() {
            "U8" | "F8_E8M0" | "I8" => Ok(raw),
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs();
                    if v == 0.0 || !v.is_finite() { 127u8 } else { ((v.to_bits() >> 23) & 0xFF) as u8 }
                })
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| {
                    let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).abs();
                    if v == 0.0 || !v.is_finite() { 127u8 } else { ((v.to_bits() >> 23) & 0xFF) as u8 }
                })
                .collect()),
            other => Err(format!("unsupported scale dtype {other} for {name}")),
        }
    }
}

/// Computes an exact 0-ULP `CertInt8Head` (`DS41CI8H`) directly from a rank's BF16 LM-head slice
/// `[vocab_local, hidden_size]` — eliminates any dependency on external prebuilt `.bin` head files!
pub fn build_cert_int8_head_from_bf16(
    head_bf16: &[u8],
    rank: u32,
    world_size: u32,
    vocab_total: u32,
    vocab_local: usize,
    hidden_size: usize,
) -> Result<CertInt8Head, String> {
    if head_bf16.len() < vocab_local * hidden_size * 2 {
        return Err("head_bf16 buffer smaller than vocab_local * hidden_size * 2".into());
    }
    let mut w_int8 = vec![0i8; vocab_local * hidden_size];
    let mut row_scale = vec![0.0f32; vocab_local];
    let mut row_wnorm = vec![0.0f32; vocab_local];
    let mut row_bound = vec![0.0f32; vocab_local];

    for r in 0..vocab_local {
        let row_b = &head_bf16[r * hidden_size * 2..(r + 1) * hidden_size * 2];
        let mut amax = 0.0f32;
        let mut w_sq = 0.0f64;
        for c in 0..hidden_size {
            let v = bf16_to_f32(u16::from_le_bytes([row_b[c * 2], row_b[c * 2 + 1]]));
            amax = amax.max(v.abs());
            w_sq += (v as f64) * (v as f64);
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        let mut err_sq = 0.0f64;
        let dst = &mut w_int8[r * hidden_size..(r + 1) * hidden_size];
        for c in 0..hidden_size {
            let v = bf16_to_f32(u16::from_le_bytes([row_b[c * 2], row_b[c * 2 + 1]]));
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            dst[c] = q;
            let dq = (q as f64) * (sc as f64);
            let diff = (v as f64) - dq;
            err_sq += diff * diff;
        }
        row_scale[r] = sc;
        row_wnorm[r] = (w_sq.sqrt()) as f32;
        // Exact Cauchy-Schwarz residual L2 bound + tiny safety margin for FP32 rounding
        row_bound[r] = (err_sq.sqrt() * 1.001 + 1e-6) as f32;
    }

    Ok(CertInt8Head {
        rank,
        world_size,
        vocab_total,
        vocab_local,
        hidden_size,
        w_int8,
        row_scale,
        row_wnorm,
        row_bound,
    })
}

pub fn save_cert_int8_head<P: AsRef<Path>>(path: P, head: &CertInt8Head, vocab_start: u32) -> io::Result<()> {
    let mut f = File::create(path)?;
    let align64 = |v: u64| (v + 63) & !63;
    let w_off = 256u64;
    let sc_off = align64(w_off + head.w_int8.len() as u64);
    let wn_off = align64(sc_off + (head.vocab_local as u64) * 4);
    let bd_off = align64(wn_off + (head.vocab_local as u64) * 4);

    let mut hdr = [0u8; 256];
    hdr[0..8].copy_from_slice(CERT_INT8_MAGIC);
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&head.rank.to_le_bytes());
    hdr[16..20].copy_from_slice(&head.world_size.to_le_bytes());
    hdr[20..24].copy_from_slice(&head.vocab_total.to_le_bytes());
    hdr[24..28].copy_from_slice(&(head.vocab_local as u32).to_le_bytes());
    hdr[28..32].copy_from_slice(&vocab_start.to_le_bytes());
    hdr[32..36].copy_from_slice(&(head.hidden_size as u32).to_le_bytes());
    hdr[40..48].copy_from_slice(&w_off.to_le_bytes());
    hdr[48..56].copy_from_slice(&sc_off.to_le_bytes());
    hdr[56..64].copy_from_slice(&wn_off.to_le_bytes());
    hdr[64..72].copy_from_slice(&bd_off.to_le_bytes());
    f.write_all(&hdr)?;

    let w_u8: Vec<u8> = head.w_int8.iter().map(|&x| x as u8).collect();
    f.write_all(&w_u8)?;
    let pad_to = |file: &mut File, target: u64| -> io::Result<()> {
        let cur = file.stream_position()?;
        if target > cur {
            let z = vec![0u8; (target - cur) as usize];
            file.write_all(&z)?;
        }
        Ok(())
    };
    pad_to(&mut f, sc_off)?;
    for &v in &head.row_scale { f.write_all(&v.to_le_bytes())?; }
    pad_to(&mut f, wn_off)?;
    for &v in &head.row_wnorm { f.write_all(&v.to_le_bytes())?; }
    pad_to(&mut f, bd_off)?;
    for &v in &head.row_bound { f.write_all(&v.to_le_bytes())?; }
    Ok(())
}

/// Encodes `[rows * cols]` raw UE8M0 bytes into `DTYPE_SCALE_HYB` (exact lossless row mode 0).
pub fn encode_scale_hybrid_raw(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * (cols + 1));
    for r in 0..rows {
        out.push(0u8); // mode 0: exact raw UE8M0 row
        out.extend_from_slice(&raw[r * cols..(r + 1) * cols]);
    }
    out
}

/// Pure-Rust `DS41PACK` v1 writer (`rank{r}.ds41`) with 64 KiB alignment and exact SHA-256 digests.
pub struct Ds41PackWriter {
    rank: u32,
    world_size: u32,
    entries: Vec<(String, TensorDType, SectionKind, [u64; 4], u32, Vec<u8>, u64)>,
}

impl Ds41PackWriter {
    pub fn new(rank: u32, world_size: u32) -> Self {
        Self { rank, world_size, entries: Vec::new() }
    }

    pub fn push_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: TensorDType,
        section: SectionKind,
        shape: [u64; 4],
        ndim: u32,
        data: Vec<u8>,
        logical_nbytes: u64,
    ) {
        self.entries.push((name.into(), dtype, section, shape, ndim, data, logical_nbytes));
    }

    pub fn finish<P: AsRef<Path>>(self, path: P) -> io::Result<u64> {
        let mut f = File::create(path)?;
        let n = self.entries.len() as u64;
        let table_off = PACK_ALIGN;
        let table_bytes = n * (TENSOR_ENTRY_BYTES as u64);
        let align_up = |v: u64, a: u64| (v + a - 1) & !(a - 1);
        let data_off = align_up(table_off + table_bytes, PACK_ALIGN);

        let mut cur_off = data_off;
        let mut table_buf = vec![0u8; table_bytes as usize];
        let mut offsets = Vec::with_capacity(self.entries.len());

        for (i, (name, dtype, sec, shape, ndim, data, logical)) in self.entries.iter().enumerate() {
            let off = align_up(cur_off, 256);
            offsets.push(off);
            let sha = sha256_bytes(data);
            let rec = &mut table_buf[i * TENSOR_ENTRY_BYTES..(i + 1) * TENSOR_ENTRY_BYTES];
            let nb = name.as_bytes();
            let copy_n = nb.len().min(127);
            rec[0..copy_n].copy_from_slice(&nb[..copy_n]);
            let dtype_u32: u32 = match dtype {
                TensorDType::F32 => 0,
                TensorDType::Bf16 => 1,
                TensorDType::F8E4M3 => 2,
                TensorDType::F8E8M0 => 3,
                TensorDType::MxFp4I8 => 4,
                TensorDType::ScaleHyb => 5,
                TensorDType::Unknown(v) => *v,
            };
            let sec_u32: u32 = match sec {
                SectionKind::EmbedHead => 0,
                SectionKind::DenseAttn => 1,
                SectionKind::SharedFfn => 2,
                SectionKind::MoeExperts => 3,
                SectionKind::MhcNorms => 4,
                SectionKind::DsparkMtp => 5,
                SectionKind::VisionVit => 6,
                SectionKind::EngramProj => 7,
                SectionKind::Unknown(v) => *v,
            };
            rec[128..132].copy_from_slice(&dtype_u32.to_le_bytes());
            rec[132..136].copy_from_slice(&sec_u32.to_le_bytes());
            rec[136..140].copy_from_slice(&ndim.to_le_bytes());
            rec[144..152].copy_from_slice(&shape[0].to_le_bytes());
            rec[152..160].copy_from_slice(&shape[1].to_le_bytes());
            rec[160..168].copy_from_slice(&shape[2].to_le_bytes());
            rec[168..176].copy_from_slice(&shape[3].to_le_bytes());
            rec[176..184].copy_from_slice(&off.to_le_bytes());
            rec[184..192].copy_from_slice(&(data.len() as u64).to_le_bytes());
            rec[192..200].copy_from_slice(&logical.to_le_bytes());
            rec[200..232].copy_from_slice(&sha);
            cur_off = off + data.len() as u64;
        }
        let total_bytes = align_up(cur_off, PACK_ALIGN);
        let ckpt_sha = sha256_bytes(&table_buf);

        let mut hdr = [0u8; PACK_HEADER_BYTES];
        hdr[0..8].copy_from_slice(PACK_MAGIC);
        hdr[8..12].copy_from_slice(&PACK_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.rank.to_le_bytes());
        hdr[16..20].copy_from_slice(&self.world_size.to_le_bytes());
        hdr[24..32].copy_from_slice(&n.to_le_bytes());
        hdr[32..40].copy_from_slice(&table_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&data_off.to_le_bytes());
        hdr[48..56].copy_from_slice(&total_bytes.to_le_bytes());
        hdr[56..88].copy_from_slice(&ckpt_sha);

        f.write_all(&hdr)?;
        f.seek(SeekFrom::Start(table_off))?;
        f.write_all(&table_buf)?;
        for (idx, (_, _, _, _, _, data, _)) in self.entries.into_iter().enumerate() {
            f.seek(SeekFrom::Start(offsets[idx]))?;
            f.write_all(&data)?;
        }
        f.set_len(total_bytes)?;
        Ok(total_bytes)
    }
}

/// Packs the 266 BF16 vision tensors from Hugging Face Safetensors directly into an in-memory
/// `NZVIS1` buffer (zero disk writes — feeds straight into `nr_vision_load_from_mem`!).
/// Matches official DeepSeek-V4.1-Flash-1214 naming (`vision.blocks.{l}.attn.wqkv/wo.*`, `aligner.w1/w2.*`)
/// as well as fallback `vision_model.*` / `projector.layers.*` aliases.
pub fn pack_vision_bf16_to_vec(st: &mut SafetensorsIndex) -> Result<Option<Vec<u8>>, String> {
    let candidates = [
        ("vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias"),
        ("vision_model.patch_embedding.weight", "vision_model.patch_embedding.bias"),
    ];
    let Some((pw_k, pb_k)) = candidates.iter().find(|(a, _)| st.has(a)).copied() else {
        return Ok(None);
    };
    let read_first = |st: &mut SafetensorsIndex, keys: &[&str]| -> Result<Vec<u8>, String> {
        for &k in keys {
            if st.has(k) {
                return st.read_bf16(k);
            }
        }
        Err(format!("missing vision tensor (tried {:?})", keys))
    };
    let use_vm = pw_k.starts_with("vision_model.");
    let mut ordered: Vec<Vec<u8>> = Vec::with_capacity(266);
    ordered.push(st.read_bf16(pw_k)?);
    ordered.push(st.read_bf16(pb_k)?);
    for l in 0..32usize {
        if use_vm {
            let p = format!("vision_model.encoder.layers.{l}");
            for k in [
                format!("{p}.layer_norm1.weight"),
                format!("{p}.self_attn.qkv.weight"),
                format!("{p}.self_attn.qkv.bias"),
                format!("{p}.self_attn.proj.weight"),
                format!("{p}.self_attn.proj.bias"),
                format!("{p}.layer_norm2.weight"),
                format!("{p}.mlp.fc1.weight"),
                format!("{p}.mlp.fc2.weight"),
            ] {
                ordered.push(st.read_bf16(&k)?);
            }
        } else {
            let p = format!("vision.blocks.{l}");
            let k_wqkv_w = format!("{p}.attn.wqkv.weight");
            let k_qkv_w = format!("{p}.attn.qkv.weight");
            let k_wqkv_b = format!("{p}.attn.wqkv.bias");
            let k_qkv_b = format!("{p}.attn.qkv.bias");
            let k_wo_w = format!("{p}.attn.wo.weight");
            let k_proj_w = format!("{p}.attn.proj.weight");
            let k_wo_b = format!("{p}.attn.wo.bias");
            let k_proj_b = format!("{p}.attn.proj.bias");
            ordered.push(st.read_bf16(&format!("{p}.norm1.weight"))?);
            ordered.push(read_first(st, &[&k_wqkv_w, &k_qkv_w])?);
            ordered.push(read_first(st, &[&k_wqkv_b, &k_qkv_b])?);
            ordered.push(read_first(st, &[&k_wo_w, &k_proj_w])?);
            ordered.push(read_first(st, &[&k_wo_b, &k_proj_b])?);
            ordered.push(st.read_bf16(&format!("{p}.norm2.weight"))?);
            ordered.push(st.read_bf16(&format!("{p}.mlp.w1.weight"))?);
            ordered.push(st.read_bf16(&format!("{p}.mlp.w2.weight"))?);
        }
    }
    ordered.push(read_first(st, &["vision.norm.weight", "vision_model.post_layernorm.weight"])?);
    ordered.push(read_first(st, &["aligner.w1.weight", "aligner.layers.0.weight", "projector.layers.0.weight"])?);
    ordered.push(read_first(st, &["aligner.w1.bias", "aligner.layers.0.bias", "projector.layers.0.bias"])?);
    ordered.push(read_first(st, &["aligner.w2.weight", "aligner.layers.2.weight", "projector.layers.2.weight"])?);
    ordered.push(read_first(st, &["aligner.w2.bias", "aligner.layers.2.bias", "projector.layers.2.bias"])?);
    ordered.push(st.read_bf16("image_start")?);
    ordered.push(st.read_bf16("image_newline")?);
    ordered.push(st.read_bf16("image_end")?);
    if ordered.len() != 266 {
        return Err(format!("expected 266 vision tensors, got {}", ordered.len()));
    }
    let mut cur = 0u64;
    let mut offs = [0u64; 266];
    let mut lens = [0u64; 266];
    for (i, buf) in ordered.iter().enumerate() {
        cur = (cur + 255) & !255;
        offs[i] = cur;
        lens[i] = buf.len() as u64;
        cur += buf.len() as u64;
    }
    let total_data = (cur + 255) & !255;
    let mut out = vec![0u8; 8192 + total_data as usize];
    out[0..8].copy_from_slice(b"NZVIS1\0\0");
    out[8..16].copy_from_slice(&(266u64).to_le_bytes());
    out[16..24].copy_from_slice(&total_data.to_le_bytes());
    for i in 0..266 {
        out[24 + i * 16..24 + i * 16 + 8].copy_from_slice(&offs[i].to_le_bytes());
        out[24 + i * 16 + 8..24 + i * 16 + 16].copy_from_slice(&lens[i].to_le_bytes());
        let dst_off = 8192 + offs[i] as usize;
        out[dst_off..dst_off + ordered[i].len()].copy_from_slice(&ordered[i]);
    }
    st.evict_open_shards();
    Ok(Some(out))
}

/// Packs the 266 BF16 vision tensors from Hugging Face Safetensors directly into `NZVIS1` (`vision_bf16.bin`).
pub fn pack_vision_bf16_from_safetensors(
    st: &mut SafetensorsIndex,
    out_path: &Path,
) -> Result<bool, String> {
    let Some(buf) = pack_vision_bf16_to_vec(st)? else {
        return Ok(false);
    };
    fs::write(out_path, &buf).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(true)
}

/// Packs Hugging Face Engram embedding tables (`layers.{1,14}.engram.embed.weight` + `.scale`)
/// into 4-rank 4 KiB-aligned `O_DIRECT` `engram_L{1,14}_rank{r}.bin` shards (15 rows/page x 264 B).
pub fn pack_engram_shards_from_safetensors(
    st: &mut SafetensorsIndex,
    out_dir: &Path,
    world_size: usize,
) -> Result<usize, String> {
    let mut packed_files = 0usize;
    for &(lid, part_rows) in &[(1usize, 96_001_542u64), (14usize, 96_004_171u64)] {
        let w_key = format!("layers.{lid}.engram.embed.weight");
        let s_key = format!("layers.{lid}.engram.embed.scale");
        if !st.has(&w_key) || !st.has(&s_key) {
            continue;
        }
        let wm = st.meta(&w_key)?;
        let total_rows = wm.shape.first().copied().unwrap_or(0);
        for rank in 0..world_size {
            let start_row = (rank as u64) * part_rows;
            let end_row = if rank + 1 == world_size {
                total_rows
            } else {
                (start_row + part_rows).min(total_rows)
            };
            if start_row >= end_row {
                continue;
            }
            let local_rows = (end_row - start_row) as usize;
            let out_p = out_dir.join(format!("engram_L{lid}_rank{rank}.bin"));
            let mut f = File::create(&out_p).map_err(|e| format!("create {}: {e}", out_p.display()))?;
            let chunk_rows = ENGRAM_ROWS_PER_PAGE * 1024; // 15,360 rows = 4 MiB output chunk
            let mut page_buf = vec![0u8; ENGRAM_PAGE_BYTES * 1024];
            let mut r_off = 0usize;
            while r_off < local_rows {
                let take = (local_rows - r_off).min(chunk_rows);
                let g_start = start_row + r_off as u64;
                let wb = st.read_slice(&w_key, g_start * 256, take * 256)?;
                let sb = st.read_slice(&s_key, g_start * 8, take * 8)?;
                let n_pages = (take + ENGRAM_ROWS_PER_PAGE - 1) / ENGRAM_ROWS_PER_PAGE;
                let out_bytes = n_pages * ENGRAM_PAGE_BYTES;
                page_buf[..out_bytes].fill(0);
                for i in 0..take {
                    let pg = i / ENGRAM_ROWS_PER_PAGE;
                    let slot = i % ENGRAM_ROWS_PER_PAGE;
                    let dst = pg * ENGRAM_PAGE_BYTES + slot * ENGRAM_ROW_BYTES;
                    page_buf[dst..dst + 256].copy_from_slice(&wb[i * 256..(i + 1) * 256]);
                    page_buf[dst + 256..dst + 264].copy_from_slice(&sb[i * 8..(i + 1) * 8]);
                }
                f.write_all(&page_buf[..out_bytes]).map_err(|e| format!("write engram: {e}"))?;
                r_off += take;
            }
            packed_files += 1;
        }
        st.evict_open_shards();
    }
    Ok(packed_files)
}

/// Extracts `dspark_confidence_head.bin` (`5377` little-endian `f32` = `5376` weights + `1` bias)
/// from Hugging Face Safetensors (`mtp.2.confidence_head.proj.weight` or `mtp.2.confidence_head.weight`).
/// Official DeepSeek-V4.1-Flash-1214 checkpoints omit the bias tensor, so a missing bias is zero-padded (`0.0f32`).
pub fn pack_dspark_confidence_head_from_safetensors(
    st: &mut SafetensorsIndex,
    out_path: &Path,
) -> Result<bool, String> {
    let w_key = if st.has("mtp.2.confidence_head.proj.weight") {
        "mtp.2.confidence_head.proj.weight"
    } else if st.has("mtp.2.confidence_head.weight") {
        "mtp.2.confidence_head.weight"
    } else {
        return Ok(false);
    };
    let mut wf = st.read_f32(w_key)?;
    if st.has("mtp.2.confidence_head.proj.bias") {
        wf.extend_from_slice(&st.read_f32("mtp.2.confidence_head.proj.bias")?);
    } else if st.has("mtp.2.confidence_head.bias") {
        wf.extend_from_slice(&st.read_f32("mtp.2.confidence_head.bias")?);
    } else if wf.len() == 5376 {
        wf.push(0.0f32);
    }
    if wf.len() != 5377 {
        return Err(format!(
            "unexpected D-Spark confidence head length {} (expected 5377)",
            wf.len()
        ));
    }
    let mut raw = Vec::with_capacity(5377 * 4);
    for v in wf {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(out_path, raw).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(true)
}

/// Converts an unmodified Hugging Face DeepSeek-V4.1-Flash safetensors directory into
/// WenFeng's 4-rank `.ds41` + `DS41CI8H` + `engram` + `vision_bf16.bin` + `dspark_confidence_head.bin`.
pub fn pack_hf_dir_to_ds41<P: AsRef<Path>, Q: AsRef<Path>>(
    hf_dir: P,
    out_dir: Q,
    world_size: usize,
) -> Result<String, String> {
    let hf_dir = hf_dir.as_ref();
    let out_dir = out_dir.as_ref();
    if world_size != 4 {
        return Err("wenfeng pack currently targets TP4 (--world-size 4)".into());
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut st = SafetensorsIndex::open(hf_dir)?;

    // Copy tokenizer.json & config.json if present
    for fname in ["tokenizer.json", "config.json"] {
        let src = hf_dir.join(fname);
        if src.exists() {
            let _ = fs::copy(&src, out_dir.join(fname));
        }
    }

    // Optional vision_bf16.bin
    let vis_ok = pack_vision_bf16_from_safetensors(&mut st, &out_dir.join("vision_bf16.bin"))?;

    // Optional D-Spark confidence head (supports biasless official `mtp.2.confidence_head.proj.weight`)
    let _ = pack_dspark_confidence_head_from_safetensors(
        &mut st,
        &out_dir.join("dspark_confidence_head.bin"),
    )?;

    // Optional Engram shards
    let eng_files = pack_engram_shards_from_safetensors(&mut st, out_dir, world_size)?;

    // Copy all text / MTP tensors into rank{0..3}.ds41 (sharding head.weight by vocab/4 and
    // slicing experts cleanly while generating DS41CI8H per rank).
    let vocab_total = 129_280usize;
    let vocab_local = vocab_total / world_size;
    let hidden = 5120usize;

    for rank in 0..world_size {
        let mut pw = Ds41PackWriter::new(rank as u32, world_size as u32);
        let embed_b = st.read_bf16("embed.weight")?;
        let norm_b = st.read_bf16("norm.weight")?;
        let head_row_bytes = hidden * 2;
        let head_loc = st.read_slice(
            "head.weight",
            (rank * vocab_local * head_row_bytes) as u64,
            vocab_local * head_row_bytes,
        )?;
        let cert = build_cert_int8_head_from_bf16(
            &head_loc,
            rank as u32,
            world_size as u32,
            vocab_total as u32,
            vocab_local,
            hidden,
        )?;
        save_cert_int8_head(
            out_dir.join(format!("ds41_cert_int8_head_rank{rank}.bin")),
            &cert,
            (rank * vocab_local) as u32,
        )
        .map_err(|e| format!("save cert head rank{rank}: {e}"))?;

        let elen = embed_b.len() as u64;
        let nlen = norm_b.len() as u64;
        let hlen = head_loc.len() as u64;
        pw.push_tensor("embed.weight", TensorDType::Bf16, SectionKind::EmbedHead, [vocab_total as u64, hidden as u64, 0, 0], 2, embed_b, elen);
        pw.push_tensor("norm.weight", TensorDType::Bf16, SectionKind::EmbedHead, [hidden as u64, 0, 0, 0], 1, norm_b, nlen);
        pw.push_tensor("head.weight", TensorDType::Bf16, SectionKind::EmbedHead, [vocab_local as u64, hidden as u64, 0, 0], 2, head_loc, hlen);

        // Pack all other non-engram, non-vision tensors from safetensors
        let mut names: Vec<String> = st.tensors.keys().cloned().collect();
        names.sort();
        for tname in names {
            if tname.starts_with("vision")
                || tname.starts_with("aligner")
                || tname.starts_with("projector")
                || tname.contains(".engram.embed.")
                || tname == "embed.weight"
                || tname == "model.embed_tokens.weight"
                || tname == "norm.weight"
                || tname == "model.norm.weight"
                || tname == "head.weight"
                || tname == "lm_head.weight"
            {
                continue;
            }
            let (raw, meta) = st.read_raw(&tname)?;
            let canon = tname.strip_prefix("model.").unwrap_or(&tname).replace(".weight_scale_inv", ".scale");
            let mut shp = [0u64; 4];
            for (i, &d) in meta.shape.iter().take(4).enumerate() {
                shp[i] = d;
            }
            let is_scale = canon.ends_with(".scale");
            let (dtype, data, logical) = if is_scale {
                let rows = shp[0].max(1) as usize;
                let cols = shp[1].max(1) as usize;
                let ue8 = st.read_scale_ue8m0(&tname)?;
                let enc = encode_scale_hybrid_raw(&ue8, rows, cols);
                (TensorDType::ScaleHyb, enc, ue8.len() as u64)
            } else {
                let dt = match meta.dtype.as_str() {
                    "F32" => TensorDType::F32,
                    "BF16" | "F16" => TensorDType::Bf16,
                    "F8_E4M3" => TensorDType::F8E4M3,
                    "U8" => TensorDType::MxFp4I8,
                    _ => TensorDType::F8E4M3,
                };
                let d_out = if meta.dtype == "F16" { st.read_bf16(&tname)? } else { raw };
                let l = d_out.len() as u64;
                (dt, d_out, l)
            };
            let sec = if canon.starts_with("mtp.") {
                SectionKind::DsparkMtp
            } else if canon.contains(".experts.") {
                SectionKind::MoeExperts
            } else if canon.contains("shared_experts") {
                SectionKind::SharedFfn
            } else if canon.contains(".engram.") {
                SectionKind::EngramProj
            } else if canon.contains("norm") || canon.contains("hc_") || canon.contains("attn_sink") {
                SectionKind::MhcNorms
            } else {
                SectionKind::DenseAttn
            };
            pw.push_tensor(canon, dtype, sec, shp, meta.shape.len() as u32, data, logical);
        }
        let pack_p = out_dir.join(format!("rank{rank}.ds41"));
        pw.finish(&pack_p).map_err(|e| format!("write {}: {e}", pack_p.display()))?;
        st.evict_open_shards();
    }
    Ok(format!(
        "Packed 4x .ds41 + 4x DS41CI8H + {eng_files} engram shards + vision={vis_ok} into {}",
        out_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PackIndex;

    #[test]
    fn test_safetensors_read_and_cert_int8_and_ds41_roundtrip() {
        let dir = std::env::temp_dir().join(format!("wenfeng_st_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Build a synthetic valid .safetensors shard with a BF16 tensor and an F32 tensor
        let w_vals: [f32; 8] = [1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 0.0, 0.5];
        let mut bf16_bytes = Vec::new();
        for &v in &w_vals {
            bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut f32_bytes = Vec::new();
        for &v in &w_vals[..4] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = format!(
            "{{\"head.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,{}]}},\"norm.weight\":{{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[{},{}]}}}}",
            bf16_bytes.len(),
            bf16_bytes.len(),
            bf16_bytes.len() + f32_bytes.len()
        );
        let mut shard = Vec::new();
        shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        shard.extend_from_slice(hdr.as_bytes());
        shard.extend_from_slice(&bf16_bytes);
        shard.extend_from_slice(&f32_bytes);
        fs::write(dir.join("model.safetensors"), &shard).unwrap();

        let mut st = SafetensorsIndex::open(&dir).expect("open safetensors");
        assert!(st.has("head.weight"));
        let got_bf16 = st.read_bf16("head.weight").unwrap();
        assert_eq!(got_bf16, bf16_bytes);
        let got_f32 = st.read_f32("norm.weight").unwrap();
        assert_eq!(got_f32, &w_vals[..4]);

        // Cert-INT8 exact bound test
        let cert = build_cert_int8_head_from_bf16(&got_bf16, 0, 4, 8, 2, 4).unwrap();
        assert_eq!(cert.w_int8.len(), 8);
        assert!(cert.row_scale[0] > 0.0 && cert.row_bound[0] >= 0.0);
        let cert_p = dir.join("cert.bin");
        save_cert_int8_head(&cert_p, &cert, 0).unwrap();
        let loaded_cert = CertInt8Head::load(&cert_p).unwrap();
        assert_eq!(loaded_cert.w_int8, cert.w_int8);

        // DS41PACK write + PackIndex::open roundtrip
        let ds41_p = dir.join("rank0.ds41");
        let mut pw = Ds41PackWriter::new(0, 4);
        pw.push_tensor("head.weight", TensorDType::Bf16, SectionKind::EmbedHead, [2, 4, 0, 0], 2, got_bf16.clone(), 16);
        pw.finish(&ds41_p).unwrap();
        let idx = PackIndex::open(&ds41_p).unwrap();
        assert_eq!(idx.tensors.len(), 1);
        let entry = idx.find_tensor("head.weight").unwrap();
        assert_eq!(idx.read_tensor_raw(&ds41_p, entry).unwrap(), got_bf16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pack_vision_in_memory_and_official_deepseek_aliases() {
        let dir = std::env::temp_dir().join(format!("wenfeng_st_vis_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Build a synthetic HF safetensors shard with ALL 266 official DeepSeek-V4.1-Flash-1214 vision tensors
        // + official MTP/confidence/Engram/model.* aliases!
        let mut names: Vec<String> = vec![
            "vision.patch_embed.proj.weight".into(),
            "vision.patch_embed.proj.bias".into(),
        ];
        for l in 0..32usize {
            let p = format!("vision.blocks.{l}");
            for sfx in [
                "norm1.weight", "attn.wqkv.weight", "attn.wqkv.bias",
                "attn.wo.weight", "attn.wo.bias", "norm2.weight",
                "mlp.w1.weight", "mlp.w2.weight",
            ] {
                names.push(format!("{p}.{sfx}"));
            }
        }
        for k in [
            "vision.norm.weight", "aligner.w1.weight", "aligner.w1.bias",
            "aligner.w2.weight", "aligner.w2.bias", "image_start", "image_newline", "image_end",
            "mtp.2.markov_head.markov_w1.weight",
            "mtp.2.markov_head.markov_w2.weight",
            "mtp.2.confidence_head.proj.weight",
            "mtp.2.confidence_head.proj.bias",
            "model.layers.0.self_attn.wq_a.weight_scale_inv",
            "layers.1.engram.embed.weight",
            "layers.1.engram.embed.scale",
        ] {
            names.push(k.into());
        }

        let mut hdr = String::from("{");
        let mut payload = Vec::new();
        for (i, n) in names.iter().enumerate() {
            if i > 0 { hdr.push(','); }
            let start = payload.len();
            payload.extend_from_slice(&f32_to_bf16(1.0).to_le_bytes());
            payload.extend_from_slice(&f32_to_bf16(-0.5).to_le_bytes());
            let end = payload.len();
            hdr.push_str(&format!(
                "\"{n}\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        hdr.push('}');
        let mut shard = Vec::new();
        shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        shard.extend_from_slice(hdr.as_bytes());
        shard.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), &shard).unwrap();

        let mut st = SafetensorsIndex::open(&dir).expect("open vision safetensors");
        // Verify official alias resolution
        assert!(st.has("mtp.2.markov_head.embed.weight"));
        assert!(st.has("mtp.2.markov_head.head.weight"));
        assert!(st.has("mtp.2.confidence_head.weight"));
        assert!(st.has("mtp.2.confidence_head.bias"));
        assert!(st.has("layers.0.attn.wq_a.scale"));
        assert!(st.has("layers.1.engram.embed.weight"));

        // Verify zero-disk in-memory NZVIS1 builder (exact 266 tensors + magic + 256B alignment)
        let vis_buf = pack_vision_bf16_to_vec(&mut st).unwrap().expect("must detect 266 official vision tensors");
        assert_eq!(&vis_buf[0..8], b"NZVIS1\0\0");
        let n_tensors = u64::from_le_bytes(vis_buf[8..16].try_into().unwrap());
        let total_data = u64::from_le_bytes(vis_buf[16..24].try_into().unwrap());
        assert_eq!(n_tensors, 266);
        assert_eq!(vis_buf.len(), 8192 + total_data as usize);
        assert_eq!(total_data % 256, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pack_dspark_confidence_head_biasless_proj_weight() {
        let dir = std::env::temp_dir().join(format!("wenfeng_st_conf_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Official DeepSeek-V4.1-Flash-1214 stores [1, 5376] BF16 under `mtp.2.confidence_head.proj.weight` with no bias
        let mut payload = Vec::with_capacity(5376 * 2);
        for i in 0..5376usize {
            let val = if i == 0 { 0.25f32 } else if i == 5375 { -0.5f32 } else { 0.0f32 };
            payload.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
        }
        let hdr = format!(
            "{{\"mtp.2.confidence_head.proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[1,5376],\"data_offsets\":[0,{}]}}}}"
            , payload.len()
        );
        let mut shard = Vec::new();
        shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        shard.extend_from_slice(hdr.as_bytes());
        shard.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), &shard).unwrap();

        let mut st = SafetensorsIndex::open(&dir).expect("open safetensors");
        let out_bin = dir.join("dspark_confidence_head.bin");
        let wrote = pack_dspark_confidence_head_from_safetensors(&mut st, &out_bin).unwrap();
        assert!(wrote, "must write dspark_confidence_head.bin when bias tensor is absent");
        let raw = fs::read(&out_bin).unwrap();
        assert_eq!(raw.len(), 5377 * 4);
        let f0 = f32::from_le_bytes(raw[0..4].try_into().unwrap());
        let f5375 = f32::from_le_bytes(raw[5375 * 4..5376 * 4].try_into().unwrap());
        let fbias = f32::from_le_bytes(raw[5376 * 4..5377 * 4].try_into().unwrap());
        assert_eq!(f0, 0.25f32);
        assert_eq!(f5375, -0.5f32);
        assert_eq!(fbias, 0.0f32);

        let _ = fs::remove_dir_all(&dir);
    }
}
