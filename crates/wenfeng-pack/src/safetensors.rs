//! Zero-Dependency Pure-Rust Hugging Face `*.safetensors` Direct Reader,
//! On-the-Fly In-Memory 0-ULP `CertInt8Head` Builder, and Zero-Disk `WFVIS1` Vision Packager.
//!
//! WenFeng boots directly from unmodified Hugging Face `*.safetensors` checkpoints with
//! 200GbE zero-disk streaming from Head (rank 0) to Workers (ranks 1..3) — zero custom disk packs!

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::CertInt8Head;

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
        if let MiniJson::Num(n) = self {
            (*n >= 0).then_some(*n as u64)
        } else {
            None
        }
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
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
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
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        if s.is_empty() {
            return Err("empty JSON number".into());
        }
        if let Ok(v) = s.parse::<i64>() {
            Ok(MiniJson::Num(v))
        } else {
            let f = s.parse::<f64>().map_err(|_| format!("invalid JSON number: {s}"))?;
            if !f.is_finite() {
                return Err(format!("non-finite JSON number: {s}"));
            }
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
            if !spath.exists() {
                return Err(format!(
                    "missing Hugging Face safetensors shard {} (checkpoint download incomplete?)",
                    spath.display()
                ));
            }
            let mut f = File::open(&spath).map_err(|e| format!("open {}: {e}", spath.display()))?;
            let file_len = f.metadata().map_err(|e| format!("stat {}: {e}", spath.display()))?.len();
            let mut len_b = [0u8; 8];
            f.read_exact(&mut len_b).map_err(|e| format!("read header len {sname}: {e}"))?;
            let hdr_len_u64 = u64::from_le_bytes(len_b);
            if hdr_len_u64 == 0 || hdr_len_u64 > 256 * 1024 * 1024 {
                return Err(format!("invalid safetensors header length {hdr_len_u64} in {sname}"));
            }
            let data_base = 8u64
                .checked_add(hdr_len_u64)
                .ok_or_else(|| format!("safetensors header length overflow in {sname}"))?;
            if data_base > file_len {
                return Err(format!(
                    "safetensors header length {data_base} exceeds file length {file_len} in {sname}"
                ));
            }
            let mut hdr_raw = vec![0u8; hdr_len_u64 as usize];
            f.read_exact(&mut hdr_raw).map_err(|e| format!("read header {sname}: {e}"))?;
            let j = parse_mini_json(&hdr_raw)?;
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
                    if offs.len() != 2 {
                        return Err(format!("invalid data_offsets length for {tname} in {sname}"));
                    }
                    let s = offs[0]
                        .as_u64()
                        .ok_or_else(|| format!("invalid start data_offset for {tname} in {sname}"))?;
                    let e = offs[1]
                        .as_u64()
                        .ok_or_else(|| format!("invalid end data_offset for {tname} in {sname}"))?;
                    if e < s {
                        return Err(format!(
                            "inverted data_offsets [{s}, {e}] for {tname} in {sname}"
                        ));
                    }
                    let abs_start = data_base
                        .checked_add(s)
                        .ok_or_else(|| format!("data_offset overflow for {tname} in {sname}"))?;
                    let abs_end = data_base
                        .checked_add(e)
                        .ok_or_else(|| format!("data_offset end overflow for {tname} in {sname}"))?;
                    if abs_end > file_len {
                        return Err(format!(
                            "tensor {tname} byte range [{abs_start}, {abs_end}) exceeds shard length {file_len} in {sname}"
                        ));
                    }
                    tensors.insert(
                        tname.clone(),
                        StTensorMeta {
                            shard_file: sname.clone(),
                            dtype,
                            shape,
                            data_start: abs_start,
                            data_len: e - s,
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

    /// Pre-opens the shard files referenced by `tensor_names` so multi-threaded `pread` can run lock-free.
    pub fn ensure_shards_open(&mut self, tensor_names: &[String]) -> Result<(), String> {
        for name in tensor_names {
            let m = self.meta(name)?;
            if !self.open_files.contains_key(&m.shard_file) {
                let f = File::open(self.dir.join(&m.shard_file))
                    .map_err(|e| format!("open shard {}: {e}", m.shard_file))?;
                self.open_files.insert(m.shard_file, f);
            }
        }
        Ok(())
    }

    /// Lock-free thread-safe `pread` (`FileExt::read_at`) directly into a reusable caller buffer
    /// (avoids repeated `mmap`/zero-page-fault/`munmap` kernel churn across 46,080 expert tensors).
    pub fn read_raw_pread_into(&self, name: &str, buf: &mut Vec<u8>) -> Result<StTensorMeta, String> {
        let m = self.meta(name)?;
        let f = self
            .open_files
            .get(&m.shard_file)
            .ok_or_else(|| format!("shard {} not pre-opened for pread", m.shard_file))?;
        let len = m.data_len as usize;
        buf.clear();
        if buf.capacity() < len {
            buf.reserve(len - buf.capacity());
        }
        buf.resize(len, 0u8);
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut got = 0usize;
            while got < len {
                let n = f
                    .read_at(&mut buf[got..], m.data_start + got as u64)
                    .map_err(|e| format!("pread {}: {e}", m.shard_file))?;
                if n == 0 {
                    return Err(format!("unexpected EOF preading {} ({got}/{len})", m.shard_file));
                }
                got += n;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = f;
            return Err("read_raw_pread_into requires Unix pread".into());
        }
        Ok(m)
    }

    /// Lock-free thread-safe `pread` (`FileExt::read_at`) of a tensor from an already-opened shard.
    pub fn read_raw_pread(&self, name: &str) -> Result<(Vec<u8>, StTensorMeta), String> {
        let mut buf = Vec::new();
        let m = self.read_raw_pread_into(name, &mut buf)?;
        Ok((buf, m))
    }

    /// Lock-free thread-safe `pread` of a UE8M0 scale tensor into reusable caller buffers.
    pub fn read_scale_ue8m0_pread_into(
        &self,
        name: &str,
        raw_buf: &mut Vec<u8>,
        out_buf: &mut Vec<u8>,
    ) -> Result<(), String> {
        let m = self.read_raw_pread_into(name, raw_buf)?;
        out_buf.clear();
        match m.dtype.as_str() {
            "U8" | "F8_E8M0" | "I8" => {
                out_buf.extend_from_slice(raw_buf);
                Ok(())
            }
            "F32" => {
                out_buf.reserve(raw_buf.len() / 4);
                for c in raw_buf.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs();
                    out_buf.push(if v == 0.0 || !v.is_finite() { 127u8 } else { ((v.to_bits() >> 23) & 0xFF) as u8 });
                }
                Ok(())
            }
            "BF16" => {
                out_buf.reserve(raw_buf.len() / 2);
                for c in raw_buf.chunks_exact(2) {
                    let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).abs();
                    out_buf.push(if v == 0.0 || !v.is_finite() { 127u8 } else { ((v.to_bits() >> 23) & 0xFF) as u8 });
                }
                Ok(())
            }
            other => Err(format!("unsupported scale dtype {other} for {name}")),
        }
    }

    /// Lock-free thread-safe `pread` of a UE8M0 scale tensor.
    pub fn read_scale_ue8m0_pread(&self, name: &str) -> Result<Vec<u8>, String> {
        let mut raw = Vec::new();
        let mut out = Vec::new();
        self.read_scale_ue8m0_pread_into(name, &mut raw, &mut out)?;
        Ok(out)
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

/// Computes an exact 0-ULP in-memory `CertInt8Head` directly from a rank's BF16 LM-head slice
/// `[vocab_local, hidden_size]` — zero external prebuilt files required!
pub fn build_cert_int8_head_from_bf16(
    head_bf16: &[u8],
    rank: u32,
    world_size: u32,
    vocab_total: u32,
    vocab_local: usize,
    hidden_size: usize,
) -> Result<CertInt8Head, String> {
    let total_elems = vocab_local
        .checked_mul(hidden_size)
        .ok_or_else(|| "vocab_local * hidden_size overflow".to_string())?;
    let need_bytes = total_elems
        .checked_mul(2)
        .ok_or_else(|| "head_bf16 byte size overflow".to_string())?;
    if head_bf16.len() < need_bytes {
        return Err("head_bf16 buffer smaller than vocab_local * hidden_size * 2".into());
    }
    let mut w_int8 = vec![0i8; total_elems];
    let mut row_scale = vec![0.0f32; vocab_local];
    let mut row_wnorm = vec![0.0f32; vocab_local];
    let mut row_bound = vec![0.0f32; vocab_local];

    for r in 0..vocab_local {
        let row_b = &head_bf16[r * hidden_size * 2..(r + 1) * hidden_size * 2];
        let mut amax = 0.0f32;
        let mut w_sq = 0.0f64;
        for c in 0..hidden_size {
            let v = bf16_to_f32(u16::from_le_bytes([row_b[c * 2], row_b[c * 2 + 1]]));
            if !v.is_finite() {
                return Err(format!("non-finite BF16 weight in lm_head row={r} col={c}"));
            }
            let av = v.abs();
            if av > amax {
                amax = av;
            }
            w_sq += (v as f64) * (v as f64);
        }
        // Guard subnormal amax so sc > 0 and inv = 1/sc stays strictly finite!
        let sc = if amax > 0.0 { (amax / 127.0).max(f32::MIN_POSITIVE) } else { 1.0 };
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

/// Packs the 266 BF16 vision tensors from Hugging Face Safetensors directly into an in-memory
/// `WFVIS1` buffer (zero disk writes — feeds straight into `nr_vision_load_from_mem`!).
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
    out[0..8].copy_from_slice(b"WFVIS1\0\0");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_read_and_in_memory_cert_int8() {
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

        // Pure in-memory Cert-INT8 exact bound test (zero proprietary disk files)
        let cert = build_cert_int8_head_from_bf16(&got_bf16, 0, 4, 8, 2, 4).unwrap();
        assert_eq!(cert.w_int8.len(), 8);
        assert!(cert.row_scale[0] > 0.0 && cert.row_bound[0] >= 0.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pack_vision_in_memory_and_official_deepseek_aliases() {
        let dir = std::env::temp_dir().join(format!("wenfeng_st_vis_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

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
        assert!(st.has("mtp.2.markov_head.embed.weight"));
        assert!(st.has("mtp.2.markov_head.head.weight"));
        assert!(st.has("mtp.2.confidence_head.weight"));
        assert!(st.has("mtp.2.confidence_head.bias"));
        assert!(st.has("layers.0.attn.wq_a.scale"));
        assert!(st.has("layers.1.engram.embed.weight"));

        // Verify zero-disk in-memory WFVIS1 builder (exact 266 tensors + magic + 256B alignment)
        let vis_buf = pack_vision_bf16_to_vec(&mut st).unwrap().expect("must detect 266 official vision tensors");
        assert_eq!(&vis_buf[0..8], b"WFVIS1\0\0");
        let n_tensors = u64::from_le_bytes(vis_buf[8..16].try_into().unwrap());
        let total_data = u64::from_le_bytes(vis_buf[16..24].try_into().unwrap());
        assert_eq!(n_tensors, 266);
        assert_eq!(vis_buf.len(), 8192 + total_data as usize);
        assert_eq!(total_data % 256, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
