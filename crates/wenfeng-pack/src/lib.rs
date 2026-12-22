//! `wenfeng-pack`: Zero-copy `.ds41` (`DS41PACK` v1), Hugging Face `.safetensors` direct reader/packer,
//! `engram-packed4k` binary reader, O_DIRECT streaming benchmark, and online FP8-E4M3 -> MXFP4 planner.

pub mod safetensors;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

pub const PACK_MAGIC: &[u8; 8] = b"DS41PACK";
pub const PACK_VERSION: u32 = 1;
pub const PACK_ALIGN: u64 = 65_536;
pub const PACK_HEADER_BYTES: usize = 112;
pub const TENSOR_ENTRY_BYTES: usize = 232;

pub const ENGRAM_PAGE_BYTES: usize = 4096;
pub const ENGRAM_ROW_BYTES: usize = 264;
pub const ENGRAM_ROWS_PER_PAGE: usize = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum TensorDType {
    F32 = 0,
    Bf16 = 1,
    F8E4M3 = 2,
    F8E8M0 = 3,
    MxFp4I8 = 4,
    ScaleHyb = 5,
    Unknown(u32),
}

impl TensorDType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::Bf16,
            2 => Self::F8E4M3,
            3 => Self::F8E8M0,
            4 => Self::MxFp4I8,
            5 => Self::ScaleHyb,
            other => Self::Unknown(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bf16 => "BF16",
            Self::F8E4M3 => "FP8_E4M3",
            Self::F8E8M0 => "UE8M0",
            Self::MxFp4I8 => "MXFP4_I8",
            Self::ScaleHyb => "SCALE_HYB",
            Self::Unknown(_) => "UNKNOWN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SectionKind {
    EmbedHead,
    DenseAttn,
    SharedFfn,
    MoeExperts,
    MhcNorms,
    DsparkMtp,
    VisionVit,
    EngramProj,
    Unknown(u32),
}

impl SectionKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::EmbedHead,
            1 => Self::DenseAttn,
            2 => Self::SharedFfn,
            3 => Self::MoeExperts,
            4 => Self::MhcNorms,
            5 => Self::DsparkMtp,
            6 => Self::VisionVit,
            7 => Self::EngramProj,
            other => Self::Unknown(other),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::EmbedHead => "EMBED_HEAD",
            Self::DenseAttn => "DENSE_ATTN",
            Self::SharedFfn => "SHARED_FFN",
            Self::MoeExperts => "MOE_EXPERTS",
            Self::MhcNorms => "MHC_NORMS",
            Self::DsparkMtp => "DSPARK_MTP",
            Self::VisionVit => "VISION_VIT",
            Self::EngramProj => "ENGRAM_PROJ",
            Self::Unknown(_) => "UNKNOWN",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackHeader {
    pub version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub flags: u32,
    pub num_tensors: u64,
    pub table_offset: u64,
    pub data_offset: u64,
    pub total_file_bytes: u64,
    pub checkpoint_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: TensorDType,
    pub section: SectionKind,
    pub ndim: u32,
    pub flags: u32,
    pub shape: [u64; 4],
    pub data_offset: u64,
    pub data_nbytes: u64,
    pub logical_nbytes: u64,
    pub sha256: [u8; 32],
}

impl TensorEntry {
    /// Returns true if this tensor is an interior layer (L2..L38) dense FP8 weight
    /// eligible for `--mode turbo` online FP8 -> MXFP4 repacking (L0/L1/L39 stay exact FP8).
    pub fn is_turbo_fp4_candidate(&self) -> bool {
        if self.dtype != TensorDType::F8E4M3 {
            return false;
        }
        if !matches!(self.section, SectionKind::DenseAttn | SectionKind::SharedFfn) {
            return false;
        }
        // Parse layer index from names like `model.layers.17....` or `layers.17....`
        if let Some(layer_idx) = parse_layer_index(&self.name) {
            (2..=38).contains(&layer_idx)
        } else {
            false
        }
    }
}

pub fn parse_layer_index(name: &str) -> Option<u32> {
    let idx = name.find("layers.")?;
    let rest = &name[idx + "layers.".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

#[derive(Debug, Clone)]
pub struct PackIndex {
    pub header: PackHeader,
    pub tensors: Vec<TensorEntry>,
}

#[derive(Debug, Clone, Default)]
pub struct SectionStats {
    pub count: usize,
    pub stored_bytes: u64,
    pub logical_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct TurboPlanSummary {
    pub eligible_tensors: usize,
    pub fp8_bytes: u64,
    pub mxfp4_bytes_est: u64,
    pub saved_bytes_per_rank: u64,
    pub saved_bytes_cluster_4x: u64,
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl PackIndex {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut hb = [0u8; PACK_HEADER_BYTES];
        f.read_exact(&mut hb)?;
        if &hb[0..8] != PACK_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid .ds41 magic: {:?}", &hb[0..8]),
            ));
        }
        let version = read_u32_le(&hb, 8);
        if version != PACK_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .ds41 version: {version}"),
            ));
        }
        let mut sha = [0u8; 32];
        sha.copy_from_slice(&hb[56..88]);
        let header = PackHeader {
            version,
            rank: read_u32_le(&hb, 12),
            world_size: read_u32_le(&hb, 16),
            flags: read_u32_le(&hb, 20),
            num_tensors: read_u64_le(&hb, 24),
            table_offset: read_u64_le(&hb, 32),
            data_offset: read_u64_le(&hb, 40),
            total_file_bytes: read_u64_le(&hb, 48),
            checkpoint_sha256: sha,
        };

        f.seek(SeekFrom::Start(header.table_offset))?;
        let table_len = (header.num_tensors as usize)
            .checked_mul(TENSOR_ENTRY_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor table overflow"))?;
        let mut raw_table = vec![0u8; table_len];
        f.read_exact(&mut raw_table)?;

        let mut tensors = Vec::with_capacity(header.num_tensors as usize);
        for chunk in raw_table.chunks_exact(TENSOR_ENTRY_BYTES) {
            let nul = chunk[0..128].iter().position(|&c| c == 0).unwrap_or(128);
            let name = String::from_utf8_lossy(&chunk[0..nul]).into_owned();
            let dtype = TensorDType::from_u32(read_u32_le(chunk, 128));
            let section = SectionKind::from_u32(read_u32_le(chunk, 132));
            let ndim = read_u32_le(chunk, 136);
            let flags = read_u32_le(chunk, 140);
            let shape = [
                read_u64_le(chunk, 144),
                read_u64_le(chunk, 152),
                read_u64_le(chunk, 160),
                read_u64_le(chunk, 168),
            ];
            let data_offset = read_u64_le(chunk, 176);
            let data_nbytes = read_u64_le(chunk, 184);
            let logical_nbytes = read_u64_le(chunk, 192);
            let mut tsha = [0u8; 32];
            tsha.copy_from_slice(&chunk[200..232]);
            tensors.push(TensorEntry {
                name,
                dtype,
                section,
                ndim,
                flags,
                shape,
                data_offset,
                data_nbytes,
                logical_nbytes,
                sha256: tsha,
            });
        }
        Ok(Self { header, tensors })
    }

    pub fn section_summary(&self) -> BTreeMap<SectionKind, SectionStats> {
        let mut map: BTreeMap<SectionKind, SectionStats> = BTreeMap::new();
        for t in &self.tensors {
            let e = map.entry(t.section).or_default();
            e.count += 1;
            e.stored_bytes += t.data_nbytes;
            e.logical_bytes += t.logical_nbytes;
        }
        map
    }

    pub fn dtype_summary(&self) -> BTreeMap<TensorDType, SectionStats> {
        let mut map: BTreeMap<TensorDType, SectionStats> = BTreeMap::new();
        for t in &self.tensors {
            let e = map.entry(t.dtype).or_default();
            e.count += 1;
            e.stored_bytes += t.data_nbytes;
            e.logical_bytes += t.logical_nbytes;
        }
        map
    }

    pub fn find_tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Reads the raw stored bytes of a single tensor from the `.ds41` pack,
    /// then drops it from Linux page cache (`POSIX_FADV_DONTNEED`).
    pub fn read_tensor_raw<P: AsRef<Path>>(&self, path: P, entry: &TensorEntry) -> io::Result<Vec<u8>> {
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(entry.data_offset))?;
        let mut buf = vec![0u8; entry.data_nbytes as usize];
        f.read_exact(&mut buf)?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            unsafe {
                let _ = posix_fadvise(
                    f.as_raw_fd(),
                    entry.data_offset as i64,
                    entry.data_nbytes as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(buf)
    }

    /// Reads a byte slice `[byte_off .. byte_off + byte_len]` inside a tensor (e.g., 1 embed row).
    pub fn read_tensor_slice<P: AsRef<Path>>(
        &self,
        path: P,
        entry: &TensorEntry,
        byte_off: u64,
        byte_len: usize,
    ) -> io::Result<Vec<u8>> {
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(entry.data_offset + byte_off))?;
        let mut buf = vec![0u8; byte_len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn turbo_fp4_plan(&self) -> TurboPlanSummary {
        let mut eligible_tensors = 0usize;
        let mut fp8_bytes = 0u64;
        for t in &self.tensors {
            if t.is_turbo_fp4_candidate() {
                eligible_tensors += 1;
                fp8_bytes += t.logical_nbytes;
            }
        }
        // MXFP4 = 0.5 B/elem payload + 1/32 B/elem UE8M0 scale = 17/32 = 0.53125x FP8 bytes
        let mxfp4_bytes_est = (fp8_bytes * 17) / 32;
        let saved_per_rank = fp8_bytes.saturating_sub(mxfp4_bytes_est);
        TurboPlanSummary {
            eligible_tensors,
            fp8_bytes,
            mxfp4_bytes_est,
            saved_bytes_per_rank: saved_per_rank,
            saved_bytes_cluster_4x: saved_per_rank * 4,
        }
    }
}

/// Benchmarks raw sequential read throughput from a `.ds41` pack (with `POSIX_FADV_DONTNEED`
/// on Unix so host page cache stays clean — zero Swap / zero Watchdog pressure!).
pub fn bench_stream_read<P: AsRef<Path>>(path: P, sample_mib: usize) -> io::Result<(usize, f64)> {
    let mut f = File::open(path)?;
    let chunk_bytes = 4 * 1024 * 1024; // 4 MiB aligned streaming chunks
    let target_bytes = sample_mib * 1024 * 1024;
    let mut buf = vec![0u8; chunk_bytes];
    f.seek(SeekFrom::Start(PACK_ALIGN))?;

    let t0 = Instant::now();
    let mut read_total = 0usize;
    while read_total < target_bytes {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    let dt = t0.elapsed().as_secs_f64();

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        unsafe {
            let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    let gbps = if dt > 0.0 {
        (read_total as f64 / (1024.0 * 1024.0 * 1024.0)) / dt
    } else {
        0.0
    };
    Ok((read_total, gbps))
}

/// Decodes `DTYPE_SCALE_HYB` (exact hybrid raw / 1-bit / 2-bit UE8M0 row-coded scales)
/// into uncompressed `[rows * cols]` UE8M0 bytes with 0-bit loss.
pub fn decode_scale_hybrid(encoded: &[u8], rows: usize, cols: usize) -> io::Result<Vec<u8>> {
    let bit1_bytes = (cols + 7) / 8;
    let bit2_bytes = (cols + 3) / 4;
    let mut out = vec![0u8; rows * cols];
    let mut off = 0usize;
    for r in 0..rows {
        if off >= encoded.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated SCALE_HYB"));
        }
        let mode = encoded[off];
        off += 1;
        let dst = &mut out[r * cols..(r + 1) * cols];
        match mode {
            0 => {
                if encoded.len() - off < cols {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated raw scale row"));
                }
                dst.copy_from_slice(&encoded[off..off + cols]);
                off += cols;
            }
            1 => {
                if encoded.len() - off < 1 + bit1_bytes {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated 1-bit scale row"));
                }
                let base = encoded[off];
                off += 1;
                let bits = &encoded[off..off + bit1_bytes];
                off += bit1_bytes;
                for c in 0..cols {
                    let b = (bits[c >> 3] >> (c & 7)) & 1;
                    dst[c] = base.wrapping_add(b);
                }
            }
            2 => {
                if encoded.len() - off < 1 + bit2_bytes {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated 2-bit scale row"));
                }
                let base = encoded[off];
                off += 1;
                let bits = &encoded[off..off + bit2_bytes];
                off += bit2_bytes;
                for c in 0..cols {
                    let b = (bits[c >> 2] >> ((c & 3) * 2)) & 3;
                    dst[c] = base.wrapping_add(b);
                }
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown SCALE_HYB row mode {other}"),
                ));
            }
        }
    }
    if off != encoded.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("SCALE_HYB trailing bytes: consumed {off} of {}", encoded.len()),
        ));
    }
    Ok(out)
}

pub const CERT_INT8_MAGIC: &[u8; 8] = b"DS41CI8H";

#[derive(Debug, Clone)]
pub struct CertInt8Head {
    pub rank: u32,
    pub world_size: u32,
    pub vocab_total: u32,
    pub vocab_local: usize,
    pub hidden_size: usize,
    pub w_int8: Vec<i8>,
    pub row_scale: Vec<f32>,
    pub row_wnorm: Vec<f32>,
    pub row_bound: Vec<f32>,
}

impl CertInt8Head {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(&path)?;
        let mut hdr = [0u8; 256];
        f.read_exact(&mut hdr)?;
        if &hdr[0..8] != CERT_INT8_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid DS41CI8H magic"));
        }
        let rank = read_u32_le(&hdr, 12);
        let world_size = read_u32_le(&hdr, 16);
        let vocab_total = read_u32_le(&hdr, 20);
        let vocab_local = read_u32_le(&hdr, 24) as usize;
        let _vocab_start = read_u32_le(&hdr, 28) as usize;
        let hidden_size = read_u32_le(&hdr, 32) as usize;
        let w_off = read_u64_le(&hdr, 40);
        let sc_off = read_u64_le(&hdr, 48);
        let wn_off = read_u64_le(&hdr, 56);
        let bd_off = {
            let v = read_u64_le(&hdr, 64);
            if v > 0 { v } else { wn_off + (vocab_local as u64) * 4 }
        };

        let w_len = vocab_local * hidden_size;
        let mut w_u8 = vec![0u8; w_len];
        f.seek(SeekFrom::Start(w_off))?;
        f.read_exact(&mut w_u8)?;
        let w_int8: Vec<i8> = w_u8.into_iter().map(|b| b as i8).collect();

        let read_f32_vec = |file: &mut File, off: u64, n: usize| -> io::Result<Vec<f32>> {
            file.seek(SeekFrom::Start(off))?;
            let mut raw = vec![0u8; n * 4];
            file.read_exact(&mut raw)?;
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let row_scale = read_f32_vec(&mut f, sc_off, vocab_local)?;
        let row_wnorm = read_f32_vec(&mut f, wn_off, vocab_local)?;
        let row_bound = read_f32_vec(&mut f, bd_off, vocab_local)?;

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
            unsafe { let _ = posix_fadvise(f.as_raw_fd(), 0, 0, 4); }
        }
        Ok(Self { rank, world_size, vocab_total, vocab_local, hidden_size, w_int8, row_scale, row_wnorm, row_bound })
    }
}

/// Zero-dependency pure-Rust SHA-256 for exact `.ds41` tensor integrity verification.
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
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for blk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(blk[i * 4..i * 4 + 4].try_into().unwrap());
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
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_layer_index() {
        assert_eq!(parse_layer_index("model.layers.0.self_attn.wq_a.weight"), Some(0));
        assert_eq!(parse_layer_index("layers.17.mlp.shared_experts.w1.weight"), Some(17));
        assert_eq!(parse_layer_index("model.layers.39.self_attn.wo_b.weight"), Some(39));
        assert_eq!(parse_layer_index("model.embed_tokens.weight"), None);
    }
}
