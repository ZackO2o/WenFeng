//! `wenfeng-engram`: Zero-dependency Linux `io_uring` `O_DIRECT` async Engram packed4k retriever
//! (4 KiB aligned direct NVMe reads, zero page-cache pollution, mod-8 IRQ-coalescing aware).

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
    fn wenfeng_engram_reader_open(
        path_l1: *const std::os::raw::c_char,
        path_l14: *const std::os::raw::c_char,
        rank: i32,
    ) -> *mut std::ffi::c_void;
    fn wenfeng_engram_reader_open_hf_head(
        w_path_l1: *const std::os::raw::c_char,
        w_off_l1: u64,
        s_path_l1: *const std::os::raw::c_char,
        s_off_l1: u64,
        s_elem_l1: u32,
        w_path_l14: *const std::os::raw::c_char,
        w_off_l14: u64,
        s_path_l14: *const std::os::raw::c_char,
        s_off_l14: u64,
        s_elem_l14: u32,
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

/// Persistent zero-open `O_DIRECT` `io_uring` (QD=256/512, LBA-sorted, page-deduped) batched Engram reader.
/// Supports:
/// - Sharded `.bin` packed4k (`open`)
/// - Direct unmodified Hugging Face `*.safetensors` on Rank 0 (`open_hf_head`, 0 conversion!)
/// - Zero-disk Worker proxy on Ranks 1..3 (`open_hf_worker`, 0 B disk, 0 B RAM cache!)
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
}

unsafe impl Send for EngramUringReader {}

impl EngramUringReader {
    pub fn is_head_owned(&self) -> bool {
        self.head_owned
    }

    pub fn open(model_dir: &str, rank: usize) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            let p1 = CString::new(format!("{model_dir}/engram_L1_rank{rank}.bin"))
                .map_err(|_| "invalid L1 path".to_string())?;
            let p14 = CString::new(format!("{model_dir}/engram_L14_rank{rank}.bin"))
                .map_err(|_| "invalid L14 path".to_string())?;
            let handle = unsafe { wenfeng_engram_reader_open(p1.as_ptr(), p14.as_ptr(), rank as i32) };
            if handle.is_null() {
                return Err(format!("wenfeng_engram_reader_open failed for rank={rank}"));
            }
            Ok(Self { handle, head_owned: false })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (model_dir, rank);
            Err("EngramUringReader requires Linux".into())
        }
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
                    w1.as_ptr(), l1.weight_offset, s1.as_ptr(), l1.scale_offset, l1.scale_elem_bytes,
                    w14.as_ptr(), l14.weight_offset, s14.as_ptr(), l14.scale_offset, l14.scale_elem_bytes,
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

/// Exact DeepSeek-V4.1-Flash-1214 Engram metadata (`engram_hash_meta_1214.bin`, 517,632 B)
/// + bit-exact 24-head row hashing & packed4k BF16 dequant lookup.
pub const ENGRAM_ROWS_PER_LAYER: usize = 24;
pub const ENGRAM_PAD_TOKEN_ID: i32 = 2;
pub const ENGRAM_VOCAB_SIZE: usize = 129_280;

pub struct EngramExactHash {
    pub multipliers: [[u64; 4]; 2],
    pub primes: [[u32; ENGRAM_ROWS_PER_LAYER]; 2],
    pub offsets: [[u32; ENGRAM_ROWS_PER_LAYER]; 2],
    pub token_map: Vec<u32>,
}

/// Exact frozen DeepSeek-V4.1-Flash-1214 Engram hash multipliers & primes.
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

impl EngramExactHash {
    /// Builds `EngramExactHash` directly from frozen DeepSeek-V4.1-Flash-1214 constants (identity token map fallback
    /// when `engram_hash_meta_1214.bin` is absent on fresh Hugging Face checkpoints).
    pub fn default_1214() -> Self {
        let mut offsets = [[0u32; ENGRAM_ROWS_PER_LAYER]; 2];
        for li in 0..2 {
            let mut acc = 0u32;
            for r in 0..ENGRAM_ROWS_PER_LAYER {
                offsets[li][r] = acc;
                acc = acc.wrapping_add(ENGRAM_PRIMES_1214[li][r]);
            }
        }
        let token_map: Vec<u32> = (0..ENGRAM_VOCAB_SIZE as u32).collect();
        Self {
            multipliers: ENGRAM_MULTIPLIERS_1214,
            primes: ENGRAM_PRIMES_1214,
            offsets,
            token_map,
        }
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        use std::io::{Error, ErrorKind};
        let raw = std::fs::read(path)?;
        if raw.len() != 517_632 || &raw[0..8] != b"DS41EGH1" {
            return Err(Error::new(ErrorKind::InvalidData, "invalid DS41EGH1 metadata"));
        }
        let r_u32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let r_u64 = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        let mut multipliers = [[0u64; 4]; 2];
        for li in 0..2 {
            for k in 0..4 {
                multipliers[li][k] = r_u64(32 + (li * 4 + k) * 8);
            }
        }
        let mut primes = [[0u32; ENGRAM_ROWS_PER_LAYER]; 2];
        let mut offsets = [[0u32; ENGRAM_ROWS_PER_LAYER]; 2];
        for li in 0..2 {
            for r in 0..ENGRAM_ROWS_PER_LAYER {
                primes[li][r] = r_u32(96 + (li * ENGRAM_ROWS_PER_LAYER + r) * 4);
                offsets[li][r] = r_u32(288 + (li * ENGRAM_ROWS_PER_LAYER + r) * 4);
            }
        }
        let mut token_map = Vec::with_capacity(ENGRAM_VOCAB_SIZE);
        for t in 0..ENGRAM_VOCAB_SIZE {
            token_map.push(r_u32(480 + t * 4));
        }
        Ok(Self { multipliers, primes, offsets, token_map })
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

fn ue8m0_to_f32(exp: u8) -> f32 {
    if exp == 255 { 0.0 } else { f32::from_bits((exp as u32) << 23) }
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Reads ONLY the rows owned by `rank` from `engram_L{layer_id}_rank{rank}.bin` into a
/// `[6144]` f32 buffer (zeros for rows owned by other ranks) so one CX-7 Ring4 AllReduce
/// reconstructs the bit-exact 24-head Engram vector on all 4 ranks simultaneously!
pub fn fetch_engram_local_shard_f32(
    model_dir: &str,
    layer_id: u32,
    rank: usize,
    row_ids: &[u64; ENGRAM_ROWS_PER_LAYER],
) -> std::io::Result<Vec<f32>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    let part_rows: u64 = if layer_id == 1 { 96_001_542 } else { 96_004_171 };
    let mut f = File::open(format!("{model_dir}/engram_L{layer_id}_rank{rank}.bin"))?;
    let mut out = vec![0.0f32; ENGRAM_ROWS_PER_LAYER * 256];
    let mut row_buf = [0u8; 264];
    for (i, &gid) in row_ids.iter().enumerate() {
        let shard = ((gid / part_rows) as usize).min(3);
        if shard != rank {
            continue;
        }
        let local_row = gid - (shard as u64) * part_rows;
        let page = local_row / 15;
        let slot = local_row % 15;
        let byte_off = page * 4096 + slot * 264;
        f.seek(SeekFrom::Start(byte_off))?;
        f.read_exact(&mut row_buf)?;
        let dst = &mut out[i * 256..(i + 1) * 256];
        for blk in 0..8 {
            let sc = ue8m0_to_f32(row_buf[256 + blk]);
            for j in 0..32 {
                dst[blk * 32 + j] = fp8_e4m3_to_f32(row_buf[blk * 32 + j]) * sc;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
        unsafe { let _ = posix_fadvise(f.as_raw_fd(), 0, 0, 4); }
    }
    Ok(out)
}

pub fn f32_slice_to_bf16_u16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_bf16_bits(v)).collect()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn test_hf_safetensors_engram_direct_uring_and_worker_proxy() {
        // Keep cache tiny in unit test (2^16 * 264 * 2 ≈ 34 MiB)
        std::env::set_var("WENFENG_ENGRAM_BITS", "16");
        let dir = std::env::temp_dir().join(format!("wenfeng_eng_hf_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Intentionally unaligned safetensors offsets (3973 straddles a 4096B page boundary on row 0;
        // 64 rows * 256 B = 16384 B -> ends at 20357, so place scales cleanly after at 24576 + 4093!)
        let w_off_l1: u64 = 3973;
        let s_off_l1: u64 = 24576 + 4093; // scale row 0 straddles 4096B boundary too!
        let n_rows = 64usize;
        let mut blob = vec![0u8; 65536];
        for r in 0..n_rows {
            let w_start = w_off_l1 as usize + r * 256;
            let s_start = s_off_l1 as usize + r * 8;
            for j in 0..256 {
                // FP8 E4M3 0x38 = +1.0, 0x40 = +2.0, 0xB8 = -1.0
                blob[w_start + j] = match (r + j) % 3 {
                    0 => 0x38,
                    1 => 0x40,
                    _ => 0xB8,
                };
            }
            for blk in 0..8 {
                // UE8M0 127 = 1.0, 128 = 2.0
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
        };

        let mut head = EngramUringReader::open_hf_head(&spec, &spec).expect("open_hf_head");
        assert!(head.is_head_owned());
        let mut worker = EngramUringReader::open_hf_worker(1).expect("open_hf_worker");
        assert!(worker.is_head_owned());

        // 1. Exact fetch_batch_f32 + fetch_batch_bf16 (cold io_uring read -> hot RAM cache hit!)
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
        // Verify row 0 (straddling 4 KiB boundary!) exact FP8 * UE8M0 math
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

        // 2. Worker zero-disk proxy returns all zeros (0 B disk, 0 B cache RAM)
        let mut w_f32 = vec![99.0f32; ENGRAM_ROWS_PER_LAYER * 256];
        worker.fetch_batch_f32(1, &rids, 1, &mut w_f32).unwrap();
        assert!(w_f32.iter().all(|&x| x == 0.0));

        // 3. SP4 packed A2A buckets: M_full=4 -> M_sp=1 -> Head fills 24 rows/bucket x 4 buckets, Worker fills 0!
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
