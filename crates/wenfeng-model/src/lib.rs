//! `wenfeng-model`: Ultra-Lightweight 40-Layer TP4/SP4 DeepSeek-V4.1-Flash-1214 Inference Engine.

pub mod hf_loader;
pub mod kv_store;
pub mod plugins;
pub mod resident;
pub mod resident_engine;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use wenfeng_pack::{decode_scale_hybrid, PackIndex, TensorDType, TensorEntry};

pub const NUM_LAYERS: usize = 40;
pub const HIDDEN_SIZE: usize = 5120;
pub const VOCAB_LOCAL: usize = 32_320;

pub(crate) struct FastPackReader {
    file: File,
    index: PackIndex,
    name_map: HashMap<String, usize>,
}

impl FastPackReader {
    pub(crate) fn open(path: &str) -> Result<Self, String> {
        let index = PackIndex::open(path).map_err(|e| format!("open pack {path}: {e}"))?;
        let mut name_map = HashMap::with_capacity(index.tensors.len());
        for (i, t) in index.tensors.iter().enumerate() {
            name_map.insert(t.name.clone(), i);
        }
        let file = File::open(path).map_err(|e| format!("open file {path}: {e}"))?;
        Ok(Self { file, index, name_map })
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry, String> {
        let &idx = self.name_map.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok(&self.index.tensors[idx])
    }

    pub(crate) fn read_raw(&mut self, name: &str) -> Result<(Vec<u8>, [u64; 4]), String> {
        let e = self.entry(name)?.clone();
        self.file.seek(SeekFrom::Start(e.data_offset)).map_err(|er| format!("seek {name}: {er}"))?;
        let mut buf = vec![0u8; e.data_nbytes as usize];
        self.file.read_exact(&mut buf).map_err(|er| format!("read {name}: {er}"))?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
            unsafe { let _ = posix_fadvise(self.file.as_raw_fd(), e.data_offset as i64, e.data_nbytes as i64, 4); }
        }
        Ok((buf, e.shape))
    }

    pub(crate) fn read_slice(&mut self, name: &str, off: u64, len: usize) -> Result<Vec<u8>, String> {
        let e = self.entry(name)?.clone();
        self.file.seek(SeekFrom::Start(e.data_offset + off)).map_err(|er| format!("seek {name}: {er}"))?;
        let mut buf = vec![0u8; len];
        self.file.read_exact(&mut buf).map_err(|er| format!("read {name}: {er}"))?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
            unsafe { let _ = posix_fadvise(self.file.as_raw_fd(), (e.data_offset + off) as i64, len as i64, 4); }
        }
        Ok(buf)
    }

    pub(crate) fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let dtype = self.entry(name)?.dtype;
        let (raw, _) = self.read_raw(name)?;
        if dtype == TensorDType::Bf16 {
            Ok(raw
                .chunks_exact(2)
                .map(|c| wenfeng_pack::safetensors::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        } else {
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }

    pub(crate) fn read_scale_decoded(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let (raw, shp) = self.read_raw(name)?;
        decode_scale_hybrid(&raw, shp[0] as usize, shp[1] as usize)
            .map_err(|er| format!("decode scale {name}: {er}"))
    }
}
