//! Unified Weight Loader: `.ds41` Fast-Path + Direct Hugging Face Safetensors + 200GbE Zero-Disk Worker Streaming.
//!
//! - If `{model_dir}/rank{r}.ds41` exists -> zero-overhead local `.ds41` fast-path.
//! - Else if Rank 0 has unmodified Hugging Face `*.safetensors` -> reads directly via `SafetensorsIndex`
//! (with `POSIX_FADV_DONTNEED` page-cache eviction) and streams exact per-rank TP4 shards over 200GbE TCP
//! to Ranks 1..3 so Worker nodes require **0 GiB local disk**!
//! - Also auto-generates `CertInt8Head` (`DS41CI8H`) on-the-fly from BF16 `head.weight` if absent.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::Duration;

use wenfeng_engram::HfEngramLayerSpec;
use wenfeng_pack::safetensors::{
    build_cert_int8_head_from_bf16, pack_vision_bf16_to_vec, SafetensorsIndex,
};
use wenfeng_pack::CertInt8Head;

use crate::{FastPackReader, HIDDEN_SIZE, VOCAB_LOCAL};

const STREAM_PORT_OFFSET: u16 = 20;

fn send_blob(s: &mut TcpStream, data: &[u8]) -> Result<(), String> {
    let len = data.len() as u64;
    s.write_all(&len.to_le_bytes()).map_err(|e| format!("stream write len: {e}"))?;
    if !data.is_empty() {
        s.write_all(data).map_err(|e| format!("stream write payload: {e}"))?;
    }
    Ok(())
}

fn recv_blob(s: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut lb = [0u8; 8];
    s.read_exact(&mut lb).map_err(|e| format!("stream read len: {e}"))?;
    let len = u64::from_le_bytes(lb) as usize;
    let mut buf = vec![0u8; len];
    if len > 0 {
        s.read_exact(&mut buf).map_err(|e| format!("stream read payload ({len} B): {e}"))?;
    }
    Ok(buf)
}

pub(crate) enum WeightSource {
    Ds41 {
        pack: FastPackReader,
        rank: usize,
    },
    HfHead {
        st: SafetensorsIndex,
        peers: [TcpStream; 3], // ranks 1, 2, 3
    },
    HfWorker {
        head: TcpStream,
        rank: usize,
    },
}

impl WeightSource {
    pub fn open_for_cluster(
        model_dir: &str,
        rank: i32,
        head_ip: &str,
        base_port: i32,
    ) -> Result<Self, String> {
        let r = rank as usize;
        let pack_path = format!("{model_dir}/rank{rank}.ds41");
        if Path::new(&pack_path).exists() {
            let pack = FastPackReader::open(&pack_path)?;
            return Ok(Self::Ds41 { pack, rank: r });
        }
        let stream_port = (base_port as u16).wrapping_add(STREAM_PORT_OFFSET);
        if rank == 0 {
            if !SafetensorsIndex::is_safetensors_dir(model_dir) {
                return Err(format!(
                    "neither {pack_path} nor Hugging Face *.safetensors found in '{model_dir}'"
                ));
            }
            let st = SafetensorsIndex::open(model_dir)?;
            let bind_addr = format!("0.0.0.0:{stream_port}");
            let listener = TcpListener::bind(&bind_addr)
                .map_err(|e| format!("HF zero-disk streamer bind {bind_addr}: {e}"))?;
            eprintln!(
                "[WenFeng rank=0] Direct HF Safetensors mode ON ({} tensors) — waiting for ranks 1..3 on {bind_addr} (0 GiB disk on Workers!)...",
                st.tensors.len()
            );
            let mut slot: [Option<TcpStream>; 3] = [None, None, None];
            for _ in 0..3 {
                let (mut s, addr) = listener
                    .accept()
                    .map_err(|e| format!("HF streamer accept: {e}"))?;
                let _ = s.set_nodelay(true);
                let mut rb = [0u8; 4];
                s.read_exact(&mut rb).map_err(|e| format!("read worker rank: {e}"))?;
                let wr = u32::from_le_bytes(rb) as usize;
                if !(1..=3).contains(&wr) || slot[wr - 1].is_some() {
                    return Err(format!("invalid or duplicate worker rank {wr} from {addr}"));
                }
                eprintln!("[WenFeng rank=0] HF zero-disk streamer connected rank={wr} ({addr})");
                slot[wr - 1] = Some(s);
            }
            let [s1, s2, s3] = slot;
            Ok(Self::HfHead {
                st,
                peers: [s1.unwrap(), s2.unwrap(), s3.unwrap()],
            })
        } else {
            let target = format!("{head_ip}:{stream_port}");
            eprintln!(
                "[WenFeng rank={rank}] No local {pack_path} — connecting to Head HF zero-disk stream at {target} (0 GiB local disk)..."
            );
            let mut conn = None;
            for attempt in 0..300 {
                match TcpStream::connect(&target) {
                    Ok(mut s) => {
                        let _ = s.set_nodelay(true);
                        s.write_all(&(rank as u32).to_le_bytes())
                            .map_err(|e| format!("send rank handshake: {e}"))?;
                        conn = Some(s);
                        break;
                    }
                    Err(_) if attempt < 299 => thread::sleep(Duration::from_millis(200)),
                    Err(e) => {
                        return Err(format!(
                            "Worker rank={rank} failed connecting to HF zero-disk stream {target}: {e}"
                        ))
                    }
                }
            }
            Ok(Self::HfWorker {
                head: conn.unwrap(),
                rank: r,
            })
        }
    }

    pub fn evict_page_cache(&mut self) {
        if let Self::HfHead { st, .. } = self {
            st.evict_open_shards();
        }
    }

    /// Reads a replicated tensor (same bytes for all 4 ranks).
    pub fn read_replicated_raw(&mut self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Self::Ds41 { pack, .. } => Ok(pack.read_raw(name)?.0),
            Self::HfHead { st, peers } => {
                let (raw, meta) = st.read_raw(name)?;
                let data = if meta.dtype == "F16" { st.read_bf16(name)? } else { raw };
                for p in peers.iter_mut() {
                    send_blob(p, &data)?;
                }
                Ok(data)
            }
            Self::HfWorker { head, .. } => recv_blob(head),
        }
    }

    /// Reads a replicated BF16 tensor (auto-converting F16/F32 if in HF Safetensors).
    pub fn read_replicated_bf16(&mut self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Self::Ds41 { pack, .. } => Ok(pack.read_raw(name)?.0),
            Self::HfHead { st, peers } => {
                let data = st.read_bf16(name)?;
                for p in peers.iter_mut() {
                    send_blob(p, &data)?;
                }
                Ok(data)
            }
            Self::HfWorker { head, .. } => recv_blob(head),
        }
    }

    /// Reads a replicated F32 vector.
    pub fn read_replicated_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        match self {
            Self::Ds41 { pack, .. } => pack.read_f32(name),
            Self::HfHead { st, peers } => {
                let v = st.read_f32(name)?;
                let mut raw = Vec::with_capacity(v.len() * 4);
                for &x in &v {
                    raw.extend_from_slice(&x.to_le_bytes());
                }
                for p in peers.iter_mut() {
                    send_blob(p, &raw)?;
                }
                Ok(v)
            }
            Self::HfWorker { head, .. } => {
                let raw = recv_blob(head)?;
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
        }
    }

    /// Reads a replicated UE8M0 scale tensor (decoding SCALE_HYB in `.ds41` or reading raw UE8M0/F32 in HF).
    pub fn read_replicated_scale(&mut self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Self::Ds41 { pack, .. } => pack.read_scale_decoded(name),
            Self::HfHead { st, peers } => {
                let data = st.read_scale_ue8m0(name)?;
                for p in peers.iter_mut() {
                    send_blob(p, &data)?;
                }
                Ok(data)
            }
            Self::HfWorker { head, .. } => recv_blob(head),
        }
    }

    /// Reads a rank-contiguous slice `[rank * len .. (rank + 1) * len]` (e.g., `head.weight`, `wq_b`, `wo_a`).
    pub fn read_rank_contig_slice(&mut self, name: &str, per_rank_bytes: usize) -> Result<Vec<u8>, String> {
        match self {
            Self::Ds41 { pack, rank } => {
                pack.read_slice(name, (*rank as u64) * (per_rank_bytes as u64), per_rank_bytes)
            }
            Self::HfHead { st, peers } => {
                let r0 = st.read_slice(name, 0, per_rank_bytes)?;
                for wr in 1..4usize {
                    let slice = st.read_slice(name, (wr * per_rank_bytes) as u64, per_rank_bytes)?;
                    send_blob(&mut peers[wr - 1], &slice)?;
                }
                Ok(r0)
            }
            Self::HfWorker { head, .. } => recv_blob(head),
        }
    }

    /// Reads rank-sliced LM head (`head.weight`: `[32320, 5120]` BF16) + computes/loads `CertInt8Head`.
    pub fn read_head_and_cert(&mut self, cert_path: &str) -> Result<(Vec<u8>, Option<CertInt8Head>), String> {
        let per_rank_bytes = VOCAB_LOCAL * HIDDEN_SIZE * 2;
        let (head_b, rank) = match self {
            Self::Ds41 { pack, rank } => (pack.read_raw("head.weight")?.0, *rank),
            Self::HfHead { st, peers } => {
                let r0 = st.read_slice("head.weight", 0, per_rank_bytes)?;
                for wr in 1..4usize {
                    let s = st.read_slice("head.weight", (wr * per_rank_bytes) as u64, per_rank_bytes)?;
                    send_blob(&mut peers[wr - 1], &s)?;
                }
                (r0, 0)
            }
            Self::HfWorker { head, rank } => (recv_blob(head)?, *rank),
        };
        let cert = if Path::new(cert_path).exists() {
            CertInt8Head::load(cert_path).ok()
        } else {
            build_cert_int8_head_from_bf16(
                &head_b,
                rank as u32,
                4,
                (VOCAB_LOCAL * 4) as u32,
                VOCAB_LOCAL,
                HIDDEN_SIZE,
            )
            .ok()
        };
        Ok((head_b, cert))
    }

    /// Checks across all 4 ranks whether an optional tensor (like `mtp.0.main_proj.weight`) exists.
    pub fn has_optional(&mut self, name: &str) -> Result<bool, String> {
        match self {
            Self::Ds41 { pack, .. } => Ok(pack.read_raw(name).is_ok()),
            Self::HfHead { st, peers } => {
                let flag = if st.has(name) { 1u8 } else { 0u8 };
                for p in peers.iter_mut() {
                    send_blob(p, &[flag])?;
                }
                Ok(flag != 0)
            }
            Self::HfWorker { head, .. } => {
                let b = recv_blob(head)?;
                Ok(b.first().copied().unwrap_or(0) != 0)
            }
        }
    }

    pub fn is_hf_head(&self) -> bool {
        matches!(self, Self::HfHead { .. })
    }

    pub fn is_hf_worker(&self) -> bool {
        matches!(self, Self::HfWorker { .. })
    }

    /// Returns direct Hugging Face Safetensors file paths + exact tensor offsets for L1 & L14 Engram tables
    /// (enables 100% zero-conversion `O_DIRECT` + `io_uring` Engram reads directly from raw HF shards!).
    pub fn engram_hf_specs(&self) -> Result<Option<(HfEngramLayerSpec, HfEngramLayerSpec)>, String> {
        let Self::HfHead { st, .. } = self else {
            return Ok(None);
        };
        let layer_spec = |lid: usize| -> Result<HfEngramLayerSpec, String> {
            let wm = st.meta(&format!("layers.{lid}.engram.embed.weight"))?;
            let sm = st.meta(&format!("layers.{lid}.engram.embed.scale"))?;
            let scale_elem_bytes = match sm.dtype.as_str() {
                "F32" => 4,
                "BF16" | "F16" => 2,
                _ => 1,
            };
            Ok(HfEngramLayerSpec {
                weight_path: st.dir.join(&wm.shard_file).to_string_lossy().into_owned(),
                weight_offset: wm.data_start,
                scale_path: st.dir.join(&sm.shard_file).to_string_lossy().into_owned(),
                scale_offset: sm.data_start,
                scale_elem_bytes,
            })
        };
        Ok(Some((layer_spec(1)?, layer_spec(14)?)))
    }

    /// Loads `mtp.2.confidence_head` (`5377` f32s) from pre-packed `.bin` if present,
    /// OR directly from `.ds41` / Hugging Face `*.safetensors` (`mtp.2.confidence_head.proj.weight`
    /// or legacy `mtp.2.confidence_head.weight`, zero-padding missing bias to `0.0f32`)!
    pub fn read_dspark_confidence_head(&mut self, bin_path: &str) -> Result<Option<Vec<f32>>, String> {
        if let Ok(raw) = std::fs::read(bin_path) {
            if raw.len() == 5377 * 4 {
                let mut wf = Vec::with_capacity(5377);
                for ch in raw.chunks_exact(4) {
                    wf.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                return Ok(Some(wf));
            }
        }
        let w_key = if self.has_optional("mtp.2.confidence_head.proj.weight")? {
            Some("mtp.2.confidence_head.proj.weight")
        } else if self.has_optional("mtp.2.confidence_head.weight")? {
            Some("mtp.2.confidence_head.weight")
        } else {
            None
        };
        if let Some(wk) = w_key {
            let mut wf = self.read_replicated_f32(wk)?;
            if self.has_optional("mtp.2.confidence_head.proj.bias")? {
                wf.extend_from_slice(&self.read_replicated_f32("mtp.2.confidence_head.proj.bias")?);
            } else if self.has_optional("mtp.2.confidence_head.bias")? {
                wf.extend_from_slice(&self.read_replicated_f32("mtp.2.confidence_head.bias")?);
            } else if wf.len() == 5376 {
                wf.push(0.0f32);
            }
            if wf.len() == 5377 {
                return Ok(Some(wf));
            }
        }
        Ok(None)
    }

    /// Packs the 266 BF16 vision tensors directly from HF Safetensors into an in-memory `NZVIS1` buffer
    /// (zero disk writes — Rank 0 only!).
    pub fn pack_vision_in_memory(&mut self) -> Result<Option<Vec<u8>>, String> {
        match self {
            Self::HfHead { st, .. } => pack_vision_bf16_to_vec(st),
            _ => Ok(None),
        }
    }
}
