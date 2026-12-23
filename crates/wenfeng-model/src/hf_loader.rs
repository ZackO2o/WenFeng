//! Direct Hugging Face Safetensors Weight Loader + 200GbE ConnectX-7 RoCEv2 Ring4 RDMA Streaming.
//!
//! - Rank 0 reads unmodified Hugging Face `*.safetensors` directly via `SafetensorsIndex`
//!   (with `POSIX_FADV_DONTNEED` page-cache eviction) and streams tensors over the 200GbE
//!   ConnectX-7 Ring4 RDMA fabric (`bcast_cmd` sync + 64 MiB `bcast_bytes` chunks + per-chunk barrier) to Ranks 1..3
//!   so Worker nodes require **0 GiB local disk** and boot at NVMe speed (~60s cluster-wide).
//! - Shards TP4 attention (`wq_b`, `wo_a`, `wo_b`), shared experts (`sh_w1/w3/w2`), routed MoE
//!   experts (`experts.{e}.w1/w3/w2`), and `head.weight` directly on the fly in memory.
//! - Computes 0-ULP `CertInt8Head` strictly in memory from BF16 `head.weight` and packages the
//!   32-layer BF16 Vision Encoder strictly in memory (`WFVIS1`) — zero proprietary disk formats.

use wenfeng_engram::HfEngramLayerSpec;
use wenfeng_fabric::Ring4Session;
use wenfeng_pack::safetensors::{
    build_cert_int8_head_from_bf16, pack_vision_bf16_to_vec, SafetensorsIndex,
};
use wenfeng_pack::CertInt8Head;

use crate::{HIDDEN_SIZE, VOCAB_LOCAL};

const RDMA_BCAST_CHUNK: usize = 64 * 1024 * 1024; // 64 MiB (well within 256 MiB LIVE_DATA_BYTES)

/// Synchronizes via RDMA control plane (`bcast_cmd`, zero RDMA poll timeout while Rank 0
/// reads NVMe), then streams `data` over 200GbE ConnectX-7 Ring4 RDMA in 64 MiB chunks with
/// a strict per-chunk `barrier()` so Rank 0 never overwrites `slab + DATA_OFF` before Ranks 1..3
/// finish forwarding and copying out.
fn ring4_bcast_blob(ring: &mut Ring4Session, rank: usize, src: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let mut lb = [0u8; 8];
    if rank == 0 {
        let len = src.map_or(0u64, |s| s.len() as u64);
        lb.copy_from_slice(&len.to_le_bytes());
    }
    ring.bcast_cmd(&mut lb)
        .map_err(|rc| format!("Ring4 bcast_cmd len failed rc={rc}"))?;
    let total_len = u64::from_le_bytes(lb) as usize;
    let mut buf = if rank == 0 {
        src.map(|s| s.to_vec()).unwrap_or_default()
    } else {
        vec![0u8; total_len]
    };
    let mut off = 0usize;
    while off < total_len {
        let take = (total_len - off).min(RDMA_BCAST_CHUNK);
        ring.bcast_bytes(&mut buf[off..off + take])
            .map_err(|rc| format!("Ring4 bcast_bytes ({take} B @ {off}/{total_len}) failed rc={rc}"))?;
        ring.barrier()
            .map_err(|rc| format!("Ring4 bcast barrier (@ {off}/{total_len}) failed rc={rc}"))?;
        off += take;
    }
    Ok(buf)
}

pub(crate) enum WeightSource {
    HfHead {
        st: SafetensorsIndex,
    },
    HfWorker {
        rank: usize,
    },
}

impl WeightSource {
    pub fn open_for_cluster(model_dir: &str, rank: i32) -> Result<Self, String> {
        if rank == 0 {
            if !SafetensorsIndex::is_safetensors_dir(model_dir) {
                return Err(format!(
                    "no Hugging Face *.safetensors checkpoint found in '{model_dir}'"
                ));
            }
            let st = SafetensorsIndex::open(model_dir)?;
            eprintln!(
                "[WenFeng rank=0] Direct HF Safetensors mode ON ({} tensors) — streaming to ranks 1..3 over 200GbE Ring4 RDMA (0 GiB Worker disk)",
                st.tensors.len()
            );
            Ok(Self::HfHead { st })
        } else {
            eprintln!(
                "[WenFeng rank={rank}] Zero-Disk HF Worker mode ON — receiving TP4 shards from Head over 200GbE Ring4 RDMA (0 GiB local disk)"
            );
            Ok(Self::HfWorker { rank: rank as usize })
        }
    }

    pub fn rank(&self) -> usize {
        match self {
            Self::HfHead { .. } => 0,
            Self::HfWorker { rank } => *rank,
        }
    }

    pub fn evict_page_cache(&mut self) {
        if let Self::HfHead { st } = self {
            st.evict_open_shards();
        }
    }

    /// Reads a replicated tensor (same bytes for all 4 ranks).
    pub fn read_replicated_raw(&mut self, ring: &mut Ring4Session, name: &str) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let src = match self {
            Self::HfHead { st } => {
                let (raw, meta) = st.read_raw(name)?;
                Some(if meta.dtype == "F16" { st.read_bf16(name)? } else { raw })
            }
            Self::HfWorker { .. } => None,
        };
        ring4_bcast_blob(ring, r, src.as_deref())
    }

    /// Reads a replicated BF16 tensor (auto-converting F16/F32 if in HF Safetensors).
    pub fn read_replicated_bf16(&mut self, ring: &mut Ring4Session, name: &str) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let src = match self {
            Self::HfHead { st } => Some(st.read_bf16(name)?),
            Self::HfWorker { .. } => None,
        };
        ring4_bcast_blob(ring, r, src.as_deref())
    }

    /// Reads a replicated F32 vector.
    pub fn read_replicated_f32(&mut self, ring: &mut Ring4Session, name: &str) -> Result<Vec<f32>, String> {
        let r = self.rank();
        let src = match self {
            Self::HfHead { st } => {
                let v = st.read_f32(name)?;
                let mut raw = Vec::with_capacity(v.len() * 4);
                for &x in &v {
                    raw.extend_from_slice(&x.to_le_bytes());
                }
                Some(raw)
            }
            Self::HfWorker { .. } => None,
        };
        let raw = ring4_bcast_blob(ring, r, src.as_deref())?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Reads a replicated UE8M0 scale tensor directly from HF Safetensors.
    pub fn read_replicated_scale(&mut self, ring: &mut Ring4Session, name: &str) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let src = match self {
            Self::HfHead { st } => Some(st.read_scale_ue8m0(name)?),
            Self::HfWorker { .. } => None,
        };
        ring4_bcast_blob(ring, r, src.as_deref())
    }

    /// Reads a replicated tensor (same bytes for all 4 ranks) and asserts exact byte length.
    pub fn read_replicated_raw_exact(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        expected_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let buf = self.read_replicated_raw(ring, name)?;
        if buf.len() != expected_bytes {
            return Err(format!(
                "tensor {name} exact byte-size mismatch: got {} B, expected {} B (verify unmodified full HF checkpoint)",
                buf.len(),
                expected_bytes
            ));
        }
        Ok(buf)
    }

    /// Reads a replicated BF16 tensor and asserts exact byte length.
    pub fn read_replicated_bf16_exact(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        expected_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let buf = self.read_replicated_bf16(ring, name)?;
        if buf.len() != expected_bytes {
            return Err(format!(
                "BF16 tensor {name} exact byte-size mismatch: got {} B, expected {} B",
                buf.len(),
                expected_bytes
            ));
        }
        Ok(buf)
    }

    /// Reads a replicated F32 vector and asserts exact element count.
    pub fn read_replicated_f32_exact(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        expected_elems: usize,
    ) -> Result<Vec<f32>, String> {
        let v = self.read_replicated_f32(ring, name)?;
        if v.len() != expected_elems {
            return Err(format!(
                "F32 tensor {name} exact element-count mismatch: got {}, expected {}",
                v.len(),
                expected_elems
            ));
        }
        Ok(v)
    }

    /// Reads a replicated UE8M0 scale tensor and asserts exact byte length.
    pub fn read_replicated_scale_exact(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        expected_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let buf = self.read_replicated_scale(ring, name)?;
        if buf.len() != expected_bytes {
            return Err(format!(
                "scale tensor {name} exact byte-size mismatch: got {} B, expected {} B",
                buf.len(),
                expected_bytes
            ));
        }
        Ok(buf)
    }

    /// Reads a rank-contiguous row-sharded slice `[rank * per_rank_bytes .. (rank + 1) * per_rank_bytes]`
    /// (e.g., `head.weight`, `wq_b`, `wo_a`, `shared_experts.w1/w3`, `markov_head.head`).
    pub fn read_rank_contig_slice(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        per_rank_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let full = self.read_replicated_raw(ring, name)?;
        let need = per_rank_bytes * 4;
        if full.len() != need {
            return Err(format!(
                "tensor {name} exact size mismatch: got {} B, expected 4 x {} = {} B (must be unmodified unsharded HF checkpoint)",
                full.len(),
                per_rank_bytes,
                need
            ));
        }
        Ok(full[r * per_rank_bytes..(r + 1) * per_rank_bytes].to_vec())
    }

    /// Reads a rank-contiguous row-sharded UE8M0 scale tensor (`[4*R, C]` -> `[R, C]`).
    pub fn read_rank_row_shard_scale(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        per_rank_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let full = self.read_replicated_scale(ring, name)?;
        let need = per_rank_bytes * 4;
        if full.len() != need {
            return Err(format!(
                "scale {name} exact size mismatch: got {} B, expected 4 x {} = {} B",
                full.len(),
                per_rank_bytes,
                need
            ));
        }
        Ok(full[r * per_rank_bytes..(r + 1) * per_rank_bytes].to_vec())
    }

    /// Reads a column-sharded 2D tensor `[rows, 4 * col_loc_bytes]` -> `[rows, col_loc_bytes]`
    /// (e.g., `wo_b`, `shared_experts.w2`).
    pub fn read_rank_col_shard_raw(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        rows: usize,
        col_loc_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let full = self.read_replicated_raw(ring, name)?;
        let full_stride = col_loc_bytes * 4;
        let need = rows * full_stride;
        if full.len() != need {
            return Err(format!(
                "tensor {name} exact size mismatch: got {} B, expected {rows}x{full_stride}={need} B",
                full.len()
            ));
        }
        let mut out = Vec::with_capacity(rows * col_loc_bytes);
        for row in 0..rows {
            let off = row * full_stride + r * col_loc_bytes;
            out.extend_from_slice(&full[off..off + col_loc_bytes]);
        }
        Ok(out)
    }

    /// Reads a column-sharded 2D UE8M0 scale tensor `[rows, 4 * col_loc_bytes]` -> `[rows, col_loc_bytes]`.
    pub fn read_rank_col_shard_scale(
        &mut self,
        ring: &mut Ring4Session,
        name: &str,
        rows: usize,
        col_loc_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let r = self.rank();
        let full = self.read_replicated_scale(ring, name)?;
        let full_stride = col_loc_bytes * 4;
        let need = rows * full_stride;
        if full.len() != need {
            return Err(format!(
                "scale {name} exact size mismatch: got {} B, expected {rows}x{full_stride}={need} B",
                full.len()
            ));
        }
        let mut out = Vec::with_capacity(rows * col_loc_bytes);
        for row in 0..rows {
            let off = row * full_stride + r * col_loc_bytes;
            out.extend_from_slice(&full[off..off + col_loc_bytes]);
        }
        Ok(out)
    }

    /// Bulk-loads & TP4-shards `n_experts` MXFP4 routed experts (`384` for text, `128` for D-Spark MTP)
    /// in 64-expert streaming batches over 200GbE Ring4 RDMA:
    /// - `w1`/`w3`: HF `[2304, 2560]` -> rank-local `[576, 2560]` (row-sharded)
    /// - `s1`/`s3`: HF `[2304, 160]`  -> rank-local `[576, 160]`  (row-sharded)
    /// - `w2`:      HF `[5120, 1152]` -> rank-local `[5120, 288]` (col-sharded)
    /// - `s2`:      HF `[5120, 72]`   -> rank-local `[5120, 18]`  (col-sharded)
    #[allow(clippy::too_many_arguments)]
    pub fn read_experts_tp4_bulk(
        &mut self,
        ring: &mut Ring4Session,
        prefix: &str,
        n_experts: usize,
        w1_all: &mut Vec<u8>,
        s1_all: &mut Vec<u8>,
        w3_all: &mut Vec<u8>,
        s3_all: &mut Vec<u8>,
        w2_all: &mut Vec<u8>,
        s2_all: &mut Vec<u8>,
    ) -> Result<(), String> {
        const W1_EXP_LOC: usize = 576 * 2560;
        const S1_EXP_LOC: usize = 576 * 160;
        const W2_EXP_LOC: usize = 5120 * 288;
        const S2_EXP_LOC: usize = 5120 * 18;
        const BATCH: usize = 32; // 32 experts x 4 ranks x ~6 MB = ~750 MB peak, 12 RDMA batches/layer

        let r = self.rank();
        w1_all.clear();
        s1_all.clear();
        w3_all.clear();
        s3_all.clear();
        w2_all.clear();
        s2_all.clear();

        let mut b_start = 0usize;
        while b_start < n_experts {
            let cnt = (n_experts - b_start).min(BATCH);
            // Helper closure for row-sharded w1/w3 (weights) and s1/s3 (scales)
            for (tag, is_scale, exp_loc, dst) in [
                ("w1.weight", false, W1_EXP_LOC, &mut *w1_all),
                ("w1.scale", true, S1_EXP_LOC, &mut *s1_all),
                ("w3.weight", false, W1_EXP_LOC, &mut *w3_all),
                ("w3.scale", true, S1_EXP_LOC, &mut *s3_all),
            ] {
                let packed = match self {
                    Self::HfHead { st } => {
                        let mut buf = vec![0u8; 4 * cnt * exp_loc];
                        for i in 0..cnt {
                            let eid = b_start + i;
                            let k = format!("{prefix}.ffn.experts.{eid}.{tag}");
                            let raw = if is_scale { st.read_scale_ue8m0(&k)? } else { st.read_raw(&k)?.0 };
                            if raw.len() != 4 * exp_loc {
                                return Err(format!("expert tensor {k} exact size mismatch: got {} B, expected {} B", raw.len(), 4 * exp_loc));
                            }
                            for rk in 0..4 {
                                let dst_off = (rk * cnt + i) * exp_loc;
                                buf[dst_off..dst_off + exp_loc]
                                    .copy_from_slice(&raw[rk * exp_loc..(rk + 1) * exp_loc]);
                            }
                        }
                        Some(buf)
                    }
                    Self::HfWorker { .. } => None,
                };
                let all_rk = ring4_bcast_blob(ring, r, packed.as_deref())?;
                let rk_bytes = cnt * exp_loc;
                dst.extend_from_slice(&all_rk[r * rk_bytes..(r + 1) * rk_bytes]);
            }

            // Column-sharded w2.weight ([5120, 1152] -> 4x [5120, 288]) & w2.scale ([5120, 72] -> 4x [5120, 18])
            for (tag, is_scale, col_loc, exp_loc, dst) in [
                ("w2.weight", false, 288usize, W2_EXP_LOC, &mut *w2_all),
                ("w2.scale", true, 18usize, S2_EXP_LOC, &mut *s2_all),
            ] {
                let full_stride = col_loc * 4;
                let packed = match self {
                    Self::HfHead { st } => {
                        let mut buf = vec![0u8; 4 * cnt * exp_loc];
                        for i in 0..cnt {
                            let eid = b_start + i;
                            let k = format!("{prefix}.ffn.experts.{eid}.{tag}");
                            let raw = if is_scale { st.read_scale_ue8m0(&k)? } else { st.read_raw(&k)?.0 };
                            if raw.len() != 5120 * full_stride {
                                return Err(format!("expert tensor {k} exact size mismatch: got {} B, expected {} B", raw.len(), 5120 * full_stride));
                            }
                            for rk in 0..4 {
                                let base = (rk * cnt + i) * exp_loc;
                                for row in 0..5120 {
                                    let s_off = row * full_stride + rk * col_loc;
                                    let d_off = base + row * col_loc;
                                    buf[d_off..d_off + col_loc].copy_from_slice(&raw[s_off..s_off + col_loc]);
                                }
                            }
                        }
                        Some(buf)
                    }
                    Self::HfWorker { .. } => None,
                };
                let all_rk = ring4_bcast_blob(ring, r, packed.as_deref())?;
                let rk_bytes = cnt * exp_loc;
                dst.extend_from_slice(&all_rk[r * rk_bytes..(r + 1) * rk_bytes]);
            }

            b_start += cnt;
        }
        Ok(())
    }

    /// Reads rank-sliced LM head (`head.weight`: `[32320, 5120]` BF16) and computes
    /// in-memory 0-ULP `CertInt8Head` on the fly.
    pub fn read_head_and_cert(&mut self, ring: &mut Ring4Session) -> Result<(Vec<u8>, Option<CertInt8Head>), String> {
        let per_rank_bytes = VOCAB_LOCAL * HIDDEN_SIZE * 2;
        let r = self.rank();
        let head_b = self.read_rank_contig_slice(ring, "head.weight", per_rank_bytes)?;
        let cert = build_cert_int8_head_from_bf16(
            &head_b,
            r as u32,
            4,
            (VOCAB_LOCAL * 4) as u32,
            VOCAB_LOCAL,
            HIDDEN_SIZE,
        )
        .ok();
        Ok((head_b, cert))
    }

    /// Checks across all 4 ranks whether an optional tensor (like `mtp.0.main_proj.weight`) exists.
    pub fn has_optional(&mut self, ring: &mut Ring4Session, name: &str) -> Result<bool, String> {
        let mut flag = [0u8; 1];
        if let Self::HfHead { st } = self {
            flag[0] = if st.has(name) { 1 } else { 0 };
        }
        ring.bcast_cmd(&mut flag)
            .map_err(|rc| format!("Ring4 bcast_cmd has_optional({name}) rc={rc}"))?;
        Ok(flag[0] != 0)
    }

    pub fn is_hf_head(&self) -> bool {
        matches!(self, Self::HfHead { .. })
    }

    pub fn is_hf_worker(&self) -> bool {
        matches!(self, Self::HfWorker { .. })
    }

    /// Returns direct Hugging Face Safetensors file paths + exact tensor offsets for L1 & L14 Engram tables
    /// (enables 100% zero-conversion `O_DIRECT` + `io_uring` Engram reads directly from raw HF shards).
    pub fn engram_hf_specs(&self) -> Result<Option<(HfEngramLayerSpec, HfEngramLayerSpec)>, String> {
        let Self::HfHead { st } = self else {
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

    /// Loads `mtp.2.confidence_head` (`5377` f32s) directly from Hugging Face `*.safetensors`.
    pub fn read_dspark_confidence_head(&mut self, ring: &mut Ring4Session) -> Result<Option<Vec<f32>>, String> {
        if self.has_optional(ring, "mtp.2.confidence_head.weight")? {
            let mut wf = self.read_replicated_f32(ring, "mtp.2.confidence_head.weight")?;
            if self.has_optional(ring, "mtp.2.confidence_head.bias")? {
                wf.extend_from_slice(&self.read_replicated_f32(ring, "mtp.2.confidence_head.bias")?);
            } else if wf.len() == 5376 {
                wf.push(0.0f32);
            }
            if wf.len() == 5377 {
                return Ok(Some(wf));
            }
        }
        Ok(None)
    }

    /// Packs the 266 BF16 vision tensors directly from HF Safetensors into an in-memory `WFVIS1` buffer
    /// (zero disk writes — Rank 0 only).
    pub fn pack_vision_in_memory(&mut self) -> Result<Option<Vec<u8>>, String> {
        match self {
            Self::HfHead { st } => pack_vision_bf16_to_vec(st),
            _ => Ok(None),
        }
    }
}
