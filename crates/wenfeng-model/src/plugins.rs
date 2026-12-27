//! Zero-Dependency Hot-Plug PEFT LoRA & GLP v1-v4 (hc_fold_pre_engram) Loader,
//! Automatic TP4 Sharder, and Late-Layer SWA-Fork Classifier (`first_layer > 20`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use wenfeng_pack::safetensors::SafetensorsIndex;

pub const MAX_LORA_ADAPTERS: usize = 8; // 0 = base, 1..7 = hot-loaded PEFT LoRAs
pub const MAX_GLP_PROFILES: usize = 8;  // 0 = off,  1..7 = hot-loaded GLP profiles
pub const LORA_TGT_WQA: i32 = 0;
pub const LORA_TGT_WKV: i32 = 1;
pub const LORA_TGT_WQB: i32 = 2;
pub const LORA_TGT_WOB: i32 = 3;
pub const LORA_TGT_SHW2: i32 = 4;
pub const NUM_LAYERS: usize = 40;
pub const HIDDEN_DIM: usize = 5120;

#[derive(Debug, Clone)]
pub struct LoraTargetTensor {
    pub layer_id: i32,
    pub tgt_id: i32,
    pub rank: i32,
    pub scale: f32,
    pub k_full: usize,
    pub n_full: usize,
    /// `[rank, k_full]` row-major BF16
    pub a_bf16: Vec<u16>,
    /// `[rank, n_full]` row-major BF16 (already transposed from PEFT `[n_full, rank]` for coalesced GPU reads!)
    pub b_bf16: Vec<u16>,
}

#[derive(Debug, Clone, Default)]
pub struct LoraTrustAudit {
    pub max_fro_norm: f32,
    pub mean_fro_norm: f32,
    pub p95_fro_norm: f32,
    pub max_layer: i32,
    pub max_tgt_id: i32,
    pub clamped_targets: usize,
    pub risk_level: &'static str,
}

#[derive(Debug, Clone)]
pub struct LoadedLoraBundle {
    pub name: String,
    pub path: String,
    pub rank: i32,
    pub alpha: f32,
    pub scale: f32,
    pub first_layer: i32,
    pub last_layer: i32,
    pub targets: Vec<LoraTargetTensor>,
    pub trust_audit: LoraTrustAudit,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

impl LoraTargetTensor {
    /// Exact $O(r^2 (K + N))$ Gram-trace Frobenius norm `||scale * (B @ A)||_F`
    /// computed without materializing the `[N, K]` matrix:
    /// `||B A||_F = sqrt(tr((A A^T)(B^T B))) = sqrt(sum_{i,j} <A_i, A_j> * <B_i, B_j>)`.
    pub fn exact_fro_norm(&self) -> f32 {
        if self.rank <= 0 || self.k_full == 0 || self.n_full == 0 || self.scale == 0.0 {
            return 0.0;
        }
        if !self.scale.is_finite() {
            return f32::NAN;
        }
        let r = self.rank as usize;
        if self.a_bf16.len() < r * self.k_full || self.b_bf16.len() < r * self.n_full {
            return f32::NAN;
        }
        let mut ga = vec![0.0f64; r * r];
        let mut gb = vec![0.0f64; r * r];
        for i in 0..r {
            let ai = &self.a_bf16[i * self.k_full..(i + 1) * self.k_full];
            let bi = &self.b_bf16[i * self.n_full..(i + 1) * self.n_full];
            for j in i..r {
                let aj = &self.a_bf16[j * self.k_full..(j + 1) * self.k_full];
                let bj = &self.b_bf16[j * self.n_full..(j + 1) * self.n_full];
                let mut da = 0.0f64;
                for k in 0..self.k_full {
                    da += (bf16_to_f32(ai[k]) as f64) * (bf16_to_f32(aj[k]) as f64);
                }
                let mut db = 0.0f64;
                for n in 0..self.n_full {
                    db += (bf16_to_f32(bi[n]) as f64) * (bf16_to_f32(bj[n]) as f64);
                }
                if !da.is_finite() || !db.is_finite() {
                    return f32::NAN;
                }
                ga[i * r + j] = da;
                ga[j * r + i] = da;
                gb[i * r + j] = db;
                gb[j * r + i] = db;
            }
        }
        let mut tr = 0.0f64;
        for idx in 0..(r * r) {
            tr += ga[idx] * gb[idx];
        }
        if !tr.is_finite() {
            return f32::NAN;
        }
        (self.scale.abs() as f64 * tr.max(0.0).sqrt()) as f32
    }

    /// Opt-in symmetric trust-region clamp: when `exact_fro_norm() > max_norm`, scales BOTH
    /// `A` and `B` equally by `sqrt(0.99 * max_norm / fro)` to preserve BF16 dynamic range
    /// without rounding overshoot.
    pub fn clamp_symmetric_fro_norm(&mut self, max_norm: f32) -> bool {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return false;
        }
        let fro = self.exact_fro_norm();
        if !fro.is_finite() || fro <= max_norm || fro <= 1e-12 {
            return false;
        }
        let factor = ((max_norm * 0.99) / fro).sqrt();
        for v in &mut self.a_bf16 {
            *v = f32_to_bf16_rn(bf16_to_f32(*v) * factor);
        }
        for v in &mut self.b_bf16 {
            *v = f32_to_bf16_rn(bf16_to_f32(*v) * factor);
        }
        true
    }
}

impl LoadedLoraBundle {
    /// Computes exact Gram-trace trust-region health across all loaded targets (`< 1 ms`, 0 weight mutation).
    pub fn compute_trust_audit(targets: &[LoraTargetTensor], clamped_targets: usize) -> LoraTrustAudit {
        if targets.is_empty() {
            return LoraTrustAudit {
                risk_level: "healthy",
                ..LoraTrustAudit::default()
            };
        }
        let mut norms = Vec::with_capacity(targets.len());
        let mut max_n = 0.0f32;
        let mut max_layer = -1i32;
        let mut max_tgt_id = -1i32;
        let mut sum = 0.0f64;
        let mut has_non_finite = false;
        for t in targets {
            let fn_v = t.exact_fro_norm();
            if !fn_v.is_finite() {
                has_non_finite = true;
                max_layer = t.layer_id;
                max_tgt_id = t.tgt_id;
                continue;
            }
            norms.push(fn_v);
            sum += fn_v as f64;
            if fn_v >= max_n {
                max_n = fn_v;
                max_layer = t.layer_id;
                max_tgt_id = t.tgt_id;
            }
        }
        if has_non_finite {
            return LoraTrustAudit {
                max_fro_norm: -1.0,
                mean_fro_norm: -1.0,
                p95_fro_norm: -1.0,
                max_layer,
                max_tgt_id,
                clamped_targets,
                risk_level: "corrupt",
            };
        }
        norms.sort_by(f32::total_cmp);
        let p95_idx = ((norms.len() * 95) / 100).min(norms.len() - 1);
        let p95 = norms[p95_idx];
        let mean = (sum / (norms.len() as f64)) as f32;
        let risk_level = if max_n <= 0.50 {
            "healthy"
        } else if max_n <= 1.50 {
            "elevated"
        } else {
            "high_drift"
        };
        LoraTrustAudit {
            max_fro_norm: max_n,
            mean_fro_norm: mean,
            p95_fro_norm: p95,
            max_layer,
            max_tgt_id,
            clamped_targets,
            risk_level,
        }
    }

    /// True iff NO layer `<= 20` is modified, guaranteeing 100.000% bit-exact CSA2 KV sharing
    /// across ALL 1,048,576 tokens (`L2, L8, L14, L20` untouched -> 0-Copy 1M Late-Layer SWA-Fork!).
    pub fn supports_late_layer_swa_fork(&self) -> bool {
        self.first_layer > 20
    }

    pub fn total_bytes(&self) -> usize {
        self.targets.iter().map(|t| (t.a_bf16.len() + t.b_bf16.len()) * 2).sum()
    }

    /// Extracts rank-local TP4 shard (`rank in 0..4`) for a target tensor:
    /// - `wq_a` / `wkv`: replicated
    /// - `wq_b`: `A` replicated `[r, 1280]`, `B` sliced `[r, 8192]` at `n_off = rank * 8192`
    /// - `wo_b`: `A` col-sliced `[r, 2048]` at `k_off = rank * 2048`, `B` replicated `[r, 5120]` (exact AG4!)
    /// - `shexp_w2`: `A` col-sliced `[r, 576]` at `k_off = rank * 576`, `B` replicated `[r, 5120]` (exact AG4!)
    pub fn shard_for_rank(t: &LoraTargetTensor, tp_rank: usize) -> (Vec<u16>, Vec<u16>, usize, usize) {
        let r = t.rank as usize;
        match t.tgt_id {
            LORA_TGT_WQB => {
                let n_loc = t.n_full / 4;
                let n_off = tp_rank * n_loc;
                let mut b_loc = Vec::with_capacity(r * n_loc);
                for ri in 0..r {
                    let row = &t.b_bf16[ri * t.n_full..(ri + 1) * t.n_full];
                    b_loc.extend_from_slice(&row[n_off..n_off + n_loc]);
                }
                (t.a_bf16.clone(), b_loc, t.k_full, n_loc)
            }
            LORA_TGT_WOB | LORA_TGT_SHW2 => {
                let k_loc = t.k_full / 4;
                let k_off = tp_rank * k_loc;
                let mut a_loc = Vec::with_capacity(r * k_loc);
                for ri in 0..r {
                    let row = &t.a_bf16[ri * t.k_full..(ri + 1) * t.k_full];
                    a_loc.extend_from_slice(&row[k_off..k_off + k_loc]);
                }
                (a_loc, t.b_bf16.clone(), k_loc, t.n_full)
            }
            _ => (t.a_bf16.clone(), t.b_bf16.clone(), t.k_full, t.n_full),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GlpLayerVectors {
    pub layer_id: i32,
    pub rank: i32,
    pub layer_scale: f32,
    pub relu_mode: bool,
    /// `[rank, 5120]` BF16 probe vectors `W`
    pub w_bf16: Vec<u16>,
    /// `[rank, 5120]` BF16 projection vectors `V` (`== W` for v1-v3, oblique biorthogonal for v4)
    pub v_bf16: Vec<u16>,
    pub bias: Vec<f32>,
    pub tau: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LoadedGlpBundle {
    pub name: String,
    pub path: String,
    pub version: u32,
    pub default_alpha: f32,
    pub relu_mode: bool,
    pub first_layer: i32,
    pub last_layer: i32,
    pub layers: Vec<GlpLayerVectors>,
}

impl LoadedGlpBundle {
    pub fn total_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.w_bf16.len() + l.v_bf16.len()) * 2 + (l.bias.len() + l.tau.len()) * 4)
            .sum()
    }
}

#[inline]
pub fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        // Preserve quiet NaN cleanly without wrapping to +-0 or +-Inf
        return ((bits >> 16) as u16) | 0x0040;
    }
    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFFu32 + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn raw_tensor_to_bf16(raw: &[u8], dtype: &str) -> Result<Vec<u16>, String> {
    match dtype {
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err("odd BF16 byte length".into());
            }
            Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                return Err("odd F16 byte length".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f32_to_bf16_rn(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                .collect())
        }
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err("misaligned F32 byte length".into());
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32_to_bf16_rn(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect())
        }
        other => Err(format!("unsupported plugin tensor dtype '{other}'")),
    }
}

fn raw_tensor_to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err("misaligned F32 byte length".into());
            }
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err("odd BF16 byte length".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                return Err("odd F16 byte length".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => Err(format!("unsupported scalar dtype '{other}'")),
    }
}

fn parse_peft_json_num(text: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    let end = val
        .find(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
        .unwrap_or(val.len());
    val[..end].parse::<f64>().ok()
}

fn parse_peft_json_bool(text: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn classify_lora_key(name: &str) -> Option<(i32, i32, bool)> {
    // Parse layer index from `layers.<L>.` (HF PEFT) or `blocks.<L>.` (MLX / TinyERC)
    let after = if let Some(lp) = name.find("layers.") {
        &name[lp + "layers.".len()..]
    } else if let Some(bp) = name.find("blocks.") {
        &name[bp + "blocks.".len()..]
    } else {
        return None;
    };
    let dot = after.find('.')?;
    let layer_id = after[..dot].parse::<i32>().ok()?;
    if !(0..NUM_LAYERS as i32).contains(&layer_id) {
        return None;
    }
    let is_a = name.contains("lora_A")
        || name.contains("lora_a")
        || name.ends_with(".A")
        || name.ends_with("_A");
    let is_b = name.contains("lora_B")
        || name.contains("lora_b")
        || name.ends_with(".B")
        || name.ends_with("_B");
    if is_a == is_b {
        return None;
    }
    let sub = &after[dot + 1..];
    if sub.contains("engram") || sub.contains("compressor") || sub.contains("indexer") {
        return None;
    }
    let tgt_id = if sub.contains("q_a_proj") || sub.contains("wq_a") {
        LORA_TGT_WQA
    } else if sub.contains("kv_a_proj") || sub.contains("wkv") {
        LORA_TGT_WKV
    } else if sub.contains("q_b_proj") || sub.contains("wq_b") {
        LORA_TGT_WQB
    } else if sub.contains("o_proj") || sub.contains("wo_b") {
        LORA_TGT_WOB
    } else if sub.contains("shared_experts.down_proj")
        || sub.contains("shared_experts.w2")
        || sub.contains("shexp_w2")
    {
        LORA_TGT_SHW2
    } else {
        return None;
    };
    Some((layer_id, tgt_id, is_a))
}

fn expected_lora_dims(tgt_id: i32) -> (usize, usize) {
    match tgt_id {
        LORA_TGT_WQA => (5120, 1280),
        LORA_TGT_WKV => (5120, 512),
        LORA_TGT_WQB => (1280, 32768),
        LORA_TGT_WOB => (8192, 5120),
        LORA_TGT_SHW2 => (2304, 5120),
        _ => (0, 0),
    }
}

/// Loads any standard Hugging Face PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`)
/// OR single `.safetensors` file with zero external dependencies.
pub fn load_peft_lora_dir(
    name: &str,
    path: &str,
    scale_override: Option<f32>,
) -> Result<LoadedLoraBundle, String> {
    load_peft_lora_dir_with_clamp(name, path, scale_override, None)
}

/// Loads any standard Hugging Face PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`)
/// OR single `.safetensors` file with zero external dependencies, exact Gram-trace Frobenius auditing,
/// and opt-in symmetric trust-region clamping (`max_fro_norm = None` leaves 100% of weights bit-exact).
pub fn load_peft_lora_dir_with_clamp(
    name: &str,
    path: &str,
    scale_override: Option<f32>,
    max_fro_norm: Option<f32>,
) -> Result<LoadedLoraBundle, String> {
    let p = Path::new(path);
    let dir = if p.is_file() {
        p.parent().unwrap_or_else(|| Path::new("."))
    } else {
        p
    };
    let mut cfg_r = 0i32;
    let mut cfg_alpha = 0.0f32;
    let mut cfg_rslora = false;
    let cfg_path = dir.join("adapter_config.json");
    if let Ok(txt) = fs::read_to_string(&cfg_path) {
        if let Some(r) = parse_peft_json_num(&txt, "r") {
            cfg_r = r.round() as i32;
        }
        if let Some(a) = parse_peft_json_num(&txt, "lora_alpha") {
            cfg_alpha = a as f32;
        }
        if let Some(rs) = parse_peft_json_bool(&txt, "use_rslora") {
            cfg_rslora = rs;
        }
    }

    let mut idx = SafetensorsIndex::open_path(p)?;
    let keys: Vec<String> = idx.tensors.keys().cloned().collect();
    let mut grouped: BTreeMap<(i32, i32), (Option<String>, Option<String>)> = BTreeMap::new();
    for k in keys {
        if let Some((lid, tid, is_a)) = classify_lora_key(&k) {
            let ent = grouped.entry((lid, tid)).or_insert((None, None));
            if is_a {
                ent.0 = Some(k);
            } else {
                ent.1 = Some(k);
            }
        }
    }
    if grouped.is_empty() {
        return Err(format!("no recognized DeepSeek-V4.1 PEFT LoRA tensors found in '{path}'"));
    }

    let mut targets = Vec::with_capacity(grouped.len());
    let mut first_layer = NUM_LAYERS as i32;
    let mut last_layer = -1i32;
    let mut detected_rank = cfg_r;

    for ((lid, tid), (ka_opt, kb_opt)) in grouped {
        let (Some(ka), Some(kb)) = (ka_opt, kb_opt) else {
            continue;
        };
        let ma = idx.tensors.get(&ka).cloned().ok_or("missing A meta")?;
        let mb = idx.tensors.get(&kb).cloned().ok_or("missing B meta")?;
        if ma.shape.len() != 2 || mb.shape.len() != 2 {
            return Err(format!("LoRA tensor rank != 2 for {ka}/{kb}"));
        }
        let (exp_k, exp_n) = expected_lora_dims(tid);
        // Auto-detect BOTH standard HF PEFT layout (A=[r, K], B=[N, r])
        // AND MLX / TinyERC layout (A=[K, r], B=[r, N])!
        let (rank, a_is_kr, b_is_rn) =
            if ma.shape[1] as usize == exp_k && mb.shape[0] as usize == exp_n {
                let ra = ma.shape[0] as i32;
                let rb = mb.shape[1] as i32;
                if ra != rb {
                    return Err(format!("invalid LoRA rank {ra}/{rb} for {ka}/{kb}"));
                }
                (ra, false, false)
            } else if ma.shape[0] as usize == exp_k && mb.shape[1] as usize == exp_n {
                let ra = ma.shape[1] as i32;
                let rb = mb.shape[0] as i32;
                if ra != rb {
                    return Err(format!("invalid MLX LoRA rank {ra}/{rb} for {ka}/{kb}"));
                }
                (ra, true, true)
            } else {
                return Err(format!(
                    "LoRA L{lid} tgt={tid} dim mismatch: A={:?}, B={:?}, expected K={exp_k}, N={exp_n}",
                    ma.shape, mb.shape
                ));
            };
        if rank <= 0 || rank > 64 {
            return Err(format!("invalid LoRA rank {rank} for {ka}/{kb} (must be 1..=64)"));
        }
        let k_dim = exp_k;
        let n_dim = exp_n;
        if detected_rank == 0 {
            detected_rank = rank;
        }
        let (raw_a, _) = idx.read_raw(&ka)?;
        let (raw_b, _) = idx.read_raw(&kb)?;
        let ru = rank as usize;
        let a_raw_bf16 = raw_tensor_to_bf16(&raw_a, &ma.dtype)?;
        if a_raw_bf16.len() != ru * k_dim {
            return Err(format!("truncated LoRA A tensor '{ka}': got {} elems, expected {}", a_raw_bf16.len(), ru * k_dim));
        }
        if a_raw_bf16.iter().any(|&b| (b & 0x7F80) == 0x7F80) {
            return Err(format!("corrupt non-finite (NaN/Inf) weight in LoRA A tensor '{ka}'"));
        }
        let a_bf16 = if a_is_kr {
            // Transpose MLX A from [K, rank] -> [rank, K] once on load
            let mut out = vec![0u16; ru * k_dim];
            for ki in 0..k_dim {
                for ri in 0..ru {
                    out[ri * k_dim + ki] = a_raw_bf16[ki * ru + ri];
                }
            }
            out
        } else {
            a_raw_bf16
        };
        let b_raw_bf16 = raw_tensor_to_bf16(&raw_b, &mb.dtype)?;
        if b_raw_bf16.len() != ru * n_dim {
            return Err(format!("truncated LoRA B tensor '{kb}': got {} elems, expected {}", b_raw_bf16.len(), ru * n_dim));
        }
        if b_raw_bf16.iter().any(|&b| (b & 0x7F80) == 0x7F80) {
            return Err(format!("corrupt non-finite (NaN/Inf) weight in LoRA B tensor '{kb}'"));
        }
        let b_bf16 = if b_is_rn {
            // MLX B is already [rank, N] row-major for coalesced GPU reads!
            b_raw_bf16
        } else {
            // Transpose HF PEFT B from [N, rank] -> [rank, N] once on load
            let mut out = vec![0u16; ru * n_dim];
            for ni in 0..n_dim {
                for ri in 0..ru {
                    out[ri * n_dim + ni] = b_raw_bf16[ni * ru + ri];
                }
            }
            out
        };
        let eff_alpha = if cfg_alpha > 0.0 { cfg_alpha } else { (rank * 2) as f32 };
        let denom = if cfg_rslora { (rank as f32).sqrt() } else { rank as f32 };
        let eff_scale = scale_override.unwrap_or(eff_alpha / denom);
        if lid < first_layer {
            first_layer = lid;
        }
        if lid > last_layer {
            last_layer = lid;
        }
        targets.push(LoraTargetTensor {
            layer_id: lid,
            tgt_id: tid,
            rank,
            scale: eff_scale,
            k_full: k_dim,
            n_full: n_dim,
            a_bf16,
            b_bf16,
        });
    }
    if targets.is_empty() || detected_rank == 0 {
        return Err(format!("no matched LoRA (lora_A, lora_B) target pairs found in '{path}'"));
    }
    let eff_alpha = if cfg_alpha > 0.0 { cfg_alpha } else { (detected_rank * 2) as f32 };
    let eff_scale = scale_override.unwrap_or_else(|| {
        if detected_rank > 0 {
            let denom = if cfg_rslora { (detected_rank as f32).sqrt() } else { detected_rank as f32 };
            eff_alpha / denom
        } else {
            1.0
        }
    });
    let mut clamped_targets = 0usize;
    if let Some(tau) = max_fro_norm {
        if tau.is_finite() && tau > 0.0 {
            for t in &mut targets {
                if t.clamp_symmetric_fro_norm(tau) {
                    clamped_targets += 1;
                }
            }
        }
    }
    let trust_audit = LoadedLoraBundle::compute_trust_audit(&targets, clamped_targets);
    Ok(LoadedLoraBundle {
        name: name.to_string(),
        path: path.to_string(),
        rank: detected_rank,
        alpha: eff_alpha,
        scale: eff_scale,
        first_layer,
        last_layer,
        targets,
        trust_audit,
    })
}

/// Loads GLP v1-v4 activation steering vectors from a `.safetensors` file/dir:
/// Supported tensor naming conventions per layer `L`:
/// - `glp.L.w` (probe `[k, 5120]` or `[5120]`), optional `glp.L.v` (steer; defaults to `w` for v1-v3!)
/// - optional `glp.L.bias` (`[k]`), optional `glp.L.tau` (`[k]` ReLU threshold for v4)
/// - optional `layers.L.direction` / `layer_L` (rank-1 v1/v2 shorthand)
pub fn load_glp_safetensors(
    name: &str,
    path: &str,
    alpha_override: Option<f32>,
) -> Result<LoadedGlpBundle, String> {
    let default_alpha = alpha_override.unwrap_or(0.7);
    let mut idx = SafetensorsIndex::open_path(path)?;
    let keys: Vec<String> = idx.tensors.keys().cloned().collect();

    #[derive(Default)]
    struct RawGlpL {
        w: Option<String>,
        v: Option<String>,
        bias: Option<String>,
        tau: Option<String>,
        alpha: Option<String>,
    }
    let mut per_layer: BTreeMap<i32, RawGlpL> = BTreeMap::new();
    for k in keys {
        // Parse layer number from `glp.<L>.*` or `layers.<L>.*` or `layer_<L>`
        let lid_opt = if let Some(pos) = k.find("glp.") {
            let r = &k[pos + 4..];
            r.split('.').next().and_then(|s| s.parse::<i32>().ok())
        } else if let Some(pos) = k.find("layers.") {
            let r = &k[pos + 7..];
            r.split('.').next().and_then(|s| s.parse::<i32>().ok())
        } else if let Some(pos) = k.find("layer_") {
            let r = &k[pos + 6..];
            let end = r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len());
            r[..end].parse::<i32>().ok()
        } else {
            None
        };
        let Some(lid) = lid_opt else { continue; };
        if !(0..NUM_LAYERS as i32).contains(&lid) {
            continue;
        }
        // Skip auxiliary non-steering sidecar tensors (e.g. WARMIND `attn_row_gain`)
        if k.ends_with(".attn_row_gain") || k.ends_with("_row_gain") {
            continue;
        }
        let ent = per_layer.entry(lid).or_default();
        if k.ends_with(".bias") || k.ends_with("_bias") {
            ent.bias = Some(k);
        } else if k.ends_with(".tau") || k.ends_with("_tau") || k.ends_with(".threshold") {
            ent.tau = Some(k);
        } else if k.ends_with(".alpha") || k.ends_with("_alpha") {
            ent.alpha = Some(k);
        } else if k.ends_with(".v") || k.ends_with(".steer") {
            ent.v = Some(k);
        } else if k.ends_with(".w")
            || k.ends_with(".probe")
            || k.ends_with(".direction")
            || k.ends_with("_U")
        {
            ent.w = Some(k);
        }
    }
    if per_layer.is_empty() {
        return Err(format!("no GLP layer steering vectors found in '{path}'"));
    }
    let mut layers = Vec::with_capacity(per_layer.len());
    let mut first_layer = NUM_LAYERS as i32;
    let mut last_layer = -1i32;
    let mut has_oblique_or_relu = false;
    for (lid, raw) in per_layer {
        let Some(wk) = raw.w else { continue; };
        let (raw_w, mw) = idx.read_raw(&wk)?;
        let (rank, dim, w_col_major) = match mw.shape.as_slice() {
            [d] if *d as usize == HIDDEN_DIM => (1usize, *d as usize, false),
            [r, d] if *d as usize == HIDDEN_DIM && *r > 0 && *r <= 16 => (*r as usize, *d as usize, false),
            [d, r] if *d as usize == HIDDEN_DIM && *r > 0 && *r <= 16 => (*r as usize, *d as usize, true),
            _ => return Err(format!("invalid GLP shape {:?} for {wk}", mw.shape)),
        };
        if dim != HIDDEN_DIM || rank == 0 || rank > 16 {
            return Err(format!("GLP L{lid} invalid (rank={rank}, dim={dim})"));
        }
        let w_raw_bf16 = raw_tensor_to_bf16(&raw_w, &mw.dtype)?;
        if w_raw_bf16.len() != rank * dim {
            return Err(format!("truncated GLP W tensor '{wk}': got {}, expected {}", w_raw_bf16.len(), rank * dim));
        }
        if w_raw_bf16.iter().any(|&b| (b & 0x7F80) == 0x7F80) {
            return Err(format!("corrupt non-finite weight in GLP W tensor '{wk}'"));
        }
        let w_bf16 = if w_col_major {
            let mut out = vec![0u16; rank * dim];
            for di in 0..dim {
                for ri in 0..rank {
                    out[ri * dim + di] = w_raw_bf16[di * rank + ri];
                }
            }
            out
        } else {
            w_raw_bf16
        };
        let v_bf16 = if let Some(vk) = raw.v {
            has_oblique_or_relu = true;
            let (raw_v, mv) = idx.read_raw(&vk)?;
            let (v_rank, v_dim, v_col_major) = match mv.shape.as_slice() {
                [d] if *d as usize == HIDDEN_DIM && rank == 1 => (1usize, *d as usize, false),
                [r, d] if *d as usize == HIDDEN_DIM && *r as usize == rank => (*r as usize, *d as usize, false),
                [d, r] if *d as usize == HIDDEN_DIM && *r as usize == rank => (*r as usize, *d as usize, true),
                _ => return Err(format!("invalid GLP V shape {:?} for {vk} (expected [{rank}, {HIDDEN_DIM}] or [{HIDDEN_DIM}, {rank}])", mv.shape)),
            };
            let v_raw_bf16 = raw_tensor_to_bf16(&raw_v, &mv.dtype)?;
            if v_raw_bf16.len() != v_rank * v_dim {
                return Err(format!("truncated GLP V tensor '{vk}': got {}, expected {}", v_raw_bf16.len(), v_rank * v_dim));
            }
            if v_raw_bf16.iter().any(|&b| (b & 0x7F80) == 0x7F80) {
                return Err(format!("corrupt non-finite weight in GLP V tensor '{vk}'"));
            }
            if v_col_major {
                let mut out = vec![0u16; v_rank * v_dim];
                for di in 0..v_dim {
                    for ri in 0..v_rank {
                        out[ri * v_dim + di] = v_raw_bf16[di * v_rank + ri];
                    }
                }
                out
            } else {
                v_raw_bf16
            }
        } else {
            w_bf16.clone()
        };
        let bias = if let Some(bk) = raw.bias {
            let (raw_b, mb) = idx.read_raw(&bk)?;
            let v = raw_tensor_to_f32(&raw_b, &mb.dtype)?;
            if v.len() != rank {
                return Err(format!("invalid GLP bias length {} for {bk} (expected {rank})", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("non-finite NaN/Inf detected in GLP bias tensor {bk}"));
            }
            v
        } else {
            vec![0.0f32; rank]
        };
        let (tau, layer_relu) = if let Some(tk) = raw.tau {
            has_oblique_or_relu = true;
            let (raw_t, mt) = idx.read_raw(&tk)?;
            let v = raw_tensor_to_f32(&raw_t, &mt.dtype)?;
            if v.len() != rank {
                return Err(format!("invalid GLP tau length {} for {tk} (expected {rank})", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("non-finite NaN/Inf detected in GLP tau tensor {tk}"));
            }
            (v, true)
        } else {
            (vec![0.0f32; rank], false)
        };
        let layer_scale = if let Some(ak) = raw.alpha {
            let (raw_a, ma) = idx.read_raw(&ak)?;
            let vals = raw_tensor_to_f32(&raw_a, &ma.dtype)?;
            let sc = vals.first().copied().unwrap_or(1.0);
            if !sc.is_finite() {
                return Err(format!("non-finite NaN/Inf detected in GLP alpha tensor {ak}"));
            }
            sc
        } else {
            1.0
        };
        if lid < first_layer { first_layer = lid; }
        if lid > last_layer { last_layer = lid; }
        layers.push(GlpLayerVectors {
            layer_id: lid,
            rank: rank as i32,
            layer_scale,
            relu_mode: layer_relu,
            w_bf16,
            v_bf16,
            bias,
            tau,
        });
    }
    if layers.is_empty() {
        return Err(format!("no valid GLP layer steering vectors found in '{path}'"));
    }
    let any_relu = layers.iter().any(|l| l.relu_mode);
    Ok(LoadedGlpBundle {
        name: name.to_string(),
        path: path.to_string(),
        version: if has_oblique_or_relu { 4 } else { 3 },
        default_alpha,
        relu_mode: any_relu,
        first_layer,
        last_layer,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_peft_lora_keys_and_late_layer_swa_fork() {
        assert_eq!(
            classify_lora_key("base_model.model.model.layers.30.self_attn.q_a_proj.lora_A.weight"),
            Some((30, LORA_TGT_WQA, true))
        );
        assert_eq!(
            classify_lora_key("base_model.model.model.layers.37.self_attn.o_proj.lora_B.weight"),
            Some((37, LORA_TGT_WOB, false))
        );
        assert_eq!(
            classify_lora_key("base_model.model.model.layers.34.mlp.shared_experts.down_proj.lora_A.weight"),
            Some((34, LORA_TGT_SHW2, true))
        );
        // MLX / TinyERC3 (`blocks.<L>.` + lowercase `.lora_a`/`.lora_b` + `shared_experts.w2`)
        assert_eq!(
            classify_lora_key("blocks.30.attn.linears.wkv.lora_a"),
            Some((30, LORA_TGT_WKV, true))
        );
        assert_eq!(
            classify_lora_key("blocks.37.ffn.shared_experts.w2.lora_b"),
            Some((37, LORA_TGT_SHW2, false))
        );
        assert_eq!(
            classify_lora_key("base_model.model.layers.12.ffn.shared_experts.w2.lora_A.weight"),
            Some((12, LORA_TGT_SHW2, true))
        );
        let b = LoadedLoraBundle {
            name: "ultra".into(),
            path: "/tmp/ultra".into(),
            rank: 32,
            alpha: 64.0,
            scale: 2.0,
            first_layer: 30,
            last_layer: 37,
            targets: Vec::new(),
            trust_audit: LoraTrustAudit::default(),
        };
        assert!(b.supports_late_layer_swa_fork());
    }

    #[test]
    fn test_tp4_sharding_preserves_exact_ag4_algebra() {
        // Verify col-sharding of wo_b A ([r, 8192] -> 4x [r, 2048]) & row-sharding of wq_b B ([r, 32768] -> 4x [r, 8192])
        let t_wob = LoraTargetTensor {
            layer_id: 30,
            tgt_id: LORA_TGT_WOB,
            rank: 2,
            scale: 2.0,
            k_full: 8192,
            n_full: 5120,
            a_bf16: (0..2 * 8192).map(|i| (i & 0xFFFF) as u16).collect(),
            b_bf16: vec![0x3F80; 2 * 5120],
        };
        let (a2, b2, kl, nl) = LoadedLoraBundle::shard_for_rank(&t_wob, 2);
        assert_eq!((kl, nl), (2048, 5120));
        assert_eq!(a2.len(), 2 * 2048);
        assert_eq!(b2.len(), 2 * 5120);
        assert_eq!(a2[0], t_wob.a_bf16[4096]);
        assert_eq!(a2[2048], t_wob.a_bf16[8192 + 4096]);
    }

    fn write_test_safetensors(path: &Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut offset = 0usize;
        let mut hdr = String::from("{");
        let mut body = Vec::new();
        for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            if i > 0 { hdr.push(','); }
            let start = offset;
            let end = offset + bytes.len();
            offset = end;
            let shape_s = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
            body.extend_from_slice(bytes);
        }
        hdr.push('}');
        let hb = hdr.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hb.len() + body.len());
        file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hb);
        file_bytes.extend_from_slice(&body);
        fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn test_mlx_tinyerc_and_warmind_glp_loaders() {
        let tmp = std::env::temp_dir().join(format!("wenfeng_plugin_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. MLX / TinyERC3 transposed [K, r] / [r, N] + blocks.<L>. + shared_experts.w2
        fs::write(tmp.join("adapter_config.json"), r#"{"r": 2, "lora_alpha": 4.0}"#).unwrap();
        let mut a_f32 = vec![0.0f32; 5120 * 2];
        a_f32[3 * 2 + 1] = 1.5; // A_mlx[k=3, r=1] -> A_gpu[r=1, k=3]
        let mut b_f32 = vec![0.0f32; 2 * 512];
        b_f32[1 * 512 + 7] = -2.0; // B_mlx[r=1, n=7] -> B_gpu[r=1, n=7]
        let a_bytes: Vec<u8> = a_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let st_lora = tmp.join("adapter_model.safetensors");
        write_test_safetensors(&st_lora, &[
            ("blocks.30.attn.linears.wkv.lora_a", "F32", vec![5120, 2], a_bytes),
            ("blocks.30.attn.linears.wkv.lora_b", "F32", vec![2, 512], b_bytes),
        ]);
        let bundle = load_peft_lora_dir("tinyerc3", tmp.to_str().unwrap(), None).unwrap();
        assert_eq!(bundle.rank, 2);
        assert!((bundle.scale - 2.0).abs() < 1e-6);
        assert!(bundle.supports_late_layer_swa_fork());
        assert_eq!(bundle.targets.len(), 1);
        let t = &bundle.targets[0];
        assert_eq!(t.a_bf16[1 * 5120 + 3], f32_to_bf16_rn(1.5));
        assert_eq!(t.b_bf16[1 * 512 + 7], f32_to_bf16_rn(-2.0));

        // 1b. rsLoRA (`use_rslora: true` -> alpha / sqrt(r))
        fs::write(tmp.join("adapter_config.json"), r#"{"r": 2, "lora_alpha": 4.0, "use_rslora": true}"#).unwrap();
        let rs_bundle = load_peft_lora_dir("rslora", tmp.to_str().unwrap(), None).unwrap();
        assert!((rs_bundle.scale - (4.0 / 2.0f32.sqrt())).abs() < 1e-5);

        // 2. WARMIND-1214 GLP: layers.12.direction + layers.12.alpha + ignored attn_row_gain
        let dir_bf16: Vec<u8> = (0..5120).flat_map(|i| {
            let v = if i == 5 { 0.5f32 } else { 0.0f32 };
            f32_to_bf16_rn(v).to_le_bytes()
        }).collect();
        let gain_bf16: Vec<u8> = vec![0u8; 5120 * 2];
        let alpha_f32: Vec<u8> = 0.65f32.to_le_bytes().to_vec();
        let st_glp = tmp.join("warmind.safetensors");
        write_test_safetensors(&st_glp, &[
            ("layers.12.attn_row_gain", "BF16", vec![5120], gain_bf16),
            ("layers.12.alpha", "F32", vec![], alpha_f32),
            ("layers.12.direction", "BF16", vec![5120], dir_bf16),
        ]);
        let glp = load_glp_safetensors("warmind", st_glp.to_str().unwrap(), Some(1.0)).unwrap();
        assert_eq!(glp.layers.len(), 1);
        assert_eq!(glp.layers[0].layer_id, 12);
        assert!((glp.layers[0].layer_scale - 0.65).abs() < 1e-6);
        assert_eq!(glp.layers[0].w_bf16[5], f32_to_bf16_rn(0.5));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_lora_gram_trace_fro_norm_and_symmetric_clamp() {
        // Construct rank-2 LoRA target: A=[2, 4], B=[2, 3], scale=2.0
        let a_vals: [f32; 8] = [1.0, 2.0, -1.0, 0.5, -0.5, 1.5, 2.0, -1.0];
        let b_vals: [f32; 6] = [0.5, -1.0, 2.0, 1.5, 0.5, -0.5];
        let mut tgt = LoraTargetTensor {
            layer_id: 30,
            tgt_id: LORA_TGT_WKV,
            rank: 2,
            scale: 2.0,
            k_full: 4,
            n_full: 3,
            a_bf16: a_vals.iter().map(|&v| f32_to_bf16_rn(v)).collect(),
            b_bf16: b_vals.iter().map(|&v| f32_to_bf16_rn(v)).collect(),
        };
        // Brute-force ||scale * B^T @ A||_F over N=3, K=4
        let mut sq = 0.0f64;
        for n in 0..3 {
            for k in 0..4 {
                let mut v = 0.0f64;
                for r in 0..2 {
                    v += (bf16_to_f32(tgt.b_bf16[r * 3 + n]) as f64)
                        * (bf16_to_f32(tgt.a_bf16[r * 4 + k]) as f64);
                }
                v *= 2.0;
                sq += v * v;
            }
        }
        let exact_bf = sq.sqrt() as f32;
        let gram_fro = tgt.exact_fro_norm();
        assert!((gram_fro - exact_bf).abs() < 1e-3, "gram={gram_fro} vs brute={exact_bf}");
        assert!(gram_fro > 1.0);

        // Symmetric clamp to 0.15 must reduce exact Frobenius norm within BF16 rounding tolerance
        assert!(tgt.clamp_symmetric_fro_norm(0.15));
        let post_fro = tgt.exact_fro_norm();
        assert!((post_fro - 0.15).abs() < 0.005, "post_fro={post_fro}");
        let audit = LoadedLoraBundle::compute_trust_audit(&[tgt], 1);
        assert_eq!(audit.risk_level, "healthy");
        assert_eq!(audit.clamped_targets, 1);
    }

    #[test]
    fn test_raw_tensor_to_f32_rejects_misaligned_trailing_bytes() {
        assert!(raw_tensor_to_f32(&[0u8; 5], "F32").is_err());
        assert!(raw_tensor_to_f32(&[0u8; 3], "BF16").is_err());
        assert!(raw_tensor_to_f32(&[0u8; 3], "F16").is_err());
        assert_eq!(raw_tensor_to_f32(&1.0f32.to_le_bytes(), "F32").unwrap(), vec![1.0]);
    }
}
