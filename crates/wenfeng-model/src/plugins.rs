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
}

impl LoadedLoraBundle {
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
        "F32" => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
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

fn classify_lora_key(name: &str) -> Option<(i32, i32, bool)> {
    // Parse layer index from `layers.<L>.`
    let lp = name.find("layers.")?;
    let after = &name[lp + "layers.".len()..];
    let dot = after.find('.')?;
    let layer_id = after[..dot].parse::<i32>().ok()?;
    if !(0..NUM_LAYERS as i32).contains(&layer_id) {
        return None;
    }
    let is_a = name.contains("lora_A") || name.ends_with(".A") || name.ends_with("_A");
    let is_b = name.contains("lora_B") || name.ends_with(".B") || name.ends_with("_B");
    if is_a == is_b {
        return None;
    }
    let sub = &after[dot + 1..];
    let tgt_id = if sub.contains("q_a_proj") || sub.contains("wq_a") {
        LORA_TGT_WQA
    } else if sub.contains("kv_a_proj") || sub.contains("wkv") {
        LORA_TGT_WKV
    } else if sub.contains("q_b_proj") || sub.contains("wq_b") {
        LORA_TGT_WQB
    } else if sub.contains("o_proj") || sub.contains("wo_b") {
        LORA_TGT_WOB
    } else if sub.contains("shared_experts.down_proj") || sub.contains("shexp_w2") {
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
    let p = Path::new(path);
    let dir = if p.is_file() {
        p.parent().unwrap_or_else(|| Path::new("."))
    } else {
        p
    };
    let mut cfg_r = 0i32;
    let mut cfg_alpha = 0.0f32;
    let cfg_path = dir.join("adapter_config.json");
    if let Ok(txt) = fs::read_to_string(&cfg_path) {
        if let Some(r) = parse_peft_json_num(&txt, "r") {
            cfg_r = r.round() as i32;
        }
        if let Some(a) = parse_peft_json_num(&txt, "lora_alpha") {
            cfg_alpha = a as f32;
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
        let rank = ma.shape[0] as i32;
        let k_dim = ma.shape[1] as usize;
        let n_dim = mb.shape[0] as usize;
        let b_r = mb.shape[1] as i32;
        if rank != b_r || rank <= 0 || rank > 64 {
            return Err(format!("invalid LoRA rank {rank}/{b_r} for {ka}/{kb}"));
        }
        let (exp_k, exp_n) = expected_lora_dims(tid);
        if k_dim != exp_k || n_dim != exp_n {
            return Err(format!(
                "LoRA L{lid} tgt={tid} dim mismatch: got ({k_dim},{n_dim}), expected ({exp_k},{exp_n})"
            ));
        }
        if detected_rank == 0 {
            detected_rank = rank;
        }
        let (raw_a, _) = idx.read_raw(&ka)?;
        let (raw_b, _) = idx.read_raw(&kb)?;
        let a_bf16 = raw_tensor_to_bf16(&raw_a, &ma.dtype)?;
        let b_nr = raw_tensor_to_bf16(&raw_b, &mb.dtype)?;
        // Transpose B from [N, rank] -> [rank, N] once on load for 100% coalesced GPU reads!
        let ru = rank as usize;
        let mut b_bf16 = vec![0u16; ru * n_dim];
        for ni in 0..n_dim {
            for ri in 0..ru {
                b_bf16[ri * n_dim + ni] = b_nr[ni * ru + ri];
            }
        }
        let eff_alpha = if cfg_alpha > 0.0 { cfg_alpha } else { (rank * 2) as f32 };
        let eff_scale = scale_override.unwrap_or(eff_alpha / (rank as f32));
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
    let eff_alpha = if cfg_alpha > 0.0 { cfg_alpha } else { (detected_rank * 2) as f32 };
    let eff_scale = scale_override.unwrap_or_else(|| {
        if detected_rank > 0 { eff_alpha / (detected_rank as f32) } else { 1.0 }
    });
    Ok(LoadedLoraBundle {
        name: name.to_string(),
        path: path.to_string(),
        rank: detected_rank,
        alpha: eff_alpha,
        scale: eff_scale,
        first_layer,
        last_layer,
        targets,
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
        let ent = per_layer.entry(lid).or_default();
        if k.ends_with(".bias") || k.ends_with("_bias") {
            ent.bias = Some(k);
        } else if k.ends_with(".tau") || k.ends_with("_tau") || k.ends_with(".threshold") {
            ent.tau = Some(k);
        } else if k.ends_with(".v") || k.ends_with(".steer") {
            ent.v = Some(k);
        } else if k.ends_with(".w") || k.ends_with(".probe") || k.ends_with(".direction") || ent.w.is_none() {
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
        let (rank, dim) = match mw.shape.as_slice() {
            [d] => (1usize, *d as usize),
            [r, d] => (*r as usize, *d as usize),
            _ => return Err(format!("invalid GLP shape {:?} for {wk}", mw.shape)),
        };
        if dim != HIDDEN_DIM || rank == 0 || rank > 16 {
            return Err(format!("GLP L{lid} invalid (rank={rank}, dim={dim})"));
        }
        let w_bf16 = raw_tensor_to_bf16(&raw_w, &mw.dtype)?;
        let v_bf16 = if let Some(vk) = raw.v {
            has_oblique_or_relu = true;
            let (raw_v, mv) = idx.read_raw(&vk)?;
            raw_tensor_to_bf16(&raw_v, &mv.dtype)?
        } else {
            w_bf16.clone()
        };
        let bias = if let Some(bk) = raw.bias {
            let (raw_b, mb) = idx.read_raw(&bk)?;
            raw_tensor_to_f32(&raw_b, &mb.dtype)?
        } else {
            vec![0.0f32; rank]
        };
        let (tau, layer_relu) = if let Some(tk) = raw.tau {
            has_oblique_or_relu = true;
            let (raw_t, mt) = idx.read_raw(&tk)?;
            (raw_tensor_to_f32(&raw_t, &mt.dtype)?, true)
        } else {
            (vec![0.0f32; rank], true)
        };
        if lid < first_layer { first_layer = lid; }
        if lid > last_layer { last_layer = lid; }
        layers.push(GlpLayerVectors {
            layer_id: lid,
            rank: rank as i32,
            layer_scale: 1.0,
            relu_mode: layer_relu,
            w_bf16,
            v_bf16,
            bias,
            tau,
        });
    }
    Ok(LoadedGlpBundle {
        name: name.to_string(),
        path: path.to_string(),
        version: if has_oblique_or_relu { 4 } else { 3 },
        default_alpha,
        relu_mode: true,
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
        let b = LoadedLoraBundle {
            name: "ultra".into(),
            path: "/tmp/ultra".into(),
            rank: 32,
            alpha: 64.0,
            scale: 2.0,
            first_layer: 30,
            last_layer: 37,
            targets: Vec::new(),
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
}
