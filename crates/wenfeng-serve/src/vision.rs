//! Zero-Crate Pure-Rust Multimodal Image Preprocessor (Exact DeepSeek-V4.1-Flash-1214 Vision Spec)
//!
//! - Exact `vision_config` defaults from DeepSeek-V4.1-Flash-1214 `config.json`:
//! `patch_size=14`, `downsample_ratio=3`, `min_pixels=295_936`, `max_image_tokens=1024`, `max_wh_ratio=None`
//! - Pure-Rust Base64 decoder (`data:image/...;base64,...` and raw base64), SSRF-hardened remote fetcher
//! - 100% Pure-Rust image decoders (PNG + JPEG baseline/progressive/EXIF + GIF LZW + BMP + PPM/PGM; ZERO python3 subprocess!)
//! - Exact PIL `ImageOps.pad(..., color=(127, 127, 127))` aspect-preserving resize (box-area downscale + bilinear)
//! - Exact `((rgb / 255.0) - 0.5) / 0.5` RNE BF16 patch packing `[n_vit_h, n_vit_w, 3, 14, 14]`
//! - Span layout handled on GPU by `nr_vision_encode_span_bf16`:
//! `[IMAGE_START] + ([ALIGNER_ROW] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub const MAX_IMAGE_RAW_BYTES: usize = 25 * 1024 * 1024;
pub const MAX_VIDEO_RAW_BYTES: usize = 32 * 1024 * 1024;

/// Formats a raw-byte-limit error. The 32 MiB video hard cap cannot be raised via
/// `WENFENG_MAX_IMAGE_RAW_MB`, so omit the env-var hint when the fixed video cap triggers (#164).
pub(crate) fn media_raw_limit_message(used: usize, cap: usize, hard_cap: usize) -> String {
    if cap == hard_cap && hard_cap > MAX_IMAGE_RAW_BYTES {
        format!(
            "total raw image bytes ({used}) exceed the fixed {} MiB video cap",
            hard_cap / (1024 * 1024)
        )
    } else {
        format!(
            "total raw image bytes ({used}) exceed request limit ({cap}; set WENFENG_MAX_IMAGE_RAW_MB to raise)"
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VisionConfig {
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub min_pixels: usize,
    pub max_image_tokens: usize,
    pub max_wh_ratio: Option<f64>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            patch_size: 14,
            downsample_ratio: 3,
            min_pixels: 295_936,
            max_image_tokens: 1024,
            max_wh_ratio: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub patches_bf16: Arc<Vec<u16>>, // [n_vit_h * n_vit_w * 3 * p * p] (Arc-shared -> 0-copy template cloning!)
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl PreparedImage {
    #[inline]
    pub fn total_llm_tokens(&self) -> usize {
        num_image_tokens(self.n_llm_h, self.n_llm_w)
    }

    /// Deterministic 128-bit content hash `[h0, h1]` over ViT grid geometry and all preprocessed BF16 patches.
    /// Zero external crates; powers collision-free content-addressed vision prefix caching.
    pub fn content_hash(&self) -> [u64; 2] {
        let mut h0: u64 = 0x243F_6A88_85A3_08D3u64;
        let mut h1: u64 = 0xCBF2_9CE4_8422_2325u64;
        let mix = |a: &mut u64, b: &mut u64, x: u64| {
            *a ^= x.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
            *a = (*a ^ (*a >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
            *b ^= x.rotate_left(17);
            *b = b.wrapping_mul(0x0000_0100_0000_01B3u64);
            *b ^= *b >> 29;
        };
        mix(&mut h0, &mut h1, self.n_vit_h as u64);
        mix(&mut h0, &mut h1, self.n_vit_w as u64);
        mix(&mut h0, &mut h1, self.n_llm_h as u64);
        mix(&mut h0, &mut h1, self.n_llm_w as u64);
        mix(&mut h0, &mut h1, self.total_llm_tokens() as u64);
        mix(&mut h0, &mut h1, self.patches_bf16.len() as u64);

        let mut chunks = self.patches_bf16.chunks_exact(4);
        for c in &mut chunks {
            let word = (c[0] as u64)
                | ((c[1] as u64) << 16)
                | ((c[2] as u64) << 32)
                | ((c[3] as u64) << 48);
            mix(&mut h0, &mut h1, word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut word = 0u64;
            for (i, &v) in rem.iter().enumerate() {
                word |= (v as u64) << (i * 16);
            }
            mix(&mut h0, &mut h1, word ^ ((rem.len() as u64) << 56));
        }
        h0 = (h0 ^ (h0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
        h0 = (h0 ^ (h0 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
        h0 ^= h0 >> 31;
        h1 = (h1 ^ (h1 >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCDu64);
        h1 = (h1 ^ (h1 >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53u64);
        h1 ^= h1 >> 33;
        [h0, h1]
    }
}

/// Converts `(start_tok_pos, PreparedImage)` spans into content-addressed `ImageSpanHash` entries.
pub fn image_span_hashes(
    vision_images: &[(usize, PreparedImage)],
) -> Vec<wenfeng_model::resident::ImageSpanHash> {
    vision_images
        .iter()
        .map(|(start_tok, img)| wenfeng_model::resident::ImageSpanHash {
            start_tok: *start_tok,
            n_tok: img.total_llm_tokens(),
            content_hash: img.content_hash(),
        })
        .collect()
}

/// Thread-safe, zero-dependency Rank-0 LRU cache for 32-layer BF16 ViT image embeddings.
/// Keyed by `(128-bit pixel+geometry content_hash, n_llm_tokens)`.
/// Lazily initialized (`0 B` allocated on text-only workloads) and strictly bounded by
/// `WENFENG_VISION_LRU_MB` (default `512` MiB, `0` disables).
pub struct VisionEmbedLruCache {
    map: HashMap<([u64; 2], usize), (Arc<Vec<u16>>, u64)>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

impl VisionEmbedLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            tick: 0,
        }
    }

    pub fn get(&mut self, hash: [u64; 2], n_tok: usize) -> Option<Arc<Vec<u16>>> {
        if self.max_bytes == 0 {
            return None;
        }
        if let Some((buf, last_used)) = self.map.get_mut(&(hash, n_tok)) {
            self.tick = self.tick.wrapping_add(1);
            *last_used = self.tick;
            return Some(Arc::clone(buf));
        }
        None
    }

    pub fn put(&mut self, hash: [u64; 2], n_tok: usize, embeds: Arc<Vec<u16>>) {
        let sz = embeds.len().saturating_mul(2);
        if self.max_bytes == 0 || sz == 0 || sz > self.max_bytes {
            return;
        }
        if let Some((old, _)) = self.map.remove(&(hash, n_tok)) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len().saturating_mul(2));
        }
        while self.total_bytes.saturating_add(sz) > self.max_bytes && !self.map.is_empty() {
            let victim = self
                .map
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| *k);
            if let Some(vk) = victim {
                if let Some((vbuf, _)) = self.map.remove(&vk) {
                    self.total_bytes = self.total_bytes.saturating_sub(vbuf.len().saturating_mul(2));
                }
            } else {
                break;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.map.insert((hash, n_tok), (embeds, self.tick));
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

fn global_vision_embed_cache() -> &'static Mutex<VisionEmbedLruCache> {
    static CACHE: OnceLock<Mutex<VisionEmbedLruCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mb: usize = std::env::var("WENFENG_VISION_LRU_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        Mutex::new(VisionEmbedLruCache::new(mb.saturating_mul(1024 * 1024)))
    })
}

/// Looks up cached 32L BF16 ViT embeddings for an image by its 128-bit content hash.
pub fn vision_embed_cache_get(hash: [u64; 2], n_tok: usize) -> Option<Arc<Vec<u16>>> {
    global_vision_embed_cache().lock().ok()?.get(hash, n_tok)
}

/// Inserts 32L BF16 ViT embeddings into the bounded cross-session LRU cache.
pub fn vision_embed_cache_put(hash: [u64; 2], n_tok: usize, embeds: Arc<Vec<u16>>) {
    if let Ok(mut g) = global_vision_embed_cache().lock() {
        g.put(hash, n_tok, embeds);
    }
}

#[derive(Debug, Clone)]
pub enum ImageSource {
    DataUrl(String),
    Base64(String),
    HttpUrl(String),
    RawBytes(Vec<u8>),
}

/// Extracts up to `max_frames` (clamped `1..=16`) evenly-sampled JPEG keyframes from a video
/// source (`data:video/...;base64,...` or SSRF-validated `http(s)://` URL) using `ffmpeg`.
/// Validates untrusted video container magic bytes against an explicit safe demuxer allowlist.
/// Blocks HLS `.m3u8`, FFmpeg `concat`, and text playlists from triggering SSRF or local file reads.
pub fn detect_safe_video_format(raw: &[u8]) -> Option<&'static str> {
    if raw.len() >= 12 && &raw[4..8] == b"ftyp" {
        return Some("mov,mp4,m4a,3gp,3g2,mj2");
    }
    if raw.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Some("matroska,webm");
    }
    if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"AVI " {
        return Some("avi");
    }
    if raw.starts_with(b"OggS") {
        return Some("ogg");
    }
    if raw.starts_with(b"FLV") {
        return Some("flv");
    }
    if raw.len() >= 376 && raw[0] == 0x47 && raw[188] == 0x47 {
        return Some("mpegts");
    }
    None
}

/// Enforces a strict `min(max_raw_bytes, 32 MiB)` download cap, safe container allowlist,
/// and RAII temp-directory cleanup, returning `(extracted_frames, raw_video_bytes)` so
/// request-level budgets (`WENFENG_MAX_IMAGE_RAW_MB`) charge the video payload before `ffmpeg` (#144).
pub fn extract_video_keyframes_bounded(
    src: &ImageSource,
    max_frames: usize,
    max_raw_bytes: usize,
) -> Result<(Vec<ImageSource>, usize), String> {
    let raw = fetch_media_bytes_bounded(src, max_raw_bytes, MAX_VIDEO_RAW_BYTES)?;
    let raw_len = raw.len();
    if raw.is_empty() {
        return Err("video payload is empty".into());
    }
    let fmt = detect_safe_video_format(&raw).ok_or_else(|| {
        "unsupported or unsafe video container (allowed: MP4/MOV, WebM/MKV, AVI, OGG, FLV, MPEG-TS)".to_string()
    })?;
    let cap = max_frames.clamp(1, 16);
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "wenfeng_vid_{}_{}",
        std::process::id(),
        seq
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("video tempdir create failed: {e}"))?;
    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirGuard(tmp_dir.clone());
    let in_path = tmp_dir.join("input.bin");
    std::fs::write(&in_path, &raw).map_err(|e| format!("video temp write failed: {e}"))?;
    let out_pat = tmp_dir.join("frame_%02d.jpg");
    let mut child = std::process::Command::new("ffmpeg")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-f",
            fmt,
            "-i",
        ])
        .arg(&in_path)
        .args([
            "-vf",
            "fps=1,scale='min(1024,iw)':-2",
            "-frames:v",
            &cap.to_string(),
            "-q:v",
            "3",
        ])
        .arg(&out_pat)
        .spawn()
        .map_err(|e| format!("video decoding requires ffmpeg on PATH (or pass pre-extracted frames[]): {e}"))?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("ffmpeg video keyframe extraction timed out after 15s".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("ffmpeg wait error: {e}"));
            }
        }
    };
    if !status.success() {
        return Err(format!("ffmpeg video keyframe extraction failed (exit={status})"));
    }
    let mut frames = Vec::new();
    for idx in 1..=cap {
        let fp = tmp_dir.join(format!("frame_{idx:02}.jpg"));
        if let Ok(bytes) = std::fs::read(&fp) {
            if !bytes.is_empty() {
                frames.push(ImageSource::RawBytes(bytes));
            }
        }
    }
    if frames.is_empty() {
        return Err("ffmpeg extracted 0 video frames".into());
    }
    Ok((frames, raw_len))
}

pub fn extract_video_keyframes(src: &ImageSource, max_frames: usize) -> Result<Vec<ImageSource>, String> {
    extract_video_keyframes_bounded(src, max_frames, MAX_VIDEO_RAW_BYTES).map(|(f, _)| f)
}

#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Pure-Rust RFC 4648 Base64 decoder (standard + URL-safe alphabets, ignores ASCII whitespace, optional `=` padding).
fn decode_base64_with_limit(input: &str, max_out: usize, kind: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    let mut pad_seen = false;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad_seen = true;
            continue;
        }
        if pad_seen {
            return Err("invalid base64: non-padding character after '='".into());
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 character: 0x{b:02x}")),
        };
        vals.push(v);
    }
    let rem = vals.len() & 3;
    if rem == 1 {
        return Err("invalid base64 length (mod 4 == 1)".into());
    }
    let out_len = (vals.len() / 4) * 3 + match rem {
        2 => 1,
        3 => 2,
        _ => 0,
    };
    if out_len > max_out {
        return Err(format!("{kind} payload too large ({out_len} bytes > {max_out})"));
    }
    let mut out = Vec::with_capacity(out_len);
    let mut i = 0usize;
    while i + 4 <= vals.len() {
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let c = vals[i + 2] as u32;
        let d = vals[i + 3] as u32;
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
        out.push((n & 0xFF) as u8);
        i += 4;
    }
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push(((n >> 16) & 0xFF) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12) | ((vals[i + 2] as u32) << 6);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
    }
    Ok(out)
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    decode_base64_with_limit(input, MAX_IMAGE_RAW_BYTES, "image")
}

#[inline]
fn llm_grid(best_height: usize, best_width: usize, patch_size: usize, downsample_ratio: usize) -> (usize, usize) {
    let vh = best_height / patch_size;
    let vw = best_width / patch_size;
    (
        (vh + downsample_ratio - 1) / downsample_ratio,
        (vw + downsample_ratio - 1) / downsample_ratio,
    )
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width.max(1) as f64);
    let max_w_float = (((max_n_token as f64) - 2.0) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token.saturating_sub(2)) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token.saturating_sub(3)).max(1) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let bh = (((height as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    let bw = (((width as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    (bh, bw)
}

pub fn plan_image_grid(orig_w: usize, orig_h: usize, vc: &VisionConfig) -> (usize, usize, usize, usize) {
    let p = vc.patch_size;
    let ds = vc.downsample_ratio;
    let max_tok = vc.max_image_tokens;
    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if let Some(max_r) = vc.max_wh_ratio {
        if (w as f64) > (h as f64) * max_r {
            w = ((h as f64) * max_r) as usize;
        }
    }
    let px = w.saturating_mul(h);
    if px > 0 && px < vc.min_pixels {
        let ratio = ((vc.min_pixels as f64) / (px as f64)).sqrt();
        w = ((w as f64) * ratio) as usize;
        h = ((h as f64) * ratio) as usize;
    }
    let mut best_w = ((w + p - 1) / p) * p;
    let mut best_h = ((h + p - 1) / p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, p, ds);
    if num_image_tokens(n_llm_h, n_llm_w) > max_tok {
        let (nh, nw) = solve_resize_ratio(h, w, p, ds, max_tok);
        best_h = nh;
        best_w = nw;
        let g = llm_grid(best_h, best_w, p, ds);
        n_llm_h = g.0;
        n_llm_w = g.1;
    }
    (n_llm_h, n_llm_w, best_h, best_w)
}

/// Returns `Ok()` iff `ip` is a globally routable public IP address.
/// Blocks loopback, RFC1918 private, link-local / cloud metadata (`169.254.0.0/16`, `fe80::/10`),
/// CGNAT (`100.64.0.0/10`), ULA (`fc00::/7`), unspecified, multicast, broadcast, and IPv4-mapped IPv6!
pub fn validate_public_ip(ip: IpAddr) -> Result<(), String> {
    match ip {
        IpAddr::V4(v4) => validate_public_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return validate_public_ipv4(mapped);
            }
            validate_public_ipv6(v6)
        }
    }
}

fn validate_public_ipv4(ip: Ipv4Addr) -> Result<(), String> {
    let o = ip.octets();
    let blocked = ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_broadcast()
        || o[0] == 0
        || (o[0] == 100 && (o[1] & 0xC0) == 64) // 100.64.0.0/10 CGNAT
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // 198.18.0.0/15 benchmark
        || o[0] >= 240;
    if blocked {
        Err(format!("SSRF blocked non-public IPv4 address: {ip}"))
    } else {
        Ok(())
    }
}

fn validate_public_ipv6(ip: Ipv6Addr) -> Result<(), String> {
    let seg = ip.segments();
    let is_ula = (seg[0] & 0xFE00) == 0xFC00; // fc00::/7
    let is_link_local = (seg[0] & 0xFFC0) == 0xFE80; // fe80::/10
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() || is_ula || is_link_local {
        Err(format!("SSRF blocked non-public IPv6 address: {ip}"))
    } else {
        Ok(())
    }
}

fn parse_http_url(url: &str) -> Result<(bool, String, u16, String), String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("image URL contains invalid control/whitespace characters".into());
    }
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err("unsupported image URL scheme (expected data:, http://, or https://)".into());
    };
    let (authority, path_owned) = match rest.find(|c| c == '/' || c == '?') {
        Some(idx) if rest.as_bytes()[idx] == b'?' => (&rest[..idx], format!("/{}", &rest[idx..])),
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err("invalid image URL authority (credentials forbidden)".into());
    }
    let default_port = if is_https { 443 } else { 80 };
    let (host, port) = if authority.starts_with('[') {
        let end = authority.find(']').ok_or("malformed IPv6 host in URL")?;
        let h = &authority[1..end];
        let p = if let Some(ps) = authority[end + 1..].strip_prefix(':') {
            ps.parse::<u16>().map_err(|_| "invalid port in URL")?
        } else {
            default_port
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps.parse::<u16>().map_err(|_| "invalid port in URL")?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        return Err("empty host in image URL".into());
    }
    Ok((is_https, host, port, path_owned))
}

fn decode_http_chunked_body(body: &[u8], max_bytes: usize, hard_cap: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < body.len() {
        let rel_end = body[i..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or("malformed chunked HTTP image response")?;
        let sz_line = std::str::from_utf8(&body[i..i + rel_end])
            .map_err(|_| "non-UTF8 chunk size in HTTP image response")?;
        let sz_hex = sz_line.split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(sz_hex, 16)
            .map_err(|_| "invalid chunk size in HTTP image response")?;
        i += rel_end + 2;
        if sz == 0 {
            break;
        }
        if i.saturating_add(sz).saturating_add(2) > body.len() {
            return Err("truncated chunked HTTP image response".into());
        }
        if out.len().saturating_add(sz) > max_bytes {
            return Err(media_raw_limit_message(out.len().saturating_add(sz), max_bytes, hard_cap));
        }
        out.extend_from_slice(&body[i..i + sz]);
        i += sz + 2;
    }
    Ok(out)
}

fn fetch_http_direct_pinned(
    addr: SocketAddr,
    host: &str,
    path: &str,
    max_bytes: usize,
    hard_cap: usize,
) -> Result<Vec<u8>, String> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
        .map_err(|e| format!("failed connecting to remote image host: {e}"))?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
    let host_hdr = if host.contains(':') { format!("[{host}]") } else { host.to_string() };
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: WenFeng/1.6\r\nAccept: image/*\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes())
        .map_err(|e| format!("failed sending HTTP image request: {e}"))?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 16384];
    loop {
        let n = s.read(&mut chunk).map_err(|e| format!("failed reading HTTP image response: {e}"))?;
        if n == 0 {
            break;
        }
        if raw.len().saturating_add(n) > max_bytes.saturating_add(16384) {
            return Err(media_raw_limit_message(raw.len().saturating_add(n), max_bytes, hard_cap));
        }
        raw.extend_from_slice(&chunk[..n]);
    }
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("malformed HTTP response downloading image URL")?;
    let hdr = std::str::from_utf8(&raw[..sep]).unwrap_or("");
    let status_line = hdr.lines().next().unwrap_or("");
    let status_code = status_line.split_whitespace().nth(1).unwrap_or("");
    if status_code != "200" {
        return Err(format!("remote image HTTP error: {status_line}"));
    }
    let is_chunked = hdr.lines().skip(1).any(|line| {
        if let Some((k, v)) = line.split_once(':') {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });
    let raw_body = &raw[sep + 4..];
    let body = if is_chunked {
        decode_http_chunked_body(raw_body, max_bytes, hard_cap)?
    } else {
        raw_body.to_vec()
    };
    if body.is_empty() {
        return Err("empty response downloading image URL".into());
    }
    if body.len() > max_bytes {
        return Err(media_raw_limit_message(body.len(), max_bytes, hard_cap));
    }
    Ok(body)
}

pub fn fetch_image_bytes(src: &ImageSource) -> Result<Vec<u8>, String> {
    fetch_image_bytes_bounded(src, MAX_IMAGE_RAW_BYTES)
}

pub fn fetch_image_bytes_bounded(src: &ImageSource, max_bytes: usize) -> Result<Vec<u8>, String> {
    fetch_media_bytes_bounded(src, max_bytes, MAX_IMAGE_RAW_BYTES)
}

fn fetch_media_bytes_bounded(
    src: &ImageSource,
    max_bytes: usize,
    hard_cap: usize,
) -> Result<Vec<u8>, String> {
    let cap = max_bytes.min(hard_cap);
    match src {
        ImageSource::RawBytes(b) => {
            if b.len() > cap {
                return Err(media_raw_limit_message(b.len(), cap, hard_cap));
            }
            Ok(b.clone())
        }
        ImageSource::Base64(b64) => {
            let kind = if hard_cap > MAX_IMAGE_RAW_BYTES { "video" } else { "image" };
            decode_base64_with_limit(b64, cap, kind)
        }
        ImageSource::DataUrl(url) => {
            let (hdr, payload) = url
                .split_once(',')
                .ok_or_else(|| "invalid data: URL (missing comma)".to_string())?;
            if !hdr.to_ascii_lowercase().contains(";base64") {
                return Err(format!("unsupported data URL encoding: {hdr}"));
            }
            let kind = if hard_cap > MAX_IMAGE_RAW_BYTES { "video" } else { "image" };
            decode_base64_with_limit(payload, cap, kind)
        }
        ImageSource::HttpUrl(url) => {
            if cap == 0 {
                return Err(
                    "total raw image bytes exceed request limit (0 bytes remaining; set WENFENG_MAX_IMAGE_RAW_MB to raise)"
                        .into(),
                );
            }
            let allow_remote = std::env::var("WENFENG_ALLOW_REMOTE_IMAGES")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !allow_remote {
                return Err(
                    "remote http(s) image URLs are disabled by default for SSRF safety; pass data:image/...;base64,... or set WENFENG_ALLOW_REMOTE_IMAGES=1"
                        .into(),
                );
            }
            let (is_https, host, port, path) = parse_http_url(url)?;
            let addrs: Vec<SocketAddr> = (host.as_str(), port)
                .to_socket_addrs()
                .map_err(|e| format!("DNS resolution failed for image host '{host}': {e}"))?
                .collect();
            if addrs.is_empty() {
                return Err(format!("no DNS records for image host '{host}'"));
            }
            // Reject if ANY resolved address is non-public (prevents split-horizon / DNS-rebinding SSRF)
            for sa in &addrs {
                validate_public_ip(sa.ip())?;
            }
            let pinned = addrs[0];
            if !is_https {
                return fetch_http_direct_pinned(pinned, &host, &path, cap, hard_cap);
            }
            // For HTTPS, pin exact validated public IP + disable redirects & non-HTTPS protocols!
            let resolve_host = if host.contains(':') { format!("[{host}]") } else { host.clone() };
            let resolve_ip = match pinned.ip() {
                IpAddr::V6(v6) => format!("[{v6}]"),
                IpAddr::V4(v4) => v4.to_string(),
            };
            let resolve_arg = format!("{resolve_host}:{port}:{resolve_ip}");
            let max_fs_str = cap.to_string();
            let out = Command::new("curl")
                .args([
                    "-fsS",
                    "--proto",
                    "=https",
                    "--max-redirs",
                    "0",
                    "--resolve",
                    &resolve_arg,
                    "--max-time",
                    "20",
                    "--max-filesize",
                    &max_fs_str,
                    url,
                ])
                .output()
                .map_err(|e| format!("failed invoking TLS fetcher for remote image URL: {e}"))?;
            if !out.status.success() {
                return Err(format!("failed downloading image URL (status {})", out.status));
            }
            if out.stdout.is_empty() {
                return Err("empty response downloading image URL".into());
            }
            if out.stdout.len() > cap {
                return Err(media_raw_limit_message(out.stdout.len(), cap, hard_cap));
            }
            Ok(out.stdout)
        }
    }
}

/// Decodes raw image bytes into tightly packed RGB8 `(width, height, rgb_bytes)`.
/// 100% Pure-Rust zero-dependency native decoding (PNG, JPEG baseline/progressive + EXIF, GIF LZW, BMP, PPM/PGM).
pub fn decode_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    crate::img_decode::decode_image_rgb8(bytes)
}

#[inline]
fn bicubic_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Precomputes normalized 1D filter taps matching PIL `Image.Resampling.BICUBIC`
/// (Catmull-Rom `a = -0.5` with support widened by `max(1.0, scale)` on downscale for
/// sharp anti-aliased fine-print OCR preservation without box-filter over-blur).
fn build_bicubic_taps(src_len: usize, dst_len: usize) -> (Vec<(usize, usize)>, Vec<f32>) {
    let scale = (src_len as f32) / (dst_len as f32);
    let filter_scale = scale.max(1.0);
    let inv_fs = 1.0 / filter_scale;
    let support = 2.0 * filter_scale;
    let mut ranges = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(dst_len * ((2.0 * support).ceil() as usize + 2));
    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let left = (center - support).floor().max(0.0) as usize;
        let right = (center + support).ceil().min((src_len - 1) as f32) as usize;
        let w_start = weights.len();
        let mut w_sum = 0.0f32;
        for s in left..=right {
            let w = bicubic_weight((s as f32 - center) * inv_fs);
            weights.push(w);
            w_sum += w;
        }
        if w_sum.abs() > 1e-12 {
            let inv = 1.0 / w_sum;
            for w in &mut weights[w_start..] {
                *w *= inv;
            }
        } else if !weights[w_start..].is_empty() {
            weights[w_start] = 1.0;
        }
        ranges.push((left, weights.len() - w_start));
    }
    (ranges, weights)
}

fn resize_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return vec![0u8; dw * dh * 3];
    }
    // Pass 1: Horizontal (sw, sh) -> (dw, sh) in f32
    let (x_ranges, x_weights) = build_bicubic_taps(sw, dw);
    let mut tmp = vec![0.0f32; dw * sh * 3];
    for y in 0..sh {
        let src_row = y * sw * 3;
        let tmp_row = y * dw * 3;
        let mut w_off = 0usize;
        for x in 0..dw {
            let (left, count) = x_ranges[x];
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for k in 0..count {
                let w = x_weights[w_off + k];
                let off = src_row + (left + k) * 3;
                r += w * (src[off] as f32);
                g += w * (src[off + 1] as f32);
                b += w * (src[off + 2] as f32);
            }
            w_off += count;
            let d = tmp_row + x * 3;
            tmp[d] = r;
            tmp[d + 1] = g;
            tmp[d + 2] = b;
        }
    }
    // Pass 2: Vertical (dw, sh) -> (dw, dh) -> u8
    let (y_ranges, y_weights) = build_bicubic_taps(sh, dh);
    let mut dst = vec![0u8; dw * dh * 3];
    let mut w_off = 0usize;
    for y in 0..dh {
        let (top, count) = y_ranges[y];
        let dst_row = y * dw * 3;
        for x in 0..dw {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for k in 0..count {
                let w = y_weights[w_off + k];
                let off = ((top + k) * dw + x) * 3;
                r += w * tmp[off];
                g += w * tmp[off + 1];
                b += w * tmp[off + 2];
            }
            let d = dst_row + x * 3;
            dst[d] = r.round().clamp(0.0, 255.0) as u8;
            dst[d + 1] = g.round().clamp(0.0, 255.0) as u8;
            dst[d + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
        w_off += count;
    }
    dst
}

/// Exact PIL `ImageOps.pad(img, (bw, bh), color=(127, 127, 127))`.
fn pad_resize_rgb8(src: &[u8], sw: usize, sh: usize, bw: usize, bh: usize, direct_stretch: bool) -> Vec<u8> {
    if direct_stretch {
        return resize_rgb8(src, sw, sh, bw, bh);
    }
    let scale = ((bw as f64) / (sw as f64)).min((bh as f64) / (sh as f64));
    let rw = (((sw as f64) * scale).round() as usize).clamp(1, bw);
    let rh = (((sh as f64) * scale).round() as usize).clamp(1, bh);
    let resized = resize_rgb8(src, sw, sh, rw, rh);
    if rw == bw && rh == bh {
        return resized;
    }
    let mut canvas = vec![127u8; bw * bh * 3];
    let ox = (bw - rw) / 2;
    let oy = (bh - rh) / 2;
    for y in 0..rh {
        let src_row = &resized[y * rw * 3..(y + 1) * rw * 3];
        let dst_off = ((oy + y) * bw + ox) * 3;
        canvas[dst_off..dst_off + rw * 3].copy_from_slice(src_row);
    }
    canvas
}

/// Pure-Rust 128-bit fingerprint of raw inline image source + VisionConfig for multi-turn CPU decode cache.
fn image_source_cache_key(src: &ImageSource, vc: &VisionConfig) -> Option<[u64; 3]> {
    let bytes = match src {
        ImageSource::DataUrl(s) => s.as_bytes(),
        ImageSource::Base64(s) => s.as_bytes(),
        ImageSource::RawBytes(b) => b.as_slice(),
        ImageSource::HttpUrl(_) => return None,
    };
    let mut h0: u64 = 0x517C_C1B7_2722_0A95
        ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((vc.patch_size as u64) << 32)
        ^ ((vc.downsample_ratio as u64) << 16)
        ^ (vc.max_image_tokens as u64);
    let mut h1: u64 = 0x94D0_49BB_1331_11EB
        ^ (vc.min_pixels as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ vc.max_wh_ratio.map(f64::to_bits).unwrap_or(0);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        h0 = (h0 ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27);
        h1 = (h1 ^ w.rotate_left(13)).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_right(19);
        i += 8;
    }
    if i < bytes.len() {
        let mut tail = 0u64;
        for (k, &b) in bytes[i..].iter().enumerate() {
            tail |= (b as u64) << (k * 8);
        }
        h0 = (h0 ^ tail).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h1 = (h1 ^ tail.rotate_left(7)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    Some([h0, h1, bytes.len() as u64])
}

fn prep_image_cache() -> &'static Mutex<Vec<([u64; 3], PreparedImage)>> {
    static CACHE: OnceLock<Mutex<Vec<([u64; 3], PreparedImage)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(64)))
}

/// Drops all cached preprocessed BF16 image patches to immediately return host UMA memory under pressure.
pub fn clear_prep_image_cache() {
    if let Ok(mut guard) = prep_image_cache().lock() {
        guard.clear();
        guard.shrink_to_fit();
    }
}

/// Prepares one image source into exact BF16 ViT patches `[n_vit_h * n_vit_w, 3, p, p]`.
/// Uses a bounded 64-entry content-addressed CPU cache for inline DataUrl/Base64 images so
/// multi-turn multimodal conversations skip redundant Base64/PNG/JPEG decoding & resizing!
pub fn prepare_image(src: &ImageSource, vc: &VisionConfig) -> Result<PreparedImage, String> {
    prepare_image_bounded(src, vc, MAX_IMAGE_RAW_BYTES).map(|(img, _)| img)
}

/// Prepares one image source while enforcing a per-call raw payload cap `max_raw_bytes`,
/// returning `(PreparedImage, fetched_raw_bytes)` so request-level budgets (`WENFENG_MAX_IMAGE_RAW_MB`)
/// account accurately for remote `http(s)://` downloads as well as inline data URLs (#137).
pub fn prepare_image_bounded(
    src: &ImageSource,
    vc: &VisionConfig,
    max_raw_bytes: usize,
) -> Result<(PreparedImage, usize), String> {
    let cache_key = image_source_cache_key(src, vc);
    if let Some(key) = cache_key {
        if let Ok(mut guard) = prep_image_cache().lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let cloned = entry.1.clone();
                guard.push(entry);
                return Ok((cloned, 0));
            }
        }
    }
    let raw = fetch_image_bytes_bounded(src, max_raw_bytes)?;
    let raw_len = raw.len();
    let (sw, sh, rgb) = decode_rgb8(&raw)?;
    let p = vc.patch_size;
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_image_grid(sw, sh, vc);
    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let stretch = vc
        .max_wh_ratio
        .map(|mr| (sw as f64) >= mr * (sh as f64))
        .unwrap_or(false);
    let padded = pad_resize_rgb8(&rgb, sw, sh, best_w, best_h, stretch);

    let mut lut = [0u16; 256];
    for i in 0..256 {
        let f = ((i as f32) / 255.0 - 0.5) / 0.5;
        lut[i] = f32_to_bf16_bits(f);
    }
    let patch_elems = 3 * p * p;
    let mut patches_bf16 = vec![0u16; n_vit_h * n_vit_w * patch_elems];
    for vh in 0..n_vit_h {
        for vw in 0..n_vit_w {
            let p_base = (vh * n_vit_w + vw) * patch_elems;
            for c in 0..3 {
                let c_base = p_base + c * p * p;
                for py in 0..p {
                    let img_y = vh * p + py;
                    let row_off = (img_y * best_w + vw * p) * 3 + c;
                    let dst_off = c_base + py * p;
                    for px in 0..p {
                        patches_bf16[dst_off + px] = lut[padded[row_off + px * 3] as usize];
                    }
                }
            }
        }
    }

    let prepared = PreparedImage {
        patches_bf16: Arc::new(patches_bf16),
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
    };
    if let Some(key) = cache_key {
        if let Ok(mut guard) = prep_image_cache().lock() {
            // Cap prep_image_cache by BOTH entry count (<= 64) AND total BF16 byte budget (<= 128 MiB)
            // so heavy multi-image workloads never bloat Rank 0 UMA!
            const MAX_PREP_CACHE_BYTES: usize = 128 * 1024 * 1024;
            let new_bytes = prepared.patches_bf16.len() * 2;
            let mut cur_bytes: usize = guard.iter().map(|(_, p)| p.patches_bf16.len() * 2).sum();
            while !guard.is_empty() && (guard.len() >= 64 || cur_bytes + new_bytes > MAX_PREP_CACHE_BYTES) {
                let evicted = guard.remove(0);
                cur_bytes = cur_bytes.saturating_sub(evicted.1.patches_bf16.len() * 2);
            }
            if new_bytes <= MAX_PREP_CACHE_BYTES {
                guard.push((key, prepared.clone()));
            }
        }
    }
    Ok((prepared, raw_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_decode_standard_and_nopad() {
        assert_eq!(decode_base64("SGVsbG8sIFdvcmxkIQ==").unwrap(), b"Hello, World!");
        assert_eq!(decode_base64("SGVsbG8s\nIFdvcmxkIQ").unwrap(), b"Hello, World!");
        assert_eq!(decode_base64("TWFu").unwrap(), b"Man");
        assert_eq!(decode_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(decode_base64("TQ==").unwrap(), b"M");
        assert!(decode_base64("!!!invalid!!!").is_err());
        // #153: video/media decoding accepts an explicit limit above the 25 MiB image hard cap.
        assert_eq!(decode_base64_with_limit("TWFu", 3, "video").unwrap(), b"Man");
        assert!(decode_base64_with_limit("TWFu", 2, "video").unwrap_err().contains("video payload too large"));
    }

    #[test]
    fn test_plan_image_grid_200x200_and_4k() {
        let vc = VisionConfig::default();
        // 200x200 upscales to >= 544x544 -> 546x546 -> 39x39 ViT -> 13x13 LLM -> 13*14 + 2 = 184 tokens
        let (lh, lw, bh, bw) = plan_image_grid(200, 200, &vc);
        assert_eq!((bh, bw), (546, 546));
        assert_eq!((lh, lw), (13, 13));
        assert_eq!(num_image_tokens(lh, lw), 184);

        // 3840x2160 (4K 16:9) scales down to <= 1024 tokens
        let (lh4, lw4, bh4, bw4) = plan_image_grid(3840, 2160, &vc);
        assert!(num_image_tokens(lh4, lw4) <= 1024);
        assert_eq!(bh4 % 14, 0);
        assert_eq!(bw4 % 14, 0);
        assert!(lw4 > lh4);
    }

    #[test]
    fn test_bmp_decode_and_prepare() {
        // Minimal 2x2 24-bit uncompressed BMP (red + blue pixels)
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0] = b'B'; bmp[1] = b'M';
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // Row 0 (bottom): (R=255,G=0,B=0) stored as BGR = [0,0,255]
        bmp[54..60].copy_from_slice(&[0, 0, 255, 0, 0, 255]);
        // Row 1 (top): same red
        bmp[62..68].copy_from_slice(&[0, 0, 255, 0, 0, 255]);
        let (w, h, rgb) = decode_rgb8(&bmp).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(&rgb[0..3], &[255, 0, 0]);
        // Test normalization LUT directly via pad_resize + bf16
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-1.0), 0xBF80);
    }

    #[test]
    fn test_ssrf_ip_filter_blocks_private_and_metadata() {
        for blocked in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.4",
            "192.168.100.10",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "fc00::1",
            "::ffff:169.254.169.254",
            "::ffff:127.0.0.1",
        ] {
            let ip: IpAddr = blocked.parse().unwrap();
            assert!(validate_public_ip(ip).is_err(), "expected {blocked} to be blocked");
        }
        for allowed in ["93.184.216.34", "1.1.1.1", "2606:2800:220:1:248:1893:25c8:1946"] {
            let ip: IpAddr = allowed.parse().unwrap();
            assert!(validate_public_ip(ip).is_ok(), "expected {allowed} to be allowed");
        }
    }

    #[test]
    fn test_prepared_image_content_hash_sensitivity() {
        let img_a = PreparedImage {
            patches_bf16: Arc::new(vec![0x3F80u16; 3 * 14 * 14]),
            n_vit_h: 3,
            n_vit_w: 3,
            n_llm_h: 1,
            n_llm_w: 1,
        };
        let img_a_dup = img_a.clone();
        assert_eq!(img_a.content_hash(), img_a_dup.content_hash());

        // Single 1-bit pixel flip must avalanche across both 64-bit lanes
        let mut flipped = (*img_a.patches_bf16).clone();
        flipped[17] ^= 1;
        let img_b = PreparedImage {
            patches_bf16: Arc::new(flipped),
            ..img_a.clone()
        };
        let ha = img_a.content_hash();
        let hb = img_b.content_hash();
        assert_ne!(ha[0], hb[0]);
        assert_ne!(ha[1], hb[1]);

        // Grid geometry change with identical pixel payload must also produce a distinct hash
        let mut img_c = img_a.clone();
        img_c.n_vit_h = 6;
        img_c.n_llm_h = 2;
        assert_ne!(img_a.content_hash(), img_c.content_hash());

        // Exercise non-multiple-of-4 remainder tail path
        let rem_a = PreparedImage { patches_bf16: Arc::new(vec![1, 2, 3, 4, 5, 6, 7]), n_vit_h: 1, n_vit_w: 1, n_llm_h: 1, n_llm_w: 1 };
        let rem_b = PreparedImage { patches_bf16: Arc::new(vec![1, 2, 3, 4, 5, 6, 8]), n_vit_h: 1, n_vit_w: 1, n_llm_h: 1, n_llm_w: 1 };
        assert_ne!(rem_a.content_hash(), rem_b.content_hash());

        let spans = image_span_hashes(&[(128, img_a), (512, img_b)]);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].start_tok, 128);
        assert_eq!(spans[0].n_tok, num_image_tokens(1, 1));
        assert_eq!(spans[0].content_hash, ha);
        assert_eq!(spans[1].start_tok, 512);
        assert_eq!(spans[1].content_hash, hb);
    }

    #[test]
    fn test_vision_embed_lru_cache_eviction_and_hit() {
        // Budget = 100 bytes (50 u16s -> holds at most 2 entries of 20 u16s = 40 B each)
        let mut cache = VisionEmbedLruCache::new(100);
        let a = Arc::new(vec![1u16; 20]);
        let b = Arc::new(vec![2u16; 20]);
        let c = Arc::new(vec![3u16; 20]);
        cache.put([1, 1], 10, Arc::clone(&a));
        cache.put([2, 2], 10, Arc::clone(&b));
        assert_eq!(cache.len(), 2);
        // Touch `a` so `b` becomes LRU victim
        assert_eq!(cache.get([1, 1], 10).as_deref(), Some(a.as_ref()));
        cache.put([3, 3], 10, Arc::clone(&c));
        assert_eq!(cache.len(), 2);
        assert!(cache.get([2, 2], 10).is_none());
        assert_eq!(cache.get([1, 1], 10).as_deref(), Some(a.as_ref()));
        assert_eq!(cache.get([3, 3], 10).as_deref(), Some(c.as_ref()));
    }

    #[test]
    fn test_video_container_magic_allowlist_blocks_playlists() {
        // Safe binary container headers accepted
        assert_eq!(detect_safe_video_format(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"), Some("mov,mp4,m4a,3gp,3g2,mj2"));
        assert_eq!(detect_safe_video_format(&[0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42]), Some("matroska,webm"));
        assert_eq!(detect_safe_video_format(b"RIFF\x00\x01\x00\x00AVI LIST"), Some("avi"));
        // Playlist / concat / text SSRF payloads MUST be rejected before ffmpeg spawns
        assert_eq!(detect_safe_video_format(b"#EXTM3U\n#EXT-X-VERSION:3\nhttp://169.254.169.254/latest\n"), None);
        assert_eq!(detect_safe_video_format(b"ffconcat version 1.0\nfile '/etc/passwd'\n"), None);
        assert_eq!(detect_safe_video_format(b""), None);

        // #144: video fetch enforces min(request_budget, 32 MiB) instead of the 25 MiB image cap.
        let over_img_under_vid = vec![0u8; MAX_IMAGE_RAW_BYTES + 1024];
        assert!(fetch_image_bytes_bounded(&ImageSource::RawBytes(over_img_under_vid.clone()), MAX_VIDEO_RAW_BYTES).is_err());
        assert_eq!(
            fetch_media_bytes_bounded(&ImageSource::RawBytes(over_img_under_vid), MAX_VIDEO_RAW_BYTES, MAX_VIDEO_RAW_BYTES)
                .unwrap()
                .len(),
            MAX_IMAGE_RAW_BYTES + 1024
        );
        let over_vid = vec![0u8; MAX_VIDEO_RAW_BYTES + 1];
        let over_vid_err = extract_video_keyframes(&ImageSource::RawBytes(over_vid), 4).unwrap_err();
        assert!(over_vid_err.contains("raw image bytes"));
        assert!(
            over_vid_err.contains("fixed 32 MiB video cap") && !over_vid_err.contains("WENFENG_MAX_IMAGE_RAW_MB"),
            "hard video-cap rejection must not suggest the env var: {over_vid_err}"
        );
        assert!(media_raw_limit_message(1024, 512, MAX_VIDEO_RAW_BYTES).contains("WENFENG_MAX_IMAGE_RAW_MB"));
        assert!(media_raw_limit_message(MAX_IMAGE_RAW_BYTES + 1, MAX_IMAGE_RAW_BYTES, MAX_IMAGE_RAW_BYTES).contains("WENFENG_MAX_IMAGE_RAW_MB"));
        assert!(
            extract_video_keyframes_bounded(&ImageSource::RawBytes(vec![0u8; 2048]), 4, 1024)
                .unwrap_err()
                .contains("raw image bytes")
        );
        // #153: Base64/DataURL video must also reach the 32 MiB video cap (not be stopped at 25 MiB).
        let target = MAX_IMAGE_RAW_BYTES + 1024;
        let b64_len = ((target + 2) / 3) * 4;
        let b64_26m = "A".repeat(b64_len);
        let decoded_len = (b64_len / 4) * 3;
        assert!(decoded_len > MAX_IMAGE_RAW_BYTES && decoded_len <= MAX_VIDEO_RAW_BYTES);
        let from_b64 = fetch_media_bytes_bounded(
            &ImageSource::Base64(b64_26m.clone()),
            MAX_VIDEO_RAW_BYTES,
            MAX_VIDEO_RAW_BYTES,
        )
        .unwrap();
        assert_eq!(from_b64.len(), decoded_len);
        let data_url = format!("data:video/mp4;base64,{b64_26m}");
        let from_data_url = fetch_media_bytes_bounded(
            &ImageSource::DataUrl(data_url),
            MAX_VIDEO_RAW_BYTES,
            MAX_VIDEO_RAW_BYTES,
        )
        .unwrap();
        assert_eq!(from_data_url.len(), decoded_len);

        // #145: direct HTTP fetch returns exact payload bytes within cap and fails closed above cap.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload = vec![0xABu8; 1024];
        let server_payload = payload.clone();
        let srv = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut conn, _)) = listener.accept() {
                    let mut req_buf = [0u8; 512];
                    let _ = conn.read(&mut req_buf);
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        server_payload.len()
                    );
                    let _ = conn.write_all(hdr.as_bytes());
                    let _ = conn.write_all(&server_payload);
                }
            }
        });
        let fetched = fetch_http_direct_pinned(addr, "127.0.0.1", "/ok.bin", 1024, MAX_IMAGE_RAW_BYTES).unwrap();
        assert_eq!(fetched.len(), 1024);
        assert!(
            fetch_http_direct_pinned(addr, "127.0.0.1", "/too_big.bin", 512, MAX_IMAGE_RAW_BYTES)
                .unwrap_err()
                .contains("raw image bytes")
        );
        let _ = srv.join();
    }

    #[test]
    fn test_resize_rgb8_bicubic_preserves_fine_print_strokes() {
        // 1. Uniform canvas stays exact (weights normalized to 1.0)
        let solid = vec![180u8; 64 * 48 * 3];
        let solid_out = resize_rgb8(&solid, 64, 48, 42, 31);
        assert_eq!(solid_out.len(), 42 * 31 * 3);
        assert!(solid_out.iter().all(|&v| v == 180));

        // 2. High-contrast 2px black strokes on white background at 1.51x downscale (216-dpi document regime)
        // must remain sharply resolved (distinct dark troughs & bright peaks, never blurred flat).
        let (sw, sh) = (151usize, 151usize);
        let (dw, dh) = (100usize, 100usize);
        let mut img = vec![255u8; sw * sh * 3];
        for y in 20..130 {
            for &col in &[30usize, 31, 40, 41, 50, 51] {
                let off = (y * sw + col) * 3;
                img[off] = 0;
                img[off + 1] = 0;
                img[off + 2] = 0;
            }
        }
        let out = resize_rgb8(&img, sw, sh, dw, dh);
        let mid_y = 50usize;
        let row_luma: Vec<u8> = (15..42).map(|x| out[(mid_y * dw + x) * 3]).collect();
        let min_luma = *row_luma.iter().min().unwrap();
        let max_luma = *row_luma.iter().max().unwrap();
        assert!(min_luma < 80, "2px dark strokes must stay dark at 1.51x downscale, got min={min_luma}");
        assert!(max_luma > 240, "white gaps between strokes must stay crisp, got max={max_luma}");

        // 3. 1.25x downscale (previously unprefiltered bilinear) preserves 1px black stroke cleanly.
        let mut thin = vec![255u8; 125 * 40 * 3];
        for y in 0..40 {
            let off = (y * 125 + 62) * 3;
            thin[off] = 0;
            thin[off + 1] = 0;
            thin[off + 2] = 0;
        }
        let thin_out = resize_rgb8(&thin, 125, 40, 100, 32);
        let thin_min = (45..55).map(|x| thin_out[(16 * 100 + x) * 3]).min().unwrap();
        assert!(thin_min < 160, "1px stroke straddling pixels at 1.25x must retain strong contrast, got min={thin_min}");
        let thin_centered = resize_rgb8(&thin, 125, 40, 101, 32);
        let thin_cmin = (45..56).map(|x| thin_centered[(16 * 101 + x) * 3]).min().unwrap();
        assert!(thin_cmin < 80, "center-aligned 1px stroke at 1.24x must stay dark, got min={thin_cmin}");
    }
}
