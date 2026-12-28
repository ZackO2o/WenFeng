//! Zero-Dependency Pure-Rust Native Image Decoders (PNG + JPEG + GIF + BMP + PPM + Static WebP).
//! Replaces external `python3` + PIL subprocesses completely with memory-safe, bounded native decoding
//! (static WebP validates RIFF/VP8/VP8L/VP8X headers in pure Rust and decodes via system `dlopen(libwebp)`).

pub const MAX_DECODE_DIM: usize = 16384;
/// Hard 16-megapixel ceiling enforced from image headers before pixel allocation (prevents multi-image
/// decompression-bomb OOMs on unified memory while comfortably exceeding the ViT's <= 1.7 MP grid ceiling).
pub const MAX_DECODE_PIXELS: usize = 16 * 1024 * 1024;
pub const MAX_DECODED_BYTES: usize = 64 * 1024 * 1024;

/// Decodes PNG, JPEG (baseline SOF0 & progressive SOF2 + EXIF orientation), GIF (87a/89a LZW),
/// BMP (24/32-bit), binary PPM/PGM, or static WebP (VP8/VP8L/VP8X) directly into tightly packed RGB8 `(width, height, rgb)`.
pub fn decode_image_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 8 {
        return Err(format!("image payload too small ({} bytes)", bytes.len()));
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return decode_png(bytes);
    }
    if bytes[0] == 0xFF && bytes[1] == 0xD8 {
        return decode_jpeg(bytes);
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return decode_gif(bytes);
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        return decode_bmp(bytes);
    }
    if (bytes.starts_with(b"P6") || bytes.starts_with(b"P5")) && bytes[2].is_ascii_whitespace() {
        return decode_netpbm(bytes);
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return decode_webp_rgb8(bytes);
    }
    Err("unsupported image format (native decoder supports PNG, JPEG, GIF, BMP, PPM/PGM, static WebP)".into())
}

/// Pure-Rust RIFF/WebP container validator: rejects animated WebP, truncated payloads, duplicate
/// `VP8X`/bitstream chunks, mismatched canvas/frame dimensions, and out-of-bounds dimensions BEFORE
/// any pixel allocation or `libwebp` decode call. Returns `(width, height, validated_riff_len)`.
fn parse_static_webp_dims(bytes: &[u8]) -> Result<(usize, usize, usize), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err("invalid WebP RIFF header".into());
    }
    let riff_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let total_len = riff_len
        .checked_add(8)
        .ok_or_else(|| "WebP RIFF size overflow".to_string())?;
    if total_len < 20 || total_len > bytes.len() {
        return Err("truncated WebP container".into());
    }
    let mut off = 12usize;
    let mut vp8x_dims: Option<(usize, usize)> = None;
    let mut bitstream_dims: Option<(usize, usize)> = None;
    while off + 8 <= total_len {
        let fourcc = &bytes[off..off + 4];
        let clen = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let data_start = off + 8;
        let data_end = data_start
            .checked_add(clen)
            .ok_or_else(|| "WebP chunk size overflow".to_string())?;
        if data_end > total_len {
            return Err("truncated WebP chunk".into());
        }
        let chunk = &bytes[data_start..data_end];
        if fourcc == b"ANIM" || fourcc == b"ANMF" {
            return Err("animated WebP is not supported".into());
        } else if fourcc == b"VP8X" {
            if vp8x_dims.is_some() {
                return Err("duplicate WebP VP8X chunk".into());
            }
            if chunk.len() < 10 {
                return Err("truncated WebP VP8X chunk".into());
            }
            if (chunk[0] & 0x02) != 0 {
                return Err("animated WebP is not supported".into());
            }
            let w = 1usize + (chunk[4] as usize) + ((chunk[5] as usize) << 8) + ((chunk[6] as usize) << 16);
            let h = 1usize + (chunk[7] as usize) + ((chunk[8] as usize) << 8) + ((chunk[9] as usize) << 16);
            vp8x_dims = Some((w, h));
        } else if fourcc == b"VP8 " {
            if bitstream_dims.is_some() {
                return Err("duplicate WebP bitstream chunk".into());
            }
            if chunk.len() < 10 {
                return Err("truncated WebP VP8 bitstream".into());
            }
            if (chunk[0] & 1) != 0 || chunk[3] != 0x9D || chunk[4] != 0x01 || chunk[5] != 0x2A {
                return Err("invalid WebP VP8 keyframe header".into());
            }
            let w = (u16::from_le_bytes([chunk[6], chunk[7]]) & 0x3FFF) as usize;
            let h = (u16::from_le_bytes([chunk[8], chunk[9]]) & 0x3FFF) as usize;
            bitstream_dims = Some((w, h));
        } else if fourcc == b"VP8L" {
            if bitstream_dims.is_some() {
                return Err("duplicate WebP bitstream chunk".into());
            }
            if chunk.len() < 5 || chunk[0] != 0x2F {
                return Err("invalid WebP VP8L header".into());
            }
            let bits = u32::from_le_bytes([chunk[1], chunk[2], chunk[3], chunk[4]]);
            let w = 1usize + (bits & 0x3FFF) as usize;
            let h = 1usize + ((bits >> 14) & 0x3FFF) as usize;
            bitstream_dims = Some((w, h));
        }
        off = data_end
            .checked_add(clen & 1)
            .ok_or_else(|| "WebP chunk offset overflow".to_string())?;
    }
    let (bw, bh) = bitstream_dims.ok_or_else(|| "WebP missing VP8/VP8L bitstream chunk".to_string())?;
    if let Some((cw, ch)) = vp8x_dims {
        if cw != bw || ch != bh {
            return Err("WebP VP8X canvas dimensions do not match bitstream".into());
        }
    }
    check_dims(bw, bh)?;
    Ok((bw, bh, total_len))
}

#[cfg(target_os = "linux")]
fn decode_webp_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type WebpDecodeRgbIntoFn = unsafe extern "C" fn(*const u8, usize, *mut u8, usize, i32) -> *mut u8;
    extern "C" {
        fn dlopen(filename: *const i8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    }

    let (w, h, total_len) = parse_static_webp_dims(bytes)?;
    let stride = w
        .checked_mul(3)
        .filter(|&s| s <= i32::MAX as usize)
        .ok_or_else(|| "WebP stride overflow".to_string())?;
    let out_bytes = stride
        .checked_mul(h)
        .filter(|&n| n <= MAX_DECODED_BYTES)
        .ok_or_else(|| "WebP output buffer exceeds safety limit".to_string())?;

    static DECODE_FN: OnceLock<Option<WebpDecodeRgbIntoFn>> = OnceLock::new();
    let func = DECODE_FN.get_or_init(|| {
        const RTLD_NOW_LOCAL: i32 = 2; // RTLD_NOW (2) | RTLD_LOCAL (0) on Linux glibc
        for lib in [
            b"libwebp.so.7\0".as_slice(),
            b"libwebp.so.6\0".as_slice(),
            b"libwebp.so\0".as_slice(),
        ] {
            let hdl = unsafe { dlopen(lib.as_ptr() as *const i8, RTLD_NOW_LOCAL) };
            if !hdl.is_null() {
                let sym = unsafe { dlsym(hdl, b"WebPDecodeRGBInto\0".as_ptr() as *const i8) };
                if !sym.is_null() {
                    return Some(unsafe { std::mem::transmute::<*mut c_void, WebpDecodeRgbIntoFn>(sym) });
                }
            }
        }
        None
    });
    let Some(decode_rgb_into) = *func else {
        return Err("static WebP decoding requires system libwebp.so.7/libwebp.so.6 (zero-crate dlopen)".into());
    };

    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(out_bytes)
        .map_err(|_| "cannot allocate WebP output buffer".to_string())?;
    pixels.resize(out_bytes, 0);
    let ptr = unsafe {
        decode_rgb_into(
            bytes.as_ptr(),
            total_len,
            pixels.as_mut_ptr(),
            pixels.len(),
            stride as i32,
        )
    };
    if ptr.is_null() {
        return Err("invalid WebP bitstream".into());
    }
    Ok((w, h, pixels))
}

#[cfg(not(target_os = "linux"))]
fn decode_webp_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let _ = parse_static_webp_dims(bytes)?;
    Err("static WebP decoding via system libwebp requires Linux".into())
}

fn check_dims(w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_DECODE_DIM || h > MAX_DECODE_DIM || w.saturating_mul(h) > MAX_DECODE_PIXELS {
        return Err(format!("image dimensions out of bounds: {w}x{h}"));
    }
    Ok(())
}

// ============================================================================
// 1. BMP (24/32-bit Uncompressed)
// ============================================================================
fn decode_bmp(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let w = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let comp = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if w <= 0 || h_raw == 0 || comp != 0 || (bpp != 24 && bpp != 32) {
        return Err(format!("unsupported BMP variant (w={w}, h={h_raw}, bpp={bpp}, comp={comp})"));
    }
    let uw = w as usize;
    let uh = h_raw.unsigned_abs() as usize;
    check_dims(uw, uh)?;
    let top_down = h_raw < 0;
    let row_stride = (((uw * (bpp as usize)) + 31) / 32) * 4;
    if data_off.saturating_add(row_stride.saturating_mul(uh)) > bytes.len() {
        return Err("truncated BMP pixel payload".into());
    }
    let mut out = vec![0u8; uw * uh * 3];
    let step = (bpp / 8) as usize;
    for y in 0..uh {
        let src_y = if top_down { y } else { uh - 1 - y };
        let row = &bytes[data_off + src_y * row_stride..data_off + (src_y + 1) * row_stride];
        for x in 0..uw {
            let d = (y * uw + x) * 3;
            out[d] = row[x * step + 2];
            out[d + 1] = row[x * step + 1];
            out[d + 2] = row[x * step];
        }
    }
    Ok((uw, uh, out))
}

// ============================================================================
// 2. Binary Netpbm (P5 PGM / P6 PPM)
// ============================================================================
fn decode_netpbm(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let is_rgb = bytes[1] == b'6';
    let mut pos = 2usize;
    let mut read_tok = || -> Result<usize, String> {
        loop {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        std::str::from_utf8(&bytes[start..pos])
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| "invalid Netpbm header token".to_string())
    };
    let w = read_tok()?;
    let h = read_tok()?;
    let maxval = read_tok()?;
    check_dims(w, h)?;
    if maxval == 0 || maxval > 255 {
        return Err(format!("unsupported Netpbm maxval {maxval}"));
    }
    if pos >= bytes.len() {
        return Err("truncated Netpbm header".into());
    }
    pos += 1; // single whitespace separator
    let need = if is_rgb { w * h * 3 } else { w * h };
    if bytes.len() - pos < need {
        return Err("truncated Netpbm pixel data".into());
    }
    let src = &bytes[pos..pos + need];
    if is_rgb {
        Ok((w, h, src.to_vec()))
    } else {
        let mut out = Vec::with_capacity(w * h * 3);
        for &g in src {
            out.push(g);
            out.push(g);
            out.push(g);
        }
        Ok((w, h, out))
    }
}

// ============================================================================
// 3. RFC 1950 / RFC 1951 Zlib + DEFLATE Inflate & Full PNG Decoder
// ============================================================================
struct BitReaderLsb<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> BitReaderLsb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, nbits: 0 }
    }
    #[inline]
    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.refill();
        if self.nbits < n {
            return Err("unexpected EOF in deflate stream".into());
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let rem = self.nbits & 7;
        self.buf >>= rem;
        self.nbits -= rem;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct InflateHuff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl InflateHuff {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if (l as usize) >= 16 {
                return Err("deflate code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                offsets[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReaderLsb) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid deflate Huffman code".into())
    }
}

fn zlib_inflate(zdata: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if zdata.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = zdata[0];
    let flg = zdata[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err("invalid zlib header".into());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4; // preset dictionary id
    }
    if start >= zdata.len() {
        return Err("truncated zlib header".into());
    }
    let mut br = BitReaderLsb::new(&zdata[start..]);
    let mut out = Vec::with_capacity(max_out.min(4 * 1024 * 1024));

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    // Cache RFC 1951 fixed Huffman tables once globally so adversarial PNGs with millions of empty
    // fixed-Huffman blocks cannot trigger repeated table rebuilds / heap allocations.
    static FIXED_HUFF: std::sync::OnceLock<(InflateHuff, InflateHuff)> = std::sync::OnceLock::new();
    const MAX_DEFLATE_BLOCKS: usize = 262_144;
    let mut n_blocks = 0usize;

    loop {
        n_blocks += 1;
        if n_blocks > MAX_DEFLATE_BLOCKS {
            return Err("deflate block count exceeds safety limit".into());
        }
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err("deflate stored block length mismatch".into());
                }
                if out.len().saturating_add(len) > max_out {
                    return Err("deflate output exceeds max image buffer".into());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let dyn_huff: Option<(InflateHuff, InflateHuff)>;
                let (lit_huff, dist_huff): (&InflateHuff, &InflateHuff) = if btype == 1 {
                    let (fl, fd) = FIXED_HUFF.get_or_init(|| {
                        let mut ll = [0u8; 288];
                        for v in &mut ll[0..144] { *v = 8; }
                        for v in &mut ll[144..256] { *v = 9; }
                        for v in &mut ll[256..280] { *v = 7; }
                        for v in &mut ll[280..288] { *v = 8; }
                        let dl = [5u8; 32];
                        (
                            InflateHuff::from_lengths(&ll).expect("valid RFC 1951 fixed lit table"),
                            InflateHuff::from_lengths(&dl).expect("valid RFC 1951 fixed dist table"),
                        )
                    });
                    (fl, fd)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_huff = InflateHuff::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_huff.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("deflate repeat with empty prev")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err("invalid deflate code-length symbol".into()),
                        }
                    }
                    if lens.len() > total {
                        return Err("deflate code-length overflow".into());
                    }
                    dyn_huff = Some((
                        InflateHuff::from_lengths(&lens[..hlit])?,
                        InflateHuff::from_lengths(&lens[hlit..])?,
                    ));
                    let (dl, dd) = dyn_huff.as_ref().unwrap();
                    (dl, dd)
                };

                loop {
                    let sym = lit_huff.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("deflate literal exceeds max image buffer".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= LEN_BASE.len() {
                            return Err("invalid deflate length code".into());
                        }
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let di = dist_huff.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err("invalid deflate distance code".into());
                        }
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("deflate back-reference out of range".into());
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err("deflate copy exceeds max image buffer".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_png_pass(
    raw: &[u8],
    offset: &mut usize,
    w: usize,
    h: usize,
    bit_depth: u8,
    channels: usize,
) -> Result<Vec<u8>, String> {
    let bits_per_pixel = (bit_depth as usize) * channels;
    let row_bytes = (w.saturating_mul(bits_per_pixel).saturating_add(7)) / 8;
    let bpp = (bits_per_pixel + 7) / 8;
    let total_bytes = h
        .checked_mul(row_bytes)
        .ok_or_else(|| "PNG pass byte size overflow".to_string())?;
    if total_bytes > MAX_DECODED_BYTES {
        return Err(format!("PNG decoded pass exceeds {} MiB limit", MAX_DECODED_BYTES >> 20));
    }
    let mut recon = vec![0u8; total_bytes];
    for y in 0..h {
        if *offset + 1 + row_bytes > raw.len() {
            return Err("truncated PNG scanline".into());
        }
        let ftype = raw[*offset];
        *offset += 1;
        let src = &raw[*offset..*offset + row_bytes];
        *offset += row_bytes;
        let row_start = y * row_bytes;
        for x in 0..row_bytes {
            let a = if x >= bpp { recon[row_start + x - bpp] } else { 0 };
            let b = if y > 0 { recon[row_start - row_bytes + x] } else { 0 };
            let c = if y > 0 && x >= bpp { recon[row_start - row_bytes + x - bpp] } else { 0 };
            let v = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => return Err(format!("invalid PNG filter type {ftype}")),
            };
            recon[row_start + x] = v;
        }
    }
    Ok(recon)
}

/// Composites a foreground color sample `c` onto a white `(255)` background
/// using straight alpha `a`. Opaque pixels (`a == 255`) are returned bit-for-bit unchanged.
#[inline]
fn composite_over_white(c: u8, a: u8) -> u8 {
    if a == 255 {
        c
    } else if a == 0 {
        255
    } else {
        ((c as u16 * a as u16 + 255u16 * (255u16 - a as u16) + 127) / 255) as u8
    }
}

fn png_extract_pixel_rgb(
    row: &[u8],
    x: usize,
    bit_depth: u8,
    color_type: u8,
    palette: &[[u8; 3]],
    palette_alpha: &[u8],
    trns_gray: Option<u16>,
    trns_rgb: Option<[u16; 3]>,
) -> [u8; 3] {
    let get_sample = |idx: usize| -> u8 {
        match bit_depth {
            16 => row[idx * 2], // MSB of 16-bit sample
            8 => row[idx],
            4 => {
                let b = row[idx >> 1];
                let n = if (idx & 1) == 0 { b >> 4 } else { b & 0x0F };
                if color_type == 3 { n } else { n * 17 }
            }
            2 => {
                let b = row[idx >> 2];
                let n = (b >> (6 - 2 * (idx & 3))) & 0x03;
                if color_type == 3 { n } else { n * 85 }
            }
            1 => {
                let b = row[idx >> 3];
                let n = (b >> (7 - (idx & 7))) & 0x01;
                if color_type == 3 { n } else { n * 255 }
            }
            _ => 0,
        }
    };
    // Raw (unscaled) sample at the original bit depth, used for exact `tRNS`
    // colour-key comparison (PNG stores tRNS entries at the image's bit depth
    // even though the chunk itself is 16-bit big-endian).
    let get_raw = |idx: usize| -> u16 {
        match bit_depth {
            16 => u16::from_be_bytes([row[idx * 2], row[idx * 2 + 1]]),
            8 => row[idx] as u16,
            4 => {
                let b = row[idx >> 1];
                if (idx & 1) == 0 { (b >> 4) as u16 } else { (b & 0x0F) as u16 }
            }
            2 => {
                let b = row[idx >> 2];
                ((b >> (6 - 2 * (idx & 3))) & 0x03) as u16
            }
            1 => {
                let b = row[idx >> 3];
                ((b >> (7 - (idx & 7))) & 0x01) as u16
            }
            _ => 0,
        }
    };
    match color_type {
        0 => {
            if trns_gray == Some(get_raw(x)) {
                return [255, 255, 255];
            }
            let g = get_sample(x);
            [g, g, g]
        }
        2 => {
            if let Some(key) = trns_rgb {
                if get_raw(x * 3) == key[0]
                    && get_raw(x * 3 + 1) == key[1]
                    && get_raw(x * 3 + 2) == key[2]
                {
                    return [255, 255, 255];
                }
            }
            [get_sample(x * 3), get_sample(x * 3 + 1), get_sample(x * 3 + 2)]
        }
        3 => {
            let idx = get_sample(x) as usize;
            let [r, g, b] = palette.get(idx).copied().unwrap_or([0, 0, 0]);
            let a = palette_alpha.get(idx).copied().unwrap_or(255);
            [
                composite_over_white(r, a),
                composite_over_white(g, a),
                composite_over_white(b, a),
            ]
        }
        4 => {
            let g = get_sample(x * 2);
            let a = get_sample(x * 2 + 1);
            let out = composite_over_white(g, a);
            [out, out, out]
        }
        6 => {
            let r = get_sample(x * 4);
            let g = get_sample(x * 4 + 1);
            let b = get_sample(x * 4 + 2);
            let a = get_sample(x * 4 + 3);
            [
                composite_over_white(r, a),
                composite_over_white(g, a),
                composite_over_white(b, a),
            ]
        }
        _ => [0, 0, 0],
    }
}

fn decode_png(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut palette_alpha: Vec<u8> = Vec::new();
    let mut trns_gray: Option<u16> = None;
    let mut trns_rgb: Option<[u16; 3]> = None;
    let mut idat = Vec::new();
    let mut got_ihdr = false;

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let cdata = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if len < 13 {
                    return Err("invalid PNG IHDR".into());
                }
                w = u32::from_be_bytes(cdata[0..4].try_into().unwrap()) as usize;
                h = u32::from_be_bytes(cdata[4..8].try_into().unwrap()) as usize;
                bit_depth = cdata[8];
                color_type = cdata[9];
                interlace = cdata[12];
                check_dims(w, h)?;
                let valid_depth = match color_type {
                    0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(bit_depth, 8 | 16),
                    3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !valid_depth {
                    return Err(format!("invalid PNG bit_depth={bit_depth} for color_type={color_type}"));
                }
                if cdata[10] != 0 || cdata[11] != 0 || interlace > 1 {
                    return Err("unsupported PNG compression/filter/interlace".into());
                }
                got_ihdr = true;
            }
            b"PLTE" => {
                for ch in cdata.chunks_exact(3) {
                    palette.push([ch[0], ch[1], ch[2]]);
                }
            }
            b"tRNS" => {
                if color_type == 3 {
                    palette_alpha.clear();
                    palette_alpha.extend_from_slice(cdata);
                } else if color_type == 0 && cdata.len() == 2 {
                    // Grayscale colour-key: one 16-bit big-endian sample at the image bit depth.
                    trns_gray = Some(u16::from_be_bytes([cdata[0], cdata[1]]));
                } else if color_type == 2 && cdata.len() == 6 {
                    // Truecolor colour-key: three 16-bit big-endian samples at the image bit depth.
                    trns_rgb = Some([
                        u16::from_be_bytes([cdata[0], cdata[1]]),
                        u16::from_be_bytes([cdata[2], cdata[3]]),
                        u16::from_be_bytes([cdata[4], cdata[5]]),
                    ]);
                }
            }
            b"IDAT" => idat.extend_from_slice(cdata),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }
    if !got_ihdr || idat.is_empty() {
        return Err("missing PNG IHDR or IDAT".into());
    }
    let channels = match color_type {
        0 => 1usize,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("unsupported PNG color type {color_type}")),
    };
    let max_raw = h
        .saturating_mul(w.saturating_mul(channels).saturating_mul((bit_depth as usize + 7) / 8) + 8)
        .saturating_add(4096)
        .min(MAX_DECODED_BYTES + 4096);
    let raw = zlib_inflate(&idat, max_raw)?;
    let mut rgb = vec![0u8; w * h * 3];
    let mut off = 0usize;

    if interlace == 0 {
        let recon = unfilter_png_pass(&raw, &mut off, w, h, bit_depth, channels)?;
        let row_bytes = recon.len() / h;
        for y in 0..h {
            let row = &recon[y * row_bytes..(y + 1) * row_bytes];
            for x in 0..w {
                let px = png_extract_pixel_rgb(
                    row,
                    x,
                    bit_depth,
                    color_type,
                    &palette,
                    &palette_alpha,
                    trns_gray,
                    trns_rgb,
                );
                let d = (y * w + x) * 3;
                rgb[d..d + 3].copy_from_slice(&px);
            }
        }
    } else {
        // Adam7 interlacing (7 passes)
        const X0: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y0: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const XS: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const YS: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        for p in 0..7 {
            let pw = if w > X0[p] { (w - X0[p] + XS[p] - 1) / XS[p] } else { 0 };
            let ph = if h > Y0[p] { (h - Y0[p] + YS[p] - 1) / YS[p] } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            let recon = unfilter_png_pass(&raw, &mut off, pw, ph, bit_depth, channels)?;
            let row_bytes = recon.len() / ph;
            for py in 0..ph {
                let row = &recon[py * row_bytes..(py + 1) * row_bytes];
                let dy = Y0[p] + py * YS[p];
                for px_i in 0..pw {
                    let dx = X0[p] + px_i * XS[p];
                    let px = png_extract_pixel_rgb(
                        row,
                        px_i,
                        bit_depth,
                        color_type,
                        &palette,
                        &palette_alpha,
                        trns_gray,
                        trns_rgb,
                    );
                    let d = (dy * w + dx) * 3;
                    rgb[d..d + 3].copy_from_slice(&px);
                }
            }
        }
    }
    Ok((w, h, rgb))
}

// ============================================================================
// 4. GIF87a / GIF89a Pure-Rust LZW Decoder
// ============================================================================
fn decode_gif(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 13 {
        return Err("truncated GIF header".into());
    }
    let w = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
    let h = u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
    check_dims(w, h)?;
    let packed = bytes[10];
    let has_gct = (packed & 0x80) != 0;
    let gct_size = if has_gct { 1usize << ((packed & 0x07) + 1) } else { 0 };
    let mut pos = 13usize;
    let mut gct: Vec<[u8; 3]> = Vec::new();
    if has_gct {
        if pos + gct_size * 3 > bytes.len() {
            return Err("truncated GIF global color table".into());
        }
        for i in 0..gct_size {
            let p = pos + i * 3;
            gct.push([bytes[p], bytes[p + 1], bytes[p + 2]]);
        }
        pos += gct_size * 3;
    }

    let mut rgb = vec![0u8; w * h * 3];
    while pos < bytes.len() {
        match bytes[pos] {
            0x3B => break, // trailer
            0x21 => {
                // extension
                pos += 2;
                while pos < bytes.len() {
                    let bsz = bytes[pos] as usize;
                    pos += 1;
                    if bsz == 0 {
                        break;
                    }
                    pos = pos.saturating_add(bsz);
                }
            }
            0x2C => {
                // Image Descriptor (first frame)
                if pos + 10 > bytes.len() {
                    return Err("truncated GIF image descriptor".into());
                }
                let left = u16::from_le_bytes(bytes[pos + 1..pos + 3].try_into().unwrap()) as usize;
                let top = u16::from_le_bytes(bytes[pos + 3..pos + 5].try_into().unwrap()) as usize;
                let iw = u16::from_le_bytes(bytes[pos + 5..pos + 7].try_into().unwrap()) as usize;
                let ih = u16::from_le_bytes(bytes[pos + 7..pos + 9].try_into().unwrap()) as usize;
                check_dims(iw, ih)?;
                let expected_px = iw
                    .checked_mul(ih)
                    .ok_or_else(|| "GIF frame pixel count overflow".to_string())?;
                if expected_px > MAX_DECODE_PIXELS {
                    return Err(format!("GIF frame dimensions out of bounds: {iw}x{ih}"));
                }
                let ip = bytes[pos + 9];
                let interlaced = (ip & 0x40) != 0;
                pos += 10;
                let mut lct = Vec::new();
                if (ip & 0x80) != 0 {
                    let lsz = 1usize << ((ip & 0x07) + 1);
                    if pos + lsz * 3 > bytes.len() {
                        return Err("truncated GIF local color table".into());
                    }
                    for i in 0..lsz {
                        let p = pos + i * 3;
                        lct.push([bytes[p], bytes[p + 1], bytes[p + 2]]);
                    }
                    pos += lsz * 3;
                }
                let ctab = if !lct.is_empty() { &lct } else { &gct };
                if pos >= bytes.len() {
                    return Err("truncated GIF LZW min code size".into());
                }
                let min_cs = bytes[pos] as u32;
                pos += 1;
                if !(2..=8).contains(&min_cs) {
                    return Err(format!("invalid GIF LZW min code size {min_cs}"));
                }
                let mut sub = Vec::new();
                while pos < bytes.len() {
                    let bsz = bytes[pos] as usize;
                    pos += 1;
                    if bsz == 0 {
                        break;
                    }
                    if pos + bsz > bytes.len() {
                        return Err("truncated GIF sub-block".into());
                    }
                    sub.extend_from_slice(&bytes[pos..pos + bsz]);
                    pos += bsz;
                }
                let indices = lzw_decode_gif(&sub, min_cs, iw * ih)?;
                let mut row_map = Vec::with_capacity(ih);
                if !interlaced {
                    for y in 0..ih {
                        row_map.push(y);
                    }
                } else {
                    for &(start, step) in &[(0, 8), (4, 8), (2, 4), (1, 2)] {
                        let mut y = start;
                        while y < ih {
                            row_map.push(y);
                            y += step;
                        }
                    }
                }
                for (src_row, &dst_y_rel) in row_map.iter().enumerate() {
                    let dy = top + dst_y_rel;
                    if dy >= h {
                        continue;
                    }
                    for x in 0..iw {
                        let dx = left + x;
                        if dx >= w {
                            continue;
                        }
                        let idx_pos = src_row * iw + x;
                        if idx_pos >= indices.len() {
                            break;
                        }
                        let c = ctab.get(indices[idx_pos] as usize).copied().unwrap_or([0, 0, 0]);
                        let d = (dy * w + dx) * 3;
                        rgb[d..d + 3].copy_from_slice(&c);
                    }
                }
                return Ok((w, h, rgb));
            }
            _ => pos += 1,
        }
    }
    Err("GIF contains no image frame".into())
}

fn lzw_decode_gif(data: &[u8], min_cs: u32, expected: usize) -> Result<Vec<u8>, String> {
    let clear = 1u16 << min_cs;
    let eoi = clear + 1;
    let mut br = BitReaderLsb::new(data);
    let mut code_size = min_cs + 1;
    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    for i in 0..clear {
        suffix[i as usize] = i as u8;
    }
    let mut next_code = eoi + 1;
    let mut prev_code: Option<u16> = None;
    let mut stack = Vec::with_capacity(4096);
    let mut out = Vec::with_capacity(expected.min(1024 * 1024));

    while out.len() < expected {
        let Ok(code) = br.read_bits(code_size) else {
            break;
        };
        let code = code as u16;
        if code == clear {
            code_size = min_cs + 1;
            next_code = eoi + 1;
            prev_code = None;
            continue;
        }
        if code == eoi {
            break;
        }
        if code > next_code || (code as usize) >= 4096 {
            return Err(format!("corrupt GIF LZW out-of-range code {code} (next={next_code})"));
        }
        let in_code = code;
        stack.clear();
        let mut c = code;
        if c == next_code {
            let Some(p) = prev_code else {
                return Err("corrupt GIF LZW initial code".into());
            };
            let mut f = p;
            let mut steps = 0usize;
            while f >= clear {
                steps += 1;
                if steps > 4096 || (f as usize) >= 4096 {
                    return Err("corrupt GIF LZW prefix cycle".into());
                }
                f = prefix[f as usize];
            }
            stack.push(suffix[f as usize]);
            c = p;
        }
        while c >= clear {
            if (c as usize) >= 4096 || stack.len() >= 4096 {
                return Err("corrupt GIF LZW cycle".into());
            }
            stack.push(suffix[c as usize]);
            c = prefix[c as usize];
        }
        let first_char = suffix[c as usize];
        stack.push(first_char);
        while let Some(b) = stack.pop() {
            if out.len() < expected {
                out.push(b);
            }
        }
        if let Some(p) = prev_code {
            if next_code < 4096 {
                if p == next_code {
                    return Err("corrupt GIF LZW self-referential prefix".into());
                }
                prefix[next_code as usize] = p;
                suffix[next_code as usize] = first_char;
                next_code += 1;
                if next_code == (1u16 << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        prev_code = Some(in_code);
    }
    Ok(out)
}

// ============================================================================
// 5. Pure-Rust JPEG Decoder (SOF0 Baseline + SOF2 Progressive + EXIF Orientation)
// ============================================================================
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct JpegHuff {
    maxcode: [i32; 17],
    valoffset: [i32; 17],
    huffval: Vec<u8>,
    valid: bool,
}

impl JpegHuff {
    fn build(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut h = Self {
            maxcode: [-1; 17],
            valoffset: [0; 17],
            huffval: vals.to_vec(),
            valid: true,
        };
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 1..=16 {
            let cnt = bits[l - 1] as i32;
            if cnt > 0 {
                h.valoffset[l] = k - code;
                k += cnt;
                code += cnt;
                h.maxcode[l] = code - 1;
            } else {
                h.maxcode[l] = -1;
            }
            code <<= 1;
        }
        h
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    nbits: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, buf: 0, nbits: 0 }
    }
    fn reset_bits(&mut self) {
        self.buf = 0;
        self.nbits = 0;
    }
    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos >= self.data.len() {
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            if self.pos < self.data.len() {
                let nxt = self.data[self.pos];
                if nxt == 0x00 {
                    self.pos += 1;
                    return 0xFF;
                }
                // Hit a marker (RST / EOI / etc): back up so marker scanner sees it
                self.pos -= 1;
                return 0;
            }
        }
        b
    }
    #[inline]
    fn ensure(&mut self, n: u8) {
        while self.nbits < n {
            let b = self.next_byte() as u32;
            self.buf = (self.buf << 8) | b;
            self.nbits += 8;
        }
    }
    #[inline]
    fn read_bits(&mut self, n: u8) -> i32 {
        if n == 0 {
            return 0;
        }
        self.ensure(n);
        self.nbits -= n;
        ((self.buf >> self.nbits) & ((1u32 << n) - 1)) as i32
    }
    #[inline]
    fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8, String> {
        let mut code = 0i32;
        for l in 1..=16 {
            code = (code << 1) | self.read_bits(1);
            if code <= h.maxcode[l] {
                let idx = (code + h.valoffset[l]) as usize;
                return h.huffval.get(idx).copied().ok_or_else(|| "JPEG Huffman index OOB".into());
            }
        }
        Err("invalid JPEG Huffman symbol".into())
    }
    #[inline]
    fn receive_extend(&mut self, s: u8) -> i32 {
        if s == 0 {
            return 0;
        }
        let v = self.read_bits(s);
        let half = 1i32 << (s - 1);
        if v < half { v - ((1i32 << s) - 1) } else { v }
    }
}

#[derive(Clone, Default)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    dc_id: usize,
    ac_id: usize,
    dc_pred: i32,
    blocks: Vec<[i16; 64]>,
    bx_stride: usize,
}

const MAX_JPEG_SOS_SCANS: usize = 32;

fn idct_cos_table() -> &'static [[f32; 8]; 8] {
    static TABLE: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut c = [[0.0f32; 8]; 8];
        for u in 0..8 {
            let cu = if u == 0 { 0.70710678f32 } else { 1.0f32 };
            for x in 0..8 {
                c[u][x] = cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
            }
        }
        c
    })
}

fn idct_8x8(block: &[i16; 64], qt: &[u16; 64], out: &mut [u8; 64]) {
    let mut tmp = [0.0f32; 64];
    let c = idct_cos_table();
    // 1D IDCT along rows
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 {
                let val = (block[y * 8 + u] as f32) * (qt[y * 8 + u] as f32);
                s += val * c[u][x];
            }
            tmp[y * 8 + x] = s * 0.5;
        }
    }
    // 1D IDCT along columns
    for x in 0..8 {
        for y in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 {
                s += tmp[v * 8 + x] * c[v][y];
            }
            let pix = (s * 0.5 + 128.0).round().clamp(0.0, 255.0) as u8;
            out[y * 8 + x] = pix;
        }
    }
}

fn parse_exif_orientation(app1: &[u8]) -> u16 {
    if app1.len() < 14 || &app1[0..6] != b"Exif\0\0" {
        return 1;
    }
    let tiff = &app1[6..];
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return 1,
    };
    let r16 = |o: usize| -> u16 {
        if o + 2 > tiff.len() { return 0; }
        if le { u16::from_le_bytes([tiff[o], tiff[o + 1]]) } else { u16::from_be_bytes([tiff[o], tiff[o + 1]]) }
    };
    let r32 = |o: usize| -> usize {
        if o + 4 > tiff.len() { return 0; }
        (if le { u32::from_le_bytes([tiff[o], tiff[o + 1], tiff[o + 2], tiff[o + 3]]) }
         else { u32::from_be_bytes([tiff[o], tiff[o + 1], tiff[o + 2], tiff[o + 3]]) }) as usize
    };
    let ifd0 = r32(4);
    if ifd0 + 2 > tiff.len() {
        return 1;
    }
    let count = r16(ifd0) as usize;
    for i in 0..count {
        let e = ifd0 + 2 + i * 12;
        if e + 12 > tiff.len() {
            break;
        }
        if r16(e) == 0x0112 {
            let orient = r16(e + 8);
            if (1..=8).contains(&orient) {
                return orient;
            }
        }
    }
    1
}

fn apply_exif_orientation(w: usize, h: usize, rgb: Vec<u8>, orient: u16) -> (usize, usize, Vec<u8>) {
    if orient <= 1 || orient > 8 {
        return (w, h, rgb);
    }
    let (nw, nh) = if orient >= 5 { (h, w) } else { (w, h) };
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = match orient {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                8 => (y, w - 1 - x),
                _ => (x, y),
            };
            let s = (y * w + x) * 3;
            let d = (ny * nw + nx) * 3;
            out[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    (nw, nh, out)
}

fn decode_jpeg(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut pos = 2usize;
    let mut qtables = [[0u16; 64]; 4];
    let mut dc_huffs: [JpegHuff; 4] = Default::default();
    let mut ac_huffs: [JpegHuff; 4] = Default::default();
    let mut w = 0usize;
    let mut h = 0usize;
    let mut progressive = false;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut h_max = 1usize;
    let mut v_max = 1usize;
    let mut mcu_x = 0usize;
    let mut mcu_y = 0usize;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut exif_orient = 1u16;
    let mut sos_count = 0usize;

    while pos + 2 <= bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break; // EOI
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err("truncated JPEG marker length".into());
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err("invalid JPEG segment length".into());
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xE1 => {
                if seg.starts_with(b"Exif\0\0") {
                    exif_orient = parse_exif_orientation(seg);
                }
            }
            0xEE => {
                if seg.len() >= 12 && &seg[0..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDB => {
                // DQT
                let mut i = 0usize;
                while i < seg.len() {
                    let pq_tq = seg[i];
                    i += 1;
                    let prec = pq_tq >> 4;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq >= 4 {
                        return Err("invalid JPEG DQT id".into());
                    }
                    if prec == 0 {
                        if i + 64 > seg.len() { return Err("truncated 8-bit DQT".into()); }
                        for k in 0..64 {
                            qtables[tq][ZIGZAG[k]] = seg[i + k] as u16;
                        }
                        i += 64;
                    } else {
                        if i + 128 > seg.len() { return Err("truncated 16-bit DQT".into()); }
                        for k in 0..64 {
                            qtables[tq][ZIGZAG[k]] = u16::from_be_bytes([seg[i + 2 * k], seg[i + 2 * k + 1]]);
                        }
                        i += 128;
                    }
                }
            }
            0xC4 => {
                // DHT
                let mut i = 0usize;
                while i < seg.len() {
                    if i + 17 > seg.len() { return Err("truncated DHT".into()); }
                    let tc_th = seg[i];
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0F) as usize;
                    if th >= 4 { return Err("invalid DHT id".into()); }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[i + 1..i + 17]);
                    let total: usize = bits.iter().map(|&b| b as usize).sum();
                    i += 17;
                    if i + total > seg.len() { return Err("truncated DHT values".into()); }
                    let huff = JpegHuff::build(&bits, &seg[i..i + total]);
                    if tc == 0 { dc_huffs[th] = huff; } else { ac_huffs[th] = huff; }
                    i += total;
                }
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xC0 | 0xC1 | 0xC2 => {
                if seg.len() < 6 { return Err("truncated SOF".into()); }
                if seg[0] != 8 { return Err(format!("unsupported JPEG precision {}", seg[0])); }
                progressive = marker == 0xC2;
                h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                check_dims(w, h)?;
                let nf = seg[5] as usize;
                if seg.len() < 6 + nf * 3 || !(nf == 1 || nf == 3 || nf == 4) {
                    return Err(format!("unsupported JPEG component count {nf}"));
                }
                comps.clear();
                h_max = 1;
                v_max = 1;
                for c in 0..nf {
                    let id = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let qt_id = seg[6 + c * 3 + 2] as usize;
                    let hs = ((hv >> 4) & 0x0F) as usize;
                    let vs = (hv & 0x0F) as usize;
                    if hs == 0 || vs == 0 || hs > 4 || vs > 4 || qt_id >= 4 {
                        return Err("invalid JPEG sampling factor or QT id".into());
                    }
                    h_max = h_max.max(hs);
                    v_max = v_max.max(vs);
                    comps.push(JpegComp { id, h_samp: hs, v_samp: vs, qt_id, ..Default::default() });
                }
                mcu_x = (w + h_max * 8 - 1) / (h_max * 8);
                mcu_y = (h + v_max * 8 - 1) / (v_max * 8);
                // 16 MP 4:4:4 RGB needs 4096*4096*3*2 = 96 MiB of i16 DCT blocks (output RGB8 <= 48 MiB),
                // while 4-component 4096x4096 CMYK (128 MiB) or amplified subsampling DoS is still rejected.
                const MAX_JPEG_COEFF_BYTES: usize = 96 * 1024 * 1024;
                let mut total_block_bytes = 0usize;
                let mut comp_counts = Vec::with_capacity(comps.len());
                for c in &comps {
                    let bx_stride = mcu_x
                        .checked_mul(c.h_samp)
                        .ok_or_else(|| "JPEG block stride overflow".to_string())?;
                    let by_rows = mcu_y
                        .checked_mul(c.v_samp)
                        .ok_or_else(|| "JPEG block row count overflow".to_string())?;
                    let total_blks = bx_stride
                        .checked_mul(by_rows)
                        .ok_or_else(|| "JPEG block count overflow".to_string())?;
                    let blk_bytes = total_blks
                        .checked_mul(std::mem::size_of::<[i16; 64]>())
                        .ok_or_else(|| "JPEG coefficient buffer overflow".to_string())?;
                    total_block_bytes = total_block_bytes
                        .checked_add(blk_bytes)
                        .ok_or_else(|| "JPEG total coefficient buffer overflow".to_string())?;
                    if total_block_bytes > MAX_JPEG_COEFF_BYTES {
                        return Err("JPEG coefficient buffer exceeds safety limit".into());
                    }
                    comp_counts.push((bx_stride, total_blks));
                }
                for (c, (bx_stride, total_blks)) in comps.iter_mut().zip(comp_counts) {
                    c.bx_stride = bx_stride;
                    c.blocks = vec![[0i16; 64]; total_blks];
                }
            }
            0xDA => {
                // SOS
                if comps.is_empty() || seg.is_empty() { return Err("SOS before SOF".into()); }
                sos_count += 1;
                if sos_count > MAX_JPEG_SOS_SCANS {
                    return Err(format!("JPEG exceeds maximum scan count ({MAX_JPEG_SOS_SCANS})"));
                }
                let ns = seg[0] as usize;
                if ns == 0 || ns > 4 { return Err(format!("invalid JPEG SOS component count {ns}")); }
                if seg.len() < 1 + ns * 2 + 3 { return Err("truncated SOS".into()); }
                let mut scan_comps = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cid = seg[1 + i * 2];
                    let td_ta = seg[2 + i * 2];
                    let ci = comps.iter().position(|c| c.id == cid).ok_or("unknown SOS component")?;
                    comps[ci].dc_id = ((td_ta >> 4) & 0x0F) as usize;
                    comps[ci].ac_id = (td_ta & 0x0F) as usize;
                    if comps[ci].dc_id >= 4 || comps[ci].ac_id >= 4 {
                        return Err("invalid SOS Huffman table id".into());
                    }
                    scan_comps.push(ci);
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[2 + ns * 2] as usize;
                let ah_al = seg[3 + ns * 2];
                let ah = ah_al >> 4;
                let al = ah_al & 0x0F;
                if ss > 63 || se > 63 || ss > se {
                    return Err(format!("invalid JPEG spectral selection ss={ss} se={se}"));
                }
                if ah > 13 || al > 13 {
                    return Err(format!("invalid JPEG successive approximation ah={ah} al={al}"));
                }

                for &ci in &scan_comps {
                    comps[ci].dc_pred = 0;
                }
                let mut br = JpegBitReader::new(bytes, pos);
                let mut eobrun = 0usize;
                let mut mcu_done = 0usize;

                let handle_restart = |br: &mut JpegBitReader, comps: &mut [JpegComp], eobrun: &mut usize| {
                    br.reset_bits();
                    while br.pos + 1 < br.data.len() && br.data[br.pos] == 0xFF && br.data[br.pos + 1] == 0xFF {
                        br.pos += 1;
                    }
                    if br.pos + 1 < br.data.len() && br.data[br.pos] == 0xFF && (0xD0..=0xD7).contains(&br.data[br.pos + 1]) {
                        br.pos += 2;
                    }
                    for c in comps.iter_mut() {
                        c.dc_pred = 0;
                    }
                    *eobrun = 0;
                };

                if !progressive {
                    for my in 0..mcu_y {
                        for mx in 0..mcu_x {
                            if restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0 {
                                handle_restart(&mut br, &mut comps, &mut eobrun);
                            }
                            for &ci in &scan_comps {
                                let hs = comps[ci].h_samp;
                                let vs = comps[ci].v_samp;
                                let dch = &dc_huffs[comps[ci].dc_id];
                                let ach = &ac_huffs[comps[ci].ac_id];
                                if !dch.valid || !ach.valid {
                                    return Err("missing JPEG Huffman table".into());
                                }
                                let bx_stride = comps[ci].bx_stride;
                                for v in 0..vs {
                                    for u in 0..hs {
                                        let bi = (my * vs + v) * bx_stride + (mx * hs + u);
                                        let t = br.decode_huff(dch)?;
                                        if t > 11 {
                                            return Err(format!("invalid JPEG DC category {t}"));
                                        }
                                        let diff = br.receive_extend(t);
                                        comps[ci].dc_pred += diff;
                                        let dc_val = comps[ci].dc_pred as i16;
                                        let blk = &mut comps[ci].blocks[bi];
                                        blk[0] = dc_val;
                                        let mut k = 1usize;
                                        while k < 64 {
                                            let rs = br.decode_huff(ach)?;
                                            let r = (rs >> 4) as usize;
                                            let s = rs & 0x0F;
                                            if s > 10 {
                                                return Err(format!("invalid JPEG AC category {s}"));
                                            }
                                            if s == 0 {
                                                if r == 15 { k += 16; } else { break; }
                                            } else {
                                                k += r;
                                                if k >= 64 { break; }
                                                blk[ZIGZAG[k]] = br.receive_extend(s) as i16;
                                                k += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            mcu_done += 1;
                        }
                    }
                } else if ss == 0 && se == 0 {
                    // Progressive DC scan (handle both interleaved ns>1 and non-interleaved ns==1 block grids!)
                    if ns == 1 {
                        let ci = scan_comps[0];
                        let dch = &dc_huffs[comps[ci].dc_id];
                        if ah == 0 && !dch.valid {
                            return Err("missing JPEG DC Huffman table".into());
                        }
                        let bx_w = (w * comps[ci].h_samp + h_max * 8 - 1) / (h_max * 8);
                        let by_h = (h * comps[ci].v_samp + v_max * 8 - 1) / (v_max * 8);
                        let bx_stride = comps[ci].bx_stride;
                        for by in 0..by_h {
                            for bx in 0..bx_w {
                                if restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0 {
                                    handle_restart(&mut br, &mut comps, &mut eobrun);
                                }
                                let bi = by * bx_stride + bx;
                                if bi >= comps[ci].blocks.len() {
                                    return Err("JPEG progressive DC block index out of bounds".into());
                                }
                                if ah == 0 {
                                    let t = br.decode_huff(dch)?;
                                    if t > 11 {
                                        return Err(format!("invalid JPEG DC category {t}"));
                                    }
                                    let diff = br.receive_extend(t);
                                    comps[ci].dc_pred += diff;
                                    comps[ci].blocks[bi][0] = (comps[ci].dc_pred << al) as i16;
                                } else {
                                    let bit = br.read_bits(1);
                                    comps[ci].blocks[bi][0] |= (bit << al) as i16;
                                }
                                mcu_done += 1;
                            }
                        }
                    } else {
                        for my in 0..mcu_y {
                            for mx in 0..mcu_x {
                                if restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0 {
                                    handle_restart(&mut br, &mut comps, &mut eobrun);
                                }
                                for &ci in &scan_comps {
                                    let hs = comps[ci].h_samp;
                                    let vs = comps[ci].v_samp;
                                    let dch = &dc_huffs[comps[ci].dc_id];
                                    if ah == 0 && !dch.valid {
                                        return Err("missing JPEG DC Huffman table".into());
                                    }
                                    let bx_stride = comps[ci].bx_stride;
                                    for v in 0..vs {
                                        for u in 0..hs {
                                            let bi = (my * vs + v) * bx_stride + (mx * hs + u);
                                            if bi >= comps[ci].blocks.len() {
                                                return Err("JPEG progressive DC block index out of bounds".into());
                                            }
                                            if ah == 0 {
                                                let t = br.decode_huff(dch)?;
                                                if t > 11 {
                                                    return Err(format!("invalid JPEG DC category {t}"));
                                                }
                                                let diff = br.receive_extend(t);
                                                comps[ci].dc_pred += diff;
                                                comps[ci].blocks[bi][0] = (comps[ci].dc_pred << al) as i16;
                                            } else {
                                                let bit = br.read_bits(1);
                                                comps[ci].blocks[bi][0] |= (bit << al) as i16;
                                            }
                                        }
                                    }
                                }
                                mcu_done += 1;
                            }
                        }
                    }
                } else {
                    // Progressive AC scan (always single component, ss >= 1)
                    if ns != 1 || ss == 0 {
                        return Err("invalid JPEG progressive AC scan parameters".into());
                    }
                    let ci = scan_comps[0];
                    let ach = &ac_huffs[comps[ci].ac_id];
                    if !ach.valid {
                        return Err("missing JPEG AC Huffman table".into());
                    }
                    let bx_w = (w * comps[ci].h_samp + h_max * 8 - 1) / (h_max * 8);
                    let by_h = (h * comps[ci].v_samp + v_max * 8 - 1) / (v_max * 8);
                    let bx_stride = comps[ci].bx_stride;
                    for by in 0..by_h {
                        for bx in 0..bx_w {
                            if restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0 {
                                handle_restart(&mut br, &mut comps, &mut eobrun);
                            }
                            let bi = by * bx_stride + bx;
                            if bi >= comps[ci].blocks.len() {
                                return Err("JPEG progressive AC block index out of bounds".into());
                            }
                            let blk = &mut comps[ci].blocks[bi];
                            if ah == 0 {
                                if eobrun > 0 {
                                    eobrun -= 1;
                                } else {
                                    let mut k = ss;
                                    while k <= se {
                                        let rs = br.decode_huff(ach)?;
                                        let r = (rs >> 4) as usize;
                                        let s = rs & 0x0F;
                                        if s > 10 {
                                            return Err(format!("invalid JPEG AC category {s}"));
                                        }
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                            } else {
                                                eobrun = (1usize << r) + br.read_bits(r as u8) as usize - 1;
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if k > se { break; }
                                            blk[ZIGZAG[k]] = (br.receive_extend(s) << al) as i16;
                                            k += 1;
                                        }
                                    }
                                }
                            } else {
                                // AC successive approximation refinement
                                let p1 = 1i16 << al;
                                let m1 = (-1i16) << al;
                                let mut k = ss;
                                if eobrun == 0 {
                                    while k <= se {
                                        let rs = br.decode_huff(ach)?;
                                        let r = (rs >> 4) as usize;
                                        let s = rs & 0x0F;
                                        let mut new_val = 0i16;
                                        if s != 0 {
                                            new_val = if br.read_bits(1) != 0 { p1 } else { m1 };
                                        } else if r != 15 {
                                            eobrun = (1usize << r) + br.read_bits(r as u8) as usize;
                                            break;
                                        }
                                        let mut zero_run = r;
                                        while k <= se {
                                            let z = ZIGZAG[k];
                                            if blk[z] != 0 {
                                                if br.read_bits(1) != 0 && (blk[z] & p1) == 0 {
                                                    blk[z] = blk[z].saturating_add(if blk[z] > 0 { p1 } else { m1 });
                                                }
                                            } else {
                                                if zero_run == 0 {
                                                    if s != 0 { blk[z] = new_val; }
                                                    k += 1;
                                                    break;
                                                }
                                                zero_run -= 1;
                                            }
                                            k += 1;
                                        }
                                    }
                                }
                                if eobrun > 0 {
                                    while k <= se {
                                        let z = ZIGZAG[k];
                                        if blk[z] != 0 && br.read_bits(1) != 0 && (blk[z] & p1) == 0 {
                                            blk[z] = blk[z].saturating_add(if blk[z] > 0 { p1 } else { m1 });
                                        }
                                        k += 1;
                                    }
                                    eobrun -= 1;
                                }
                            }
                            mcu_done += 1;
                        }
                    }
                }
                pos = br.pos;
            }
            _ => {}
        }
    }

    if w == 0 || h == 0 || comps.is_empty() {
        return Err("JPEG missing SOF frame".into());
    }

    // Reconstruct per-component planes via IDCT
    let mut planes: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(comps.len());
    for c in &comps {
        let pw = mcu_x * c.h_samp * 8;
        let ph = mcu_y * c.v_samp * 8;
        let mut plane = vec![0u8; pw * ph];
        let qt = &qtables[c.qt_id];
        let mut pix = [0u8; 64];
        for by in 0..(mcu_y * c.v_samp) {
            for bx in 0..c.bx_stride {
                idct_8x8(&c.blocks[by * c.bx_stride + bx], qt, &mut pix);
                for py in 0..8 {
                    let dst = (by * 8 + py) * pw + bx * 8;
                    plane[dst..dst + 8].copy_from_slice(&pix[py * 8..py * 8 + 8]);
                }
            }
        }
        planes.push((pw, ph, plane));
    }

    let mut rgb = vec![0u8; w * h * 3];
    let sample_comp = |ci: usize, x: usize, y: usize| -> f32 {
        let sx = (x * comps[ci].h_samp) / h_max;
        let sy = (y * comps[ci].v_samp) / v_max;
        let (pw, _, ref p) = planes[ci];
        p[sy * pw + sx] as f32
    };

    match comps.len() {
        1 => {
            for y in 0..h {
                for x in 0..w {
                    let g = sample_comp(0, x, y) as u8;
                    let d = (y * w + x) * 3;
                    rgb[d] = g;
                    rgb[d + 1] = g;
                    rgb[d + 2] = g;
                }
            }
        }
        3 => {
            let is_rgb = adobe_transform == Some(0)
                || (comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B');
            for y in 0..h {
                for x in 0..w {
                    let c0 = sample_comp(0, x, y);
                    let c1 = sample_comp(1, x, y);
                    let c2 = sample_comp(2, x, y);
                    let d = (y * w + x) * 3;
                    if is_rgb {
                        rgb[d] = c0 as u8;
                        rgb[d + 1] = c1 as u8;
                        rgb[d + 2] = c2 as u8;
                    } else {
                        let cb = c1 - 128.0;
                        let cr = c2 - 128.0;
                        rgb[d] = (c0 + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                        rgb[d + 1] = (c0 - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
                        rgb[d + 2] = (c0 + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        4 => {
            let ycck = adobe_transform == Some(2);
            for y in 0..h {
                for x in 0..w {
                    let c0 = sample_comp(0, x, y);
                    let c1 = sample_comp(1, x, y);
                    let c2 = sample_comp(2, x, y);
                    let k = sample_comp(3, x, y) / 255.0;
                    let (c, m, yv) = if ycck {
                        let cb = c1 - 128.0;
                        let cr = c2 - 128.0;
                        let r = (c0 + 1.402 * cr).clamp(0.0, 255.0);
                        let g = (c0 - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0);
                        let b = (c0 + 1.772 * cb).clamp(0.0, 255.0);
                        (r, g, b)
                    } else {
                        (c0, c1, c2)
                    };
                    let d = (y * w + x) * 3;
                    rgb[d] = (c * k).round().clamp(0.0, 255.0) as u8;
                    rgb[d + 1] = (m * k).round().clamp(0.0, 255.0) as u8;
                    rgb[d + 2] = (yv * k).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(apply_exif_orientation(w, h, rgb, exif_orient))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn make_test_png_rgb(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
        let mut raw = Vec::new();
        for y in 0..h as usize {
            raw.push(0u8); // filter None
            raw.extend_from_slice(&pixels[y * (w as usize) * 3..(y + 1) * (w as usize) * 3]);
        }
        // Wrap raw in stored zlib block
        let mut z = vec![0x78, 0x01, 0x01]; // CMF/FLG + BFINAL=1, BTYPE=00
        let len = raw.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw);
        z.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            out.extend_from_slice(&0u32.to_be_bytes()); // dummy CRC (decoder ignores CRC)
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &z);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn test_pure_rust_png_decode_exact() {
        let px = vec![
            255, 0, 0,   0, 255, 0,
            0, 0, 255,   12, 34, 56,
        ];
        let png = make_test_png_rgb(2, 2, &px);
        let (w, h, out) = decode_image_rgb8(&png).expect("png decode");
        assert_eq!((w, h), (2, 2));
        assert_eq!(out, px);
    }

    #[test]
    fn test_pure_rust_gif_decode_exact() {
        // Minimal valid 2x1 GIF89a with global color table [red, blue]
        let gif: Vec<u8> = vec![
            b'G', b'I', b'F', b'8', b'9', b'a',
            2, 0, 1, 0, 0x80, 0, 0, // 2x1, GCT 2 entries
            250, 10, 20, 30, 40, 240, // GCT[0], GCT[1]
            0x2C, 0, 0, 0, 0, 2, 0, 1, 0, 0x00, // Image 2x1
            2, // min LZW code size = 2 (clear=4, eoi=5, codes 3-bit)
            2, // sub-block 2 bytes
            0b01_000_100, // bits LSB: clear(100), 0(000), low2 of 1(01)
            0b00_101_0,   // hi1 of 1(0), eoi(101)
            0, // block terminator
            0x3B,
        ];
        let (w, h, out) = decode_image_rgb8(&gif).expect("gif decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![250, 10, 20, 30, 40, 240]);
    }

    #[test]
    fn test_pure_rust_ppm_decode_exact() {
        let ppm = b"P6\n# comment\n2 1\n255\n\x01\x02\x03\xfe\xfd\xfc";
        let (w, h, out) = decode_image_rgb8(ppm).expect("ppm decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![1, 2, 3, 254, 253, 252]);
    }

    fn decode_hex_fixture(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn test_webp_header_validation_rejects_animated_truncated_oversized() {
        // Minimal 2x2 lossless VP8L & animated VP8X+ANIM WebP fixtures (zero external files)
        const LOSSLESS: &str = "5249464640000000574542505650384c340000002f014000001f201440fc4f2c61e494089980c5904042fd4f0dd40420c0c6ac3c5239cd7f94b4c5e71dd4b46dc0e237e988e87f1c";
        const ANIMATED: &str = "524946468600000057454250565038580a00000002000000010000010000414e494d06000000000000000000414e4d462a000000000000000000010000010000640000025650384c110000002f014000000750bc5254a6ff8188e87f0000414e4d4628000000000000000000010000010000640000005650384c0f0000002f014000000710d1fffe0722a2ff0100";
        assert!(decode_image_rgb8(&decode_hex_fixture(ANIMATED)).unwrap_err().contains("animated"));
        let input = decode_hex_fixture(LOSSLESS);
        assert!(decode_image_rgb8(&input[..24]).is_err());
        let mut over_limit = input;
        over_limit[21..25].copy_from_slice(&0x0fff_ffff_u32.to_le_bytes());
        assert!(decode_image_rgb8(&over_limit).unwrap_err().contains("dimensions out of bounds"));
    }

    fn make_webp_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if (payload.len() & 1) != 0 {
            out.push(0);
        }
        out
    }

    fn make_webp_container(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body_len: usize = 4 + chunks.iter().map(Vec::len).sum::<usize>();
        let mut out = Vec::with_capacity(8 + body_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body_len as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        for ch in chunks {
            out.extend_from_slice(ch);
        }
        out
    }

    fn make_vp8x_chunk(w: u32, h: u32) -> Vec<u8> {
        let w1 = w - 1;
        let h1 = h - 1;
        let payload = [
            0u8, 0, 0, 0,
            (w1 & 0xFF) as u8, ((w1 >> 8) & 0xFF) as u8, ((w1 >> 16) & 0xFF) as u8,
            (h1 & 0xFF) as u8, ((h1 >> 8) & 0xFF) as u8, ((h1 >> 16) & 0xFF) as u8,
        ];
        make_webp_chunk(b"VP8X", &payload)
    }

    fn make_vp8l_header_chunk(w: u32, h: u32) -> Vec<u8> {
        let bits = (w - 1) | ((h - 1) << 14);
        let b = bits.to_le_bytes();
        let payload = [0x2F, b[0], b[1], b[2], b[3]];
        make_webp_chunk(b"VP8L", &payload)
    }

    #[test]
    fn test_webp_rejects_vp8x_missing_frame_duplicate_and_dim_mismatch() {
        // 30-byte VP8X(4096x4096) with no VP8/VP8L bitstream must fail before allocating 48 MiB.
        let vp8x_only = make_webp_container(&[make_vp8x_chunk(4096, 4096)]);
        assert_eq!(vp8x_only.len(), 30);
        let err_missing = parse_static_webp_dims(&vp8x_only).unwrap_err();
        assert!(err_missing.contains("missing VP8/VP8L"), "unexpected error: {err_missing}");

        // Duplicate VP8X chunk must be rejected.
        let dup_vp8x = make_webp_container(&[
            make_vp8x_chunk(4, 4),
            make_vp8x_chunk(4, 4),
            make_vp8l_header_chunk(4, 4),
        ]);
        let err_dup = parse_static_webp_dims(&dup_vp8x).unwrap_err();
        assert!(err_dup.contains("duplicate WebP VP8X"), "unexpected error: {err_dup}");

        // Canvas vs bitstream dimension mismatch must be rejected.
        let mismatch = make_webp_container(&[
            make_vp8x_chunk(8, 8),
            make_vp8l_header_chunk(4, 4),
        ]);
        let err_mis = parse_static_webp_dims(&mismatch).unwrap_err();
        assert!(err_mis.contains("do not match"), "unexpected error: {err_mis}");

        // Matching VP8X + VP8L succeeds and returns exact RIFF total_len.
        let mut valid = make_webp_container(&[
            make_vp8x_chunk(4, 4),
            make_vp8l_header_chunk(4, 4),
        ]);
        let expected_len = valid.len();
        valid.extend_from_slice(&[0xAA, 0xBB, 0xCC]); // trailing bytes outside RIFF length
        assert_eq!(parse_static_webp_dims(&valid).unwrap(), (4, 4, expected_len));
    }

    #[test]
    fn test_jpeg_rejects_excessive_blocks_and_repeated_sos_and_idct_exact() {
        // 1. SOF0 4096x4096 nf=4 hv=0x44 -> 128 MiB coefficient blocks (> MAX_DECODED_BYTES).
        let big_blocks = vec![
            0xFF, 0xD8,
            0xFF, 0xC0, 0x00, 0x14, // len=20 (2 + 6 + 4*3)
            8, 0x10, 0x00, 0x10, 0x00, 4,
            1, 0x44, 0,
            2, 0x44, 0,
            3, 0x44, 0,
            4, 0x44, 0,
            0xFF, 0xD9,
        ];
        let err_blk = decode_image_rgb8(&big_blocks).unwrap_err();
        assert!(err_blk.contains("coefficient buffer exceeds"), "unexpected error: {err_blk}");

        // 2. Minimal 8x8 grayscale JPEG with MAX_JPEG_SOS_SCANS + 1 SOS segments.
        let mut many_sos = vec![0xFF, 0xD8];
        // DQT id=0 (8-bit, all 1s)
        many_sos.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        many_sos.extend(std::iter::repeat(1u8).take(64));
        // DHT DC0 & AC0: single 1-bit symbol '0' -> code 0
        many_sos.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]);
        many_sos.extend(std::iter::repeat(0u8).take(15));
        many_sos.push(0x00);
        many_sos.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]);
        many_sos.extend(std::iter::repeat(0u8).take(15));
        many_sos.push(0x00);
        // SOF0 8x8 nf=1 id=1 hv=0x11 qt=0
        many_sos.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 0x08, 0x00, 0x08, 1, 1, 0x11, 0]);
        for _ in 0..=MAX_JPEG_SOS_SCANS {
            many_sos.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0]);
        }
        many_sos.extend_from_slice(&[0xFF, 0xD9]);
        let err_sos = decode_image_rgb8(&many_sos).unwrap_err();
        assert!(err_sos.contains("exceeds maximum scan count"), "unexpected error: {err_sos}");

        // 3. Cached IDCT cosine table matches reference formula bit-for-bit.
        let mut block = [0i16; 64];
        let mut qt = [1u16; 64];
        for i in 0..64 {
            block[i] = ((i as i32 * 7 - 120) % 256) as i16;
            qt[i] = ((i % 8) + 1) as u16;
        }
        let mut got = [0u8; 64];
        idct_8x8(&block, &qt, &mut got);

        let mut c_ref = [[0.0f32; 8]; 8];
        for u in 0..8 {
            let cu = if u == 0 { 0.70710678f32 } else { 1.0f32 };
            for x in 0..8 {
                c_ref[u][x] = cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
            }
        }
        let mut tmp = [0.0f32; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut s = 0.0f32;
                for u in 0..8 {
                    s += (block[y * 8 + u] as f32) * (qt[y * 8 + u] as f32) * c_ref[u][x];
                }
                tmp[y * 8 + x] = s * 0.5;
            }
        }
        let mut want = [0u8; 64];
        for x in 0..8 {
            for y in 0..8 {
                let mut s = 0.0f32;
                for v in 0..8 {
                    s += tmp[v * 8 + x] * c_ref[v][y];
                }
                want[y * 8 + x] = (s * 0.5 + 128.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        assert_eq!(got, want);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_native_static_webp_decode_lossy_lossless_rgba() {
        const LOSSY: &str = "524946463e000000574542505650382032000000d001009d012a0200020000800825a00274ba01f80003b000fefcb84bffa9c7e4e3f271fdc97ffd8027d8027d8027fd7c3000";
        const LOSSLESS: &str = "5249464640000000574542505650384c340000002f014000001f201440fc4f2c61e494089980c5904042fd4f0dd40420c0c6ac3c5239cd7f94b4c5e71dd4b46dc0e237e988e87f1c";
        const RGBA: &str = "5249464648000000574542505650384c3b0000002f014000101f201440fc4f2c61e494089980c5904042fd4f0dd40420c0c6ac3c52390904883c4b0ecc8a88126de3e37da869db80c56fd211d1ff3800";
        let lossy_res = decode_image_rgb8(&decode_hex_fixture(LOSSY));
        if let Err(ref e) = lossy_res {
            if e.contains("requires system libwebp") {
                return; // Gracefully skip pixel assertions only on stripped containers lacking libwebp
            }
        }
        let (w, h, rgb) = lossy_res.expect("lossy webp decode");
        assert_eq!((w, h, rgb.len()), (2, 2, 12));
        for px in rgb.chunks_exact(3) {
            for (v, want) in px.iter().zip([20u8, 120, 50]) {
                assert!(v.abs_diff(want) <= 8, "unexpected lossy pixel {px:?}");
            }
        }
        let expected = [20u8, 120, 50, 100, 1, 2, 3, 200, 4, 5, 6, 150];
        for hex in [LOSSLESS, RGBA] {
            let (w, h, rgb) = decode_image_rgb8(&decode_hex_fixture(hex)).expect("lossless/rgba webp decode");
            assert_eq!((w, h), (2, 2));
            assert_eq!(rgb, expected);
        }
    }

    #[test]
    fn test_jpeg_progressive_ac_refinement_no_i16_overflow_and_invalid_ac_cat() {
        let mut prog = vec![0xFF, 0xD8];
        prog.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        prog.extend(std::iter::repeat(1u8).take(64));
        prog.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]);
        prog.extend(std::iter::repeat(0u8).take(15));
        prog.push(0x00);
        prog.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x15, 0x10, 1, 1]);
        prog.extend(std::iter::repeat(0u8).take(14));
        prog.extend_from_slice(&[0x02, 0x00]);
        prog.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0x00, 0x08, 0x00, 0x08, 1, 1, 0x11, 0]);
        prog.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 0, 0x00, 0x00]);
        prog.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 1, 1, 0x0D, 0x60]);
        prog.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 1, 1, 0x1D, 0xA0]);
        prog.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_image_rgb8(&prog).is_ok(), "progressive AC refinement must not panic on i16 overflow");

        let mut bad_ac = vec![0xFF, 0xD8];
        bad_ac.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        bad_ac.extend(std::iter::repeat(1u8).take(64));
        bad_ac.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]);
        bad_ac.extend(std::iter::repeat(0u8).take(15));
        bad_ac.push(0x00);
        bad_ac.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]);
        bad_ac.extend(std::iter::repeat(0u8).take(15));
        bad_ac.push(0x0F);
        bad_ac.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 0x08, 0x00, 0x08, 1, 1, 0x11, 0]);
        bad_ac.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0x00, 0x00, 0x00]);
        bad_ac.extend_from_slice(&[0xFF, 0xD9]);
        let err = decode_image_rgb8(&bad_ac).unwrap_err();
        assert!(err.contains("invalid JPEG AC category"), "unexpected error: {err}");
    }

    #[test]
    fn test_png_alpha_compositing_over_white() {
        // Helper to build a minimal stored-zlib PNG without external crates.
        fn make_uncompressed_png(w: u32, h: u32, color_type: u8, extra_chunks: &[(&[u8; 4], &[u8])], scanlines: &[u8]) -> Vec<u8> {
            fn crc32(data: &[u8]) -> u32 {
                let mut c = 0xFFFF_FFFFu32;
                for &b in data {
                    c ^= b as u32;
                    for _ in 0..8 {
                        c = if (c & 1) != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                    }
                }
                !c
            }
            fn adler32(data: &[u8]) -> u32 {
                let (mut s1, mut s2) = (1u32, 0u32);
                for &b in data {
                    s1 = (s1 + b as u32) % 65521;
                    s2 = (s2 + s1) % 65521;
                }
                (s2 << 16) | s1
            }
            fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
                out.extend_from_slice(&(data.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(tag);
                out.extend_from_slice(data);
                let crc = crc32(&out[start..]);
                out.extend_from_slice(&crc.to_be_bytes());
            }
            let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&w.to_be_bytes());
            ihdr.extend_from_slice(&h.to_be_bytes());
            ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
            push_chunk(&mut png, b"IHDR", &ihdr);
            for (tag, data) in extra_chunks {
                push_chunk(&mut png, tag, data);
            }
            let mut z = vec![0x78, 0x01, 0x01];
            let len = scanlines.len() as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(scanlines);
            z.extend_from_slice(&adler32(scanlines).to_be_bytes());
            push_chunk(&mut png, b"IDAT", &z);
            push_chunk(&mut png, b"IEND", &[]);
            png
        }

        // 1. RGBA (color_type=6): opaque yellow, transparent black, semi-transparent black.
        let rgba_row = [
            0u8,
            240, 210, 20, 255, // opaque yellow -> exact [240, 210, 20]
            0, 0, 0, 0,        // transparent black -> white [255, 255, 255]
            0, 0, 0, 128,      // 50% black on white -> [127, 127, 127]
        ];
        let png_rgba = make_uncompressed_png(3, 1, 6, &[], &rgba_row);
        let (w, h, rgb) = decode_image_rgb8(&png_rgba).expect("rgba png");
        assert_eq!((w, h), (3, 1));
        assert_eq!(rgb, vec![240, 210, 20, 255, 255, 255, 127, 127, 127]);

        // 2. Grayscale+Alpha (color_type=4): transparent black + opaque dark gray.
        let ga_row = [0u8, 0, 0, 40, 255];
        let png_ga = make_uncompressed_png(2, 1, 4, &[], &ga_row);
        let (w, h, rgb) = decode_image_rgb8(&png_ga).expect("gray+alpha png");
        assert_eq!((w, h), (2, 1));
        assert_eq!(rgb, vec![255, 255, 255, 40, 40, 40]);

        // 3. Indexed palette (color_type=3) + tRNS transparency chunk.
        let plte = [0u8, 0, 0, 10, 20, 30];
        let trns = [0u8, 255];
        let idx_row = [0u8, 0, 1];
        let png_idx = make_uncompressed_png(2, 1, 3, &[(b"PLTE", &plte), (b"tRNS", &trns)], &idx_row);
        let (w, h, rgb) = decode_image_rgb8(&png_idx).expect("indexed+tRNS png");
        assert_eq!((w, h), (2, 1));
        assert_eq!(rgb, vec![255, 255, 255, 10, 20, 30]);

        // 4. Truecolor RGB (color_type=2) + tRNS colour-key: transparent red,
        //    opaque green, then opaque blue. Keys are 16-bit big-endian samples, so
        //    a decoded 8-bit red (255,0,0) must be encoded as 0x00FF,0x0000,0x0000.
        let trns_rgb_key = [0u8, 255, 0, 0, 0, 0];
        let rgb_trns_row = [
            0u8,
            255, 0, 0, // keyed red -> white
            0, 128, 0, // opaque green -> exact
            1, 2, 3,   // opaque blue-ish -> exact
        ];
        let png_rgb_trns = make_uncompressed_png(3, 1, 2, &[(b"tRNS", &trns_rgb_key)], &rgb_trns_row);
        let (w, h, rgb) = decode_image_rgb8(&png_rgb_trns).expect("rgb+tRNS png");
        assert_eq!((w, h), (3, 1));
        assert_eq!(rgb, vec![255, 255, 255, 0, 128, 0, 1, 2, 3]);

        // 5. Grayscale (color_type=0) + tRNS colour-key: transparent black,
        //    opaque dark gray, opaque white.
        let trns_gray_key = [0u8, 0];
        let gray_trns_row = [0u8, 0, 40, 255];
        let png_gray_trns = make_uncompressed_png(3, 1, 0, &[(b"tRNS", &trns_gray_key)], &gray_trns_row);
        let (w, h, rgb) = decode_image_rgb8(&png_gray_trns).expect("gray+tRNS png");
        assert_eq!((w, h), (3, 1));
        assert_eq!(rgb, vec![255, 255, 255, 40, 40, 40, 255, 255, 255]);
    }
}
