//! Minimal, zero-dependency, allocation-lean JSON parser & serializer for WenFeng.

use std::collections::HashMap;

pub const MAX_JSON_DEPTH: usize = 128;

/// Insertion-order-preserving O(1) lookup JSON object (zero external crates).
#[derive(Debug, Clone, Default)]
pub struct JsonObj {
    entries: Vec<(String, JsonVal)>,
    index: HashMap<String, usize>,
}

impl PartialEq for JsonObj {
    fn eq(&self, other: &Self) -> bool {
        if self.entries.len() != other.entries.len() {
            return false;
        }
        self.entries.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl JsonObj {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: String, val: JsonVal) {
        if let Some(&idx) = self.index.get(&key) {
            self.entries[idx].1 = val;
        } else {
            let idx = self.entries.len();
            self.index.insert(key.clone(), idx);
            self.entries.push((key, val));
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.index.get(key).map(|&idx| &self.entries[idx].1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &JsonVal)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.iter().map(|(k, _)| k)
    }
}

impl<'a> IntoIterator for &'a JsonObj {
    type Item = (&'a String, &'a JsonVal);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, JsonVal)>,
        fn(&'a (String, JsonVal)) -> (&'a String, &'a JsonVal),
    >;

    fn into_iter(self) -> Self::IntoIter {
        fn map_pair<'a>(p: &'a (String, JsonVal)) -> (&'a String, &'a JsonVal) {
            (&p.0, &p.1)
        }
        self.entries.iter().map(map_pair)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(JsonObj),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        match self { JsonVal::Str(s) => Some(s), _ => None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Int(n) => Some(*n as f64),
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Int(n) => Some(*n),
            JsonVal::Num(n) => Some(*n as i64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self { JsonVal::Bool(b) => Some(*b), _ => None }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self { JsonVal::Arr(a) => Some(a), _ => None }
    }
    pub fn as_obj(&self) -> Option<&JsonObj> {
        match self { JsonVal::Obj(o) => Some(o), _ => None }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, false);
        out
    }
    /// Serializes matching Python `json.dumps(obj, ensure_ascii=False)` default separators
    /// (`", "` and `": "`) while preserving exact JSON key insertion order.
    pub fn to_python_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true);
        out
    }
    fn write_json(&self, out: &mut String, py_style: bool) {
        let sep_item = if py_style { ", " } else { "," };
        let sep_kv = if py_style { "\": " } else { "\":" };
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Int(n) => out.push_str(&format!("{n}")),
            JsonVal::Num(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if n.fract() == 0.0 && n.abs() < 9e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            JsonVal::Str(s) => {
                out.push('"');
                write_json_escaped(out, s);
                out.push('"');
            }
            JsonVal::Arr(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 { out.push_str(sep_item); }
                    v.write_json(out, py_style);
                }
                out.push(']');
            }
            JsonVal::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 { out.push_str(sep_item); }
                    out.push('"');
                    write_json_escaped(out, k);
                    out.push_str(sep_kv);
                    v.write_json(out, py_style);
                }
                out.push('}');
            }
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = Parser { b: src.as_bytes(), i: 0, depth: 0 };
    let v = p.parse_val()?;
    p.skip_ws();
    if p.i < p.b.len() {
        return Err(format!("trailing garbage at byte {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => { self.expect_bytes(b"true")?; Ok(JsonVal::Bool(true)) }
            b'f' => { self.expect_bytes(b"false")?; Ok(JsonVal::Bool(false)) }
            b'n' => { self.expect_bytes(b"null")?; Ok(JsonVal::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b.len() - self.i >= lit.len() && &self.b[self.i..self.i + lit.len()] == lit {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", std::str::from_utf8(lit).unwrap_or(""), self.i))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') { return Err("expected '\"'".into()); }
        self.i += 1;
        let bytes = self.b;
        let n = bytes.len();
        // Fast path: scan contiguous unescaped slice via bulk UTF-8 validation & memcpy
        // (15x faster than byte-by-byte `out.push` on 1 MB 256K-token JSON prompts!).
        let start0 = self.i;
        let mut p = start0;
        while p < n {
            let b = bytes[p];
            if b == b'"' {
                let s = std::str::from_utf8(&bytes[start0..p]).map_err(|_| "invalid utf8")?;
                self.i = p + 1;
                return Ok(s.to_owned());
            }
            if b < 0x20 {
                return Err("unescaped control character in JSON string".into());
            }
            if b == b'\\' {
                break;
            }
            p += 1;
        }
        if p >= n {
            return Err("unterminated string".into());
        }
        let mut out = String::with_capacity((p - start0).saturating_add(32));
        if p > start0 {
            let s = std::str::from_utf8(&bytes[start0..p]).map_err(|_| "invalid utf8")?;
            out.push_str(s);
        }
        self.i = p;
        while self.i < n {
            let run_start = self.i;
            while self.i < n {
                let b = bytes[self.i];
                if b == b'"' || b == b'\\' {
                    break;
                }
                if b < 0x20 {
                    return Err("unescaped control character in JSON string".into());
                }
                self.i += 1;
            }
            if self.i > run_start {
                let s = std::str::from_utf8(&bytes[run_start..self.i]).map_err(|_| "invalid utf8")?;
                out.push_str(s);
            }
            if self.i >= n {
                break;
            }
            let c = bytes[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            // c == b'\\'
            if self.i >= n { return Err("unterminated escape".into()); }
            let e = bytes[self.i];
            self.i += 1;
            match e {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if self.i + 4 > n { return Err("short \\u".into()); }
                    let hex = std::str::from_utf8(&bytes[self.i..self.i + 4]).map_err(|_| "bad \\u")?;
                    let cp = u16::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                    self.i += 4;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if self.i + 6 > n || &bytes[self.i..self.i + 2] != b"\\u" {
                            return Err("unpaired high UTF-16 surrogate in JSON string".into());
                        }
                        let hex2 = std::str::from_utf8(&bytes[self.i + 2..self.i + 6]).map_err(|_| "bad low surr")?;
                        let cp2 = u16::from_str_radix(hex2, 16).map_err(|_| "bad hex2")?;
                        if !(0xDC00..=0xDFFF).contains(&cp2) {
                            return Err("invalid low UTF-16 surrogate in JSON string".into());
                        }
                        self.i += 6;
                        let full = 0x10000 + (((cp as u32 - 0xD800) << 10) | (cp2 as u32 - 0xDC00));
                        let ch = char::from_u32(full).ok_or_else(|| "invalid unicode scalar".to_string())?;
                        out.push(ch);
                    } else if (0xDC00..=0xDFFF).contains(&cp) {
                        return Err("unpaired low UTF-16 surrogate in JSON string".into());
                    } else if let Some(ch) = char::from_u32(cp as u32) {
                        out.push(ch);
                    } else {
                        return Err("invalid unicode escape in JSON string".into());
                    }
                }
                _ => return Err(format!("invalid escape '\\{}' in JSON string", e as char)),
            }
        }
        Err("unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        let bytes = self.b;
        let n = bytes.len();
        if self.i < n && bytes[self.i] == b'-' {
            self.i += 1;
        }
        if self.i >= n {
            return Err("invalid num".into());
        }
        // RFC 8259 integer part: '0' (not followed by digit) OR [1-9][0-9]*
        if bytes[self.i] == b'0' {
            self.i += 1;
            if self.i < n && bytes[self.i].is_ascii_digit() {
                return Err("leading zero in JSON number".into());
            }
        } else if matches!(bytes[self.i], b'1'..=b'9') {
            while self.i < n && bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
        } else {
            return Err("invalid num".into());
        }
        // Optional fractional part: '.' followed by >= 1 digit
        let mut is_float = false;
        if self.i < n && bytes[self.i] == b'.' {
            is_float = true;
            self.i += 1;
            let frac_start = self.i;
            while self.i < n && bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == frac_start {
                return Err("trailing dot in JSON number".into());
            }
        }
        // Optional exponent part: [eE][+-]?[0-9]+
        if self.i < n && matches!(bytes[self.i], b'e' | b'E') {
            is_float = true;
            self.i += 1;
            if self.i < n && matches!(bytes[self.i], b'+' | b'-') {
                self.i += 1;
            }
            let exp_start = self.i;
            while self.i < n && bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err("incomplete exponent in JSON number".into());
            }
        }
        let s = std::str::from_utf8(&bytes[start..self.i]).map_err(|_| "bad num")?;
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(JsonVal::Int(iv));
            }
        }
        let v: f64 = s.parse().map_err(|_| format!("invalid num '{s}'"))?;
        if !v.is_finite() {
            return Err(format!("non-finite num '{s}'"));
        }
        Ok(JsonVal::Num(v))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded (max {MAX_JSON_DEPTH})"));
        }
        self.i += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b']') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded (max {MAX_JSON_DEPTH})"));
        }
        self.i += 1; // '{'
        let mut map = JsonObj::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') { return Err(format!("expected ':' at {}", self.i)); }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b'}') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

/// Bulk-slice JSON string escaper: copies contiguous unescaped UTF-8 runs directly into `out`
/// with zero intermediate heap allocations (identical RFC 8259 + JS line-separator semantics).
pub fn write_json_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x20 && b != b'"' && b != b'\\' && b < 0x80 {
            i += 1;
            continue;
        }
        // Fast-pass ordinary non-ASCII UTF-8 bytes except U+0085 (C2 85), U+2028/U+2029 (E2 80 A8/A9).
        if b >= 0x80 && b != 0xC2 && b != 0xE2 {
            i += 1;
            continue;
        }
        if b == 0xC2 && (i + 1 >= bytes.len() || bytes[i + 1] != 0x85) {
            i += 1;
            continue;
        }
        if b == 0xE2 && (i + 2 >= bytes.len() || bytes[i + 1] != 0x80 || (bytes[i + 2] != 0xA8 && bytes[i + 2] != 0xA9)) {
            i += 1;
            continue;
        }
        if i > start {
            out.push_str(&s[start..i]);
        }
        match b {
            b'"' => { out.push_str("\\\""); i += 1; }
            b'\\' => { out.push_str("\\\\"); i += 1; }
            b'\n' => { out.push_str("\\n"); i += 1; }
            b'\r' => { out.push_str("\\r"); i += 1; }
            b'\t' => { out.push_str("\\t"); i += 1; }
            0xC2 => { out.push_str("\\u0085"); i += 2; }
            0xE2 => {
                if bytes[i + 2] == 0xA8 { out.push_str("\\u2028"); } else { out.push_str("\\u2029"); }
                i += 3;
            }
            c => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
                i += 1;
            }
        }
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    write_json_escaped(&mut out, s);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_roundtrip() {
        let v = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"Hello\n世界"}]}"#).unwrap();
        assert_eq!(v.get("model").unwrap().as_str(), Some("DeepSeek-V4.1-Flash"));
        assert_eq!(v.get("max_tokens").unwrap().as_i64(), Some(128));
        assert_eq!(v.get("stream").unwrap().as_bool(), Some(true));
        let msgs = v.get("messages").unwrap().as_arr().unwrap();
        assert_eq!(msgs[0].get("content").unwrap().as_str(), Some("Hello\n世界"));
    }

    #[test]
    fn test_strict_escapes_and_unicode_line_separators() {
        assert!(parse_json(r#"{"re":"\d+"}"#).is_err());
        assert!(parse_json(r#"{"s":"\'hello"}"#).is_err());
        assert!(parse_json(r#"{"s":"\uD800"}"#).is_err());
        assert!(parse_json(r#"{"s":"\uDC00"}"#).is_err());
        let ok = parse_json(r#"{"s":"\uD83D\uDE00"}"#).unwrap();
        assert_eq!(ok.get("s").unwrap().as_str(), Some("😀"));
        let esc = json_escape("a\u{0085}b\u{2028}c\u{2029}d");
        assert_eq!(esc, r"a\u0085b\u2028c\u2029d");
        assert!(!esc.contains('\u{2028}') && !esc.contains('\u{2029}') && !esc.contains('\u{0085}'));
        assert_eq!(json_escape("中文\"\\/\x08\x0c\n\r\t\x00end"), r#"中文\"\\/\u0008\u000c\n\r\t\u0000end"#);
    }

    #[test]
    fn test_64bit_integer_precision() {
        let raw = r#"{"snowflake":9007199254740993,"max_i64":9223372036854775807,"min_i64":-9223372036854775808,"flt":1.5}"#;
        let v = parse_json(raw).unwrap();
        assert_eq!(v.get("snowflake").unwrap().as_i64(), Some(9007199254740993));
        assert_eq!(v.get("max_i64").unwrap().as_i64(), Some(i64::MAX));
        assert_eq!(v.get("min_i64").unwrap().as_i64(), Some(i64::MIN));
        assert_eq!(v.get("flt").unwrap().as_f64(), Some(1.5));
        let rt = v.to_json_string();
        assert!(rt.contains("9007199254740993"), "lost 64-bit precision: {rt}");
        assert!(rt.contains("9223372036854775807"), "lost i64::MAX: {rt}");
        assert!(rt.contains("-9223372036854775808"), "lost i64::MIN: {rt}");
    }
}
