//! `wenfeng swarm`: Zero-dependency terminal client for WenFeng's engine-native `/swarm` command.
//!
//! Usage:
//!   wenfeng swarm [--url http://127.0.0.1:8199] [--model DeepSeek-V4.1-Flash]
//!                 [--roles architect,security,perf] [--n 3] [--max-tokens 2048]
//!                 [--file context.txt] [--api-key <key>] "<task>"

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SwarmCliArgs {
    pub url: String,
    pub model: String,
    pub roles: Option<String>,
    pub n: Option<usize>,
    pub max_tokens: u32,
    pub api_key: Option<String>,
    pub context_file: Option<String>,
    pub task: String,
}

pub(crate) fn parse_swarm_cli_args(args: &[String]) -> Result<Option<SwarmCliArgs>, String> {
    let mut url = std::env::var("WENFENG_URL").unwrap_or_else(|_| "http://127.0.0.1:8199".to_string());
    let mut model =
        std::env::var("WENFENG_MODEL").unwrap_or_else(|_| "DeepSeek-V4.1-Flash".to_string());
    let mut roles: Option<String> = None;
    let mut n: Option<usize> = None;
    let mut max_tokens: u32 = 2048;
    let mut api_key = std::env::var("WENFENG_API_KEY").ok();
    let mut context_file: Option<String> = None;
    let mut task_parts: Vec<String> = Vec::new();

    let mut i = 1usize; // args[0] is "swarm"
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(None),
            "--url" if i + 1 < args.len() => {
                url = args[i + 1].clone();
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model = args[i + 1].clone();
                i += 2;
            }
            "--roles" if i + 1 < args.len() => {
                roles = Some(args[i + 1].clone());
                i += 2;
            }
            "-n" | "--n" if i + 1 < args.len() => {
                let k = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --n '{}' (expected integer in 2..=6)", args[i + 1]))?;
                if !(2..=6).contains(&k) {
                    return Err(format!("invalid --n '{k}' (must be between 2 and 6)"));
                }
                n = Some(k);
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1]
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-tokens '{}'", args[i + 1]))?
                    .clamp(64, 32_768);
                i += 2;
            }
            "--api-key" if i + 1 < args.len() => {
                api_key = Some(args[i + 1].clone());
                i += 2;
            }
            "--file" | "-f" if i + 1 < args.len() => {
                context_file = Some(args[i + 1].clone());
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown or incomplete option '{other}' (run 'wenfeng swarm --help')"));
            }
            pos => {
                task_parts.push(pos.to_string());
                i += 1;
            }
        }
    }

    let task = task_parts.join(" ").trim().to_string();
    if task.is_empty() {
        return Err("missing task prompt (run 'wenfeng swarm --help')".into());
    }

    Ok(Some(SwarmCliArgs {
        url,
        model,
        roles,
        n,
        max_tokens,
        api_key,
        context_file,
        task,
    }))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Parses an `http://host[:port][base_path]` URL into `(host_header, tcp_addr, base_path)`.
pub(crate) fn parse_http_url(url: &str) -> Result<(String, String, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported by the zero-dep CLI (got '{url}')"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/').to_string()),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        return Err(format!("empty host in URL '{url}'"));
    }
    let addr = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok((authority.to_string(), addr, path))
}

/// Minimal zero-dependency JSON string field extractor for SSE `delta` payloads.
pub(crate) fn extract_json_str_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = json.find(&needle)? + needle.len();
    let bytes = json.as_bytes();
    let mut i = start;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some(out);
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let ch = json[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

/// Decodes HTTP/1.1 chunked transfer-encoding into complete UTF-8 lines.
/// Buffers raw bytes across chunk boundaries so multi-byte UTF-8 sequences split across chunks
/// are never corrupted, and returns an error on premature EOF or invalid chunk framing.
fn read_chunked_body_lines<R: BufRead, F: FnMut(&str)>(
    reader: &mut R,
    mut on_line: F,
) -> std::io::Result<()> {
    let mut line_buf = String::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut saw_zero_chunk = false;
    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        let size_str = line_buf.trim().split(';').next().unwrap_or("").trim();
        if size_str.is_empty() {
            continue;
        }
        let chunk_len = usize::from_str_radix(size_str, 16).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("malformed chunk size '{size_str}'"),
            )
        })?;
        if chunk_len == 0 {
            saw_zero_chunk = true;
            break;
        }
        let mut data = vec![0u8; chunk_len];
        reader.read_exact(&mut data)?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        pending.extend_from_slice(&data);
        while let Some(nl) = pending.iter().position(|&b| b == b'\n') {
            let mut slice = &pending[..nl];
            if slice.ends_with(b"\r") {
                slice = &slice[..slice.len() - 1];
            }
            let line = String::from_utf8_lossy(slice).into_owned();
            pending.drain(..=nl);
            on_line(&line);
        }
    }
    if !pending.is_empty() {
        let mut slice = pending.as_slice();
        if slice.ends_with(b"\r") {
            slice = &slice[..slice.len() - 1];
        }
        on_line(&String::from_utf8_lossy(slice));
    }
    if !saw_zero_chunk {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "chunked HTTP stream ended before terminating 0-size chunk",
        ));
    }
    Ok(())
}

pub(crate) fn cmd_swarm(args: &[String]) -> ExitCode {
    let parsed = match parse_swarm_cli_args(args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            println!("Usage: wenfeng swarm [--url http://127.0.0.1:8199] [--model DeepSeek-V4.1-Flash] [--roles architect,security,perf] [--n 3] [--max-tokens 2048] [--file <context_file>] [--api-key <key>] \"<task>\"");
            println!("Invokes WenFeng's engine-native `/swarm` command with 1x CoW shared KV + parallel specialist workers + Critical Coordinator synthesis.");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("[WenFeng Swarm] ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };

    let (host_hdr, addr, base_path) = match parse_http_url(&parsed.url) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[WenFeng Swarm] ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut slash_prompt = String::from("/swarm");
    if let Some(ref roles) = parsed.roles {
        slash_prompt.push_str(" --roles=");
        slash_prompt.push_str(roles);
    }
    if let Some(k) = parsed.n {
        slash_prompt.push_str(&format!(" --n={k}"));
    }
    slash_prompt.push(' ');
    slash_prompt.push_str(&parsed.task);

    let mut msgs_json = String::new();
    if let Some(ref path) = parsed.context_file {
        let ctx = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[WenFeng Swarm] ERROR reading --file '{path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        msgs_json.push_str(&format!(
            "{{\"role\":\"system\",\"content\":\"Shared Context ({}):\\n{}\"}},",
            json_escape(path),
            json_escape(&ctx)
        ));
    }
    msgs_json.push_str(&format!(
        "{{\"role\":\"user\",\"content\":\"{}\"}}",
        json_escape(&slash_prompt)
    ));

    let body = format!(
        "{{\"model\":\"{}\",\"stream\":true,\"temperature\":0,\"max_tokens\":{},\"messages\":[{}]}}",
        json_escape(&parsed.model),
        parsed.max_tokens,
        msgs_json
    );
    let path = if base_path.ends_with("/v1") {
        format!("{base_path}/chat/completions")
    } else {
        format!("{base_path}/v1/chat/completions")
    };

    let mut stream = match TcpStream::connect(&addr) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[WenFeng Swarm] ERROR connecting to {addr}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let auth_hdr = parsed
        .api_key
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    if let Err(e) = stream.write_all(req.as_bytes()) {
        eprintln!("[WenFeng Swarm] ERROR writing HTTP request: {e}");
        return ExitCode::FAILURE;
    }

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).is_err() {
        eprintln!("[WenFeng Swarm] ERROR reading HTTP response");
        return ExitCode::FAILURE;
    }
    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if h.to_ascii_lowercase().contains("transfer-encoding:")
            && h.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
    }
    if !status_line.contains(" 200 ") {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        eprintln!("[WenFeng Swarm] HTTP error: {} | {}", status_line.trim(), err_body.trim());
        return ExitCode::FAILURE;
    }

    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let sse_error: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    let saw_done = std::cell::Cell::new(false);
    let handle_sse_line = |line: &str| {
        if let Some(err_msg) = parse_sse_error_event(line) {
            let mut e = stderr.lock();
            let _ = writeln!(e, "[WenFeng Swarm] server error: {err_msg}");
            let _ = e.flush();
            *sse_error.borrow_mut() = Some(err_msg);
            return;
        }
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let d = data.trim();
        if d.is_empty() {
            return;
        }
        if d == "[DONE]" {
            saw_done.set(true);
            return;
        }
        if let Some(rc) = extract_json_str_field(d, "reasoning_content") {
            let mut e = stderr.lock();
            let _ = write!(e, "{rc}");
            let _ = e.flush();
        }
        if let Some(c) = extract_json_str_field(d, "content") {
            let mut o = stdout.lock();
            let _ = write!(o, "{c}");
            let _ = o.flush();
        }
    };

    if is_chunked {
        if let Err(e) = read_chunked_body_lines(&mut reader, handle_sse_line) {
            eprintln!("\n[WenFeng Swarm] stream error: {e}");
            return ExitCode::FAILURE;
        }
    } else {
        let mut line = String::new();
        loop {
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    handle_sse_line(line.trim_end_matches(['\r', '\n']));
                    line.clear();
                }
                Err(e) => {
                    eprintln!("\n[WenFeng Swarm] stream read error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    if sse_error.borrow().is_some() {
        return ExitCode::FAILURE;
    }
    if !saw_done.get() {
        eprintln!("\n[WenFeng Swarm] stream ended unexpectedly without [DONE]");
        return ExitCode::FAILURE;
    }
    let _ = writeln!(stdout.lock());
    ExitCode::SUCCESS
}

/// Detects a top-level `"error"` object in an SSE `data:` line and returns a readable message (`#68`).
fn parse_sse_error_event(line: &str) -> Option<String> {
    let data = line.strip_prefix("data:")?.trim();
    if data.is_empty() || data == "[DONE]" || !data.contains("\"error\"") {
        return None;
    }
    if let Some(msg) = extract_json_str_field(data, "message") {
        if let Some(code) = extract_json_str_field(data, "code") {
            return Some(format!("{code}: {msg}"));
        }
        return Some(msg);
    }
    if let Some(flat) = extract_json_str_field(data, "error") {
        return Some(flat);
    }
    Some(data.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_swarm_cli_args_and_sse_extract() {
        let argv: Vec<String> = [
            "swarm",
            "--url",
            "http://127.0.0.1:8199",
            "--roles",
            "security,perf",
            "--max-tokens",
            "1024",
            "Audit",
            "this",
            "service",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_swarm_cli_args(&argv).unwrap().unwrap();
        assert_eq!(parsed.url, "http://127.0.0.1:8199");
        assert_eq!(parsed.roles.as_deref(), Some("security,perf"));
        assert_eq!(parsed.max_tokens, 1024);
        assert_eq!(parsed.task, "Audit this service");

        let (h, a, p) = parse_http_url("http://127.0.0.1:8199/v1").unwrap();
        assert_eq!((h.as_str(), a.as_str(), p.as_str()), ("127.0.0.1:8199", "127.0.0.1:8199", "/v1"));

        let delta = r#"{"choices":[{"delta":{"reasoning_content":"[Swarm] ok\n","content":"Hello \"world\""}}]}"#;
        assert_eq!(extract_json_str_field(delta, "reasoning_content").as_deref(), Some("[Swarm] ok\n"));
        assert_eq!(extract_json_str_field(delta, "content").as_deref(), Some("Hello \"world\""));

        // #68: SSE error events must be detected and formatted cleanly for non-zero CLI exit
        assert!(parse_sse_error_event("data: [DONE]").is_none());
        assert!(parse_sse_error_event(&format!("data: {delta}")).is_none());
        let err_line = r#"data: {"error":{"message":"Simulated swarm dispatch failure","type":"server_error","code":"swarm_error"}}"#;
        assert_eq!(
            parse_sse_error_event(err_line).as_deref(),
            Some("swarm_error: Simulated swarm dispatch failure")
        );

        // Out-of-range --n must fail closed (2..=6)
        let bad_n: Vec<String> = ["swarm", "--n", "99", "task"].iter().map(|s| s.to_string()).collect();
        assert!(parse_swarm_cli_args(&bad_n).is_err());

        // Split multibyte UTF-8 across chunked HTTP boundaries must reassemble cleanly without U+FFFD
        let utf8_line = "data: {\"choices\":[{\"delta\":{\"content\":\"中文完美无损\"}}]}\n".as_bytes();
        let split_at = utf8_line.iter().position(|&b| b >= 0x80).unwrap() + 1;
        let p1 = &utf8_line[..split_at];
        let p2 = &utf8_line[split_at..];
        let mut wire = Vec::new();
        wire.extend_from_slice(format!("{:x}\r\n", p1.len()).as_bytes());
        wire.extend_from_slice(p1);
        wire.extend_from_slice(b"\r\n");
        wire.extend_from_slice(format!("{:x}\r\n", p2.len()).as_bytes());
        wire.extend_from_slice(p2);
        wire.extend_from_slice(b"\r\n0\r\n\r\n");
        let mut cursor = std::io::Cursor::new(wire);
        let mut lines = Vec::new();
        read_chunked_body_lines(&mut cursor, |l| lines.push(l.to_string())).unwrap();
        assert_eq!(lines.len(), 1);
        assert_eq!(extract_json_str_field(&lines[0], "content").as_deref(), Some("中文完美无损"));
    }
}
