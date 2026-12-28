//! `wenfeng`: Ultra-Lightweight Unified CLI for WenFeng TP4 (4x DGX Spark GB10 sm_121a).
//!
//! Subcommands:
//! wenfeng serve --cluster --model-dir <hf_safetensors_dir> [--bind 0.0.0.0:8199] [--mode lossless|turbo] [--rails hca0,hca1]
//! wenfeng worker --rank <1..3> --head-ip <ip> [--rails hca0,hca1]
//! wenfeng inspect <hf_safetensors_dir>
//! wenfeng plan-memory <hf_safetensors_dir>
//! wenfeng probe [gid|-1] | bench-ring4 ... | bench-engram <safetensors_file>

mod bench;
mod swarm_cmd;

use std::env;
use std::process::ExitCode;

const DEFAULT_MAX_CONCURRENCY: usize = 32;
const DEFAULT_MAX_KV_PAGES: usize = 131_072;
const MIN_MAX_CONCURRENCY: usize = 1;
const MAX_MAX_CONCURRENCY: usize = 256;
const MIN_KV_PAGES: usize = 512;
const MAX_KV_PAGES: usize = 524_288;

/// Resolved runtime settings shared by `serve` and `worker`.
///
/// Precedence is strict: explicit CLI flag > environment variable > built-in default.
/// Invalid values at a given tier warn on `stderr` and fall through to the next lower tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuntimeConfig {
    mode: wenfeng_model::resident::PrecisionMode,
    max_concurrency: usize,
    max_kv_pages: usize,
}

fn parse_precision_mode(raw: &str) -> Option<wenfeng_model::resident::PrecisionMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "lossless" => Some(wenfeng_model::resident::PrecisionMode::Lossless),
        "turbo" => Some(wenfeng_model::resident::PrecisionMode::Turbo),
        _ => None,
    }
}

fn parse_max_concurrency(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .map(|v| v.clamp(MIN_MAX_CONCURRENCY, MAX_MAX_CONCURRENCY))
}

fn parse_kv_pages(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .map(|v| v.clamp(MIN_KV_PAGES, MAX_KV_PAGES))
}

/// Picks the first parseable value in `cli > env > default` order, emitting a warning via
/// `on_warn` when an explicit CLI value fails to parse.
fn resolve_tier_with_warn<T>(
    flag_name: &str,
    cli: Option<&str>,
    env: Option<&str>,
    parse: impl Fn(&str) -> Option<T>,
    default: T,
    mut on_warn: impl FnMut(&str),
) -> T {
    if let Some(raw) = cli {
        if let Some(parsed) = parse(raw) {
            return parsed;
        }
        on_warn(&format!(
            "[WenFeng] WARN: invalid value '{raw}' for {flag_name}; falling back to env/default"
        ));
    }
    env.and_then(parse).unwrap_or(default)
}

fn resolve_tier<T>(
    flag_name: &str,
    cli: Option<&str>,
    env: Option<&str>,
    parse: impl Fn(&str) -> Option<T>,
    default: T,
) -> T {
    resolve_tier_with_warn(flag_name, cli, env, parse, default, |msg| eprintln!("{msg}"))
}

/// Pure resolution helper: explicit CLI flag > environment variable > default.
fn resolve_runtime_config(
    cli_mode: Option<&str>,
    cli_kv_pages: Option<&str>,
    cli_max_concurrency: Option<&str>,
    env_mode: Option<&str>,
    env_kv_pages: Option<&str>,
    env_max_concurrency: Option<&str>,
) -> RuntimeConfig {
    RuntimeConfig {
        mode: resolve_tier(
            "--mode",
            cli_mode,
            env_mode,
            parse_precision_mode,
            wenfeng_model::resident::PrecisionMode::Lossless,
        ),
        max_kv_pages: resolve_tier(
            "--kv-pages",
            cli_kv_pages,
            env_kv_pages,
            parse_kv_pages,
            DEFAULT_MAX_KV_PAGES,
        ),
        max_concurrency: resolve_tier(
            "--max-concurrency",
            cli_max_concurrency,
            env_max_concurrency,
            parse_max_concurrency,
            DEFAULT_MAX_CONCURRENCY,
        ),
    }
}

fn env_runtime_config(
    cli_mode: Option<&str>,
    cli_kv_pages: Option<&str>,
    cli_max_concurrency: Option<&str>,
) -> RuntimeConfig {
    let env_mode = env::var("WENFENG_MODE").ok();
    let env_kv_pages = env::var("WENFENG_KV_PAGES").ok();
    let env_max_concurrency = env::var("WENFENG_MAX_CONCURRENCY").ok();
    resolve_runtime_config(
        cli_mode,
        cli_kv_pages,
        cli_max_concurrency,
        env_mode.as_deref(),
        env_kv_pages.as_deref(),
        env_max_concurrency.as_deref(),
    )
}

/// Compute the safe GB10 graphics clock lock `(min_mhz, max_mhz)`.
/// Hard-caps at 2200 MHz by default (prevents GB10 >2200 MHz thermal/UMA OOM-crash);
/// returns `None` only when explicitly disabled via `max_raw == Some("0")`.
fn resolve_gb10_clock_lock(
    max_raw: Option<&str>,
    min_raw: Option<&str>,
    allow_oc_raw: Option<&str>,
) -> Option<(u32, u32)> {
    const SAFE_CAP_MHZ: u32 = 2200;
    let allow_oc = matches!(allow_oc_raw, Some("1") | Some("true") | Some("TRUE"));
    let req_max = match max_raw.map(str::trim) {
        Some("0") => return None,
        Some(s) if !s.is_empty() => s.parse::<u32>().unwrap_or(SAFE_CAP_MHZ),
        _ => SAFE_CAP_MHZ,
    };
    let max_mhz = if allow_oc {
        req_max.clamp(300, 2600)
    } else {
        req_max.clamp(300, SAFE_CAP_MHZ)
    };
    let min_mhz = min_raw
        .map(str::trim)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(max_mhz)
        .clamp(300, max_mhz);
    Some((min_mhz, max_mhz))
}

#[cfg(target_os = "linux")]
fn enforce_gb10_clock_cap(role: &str) {
    let max_env = env::var("WENFENG_GPU_MAX_CLK_MHZ").ok();
    let min_env = env::var("WENFENG_GPU_MIN_CLK_MHZ").ok();
    let oc_env = env::var("WENFENG_GPU_ALLOW_OVERCLOCK").ok();
    let Some((min_mhz, max_mhz)) = resolve_gb10_clock_lock(
        max_env.as_deref(),
        min_env.as_deref(),
        oc_env.as_deref(),
    ) else {
        eprintln!("[WenFeng ClockGuard {role}] disabled via WENFENG_GPU_MAX_CLK_MHZ=0");
        return;
    };
    let _ = std::process::Command::new("nvidia-smi")
        .env("LC_ALL", "C")
        .args(["-pm", "1"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    let range = format!("{min_mhz},{max_mhz}");
    match std::process::Command::new("nvidia-smi")
        .env("LC_ALL", "C")
        .args(["-lgc", &range])
        .output()
    {
        Ok(out) if out.status.success() => {
            let cap_note = if max_mhz > 2200 {
                "overclock allowed"
            } else {
                "safe cap <= 2200 MHz"
            };
            eprintln!(
                "[WenFeng ClockGuard {role}] locked GB10 graphics clock to {range} MHz ({cap_note})"
            );
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!(
                "[WenFeng ClockGuard {role}] WARN: nvidia-smi -lgc {range} failed ({}): {}",
                out.status,
                err.trim()
            );
        }
        Err(e) => {
            eprintln!("[WenFeng ClockGuard {role}] WARN: failed to invoke nvidia-smi: {e}");
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn enforce_gb10_clock_cap(_role: &str) {}

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn resolve_hca_pairs(
    rails_s: Option<&str>,
    next_s: &str,
    prev_s: &str,
) -> Result<((String, String), (String, String)), String> {
    if let Some(r) = rails_s {
        wenfeng_fabric::parse_rails_spec(r)
    } else {
        Ok((
            wenfeng_fabric::parse_hca_pair(next_s)?,
            wenfeng_fabric::parse_hca_pair(prev_s)?,
        ))
    }
}

fn cmd_inspect(hf_dir: &str) -> ExitCode {
    match wenfeng_pack::safetensors::SafetensorsIndex::open(hf_dir) {
        Ok(st) => {
            let total_bytes: u64 = st.tensors.values().map(|m| m.data_len).sum();
            let mut by_dtype: std::collections::BTreeMap<&str, (usize, u64)> = std::collections::BTreeMap::new();
            for m in st.tensors.values() {
                let e = by_dtype.entry(m.dtype.as_str()).or_insert((0, 0));
                e.0 += 1;
                e.1 += m.data_len;
            }
            println!("=== WenFeng Direct Hugging Face Safetensors Inspector ===");
            println!("Dir: {} | tensors={} | total={:.2} GiB", hf_dir, st.tensors.len(), gib(total_bytes));
            for (dt, (cnt, bytes)) in by_dtype {
                println!("  {:10}: {:6} tensors | {:7.2} GiB", dt, cnt, gib(bytes));
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("Failed to open HF safetensors dir '{hf_dir}': {e}"); ExitCode::FAILURE }
    }
}

fn cmd_plan_memory(hf_dir: &str) -> ExitCode {
    println!("=== WenFeng Resident Memory Planner (4x NVIDIA GB10 · 123 GiB Usable/Node) ===");
    let st = match wenfeng_pack::safetensors::SafetensorsIndex::open(hf_dir) {
        Ok(i) => i,
        Err(e) => { eprintln!("open HF safetensors dir: {e}"); return ExitCode::FAILURE; }
    };
    let usable_ram = 123u64 * 1024 * 1024 * 1024;
    for mode in [
        wenfeng_model::resident::PrecisionMode::Lossless,
        wenfeng_model::resident::PrecisionMode::Turbo,
    ] {
        let p = wenfeng_model::resident::ResidentMemoryPlan::from_safetensors(&st, mode, usable_ram);
        println!(
            "  Mode --{:<8}: raw_rank={:.2} GiB | weights={:.2} GiB + ws={:.2} GiB + floor={:.2} GiB => KV={:.2} GiB/node ({:.2}M toks / {} pages)",
            mode.label(), gib(p.raw_pack_bytes), gib(p.resident_weights_bytes),
            gib(p.runtime_workspace_bytes), gib(p.free_ram_floor_bytes), gib(p.kv_pool_budget_bytes),
            p.max_kv_tokens_cluster as f64 / 1_000_000.0, p.max_kv_pages_per_rank
        );
    }
    ExitCode::SUCCESS
}

fn cmd_probe(gid_index: i32) -> ExitCode {
    println!("=== WenFeng ConnectX-7 Lockless Thread-Domain Fabric Probe (gid={gid_index}) ===");
    let reps = wenfeng_fabric::probe_local_hcas(gid_index);
    if reps.is_empty() { eprintln!("No HCAs detected."); return ExitCode::FAILURE; }
    for r in &reps {
        let lat = if r.loopback_post_us >= 0.0 { format!("{:.2} us", r.loopback_post_us) } else { "n/a".into() };
        let deg = if r.active != 0 && r.link_speed_gbps < 100 { " [WARN: DEGRADED <100G!]" } else { "" };
        println!(
            "  {:14} | active={} | MTU={:4}B | link={:3}Gbps | lockless_TD={} | max_inline={:3}B | loopback={}{}",
            r.name(), r.active, r.mtu_bytes, r.link_speed_gbps, r.td_supported, r.max_inline_data, lat, deg
        );
    }
    if let Some(hint) = wenfeng_fabric::suggest_cli_topology(&reps) {
        println!("  Topology hint: {hint}");
    }
    #[cfg(target_os = "linux")]
    {
        // DGX Spark / GB10 Pitfall Self-Diagnostics (kernel 7.0.0-1019 4K, NVMe CSTS/state, GPU clock/temp, cpuidle)
        if let Ok(rel) = std::fs::read_to_string("/proc/sys/kernel/osrelease") {
            let rel = rel.trim();
            extern "C" { fn getpagesize() -> i32; }
            let ps = unsafe { getpagesize() };
            println!("  Host kernel    : {rel} (pagesize={ps}B)");
            if rel.starts_with("7.0.0-1019") && ps == 4096 {
                eprintln!("  [WARN] Kernel {rel} with 4 KiB pages is known to hit ibv_reg_mr_iova2 ENOMEM & TCP csum bugs — prefer 64k kernel or 6.17!");
            }
        }
        if let Ok(rd) = std::fs::read_dir("/sys/class/nvme") {
            for ent in rd.flatten() {
                let p = ent.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("nvme");
                let st = std::fs::read_to_string(p.join("state")).unwrap_or_default();
                let model = std::fs::read_to_string(p.join("model")).unwrap_or_default();
                let fw = std::fs::read_to_string(p.join("firmware_rev")).unwrap_or_default();
                let st_t = st.trim();
                let warn = if st_t != "live" { " [WARN: NOT LIVE!]" } else { "" };
                println!("  NVMe {name:6}    : state={st_t} model={} fw={}{warn}", model.trim(), fw.trim());
            }
        }
        let tele = wenfeng_serve::scheduler::probe_gpu_telemetry_once();
        if let (Some(t), Some(c)) = (tele.gpu_temp_c, tele.gpu_clock_mhz) {
            let clk_w = if c <= 900 { " [WARN: LOW/STUCK CLOCK <=900 MHz!]" } else { "" };
            let tmp_w = if t >= 83.0 { " [WARN: HIGH TEMP >=83C!]" } else { "" };
            println!("  GPU telemetry  : {} | temp={:.0}C{tmp_w} | clk={} MHz{clk_w}", tele.gpu_name, t, c);
        }
    }
    ExitCode::SUCCESS
}

#[derive(Debug, PartialEq, Eq)]
struct BenchRing4Args {
    rank: i32,
    head_ip: String,
    port: i32,
    gid: i32,
    next: (String, String),
    prev: (String, String),
}

fn parse_bench_ring4_args(args: &[String]) -> Result<BenchRing4Args, String> {
    let uses_flags = args.iter().skip(1).any(|a| a.starts_with("--"));
    if !uses_flags {
        if args.len() < 7 {
            return Err(
                "Usage: wenfeng bench-ring4 <rank> <head_ip> <port> <gid|-1> <next0,next1> <prev0,prev1>\n   or: wenfeng bench-ring4 --rank <0..3> --head-ip <ip> [--port 29699] [--gid -1] (--rails <hca0[,hca1]> | --next <n0,n1> --prev <p0,p1>)"
                    .to_string(),
            );
        }
        let rank = args[1].parse::<i32>().map_err(|_| format!("invalid rank '{}'", args[1]))?;
        let head_ip = args[2].clone();
        let port = args[3].parse::<i32>().unwrap_or(29699);
        let gid = args[4].parse::<i32>().unwrap_or(-1);
        let next = wenfeng_fabric::parse_hca_pair(&args[5])?;
        let prev = wenfeng_fabric::parse_hca_pair(&args[6])?;
        return Ok(BenchRing4Args { rank, head_ip, port, gid, next, prev });
    }

    let mut rank = 0i32;
    let mut head_ip = String::new();
    let mut port = 29699i32;
    let mut gid = -1i32;
    let mut rails_s: Option<String> = None;
    let mut next_s = "rocep1s0f1,roceP2p1s0f1".to_string();
    let mut prev_s = "rocep1s0f0,roceP2p1s0f0".to_string();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rank" if i + 1 < args.len() => {
                rank = args[i + 1].parse().map_err(|_| format!("invalid --rank '{}'", args[i + 1]))?;
                i += 2;
            }
            "--head-ip" if i + 1 < args.len() => { head_ip = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(29699); i += 2; }
            "--gid" if i + 1 < args.len() => { gid = args[i + 1].parse().unwrap_or(-1); i += 2; }
            "--rails" if i + 1 < args.len() => { rails_s = Some(args[i + 1].clone()); i += 2; }
            "--next" if i + 1 < args.len() => { next_s = args[i + 1].clone(); i += 2; }
            "--prev" if i + 1 < args.len() => { prev_s = args[i + 1].clone(); i += 2; }
            other => {
                return Err(format!(
                    "bench-ring4: unknown or incomplete argument '{other}'"
                ));
            }
        }
    }
    if head_ip.is_empty() {
        return Err("bench-ring4 requires --head-ip <ip>".to_string());
    }
    let (next, prev) = resolve_hca_pairs(rails_s.as_deref(), &next_s, &prev_s)?;
    Ok(BenchRing4Args { rank, head_ip, port, gid, next, prev })
}

fn cmd_bench_ring4(args: &[String]) -> ExitCode {
    let parsed = match parse_bench_ring4_args(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    let topo = wenfeng_fabric::detect_fabric_topology(
        (&parsed.next.0, &parsed.next.1),
        (&parsed.prev.0, &parsed.prev.1),
    );
    match wenfeng_fabric::run_ring4_bench(
        parsed.rank,
        &parsed.head_ip,
        parsed.port,
        parsed.gid,
        (&parsed.next.0, &parsed.next.1),
        (&parsed.prev.0, &parsed.prev.1),
    ) {
        Ok(r) => {
            println!(
                "[WenFeng Ring4] rank={} topo={} verified={} | AR10K_ring={:.2}us AR10K_bidir={:.2}us AR10K_inline={:.2}us | AR80K={:.2}us AR320K={:.2}us BCAST10K={:.2}us | AG16M_2rail={:.3}ms ({:.2}GB/s) AG16M_4qp={:.3}ms ({:.2}GB/s)",
                r.rank, topo.label(), r.verified,
                r.ar_10k_us, r.ar_10k_bidir_us, r.ar_10k_inline_us,
                r.ar_80k_us, r.ar_320k_us, r.bcast_10k_us,
                r.ag_16m_ms, r.ag_16m_gbps,
                r.ag_16m_bidir_ms, r.ag_16m_bidir_gbps
            );
            if r.verified == 1 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        Err(rc) => { eprintln!("[WenFeng Ring4] rank={} FAILED rc={rc}", parsed.rank); ExitCode::FAILURE }
    }
}

fn cmd_bench_engram(path: &str) -> ExitCode {
    match wenfeng_engram::bench_engram_uring(path) {
        Ok(r) => {
            println!(
                "[WenFeng Engram io_uring] pages={} | batch4={:.1}us | batch8={:.1}us | batch32={:.1}us ({:.1} KIOPS, {:.0} MB/s)",
                r.total_pages, r.batch4_us, r.batch8_us, r.batch32_us, r.batch32_kiops, r.batch32_mbps
            );
            ExitCode::SUCCESS
        }
        Err(rc) => { eprintln!("bench-engram failed rc={rc}"); ExitCode::FAILURE }
    }
}

fn cmd_serve(args: &[String]) -> ExitCode {
    let mut cfg = wenfeng_serve::scheduler::ServerConfig::default();
    let mut enable_cluster = false;
    let mut head_ip = "0.0.0.0".to_string();
    let mut port = 29799i32;
    let mut gid = -1i32; // -1 = auto-detect RoCEv2 IPv4 GID!
    let mut next_s = "rocep1s0f1,roceP2p1s0f1".to_string();
    let mut prev_s = "rocep1s0f0,roceP2p1s0f0".to_string();
    let mut rails_s: Option<String> = None;
    let mut cli_mode: Option<String> = None;
    let mut cli_max_concurrency: Option<String> = None;
    let mut cli_kv_pages: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { cfg.bind_addr = args[i + 1].clone(); i += 2; }
            "--model-dir" if i + 1 < args.len() => { cfg.model_dir = args[i + 1].clone(); i += 2; }
            "--mode" if i + 1 < args.len() => { cli_mode = Some(args[i + 1].clone()); i += 2; }
            "--max-concurrency" if i + 1 < args.len() => {
                cli_max_concurrency = Some(args[i + 1].clone());
                i += 2;
            }
            "--kv-pages" if i + 1 < args.len() => {
                cli_kv_pages = Some(args[i + 1].clone());
                i += 2;
            }
            "--cluster" => { enable_cluster = true; i += 1; }
            "--head-ip" if i + 1 < args.len() => { head_ip = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(29799); i += 2; }
            "--gid" if i + 1 < args.len() => { gid = args[i + 1].parse().unwrap_or(-1); i += 2; }
            "--rails" if i + 1 < args.len() => { rails_s = Some(args[i + 1].clone()); i += 2; }
            "--next" if i + 1 < args.len() => { next_s = args[i + 1].clone(); i += 2; }
            "--prev" if i + 1 < args.len() => { prev_s = args[i + 1].clone(); i += 2; }
            "--dry-verify" => { cfg.dry_verify = true; i += 1; }
            "-h" | "--help" => {
                println!("Usage: wenfeng serve --cluster --model-dir <hf_dir> [--bind 0.0.0.0:8199] [--head-ip <ip>] [--port 29799] [--gid -1] [--mode lossless|turbo] [--max-concurrency 32] [--kv-pages 131072] [--rails hca0,hca1] [--next hca0,hca1] [--prev hca0,hca1]");
                println!("Precedence: explicit CLI flag > environment variable (WENFENG_MODE, WENFENG_MAX_CONCURRENCY, WENFENG_KV_PAGES) > default");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[WenFeng Serve] ERROR: unknown or incomplete argument '{other}' (run 'wenfeng serve --help')");
                return ExitCode::FAILURE;
            }
        }
    }
    let runtime = env_runtime_config(
        cli_mode.as_deref(),
        cli_kv_pages.as_deref(),
        cli_max_concurrency.as_deref(),
    );
    cfg.mode = runtime.mode;
    cfg.max_concurrency = runtime.max_concurrency;
    cfg.max_kv_pages = runtime.max_kv_pages;
    if enable_cluster {
        enforce_gb10_clock_cap("rank0");
        let (next, prev) = match resolve_hca_pairs(rails_s.as_deref(), &next_s, &prev_s) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[WenFeng Serve] invalid HCA config: {e}");
                return ExitCode::FAILURE;
            }
        };
        cfg.cluster = Some(wenfeng_model::resident_engine::ClusterNodeConfig {
            rank: 0,
            head_ip,
            port,
            gid_index: gid,
            next,
            prev,
            model_dir: cfg.model_dir.clone(),
            mode: cfg.mode,
            max_slots: cfg.max_concurrency,
            max_kv_pages: cfg.max_kv_pages,
        });
    }
    match wenfeng_serve::run_server(cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("[WenFeng Serve] ERROR: {e}"); ExitCode::FAILURE }
    }
}

fn cmd_worker(args: &[String]) -> ExitCode {
    let mut rank = 1i32;
    let mut head_ip = "127.0.0.1".to_string();
    let mut port = 29799i32;
    let mut gid = -1i32; // -1 = auto-detect RoCEv2 IPv4 GID!
    let mut next_s = "rocep1s0f1,roceP2p1s0f1".to_string();
    let mut prev_s = "rocep1s0f0,roceP2p1s0f0".to_string();
    let mut rails_s: Option<String> = None;
    let mut model_dir = "/data/models/DeepSeek-V4.1-Flash-1214".to_string();
    let mut cli_mode: Option<String> = None;
    let mut cli_max_concurrency: Option<String> = None;
    let mut cli_kv_pages: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rank" if i + 1 < args.len() => {
                match args[i + 1].parse::<i32>() {
                    Ok(r) if (1..=3).contains(&r) => { rank = r; }
                    _ => {
                        eprintln!("[WenFeng Worker] ERROR: invalid --rank '{}' (expected 1, 2, or 3)", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--head-ip" if i + 1 < args.len() => { head_ip = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(29799); i += 2; }
            "--gid" if i + 1 < args.len() => { gid = args[i + 1].parse().unwrap_or(-1); i += 2; }
            "--rails" if i + 1 < args.len() => { rails_s = Some(args[i + 1].clone()); i += 2; }
            "--next" if i + 1 < args.len() => { next_s = args[i + 1].clone(); i += 2; }
            "--prev" if i + 1 < args.len() => { prev_s = args[i + 1].clone(); i += 2; }
            "--model-dir" if i + 1 < args.len() => { model_dir = args[i + 1].clone(); i += 2; }
            "--mode" if i + 1 < args.len() => { cli_mode = Some(args[i + 1].clone()); i += 2; }
            "--max-concurrency" if i + 1 < args.len() => {
                cli_max_concurrency = Some(args[i + 1].clone());
                i += 2;
            }
            "--kv-pages" if i + 1 < args.len() => {
                cli_kv_pages = Some(args[i + 1].clone());
                i += 2;
            }
            "-h" | "--help" => {
                println!("Usage: wenfeng worker --rank <1|2|3> --head-ip <ip> [--port 29799] [--gid -1] [--model-dir <hf_dir>] [--mode lossless|turbo] [--max-concurrency 32] [--kv-pages 131072] [--rails hca0,hca1] [--next hca0,hca1] [--prev hca0,hca1]");
                println!("Precedence: explicit CLI flag > environment variable (WENFENG_MODE, WENFENG_MAX_CONCURRENCY, WENFENG_KV_PAGES) > default");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[WenFeng Worker] ERROR: unknown or incomplete argument '{other}' (run 'wenfeng worker --help')");
                return ExitCode::FAILURE;
            }
        }
    }
    let runtime = env_runtime_config(
        cli_mode.as_deref(),
        cli_kv_pages.as_deref(),
        cli_max_concurrency.as_deref(),
    );
    let mode = runtime.mode;
    let max_slots = runtime.max_concurrency;
    let max_kv_pages = runtime.max_kv_pages;
    enforce_gb10_clock_cap(&format!("rank{rank}"));
    let (next, prev) = match resolve_hca_pairs(rails_s.as_deref(), &next_s, &prev_s) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[WenFeng Worker] invalid HCA config: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cc = wenfeng_model::resident_engine::ClusterNodeConfig {
        rank, head_ip, port, gid_index: gid, next, prev, model_dir, mode, max_slots, max_kv_pages,
    };
    match wenfeng_model::resident_engine::ResidentClusterEngine::boot(&cc) {
        Ok(mut eng) => match eng.run_worker_loop() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => { eprintln!("[WenFeng Worker rank={rank}] loop exit: {e}"); ExitCode::FAILURE }
        },
        Err(e) => { eprintln!("[WenFeng Worker rank={rank}] boot failed: {e}"); ExitCode::FAILURE }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("serve") => cmd_serve(&args[1..]),
        Some("worker") => cmd_worker(&args[1..]),
        Some("inspect") => cmd_inspect(
            args.get(2).map(String::as_str).unwrap_or("/data/models/DeepSeek-V4.1-Flash-1214"),
        ),
        Some("plan-memory") => cmd_plan_memory(
            args.get(2).map(String::as_str).unwrap_or("/data/models/DeepSeek-V4.1-Flash-1214"),
        ),
        Some("probe") | Some("bench-fabric") => {
            cmd_probe(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(-1))
        }
        Some("bench") => bench::cmd_bench(&args[1..]),
        Some("swarm") => swarm_cmd::cmd_swarm(&args[1..]),
        Some("audit-sass") => bench::cmd_audit_sass(&args[1..]),
        Some("bench-ring4") => cmd_bench_ring4(&args[1..]),
        Some("bench-engram") => {
            let Some(p) = args.get(2).map(String::as_str) else {
                eprintln!("Usage: wenfeng bench-engram <path_to_engram_safetensors_shard>");
                return ExitCode::FAILURE;
            };
            cmd_bench_engram(p)
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("wenfeng {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        None | Some("--help") | Some("-h") | Some("help") => {
            println!("WenFeng v{} — Pure Hugging Face Safetensors Zero-Dependency Rust + CUDA (sm_121a) 4x GB10 Engine", env!("CARGO_PKG_VERSION"));
            println!("Commands: serve | worker | swarm | inspect | plan-memory | probe | bench | audit-sass | bench-ring4 | bench-engram");
            ExitCode::SUCCESS
        }
        Some(unknown) => {
            eprintln!("Unknown subcommand: {unknown}");
            eprintln!("Commands: serve | worker | swarm | inspect | plan-memory | probe | bench | audit-sass | bench-ring4 | bench-engram");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    const KNOWN_SUBCOMMANDS: &[&str] = &[
        "serve",
        "worker",
        "swarm",
        "inspect",
        "plan-memory",
        "probe",
        "bench",
        "audit-sass",
        "bench-ring4",
        "bench-engram",
    ];

    #[test]
    fn test_bench_ring4_arg_parsing_positional_and_named_rails() {
        let pos: Vec<String> = [
            "bench-ring4", "0", "10.0.0.10", "29699", "3",
            "rocep1s0f0,roceP2p1s0f1", "rocep1s0f0,roceP2p1s0f1",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p1 = super::parse_bench_ring4_args(&pos).expect("positional bench-ring4");
        assert_eq!(p1.rank, 0);
        assert_eq!(p1.head_ip, "10.0.0.10");
        assert_eq!(p1.port, 29699);
        assert_eq!(p1.gid, 3);
        assert_eq!(p1.next, ("rocep1s0f0".to_string(), "roceP2p1s0f1".to_string()));
        assert_eq!(p1.prev, p1.next);

        let named: Vec<String> = [
            "bench-ring4", "--rank", "2", "--head-ip", "10.0.0.10", "--gid", "3",
            "--rails", "rocep1s0f0,roceP2p1s0f1",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p2 = super::parse_bench_ring4_args(&named).expect("named --rails bench-ring4");
        assert_eq!(p2.rank, 2);
        assert_eq!(p2.port, 29699);
        assert_eq!(p2.next, p1.next);
        assert_eq!(p2.prev, p1.prev);
    }

    #[test]
    fn test_gb10_clock_cap_defaults_and_clamps_to_2200_mhz() {
        assert_eq!(super::resolve_gb10_clock_lock(None, None, None), Some((2200, 2200)));
        assert_eq!(super::resolve_gb10_clock_lock(Some("2457"), None, None), Some((2200, 2200)));
        assert_eq!(super::resolve_gb10_clock_lock(Some("2200"), Some("300"), None), Some((300, 2200)));
        assert_eq!(super::resolve_gb10_clock_lock(Some("2400"), None, Some("1")), Some((2400, 2400)));
        assert_eq!(super::resolve_gb10_clock_lock(Some("0"), None, None), None);
    }

    #[test]
    fn test_cli_version_and_readme_subcommands_drift_guard() {
        assert!(!env!("CARGO_PKG_VERSION").is_empty());
        assert!(KNOWN_SUBCOMMANDS.contains(&"serve"));
        assert!(KNOWN_SUBCOMMANDS.contains(&"worker"));
        assert!(KNOWN_SUBCOMMANDS.contains(&"inspect"));
        let readme_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md");
        if let Ok(txt) = std::fs::read_to_string(&readme_path) {
            for cmd in ["serve", "worker", "inspect", "plan-memory"] {
                assert!(
                    txt.contains(cmd),
                    "README.md drifted: missing documented subcommand '{cmd}'"
                );
            }
            assert!(
                txt.contains("WENFENG_SEG_GRAPH") && txt.contains("WENFENG_SPEC_MEM"),
                "README.md drifted: missing core WENFENG_* env var docs"
            );
        }
    }
}

#[cfg(test)]
mod runtime_env_tests {
    use super::{
        parse_kv_pages, parse_max_concurrency, parse_precision_mode, resolve_runtime_config,
        resolve_tier_with_warn, RuntimeConfig, DEFAULT_MAX_CONCURRENCY, DEFAULT_MAX_KV_PAGES,
        MAX_KV_PAGES, MAX_MAX_CONCURRENCY, MIN_KV_PAGES, MIN_MAX_CONCURRENCY,
    };
    use wenfeng_model::resident::PrecisionMode;

    #[test]
    fn test_runtime_config_defaults_when_cli_and_env_are_unset() {
        let cfg = resolve_runtime_config(None, None, None, None, None, None);
        assert_eq!(
            cfg,
            RuntimeConfig {
                mode: PrecisionMode::Lossless,
                max_concurrency: DEFAULT_MAX_CONCURRENCY,
                max_kv_pages: DEFAULT_MAX_KV_PAGES,
            }
        );
    }

    #[test]
    fn test_runtime_config_env_overrides_default() {
        let cfg = resolve_runtime_config(
            None,
            None,
            None,
            Some("turbo"),
            Some("262144"),
            Some("16"),
        );
        assert_eq!(cfg.mode, PrecisionMode::Turbo);
        assert_eq!(cfg.max_kv_pages, 262_144);
        assert_eq!(cfg.max_concurrency, 16);
    }

    #[test]
    fn test_runtime_config_cli_flag_overrides_env() {
        let cfg = resolve_runtime_config(
            Some("lossless"),
            Some("65536"),
            Some("8"),
            Some("turbo"),
            Some("262144"),
            Some("64"),
        );
        assert_eq!(cfg.mode, PrecisionMode::Lossless);
        assert_eq!(cfg.max_kv_pages, 65_536);
        assert_eq!(cfg.max_concurrency, 8);
    }

    #[test]
    fn test_runtime_config_invalid_env_falls_back_to_default() {
        let cfg = resolve_runtime_config(
            None,
            None,
            None,
            Some("not-a-mode"),
            Some("not-a-number"),
            Some("-4"),
        );
        assert_eq!(cfg.mode, PrecisionMode::Lossless);
        assert_eq!(cfg.max_kv_pages, DEFAULT_MAX_KV_PAGES);
        assert_eq!(cfg.max_concurrency, DEFAULT_MAX_CONCURRENCY);
    }

    #[test]
    fn test_runtime_config_invalid_cli_flag_falls_through_to_env() {
        let cfg = resolve_runtime_config(
            Some("invalid"),
            Some("abc"),
            Some("0x10"),
            Some("turbo"),
            Some("65536"),
            Some("12"),
        );
        assert_eq!(cfg.mode, PrecisionMode::Turbo);
        assert_eq!(cfg.max_kv_pages, 65_536);
        assert_eq!(cfg.max_concurrency, 12);
    }

    #[test]
    fn test_runtime_config_clamps_numeric_values() {
        assert_eq!(parse_kv_pages("10"), Some(MIN_KV_PAGES));
        assert_eq!(parse_kv_pages("999999999"), Some(MAX_KV_PAGES));
        assert_eq!(parse_max_concurrency("0"), Some(MIN_MAX_CONCURRENCY));
        assert_eq!(parse_max_concurrency("9999"), Some(MAX_MAX_CONCURRENCY));
        assert_eq!(parse_kv_pages(" 65536 "), Some(65_536));
        assert_eq!(parse_max_concurrency(" 12 "), Some(12));
        assert_eq!(parse_kv_pages("12.5"), None);
        assert_eq!(parse_max_concurrency(""), None);
    }

    #[test]
    fn test_runtime_config_mode_parsing_is_trimmed_and_case_insensitive() {
        assert_eq!(parse_precision_mode("turbo"), Some(PrecisionMode::Turbo));
        assert_eq!(parse_precision_mode(" TURBO "), Some(PrecisionMode::Turbo));
        assert_eq!(parse_precision_mode("lossless"), Some(PrecisionMode::Lossless));
        assert_eq!(parse_precision_mode("fast"), None);
    }

    #[test]
    fn test_invalid_cli_numeric_tier_emits_warning_before_falling_back() {
        let mut warnings = Vec::new();
        let kv = resolve_tier_with_warn(
            "--kv-pages",
            Some("bad_num"),
            Some("65536"),
            parse_kv_pages,
            DEFAULT_MAX_KV_PAGES,
            |msg| warnings.push(msg.to_string()),
        );
        let conc = resolve_tier_with_warn(
            "--max-concurrency",
            Some("nope"),
            None,
            parse_max_concurrency,
            DEFAULT_MAX_CONCURRENCY,
            |msg| warnings.push(msg.to_string()),
        );
        assert_eq!(kv, 65_536);
        assert_eq!(conc, DEFAULT_MAX_CONCURRENCY);
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].contains("--kv-pages") && warnings[0].contains("bad_num"));
        assert!(warnings[1].contains("--max-concurrency") && warnings[1].contains("nope"));
    }
}

#[cfg(test)]
mod docs_drift_tests {
    use std::path::Path;

    fn repo_file(rel: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
    }

    #[test]
    fn test_readme_bench_flag_and_kv_capacity_numbers_do_not_drift() {
        let readme = repo_file("README.md");
        assert!(
            readme.contains("wenfeng bench --suite all"),
            "README.md must document the single --suite flag"
        );
        assert!(
            !readme.contains("--suites"),
            "README.md must not document the rejected --suites flag"
        );
        assert!(!readme.contains("4.19M"), "README.md still has stale 4.19M KV capacity");
        assert!(!readme.contains("2.10M"), "README.md still has stale 2.10M KV capacity");
        assert!(readme.contains("3.36M"), "README.md must state 131,072 pages = 3.36M tokens");
        assert!(readme.contains("6.71M"), "README.md must state 262,144 pages = 6.71M tokens");
    }

    #[test]
    fn test_architecture_kv_capacity_numbers_are_consistent() {
        let arch = repo_file("ARCHITECTURE.md");
        assert!(!arch.contains("4.19M"), "ARCHITECTURE.md still contradicts itself with 4.19M");
        assert!(arch.contains("6.71M"), "ARCHITECTURE.md must state the 6.71M hot KV token capacity");
        assert!(arch.contains("3.36M"), "ARCHITECTURE.md must state the 3.36M default capacity");
    }

    #[test]
    fn test_kv_pool_analysis_is_aligned_with_current_defaults() {
        let doc = repo_file("docs/KV_POOL_ANALYSIS.md");
        let cur_ver = format!("v{}", env!("CARGO_PKG_VERSION"));
        assert!(doc.contains(&cur_ver), "KV_POOL_ANALYSIS.md must be aligned to {cur_ver}");
        assert!(!doc.contains("v1.0.0"), "KV_POOL_ANALYSIS.md must not reference v1.0.0");
        assert!(
            !doc.contains("statically pre-allocates"),
            "KV_POOL_ANALYSIS.md must describe the elastic VMM pool, not static pre-allocation"
        );
        assert!(
            !doc.contains("2048 MiB"),
            "KV_POOL_ANALYSIS.md must not carry the obsolete 2048 MiB admission floor"
        );
        assert!(
            !doc.contains("SwapUsed <= 512 MiB"),
            "KV_POOL_ANALYSIS.md must describe relative swap-growth gating"
        );
        assert!(doc.contains("WENFENG_VMM_KV"), "KV_POOL_ANALYSIS.md must document WENFENG_VMM_KV");
        assert!(doc.contains("WENFENG_MIN_AVAIL_MIB"), "KV_POOL_ANALYSIS.md must document WENFENG_MIN_AVAIL_MIB");
        assert!(doc.contains("WENFENG_MAX_SWAP_GROWTH_MIB"), "KV_POOL_ANALYSIS.md must document WENFENG_MAX_SWAP_GROWTH_MIB");
        assert!(doc.contains("768"), "KV_POOL_ANALYSIS.md must document the 768 MiB default floor");
    }
}
