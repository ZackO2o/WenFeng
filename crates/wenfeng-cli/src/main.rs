//! `wenfeng`: Ultra-Lightweight Unified CLI for WenFeng TP4 (4x DGX Spark GB10 sm_121a).
//!
//! Subcommands:
//! wenfeng serve --cluster --model-dir <hf_safetensors_dir> [--bind 0.0.0.0:8199] [--mode lossless|turbo] [--rails hca0,hca1]
//! wenfeng worker --rank <1..3> --head-ip <ip> [--rails hca0,hca1]
//! wenfeng inspect <hf_safetensors_dir>
//! wenfeng plan-memory <hf_safetensors_dir>
//! wenfeng probe [gid|-1] | bench-ring4 ... | bench-engram <safetensors_file>

mod bench;

use std::env;
use std::process::ExitCode;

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
        .args(["-pm", "1"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    let range = format!("{min_mhz},{max_mhz}");
    match std::process::Command::new("nvidia-smi")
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
        println!(
            "  {:14} | active={} | MTU={:4}B | link={:3}Gbps | lockless_TD={} | max_inline={:3}B | loopback={}",
            r.name(), r.active, r.mtu_bytes, r.link_speed_gbps, r.td_supported, r.max_inline_data, lat
        );
    }
    if let Some(hint) = wenfeng_fabric::suggest_cli_topology(&reps) {
        println!("  Topology hint: {hint}");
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

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { cfg.bind_addr = args[i + 1].clone(); i += 2; }
            "--model-dir" if i + 1 < args.len() => { cfg.model_dir = args[i + 1].clone(); i += 2; }
            "--mode" if i + 1 < args.len() => {
                cfg.mode = if args[i + 1] == "turbo" {
                    wenfeng_model::resident::PrecisionMode::Turbo
                } else {
                    wenfeng_model::resident::PrecisionMode::Lossless
                };
                i += 2;
            }
            "--max-concurrency" if i + 1 < args.len() => {
                cfg.max_concurrency = args[i + 1].parse().unwrap_or(32).clamp(1, 256);
                i += 2;
            }
            "--kv-pages" if i + 1 < args.len() => {
                cfg.max_kv_pages = args[i + 1].parse().unwrap_or(131_072).clamp(512, 524_288);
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
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[WenFeng Serve] ERROR: unknown or incomplete argument '{other}' (run 'wenfeng serve --help')");
                return ExitCode::FAILURE;
            }
        }
    }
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
    let mut mode = wenfeng_model::resident::PrecisionMode::Lossless;
    let mut max_slots = 32usize;
    let mut max_kv_pages = 131_072usize;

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
            "--mode" if i + 1 < args.len() => {
                mode = if args[i + 1] == "turbo" {
                    wenfeng_model::resident::PrecisionMode::Turbo
                } else {
                    wenfeng_model::resident::PrecisionMode::Lossless
                };
                i += 2;
            }
            "--max-concurrency" if i + 1 < args.len() => { max_slots = args[i + 1].parse().unwrap_or(32).clamp(1, 256); i += 2; }
            "--kv-pages" if i + 1 < args.len() => { max_kv_pages = args[i + 1].parse().unwrap_or(131_072).clamp(512, 524_288); i += 2; }
            "-h" | "--help" => {
                println!("Usage: wenfeng worker --rank <1|2|3> --head-ip <ip> [--port 29799] [--gid -1] [--model-dir <hf_dir>] [--mode lossless|turbo] [--max-concurrency 32] [--kv-pages 131072] [--rails hca0,hca1] [--next hca0,hca1] [--prev hca0,hca1]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[WenFeng Worker] ERROR: unknown or incomplete argument '{other}' (run 'wenfeng worker --help')");
                return ExitCode::FAILURE;
            }
        }
    }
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
        Some("audit-sass") => bench::cmd_audit_sass(&args[1..]),
        Some("bench-ring4") => cmd_bench_ring4(&args[1..]),
        Some("bench-engram") => {
            let Some(p) = args.get(2).map(String::as_str) else {
                eprintln!("Usage: wenfeng bench-engram <path_to_engram_safetensors_shard>");
                return ExitCode::FAILURE;
            };
            cmd_bench_engram(p)
        }
        _ => {
            println!("WenFeng v{} — Pure Hugging Face Safetensors Zero-Dependency Rust + CUDA (sm_121a) 4x GB10 Engine", env!("CARGO_PKG_VERSION"));
            println!("Commands: serve | worker | inspect | plan-memory | probe | bench | audit-sass | bench-ring4 | bench-engram");
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    const KNOWN_SUBCOMMANDS: &[&str] = &[
        "serve",
        "worker",
        "inspect",
        "plan-memory",
        "probe",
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
