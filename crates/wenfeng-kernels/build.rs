use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_cuda_home() -> PathBuf {
    if let Ok(p) = env::var("CUDA_HOME") {
        let pb = PathBuf::from(&p);
        if pb.join("bin/nvcc").exists() {
            return pb;
        }
    }
    for cand in [
        "/usr/local/cuda-13.5",
        "/usr/local/cuda-13.4",
        "/usr/local/cuda-13.3",
        "/usr/local/cuda-13.2",
        "/usr/local/cuda-13.1",
        "/usr/local/cuda-13.0",
        "/usr/local/cuda",
    ] {
        let pb = PathBuf::from(cand);
        if pb.join("bin/nvcc").exists() {
            return pb;
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=WENFENG_ARCH");
    for dep in [
        "cuda/wenfeng_resident_fwd.cu",
        "cuda/wenfeng_vision.cu",
        "cuda/wenfeng_pdl.cuh",
        "cuda/wenfeng_mhc_norm.cuh",
        "cuda/wenfeng_csa2_swa.cuh",
        "cuda/wenfeng_moe_head.cuh",
        "cuda/wenfeng_tc_sm121.cuh",
        "cuda/wenfeng_dspark_mtp.cuh",
        "cuda/wenfeng_prefill_mxfp4.cuh",
        "cuda/wenfeng_lora_glp.cuh",
    ] {
        println!("cargo:rerun-if-changed={dep}");
    }

    if env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "linux" {
        return;
    }

    let cuda_home = detect_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    let cuda_lib = cuda_home.join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("WENFENG_ARCH").unwrap_or_else(|_| "sm_121a".to_string());
    let gencode_arg = if let Some(rest) = arch.strip_prefix("sm_") {
        format!("arch=compute_{rest},code={arch}")
    } else {
        format!("arch=compute_121a,code={arch}")
    };

    let sources = [
        ("cuda/wenfeng_resident_fwd.cu", "wenfeng_resident_fwd.o"),
        ("cuda/wenfeng_vision.cu", "wenfeng_vision.o"),
    ];

    let mut objs = Vec::with_capacity(sources.len());
    for (src, audit_name) in &sources {
        let obj = out_dir.join(audit_name);
        let status = Command::new(&nvcc)
            .args([
                "-std=c++17",
                "-O3",
                "-gencode",
                &gencode_arg,
                "--ptxas-options=-v",
                "-Xcompiler",
                "-fPIC",
                "-c",
                src,
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {src}");
        let _ = std::fs::copy(&obj, out_dir.join(format!("../../../{audit_name}")));
        objs.push(obj);
    }

    let lib = out_dir.join("libwenfeng_kernels.a");
    let mut ar = Command::new("ar");
    ar.args(["rcs"]).arg(&lib);
    for obj in &objs {
        ar.arg(obj);
    }
    assert!(ar.status().expect("failed to run ar").success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    if Path::new("/usr/lib/aarch64-linux-gnu").exists() {
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    }
    println!("cargo:rustc-link-lib=static=wenfeng_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
