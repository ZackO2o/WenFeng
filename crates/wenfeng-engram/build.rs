use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/engram_uring.c");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("engram_uring.o");
    let lib = out_dir.join("libwenfeng_engram.a");

    let status = Command::new("cc")
        .args(["-O3", "-fPIC", "-Wall", "-Wextra", "-D_GNU_SOURCE", "-c", "csrc/engram_uring.c", "-o"])
        .arg(&obj)
        .status()
        .expect("failed to compile engram_uring.c");
    assert!(status.success(), "cc failed compiling engram_uring.c");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=wenfeng_engram");
}
