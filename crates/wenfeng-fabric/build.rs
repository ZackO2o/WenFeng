use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/cx7_td_bench.c");
    println!("cargo:rerun-if-changed=csrc/ring4_collective.c");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj1 = out_dir.join("cx7_td_bench.o");
    let obj2 = out_dir.join("ring4_collective.o");
    let lib = out_dir.join("libwenfeng_cx7.a");

    for (src, obj) in [
        ("csrc/cx7_td_bench.c", &obj1),
        ("csrc/ring4_collective.c", &obj2),
    ] {
        let status = Command::new("cc")
            .args(["-O3", "-mcpu=native", "-funroll-loops", "-fPIC", "-Wall", "-Wextra", "-c", src, "-o"])
            .arg(obj)
            .status()
            .expect("failed to invoke C compiler");
        assert!(status.success(), "cc failed compiling {src}");
    }

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj1)
        .arg(&obj2)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=wenfeng_cx7");
    println!("cargo:rustc-link-lib=dylib=ibverbs");
    println!("cargo:rustc-link-lib=dylib=pthread");
}
