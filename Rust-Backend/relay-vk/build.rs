use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-changed=kernels");
    for entry in std::fs::read_dir("kernels").unwrap() {
        let src = entry.unwrap().path();
        if src.extension().is_none_or(|e| e != "comp") {
            continue;
        }
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap())
            .join(src.file_name().unwrap())
            .with_extension("vk.spv");
        assert!(
            Command::new(env::var_os("GLSLC").unwrap_or_else(|| "glslc".into()))
                .args(["--target-env=vulkan1.3", "-O"])
                .arg(src)
                .arg("-o")
                .arg(out)
                .status()
                .expect("glslc required")
                .success()
        );
    }
    for name in ["linear", "attention"] {
        let src = format!("{name}.comp");
        println!("cargo:rerun-if-changed={src}");
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{name}.spv"));
        assert!(
            Command::new(env::var_os("GLSLC").unwrap_or_else(|| "glslc".into()))
                .args(["-O", &src, "-o"])
                .arg(out)
                .status()
                .expect("glslc required")
                .success()
        );
    }
}
