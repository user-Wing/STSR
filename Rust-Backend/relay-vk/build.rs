use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-env-changed=GLSLC");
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
