use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders/compact.comp");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let bundled = PathBuf::from(r"C:\PortableSoft\VS-GUI-Full\tools\shader-tools\glslc.exe");
    let compiler = env::var_os("GLSLC").map(PathBuf::from).unwrap_or_else(|| {
        if bundled.is_file() {
            bundled
        } else {
            "glslc".into()
        }
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders/rife.comp");
    let status = Command::new(&compiler)
        .args(["--target-env=vulkan1.3", "-O", "shaders/rife.comp", "-o"])
        .arg(out.join("RIFE.spv"))
        .status()
        .expect("glslc required");
    assert!(status.success(), "glslc failed: RIFE");
    println!("cargo:rerun-if-changed=shaders/rife_vk.comp");
    for stage in [
        "CONV1", "CONV2", "DECONV", "DECONV4", "PS", "RESIZE", "COMPOSE0", "COMPOSE", "COMPOSE1",
        "WARP", "EXTRACT", "FUSE", "RESIZE_EXTRACT", "WARP2", "FUSE_WARP",
    ] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/rife_vk.comp"])
            .arg(format!("-DK_{stage}"))
            .arg("-o")
            .arg(out.join(format!("RVK_{stage}.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: RVK_{stage}");
    }
    println!("cargo:rerun-if-changed=shaders/warp.comp");
    let status = Command::new(&compiler)
        .args(["--target-env=vulkan1.3", "-O", "shaders/warp.comp", "-o"])
        .arg(out.join("WARP.spv"))
        .status()
        .expect("glslc required");
    assert!(status.success(), "glslc failed: WARP");
    println!("cargo:rerun-if-changed=shaders/psnr.comp");
    let status = Command::new(&compiler)
        .args(["--target-env=vulkan1.3", "-O", "shaders/psnr.comp", "-o"])
        .arg(out.join("PSNR.spv"))
        .status()
        .expect("glslc required");
    assert!(status.success(), "glslc failed: PSNR");
    println!("cargo:rerun-if-changed=shaders/hat.comp");
    for stage in ["DENSE", "NORM", "POOL", "GATE", "PACK", "ATTN", "POINT"] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/hat.comp"])
            .arg(format!("-D{stage}"))
            .arg("-o")
            .arg(out.join(format!("{stage}.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: {stage}");
    }
    println!("cargo:rerun-if-changed=shaders/texture.comp");
    for stage in ["HEAD", "CLEAR", "TAIL"] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/texture.comp"])
            .arg(format!("-D{stage}"))
            .arg("-o")
            .arg(out.join(format!("TEX_{stage}64.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: TEX_{stage}64");
    }
    for channels in [32, 64] {
        for stage in ["HEAD", "MATRIX", "LAST", "VERTICAL", "TAIL", "P010", "Y412"] {
            if stage == "VERTICAL" && channels == 64 {
                continue;
            }
            let kernel = match stage {
                "P010" | "Y412" => "TAIL",
                "LAST" | "VERTICAL" => "MATRIX",
                _ => "STANDARD",
            };
            let status = Command::new(&compiler)
                .args([
                    "--target-env=vulkan1.3",
                    "-O",
                    "shaders/compact.comp",
                    "-DSTREAM",
                    "-DYUV",
                    "-DBITS=16",
                ])
                .arg(format!("-DCH={channels}"))
                .arg(format!("-D{stage}"))
                .arg(format!("-D{kernel}"))
                .arg(match stage {
                    "P010" => "-DFMT=1",
                    "Y412" => "-DFMT=2",
                    _ => "-DFMT=0",
                })
                .arg("-o")
                .arg(out.join(format!("STREAM_{stage}{channels}.spv")))
                .status()
                .expect("glslc required");
            assert!(status.success(), "glslc failed: STREAM_{stage}{channels}");
        }
    }
    for bits in [16, 32] {
        for stage in [
            "HEAD", "CONV", "MATRIX", "WIDE", "LAST", "TAIL", "HEAD_YUV", "TAIL_YUV",
        ] {
            if matches!(stage, "MATRIX" | "WIDE" | "LAST") && bits == 32 {
                continue;
            }
            let status = Command::new(&compiler)
                .args(["--target-env=vulkan1.3", "-O", "shaders/compact.comp"])
                .arg(format!("-D{}", stage.trim_end_matches("_YUV")))
                .arg(if matches!(stage, "WIDE" | "LAST") {
                    "-DMATRIX"
                } else {
                    "-DSTANDARD"
                })
                .arg(if stage.ends_with("_YUV") {
                    "-DYUV"
                } else {
                    "-DRGB"
                })
                .arg(format!("-DBITS={bits}"))
                .arg("-o")
                .arg(out.join(format!("{stage}{bits}.spv")))
                .status()
                .expect("set GLSLC to a Vulkan SDK glslc with GL_KHR_cooperative_matrix");
            assert!(status.success(), "glslc failed: {stage}{bits}");
        }
    }
}
