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
    for stage in ["POINT", "NORM", "GROUP", "GEMM", "FAST", "HALF", "UP", "TENSOR", "PACK", "PROJECT", "SHUFFLE", "LINEAR", "VAE", "FP8", "RGB"] {
        let src = if matches!(stage, "PACK" | "PROJECT" | "SHUFFLE" | "LINEAR" | "VAE" | "FP8") {
            "shaders/temporal_hwc.comp"
        } else {
            "shaders/temporal.comp"
        };
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", src])
            .arg(format!("-D{stage}"))
            .arg("-o")
            .arg(out.join(format!("TEMPORAL_{stage}.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: temporal {stage}");
    }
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
        for half in [false, true] {
            if half && !matches!(stage, "CONV1" | "CONV2") {
                continue;
            }
            let suffix = if half { "_HALF" } else { "" };
            let mut cmd = Command::new(&compiler);
            cmd.args(["--target-env=vulkan1.3", "-O", "shaders/rife_vk.comp"])
                .arg(format!("-DK_{stage}"));
            if half {
                cmd.arg("-DFP16_PARTIAL");
            }
            let status = cmd.arg("-o")
                .arg(out.join(format!("RVK_{stage}{suffix}.spv")))
                .status()
                .expect("glslc required");
            assert!(status.success(), "glslc failed: RVK_{stage}{suffix}");
        }
    }
    println!("cargo:rerun-if-changed=shaders/direct.comp");
    if env::var_os("CARGO_CFG_WINDOWS").is_some() {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/direct.comp", "-o"])
            .arg(out.join("DIRECT.spv")).status().expect("glslc required");
        assert!(status.success(), "glslc failed: direct");
        println!("cargo:rerun-if-changed=shaders/resident.comp");
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/resident.comp", "-o"])
            .arg(out.join("RESIDENT.spv")).status().expect("glslc required");
        assert!(status.success(), "glslc failed: resident");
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
    println!("cargo:rerun-if-changed=shaders/vksr.comp");
    for stage in ["POINT", "MATMUL", "MATRIX", "REDUCE"] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/vksr.comp"])
            .arg(format!("-D{stage}"))
            .arg("-o")
            .arg(out.join(format!("VKSR_{stage}.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: VKSR_{stage}");
    }
    println!("cargo:rerun-if-changed=shaders/span.comp");
    for (stage, define) in [
        ("INPUT", "INPUT"), ("OUTPUT", "OUTPUT"),
        ("48", "CH=48"), ("64", "CH=64"),
    ] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/span.comp"])
            .arg(format!("-D{define}"))
            .arg("-o")
            .arg(out.join(format!("SPAN_{stage}.spv")))
            .status().expect("glslc required");
        assert!(status.success(), "glslc failed: SPAN_{stage}");
    }
    println!("cargo:rerun-if-changed=shaders/texture.comp");
    println!("cargo:rerun-if-changed=shaders/stellium.comp");
    let status = Command::new(&compiler)
        .args(["--target-env=vulkan1.3", "-O", "shaders/compact.comp", "-DCONV", "-DBITS=16", "-DSTELLIUM"])
        .arg("-o").arg(out.join("STELL_VECTOR.spv"))
        .status().expect("glslc required");
    assert!(status.success(), "glslc failed: Stellium vector");
    for (ic, oc, kernel) in [(96, 96, 3), (96, 320, 1), (320, 320, 3), (320, 96, 1), (96, 16, 3)] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/stellium.comp"])
            .args([format!("-DIC={ic}"), format!("-DOC={oc}"), format!("-DK={kernel}")])
            .arg("-o").arg(out.join(format!("STELL_{ic}_{oc}.spv")))
            .status().expect("glslc required");
        assert!(status.success(), "glslc failed: Stellium {ic} to {oc}");
    }
    println!("cargo:rerun-if-changed=shaders/anime4k.glsl");
    for stage in ["INPUT", "FIRST", "BODY", "RESTORE", "OUTPUT"] {
        let status = Command::new(&compiler)
            .args(["--target-env=vulkan1.3", "-O", "shaders/texture.comp", "-DANIME"])
            .arg(format!("-DA4K_{stage}"))
            .arg("-o")
            .arg(out.join(format!("A4K_{stage}.spv")))
            .status()
            .expect("glslc required");
        assert!(status.success(), "glslc failed: A4K_{stage}");
    }
    for channels in [32, 64, 16, 96, 320] {
        for stage in ["HEAD", "CLEAR", "TAIL"] {
            if !matches!((channels, stage), (32 | 64, _) | (16, "TAIL") | (96, "HEAD" | "CLEAR") | (320, "CLEAR")) {
                continue;
            }
            let status = Command::new(&compiler)
                .args(["--target-env=vulkan1.3", "-O", "shaders/texture.comp"])
                .arg(format!("-DCH={channels}"))
                .arg(format!("-D{stage}"))
                .arg("-o")
                .arg(out.join(format!("TEX_{stage}{channels}.spv")))
                .status()
                .expect("glslc required");
            assert!(status.success(), "glslc failed: TEX_{stage}{channels}");
        }
        if !matches!(channels, 32 | 64) { continue; }
        for stage in ["HEAD", "MATRIX", "LAST", "VERTICAL", "TAIL", "P010", "Y412"] {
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
