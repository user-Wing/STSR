use crate::Args;
use anyhow::{Context, Result, ensure};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

pub(crate) fn ff_tool(name: &str) -> Command {
    let dir = std::env::var_os("FREEUI_FFMPEG_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::current_exe()
                .ok()
                .map(|p| p.with_file_name("tools").join("ffmpeg"))
        });
    let file = dir
        .map(|dir| dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX)))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(name));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new(file);
        cmd.creation_flags(0x08000000);
        cmd
    }
    #[cfg(not(windows))]
    Command::new(file)
}

#[derive(Clone, Copy)]
pub struct Source {
    pub w: usize,
    pub h: usize,
    pub fps: [u32; 2],
    pub sar: [u32; 2],
    rgb: bool,
    matrix: &'static str,
    pub left_420p10: bool,
}

fn ratio(s: &str) -> Option<[u32; 2]> {
    let (a, b) = s.split_once(['/', ':'])?;
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);
    if a == 0 || b == 0 { None } else { Some([a, b]) }
}

impl Source {
    /// True when the input can use the in-process software 4:2:0 packed
    /// decoder without format conversion. Only left-sited limited 420p10 BT.709 is valid.
    pub fn native420_supported(&self) -> bool {
        self.left_420p10 && self.w.is_multiple_of(2) && self.h.is_multiple_of(2)
    }

    fn probe_cache_path(path: &Path) -> Option<PathBuf> {
        use sha2::{Digest, Sha256};
        let meta = std::fs::metadata(path).ok()?;
        let modified = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut h = Sha256::new();
        h.update(abs.to_string_lossy().as_bytes());
        h.update(meta.len().to_le_bytes());
        h.update(modified.to_le_bytes());
        let dir = std::env::current_exe()
            .ok()?
            .with_file_name("cache")
            .join("probe");
        Some(dir.join(format!("{:x}.json", h.finalize())))
    }

    pub fn probe(path: &Path) -> Result<Self> {
        // Skip the ffprobe subprocess (~0.15-0.2 s) on repeat invocations when
        // the container's size and mtime are unchanged.
        if let Some(cache) = Self::probe_cache_path(path)
            && let Ok(data) = std::fs::read(&cache)
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&data)
            && let (Some(w), Some(h)) = (v["w"].as_u64(), v["h"].as_u64())
            && let (Some(fn_), Some(fd)) = (v["fps"][0].as_u64(), v["fps"][1].as_u64())
            && let (Some(sn), Some(sd)) = (v["sar"][0].as_u64(), v["sar"][1].as_u64())
            && let Some(matrix) = v["matrix"].as_str().and_then(|m| match m {
                "709" => Some("709"),
                "170m" => Some("170m"),
                _ => None,
            })
            && let Some(rgb) = v["rgb"].as_bool()
            && let Some(left_420p10) = v["left_420p10"].as_bool()
        {
            return Ok(Self {
                w: w as usize,
                h: h as usize,
                fps: [fn_ as u32, fd as u32],
                sar: [sn as u32, sd as u32],
                rgb,
                matrix,
                left_420p10,
            });
        }
        let p = ff_tool("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "V:0",
                "-show_streams",
                "-of",
                "json",
            ])
            .arg(path)
            .output()
            .context("ffprobe is required on PATH")?;
        ensure!(
            p.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&p.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&p.stdout)?;
        let s = &json["streams"][0];
        let prop = |k: &str| s[k].as_str().unwrap_or("");
        let w = s["width"].as_u64().context("No video")? as usize;
        let h = s["height"].as_u64().context("No height")? as usize;
        ensure!(
            w > 0 && h > 0 && w <= 16384 && h <= 16384 && w * h <= 67_108_864,
            "Invalid dimensions"
        );
        ensure!(
            matches!(
                prop("color_space"),
                "" | "bt709" | "bt470bg" | "smpte170m" | "gbr" | "rgb"
            ) && !matches!(prop("color_transfer"), "smpte2084" | "arib-std-b67")
                && prop("color_primaries") != "bt2020",
            "Only SDR BT.709 / BT.601 sources supported"
        );
        ensure!(
            matches!(prop("field_order"), "" | "progressive" | "unknown"),
            "Deinterlace the source first"
        );
        if let Some(side_data) = s["side_data_list"].as_array() {
            ensure!(
                side_data
                    .iter()
                    .all(|d| d["rotation"].as_i64().unwrap_or(0) == 0),
                "Apply source rotation first"
            );
        }
        let fps = ratio(prop("avg_frame_rate"))
            .or_else(|| ratio(prop("r_frame_rate")))
            .context("No frame rate")?;
        if let Some(r) = ratio(prop("r_frame_rate")) {
            let delta = (r[0] as f64 * fps[1] as f64 / (r[1] as f64 * fps[0] as f64) - 1.).abs();
            ensure!(
                delta < 0.001,
                "VFR input needs timestamp normalization for Y4M"
            );
        }
        let fmt = prop("pix_fmt");
        let rgb =
            fmt.contains("rgb") || fmt.contains("bgr") || fmt.contains("gbr") || fmt == "pal8";
        let matrix = match prop("color_space") {
            "smpte170m" | "bt470bg" => "170m",
            _ => "709",
        };
        let source = Self {
            w,
            h,
            fps,
            matrix,
            sar: ratio(prop("sample_aspect_ratio")).unwrap_or([1, 1]),
            rgb,
            left_420p10: fmt == "yuv420p10le" && prop("color_range") == "tv"
                && prop("chroma_location") == "left" && matrix == "709",
        };
        if let Some(cache) = Self::probe_cache_path(path) {
            let v = serde_json::json!({
                "w": source.w,
                "h": source.h,
                "fps": source.fps,
                "sar": source.sar,
                "rgb": source.rgb,
                "matrix": source.matrix,
                "left_420p10": source.left_420p10,
            });
            if let Some(parent) = cache.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&cache, serde_json::to_vec(&v).unwrap_or_default());
        }
        Ok(source)
    }
}

// 兼容 VS Player 成对发布的着色器。匹配完整文件内容，拒绝悄悄替换用户的修改。
pub fn shader_file(path: &Path) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glsl"))
    {
        // 在 MAIN 钩子上 MAIN 和 HOOKED 同时绑定会触发 libplacebo 宏重定义。
        let bytes = std::fs::read(path)?;
        if format!("{:X}", Sha256::digest(&bytes))
            == "9962778A31E82F7F6A7D3F07BDA3B5E5134CD8DA560F27D0CAE372322C1AA138"
        {
            let source = String::from_utf8(bytes)?.replace("\r\n", "\n");
            let fixed = source
                .split("//!HOOK MAIN")
                .map(|pass| {
                    if pass.contains("//!BIND MAIN\n") && pass.contains("//!BIND HOOKED\n") {
                        pass.replace("//!BIND MAIN\n", "")
                            .replace("MAIN_", "HOOKED_")
                    } else {
                        pass.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("//!HOOK MAIN");
            let target = crate::compact::key(path)?.with_extension("glsl");
            std::fs::create_dir_all(target.parent().unwrap())?;
            if std::fs::read_to_string(&target).ok().as_deref() != Some(&fixed) {
                std::fs::write(&target, fixed)?;
            }
            return Ok(target);
        }
        return Ok(path.into());
    }
    let pair = path.with_extension("glsl");
    let digest =
        |p: &Path| -> Result<String> { Ok(format!("{:X}", Sha256::digest(std::fs::read(p)?))) };
    let h = digest(path)?;
    let g = digest(&pair).context("Requires the matching VS Player GLSL file")?;
    let manifest = include_str!("../shaders/pairs.txt");
    ensure!(
        manifest
            .lines()
            .any(|line| line.split_whitespace().eq([h.as_str(), g.as_str()])),
        "Unsupported HLSL. Only verified VS Player pairs and packed MoeSR are supported"
    );
    eprintln!("VS Player HLSL pair -> {}", pair.display());
    Ok(pair)
}

pub struct Decoder {
    child: Option<Child>,
    lib: Option<crate::ffdec::LibDecoder>,
    yuv: Vec<u16>,
    yuv_len: usize,
    done: bool,
    errors: Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>,
    remaining: Option<u64>,
    p010: bool,
    chroma: Vec<u16>,
}

/// FFmpeg input-side decoder selection for STSR's planning and processing
/// decoders. Hardware names use FFmpeg's generic hwaccel dispatch; on hosts
/// without the matching device FFmpeg returns a concrete startup error.
pub fn stsr_decode_args(backend: &str) -> Vec<&'static str> {
    match backend {
        "auto" if !cfg!(windows) => vec!["-hwaccel", "auto"],
        "auto" | "d3d11va" => vec!["-hwaccel", "d3d11va"],
        "d3d12va" => vec!["-hwaccel", "d3d12va"],
        "amf" => vec!["-hwaccel", "amf"],
        "vulkan" => vec!["-hwaccel", "vulkan"],
        "qsv" => vec!["-hwaccel", "qsv"],
        "nvdec" | "cuda" => vec!["-hwaccel", "cuda"],
        "software" => vec!["-threads:v", "16"],
        _ => vec![],
    }
}

impl Decoder {
    pub fn start(
        opts: &Args,
        source: &Source,
        shader: Option<&Path>,
        scale: usize,
    ) -> Result<Self> {
        Self::start_at(opts, source, shader, scale, opts.seek)
    }

    /// Native 4:2:0 10-bit decode (no chroma upsampling, no 16-bit
    /// expansion). Only valid for yuv420p10 SDR sources; callers convert
    /// needed frames themselves.
    pub fn start_420(opts: &Args, source: &Source) -> Result<Self> {
        Self::spawn(opts, source, None, 1, opts.seek, true)
    }

    /// Native 4:2:0 packed software decode for the RIFE Vulkan path.  Forces
    /// the in-process libavcodec shim (571 fps measured on 1080p HEVC) even
    /// when STSR's default hardware option is selected.
    pub fn start_420_fast(opts: &Args, source: &Source) -> Result<Self> {
        Self::spawn(opts, source, None, 1, opts.seek, true)
    }

    /// Native 4:2:0 10-bit decode starting at an overridden seek timestamp.
    pub fn start_420_at(opts: &Args, source: &Source, seek: Option<f64>) -> Result<Self> {
        Self::spawn(opts, source, None, 1, seek, true)
    }

    /// Like `start`, but overrides the input seek timestamp. Used by STSR's
    /// parallel window decoders to start independent FFmpeg processes at an
    /// exact decoded-frame boundary without touching the shared arguments.
    pub fn start_at(
        opts: &Args,
        source: &Source,
        shader: Option<&Path>,
        scale: usize,
        seek: Option<f64>,
    ) -> Result<Self> {
        Self::spawn(opts, source, shader, scale, seek, false)
    }

    fn spawn(
        opts: &Args,
        source: &Source,
        shader: Option<&Path>,
        scale: usize,
        seek: Option<f64>,
        packed420: bool,
    ) -> Result<Self> {
        let remaining = if shader.is_some() && opts.rife.is_none() {
            opts.frames
        } else {
            None
        };
        // Optional in-process decode: bypass FFmpeg's stdout pipe (which caps
        // delivery at ~200 fps) by calling libavcodec directly through the
        // small ffdec_shim DLL. Enabled with STSR_FFDEC=1 for native 4:2:0
        // STSR decodes; falls back to the FFmpeg CLI on any setup problem.
        let software_420 = packed420 && (opts.rife_vk || opts.direct());
        let use_shim = packed420
            && crate::ffdec::wanted()
            && (matches!(opts.stsr_decode.as_str(), "software" | "d3d11va" | "auto") || software_420);
        if use_shim && crate::ffdec::available() {
            // Native 420 goes directly to the Vulkan planner. Avoid the
            // GPU download and P010 deinterleave unless explicitly requested.
            let hw = !software_420 && opts.stsr_decode == "d3d11va";
            ensure!(
                !source.rgb && source.matrix == "709",
                "native 4:2:0 decode requires a non-RGB bt709 source"
            );
            let threads = if hw {
                0
            } else {
                std::env::var("STSR_FFDEC_THREADS")
                    .ok()
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(16)
            };
            let start = seek.filter(|s| *s > 0.0).unwrap_or(0.0);
            let lib = crate::ffdec::LibDecoder::open(&std::path::absolute(&opts.input)?, start, hw, threads)
                .with_context(|| format!("Open in-process {} decoder", if hw { "D3D11VA" } else { "software" }))?;
            eprintln!("STSR in-process decoder: {}", if hw { "D3D11VA" } else { "software" });
            let yuv_len = source.w * source.h * 3 / 2;
            return Ok(Self {
                child: None,
                lib: Some(lib),
                yuv: vec![0; yuv_len],
                yuv_len,
                done: false,
                errors: None,
                remaining,
                p010: hw && !opts.stsr,
                chroma: if hw && opts.stsr { vec![0; yuv_len / 3] } else { Vec::new() },
            });
        }
        // Native 420 with a D3D11VA hardware decoder: keep frames on GPU,
        // download as P010 and convert to packed yuv420p10le. Hardware decode
        // plus download sustains ~500 fps on the 780M when the conversion
        // filter gets enough threads.
        let hw420 = packed420
            && !software_420
            && matches!(opts.stsr_decode.as_str(), "d3d11va" | "auto");
        let mut cmd = ff_tool("ffmpeg");
        cmd.args(["-nostdin", "-v", "error", "-noautorotate"]);
        // Keep filter threading modest for software decode: STSR can run
        // several window decoders at once. The hardware download/conversion
        // filter is the hot path for hw420 and needs multiple threads.
        let filter_threads = if hw420 {
            std::env::var("STSR_HWFILTER_THREADS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(8)
        } else if opts.rife_reuse {
            // Reuse mode's zscale/bit-expansion filter is the decode hot path.
            8
        } else {
            2
        };
        cmd.args(["-filter_threads", &filter_threads.to_string()]);
        if !opts.stsr && !opts.decode_bench {
            cmd.arg("-noauto_conversion_filters");
        }
        if opts.stsr || opts.decode_bench {
            cmd.args(stsr_decode_args(&opts.stsr_decode));
        }
        if hw420 {
            cmd.args(["-hwaccel_output_format", "d3d11"]);
        }
        if let Some(seconds) = seek {
            cmd.args(["-ss", &seconds.to_string()]);
        }
        cmd.arg("-i")
            .arg(std::path::absolute(&opts.input)?)
            .args(["-map", "0:V:0", "-an", "-sn", "-dn"]);
        let mut vf = if packed420 {
            ensure!(
                !source.rgb && source.matrix == "709",
                "native 4:2:0 decode requires a non-RGB bt709 source"
            );
            if hw420 {
                // P010 keeps 10-bit codes in the high bits; convert to the
                // software decoder's low-bit yuv420p10le layout.
                "hwdownload,format=p010le,format=yuv420p10le".to_string()
            } else {
                "setparams=range=limited:colorspace=bt709:color_trc=bt709:color_primaries=bt709,format=yuv420p10le".to_string()
            }
        } else if source.rgb {
            "scale=out_color_matrix=bt709:out_range=limited:flags=spline+accurate_rnd+full_chroma_int,format=yuv444p16le".to_string()
        } else {
            format!(
                "zscale=matrixin={}:matrix=709:range=limited,format=yuv444p16le",
                source.matrix
            )
        };
        vf.push_str(
            ",setparams=range=limited:colorspace=bt709:color_trc=bt709:color_primaries=bt709",
        );
        if let Some(path) = shader {
            let path = std::path::absolute(path)?;
            let name = path
                .file_name()
                .and_then(|x| x.to_str())
                .context("Invalid shader filename")?;
            ensure!(
                !name.contains(['\'', ';', ',', '[', ']', ':', '\\']),
                "Shader filename contains FFmpeg separators"
            );
            cmd.current_dir(path.parent().context("Missing shader directory")?);
            vf.push_str(&format!(",libplacebo=w={}:h={}:format=yuv444p16le:dithering=none:custom_shader_path='{name}'",source.w*scale,source.h*scale));
        }
        if opts.lanczos && (opts.plain || !cfg!(windows)) {
            vf.push_str(",libplacebo=w=iw*2:h=ih*2:upscaler=lanczos:format=yuv444p16le:dithering=none");
        }
        if let Some(limit) = remaining {
            cmd.args(["-frames:v", &limit.to_string()]);
        }
        // Native 4:2:0 10-bit needs no filtergraph at all: the HEVC stream is
        // already yuv420p10le, so skipping -vf removes a per-frame filter
        // copy (~6 MB x 1440 frames) from the decode thread.
        if !packed420 || hw420 {
            cmd.args(["-vf", &vf]);
        }
        cmd.args([
            "-fps_mode",
            "passthrough",
            "-threads:v",
            "2",
            "-pix_fmt",
            if packed420 { "yuv420p10le" } else { "yuv444p16le" },
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null())
            .spawn()
            .context("Start FFmpeg decoder")?;
        // libplacebo 遇到坏着色器时可能记录错误后关闭滤镜，FFmpeg 仍然正常退出。
        let mut pipe = child.stderr.take().unwrap();
        let errors = Some(std::thread::spawn(move || {
            let mut first = Vec::new();
            (&mut pipe).take(4096).read_to_end(&mut first)?;
            std::io::copy(&mut pipe, &mut std::io::sink())?;
            Ok(first)
        }));
        let yuv_len = if packed420 {
            source.w * source.h * 3 / 2
        } else {
            3 * source.w * source.h * scale * scale
        };
        Ok(Self {
            child: Some(child),
            lib: None,
            yuv: vec![0; yuv_len],
            yuv_len,
            done: false,
            errors,
            remaining,
            p010: false,
            chroma: Vec::new(),
        })
    }

    fn finish(&mut self) -> Result<()> {
        self.done = true;
        let Some(child) = self.child.as_mut() else {
            return Ok(());
        };
        let status = child.wait()?;
        let errors = self
            .errors
            .take()
            .unwrap()
            .join()
            .map_err(|_| anyhow::anyhow!("Decoder monitor failed"))??;
        ensure!(
            status.success() && errors.is_empty(),
            "FFmpeg decoder {status}: {}",
            String::from_utf8_lossy(&errors)
        );
        Ok(())
    }

    pub fn read(&mut self) -> Result<Option<Vec<f32>>> {
        Ok(self.read_yuv()?.map(to_rgb))
    }

    pub fn read_yuv(&mut self) -> Result<Option<&[u16]>> {
        if self.done {
            return Ok(None);
        }
        let mut frame = std::mem::take(&mut self.yuv);
        let got = self.read_into(&mut frame);
        self.yuv = frame;
        if !got? {
            return Ok(None);
        }
        Ok(Some(&self.yuv))
    }

    /// Fill `frame` with the next decoded frame. Handles both the in-process
    /// shim and the FFmpeg CLI pipe path, including the frame-count limit.
    pub(crate) fn read_into(&mut self, frame: &mut [u16]) -> Result<bool> {
        if self.done {
            return Ok(false);
        }
        if frame.len() != self.yuv_len {
            anyhow::bail!("decoder frame buffer size mismatch");
        }
        let ok = if let Some(lib) = self.lib.as_mut() {
            match lib.next_into(frame)? {
                Some(meta) => {
                    if meta.p010 && !self.p010 && !self.chroma.is_empty() {
                        // Vulkan texture graphs consume planar 10-bit codes.
                        let (y, uv) = frame.split_at_mut(self.yuv_len * 2 / 3);
                        unpack_p010(y, uv, &mut self.chroma);
                        uv.copy_from_slice(&self.chroma);
                    } else {
                        ensure!(meta.p010 == self.p010, "decoder frame format changed");
                    }
                    true
                }
                None => {
                    self.done = true;
                    false
                }
            }
        } else {
            let bytes = bytemuck::cast_slice_mut(frame);
            let pipe = self.child.as_mut().unwrap().stdout.as_mut().unwrap();
            let first = pipe.read(bytes)?;
            if first == 0 {
                self.finish()?;
                false
            } else {
                pipe.read_exact(&mut bytes[first..])
                    .context("Incomplete YUV frame")?;
                true
            }
        };
        if ok && let Some(n) = &mut self.remaining {
            *n -= 1;
            if *n == 0 {
                self.finish()?;
            }
        }
        Ok(ok)
    }

    /// Read one frame and transfer the existing buffer to the caller instead
    /// of copying it. A zeroed scratch buffer is prepared for the next read;
    /// this trades one memcpy of the full 12 MiB P010 frame for allocator
    /// zero-fill that can often be satisfied lazily by the OS.
    pub fn read_yuv_owned(&mut self) -> Result<Option<Vec<u16>>> {
        if self.done {
            return Ok(None);
        }
        let mut frame = std::mem::take(&mut self.yuv);
        self.yuv = vec![0; frame.len()];
        if !self.read_into(&mut frame)? {
            self.yuv = frame;
            return Ok(None);
        }
        Ok(Some(frame))
    }

    /// Read one frame into a caller-supplied buffer, returning its ownership
    /// with the decoded data. Used by STSR's windowed decoder to recycle
    /// decoded frame buffers between windows instead of allocating and
    /// freeing a 4-6 MB Vec per frame.
    pub fn read_yuv_owned_with(&mut self, mut frame: Vec<u16>) -> Result<Option<Vec<u16>>> {
        if self.done {
            return Ok(None);
        }
        if frame.len() != self.yuv.len() {
            frame = vec![0; self.yuv.len()];
        }
        if !self.read_into(&mut frame)? {
            self.yuv = frame;
            return Ok(None);
        }
        Ok(Some(frame))
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.done {
            if let Some(child) = self.child.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

// 和全量 RGB 路径相同的稀疏位置。切镜只读原始解码帧，不回读 GPU 张量。
#[cfg(windows)]
pub fn scene_samples(yuv: &[u16]) -> Vec<f32> {
    let n = yuv.len() / 3;
    (0..yuv.len())
        .step_by((yuv.len() / 8192).max(1))
        .map(|i| {
            let j = i % n;
            let y = (yuv[j] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + j] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + j] as f32 - 32768.) * (1. / 57344.);
            match i / n {
                0 => y + 1.5748 * v,
                1 => y - 0.18732427 * u - 0.46812427 * v,
                _ => y + 1.8556 * u,
            }
        })
        .collect()
}

pub(crate) fn to_rgb(yuv: &[u16]) -> Vec<f32> {
    let n = yuv.len() / 3;
    let mut data = vec![0f32; 3 * n];
    let (r, q) = data.split_at_mut(n);
    let (g, b) = q.split_at_mut(n);
    let (y, q) = yuv.split_at(n);
    let (u, v) = q.split_at(n);
    for i in 0..n {
        let l = (y[i] as f32 - 4096.) * (1. / 56064.);
        let u = (u[i] as f32 - 32768.) * (1. / 57344.);
        let v = (v[i] as f32 - 32768.) * (1. / 57344.);
        r[i] = l + 1.5748 * v;
        g[i] = l - 0.18732427 * u - 0.46812427 * v;
        b[i] = l + 1.8556 * u;
    }
    data
}

pub(crate) fn quantize(rgb: &[f32], out: &mut [u16], depth: u8) -> Result<()> {
    ensure!(rgb.len() == out.len(), "Output shape mismatch");
    let n = rgb.len() / 3;
    let (r, q) = rgb.split_at(n);
    let (g, b) = q.split_at(n);
    let (y, q) = out.split_at_mut(n);
    let (u, v) = q.split_at_mut(n);
    let mul = (1u32 << (depth - 8)) as f32;
    let code = |x: f32| (x * mul + 0.5).clamp(0., 256. * mul - 1.) as u16;
    let convert = |start: usize, y: &mut [u16], u: &mut [u16], v: &mut [u16]| {
        let len = y.len();
        let r = &r[start..start + len];
        let g = &g[start..start + len];
        let b = &b[start..start + len];
        let mut finite = true;
        for i in 0..len {
            let l = 0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i];
            finite &= l.is_finite();
            y[i] = code(16. + 219. * l);
            u[i] = code(128. + (224. / 1.8556) * (b[i] - l));
            v[i] = code(128. + (224. / 1.5748) * (r[i] - l));
        }
        finite
    };
    let finite = if n < 3840 * 1080 {
        convert(0, y, u, v)
    } else {
        // At UHD, split the conversion while the renderer prepares the next frame.
        std::thread::scope(|scope| {
            let len = n / 2;
            let (y0, y1) = y.split_at_mut(len);
            let (u0, u1) = u.split_at_mut(len);
            let (v0, v1) = v.split_at_mut(len);
            let a = scope.spawn(|| convert(0, y0, u0, v0));
            convert(len, y1, u1, v1) & a.join().unwrap()
        })
    };
    ensure!(finite, "Non-finite model output");
    Ok(())
}

/// Pack 10-bit YUV444 planes into planar YUV420p10le (Y then U then V),
/// averaging each 2x2 chroma quad with rounding. This is the compact combo
/// transport: 3 bytes per input pixel instead of 6 for C444p16. MoeSR already
/// consumes a 10-bit 4:2:0 source on the real-time path; the standalone 4:4:4
/// pipeline keeps its original C444p16 output.
fn pack_combo_420(src: &[u16], dst: &mut [u16], w: usize, h: usize) -> Result<()> {
    ensure!(w % 2 == 0 && h % 2 == 0, "combo 4:2:0 requires even dimensions");
    let n = w * h;
    ensure!(src.len() == 3 * n && dst.len() == n * 3 / 2, "bad combo 4:2:0 shape");
    dst[..n].copy_from_slice(&src[..n]);
    let cw = w / 2;
    let ch = h / 2;
    let mut off = n;
    for plane in 1..=2 {
        let p = &src[plane * n..(plane + 1) * n];
        for y in 0..ch {
            let r0 = &p[(2 * y) * w..(2 * y + 1) * w];
            let r1 = &p[(2 * y + 1) * w..(2 * y + 2) * w];
            let d = &mut dst[off + y * cw..off + (y + 1) * cw];
            for x in 0..cw {
                d[x] = ((r0[2 * x] as u32
                    + r0[2 * x + 1] as u32
                    + r1[2 * x] as u32
                    + r1[2 * x + 1] as u32
                    + 2)
                    / 4) as u16;
            }
        }
        off += cw * ch;
    }
    Ok(())
}

fn pack_y412(planes: &[u16], packed: &mut [u16]) {
    let n = planes.len() / 3;
    for (i, pixel) in packed.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        pixel.copy_from_slice(&[planes[n+i]<<4, planes[i]<<4, planes[2*n+i]<<4, 0xfff0]);
    }
}

pub struct Output<W: Write> {
    writer: W,
    y412: Option<Vec<u16>>,
    depth: u8,
    discard: bool,
    yuv: Vec<u16>,
    next_tag: &'static str,
    combo420: bool,
    combo_buf: Vec<u16>,
    combo_w: usize,
    combo_h: usize,
    preview: Option<Preview>,
    hdr: Option<crate::hdr::Hdr>,
    neural: Option<crate::graphs::HdrNet>,
    pub count: u64,
}

pub(super) struct Preview {
    path: PathBuf,
    header: String,
    last: Option<std::time::Instant>,
}

impl Preview {
    pub(super) fn new(path: &Path, header: &str) -> Self {
        Self { path: path.to_owned(), header: header.to_owned(), last: None }
    }

    pub(super) fn publish(&mut self, bytes: &[u8]) -> Result<()> {
        if self.last.is_some_and(|t| t.elapsed().as_secs() == 0) {
            return Ok(());
        }
        let tmp = self
            .path
            .with_extension(format!("{}.partial", std::process::id()));
        let mut file = std::fs::File::create_new(&tmp)?;
        let written = file
            .write_all(self.header.as_bytes())
            .and_then(|_| file.write_all(b"FRAME\n"))
            .and_then(|_| file.write_all(bytes));
        drop(file);
        if let Err(e) = written.and_then(|_| std::fs::rename(&tmp, &self.path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        self.last = Some(std::time::Instant::now());
        Ok(())
    }
}

impl<W: Write> Output<W> {
    pub fn new(
        mut writer: W,
        s: &Source,
        scale: usize,
        factor: usize,
        opt: &Args,
        hdr_on_gpu: bool,
    ) -> Result<Self> {
        let depth = opt.depth;
        let (w, h) = (s.w * scale, s.h * scale);
        let combo420 = std::env::var_os("RIFE_COMBO_420").is_some();
        if combo420 {
            ensure!(depth == 10, "RIFE_COMBO_420 requires --depth 10");
        }
        let [num, den] = s.fps;
        let num = num
            .checked_mul(factor as u32)
            .context("Frame rate overflow")?;
        let neural = opt.hdr_model.as_deref()
            .map(|model| crate::graphs::HdrNet::open(model, w, h))
            .transpose()?;
        let tag = if neural.is_some() {
            eprintln!("HDRTVNet++ Ensemble AGCM+LE FP32 -> BT.2020nc PQ");
            " X3FUIHDR=PQ"
        } else if let Some(peak) = opt.hdr_peak {
            eprintln!(
                "SDR -> BT.2020nc PQ limited peak={peak} nit via {}",
                if hdr_on_gpu { "Vulkan" } else { "CPU" }
            );
            " X3FUIHDR=PQ"
        } else {
            ""
        };
        let header = if combo420 {
            format!(
                "RIFEP01010 W{w} H{h} F{num}:{den} C420p10 XCOLORRANGE=LIMITED{tag}\n"
            )
        } else {
            format!(
                "YUV4MPEG2 W{w} H{h} F{num}:{den} Ip A{}:{} C444p{depth} XCOLORRANGE=LIMITED{tag}\n",
                s.sar[0], s.sar[1]
            )
        };
        let raw = opt.y412;
        if !raw && !opt.discard {
            writer.write_all(header.as_bytes())?;
        }
        Ok(Self {
            writer,
            y412: raw.then(|| vec![0; w*h*4]),
            depth,
            discard: opt.discard,
            yuv: vec![0; w * h * 3],
            next_tag: "",
            combo420,
            combo_buf: if combo420 { vec![0; w * h * 3 / 2] } else { Vec::new() },
            combo_w: w,
            combo_h: h,
            neural,
            hdr: opt
                .hdr_peak
                .filter(|_| !hdr_on_gpu)
                .map(|peak| crate::hdr::Hdr::new(peak, w * h * 3)),
            preview: opt.preview_file.as_deref().map(|path| Preview::new(path, &header)),
            count: 0,
        })
    }

    pub fn send(&mut self, frame: &[f32]) -> Result<()> {
        let start = std::time::Instant::now();
        let bits = if self.neural.is_some() || self.hdr.is_some() { 16 } else { self.depth };
        quantize(frame, &mut self.yuv, bits)?;
        if std::env::var_os("FUI_PROFILE").is_some() {
            eprintln!("quantize={:?}", start.elapsed());
        }
        self.flush_frame(None, bits)
    }
    #[cfg(windows)]
    pub fn render_yuv(&mut self, render: impl FnOnce(&mut [u16]) -> Result<()>) -> Result<()> {
        render(&mut self.yuv)?;
        self.flush_frame(None, self.depth)
    }
    pub fn send_16(&mut self, frame: &[u16]) -> Result<()> {
        ensure!(frame.len() == self.yuv.len(), "Bad YUV shape");
        if self.depth == 16 || self.neural.is_some() || self.hdr.is_some() {
            return self.flush_frame(Some(frame), 16);
        }
        match self.depth {
            10 => narrow::<6>(frame, &mut self.yuv),
            12 => narrow::<4>(frame, &mut self.yuv),
            _ => unreachable!(),
        }
        self.flush_frame(None, self.depth)
    }
    fn flush_frame(&mut self, input: Option<&[u16]>, from: u8) -> Result<()> {
        let planes = input.unwrap_or(&self.yuv);
        let mapped = if let Some(net) = &mut self.neural {
            let expanded;
            let planes = if from == 16 { planes } else {
                expanded = planes.iter().map(|&v| v << (16-from)).collect::<Vec<_>>();
                &expanded
            };
            let mut rgb = to_rgb(planes);
            rgb.iter_mut().for_each(|x| *x = x.clamp(0.,1.));
            let pq = net.run(&rgb)?;
            let n = pq.len() / 3;
            let code = |x:f32| (x * (1 << (self.depth-8)) as f32).round() as u16;
            for i in 0..n {
                let (r,g,b) = (pq[i],pq[n+i],pq[n*2+i]);
                let y = 0.2627*r + 0.6780*g + 0.0593*b;
                self.yuv[i] = code(16. + 219.*y);
                self.yuv[n+i] = code(128. + 224.*(b-y)/1.8814);
                self.yuv[n*2+i] = code(128. + 224.*(r-y)/1.4746);
            }
            self.yuv.as_slice()
        } else if let Some(hdr) = &mut self.hdr {
            hdr.map(planes, from, self.depth);
            hdr.pixels.as_slice()
        } else {
            planes
        };
        if let Some(packed) = &mut self.y412 {
            pack_y412(mapped, packed);
            if !self.discard { self.writer.write_all(bytemuck::cast_slice(packed))?; }
            self.count += 1;
            return Ok(());
        }
        let bytes: &[u8] = if self.combo420 && mapped.len() != self.combo_buf.len() {
            pack_combo_420(mapped, &mut self.combo_buf, self.combo_w, self.combo_h)?;
            bytemuck::cast_slice(self.combo_buf.as_slice())
        } else {
            bytemuck::cast_slice(mapped)
        };
        if !self.discard {
            self.writer.write_all(b"FRAME")?;
            if !self.next_tag.is_empty() {
                self.writer.write_all(self.next_tag.as_bytes())?;
            }
            self.writer.write_all(b"\n")?;
            self.next_tag = "";
            self.writer.write_all(bytes)?;
        }
        self.count += 1;
        if !self.discard
            && let Some(p) = &mut self.preview
            && let Err(e) = p.publish(bytes)
        {
            eprintln!("Preview disabled: {e}");
            self.preview = None;
        }
        Ok(())
    }
    pub fn send_yuv(&mut self, planes: &[u16]) -> Result<()> {
        ensure!(planes.len() == self.yuv.len() ||
            (self.combo420 && self.neural.is_none() && self.hdr.is_none()
                && planes.len() == self.combo_buf.len()), "Bad YUV shape");
        self.flush_frame(Some(planes), self.depth)
    }
    /// Optional Y4M frame parameter (leading space included), emitted by the
    /// next send_yuv/send_16 call when non-empty. Used by the streaming
    /// RIFE->STSR bridge to forward reuse hints without changing pixels.
    pub fn set_next_frame_tag(&mut self, tag: &'static str) {
        self.next_tag = tag;
    }
    /// Emit a frame header without a pixel payload. Only used by the combo
    /// protocol for an exact XREUSE_FULL alias; the consumer reconstructs the
    /// pixels from the frame two output positions earlier.
    pub fn send_alias(&mut self, tag: &'static str) -> Result<()> {
        ensure!(self.combo420 || std::env::var_os("RIFE_COMBO_SPARSE_FRAMES").is_some(),
            "alias payload omission requires the combo sparse-frame protocol");
        if !self.discard {
            self.writer.write_all(b"FRAME")?;
            self.writer.write_all(tag.as_bytes())?;
            self.writer.write_all(b"\n")?;
        }
        self.next_tag = "";
        self.count += 1;
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        if !self.discard {
            self.writer.flush()?;
        }
        Ok(())
    }
}

pub(crate) fn unpack_p010(y: &mut [u16], uv: &[u16], planar: &mut [u16]) {
    assert_eq!(uv.len(), planar.len());
    let (u, v) = planar.split_at_mut(uv.len() / 2);
    #[cfg(target_arch = "x86_64")]
    let (yi, ci) = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        unsafe { unpack512(y, uv, u, v) }
    } else if is_x86_feature_detected!("avx2") {
        unsafe { unpack256(y, uv, u, v) }
    } else { (0, 0) };
    #[cfg(not(target_arch = "x86_64"))]
    let (yi, ci) = (0, 0);
    for code in &mut y[yi..] { *code >>= 6; }
    for ((u, v), pair) in u[ci..].iter_mut().zip(&mut v[ci..]).zip(uv[2*ci..].chunks_exact(2)) {
        *u = pair[0] >> 6;
        *v = pair[1] >> 6;
    }
}

// Process complete vectors only. Each chroma pair is one 32-bit lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn unpack512(y: &mut [u16], uv: &[u16], u: &mut [u16], v: &mut [u16]) -> (usize, usize) {
    use std::arch::x86_64::*;
    for block in y.chunks_exact_mut(32) {
        unsafe {
            let p = block.as_mut_ptr().cast();
            _mm512_storeu_si512(p, _mm512_srli_epi16::<6>(_mm512_loadu_si512(p)));
        }
    }
    for ((src, us), vs) in uv.chunks_exact(32).zip(u.chunks_exact_mut(16)).zip(v.chunks_exact_mut(16)) {
        unsafe {
            let x = _mm512_srli_epi16::<6>(_mm512_loadu_si512(src.as_ptr().cast()));
            _mm256_storeu_si256(us.as_mut_ptr().cast(), _mm512_cvtepi32_epi16(x));
            _mm256_storeu_si256(vs.as_mut_ptr().cast(), _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x)));
        }
    }
    (y.len()/32*32, u.len()/16*16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack256(y: &mut [u16], uv: &[u16], u: &mut [u16], v: &mut [u16]) -> (usize, usize) {
    use std::arch::x86_64::*;
    for block in y.chunks_exact_mut(16) {
        unsafe {
            let p = block.as_mut_ptr().cast();
            _mm256_storeu_si256(p, _mm256_srli_epi16::<6>(_mm256_loadu_si256(p)));
        }
    }
    for ((src, us), vs) in uv.chunks_exact(16).zip(u.chunks_exact_mut(8)).zip(v.chunks_exact_mut(8)) {
        unsafe {
            let x = _mm256_srli_epi16::<6>(_mm256_loadu_si256(src.as_ptr().cast()));
            let pair = _mm256_packus_epi32(_mm256_and_si256(x, _mm256_set1_epi32(1023)), _mm256_srli_epi32::<16>(x));
            let planes = _mm256_permute4x64_epi64::<0xd8>(pair);
            _mm_storeu_si128(us.as_mut_ptr().cast(), _mm256_castsi256_si128(planes));
            _mm_storeu_si128(vs.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(planes));
        }
    }
    (y.len()/16*16, u.len()/8*8)
}

fn narrow<const SHIFT: u32>(frame: &[u16], out: &mut [u16]) {
    for (src, dst) in frame.iter().zip(out) {
        *dst = src.saturating_add(1 << (SHIFT - 1)) >> SHIFT;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Requires FFmpeg, ffprobe and a two-frame or longer FUI_TEST_VIDEO"]
    fn borrowed_and_recycled_frames_match() -> Result<()> {
        use clap::Parser;
        let path = std::env::var_os("FUI_TEST_VIDEO").context("Missing FUI_TEST_VIDEO")?;
        let opt = Args::try_parse_from([std::ffi::OsString::from("enhance"), "--input".into(), path])?;
        let src = Source::probe(&opt.input)?;
        let mut a = Decoder::start(&opt, &src, None, 1)?;
        let mut b = Decoder::start(&opt, &src, None, 1)?;
        let mut buf = Vec::new();
        for _ in 0..2 {
            let frame = a.read_yuv()?.context("Missing borrowed frame")?;
            buf = b.read_yuv_owned_with(buf)?.context("Missing recycled frame")?;
            assert_eq!(frame.len(), src.w * src.h * 3);
            assert!(frame == buf);
        }
        Ok(())
    }

    #[test]
    fn large_planar_conversion_keeps_the_odd_tail_and_reports_invalid_pixels() {
        let n = 3840 * 1080 + 1;
        let mut rgb = vec![0.; 3 * n];
        for plane in rgb.chunks_mut(n) {
            plane[n / 2..].fill(1.);
        }
        let mut yuv = vec![0; 3 * n];
        quantize(&rgb, &mut yuv, 12).unwrap();
        assert!(yuv[..n / 2].iter().all(|&x| x == 256));
        assert!(yuv[n / 2..n].iter().all(|&x| x == 3760));
        assert!(yuv[n..].iter().all(|&x| x == 2048));
        rgb[0] = f32::NAN;
        assert!(quantize(&rgb, &mut yuv, 12).is_err());
    }

    #[test]
    fn y412_uses_high_twelve_bits_in_uyva_order() {
        let mut packed = [0; 8];
        pack_y412(&[16, 4095, 2048, 2, 256, 1], &mut packed);
        assert_eq!(packed, [0x8000, 0x100, 0x1000, 0xfff0, 0x20, 0xfff0, 0x10, 0xfff0]);
    }
    #[test]
    fn p010_unpack_matches_scalar_for_all_tails() {
        for n in 1..70 {
            let src: Vec<_> = (0..n * 4).map(|i| (i * 7631) as u16).collect();
            let uv = &src[..n * 2];
            let mut y = src.clone();
            let mut planes = vec![0; uv.len()];
            unpack_p010(&mut y, uv, &mut planes);
            assert!(y.iter().zip(&src).all(|(&x,&v)| x == v >> 6));
            for i in 0..n {
                assert_eq!(planes[i], uv[2*i] >> 6);
                assert_eq!(planes[i+n], uv[2*i+1] >> 6);
            }
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let mut other = src.clone();
                let mut buf = vec![0; uv.len()];
                let (u, v) = buf.split_at_mut(n);
                let (yi, ci) = unsafe { unpack256(&mut other, uv, u, v) };
                assert_eq!(other[..yi], y[..yi]);
                assert_eq!(u[..ci], planes[..ci]);
                assert_eq!(v[..ci], planes[n..n+ci]);
            }
        }
    }

    #[test]
    fn narrow_rounds_and_saturates() {
        let mut out = [0; 5];
        narrow::<6>(&[0, 31, 32, 4096, 65535], &mut out);
        assert_eq!(out, [0, 0, 1, 64, 1023]);
        narrow::<4>(&[0, 7, 8, 4096, 65535], &mut out);
        assert_eq!(out, [0, 0, 1, 256, 4095]);
    }
    #[cfg(windows)]
    #[test]
    fn cut_samples_preserve_positions() {
        for pixels in [128, 192 * 128, 640 * 360, 1920 * 1080] {
            let source: Vec<u16> = (0..3 * pixels).map(|i| (i * 73 + 19) as u16).collect();
            let full = to_rgb(&source);
            let samples = scene_samples(&source);
            assert!(samples.len() < 16384);
            assert!(
                samples
                    .into_iter()
                    .eq(full.into_iter().step_by((source.len() / 8192).max(1)))
            );
        }
    }
    #[test]
    fn quantization_rejects_non_finite_channels() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(quantize(&[0., 0., value], &mut [0; 3], 12).is_err());
        }
    }

    #[test]
    fn levels() {
        for d in [10, 12, 16] {
            let mut codes = [0; 6];
            quantize(&[0., 1., 0., 1., 0., 1.], &mut codes, d).unwrap();
            assert_eq!(codes, [16, 235, 128, 128, 128, 128].map(|v| v << (d - 8)));
            let rgb = to_rgb(&codes.map(|v| v << (16 - d)));
            assert!((rgb[1] - 1.).abs() < 1e-6);
        }
        assert!(quantize(&[f32::NAN; 3], &mut [0; 3], 10).is_err());
    }
}
