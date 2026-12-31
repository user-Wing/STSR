#![recursion_limit = "256"]

mod compact;
#[cfg(windows)]
mod sequence;
mod graphs;
mod hdr;
mod ffdec;
mod realtime;
#[cfg(windows)]
mod gpuplan;
mod stsr;
#[cfg(windows)]
mod hlsl;
#[cfg(windows)]
mod linalg;
#[cfg(windows)]
mod nvenc;
mod video;
#[cfg(windows)]
mod vsp;
pub mod vulkan;
mod rife_reuse;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use std::{
    io,
    path::{Path, PathBuf},
    time::Instant,
};
use video::{Decoder, Output, Source};

fn cache_dir(name: &str) -> Result<PathBuf> {
    Ok(std::env::current_exe()?.with_file_name("cache").join(name))
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Order {
    RifeFirst,
    SrFirst,
}
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Precision {
    Auto,
    Fp16,
    Fp32,
}

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Stream high-depth video to stdout (Y4M by default). All diagnostics go to stderr."
)]
pub struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    model: Option<PathBuf>,
    /// JSON list of [start_frame, model_path_or_null], null selects Lanczos 2x.
    #[arg(long, conflicts_with_all=["model","lanczos","seek","frames","tile","scale","av1_nvenc","p010","y412","linalg"])]
    sequence: Option<String>,
    #[arg(long, conflicts_with_all=["model","scale","rife"])]
    lanczos: bool,
    #[arg(long)]
    rife: Option<PathBuf>,
    /// Use the native Vulkan RIFE engine (f16 weights/features, f32 accumulation)
    /// instead of the ORT DirectML graph. Currently supports RIFE 4.26 Heavy.
    #[arg(long)]
    rife_vk: bool,
    #[arg(long)]
    scale: Option<usize>,
    #[arg(long, default_value_t = 2)]
    factor: usize,
    #[arg(long, default_value = "rife-first")]
    order: Order,
    #[arg(long, default_value_t = 10)]
    depth: u8,
    #[arg(long, default_value = "auto")]
    precision: Precision,
    #[arg(long)]
    tile: Option<usize>,
    #[arg(long, default_value_t = 0)]
    adapter: usize,
    /// Cut threshold for RIFE and recurrent AnimeSR, 0..1.
    #[arg(long, default_value_t = 0.32)]
    scene_threshold: f32,
    /// Use ordinary Vulkan compute or the original shader without the VSP package.
    #[arg(long)]
    plain: bool,
    /// Require DirectX 12 LinAlg (MoeSR 50K or AnimeVideoV3 2x).
    #[cfg(windows)]
    #[arg(long, conflicts_with_all = ["plain","rife","tile"])]
    linalg: bool,
    /// Raw P010LE, center-sited chroma, no Y4M header.
    #[cfg(windows)]
    #[arg(long, conflicts_with_all = ["preview_file","plain","tile"])]
    p010: bool,
    /// Raw 12-bit Y412 (U,Y,V,A in high bits), no Y4M header.
    #[cfg(windows)]
    #[arg(long, requires = "model", conflicts_with_all = ["p010","av1_nvenc","preview_file","rife","plain","tile"])]
    y412: bool,
    /// Send 10-bit P010 to FFmpeg av1_nvenc on GPU. Outputs IVF on stdout.
    #[cfg(windows)]
    #[arg(long, requires = "model", conflicts_with_all = ["p010","preview_file","plain","tile"])]
    av1_nvenc: bool,
    #[cfg(windows)]
    #[arg(long, requires = "av1_nvenc", default_value_t=4, value_parser=clap::value_parser!(u8).range(1..=7))]
    nvenc_preset: u8,
    #[cfg(windows)]
    #[arg(long, requires = "av1_nvenc", default_value_t=28, value_parser=clap::value_parser!(u8).range(0..=63))]
    nvenc_cq: u8,
    /// SDR to BT.2020 PQ. Target peak in cd/m², Y4M only.
    #[arg(long, value_parser=clap::value_parser!(u16).range(400..=2000))]
    hdr_peak: Option<u16>,
    /// HDRTVNet++ FP32 ensemble, trained PQ output (no extra tone curve).
    #[arg(long, conflicts_with_all=["hdr_peak","av1_nvenc","p010","y412","linalg"])]
    hdr_model: Option<PathBuf>,
    /// Limit the number of output frames.
    #[arg(long)]
    frames: Option<u64>,
    #[arg(long)]
    seek: Option<f64>,
    /// Atomically publish one high-depth Y4M frame at most once per second.
    #[arg(long)]
    preview_file: Option<PathBuf>,
    /// Single-model Real-ESRGAN sparse texture reuse (precomputes a whole-clip plan first).
    #[arg(long, conflicts_with_all = ["sequence", "lanczos", "hdr_peak", "hdr_model", "linalg", "av1_nvenc", "y412"])]
    stsr: bool,
    /// Leaf input-pixel decision block size for hierarchical motion/texture reuse.
    #[arg(long, default_value_t = 32)]
    stsr_block: u32,
    /// Input-luma PSNR threshold (dB) for reusing a leaf block after motion matching.
    #[arg(long, default_value_t = 28.0)]
    stsr_threshold: f32,
    /// Force a full causal refresh when input luma PSNR against the last
    /// full anchor drops below this value (dB). 0 disables age refresh.
    #[arg(long, default_value_t = 32.0)]
    stsr_refresh_psnr: f32,
    /// Integer input-pixel radius for per-block motion search (0 disables motion search).
    #[arg(long, default_value_t = 24)]
    stsr_motion_radius: u32,
    /// Full-frame anchor interval for the drifting-camera affine-warp strategy.
    #[arg(long, default_value_t = 47)]
    stsr_warp_interval: usize,
    /// Experimental non-causal reuse: match a frame against any fully computed
    /// reference frame in the same shot and lookahead window, including future
    /// frames when the camera pans back.
    #[arg(long)]
    stsr_cross_reference: bool,
    /// Experimental real-time hybrid: run this HLSL/VSRHLSL 2x enhancement
    /// shader on selected STSR compute frames instead of the RealESR GPU job.
    #[arg(long)]
    stsr_hybrid_shader: Option<PathBuf>,
    /// Pure shader temporal reuse: plan with STSR and replay this HLSL/VSRHLSL
    /// 2x enhancement shader only on the dirty tiles, keeping intermediate
    /// shader surfaces between frames. No RealESR weights are loaded.
    #[arg(long, conflicts_with = "stsr_hybrid_shader")]
    stsr_shader: Option<PathBuf>,
    /// Optional presentation pacing for windowed STSR output (for example
    /// 23.976023976 for 24000/1001). Zero/omitted keeps unpaced throughput.
    #[arg(long)]
    stsr_pace_fps: Option<f64>,
    /// Optional producer head-start before paced delivery begins. Works with
    /// --stsr-pace-fps to absorb window bursts and keep 24Hz cadence.
    #[arg(long, default_value_t = 0.0)]
    stsr_prebuffer_secs: f64,
    /// Real-time presentation at any chosen --stsr-pace-fps (default 24) with
    /// 1-10 s preloaded inventory. RealESR also gets full-frame priority in
    /// the bounded streaming look-ahead; pure shader reuse uses paced FIFO.
    #[arg(long)]
    stsr_realtime: bool,
    /// Carry the reconstructed previous window's last frame into the next
    /// window plan instead of forcing a full-frame anchor at every boundary.
    #[arg(long)]
    stsr_cross_window: bool,
    /// RIFE 2x output has two temporal phases (original and interpolated).
    /// Plan causal reuse against the same-parity frame two slots earlier, so a
    /// 48 fps stream is compared at the source 24 fps motion step instead of
    /// letting the smaller half-step differences inflate reuse decisions.
    #[arg(long, requires = "rife_combo")]
    stsr_rife_parity: bool,
    /// Online combined pipeline: stream RIFE 4.26 Heavy frames from the
    /// rife-reuse engine process directly into STSR RealESR window planning.
    #[arg(long)]
    rife_combo: bool,
    /// Path to the rife-reuse enhance executable used by --rife-combo.
    #[arg(long, requires = "rife_combo")]
    rife_combo_exe: Option<PathBuf>,
    /// Save the complete precomputed reuse decision and schedule JSON here.
    #[arg(long)]
    stsr_plan_out: Option<PathBuf>,
    /// Load a precomputed plan instead of running preprocessing again.
    #[arg(long)]
    stsr_plan_in: Option<PathBuf>,
    /// Disable temporal reuse; every frame is scheduled through the sparse engine.
    #[arg(long)]
    stsr_no_reuse: bool,
    /// Write end-to-end and stage timing counters as JSON.
    #[arg(long)]
    stsr_report: Option<PathBuf>,
    /// Stop after generating/validating the whole-clip decision and schedule table.
    #[arg(long)]
    stsr_plan_only: bool,
    /// Windowed online planning: decode once, plan each N-frame window on a
    /// lookahead thread while the GPU processes the previous window. 0 = whole-clip plan.
    #[arg(long, default_value_t = 0)]
    stsr_stream_window: usize,
    /// Optional smaller first window to expose the first plan sooner; later
    /// windows use --stsr-stream-window. 0 means same as stream window.
    #[arg(long, default_value_t = 0)]
    stsr_first_window: usize,
    /// Decoder backend for STSR planning and processing:
    /// auto, d3d11va, d3d12va, amf, vulkan, qsv, nvdec/cuda, software.
    #[arg(long, default_value = "d3d11va")]
    stsr_decode: String,
    /// Experimental RIFE 2x temporal reuse: static blocks copy from the
    /// previous frame and RIFE runs only on moving regions.
    #[arg(long)]
    rife_reuse: bool,
    /// Analysis block size (input pixels) for RIFE temporal reuse.
    #[arg(long, default_value_t = 32)]
    rife_reuse_block: u32,
    /// Mean absolute 8-bit luma difference at or below which a block is static.
    #[arg(long, default_value_t = 1.0)]
    rife_reuse_threshold: f32,
    /// Context halo (input pixels) around each moving RIFE region.
    #[arg(long, default_value_t = 32)]
    rife_reuse_halo: u32,
    /// Write RIFE reuse counters and timing breakdown as JSON.
    #[arg(long)]
    rife_reuse_report: Option<PathBuf>,
    /// Skip writing output bytes (timing runs only); header and FRAME markers are omitted.
    #[arg(long)]
    discard: bool,
    /// Decode the input into packed 4:2:0 frames and exit; prints decode throughput.
    #[arg(long)]
    decode_bench: bool,
    /// Force the older FFmpeg yuv444p16 decode path in native Vulkan RIFE mode.
    #[arg(long)]
    rife_vk_full_decode: bool,
    /// Disable packing multiple reuse patches into one RIFE atlas batch.
    #[arg(long)]
    rife_no_atlas: bool,
    /// Plan reuse regions/batches without running RIFE (requires --rife-reuse --rife-vk).
    #[arg(long)]
    rife_plan_only: bool,
}

impl Args {
    fn half(&self) -> bool {
        self.depth < 16 && self.precision != Precision::Fp32
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.).contains(&self.scene_threshold),
            "Scene threshold must be in 0..1"
        );
        #[cfg(windows)]
        ensure!(
            self.hdr_peak.is_none() || !(self.p010 || self.y412 || self.av1_nvenc),
            "HDR mapping requires Y4M output"
        );
        if let Some(path) = &self.preview_file {
            ensure!(!path.exists(), "Preview path must be unused");
        }
        ensure!(
            matches!(self.depth, 10 | 12 | 16),
            "Depth must be 10, 12 or 16"
        );
        ensure!(
            self.depth != 16 || self.precision != Precision::Fp16,
            "16-bit requires FP32"
        );
        ensure!(
            self.scale.is_none_or(|s| (1..=4).contains(&s)),
            "Invalid scale"
        );
        ensure!(
            self.model.is_some() || self.scale.unwrap_or(1) == 1 || self.stsr_shader.is_some(),
            "--scale needs --model"
        );
        ensure!(
            self.model.is_some() || !self.p010 || self.stsr_shader.is_some(),
            "--p010 needs --model (or --stsr-shader for pure shader reuse)"
        );
        ensure!(
            self.rife.is_none() || !self.p010 || self.rife_combo,
            "--p010 with --rife requires --stsr --rife-combo"
        );
        ensure!(
            (2..=8).contains(&self.factor) && self.tile.is_none_or(|t| (16..=4096).contains(&t)),
            "Expected factor 2..8 and tile 16..4096"
        );
        ensure!(
            self.frames != Some(0) && self.seek.is_none_or(|v| v.is_finite() && v >= 0.),
            "Invalid frame limit or seek"
        );
        if self.stsr || self.stsr_plan_in.is_some() || self.stsr_plan_out.is_some() {
            ensure!(self.stsr, "STSR flags require --stsr");
            ensure!(
                self.rife.is_none() || self.rife_combo,
                "--rife with --stsr requires --stsr --rife-combo"
            );
            ensure!(self.p010, "STSR requires --p010");
            ensure!(
                self.model.is_some() || self.stsr_shader.is_some(),
                "STSR needs --model (or --stsr-shader for pure shader reuse)"
            );
            ensure!(
                self.seek.is_none() || self.stsr_stream_window > 0,
                "STSR whole-clip preprocessing expects frame 0; use --stsr-stream-window for --seek"
            );
            ensure!(
                self.stsr_block >= 16 && self.stsr_block.is_multiple_of(16),
                "STSR block size must be a multiple of 16"
            );
            ensure!(
                self.stsr_threshold.is_finite() && self.stsr_threshold <= 80.0 && self.stsr_threshold >= 0.0,
                "Invalid STSR input PSNR threshold"
            );
            ensure!(
                self.stsr_motion_radius <= 64 && self.stsr_warp_interval >= 2,
                "Invalid STSR motion radius or warp interval"
            );
            ensure!(
                (0.0..=60.0).contains(&self.stsr_refresh_psnr),
                "STSR refresh PSNR must be 0..=60 dB"
            );
            ensure!(self.scale == Some(2), "STSR requires --scale 2");
        }
        ensure!(!self.stsr_plan_only || self.stsr, "--stsr-plan-only requires --stsr");
        if self.stsr_stream_window > 0 {
            ensure!(self.stsr, "--stsr-stream-window requires --stsr");
            ensure!(
                (16..=256).contains(&self.stsr_stream_window),
                "--stsr-stream-window must be 16..=256 frames"
            );
            if self.stsr_first_window > 0 {
                ensure!(
                    (16..=self.stsr_stream_window).contains(&self.stsr_first_window),
                    "--stsr-first-window must be 16..=stream-window frames"
                );
            }
            ensure!(
                self.stsr_plan_in.is_none()
                    && self.stsr_plan_out.is_none()
                    && !self.stsr_plan_only,
                "--stsr-stream-window is online and cannot be combined with JSON plan load/save/plan-only"
            );
        }
        ensure!(
            !self.stsr_cross_reference || self.stsr_stream_window > 0,
            "--stsr-cross-reference requires --stsr-stream-window (windowed lookahead)"
        );
        if self.stsr_hybrid_shader.is_some() {
            ensure!(
                self.stsr && self.stsr_stream_window > 0 && !self.stsr_cross_reference,
                "--stsr-hybrid-shader requires windowed STSR and cannot mix with cross-reference DAG yet"
            );
            ensure!(
                self.scale == Some(2) && self.depth == 10 && self.p010,
                "--stsr-hybrid-shader requires --scale 2 --depth 10 --p010"
            );
            ensure!(
                self.stsr_hybrid_shader.as_ref().is_some_and(|p| p.is_file()),
                "--stsr-hybrid-shader file does not exist"
            );
        }
        if let Some(shader) = &self.stsr_shader {
            ensure!(
                self.stsr && self.stsr_stream_window > 0 && !self.stsr_cross_reference,
                "--stsr-shader requires windowed causal STSR (--stsr --stsr-stream-window)"
            );
            ensure!(
                self.scale == Some(2) && self.depth == 10 && self.p010,
                "--stsr-shader requires --scale 2 --depth 10 --p010"
            );
            ensure!(shader.is_file(), "--stsr-shader file does not exist");
        }
        if let Some(fps) = self.stsr_pace_fps {
            ensure!(
                self.stsr && self.stsr_stream_window > 0,
                "--stsr-pace-fps requires windowed STSR"
            );
            ensure!(
                fps.is_finite() && (1.0..=240.0).contains(&fps),
                "--stsr-pace-fps must be finite and in 1..=240"
            );
        }
        if self.stsr_realtime {
            ensure!(
                self.stsr && self.stsr_stream_window > 0,
                "--stsr-realtime requires windowed STSR"
            );
            ensure!(
                !self.stsr_cross_reference && !self.stsr_no_reuse,
                "--stsr-realtime requires causal reuse without --stsr-cross-reference/--stsr-no-reuse"
            );
            ensure!(
                (16..=24).contains(&self.stsr_stream_window),
                "--stsr-realtime requires --stsr-stream-window 16..=24 frames for a bounded sub-second plan chunk"
            );
            let fps = self.stsr_pace_fps.unwrap_or(realtime::REALTIME_FPS);
            ensure!(
                fps.is_finite() && (1.0..=240.0).contains(&fps),
                "--stsr-realtime requires --stsr-pace-fps in 1..=240"
            );
            ensure!(
                self.stsr_prebuffer_secs == 0.0
                    || (realtime::MIN_PRELOAD_SECS..=realtime::MAX_PRELOAD_SECS)
                        .contains(&self.stsr_prebuffer_secs),
                "--stsr-realtime requires --stsr-prebuffer-secs in 1..=10 (0 selects the 2 s default)"
            );
        }
        ensure!(
            self.stsr_prebuffer_secs.is_finite()
                && (0.0..=30.0).contains(&self.stsr_prebuffer_secs)
                && (self.stsr_prebuffer_secs == 0.0
                    || self.stsr_pace_fps.is_some()
                    || self.stsr_realtime),
            "--stsr-prebuffer-secs must be 0..=30 and requires --stsr-pace-fps or --stsr-realtime"
        );
        ensure!(
            !self.stsr_cross_window
                || (self.stsr_stream_window > 0
                    && !self.stsr_cross_reference
                    && !self.stsr_no_reuse),
            "--stsr-cross-window requires windowed causal STSR without cross-reference/no-reuse"
        );
        ensure!(
            !self.stsr_rife_parity
                || (self.rife_combo
                    && !self.stsr_cross_reference
                    && !self.stsr_no_reuse),
            "--stsr-rife-parity requires --rife-combo causal windowed STSR without cross-reference/no-reuse"
        );
        if self.rife_combo {
            ensure!(
                self.stsr && self.stsr_stream_window > 0,
                "--rife-combo requires windowed STSR"
            );
            ensure!(
                self.rife.is_some(),
                "--rife-combo requires --rife <rife4.26.heavy.pkl>"
            );
            ensure!(
                self.rife_combo_exe.as_ref().is_some_and(|p| p.is_file()),
                "--rife-combo requires an existing --rife-combo-exe (the rife-reuse enhance.exe)"
            );
            ensure!(
                self.factor == 2,
                "--rife-combo currently supports --factor 2 only"
            );
            ensure!(
                !self.stsr_cross_reference && !self.stsr_no_reuse,
                "--rife-combo cannot mix with --stsr-cross-reference/--stsr-no-reuse"
            );
        }
        ensure!(
            matches!(
                self.stsr_decode.as_str(),
                "auto" | "d3d11va" | "d3d12va" | "amf" | "vulkan" | "qsv" | "nvdec" | "cuda" | "software"
            ),
            "Unsupported --stsr-decode backend"
        );
        ensure!(
            !self.rife_reuse || self.rife.is_some(),
            "--rife-reuse requires --rife"
        );
        ensure!(
            !self.rife_vk || self.rife.is_some(),
            "--rife-vk requires --rife"
        );
        if self.rife_vk {
            ensure!(
                self.rife.as_ref().is_some_and(|p| p.file_name().is_some_and(|n| {
                    let n = n.to_string_lossy().to_lowercase();
                    n == "rife4.26.pkl" || n == "rife4.26.heavy.pkl"
                })),
                "--rife-vk supports rife4.26.pkl and rife4.26.heavy.pkl weights only"
            );
        }
        ensure!(
            !(self.rife_reuse || self.rife_vk)
                || (self.model.is_none()
                    && self.sequence.is_none()
                    && !self.lanczos
                    && !self.stsr
                    && self.factor == 2
                    && self.hdr_peak.is_none()
                    && self.hdr_model.is_none()
                    && !self.av1_nvenc
                    && !self.p010
                    && !self.y412
                    && !self.linalg),
            "--rife-reuse/--rife-vk is standalone 2x interpolation: no SR/STSR/lanczos/HDR/raw/encoded output"
        );
        ensure!(
            self.rife_reuse || self.rife_vk || self.rife_reuse_report.is_none(),
            "--rife-reuse-report requires --rife-reuse or --rife-vk"
        );
        ensure!(
            !self.rife_plan_only || (self.rife_reuse && self.rife_vk),
            "--rife-plan-only requires --rife-reuse --rife-vk"
        );
        Ok(())
    }
}

enum Sr {
    Direct,
    Anime(Box<graphs::AnimeSr>),
    #[cfg(windows)]
    Hlsl(Box<hlsl::Renderer>),
    Compact(Box<compact::Network>),
    Graph(Box<graphs::Graph>),
    Shader(PathBuf, usize),
}
fn ext(p: &Path) -> String {
    p.extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}

impl Sr {
    fn open(opt: &Args, s: &Source) -> Result<Self> {
        #[cfg(windows)]
        if opt.lanczos && !opt.plain {
            return Ok(Self::Hlsl(Box::new(hlsl::Renderer::lanczos(s.w,s.h,opt.depth)?)));
        }
        let Some(model) = &opt.model else {
            return Ok(Self::Direct);
        };
        let path = if ext(model) == "bin" {
            model.with_extension("param")
        } else {
            model.clone()
        };
        let graph = match ext(&path).as_str() {
            #[cfg(windows)]
            "vsrhlsl" => {
                return Ok(Self::Hlsl(Box::new(hlsl::Renderer::open(
                    &path,
                    s.w,
                    s.h,
                    opt.scale.unwrap_or(2),
                    opt.half(),
                    opt.rife.is_none().then_some(opt.depth),
                )?)));
            }
            "onnx" => path,
            "pth" | "param" | "compact" | "glsl" | "hlsl" => {
                ensure!(
                    !path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .to_lowercase()
                        .starts_with("apisr"),
                    "APISR excluded"
                );
                let pack = if ext(&path) == "compact" {
                    path.clone()
                } else {
                    compact::key(&path)?.with_extension("compact")
                };
                if pack.file_stem().is_some_and(|stem| {
                    stem == "d0f29c8966b53718828bd424bbdc306e7ff0cbf6350beadaf8b5b2500b108548"
                }) {
                    ensure!(opt.scale.unwrap_or(4) == 4, "AnimeSR expects 4x");
                    return Ok(Self::Anime(Box::new(graphs::AnimeSr::open(
                        &path, s.w, s.h,
                    )?)));
                }
                if pack.exists() {
                    return Ok(Self::Compact(Box::new(compact::Network::open(
                        &pack, s.w, s.h, opt,
                    )?)));
                }
                if matches!(ext(&path).as_str(), "glsl" | "hlsl") {
                    let scale = opt.scale.unwrap_or(
                        if path.file_stem().unwrap().to_string_lossy().contains("1x") {
                            1
                        } else {
                            2
                        },
                    );
                    #[cfg(windows)]
                    if opt.half()
                        && scale == 2
                        && !opt.plain
                        && let Some(pkg) = vsp::fused(&path)
                    {
                        return Ok(Self::Hlsl(Box::new(hlsl::Renderer::open(
                            &pkg,
                            s.w,
                            s.h,
                            scale,
                            true,
                            opt.rife.is_none().then_some(opt.depth),
                        )?)));
                    }
                    #[cfg(windows)]
                    if ext(&path) == "hlsl"
                        || !opt.half()
                        || (opt.rife.is_some() && opt.order == Order::RifeFirst)
                    {
                        let hlsl = if ext(&path) == "hlsl" {
                            path.clone()
                        } else {
                            let twin = path.with_extension("hlsl");
                            ensure!(video::shader_file(&twin)? == path, "No matching HLSL file");
                            twin
                        };
                        return Ok(Self::Hlsl(Box::new(hlsl::Renderer::open(
                            &hlsl,
                            s.w,
                            s.h,
                            scale,
                            opt.half(),
                            opt.rife.is_none().then_some(opt.depth),
                        )?)));
                    }
                    ensure!(opt.half(), "libplacebo cannot guarantee FP32");
                    ensure!(
                        opt.rife.is_none() || opt.order == Order::SrFirst,
                        "FFmpeg shader requires --order sr-first"
                    );
                    return Ok(Self::Shader(video::shader_file(&path)?, scale));
                }
                let graph = graphs::sr_cache_path(&pack);
                ensure!(
                    graph.is_file(),
                    "No supported offline pack for {}. See tools/prepare.py, tools/export_sr.py or tools/export_ncnn.py",
                    path.display()
                );
                graph
            }
            _ => bail!("Unsupported model extension"),
        };
        let net = graphs::Graph::open_sr(&graph, s.w, s.h, opt)?;
        ensure!(
            opt.scale.is_none_or(|v| v == net.scale()),
            "ONNX output scale is {}x",
            net.scale()
        );
        Ok(Self::Graph(Box::new(net)))
    }
    fn scale(&self) -> usize {
        match self {
            Self::Compact(m) => m.scale,
            Self::Graph(m) => m.scale(),
            Self::Shader(_, s) => *s,
            Self::Anime(_) => 4,
            #[cfg(windows)]
            Self::Hlsl(h) => h.scale,
            Self::Direct => 1,
        }
    }

    fn attach(self, mut input: Stream, threshold: f32) -> Stream {
        match self {
            Self::Compact(mut m) => Box::new(move || input()?.map(|v| m.run(&v)).transpose()),
            Self::Graph(mut m) => {
                Box::new(move || input()?.map(|v| m.run(&v, None, 0.)).transpose())
            }
            #[cfg(windows)]
            Self::Hlsl(m) => Box::new(move || input()?.map(|v| m.run(&v)).transpose()),
            Self::Anime(mut m) => {
                let (mut prev, mut cur): (Option<Vec<f32>>, Option<Vec<f32>>) = (None, None);
                Box::new(move || {
                    let Some(frame) = (match cur.take() {
                        Some(v) => Some(v),
                        None => input()?,
                    }) else {
                        return Ok(None);
                    };
                    let next = input()?;
                    if prev
                        .as_ref()
                        .is_some_and(|p| scene_cut(p, &frame, threshold))
                    {
                        prev = None;
                        m.reset();
                    }
                    let after = next
                        .as_ref()
                        .filter(|n| !scene_cut(&frame, n, threshold))
                        .unwrap_or(&frame);
                    let out = m.run(prev.as_ref().unwrap_or(&frame), &frame, after)?;
                    prev = Some(frame);
                    cur = next;
                    Ok(Some(out))
                })
            }
            _ => input,
        }
    }
}

type Stream = Box<dyn FnMut() -> Result<Option<Vec<f32>>>>;

fn interpolate(mut input: Stream, mut net: graphs::Graph, factor: usize, threshold: f32) -> Stream {
    let mut cur = None;
    let mut next = None;
    let mut step = 0;
    let mut cut = false;
    Box::new(move || {
        if step == 0 {
            cur = match next.take() {
                None => input()?,
                v => v,
            };
            step = 1;
            return Ok(cur.clone());
        }
        let a = cur.as_deref().context("Missing previous frame")?;
        if step == 1 {
            next = input()?;
            cut = next.as_ref().is_none_or(|b| scene_cut(a, b, threshold));
        }
        let out = if cut {
            a.to_vec()
        } else {
            net.run(a, next.as_deref(), step as f32 / factor as f32)?
        };
        step = (step + 1) % factor;
        Ok(Some(out))
    })
}

fn run(opt: Args) -> Result<()> {
    opt.validate()?;
    let start = Instant::now();
    let source = Source::probe(&opt.input)?;
    if opt.decode_bench {
        let limit = opt.frames.unwrap_or(1200);
        let mut decoder = Decoder::start_420(&opt, &source)?;
        let mut count = 0u64;
        while count < limit {
            let Some(frame) = decoder.read_yuv_owned()? else {
                break;
            };
            std::hint::black_box(&frame);
            count += 1;
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "decode_bench backend={} frames={} elapsed={elapsed:.3}s fps={:.1}",
            opt.stsr_decode,
            count,
            count as f64 / elapsed
        );
        return Ok(());
    }
    #[cfg(windows)]
    if let Some(sequence) = &opt.sequence {
        return sequence::render(&opt, &source, sequence);
    }
    #[cfg(windows)]
    if opt.av1_nvenc {
        ensure!(
            opt.rife.is_none() || opt.order == Order::RifeFirst,
            "Direct NVENC needs --order rife-first"
        );
        ensure!(
            source.sar[0] == source.sar[1],
            "Direct NVENC requires square pixels"
        );
    }
    #[cfg(windows)]
    if opt.linalg {
        return linalg::run(&opt, &source, start);
    }
    if opt.stsr {
        return stsr::run(&opt, &source, start);
    }
    if opt.rife_reuse {
        return rife_reuse::run(&opt, &source, start);
    }
    if opt.rife_vk {
        return rife_reuse::run_native(&opt, &source, start);
    }
    #[cfg(windows)]
    if opt.hdr_model.is_none() && vulkan::stream::try_run(&opt, &source, start)? {
        return Ok(());
    }
    let mut sr = Sr::open(&opt, &source)?;
    let scale = if opt.lanczos {2} else {sr.scale()};
    let factor = if opt.rife.is_some() { opt.factor } else { 1 };
    let first = opt.order == Order::SrFirst;
    let size = if first { scale } else { 1 };
    let rife = opt
        .rife
        .as_ref()
        .map(|p| graphs::Graph::open(p, source.w * size, source.h * size, opt.depth, 0, true))
        .transpose()?;
    let (shader, decoded_scale) = if let Sr::Shader(path, s) = &sr {
        (Some(path.as_path()), *s)
    } else {
        (None, if opt.lanczos && opt.plain {2} else {1})
    };
    let mut decoder = Decoder::start(&opt, &source, shader, decoded_scale)?;
    let mut output = Output::new(io::stdout().lock(), &source, scale, factor, &opt, false)?;
    let limit = opt.frames.unwrap_or(u64::MAX);
    match (&mut sr, &rife) {
        (Sr::Direct | Sr::Shader(..), None) => {
            while output.count < limit {
                let Some(frame) = decoder.read_yuv()? else {
                    break;
                };
                output.send_16(frame)?;
            }
        }
        (Sr::Compact(net), None) => {
            while output.count < limit {
                let Some(frame) = decoder.read_yuv()? else {
                    break;
                };
                output.send_yuv(&net.yuv(frame)?)?;
            }
        }
        #[cfg(windows)]
        (Sr::Hlsl(renderer), None) if renderer.planar => {
            // 在 CPU 读取上一帧之前先提交下一帧。最后一帧必须排空。
            let mut queued = 0;
            while queued < limit {
                let Some(frame) = decoder.read_yuv()? else {
                    break;
                };
                renderer.submit(frame, queued)?;
                queued += 1;
                if queued > 1 {
                    renderer.read(&mut output)?;
                }
            }
            if queued > output.count {
                renderer.read(&mut output)?;
            }
        }
        _ => {
            let raw: Stream = Box::new(move || decoder.read());
            let mut stream = match rife {
                None => sr.attach(raw, opt.scene_threshold),
                Some(net) if first => interpolate(
                    sr.attach(raw, opt.scene_threshold),
                    net,
                    factor,
                    opt.scene_threshold,
                ),
                Some(net) => sr.attach(
                    interpolate(raw, net, factor, opt.scene_threshold),
                    opt.scene_threshold,
                ),
            };
            let profile = std::env::var_os("FUI_PROFILE").is_some();
            while output.count < limit {
                let time = Instant::now();
                let Some(frame) = stream()? else {
                    break;
                };
                let process = time.elapsed();
                output.send(&frame)?;
                if profile {
                    eprintln!(
                        "decode+inference={process:?} output={:?}",
                        time.elapsed() - process
                    );
                }
            }
        }
    }
    ensure!(output.count > 0, "No frames decoded");
    output.finish()?;
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "frames={} elapsed={elapsed:.3}s fps={:.2}",
        output.count,
        output.count as f64 / elapsed
    );
    Ok(())
}

// 低成本切镜判断，阻止黑白场等强跳变之间的伪帧。
fn scene_cut(a: &[f32], b: &[f32], threshold: f32) -> bool {
    let step = (a.len() / 8192).max(1);
    let delta = a
        .iter()
        .zip(b)
        .step_by(step)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>();
    delta > threshold * (a.len().div_ceil(step) as f32)
}

pub fn run_cli() -> Result<()> {
    run(Args::parse())
}
