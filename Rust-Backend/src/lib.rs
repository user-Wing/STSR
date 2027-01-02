#![recursion_limit = "512"]

mod compact;
mod managed;
mod rvh;
pub mod sr_pack;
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
mod reuse;
use reuse::scene_cut;
pub use vulkan::temporal::Temporal;
use vulkan::temporal::Tiled;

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
#[cfg_attr(windows, command(group(
    clap::ArgGroup::new("nvenc_input").args(["model", "rife"]).multiple(true)
)))]
#[command(
    version,
    about = "Stream high-depth video to stdout (Y4M by default). All diagnostics go to stderr."
)]
pub struct Args {
    #[arg(long)]
    input: PathBuf,
    /// Super-resolution model, including BasicVSR++ or SeedVR2 (.vksr or .tvk).
    #[arg(long)]
    model: Option<PathBuf>,
    /// JSON list of [start_frame, model_path_or_null], null selects Lanczos 2x.
    #[arg(long, conflicts_with_all=["model","lanczos","seek","frames","tile","scale","p010"])]
    #[cfg_attr(windows, arg(conflicts_with_all=["av1_nvenc","y412","linalg"]))]
    sequence: Option<String>,
    #[arg(long, conflicts_with_all=["model","scale","rife"])]
    lanczos: bool,
    /// RIFE model or GMFSS / GIMM-VFI graph (.vksr or .tvk, factor 2).
    #[arg(long)]
    rife: Option<PathBuf>,
    /// Use native Vulkan RIFE 4.25/4.26 (FP16 weights/features, FP32 accumulation).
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
    /// 2x Vulkan Compact model for SeedVR2 STSR (default: MoeSR-50K).
    #[arg(long, requires_all = ["stsr","model"])]
    stsr_base: Option<PathBuf>,
    /// Use STSR with a bilinear base, without SeedVR2 content bypass.
    #[arg(long, requires_all = ["stsr","model"], conflicts_with = "stsr_base")]
    seed_no_base: bool,
    /// Do not cache packed nonresident SeedVR2 matrices in a second host buffer.
    #[arg(long, requires = "model")]
    seed_no_host_cache: bool,
    /// Optional narrower GMFSS graph for spatially confined motion.
    #[arg(long, requires_all = ["stsr","rife"])]
    stsr_region: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    adapter: usize,
    /// Cut threshold for interpolation, recurrent AnimeSR and STSR, 0..1.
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
    #[arg(long)]
    p010: bool,
    /// Raw 12-bit Y412 (U,Y,V,A in high bits), no Y4M header.
    #[arg(long, conflicts_with_all = ["preview_file","plain","tile","hdr_peak"])]
    #[cfg_attr(windows, arg(conflicts_with_all = ["p010","av1_nvenc"]))]
    y412: bool,
    /// Direct P010 to NVENC. Legacy AV1 outputs IVF, --nvenc-codec selects NUT.
    #[cfg(windows)]
    #[arg(long, visible_alias = "nvenc-direct", requires = "nvenc_input", conflicts_with_all = ["p010","preview_file","plain","tile","lanczos"])]
    av1_nvenc: bool,
    #[cfg(windows)]
    #[arg(long, requires = "av1_nvenc", value_parser = ["av1_nvenc", "hevc_nvenc"])]
    nvenc_codec: Option<String>,
    #[cfg(windows)]
    #[arg(long, requires = "nvenc_codec", value_name = "KEY=VALUE")]
    nvenc_option: Vec<String>,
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
    #[arg(long, conflicts_with_all=["hdr_peak","p010"])]
    #[cfg_attr(windows, arg(conflicts_with_all=["av1_nvenc","y412","linalg"]))]
    hdr_model: Option<PathBuf>,
    /// Limit the number of output frames.
    #[arg(long)]
    frames: Option<u64>,
    #[arg(long)]
    seek: Option<f64>,
    /// Atomically publish one high-depth Y4M frame at most once per second.
    #[arg(long)]
    preview_file: Option<PathBuf>,
    #[arg(skip)]
    sr_geometry: stsr::backend::Geometry,
    /// Single-frame SR sparse texture reuse (precomputes a whole-clip plan first).
    #[arg(long, conflicts_with_all = ["sequence", "lanczos", "hdr_peak", "hdr_model"])]
    #[cfg_attr(windows, arg(conflicts_with="linalg"))]
    stsr: bool,
    /// Wrap windowed 2x P010 output in planar 10-bit Y4M for the desktop pipe.
    #[arg(long, requires_all = ["stsr","p010","stsr_stream_window"], conflicts_with_all = ["stsr_pace_fps","stsr_realtime","rife_combo","discard","stsr_plan_only"])]
    stsr_y4m: bool,
    /// Reuse unchanged inference windows of a single-frame graph or Compact model (Y4M or direct NVENC).
    #[arg(long, value_name="INPUT_PSNR", requires="model", conflicts_with_all=[
        "stsr","rife","p010","hdr_model","hdr_peak","stsr_no_reuse"
    ])]
    #[cfg_attr(windows, arg(conflicts_with_all=["y412","linalg"]))]
    stsr_tiles: Option<f32>,
    /// Leaf input-pixel decision block size for hierarchical motion/texture reuse.
    #[arg(long, default_value_t = 32)]
    stsr_block: u32,
    /// Input-luma PSNR (dB). Defaults: single frame 42, frame pairs 44,
    /// temporal SR 36, single-frame SeedVR2 without an auxiliary model 55.
    #[arg(long, default_value_t = 42.0, hide_default_value = true, requires = "stsr")]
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
    /// Use RIFE compound prediction and two persistent MoeSR reference images.
    #[arg(long, requires_all = ["stsr_rife_parity", "stsr_cross_window", "stsr_shader"])]
    stsr_rife_inter: bool,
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
    /// Offline 2x Compact SR. Use model outputs on both sides of an intermediate frame.
    #[arg(long, value_name="GAP", value_parser=clap::value_parser!(u8).range(2..=4),
        requires_all=["stsr","model","stsr_stream_window"],
        conflicts_with_all=["stsr_no_reuse","stsr_realtime","stsr_pace_fps","stsr_cross_reference","rife_combo","stsr_shader","stsr_hybrid_shader"])]
    #[cfg_attr(windows, arg(conflicts_with="av1_nvenc"))]
    stsr_bridge: Option<u8>,
    /// Skip per-pixel correction when every cell selects the same computed frame.
    #[arg(long, requires = "stsr_bridge")]
    stsr_bridge_hold: bool,
    /// Fit inclined edges and subpixel motion with local or two-stage scale estimation.
    #[arg(long, value_parser = ["local", "zoom"], requires = "stsr_bridge", conflicts_with = "stsr_bridge_hold")]
    stsr_fit: Option<String>,
    /// Optional smaller first window to expose the first plan sooner; later
    /// windows use --stsr-stream-window. 0 means same as stream window.
    #[arg(long, default_value_t = 0)]
    stsr_first_window: usize,
    /// Decoder backend for STSR planning and processing:
    /// auto, d3d11va, d3d12va, amf, vulkan, qsv, nvdec/cuda, software.
    #[arg(long)]
    #[cfg_attr(windows, arg(default_value = "auto"))]
    #[cfg_attr(not(windows), arg(default_value = "software"))]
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
    /// Override RIFE MAD with per-block luma PSNR in dB.
    #[arg(long, requires = "rife_reuse", conflicts_with = "rife_reuse_threshold")]
    rife_reuse_psnr: Option<f32>,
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
    fn direct(&self) -> bool {
        #[cfg(windows)]
        { self.av1_nvenc }
        #[cfg(not(windows))]
        { false }
    }

    fn half(&self) -> bool {
        self.depth < 16 && self.precision != Precision::Fp32
    }
    fn temporal(&self) -> bool {
        self.model.iter().chain(&self.rife).any(|p| matches!(ext(p).as_str(), "tvk" | "rvh"))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.).contains(&self.scene_threshold),
            "Scene threshold must be in 0..1"
        );

        #[cfg(windows)]
        ensure!(
            self.hdr_peak.is_none() || !(self.y412 || self.av1_nvenc),
            "HDR mapping requires Y4M output"
        );
        ensure!(self.hdr_peak.is_none() || !self.p010, "HDR mapping requires Y4M output");
        if self.stsr_base.is_some() || self.seed_no_base || self.seed_no_host_cache {
            ensure!(self.model.as_deref().is_some_and(|p| ext(p) == "tvk"),
                "SeedVR2 options require a temporal graph");
        }
        if self.temporal() {
            ensure!(!self.rife_vk && !self.rife_reuse && !self.rife_combo && self.stsr_tiles.is_none()
                && self.stsr_shader.is_none() && self.stsr_plan_in.is_none() && self.stsr_plan_out.is_none()
                && self.stsr_stream_window == 0 && !self.stsr_plan_only,
                "Temporal graphs use --stsr without single-frame or RIFE planner flags");
            ensure!(!self.stsr_no_reuse || (self.stsr_base.is_none() && self.stsr_region.is_none()),
                "Full inference cannot use a secondary model");
        }
        if let Some(db) = self.stsr_tiles {
            ensure!((0.0..=80.0).contains(&db), "Invalid tile PSNR");
        }
        if self.direct() && self.stsr {
            ensure!(self.temporal() && self.rife.is_none() && self.stsr_base.is_none()
                && !self.stsr_no_reuse, "Direct window reuse requires standalone temporal SR without an auxiliary model");
        }
        ensure!(self.rife_reuse_psnr.is_none_or(|db| (0.0..=50.0).contains(&db)), "Invalid RIFE PSNR");
        ensure!((0.0..=100.0).contains(&self.stsr_threshold), "Invalid STSR threshold");
        ensure!(!self.y412 || self.depth == 12, "Y412 requires --depth 12");
        if let Some(path) = &self.preview_file {
            ensure!(!self.p010 || self.stsr_y4m, "Raw P010 output cannot be previewed");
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
        if self.p010 && (self.tile.is_some() || self.plain) {
            ensure!(self.model.as_ref().is_some_and(|p| ext(p)=="onnx") && !self.rife_combo,
                    "P010 --tile/--plain requires standalone ONNX SR");
        }
        if (self.stsr && !self.temporal()) || self.stsr_plan_in.is_some() || self.stsr_plan_out.is_some() {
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
        if self.stsr_bridge.is_some() {
            ensure!(self.stsr_stream_window > 0 && !self.temporal() && !self.direct(),
                "--stsr-bridge requires offline Compact SR and a nonzero --stsr-stream-window");
        }
        ensure!(!self.stsr_plan_only || self.stsr, "--stsr-plan-only requires --stsr");
        ensure!(!self.stsr_y4m || self.stsr_stream_window > 0, "Y4M requires windowed STSR");
        if self.stsr_stream_window > 0 {
            let resident = self.direct() && self.stsr_tiles.is_some();
            ensure!(self.stsr || resident, "--stsr-stream-window requires --stsr or direct reuse");
            if resident {
                ensure!(self.stsr_motion_radius <= 64 && self.stsr_warp_interval >= 2
                    && (0.0..=60.0).contains(&self.stsr_refresh_psnr), "Invalid STSR motion or refresh settings");
            }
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
                "--rife-combo requires --rife <rife4.26.heavy.vksr>"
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
                !self.stsr_cross_reference,
                "--rife-combo cannot mix with --stsr-cross-reference"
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
            ensure!(self.depth != 16 && self.precision != Precision::Fp32,
                "Native RIFE uses FP16 and requires depth 10 or 12");
            ensure!(
                self.rife.as_ref().is_some_and(|p| p.file_name().is_some_and(|n| {
                    let n = n.to_string_lossy().to_lowercase();
                    ext(p) == "rifevk" || matches!(n.as_str(), "rife4.26.pkl" | "rife4.26.heavy.pkl" | "rife-vk-426.bin" | "rife-vk-heavy.bin")
                })),
                "Expected a native RIFE VKSR package"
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
                    && (!self.av1_nvenc || (self.rife_vk && !self.rife_reuse && self.rife_reuse_report.is_none()))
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
    Temporal(Box<Tiled>),
    #[cfg(windows)]
    Hlsl(Box<hlsl::Renderer>),
    Compact(Box<compact::Network>),
    Graph(Box<graphs::Graph>),
    Shader(PathBuf, usize),
}
fn ext(p: &Path) -> String {
    let suffix = p
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    // One library extension, with the existing native weight layouts selected
    // by their own magic. No dependence on source names or external caches.
    if suffix == "vksr" {
        use std::io::{Read, Seek, SeekFrom};
        let mut magic = [0; 4];
        if let Ok(mut file) = std::fs::File::open(p) {
            let mut footer = [0; 8];
            if file.seek(SeekFrom::End(-28)).is_ok() && file.read_exact(&mut footer).is_ok()
                && matches!(&footer, b"FUITVK01" | b"FUITVK02") {
                return "tvk".into();
            }
            if file.rewind().is_err() || file.read_exact(&mut magic).is_err() { return suffix; }
            if &magic == b"RIFE" && file.read_exact(&mut magic).is_ok()
                && matches!(&magic, b"VK01" | b"VK02") {
                return "rifevk".into();
            }
            match &magic {
                b"SR01" => return "compact".into(),
                b"SP01" => return "span".into(),
                _ => (),
            }
        }
    }
    suffix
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
            "tvk" => {
                let net = Tiled::open(&path, opt, s.w, s.h, false)?;
                let scale = net.scale;
                ensure!(opt.scale.is_none_or(|v| v == scale), "Temporal output scale is {scale}x");
                return Ok(Self::Temporal(Box::new(net)));
            }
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
            "onnx" | "vksr" => path,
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
                    if opt.half() && !opt.plain && scale == 2 && opt.adapter == 0
                        && let Some(pkg) = vsp::preferred(&path)
                    {
                        match hlsl::Renderer::open(&pkg, s.w, s.h, scale, true,
                            opt.rife.is_none().then_some(opt.depth)) {
                            Ok(r) => return Ok(Self::Hlsl(Box::new(r))),
                            Err(e) => eprintln!("Windows shader unavailable ({e:#}), using Vulkan"),
                        }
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
            "Model output scale is {}x",
            net.scale()
        );
        Ok(Self::Graph(Box::new(net)))
    }
    fn scale(&self) -> usize {
        match self {
            Self::Compact(m) => m.scale,
            Self::Graph(m) => m.scale(),
            Self::Shader(_, s) => *s,
            Self::Temporal(net) => net.scale,
            Self::Anime(_) => 4,
            #[cfg(windows)]
            Self::Hlsl(h) => h.scale,
            Self::Direct => 1,
        }
    }

    fn attach(self, mut input: Stream, threshold: f32) -> Stream {
        match self {
            Self::Temporal(net) => net.attach(input),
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

// The first inference after a skipped cut must discard any temporal references.
type PairFn = Box<dyn FnMut(&[f32], &[f32], f32, bool) -> Result<Vec<f32>>>;

fn interpolate(mut input: Stream, mut infer: PairFn, factor: usize, threshold: f32) -> Stream {
    let mut cur = None;
    let mut next = None;
    let mut step = 0;
    let mut cut = false;
    let mut after_cut = false;
    let mut pair_index = 0;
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
            if cut && std::env::var_os("FUI_PROFILE").is_some() {
                eprintln!("cut_pair={pair_index}");
            }
            pair_index += 1;
        }
        let out = if cut {
            after_cut = true;
            a.to_vec()
        } else {
            infer(
                a,
                next.as_deref().context("Missing next frame")?,
                step as f32 / factor as f32,
                std::mem::take(&mut after_cut),
            )?
        };
        step = (step + 1) % factor;
        Ok(Some(out))
    })
}

fn run(opt: Args) -> Result<()> {
    opt.validate()?;
    let start = Instant::now();
    let source = Source::probe(&opt.input)?;
    if let Some(path) = opt.model.as_deref().filter(|p| ext(p) == "rvh") {
        return rvh::run(&opt, &source, path);
    }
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
    let temporal = opt.temporal();
    if opt.y412 {
        ensure!(temporal || (cfg!(windows) && opt.model.is_some() && opt.rife.is_none()),
            "Y412 needs a supported 2x model or temporal graph");
    }
    if temporal {
        ensure!(!(opt.model.is_some() && opt.rife.is_some()) && !opt.lanczos,
            "Run temporal models separately");
        #[cfg(windows)]
        ensure!(opt.sequence.is_none() && !opt.linalg && !opt.p010,
            "Temporal caches require Vulkan and Y4M, Y412 or direct NVENC output");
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
        ensure!(opt.depth == 10, "NVENC requires --depth 10");
        if opt.rife_vk {
            let path = rife_reuse::vk_weights_path(&opt)?;
            return report(vulkan::rife_net::RifeNet::encode(&path, &opt, &source)?, start);
        }
        if temporal {
            let pair = opt.rife.is_some();
            ensure!(!pair || opt.factor == 2, "Direct interpolation requires --factor 2");
            let path = opt.model.as_ref().or(opt.rife.as_ref()).unwrap();
            let mut net = Tiled::open(path, &opt, source.w, source.h, pair)?;
            ensure!(opt.scale.is_none_or(|s| s == net.scale), "Unexpected temporal scale");
            return report(net.encode(&opt, &source)?, start);
        }
        let model = opt.model.as_deref().context("Direct NVENC requires a Vulkan model")?;
        if !opt.linalg && opt.rife.is_none() {
            match ext(model).as_str() {
                "span" | "stellium" | "a4kvk" => {
                    return report(vulkan::texture::TextureEngine::encode(model, &opt, &source)?, start);
                }
                "vksr" => {
                    let mut graph = graphs::Graph::open_sr(model, source.w, source.h, &opt)?;
                    ensure!(opt.scale.is_none_or(|s| s == graph.scale()), "Unexpected Vulkan scale");
                    return report(graph.encode(&opt, &source)?, start);
                }
                "compact" if opt.stsr_tiles.is_some() => {
                    let data = std::fs::read(model)?;
                    let net = compact::Weights::parse(&data, opt.scale)?;
                    if net.scale == 2 && matches!((net.channels, net.native), (64, 2 | 4) | (32, 2))
                        && vulkan::stream::eligible(&opt, &source) && compact::verified(&data)
                    {
                        return report(vulkan::texture::TextureEngine::encode_compact(&net, &opt, &source)?, start);
                    }
                    let mut net = compact::Network::from_pack(&data, source.w, source.h, &opt)?;
                    return report(net.encode(&opt, &source)?, start);
                }
                _ if opt.stsr_tiles.is_some() => bail!("Direct reuse needs a Vulkan SR model"),
                "compact" if !vulkan::stream::eligible(&opt, &source)
                    || {
                        let data = std::fs::read(model)?;
                        let net = compact::Weights::parse(&data, opt.scale)?;
                        net.scale != 2 || !matches!(net.channels, 32 | 64) || !compact::verified(&data)
                    } => {
                    let mut net = compact::Network::open(model, source.w, source.h, &opt)?;
                    return report(net.encode(&opt, &source)?, start);
                }
                _ => (),
            }
        }
    }
    #[cfg(windows)]
    if opt.linalg {
        return linalg::run(&opt, &source, start);
    }
    if opt.stsr && !temporal {
        return stsr::run(opt, &source, start);
    }
    let mut compact_onnx = None;
    if let Some(path) = &opt.model {
        use stsr::backend::{Model, full};
        let kind = ext(path);
        #[cfg(windows)]
        let special_output = opt.y412 || opt.av1_nvenc;
        #[cfg(not(windows))]
        let special_output = false;
        if kind == "span" || (opt.p010 && (matches!(kind.as_str(), "onnx" | "vksr") || !cfg!(windows))) {
            ensure!(!special_output, "Native SPAN requires P010 or planar Y4M");
            let engine = Model::load(&opt, &source)?.open(&opt, &source)?;
            return full(&opt, &source, engine);
        }
        if !special_output && matches!(kind.as_str(), "onnx" | "vksr")
            && let Some(data) = sr_pack::native(&opt, path)? {
            if data.starts_with(b"SR01") {
                compact_onnx = Some(data);
            } else if opt.depth == 10 {
                let span = vulkan::span::Span::parse(&data)?;
                if source.w.is_multiple_of(span.geometry.alignment as usize)
                    && source.h.is_multiple_of(span.down as usize)
                {
                    match Model::Span(span).open(&opt, &source) {
                        Ok(engine) => return full(&opt, &source, engine),
                        Err(e) => eprintln!("Vulkan SPAN unavailable ({e:#}), using the full graph"),
                    }
                }
            }
        }
    }
    if opt.rife_reuse {
        return rife_reuse::run(&opt, &source, start);
    }
    if opt.rife_vk {
        return rife_reuse::run_native(&opt, &source, start);
    }
    #[cfg(windows)]
    if !temporal && opt.stsr_tiles.is_none() && opt.hdr_model.is_none() && vulkan::stream::try_run(&opt, &source, start)? {
        return Ok(());
    }
    let mut sr = if let Some(data) = compact_onnx {
        Sr::Compact(Box::new(compact::Network::from_pack(&data, source.w, source.h, &opt)?))
    } else {
        Sr::open(&opt, &source)?
    };
    if let Some(threshold) = opt.stsr_tiles {
        return stsr::tiles::run(&opt, &source, &mut sr, threshold, start);
    }
    let scale = if opt.lanczos {2} else {sr.scale()};
    let factor = if opt.rife.is_some() { opt.factor } else { 1 };
    let first = opt.order == Order::SrFirst;
    let size = if first { scale } else { 1 };
    let rife = opt
        .rife
        .as_ref()
        .map(|p| -> Result<PairFn> {
            if ext(p) == "tvk" {
                ensure!(factor == 2, "GMFSS / GIMM-VFI supports midpoint interpolation only");
                let mut net = Tiled::open(p, &opt, source.w, source.h, true)?;
                return Ok(Box::new(move |a, b, _, after_cut| {
                    if after_cut {
                        net.reset_pairs();
                    }
                    Ok(net.process(&[a, b])?.remove(0))
                }));
            }
            let mut net = graphs::Graph::open(p, source.w * size, source.h * size, opt.depth, 0, true)?;
            Ok(Box::new(move |a, b, t, _| net.run(a, Some(b), t)))
        })
        .transpose()?;
    let (shader, decoded_scale) = if let Sr::Shader(path, s) = &sr {
        (Some(path.as_path()), *s)
    } else {
        (None, if opt.lanczos && opt.plain {2} else {1})
    };
    let mut decoder = Decoder::start(&opt, &source, shader, decoded_scale)?;
    let limit = opt.frames.unwrap_or(u64::MAX);
    if temporal {
        let recycle = match &mut sr {
            Sr::Temporal(net) => Some(net.recycle()),
            _ => None,
        };
        let frames = std::thread::scope(|scope| -> Result<u64> {
            // A rendezvous keeps decode at most one RGB frame ahead. Dropping
            // the stream releases the reader on early completion or error.
            let (feed, frames) = std::sync::mpsc::sync_channel(0);
            scope.spawn(move || {
                while let Some(frame) = decoder.read().transpose() {
                    let failed = frame.is_err();
                    if feed.send(frame).is_err() || failed { break; }
                }
            });
            let raw: Stream = Box::new(move || frames.recv().ok().transpose());
            let mut stream = match rife {
                Some(net) => interpolate(raw, net, factor, opt.scene_threshold),
                None => sr.attach(raw, opt.scene_threshold),
            };
            // Overlap 4K conversion and writes with the next inference.
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(1);
            let writer = scope.spawn(move || -> Result<u64> {
                let mut out = Output::new(io::stdout().lock(), &source, scale, factor, &opt, false)?;
                for frame in rx {
                    out.send(&frame)?;
                    if let Some(pool) = &recycle {
                        let _ = pool.try_send(frame);
                    }
                }
                out.finish()?;
                Ok(out.count)
            });
            for _ in 0..limit {
                let Some(frame) = stream()? else { break };
                if tx.send(frame).is_err() { break; }
            }
            drop(tx);
            writer.join().map_err(|_| anyhow::anyhow!("Temporal writer panicked"))?
        })?;
        return report(frames, start);
    }
    let mut output = Output::new(io::stdout().lock(), &source, scale, factor, &opt, false)?;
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
            let profile = std::env::var_os("FUI_PROFILE").is_some();
            while output.count < limit {
                let time = Instant::now();
                let Some(frame) = decoder.read_yuv()? else {
                    break;
                };
                output.send_yuv(&net.yuv(frame)?)?;
                if profile {
                    eprintln!("frame={} elapsed={:?}", output.count, time.elapsed());
                }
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
    output.finish()?;
    report(output.count, start)
}

fn report(frames: u64, start: Instant) -> Result<()> {
    ensure!(frames > 0, "No frames decoded");
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!("frames={frames} elapsed={elapsed:.3}s fps={:.2}", frames as f64 / elapsed);
    Ok(())
}

pub fn run_cli() -> Result<()> {
    cli(false)
}

/// 3FUI-RS only loads packages and shaders maintained next to the application.
pub fn run_managed_cli() -> Result<()> {
    cli(true)
}

fn cli(managed: bool) -> Result<()> {
    use clap::{CommandFactory, FromArgMatches, parser::ValueSource};
    let mut command = Args::command();
    if managed {
        command = command
            .mut_arg("model", |a| a.help("Managed VKSR model or bundled shader"))
            .mut_arg("rife", |a| a.help("Managed VKSR interpolation model"))
            .mut_arg("hdr_model", |a| a.hide(true));
    }
    let mut matches = command.get_matches();
    let default_refresh = matches.value_source("stsr_refresh_psnr") == Some(ValueSource::DefaultValue);
    let default_threshold = matches.value_source("stsr_threshold") == Some(ValueSource::DefaultValue);
    let mut opt = Args::from_arg_matches_mut(&mut matches)?;
    if managed {
        let exe = std::env::current_exe()?;
        let root = exe.parent().context("Missing application directory")?;
        managed::validate(&opt, root)?;
        if opt.stsr_shader.as_deref().is_some_and(|p| ext(p) == "glsl") {
            ensure!(opt.model.is_none(), "Choose a single STSR shader");
            opt.model = opt.stsr_shader.take();
        }
        if let Some(model) = opt.model.as_ref() {
            let name = model.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
            if matches!(name.as_str(), "moesr-50k.glsl" | "moesr-50k.hlsl") {
                use sha2::{Digest, Sha256};
                let digest = Sha256::digest(std::fs::read(model)?);
                let expected = if name.ends_with(".glsl") {
                    "7f87bf8b69234b3ff59bf728cc86c0c22362fc3a5f760da8949702fc3312ed76"
                } else {
                    "5ecdfa7cfe1576efcd98f7dc31df96b64fd43b24be43fdc5eeef7103a052ed77"
                };
                ensure!(format!("{digest:x}") == expected, "Unrecognized MoeSR shader");
                opt.model = Some(root.join("Weights/Compact/MoeSR-50K.vksr"));
            } else if name == "anime4k-mode-a.glsl" && (opt.stsr || opt.direct()) {
                let pack = root.join("shaders/Anime4K-A.a4kvk");
                if opt.stsr && !opt.direct() {
                    ensure!(opt.stsr_shader.is_none(), "Choose a single STSR shader");
                    opt.model = None;
                    opt.stsr_shader = Some(pack);
                } else {
                    opt.model = Some(pack);
                }
            }
            #[cfg(windows)]
            if opt.stsr && opt.adapter == 0 && opt.half()
                && let Some(p) = opt.model.as_deref().filter(|p| ext(p) == "glsl")
                && let Some(pkg) = vsp::preferred(p)
            {
                ensure!(opt.stsr_shader.is_none(), "Choose a single STSR shader");
                opt.model = None;
                opt.stsr_shader = Some(pkg);
            }
            ensure!(!opt.stsr || opt.model.as_deref().is_none_or(|p| ext(p) != "glsl"),
                "No sparse Vulkan graph for this shader");
            managed::validate(&opt, root)?;
        }
    }
    // An original frame and a generated midpoint must not share a reuse anchor.
    if opt.rife_combo && !opt.stsr_no_reuse && !opt.stsr_cross_reference {
        opt.stsr_rife_parity = true;
    }
    if !opt.rife_combo && opt.rife.as_deref().is_some_and(|p| ext(p) == "rifevk") {
        opt.rife_vk = true;
    }
    if opt.direct() && opt.stsr && !opt.temporal() && opt.model.is_some() {
        ensure!(opt.stsr_shader.is_none()
            && !opt.stsr_no_reuse && opt.stsr_plan_in.is_none() && opt.stsr_plan_out.is_none()
            && !opt.stsr_plan_only && opt.rife.is_none(), "Direct SR uses an online window plan without a host plan file");
        opt.stsr = false;
        opt.stsr_tiles = Some(opt.stsr_threshold);
    }
    if default_threshold && opt.temporal() {
        opt.stsr_threshold = if opt.model.as_deref().is_some_and(|p| ext(p)=="rvh") {
            46.
        } else if opt.rife.is_some() {
            44.
        } else if opt.seed_no_base {
            55.
        } else {
            36.
        };
    }
    if opt.direct() && opt.stsr_tiles.is_some() {
        if default_refresh { opt.stsr_refresh_psnr = 0.; }
        if opt.stsr_stream_window == 0 { opt.stsr_stream_window = 48; }
        opt.stsr_cross_window = true;
    }
    run(opt)
}

#[cfg(test)]
mod temporal_args {
    use super::*;

    #[test]
    fn cut_resets_only_the_next_inference_even_when_luma_samples_match() {
        let a = vec![0.; 48];
        let mut b = vec![1.; 48];
        // A 4x4 frame has one luma sample at (2,2), unchanged across this cut.
        for i in [10, 26, 42] {
            b[i] = 0.;
        }
        let mut input = [a.clone(), a, b.clone(), b.clone(), b].into_iter();
        let mut stream = interpolate(
            Box::new(move || Ok(input.next())),
            Box::new(|_, _, _, reset| Ok(vec![if reset { 1. } else { 0. }])),
            2,
            0.16,
        );
        let mut flags = Vec::new();
        while let Some(frame) = stream().unwrap() {
            if frame.len() == 1 {
                flags.push(frame[0]);
            }
        }
        assert_eq!(flags, [0., 1., 0.]);
    }

    #[test]
    fn native_rife_rejects_fp32_only_output() {
        let opt = Args::try_parse_from(["enhance","--input","a","--rife","rife4.26.pkl",
            "--rife-vk","--depth","16"]).unwrap();
        assert!(opt.validate().is_err());
    }

    #[test]
    fn seed_base_needs_a_temporal_sr_model_and_stsr() {
        let head = ["enhance", "--input", "input.mkv", "--stsr-base", "light.compact"];
        let parse = |tail: &[&str]| Args::try_parse_from(head.iter().chain(tail));
        assert!(parse(&["--model", "seed.tvk"]).is_err());
        assert!(parse(&["--stsr", "--rife", "gmfss.tvk"]).is_err());
        assert!(parse(&["--stsr", "--model", "other.compact"]).unwrap().validate().is_err());
        assert!(parse(&["--stsr", "--model", "seed.tvk"]).unwrap().validate().is_ok());
    }

    #[test]
    fn bridge_is_explicit_and_offline() {
        let args = ["enhance", "--input", "a", "--stsr", "--model", "b.compact",
            "--p010", "--depth", "10", "--scale", "2", "--stsr-stream-window", "48"];
        let parse = |flags: &[&str]| Args::try_parse_from(args.iter().chain(flags));
        assert!(parse(&[]).unwrap().stsr_bridge.is_none());
        assert!(parse(&["--stsr-bridge", "2"]).unwrap().validate().is_ok());
        assert!(parse(&["--stsr-bridge", "3"]).unwrap().validate().is_ok());
        assert!(parse(&["--stsr-bridge-hold"]).is_err());
        assert!(parse(&["--stsr-bridge", "3", "--stsr-bridge-hold"]).unwrap().validate().is_ok());
        assert!(parse(&["--stsr-bridge", "1"]).is_err());
        assert!(parse(&["--stsr-bridge", "5"]).is_err());
        assert!(parse(&["--stsr-bridge", "4", "--stsr-fit", "zoom"]).unwrap().validate().is_ok());
        assert!(parse(&["--stsr-fit", "local"]).is_err());
        assert!(parse(&["--stsr-bridge", "4", "--stsr-fit", "local", "--stsr-bridge-hold"]).is_err());
        assert!(parse(&["--stsr-bridge", "2", "--stsr-no-reuse"]).is_err());
        assert!(parse(&["--stsr-bridge", "2", "--stsr-realtime"]).is_err());
    }

    #[test]
    fn high_depth_and_reuse_options() {
        let args = ["enhance", "--input", "input.mkv", "--rife", "gmfss.tvk"];
        let parse = |flags: &[&str]| Args::try_parse_from(args.iter().chain(flags));
        assert!(parse(&["--stsr-threshold", "36"]).is_err());
        assert!(parse(&["--stsr", "--stsr-threshold", "NaN"]).unwrap().validate().is_err());
        assert!(parse(&["--y412", "--depth", "10"]).unwrap().validate().is_err());
        assert!(parse(&["--y412", "--depth", "12", "--stsr"]).unwrap().validate().is_ok());
        assert!(parse(&["--depth", "16", "--precision", "fp16"]).unwrap().validate().is_err());
    }
}
