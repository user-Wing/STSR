//! Temporal planning and reconstruction for single-frame super-resolution.
//!
//! Two precomputed strategies are selected per shot from input-luma statistics:
//!   * drifting-camera shots: sparse full-frame anchors; intermediate frames are
//!     produced by an affine (subpixel) warp of the anchor's P010 output;
//!   * other shots: causal block reuse from the previous reconstructed frame with
//!     integer-pixel per-leaf motion search, hierarchical mixed-size reuse tiles,
//!     and model recomputation only for unmatched leaves.
//!
//! Whole-clip and online plans use the same input-space rectangles and reuse
//! tiles. Only the selected region engine interprets the SR model.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::Args;
use crate::reuse::{luma_block_error, psnr_from_mse};
use backend::{Engine, Geometry, Model, Region as RectPlan};
use crate::realtime::{self, JobLane, LiveBuffer};
use crate::video::{Decoder, Source, ff_tool, stsr_decode_args};
use crate::vulkan::texture::{TextureEngine, TextureModel};
use crate::vulkan::warp::GpuWarp;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::mpsc;
use std::time::{Duration, Instant};

mod temporal;
mod history;
mod bridge;
mod fit;
mod track;
#[cfg(windows)]
pub(crate) mod resident;

pub(crate) mod backend;
mod forecast;
pub(crate) mod tiles;

const PLAN_VERSION: u32 = 10;


/// Worker count for CPU planning stages. `STSR_PLAN_WORKERS` optionally caps
/// it so planning does not oversubscribe alongside FFmpeg decoding, shader
/// conversion and tile assembly on the same machine.
fn plan_workers(max: usize) -> usize {
    std::env::var("STSR_PLAN_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4))
        .clamp(1, 16)
        .min(max.max(1))
}

#[inline]
fn luma_mse_psnr(a: &[u16], b: &[u16]) -> f32 {
    let mut sum = 0u64;
    for i in 0..a.len() {
        let d = a[i].abs_diff(b[i]) as u64;
        sum += d * d;
    }
    psnr_from_mse(sum as f64 / a.len() as f64)
}

/// Adjacent-frame luma PSNR for frame pairs inside `[s+1, e)`, evaluated in
/// parallel across frame pairs (this scalar loop was a large serial share of
/// per-window planning).
fn adjacent_luma_psnr(
    luma: &[u16],
    pixels: usize,
    s: usize,
    e: usize,
    workers: usize,
) -> Vec<f32> {
    if e <= s + 1 {
        return Vec::new();
    }
    let count = e - s - 1;
    let workers = workers.clamp(1, count);
    let mut out = vec![0f32; count];
    if workers <= 1 {
        for (k, slot) in out.iter_mut().enumerate() {
            let t = s + 1 + k;
            *slot = luma_mse_psnr(
                &luma[t * pixels..(t + 1) * pixels],
                &luma[(t - 1) * pixels..t * pixels],
            );
        }
        return out;
    }
    let chunk = count.div_ceil(workers);
    std::thread::scope(|scope| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            let base = s + 1 + ci * chunk;
            scope.spawn(move || {
                for (k, slot) in part.iter_mut().enumerate() {
                    let t = base + k;
                    *slot = luma_mse_psnr(
                        &luma[t * pixels..(t + 1) * pixels],
                        &luma[(t - 1) * pixels..t * pixels],
                    );
                }
            });
        }
    });
    out
}
/// Effective pixel-equivalent cost of launching one more patch (two ring clears
/// + 18 matrix dispatches). Based on measured ~2.3 ms per extra small patch.
const PATCH_LAUNCH_EQUIV_PX: u64 = 8000;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReuseTile {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    dx: i32,
    dy: i32,
    /// Per-tile luma DC residual (10-bit code units) applied after copy.
    #[serde(default)]
    dc: i16,
    /// Per-tile multiplicative gain in Q8 (256 = 1.0), fitted on input luma.
    #[serde(default = "one_q8")]
    gain: u16,
    /// Explicit frame reference for cross-frame reuse (earlier or future
    /// fully computed frame). `None` means the previous reconstructed frame.
    #[serde(default)]
    reference: Option<usize>,
}

fn one_q8() -> u16 {
    256
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct WarpSpec {
    anchor: u32,
    a11: f32,
    a12: f32,
    tx: f32,
    a21: f32,
    a22: f32,
    ty: f32,
    /// `Some(2)` selects exact integer-2x nearest replication in both the
    /// GPU shader and CPU fallback. `None` keeps the affine interpolator.
    #[serde(default)]
    integer_zoom: Option<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Affine {
    a11: f64,
    a12: f64,
    tx: f64, // full input pixels, center-parameterized
    a21: f64,
    a22: f64,
    ty: f64,
}

impl Default for Affine {
    fn default() -> Self {
        Self { a11: 1.0, a12: 0.0, tx: 0.0, a21: 0.0, a22: 1.0, ty: 0.0 }
    }
}

impl Affine {
    fn to_spec(self, anchor: u32) -> WarpSpec {
        WarpSpec {
            anchor,
            a11: self.a11 as f32,
            a12: self.a12 as f32,
            tx: self.tx as f32,
            a21: self.a21 as f32,
            a22: self.a22 as f32,
            ty: self.ty as f32,
            integer_zoom: None,
        }
    }
}

/// Polar/SVD view of the 2x2 linear part: (scale, angle, anisotropy).
/// `scale` is sqrt(|det|), `angle` is the rotation from the symmetric part,
/// and anisotropy is (smax-smin)/smax. Near-zero anisotropy gates the
/// similarity-transform interpretation of an affine shot.
fn similarity_metrics(w: &WarpSpec) -> (f32, f32, f32) {
    let (a, b, c, d) = (w.a11, w.a12, w.a21, w.a22);
    let e = (a + d) * 0.5;
    let f = (a - d) * 0.5;
    let g = (b + c) * 0.5;
    let h = (b - c) * 0.5;
    let q = (e * e + h * h).sqrt();
    let r = (f * f + g * g).sqrt();
    let smax = q + r;
    let smin = (q - r).abs();
    let scale = (smax * smin).sqrt();
    let angle = h.atan2(e);
    let anis = if smax.abs() > 1e-8 {
        (smax - smin) / smax
    } else {
        0.0
    };
    (scale, angle, anis)
}

/// True when a drifting shot maps target pixels to anchor pixels at exactly
/// half scale, no rotation/anisotropy, and integer input-pixel translation.
/// The P010 shader then maps every pair of output pixels to one anchor output
/// pixel by floor sampling, with zero additional model inference.
fn integer_zoom_factor(w: &WarpSpec, width: usize, height: usize) -> Option<u8> {
    if !width.is_multiple_of(4) || !height.is_multiple_of(4) {
        return None;
    }
    let (scale, angle, anis) = similarity_metrics(w);
    if anis > 0.005 || angle.abs() > 0.005 || (scale - 0.5).abs() > 0.005 {
        return None;
    }
    if (w.a11 - 0.5).abs() > 0.005
        || (w.a22 - 0.5).abs() > 0.005
        || w.a12.abs() > 0.005
        || w.a21.abs() > 0.005
    {
        return None;
    }
    if (w.tx - w.tx.round()).abs() > 0.125 || (w.ty - w.ty.round()).abs() > 0.125 {
        return None;
    }
    Some(2)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FramePlan {
    index: usize,
    /// Valid rectangles to recompute with the selected SR model (may be empty for full reuse).
    rects: Vec<RectPlan>,
    /// Causal integer-motion blocks copied from the previous reconstructed frame.
    tiles: Vec<ReuseTile>,
    /// Full-frame affine warp of an earlier anchor frame's P010 output.
    warp: Option<WarpSpec>,
    compute_pixels: u64,
    reuse_pixels: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GroupPlan {
    start: usize,
    end: usize,
    frames: Vec<FramePlan>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ShotPlan {
    start: usize,
    end: usize,
    strategy: String,
    adjacent_input_psnr_min: f32,
    adjacent_input_psnr_mean: f32,
    drift_band_fraction: f32,
    warp_interval: usize,
    warp_anchors: Vec<u32>,
    dirty_leaf_fraction: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Plan {
    // Window-local references are only valid with the in-memory inputs.
    #[serde(skip)]
    bridge: Vec<Vec<Option<bridge::Pair>>>,
    #[serde(skip)]
    flow: Vec<Vec<Option<fit::Field>>>,
    version: u32,
    input: String,
    input_sha256: String,
    model_sha256: String,
    width: usize,
    height: usize,
    frames: usize,
    block: u32,
    nx: usize,
    ny: usize,
    threshold: f32,
    motion_radius: u32,
    warp_interval: usize,
    cuts: Vec<usize>,
    keyframes: Vec<usize>,
    groups: Vec<GroupPlan>,
    shots: Vec<ShotPlan>,
    total_pixels: u64,
    compute_pixels: u64,
    reuse_pixels: u64,
    compute_frames: u64,
    full_reuse_frames: u64,
    warp_frames: u64,
    anchor_frames: u64,
    compute_rects: u64,
    physical_patch_pixels: u64,
    full_frame_pixels: u64,
    #[serde(default)]
    cross_reference: bool,
    #[serde(default)]
    cross_reference_replacements: usize,
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| path.display().to_string())?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Constant-cost content fingerprint for arbitrarily long inputs: size plus
/// SHA-256 of 1 MiB sampled at the head, middle and tail. The model still uses
/// the full SHA-256 above.
fn input_fingerprint(path: &Path) -> Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path).with_context(|| path.display().to_string())?;
    let len = file.metadata()?.len();
    let mut hash = Sha256::new();
    hash.update(len.to_le_bytes());
    let want = 1usize << 20;
    let mut buf = vec![0u8; want];
    let offsets = [0u64, len / 2, len.saturating_sub(want as u64)];
    for off in offsets {
        file.seek(SeekFrom::Start(off))?;
        let mut left = (len - off).min(want as u64) as usize;
        let mut at = 0usize;
        while left > 0 {
            let n = file.read(&mut buf[at..at + left])?;
            if n == 0 {
                break;
            }
            at += n;
            left -= n;
        }
        hash.update(&buf[..at]);
    }
    Ok(format!("v9:{len}:{:x}", hash.finalize()))
}

fn decode_luma_full(opt: &Args, source: &Source) -> Result<(Vec<u16>, usize)> {
    let mut cmd = ff_tool("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-noautorotate"])
        .args(stsr_decode_args(&opt.stsr_decode))
        .arg("-i")
    .arg(fs::canonicalize(&opt.input).context("Resolve STSR input")?)
    .args([
        "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", "format=gray10le",
        "-pix_fmt", "gray10le",
    ])
    .args(["-fps_mode", "passthrough"]);
    if let Some(limit) = opt.frames {
        cmd.args(["-frames:v", &limit.to_string()]);
    }
    cmd.args(["-f", "rawvideo", "pipe:1"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .stdin(std::process::Stdio::null());
    let mut child = cmd.spawn().context("Start FFmpeg full-res planning decode")?;
    let mut stderr = child.stderr.take().context("FFmpeg planning stderr")?;
    let err_thread = std::thread::spawn(move || {
        let mut data = Vec::new();
        let _ = stderr.read_to_end(&mut data);
        data
    });
    let mut stdout = child.stdout.take().context("FFmpeg planning stdout")?;
    // Manual fixed-size chunk reads avoid std::process::Command::output()'s
    // pathological growth on multi-gigabyte Windows pipes.
    let mut byte_buf = vec![0u16; 4 << 20];
    let mut luma: Vec<u16> = Vec::new();
    loop {
        let n = {
            let byte_view: &mut [u8] = bytemuck::cast_slice_mut(&mut byte_buf);
            stdout.read(byte_view)?
        };
        if n == 0 {
            break;
        }
        ensure!(n.is_multiple_of(2), "Unaligned gray10le planning chunk");
        luma.extend_from_slice(&byte_buf[..n / 2]);
    }
    let status = child.wait()?;
    let errors = err_thread.join().unwrap_or_default();
    ensure!(
        status.success(),
        "FFmpeg planning decode failed: {}",
        String::from_utf8_lossy(&errors)
    );
    let frame_pixels = source.w * source.h;
    let frame_bytes = frame_pixels * 2;
    ensure!(
        luma.len() >= frame_pixels && luma.len().is_multiple_of(frame_pixels),
        "Unexpected planning luma byte count"
    );
    let frames = luma.len() / frame_pixels;
    let _ = frame_bytes;
    Ok((luma, frames))
}

fn make_coarse_sampled(luma: &[u16], frames: usize, w: usize, h: usize) -> (Vec<u16>, usize, usize) {
    // Point-sampled quarter-resolution luma keeps an exact integer pixel phase:
    // coarse coordinate q corresponds full-res coordinate 4*q.
    let cw = w / 4;
    let ch = h / 4;
    let mut coarse = vec![0u16; frames * cw * ch];
    for t in 0..frames {
        let src = &luma[t * w * h..(t + 1) * w * h];
        let dst = &mut coarse[t * cw * ch..(t + 1) * cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                dst[y * cw + x] = src[(y * 4) * w + x * 4];
            }
        }
    }
    (coarse, cw, ch)
}

fn detect_cuts_coarse(luma: &[u16], frames: usize, w: usize, h: usize) -> Vec<usize> {
    // The motion pyramid already samples exactly the 4x4 grid used by SCD.
    let pixels = w * h;
    let mut cuts = vec![0usize];
    let mut prev_hist = [0u32; 32];
    for (t, frame) in luma.chunks_exact(pixels).enumerate() {
        let mut hist = [0u32; 32];
        for &v in frame {
            hist[(v >> 5) as usize] += 1;
        }
        if t > 0 {
            let hd = prev_hist
                .iter()
                .zip(hist.iter())
                .map(|(&a, &b)| a.abs_diff(b) as u64)
                .sum::<u64>() as f64
                / (2.0 * pixels as f64);
            if hd > 0.16 {
                let prev = &luma[(t - 1) * pixels..t * pixels];
                let mad = frame.iter().zip(prev).map(|(&a, &b)| a.abs_diff(b) as u64).sum::<u64>();
                if mad > 96 * pixels as u64 {
                    cuts.push(t);
                }
            }
        }
        prev_hist = hist;
    }
    // Flash/occlusion confirmation adapted from the local SVT-AV1 SCD
    // (`scd_confirm_candidate` in svt-tritium-src/pd_process.c): an isolated
    // abrupt frame that returns to the old scene on the next frame is a flash,
    // not a cut. True cuts keep the new scene on the following frame.
    let mad_between = |a: usize, b: usize| -> f64 {
        let mut sum = 0u64;
        let mut count = 0u64;
        for y in (0..h).step_by(2) {
            let ra = a * w * h + y * w;
            let rb = b * w * h + y * w;
            for x in (0..w).step_by(2) {
                sum += luma[ra + x].abs_diff(luma[rb + x]) as u64;
                count += 1;
            }
        }
        sum as f64 / count.max(1) as f64
    };
    let raw = cuts.clone();
    cuts.clear();
    cuts.push(0);
    let mut skip_until = 0;
    for &t in raw.iter().skip(1) {
        if t <= skip_until {
            continue;
        }
        let d_pc = mad_between(t - 1, t);
        for future in t + 1..(t + 4).min(frames) {
            let d_pf = mad_between(t - 1, future);
            let d_cf = mad_between(t, future);
            if d_pc > 6.0 && d_pf < 0.55 * d_pc && d_cf > 0.70 * d_pc {
                skip_until = future;
                break;
            }
        }
        if skip_until < t { cuts.push(t); }
    }
    cuts.push(frames);
    cuts
}

fn probe_keyframes(input: &Path, source: &Source, frames: usize) -> Vec<usize> {
    let mut cmd = ff_tool("ffprobe");
    cmd.args([
        "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "csv=p=0",
    ])
    .arg(input);
    let mut out = Vec::new();
    if let Ok(result) = cmd.output()
        && result.status.success()
    {
        for line in String::from_utf8_lossy(&result.stdout).lines() {
            let token = line.trim().trim_end_matches(',').trim();
            if let Ok(sec) = token.parse::<f64>() {
                if sec.is_finite() && sec >= 0.0 {
                    let idx = (sec * source.fps[0] as f64 / source.fps[1] as f64).round() as usize;
                    if idx < frames {
                        out.push(idx);
                    }
                }
            }
        }
    }
    out.push(0);
    out.sort_unstable();
    out.dedup();
    out
}

fn make_groups(cuts: &[usize], keyframes: &[usize], frames: usize) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    for pair in cuts.windows(2) {
        let (start, end) = (pair[0], pair[1].min(frames));
        if start >= end {
            continue;
        }
        let mut at = start;
        for &k in keyframes {
            if k > at && k < end {
                let mut cur = at;
                while cur < k {
                    let stop = (cur + 64).min(k);
                    groups.push((cur, stop));
                    cur = stop;
                }
                at = k;
            }
        }
        let mut cur = at;
        while cur < end {
            let stop = (cur + 64).min(end);
            groups.push((cur, stop));
            cur = stop;
        }
    }
    groups
}

fn rect_work(geometry: Geometry, rects: &[RectPlan], w: u32, h: u32) -> u64 {
    rects
        .iter()
        .map(|r| {
            let (pw, ph) = geometry.dims(r, w, h);
            pw as u64 * ph as u64 + PATCH_LAUNCH_EQUIV_PX
        })
        .sum()
}

fn greedy_merge(geometry: Geometry, mut rects: Vec<RectPlan>, w: u32, h: u32) -> Vec<RectPlan> {
    loop {
        let mut best: Option<(usize, usize, i64, RectPlan)> = None;
        let span = if rects.len() > 128 { 16 } else { rects.len() };
        for i in 0..rects.len() {
            for j in i + 1..(i + 1 + span).min(rects.len()) {
                let (a, b) = (&rects[i], &rects[j]);
                let x = a.x.min(b.x);
                let y = a.y.min(b.y);
                let x2 = (a.x + a.w).max(b.x + b.w);
                let y2 = (a.y + a.h).max(b.y + b.h);
                let merged = RectPlan { x, y, w: x2 - x, h: y2 - y };
                let (aw, ah) = geometry.dims(a, w, h);
                let (bw, bh) = geometry.dims(b, w, h);
                let (mw, mh) = geometry.dims(&merged, w, h);
                let gain = aw as i64 * ah as i64 + bw as i64 * bh as i64
                    - mw as i64 * mh as i64
                    + PATCH_LAUNCH_EQUIV_PX as i64;
                if gain > 0 && best.as_ref().is_none_or(|v| gain > v.2) {
                    best = Some((i, j, gain, merged));
                }
            }
        }
        let Some((i, j, _, merged)) = best else { break };
        rects[i] = merged;
        rects.remove(j);
    }
    rects.sort_by_key(|r| (r.y, r.x));
    rects
}

pub(crate) fn row_run_rects(geometry: Geometry, dirty: &[bool], nx: usize, ny: usize, block: usize, w: usize, h: usize) -> Vec<RectPlan> {
    let mut rects: Vec<RectPlan> = Vec::new();
    let mut open: HashMap<(usize, usize), usize> = HashMap::new();
    for sy in 0..ny {
        let mut next: HashMap<(usize, usize), usize> = HashMap::new();
        let mut sx = 0usize;
        while sx < nx {
            if !dirty[sy * nx + sx] {
                sx += 1;
                continue;
            }
            let x0 = sx;
            while sx < nx && dirty[sy * nx + sx] {
                sx += 1;
            }
            let x1 = sx;
            let x = x0 * block;
            let x2 = (x1 * block).min(w);
            let y2 = ((sy + 1) * block).min(h);
            if let Some(&idx) = open.get(&(x0, x1)) {
                let bottom = rects[idx].y + rects[idx].h;
                rects[idx].h += y2 as u32 - bottom;
                next.insert((x0, x1), idx);
            } else {
                let y = sy * block;
                let idx = rects.len();
                rects.push(RectPlan {
                    x: x as u32,
                    y: y as u32,
                    w: (x2 - x) as u32,
                    h: (y2 - y) as u32,
                });
                next.insert((x0, x1), idx);
            }
        }
        open = next;
    }
    greedy_merge(geometry, rects, w as u32, h as u32)
}

fn component_rects(geometry: Geometry, dirty: &[bool], nx: usize, ny: usize, block: usize, w: usize, h: usize) -> Vec<RectPlan> {
    if !dirty.contains(&true) { return Vec::new(); }
    let mut rows = row_run_rects(geometry, dirty, nx, ny, block, w, h);
    // Only explore the perpendicular direction for fragmented schedules.
    if rows.len() > 1 && std::env::var_os("STSR_LOCAL_REFRESH").is_some() {
        let transposed: Vec<_> = (0..nx).flat_map(|x| (0..ny).map(move |y| dirty[y*nx+x])).collect();
        let cols: Vec<_> = row_run_rects(geometry, &transposed, ny, nx, block, h, w).into_iter()
            .map(|r| RectPlan { x: r.y, y: r.x, w: r.h, h: r.w }).collect();
        if rect_work(geometry, &cols, w as u32, h as u32) < rect_work(geometry, &rows, w as u32, h as u32) {
            rows = cols;
        }
    }
    let mut comp: Vec<RectPlan> = Vec::new();
    let mut seen = vec![false; dirty.len()];
    for sy in 0..ny {
        for sx in 0..nx {
            let s = sy * nx + sx;
            if !dirty[s] || seen[s] {
                continue;
            }
            let mut q = VecDeque::new();
            q.push_back((sx, sy));
            seen[s] = true;
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            while let Some((x, y)) = q.pop_front() {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let xx = x as i32 + dx;
                        let yy = y as i32 + dy;
                        if xx < 0 || yy < 0 || xx >= nx as i32 || yy >= ny as i32 {
                            continue;
                        }
                        let idx = yy as usize * nx + xx as usize;
                        if dirty[idx] && !seen[idx] {
                            seen[idx] = true;
                            q.push_back((xx as usize, yy as usize));
                        }
                    }
                }
            }
            let x = x0 * block;
            let y = y0 * block;
            let x2 = ((x1 + 1) * block).min(w);
            let y2 = ((y1 + 1) * block).min(h);
            comp.push(RectPlan {
                x: x as u32,
                y: y as u32,
                w: (x2 - x) as u32,
                h: (y2 - y) as u32,
            });
        }
    }
    let boxes = greedy_merge(geometry, comp, w as u32, h as u32);
    let mut best = if rect_work(geometry, &boxes, w as u32, h as u32) < rect_work(geometry, &rows, w as u32, h as u32) {
        boxes
    } else {
        rows
    };
    // If the patch-launch overhead makes the sparse schedule more expensive
    // than one contiguous full-frame patch, fall back to a single full patch.
    if rect_work(geometry, &best, w as u32, h as u32) > (w * h) as u64 {
        best = vec![RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 }];
    }
    best
}

fn best_motion(
    cur: &[u16],
    prev: &[u16],
    cur_coarse: &[u16],
    prev_coarse: &[u16],
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    radius: i32,
) -> Option<(i32, i32, f32, i64)> {
    if radius <= 0 {
        return None;
    }
    // Coarse quarter-resolution SAD over shifts in coarse pixels.
    let qx0 = x0 / 4;
    let qy0 = y0 / 4;
    let qx1 = (x1 / 4).min(cw);
    let qy1 = (y1 / 4).min(ch);
    if qx1 <= qx0 || qy1 <= qy0 {
        return None;
    }
    let sr = radius / 4;
    let mut best = (0i32, 0i32, u64::MAX);
    // Clip the search region once. A partial SAD cannot decrease. Retain
    // raster order so a tie always selects the same candidate as full search.
    for dy in -sr.min(qy0 as i32)..=sr.min((ch - qy1) as i32) {
        'coarse: for dx in -sr.min(qx0 as i32)..=sr.min((cw - qx1) as i32) {
            let mut sad = 0u64;
            for y in qy0..qy1 {
                let a = y * cw + qx0;
                let b = (y as i32 + dy) as usize * cw + (qx0 as i32 + dx) as usize;
                let width = qx1 - qx0;
                for (&u, &v) in cur_coarse[a..a+width].iter().zip(&prev_coarse[b..b+width]) {
                    sad += u.abs_diff(v) as u64;
                }
                if sad >= best.2 { continue 'coarse; }
            }
            best = (dx * 4, dy * 4, sad);
        }
    }
    if best.2 == u64::MAX {
        return None;
    }
    // Full-resolution refinement around the coarse candidate using a
    // deterministic 16x16 subsampled grid.
    let step = ((x1 - x0).max(y1 - y0) / 16).max(1);
    let mut best_full = (best.0, best.1, u64::MAX);
    // Test the coarse direction first. Its partial-SAD bound prunes weaker
    // offsets early. Keep raster tie-breaking, including at picture edges.
    const OFFSETS: [i32; 7] = [0, -1, 1, -2, 2, -3, 3];
    for dy in OFFSETS.map(|d| best.1 + d) {
        'refine: for dx in OFFSETS.map(|d| best.0 + d) {
            if dx.abs() > radius || dy.abs() > radius {
                continue;
            }
            let sx0 = x0 as i32 + dx;
            let sy0 = y0 as i32 + dy;
            if sx0 < 0 || sy0 < 0 || sx0 as usize + (x1 - x0) > w || sy0 as usize + (y1 - y0) > h {
                continue;
            }
            let mut sad = 0u64;
            for y in (y0..y1).step_by(step) {
                let a = y * w;
                let by = (sy0 as usize) + (y - y0);
                for x in (x0..x1).step_by(step) {
                    let bx = (sx0 as usize) + (x - x0);
                    sad += cur[a + x].abs_diff(prev[by * w + bx]) as u64;
                }
                if sad > best_full.2 || (sad == best_full.2 && (dy, dx) >= (best_full.1, best_full.0)) {
                    continue 'refine;
                }
            }
            if (sad, dy, dx) < (best_full.2, best_full.1, best_full.0) {
                best_full = (dx, dy, sad);
            }
        }
    }
    if best_full.2 == u64::MAX {
        return None;
    }
    let (mse, dc) = luma_block_error(cur, prev, w, x0, y0, x1, y1, best_full.0, best_full.1)?;
    Some((best_full.0, best_full.1, psnr_from_mse(mse), dc))
}

fn solve6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut piv = col;
        for r in col + 1..6 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let d = a[col][col];
        for c in col..6 {
            a[col][c] /= d;
        }
        b[col] /= d;
        for r in 0..6 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for c in col..6 {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = [0.0; 6];
    x.copy_from_slice(&b);
    Some(x)
}

/// Fit affine target-coarse -> anchor-coarse coordinates on quarter-res luma.
/// Initial guess is the previous target's solution (maps target toward anchor).
fn ecc_affine(anchor: &[u16], target: &[u16], cw: usize, ch: usize, init: Affine) -> Affine {
    let af: Vec<f32> = anchor.iter().map(|&v| v as f32).collect();
    let tf: Vec<f32> = target.iter().map(|&v| v as f32).collect();
    let mut gx = vec![0.0f32; cw * ch];
    let mut gy = vec![0.0f32; cw * ch];
    for y in 1..ch - 1 {
        for x in 1..cw - 1 {
            let i = y * cw + x;
            gx[i] = (af[i + 1] - af[i - 1]) * 0.5;
            gy[i] = (af[i + cw] - af[i - cw]) * 0.5;
        }
    }
    let cx = cw as f64 / 2.0;
    let cy = ch as f64 / 2.0;
    // Fit in coarse-pixel parameterization first (txq = tx_full / 4).
    let mut a11 = init.a11;
    let mut a12 = init.a12;
    let mut txq = init.tx / 4.0;
    let mut a21 = init.a21;
    let mut a22 = init.a22;
    let mut tyq = init.ty / 4.0;
    // Large zoom/rotation chains need more Gauss-Newton steps than small
    // translations; early exit keeps well-conditioned frames inexpensive.
    for _ in 0..30 {
        let mut h = [[0.0f64; 6]; 6];
        let mut g = [0.0f64; 6];
        for y in 2..ch - 2 {
            let dy = y as f64 - cy;
            for x in 2..cw - 2 {
                let dx = x as f64 - cx;
                let sx = cx + a11 * dx + a12 * dy + txq;
                let sy = cy + a21 * dx + a22 * dy + tyq;
                if sx < 1.0 || sy < 1.0 || sx > (cw - 2) as f64 || sy > (ch - 2) as f64 {
                    continue;
                }
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;
                let i = y * cw + x;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let p00 = y0 * cw + x0;
                let p10 = p00 + 1;
                let p01 = p00 + cw;
                let p11 = p01 + 1;
                let val = af[p00] as f64 * w00
                    + af[p10] as f64 * w10
                    + af[p01] as f64 * w01
                    + af[p11] as f64 * w11;
                let vgx = gx[p00] as f64 * w00
                    + gx[p10] as f64 * w10
                    + gx[p01] as f64 * w01
                    + gx[p11] as f64 * w11;
                let vgy = gy[p00] as f64 * w00
                    + gy[p10] as f64 * w10
                    + gy[p01] as f64 * w01
                    + gy[p11] as f64 * w11;
                let r = val - tf[i] as f64;
                let j = [vgx * dx, vgx * dy, vgx, vgy * dx, vgy * dy, vgy];
                for r0 in 0..6 {
                    g[r0] += j[r0] * r;
                    for c0 in 0..6 {
                        h[r0][c0] += j[r0] * j[c0];
                    }
                }
            }
        }
        for i in 0..6 {
            h[i][i] += 1e-4 * (h[i][i] + 1.0);
        }
        let rhs = [-g[0], -g[1], -g[2], -g[3], -g[4], -g[5]];
        let Some(d) = solve6(h, rhs) else { break };
        a11 += d[0];
        a12 += d[1];
        txq += d[2];
        a21 += d[3];
        a22 += d[4];
        tyq += d[5];
        if d.iter().all(|v| v.abs() < 1e-8) {
            break;
        }
    }
    // Near a 2x zoom, Gauss-Newton can converge to the right scale while
    // retaining a ~1 px translation bias. Refine the two translation
    // parameters on a photometric grid before deciding the exact-integer
    // endpoint. Narrowly gated so ordinary affine shots pay nothing.
    if (a11 - 0.5).abs() < 0.03
        && (a22 - 0.5).abs() < 0.03
        && a12.abs() < 0.03
        && a21.abs() < 0.03
    {
        let eval = |tx: f64, ty: f64| -> f64 {
            let mut sum = 0.0f64;
            let mut count = 0u64;
            for y in (2..ch - 2).step_by(2) {
                let dy = y as f64 - cy;
                for x in (2..cw - 2).step_by(2) {
                    let dx = x as f64 - cx;
                    let sx = cx + a11 * dx + a12 * dy + tx;
                    let sy = cy + a21 * dx + a22 * dy + ty;
                    if sx < 1.0 || sy < 1.0 || sx > (cw - 2) as f64 || sy > (ch - 2) as f64 {
                        continue;
                    }
                    let x0 = sx.floor() as usize;
                    let y0 = sy.floor() as usize;
                    let fx = sx - x0 as f64;
                    let fy = sy - y0 as f64;
                    let p00 = y0 * cw + x0;
                    let val = af[p00] as f64 * (1.0 - fx) * (1.0 - fy)
                        + af[p00 + 1] as f64 * fx * (1.0 - fy)
                        + af[p00 + cw] as f64 * (1.0 - fx) * fy
                        + af[p00 + cw + 1] as f64 * fx * fy;
                    let d = val - tf[y * cw + x] as f64;
                    sum += d * d;
                    count += 1;
                }
            }
            if count > 0 { sum / count as f64 } else { f64::INFINITY }
        };
        let base = (txq, tyq);
        let mut best = (base.0, base.1, eval(base.0, base.1));
        for gy in -8..=8 {
            for gx in -8..=8 {
                let t = (base.0 + gx as f64 * 0.25, base.1 + gy as f64 * 0.25);
                let r = eval(t.0, t.1);
                if r < best.2 {
                    best = (t.0, t.1, r);
                }
            }
        }
        let coarse = (best.0, best.1);
        for gy in -8..=8 {
            for gx in -8..=8 {
                let t = (coarse.0 + gx as f64 * 0.03125, coarse.1 + gy as f64 * 0.03125);
                let r = eval(t.0, t.1);
                if r < best.2 {
                    best = (t.0, t.1, r);
                }
            }
        }
        txq = best.0;
        tyq = best.1;
    }
    Affine { a11, a12, tx: txq * 4.0, a21, a22, ty: tyq * 4.0 }
}

fn shot_is_drift(adj_psnr: &[f32]) -> (f32, f32, f32, bool) {
    if adj_psnr.is_empty() {
        return (200.0, 200.0, 0.0, false);
    }
    let minp = adj_psnr.iter().copied().fold(f32::INFINITY, f32::min);
    let mean = adj_psnr.iter().sum::<f32>() / adj_psnr.len() as f32;
    let band = adj_psnr.iter().filter(|&&p| (34.0..=46.0).contains(&p)).count() as f32
        / adj_psnr.len() as f32;
    (minp, mean, band, minp >= 34.0 && mean < 46.0 && band >= 0.8)
}

/// Minimum-compute age policy: keep reusing the causal chain until the
/// current input drifts too far from the last full-compute anchor, then force
/// one full frame refresh. Holds on truly static content pay nothing; fades
/// and slow global changes get bounded cumulative error.
fn causal_refresh_flags(
    luma: &[u16],
    w: usize,
    h: usize,
    s: usize,
    e: usize,
    anchor_psnr: f32,
) -> Vec<bool> {
    let mut flags = vec![false; e - s];
    flags[0] = true;
    if anchor_psnr <= 0.0 {
        return flags;
    }
    let p = w * h;
    let mut last = s;
    for t in s + 1..e {
        let a = &luma[last * p..(last + 1) * p];
        let b = &luma[t * p..(t + 1) * p];
        let prev = &luma[(t - 1) * p..t * p];
        let mut sum = 0u64;
        let mut adjacent = 0u64;
        for i in 0..p {
            let d = a[i].abs_diff(b[i]) as u64;
            sum += d * d;
            let d = b[i].abs_diff(prev[i]) as u64;
            adjacent += d * d;
        }
        let anchor_drift = psnr_from_mse(sum as f64 / p as f64);
        let adjacent_psnr = psnr_from_mse(adjacent as f64 / p as f64);
        // Only smooth low-motion evolution (fade, exposure ramp) needs age
        // refreshes. Fast local animation is handled by block reuse/compute;
        // forcing full anchors there would erase the speedup.
        if anchor_drift < anchor_psnr && adjacent_psnr >= 40.0 {
            flags[t - s] = true;
            last = t;
        }
    }
    flags
}

/// Sparse per-frame mean luma excursion. Real camera drift keeps exposure
/// roughly constant; fades and global lighting ramps change the mean enough
/// that affine geometry alone cannot model the output.
fn shot_brightness_excursion(luma: &[u16], w: usize, h: usize, s: usize, e: usize) -> f32 {
    let pixels = w * h;
    let step = (pixels / 16384).max(1);
    let mean = |t: usize| -> f32 {
        let frame = &luma[t * pixels..(t + 1) * pixels];
        let mut sum = 0u64;
        let mut n = 0u64;
        for i in (0..pixels).step_by(step) {
            sum += frame[i] as u64;
            n += 1;
        }
        sum as f32 / n.max(1) as f32
    };
    if e <= s + 1 {
        return 0.0;
    }
    let mut max_step = 0.0f32;
    let mut prev = mean(s);
    let first = prev;
    for t in s + 1..e {
        let cur = mean(t);
        max_step = max_step.max((cur - prev).abs());
        prev = cur;
    }
    (prev - first).abs().max(max_step * 2.0)
}

fn causal_frame_plan(
    geometry: Geometry,
    t: usize,
    global_index: usize,
    reference_t: usize,
    reference_index: Option<usize>,
    luma: &[u16],
    coarse: &[u16],
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    block: usize,
    threshold: f32,
    motion_radius: u32,
) -> FramePlan {
    let nx = w.div_ceil(block);
    let ny = h.div_ceil(block);
    let len = nx * ny;
    let adaptive = std::env::var_os("STSR_ADAPTIVE").is_some();
    let search_ceiling = std::env::var("STSR_SEARCH_CEILING")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(36.0);
    let no_dc = std::env::var_os("STSR_NO_DC").is_some();
    let use_gain = std::env::var_os("STSR_USE_GAIN").is_some();
    let adaptive_edge = std::env::var("STSR_ADAPTIVE_EDGE")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(4.0);
    let adaptive_dark = std::env::var("STSR_ADAPTIVE_DARK")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2.0);
    let cur = &luma[t * w * h..(t + 1) * w * h];
    let prev = &luma[reference_t * w * h..(reference_t + 1) * w * h];
    let cur_coarse = &coarse[t * cw * ch..(t + 1) * cw * ch];
    let prev_coarse = &coarse[reference_t * cw * ch..(reference_t + 1) * cw * ch];
    let mut reuse = vec![false; len];
    let mut dxs = vec![0i32; len];
    let mut dys = vec![0i32; len];
    let mut dcs = vec![0i16; len];
    let mut gains = vec![256u16; len];
    let mut dirty = vec![false; len];
    let mut compute_pixels = 0u64;
    for by in 0..ny {
        let y0 = by * block;
        let y1 = ((by + 1) * block).min(h);
        for bx in 0..nx {
            let x0 = bx * block;
            let x1 = ((bx + 1) * block).min(w);
            let idx = by * nx + bx;
            let local_threshold = if adaptive {
                // Dark, low-gradient blocks tolerate more reuse; high-contrast
                // edges get a stricter input-PSNR gate. The offset is in dB
                // around the caller's base threshold (0..+4 edge, -2 dark).
                let mut sum = 0i64;
                let mut grad = 0i64;
                let mut n = 0i64;
                for yy in y0..y1 {
                    let row = yy * w;
                    for xx in x0..x1 {
                        let v = cur[row + xx] as i64;
                        sum += v;
                        n += 1;
                        if xx + 1 < x1 {
                            grad += (v - cur[row + xx + 1] as i64).abs();
                        }
                        if yy + 1 < y1 {
                            grad += (v - cur[row + w + xx] as i64).abs();
                        }
                    }
                }
                let mean = sum as f32 / n.max(1) as f32;
                let g = grad as f32 / n.max(1) as f32;
                let dark = ((200.0 - mean) / 200.0).clamp(0.0, 1.0);
                let edge = (g / 8.0).clamp(0.0, 1.0);
                threshold + adaptive_edge * edge - adaptive_dark * dark
            } else {
                threshold
            };
            let start = y0 * w + x0;
            let (sse, mut residual) = history::delta10(
                &cur[start..], &prev[start..], w, x1 - x0, y1 - y0, u64::MAX,
            );
            let mse0 = sse as f64 / ((x1 - x0) * (y1 - y0)) as f64;
            let pin = psnr_from_mse(mse0);
            let (mut dx, mut dy) = (0, 0);
            // Even when zero-motion already clears the reuse gate, low-motion
            // blocks are searched for an integer shift so that a cheap low
            // threshold does not turn into ghosted same-position copying.
            // The ceiling is deliberately independent of the reuse gate.
            let want_motion = pin < search_ceiling;
            if pin >= local_threshold && !want_motion {
                reuse[idx] = true;
            } else if motion_radius > 0
                && let Some((mx, my, mp, dc)) = best_motion(
                    cur,
                    prev,
                    cur_coarse,
                    prev_coarse,
                    w,
                    h,
                    cw,
                    ch,
                    x0,
                    y0,
                    x1,
                    y1,
                    motion_radius as i32,
                )
            {
                let accepted = if pin >= local_threshold {
                    mp >= local_threshold && mp >= pin + 0.5
                } else {
                    mp >= local_threshold
                };
                if accepted {
                    residual = dc;
                    dx = mx;
                    dy = my;
                    reuse[idx] = true;
                } else if pin >= local_threshold {
                    reuse[idx] = true;
                }
            } else if pin >= local_threshold {
                reuse[idx] = true;
            }
            if reuse[idx] {
                dxs[idx] = dx;
                dys[idx] = dy;
                if !no_dc {
                    let n = ((x1 - x0) * (y1 - y0)) as i64;
                    dcs[idx] = (residual as f64 / n as f64).round().clamp(-256.0, 255.0) as i16;
                    if !use_gain { continue; }
                    let mut sx = 0i64;
                    let mut sy = 0i64;
                    let mut sxx = 0i64;
                    let mut sxy = 0i64;
                    for yy in y0..y1 {
                        let prev_y = (yy as i32 + dy) as usize;
                        let row = yy * w;
                        let srow = prev_y * w;
                        for xx in x0..x1 {
                            let prev_x = (xx as i32 + dx) as usize;
                            let a = prev[srow + prev_x] as i64;
                            let b = cur[row + xx] as i64;
                            sx += a;
                            sy += b;
                            sxx += a * a;
                            sxy += a * b;
                        }
                    }
                    let den = n * sxx - sx * sx;
                    if den.abs() > n * 64 {
                        let g = ((n * sxy - sx * sy) as f64 / den as f64).clamp(0.75, 1.5);
                        gains[idx] = (g * 256.0).round() as u16;
                    }
                }
            } else {
                dirty[idx] = true;
                compute_pixels += ((x1 - x0) * (y1 - y0)) as u64;
            }
        }
    }
    // Fast path: the complete frame is reusable at zero motion.
    let all_same_zero = reuse.iter().all(|&r| r) && dxs.iter().all(|&v| v == 0) && dys.iter().all(|&v| v == 0);
    let mut tiles = Vec::new();
    let rects = component_rects(geometry, &dirty, nx, ny, block, w, h);
    if all_same_zero {
        tiles.push(ReuseTile {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
            dx: 0,
            dy: 0,
            dc: (dcs.iter().map(|&v| v as i64).sum::<i64>() as f64 / len as f64)
                .round()
                .clamp(-256.0, 255.0) as i16,
            gain: (gains.iter().map(|&v| v as i64).sum::<i64>() as f64 / len as f64)
                .round()
                .clamp(128.0, 768.0) as u16,
            reference: reference_index,
        });
    } else {
        let mut covered = vec![false; len];
        let mut cells = 1usize;
        while cells * 2 * block <= 256 {
            cells *= 2;
        }
        while cells >= 2 {
            for by0 in (0..ny).step_by(cells) {
                if by0 + cells > ny || (by0 + cells) * block > h {
                    continue;
                }
                for bx0 in (0..nx).step_by(cells) {
                    if bx0 + cells > nx || (bx0 + cells) * block > w {
                        continue;
                    }
                    let base = by0 * nx + bx0;
                    if !reuse[base] {
                        continue;
                    }
                    let dx = dxs[base];
                    let dy = dys[base];
                    let mut ok = true;
                    'check: for yy in by0..by0 + cells {
                        for xx in bx0..bx0 + cells {
                            let i = yy * nx + xx;
                            if covered[i]
                                || !reuse[i]
                                || dxs[i] != dx
                                || dys[i] != dy
                                || dcs[i] != dcs[base]
                                || gains[i] != gains[base]
                            {
                                ok = false;
                                break 'check;
                            }
                        }
                    }
                    if ok {
                        for yy in by0..by0 + cells {
                            for xx in bx0..bx0 + cells {
                                covered[yy * nx + xx] = true;
                            }
                        }
                        tiles.push(ReuseTile {
                            x: (bx0 * block) as u32,
                            y: (by0 * block) as u32,
                            w: (cells * block) as u32,
                            h: (cells * block) as u32,
                            dx,
                            dy,
                            // A merged reuse tile applies one residual to every
                            // pixel. Averaging per-block DC (the old behaviour)
                            // corrupts high-contrast blocks and makes stricter
                            // thresholds non-monotonic in output PSNR.
                            dc: dcs[base],
                            gain: gains[base],
                            reference: reference_index,
                        });
                    }
                }
            }
            cells /= 2;
        }
        for by in 0..ny {
            let y0 = by * block;
            let y1 = ((by + 1) * block).min(h);
            for bx in 0..nx {
                let idx = by * nx + bx;
                if reuse[idx] && !covered[idx] {
                    let x0 = bx * block;
                    let x1 = ((bx + 1) * block).min(w);
                    tiles.push(ReuseTile {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: (x1 - x0) as u32,
                        h: (y1 - y0) as u32,
                        dx: dxs[idx],
                        dy: dys[idx],
                        dc: dcs[idx],
                        gain: gains[idx],
                        reference: reference_index,
                    });
                }
            }
        }
    }
    FramePlan {
        index: global_index,
        rects,
        tiles,
        warp: None,
        compute_pixels,
        reuse_pixels: (w * h) as u64 - compute_pixels.min((w * h) as u64),
    }
}

/// Build tiles/rectangles for a causal frame plan from per-block decisions.
/// Shared by the CPU block analyser and the GPU-plan path.
#[allow(clippy::too_many_arguments)]
fn finalize_causal_frame_plan(
    global_index: usize,
    reference_index: Option<usize>,
    w: usize,
    h: usize,
    block: usize,
    nx: usize,
    ny: usize,
    reuse: &[bool],
    dxs: &[i32],
    dys: &[i32],
    dcs: &[i16],
    gains: &[u16],
    dirty: &[bool],
    compute_pixels: u64,
) -> FramePlan {
    let len = nx * ny;
    // Fast path: the complete frame is reusable at zero motion.
    let all_same_zero = reuse.iter().all(|&r| r) && dxs.iter().all(|&v| v == 0) && dys.iter().all(|&v| v == 0);
    let mut tiles = Vec::new();
    let rects = component_rects(Geometry::default(), dirty, nx, ny, block, w, h);
    if all_same_zero {
        tiles.push(ReuseTile {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
            dx: 0,
            dy: 0,
            dc: (dcs.iter().map(|&v| v as i64).sum::<i64>() as f64 / len as f64)
                .round()
                .clamp(-256.0, 255.0) as i16,
            gain: (gains.iter().map(|&v| v as i64).sum::<i64>() as f64 / len as f64)
                .round()
                .clamp(128.0, 768.0) as u16,
            reference: reference_index,
        });
    } else {
        let mut covered = vec![false; len];
        let mut cells = 1usize;
        while cells * 2 * block <= 256 {
            cells *= 2;
        }
        while cells >= 2 {
            for by0 in (0..ny).step_by(cells) {
                if by0 + cells > ny || (by0 + cells) * block > h {
                    continue;
                }
                for bx0 in (0..nx).step_by(cells) {
                    if bx0 + cells > nx || (bx0 + cells) * block > w {
                        continue;
                    }
                    let base = by0 * nx + bx0;
                    if !reuse[base] {
                        continue;
                    }
                    let dx = dxs[base];
                    let dy = dys[base];
                    let mut ok = true;
                    'check: for yy in by0..by0 + cells {
                        for xx in bx0..bx0 + cells {
                            let i = yy * nx + xx;
                            if covered[i]
                                || !reuse[i]
                                || dxs[i] != dx
                                || dys[i] != dy
                                || dcs[i] != dcs[base]
                                || gains[i] != gains[base]
                            {
                                ok = false;
                                break 'check;
                            }
                        }
                    }
                    if ok {
                        for yy in by0..by0 + cells {
                            for xx in bx0..bx0 + cells {
                                covered[yy * nx + xx] = true;
                            }
                        }
                        tiles.push(ReuseTile {
                            x: (bx0 * block) as u32,
                            y: (by0 * block) as u32,
                            w: (cells * block) as u32,
                            h: (cells * block) as u32,
                            dx,
                            dy,
                            // Keep the exact per-block residual; only merge
                            // blocks that agree on shift, DC and gain.
                            dc: dcs[base],
                            gain: gains[base],
                            reference: reference_index,
                        });
                    }
                }
            }
            cells /= 2;
        }
        for by in 0..ny {
            let y0 = by * block;
            let y1 = ((by + 1) * block).min(h);
            for bx in 0..nx {
                let idx = by * nx + bx;
                if reuse[idx] && !covered[idx] {
                    let x0 = bx * block;
                    let x1 = ((bx + 1) * block).min(w);
                    tiles.push(ReuseTile {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: (x1 - x0) as u32,
                        h: (y1 - y0) as u32,
                        dx: dxs[idx],
                        dy: dys[idx],
                        dc: dcs[idx],
                        gain: gains[idx],
                        reference: reference_index,
                    });
                }
            }
        }
    }
    FramePlan {
        index: global_index,
        rects,
        tiles,
        warp: None,
        compute_pixels,
        reuse_pixels: (w * h) as u64 - compute_pixels.min((w * h) as u64),
    }
}

/// Per-block decision logic using GPU-computed block statistics. Mirrors the
/// scalar `causal_frame_plan` decision rules exactly.
#[allow(clippy::too_many_arguments)]
#[cfg(windows)]
fn causal_frame_plan_from_gpu_stats(
    stats: &[crate::gpuplan::BlockOut],
    frame_stats_index: usize,
    global_index: usize,
    reference_index: Option<usize>,
    w: usize,
    h: usize,
    block: usize,
    nx: usize,
    ny: usize,
    threshold: f32,
    motion_radius: u32,
) -> FramePlan {
    let len = nx * ny;
    let search_ceiling = std::env::var("STSR_SEARCH_CEILING")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(36.0);
    let no_dc = std::env::var_os("STSR_NO_DC").is_some();
    let use_gain = std::env::var_os("STSR_USE_GAIN").is_some();
    let mut reuse = vec![false; len];
    let mut dxs = vec![0i32; len];
    let mut dys = vec![0i32; len];
    let mut dcs = vec![0i16; len];
    let mut gains = vec![256u16; len];
    let mut dirty = vec![false; len];
    let mut compute_pixels = 0u64;
    for by in 0..ny {
        let y0 = by * block;
        let y1 = ((by + 1) * block).min(h);
        for bx in 0..nx {
            let x0 = bx * block;
            let x1 = ((bx + 1) * block).min(w);
            let idx = by * nx + bx;
            let n = ((x1 - x0) * (y1 - y0)) as i64;
            let st = &stats[frame_stats_index * len + idx];
            let pin = psnr_from_mse(st.mse0 as f64 / n as f64);
            let want_motion = pin < search_ceiling;
            let mut reuse_block = false;
            let mut dx = 0i32;
            let mut dy = 0i32;
            let mut use_motion = false;
            if pin >= threshold && !want_motion {
                reuse_block = true;
            } else if motion_radius > 0 && (st.flags & 1) != 0 {
                let mp = psnr_from_mse(st.mse_motion as f64 / n as f64);
                let accepted = if pin >= threshold {
                    mp >= threshold && mp >= pin + 0.5
                } else {
                    mp >= threshold
                };
                if accepted {
                    dx = st.dx;
                    dy = st.dy;
                    reuse_block = true;
                    use_motion = true;
                } else if pin >= threshold {
                    reuse_block = true;
                }
            } else if pin >= threshold {
                reuse_block = true;
            }
            if reuse_block {
                reuse[idx] = true;
                dxs[idx] = dx;
                dys[idx] = dy;
                if !no_dc {
                    let (bma, sx, sy, sxx, sxy) = if use_motion {
                        (st.m_bma, st.m_sx, st.m_sy, st.m_sxx, st.m_sxy)
                    } else {
                        (st.z_bma, st.z_sx, st.z_sy, st.z_sxx, st.z_sxy)
                    };
                    dcs[idx] = ((bma as f64) / n as f64)
                        .round()
                        .clamp(-256.0, 255.0) as i16;
                    if use_gain {
                        let den = n * sxx as i64 - (sx as i64) * (sx as i64);
                        if den.abs() > n * 64 {
                            let g = ((n * sxy as i64 - (sx as i64) * (sy as i64)) as f64
                                / den as f64)
                                .clamp(0.75, 1.5);
                            gains[idx] = (g * 256.0).round() as u16;
                        }
                    }
                }
            } else {
                dirty[idx] = true;
                compute_pixels += n as u64;
            }
        }
    }
    finalize_causal_frame_plan(
        global_index,
        reference_index,
        w,
        h,
        block,
        nx,
        ny,
        &reuse,
        &dxs,
        &dys,
        &dcs,
        &gains,
        &dirty,
        compute_pixels,
    )
}

/// Backward future-reference planner for one causal shot. Every frame may
/// reference a frame strictly later in the decoded window, so edges form a
/// DAG rooted at the last frame. Candidate future references are shortlisted
/// by subsampled coarse-luma agreement (including the next frame) and each
/// shortlist entry is scored with the real per-block motion planner. Non-root
/// references are allowed: the writer assembles frames in descending order.
fn plan_future_cross_shot(
    geometry: Geometry,
    luma: &[u16],
    coarse: &[u16],
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    block: usize,
    threshold: f32,
    motion_radius: u32,
    s: usize,
    e: usize,
    base: usize,
) -> (Vec<FramePlan>, usize) {
    let pixels = w * h;
    let n = e - s;
    let debug = std::env::var_os("STSR_DEBUG_CROSS").is_some();
    let lookahead = std::env::var("STSR_CROSS_LOOKAHEAD")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256)
        .max(2);
    let top_k = std::env::var("STSR_CROSS_TOP_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    // Precompute a small coarse signature per frame (~2k samples).
    let sx = (0..cw).step_by(8).collect::<Vec<_>>();
    let sy = (0..ch).step_by(8).collect::<Vec<_>>();
    let mut sigs = vec![0u16; n * sx.len() * sy.len()];
    for i in 0..n {
        let src = &coarse[(s + i) * cw * ch..(s + i + 1) * cw * ch];
        let dst = &mut sigs[i * sx.len() * sy.len()..(i + 1) * sx.len() * sy.len()];
        let mut k = 0;
        for &y in &sy {
            for &x in &sx {
                dst[k] = src[y * cw + x];
                k += 1;
            }
        }
    }
    let stride = sx.len() * sy.len();
    let mut choices: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
    for pos in 0..n.saturating_sub(1) {
        let t = s + pos;
        let max_r = (t + lookahead).min(e - 1);
        let mut ranked: Vec<(u64, usize)> = (t + 1..=max_r)
            .map(|r| {
                let a = &sigs[pos * stride..(pos + 1) * stride];
                let b = &sigs[(r - s) * stride..(r - s + 1) * stride];
                let mut sad = 0u64;
                for k in 0..stride {
                    sad += a[k].abs_diff(b[k]) as u64;
                }
                (sad, r)
            })
            .collect();
        ranked.sort_unstable();
        choices[pos] = ranked.iter().take(top_k).map(|x| x.1).collect();
    }
    // Candidate references were decided from signatures only, so per-frame
    // motion planning is independent and can use all cores.
    let workers = plan_workers(n);
    let mut results: Vec<Option<(FramePlan, Option<usize>)>> = (0..n).map(|_| None).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|tid| {
                let choices = &choices;
                scope.spawn(move || -> Vec<(usize, FramePlan, Option<usize>)> {
                    let mut local = Vec::new();
                    for pos in (tid..n.saturating_sub(1)).step_by(workers) {
                        let t = s + pos;
                        let mut best = FramePlan {
                            index: base + t,
                            rects: vec![RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 }],
                            tiles: Vec::new(),
                            warp: None,
                            compute_pixels: pixels as u64,
                            reuse_pixels: 0,
                        };
                        let mut chosen_ref = None;
                        for &r in &choices[pos] {
                            let candidate = causal_frame_plan(
                                geometry,
                                t,
                                base + t,
                                r,
                                Some(base + r),
                                luma,
                                coarse,
                                w,
                                h,
                                cw,
                                ch,
                                block,
                                threshold,
                                motion_radius,
                            );
                            if candidate.compute_pixels < best.compute_pixels {
                                chosen_ref = Some(r);
                                best = candidate;
                            }
                        }
                        local.push((pos, best, chosen_ref));
                    }
                    local
                })
            })
            .collect();
        for handle in handles {
            for (pos, plan, chosen) in handle.join().unwrap() {
                results[pos] = Some((plan, chosen));
            }
        }
    });
    results[n - 1] = Some((
        FramePlan {
            index: base + e - 1,
            rects: vec![RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 }],
            tiles: Vec::new(),
            warp: None,
            compute_pixels: pixels as u64,
            reuse_pixels: 0,
        },
        None,
    ));
    let mut references = 0usize;
    let mut plans = Vec::with_capacity(n);
    for (pos, item) in results.into_iter().enumerate() {
        let (plan, chosen) = item.unwrap();
        if chosen.is_some() {
            references += 1;
        }
        if debug {
            eprintln!(
                "STSR future-ref shot {s}..{e} frame {} -> {:?} compute={} candidates={:?}",
                s + pos,
                chosen,
                plan.compute_pixels,
                choices[pos]
            );
        }
        plans.push(plan);
    }
    let total_compute: u64 = plans.iter().map(|p| p.compute_pixels).sum();
    if debug {
        eprintln!(
            "STSR future-ref shot {s}..{e} frames={n} total_compute={total_compute} references={references}"
        );
    }
    (plans, references)
}

/// Parallelize independent affine chains over contiguous frame chunks. Each
/// chunk keeps the previous target's affine as warm start; chunk boundaries
/// restart from identity and reconverge in the same Gauss-Newton iterations.
fn plan_drift_frames(
    opt: &Args,
    coarse: &[u16],
    cw: usize,
    ch: usize,
    w: usize,
    h: usize,
    s: usize,
    e: usize,
    base: usize,
) -> (Vec<u32>, Vec<FramePlan>) {
    let pixels = w * h;
    let k = opt.stsr_warp_interval.max(2);
    let anchors: Vec<u32> = (s..e)
        .filter(|&t| t == s || (t - s).is_multiple_of(k))
        .map(|t| (base + t) as u32)
        .collect();
    let n = e - s;
    let workers = plan_workers(n);
    let chunks: Vec<Vec<FramePlan>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|tid| {
                let t0 = s + tid * n / workers;
                let t1 = s + (tid + 1) * n / workers;
                scope.spawn(move || {
                    let mut local = Vec::with_capacity(t1 - t0);
                    let mut prev_aff = Affine::default();
                    for t in t0..t1 {
                        let global = base + t;
                        if (t - s).is_multiple_of(k) {
                            prev_aff = Affine::default();
                            local.push(FramePlan {
                                index: global,
                                rects: vec![RectPlan {
                                    x: 0,
                                    y: 0,
                                    w: w as u32,
                                    h: h as u32,
                                }],
                                tiles: Vec::new(),
                                warp: None,
                                compute_pixels: pixels as u64,
                                reuse_pixels: 0,
                            });
                        } else {
                            let last_anchor = s + ((t - s) / k) * k;
                            let ac = &coarse
                                [last_anchor * cw * ch..(last_anchor + 1) * cw * ch];
                            let tc = &coarse[t * cw * ch..(t + 1) * cw * ch];
                            let aff = ecc_affine(ac, tc, cw, ch, prev_aff);
                            prev_aff = aff;
                            let mut spec = aff.to_spec((base + last_anchor) as u32);
                            spec.integer_zoom = integer_zoom_factor(&spec, w, h);
                            if spec.integer_zoom == Some(2) {
                                // Snap the estimated affine to the exact integer
                                // lattice used by the zero-inference branch.
                                spec.a11 = 0.5;
                                spec.a22 = 0.5;
                                spec.a12 = 0.0;
                                spec.a21 = 0.0;
                                spec.tx = spec.tx.round();
                                spec.ty = spec.ty.round();
                            }
                            local.push(FramePlan {
                                index: global,
                                rects: Vec::new(),
                                tiles: Vec::new(),
                                warp: Some(spec),
                                compute_pixels: 0,
                                reuse_pixels: pixels as u64,
                            });
                        }
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_default())
            .collect()
    });
    (anchors, chunks.into_iter().flatten().collect())
}

fn build_plan(opt: &Args, source: &Source) -> Result<Plan> {
    let pre_start = Instant::now();
    let input_path = fs::canonicalize(&opt.input).context("Resolve STSR input")?;
    let model = opt.model.as_ref().context("STSR needs --model")?;
    let t_hash = Instant::now();
    let input_sha = input_fingerprint(&input_path)?;
    let model_sha = file_sha256(model)?;
    let hash_secs = t_hash.elapsed().as_secs_f64();
    let key_input = input_path.clone();
    let key_source = *source;
    let key_limit = opt.frames.map(|n| n as usize).unwrap_or(usize::MAX);
    let key_handle =
        std::thread::spawn(move || probe_keyframes(&key_input, &key_source, key_limit));
    let t_decode = Instant::now();
    let (luma, frames) = decode_luma_full(opt, source)?;
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let w = source.w;
    let h = source.h;
    let t_cuts = Instant::now();
    let (coarse, cw, ch) = make_coarse_sampled(&luma, frames, w, h);
    let cuts = detect_cuts_coarse(&coarse, frames, cw, ch);
    let cuts_secs = t_cuts.elapsed().as_secs_f64();
    let t_keys = Instant::now();
    let mut keyframes = key_handle.join().unwrap_or_default();
    keyframes.retain(|&k| k < frames);
    if keyframes.is_empty() {
        keyframes.push(0);
    }
    let keys_secs = t_keys.elapsed().as_secs_f64();
    let groups_raw = make_groups(&cuts, &keyframes, frames);
    let block = opt.stsr_block as usize;
    ensure!(
        (16..=128).contains(&block) && block.is_multiple_of(16),
        "STSR leaf block must be 16..=128 and a multiple of 16"
    );
    let coarse_secs = 0.0f64;
    let nx = w.div_ceil(block);
    let ny = h.div_ceil(block);
    let mut frames_plan: Vec<FramePlan> = Vec::with_capacity(frames);
    let mut shots: Vec<ShotPlan> = Vec::new();
    let mut adj_secs = 0.0f64;
    let mut ecc_secs = 0.0f64;
    let mut causal_secs = 0.0f64;
    let t_adj = Instant::now();
    let mut adj_all = vec![200.0f32; frames];
    if frames > 1 {
        let adj_workers = plan_workers(frames.saturating_sub(1));
        let partials: Vec<Vec<(usize, f32)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..adj_workers)
                .map(|tid| {
                    let t0 = 1 + tid * (frames - 1) / adj_workers;
                    let t1 = 1 + (tid + 1) * (frames - 1) / adj_workers;
                    let luma_ref: &[u16] = &luma;
                    scope.spawn(move || {
                        let mut out = Vec::with_capacity(t1 - t0);
                        for t in t0..t1 {
                            let a = &luma_ref[t * w * h..(t + 1) * w * h];
                            let b = &luma_ref[(t - 1) * w * h..t * w * h];
                            let mut sum = 0u64;
                            for i in 0..w * h {
                                let d = a[i].abs_diff(b[i]) as u64;
                                sum += d * d;
                            }
                            out.push((t, psnr_from_mse(sum as f64 / (w * h) as f64)));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_default())
                .collect()
        });
        for (t, p) in partials.into_iter().flatten() {
            adj_all[t] = p;
        }
    }
    adj_secs += t_adj.elapsed().as_secs_f64();
    let n_shots = cuts.len() - 1;
    for si in 0..n_shots {
        let s = cuts[si];
        let e = cuts[si + 1].min(frames);
        let adj = if e > s + 1 { &adj_all[s + 1..e] } else { &[] };
        let (amin, amean, band, drift) = shot_is_drift(adj);
        if drift
            && !opt.stsr_no_reuse
            && shot_brightness_excursion(&luma, w, h, s, e) <= 12.0
        {
            let k = opt.stsr_warp_interval.max(2);
            let t_ecc = Instant::now();
            let (anchors, drift_frames) =
                plan_drift_frames(opt, &coarse, cw, ch, w, h, s, e, 0);
            ecc_secs += t_ecc.elapsed().as_secs_f64();
            let mut warp_count = 0usize;
            let mut integer2_count = 0usize;
            let similarity_branch = drift_frames
                .iter()
                .filter_map(|f| f.warp.as_ref())
                .all(|w| {
                    warp_count += 1;
                    if w.integer_zoom == Some(2) {
                        integer2_count += 1;
                    }
                    let (scale, _angle, anis) = similarity_metrics(w);
                    anis < 0.02 && (scale - 1.0).abs() > 1e-4
                });
            let integer2_branch = warp_count > 0 && integer2_count == warp_count;
            frames_plan.extend(drift_frames);
            shots.push(ShotPlan {
                start: s,
                end: e,
                strategy: if integer2_branch {
                    "anchor_integer2_warp".into()
                } else if similarity_branch {
                    "anchor_similarity_warp".into()
                } else {
                    "anchor_affine_warp".into()
                },
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: k,
                warp_anchors: anchors,
                dirty_leaf_fraction: 0.0,
            });
        } else if opt.stsr_no_reuse {
            for t in s..e {
                frames_plan.push(FramePlan {
                    index: t,
                    rects: vec![RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 }],
                    tiles: Vec::new(),
                    warp: None,
                    compute_pixels: (w * h) as u64,
                    reuse_pixels: 0,
                });
            }
            shots.push(ShotPlan {
                start: s,
                end: e,
                strategy: "no_reuse".into(),
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: 0,
                warp_anchors: Vec::new(),
                dirty_leaf_fraction: 1.0,
            });
        } else {
            let mut dirty_pixels = 0u64;
            let mut count_frames = 0u64;
            let n = e - s;
            let mut slots: Vec<Option<FramePlan>> = (0..n).map(|_| None).collect();
            let t_causal = Instant::now();
            let luma_slice: &[u16] = &luma;
            let coarse_slice: &[u16] = &coarse;
            let refresh = causal_refresh_flags(&luma, w, h, s, e, opt.stsr_refresh_psnr);
            let refresh_slice: &[bool] = &refresh;
            let workers = plan_workers(n);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|tid| {
                        let t0 = s + tid * n / workers;
                        let t1 = s + (tid + 1) * n / workers;
                        scope.spawn(move || -> Vec<(usize, FramePlan)> {
                            (t0..t1)
                                .map(|t| {
                                    let fp = if refresh_slice[t - s] {
                                        FramePlan {
                                            index: t,
                                            rects: vec![RectPlan {
                                                x: 0,
                                                y: 0,
                                                w: w as u32,
                                                h: h as u32,
                                            }],
                                            tiles: Vec::new(),
                                            warp: None,
                                            compute_pixels: (w * h) as u64,
                                            reuse_pixels: 0,
                                        }
                                    } else {
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            t,
                                            t,
                                            t - 1,
                                            None,
                                            luma_slice,
                                            coarse_slice,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            opt.stsr_threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    };
                                    (t - s, fp)
                                })
                                .collect()
                        })
                    })
                    .collect();
                for h in handles {
                    for (idx, fp) in h.join().unwrap() {
                        slots[idx] = Some(fp);
                    }
                }
            });
            causal_secs += t_causal.elapsed().as_secs_f64();
            for fp in slots {
                let fp = fp.context("Missing causal frame plan")?;
                dirty_pixels += fp.compute_pixels;
                count_frames += 1;
                frames_plan.push(fp);
            }
            shots.push(ShotPlan {
                start: s,
                end: e,
                strategy: "causal_motion_quadtree".into(),
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: 0,
                warp_anchors: Vec::new(),
                dirty_leaf_fraction: dirty_pixels as f32 / (count_frames * (w * h) as u64).max(1) as f32,
            });
        }
    }
    let cross_reference_replacements = 0usize;
    ensure!(frames_plan.len() == frames, "Internal frame plan length mismatch");
    let mut groups = Vec::with_capacity(groups_raw.len());
    let mut total_pixels = 0u64;
    let mut compute_pixels = 0u64;
    let mut reuse_pixels = 0u64;
    let mut compute_frames = 0u64;
    let mut full_reuse_frames = 0u64;
    let mut warp_frames = 0u64;
    let mut anchor_frames = 0u64;
    let mut compute_rects = 0u64;
    let mut physical_patch_pixels = 0u64;
    for (gs, ge) in &groups_raw {
        let gf = frames_plan[*gs..*ge].to_vec();
        for fp in &gf {
            total_pixels += (w * h) as u64;
            compute_pixels += fp.compute_pixels;
            reuse_pixels += fp.reuse_pixels;
            if fp.rects.is_empty() {
                full_reuse_frames += 1;
            } else {
                compute_frames += 1;
            }
            if fp.warp.is_some() {
                warp_frames += 1;
            }
            if fp.rects.len() == 1
                && fp.rects[0].x == 0
                && fp.rects[0].y == 0
                && fp.rects[0].w == w as u32
                && fp.rects[0].h == h as u32
            {
                anchor_frames += 1;
            }
            compute_rects += fp.rects.len() as u64;
            for r in &fp.rects {
                let (pw, ph) = opt.sr_geometry.dims(r, w as u32, h as u32);
                physical_patch_pixels += pw as u64 * ph as u64;
            }
        }
        groups.push(GroupPlan { start: *gs, end: *ge, frames: gf });
    }
    let plan = Plan {
        bridge: Vec::new(),
        flow: Vec::new(),
        version: PLAN_VERSION,
        input: input_path.to_string_lossy().into_owned(),
        input_sha256: input_sha,
        model_sha256: model_sha,
        width: w,
        height: h,
        frames,
        block: block as u32,
        nx,
        ny,
        threshold: opt.stsr_threshold,
        motion_radius: opt.stsr_motion_radius,
        warp_interval: opt.stsr_warp_interval,
        cuts,
        keyframes,
        groups,
        shots,
        total_pixels,
        compute_pixels,
        reuse_pixels,
        compute_frames,
        full_reuse_frames,
        warp_frames,
        anchor_frames,
        compute_rects,
        physical_patch_pixels,
        full_frame_pixels: (w * h) as u64 * frames as u64,
        cross_reference: opt.stsr_cross_reference,
        cross_reference_replacements,
    };
    let profile_total = pre_start.elapsed().as_secs_f64();
    let profile_other = (profile_total
        - hash_secs
        - decode_secs
        - cuts_secs
        - keys_secs
        - coarse_secs
        - adj_secs
        - ecc_secs
        - causal_secs)
        .max(0.0);
    eprintln!(
        "STSR preprocess profile: hash={hash_secs:.3}s decode_luma={decode_secs:.3}s cuts={cuts_secs:.3}s keyframes={keys_secs:.3}s coarse={coarse_secs:.3}s adj_psnr={adj_secs:.3}s ecc_affine={ecc_secs:.3}s causal_frames={causal_secs:.3}s groups_other={profile_other:.3}s total={profile_total:.3}s"
    );
    eprintln!(
        "STSR preprocess: frames={} leaf={} input_psnr_thr={:.2}dB motion_radius={} warp_interval={} cuts={:?} groups={} elapsed={:.3}s reuse={:.2}% compute_frames={} full_reuse_frames={} warp_frames={} anchors={} rects={} dirty_block_work={:.2}% physical_patch_work={:.2}%",
        frames,
        block,
        plan.threshold,
        plan.motion_radius,
        plan.warp_interval,
        plan.cuts,
        plan.groups.len(),
        pre_start.elapsed().as_secs_f64(),
        100.0 * plan.reuse_pixels as f64 / plan.total_pixels.max(1) as f64,
        plan.compute_frames,
        plan.full_reuse_frames,
        plan.warp_frames,
        plan.anchor_frames,
        plan.compute_rects,
        100.0 * plan.compute_pixels as f64 / plan.total_pixels.max(1) as f64,
        100.0 * plan.physical_patch_pixels as f64 / plan.full_frame_pixels.max(1) as f64
    );
    for sh in &plan.shots {
        eprintln!(
            "STSR shot {}..{} strategy={} input_psnr(min/mean/band)={:.2}/{:.2}/{:.3} anchors={:?} dirty_leaves={:.2}%",
            sh.start,
            sh.end,
            sh.strategy,
            sh.adjacent_input_psnr_min,
            sh.adjacent_input_psnr_mean,
            sh.drift_band_fraction,
            sh.warp_anchors,
            100.0 * sh.dirty_leaf_fraction
        );
    }
    Ok(plan)
}

fn load_plan(opt: &Args, source: &Source, path: &Path) -> Result<Plan> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let plan: Plan = serde_json::from_slice(&bytes).context("Parse STSR plan")?;
    let input = fs::canonicalize(&opt.input).context("Resolve STSR input")?;
    let input_sha = input_fingerprint(&input)?;
    let model = opt.model.as_ref().context("STSR needs --model")?;
    let model_sha = file_sha256(model)?;
    ensure!(plan.version == PLAN_VERSION, "STSR plan version mismatch");
    ensure!(plan.input_sha256 == input_sha, "STSR plan input hash mismatch");
    ensure!(plan.model_sha256 == model_sha, "STSR plan model hash mismatch");
    ensure!(
        plan.width == source.w && plan.height == source.h,
        "STSR plan dimensions mismatch"
    );
    ensure!(
        plan.block as usize == opt.stsr_block as usize
            && (plan.threshold - opt.stsr_threshold).abs() < 1e-4
            && plan.motion_radius == opt.stsr_motion_radius
            && plan.warp_interval == opt.stsr_warp_interval,
        "STSR plan arguments differ from current CLI"
    );
    ensure!(
        opt.frames.is_none_or(|n| n as usize == plan.frames),
        "STSR --frames differs from the plan"
    );
    ensure!(
        plan.cross_reference == opt.stsr_cross_reference,
        "STSR --stsr-cross-reference differs from the plan"
    );
    if opt.stsr_no_reuse {
        ensure!(plan.reuse_pixels == 0, "Loaded plan contains reuse");
    }
    eprintln!(
        "STSR preloaded plan: frames={} reuse={:.2}% compute_frames={} warp_frames={} anchors={} physical_work={:.2}%",
        plan.frames,
        100.0 * plan.reuse_pixels as f64 / plan.total_pixels.max(1) as f64,
        plan.compute_frames,
        plan.warp_frames,
        plan.anchor_frames,
        100.0 * plan.physical_patch_pixels as f64 / plan.full_frame_pixels.max(1) as f64
    );
    Ok(plan)
}

fn p010_block_copy_shift(
    dst: &mut [u8],
    src: &[u8],
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dx: i32,
    dy: i32,
    width: usize,
    height: usize,
) {
    let sx0 = (x0 as i32 + dx) as usize;
    let sy0 = (y0 as i32 + dy) as usize;
    let row_bytes = width * 4;
    let out_w = width * 2;
    let luma_bytes = out_w * (height * 2) * 2;
    let xoff_dst = x0 * 4;
    let xoff_src = sx0 * 4;
    let len = (x1 - x0) * 4;
    for y in 0..(y1 - y0) {
        for oy in [0usize, 1] {
            let doff = (2 * y0 + 2 * y + oy) * row_bytes + xoff_dst;
            let soff = (2 * sy0 + 2 * y + oy) * row_bytes + xoff_src;
            dst[doff..doff + len].copy_from_slice(&src[soff..soff + len]);
        }
    }
    let cbase_dst = luma_bytes + y0 * row_bytes + xoff_dst;
    let cbase_src = luma_bytes + sy0 * row_bytes + xoff_src;
    for y in 0..(y1 - y0) {
        let doff = cbase_dst + y * row_bytes;
        let soff = cbase_src + y * row_bytes;
        dst[doff..doff + len].copy_from_slice(&src[soff..soff + len]);
    }
}

#[derive(Clone, Copy, Debug)]
struct CopyRun {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    dx: i32,
    dy: i32,
}

/// Merge horizontally adjacent tiles that share the same source shift into
/// wider row copies. DC/gain residuals stay per original tile.
fn merge_tile_copies(tiles: &[ReuseTile]) -> Vec<CopyRun> {
    let mut runs: Vec<CopyRun> = tiles
        .iter()
        .map(|t| CopyRun {
            x0: t.x,
            y0: t.y,
            x1: t.x + t.w,
            y1: t.y + t.h,
            dx: t.dx,
            dy: t.dy,
        })
        .collect();
    if std::env::var_os("STSR_TILE_NO_MERGE").is_some() {
        return runs;
    }
    runs.sort_unstable_by_key(|r| (r.y0, r.y1, r.dx, r.dy, r.x0));
    let mut out: Vec<CopyRun> = Vec::with_capacity(runs.len());
    for r in runs {
        if let Some(last) = out.last_mut()
            && last.y0 == r.y0
            && last.y1 == r.y1
            && last.dx == r.dx
            && last.dy == r.dy
            && r.x0 <= last.x1
        {
            last.x1 = last.x1.max(r.x1);
            continue;
        }
        out.push(r);
    }
    out
}

/// Copy/DC-apply all causal reuse tiles of one P010 frame inside a band of
/// output rows. `copies` are merged wide row runs; `tiles` still carry the
/// per-tile luma DC/gain residuals.
fn apply_tiles_band(
    dst_luma: &mut [u8],
    luma_row0: usize,
    dst_chroma: &mut [u8],
    chroma_row0: usize,
    prev: &[u8],
    copies: &[CopyRun],
    tiles: &[ReuseTile],
    w: usize,
    h: usize,
) {
    let skip_dc = std::env::var_os("STSR_SKIP_DC").is_some();
    let skip_copy = std::env::var_os("STSR_SKIP_COPY").is_some();
    let ow = w * 2;
    let row_bytes = ow * 2;
    let luma_bytes = ow * (h * 2) * 2;
    let band_rows = dst_luma.len() / row_bytes;
    let chroma_rows = dst_chroma.len() / row_bytes;
    if !skip_copy {
        let allow_stream = std::env::var_os("STSR_SCALAR_COPY").is_none();
        let mut streamed = false;
        for c in copies {
            let (x0, y0, x1, y1) = (c.x0 as usize, c.y0 as usize, c.x1 as usize, c.y1 as usize);
            let len = (x1 - x0) * 4;
            let sx0 = (x0 as i32 + c.dx) as usize;
            let sy0 = (y0 as i32 + c.dy) as usize;
            let top = (2 * y0).max(luma_row0);
            let bot = (2 * y1).min(luma_row0 + band_rows);
            if top < bot {
                let dst_x = x0 * 4;
                let src_x = sx0 * 4;
                for y in top..bot {
                    let dr = (y - luma_row0) * row_bytes + dst_x;
                    let sr = (2 * sy0 + (y - 2 * y0)) * row_bytes + src_x;
                    streamed |= copy_row_stream(
                        &mut dst_luma[dr..dr + len],
                        &prev[sr..sr + len],
                        allow_stream,
                    );
                }
            }
            let top = y0.max(chroma_row0);
            let bot = y1.min(chroma_row0 + chroma_rows);
            if top < bot {
                let dst_x = x0 * 4;
                let src_x = sx0 * 4;
                for y in top..bot {
                    let dr = (y - chroma_row0) * row_bytes + dst_x;
                    let sr = luma_bytes + (sy0 + (y - y0)) * row_bytes + src_x;
                    streamed |= copy_row_stream(
                        &mut dst_chroma[dr..dr + len],
                        &prev[sr..sr + len],
                        allow_stream,
                    );
                }
            }
        }
        if streamed {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
        }
    }
    if !skip_dc {
        let words: &mut [u16] = bytemuck::cast_slice_mut(dst_luma);
        for t in tiles {
            if t.dc == 0 && t.gain == 256 {
                continue;
            }
            let x0 = t.x as usize;
            let y0 = t.y as usize;
            let x1 = x0 + t.w as usize;
            let y1 = y0 + t.h as usize;
            let top = (2 * y0).max(luma_row0);
            let bot = (2 * y1).min(luma_row0 + band_rows);
            if top >= bot {
                continue;
            }
            let dc_limited = (t.dc as i32 * 876 + if t.dc >= 0 { 511 } else { -511 }) / 1023;
            let gain_delta = t.gain as i32 - 256;
            if gain_delta == 0 {
                // The default planner never changes gain; a pure DC add on
                // P010 high-bit samples is an unsigned saturating add/sub with
                // a 65472 ceiling, vectorized 16 lanes at a time with AVX2.
                let delta = dc_limited << 6;
                for y in top..bot {
                    let row = (y - luma_row0) * ow;
                    apply_dc_row(&mut words[row + 2 * x0..row + 2 * x1], delta);
                }
            } else {
                for y in top..bot {
                    let row = (y - luma_row0) * ow;
                    for x in 2 * x0..2 * x1 {
                        let code = (words[row + x] >> 6) as i32;
                        let v = code + dc_limited + (gain_delta * (code - 64)) / 256;
                        words[row + x] = (v.clamp(0, 1023) as u16) << 6;
                    }
                }
            }
        }
    }
}

/// Copy one P010 row. Large 32-byte-aligned destinations use non-temporal AVX2
/// stores so the, often full-frame, causal tile copy does not pay write-allocate
/// traffic for destination buffers that will not be reread by the writer.
/// Returns true when streaming stores were used (caller issues one sfence).
#[inline]
fn copy_row_stream(dst: &mut [u8], src: &[u8], allow_stream: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if allow_stream
            && dst.len() >= 1024
            && (dst.as_ptr() as usize).is_multiple_of(32)
            && is_x86_feature_detected!("avx2")
        {
            unsafe { copy_row_stream_avx2(dst, src) };
            return true;
        }
    }
    dst.copy_from_slice(src);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_row_stream_avx2(dst: &mut [u8], src: &[u8]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    debug_assert_eq!(len, src.len());
    let mut i = 0usize;
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    unsafe {
        while i + 32 <= len {
            let v = _mm256_loadu_si256(s.add(i) as *const __m256i);
            _mm256_stream_si256(d.add(i) as *mut __m256i, v);
            i += 32;
        }
        while i < len {
            *d.add(i) = *s.add(i);
            i += 1;
        }
    }
}

#[inline]
fn apply_dc_row(words: &mut [u16], delta: i32) {
    if delta == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked at runtime and the
            // function handles tails without crossing the slice bounds.
            unsafe { apply_dc_row_avx2(words, delta) };
            return;
        }
    }
    for v in words.iter_mut() {
        *v = (*v as i32 + delta).clamp(0, 65472) as u16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_dc_row_avx2(words: &mut [u16], delta: i32) {
    use std::arch::x86_64::*;
    let len = words.len();
    let mut i = 0usize;
    let ptr = words.as_mut_ptr();
    unsafe {
        if delta > 0 {
            let vd = _mm256_set1_epi16(delta as i16);
            let cap = _mm256_set1_epi16(65472u16 as i16);
            while i + 16 <= len {
                let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let v = _mm256_min_epu16(_mm256_adds_epu16(v, vd), cap);
                _mm256_storeu_si256(ptr.add(i) as *mut __m256i, v);
                i += 16;
            }
        } else {
            let vd = _mm256_set1_epi16((-delta) as i16);
            while i + 16 <= len {
                let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let v = _mm256_subs_epu16(v, vd);
                _mm256_storeu_si256(ptr.add(i) as *mut __m256i, v);
                i += 16;
            }
        }
        while i < len {
            let v = *ptr.add(i) as i32 + delta;
            *ptr.add(i) = v.clamp(0, 65472) as u16;
            i += 1;
        }
    }
}

/// Update a uniquely owned causal output. A merged inference rectangle can
/// include clean tiles. Preserve those and all motion sources before writing
/// anything to the previous frame (including overlapping motion vectors).
fn update_causal_p010(prev: &mut [u8], patch: &mut [u8], fp: &FramePlan, w: usize, h: usize) {
    for t in &fp.tiles {
        if t.dx != 0 || t.dy != 0 || fp.rects.iter().any(|r|
            t.x < r.x + r.w && r.x < t.x + t.w && t.y < r.y + r.h && r.y < t.y + t.h)
        {
            p010_block_copy_shift(patch, prev, t.x as usize, t.y as usize,
                (t.x + t.w) as usize, (t.y + t.h) as usize, t.dx, t.dy, w, h);
        }
    }
    for r in &fp.rects {
        p010_block_copy_shift(prev, patch, r.x as usize, r.y as usize,
            (r.x + r.w) as usize, (r.y + r.h) as usize, 0, 0, w, h);
    }
    for t in &fp.tiles {
        if t.dx != 0 || t.dy != 0 {
            p010_block_copy_shift(prev, patch, t.x as usize, t.y as usize,
                (t.x + t.w) as usize, (t.y + t.h) as usize, 0, 0, w, h);
        }
    }
    let (y, uv) = prev.split_at_mut(8 * w * h);
    apply_tiles_band(y, 0, uv, 0, &[], &[], &fp.tiles, w, h);
}

/// Assemble all causal tiles of one P010 frame in parallel across disjoint
/// output row bands. Only tiles without an explicit reference frame qualify;
/// callers fall back to the serial cross-reference loop otherwise.
fn apply_tiles_p010(
    dst: &mut [u8],
    prev: &[u8],
    copies: &[CopyRun],
    tiles: &[ReuseTile],
    w: usize,
    h: usize,
) {
    let ow = w * 2;
    let oh = h * 2;
    let row_bytes = ow * 2;
    let luma_bytes = ow * oh * 2;
    assert_eq!(dst.len(), luma_bytes + w * h * 4, "P010 frame buffer size");
    let threads = std::env::var("STSR_ASSEMBLY_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 16);
    let (luma, chroma) = dst.split_at_mut(luma_bytes);
    if threads <= 1 || tiles.len() < 8 {
        apply_tiles_band(luma, 0, chroma, 0, prev, copies, tiles, w, h);
        return;
    }
    std::thread::scope(|scope| {
        let mut lrest = luma;
        let mut crest = chroma;
        let mut lstart = 0usize;
        let mut cstart = 0usize;
        for tid in 0..threads {
            let lrows = (tid + 1) * oh / threads - tid * oh / threads;
            let crows = (tid + 1) * h / threads - tid * h / threads;
            let (lc, lt) = lrest.split_at_mut(lrows * row_bytes);
            let (cc, ct) = crest.split_at_mut(crows * row_bytes);
            lrest = lt;
            crest = ct;
            let (lr, cr) = (lstart, cstart);
            lstart += lrows;
            cstart += crows;
            scope.spawn(move || apply_tiles_band(lc, lr, cc, cr, prev, copies, tiles, w, h));
        }
    });
}

unsafe fn read_u16(p: *const u8, idx: usize) -> u16 {
    unsafe { p.add(idx * 2).cast::<u16>().read_unaligned() }
}
unsafe fn write_u32(p: *mut u8, idx: usize, v: u32) {
    unsafe { p.add(idx * 4).cast::<u32>().write_unaligned(v) }
}
unsafe fn read_u32(p: *const u8, idx: usize) -> u32 {
    unsafe { p.add(idx * 4).cast::<u32>().read_unaligned() }
}

fn p010_add_luma_dc(
    dst: &mut [u8],
    dc: i16,
    gain: u16,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    w: usize,
    h: usize,
) {
    if dc == 0 && gain == 256 {
        return;
    }
    let dc_limited = (dc as i32 * 876 + if dc >= 0 { 511 } else { -511 }) / 1023;
    let gain_delta = gain as i32 - 256;
    let ow = w * 2;
    let oh = h * 2;
    let oy0 = (y0 * 2).min(oh);
    let oy1 = (y1 * 2).min(oh);
    let ox0 = (x0 * 2).min(ow);
    let ox1 = (x1 * 2).min(ow);
    let words: &mut [u16] = bytemuck::cast_slice_mut(dst);
    for y in oy0..oy1 {
        let row = y * ow;
        for x in ox0..ox1 {
            let code = (words[row + x] >> 6) as i32;
            let v = code + dc_limited + (gain_delta * (code - 64)) / 256;
            words[row + x] = (v.clamp(0, 1023) as u16) << 6;
        }
    }
}

/// Pack a planar 10-bit 4:4:4 shader result (Y, U, V each w*h) into P010
/// 4:2:0 bytes. Chroma uses a 2x2 box average; luma is bit-exact.
fn pack_planar10_p010(planes: &[u16], w: usize, h: usize) -> Result<Vec<u8>> {
    ensure!(
        w % 2 == 0 && h % 2 == 0 && planes.len() == 3 * w * h,
        "Invalid planar shader output shape {w}x{h}/{} samples",
        planes.len()
    );
    let n = w * h;
    let mut words = vec![0u16; n * 3 / 2];
    for i in 0..n {
        words[i] = planes[i].min(1023) << 6;
    }
    let uw = w / 2;
    let uh = h / 2;
    let base = n / 2;
    for cy in 0..uh {
        for cx in 0..uw {
            let x = cx * 2;
            let y = cy * 2;
            let p00 = y * w + x;
            let p10 = p00 + 1;
            let p01 = p00 + w;
            let p11 = p01 + 1;
            let avg = |off: usize| -> u32 {
                ((planes[off + p00] as u32
                    + planes[off + p10] as u32
                    + planes[off + p01] as u32
                    + planes[off + p11] as u32
                    + 2)
                    / 4)
                    .min(1023)
            };
            let u = avg(n);
            let v = avg(2 * n);
            unsafe {
                write_u32(
                    words.as_mut_ptr().cast::<u8>(),
                    base + cy * uw + cx,
                    (u << 6) | ((v << 6) << 16),
                );
            }
        }
    }
    Ok(bytemuck::cast_slice(&words).to_vec())
}

/// CPU reference for an exact integer-2x zoom anchored on an earlier P010
/// frame. Every 2x2 target block replicates one anchor output pixel. No model
/// inference or interpolation is performed.
fn warp_anchor_integer2(anchor: &[u8], spec: &WarpSpec, dst: &mut [u8], w: usize, h: usize) {
    debug_assert!(w.is_multiple_of(4) && h.is_multiple_of(4));
    let lw = w * 2;
    let lh = h * 2;
    let tx = spec.tx.round() as i32;
    let ty = spec.ty.round() as i32;
    let luma_off_x = (w / 2) as i32 + 2 * tx;
    let luma_off_y = (h / 2) as i32 + 2 * ty;
    let chroma_off_x = (w / 4) as i32 + tx;
    let chroma_off_y = (h / 4) as i32 + ty;
    let sp = anchor.as_ptr() as usize;
    let dp = dst.as_mut_ptr() as usize;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    std::thread::scope(|scope| {
        for tid in 0..threads {
            let r0 = tid * lh / threads;
            let r1 = (tid + 1) * lh / threads;
            scope.spawn(move || unsafe {
                let sp = sp as *const u8;
                let dp = dp as *mut u8;
                for y in r0..r1 {
                    let sy = ((y / 2) as i32 + luma_off_y).clamp(0, lh as i32 - 1) as usize;
                    for xp in 0..w {
                        let sx = (xp as i32 + luma_off_x).clamp(0, lw as i32 - 1) as usize;
                        let value = (read_u16(sp, sy * lw + sx) >> 6) as u32;
                        let shifted = value << 6;
                        write_u32(dp, y * w + xp, shifted | (shifted << 16));
                    }
                }
            });
            let c0 = tid * h / threads;
            let c1 = (tid + 1) * h / threads;
            scope.spawn(move || unsafe {
                let sp = sp as *const u8;
                let dp = dp as *mut u8;
                let cbase = 2 * w * h;
                for y in c0..c1 {
                    let sy = ((y / 2) as i32 + chroma_off_y).clamp(0, h as i32 - 1) as usize;
                    for x in 0..w {
                        let sx = ((x / 2) as i32 + chroma_off_x).clamp(0, w as i32 - 1) as usize;
                        write_u32(dp, cbase + y * w + x, read_u32(sp, cbase + sy * w + sx));
                    }
                }
            });
        }
    });
}

fn warp_anchor_p010(anchor: &[u8], spec: &WarpSpec, dst: &mut [u8], w: usize, h: usize) {
    if spec.integer_zoom == Some(2) {
        warp_anchor_integer2(anchor, spec, dst, w, h);
    } else {
        warp_anchor_to_p010(anchor, spec, dst, w, h);
    }
}

fn warp_anchor_to_p010(anchor: &[u8], spec: &WarpSpec, dst: &mut [u8], w: usize, h: usize) {
    let ow = w * 2;
    let oh = h * 2;
    let luma_words = ow * oh;
    let cw = w;
    let chh = h;
    let y0_base = 2 * w * h;
    let cbase = luma_words / 2;
    let threads = plan_workers(usize::MAX);
    let a11 = spec.a11;
    let a12 = spec.a12;
    let tx = spec.tx;
    let a21 = spec.a21;
    let a22 = spec.a22;
    let ty = spec.ty;
    // Per-column source X mapping and per-row source Y mapping. Cross terms
    // a21*x and a12*y are below 0.05 output pixels for the target clips and are
    // applied once at the x=0 / y=0 boundary of the precomputed maps.
    let mut lx0 = vec![0u32; ow];
    let mut lx1 = vec![0u32; ow];
    let mut lfx = vec![0f32; ow];
    for x in 0..ow {
        let sx = a11 * (x as f32 - w as f32) + a12 * (-(h as f32)) + w as f32 + 2.0 * tx;
        let sc = sx.clamp(0.0, (ow - 1) as f32);
        let x0 = sc.floor() as usize;
        lx0[x] = x0 as u32;
        lx1[x] = (x0 + 1).min(ow - 1) as u32;
        lfx[x] = sc - x0 as f32;
    }
    let mut ly0 = vec![0u32; oh];
    let mut ly1 = vec![0u32; oh];
    let mut lfy = vec![0f32; oh];
    for y in 0..oh {
        let sy = a21 * (-(w as f32)) + a22 * (y as f32 - h as f32) + h as f32 + 2.0 * ty;
        let sc = sy.clamp(0.0, (oh - 1) as f32);
        let y0 = sc.floor() as usize;
        ly0[y] = y0 as u32;
        ly1[y] = (y0 + 1).min(oh - 1) as u32;
        lfy[y] = sc - y0 as f32;
    }
    let cxf = cw as f32 * 0.5;
    let cyf = chh as f32 * 0.5;
    let mut cx0 = vec![0u32; cw];
    let mut cx1 = vec![0u32; cw];
    let mut cfx = vec![0f32; cw];
    for x in 0..cw {
        let sx = a11 * (x as f32 - cxf) + a12 * (-cyf) + cxf + tx;
        let sc = sx.clamp(0.0, (cw - 1) as f32);
        let x0 = sc.floor() as usize;
        cx0[x] = x0 as u32;
        cx1[x] = (x0 + 1).min(cw - 1) as u32;
        cfx[x] = sc - x0 as f32;
    }
    let mut cy0 = vec![0u32; chh];
    let mut cy1 = vec![0u32; chh];
    let mut cfy = vec![0f32; chh];
    for y in 0..chh {
        let sy = a21 * (-cxf) + a22 * (y as f32 - cyf) + cyf + ty;
        let sc = sy.clamp(0.0, (chh - 1) as f32);
        let y0 = sc.floor() as usize;
        cy0[y] = y0 as u32;
        cy1[y] = (y0 + 1).min(chh - 1) as u32;
        cfy[y] = sc - y0 as f32;
    }
    let dst_addr = dst.as_mut_ptr() as usize;
    let src_addr = anchor.as_ptr() as usize;
    std::thread::scope(|scope| {
        for tid in 0..threads {
            let y_start = tid * oh / threads;
            let y_end = (tid + 1) * oh / threads;
            let cy_start = tid * chh / threads;
            let cy_end = (tid + 1) * chh / threads;
            let lx0 = &lx0;
            let lx1 = &lx1;
            let lfx = &lfx;
            let ly0 = &ly0;
            let ly1 = &ly1;
            let lfy = &lfy;
            let cx0 = &cx0;
            let cx1 = &cx1;
            let cfx = &cfx;
            let cy0 = &cy0;
            let cy1 = &cy1;
            let cfy = &cfy;
            scope.spawn(move || unsafe {
                let dp = dst_addr as *mut u8;
                let sp = src_addr as *const u8;
                for y in y_start..y_end {
                    let r0 = ly0[y] as usize * ow;
                    let r1 = ly1[y] as usize * ow;
                    let fy = lfy[y];
                    let dst_row = y * ow;
                    for xp in 0..w {
                        let xa = 2 * xp;
                        let xb = xa + 1;
                        let (a0, a1, fa) = (lx0[xa] as usize, lx1[xa] as usize, lfx[xa]);
                        let (b0, b1, fb) = (lx0[xb] as usize, lx1[xb] as usize, lfx[xb]);
                        let a = (read_u16(sp, r0 + a0) >> 6) as f32;
                        let b = (read_u16(sp, r0 + a1) >> 6) as f32;
                        let c = (read_u16(sp, r1 + a0) >> 6) as f32;
                        let d = (read_u16(sp, r1 + a1) >> 6) as f32;
                        let v0 = ((a + (b - a) * fa) * (1.0 - fy) + (c + (d - c) * fa) * fy)
                            .round()
                            .clamp(0.0, 1023.0) as u32;
                        let a = (read_u16(sp, r0 + b0) >> 6) as f32;
                        let b = (read_u16(sp, r0 + b1) >> 6) as f32;
                        let c = (read_u16(sp, r1 + b0) >> 6) as f32;
                        let d = (read_u16(sp, r1 + b1) >> 6) as f32;
                        let v1 = ((a + (b - a) * fb) * (1.0 - fy) + (c + (d - c) * fb) * fy)
                            .round()
                            .clamp(0.0, 1023.0) as u32;
                        write_u32(dp, (dst_row >> 1) + xp, (v0 << 6) | ((v1 << 6) << 16));
                    }
                }
                for y in cy_start..cy_end {
                    let r0 = cy0[y] as usize * cw;
                    let r1 = cy1[y] as usize * cw;
                    let fy = cfy[y];
                    let dst_row = y0_base + y * cw;
                    for x in 0..cw {
                        let x0 = cx0[x] as usize;
                        let x1 = cx1[x] as usize;
                        let fx = cfx[x];
                        let p00 = read_u32(sp, cbase + r0 + x0);
                        let p01 = read_u32(sp, cbase + r0 + x1);
                        let p10 = read_u32(sp, cbase + r1 + x0);
                        let p11 = read_u32(sp, cbase + r1 + x1);
                        let u = ((p00 >> 6) & 1023) as f32;
                        let ub = ((p01 >> 6) & 1023) as f32;
                        let uc = ((p10 >> 6) & 1023) as f32;
                        let ud = ((p11 >> 6) & 1023) as f32;
                        let ut = u + (ub - u) * fx;
                        let ubot = uc + (ud - uc) * fx;
                        let uv = (ut + (ubot - ut) * fy).round().clamp(0.0, 1023.0) as u32;
                        let v = ((p00 >> 22) & 1023) as f32;
                        let vb = ((p01 >> 22) & 1023) as f32;
                        let vc = ((p10 >> 22) & 1023) as f32;
                        let vd = ((p11 >> 22) & 1023) as f32;
                        let vt = v + (vb - v) * fx;
                        let vbot = vc + (vd - vc) * fx;
                        let vv = (vt + (vbot - vt) * fy).round().clamp(0.0, 1023.0) as u32;
                        write_u32(dp, dst_row + x, (uv << 6) | ((vv << 6) << 16));
                    }
                }
            });
        }
    });
}

#[derive(Default)]
struct TotalCounters {
    upload: Duration,
    submit: Duration,
    gpu_wait: Duration,
    archive_copy: Duration,
    input_wait: Duration,
    output_backpressure: Duration,
    preprocess: Duration,
    engine_init: Duration,
    decode: Duration,
    assemble: Duration,
    warp: Duration,
    write: Duration,
    overlap_jobs: u64,
    overlap_prep: Duration,
    submitted_frames: u64,
}

struct CompletedGroup {
    group_idx: usize,
    outputs: Vec<Option<Vec<u8>>>,
}

/// Build an independent local decision table for one lookahead window. The
/// first frame of each local shot segment is a full compute frame, so windows
/// never depend on a previous plan and can be produced while the GPU handles
/// the preceding window. Frame indices in the returned plan remain global.
fn build_window_plan(
    opt: &Args,
    source: &Source,
    luma: &[u16],
    prev_luma: Option<&[u16]>,
    prev2_luma: Option<&[u16]>,
    threshold_override: Option<f32>,
    parity_override: Option<bool>,
    base: usize,
) -> Result<Plan> {
    let w = source.w;
    let h = source.h;
    let pixels = w * h;
    let frames = luma.len() / pixels;
    let threshold = threshold_override.unwrap_or(opt.stsr_threshold);
    ensure!(
        frames > 0 && luma.len().is_multiple_of(pixels),
        "Invalid STSR window luma shape"
    );
    let block = opt.stsr_block as usize;
    ensure!(
        (16..=128).contains(&block) && block.is_multiple_of(16),
        "STSR leaf block must be 16..=128 and a multiple of 16"
    );
    let nx = w.div_ceil(block);
    let ny = h.div_ceil(block);
    let (coarse, cw, ch) = make_coarse_sampled(luma, frames, w, h);
    let cuts_local = detect_cuts_coarse(&coarse, frames, cw, ch);
    // Opt-in for the ordinary causal stream. Restart history at the first
    // frame of each window so independently planned windows cannot drift.
    let history_db = std::env::var("STSR_HISTORY_DB")
        .ok()
        .map(|s| s.parse::<f32>())
        .transpose()?
        .filter(|_| !opt.stsr_cross_reference && !opt.rife_combo && !opt.stsr_rife_inter);
    ensure!(history_db.is_none_or(|db| (0.0..=80.0).contains(&db)), "Invalid STSR_HISTORY_DB");
    if let Some(gap) = opt.stsr_bridge {
        let history = match opt.stsr_fit.as_deref() {
            Some("zoom") => 37.0,
            Some("local") => 33.0,
            _ => 44.0,
        };
        return bridge::plan(opt, source, luma, base, cuts_local, gap as usize, history_db.unwrap_or(history));
    }
    let carry_prev = opt.stsr_cross_window && prev_luma.is_some() && history_db.is_none();
    let parity_reference = parity_override.unwrap_or_else(|| {
        (opt.rife_combo && opt.stsr_rife_parity) || std::env::var_os("STSR_PARITY").is_some()
    });
    let try_original = parity_reference && opt.rife_combo
        && std::env::var("STSR_RIFE_ORIGINAL_REF").as_deref() == Ok("1");
    let parity_carry =
        parity_reference && base >= 2 && prev_luma.is_some() && prev2_luma.is_some();
    let cross_cut_reuse = opt.stsr_cross_window
        && std::env::var_os("STSR_CROSS_CUT_REUSE").is_some();
    let luma_offset = usize::from(carry_prev);
    // Only window frame t==0 references the previous window's last frame.
    // Keep that previous coarse frame separately instead of copying the
    // whole window luma into a prev-prefixed buffer (70 MB per 16-frame
    // window at 1080p).
    let prev_coarse_single = if carry_prev || parity_carry {
        Some(make_coarse_sampled(prev_luma.unwrap(), 1, w, h).0)
    } else {
        None
    };
    let prev2_coarse_single = if parity_carry {
        Some(make_coarse_sampled(prev2_luma.unwrap(), 1, w, h).0)
    } else {
        None
    };
    let cut_at_start = prev_coarse_single.as_deref().is_some_and(|prev| {
        temporal::boundary_cut(prev, &coarse, cw * ch)
    });
    let plan_luma: &[u16] = luma;
    let plan_coarse: &[u16] = &coarse;
    let mut frames_plan: Vec<FramePlan> = Vec::with_capacity(frames);
    let mut shots: Vec<ShotPlan> = Vec::new();
    let mut cross_reference_replacements = 0usize;
    let cross_all = opt.stsr_cross_reference && std::env::var_os("STSR_CROSS_ALL").is_some();
    if cross_all {
        let (plans, refs) = plan_future_cross_shot(
            opt.sr_geometry,
            luma,
            &coarse,
            w,
            h,
            cw,
            ch,
            block,
            threshold,
            opt.stsr_motion_radius,
            0,
            frames,
            base,
        );
        let dirty_pixels: u64 = plans.iter().map(|fp| fp.compute_pixels).sum();
        cross_reference_replacements = refs;
        frames_plan.extend(plans);
        shots.push(ShotPlan {
            start: base,
            end: base + frames,
            strategy: "cross_reference_future_dag".into(),
            adjacent_input_psnr_min: 0.0,
            adjacent_input_psnr_mean: 0.0,
            drift_band_fraction: 0.0,
            warp_interval: 0,
            warp_anchors: Vec::new(),
            dirty_leaf_fraction: dirty_pixels as f32 / (frames * pixels).max(1) as f32,
        });
    } else {
    for si in 0..cuts_local.len() - 1 {
        let s = cuts_local[si];
        let e = cuts_local[si + 1].min(frames);
        // Joint RIFE combo never enters the drift-warp branch (warp reuse is
        // disabled there), so full adjacent-PSNR statistics per window are
        // dead work in this path. Skipping them removes a large planner
        // consumer that otherwise competes with RIFE decode and MoeSR.
        let (amin, amean, band, drift) = if opt.rife_combo {
            (0.0, 0.0, 0.0, false)
        } else {
            let adj = adjacent_luma_psnr(
                luma,
                pixels,
                s,
                e,
                plan_workers(e.saturating_sub(s + 1)),
            );
            shot_is_drift(&adj)
        };
        if drift
            && history_db.is_none()
            && !opt.stsr_no_reuse
            && !parity_reference
            && !opt.rife_combo
            && shot_brightness_excursion(luma, w, h, s, e) <= 12.0
        {
            let k = opt.stsr_warp_interval.max(2);
            let (anchors, drift_frames) =
                plan_drift_frames(opt, &coarse, cw, ch, w, h, s, e, base);
            let mut warp_count = 0usize;
            let mut integer2_count = 0usize;
            let similarity_branch = drift_frames
                .iter()
                .filter_map(|f| f.warp.as_ref())
                .all(|w| {
                    warp_count += 1;
                    if w.integer_zoom == Some(2) {
                        integer2_count += 1;
                    }
                    let (scale, _angle, anis) = similarity_metrics(w);
                    anis < 0.02 && (scale - 1.0).abs() > 1e-4
                });
            let integer2_branch = warp_count > 0 && integer2_count == warp_count;
            frames_plan.extend(drift_frames);
            shots.push(ShotPlan {
                start: base + s,
                end: base + e,
                strategy: if integer2_branch {
                    "anchor_integer2_warp".into()
                } else if similarity_branch {
                    "anchor_similarity_warp".into()
                } else {
                    "anchor_affine_warp".into()
                },
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: k,
                warp_anchors: anchors,
                dirty_leaf_fraction: 0.0,
            });
        } else if opt.stsr_no_reuse {
            for t in s..e {
                frames_plan.push(FramePlan {
                    index: base + t,
                    rects: vec![RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 }],
                    tiles: Vec::new(),
                    warp: None,
                    compute_pixels: pixels as u64,
                    reuse_pixels: 0,
                });
            }
            shots.push(ShotPlan {
                start: base + s,
                end: base + e,
                strategy: "no_reuse".into(),
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: 0,
                warp_anchors: Vec::new(),
                dirty_leaf_fraction: 1.0,
            });
        } else if opt.stsr_cross_reference {
            let (plans, refs) = plan_future_cross_shot(
                opt.sr_geometry,
                luma,
                &coarse,
                w,
                h,
                cw,
                ch,
                block,
                threshold,
                opt.stsr_motion_radius,
                s,
                e,
                base,
            );
            let dirty_pixels: u64 = plans.iter().map(|fp| fp.compute_pixels).sum();
            let count_frames = plans.len() as u64;
            cross_reference_replacements += refs;
            frames_plan.extend(plans);
            shots.push(ShotPlan {
                start: base + s,
                end: base + e,
                strategy: "cross_reference_future_dag".into(),
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: 0,
                warp_anchors: Vec::new(),
                dirty_leaf_fraction: dirty_pixels as f32
                    / (count_frames * pixels as u64).max(1) as f32,
            });
        } else {
            let mut dirty_pixels = 0u64;
            let mut count_frames = 0u64;
            let n = e - s;
            let mut slots: Vec<Option<FramePlan>> = (0..n).map(|_| None).collect();
            let luma_slice: &[u16] = plan_luma;
            let coarse_slice: &[u16] = plan_coarse;
            let prev_coarse_slice: Option<&[u16]> = prev_coarse_single.as_deref();
            let prev2_coarse_slice: Option<&[u16]> = prev2_coarse_single.as_deref();
            let refresh = causal_refresh_flags(luma, w, h, s, e, opt.stsr_refresh_psnr);
            let refresh_slice: &[bool] = &refresh;
            let workers = plan_workers(n);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|tid| {
                        let t0 = s + tid * n / workers;
                        let t1 = s + (tid + 1) * n / workers;
                        scope.spawn(move || -> Vec<(usize, FramePlan)> {
                            (t0..t1)
                                .map(|t| {
                                    let force_full = if parity_reference {
                                        // Cross window we can continue both
                                        // parity chains from the previous two
                                        // luma frames. A hard cut inside the
                                        // window still restarts with two full
                                        // frames of the new shot.
                                        let window_tail =
                                            s == 0 && parity_carry && !cut_at_start && t < 2;
                                        (t < s + 2 && !window_tail)
                                            || (t > s && refresh_slice[t - s])
                                    } else {
                                        refresh_slice[t - s]
                                            && !(t == 0 && carry_prev && !cut_at_start)
                                            && !(cross_cut_reuse && t + luma_offset > 0)
                                    };
                                    let fp = if force_full {
                                        FramePlan {
                                            index: base + t,
                                            rects: vec![RectPlan {
                                                x: 0,
                                                y: 0,
                                                w: w as u32,
                                                h: h as u32,
                                            }],
                                            tiles: Vec::new(),
                                            warp: None,
                                            compute_pixels: pixels as u64,
                                            reuse_pixels: 0,
                                        }
                                    } else if parity_reference && t == 0 {
                                        // Continue the even parity chain from
                                        // frame base-2 carried by the decoder.
                                        let mut tmp_luma = Vec::with_capacity(2 * pixels);
                                        tmp_luma.extend_from_slice(prev2_luma.unwrap());
                                        tmp_luma.extend_from_slice(&luma[..pixels]);
                                        let mut tmp_coarse = Vec::with_capacity(2 * cw * ch);
                                        tmp_coarse.extend_from_slice(
                                            prev2_coarse_slice.as_deref().unwrap_or(&[]),
                                        );
                                        tmp_coarse.extend_from_slice(&coarse_slice[..cw * ch]);
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            1,
                                            base,
                                            0,
                                            Some(base - 2),
                                            &tmp_luma,
                                            &tmp_coarse,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    } else if parity_reference && t == 1 {
                                        // Continue the odd/interpolated parity
                                        // chain from frame base-1.
                                        let mut tmp_luma = Vec::with_capacity(2 * pixels);
                                        tmp_luma.extend_from_slice(prev_luma.unwrap());
                                        tmp_luma.extend_from_slice(
                                            &luma[pixels..2 * pixels],
                                        );
                                        let mut tmp_coarse = Vec::with_capacity(2 * cw * ch);
                                        tmp_coarse.extend_from_slice(
                                            prev_coarse_slice.as_deref().unwrap_or(&[]),
                                        );
                                        tmp_coarse.extend_from_slice(
                                            &coarse_slice[cw * ch..2 * cw * ch],
                                        );
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            1,
                                            base + 1,
                                            0,
                                            Some(base - 1),
                                            &tmp_luma,
                                            &tmp_coarse,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    } else if parity_reference {
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            t,
                                            base + t,
                                            t - 2,
                                            Some(base + t - 2),
                                            luma_slice,
                                            coarse_slice,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    } else if t == 0 && carry_prev {
                                        // Two-frame scratch lets frame 0 use the
                                        // previous window's last frame as reference.
                                        let mut tmp_luma = Vec::with_capacity(2 * pixels);
                                        tmp_luma.extend_from_slice(prev_luma.unwrap());
                                        tmp_luma.extend_from_slice(&luma[..pixels]);
                                        let mut tmp_coarse = Vec::with_capacity(2 * cw * ch);
                                        tmp_coarse.extend_from_slice(
                                            prev_coarse_slice.unwrap_or(&[]),
                                        );
                                        tmp_coarse.extend_from_slice(&coarse_slice[..cw * ch]);
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            1,
                                            base,
                                            0,
                                            None,
                                            &tmp_luma,
                                            &tmp_coarse,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    } else {
                                        causal_frame_plan(
                                            opt.sr_geometry,
                                            t,
                                            base + t,
                                            t - 1,
                                            None,
                                            luma_slice,
                                            coarse_slice,
                                            w,
                                            h,
                                            cw,
                                            ch,
                                            block,
                                            threshold,
                                            opt.stsr_motion_radius,
                                        )
                                    };
                                    // An interpolation can be closer to its own source
                                    // than the previous interpolation. Use only references
                                    // inside this shot. A single source keeps row copies contiguous.
                                    let fp = if try_original && t > s && (base + t) % 2 == 1
                                        && !fp.rects.is_empty() && !refresh_slice[t - s] {
                                        let alt = causal_frame_plan(
                                            opt.sr_geometry, t, base + t, t - 1, None, luma_slice, coarse_slice,
                                            w, h, cw, ch, block, threshold, opt.stsr_motion_radius,
                                        );
                                        if rect_work(opt.sr_geometry, &alt.rects, w as u32, h as u32)
                                            < rect_work(opt.sr_geometry, &fp.rects, w as u32, h as u32) {
                                            alt
                                        } else {
                                            fp
                                        }
                                    } else {
                                        fp
                                    };
                                    (t - s, fp)
                                })
                                .collect()
                        })
                    })
                    .collect();
                for handle in handles {
                    for (idx, fp) in handle.join().unwrap() {
                        slots[idx] = Some(fp);
                    }
                }
            });
            if std::env::var_os("STSR_LOCAL_REFRESH").is_some() {
                temporal::refresh_references(slots.iter_mut().rev().flatten(), nx, ny, block);
            }
            let mut history = history::History::default();
            for fp in slots {
                let mut fp = fp.context("Missing window causal frame plan")?;
                if let Some(db) = history_db.filter(|db| *db > 0.0 && !parity_reference) {
                    let offset = (fp.index - base) * pixels;
                    history.guard_stream(&mut fp, &luma[offset..offset + pixels], w, h,
                        block, db, opt.sr_geometry)?;
                }
                dirty_pixels += fp.compute_pixels;
                count_frames += 1;
                frames_plan.push(fp);
            }
            shots.push(ShotPlan {
                start: base + s,
                end: base + e,
                strategy: "causal_motion_quadtree".into(),
                adjacent_input_psnr_min: amin,
                adjacent_input_psnr_mean: amean,
                drift_band_fraction: band,
                warp_interval: 0,
                warp_anchors: Vec::new(),
                dirty_leaf_fraction: dirty_pixels as f32
                    / (count_frames * pixels as u64).max(1) as f32,
            });
        }
    }
    }
    ensure!(frames_plan.len() == frames, "Window frame plan length mismatch");
    finish_window_plan(opt, source, base, frames_plan, threshold, cuts_local, shots, cross_reference_replacements)
}

fn finish_window_plan(
    opt: &Args, source: &Source, base: usize, frames_plan: Vec<FramePlan>, threshold: f32,
    cuts_local: Vec<usize>, shots: Vec<ShotPlan>, cross_reference_replacements: usize,
) -> Result<Plan> {
    let (w, h) = (source.w, source.h);
    let pixels = w * h;
    let frames = frames_plan.len();
    let block = opt.stsr_block as usize;
    let (nx, ny) = (w.div_ceil(block), h.div_ceil(block));
    let mut total_pixels = 0u64;
    let mut compute_pixels = 0u64;
    let mut reuse_pixels = 0u64;
    let mut compute_frames = 0u64;
    let mut full_reuse_frames = 0u64;
    let mut warp_frames = 0u64;
    let mut anchor_frames = 0u64;
    let mut compute_rects = 0u64;
    let mut physical_patch_pixels = 0u64;
    for fp in &frames_plan {
        total_pixels += pixels as u64;
        compute_pixels += fp.compute_pixels;
        reuse_pixels += fp.reuse_pixels;
        if fp.rects.is_empty() {
            full_reuse_frames += 1;
        } else {
            compute_frames += 1;
        }
        if fp.warp.is_some() {
            warp_frames += 1;
        }
        if fp.rects.len() == 1
            && fp.rects[0].x == 0
            && fp.rects[0].y == 0
            && fp.rects[0].w == w as u32
            && fp.rects[0].h == h as u32
        {
            anchor_frames += 1;
        }
        compute_rects += fp.rects.len() as u64;
        for r in &fp.rects {
            let (pw, ph) = opt.sr_geometry.dims(r, w as u32, h as u32);
            physical_patch_pixels += pw as u64 * ph as u64;
        }
    }
    let global_cuts: Vec<usize> = cuts_local.iter().map(|&c| base + c).collect();
    let group = GroupPlan { start: base, end: base + frames, frames: frames_plan };
    Ok(Plan {
        bridge: Vec::new(),
        flow: Vec::new(),
        version: PLAN_VERSION,
        input: opt.input.to_string_lossy().into_owned(),
        input_sha256: String::new(),
        model_sha256: String::new(),
        width: w,
        height: h,
        frames,
        block: block as u32,
        nx,
        ny,
        threshold,
        motion_radius: if opt.stsr_rife_inter { 0 } else { opt.stsr_motion_radius },
        warp_interval: opt.stsr_warp_interval,
        cuts: global_cuts,
        keyframes: vec![base],
        groups: vec![group],
        shots,
        total_pixels,
        compute_pixels,
        reuse_pixels,
        compute_frames,
        full_reuse_frames,
        warp_frames,
        anchor_frames,
        compute_rects,
        physical_patch_pixels,
        full_frame_pixels: pixels as u64 * frames as u64,
        cross_reference: opt.stsr_cross_reference,
        cross_reference_replacements,
    })
}

// For every clamped 10-bit studio code, the rounded 1023/876 expansion
// equals x plus this fixed-point 147/876 term. Exhaustively tested below.
#[inline]
fn expand_luma10(code: u16) -> u16 {
    let x = code.saturating_sub(64).min(876);
    x + ((x as u32 * 10997 + 33124) >> 16) as u16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn append_luma_avx2(dst: &mut Vec<u16>, src: &[u16]) {
    use std::arch::x86_64::*;
    dst.reserve(src.len());
    let start = dst.len();
    let n = src.len() / 16 * 16;
    unsafe {
        let out = dst.as_mut_ptr().add(start);
        for i in (0..n).step_by(16) {
            let y = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let x = _mm256_min_epu16(_mm256_subs_epu16(y, _mm256_set1_epi16(64)), _mm256_set1_epi16(876));
            let k = _mm256_set1_epi16(10997);
            let hi = _mm256_mulhi_epu16(x, k);
            let lo = _mm256_mullo_epi16(x, k);
            // Adding 33124 carries if the unsigned low word is >= 32412.
            let carry = _mm256_cmpgt_epi16(_mm256_xor_si256(lo, _mm256_set1_epi16(i16::MIN)), _mm256_set1_epi16(-357));
            let result = _mm256_sub_epi16(_mm256_add_epi16(x, hi), carry);
            _mm256_storeu_si256(out.add(i).cast(), result);
        }
        dst.set_len(start + n);
    }
    dst.extend(src[n..].iter().copied().map(expand_luma10));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn append_luma_avx512(dst: &mut Vec<u16>, src: &[u16]) {
    use std::arch::x86_64::*;
    dst.reserve(src.len());
    let start = dst.len();
    let n = src.len() / 32 * 32;
    // Both buffers cover n words. Commit the initialized portion before the tail.
    unsafe {
        let out = dst.as_mut_ptr().add(start);
        for i in (0..n).step_by(32) {
            let y = _mm512_loadu_si512(src.as_ptr().add(i).cast());
            let x = _mm512_min_epu16(_mm512_subs_epu16(y, _mm512_set1_epi16(64)), _mm512_set1_epi16(876));
            let k = _mm512_set1_epi16(10997);
            let sum = _mm512_add_epi16(x, _mm512_mulhi_epu16(x, k));
            let carry = _mm512_cmpge_epu16_mask(_mm512_mullo_epi16(x, k), _mm512_set1_epi16(32412));
            let result = _mm512_mask_add_epi16(sum, carry, sum, _mm512_set1_epi16(1));
            _mm512_storeu_si512(out.add(i).cast(), result);
        }
        dst.set_len(start + n);
    }
    dst.extend(src[n..].iter().copied().map(expand_luma10));
}

fn append_luma10(dst: &mut Vec<u16>, src: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        unsafe { append_luma_avx512(dst, src) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: checked the CPU feature. The kernel reserves its output.
        unsafe { append_luma_avx2(dst, src) };
        return;
    }
    dst.extend(src.iter().copied().map(expand_luma10));
}

fn cpu_luma_from_native(
    frames: &[Vec<u16>],
    prev_y: Option<&[u16]>,
    pixels: usize,
    p010: bool,
) -> (Vec<u16>, Option<Vec<u16>>) {
    let map = |v: u16| expand_luma10(if p010 { v >> 6 } else { v });
    let mut luma = Vec::with_capacity(frames.len() * pixels);
    for f in frames {
        luma.extend(f[..pixels].iter().map(|&v| map(v)));
    }
    let prev = prev_y.map(|y| y[..pixels].iter().map(|&v| map(v)).collect());
    (luma, prev)
}

#[cfg(windows)]
fn build_window_plan_gpu(
    opt: &Args,
    source: &Source,
    frames: &[Vec<u16>],
    prev_y: Option<&[u16]>,
    planner: &crate::gpuplan::GpuPlanner,
    base: usize,
    p010: bool,
) -> Result<Plan> {
    let w = source.w;
    let h = source.h;
    let pixels = w * h;
    let frames_n = frames.len();
    ensure!(frames_n > 0, "empty GPU planning window");
    let block = opt.stsr_block as usize;
    let nx = w.div_ceil(block);
    let ny = h.div_ceil(block);
    let nblocks = nx * ny;
    let carry = prev_y.is_some();
    let slice_off = usize::from(carry);
    let need_mse = opt.stsr_refresh_psnr > 0.0;
    let analysis = planner.analyze(frames, prev_y, p010, need_mse)?;
    ensure!(
        analysis.blocks.len() >= frames_n * nblocks,
        "GPU planner returned too few block stats"
    );
    let fallback_cpu = |frames: &[Vec<u16>], prev_y: Option<&[u16]>| -> Result<Plan> {
        let (luma, prev_luma) = cpu_luma_from_native(frames, prev_y, pixels, p010);
        build_window_plan(opt, source, &luma, prev_luma.as_deref(), None, None, None, base)
    };

    // Cut detection from GPU histogram/MAD sums (same thresholds as
    // detect_cuts_full).
    let cols4 = w.div_ceil(4);
    let rows4 = h.div_ceil(4);
    let samples4 = (cols4 * rows4) as f64;
    let mut cuts = vec![0usize];
    for t in 1..frames_n {
        let cur = &analysis.cuts[t + slice_off];
        let prev = &analysis.cuts[t - 1 + slice_off];
        let hd: f64 = cur
            .hist
            .iter()
            .zip(prev.hist.iter())
            .map(|(&a, &b)| a.abs_diff(b) as u64)
            .sum::<u64>() as f64
            / (2.0 * samples4);
        let mad = cur.mad4 as f64 / samples4;
        if hd > 0.16 && mad > 24.0 * 4.0 {
            cuts.push(t);
        }
    }
    let cols8 = w.div_ceil(8);
    let rows8 = h.div_ceil(8);
    let samples8 = (cols8 * rows8) as f64;
    let mad_between = |a: usize, b: usize| -> f64 {
        analysis.pair_mad8(a + slice_off, b + slice_off) as f64 / samples8
    };
    let raw = cuts.clone();
    cuts.clear();
    cuts.push(0);
    let mut skip_next = false;
    for &t in raw.iter().skip(1) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if t + 1 < frames_n {
            let d_pc = mad_between(t - 1, t);
            let d_pf = mad_between(t - 1, t + 1);
            let d_cf = mad_between(t, t + 1);
            if d_pc > 6.0 && d_pf < 0.55 * d_pc && d_cf > 0.70 * d_pc {
                skip_next = true;
                continue;
            }
        }
        cuts.push(t);
    }
    cuts.push(frames_n);

    // Adjacent-frame PSNR from the sum of per-block zero-motion MSE.
    let mut adj_by_t = vec![200.0f32; frames_n];
    for t in 1..frames_n {
        let sum: u64 = analysis.blocks[t * nblocks..(t + 1) * nblocks]
            .iter()
            .map(|b| b.mse0 as u64)
            .sum();
        adj_by_t[t] = psnr_from_mse(sum as f64 / pixels as f64);
    }
    let brightness_excursion = |s: usize, e: usize| -> f32 {
        if e <= s + 1 {
            return 0.0;
        }
        let mean = |t: usize| -> f32 {
            let c = &analysis.cuts[t + slice_off];
            (c.bright_sum as u64) as f32 / (c.bright_count as u64) as f32
        };
        let mut max_step = 0.0f32;
        let mut prev = mean(s);
        let first = prev;
        for t in s + 1..e {
            let cur = mean(t);
            max_step = max_step.max((cur - prev).abs());
            prev = cur;
        }
        (prev - first).abs().max(max_step * 2.0)
    };
    // Drift/warp shots need the ECC affine planner and full luma; fall back
    // to the CPU planner for the entire window when one is detected.
    for si in 0..cuts.len() - 1 {
        let s = cuts[si];
        let e = cuts[si + 1].min(frames_n);
        let adj = if e > s + 1 { &adj_by_t[s + 1..e] } else { &[] };
        let (_, _, _, drift) = shot_is_drift(adj);
        if drift && !opt.stsr_no_reuse && brightness_excursion(s, e) <= 12.0 {
            return fallback_cpu(frames, prev_y);
        }
    }

    let mut frames_plan: Vec<FramePlan> = Vec::with_capacity(frames_n);
    let mut shots: Vec<ShotPlan> = Vec::new();
    for si in 0..cuts.len() - 1 {
        let s = cuts[si];
        let e = cuts[si + 1].min(frames_n);
        let adj = if e > s + 1 { &adj_by_t[s + 1..e] } else { &[] };
        let (amin, amean, band, _) = shot_is_drift(adj);
        let mut refresh = vec![false; e - s];
        refresh[0] = true;
        if opt.stsr_refresh_psnr > 0.0 {
            let mut last = s;
            for t in s + 1..e {
                let anchor_sum = if last == t {
                    0
                } else {
                    analysis.pair_mse(last + slice_off, t + slice_off)
                };
                let adjacent_sum: u64 = analysis.blocks[t * nblocks..(t + 1) * nblocks]
                    .iter()
                    .map(|b| b.mse0 as u64)
                    .sum();
                let anchor_drift = psnr_from_mse(anchor_sum as f64 / pixels as f64);
                let adjacent_psnr = psnr_from_mse(adjacent_sum as f64 / pixels as f64);
                if anchor_drift < opt.stsr_refresh_psnr && adjacent_psnr >= 40.0 {
                    refresh[t - s] = true;
                    last = t;
                }
            }
        }
        let mut dirty_pixels = 0u64;
        let mut count_frames = 0u64;
        for t in s..e {
            let fp = if refresh[t - s] && !(t == 0 && carry) {
                FramePlan {
                    index: base + t,
                    rects: vec![RectPlan {
                        x: 0,
                        y: 0,
                        w: w as u32,
                        h: h as u32,
                    }],
                    tiles: Vec::new(),
                    warp: None,
                    compute_pixels: pixels as u64,
                    reuse_pixels: 0,
                }
            } else if t == 0 && carry {
                causal_frame_plan_from_gpu_stats(
                    &analysis.blocks,
                    0,
                    base,
                    None,
                    w,
                    h,
                    block,
                    nx,
                    ny,
                    opt.stsr_threshold,
                    opt.stsr_motion_radius,
                )
            } else {
                causal_frame_plan_from_gpu_stats(
                    &analysis.blocks,
                    t,
                    base + t,
                    None,
                    w,
                    h,
                    block,
                    nx,
                    ny,
                    opt.stsr_threshold,
                    opt.stsr_motion_radius,
                )
            };
            dirty_pixels += fp.compute_pixels;
            count_frames += 1;
            frames_plan.push(fp);
        }
        shots.push(ShotPlan {
            start: base + s,
            end: base + e,
            strategy: "causal_motion_quadtree".into(),
            adjacent_input_psnr_min: amin,
            adjacent_input_psnr_mean: amean,
            drift_band_fraction: band,
            warp_interval: 0,
            warp_anchors: Vec::new(),
            dirty_leaf_fraction: dirty_pixels as f32
                / (count_frames * pixels as u64).max(1) as f32,
        });
    }
    ensure!(
        frames_plan.len() == frames_n,
        "GPU window frame plan length mismatch"
    );
    let mut total_pixels = 0u64;
    let mut compute_pixels = 0u64;
    let mut reuse_pixels = 0u64;
    let mut compute_frames = 0u64;
    let mut full_reuse_frames = 0u64;
    let mut warp_frames = 0u64;
    let mut anchor_frames = 0u64;
    let mut compute_rects = 0u64;
    let mut physical_patch_pixels = 0u64;
    for fp in &frames_plan {
        total_pixels += pixels as u64;
        compute_pixels += fp.compute_pixels;
        reuse_pixels += fp.reuse_pixels;
        if fp.rects.is_empty() {
            full_reuse_frames += 1;
        } else {
            compute_frames += 1;
        }
        if fp.warp.is_some() {
            warp_frames += 1;
        }
        if fp.rects.len() == 1
            && fp.rects[0].x == 0
            && fp.rects[0].y == 0
            && fp.rects[0].w == w as u32
            && fp.rects[0].h == h as u32
        {
            anchor_frames += 1;
        }
        compute_rects += fp.rects.len() as u64;
        for r in &fp.rects {
            let (pw, ph) = opt.sr_geometry.dims(r, w as u32, h as u32);
            physical_patch_pixels += pw as u64 * ph as u64;
        }
    }
    let global_cuts: Vec<usize> = cuts.iter().map(|&c| base + c).collect();
    let group = GroupPlan {
        start: base,
        end: base + frames_n,
        frames: frames_plan,
    };
    Ok(Plan {
        bridge: Vec::new(),
        flow: Vec::new(),
        version: PLAN_VERSION,
        input: opt.input.to_string_lossy().into_owned(),
        input_sha256: String::new(),
        model_sha256: String::new(),
        width: w,
        height: h,
        frames: frames_n,
        block: block as u32,
        nx,
        ny,
        threshold: opt.stsr_threshold,
        motion_radius: opt.stsr_motion_radius,
        warp_interval: opt.stsr_warp_interval,
        cuts: global_cuts,
        keyframes: vec![base],
        groups: vec![group],
        shots,
        total_pixels,
        compute_pixels,
        reuse_pixels,
        compute_frames,
        full_reuse_frames,
        warp_frames,
        anchor_frames,
        compute_rects,
        physical_patch_pixels,
        full_frame_pixels: pixels as u64 * frames_n as u64,
        cross_reference: opt.stsr_cross_reference,
        cross_reference_replacements: 0,
    })
}

struct RawWindow {
    start: usize,
    queue_limit: usize,
    frames: Vec<Vec<u16>>,
    luma: Vec<u16>,
    prev_luma: Option<Vec<u16>>,
    prev2_luma: Option<Vec<u16>>,
    prev_y: Option<Vec<u16>>,
    full_reuse_prev2: Vec<bool>,
}

struct PlannedWindow {
    plan: Arc<Plan>,
    queue_limit: usize,
    frames: Vec<Vec<u16>>,
}

struct FinishedWindow {
    tracking: Vec<Vec<u16>>,
    plan: Arc<Plan>,
    outputs: Vec<Option<Vec<u8>>>,
    hybrid_frames: HashSet<usize>,
}

#[derive(Clone, Default)]
struct PaceStats {
    queued_at_secs: Vec<f64>,
    target_fps: f64,
    frames: u64,
    deadline_misses: u64,
    max_lateness_ms: f64,
    max_delivery_late_ms: f64,
    max_interval_ms: f64,
    p99_interval_ms: f64,
    start_latency_secs: f64,
    delivery_span_secs: f64,
    preload_actual_secs: f64,
    preload_inventory_frames: u64,
    preload_timed_out: bool,
}

#[derive(Clone, Default)]
struct RealtimeSchedStats {
    frame_scheduler: bool,
    preload_target_frames: usize,
    lookahead_frames: usize,
    plans_admitted: u64,
    full_jobs_counted: u64,
    foreground_jobs: u64,
    full_jobs_prefetched: u64,
    full_prefetch_lead_sum: u64,
    full_prefetch_lead_max: u64,
    max_pending_frames: usize,
    max_pending_windows: usize,
    max_in_flight: usize,
}

type WindowRunTuple = (
    Duration,
    usize,
    Duration,
    usize,
    (Duration, Duration, Duration, Duration),
    WindowAggregate,
    RealtimeSchedStats,
);

/// Limited-range 10-bit Y shifted into a 16-bit container, normalized to
/// the 0..1023 planning domain.
fn plan_luma10(frame: &[u16], pixels: usize) -> Vec<u16> {
    frame[..pixels]
        .iter()
        .map(|&v| expand_luma10(v >> 6))
        .collect()
}

/// First video packet presentation timestamp at or after `seek` (seconds).
/// Used to aim parallel decoders half a frame before an exact frame boundary.
fn first_packet_pts(input: &Path, seek: f64) -> Option<f64> {
    let output = ff_tool("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-read_intervals",
            &format!("{seek}%+20"),
            "-show_entries",
            "packet=pts_time:format=start_time",
            "-of",
            "compact=p=1:nk=1",
        ])
        .arg(input)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let start = text.lines()
        .find_map(|s| s.strip_prefix("format|")?.parse::<f64>().ok())
        .unwrap_or(0.0);
    text.lines()
        .filter_map(|s| s.strip_prefix("packet|")?.split('|').next()?.parse::<f64>().ok())
        .map(|t| t - start)
        .filter(|&t| t >= seek - 1e-6)
        .min_by(f64::total_cmp)
}

// Count completed outputs at their deadlines. The frame held by the
// consumer counts towards the reserve, unassembled work never does.
fn delivery_inventory(queued: &[f64], origin: f64, fps: f64) -> (usize, usize, usize) {
    let (mut first, mut peak, mut misses) = (0, 0, 0);
    let mut ready = 0;
    for i in 0..queued.len() {
        let deadline = origin + i as f64 / fps;
        while ready < queued.len() && queued[ready] <= deadline {
            ready += 1;
        }
        let count = ready.saturating_sub(i);
        if i == 0 { first = count; }
        peak = peak.max(count);
        misses += usize::from(count == 0);
    }
    (first, peak, misses)
}

#[test]
fn inventory_excludes_late_frames_and_tracks_growth() {
    assert_eq!(delivery_inventory(&[0.1, 1.2, 1.3, 1.4], 1.0, 2.0), (1, 3, 0));
    assert_eq!(delivery_inventory(&[0.1, 1.6, 2.5], 1.0, 2.0), (1, 1, 2));
}

#[allow(clippy::too_many_arguments)]
fn pace_next_frame(
    fps: f64,
    trace: bool,
    spin_margin: Duration,
    origin: &mut Option<Instant>,
    prev: &mut Option<Instant>,
    intervals: &mut Vec<f64>,
    misses: &mut u64,
    max_late: &mut f64,
    max_delivery_late: &mut f64,
    frames: &mut u64,
) {
    let ready = Instant::now();
    let origin = *origin.get_or_insert(ready);
    let deadline = origin + Duration::from_secs_f64(*frames as f64 / fps);
    let late = ready.saturating_duration_since(deadline).as_secs_f64();
    // Frame zero can only be "late" by the few microseconds between setting
    // the playback origin and entering this function; that is setup cost, not
    // an underrun. Every subsequent frame is measured against the same origin.
    if late > 0.0 && *frames > 0 {
        *misses += 1;
        *max_late = max_late.max(late);
        if trace && late > 0.0 {
            eprintln!(
                "STSR pace late frame={} late_ms={:.2}",
                *frames,
                late * 1000.0
            );
        }
    }
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remain = deadline - now;
        if remain > spin_margin {
            std::thread::sleep(remain - spin_margin);
        } else {
            std::hint::spin_loop();
        }
    }
    let delivered = Instant::now();
    *max_delivery_late = max_delivery_late.max(delivered.saturating_duration_since(deadline).as_secs_f64());
    if let Some(previous) = *prev {
        let interval_ms = delivered.duration_since(previous).as_secs_f64() * 1000.0;
        intervals.push(interval_ms);
        if trace && interval_ms > 100.0 {
            eprintln!(
                "STSR pace interval frame={} interval_ms={:.2}",
                *frames, interval_ms
            );
        }
    }
    *prev = Some(delivered);
    *frames += 1;
}

/// Reuse a buffer whose previous frame has already been written. In paced mode
/// the delivery thread returns buffers through `recycle_rx`; the shader input
/// path additionally forwards those buffers back to the main thread's shader
/// pool because that pool expects its own output allocations returned.
fn take_writer_buffer(
    spare: &mut Option<Vec<u8>>,
    recycle_rx: Option<&mpsc::Receiver<Arc<Vec<u8>>>>,
    output_size: usize,
    zero: bool,
    return_to_shader: Option<&mpsc::SyncSender<Vec<u8>>>,
) -> Vec<u8> {
    if let Some(rx) = recycle_rx {
        while let Ok(arc) = rx.try_recv() {
            if let Ok(mut buf) = Arc::try_unwrap(arc) {
                if let Some(tx) = return_to_shader {
                    match tx.try_send(buf) {
                        Ok(()) => continue,
                        Err(mpsc::TrySendError::Full(mut buf))
                        | Err(mpsc::TrySendError::Disconnected(mut buf)) => {
                            // The bounded shader pool is already full. Use
                            // this returned buffer for the current frame
                            // instead of accumulating 25 MB vectors in an
                            // unbounded channel.
                            if zero {
                                buf.fill(0);
                            }
                            return buf;
                        }
                    }
                }
                if zero {
                    buf.fill(0);
                }
                return buf;
            }
        }
    }
    let mut buf = spare.take().unwrap_or_else(|| vec![0u8; output_size]);
    if zero {
        buf.fill(0);
    }
    buf
}

/// Keep a short ring of recent assembled frames so a plan can explicitly
/// reference the same-parity frame two output slots earlier. The ring owns an
/// Arc, so a referenced frame cannot be recycled while a later tile reads it.
fn recent_frame(
    recent: &VecDeque<(usize, Arc<Vec<u8>>)>,
    index: usize,
) -> Option<Arc<Vec<u8>>> {
    recent
        .iter()
        .rev()
        .find(|(i, _)| *i == index)
        .map(|(_, frame)| Arc::clone(frame))
}

fn retain_recent_frame(
    recent: &mut VecDeque<(usize, Arc<Vec<u8>>)>,
    index: usize,
    frame: Arc<Vec<u8>>,
    keep: usize,
    spare: &mut Option<Vec<u8>>,
    output_size: usize,
    return_to_shader: Option<&mpsc::SyncSender<Vec<u8>>>,
) {
    recent.push_back((index, frame));
    while recent.len() > keep {
        if let Some((_, old)) = recent.pop_front()
            && let Ok(buf) = Arc::try_unwrap(old)
            && buf.len() == output_size
        {
            if let Some(old) = spare.replace(buf)
                && let Some(tx) = return_to_shader
            {
                let _ = tx.try_send(old);
            }
        }
    }
}

/// Relative-cost proxy for one RealESR sparse job. The absolute scale is
/// adapted online from wall-time observations; the shape is a per-patch
/// launch cost plus a per-pixel matrix cost.
fn real_frame_proxy_ms(fp: &FramePlan, width: usize, height: usize) -> f64 {
    if fp.rects.is_empty() {
        return 0.0;
    }
    let mut physical = 0u64;
    for r in &fp.rects {
        let (pw, ph) = Geometry::default().dims(r, width as u32, height as u32);
        physical += pw as u64 * ph as u64;
    }
    0.8 + fp.rects.len() as f64 * 0.9 + physical as f64 / 4300.0
}

/// Greedy maximum-coverage selection: keep RealESR on as many frames as
/// possible while predicted frame work exceeds the window budget. Only frames
/// for which MoeSR is cheaper than RealESR are eligible; among them, pick the
/// largest time saving first.
fn greedy_hybrid_pick(
    real_costs_ms: &[f64],
    eligible: &[bool],
    hybrid_cost_ms: f64,
    budget_ms: f64,
) -> Vec<usize> {
    let mut predicted: f64 = real_costs_ms.iter().sum();
    let mut candidates: Vec<(usize, f64)> = real_costs_ms
        .iter()
        .enumerate()
        .filter(|&(i, &cost)| eligible.get(i).copied().unwrap_or(false) && cost > hybrid_cost_ms)
        .map(|(i, &cost)| (i, cost - hybrid_cost_ms))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut picked = Vec::new();
    for (i, saving) in candidates {
        if predicted <= budget_ms {
            break;
        }
        predicted -= saving;
        picked.push(i);
    }
    picked.sort_unstable();
    picked
}

const LIVE_JOB_PENDING: u8 = 0;
const LIVE_JOB_IN_FLIGHT: u8 = 1;
const LIVE_JOB_DONE: u8 = 2;

struct LiveJob {
    li: usize,
    abs_frame: usize,
    full_frame: bool,
    state: u8,
}

struct LiveWindow {
    planned: PlannedWindow,
    outputs: Vec<Option<Vec<u8>>>,
    jobs: Vec<LiveJob>,
    start: usize,
    len: usize,
}

struct LiveSlotOwner {
    start: usize,
    li: usize,
}

fn make_live_window(planned: PlannedWindow) -> (LiveWindow, u64) {
    let plan = Arc::clone(&planned.plan);
    let group = &plan.groups[0];
    let m = group.frames.len();
    let full_frame_pixels = plan.width as u64 * plan.height as u64;
    let mut jobs = Vec::new();
    let mut full_count = 0u64;
    for (li, fp) in group.frames.iter().enumerate() {
        if fp.rects.is_empty() {
            continue;
        }
        let full_frame =
            realtime::is_full_frame_compute(fp.compute_pixels, plan.width, plan.height)
                || fp.compute_pixels >= full_frame_pixels;
        if full_frame {
            full_count += 1;
        }
        jobs.push(LiveJob {
            li,
            abs_frame: fp.index,
            full_frame,
            state: LIVE_JOB_PENDING,
        });
    }
    (
        LiveWindow {
            outputs: (0..m).map(|_| None).collect(),
            start: group.start,
            len: m,
            jobs,
            planned,
        },
        full_count,
    )
}

fn collect_live_slot(
    slot: usize,
    engine: &mut dyn Engine,
    slots: &mut [Option<LiveSlotOwner>; 2],
    windows: &mut VecDeque<LiveWindow>,
) -> Result<()> {
    let Some(owner) = slots[slot].as_ref().map(|o| (o.start, o.li)) else {
        return Ok(());
    };
    engine.wait(slot)?;
    let output = engine.output(slot).to_vec();
    slots[slot] = None;
    let (start, li) = owner;
    let window = windows
        .iter_mut()
        .find(|w| w.start == start)
        .with_context(|| format!("Realtime GPU job owner window {start} disappeared"))?;
    ensure!(
        window.outputs[li].is_none(),
        "Realtime GPU job wrote frame {li} twice in window {start}"
    );
    window.outputs[li] = Some(output);
    let job = window
        .jobs
        .iter_mut()
        .find(|j| j.li == li)
        .with_context(|| format!("Realtime GPU job state missing for frame {}", start + li))?;
    ensure!(
        job.state == LIVE_JOB_IN_FLIGHT,
        "Realtime GPU job state was not in-flight for frame {}",
        start + li
    );
    job.state = LIVE_JOB_DONE;
    Ok(())
}

fn recv_live_plan(
    plan_rx: &mpsc::Receiver<Result<PlannedWindow>>,
) -> Result<Option<PlannedWindow>> {
    match plan_rx.recv() {
        Ok(Ok(planned)) => Ok(Some(planned)),
        Ok(Err(e)) => Err(e),
        Err(_) => Ok(None),
    }
}

/// Frame-aware main orchestrator for real-time region inference.
///
/// Windows enter a bounded look-ahead queue. Every new window is counted for
/// full-frame work immediately. GPU slots first take pending jobs from the
/// oldest unsent window. When that window has no further pending submission,
/// spare slots are filled with full-frame jobs from later windows in the
/// look-ahead. Completed future outputs stay in their window until all older
/// windows have been handed to the paced writer, so causal assembly order and
/// cross-window state are unchanged.
fn run_realtime_orchestrator(
    plan_rx: mpsc::Receiver<Result<PlannedWindow>>,
    out_tx: mpsc::SyncSender<Result<FinishedWindow>>,
    engine: &mut Option<Box<dyn Engine>>,
    lookahead_frames: usize,
    live: &LiveBuffer,
    process_start: Instant,
) -> Result<(WindowAggregate, usize, usize, Duration, usize, RealtimeSchedStats)> {
    let engine = engine
        .as_deref_mut()
        .context("STSR realtime scheduler requires a region engine")?;
    let rt_trace = std::env::var_os("STSR_REALTIME_TRACE").is_some();
    let mut aggregate = WindowAggregate::default();
    let mut stats = RealtimeSchedStats {
        frame_scheduler: true,
        preload_target_frames: live.target_frames,
        lookahead_frames,
        ..Default::default()
    };
    let mut windows: VecDeque<LiveWindow> = VecDeque::new();
    let mut slots: [Option<LiveSlotOwner>; 2] = [None, None];
    let mut pending_frames = 0usize;
    let mut input_done = false;
    let mut windows_received = 0usize;
    let mut frames_delivered = 0usize;
    let mut first_plan = Duration::ZERO;
    let mut first_window_frames = 0usize;
    let mut admitted_any = false;

    let mut admit = |planned: PlannedWindow,
                     windows: &mut VecDeque<LiveWindow>,
                     pending_frames: &mut usize,
                     aggregate: &mut WindowAggregate,
                     stats: &mut RealtimeSchedStats|
     -> Result<()> {
        let m = planned.plan.frames;
        ensure!(
            m == planned.plan.groups[0].frames.len() && planned.frames.len() == m,
            "Realtime look-ahead window shape mismatch"
        );
        if !admitted_any {
            admitted_any = true;
            first_plan = process_start.elapsed();
            first_window_frames = m;
        }
        let (window, full_count) = make_live_window(planned);
        let window_start = window.start;
        aggregate.add(&window.planned.plan);
        stats.plans_admitted += 1;
        stats.full_jobs_counted += full_count;
        *pending_frames += m;
        windows.push_back(window);
        stats.max_pending_frames = stats.max_pending_frames.max(*pending_frames);
        stats.max_pending_windows = stats.max_pending_windows.max(windows.len());
        if rt_trace {
            eprintln!(
                "RT admit window={window_start} frames={m} full_jobs={full_count} pending_frames={} t={:.3}",
                *pending_frames,
                process_start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    };

    loop {
        // Fill only the bounded decision horizon. One plan may exceed the
        // horizon when it is the first/only window; it is never dropped.
        while !input_done && pending_frames < lookahead_frames {
            match plan_rx.try_recv() {
                Ok(Ok(planned)) => {
                    admit(
                        planned,
                        &mut windows,
                        &mut pending_frames,
                        &mut aggregate,
                        &mut stats,
                    )?;
                }
                Ok(Err(e)) => return Err(e),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    input_done = true;
                    break;
                }
            }
        }
        if windows.is_empty() {
            if input_done {
                break;
            }
            match recv_live_plan(&plan_rx)? {
                Some(planned) => {
                    admit(
                        planned,
                        &mut windows,
                        &mut pending_frames,
                        &mut aggregate,
                        &mut stats,
                    )?;
                }
                None => {
                    input_done = true;
                    continue;
                }
            }
        }

        // The head window is handed to the writer only after every GPU job in
        // it has completed. Future full-frame results remain buffered.
        let head_ready = windows
            .front()
            .is_some_and(|w| w.jobs.iter().all(|j| j.state == LIVE_JOB_DONE));
        if head_ready {
            let window = windows.pop_front().context("Missing realtime head window")?;
            let m = window.len;
            pending_frames -= m;
            let plan = Arc::clone(&window.planned.plan);
            let plan_start = plan.groups[0].start;
            drop(window.planned.frames);
            // Backpressure the producer at the configured frame cap. The
            // delivery thread keeps consuming the ring, so low-motion windows
            // can fill the reserve above the startup target instead of
            // allocating unbounded 4K frames.
            ensure!(live.wait_for_room(m, live.max_frames), "STSR writer queue stalled");
            live.add_queued(m);
            if out_tx
                .send(Ok(FinishedWindow {
                    tracking: Vec::new(),
                    plan,
                    outputs: window.outputs,
                    hybrid_frames: HashSet::new(),
                }))
                .is_err()
            {
                live.take_queued(m);
                return Err(anyhow::anyhow!("STSR window writer stopped early"));
            }
            windows_received += 1;
            frames_delivered += m;
            if rt_trace {
                eprintln!(
                    "RT release window={} frames={} queued={} t={:.3}",
                    plan_start,
                    m,
                    live.queued_frames(),
                    process_start.elapsed().as_secs_f64()
                );
            }
            continue;
        }

        let free_slot = slots.iter().position(|s| s.is_none());
        let Some(slot) = free_slot else {
            // Two jobs are already in flight. Reap slot 0 before choosing the
            // next job so the oldest work cannot be starved by look-ahead.
            collect_live_slot(0, engine, &mut slots, &mut windows)?;
            continue;
        };

        let foreground = windows.front().and_then(|w| {
            w.jobs
                .iter()
                .position(|j| j.state == LIVE_JOB_PENDING)
                .map(|ji| (0usize, ji))
        });
        let future_full = if foreground.is_none() {
            let mut found = None;
            'future: for wi in 1..windows.len() {
                for (ji, job) in windows[wi].jobs.iter().enumerate() {
                    if job.state == LIVE_JOB_PENDING && job.full_frame {
                        found = Some((wi, ji));
                        break 'future;
                    }
                }
            }
            found
        } else {
            None
        };
        let lane = realtime::choose_lane(foreground.is_some(), future_full.is_some());
        let (wi, ji) = match lane {
            Some(JobLane::Foreground) => foreground.expect("foreground lane without a job"),
            Some(JobLane::FutureFull) => future_full.expect("future-full lane without a job"),
            None => {
                if let Some(occupied) = slots.iter().position(|s| s.is_some()) {
                    collect_live_slot(occupied, engine, &mut slots, &mut windows)?;
                    continue;
                }
                if input_done {
                    // All admitted windows with jobs should have been sent.
                    // This guard avoids a hot loop on a malformed empty plan.
                    std::thread::sleep(Duration::from_micros(200));
                    continue;
                }
                match recv_live_plan(&plan_rx)? {
                    Some(planned) => {
                        admit(
                            planned,
                            &mut windows,
                            &mut pending_frames,
                            &mut aggregate,
                            &mut stats,
                        )?;
                    }
                    None => input_done = true,
                }
                continue;
            }
        };

        let head_start = windows.front().map(|w| w.start).unwrap_or(0);
        {
            let window = &mut windows[wi];
            let job = &window.jobs[ji];
            let li = job.li;
            let abs_frame = job.abs_frame;
            let full_frame = job.full_frame;
            if lane == Some(JobLane::Foreground) {
                stats.foreground_jobs += 1;
            } else {
                let lead = abs_frame.saturating_sub(head_start) as u64;
                stats.full_jobs_prefetched += 1;
                stats.full_prefetch_lead_sum += lead;
                stats.full_prefetch_lead_max = stats.full_prefetch_lead_max.max(lead);
                if rt_trace {
                    eprintln!(
                        "RT prefetch_full frame={abs_frame} lead_frames={lead} t={:.3}",
                        process_start.elapsed().as_secs_f64()
                    );
                }
            }
            let _ = full_frame;
            let fp = &window.planned.plan.groups[0].frames[li];
            engine.upload(slot, &window.planned.frames[li], &fp.rects)?;
            engine.submit(slot, &fp.rects)?;
            window.jobs[ji].state = LIVE_JOB_IN_FLIGHT;
            slots[slot] = Some(LiveSlotOwner {
                start: window.start,
                li,
            });
        }
        stats.max_in_flight = stats
            .max_in_flight
            .max(slots.iter().filter(|s| s.is_some()).count());
    }

    ensure!(
        windows.is_empty() && slots.iter().all(Option::is_none),
        "Realtime scheduler ended with unfinished GPU work"
    );
    Ok((
        aggregate,
        windows_received,
        frames_delivered,
        first_plan,
        first_window_frames,
        stats,
    ))
}

// Track the input of the last actual shader refresh for each block. Comparing
// only consecutive frames would let small changes accumulate without bound.
fn inter_frame(
    refs: &mut [Vec<u16>; 2], index: usize, input: &[u16], w: usize, h: usize,
    block: usize, limit: f64,
) -> FramePlan {
    let pixels = w * h;
    let mut plan = FramePlan {
        index, rects: Vec::new(), tiles: Vec::new(), warp: None,
        compute_pixels: 0, reuse_pixels: pixels as u64,
    };
    let tile = |x, y, width, height, reference| ReuseTile {
        x, y, w: width, h: height, dx: 0, dy: 0, dc: 0, gain: 256, reference,
    };
    // The producer repeats A at a cut. Output it directly and invalidate
    // both references, even if the next shot starts in another window.
    if input.is_empty() {
        plan.tiles.push(tile(0, 0, w as u32, h as u32, None));
        refs[0].clear();
        refs[1].clear();
        return plan;
    }
    let [even, odd] = refs;
    let (prev, adjacent) = if index % 2 == 0 { (even, odd) } else { (odd, even) };
    if prev.is_empty() {
        prev.extend_from_slice(input);
        plan.rects.push(RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 });
        plan.compute_pixels = pixels as u64;
        plan.reuse_pixels = 0;
        return plan;
    }
    let (nx, ny) = (w.div_ceil(block), h.div_ceil(block));
    let mut dirty = vec![false; nx * ny];
    let mut use_adjacent = vec![false; nx * ny];
    for (i, flag) in dirty.iter_mut().enumerate() {
        let (x, y) = (i % nx * block, i / nx * block);
        let (x1, y1) = ((x + block).min(w), (y + block).min(h));
        // Zero-MV prediction cost on the original limited-range samples.
        // Include chroma-only transitions and retain out-of-range luma.
        let fits = |reference: &[u16], budget: u64| {
            let mut sum = 0u64;
            for plane in 0..3 {
                let step = if plane == 0 { 2 } else { 4 };
                for yy in (y..y1).step_by(step) {
                    let row = plane * pixels + yy * w;
                    for xx in (x..x1).step_by(step) {
                        let d = input[row + xx].abs_diff(reference[row + xx]) as u64;
                        sum += d * d;
                    }
                    if sum > budget {
                        return false;
                    }
                }
            }
            true
        };
        let budget = (limit * ((x1 - x) * (y1 - y)) as f64) as u64;
        if fits(prev, budget) {
            continue;
        }
        // After motion stops the other phase may already have a fresh
        // reconstruction. Use a stricter cost bound across phases.
        if fits(adjacent, budget / 2) {
            use_adjacent[i] = true;
            for plane in 0..3 {
                for row in y..y1 {
                    let at = plane * pixels + row * w;
                    prev[at + x..at + x1].copy_from_slice(&adjacent[at + x..at + x1]);
                }
            }
        } else {
            *flag = true;
        }
    }
    // An empty plan aliases the output two positions earlier.
    if !dirty.iter().any(|&v| v) && !use_adjacent.iter().any(|&v| v) {
        return plan;
    }
    plan.rects = component_rects(Geometry::default(), &dirty, nx, ny, block, w, h);
    // Merging can cover extra blocks. Keep those fresh samples as well.
    for r in &plan.rects {
        let (x, y) = (r.x as usize, r.y as usize);
        let (x1, y1) = (x + r.w as usize, y + r.h as usize);
        for row in (y..y1).step_by(block) {
            let at = row / block * nx;
            dirty[at + x / block..at + x1.div_ceil(block)].fill(true);
        }
        for plane in 0..3 {
            for row in y..y1 {
                let at = plane * pixels + row * w;
                prev[at + x..at + x1].copy_from_slice(&input[at + x..at + x1]);
            }
        }
    }
    for (i, &refresh) in dirty.iter().enumerate() {
        let (x, y) = (i % nx * block, i / nx * block);
        let (bw, bh) = (block.min(w - x), block.min(h - y));
        if refresh {
            plan.compute_pixels += (bw * bh) as u64;
        } else {
            let reference = (!use_adjacent[i]).then_some(index - 2);
            // Mixed references bypass the writer's single-source copy merger.
            if let Some(last) = plan.tiles.last_mut()
                && last.reference == reference && last.y == y as u32 && last.x + last.w == x as u32
            {
                last.w += bw as u32;
            } else {
                plan.tiles.push(tile(x as u32, y as u32, bw as u32, bh as u32, reference));
            }
        }
    }
    plan.reuse_pixels -= plan.compute_pixels;
    plan
}

/// Consume explicit RIFE full-reuse hints. An XREUSE_FULL inserted frame is
/// byte-identical to the inserted frame two output positions earlier, so its
/// plan becomes a zero-compute alias (empty rects + empty tiles + no warp).
fn apply_full_reuse_hints(plan: &mut Plan, flags: &[bool]) {
    let pixels = plan.width as u64 * plan.height as u64;
    let mut changed = false;
    for (i, fp) in plan.groups[0].frames.iter_mut().enumerate() {
        if flags.get(i).copied().unwrap_or(false) && fp.index >= 2 {
            fp.rects.clear();
            fp.tiles.clear();
            fp.warp = None;
            fp.compute_pixels = 0;
            fp.reuse_pixels = pixels;
            changed = true;
        }
    }
    if !changed {
        return;
    }
    let w = plan.width as u32;
    let h = plan.height as u32;
    let (mut cp, mut rp, mut cf, mut fr, mut wf, mut af, mut cr, mut phy) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for fp in &plan.groups[0].frames {
        cp += fp.compute_pixels;
        rp += fp.reuse_pixels;
        if fp.rects.is_empty() { fr += 1; } else { cf += 1; }
        if fp.warp.is_some() { wf += 1; }
        if fp.rects.len() == 1 && fp.rects[0].x == 0 && fp.rects[0].y == 0
            && fp.rects[0].w == w && fp.rects[0].h == h { af += 1; }
        cr += fp.rects.len() as u64;
        for r in &fp.rects {
            let (pw, ph) = Geometry::default().dims(r, w, h);
            phy += pw as u64 * ph as u64;
        }
    }
    plan.compute_pixels = cp;
    plan.reuse_pixels = rp;
    plan.compute_frames = cf;
    plan.full_reuse_frames = fr;
    plan.warp_frames = wf;
    plan.anchor_frames = af;
    plan.compute_rects = cr;
    plan.physical_patch_pixels = phy;
}

/// Stream RIFE output directly into STSR's RawWindow queue (420p10 or 444p16).
fn run_rife_combo_decode(
    opt: &Args,
    src: &Source,
    layout: impl Iterator<Item = (usize, usize)>,
    mut forecast: Option<forecast::Forecast>,
    raw_tx: &mpsc::SyncSender<Result<RawWindow>>,
    frame_rx: &mpsc::Receiver<Vec<u16>>,
) -> Result<()> {
    let exe = opt
        .rife_combo_exe
        .as_ref()
        .context("--rife-combo needs --rife-combo-exe")?;
    let rife = opt.rife.as_ref().context("--rife-combo needs --rife")?;
    let combo420 = opt.stsr_hybrid_shader.is_none()
        && std::env::var_os("RIFE_COMBO_420").is_some();
    let reuse_threshold = std::env::var("RIFE_COMBO_REUSE_THRESHOLD")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.0..=32.0).contains(v))
        .unwrap_or(opt.rife_reuse_threshold);
    let reuse_block = std::env::var("RIFE_COMBO_REUSE_BLOCK")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| (8..=128).contains(v))
        .unwrap_or(opt.rife_reuse_block);
    let reuse_halo = std::env::var("RIFE_COMBO_REUSE_HALO")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| *v <= 128)
        .unwrap_or(opt.rife_reuse_halo);
    let mut cmd = Command::new(exe);
    cmd.args(["--input"])
        .arg(&opt.input)
        .arg("--adapter").arg(opt.adapter.to_string())
        .args(["--rife"])
        .arg(rife)
        .args(["--factor", "2", "--scene-threshold"])
        .arg(format!("{}", opt.scene_threshold));
    if opt.stsr_no_reuse || std::env::var_os("RIFE_COMBO_FULL").is_some() {
        cmd.args(["--rife-vk", "--depth", if combo420 { "10" } else { "12" }]);
    } else {
        cmd.args(["--rife-reuse", "--rife-vk", "--rife-reuse-block"])
            .arg(reuse_block.to_string())
            .arg("--rife-reuse-threshold")
            .arg(reuse_threshold.to_string())
            .arg("--rife-reuse-halo")
            .arg(reuse_halo.to_string())
            .args(["--depth", if combo420 { "10" } else { "12" }]);
    }
    if let Some(seek) = opt.seek {
        cmd.args(["--seek", &format!("{seek}")]);
    }
    if let Some(limit) = opt.frames {
        cmd.args(["--frames", &limit.to_string()]);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());
    cmd.env("RIFE_COMBO_TAGS", "1");
    if combo420 {
        cmd.env("RIFE_COMBO_NATIVE_ORIG", "1");
    }
    if opt.stsr_rife_inter {
        cmd.env("RIFE_COMBO_INTER", "1");
    }
    let mut child = cmd.spawn().with_context(|| {
        format!(
            "spawn RIFE combo producer {}",
            exe.to_string_lossy()
        )
    })?;
    let stdout = child.stdout.take().context("RIFE combo stdout missing")?;
    let mut reader = BufReader::with_capacity(1 << 20, stdout);
    let mut header = Vec::new();
    ensure!(
        reader.read_until(b'\n', &mut header)? > 0,
        "RIFE combo producer emitted no Y4M header"
    );
    let htext = String::from_utf8_lossy(&header);
    if combo420 {
        ensure!(
            htext.starts_with("RIFEP01010") && htext.contains("C420p10"),
            "RIFE combo producer must emit RIFEP01010/C420p10, got: {}",
            htext.trim()
        );
    } else {
        ensure!(
            htext.starts_with("YUV4MPEG2") && htext.contains("C444p12"),
            "RIFE combo producer must emit YUV4MPEG2 C444p12, got: {}",
            htext.trim()
        );
    }
    let pixels = src.w * src.h;
    let payload = if combo420 { pixels * 3 } else { pixels * 3 * 2 };
    let sparse_alias = std::env::var_os("RIFE_COMBO_SPARSE_FRAMES").is_some();
    let carry_luma = !opt.stsr_rife_inter && (opt.stsr_cross_window
        || opt.stsr_rife_parity
        || std::env::var_os("STSR_PARITY").is_some());
    let mut luma_carry: Option<Vec<u16>> = None;
    let mut luma_carry_prev: Option<Vec<u16>> = None;
    let mut produced = 0usize;
    let mut luma_hist: VecDeque<Vec<u16>> = VecDeque::new();
    let mut hints_orig = 0u64;
    let mut hints_full = 0u64;
    let mut hints_recompute = 0u64;
    let mut full_luma_skipped = 0u64;
    let batches = layout.flat_map(|(start, n)| {
        let (step, limit) = forecast.as_mut().map_or((n, usize::MAX), |f| f.schedule(start, n));
        (0..n).step_by(step).map(move |i| (start + i, step.min(n - i), limit))
    });
    for (start, want, queue_limit) in batches {
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(want);
        let mut window_luma: Vec<u16> = Vec::with_capacity(if opt.stsr_rife_inter { 0 } else { want * pixels });
        let mut full_flags: Vec<bool> = Vec::with_capacity(want);
        let mut eof = false;
        for _ in 0..want {
            let mut fh = Vec::new();
            if reader.read_until(b'\n', &mut fh)? == 0 {
                eof = true;
                break;
            }
            ensure!(
                fh.starts_with(b"FRAME"),
                "RIFE combo Y4M frame header missing at output frame {produced}"
            );
            let ftext = String::from_utf8_lossy(&fh);
            let cut = ftext.contains("KTYPE=INTER_CUT");
            if opt.stsr_rife_inter {
                ensure!(
                    if produced % 2 == 0 { ftext.contains("KTYPE=INTER_ORIG") }
                    else { cut || ftext.contains("KTYPE=XREUSE_RECOMPUTE") || ftext.contains("KTYPE=ORIG") },
                    "RIFE inter requires a compatible producer at frame {produced}"
                );
            }
            if ftext.contains("KTYPE=ORIG") || ftext.contains("KTYPE=INTER_ORIG") || cut {
                hints_orig += 1;
            } else if ftext.contains("KTYPE=XREUSE_FULL") {
                hints_full += 1;
            } else if ftext.contains("KTYPE=XREUSE_RECOMPUTE") {
                hints_recompute += 1;
            }
            let is_alias = ftext.contains("KTYPE=XREUSE_FULL");
            let words = if combo420 { pixels * 3 / 2 } else { pixels * 3 };
            let frame = if sparse_alias && is_alias && produced >= 2 {
                // The plan gets an explicit zero-compute alias hint below and
                // the writer copies the output from two positions earlier.
                // No pixel payload is needed on the wire or in this window.
                Vec::new()
            } else {
                // The combo protocol is little-endian on both sides. Read the
                // payload directly into its final u16 storage instead of
                // allocating a second byte buffer and converting every sample.
                let mut frame = frame_rx.try_recv().unwrap_or_else(|_| vec![0u16; words]);
                debug_assert_eq!(payload, frame.len() * 2);
                reader
                    .read_exact(bytemuck::cast_slice_mut(&mut frame))
                    .with_context(|| {
                        format!("RIFE combo ended inside output frame {produced}")
                    })?;
                // STSR expects left-aligned samples, Y4M carries right-aligned 12-bit values.
                if !combo420 {
                    for v in &mut frame { *v <<= 4; }
                }
                frame
            };
            if opt.stsr_rife_inter {
                frames.push(if cut || ftext.contains("KTYPE=ORIG") { Vec::new() } else { frame });
                produced += 1;
                continue;
            }
            let frame_luma = if ftext.contains("KTYPE=XREUSE_FULL")
                && luma_hist.len() >= 2
            {
                // Explicit shared reuse point: RIFE's inserted frame is
                // byte-identical to the inserted frame two output positions
                // earlier. Reuse its planning luma instead of remapping it.
                full_luma_skipped += 1;
                luma_hist[luma_hist.len() - 2].clone()
            } else if combo420 {
                frame[..pixels]
                    .iter()
                    .map(|&v| {
                        (((v as i32 - 64) * 1023 + 438) / 876).clamp(0, 1023) as u16
                    })
                    .collect()
            } else {
                plan_luma10(&frame, pixels)
            };
            window_luma.extend_from_slice(&frame_luma);
            full_flags.push(ftext.contains("KTYPE=XREUSE_FULL"));
            luma_hist.push_back(frame_luma);
            if luma_hist.len() > 3 {
                luma_hist.pop_front();
            }
            frames.push(frame);
            produced += 1;
        }
        if frames.is_empty() {
            break;
        }
        let count = frames.len();
        let luma = window_luma;
        let prev_luma = luma_carry.take();
        let prev2_luma = luma_carry_prev.take();
        if carry_luma && count >= 2 {
            luma_carry_prev = Some(luma[(count - 2) * pixels..(count - 1) * pixels].to_vec());
            luma_carry = Some(luma[(count - 1) * pixels..count * pixels].to_vec());
        } else if carry_luma {
            luma_carry_prev = prev_luma.clone();
            luma_carry = Some(luma[(count - 1) * pixels..count * pixels].to_vec());
        } else {
            luma_carry = None;
        };
        if raw_tx
            .send(Ok(RawWindow {
                start,
                queue_limit,
                frames,
                luma,
                prev_luma,
                prev2_luma,
                prev_y: None,
                full_reuse_prev2: full_flags,
            }))
            .is_err()
        {
            break;
        }
        if eof || count < want {
            break;
        }
    }
    drop(reader);
    let status = child.wait().context("wait RIFE combo producer")?;
    ensure!(
        status.success(),
        "RIFE combo producer failed with status {status}"
    );
    eprintln!(
        "RIFE combo shared reuse hints: output={produced} orig={hints_orig} full={hints_full} recompute={hints_recompute} luma_remaps_skipped={full_luma_skipped}"
    );
    Ok(())
}

fn run_windowed(
    opt: &Args,
    source: &Source,
    model: Option<Model>,
    start_instant: Instant,
) -> Result<()> {
    ensure!(opt.stsr, "Windowed planning requires STSR");
    if opt.stsr_rife_inter {
        ensure!(
            opt.stsr_block <= 128 && opt.stsr_shader.is_some() && opt.stsr_hybrid_shader.is_none()
                && ["RIFE_COMBO_420", "RIFE_COMBO_FULL", "STSR_NATIVE420", "STSR_DYNAMIC_THRESHOLD",
                    "STSR_THRESHOLD_SCHEDULE"].iter().all(|k| std::env::var_os(k).is_none()),
            "RIFE inter requires fixed-threshold C444p12 shader reuse and blocks up to 128"
        );
    }
    let window = opt.stsr_stream_window;
    let realtime = opt.stsr_realtime;
    let pace_fps = opt
        .stsr_pace_fps
        .unwrap_or(if realtime { realtime::REALTIME_FPS } else { 0.0 });
    let prebuffer_secs = if realtime && opt.stsr_prebuffer_secs == 0.0 {
        realtime::DEFAULT_PRELOAD_SECS
    } else {
        opt.stsr_prebuffer_secs
    };
    let realtime_scheduler = realtime && opt.stsr_shader.is_none() && opt.stsr_hybrid_shader.is_none();
    let lookahead_frames = if realtime {
        realtime::frames_for_window(prebuffer_secs, pace_fps)
    } else {
        0
    };
    let preload_target_frames = lookahead_frames.min(opt.frames.unwrap_or(u64::MAX) as usize);
    let pixels = source.w * source.h;
    let output_size = pixels * 12;
    let limit = opt.frames.map(|n| n as usize).unwrap_or(usize::MAX);
    let vk_pack = opt.stsr_shader.as_deref().filter(|p| matches!(crate::ext(p).as_str(), "a4kvk" | "stellium"));
    let combo420 = opt.rife_combo && opt.stsr_hybrid_shader.is_none()
        && std::env::var_os("RIFE_COMBO_420").is_some();
    let compact420 = (matches!(model, Some(Model::Compact(_))) || vk_pack.is_some()) && source.left_420p10 && (!opt.rife_combo || combo420)
        && opt.stsr_hybrid_shader.is_none() && matches!(opt.stsr_decode.as_str(), "software" | "auto" | "d3d11va")
        && (vk_pack.is_some() || std::env::var_os("STSR_NATIVE420").is_some() || combo420 || opt.stsr_bridge.is_some()
            || opt.model.as_ref().and_then(|p| p.file_name()).is_some_and(|n| n.eq_ignore_ascii_case("MoeSR-50K.vksr")));
    let init_engine = || -> Result<Option<Box<dyn Engine>>> {
        let Some(path) = vk_pack else {
            return model.map(|m| m.open_input(opt, source, compact420)).transpose();
        };
        ensure!(compact420, "Vulkan pack requires software or D3D11VA decode and left 420p10 BT.709");
        let data = fs::read(path)?;
        let kernel = TextureModel::shader(path, &data)?;
        TextureEngine::new(kernel, source.w, source.h, opt.adapter, true).map(|e| Some(Box::new(e) as Box<dyn Engine>))
    };
    let mut engine = None;
    let mut engine_init = Duration::ZERO;
    let process_start = Instant::now();
    // Keep native 4:2:0 until the GPU reads the requested patches.
    let native420 = compact420 || (opt.stsr_shader.is_some() && source.left_420p10
        && (!opt.rife_combo || combo420)
        && opt.stsr_hybrid_shader.is_none() && matches!(opt.stsr_decode.as_str(), "software" | "auto" | "d3d11va"));
    let track_static = std::env::var_os("STSR_TRACK_STATIC").is_some();
    if opt.stsr_bridge.is_some() {
        ensure!(compact420 && !track_static && !opt.stsr_rife_inter && !opt.stsr_rife_parity
            && std::env::var_os("STSR_DYNAMIC_THRESHOLD").is_none()
            && std::env::var_os("STSR_THRESHOLD_SCHEDULE").is_none(),
            "--stsr-bridge needs offline Compact SR with left 420p10 and fixed thresholds");
    }
    if track_static {
        let history = std::env::var("STSR_HISTORY_DB").ok().and_then(|v| v.parse::<f32>().ok());
        ensure!(
            compact420 && !realtime && pace_fps == 0.0 && !opt.rife_combo
                && !opt.stsr_cross_reference && !opt.stsr_rife_inter && !opt.stsr_rife_parity
                && std::env::var_os("STSR_PARITY").is_none()
                && std::env::var_os("STSR_CROSS_CUT_REUSE").is_none()
                && std::env::var_os("STSR_SKIP_COPY").is_none()
                && history.is_some_and(|db| db > 0.0 && db <= 80.0)
                && std::env::var_os("STSR_NO_DC").is_some(),
            "Static detail tracking requires native 420 offline causal windows with positive history and no DC"
        );
    }
    let p010_input = false; // Decoder normalizes STSR input to planar 10-bit.
    // D3D11 compute block analyser: decoded Y planes are uploaded to the GPU
    // planner; the CPU only receives per-block statistics instead of running
    // full-resolution MSE/motion/DC loops itself.
    #[cfg(windows)]
    let gpu_plan_enabled = native420
        && opt.stsr_bridge.is_none()
        && opt.stsr_block <= 64
        && !opt.stsr_no_reuse
        && !opt.stsr_cross_reference
        && std::env::var_os("STSR_ADAPTIVE").is_none()
        && std::env::var_os("STSR_HISTORY_DB").is_none()
        && std::env::var_os("STSR_CROSS_ALL").is_none()
        && std::env::var_os("STSR_CROSS_CUT_REUSE").is_none()
        && std::env::var("STSR_GPU_PLAN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("on"))
            .unwrap_or(false);
    #[cfg(not(windows))]
    let gpu_plan_enabled = false;
    #[cfg(windows)]
    let mut shader_thread = match opt.stsr_shader.as_ref().filter(|_| vk_pack.is_none()) {
        Some(path) => {
            // Open renderer(s) on a background thread while the decode,
            // planner and writer threads (and FFmpeg) start up; the main loop
            // joins it just before the first window is processed.
            let path = path.clone();
            let (w, h) = (source.w, source.h);
            // Two independent devices let frame k upload/draw/copy while
            // frame k-1's readback Map blocks. This works for planar 4:4:4
            // (RIFE combo) as well as the native 4:2:0 conversion path.
            let count = if native420 || opt.rife_combo || realtime {
                std::env::var("STSR_SHADER_RENDERERS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(2)
                    .clamp(2, 4)
            } else {
                1usize
            };
            Some(std::thread::spawn(move || -> Result<Vec<crate::hlsl::Renderer>> {
                std::thread::scope(|s| -> Result<Vec<crate::hlsl::Renderer>> {
                    let handles: Vec<_> = (0..count)
                        .map(|_| {
                            let path = &path;
                            s.spawn(move || {
                                crate::hlsl::Renderer::open_420_fmt(
                                    path, w, h, 2, true, Some(10), p010_input,
                                )
                            })
                        })
                        .collect();
                    let mut v = Vec::with_capacity(count);
                    for hd in handles {
                        v.push(
                            hd.join()
                                .map_err(|_| anyhow::anyhow!("shader open thread panicked"))??,
                        );
                    }
                    Ok(v)
                })
            }))
        }
        None => None,
    };
    #[cfg(windows)]
    let hybrid_renderer = match &opt.stsr_hybrid_shader {
        Some(path) => Some(crate::hlsl::Renderer::open(
            path,
            source.w,
            source.h,
            2,
            true,
            Some(10),
        )?),
        None => None,
    };
    #[cfg(not(windows))]
    ensure!(
        opt.stsr_hybrid_shader.is_none() && (opt.stsr_shader.is_none() || vk_pack.is_some()),
        "Shader reuse requires Windows D3D11"
    );
    eprintln!(
        "STSR stream pipeline: window={} frames={} decoder={} shared planner+GPU",
        window,
        if limit == usize::MAX { "all".to_string() } else { limit.to_string() },
        opt.stsr_decode,
    );
    let pipe_depth = std::env::var("STSR_PIPE_DEPTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 4);
    let (raw_tx, raw_rx) = mpsc::sync_channel::<Result<RawWindow>>(pipe_depth);
    // One 48-frame 1080p luma window is 190 MiB. Retain at most one free
    // window so a new plan need not fault in that much memory each time.
    let (luma_tx, luma_rx) = mpsc::sync_channel::<Vec<u16>>(1);
    let (plan_tx, plan_rx) = mpsc::sync_channel::<Result<PlannedWindow>>(pipe_depth);
    let buffer_extra_secs = if realtime {
        std::env::var("STSR_BUFFER_EXTRA_SECS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 4.0)
    } else {
        0.0
    };
    let buffer_hard_cap = std::env::var("STSR_BUFFER_MAX_FRAMES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(576)
        .clamp(2, 1024);
    let normal_frames = if realtime {
        (preload_target_frames
            + realtime::frames_for_window(buffer_extra_secs, pace_fps))
        .clamp(preload_target_frames, buffer_hard_cap.max(preload_target_frames))
    } else {
        0
    };
    let predict = realtime && opt.stsr_rife_inter && opt.input.is_file();
    let buffer_max_frames = if predict { buffer_hard_cap.max(normal_frames) } else { normal_frames };
    let out_capacity = if predict {
        // The frame budget also bounds the number of variable-size batches.
        buffer_max_frames
    } else if realtime {
        (buffer_max_frames.div_ceil(window).max(1) + 2).clamp(2, 64)
    } else if pace_fps > 0.0 && !compact420 {
        4
    } else {
        std::env::var("STSR_OUT_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(pipe_depth)
            .clamp(1, 12)
    };
    let (out_tx, out_rx) = mpsc::sync_channel::<Result<FinishedWindow>>(out_capacity);
    let (frame_tx, frame_rx) = mpsc::sync_channel::<Vec<u16>>(window);
    // Bounded recycled-output pool for sparse readback. Excess
    // returned buffers are dropped or reused directly by the writer rather
    // than retained forever in an unbounded channel (the pre-existing
    // unbounded pool grew by tens of GB on long paced runs).
    let (outbuf_tx, outbuf_rx) = mpsc::sync_channel::<Vec<u8>>(if compact420 { window.min(18) } else { 6 });
    let src = *source;
    let live_buffer = realtime.then(|| {
        Arc::new(LiveBuffer::new(
            preload_target_frames,
            prebuffer_secs,
            buffer_max_frames,
        ))
    });
    let live_writer = live_buffer.clone();
    let recycle_outputs = opt.stsr_shader.is_some() || compact420;
    let queue_depth = std::env::var("STSR_PACE_QUEUE_DEPTH")
        .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8).clamp(2, 480);
    let pace_shared = Arc::new(Mutex::new(PaceStats {
        target_fps: pace_fps,
        ..Default::default()
    }));
    let pace_writer = Arc::clone(&pace_shared);
    let (planner_secs, window_count, first_plan, first_window_frames, (decode_secs, write_secs, assemble_secs, warp_secs), aggregates, sched_stats) =
        std::thread::scope(|scope| -> Result<WindowRunTuple> {
            let forecast = predict.then(|| {
                let (tx, rx) = mpsc::sync_channel(8);
                scope.spawn(move || {
                    if let Err(e) = forecast::preview(opt, pixels, tx)
                        && e.kind() != io::ErrorKind::UnexpectedEof
                    {
                        eprintln!("STSR preview unavailable, using normal reserve: {e}");
                    }
                });
                forecast::Forecast::new(rx, pace_fps, preload_target_frames, normal_frames,
                    buffer_max_frames, process_start)
            });
            let decode_handle = scope.spawn(move || -> Result<Duration> {
                let layout = forecast::windows(limit, opt.stsr_first_window, window);
                if opt.rife_combo {
                    let t = Instant::now();
                    run_rife_combo_decode(opt, &src, layout, forecast, &raw_tx, &frame_rx)?;
                    return Ok(t.elapsed());
                }
                let layout: Vec<_> = layout.collect();
                let workers = std::env::var("STSR_DECODE_WORKERS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1)
                    .clamp(1, 8)
                    .min(layout.len().max(1));
                if workers <= 1 {
                    let mut decoder = if native420 {
                        Decoder::start_420(opt, &src)?
                    } else {
                        Decoder::start(opt, &src, None, 1)?
                    };
                    let mut decode_total = Duration::ZERO;
                    let mut last_luma: Option<Vec<u16>> = None;
                    let mut last_y: Option<Vec<u16>> = None;
                    let mut spare_frames: Vec<Vec<u16>> = Vec::new();
                    let frame_len = if native420 { pixels * 3 / 2 } else { pixels * 3 };
                    for &(start, want) in &layout {
                        while let Ok(buf) = frame_rx.try_recv() {
                            spare_frames.push(buf);
                        }
                        let mut frames = Vec::with_capacity(want);
                        for _ in 0..want {
                            let t = Instant::now();
                            let frame = if native420 {
                                let buf = spare_frames
                                    .pop()
                                    .unwrap_or_else(|| vec![0u16; frame_len]);
                                decoder.read_yuv_owned_with(buf)?
                            } else {
                                decoder.read_yuv_owned()?
                            };
                            let Some(frame) = frame else { break };
                            decode_total += t.elapsed();
                            frames.push(frame);
                        }
                        if frames.is_empty() {
                            break;
                        }
                        let count = frames.len();
                        let (luma, prev_luma, prev_y) = if gpu_plan_enabled {
                            let next_y = if opt.stsr_cross_window {
                                Some(frames[count - 1][..pixels].to_vec())
                            } else {
                                None
                            };
                            let py = last_y.take();
                            last_y = next_y;
                            (Vec::new(), None, py)
                        } else {
                            let mut luma = luma_rx.try_recv().unwrap_or_default();
                            luma.clear();
                            luma.reserve(count * pixels);
                            for frame in &frames {
                                if native420 {
                                    append_luma10(&mut luma, &frame[..pixels]);
                                } else {
                                    luma.extend(plan_luma10(frame, pixels));
                                }
                            }
                            let next_prev = if opt.stsr_cross_window {
                                Some(luma[(count - 1) * pixels..count * pixels].to_vec())
                            } else {
                                None
                            };
                            let prev_luma = last_luma.take();
                            last_luma = next_prev;
                            (luma, prev_luma, None)
                        };
                        if raw_tx
                            .send(Ok(RawWindow {
                                start,
                                queue_limit: usize::MAX,
                                frames,
                                luma,
                                prev_luma,
                                prev2_luma: None,
                                prev_y,
                                full_reuse_prev2: vec![false; count],
                            }))
                            .is_err()
                        {
                            break;
                        }
                        if count < want {
                            break;
                        }
                    }
                    return Ok(decode_total);
                }
                // Parallel path: each worker owns a contiguous range of
                // windows, seeks once (half a frame before the pre-roll frame
                // using the exact first packet pts) and decodes it in order.
                // Windows are re-ordered here before reaching the planner.
                let t_begin = Instant::now();
                let frame_dur = src.fps[1] as f64 / src.fps[0] as f64;
                let base_seek = opt.seek.unwrap_or(0.0);
                let first_pts = first_packet_pts(&opt.input, base_seek).unwrap_or(base_seek);
                let result = std::thread::scope(|inner| -> Result<()> {
                    let (tx, rx) = mpsc::channel::<Result<(usize, RawWindow)>>();
                    for wk in 0..workers {
                        let tx = tx.clone();
                        let layout_ref = &layout;
                        inner.spawn(move || -> Result<()> {
                            let first = wk * layout_ref.len() / workers;
                            let last = (wk + 1) * layout_ref.len() / workers;
                            if first >= last {
                                return Ok(());
                            }
                            let start_frame = layout_ref[first].0;
                            let preroll = start_frame > 0;
                            let seek = first_pts
                                + (start_frame as f64 - if preroll { 1.0 } else { 0.0 }) * frame_dur
                                - 0.5 * frame_dur;
                            let mut decoder = if native420 {
                                Decoder::start_420_at(opt, &src, Some(seek))?
                            } else {
                                Decoder::start_at(opt, &src, None, 1, Some(seek))?
                            };
                            let mut last_luma: Option<Vec<u16>> = None;
                            let mut last_y: Option<Vec<u16>> = None;
                            if preroll {
                                let frame = decoder
                                    .read_yuv_owned()?
                                    .context("missing decode pre-roll frame")?;
                                if gpu_plan_enabled {
                                    last_y = Some(frame[..pixels].to_vec());
                                } else {
                                    last_luma = Some(if native420 {
                                        frame[..pixels]
                                            .iter()
                                            .map(|&v| expand_luma10(v))
                                            .collect()
                                    } else {
                                        plan_luma10(&frame, pixels)
                                    });
                                }
                            }
                            for oi in first..last {
                                let (start, count) = layout_ref[oi];
                                let mut frames = Vec::with_capacity(count);
                                for _ in 0..count {
                                    frames.push(
                                        decoder
                                            .read_yuv_owned()?
                                        .context("decoder ended before planned window")?,
                                    );
                                }
                                let (luma, prev_luma, prev_y) = if gpu_plan_enabled {
                                    let next_y = if opt.stsr_cross_window {
                                        Some(frames[count - 1][..pixels].to_vec())
                                    } else {
                                        None
                                    };
                                    let py = last_y.take();
                                    last_y = next_y;
                                    (Vec::new(), None, py)
                                } else {
                                    let mut luma = Vec::with_capacity(count * pixels);
                                    for frame in &frames {
                                        if native420 {
                                            append_luma10(&mut luma, &frame[..pixels]);
                                        } else {
                                            luma.extend(plan_luma10(frame, pixels));
                                        }
                                    }
                                    let next_prev = if opt.stsr_cross_window {
                                        Some(luma[(count - 1) * pixels..count * pixels].to_vec())
                                    } else {
                                        None
                                    };
                                    let prev_luma = last_luma.take();
                                    last_luma = next_prev;
                                    (luma, prev_luma, None)
                                };
                                if tx
                                    .send(Ok((
                                        oi,
                                        RawWindow {
                                            start,
                                            queue_limit: usize::MAX,
                                            frames,
                                            luma,
                                            prev_luma,
                                            prev2_luma: None,
                                            prev_y,
                                        full_reuse_prev2: vec![false; count],
                                        },
                                    )))
                                    .is_err()
                                {
                                    return Ok(());
                                }
                            }
                            Ok(())
                        });
                    }
                    drop(tx);
                    let mut pending: HashMap<usize, RawWindow> = HashMap::new();
                    let mut next = 0usize;
                    let mut sent_last_luma: Option<Vec<u16>> = None;
                    let mut sent_last_y: Option<Vec<u16>> = None;
                    for msg in rx {
                        let (oi, rw) = msg?;
                        pending.insert(oi, rw);
                        while let Some(rw) = pending.remove(&next) {
                            let count = rw.frames.len();
                            if gpu_plan_enabled {
                                if let (Some(prev), Some(expect)) = (&rw.prev_y, &sent_last_y) {
                                    ensure!(
                                        prev == expect,
                                        "parallel decode frame-boundary mismatch before window {next}"
                                    );
                                }
                                if count > 0 && opt.stsr_cross_window {
                                    sent_last_y =
                                        Some(rw.frames[count - 1][..pixels].to_vec());
                                }
                            } else {
                                if let (Some(prev), Some(expect)) = (&rw.prev_luma, &sent_last_luma) {
                                    ensure!(
                                        prev == expect,
                                        "parallel decode frame-boundary mismatch before window {next}"
                                    );
                                }
                                if count > 0 && opt.stsr_cross_window {
                                    sent_last_luma = Some(
                                        rw.luma[(count - 1) * pixels..count * pixels].to_vec(),
                                    );
                                }
                            }
                            if raw_tx.send(Ok(rw)).is_err() {
                                return Ok(());
                            }
                            next += 1;
                        }
                    }
                    ensure!(
                        next == layout.len(),
                        "parallel decode ended early ({next}/{})",
                        layout.len()
                    );
                    Ok(())
                });
                result?;
                Ok(t_begin.elapsed())
            });
            let live_planner = live_buffer.clone();
            let planner_handle = scope.spawn(move || -> Result<(Duration, usize)> {
                let mut total = Duration::ZERO;
                let mut count = 0usize;
                let dynamic_on = std::env::var_os("STSR_DYNAMIC_THRESHOLD").is_some();
                let thr_high = if dynamic_on {
                    std::env::var("STSR_THRESHOLD_HIGH")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .filter(|v| v.is_finite())
                        .unwrap_or(opt.stsr_threshold)
                } else {
                    opt.stsr_threshold
                };
                let thr_low = std::env::var("STSR_THRESHOLD_LOW")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or((thr_high - 12.0).max(20.0))
                    .clamp(0.0, 80.0)
                    .min(thr_high);
                let thr_mid = std::env::var("STSR_THRESHOLD_MID")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.5 * (thr_high + thr_low))
                    .clamp(thr_low, thr_high);
                let heavy_cost = std::env::var("STSR_FORECAST_HEAVY")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(1.8);
                let units_budget = std::env::var("STSR_DYNAMIC_BUDGET")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.75);
                let replan_on = std::env::var_os("STSR_DYNAMIC_REPLAN").is_some();
                let dynamic_trace = std::env::var_os("STSR_DYNAMIC_TRACE").is_some();
                let mut cost_ewma = 1.0f64;
                let threshold_schedule: Option<HashMap<usize, (f32, bool)>> =
                    std::env::var("STSR_THRESHOLD_SCHEDULE")
                        .ok()
                        .and_then(|p| fs::read_to_string(p).ok())
                        .map(|text| {
                            text.lines()
                                .filter_map(|line| {
                                    let mut it = line.split_whitespace();
                                    let start = it.next()?.parse::<usize>().ok()?;
                                    let thr = it.next()?.parse::<f32>().ok()?;
                                    let parity = it
                                        .next()
                                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                                        .unwrap_or(true);
                                    Some((start, (thr, parity)))
                                })
                                .collect()
                        });
                #[cfg(windows)]
                let gpu_planner = if gpu_plan_enabled {
                    match crate::gpuplan::GpuPlanner::new(
                        src.w,
                        src.h,
                        opt.stsr_block as usize,
                        window,
                        opt.stsr_motion_radius,
                        p010_input,
                    ) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            eprintln!("STSR GPU planner unavailable, using CPU planner: {e}");
                            None
                        }
                    }
                } else {
                    None
                };
                #[cfg(windows)]
                let mut gpu_fallbacks = 0usize;
                #[cfg(windows)]
                let mut inter_refs = [Vec::new(), Vec::new()];
                // Y sampled at 1/4 density, U and V at 1/16 each, C444p16.
                #[cfg(windows)]
                let inter_limit = 65535.0_f64.powi(2) * 0.375
                    * 10.0_f64.powf(-f64::from(opt.stsr_threshold) / 10.0);
                for message in raw_rx {
                    let raw = message?;
                    let t = Instant::now();
                    // (effective threshold, units budget, queued frames, heavy flag, plans tried)
                    let mut dynamic_choice: Option<(f32, f64, usize, bool, usize)> = None;
                    #[cfg(windows)]
                    let plan_res = if opt.stsr_rife_inter {
                        let frames = raw.frames.iter().enumerate().map(|(i, frame)| {
                            inter_frame(&mut inter_refs, raw.start + i, frame, src.w, src.h,
                                opt.stsr_block as usize, inter_limit)
                        }).collect();
                        finish_window_plan(opt, &src, raw.start, frames, opt.stsr_threshold,
                            vec![0, raw.frames.len()], Vec::new(), 0)
                    } else if let Some(gp) = gpu_planner.as_ref() {
                        let r = build_window_plan_gpu(
                            opt,
                            &src,
                            &raw.frames,
                            raw.prev_y.as_deref(),
                            gp,
                            raw.start,
                            p010_input,
                        );
                        if std::env::var_os("STSR_GPU_PLAN_VERIFY").is_some() {
                            let (luma, prev_luma) = cpu_luma_from_native(
                                &raw.frames,
                                raw.prev_y.as_deref(),
                                pixels,
                                p010_input,
                            );
                            let cpu_plan = build_window_plan(
                                opt,
                                &src,
                                &luma,
                                prev_luma.as_deref(),
                                None,
                                None,
                                None,
                                raw.start,
                            )?;
                            match &r {
                                Ok(gpu_plan) => {
                                    let same = serde_json::to_value(&gpu_plan.groups[0]).unwrap()
                                        == serde_json::to_value(&cpu_plan.groups[0]).unwrap()
                                        && serde_json::to_value(&gpu_plan.shots).unwrap()
                                            == serde_json::to_value(&cpu_plan.shots).unwrap();
                                    if same {
                                        eprintln!(
                                            "STSR GPU planner verified window {}..{} ({} frames)",
                                            raw.start,
                                            raw.start + raw.frames.len(),
                                            raw.frames.len()
                                        );
                                    } else {
                                        eprintln!(
                                            "STSR GPU planner MISMATCH window {}..{}: gpu compute_px={} cpu compute_px={}",
                                            raw.start,
                                            raw.start + raw.frames.len(),
                                            gpu_plan.compute_pixels,
                                            cpu_plan.compute_pixels
                                        );
                                        for (a, b) in
                                            gpu_plan.groups[0].frames.iter().zip(cpu_plan.groups[0].frames.iter())
                                        {
                                            if serde_json::to_value(a).unwrap()
                                                != serde_json::to_value(b).unwrap()
                                            {
                                                eprintln!(
                                                    "  frame {} diff: gpu rects={} tiles={} compute_px={} | cpu rects={} tiles={} compute_px={}",
                                                    a.index,
                                                    a.rects.len(),
                                                    a.tiles.len(),
                                                    a.compute_pixels,
                                                    b.rects.len(),
                                                    b.tiles.len(),
                                                    b.compute_pixels
                                                );
                                                break;
                                            }
                                        }
                                    }
                                }
                                Err(e) => eprintln!("STSR GPU planner error during verify: {e}"),
                            }
                        }
                        match r {
                            Ok(p) => Ok(p),
                            Err(e) => {
                                gpu_fallbacks += 1;
                                if gpu_fallbacks == 1 {
                                    eprintln!("STSR GPU planner failed ({e}); falling back to CPU planner");
                                }
                                let (luma, prev_luma) = cpu_luma_from_native(
                                    &raw.frames,
                                    raw.prev_y.as_deref(),
                                    pixels,
                                    p010_input,
                                );
                                build_window_plan(
                                    opt,
                                    &src,
                                    &luma,
                                    prev_luma.as_deref(),
                                    None,
                                    None,
                                    None,
                                    raw.start,
                                )
                            }
                        }
                    } else {
                        let (luma, prev_luma) = if raw.luma.is_empty() {
                            cpu_luma_from_native(
                                &raw.frames,
                                raw.prev_y.as_deref(),
                                pixels,
                                p010_input,
                            )
                        } else {
                            (Vec::new(), None)
                        };
                        if raw.luma.is_empty() {
                            build_window_plan(
                                opt,
                                &src,
                                &luma,
                                prev_luma.as_deref(),
                                None,
                                None,
                                None,
                                raw.start,
                            )
                        } else if let Some((thr, parity)) = threshold_schedule
                            .as_ref()
                            .and_then(|m| m.get(&raw.start).copied())
                        {
                            build_window_plan(
                                opt,
                                &src,
                                &raw.luma,
                                raw.prev_luma.as_deref(),
                                raw.prev2_luma.as_deref(),
                                Some(thr),
                                Some(parity),
                                raw.start,
                            )
                        } else if dynamic_on && live_planner.is_some() {
                            let live = live_planner.as_ref().unwrap();
                            let queued = live.queued_frames();
                            let target = live.target_frames;
                            let reserve = live.max_frames.saturating_sub(target);
                            let heavy = cost_ewma > heavy_cost;
                            // When the ring is above its startup target, spend
                            // some surplus on stricter quality; when it is
                            // nearly empty, tighten the compute budget.
                            let budget_scale =
                                if queued >= target.saturating_add(reserve / 2) {
                                    1.5
                                } else if queued < target.saturating_mul(3) / 4 {
                                    0.75
                                } else {
                                    1.0
                                };
                            let frames = raw.frames.len().max(1) as f64;
                            let budget = frames * units_budget * budget_scale;
                            let plan_for = |thr: f32, parity: bool| {
                                build_window_plan(
                                    opt,
                                    &src,
                                    &raw.luma,
                                    raw.prev_luma.as_deref(),
                                    raw.prev2_luma.as_deref(),
                                    Some(thr),
                                    Some(parity),
                                    raw.start,
                                )
                            };
                            let units_of = |p: &Plan| {
                                p.compute_rects as f64 + 0.5 * p.compute_frames as f64
                            };
                            // With a healthy reserve, start from the strict
                            // same-parity plan. When the forecast says the next
                            // window is heavy and the reserve is not full,
                            // start directly from the cheap adjacent-reference
                            // plan instead of paying for two doomed plans.
                            let reserve_half = queued >= target.saturating_add(reserve / 2);
                            let (first_thr, first_parity) = if reserve_half {
                                (thr_high, true)
                            } else if queued >= target {
                                (if heavy { thr_mid } else { thr_high }, true)
                            } else {
                                // Below the startup target, refill with the
                                // cheap adjacent-frame plan. Quality spending
                                // resumes only once the requested inventory
                                // has actually been restored.
                                (thr_low, false)
                            };
                            let mut chosen = plan_for(first_thr, first_parity)?;
                            let mut used_thr = first_thr;
                            let mut tried = 1usize;
                            // Below target inventory the first choice is
                            // already the safe one: do not pay for extra
                            // planning passes while the producer is behind.
                            if replan_on && queued >= target && units_of(&chosen) > budget {
                                let (second_thr, second_parity) =
                                    if first_thr > thr_mid + 0.01 && first_parity {
                                        (thr_mid, true)
                                    } else {
                                        (thr_low, false)
                                    };
                                if second_thr < first_thr - 0.01 || first_parity && !second_parity {
                                    let second = plan_for(second_thr, second_parity)?;
                                    tried += 1;
                                    chosen = second;
                                    used_thr = second_thr;
                                    if units_of(&chosen) > budget
                                        && second_thr > thr_low + 0.01
                                        && second_parity
                                    {
                                        chosen = plan_for(thr_low, false)?;
                                        tried += 1;
                                        used_thr = thr_low;
                                    }
                                } else {
                                    // Already at the lowest-reference fallback.
                                    used_thr = first_thr;
                                };
                            }
                            dynamic_choice = Some((used_thr, budget, queued, heavy, tried));
                            Ok(chosen)
                        } else {
                            build_window_plan(
                                opt,
                                &src,
                                &raw.luma,
                                raw.prev_luma.as_deref(),
                                raw.prev2_luma.as_deref(),
                                None,
                                None,
                                raw.start,
                            )
                        }
                    };
                    #[cfg(not(windows))]
                    let plan_res = build_window_plan(
                        opt,
                        &src,
                        &raw.luma,
                        raw.prev_luma.as_deref(),
                        raw.prev2_luma.as_deref(),
                        None,
                        None,
                        raw.start,
                    );
                    let plan = match plan_res {
                        Ok(p) => p,
                        Err(e) => {
                            let _ = plan_tx.send(Err(e));
                            break;
                        }
                    };
                    let mut plan = plan;
                    if opt.rife_combo
                        && std::env::var_os("STSR_DISABLE_RIFE_ALIAS").is_none()
                    {
                        apply_full_reuse_hints(&mut plan, &raw.full_reuse_prev2);
                    }
                    // Cost forecast for the following window: rect count and
                    // computed-frame count are available before GPU work and
                    // correlate with MoeSR's scissor/halo cost better than
                    // input-only motion. Heavy EWMA makes the controller keep
                    // a larger reserve before spending the strict threshold.
                    let units = (plan.compute_rects as f64
                        + 0.5 * plan.compute_frames as f64)
                        / plan.frames.max(1) as f64;
                    cost_ewma = 0.5 * cost_ewma + 0.5 * units;
                    if dynamic_trace
                        && let Some((thr, budget, queued, heavy, tried)) = dynamic_choice
                    {
                        let target = live_planner
                            .as_ref()
                            .map(|b| b.target_frames)
                            .unwrap_or(0);
                        let cap = live_planner.as_ref().map(|b| b.max_frames).unwrap_or(0);
                        eprintln!(
                            "DYN_THRESHOLD win={} q={} target={} cap={} ewma={:.3} heavy={} threshold={:.2} units={:.1} budget={:.1} tried={}",
                            plan.groups[0].start,
                            queued,
                            target,
                            cap,
                            cost_ewma,
                            heavy,
                            thr,
                            plan.compute_rects as f64 + 0.5 * plan.compute_frames as f64,
                            budget,
                            tried
                        );
                    }
                    total += t.elapsed();
                    count += 1;
                    if std::env::var_os("STSR_DEBUG_WINDOWS").is_some() {
                        let brief: Vec<String> = plan
                            .shots
                            .iter()
                            .map(|s| {
                                format!(
                                    "{}..{}:{} adj(min/mean/band)={:.1}/{:.1}/{:.2} anchors={:?}",
                                    s.start, s.end, s.strategy,
                                    s.adjacent_input_psnr_min,
                                    s.adjacent_input_psnr_mean,
                                    s.drift_band_fraction,
                                    s.warp_anchors
                                )
                            })
                            .collect();
                        eprintln!(
                            "STSR window {}..{} plan {:.3}s shots={:?}",
                            plan.groups[0].start,
                            plan.groups[0].start + plan.frames,
                            t.elapsed().as_secs_f64(),
                            brief
                        );
                    }
                    if !raw.luma.is_empty() {
                        let _ = luma_tx.try_send(raw.luma);
                    }
                    let item = PlannedWindow {
                        plan: Arc::new(plan), frames: raw.frames, queue_limit: raw.queue_limit,
                    };
                    if plan_tx.send(Ok(item)).is_err() {
                        break;
                    }
                }
                Ok((total, count))
            });
            let write_handle = scope.spawn(move || -> Result<(Duration, Duration, Duration)> {
                // Owned stdout handle (not a held StdoutLock): when paced
                // delivery runs on its own thread, both threads must be able
                // to access stdout independently.
                let mut out = io::BufWriter::with_capacity(2 << 20, io::stdout());
                let mut planes = Vec::<u16>::new();
                let mut preview = None;
                if opt.stsr_y4m {
                    let header = format!("YUV4MPEG2 W{} H{} F{}:{} Ip A{}:{} C420p10 XCOLORRANGE=LIMITED\n",
                        source.w * 2, source.h * 2, source.fps[0], source.fps[1], source.sar[0], source.sar[1]);
                    out.write_all(header.as_bytes())?;
                    preview = opt.preview_file.as_ref().map(|p| crate::video::Preview::new(p, &header));
                    planes.resize(source.w * source.h * 6, 0);
                }
                let mut emit = |out: &mut io::BufWriter<io::Stdout>, frame: &[u8]| -> Result<()> {
                    if opt.stsr_y4m {
                        ensure!(frame.len() == planes.len() * 2, "Unexpected P010 frame size");
                        let (y, uv) = planes.split_at_mut(source.w * source.h * 4);
                        let (src_y, src_uv) = frame.split_at(y.len() * 2);
                        bytemuck::cast_slice_mut(y).copy_from_slice(src_y);
                        crate::video::unpack_p010(y, bytemuck::try_cast_slice(src_uv)
                            .map_err(|_| anyhow::anyhow!("Unaligned P010 frame"))?, uv);
                        let bytes = bytemuck::cast_slice(&planes);
                        if let Some(p) = &mut preview { p.publish(bytes)?; }
                        out.write_all(b"FRAME\n")?;
                        out.write_all(bytes)?;
                    } else {
                        out.write_all(frame)?;
                    }
                    Ok(())
                };
                let mut assemble = Duration::ZERO;
                let mut warp = Duration::ZERO;
                let mut write = Duration::ZERO;
                let mut gpu_warps = 0u64;
                let mut cpu_warps = 0u64;
                let mut gpu_warp = None;
                let mut init_warp = std::env::var_os("STSR_CPU_WARP").is_none();
                let pace_fps = pace_writer.lock().unwrap().target_fps;
                let mut pace_origin: Option<Instant> = None;
                let mut pace_prev: Option<Instant> = None;
                let mut pace_intervals: Vec<f64> = Vec::new();
                let mut pace_misses = 0u64;
                let mut pace_max_late = 0.0f64;
                let mut pace_delivery_late_max = 0.0f64;
                let mut pace_frames = 0u64;
                let mut preload_actual_secs = 0.0f64;
                let mut preload_inventory_frames = 0u64;
                let mut preload_timed_out = false;
                let pace_trace = std::env::var_os("STSR_PACE_TRACE").is_some();
                let pace_spin_margin = match std::env::var("STSR_PACE_SPIN_US")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    Some(us) => Duration::from_micros(us.min(10_000)),
                    None if pace_fps > 0.0 => {
                        // 12% of a frame period, bounded to 1.5-3 ms. This
                        // absorbs timer wakeup error without spinning forever.
                        Duration::from_secs_f64((0.12 / pace_fps).clamp(0.0015, 0.003))
                    }
                    None => Duration::from_micros(1500),
                };
                if pace_fps > 0.0 {
                    if let Some(live) = live_writer.as_ref() {
                        // Inventory preload: start playback as soon as the
                        // requested number of completed frames is queued. Limit
                        // the inter path's initial wait to five seconds unless
                        // the caller explicitly requests a deeper preload.
                        let started = Instant::now();
                        let deadline = if predict && live.preload_secs <= 5.0 {
                            process_start + Duration::from_secs(5)
                        } else {
                            started + Duration::from_secs_f64(live.preload_secs.max(1.0) + 20.0)
                        };
                        loop {
                            if live.queued_frames() >= live.target_frames {
                                break;
                            }
                            let now = Instant::now();
                            if now >= deadline {
                                preload_timed_out = true;
                                break;
                            }
                            std::thread::sleep((deadline - now).min(Duration::from_millis(1)));
                        }
                        preload_actual_secs = started.elapsed().as_secs_f64();
                        preload_inventory_frames = live.queued_frames() as u64;
                    }
                }
                // Pacing runs on its own delivery thread so a slow tile
                // assembly (or a short scheduler delay in the assembler) cannot
                // consume the next frame's timing slack once a frame is ready.
                // The bounded queue absorbs assembly tails; the delivery thread
                // stays tiny and keeps the precise timer/priority guarantees.
                let decoupled_pacer = pace_fps > 0.0;
                let mut queued_at_secs = Vec::new();
                let mut deliver_tx: Option<mpsc::SyncSender<Arc<Vec<u8>>>> = None;
                let mut recycle_rx: Option<mpsc::Receiver<Arc<Vec<u8>>>> = None;
                let pacer_handle = if decoupled_pacer {
                    let (frame_tx, frame_rx) = mpsc::sync_channel::<Arc<Vec<u8>>>(queue_depth);
                    let (recycle_tx, rx) = mpsc::sync_channel::<Arc<Vec<u8>>>(8);
                    let gpu_pool = recycle_outputs.then(|| outbuf_tx.clone());
                    deliver_tx = Some(frame_tx);
                    recycle_rx = Some(rx);
                    let pacer_stats = Arc::clone(&pace_writer);
                    let fps = pace_fps;
                    let trace_pacer = pace_trace;
                    let spin = pace_spin_margin;
                    let pre_secs = preload_actual_secs;
                    let pre_frames = preload_inventory_frames;
                    let pre_timeout = preload_timed_out;
                    let discard = opt.discard;
                    // Hold delivery only. The assembler must be able to fill the queue.
                    let play_after = if realtime { 0.0 } else { prebuffer_secs };
                    Some(std::thread::spawn(move || -> Result<Duration> {
                        let _timer_resolution = realtime::TimerResolution::new();
                        let _playback_priority = realtime::PlaybackPriority::new();
                        let mut out = io::BufWriter::with_capacity(2 << 20, io::stdout());
                        let mut write = Duration::ZERO;
                        let mut origin: Option<Instant> = None;
                        let mut previous: Option<Instant> = None;
                        let mut intervals: Vec<f64> = Vec::new();
                        let mut misses = 0u64;
                        let mut max_late = 0.0f64;
                        let mut max_delivery_late = 0.0f64;
                        let mut delivered_frames = 0u64;
                        if play_after > 0.0 {
                            std::thread::sleep(Duration::from_secs_f64(play_after).saturating_sub(start_instant.elapsed()));
                        }
                        for frame in frame_rx {
                            pace_next_frame(
                                fps,
                                trace_pacer,
                                spin,
                                &mut origin,
                                &mut previous,
                                &mut intervals,
                                &mut misses,
                                &mut max_late,
                                &mut max_delivery_late,
                                &mut delivered_frames,
                            );
                            let t = Instant::now();
                            if !discard { out.write_all(frame.as_slice())?; }
                            write += t.elapsed();
                            // A stream of computed frames may never call
                            // take_writer_buffer. Recycle those at delivery.
                            if let Some(pool) = &gpu_pool {
                                if let Ok(buf) = Arc::try_unwrap(frame) {
                                    let _ = pool.try_send(buf);
                                }
                            } else {
                                let _ = recycle_tx.try_send(frame);
                            }
                        }
                        let t = Instant::now();
                        out.flush()?;
                        write += t.elapsed();
                        let mut sorted = intervals.clone();
                        sorted.sort_by(f64::total_cmp);
                        let p99 = if sorted.is_empty() {
                            0.0
                        } else {
                            sorted[((sorted.len() - 1) * 99) / 100]
                        };
                        let span = match (origin, previous) {
                            (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
                            _ => 0.0,
                        };
                        let mut stats = pacer_stats.lock().unwrap();
                        stats.frames = delivered_frames;
                        stats.deadline_misses = misses;
                        stats.max_lateness_ms = max_late * 1000.0;
                        stats.max_delivery_late_ms = max_delivery_late * 1000.0;
                        stats.max_interval_ms = sorted.last().copied().unwrap_or(0.0);
                        stats.p99_interval_ms = p99;
                        stats.start_latency_secs = origin
                            .map(|o| o.duration_since(start_instant).as_secs_f64())
                            .unwrap_or(0.0);
                        stats.delivery_span_secs = span;
                        stats.preload_actual_secs = pre_secs;
                        stats.preload_inventory_frames = pre_frames;
                        stats.preload_timed_out = pre_timeout;
                        Ok(write)
                    }))
                } else {
                    None
                };
                let trace = std::env::var_os("STSR_TRACE_TIMELINE").is_some();
                let mut prev_final: Option<Arc<Vec<u8>>> = None;
                let mut prev2_final: Option<Arc<Vec<u8>>> = None;
                let mut spare: Option<Vec<u8>> = None;
                let mut prev_from_outputs = false;
                let mut identity_frames = 0u64;
                let mut alias_frames = 0u64;
                let mut updated_frames = 0u64;
                // With no parity, lookahead or pacing, only the immediately
                // preceding output can be read by the next causal plan.
                let causal_only = compact420 && !opt.rife_combo && !realtime && pace_fps == 0.0
                    && !opt.stsr_cross_reference && !opt.stsr_rife_parity
                    && std::env::var_os("STSR_PARITY").is_none()
                    && std::env::var_os("STSR_SKIP_COPY").is_none()
                    && std::env::var_os("STSR_CROSS_CUT_REUSE").is_none();
                let mut recent_frames: VecDeque<(usize, Arc<Vec<u8>>)> = VecDeque::new();
                let return_to_shader = recycle_outputs.then_some(&outbuf_tx);
                for message in out_rx {
                    let mut done = message?;
                    if let Some(live) = live_writer.as_ref() {
                        live.take_queued(done.plan.frames);
                    }
                    let plan = done.plan;
                    let group = &plan.groups[0];
                    if trace {
                        eprintln!(
                            "TRACE writer_start win={} t={:.3}",
                            group.start,
                            process_start.elapsed().as_secs_f64()
                        );
                    }
                    ensure!(
                        group.frames.len() == done.outputs.len(),
                        "Window output length mismatch"
                    );
                    if !plan.bridge.is_empty() {
                        let (compute, io) = bridge::write_window(&plan, &done.tracking, done.outputs,
                            opt.stsr_bridge_hold,
                            |f| if opt.discard { Ok(()) } else { emit(&mut out, f) },
                            |f| { let _ = outbuf_tx.try_send(f); })?;
                        assemble += compute;
                        write += io;
                        continue;
                    }
                    // Keep every independently computed frame that is named by
                    // an explicit tile reference or an affine warp. All outputs
                    // for this window already exist, so future references work.
                    let mut frame_refs: HashMap<usize, Vec<u8>> = HashMap::new();
                    for (li, rfp) in group.frames.iter().enumerate() {
                        let referenced = group.frames.iter().any(|other| {
                            other.warp.is_some_and(|w| w.anchor as usize == rfp.index)
                        });
                        if referenced && let Some(output) = done.outputs[li].as_ref() {
                            frame_refs.insert(rfp.index, output.clone());
                        }
                    }
                    // Future-reference shots form a DAG with edges to larger
                    // frame indices. Assemble each such shot in reverse so a
                    // future reference (including a non-root frame) is ready;
                    // the buffered frames are emitted later in presentation order.
                    let mut cross_frames: Vec<Option<Vec<u8>>> = (0..group.frames.len()).map(|_| None).collect();
                    let preassembly_start = Instant::now();
                    for shot in &plan.shots {
                        if shot.strategy != "cross_reference_future_dag" {
                            continue;
                        }
                        let s = shot.start;
                        let e = shot.end;
                        ensure!(
                            s >= group.start && e <= group.start + group.frames.len(),
                            "Cross-reference shot outside window group"
                        );
                        let mut built: Vec<Option<Vec<u8>>> = (s..e).map(|_| None).collect();
                        for idx in (s..e).rev() {
                            let li = idx - group.start;
                            let fp = &group.frames[li];
                            ensure!(fp.warp.is_none(), "Cross-reference shot cannot mix affine warp");
                            let mut frame = if fp.rects.is_empty() {
                                vec![0u8; output_size]
                            } else {
                                done.outputs[li]
                                    .take()
                                    .with_context(|| format!("Missing cross-reference computed frame {idx}"))?
                            };
                            for tile in &fp.tiles {
                                let reference = tile.reference.with_context(|| {
                                    format!("Cross-reference frame {idx} uses implicit previous-frame tile")
                                })?;
                                ensure!(
                                    reference > idx && reference < e,
                                    "Cross-reference must point to a later frame in the same shot: {idx} -> {reference}"
                                );
                                let source = built[reference - s]
                                    .as_deref()
                                    .with_context(|| format!("Future reference {reference} not assembled"))?;
                                let x0 = tile.x as usize;
                                let y0 = tile.y as usize;
                                let x1 = x0 + tile.w as usize;
                                let y1 = y0 + tile.h as usize;
                                p010_block_copy_shift(
                                    &mut frame,
                                    source,
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    tile.dx,
                                    tile.dy,
                                    plan.width,
                                    plan.height,
                                );
                                p010_add_luma_dc(
                                    &mut frame,
                                    tile.dc,
                                    tile.gain,
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    plan.width,
                                    plan.height,
                                );
                            }
                            built[idx - s] = Some(frame);
                        }
                        for (offset, frame) in built.into_iter().enumerate() {
                            cross_frames[(s + offset) - group.start] = frame;
                        }
                    }
                    assemble += preassembly_start.elapsed();
                    for fp in &group.frames {
                        let li = fp.index - group.start;
                        if opt.stsr_rife_inter && let Some(rx) = recycle_rx.as_ref() {
                            while let Ok(old) = rx.try_recv() {
                                if let Ok(buf) = Arc::try_unwrap(old) {
                                    let _ = outbuf_tx.try_send(buf);
                                }
                            }
                        }
                        // A fully reused frame whose tiles all copy with zero
                        // motion and zero DC/gain residual is byte-identical to
                        // the previous output. Write that buffer again instead
                        // of copying a 25 MB P010 frame to a fresh destination.
                        let identity = fp.warp.is_none()
                            && fp.rects.is_empty()
                            && !fp.tiles.is_empty()
                            && fp.tiles.iter().all(|t| {
                                t.reference.is_none()
                                    && t.dx == 0
                                    && t.dy == 0
                                    && t.dc == 0
                                    && t.gain == 256
                            })
                            && fp
                                .tiles
                                .iter()
                                .map(|t| t.w as u64 * t.h as u64)
                                .sum::<u64>()
                                == plan.width as u64 * plan.height as u64;
                        if identity && !track_static
                            && std::env::var_os("STSR_NO_IDENTITY").is_none()
                            && let Some(prev_arc) = prev_final.clone()
                        {
                            if let Some(tx) = deliver_tx.as_ref() {
                                tx.send(prev_arc)
                                    .map_err(|_| anyhow::anyhow!("Paced delivery thread stopped"))?;
                                queued_at_secs.push(start_instant.elapsed().as_secs_f64());
                            } else {
                                if pace_fps > 0.0 {
                                    pace_next_frame(
                                        pace_fps,
                                        pace_trace,
                                        pace_spin_margin,
                                        &mut pace_origin,
                                        &mut pace_prev,
                                        &mut pace_intervals,
                                        &mut pace_misses,
                                        &mut pace_max_late,
                                        &mut pace_delivery_late_max,
                                        &mut pace_frames,
                                    );
                                }
                                let tw = Instant::now();
                                if !opt.discard { emit(&mut out, prev_arc.as_slice())?; }
                                write += tw.elapsed();
                            }
                            prev2_final = prev_final.clone();
                            if let Some(frame) = prev_final.as_ref() {
                                retain_recent_frame(
                                    &mut recent_frames,
                                    fp.index,
                                    Arc::clone(frame),
                                    4,
                                    &mut spare,
                                    output_size,
                                    return_to_shader,
                                );
                            }
                            identity_frames += 1;
                            continue;
                        }
                        let prev2_identity = fp.index >= 2 && fp.tiles.iter().all(|t|
                            t.reference == Some(fp.index-2) && t.dx == 0 && t.dy == 0 && t.dc == 0 && t.gain == 256);
                        if fp.warp.is_none() && fp.rects.is_empty() && prev2_identity {
                            let old_prev = prev_final.take().context("Missing previous frame for alias")?;
                            let old_prev2 = prev2_final.take().context("Missing two-frames-old frame for RIFE alias")?;
                            let alias_frame = Arc::clone(&old_prev2);
                            if let Some(tx) = deliver_tx.as_ref() {
                                tx.send(Arc::clone(&old_prev2))
                                    .map_err(|_| anyhow::anyhow!("Paced delivery thread stopped"))?;
                                queued_at_secs.push(start_instant.elapsed().as_secs_f64());
                            } else {
                                if pace_fps > 0.0 {
                                    pace_next_frame(
                                        pace_fps, pace_trace, pace_spin_margin,
                                        &mut pace_origin, &mut pace_prev, &mut pace_intervals,
                                        &mut pace_misses, &mut pace_max_late,
                                        &mut pace_delivery_late_max, &mut pace_frames,
                                    );
                                }
                                let tw = Instant::now();
                                if !opt.discard { emit(&mut out, old_prev2.as_slice())?; }
                                write += tw.elapsed();
                            }
                            prev_final = Some(old_prev2);
                            prev2_final = Some(old_prev);
                            retain_recent_frame(
                                &mut recent_frames,
                                fp.index,
                                alias_frame,
                                4,
                                &mut spare,
                                output_size,
                                return_to_shader,
                            );
                            prev_from_outputs = false;
                            alias_frames += 1;
                            continue;
                        }
                        let t = Instant::now();
                        if causal_only && deliver_tx.is_none() && fp.warp.is_none()
                            && (!fp.rects.is_empty() || (track_static && identity)) && !fp.tiles.is_empty()
                            && fp.compute_pixels < (pixels / 2) as u64
                            && fp.tiles.iter().all(|tile| tile.reference.is_none())
                            && let Some(previous) = prev_final.as_mut()
                        {
                            recent_frames.clear();
                            prev2_final = None;
                            if let Some(prev) = Arc::get_mut(previous) {
                                if !identity {
                                    let mut patch = done.outputs[li].take().context("Missing patch output")?;
                                    update_causal_p010(prev, &mut patch, fp, plan.width, plan.height);
                                    let _ = outbuf_tx.try_send(patch);
                                }
                                track::update(prev, &done.tracking, li, fp, plan.width, plan.height);
                                assemble += t.elapsed();
                                let tw = Instant::now();
                                if !opt.discard { emit(&mut out, prev)?; }
                                write += tw.elapsed();
                                updated_frames += 1;
                                continue;
                            }
                        }
                        let (mut frame, preassembled, from_outputs) =
                            if done.hybrid_frames.contains(&fp.index) {
                                (
                                    done.outputs[li].take().with_context(|| {
                                        format!("Missing hybrid shader frame {}", fp.index)
                                    })?,
                                    true,
                                    true,
                                )
                            } else if let Some(frame) = cross_frames[li].take() {
                                (frame, true, false)
                            } else if fp.warp.is_some() {
                                (
                                    take_writer_buffer(
                                        &mut spare,
                                        recycle_rx.as_ref(),
                                        output_size,
                                        true,
                                        return_to_shader,
                                    ),
                                    false,
                                    false,
                                )
                            } else if fp.rects.is_empty() {
                                // Fully reused frames overwrite every pixel through
                                // tile copies; reuse a buffer already returned by
                                // the delivery thread instead of allocating 25 MB.
                                (
                                    take_writer_buffer(
                                        &mut spare,
                                        recycle_rx.as_ref(),
                                        output_size,
                                        false,
                                        return_to_shader,
                                    ),
                                    false,
                                    false,
                                )
                            } else {
                                (
                                    done.outputs[li]
                                        .take()
                                        .context("Missing computed GPU frame output")?,
                                    false,
                                    true,
                                )
                            };
                        if preassembled {
                            // Already assembled in reverse DAG order above.
                        } else if let Some(spec) = &fp.warp {
                            let source_frame = frame_refs
                                .get(&(spec.anchor as usize))
                                .with_context(|| format!("Missing warp anchor {}", spec.anchor))?;
                            let tw = Instant::now();
                            if init_warp {
                                init_warp = false;
                                gpu_warp = GpuWarp::new(opt.adapter, src.w, src.h).ok();
                                if gpu_warp.is_none() {
                                    eprintln!("STSR GPU affine warp unavailable; using CPU warp fallback");
                                }
                            }
                            if let Some(gw) = gpu_warp.as_mut() {
                                if let Err(e) = gw.warp(
                                    spec.anchor as usize,
                                    source_frame,
                                    spec.a11,
                                    spec.a12,
                                    spec.tx,
                                    spec.a21,
                                    spec.a22,
                                    spec.ty,
                                    spec.integer_zoom == Some(2),
                                    &mut frame,
                                ) {
                                    cpu_warps += 1;
                                    eprintln!("STSR GPU warp failed ({e}); CPU fallback for this frame");
                                    warp_anchor_p010(
                                        source_frame,
                                        spec,
                                        &mut frame,
                                        plan.width,
                                        plan.height,
                                    );
                                } else {
                                    gpu_warps += 1;
                                }
                            } else {
                                cpu_warps += 1;
                                warp_anchor_p010(
                                    source_frame,
                                    spec,
                                    &mut frame,
                                    plan.width,
                                    plan.height,
                                );
                            }
                            warp += tw.elapsed();
                        } else if !fp.tiles.is_empty() {
                            let first_ref = fp.tiles[0].reference;
                            if fp.tiles.iter().all(|t| t.reference == first_ref) {
                                let recent = first_ref
                                    .and_then(|r| recent_frame(&recent_frames, r));
                                let source_frame: &[u8] = if let Some(reference) = first_ref {
                                    if let Some(frame) = recent.as_deref() {
                                        frame
                                    } else {
                                        frame_refs
                                            .get(&reference)
                                            .map(Vec::as_slice)
                                            .with_context(|| {
                                                format!(
                                                    "Missing reference frame {reference} for tiles"
                                                )
                                            })?
                                    }
                                } else {
                                    prev_final
                                        .as_deref()
                                        .context("Missing previous causal frame")?
                                };
                                let copies = merge_tile_copies(&fp.tiles);
                                apply_tiles_p010(
                                    &mut frame,
                                    source_frame,
                                    &copies,
                                    &fp.tiles,
                                    plan.width,
                                    plan.height,
                                );
                            } else {
                                for tile in &fp.tiles {
                                    let recent = tile
                                        .reference
                                        .and_then(|r| recent_frame(&recent_frames, r));
                                    let source_frame = if let Some(reference) = tile.reference {
                                        if let Some(frame) = recent.as_deref() {
                                            frame
                                        } else {
                                            frame_refs
                                                .get(&reference)
                                                .map(Vec::as_slice)
                                                .with_context(|| {
                                                    format!(
                                                        "Missing reference frame {reference} for tile"
                                                    )
                                                })?
                                        }
                                    } else {
                                        prev_final
                                            .as_deref()
                                            .context("Missing previous causal frame")?
                                    };
                                    let x0 = tile.x as usize;
                                    let y0 = tile.y as usize;
                                    let x1 = x0 + tile.w as usize;
                                    let y1 = y0 + tile.h as usize;
                                    p010_block_copy_shift(
                                        &mut frame,
                                        source_frame,
                                        x0,
                                        y0,
                                        x1,
                                        y1,
                                        tile.dx,
                                        tile.dy,
                                        plan.width,
                                        plan.height,
                                    );
                                    p010_add_luma_dc(
                                        &mut frame,
                                        tile.dc,
                                        tile.gain,
                                        x0,
                                        y0,
                                        x1,
                                        y1,
                                        plan.width,
                                        plan.height,
                                    );
                                }
                            }
                        }
                        track::update(&mut frame, &done.tracking, li, fp, plan.width, plan.height);
                        let assembly_elapsed = t.elapsed();
                        assemble += assembly_elapsed;
                        if pace_trace && assembly_elapsed > Duration::from_millis(10) {
                            eprintln!(
                                "STSR assemble slow frame={} assembly_ms={:.2}",
                                fp.index,
                                assembly_elapsed.as_secs_f64() * 1000.0
                            );
                        }
                        if deliver_tx.is_none() && pace_fps > 0.0 {
                            pace_next_frame(
                                pace_fps,
                                pace_trace,
                                pace_spin_margin,
                                &mut pace_origin,
                                &mut pace_prev,
                                &mut pace_intervals,
                                &mut pace_misses,
                                &mut pace_max_late,
                                &mut pace_delivery_late_max,
                                &mut pace_frames,
                            );
                        }
                        if deliver_tx.is_none() {
                            let t = Instant::now();
                            if !opt.discard { emit(&mut out, &frame)?; }
                            write += t.elapsed();
                        }
                        let new_frame = Arc::new(frame);
                        let old_prev =
                            std::mem::replace(&mut prev_final, Some(Arc::clone(&new_frame)));
                        let old = std::mem::replace(&mut prev2_final, old_prev);
                        if let Some(tx) = deliver_tx.as_ref() {
                            tx.send(Arc::clone(&new_frame))
                                .map_err(|_| anyhow::anyhow!("Paced delivery thread stopped"))?;
                            queued_at_secs.push(start_instant.elapsed().as_secs_f64());
                        }
                        retain_recent_frame(
                            &mut recent_frames,
                            fp.index,
                            Arc::clone(&new_frame),
                            4,
                            &mut spare,
                            output_size,
                            return_to_shader,
                        );
                        if let Some(old) = old {
                            match Arc::try_unwrap(old) {
                                Ok(old_vec) => {
                                    if prev_from_outputs && recycle_outputs {
                                        let _ = outbuf_tx.try_send(old_vec);
                                    } else {
                                        spare = Some(old_vec);
                                    }
                                }
                                Err(arc) => {
                                    // The delivery thread still owns a clone;
                                    // it will return the buffer through
                                    // recycle_rx after writing this frame.
                                    drop(arc);
                                }
                            }
                        }
                        prev_from_outputs = from_outputs;
                    }
                    if trace {
                        eprintln!(
                            "TRACE writer_done win={} t={:.3}",
                            group.start,
                            process_start.elapsed().as_secs_f64()
                        );
                    }
                }
                if updated_frames > 0 {
                    eprintln!("STSR writer in-place frames: {updated_frames}");
                }
                if gpu_warps + cpu_warps > 0 {
                    eprintln!("STSR window warp backend: gpu={gpu_warps} cpu={cpu_warps}");
                }
                if identity_frames > 0 {
                    eprintln!("STSR writer identity-reuse frames: {identity_frames}");
                }
                if alias_frames > 0 {
                    eprintln!("STSR writer RIFE reuse-hint alias frames: {alias_frames}");
                }
                drop(deliver_tx);
                if let Some(handle) = pacer_handle {
                    let paced_write = handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("Paced delivery thread panicked"))??;
                    write += paced_write;
                    pace_writer.lock().unwrap().queued_at_secs = queued_at_secs;
                } else {
                    let t = Instant::now();
                    out.flush()?;
                    write += t.elapsed();
                }
                if pace_fps > 0.0 && !decoupled_pacer {
                    let mut sorted = pace_intervals.clone();
                    sorted.sort_by(f64::total_cmp);
                    let p99 = if sorted.is_empty() {
                        0.0
                    } else {
                        sorted[((sorted.len() - 1) * 99) / 100]
                    };
                    let span = match (pace_origin, pace_prev) {
                        (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
                        _ => 0.0,
                    };
                    let mut stats = pace_writer.lock().unwrap();
                    stats.frames = pace_frames;
                    stats.deadline_misses = pace_misses;
                    stats.max_lateness_ms = pace_max_late * 1000.0;
                    stats.max_delivery_late_ms = pace_delivery_late_max * 1000.0;
                    stats.max_interval_ms = sorted.last().copied().unwrap_or(0.0);
                    stats.p99_interval_ms = p99;
                    stats.start_latency_secs = pace_origin
                        .map(|o| o.duration_since(process_start).as_secs_f64())
                        .unwrap_or(0.0);
                    stats.delivery_span_secs = span;
                    stats.preload_actual_secs = preload_actual_secs;
                    stats.preload_inventory_frames = preload_inventory_frames;
                    stats.preload_timed_out = preload_timed_out;
                }
                Ok((assemble, warp, write))
            });

            // Decode and plan the first window while Vulkan creates the pipelines.
            let init_t = Instant::now();
            engine = init_engine()?;
            engine_init = init_t.elapsed();
            #[cfg(windows)]
            let pure_shader = match shader_thread.take() {
                Some(handle) => Some(
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("shader loader thread panicked"))??,
                ),
                None => None,
            };
            let (aggregate, windows_received, frames_delivered, first_plan, first_window_frames, orchestration_error, sched_stats) = if realtime_scheduler {
                let live = live_buffer
                    .as_ref()
                    .context("Realtime live buffer missing from scheduler setup")?;
                let (aggregate, windows_received, frames_delivered, first_plan, first_window_frames, sched_stats) =
                    run_realtime_orchestrator(
                        plan_rx,
                        out_tx,
                        &mut engine,
                        lookahead_frames,
                        live.as_ref(),
                        process_start,
                    )?;
                (
                    aggregate,
                    windows_received,
                    frames_delivered,
                    first_plan,
                    first_window_frames,
                    None,
                    sched_stats,
                )
            } else {
            let mut aggregate = WindowAggregate::default();
            let mut orchestration_error: Option<anyhow::Error> = None;
            let mut slot_owner: [Option<usize>; 2] = [None, None];
            let mut windows_received = 0usize;
            let mut frames_delivered = 0usize;
            let mut first_plan = Duration::ZERO;
            let mut first_window_frames = 0usize;
            // Online cost model for the budget-driven RealESR/MoeSR hybrid.
            // real_scale maps the static per-pixel proxy to observed wall time.
            let mut hybrid_model_cost_ms = std::env::var("STSR_HYBRID_COST_MS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(200.0);
            let mut hybrid_model_real_scale = std::env::var("STSR_HYBRID_REAL_SCALE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            loop {
                let message = plan_rx.recv();
                let Ok(message) = message else { break };
                let planned = match message {
                    Ok(v) => v,
                    Err(e) => {
                        orchestration_error = Some(e);
                        break;
                    }
                };
                if windows_received == 0 {
                    first_plan = process_start.elapsed();
                    first_window_frames = planned.plan.frames;
                }
                let plan = &planned.plan;
                let group = &plan.groups[0];
                let m = group.frames.len();
                let frames_in = planned.frames;
                ensure!(frames_in.len() == m, "Window frame shape mismatch");
                if std::env::var_os("STSR_TRACE_TIMELINE").is_some() {
                    eprintln!(
                        "TRACE main_recv win={} t={:.3}",
                        group.start,
                        process_start.elapsed().as_secs_f64()
                    );
                }
                aggregate.add(plan);
                let mut outputs: Vec<Option<Vec<u8>>> = (0..m).map(|_| None).collect();
                let mut hybrid_frames = HashSet::new();
                let mut dynamic_proxy_nonhybrid_ms = 0.0f64;
                let mut window_hybrid_ms = 0.0f64;
                let mut dynamic_active = false;
                let main_window_start = Instant::now();
                #[cfg(windows)]
                if let Some(renderer) = hybrid_renderer.as_ref() {
                    let policy = std::env::var("STSR_HYBRID_POLICY")
                        .unwrap_or_else(|_| "partial".into());
                    let stride = std::env::var("STSR_HYBRID_STRIDE")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1)
                        .max(1);
                    if policy != "none" {
                        let anchors: HashSet<u32> = group
                            .frames
                            .iter()
                            .filter_map(|fp| fp.warp.as_ref().map(|w| w.anchor))
                            .collect();
                        let out_w = src.w * 2;
                        let out_h = src.h * 2;
                        if policy == "dynamic" || policy == "budget" {
                            dynamic_active = true;
                            let budget_fraction = std::env::var("STSR_HYBRID_BUDGET_FRACTION")
                                .ok()
                                .and_then(|v| v.parse::<f64>().ok())
                                .filter(|v| v.is_finite())
                                .unwrap_or(0.80)
                                .clamp(0.30, 1.20);
                            let target_fps = opt.stsr_pace_fps.unwrap_or(24.0).max(1.0);
                            let budget_ms = m as f64 * 1000.0 / target_fps * budget_fraction;
                            let proxy_costs: Vec<f64> = group
                                .frames
                                .iter()
                                .map(|fp| real_frame_proxy_ms(fp, src.w, src.h))
                                .collect();
                            let real_costs: Vec<f64> = proxy_costs
                                .iter()
                                .map(|v| v * hybrid_model_real_scale)
                                .collect();
                            let eligible: Vec<bool> = group
                                .frames
                                .iter()
                                .map(|fp| {
                                    !fp.rects.is_empty()
                                        && fp.warp.is_none()
                                        && !anchors.contains(&(fp.index as u32))
                                })
                                .collect();
                            let picked = greedy_hybrid_pick(
                                &real_costs,
                                &eligible,
                                hybrid_model_cost_ms,
                                budget_ms,
                            );
                            let picked_set: HashSet<usize> = picked.iter().copied().collect();
                            for li in picked {
                                let fp = &group.frames[li];
                                let t = Instant::now();
                                renderer.submit(&frames_in[li], 0)?;
                                let planes = renderer.read_planar()?;
                                outputs[li] = Some(pack_planar10_p010(&planes, out_w, out_h)?);
                                let actual_ms = t.elapsed().as_secs_f64() * 1000.0;
                                window_hybrid_ms += actual_ms;
                                aggregate.hybrid_shader_secs += t.elapsed().as_secs_f64();
                                aggregate.hybrid_frames += 1;
                                aggregate.hybrid_dynamic_frames += 1;
                                hybrid_frames.insert(fp.index);
                                hybrid_model_cost_ms =
                                    (0.5 * hybrid_model_cost_ms + 0.5 * actual_ms)
                                        .clamp(5.0, 5000.0);
                            }
                            if !picked_set.is_empty() {
                                aggregate.hybrid_dynamic_windows += 1;
                            }
                            let mut after_ms =
                                picked_set.len() as f64 * hybrid_model_cost_ms;
                            for (i, cost) in real_costs.iter().enumerate() {
                                if !picked_set.contains(&i) {
                                    after_ms += cost;
                                    dynamic_proxy_nonhybrid_ms += proxy_costs[i];
                                }
                            }
                            if after_ms > budget_ms {
                                aggregate.hybrid_budget_deficit_ms += after_ms - budget_ms;
                            }
                            if std::env::var_os("STSR_HYBRID_TRACE").is_some() {
                                eprintln!(
                                    "HYBRID dynamic win={} frames={} picked={} budget_ms={:.1} predicted_after_ms={:.1} hybrid_cost_ms={:.1} real_scale={:.3}",
                                    group.start,
                                    m,
                                    picked_set.len(),
                                    budget_ms,
                                    after_ms,
                                    hybrid_model_cost_ms,
                                    hybrid_model_real_scale
                                );
                            }
                        } else {
                            let tail_li = if policy == "tail" {
                                group.frames.iter().rposition(|fp| {
                                    fp.warp.is_none() && !anchors.contains(&(fp.index as u32))
                                })
                            } else {
                                None
                            };
                            let mut seen = 0usize;
                            for (li, fp) in group.frames.iter().enumerate() {
                                if fp.warp.is_some()
                                    || anchors.contains(&(fp.index as u32))
                                    || (fp.rects.is_empty() && tail_li != Some(li))
                                {
                                    continue;
                                }
                                let full = fp.rects.len() == 1
                                    && fp.rects[0].x == 0
                                    && fp.rects[0].y == 0
                                    && fp.rects[0].w == src.w as u32
                                    && fp.rects[0].h == src.h as u32;
                                let eligible = match policy.as_str() {
                                    "all" => true,
                                    "partial" => !full,
                                    "full" => full,
                                    "tail" => tail_li == Some(li),
                                    _ => false,
                                };
                                if eligible && seen.is_multiple_of(stride) {
                                    let t = Instant::now();
                                    renderer.submit(&frames_in[li], 0)?;
                                    let planes = renderer.read_planar()?;
                                    outputs[li] = Some(pack_planar10_p010(&planes, out_w, out_h)?);
                                    hybrid_frames.insert(fp.index);
                                    aggregate.hybrid_frames += 1;
                                    aggregate.hybrid_shader_secs += t.elapsed().as_secs_f64();
                                }
                                seen += 1;
                            }
                        }
                    }
                }
                #[cfg(windows)]
                if let Some(renderers) = pure_shader.as_ref() {
                    let out_w = src.w * 2;
                    let out_h = src.h * 2;
                    if renderers.len() >= 2 {
                        struct Pending {
                            li: usize,
                            ridx: usize,
                            rects: Vec<[u32; 4]>,
                            buf: Vec<u8>,
                        }
                        let jobs: Vec<usize> = group
                            .frames
                            .iter()
                            .enumerate()
                            .filter(|(_, fp)| !fp.rects.is_empty())
                            .map(|(li, _)| li)
                            .collect();
                        let t_pipe = Instant::now();
                        let mut pending: VecDeque<Pending> = VecDeque::new();
                        for (idx, &li) in jobs.iter().enumerate() {
                            let fp = &group.frames[li];
                            let rects: Vec<[u32; 4]> = fp
                                .rects
                                .iter()
                                .map(|r| [r.x * 2, r.y * 2, r.w * 2, r.h * 2])
                                .collect();
                            let ridx = idx % renderers.len();
                            let r = &renderers[ridx];
                            // Only rows that can feed this frame's dirty
                            // rectangles (plus the largest pass-chain halo)
                            // need GPU conversion.
                            let mut y_lo = src.h;
                            let mut y_hi = 0usize;
                            for r in &fp.rects {
                                y_lo = y_lo.min(r.y as usize);
                                y_hi = y_hi.max(r.y as usize + r.h as usize);
                            }
                            let y0 = y_lo.saturating_sub(64);
                            let y1 = (y_hi + 64).min(src.h);
                            if native420 {
                                r.upload_420(&frames_in[li])?;
                                r.convert_420_to_444_gpu_band(y0, y1)?;
                            } else {
                                r.upload_planar(&frames_in[li])?;
                            }
                            let (calls, pixels) = r.refresh_regions(&rects)?;
                            r.copy_p010_rows(&rects)?;
                            aggregate.shader_draw_calls += calls;
                            aggregate.shader_raster_pixels += pixels;
                            let buf = outbuf_rx
                                .try_recv()
                                .unwrap_or_else(|_| vec![0u8; output_size]);
                            pending.push_back(Pending { li, ridx, rects, buf });
                            if pending.len() >= renderers.len() {
                                let mut p = pending
                                    .pop_front()
                                    .context("Empty shader pending queue")?;
                                renderers[p.ridx].extract_p010_rows(
                                    &mut p.buf,
                                    out_w,
                                    out_h,
                                    &p.rects,
                                )?;
                                outputs[p.li] = Some(p.buf);
                                aggregate.shader_frames += 1;
                                aggregate.shader_rects += p.rects.len() as u64;
                            }
                        }
                        while let Some(mut p) = pending.pop_front() {
                            renderers[p.ridx].extract_p010_rows(
                                &mut p.buf,
                                out_w,
                                out_h,
                                &p.rects,
                            )?;
                            outputs[p.li] = Some(p.buf);
                            aggregate.shader_frames += 1;
                            aggregate.shader_rects += p.rects.len() as u64;
                        }
                        aggregate.shader_secs += t_pipe.elapsed().as_secs_f64();
                    } else {
                        for (li, fp) in group.frames.iter().enumerate() {
                            if fp.rects.is_empty() {
                                continue;
                            }
                            let t = Instant::now();
                            let rects: Vec<[u32; 4]> = fp
                                .rects
                                .iter()
                                .map(|r| [r.x * 2, r.y * 2, r.w * 2, r.h * 2])
                                .collect();
                            let mut frame = vec![0u8; output_size];
                            let (calls, pixels) = if native420 {
                                renderers[0].render_420_p010_rects(
                                    &frames_in[li],
                                    &mut frame,
                                    out_w,
                                    out_h,
                                    &rects,
                                )?
                            } else {
                                renderers[0].render_p010_rects(
                                    &frames_in[li],
                                    &mut frame,
                                    out_w,
                                    out_h,
                                    &rects,
                                )?
                            };
                            outputs[li] = Some(frame);
                            aggregate.shader_frames += 1;
                            aggregate.shader_rects += rects.len() as u64;
                            aggregate.shader_draw_calls += calls;
                            aggregate.shader_raster_pixels += pixels;
                            aggregate.shader_secs += t.elapsed().as_secs_f64();
                        }
                    }
                    for r in renderers {
                        let prof = r.take_profile();
                        for (slot, ns) in aggregate.shader_profile.iter_mut().zip(prof) {
                            *slot += ns;
                        }
                    }
                }
                #[cfg(windows)]
                let shader_mode = pure_shader.is_some();
                #[cfg(not(windows))]
                let shader_mode = false;
                if !shader_mode {
                    let engine = engine.as_mut().context("STSR sparse texture engine missing")?;
                    // Only the submitted rectangles are valid. The writer fills
                    // all other pixels from the references in the frame plan.
                    let readback = |data: &[u8], oi: usize| {
                        if !compact420 {
                            return data.to_vec();
                        }
                        let mut frame = outbuf_rx.try_recv().unwrap_or_else(|_| vec![0; output_size]);
                        for r in &group.frames[oi].rects {
                            p010_block_copy_shift(
                                &mut frame, data, r.x as usize, r.y as usize,
                                (r.x + r.w) as usize, (r.y + r.h) as usize,
                                0, 0, src.w, src.h,
                            );
                        }
                        frame
                    };
                    let mut queue: VecDeque<usize> = group
                        .frames
                        .iter()
                        .enumerate()
                        .filter(|(_, fp)| !fp.rects.is_empty() && !hybrid_frames.contains(&fp.index))
                        .map(|(li, _)| li)
                        .collect();
                    let mut next_slot = 0usize;
                    let mut in_flight = 0usize;
                    while !queue.is_empty() || in_flight > 0 {
                        if let Some(li) = queue.front().copied() {
                            let slot = next_slot;
                            if engine.is_pending(slot) {
                                engine.wait(slot)?;
                                let oi = slot_owner[slot].take().context("Lost in-flight frame")?;
                                outputs[oi] = Some(readback(engine.output(slot), oi));
                                in_flight -= 1;
                            }
                            queue.pop_front();
                            let fp = &group.frames[li];
                            engine.upload(slot, &frames_in[li], &fp.rects)?;
                            engine.submit(slot, &fp.rects)?;
                            slot_owner[slot] = Some(li);
                            in_flight += 1;
                            next_slot ^= 1;
                        } else {
                            for slot in 0..2 {
                                if engine.is_pending(slot) {
                                    engine.wait(slot)?;
                                    let oi = slot_owner[slot].take().context("Lost in-flight frame")?;
                                    outputs[oi] = Some(readback(engine.output(slot), oi));
                                    in_flight -= 1;
                                }
                            }
                        }
                    }
                }
                if dynamic_active && dynamic_proxy_nonhybrid_ms > 1.0 {
                    let total_main_ms = main_window_start.elapsed().as_secs_f64() * 1000.0;
                    let observed_real_ms = (total_main_ms - window_hybrid_ms).max(1.0);
                    let observed_scale = (observed_real_ms / dynamic_proxy_nonhybrid_ms)
                        .clamp(0.10, 8.0);
                    hybrid_model_real_scale =
                        (0.5 * hybrid_model_real_scale + 0.5 * observed_scale).clamp(0.05, 8.0);
                    if std::env::var_os("STSR_HYBRID_TRACE").is_some() {
                        eprintln!(
                            "HYBRID fit win={} main_ms={:.1} hybrid_ms={:.1} real_ms={:.1} proxy_ms={:.1} observed_scale={:.3} ewma_scale={:.3}",
                            group.start,
                            total_main_ms,
                            window_hybrid_ms,
                            observed_real_ms,
                            dynamic_proxy_nonhybrid_ms,
                            observed_scale,
                            hybrid_model_real_scale
                        );
                    }
                }
                let tracking = if track_static || opt.stsr_bridge.is_some() {
                    frames_in
                } else {
                    if native420 {
                        for f in frames_in {
                            if !f.is_empty() { let _ = frame_tx.try_send(f); }
                        }
                    }
                    Vec::new()
                };
                let t_send = Instant::now();
                if let Some(live) = live_buffer.as_ref() {
                    if !live.wait_for_room(m, planned.queue_limit) {
                        orchestration_error = Some(anyhow::anyhow!("STSR writer queue stalled"));
                        break;
                    }
                    live.add_queued(m);
                }
                let sent = out_tx.send(Ok(FinishedWindow {
                    tracking,
                    plan: Arc::clone(plan),
                    outputs,
                    hybrid_frames,
                }));
                if sent.is_ok()
                    && std::env::var_os("STSR_LIVE_TRACE").is_some()
                    && let Some(live) = live_buffer.as_ref()
                {
                    eprintln!(
                        "LIVE enqueue frame={} frames={} queued={} t={:.6}",
                        group.start,
                        m,
                        live.queued_frames(),
                        process_start.elapsed().as_secs_f64()
                    );
                }
                if std::env::var_os("STSR_TRACE_TIMELINE").is_some() {
                    eprintln!(
                        "TRACE main_sent win={} t={:.3} block={:.3}",
                        group.start,
                        process_start.elapsed().as_secs_f64(),
                        t_send.elapsed().as_secs_f64()
                    );
                }
                if sent.is_err() {
                    if let Some(live) = live_buffer.as_ref() {
                        live.take_queued(m);
                    }
                    orchestration_error = Some(anyhow::anyhow!("STSR window writer stopped early"));
                    break;
                }
                windows_received += 1;
                frames_delivered += m;
            }
            drop(out_tx);
            drop(plan_rx);
            (
                aggregate,
                windows_received,
                frames_delivered,
                first_plan,
                first_window_frames,
                orchestration_error,
                RealtimeSchedStats {
                    preload_target_frames,
                    lookahead_frames: if predict {
                        realtime::frames_for_window(forecast::LOOKAHEAD_SECS, pace_fps)
                    } else { 0 },
                    ..Default::default()
                },
            )
            };
            let decode_res = decode_handle
                .join()
                .map_err(|_| anyhow::anyhow!("STSR stream decode thread panicked"))?;
            let planner_res = planner_handle
                .join()
                .map_err(|_| anyhow::anyhow!("STSR stream planner thread panicked"))?;
            let write_res = write_handle
                .join()
                .map_err(|_| anyhow::anyhow!("STSR stream writer thread panicked"))?;
            let decode_secs = decode_res?;
            let (planner_secs, window_count) = planner_res?;
            let (assemble_secs, warp_secs, write_secs) = write_res?;
            if let Some(e) = orchestration_error {
                return Err(e);
            }
            ensure!(windows_received == window_count, "STSR stream window loss");
            ensure!(
                frames_delivered as u64 == aggregate.frames,
                "STSR stream frame count mismatch"
            );
            if opted_all(limit) {
                ensure!(
                    frames_delivered as u64 == aggregate.frames,
                    "STSR stream frame accounting mismatch"
                );
            } else {
                ensure!(frames_delivered == limit, "STSR --frames limit not reached");
            }
            Ok((
                planner_secs,
                window_count,
                first_plan,
                first_window_frames,
                (decode_secs, write_secs, assemble_secs, warp_secs),
                aggregate,
                sched_stats,
            ))
        })?;
    let pace = pace_shared.lock().unwrap().clone();
    let processing = process_start.elapsed();
    let elapsed = start_instant.elapsed();
    let agg = aggregates;
    let frames = agg.frames;
    let reuse_pct = 100.0 * agg.reuse_pixels as f64 / agg.total_pixels.max(1) as f64;
    let physical_pct =
        100.0 * agg.physical_patch_pixels as f64 / agg.full_frame_pixels.max(1) as f64;
    let planner_frac = planner_secs.as_secs_f64() / processing.as_secs_f64().max(1e-9);
    let exposed_frac = first_plan.as_secs_f64() / processing.as_secs_f64().max(1e-9);
    let fps = frames as f64 / processing.as_secs_f64().max(1e-9);
    eprintln!(
        "STSR stream summary: frames={frames} windows={window_count} window_frames={window} reuse_hit={reuse_pct:.3}% compute_frames={} warp_frames={} anchors={} rects={} physical_work={physical_pct:.3}% e2e={e2e:.3}s fps={fps:.3} process={processing:.3}s engine_init={init:.3}s decode={decode:.3}s planner_total={planner:.3}s planner_over_wall={planner_frac:.5} first_plan_latency={first:.3}s exposed_preprocess_fraction={exposed_frac:.5} first_window={fw} assemble={asm:.3}s warp={wrp:.3}s write={wr:.3}s",
        agg.compute_frames,
        agg.warp_frames,
        agg.anchor_frames,
        agg.compute_rects,
        e2e = elapsed.as_secs_f64(),
        processing = processing.as_secs_f64(),
        init = engine_init.as_secs_f64(),
        decode = decode_secs.as_secs_f64(),
        planner = planner_secs.as_secs_f64(),
        first = first_plan.as_secs_f64(),
        fw = first_window_frames,
        asm = assemble_secs.as_secs_f64(),
        wrp = warp_secs.as_secs_f64(),
        wr = write_secs.as_secs_f64(),
    );
    if agg.shader_frames > 0 {
        eprintln!(
            "STSR shader reuse: frames={} rects={} draw_calls={} raster_pixels={} render_secs={:.3}",
            agg.shader_frames,
            agg.shader_rects,
            agg.shader_draw_calls,
            agg.shader_raster_pixels,
            agg.shader_secs,
        );
    }
    if let Some(path) = &opt.stsr_report {
        let mut report = serde_json::json!({
            "mode": "stream_windows",
            "bridge_gap": opt.stsr_bridge,
            "bridge_hold": opt.stsr_bridge_hold,
            "bridge_fit": opt.stsr_fit,
            "native420": native420,
            "input": opt.input.to_string_lossy(),
            "width": source.w,
            "height": source.h,
            "frames": frames,
            "window_frames": window,
            "windows": window_count,
            "first_window_frames": first_window_frames,
            "output_bytes": if opt.discard { 0 } else { frames * output_size as u64 },
            "discard": opt.discard,
            "engine_matrix_pixels": engine.as_ref().map(|e| e.matrix_pixels()).unwrap_or(0),
            "block": opt.stsr_block,
            "threshold": opt.stsr_threshold,
            "motion_radius": if opt.stsr_rife_inter { 0 } else { opt.stsr_motion_radius },
            "rife_inter": opt.stsr_rife_inter,
            "warp_interval": opt.stsr_warp_interval,
            "total_pixels": agg.total_pixels,
            "reuse_pixels": agg.reuse_pixels,
            "compute_pixels": agg.compute_pixels,
            "reuse_hit_rate": agg.reuse_pixels as f64 / agg.total_pixels.max(1) as f64,
            "compute_frames": agg.compute_frames,
            "full_reuse_frames": agg.full_reuse_frames,
            "warp_frames": agg.warp_frames,
            "anchor_frames": agg.anchor_frames,
            "compute_rects": agg.compute_rects,
            "physical_patch_pixels": agg.physical_patch_pixels,
            "full_frame_pixels": agg.full_frame_pixels,
            "cross_reference": opt.stsr_cross_reference,
            "rife_combo": opt.rife_combo,
            "cross_reference_replacements": agg.cross_reference_replacements,
            "hybrid_shader": opt.stsr_hybrid_shader.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "hybrid_frames": agg.hybrid_frames,
            "real_esr_scheduled_coverage": (frames - agg.hybrid_frames) as f64 / frames.max(1) as f64,
            "real_esr_compute_frame_coverage": (agg.compute_frames.saturating_sub(agg.hybrid_frames)) as f64
                / agg.compute_frames.max(1) as f64,
            "hybrid_dynamic_frames": agg.hybrid_dynamic_frames,
            "hybrid_dynamic_windows": agg.hybrid_dynamic_windows,
            "hybrid_budget_deficit_ms": agg.hybrid_budget_deficit_ms,
            "hybrid_shader_secs": agg.hybrid_shader_secs,
            "shader_path": opt.stsr_shader.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "shader_frames": agg.shader_frames,
            "shader_rects": agg.shader_rects,
            "shader_draw_calls": agg.shader_draw_calls,
            "shader_raster_pixels": agg.shader_raster_pixels,
            "shader_render_secs": agg.shader_secs,
            "shader_profile_secs": {
                "upload": agg.shader_profile[0] as f64 / 1e9,
                "propagate": agg.shader_profile[1] as f64 / 1e9,
                "draw": agg.shader_profile[2] as f64 / 1e9,
                "readback": agg.shader_profile[3] as f64 / 1e9,
                "readback_extract": agg.shader_profile[4] as f64 / 1e9,
            },
            "pace_target_fps": pace_fps,
            "pace_prebuffer_secs": prebuffer_secs,
            "pace_frames": pace.frames,
            "pace_deadline_misses": pace.deadline_misses,
            "pace_max_lateness_ms": pace.max_lateness_ms,
            "pace_max_delivery_late_ms": pace.max_delivery_late_ms,
            "pace_max_interval_ms": pace.max_interval_ms,
            "pace_p99_interval_ms": pace.p99_interval_ms,
            "pace_start_latency_secs": pace.start_latency_secs,
            "pace_delivery_span_secs": pace.delivery_span_secs,
            "preload_actual_secs": pace.preload_actual_secs,
            "preload_inventory_frames": pace.preload_inventory_frames,
            "preload_timed_out": pace.preload_timed_out,
            "buffer_extra_secs": buffer_extra_secs,
            "buffer_capacity_frames": live_buffer.as_ref().map(|b| b.max_frames).unwrap_or(0),
            "buffer_peak_frames": live_buffer.as_ref().map(|b| b.peak_frames()).unwrap_or(0),
            "realtime_enabled": realtime,
            "realtime": {
                "frame_scheduler": sched_stats.frame_scheduler,
                "target_fps": pace_fps,
                "preload_secs": prebuffer_secs,
                "preload_target_frames": sched_stats.preload_target_frames,
                "lookahead_frames": sched_stats.lookahead_frames,
                "plans_admitted": sched_stats.plans_admitted,
                "full_frame_jobs_counted": sched_stats.full_jobs_counted,
                "foreground_jobs": sched_stats.foreground_jobs,
                "full_frame_jobs_prefetched": sched_stats.full_jobs_prefetched,
                "full_prefetch_mean_lead_frames": sched_stats.full_prefetch_lead_sum as f64
                    / sched_stats.full_jobs_prefetched.max(1) as f64,
                "full_prefetch_max_lead_frames": sched_stats.full_prefetch_lead_max,
                "max_pending_frames": sched_stats.max_pending_frames,
                "max_pending_windows": sched_stats.max_pending_windows,
                "max_in_flight": sched_stats.max_in_flight,
                "preload_inventory_frames": pace.preload_inventory_frames,
                "preload_actual_secs": pace.preload_actual_secs,
                "preload_timed_out": pace.preload_timed_out,
                "buffer_extra_secs": buffer_extra_secs,
                "forecast_enabled": predict,
                "normal_capacity_frames": normal_frames,
                "buffer_capacity_frames": live_buffer.as_ref().map(|b| b.max_frames).unwrap_or(0),
                "buffer_peak_frames": live_buffer.as_ref().map(|b| b.peak_frames()).unwrap_or(0),
                "identity_shortcut_under_pacing": true,
            },
            "physical_work_fraction": agg.physical_patch_pixels as f64 / agg.full_frame_pixels.max(1) as f64,
            "preprocess_secs": planner_secs.as_secs_f64(),
            "preprocess_fraction_of_pipeline": planner_frac,
            "first_plan_latency_secs": first_plan.as_secs_f64(),
            "exposed_preprocess_fraction": exposed_frac,
            "engine_init_secs": engine_init.as_secs_f64(),
            "processing_secs": processing.as_secs_f64(),
            "processing_fps": fps,
            "end_to_end_secs": elapsed.as_secs_f64(),
            "end_to_end_fps": frames as f64 / elapsed.as_secs_f64().max(1e-9),
            "decode_thread_secs": decode_secs.as_secs_f64(),
            "window_planning_worker_secs": planner_secs.as_secs_f64(),
            "writer_secs": write_secs.as_secs_f64(),
            "assembler_copy_secs": assemble_secs.as_secs_f64(),
            "affine_warp_secs": warp_secs.as_secs_f64(),
            "engine_submitted_rects": engine.as_ref().map(|e| e.submitted_rects()).unwrap_or(0),
            "engine_uploaded_bytes": engine.as_ref().map(|e| e.uploaded_bytes()).unwrap_or(0),
            "engine_submitted_pixels": engine.as_ref().map(|e| e.submitted_pixels()).unwrap_or(0)
        });
        if pace_fps > 0.0 {
            report["realtime"]["queued_at_secs"] = serde_json::to_value(&pace.queued_at_secs)?;
            let (start, peak, misses) = delivery_inventory(&pace.queued_at_secs, pace.start_latency_secs, pace_fps);
            report["realtime"]["completed_outputs"] = serde_json::json!({
                "capacity_including_consumer": queue_depth + 1,
                "frames_at_start": start, "peak_frames": peak, "grew_after_start": peak > start,
                "not_ready_at_deadline": misses
            });
            if !realtime {
                report["buffer_capacity_frames"] = (queue_depth + 1).into();
                report["buffer_peak_frames"] = peak.into();
            }
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

fn opted_all(limit: usize) -> bool {
    limit == usize::MAX
}

#[derive(Default)]
struct WindowAggregate {
    frames: u64,
    total_pixels: u64,
    compute_pixels: u64,
    reuse_pixels: u64,
    compute_frames: u64,
    full_reuse_frames: u64,
    warp_frames: u64,
    anchor_frames: u64,
    compute_rects: u64,
    physical_patch_pixels: u64,
    full_frame_pixels: u64,
    cross_reference_replacements: u64,
    hybrid_frames: u64,
    hybrid_dynamic_frames: u64,
    hybrid_dynamic_windows: u64,
    hybrid_budget_deficit_ms: f64,
    hybrid_shader_secs: f64,
    shader_frames: u64,
    shader_rects: u64,
    shader_draw_calls: u64,
    shader_raster_pixels: u64,
    shader_secs: f64,
    shader_profile: [u64; 6],
}

impl WindowAggregate {
    fn add(&mut self, plan: &Plan) {
        self.frames += plan.frames as u64;
        self.total_pixels += plan.total_pixels;
        self.compute_pixels += plan.compute_pixels;
        self.reuse_pixels += plan.reuse_pixels;
        self.compute_frames += plan.compute_frames;
        self.full_reuse_frames += plan.full_reuse_frames;
        self.warp_frames += plan.warp_frames;
        self.anchor_frames += plan.anchor_frames;
        self.compute_rects += plan.compute_rects;
        self.physical_patch_pixels += plan.physical_patch_pixels;
        self.full_frame_pixels += plan.full_frame_pixels;
        self.cross_reference_replacements += plan.cross_reference_replacements as u64;
    }
}

pub fn run(mut opt: Args, source: &Source, start_instant: Instant) -> Result<()> {
    ensure!(
        opt.scale == Some(2) && opt.depth == 10 && opt.p010,
        "STSR requires --scale 2 --depth 10 --p010"
    );
    ensure!(
        source.w >= 64 && source.h >= 64 && source.w <= 1920 && source.h <= 1080,
        "STSR sparse buffers target up to 1920×1080"
    );
    ensure!(
        source.w.is_multiple_of(4) && source.h.is_multiple_of(4),
        "STSR planning expects dimensions divisible by four"
    );
    let model = if opt.stsr_shader.is_some() {
        ensure!(opt.stsr_stream_window > 0, "--stsr-shader requires windowed STSR");
        None
    } else {
        let model = Model::load(&opt, source)?;
        opt.sr_geometry = model.geometry();
        Some(model)
    };
    let opt = &opt;
    if opt.stsr_stream_window > 0 {
        return run_windowed(opt, source, model, start_instant);
    }
    let model = model.context("STSR whole-clip planning needs a single-frame model")?;
    let (plan, preprocess) = if let Some(path) = &opt.stsr_plan_in {
        (load_plan(opt, source, path)?, Duration::ZERO)
    } else {
        let t = Instant::now();
        let p = build_plan(opt, source)?;
        (p, t.elapsed())
    };
    if let Some(path) = &opt.stsr_plan_out {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let t_save = Instant::now();
        fs::write(path, serde_json::to_vec(&plan)?)
            .with_context(|| format!("Write STSR plan {}", path.display()))?;
        eprintln!(
            "STSR plan saved: {} (serialize+write {:.3}s)",
            path.display(),
            t_save.elapsed().as_secs_f64()
        );
    }
    if opt.stsr_plan_only {
        return Ok(());
    }
    let plan = Arc::new(plan);
    let mut total = TotalCounters {
        preprocess,
        ..Default::default()
    };
    let frames = plan.frames;
    ensure!(frames > 0, "STSR plan has no frames");
    let width = plan.width;
    let height = plan.height;
    let output_size = width * height * 12;
    let init_t = Instant::now();
    let mut engine = model.open(opt, source)?;
    total.engine_init = init_t.elapsed();
    let process_start = Instant::now();
    eprintln!(
        "STSR stage-2 pipeline: plan_ready=true frames={} compute_frames={} warp_frames={} groups={}",
        frames, plan.compute_frames, plan.warp_frames, plan.groups.len()
    );
    let (input_tx, input_rx) = mpsc::sync_channel::<Result<(usize, Vec<Vec<u16>>)>>(2);
    let (out_tx, out_rx) = mpsc::sync_channel::<Result<CompletedGroup>>(2);
    let p_decode = Arc::clone(&plan);
    let (decode_secs, (assemble_secs, warp_secs, write_secs), mut total) =
        std::thread::scope(|scope| -> Result<(
            Duration,
            (Duration, Duration, Duration),
            TotalCounters,
        )> {
            let decode_handle = scope.spawn(move || -> Result<Duration> {
                let mut decoder = Decoder::start(opt, source, None, 1)?;
                let mut total_decode = Duration::ZERO;
                let mut produced = 0usize;
                for (gi, group) in p_decode.groups.iter().enumerate() {
                    let count = group.end - group.start;
                    let mut frames_in = Vec::with_capacity(count);
                    for _ in 0..count {
                        let t = Instant::now();
                        let frame = decoder
                            .read_yuv()?
                            .context("Decoder ended before the STSR plan")?
                            .to_vec();
                        total_decode += t.elapsed();
                        frames_in.push(frame);
                    }
                    produced += count;
                    if input_tx.send(Ok((gi, frames_in))).is_err() {
                        break;
                    }
                }
                ensure!(
                    produced == p_decode.frames,
                    "Decoder/plan frame count mismatch: decoded {produced}, planned {}",
                    p_decode.frames
                );
                if opt.frames.is_none() {
                    ensure!(
                        decoder.read_yuv()?.is_none(),
                        "STSR plan did not cover the full selected input"
                    );
                }
                Ok(total_decode)
            });
            let p_write = Arc::clone(&plan);
            let write_handle = scope.spawn(move || -> Result<(Duration, Duration, Duration)> {
                let stdout = io::stdout();
                let mut out = io::BufWriter::with_capacity(2 << 20, stdout.lock());
                let mut assemble = Duration::ZERO;
                let mut warp = Duration::ZERO;
                let mut write = Duration::ZERO;
                let mut gpu_warps = 0u64;
                let mut cpu_warps = 0u64;
                let mut gpu_warp = if std::env::var_os("STSR_CPU_WARP").is_some() {
                    None
                } else {
                    GpuWarp::new(opt.adapter, p_write.width, p_write.height).ok()
                };
                if gpu_warp.is_none() {
                    eprintln!("STSR GPU affine warp unavailable; using CPU warp fallback");
                }
                // Only the previous assembled frame is needed by the causal
                // integer-motion strategy. Anchor frames for affine warps are
                // kept in `anchors`.
                let mut prev_final: Option<Vec<u8>> = None;
                let mut anchors: HashMap<usize, Vec<u8>> = HashMap::new();
                let mut current_shot = usize::MAX;
                for group_index in 0..p_write.groups.len() {
                    let message = out_rx
                        .recv()
                        .map_err(|_| anyhow::anyhow!("Orchestrator stopped before group {group_index}"))?;
                    let cg = message?;
                    ensure!(cg.group_idx == group_index, "STSR group order mismatch");
                    let group = &p_write.groups[cg.group_idx];
                    let shot_id = p_write
                        .shots
                        .iter()
                        .position(|s| group.start >= s.start && group.start < s.end)
                        .context("Group outside shot plan")?;
                    if shot_id != current_shot {
                        anchors.clear();
                        prev_final = None;
                        current_shot = shot_id;
                    }
                    for fp in &group.frames {
                        let li = fp.index - group.start;
                        let t = Instant::now();
                        let mut frame = if fp.warp.is_some() || fp.rects.is_empty() {
                            vec![0u8; output_size]
                        } else {
                            cg.outputs[li]
                                .as_ref()
                                .context("Missing computed GPU frame output")?
                                .clone()
                        };
                        if let Some(spec) = &fp.warp {
                            let src = anchors
                                .get(&(spec.anchor as usize))
                                .with_context(|| format!("Missing warp anchor {}", spec.anchor))?;
                            let tw = Instant::now();
                            if let Some(gw) = gpu_warp.as_mut() {
                                if let Err(e) = gw.warp(
                                    spec.anchor as usize,
                                    src,
                                    spec.a11,
                                    spec.a12,
                                    spec.tx,
                                    spec.a21,
                                    spec.a22,
                                    spec.ty,
                                    spec.integer_zoom == Some(2),
                                    &mut frame,
                                ) {
                                    cpu_warps += 1;
                                    eprintln!("STSR GPU warp failed ({e}); CPU fallback for this frame");
                                    warp_anchor_p010(
                                        src,
                                        spec,
                                        &mut frame,
                                        p_write.width,
                                        p_write.height,
                                    );
                                } else {
                                    gpu_warps += 1;
                                }
                            } else {
                                cpu_warps += 1;
                                warp_anchor_p010(
                                    src,
                                    spec,
                                    &mut frame,
                                    p_write.width,
                                    p_write.height,
                                );
                            }
                            warp += tw.elapsed();
                        } else if !fp.tiles.is_empty() {
                            let src = prev_final.as_deref().context("Missing previous causal frame")?;
                            for tile in &fp.tiles {
                                let x0 = tile.x as usize;
                                let y0 = tile.y as usize;
                                let x1 = x0 + tile.w as usize;
                                let y1 = y0 + tile.h as usize;
                                p010_block_copy_shift(
                                    &mut frame,
                                    src,
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    tile.dx,
                                    tile.dy,
                                    p_write.width,
                                    p_write.height,
                                );
                                p010_add_luma_dc(
                                    &mut frame,
                                    tile.dc,
                                    tile.gain,
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    p_write.width,
                                    p_write.height,
                                );
                            }
                        }
                        assemble += t.elapsed();
                        let is_anchor = fp.warp.is_none()
                            && !fp.rects.is_empty()
                            && matches!(
                                p_write.shots[shot_id].strategy.as_str(),
                                "anchor_affine_warp"
                                    | "anchor_similarity_warp"
                                    | "anchor_integer2_warp"
                            )
                            && p_write.shots[shot_id].warp_anchors.contains(&(fp.index as u32));
                        if is_anchor {
                            anchors.insert(fp.index, frame.clone());
                        }
                        let t = Instant::now();
                        if !opt.discard { out.write_all(&frame)?; }
                        write += t.elapsed();
                        prev_final = Some(frame);
                    }
                }
                let t = Instant::now();
                out.flush()?;
                write += t.elapsed();
                if gpu_warps + cpu_warps > 0 {
                    eprintln!("STSR warp backend: gpu={gpu_warps} cpu={cpu_warps}");
                }
                Ok((assemble, warp, write))
            });

            let mut orchestration_error: Option<anyhow::Error> = None;
            let mut received_groups = 0usize;
            let mut delivered_frames = 0usize;
            let mut slot_owner: [Option<usize>; 2] = [None, None];
            loop {
                let t = Instant::now();
                let message = input_rx.recv();
                total.input_wait += t.elapsed();
                let Ok(message) = message else { break };
                let (gi, frames_in) = match message {
                    Ok(v) => v,
                    Err(e) => {
                        orchestration_error = Some(e);
                        break;
                    }
                };
                let group = &plan.groups[gi];
                let m = group.frames.len();
                ensure!(frames_in.len() == m, "Decoded group shape mismatch");
                let mut outputs: Vec<Option<Vec<u8>>> = (0..m).map(|_| None).collect();
                let mut queue: VecDeque<usize> = group
                    .frames
                    .iter()
                    .enumerate()
                    .filter(|(_, fp)| !fp.rects.is_empty())
                    .map(|(li, _)| li)
                    .collect();
                let mut next_slot = 0usize;
                let mut in_flight = 0usize;
                while !queue.is_empty() || in_flight > 0 {
                    if let Some(li) = queue.front().copied() {
                        let slot = next_slot;
                        if engine.is_pending(slot) {
                            let t = Instant::now();
                            engine.wait(slot)?;
                            total.gpu_wait += t.elapsed();
                            let oi = slot_owner[slot].take().context("Lost in-flight frame")?;
                            let t = Instant::now();
                            outputs[oi] = Some(engine.output(slot).to_vec());
                            total.archive_copy += t.elapsed();
                            in_flight -= 1;
                        }
                        queue.pop_front();
                        let fp = &group.frames[li];
                        let other_busy = engine.is_pending(slot ^ 1);
                        let prep_start = Instant::now();
                        let t = Instant::now();
                        engine.upload(slot, &frames_in[li], &fp.rects)?;
                        total.upload += t.elapsed();
                        let t = Instant::now();
                        engine.submit(slot, &fp.rects)?;
                        total.submit += t.elapsed();
                        if other_busy {
                            total.overlap_jobs += 1;
                            total.overlap_prep += prep_start.elapsed();
                        }
                        slot_owner[slot] = Some(li);
                        in_flight += 1;
                        total.submitted_frames += 1;
                        next_slot ^= 1;
                    } else {
                        for slot in 0..2 {
                            if engine.is_pending(slot) {
                                let t = Instant::now();
                                engine.wait(slot)?;
                                total.gpu_wait += t.elapsed();
                                let oi = slot_owner[slot].take().context("Lost in-flight frame")?;
                                let t = Instant::now();
                                outputs[oi] = Some(engine.output(slot).to_vec());
                                total.archive_copy += t.elapsed();
                                in_flight -= 1;
                            }
                        }
                    }
                }
                drop(frames_in);
                let t = Instant::now();
                let sent = out_tx.send(Ok(CompletedGroup { group_idx: gi, outputs }));
                total.output_backpressure += t.elapsed();
                if sent.is_err() {
                    orchestration_error = Some(anyhow::anyhow!("STSR writer stopped early"));
                    break;
                }
                received_groups += 1;
                delivered_frames += m;
            }
            drop(out_tx);
            drop(input_rx);
            let decode_handle_res = decode_handle.join();
            let write_handle_res = write_handle.join();
            let decode_secs = decode_handle_res
                .map_err(|_| anyhow::anyhow!("STSR decode thread panicked"))??;
            let (assemble_secs, warp_secs, write_secs) = write_handle_res
                .map_err(|_| anyhow::anyhow!("STSR writer thread panicked"))??;
            if let Some(e) = orchestration_error {
                return Err(e);
            }
            ensure!(received_groups == plan.groups.len(), "STSR did not process every group");
            ensure!(delivered_frames == plan.frames, "STSR output frame count mismatch");
            Ok((decode_secs, (assemble_secs, warp_secs, write_secs), total))
        })?;
    total.decode = decode_secs;
    total.assemble = assemble_secs;
    total.warp = warp_secs;
    total.write = write_secs;
    let processing = process_start.elapsed();
    let elapsed = start_instant.elapsed();
    let e2e_fps = frames as f64 / elapsed.as_secs_f64();
    let stage2_fps = frames as f64 / processing.as_secs_f64();
    let reuse_pct = 100.0 * plan.reuse_pixels as f64 / plan.total_pixels.max(1) as f64;
    let physical_pct = 100.0 * plan.physical_patch_pixels as f64 / plan.full_frame_pixels.max(1) as f64;
    let pre = total.preprocess.as_secs_f64();
    let init = total.engine_init.as_secs_f64();
    let dec = total.decode.as_secs_f64();
    let up = total.upload.as_secs_f64();
    let sub = total.submit.as_secs_f64();
    let gw = total.gpu_wait.as_secs_f64();
    let arc = total.archive_copy.as_secs_f64();
    let asm = total.assemble.as_secs_f64();
    let wrp = total.warp.as_secs_f64();
    let wr = total.write.as_secs_f64();
    let iw = total.input_wait.as_secs_f64();
    let bp = total.output_backpressure.as_secs_f64();
    let oj = total.overlap_jobs;
    let op = total.overlap_prep.as_secs_f64();
    let rects = plan.compute_rects;
    let comp_frames = plan.compute_frames;
    let warp_frames = plan.warp_frames;
    let anchors = plan.anchor_frames;
    eprintln!(
        "STSR summary: frames={frames} reuse_hit={reuse_pct:.3}% compute_frames={comp_frames} warp_frames={warp_frames} anchors={anchors} e2e={elapsed_s:.3}s ({e2e_fps:.3} fps) process={process_s:.3}s ({stage2_fps:.3} fps) preprocess={pre:.3}s engine_init={init:.3}s decode={dec:.3}s upload={up:.3}s submit={sub:.3}s gpu_wait={gw:.3}s archive_copy={arc:.3}s assemble={asm:.3}s warp={wrp:.3}s write={wr:.3}s input_wait={iw:.3}s output_backpressure={bp:.3}s overlap_jobs={oj} overlap_prep={op:.3}s rects={rects} physical_work={physical_pct:.3}%",
        elapsed_s = elapsed.as_secs_f64(),
        process_s = processing.as_secs_f64(),
    );
    if let Some(path) = &opt.stsr_report {
        let report = serde_json::json!({
            "input": plan.input,
            "input_sha256": plan.input_sha256,
            "model_sha256": plan.model_sha256,
            "frames": frames,
            "width": width,
            "height": height,
            "output_bytes": if opt.discard { 0 } else { frames as u64 * output_size as u64 },
            "block": plan.block,
            "threshold": plan.threshold,
            "motion_radius": plan.motion_radius,
            "warp_interval": plan.warp_interval,
            "cuts": plan.cuts,
            "keyframes": plan.keyframes,
            "groups": plan.groups.len(),
            "shots": plan.shots,
            "total_pixels": plan.total_pixels,
            "reuse_pixels": plan.reuse_pixels,
            "compute_pixels": plan.compute_pixels,
            "reuse_hit_rate": plan.reuse_pixels as f64 / plan.total_pixels.max(1) as f64,
            "compute_frames": plan.compute_frames,
            "full_reuse_frames": plan.full_reuse_frames,
            "warp_frames": plan.warp_frames,
            "anchor_frames": plan.anchor_frames,
            "compute_rects": plan.compute_rects,
            "physical_patch_pixels": plan.physical_patch_pixels,
            "full_frame_pixels": plan.full_frame_pixels,
            "physical_work_fraction": plan.physical_patch_pixels as f64 / plan.full_frame_pixels.max(1) as f64,
            "preprocess_secs": pre,
            "engine_init_secs": init,
            "processing_secs": processing.as_secs_f64(),
            "end_to_end_secs": elapsed.as_secs_f64(),
            "end_to_end_fps": e2e_fps,
            "stage2_fps": stage2_fps,
            "decode_thread_secs": dec,
            "upload_secs": up,
            "record_submit_secs": sub,
            "gpu_wait_secs": gw,
            "frame_archive_copy_secs": arc,
            "assembler_copy_secs": asm,
            "affine_warp_secs": wrp,
            "writer_secs": wr,
            "input_channel_wait_secs": iw,
            "output_backpressure_secs": bp,
            "overlap_jobs": oj,
            "overlap_cpu_prep_secs": op,
            "submitted_frames": total.submitted_frames,
            "engine_submitted_rects": engine.submitted_rects()
        });
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_luma_append_matches_scalar_with_unaligned_tail() {
        let src: Vec<u16> = (0..=u16::MAX).chain([64, 940, 511]).collect();
        let mut actual = vec![17];
        append_luma10(&mut actual, &src);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut avx2 = vec![17];
            unsafe { append_luma_avx2(&mut avx2, &src) };
            assert_eq!(avx2, actual);
        }
        assert_eq!(actual[0], 17);
        assert!(actual[1..].iter().copied().eq(src.into_iter().map(expand_luma10)));
    }

    #[test]
    fn fixed_point_luma_expansion_is_exact() {
        for c in 0..=1023u16 {
            let expected = (((c as i32 - 64) * 1023 + 438) / 876).clamp(0, 1023) as u16;
            assert_eq!(expand_luma10(c), expected, "code {c}");
        }
    }

    #[test]
    fn motion_ties_keep_first_legal_vector_and_signed_dc() {
        let a = vec![100u16; 48 * 48];
        let b = vec![104u16; 48 * 48];
        let ca = vec![100u16; 12 * 12];
        let cb = vec![104u16; 12 * 12];
        for (origin, expected) in [(0, 0), (16, -9)] {
            let (x, y, _, residual) = best_motion(&a, &b, &ca, &cb, 48, 48, 12, 12,
                origin, origin, origin + 16, origin + 16, 9).unwrap();
            assert_eq!((x, y, residual), (expected, expected, -1024));
        }
    }

    #[test]
    fn sparse_update_preserves_overlapping_motion_and_clean_islands() {
        let (w, h) = (16, 4);
        let original: Vec<u16> = (0..12 * w * h / 2).map(|i| (i as u16) << 6).collect();
        let mut prev = bytemuck::cast_slice(&original).to_vec();
        let mut patch = vec![0; prev.len()];
        let mut expected = patch.clone();
        let tile = |x, dx, dc| ReuseTile {
            x, y: 0, w: 4, h: 4, dx, dy: 0, dc, gain: 256, reference: None,
        };
        let fp = FramePlan {
            index: 1, rects: vec![RectPlan { x: 6, y: 0, w: 10, h: 4 }],
            tiles: vec![tile(0, 4, 1), tile(4, -4, -2), tile(8, 0, 0)],
            warp: None, compute_pixels: 16, reuse_pixels: 48,
        };
        apply_tiles_p010(&mut expected, &prev, &merge_tile_copies(&fp.tiles), &fp.tiles, w, h);
        update_causal_p010(&mut prev, &mut patch, &fp, w, h);
        assert_eq!(prev, expected);
    }

    #[test]
    fn sampled_cuts_reject_flashes_and_preserve_scene_boundaries() {
        let levels = [64, 800, 64, 64, 800, 800];
        let mut luma = vec![0; levels.len() * 32 * 20];
        for (frame, level) in luma.chunks_exact_mut(32 * 20).zip(levels) {
            for y in (0..20).step_by(4) {
                for x in (0..32).step_by(4) {
                    frame[y * 32 + x] = level;
                }
            }
        }
        let (coarse, w, h) = make_coarse_sampled(&luma, levels.len(), 32, 20);
        assert_eq!(detect_cuts_coarse(&coarse, levels.len(), w, h), [0, 4, 6]);
        assert_eq!(detect_cuts_coarse(&[0, 96, 193], 3, 1, 1), [0, 2, 3]);
    }

    #[test]
    fn inter_tracks_refreshes_across_parity_and_cuts() {
        let mut refs = [Vec::new(), Vec::new()];
        let mut a = vec![12000; 64 * 32 * 3];
        let b = vec![32000; a.len()];
        let mut step = |i, f: &[u16]| inter_frame(&mut refs, i, f, 64, 32, 16, 10000.0);
        assert_eq!(step(0, &a).compute_pixels, 2048);
        assert_eq!(step(1, &b).compute_pixels, 2048);
        // Repeated small changes must eventually exceed the stored anchor.
        a.fill(12100);
        assert!(step(2, &a).rects.is_empty());
        assert!(step(3, &b).rects.is_empty());
        a.fill(12200);
        assert_eq!(step(4, &a).compute_pixels, 2048);
        let held = step(5, &a);
        assert!(held.rects.is_empty() && !held.tiles.is_empty());
        assert!(held.tiles.iter().all(|tile| tile.reference.is_none()));
        assert!(step(6, &a).tiles.is_empty());
        assert!(step(7, &[]).tiles[0].reference.is_none());
        assert_eq!(step(8, &a).compute_pixels, 2048);
        assert_eq!(step(9, &a).compute_pixels, 2048);
        a[2048..].fill(60000);
        assert_eq!(step(10, &a).compute_pixels, 2048);
    }

    #[test]
    fn integer_zoom_gate_requires_exact_half_scale_integer_shift() {
        let mut w = Affine { a11: 0.5, a12: 0.0, tx: 3.0, a21: 0.0, a22: 0.5, ty: -2.0 };
        let mut spec = w.to_spec(7);
        assert_eq!(integer_zoom_factor(&spec, 1920, 1080), Some(2));
        w.tx = 3.25;
        spec = w.to_spec(7);
        assert_eq!(integer_zoom_factor(&spec, 1920, 1080), None);
        w.tx = 3.0;
        w.a12 = 0.02;
        w.a21 = -0.02;
        spec = w.to_spec(7);
        assert_eq!(integer_zoom_factor(&spec, 1920, 1080), None);
    }

    #[test]
    fn planar_shader_packer_boxes_chroma_and_keeps_luma_codes() {
        let (w, h) = (4usize, 2usize);
        let n = w * h;
        let mut p = vec![0u16; 3 * n];
        for i in 0..n {
            p[i] = i as u16;
            p[n + i] = 100 + i as u16;
            p[2 * n + i] = 200 + i as u16;
        }
        let bytes = pack_planar10_p010(&p, w, h).unwrap();
        assert_eq!(bytes.len(), 3 * w * h);
        let words = bytemuck::cast_slice::<u8, u16>(&bytes);
        for i in 0..n {
            assert_eq!(words[i], (i as u16) << 6);
        }
        // First 2x2 chroma box: U=(100+101+104+105+2)/4=103,
        // V=(200+201+204+205+2)/4=203. P010 word is (U<<6)|(V<<22).
        let chroma = u32::from_le_bytes(bytes[n * 2..n * 2 + 4].try_into().unwrap());
        assert_eq!(chroma, ((103u32 << 6) | (203u32 << 22)));
    }

    #[test]
    fn integer_zoom_cpu_replicates_anchor_output_pixels_and_chroma_words() {
        let (w, h) = (8usize, 4usize);
        let (lw, lh) = (w * 2, h * 2);
        let mut anchor = vec![0u8; w * h * 12];
        for y in 0..lh {
            for x in 0..lw {
                let v = ((x * 17 + y * 31) % 1024) as u16;
                unsafe {
                    anchor.as_mut_ptr().add((y * lw + x) * 2).cast::<u16>().write_unaligned(v << 6);
                }
            }
        }
        let cbase = 2 * w * h;
        for y in 0..h {
            for x in 0..w {
                let word = 0x0123_4567u32 ^ ((x as u32) << 12) ^ ((y as u32) << 20);
                unsafe { write_u32(anchor.as_mut_ptr(), cbase + y * w + x, word) };
            }
        }
        let mut dst = vec![0u8; w * h * 12];
        let spec = Affine { a11: 0.5, a12: 0.0, tx: 0.0, a21: 0.0, a22: 0.5, ty: 0.0 }.to_spec(0);
        warp_anchor_integer2(&anchor, &spec, &mut dst, w, h);
        for y in 0..lh {
            let sy = y / 2 + h / 2;
            for xp in 0..w {
                let sx = xp + w / 2;
                let expected = unsafe {
                    let v = (read_u16(anchor.as_ptr(), sy * lw + sx) >> 6) as u32;
                    let q = v << 6;
                    q | (q << 16)
                };
                assert_eq!(unsafe { read_u32(dst.as_ptr(), y * w + xp) }, expected);
            }
        }
        for y in 0..h {
            let sy = y / 2 + h / 4;
            for x in 0..w {
                let sx = x / 2 + w / 4;
                assert_eq!(
                    unsafe { read_u32(dst.as_ptr(), cbase + y * w + x) },
                    unsafe { read_u32(anchor.as_ptr(), cbase + sy * w + sx) }
                );
            }
        }
    }

    #[test]
    fn cross_reference_builds_future_dag_through_non_root_frames() {
        let (w, h) = (8usize, 8usize);
        let pixels = w * h;
        let mut luma = vec![0u16; pixels * 4];
        let mut fill = |frame: usize, seed: u16| {
            for (i, v) in luma[frame * pixels..(frame + 1) * pixels].iter_mut().enumerate() {
                *v = (seed + i as u16 * 7) % 1024;
            }
        };
        for frame in 0..4 {
            fill(frame, 200);
        }
        let coarse = vec![0u16; 4 * 2 * 2];
        let (plans, refs) =
            plan_future_cross_shot(Geometry::default(), &luma, &coarse, w, h, 2, 2, 4, 18.0, 4, 0, 4, 0);
        assert_eq!(refs, 3);
        assert_eq!(plans[3].tiles.len(), 0);
        assert_eq!(plans[3].compute_pixels, pixels as u64);
        for i in 0..3 {
            assert_eq!(plans[i].compute_pixels, 0);
            assert!(!plans[i].tiles.is_empty());
            assert!(plans[i].tiles.iter().all(|t| t.reference == Some(i + 1)));
        }
        // Frame 2 references the root frame 3 and is itself referenced by 1.
        assert_eq!(plans[2].tiles[0].reference, Some(3));
        assert_eq!(plans[1].tiles[0].reference, Some(2));
    }

    #[test]
    fn similarity_metrics_decompose_rotation_scale_and_stretch() {
        let mut w: WarpSpec = Affine::default().to_spec(0);
        w.a11 = 1.01;
        w.a12 = -0.03;
        w.a21 = 0.03;
        w.a22 = 1.01;
        let (scale, angle, anis) = similarity_metrics(&w);
        assert!((scale - (1.01f32 * 1.01 + 0.03 * 0.03).sqrt()).abs() < 1e-5);
        assert!((angle + 0.03f32.atan2(1.01)).abs() < 1e-5);
        assert!(anis < 1e-5);

        w.a11 = 1.2;
        w.a12 = 0.0;
        w.a21 = 0.0;
        w.a22 = 1.0;
        let (scale, angle, anis) = similarity_metrics(&w);
        assert!((scale - 1.2f32.sqrt()).abs() < 1e-5);
        assert!(angle.abs() < 1e-5);
        assert!((anis - 1.0 / 6.0).abs() < 1e-5);

        w.a11 = 0.0;
        w.a12 = 1.0;
        w.a21 = -1.0;
        w.a22 = 0.0;
        let (scale, angle, anis) = similarity_metrics(&w);
        assert!((scale - 1.0).abs() < 1e-5);
        assert!((angle - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!(anis < 1e-5);
    }

    #[test]
    fn shift_copy_maps_luma_and_chroma() {
        let w = 8usize;
        let h = 8usize;
        let size = w * h * 12;
        let src: Vec<u8> = (0..size).map(|i| (i * 31 + 7) as u8).collect();
        let mut dst = vec![0u8; size];
        p010_block_copy_shift(&mut dst, &src, 2, 2, 6, 6, 1, -1, w, h);
        let row = w * 4;
        let luma = w * 2 * (h * 2) * 2;
        for y in 0..4 {
            for oy in [0usize, 1] {
                let doff = (4 + 2 * y + oy) * row + 8;
                let soff = (2 + 2 * y + oy) * row + 12;
                assert_eq!(&dst[doff..doff + 16], &src[soff..soff + 16]);
            }
            let doff = luma + (2 + y) * row + 8;
            let soff = luma + (1 + y) * row + 12;
            assert_eq!(&dst[doff..doff + 16], &src[soff..soff + 16]);
        }
    }

    #[test]
    fn default_affine_is_identity() {
        let a = Affine::default();
        assert_eq!(a.a11, 1.0);
        assert_eq!(a.a22, 1.0);
        assert_eq!(a.tx, 0.0);
    }

    #[test]
    fn shot_classifier_finds_the_drifting_band() {
        let v = vec![40.2f32; 10];
        assert!(shot_is_drift(&v).3);
        let h = vec![50.0f32; 10];
        assert!(!shot_is_drift(&h).3);
        let mut m = vec![41.0f32; 10];
        m[0] = 20.0;
        assert!(!shot_is_drift(&m).3);
    }

    #[test]
    fn dc_row_simd_matches_scalar_for_all_tails() {
        for &len in &[1usize, 7, 16, 17, 31, 32, 33, 128] {
            for &dc in &[-219i32, -64, -1, 0, 1, 64, 219] {
                let mut a: Vec<u16> = (0..len)
                    .map(|i| (((i * 37 + 11) % 1024) as u16) << 6)
                    .collect();
                let mut b = a.clone();
                apply_dc_row(&mut a, dc << 6);
                for v in b.iter_mut() {
                    *v = (*v as i32 + (dc << 6)).clamp(0, 65472) as u16;
                }
                assert_eq!(a, b, "len={len} dc={dc}");
            }
        }
    }

    #[test]
    fn dynamic_hybrid_picks_largest_savings_until_budget_fits() {
        let costs = [500.0, 20.0, 480.0, 10.0, 400.0];
        let eligible = [true, true, true, true, true];
        // Total 1410 ms; MoeSR cost 200 ms. Savings: 300, 280, 200.
        // Budget 900 needs the first two picks -> 830 ms.
        let picked = greedy_hybrid_pick(&costs, &eligible, 200.0, 900.0);
        assert_eq!(picked, vec![0, 2]);
        // Budget 800 needs one more -> 630 ms.
        let picked = greedy_hybrid_pick(&costs, &eligible, 200.0, 800.0);
        assert_eq!(picked, vec![0, 2, 4]);
        // Cheap frames whose real cost is below MoeSR are never selected.
        assert!(greedy_hybrid_pick(&[50.0, 120.0], &[true, true], 200.0, 1.0).is_empty());
        // Ineligible heavy frames are skipped.
        assert!(greedy_hybrid_pick(&[500.0], &[false], 200.0, 1.0).is_empty());
    }
}
