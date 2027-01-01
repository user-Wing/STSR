//! ONNX 整图执行及动态 RIFE 的兼容后端。所有帧为平面 RGB 浮点。
#[path = "../graphs/animesr.rs"]
mod animesr;
#[path = "../graphs/onnx.rs"]
mod onnx;
pub use animesr::AnimeSr;

use anyhow::{Context, Result, bail, ensure};
use crate::vulkan::graph::FramePolicy;
use half::f16;
use ort::{
    ep,
    session::Session,
    value::{Tensor, TensorRef},
};
use prost::Message;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub struct HdrNet {
    session: Session,
    size: [usize; 2],
    padded: [usize; 2],
}

fn hdr_size(w: usize, h: usize) -> [usize; 2] {
    [w, h].map(|n| n.max(72).next_multiple_of(8))
}

// HDRTVNet++ 使用三个二倍下采样层。只扩展右侧和底部，不移动原画面。
fn extend_rgb(rgb: &[f32], [w, h]: [usize; 2], [pw, ph]: [usize; 2]) -> Vec<f32> {
    let mut result = Vec::with_capacity(3 * pw * ph);
    for plane in rgb.chunks_exact(w * h) {
        for row in plane.chunks_exact(w) {
            result.extend_from_slice(row);
            result.resize(result.len() + pw - w, row[w - 1]);
        }
        for _ in h..ph {
            result.extend_from_within(result.len() - pw..);
        }
    }
    result
}

fn crop_rgb(rgb: &[f32], [w, h]: [usize; 2], [pw, ph]: [usize; 2]) -> Vec<f32> {
    let mut result = Vec::with_capacity(3 * w * h);
    for plane in rgb.chunks_exact(pw * ph) {
        for row in plane.chunks_exact(pw).take(h) {
            result.extend_from_slice(&row[..w]);
        }
    }
    result
}

impl HdrNet {
    pub fn open(path: &Path, w: usize, h: usize) -> Result<Self> {
        init_runtime()?;
        let [pw, ph] = hdr_size(w, h);
        let cpu = cpu_requested()?;
        let session = (|| -> ort::Result<Session> {
            let mut builder = Session::builder()?
                .with_parallel_execution(false)?
                .with_memory_pattern(false)?
                .with_intra_threads(3)?
                .with_dimension_override("width", pw as i64)?
                .with_dimension_override("height", ph as i64)?;
            if !cpu {
                builder = builder.with_execution_providers([
                    ep::DirectML::default().build().error_on_failure()
                ])?;
            }
            builder.commit_from_file(path)
        })()?;
        Ok(Self {
            session,
            size: [w, h],
            padded: [pw, ph],
        })
    }

    pub fn run(&mut self, rgb: &[f32]) -> Result<Vec<f32>> {
        let [pw, ph] = self.padded;
        let dims = [1, 3, ph, pw];
        let padded = (self.size != self.padded).then(|| extend_rgb(rgb, self.size, self.padded));
        let input = TensorRef::from_array_view((dims, padded.as_deref().unwrap_or(rgb)))?;
        let output = self.session.run(ort::inputs![input])?;
        let (shape, pixels) = output[0].try_extract_tensor::<f32>()?;
        ensure!(shape.iter().copied().eq(dims.map(|n| n as i64))
            && pixels.iter().all(|x| x.is_finite()), "Invalid HDRTVNet++ output");
        Ok(if padded.is_some() {
            crop_rgb(pixels, self.size, self.padded)
        } else {
            pixels.to_vec()
        })
    }
}

#[test]
fn hdr_padding_preserves_plane_boundaries_and_position() {
    assert_eq!(hdr_size(1920, 1080), [1920, 1080]);
    assert_eq!(hdr_size(1919, 1082), [1920, 1088]);
    assert_eq!(hdr_size(32, 1), [72, 72]);
    let input: Vec<_> = (0..12).map(|n| n as f32).collect();
    let padded = extend_rgb(&input, [2, 2], [3, 3]);
    assert_eq!(&padded[9..18], &[4., 5., 5., 6., 7., 7., 6., 7., 7.]);
    assert_eq!(crop_rgb(&padded, [2, 2], [3, 3]), input);
}

enum Engine {
    Ort(Session),
    Native(Box<crate::vulkan::Compute>),
}

pub struct Graph {
    engine: Engine,
    policy: FramePolicy,
    width: usize,
    height: usize,
    patch: [usize; 2],
    alignment: usize,
    scale: usize,
    temporal: bool,
    half: bool,
}

// 旧版 AniScale2 DITN 图使用了未训练的 temperature，不能自动回退。
const ANISCALE_DITN: &str = "783d332ee5049c5a60fedd6f20573838751cca9d3476b9de55a061a7358b145a";

pub fn sr_cache_path(pack: &Path) -> PathBuf {
    if pack.file_stem().is_some_and(|stem| stem == ANISCALE_DITN) {
        pack.with_extension("ditn-v2.onnx")
    } else {
        pack.with_extension("onnx")
    }
}

fn graph_path(model: &Path, temporal: bool) -> Result<PathBuf> {
    match model
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "onnx" => Ok(model.into()),
        "pkl" if temporal => cached_graph(model, "rife"),
        _ => bail!("Expected .onnx or a converted RIFE .pkl"),
    }
}

fn cached_graph(model: &Path, kind: &str) -> Result<PathBuf> {
    let cache = match env::var_os("FUI_GRAPH_CACHE").filter(|p| !p.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => crate::cache_dir("graphs")?,
    };
    let digest = Sha256::digest(fs::read(model)?);
    let path = cache.join(format!("{kind}-v1-{digest:x}.onnx"));
    ensure!(
        path.is_file(),
        "Missing {kind} cache. Run python graphs/export_{kind}.py \"{}\"",
        model.display()
    );
    Ok(path)
}

fn cpu_requested() -> Result<bool> {
    match env::var("FUI_GRAPH_DEVICE").as_deref() {
        Ok("cpu") => Ok(true),
        Ok("dml") | Err(_) => Ok(false),
        _ => bail!("FUI_GRAPH_DEVICE must be dml or cpu"),
    }
}

fn compile(path: &Path, symbols: &[(String, i64)], cpu: bool) -> ort::Result<Session> {
    compile_on(path, symbols, cpu, None)
}
fn compile_on(
    path: &Path,
    symbols: &[(String, i64)],
    cpu: bool,
    device: Option<i32>,
) -> ort::Result<Session> {
    let mut builder = Session::builder()?
        .with_parallel_execution(false)?
        .with_memory_pattern(false)?
        .with_intra_threads(3)?;
    for (symbol, size) in symbols {
        builder = builder.with_dimension_override(symbol, *size)?;
    }
    if !cpu {
        let mut ep = ep::DirectML::default();
        if let Some(id) = device {
            ep = ep.with_device_id(id);
        }
        builder = builder
            .with_execution_providers([ep.build().error_on_failure()])?
            .with_disable_cpu_fallback()?;
    }
    builder.commit_from_file(path)
}

fn init_runtime() -> Result<()> {
    static RUNTIME: OnceLock<Result<()>> = OnceLock::new();
    let init = RUNTIME.get_or_init(|| {
        let exe = env::current_exe()?;
        let dll = env::var_os("ORT_DYLIB_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let path = exe.with_file_name("tools").join("onnx/onnxruntime.dll");
                if path.is_file() {
                    path
                } else {
                    exe.with_file_name("onnxruntime.dll")
                }
            });
        ort::init_from(&dll)
            .with_context(|| format!("Install ONNX Runtime 1.24+ at {}", dll.display()))?
            .commit();
        Ok(())
    });
    if let Err(cause) = init {
        bail!("{cause:#}");
    }
    Ok(())
}

impl Graph {
    pub fn open_sr(model: &Path, width: usize, height: usize, opt: &crate::Args) -> Result<Self> {
        if crate::ext(model) == "vksr" {
            let (gpu, patch, scale, alignment, policy) =
                crate::vulkan::graph::open(&fs::read(model)?, opt, [width, height])?;
            ensure!(
                opt.tile.is_none_or(|t| t == patch[0].max(patch[1])),
                "Vulkan SR pack has a fixed {}x{} window", patch[0], patch[1]
            );
            return Ok(Self {
                engine: Engine::Native(Box::new(gpu)),
                policy,
                width,
                height,
                patch,
                alignment,
                scale,
                temporal: false,
                half: false,
            });
        }
        let tile = opt.tile.unwrap_or(128);
        if opt.half()
            && !opt.plain
            && tile == 128
            && width > 96
            && height > 96
            && env::var_os("FUI_GRAPH_DEVICE").is_none()
            && matches!(fs::metadata(model)?.len(), 161449280 | 1656496)
        {
            match crate::vulkan::Compute::native_graph(&fs::read(model)?, opt.adapter) {
                Ok(Some((gpu, alignment))) => {
                    return Ok(Self {
                        engine: Engine::Native(Box::new(gpu)),
                        policy: FramePolicy::Window,
                        width,
                        height,
                        patch: [128, 128],
                        alignment,
                        scale: 2,
                        temporal: false,
                        half: true,
                    });
                }
                Ok(None) => (),
                Err(e) => eprintln!("Vulkan graph unavailable ({e}), using DirectML"),
            }
        }
        let depth = if opt.half() { opt.depth } else { 16 };
        Self::open(model, width, height, depth, tile, false)
    }

    pub fn open(
        model: &Path,
        width: usize,
        height: usize,
        depth: u8,
        tile: usize,
        temporal: bool,
    ) -> Result<Self> {
        Self::open_on(model, width, height, depth, tile, temporal, None)
    }

    #[cfg(windows)]
    pub fn rife_gpu(model: &Path, width: usize, height: usize, device: i32) -> Result<Session> {
        let g = Self::open_on(model, width, height, 16, 0, true, Some(device))?;
        let Engine::Ort(session) = g.engine else {
            unreachable!()
        };
        Ok(session)
    }

    fn open_on(
        model: &Path,
        width: usize,
        height: usize,
        depth: u8,
        tile: usize,
        temporal: bool,
        device: Option<i32>,
    ) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && matches!(depth, 10 | 12 | 16),
            "Invalid frame or bit depth"
        );
        let path = graph_path(model, temporal)?;
        let graph = onnx::Model::decode(
            fs::read(&path)
                .with_context(|| format!("Cannot read {}", path.display()))?
                .as_slice(),
        )?
        .graph;
        graph.validate(depth)?;
        ensure!(
            graph.inputs.len() == if temporal { 3 } else { 1 } && graph.outputs.len() == 1,
            "Expected RGB → RGB or RIFE (a, b, t) → RGB"
        );
        let first = &graph.inputs[0].ty.tensor;
        let half = first.dtype == 10;
        ensure!(
            matches!(first.dtype, 1 | 10)
                && graph.outputs[0].ty.tensor.dtype == first.dtype
                && !(temporal && half),
            "Requires matching float I/O and FP32 RIFE"
        );
        let dims = &first.shape.dims;
        ensure!(dims.len() == 4 && dims[1].size == 3, "Expected NCHW RGB");
        let alignment = if temporal { 64 } else { graph.alignment() };
        let extent = |declared: i64, size: usize| {
            if declared > 0 {
                declared as usize
            } else if temporal {
                size.next_multiple_of(64)
            } else {
                size.min(if tile == 0 { 128 } else { tile })
                    .next_multiple_of(alignment)
            }
        };
        let pw = extent(dims[3].size, width);
        let ph = extent(dims[2].size, height);
        if temporal {
            ensure!(
                pw == width.next_multiple_of(64) && ph == height.next_multiple_of(64),
                "RIFE shape mismatch: {pw}x{ph} for {width}x{height}"
            );
        }
        let mut symbols = Vec::new();
        for (i, v) in graph.inputs.iter().enumerate() {
            let tensor = &v.ty.tensor;
            ensure!(
                tensor.dtype == first.dtype && tensor.shape.dims.len() == 4,
                "Invalid ONNX input"
            );
            let target = [1, if i == 2 { 1 } else { 3 }, ph, pw];
            for (d, n) in tensor.shape.dims.iter().zip(target) {
                ensure!(
                    d.size <= 0 || d.size as usize == n,
                    "ONNX input shape mismatch"
                );
                if let Some((_, prior)) = symbols.iter().find(|(s, _)| s == &d.name) {
                    ensure!(*prior == n as i64, "Conflicting ONNX dimension {}", d.name);
                } else if !d.name.is_empty() {
                    symbols.push((d.name.clone(), n as i64));
                }
            }
        }
        let cpu = cpu_requested()?;
        init_runtime()?;
        let session = compile_on(&path, &symbols, cpu, device)?;
        let mut out = Self {
            engine: Engine::Ort(session),
            policy: FramePolicy::Window,
            width,
            height,
            patch: [pw, ph],
            alignment,
            scale: 1,
            temporal,
            half,
        };
        // 使用绑定尺寸后 ORT 推导出的真实形状。只有图仍含动态轴时才实际跑探针。
        if !temporal {
            let Engine::Ort(ref ort) = out.engine else {
                unreachable!()
            };
            let shape = match ort.outputs()[0].dtype().tensor_shape() {
                Some(d) if d.len() == 4 && d.iter().all(|&n| n > 0) => {
                    [d[0] as usize, d[1] as usize, d[2] as usize, d[3] as usize]
                }
                _ => out.forward(&vec![0.; pw * ph * 3], None, 0.)?.0,
            };
            out.scale = shape[3] / pw;
            ensure!(
                out.scale > 0 && shape == [1, 3, ph * out.scale, pw * out.scale],
                "Invalid scale from {shape:?}"
            );
        }
        eprintln!(
            "Graph {} {}x{} scale={}x {}",
            if cpu { "CPU" } else { "DirectML" },
            pw,
            ph,
            out.scale,
            if half { "FP16 I/O" } else { "FP32 I/O" }
        );
        Ok(out)
    }

    pub fn scale(&self) -> usize {
        self.scale
    }

    fn forward(
        &mut self,
        a: &[f32],
        b: Option<&[f32]>,
        time: f32,
    ) -> Result<([usize; 4], Vec<f32>)> {
        let [w, h] = self.patch;
        let shape = [1, 3, h, w];
        let session = match &mut self.engine {
            Engine::Ort(s) => s,
            Engine::Native(gpu) => {
                let values = gpu.run(a)?;
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "Invalid Vulkan graph output"
                );
                return Ok(([1, 3, h * self.scale, w * self.scale], values.to_vec()));
            }
        };
        let outputs = if let Some(b) = b {
            let a = TensorRef::from_array_view((shape, a))?;
            let b = TensorRef::from_array_view((shape, b))?;
            let t = Tensor::from_array(([1, 1, h, w], vec![time; w * h]))?;
            session.run(ort::inputs![a, b, t])?
        } else if self.half {
            let a = Tensor::from_array((
                shape,
                a.iter().copied().map(f16::from_f32).collect::<Vec<_>>(),
            ))?;
            session.run(ort::inputs![a])?
        } else {
            let a = TensorRef::from_array_view((shape, a))?;
            session.run(ort::inputs![a])?
        };
        let (dims, values) = if self.half {
            let (s, v) = outputs[0].try_extract_tensor::<f16>()?;
            (s, v.iter().map(|x| x.to_f32()).collect())
        } else {
            let (s, v) = outputs[0].try_extract_tensor::<f32>()?;
            (s, v.to_vec())
        };
        ensure!(
            dims.len() == 4 && dims[0] == 1 && dims[1] == 3 && values.iter().all(|v| v.is_finite()),
            "Invalid output tensor"
        );
        Ok(([1, 3, dims[2] as usize, dims[3] as usize], values))
    }

    #[cfg(windows)]
    pub(crate) fn encode(&mut self, opt: &crate::Args, src: &crate::video::Source) -> Result<u64> {
        let grid = self.windows();
        let Engine::Native(gpu) = &mut self.engine else {
            bail!("Direct NVENC requires a native Vulkan graph");
        };
        crate::vulkan::direct::spatial(gpu, opt, src, self.scale, grid, self.policy)
    }

    pub(crate) fn grid(&self) -> crate::stsr::tiles::Grid {
        // A change anywhere can affect every RealCUGAN window through its SE
        // means. Only whole frames can be reused independently in that case.
        if self.policy != FramePolicy::Window {
            return [self.width, self.height].map(|n| (n, vec![(0, 0, n)]));
        }
        self.windows()
    }

    fn windows(&self) -> crate::stsr::tiles::Grid {
        // 已核对的 SPAN 只有 21 层 3×3 空间卷积，另外的 1×1 不扩大感受野。
        let border = if matches!(self.engine, Engine::Native(_)) && self.half && self.alignment == 1 {
            21
        } else {
            32
        };
        let axis = |size, patch| (patch, tiles(size, patch, self.alignment, border));
        [axis(self.width, self.patch[0]), axis(self.height, self.patch[1])]
    }

    pub(crate) fn patch_rgb(&mut self, input: &[u16]) -> Result<Vec<f32>> {
        if self.policy != FramePolicy::Window {
            return self.run(&crate::video::to_rgb(input), None, 0.);
        }
        let (shape, up) = self.forward(&crate::video::to_rgb(input), None, 0.)?;
        let [w, h] = self.patch;
        ensure!(shape == [1, 3, h * self.scale, w * self.scale], "Unexpected output dimensions");
        Ok(up)
    }

    pub(crate) fn patch_yuv(&mut self, input: &[u16], output: &mut [u16], depth: u8) -> Result<()> {
        crate::video::quantize(&self.patch_rgb(input)?, output, depth)
    }

    pub fn run(&mut self, rgb: &[f32], other: Option<&[f32]>, t: f32) -> Result<Vec<f32>> {
        let (w, h) = (self.width, self.height);
        ensure!(
            rgb.len() == 3 * w * h && self.temporal == other.is_some(),
            "Invalid input frame count or size"
        );
        if let Some(b) = other {
            ensure!(
                b.len() == rgb.len() && (0.0..=1.0).contains(&t),
                "Invalid RIFE pair or time"
            );
        }
        let [pw, ph] = self.patch;
        let s = self.scale;
        let expected = [1, 3, ph * s, pw * s];
        if [w, h] == self.patch {
            let (shape, result) = self.forward(rgb, other, t)?;
            ensure!(shape == expected, "Unexpected output dimensions");
            return Ok(result);
        }
        let mut result = vec![0.; 3 * w * h * s * s];
        let grid = self.windows();
        let temporal = self.temporal;
        let policy = self.policy;
        let extract = |input: &[f32], x, y| extract_tile(input, [w, h], [pw, ph], [x, y], policy, temporal);
        let mut means = match &mut self.engine {
            Engine::Native(gpu) if self.policy == FramePolicy::Cugan => Some(
                crate::vulkan::graph::cugan_means(gpu, &grid, [w, h], |x, y| extract(rgb, x, y))?
            ),
            _ => None,
        };
        let [(_, xs), (_, ys)] = grid;
        for (y, top, end) in ys {
            for &(x, left, right) in &xs {
                if let (Some(stats), Engine::Native(gpu)) = (&mut means, &self.engine) {
                    stats.set_extent(gpu, w - x, h - y);
                }
                let a = extract(rgb, x, y);
                let b = other.map(|v| extract(v, x, y));
                let (shape, up) = self.forward(&a, b.as_deref(), t)?;
                ensure!(shape == expected, "Unexpected output dimensions");
                for c in 0..3 {
                    for j in top * s..end * s {
                        let dst = (c * h * s + j) * w * s + left * s;
                        let src = (c * ph * s + j - y * s) * pw * s + (left - x) * s;
                        let n = (right - left) * s;
                        result[dst..dst + n].copy_from_slice(&up[src..src + n]);
                    }
                }
            }
        }
        Ok(result)
    }
}

// 相邻块丢弃交叠区的外半段。最后一块贴近边缘并保持模型窗口对齐。
fn tiles(size: usize, patch: usize, alignment: usize, border: usize) -> Vec<(usize, usize, usize)> {
    if size <= patch {
        return vec![(0, 0, size)];
    }
    let alignment = alignment.min(patch);
    let last = (size - patch).next_multiple_of(alignment);
    let overlap = border.min(patch / 4);
    let step = ((patch - 2 * overlap) / alignment).max(1) * alignment;
    let mut pieces = Vec::new();
    let (mut start, mut left) = (0, 0);
    while start < last {
        let next = (start + step).min(last);
        let right = (start + patch + next) / 2;
        pieces.push((start, left, right));
        (start, left) = (next, right);
    }
    pieces.push((start, left, size));
    pieces
}

pub(crate) fn extract_tile(
    input: &[f32], [w, h]: [usize; 2], [pw, ph]: [usize; 2],
    [x, y]: [usize; 2], policy: FramePolicy, temporal: bool,
) -> Vec<f32> {
    let replicate = policy == FramePolicy::Replicate;
    let edge = |i: usize, n: usize| if replicate { i.min(n-1) } else { reflect(i,n) };
    let mut data = vec![0.; 3 * pw * ph];
    for c in 0..3 {
        for j in 0..ph {
            if temporal && y + j >= h {
                break;
            }
            let row = (c * h + edge(y + j, h)) * w;
            let dst = (c * ph + j) * pw;
            let n = pw.min(w - x);
            data[dst..dst + n].copy_from_slice(&input[row + x..row + x + n]);
            if !temporal {
                for i in n..pw {
                    data[dst + i] = input[row + edge(x + i, w)];
                }
            }
        }
    }
    data
}

pub(crate) fn reflect(idx: usize, size: usize) -> usize {
    if size == 1 {
        return 0;
    }
    let span = (size - 1) * 2;
    let r = idx % span;
    r.min(span - r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_aniscale_ditn_needs_a_new_graph() {
        let pack = PathBuf::from("weights").join(ANISCALE_DITN);
        assert_eq!(
            sr_cache_path(&pack.with_extension("compact")),
            pack.with_extension("ditn-v2.onnx")
        );
        let other = Path::new("weights/other.compact");
        assert_eq!(sr_cache_path(other), other.with_extension("onnx"));
    }

    #[test]
    #[ignore = "Requires FUI_MODELS in VideoEnhancer, converted AniScale2 DITN and ORT"]
    fn ditn_sdpa_reference() -> Result<()> {
        let models = PathBuf::from(env::var("FUI_MODELS")?);
        let path = models.join("PTH/AniScale2-DITN-i16-75K-2x.pth");
        let key = crate::compact::key(&path)?;
        ensure!(key.ends_with(ANISCALE_DITN), "Unexpected DITN checkpoint");
        let mut graph = Graph::open(&sr_cache_path(&key), 128, 128, 16, 128, false)?;
        let reference =
            std::process::Command::new(models.with_file_name("python/python/python.exe"))
                .args(["-B", "graphs/ditn_reference.py"])
                .arg(path)
                .output()?;
        ensure!(
            reference.status.success(),
            "SDPA reference failed: {}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let input: Vec<_> = [3, 5, 7]
            .into_iter()
            .flat_map(|c| (0..128 * 128).map(move |i| (i * c % 65536) as f32 / 65535.))
            .collect();
        let actual = graph.run(&input, None, 0.)?;
        assert_eq!(actual.len(), 3 * 256 * 256);
        assert_eq!(reference.stdout.len(), actual.len() * 4);
        let mse = actual
            .iter()
            .zip(reference.stdout.as_chunks::<4>().0)
            .map(|(&x, &y)| f64::from(x - f32::from_le_bytes(y)).powi(2))
            .sum::<f64>()
            / actual.len() as f64;
        eprintln!("AniScale2 DITN RGB PSNR = {:.4} dB", -10. * mse.log10());
        ensure!(mse <= 1e-6, "AniScale2 DITN PSNR below 60 dB");
        Ok(())
    }

    #[test]
    fn tiles_cover_once() {
        for size in [1, 31, 64, 97, 100, 128, 129, 255, 320, 1080, 1921] {
            for (patch, align) in [(16, 32), (64, 1), (128, 32), (240, 32)] {
                let mut end = 0;
                for (start, lo, hi) in tiles(size, patch, align, 32) {
                    assert_eq!(lo, end);
                    assert_eq!(start % align.min(patch), 0);
                    assert!(start <= lo && lo < hi && hi <= start + patch && hi <= size);
                    end = hi;
                }
                assert_eq!(end, size);
            }
        }
    }

    #[test]
    fn reflection_repeats() {
        assert_eq!(
            (0..8).map(|i| reflect(i, 3)).collect::<Vec<_>>(),
            [0, 1, 2, 1, 0, 1, 2, 1]
        );
        assert_eq!(reflect(40, 1), 0);
    }

    #[test]
    #[ignore = "Requires FUI_MODELS, AnimeSR cache and ORT"]
    fn animesr_reset() -> Result<()> {
        let model = PathBuf::from(env::var("FUI_MODELS")?).join("PTH/AnimeSR-V2-4x.pth");
        let (w, h) = (93, 61);
        let mut sr = AnimeSr::open(&model, w, h)?;
        let a = vec![0.2; w * h * 3];
        let b = vec![0.7; w * h * 3];
        let first = sr.run(&a, &a, &b)?;
        assert_eq!(first.len(), w * h * 3 * 16);
        sr.run(&a, &b, &b)?;
        sr.reset();
        let restart = sr.run(&a, &a, &b)?;
        let mse = first
            .iter()
            .zip(restart)
            .map(|(&x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            / first.len() as f64;
        ensure!(mse <= 1e-6, "AnimeSR reset PSNR is below 60 dB");
        Ok(())
    }

    #[test]
    #[ignore = "Requires FUI_MODELS, converted SPAN, ORT and Vulkan cooperative matrices"]
    fn span_mixed_precision() -> Result<()> {
        let dir = PathBuf::from(env::var("FUI_MODELS")?).join("PTH");
        for (file, enabled) in [
            ("AniSD-AC-G6i2b-SPAN-190K-2x.pth", true),
            ("AniSD-G6i1-SPAN-215K-2x.pth", true),
            ("ModernSpanimation-V2-2x.pth", true),
            ("AniSD-DC-SPAN-92500-2x.pth", false),
            ("Nomos8k-span-otf-4x-medium-NoUpdateParams.pth", false),
            ("Nomos8k-span-otf-4x-weak-NoUpdateParams.pth", false),
        ] {
            let path = crate::compact::key(&dir.join(file))?.with_extension("onnx");
            let native = crate::vulkan::Compute::native_graph(&fs::read(&path)?, 0)?;
            assert_eq!(native.is_some(), enabled, "{file}");
            let Some((mut gpu, _)) = native else { continue };
            let mut reference = Graph::open(&path, 128, 128, 16, 128, false)?;
            let frame: Vec<_> = (0_u32..128 * 128 * 3)
                .map(|i| (i.wrapping_mul(2654435761) >> 16) as f32 / 65535.)
                .collect();
            let expected = reference.run(&frame, None, 0.)?;
            let actual = gpu.run(&frame)?;
            assert_eq!(actual.len(), expected.len());
            let mse = actual
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / actual.len() as f64;
            eprintln!("{file} RGB PSNR = {:.3} dB", -10. * mse.log10());
            ensure!(mse <= 1e-6, "SPAN PSNR below 60 dB");
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires FUI_MODELS, ORT and Vulkan cooperative matrices"]
    fn realhatgan_fp32_reference() -> Result<()> {
        let model = PathBuf::from(env::var("FUI_MODELS")?)
            .join("ONNX/RealHatGAN-JP-Illustration-2x-fix1.onnx");
        let (mut gpu, _) = crate::vulkan::Compute::native_graph(&fs::read(&model)?, 0)?
            .context("Unexpected HAT model")?;
        let mut reference = Graph::open(&model, 128, 128, 16, 128, false)?;
        for seed in [0, 1] {
            let frame: Vec<_> = (0_u32..128 * 128 * 3)
                .map(|i| {
                    if seed == 0 {
                        (i % 128) as f32 / 127.
                    } else {
                        (i.wrapping_mul(2654435761) >> 16) as f32 / 65535.
                    }
                })
                .collect();
            let expected = reference.run(&frame, None, 0.)?;
            let actual = gpu.run(&frame)?;
            assert_eq!(actual.len(), expected.len());
            let mse = actual
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / actual.len() as f64;
            eprintln!(
                "RealHatGAN sample {seed} RGB PSNR = {:.3} dB",
                -10. * mse.log10()
            );
            ensure!(mse <= 1e-6, "RealHatGAN PSNR below 60 dB");
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires FUI_MODELS, RIFE cache and ORT"]
    fn rife_then_sr() -> Result<()> {
        let models = PathBuf::from(env::var("FUI_MODELS")?);
        let rife = models.join("Frame-Interpolation/RIFE/rife4.26.pkl");
        let sr = models.join("ONNX/AniSD-AC-G6i2a-Compact-72500-fp32-2x.onnx");
        let (w, h) = (191, 109);
        let mut pair = Graph::open(&rife, w, h, 16, 128, true)?;
        let mut enhance = Graph::open(&sr, w, h, 16, 128, false)?;
        let input: Vec<_> = (0..w * h * 3)
            .map(|i| (i % 65536) as f32 / 65535.)
            .collect();
        let second: Vec<_> = input.iter().map(|x| 1. - x).collect();
        let mid = pair.run(&input, Some(&second), 0.5)?;
        let up = enhance.run(&mid, None, 0.)?;
        assert_eq!(enhance.scale(), 2);
        assert_eq!(up.len(), w * h * 3 * 4);
        let mut full = Graph::open(&sr, w, h, 16, 256, false)?;
        let reference = full.run(&mid, None, 0.)?;
        let mse = up
            .iter()
            .zip(reference)
            .map(|(&a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / up.len() as f64;
        eprintln!("Tiled Compact vs full PSNR = {} dB", -10. * mse.log10());
        ensure!(mse <= 1e-6, "Tiled PSNR is below 60 dB");
        Ok(())
    }

    #[test]
    #[ignore = "Requires RIFE_MODEL, RIFE cache and ORT"]
    fn rife_tile_bench() -> Result<()> {
        use std::time::Instant;
        let model = PathBuf::from(env::var("RIFE_MODEL")?);
        let sizes = [
            (1920, 1088),
            (1280, 720),
            (1024, 576),
            (768, 384),
            (512, 512),
            (512, 320),
            (448, 320),
            (384, 256),
            (320, 192),
            (256, 192),
            (192, 128),
            (128, 64),
        ];
        for (w, h) in sizes {
            let mut g = Graph::open(&model, w, h, 16, 0, true)?;
            let n = w * h * 3;
            let a: Vec<f32> = (0..n).map(|i| ((i * 37 % 1000) as f32) / 1000.).collect();
            let b: Vec<f32> = a.iter().map(|x| 1. - x).collect();
            let _ = g.run(&a, Some(&b), 0.5)?;
            let iters = 5;
            let t = Instant::now();
            for _ in 0..iters {
                let out = g.run(&a, Some(&b), 0.5)?;
                std::hint::black_box(&out);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            eprintln!(
                "RIFE_TILE {w}x{h} {ms:.2} ms {:.2} MP/s",
                (w * h) as f64 / 1e6 / (ms / 1000.0)
            );
        }
        Ok(())
    }
}
