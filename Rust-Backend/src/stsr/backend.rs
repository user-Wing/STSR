//! Single-frame 2x SR. A region is in input coordinates; results are 10-bit P010.
//! Scene boundaries, time, motion and reference ownership stay in the planner.
use crate::{
    Args,
    compact::{self, Weights},
    video::Source,
    vulkan::{
        span::Span,
        texture::{TextureModel, TextureEngine},
    },
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fs;

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub halo: u32,
    pub alignment: u32,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            halo: 19,
            alignment: 16,
        }
    }
}

impl Geometry {
    pub fn dims(self, r: &Region, w: u32, h: u32) -> (u32, u32) {
        let x = r.x.saturating_sub(self.halo);
        let y = r.y.saturating_sub(self.halo);
        let right = (r.x + r.w + self.halo).min(w);
        let bottom = (r.y + r.h + self.halo).min(h);
        ((right - x).next_multiple_of(self.alignment), bottom - y)
    }
}

pub(crate) trait Engine {
    fn upload(&mut self, slot: usize, yuv: &[u16], rects: &[Region]) -> Result<()>;
    fn submit(&mut self, slot: usize, rects: &[Region]) -> Result<()>;
    fn is_pending(&self, slot: usize) -> bool;
    fn wait(&mut self, slot: usize) -> Result<()>;
    fn output(&self, slot: usize) -> &[u8];
    fn submitted_rects(&self) -> u64;
    fn uploaded_bytes(&self) -> u64 { 0 }
    fn matrix_pixels(&self) -> u64 { 0 }
    fn submitted_pixels(&self) -> u64 { 0 }
}

pub(crate) enum Model {
    Compact(Weights),
    Span(Span),
    Graph,
}

impl Model {
    pub fn load(opt: &Args, src: &Source) -> Result<Self> {
        let path = opt.model.as_ref().context("STSR needs --model")?;
        if matches!(crate::ext(path).as_str(), "span" | "onnx" | "vksr") {
            ensure!(
                !opt.rife_combo && opt.rife.is_none() && opt.stsr_hybrid_shader.is_none(),
                "Graph and SPAN region inference require standalone SR"
            );
            if crate::ext(path) == "span" {
                ensure!(
                    opt.half()
                        && opt.depth == 10
                        && !opt.plain
                        && opt.tile.is_none()
                        && opt.stsr_tiles.is_none()
                        && opt.hdr_model.is_none()
                        && opt.hdr_peak.is_none(),
                    "SPAN packs require 10-bit standalone native SR"
                );
                return Ok(Self::Span(Span::parse(&fs::read(path)?)?));
            }
            if let Some(data) = crate::sr_pack::native(opt, path)? {
                let model = if data.starts_with(b"SR01") {
                    Self::compact(&data)?
                } else {
                    Self::Span(Span::parse(&data)?)
                };
                if src.w.is_multiple_of(model.geometry().alignment as usize)
                    && src.h.is_multiple_of(2)
                {
                    return Ok(model);
                }
            }
            return Ok(Self::Graph);
        }
        ensure!(opt.half(), "Sparse Compact requires FP16");
        let pack = if crate::ext(path) == "compact" {
            path.to_owned()
        } else {
            compact::key(path)?.with_extension("compact")
        };
        let data = fs::read(&pack).with_context(|| {
            format!(
                "Missing Compact pack {}; run tools/prepare.py offline first",
                pack.display()
            )
        })?;
        Self::compact(&data)
    }
    fn compact(data: &[u8]) -> Result<Self> {
        ensure!(
            compact::verified(data),
            "STSR requires a verified Compact pack"
        );
        let weights = Weights::parse(data, Some(2))?;
        ensure!(
            matches!((weights.channels, weights.layers, weights.native), (64, 18, 2 | 4) | (32, 7, 2)),
            "STSR expects a verified 2x Compact model"
        );
        Ok(Self::Compact(weights))
    }
    pub fn geometry(&self) -> Geometry {
        match self {
            Self::Span(s) => s.geometry,
            Self::Graph => Geometry {
                halo: 32,
                alignment: 1,
            },
            Self::Compact(w) => Geometry {
                halo: (w.layers + usize::from(w.native != w.scale)) as u32,
                alignment: 16,
            },
        }
    }
    pub fn open(self, opt: &Args, src: &Source) -> Result<Box<dyn Engine>> {
        self.open_input(opt, src, false)
    }

    pub fn open_input(self, opt: &Args, src: &Source, native420: bool) -> Result<Box<dyn Engine>> {
        let kernel = match self {
            Self::Graph => return Ok(Box::new(GraphEngine::open(opt, src)?)),
            Self::Compact(ref w) => TextureModel::Compact(w),
            Self::Span(s) => TextureModel::Span(s, !opt.p010),
        };
        match TextureEngine::open(kernel, src.w, src.h, opt.adapter, native420, false, opt.stsr_fit.is_some()) {
            Ok(engine) => Ok(Box::new(engine)),
            Err(e) if !native420 && opt.p010 && opt.model.as_ref().is_some_and(|p| {
                matches!(crate::ext(p).as_str(), "onnx" | "vksr")
            }) => {
                eprintln!("Native Vulkan SR unavailable ({e:#}), using the full graph");
                Ok(Box::new(GraphEngine::open(opt, src)?))
            }
            Err(e) => Err(e),
        }
    }
}

// A graph with a fixed input shape must preserve its original tile origins,
// padding and retained pixels. Evaluate each affected window at most once.
struct GraphEngine {
    net: crate::graphs::Graph,
    grid: super::tiles::Grid,
    size: [usize; 2],
    inputs: [Vec<u16>; 2],
    patch: Vec<u16>,
    outputs: [Vec<u16>; 2],
    pending: [bool; 2],
    submitted: u64,
}

impl GraphEngine {
    fn open(opt: &Args, src: &Source) -> Result<Self> {
        let net = crate::graphs::Graph::open_sr(opt.model.as_deref().unwrap(), src.w, src.h, opt)?;
        ensure!(
            net.scale() == 2,
            "Region inference needs single-frame 2x SR"
        );
        let grid = net.grid();
        Ok(Self {
            patch: vec![0; 3 * grid[0].0 * grid[1].0],
            grid,
            net,
            size: [src.w, src.h],
            inputs: Default::default(),
            outputs: std::array::from_fn(|_| vec![0; src.w * src.h * 6]),
            pending: [false; 2],
            submitted: 0,
        })
    }
}

impl Engine for GraphEngine {
    fn upload(&mut self, slot: usize, yuv: &[u16], _: &[Region]) -> Result<()> {
        ensure!(
            !self.pending[slot] && yuv.len() == 3 * self.size[0] * self.size[1],
            "Invalid graph input or pending slot"
        );
        self.inputs[slot].clear();
        self.inputs[slot].extend_from_slice(yuv);
        Ok(())
    }
    fn submit(&mut self, slot: usize, rects: &[Region]) -> Result<()> {
        let [(pw, xs), (ph, ys)] = &self.grid;
        let [w, h] = self.size;
        let out = &mut self.outputs[slot];
        for &(y, top, bottom) in ys {
            for &(x, left, right) in xs {
                if !rects.iter().any(|r| r.intersects(left, top, right, bottom)) {
                    continue;
                }
                super::tiles::extract(
                    &self.inputs[slot],
                    &mut self.patch,
                    self.size,
                    [*pw, *ph],
                    [x, y],
                );
                let rgb = self.net.patch_rgb(&self.patch)?;
                let plane = 4 * pw * ph;
                let code = |v: f32| ((v * 4.).round_ties_even().clamp(0., 1023.) as u16) << 6;
                for j in top..bottom {
                    for i in left..right {
                        let pos = 2 * (j - y) * 2 * pw + 2 * (i - x);
                        let base = 2 * j * 2 * w + 2 * i;
                        let (mut u, mut v) = (0., 0.);
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let k = pos + dy * 2 * pw + dx;
                                let (r, g, b) = (rgb[k], rgb[k + plane], rgb[k + 2 * plane]);
                                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                                out[base + dy * 2 * w + dx] = code(16. + 219. * l);
                                u += b - l;
                                v += r - l;
                            }
                        }
                        let uv = 4 * w * h + 2 * (j * w + i);
                        out[uv] = code(128. + 56. / 1.8556 * u);
                        out[uv + 1] = code(128. + 56. / 1.5748 * v);
                    }
                }
            }
        }
        self.pending[slot] = true;
        self.submitted += rects.len() as u64;
        Ok(())
    }
    fn wait(&mut self, slot: usize) -> Result<()> {
        self.pending[slot] = false;
        Ok(())
    }
    fn is_pending(&self, slot: usize) -> bool {
        self.pending[slot]
    }
    fn output(&self, slot: usize) -> &[u8] {
        bytemuck::cast_slice(&self.outputs[slot])
    }
    fn submitted_rects(&self) -> u64 {
        self.submitted
    }
}

impl Region {
    fn intersects(&self, left: usize, top: usize, right: usize, bottom: usize) -> bool {
        self.x < right as u32
            && self.y < bottom as u32
            && self.x + self.w > left as u32
            && self.y + self.h > top as u32
    }
}

pub fn full(opt: &Args, src: &Source, mut engine: Box<dyn Engine>) -> Result<()> {
    use std::io::{self, Write};
    ensure!(
        opt.depth == 10 && opt.scale.unwrap_or(2) == 2,
        "Native region output needs 2x at depth 10"
    );
    let mut decoder = crate::video::Decoder::start(opt, src, None, 1)?;
    let mut writer = io::stdout();
    let mut planar = if opt.p010 {
        None
    } else {
        Some(crate::video::Output::new(
            io::stdout().lock(),
            src,
            2,
            1,
            opt,
            false,
        )?)
    };
    let all = [Region {
        x: 0,
        y: 0,
        w: src.w as u32,
        h: src.h as u32,
    }];
    let mut send = |engine: &mut dyn Engine, slot| -> Result<()> {
        engine.wait(slot)?;
        if let Some(out) = &mut planar {
            out.send_yuv(bytemuck::cast_slice(engine.output(slot)))?;
        } else {
            writer.write_all(engine.output(slot))?;
        }
        Ok(())
    };
    // Submit the next frame before waiting for the previous GPU result.
    let mut count = 0;
    let mut pending = None;
    while count < opt.frames.unwrap_or(u64::MAX) {
        let Some(yuv) = decoder.read_yuv()? else {
            break;
        };
        let slot = (count & 1) as usize;
        engine.upload(slot, yuv, &all)?;
        engine.submit(slot, &all)?;
        if let Some(previous) = pending.replace(slot) {
            send(&mut *engine, previous)?;
        }
        count += 1;
    }
    send(&mut *engine, pending.context("No frames decoded")?)?;
    if let Some(out) = &mut planar {
        out.finish()?;
    } else {
        writer.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn region_excludes_touching_windows() {
        let r = Region {
            x: 16,
            y: 16,
            w: 16,
            h: 16,
        };
        assert!(!r.intersects(0, 0, 16, 32));
        assert!(r.intersects(15, 15, 17, 17));
        assert!(!r.intersects(0, 32, 64, 48));
    }

    #[test]
    #[ignore = "Requires a Vulkan cooperative matrix GPU and FUI_TEST_SR_PACKS directory"]
    fn sparse_patches_match_full_and_preserve_other_pixels() -> Result<()> {
        let folder = std::env::var_os("FUI_TEST_SR_PACKS").context("Missing FUI_TEST_SR_PACKS")?;
        let (w, h) = (320usize, 224usize);
        let all = Region {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
        };
        let rects = [
            Region {
                x: 0,
                y: 0,
                w: 34,
                h: 48,
            },
            Region {
                x: 112,
                y: 98,
                w: 48,
                h: 32,
            },
            Region {
                x: 274,
                y: 188,
                w: 46,
                h: 36,
            },
        ];
        let input: Vec<_> = (0..3 * w * h)
            .map(|i| ((i * 73 + i / 113) % 35000 + 12000) as u16)
            .collect();
        let mut tested = 0;
        for item in fs::read_dir(folder)? {
            let path = item?.path();
            let model = match crate::ext(&path).as_str() {
                "span" => Model::Span(Span::parse(&fs::read(&path)?)?),
                "compact" => Model::compact(&fs::read(&path)?)?,
                _ => continue,
            };
            let kernel = match model {
                Model::Compact(ref v) => TextureModel::Compact(v),
                Model::Span(v) => TextureModel::Span(v, false),
                Model::Graph => unreachable!(),
            };
            let mut engine: Box<dyn Engine> = Box::new(TextureEngine::new(kernel, w, h, 0, false)?);
            engine.upload(1, &vec![32768; input.len()], &[all])?;
            engine.submit(1, &[all])?;
            engine.wait(1)?;
            let mut expected = engine.output(1).to_vec();
            let neutral = expected.clone();
            let full_work = (engine.submitted_pixels(), engine.matrix_pixels());
            engine.upload(0, &input, &[all])?;
            engine.submit(0, &[all])?;
            engine.upload(1, &input, &rects)?;
            engine.submit(1, &rects)?;
            engine.wait(0)?;
            engine.wait(1)?;
            for r in rects {
                for y in r.y..r.y + r.h {
                    for row in [2 * y, 2 * y + 1, 2 * h as u32 + y] {
                        let start = (row as usize * w + r.x as usize) * 4;
                        let range = start..start + r.w as usize * 4;
                        expected[range.clone()].copy_from_slice(&engine.output(0)[range]);
                    }
                }
            }
            ensure!(
                engine.output(1) == expected,
                "Sparse P010 mismatch: {}",
                path.display()
            );
            // Both slots must read the latest upload, including after a sparse job.
            let before = (engine.submitted_pixels(), engine.matrix_pixels());
            engine.upload(1, &input, &[all])?;
            engine.submit(1, &[all])?;
            engine.wait(1)?;
            ensure!(engine.output(1) == engine.output(0), "Stale full frame after patches");
            engine.upload(0, &vec![32768; input.len()], &[all])?;
            engine.submit(0, &[all])?;
            engine.wait(0)?;
            ensure!(engine.output(0) == neutral, "Stale full frame after input change");
            assert_eq!(engine.submitted_pixels() - before.0, 2 * full_work.0);
            assert_eq!(engine.matrix_pixels() - before.1, 2 * full_work.1);
            tested += 1;
        }
        ensure!(tested > 0, "No SR packs found");
        eprintln!("Verified {tested} SR packs");
        Ok(())
    }
}
