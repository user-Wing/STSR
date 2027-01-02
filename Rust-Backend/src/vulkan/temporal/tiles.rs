//! 固定图按同一网格提取每个时刻，在输出分辨率上融合重叠区。
use super::Temporal;
use crate::reuse::{Content, Detail, Pairs, Patch, midpoint};
use crate::{Args, Stream};
use anyhow::{Result, ensure};
use std::{path::Path, sync::mpsc};

struct Axis {
    start: usize,
    weights: Vec<f32>,
}

fn axis(n: usize, side: usize, scale: usize) -> Vec<Axis> {
    let overlap = 32;
    let steps = (n - side).div_ceil(side - overlap);
    let mut sum = vec![0.0; n * scale];
    let mut span = Vec::new();
    for k in 0..=steps {
        let start = k * (n - side) / steps.max(1);
        let mut weights = Vec::with_capacity(side * scale);
        for j in 0..side * scale {
            let edge = overlap * scale;
            let left = if start == 0 { edge } else { j + 1 };
            let right = if start + side == n {
                edge
            } else {
                side * scale - j
            };
            let w = (left.min(right).min(edge) as f32 / edge as f32).powi(2);
            weights.push(w);
            sum[start * scale + j] += w;
        }
        span.push(Axis { start, weights });
    }
    for a in &mut span {
        for (j, w) in a.weights.iter_mut().enumerate() {
            *w /= sum[a.start * scale + j];
        }
    }
    span
}

// Repacking at another width can leave stale rows anywhere in the buffer.
// Clear the complete right and bottom padding of each RGB plane.
fn write_pair(tile: &mut [f32], input: &[&[f32]], w: usize, pitch: usize, left: usize) {
    let width = pitch.min(w - left);
    let plane = tile.len() / 6;
    let size = input[0].len() / 3;
    for (dst, src) in tile
        .chunks_exact_mut(plane)
        .zip(input.iter().flat_map(|f| f.chunks_exact(size)))
    {
        for (row, pixels) in dst.chunks_exact_mut(pitch).zip(src.chunks_exact(w)) {
            row[..width].copy_from_slice(&pixels[left..left + width]);
            row[width..].fill(0.);
        }
        dst[size / w * pitch..].fill(0.);
    }
}

fn write_window(
    block: &mut [f32],
    input: &[&[f32]],
    [w, h]: [usize; 2],
    s: usize,
    [x, y]: [usize; 2],
) {
    let mut rows = block.chunks_exact_mut(s);
    for frame in input {
        for plane in frame.chunks_exact(w * h) {
            for j in y..y + s {
                let first = j * w + x;
                rows.next()
                    .unwrap()
                    .copy_from_slice(&plane[first..first + s]);
            }
        }
    }
}

pub(crate) struct Tiled {
    net: Temporal,
    base: Option<crate::compact::Network>,
    w: usize,
    h: usize,
    pub(crate) scale: usize,
    xs: Vec<Axis>,
    ys: Vec<Axis>,
    tile: Vec<f32>,
    limit: Option<f32>,
    anchors: Vec<Patch>,
    blended: Vec<Vec<f32>>,
    previous: Vec<f32>,
    cut: f32,
    pairs: Pairs,
    region: Option<Temporal>,
    details: Vec<Detail>,
    reusable: Option<mpsc::Receiver<Vec<f32>>>,
}

impl Tiled {
    pub(crate) fn open(path: &Path, opt: &Args, w: usize, h: usize, pair: bool) -> Result<Self> {
        let net = Temporal::load(
            path,
            opt.adapter,
            opt.precision == crate::Precision::Fp16,
            true,
            !opt.seed_no_host_cache,
            opt.direct(),
        )?;
        let side = net.side;
        let full = pair && (net.height != side || side > 256 || (w <= side && h <= side));
        if full {
            ensure!(
                [64, 128].into_iter().any(|pad| {
                    w.next_multiple_of(pad) == side && h.next_multiple_of(pad) == net.height
                }) && opt.tile.is_none_or(|s| s == side && net.height == side),
                "Whole interpolation graph needs {}x{} padded input",
                side,
                net.height
            );
        } else {
            ensure!(
                !pair || opt.tile == Some(side),
                "Interpolation needs a whole-frame cache. Explicit --tile {side} loses global motion context"
            );
            ensure!(
                w >= side && h >= side && opt.tile.is_none_or(|s| s == side),
                "Temporal model needs {side}x{side} tiles and input at least that large"
            );
        }
        let scale = if pair {
            ensure!(
                net.frames == 2 && net.output == net.input / 2,
                "--rife needs a GMFSS or GIMM-VFI pair graph"
            );
            1
        } else {
            ensure!(
                net.output > net.input,
                "--model needs a temporal upscale cache"
            );
            if net.output == net.input * 4 { 2 } else { 4 }
        };
        let enabled = opt.stsr && !opt.stsr_no_reuse && !opt.direct();
        let single_seed = !pair && net.seed.is_some() && net.frames == 1;
        ensure!(
            !opt.seed_no_host_cache || net.seed.is_some(),
            "--seed-no-host-cache requires SeedVR2"
        );
        ensure!(
            !opt.seed_no_base || single_seed,
            "--seed-no-base requires single-frame SeedVR2"
        );
        let adaptive = enabled && single_seed && !opt.seed_no_base;
        ensure!(
            opt.stsr_base.is_none() || adaptive,
            "--stsr-base requires single-frame SeedVR2 STSR"
        );
        let base = if adaptive {
            let default = if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("vksr"))
            {
                path.with_file_name("..").join("Compact/MoeSR-50K.vksr")
            } else {
                path.with_file_name("seed-base.compact")
            };
            let pack = opt.stsr_base.as_deref().unwrap_or(&default);
            Some(crate::compact::Network::seed_base(pack, w, h, opt)?)
        } else {
            None
        };
        let (xs, ys) = if full {
            (Vec::new(), Vec::new())
        } else {
            (axis(w, side, scale), axis(h, side, scale))
        };
        eprintln!(
            "Temporal Vulkan: input={w}x{h} tile={side}x{} grid={}x{} window={} scale={scale}",
            net.height,
            xs.len().max(1),
            ys.len().max(1),
            net.frames
        );
        Ok(Self {
            tile: vec![0.; net.input * net.batch.count],
            limit: enabled.then(|| crate::reuse::mse_limit(opt.stsr_threshold)),
            anchors: if enabled && !pair {
                (0..xs.len() * ys.len()).map(|_| Patch::default()).collect()
            } else {
                Vec::new()
            },
            previous: Vec::new(),
            cut: opt.scene_threshold,
            blended: if enabled && !pair {
                vec![vec![0.; w * h * 3 * scale * scale]; net.frames]
            } else {
                Vec::new()
            },
            pairs: Pairs::default(),
            region: if let Some(path) = &opt.stsr_region {
                ensure!(full, "STSR region requires a whole GMFSS pair");
                let m = Temporal::load(
                    path,
                    opt.adapter,
                    opt.precision == crate::Precision::Fp16,
                    true,
                    true,
                    false,
                )?;
                ensure!(
                    m.height == net.height
                        && m.side < w
                        && m.side > 128
                        && m.pair_key.is_some()
                        && m.pair_key == net.pair_key,
                    "Expected a narrower GMFSS graph with matching height and weights"
                );
                Some(m)
            } else {
                None
            },
            reusable: None,
            details: if enabled && scale == 2 && net.seed.is_none() {
                (0..net.frames).map(|_| Detail::default()).collect()
            } else {
                Vec::new()
            },
            net,
            base,
            w,
            h,
            scale,
            xs,
            ys,
        })
    }

    #[cfg(windows)]
    pub(crate) fn encode(&mut self, opt: &Args, src: &crate::video::Source) -> Result<u64> {
        use crate::vulkan::direct::Direct;
        let (w, h, k, s) = (self.w, self.h, self.scale, self.net.side);
        let frames = self.net.output_frames();
        let mut direct = Direct::new(&mut self.net.gpu, opt, src, k, frames)?;
        let mut decoder = crate::video::Decoder::start(opt, src, None, 1)?;
        let limit = opt.frames.unwrap_or(u64::MAX);
        let mut count = 0;
        if k == 1 {
            ensure!(
                self.xs.is_empty(),
                "Direct interpolation needs a whole-frame graph"
            );
            let mut next = decoder.read()?;
            while let Some(a) = next.take() {
                if count >= limit {
                    break;
                }
                let gpu = &self.net.gpu;
                let input = &gpu.buffers[5];
                ensure!(a.len() * 4 <= input.size as usize, "Pair buffer too small");
                unsafe {
                    std::ptr::copy_nonoverlapping(a.as_ptr(), input.mapped.cast(), a.len());
                }
                direct.tile(gpu, [0, 0], [w, h], [0, 0, w, h], 0)?;
                direct.send(gpu, 0)?;
                count += 1;
                if count == limit {
                    break;
                }
                next = decoder.read()?;
                if let Some(b) = &next
                    && !crate::scene_cut(&a, b, self.cut)
                {
                    write_pair(&mut self.tile, &[&a, b], w, s, 0);
                    self.net.run_batch(&self.tile)?;
                    direct.tile(&self.net.gpu, [0, 0], [s, self.net.height], [0, 0, w, h], 0)?;
                }
                direct.send(&self.net.gpu, 0)?;
                count += 1;
            }
        } else {
            let mut anchor: Vec<Vec<u16>> = Vec::new();
            let mut reused = 0;
            while count < limit {
                let mut window = Vec::with_capacity(frames);
                for _ in 0..frames {
                    let Some(frame) = decoder.read_yuv_owned()? else { break };
                    window.push(frame);
                }
                if window.is_empty() {
                    break;
                }
                // All overlapping tiles contribute to one accumulated GPU window.
                // Reuse it only when every input position matches the same anchor.
                if opt.stsr && window.len() == anchor.len() && window.iter().zip(&anchor)
                    .all(|(a, b)| crate::stsr::tiles::reuse(a, b, w, h, opt.stsr_threshold))
                {
                    for i in 0..window.len() {
                        if count == limit { break; }
                        direct.send(&self.net.gpu, i)?;
                        count += 1;
                        reused += 1;
                    }
                    continue;
                }
                let rgb: Vec<_> = window.iter().map(|v| crate::video::to_rgb(v)).collect();
                let input: Vec<_> = (0..frames)
                    .map(|i| rgb[i.min(rgb.len() - 1)].as_slice())
                    .collect();
                for y in &self.ys {
                    for x in &self.xs {
                        write_window(&mut self.tile, &input, [w, h], s, [x.start, y.start]);
                        self.net.run_batch(&self.tile)?;
                        let (ox, oy, side) = (x.start * k, y.start * k, s * k);
                        direct.tile(
                            &self.net.gpu,
                            [ox, oy],
                            [side, side],
                            [ox, oy, ox + side, oy + side],
                            32 * k,
                        )?;
                    }
                }
                for i in 0..window.len() {
                    if count == limit {
                        break;
                    }
                    direct.send(&self.net.gpu, i)?;
                    count += 1;
                }
                if opt.stsr { anchor = window; }
            }
            if opt.stsr { eprintln!("Direct STSR reused={reused}/{count} temporal frames"); }
        }
        direct.finish()?;
        Ok(count)
    }

    // A 4K RGB frame occupies 95 MiB. Recycle pages after the writer
    // releases them, without ever waiting for it on the inference thread.
    pub(crate) fn recycle(&mut self) -> mpsc::SyncSender<Vec<f32>> {
        let (tx, rx) = mpsc::sync_channel(self.net.frames + 1);
        self.reusable = Some(rx);
        tx
    }

    pub(crate) fn reset_pairs(&mut self) {
        self.pairs = Pairs::default();
    }

    pub(crate) fn process(&mut self, input: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let (w, h, k) = (self.w, self.h, self.scale);
        ensure!(
            input.len() == self.net.frames && input.iter().all(|f| f.len() == w * h * 3),
            "Temporal frame size mismatch"
        );
        if k == 1
            && let Some(limit) = self.limit
        {
            if let Some(image) = self.pairs.predict(input[0], input[1], w, limit) {
                eprintln!("STSR full=0 total=1");
                return Ok(vec![image]);
            }
            if let Some(graph) = &mut self.region
                && let Some(left) = self.pairs.strip(w, graph.side)
            {
                // A partial prediction must never become a whole-frame anchor.
                let (b, plane) = (graph.side, graph.side * graph.height);
                let tile = &mut self.tile[..graph.input];
                write_pair(tile, input, w, b, left);
                let pred = graph.run(tile)?;
                let mut frame: Vec<_> = input[0]
                    .iter()
                    .zip(input[1])
                    .map(|(&a, &b)| midpoint(a, b))
                    .collect();
                for (dst, src) in frame.chunks_exact_mut(w * h).zip(pred.chunks_exact(plane)) {
                    for (row, band) in dst.chunks_exact_mut(w).zip(src.chunks_exact(b)) {
                        for (x, (u, &v)) in row[left..left + b].iter_mut().zip(band).enumerate() {
                            let edge = if left == 0 { 32 } else { x + 1 };
                            let edge = if left + b == w { edge } else { edge.min(b - x) };
                            *u += (v - *u) * (edge.min(32) as f32 / 32.);
                        }
                    }
                }
                eprintln!("STSR full=0 total=1 region={left}+{b}");
                return Ok(vec![frame]);
            }
            let out = self.forward(input)?;
            self.pairs.update(input[0], input[1], &out[0]);
            eprintln!("STSR full=1 total=1");
            return Ok(out);
        }
        self.forward(input)
    }

    fn forward(&mut self, input: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let (w, h, s, k) = (self.w, self.h, self.net.side, self.scale);
        if self.xs.is_empty() {
            let plane = s * self.net.height;
            write_pair(&mut self.tile, input, w, s, 0);
            let data = self.net.run(&self.tile)?;
            let mut frame = Vec::with_capacity(3 * w * h);
            for channel in data.chunks_exact(plane) {
                for row in channel.chunks_exact(s).take(h) {
                    frame.extend_from_slice(&row[..w]);
                }
            }
            return Ok(vec![frame]);
        }
        let os = s * k;
        let enabled = !self.anchors.is_empty();
        let mut out: Vec<_> = (0..self.net.output_frames())
            .map(|_| {
                if let Some(mut frame) = self.reusable.as_ref().and_then(|q| q.try_recv().ok()) {
                    if !enabled {
                        frame.fill(0.);
                    }
                    frame
                } else {
                    vec![0.; w * h * k * k * 3]
                }
            })
            .collect();
        let cut = if enabled {
            crate::reuse::scene(input, &mut self.previous, self.cut)
        } else {
            None
        };
        let limit = if cut.is_some() {
            -1.
        } else {
            self.limit.unwrap_or_default()
        };
        let diffusion = enabled && self.net.seed.is_some();
        let adaptive = self.base.is_some();
        let content = adaptive.then(|| Content::new(input[0], w, h));
        let mut bypassed = 0usize;
        let mut retired = false;
        let mut changes = Vec::new();
        let mut pending = Vec::with_capacity(self.xs.len() * self.ys.len());
        for (iy, y) in self.ys.iter().enumerate() {
            for (ix, x) in self.xs.iter().enumerate() {
                let index = iy * self.xs.len() + ix;
                if let Some(screen) = &content {
                    let anchor = &mut self.anchors[index];
                    let active = cut.is_none() && !anchor.correction.is_empty();
                    if !screen.needs_seed(x.start, y.start, s, active) {
                        let origin = (y.start * w * k + x.start) * k;
                        retired |= !anchor.correction.is_empty();
                        anchor.bypass(&mut self.blended[0], w * k, origin, os);
                        changes.push((Vec::new(), 0.));
                        bypassed += 1;
                        continue;
                    }
                    changes.push(anchor.change(input, w, y.start * w + x.start, s));
                } else if enabled
                    && !self.anchors[index].refresh(input, w, y.start * w + x.start, s, limit)
                {
                    continue;
                }
                pending.push((index, x, y));
            }
        }
        let mut refresh = Vec::new();
        if adaptive {
            refresh = Patch::select(&mut self.anchors, changes, limit);
            pending.retain(|&(i, _, _)| refresh[i]);
            if retired && bypassed == self.anchors.len() {
                self.blended[0].fill(0.);
            }
            if std::env::var_os("FUI_PROFILE").is_some() {
                // One letter per input tile, in raster order.
                let route: String = refresh
                    .iter()
                    .zip(&self.anchors)
                    .map(
                        |(&fresh, patch)| match (fresh, patch.correction.is_empty()) {
                            (true, _) => 'S',
                            (false, true) => 'B',
                            (false, false) => 'R',
                        },
                    )
                    .collect();
                eprintln!("SeedVR2 bypass={bypassed} route={route}");
            }
        }
        let active = pending.len();
        // Every frame has a current, learned 2x image. Only Seed's extra
        // contribution is cached. Every tile uses this same base at seams.
        if let Some(base) = &mut self.base {
            let start = std::time::Instant::now();
            base.run_into(input[0], &mut out[0])?;
            if std::env::var_os("FUI_PROFILE").is_some() {
                eprintln!("SeedVR2 base_us={}", start.elapsed().as_micros());
            }
        } else if enabled && active != 0 {
            for (frame, src) in out.iter_mut().zip(input) {
                crate::reuse::bilinear(src, w, h, frame, None);
            }
        }
        for group in pending.chunks(self.net.batch.count) {
            let tile = &mut self.tile[..group.len() * self.net.input];
            for (&(_, x, y), block) in group.iter().zip(tile.chunks_exact_mut(self.net.input)) {
                for (detail, src) in self.details.iter_mut().zip(input) {
                    detail.update(src, w, y.start * w + x.start, s);
                }
                write_window(block, input, [w, h], s, [x.start, y.start]);
            }
            for (&(index, x, y), data) in group.iter().zip(self.net.run_batch(tile)?) {
                if diffusion {
                    self.anchors[index].calibrate(
                        data,
                        &out,
                        w * k,
                        (y.start * w * k + x.start) * k,
                        os,
                        cut.unwrap_or(0),
                    );
                }
                // The baseline accumulates raw tile predictions. STSR instead
                // updates the blended residual only where a tile was refreshed.
                let mut cached = if enabled {
                    let buf = &mut self.anchors[index].correction;
                    buf.resize(data.len(), 0.);
                    Some(buf.chunks_exact_mut(os))
                } else {
                    None
                };
                let mut rows = data.chunks_exact(os);
                for (frame_idx, frame) in out.iter_mut().enumerate() {
                    for ch in 0..3 {
                        for (j, &wy) in y.weights.iter().enumerate() {
                            let first =
                                ch * w * h * k * k + (y.start * k + j) * w * k + x.start * k;
                            let row = &mut frame[first..first + os];
                            let src = rows.next().unwrap();
                            if let Some(old) = &mut cached {
                                let prior = old.next().unwrap();
                                let dst = &mut self.blended[frame_idx][first..first + os];
                                for i in 0..os {
                                    let v = (src[i] - row[i]) * wy * x.weights[i];
                                    dst[i] += v - prior[i];
                                    prior[i] = v;
                                }
                            } else {
                                for i in 0..os {
                                    row[i] += src[i] * wy * x.weights[i];
                                }
                            }
                        }
                    }
                }
                if adaptive {
                    self.anchors[index].remember(input[0], w, y.start * w + x.start, s);
                    self.anchors[index].measure_detail(s);
                }
            }
        }
        if enabled {
            for (t, (frame, correction)) in out.iter_mut().zip(&self.blended).enumerate() {
                if !adaptive && active == 0 {
                    crate::reuse::bilinear(input[t], w, h, frame, Some(correction));
                } else if bypassed != self.anchors.len() {
                    for (v, d) in frame.iter_mut().zip(correction) {
                        *v += d;
                    }
                }
                if let Some(detail) = self.details.get_mut(t) {
                    detail.apply(input[t], w, frame, correction, active == self.anchors.len());
                }
            }
            for (index, &fresh) in refresh.iter().enumerate() {
                if !fresh && !self.anchors[index].correction.is_empty() {
                    let x = &self.xs[index % self.xs.len()];
                    let y = &self.ys[index / self.xs.len()];
                    self.anchors[index].reject_motion(
                        input[0],
                        w,
                        y.start * w + x.start,
                        &x.weights,
                        &y.weights,
                        &mut out[0],
                    );
                }
            }
            if let Some(start @ 1..) = cut {
                crate::reuse::retain_scene(
                    start,
                    &mut self.anchors,
                    &mut self.blended,
                    &mut self.details,
                );
            }
            eprintln!("STSR full={active} total={}", self.anchors.len());
        }
        Ok(out)
    }

    pub(crate) fn attach(mut self: Box<Self>, mut input: Stream) -> Stream {
        let mut pending = Vec::new().into_iter();
        Box::new(move || {
            if let Some(frame) = pending.next() {
                return Ok(Some(frame));
            }
            let mut window = Vec::new();
            for _ in 0..self.net.frames {
                let Some(frame) = input()? else { break };
                window.push(frame);
            }
            if window.is_empty() {
                return Ok(None);
            }
            let mut refs: Vec<_> = window.iter().map(Vec::as_slice).collect();
            refs.resize(self.net.frames, *refs.last().unwrap());
            let mut output = self.process(&refs)?;
            output.truncate(window.len());
            pending = output.into_iter();
            Ok(pending.next())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_pair_widths_resets_per_plane_padding() {
        let mut tile = vec![1.; 6 * 8 * 4];
        let input = vec![0.25; 3 * 6 * 3];
        write_pair(&mut tile[..6 * 4 * 4], &[&input, &input], 6, 4, 2);
        write_pair(&mut tile, &[&input, &input], 6, 8, 0);
        for plane in tile.chunks(8 * 4) {
            for (p, &x) in plane.iter().enumerate() {
                assert_eq!(x, if p / 8 < 3 && p % 8 < 6 { 0.25 } else { 0. });
            }
        }
    }

    #[test]
    fn overlap_is_normalized_on_ragged_sizes() {
        for n in [256, 257, 480, 481, 1080, 1920] {
            let mut sum = vec![0f32; n * 2];
            for a in axis(n, 256, 2) {
                for (i, &v) in a.weights.iter().enumerate() {
                    sum[2 * a.start + i] += v;
                }
            }
            assert!(sum.into_iter().all(|v| (v - 1.).abs() < 1e-6));
        }
    }
}
