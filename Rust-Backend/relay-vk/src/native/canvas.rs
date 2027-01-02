//! VOVR release tiling. The encoder sees the whole frame via a receptive-field
//! halo. The DiT and LR decoder each use their own cosine-weighted blend.
#[path = "fc.rs"]
mod fc;
use super::tae::Memory;
use super::vovr::ContextCache;
use super::*;
use std::{
    io::{Read, Write},
    time::Instant,
};

#[derive(Default)]
struct Reference {
    source: Vec<u8>,
    cache: ContextCache,
}

// Measure each 32x32 cell separately so a small moving contour cannot be
// hidden by hundreds of static pixels. Stop once the motion veto is certain.
fn error_cost(patch: &[u8], anchor: &[u8], g: Grid, ceiling: f32) -> f32 {
    if anchor.len() != patch.len() {
        return f32::INFINITY;
    }
    let mut sum = 0.;
    let mut cells = 0;
    let pitch = 3 * g.w;
    for (a, b) in patch
        .chunks_exact(g.n() * 6)
        .zip(anchor.chunks_exact(g.n() * 6))
    {
        let (a, b) = (bytemuck::cast_slice(a), bytemuck::cast_slice(b));
        for y in (0..g.h).step_by(32) {
            for x in (0..g.w).step_by(32) {
                let (value, _) = matching::luma_block_error(
                    a,
                    b,
                    pitch,
                    x * 3,
                    y,
                    (x + 32).min(g.w) * 3,
                    (y + 32).min(g.h),
                    0,
                    0,
                )
                .unwrap();
                let mse = (value / 65472f64.powi(2)) as f32;
                if mse > ceiling {
                    return f32::INFINITY;
                }
                sum += mse;
                cells += 1;
            }
        }
    }
    sum / cells as f32
}

fn starts(length: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let mut a: Vec<_> = (0..=length - tile).step_by(tile - overlap).collect();
    if a.last() != Some(&(length - tile)) {
        a.push(length - tile);
    }
    a
}
#[derive(Clone, Copy)]
struct Tile {
    size: Grid,
    x: usize,
    y: usize,
    fade: [usize; 4],
}
impl Tile {
    fn input_patch(&self, bytes: &[u8], src: Grid, scale: usize) -> (Vec<u8>, Grid) {
        // DINO consumes the bilinear tile directly, including one source sample at its edges.
        let pad = 1;
        let x = (self.x / scale).saturating_sub(pad);
        let y = (self.y / scale).saturating_sub(pad);
        let w = ((self.x + self.size.w) / scale + pad).min(src.w) - x;
        let h = ((self.y + self.size.h) / scale + pad).min(src.h) - y;
        let frames = bytes.len() / (src.n() * 6);
        let mut patch = Vec::with_capacity(w * h * frames * 6);
        for frame in bytes.chunks_exact(src.n() * 6) {
            for j in y..y + h {
                let offset = (j * src.w + x) * 6;
                patch.extend_from_slice(&frame[offset..offset + w * 6]);
            }
        }
        (patch, Grid { w, h })
    }
    fn down(&self, d: usize) -> Self {
        Self {
            size: self.size.down(d),
            x: self.x / d,
            y: self.y / d,
            fade: self.fade.map(|x| x / d),
        }
    }
    fn args(&self, full: Grid, c: usize) -> [usize; 7] {
        [full.w, full.h, self.size.w, self.size.h, self.x, self.y, c]
    }
    fn canvas(&self, net: &Net, src: Grid, raw: &Buf, scale: usize, t: usize) -> R {
        net.tae(
            0,
            &[raw],
            self.size,
            self.size.n() * 3 * t,
            &[src.w, src.h, scale, self.x, self.y],
        )
    }
    fn crop(&self, net: &Net, x: &Buf, full: Grid, c: usize) -> R {
        let b = net.alloc(x.len / full.n() * self.size.n())?;
        let mut args = vec![b.len / 8, 5];
        args.extend(self.args(full, c));
        net.map(10, &[x], &b, &args, b.len / 8)?;
        Ok(b)
    }
    fn blend(&self, net: &Net, x: &Buf, y: &Buf, full: Grid, c: usize) -> Result<()> {
        let mut args = vec![x.len, 2];
        args.extend(self.args(full, c));
        args.extend(self.fade);
        net.map(10, &[x], y, &args, x.len)
    }
}
fn tiles(full: Grid, side: usize, overlap: usize) -> Vec<Tile> {
    let size = Grid {
        w: side.min(full.w),
        h: side.min(full.h),
    };
    let xs = starts(full.w, size.w, overlap);
    let ys = starts(full.h, size.h, overlap);
    layout(size, &xs, &ys)
}

fn layout(size: Grid, xs: &[usize], ys: &[usize]) -> Vec<Tile> {
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    let fade = |v: &[usize], i: usize, s: usize| {
        let l = if i == 0 { 0 } else { v[i - 1] + s - v[i] };
        let r = if i + 1 == v.len() {
            0
        } else {
            v[i] + s - v[i + 1]
        };
        [l, r]
    };
    for (i, &y) in ys.iter().enumerate() {
        let [top, bottom] = fade(ys, i, size.h);
        for (j, &x) in xs.iter().enumerate() {
            let [left, right] = fade(xs, j, size.w);
            out.push(Tile {
                size,
                x,
                y,
                fade: [left, right, top, bottom],
            });
        }
    }
    out
}
#[test]
fn tile_coverage_and_fade() {
    for (width, height) in [(16, 16), (224, 128), (528, 304), (960, 544), (3840, 2160)] {
        let grid = Grid {
            w: width,
            h: height,
        };
        let plan = tiles(grid, 512, 128);
        assert_eq!((plan[0].x, plan[0].y), (0, 0));
        let mut previous = None;
        for row in plan.chunk_by(|a, b| a.y == b.y) {
            let first = row[0];
            assert_eq!(first.x, 0);
            assert_eq!(first.fade[0], 0);
            assert_eq!(first.fade[2], previous.map_or(0, |y: usize| y - first.y));
            previous = Some(first.y + first.size.h);
            for pair in row.windows(2) {
                assert!(pair[0].x < pair[1].x);
                assert_eq!(pair[0].x + pair[0].size.w - pair[1].x, pair[0].fade[1]);
                assert_eq!(pair[0].fade[1], pair[1].fade[0]);
            }
            let last = row.last().unwrap();
            assert_eq!(last.x + last.size.w, width);
            assert_eq!(last.fade[1], 0);
        }
        assert_eq!(previous, Some(height));
        assert_eq!(plan.last().unwrap().fade[3], 0);
    }
}

impl Net<'_> {
    fn sums(&self, n: usize) -> R {
        let mut gpu = self.device.borrow_mut();
        let b = gpu.alloc(2 * n, false)?;
        gpu.clear(&b)?;
        Ok(b)
    }
    fn encode_canvas(
        &self,
        src: Grid,
        full: Grid,
        raw: &Buf,
        scale: usize,
        t: usize,
        available: usize,
        memory: &mut Vec<Memory>,
        last: bool,
    ) -> Result<Option<Buf>> {
        // Split at the first spatial downsampling. Only the first three
        // memory blocks run at half resolution. Their receptive field needs a
        // 20-pixel halo, instead of the 144 needed by the entire encoder.
        let mid = full.down(2);
        let z = if available == 0 {
            None
        } else {
            Some(self.alloc(full.down(8).n() * 16 * available)?)
        };
        let crops = |g: Grid, step: usize, halo: usize| {
            let mut out = vec![];
            for y in (0..g.h).step_by(step) {
                for x in (0..g.w).step_by(step) {
                    let w = (g.w - x).min(step);
                    let h = (g.h - y).min(step);
                    let rect = Tile {
                        size: Grid { w, h },
                        x,
                        y,
                        fade: [0; 4],
                    };
                    let (a, b) = (x.saturating_sub(halo), y.saturating_sub(halo));
                    let size = Grid {
                        w: g.w.min(x + w + halo) - a,
                        h: g.h.min(y + h + halo) - b,
                    };
                    out.push((
                        rect,
                        Tile {
                            size,
                            x: a,
                            y: b,
                            fade: [0; 4],
                        },
                    ));
                }
            }
            out
        };
        let early = crops(full, 464, 24);
        let late = crops(mid, 448, 64);
        memory.resize_with(early.len() + late.len(), Memory::default);
        let mut histories = memory.iter_mut();
        let store = self
            .device
            .borrow_mut()
            .alloc(mid.n() * 64 * (t / 2), mid.n() * t > 4_194_304)?;
        let place = |src: &Buf, dst: &Buf, full: Grid, rect: Tile, patch: Tile, c: usize| {
            let n = src.len / patch.size.n() * rect.size.n() / 8;
            let mut args = vec![n, 6];
            args.extend(rect.args(full, c));
            args.extend([
                patch.size.w,
                patch.size.h,
                rect.x - patch.x,
                rect.y - patch.y,
            ]);
            self.map(10, &[src], dst, &args, n)
        };
        for (rect, patch) in early {
            let lq = patch.canvas(self, src, raw, scale, t)?;
            let part = self
                .encode_stage(&lq, patch.size, true, histories.next().unwrap(), last)?
                .unwrap();
            place(&part, &store, mid, rect.down(2), patch.down(2), 64)?;
        }
        for (rect, patch) in late {
            let x = patch.crop(self, &store, mid, 64)?;
            let part = self.encode_stage(&x, patch.size, false, histories.next().unwrap(), last)?;
            if let (Some(y), Some(out)) = (&part, &z) {
                ensure!(
                    y.len == patch.size.down(4).n() * 16 * available,
                    "Encoder delay mismatch"
                );
                place(y, out, full.down(8), rect.down(4), patch.down(4), 16)?;
            } else {
                ensure!(part.is_none() && z.is_none(), "Invalid encoder state");
            }
        }
        Ok(z)
    }
}

// The encoder holds back three latents. The decoder holds back six RGB
// frames. Only the very first call has left padding, only EOF has right
// padding. Keep the source frames until both consumers have advanced.
pub struct Stream {
    src: Grid,
    scale: usize,
    size: Grid,
    plan: Vec<Tile>,
    refs: Vec<Reference>,
    dec: Vec<Tile>,
    decoder: Vec<Memory>,
    encoder: Vec<Memory>,
    queue: Vec<u8>,
    seen: usize,
    offset: usize,
    emitted: usize,
    fc: Option<fc::Spool>,
}
#[test]
fn stsr_keeps_the_dit_layout_and_shortens_only_decoder_overlap() {
    let src = Grid { w: 1920, h: 1080 };
    let base = Stream::new(src, 2, 512, 128, false).unwrap();
    let fast = Stream::new(src, 2, 512, 128, true).unwrap();
    let positions = |s: &Stream| {
        s.plan
            .iter()
            .map(|t| (t.x, t.y, t.fade))
            .collect::<Vec<_>>()
    };
    assert_eq!(positions(&base), positions(&fast));
    assert_eq!(base.plan.len(), 60);
    assert_eq!(base.decoder.len(), 60);
    assert_eq!(fast.decoder.len(), 35);
    assert!(Stream::new(src, 2, 512, 512, false).is_err());
    assert!(Stream::new(src, 4, 512, 128, false).is_err());
}

#[test]
fn uhd_decoder_covers_both_scales_without_overflowing_the_last_projection() {
    for scale in [2, 4] {
        let src = Grid { w: 3840, h: 2160 }.down(scale);
        let stream = Stream::new(src, scale, 512, 128, true).unwrap();
        assert_eq!(stream.dec.len(), 35);
        for (i, tile) in stream.dec.iter().enumerate() {
            let (col, row) = (i % 7, i / 7);
            assert_eq!((tile.x % 16, tile.y % 16), (0, 0));
            assert!(tile.size.n() * 7 <= 65535 * 32);
            assert_eq!(tile.x == 0, col == 0);
            assert_eq!(tile.y == 0, row == 0);
            assert_eq!(tile.x + tile.size.w == 3840, col == 6);
            assert_eq!(tile.y + tile.size.h == 2160, row == 4);
            if col > 0 {
                assert!(tile.fade[0] >= 64);
                assert_eq!(tile.fade[0], stream.dec[i - 1].fade[1]);
            }
            if row > 0 {
                assert!(tile.fade[2] >= 48);
                assert_eq!(tile.fade[2], stream.dec[i - 7].fade[3]);
            }
        }
    }
}

impl Stream {
    pub fn new(src: Grid, scale: usize, side: usize, overlap: usize, stsr: bool) -> Result<Self> {
        let w = src.w * scale;
        let h = src.h * scale;
        ensure!(
            matches!(scale, 2 | 4) && (16..=3840).contains(&w) && (16..=2160).contains(&h),
            "VOVR input bounds"
        );
        ensure!(
            (64..=512).contains(&side) && side % 16 == 0 && overlap % 16 == 0 && overlap < side,
            "VOVR tile/overlap must be multiples of 16"
        );
        let size = Grid {
            w: w.next_multiple_of(16),
            h: h.next_multiple_of(16),
        };
        let plan = tiles(size, side, overlap);
        let refs = (0..plan.len()).map(|_| Reference::default()).collect();
        // The DiT still sees every trained overlap. Only the local decoder
        // reads the already blended latent on a coarser grid in STSR mode.
        let dec = if stsr && (size.w, size.h, side, overlap) == (3840, 2160, 512, 128) {
            // Distribute the overlap across the whole grid. A 608x480 tile also
            // keeps the seven-frame tail below the 65535-group dispatch limit.
            let tile = Grid { w: 608, h: 480 };
            let spread = |span: usize, steps: usize| {
                (0..=steps)
                    .map(|i| ((i * (span / 16) + steps / 2) / steps) * 16)
                    .collect::<Vec<_>>()
            };
            let xs = spread(size.w - tile.w, 6);
            let ys = spread(size.h - tile.h, 4);
            layout(tile, &xs, &ys)
        } else {
            tiles(size, side, if stsr { overlap.min(32) } else { overlap })
        };
        let decoder = (0..dec.len()).map(|_| Memory::default()).collect();
        Ok(Self {
            src,
            scale,
            size,
            plan,
            refs,
            dec,
            decoder,
            encoder: vec![],
            queue: vec![],
            seen: 0,
            offset: 0,
            emitted: 0,
            fc: None,
        })
    }
    pub fn push(
        &mut self,
        model: &Vovr,
        bytes: &[u8],
        last: bool,
        noise: &mut Option<File>,
        out: &mut dyn Write,
    ) -> Result<()> {
        let net = &model.net;
        let stride = self.src.n() * 6;
        let first = self.seen == 0;
        let frames = bytes.len() / stride;
        let gap = self.queue.len();
        let start = Instant::now();
        if first {
            for _ in 0..3 {
                self.queue.extend_from_slice(&bytes[..stride]);
            }
        }
        self.queue.extend_from_slice(bytes);
        self.seen += frames;
        while !(self.queue.len() - gap).is_multiple_of(4 * stride) {
            self.queue.extend_from_slice(&bytes[bytes.len() - stride..]);
        }
        let raw = net.device.borrow_mut().upload(&self.queue[gap..])?;
        let t = raw.len / (stride / 2);
        let count = match (first, last) {
            (true, false) => 0,
            (false, true) => t / 4 + 3,
            _ => t / 4,
        };
        let z = net.encode_canvas(
            self.src,
            self.size,
            &raw,
            self.scale,
            t,
            count,
            &mut self.encoder,
            last,
        )?;
        drop(raw);
        net.sync()?;
        eprintln!(
            "VOVR input={} frames={frames} ready={count} tiles={} encode={:.4}s pool_mib={:?}",
            self.seen - frames,
            self.plan.len(),
            start.elapsed().as_secs_f64(),
            net.device.borrow().allocated()
        );
        if let Some(encoded) = z {
            let plane = self.size.down(8).n() * 16;
            for i in (0..count).step_by(2) {
                let n = 2.min(count - i);
                self.step(
                    model,
                    &encoded.slice(i * plane, n * plane),
                    n,
                    last && i + n == count,
                    noise,
                    out,
                )?;
            }
        }
        if last {
            ensure!(self.emitted == self.seen + 3, "Incomplete VOVR stream");
        }
        Ok(())
    }
    fn step(
        &mut self,
        model: &Vovr,
        z: &Buf,
        count: usize,
        last: bool,
        noise: &mut Option<File>,
        out: &mut dyn Write,
    ) -> Result<()> {
        let net = &model.net;
        let start = Instant::now();
        let size = self.size;
        let lat = size.down(8);
        let len = z.len;
        let current = count * 4;
        let prev = if self.offset == 0 { 0 } else { 6 };
        let span = prev + current;
        let ready = span - if last { 0 } else { 6 };
        let skip = 3usize.saturating_sub(self.emitted).min(ready);
        let frames = (ready - skip).min((self.seen + 3).saturating_sub(self.emitted + skip));
        let stride = self.src.n() * 6;
        let bytes = &self.queue[..span * stride];
        let raw = net.device.borrow_mut().upload(bytes)?;
        let input = raw.slice(prev * stride / 2, current * stride / 2);
        let eps = if let Some(reader) = noise {
            let mut b = vec![0; len * 4];
            reader.read_exact(&mut b)?;
            net.device.borrow_mut().upload(&b)?
        } else {
            let y = net.alloc(len * 2)?;
            net.map(
                7,
                &[],
                &y,
                &[len, 6, lat.w, lat.h, 0, (126 + self.offset) * lat.n() * 16],
                len,
            )?;
            y
        };
        // DINO is independent of the diffusion noise. Reuse its last genuine
        // feature, but advance every DiT and decoder state even on a still frame.
        let mut reuse = vec![[false; 2]; self.plan.len()];
        let mut repeated = 0;
        if let Some(db) = model.threshold {
            let limit = matching::mse_limit(db);
            for t in 0..count {
                let first = (prev + t * 4) * stride;
                let frame = &bytes[first..first + stride];
                let mut patches = Vec::with_capacity(self.plan.len());
                let mut costs = Vec::with_capacity(self.plan.len());
                for (tile, state) in self.plan.iter().zip(&self.refs) {
                    let (patch, g) = tile.input_patch(frame, self.src, self.scale);
                    let cost = error_cost(&patch, &state.source, g, limit * 2.25);
                    costs.push((1, cost));
                    patches.push(patch);
                }
                let update = matching::select_refresh(&costs, limit, |_| (false, 0.));
                for (i, patch) in patches.into_iter().enumerate() {
                    if update[i] {
                        self.refs[i].source = patch;
                    } else {
                        reuse[i][t] = true;
                        repeated += 1;
                    }
                }
            }
        }
        let accum = net.sums(count * lat.n() * 17)?;
        for (i, tile) in self.plan.iter().enumerate() {
            let r = tile.down(8);
            let wide = self.fc.is_some() as usize;
            let lq = net.tae(
                12,
                &[&input],
                tile.size,
                tile.size.n() * 3 * count * (1 + wide),
                &[self.src.w, self.src.h, self.scale, tile.x, tile.y, wide],
            )?;
            let lz = r.crop(net, z, lat, 16)?;
            let e = r.crop(net, &eps, lat, 32)?;
            let sr = model.denoise(
                tile.size,
                &lq,
                &lz,
                &e,
                &reuse[i],
                self.offset,
                !last,
                &mut self.refs[i].cache,
            )?;
            r.blend(net, &sr, &accum, lat, 16)?;
        }
        drop(eps);
        let result = net.alloc(len)?;
        net.map(
            10,
            &[&accum],
            &result,
            &[len, 3, lat.w, lat.h, lat.w, lat.h, 0, 0, 16],
            len,
        )?;
        drop(accum);
        net.sync()?;
        let decoder = Instant::now();
        eprintln!(
            "VOVR offset={} count={count} dit={} dino_skip={repeated} dino_dit={:.4}s pool_mib={:?}",
            self.offset,
            self.plan.len(),
            decoder.duration_since(start).as_secs_f64(),
            net.device.borrow().allocated()
        );
        if let Some(fc) = &mut self.fc {
            fc.write(net, &result)?;
            self.queue.drain(..ready * stride);
            self.offset += count;
            self.emitted += skip + frames;
            return Ok(());
        }
        let ring = self.dec[0].size.h;
        let sums = net.sums(frames.max(1) * size.w * ring * 4)?;
        let w = self.src.w * self.scale;
        let h = self.src.h * self.scale;
        let mut output = net
            .device
            .borrow_mut()
            .alloc(w * h * frames.max(1) * 3, true)?;
        for (i, tile) in self.dec.iter().enumerate() {
            let state = &mut self.decoder[i];
            let line = tile.size.n() * 3;
            let lq = tile.canvas(net, self.src, &raw, self.scale, span)?;
            let patch = tile.down(8).crop(net, &result, lat, 16)?;
            let rgb = net.decode(
                &patch,
                &lq.slice(prev * line, current * line),
                &lq.slice(0, ready * line),
                tile.size,
                state,
                last,
                model.kv8,
            )?;
            ensure!(rgb.len == line * ready, "Decoder delay mismatch");
            if frames == 0 {
                continue;
            }
            tile.blend(net, &rgb.slice(skip * line, frames * line), &sums, size, 3)?;
            let next = self.dec.get(i + 1).map_or(size.h, |r| r.y);
            if next != tile.y {
                let rows = next - tile.y;
                let n = size.w * rows * frames;
                net.map(
                    10,
                    &[&sums],
                    &output,
                    &[n, 4, size.w, size.h, w, h, ring, tile.y, 3, rows],
                    n,
                )?;
            }
        }
        net.sync()?;
        if frames > 0 {
            out.write_all(output.host())?;
        }
        self.queue.drain(..ready * stride);
        self.offset += count;
        self.emitted += skip + frames;
        eprintln!(
            "VOVR decode={} written={frames} decode_write={:.4}s pool_mib={:?}",
            self.dec.len(),
            decoder.elapsed().as_secs_f64(),
            net.device.borrow().allocated()
        );
        Ok(())
    }
}
