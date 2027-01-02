//! Guard both P010 paths with the same input-space motion history.
use super::*;

// Both planner inputs are full-range 10-bit luma. With at most 128*128
// samples, each of eight lanes sums at most 2048*1023^2 (< i32::MAX).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn delta_avx2(a: &[u16], b: &[u16], stride: usize, w: usize, h: usize) -> (u64, i64) {
    use std::arch::x86_64::*;
    let mut sq = _mm256_setzero_si256();
    let mut dc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    assert!(w.is_multiple_of(16) && h > 0 && a.len().min(b.len()) >= (h - 1) * stride + w);
    for y in 0..h {
        for x in (0..w).step_by(16) {
            let load =
                |s: &[u16]| unsafe { _mm256_loadu_si256(s.as_ptr().add(y * stride + x).cast()) };
            let d = _mm256_sub_epi16(load(a), load(b));
            sq = _mm256_add_epi32(sq, _mm256_madd_epi16(d, d));
            dc = _mm256_add_epi32(dc, _mm256_madd_epi16(d, ones));
        }
    }
    let sq: [u32; 8] = unsafe { std::mem::transmute(sq) };
    let dc: [i32; 8] = unsafe { std::mem::transmute(dc) };
    (
        sq.into_iter().map(u64::from).sum(),
        dc.into_iter().map(i64::from).sum(),
    )
}

// Return squared error and the signed DC sum. Callers testing a budget
// need only the rejection decision once it has been exceeded.
pub(super) fn delta10(
    a: &[u16],
    b: &[u16],
    stride: usize,
    w: usize,
    h: usize,
    budget: u64,
) -> (u64, i64) {
    #[cfg(target_arch = "x86_64")]
    if w.is_multiple_of(16) && w <= 128 && h <= 128 && is_x86_feature_detected!("avx2") {
        return unsafe { delta_avx2(a, b, stride, w, h) };
    }
    let (mut sq, mut dc) = (0u64, 0i64);
    for y in 0..h {
        let r = y * stride..y * stride + w;
        for (&u, &v) in a[r.clone()].iter().zip(&b[r]) {
            let d = i64::from(u) - i64::from(v);
            sq += (d * d) as u64;
            dc += d;
        }
        if sq > budget {
            break;
        }
    }
    (sq, dc)
}

pub(super) fn motion_map(
    fp: &FramePlan,
    grid: &mut [[i32; 4]],
    w: usize,
    h: usize,
    block: usize,
) -> Result<()> {
    grid.fill([0; 4]);
    let cols = w.div_ceil(block);
    for tile in &fp.tiles {
        ensure!(
            tile.reference.is_none(),
            "Direct STSR requires causal tile references"
        );
        let x = tile.x as usize;
        let y = tile.y as usize;
        let right = x + tile.w as usize;
        let bottom = y + tile.h as usize;
        ensure!(
            x.is_multiple_of(block)
                && y.is_multiple_of(block)
                && right <= w
                && bottom <= h
                && x as i64 + tile.dx as i64 >= 0
                && y as i64 + tile.dy as i64 >= 0
                && right as i64 + tile.dx as i64 <= w as i64
                && bottom as i64 + tile.dy as i64 <= h as i64,
            "Invalid STSR motion bounds"
        );
        let dc = i32::from(tile.dc);
        let limited = (dc * 876 + dc.signum() * 511) / 1023;
        for row in y / block..bottom.div_ceil(block) {
            grid[row * cols + x / block..row * cols + right.div_ceil(block)].fill([
                tile.dx,
                tile.dy,
                limited,
                i32::from(tile.gain),
            ]);
        }
    }
    Ok(())
}

// Bound accumulated prediction error against a reconstruction of the input.
// Comparing only consecutive originals misses slow motion over many frames.
// The guard only vetoes reuse, and never needs the high-resolution output.
#[derive(Default)]
pub(super) struct History {
    previous: Vec<u16>,
    next: Vec<u16>,
}

impl History {
    pub(super) fn refine(
        &mut self,
        fp: &mut FramePlan,
        current: &[u16],
        w: usize,
        h: usize,
        block: usize,
        threshold: f32,
        geometry: Geometry,
    ) -> Result<Vec<[i32; 4]>> {
        if fp.tiles.is_empty() {
            self.previous.clear();
            self.previous.extend_from_slice(current);
            return Ok(vec![]);
        }
        let (nx, ny) = (w.div_ceil(block), h.div_ceil(block));
        ensure!(self.previous.len() == w * h, "Missing STSR input history");
        let mut grid = vec![[0; 4]; nx * ny];
        motion_map(fp, &mut grid, w, h, block)?;
        // For stationary copy plans dirty cells cannot be needed as sources
        // later in the same frame. Keep the unchanged pixels in place.
        let stationary = fp
            .tiles
            .iter()
            .all(|t| t.dx == 0 && t.dy == 0 && t.dc == 0 && t.gain == 256);
        if !stationary {
            self.next.resize(w * h, 0);
        }
        let mut dirty = vec![false; nx * ny];
        let limit = f64::from(crate::reuse::mse_limit(threshold)) * 1023.0 * 1023.0;
        let mut changed = false;
        let mut reused = 0;
        for (i, m) in grid.iter_mut().enumerate() {
            let (x, y) = (i % nx * block, i / nx * block);
            let (x1, y1) = ((x + block).min(w), (y + block).min(h));
            let [dx, dy, dc, gain] = *m;
            let mut copy = gain != 0;
            if copy {
                let n = (x1 - x) * (y1 - y);
                let budget = (limit * n as f64) as u64;
                let begin = (y as i32 + dy) as usize * w + (x as i32 + dx) as usize;
                let (sum, _) = delta10(
                    &current[y * w + x..],
                    &self.previous[begin..],
                    w,
                    x1 - x,
                    y1 - y,
                    budget,
                );
                if sum > budget {
                    changed = true;
                    copy = false;
                    *m = [0; 4];
                }
            }
            dirty[i] = !copy;
            if copy {
                reused += (x1 - x) * (y1 - y);
            }
            if stationary {
                if !copy {
                    for row in y..y1 {
                        let range = row * w + x..row * w + x1;
                        self.previous[range.clone()].copy_from_slice(&current[range]);
                    }
                }
                continue;
            }
            for row in y..y1 {
                let dst = &mut self.next[row * w + x..row * w + x1];
                if copy {
                    let begin = (row as i32 + dy) as usize * w + (x as i32 + dx) as usize;
                    let source = &self.previous[begin..begin + x1 - x];
                    if dc == 0 && gain == 256 {
                        dst.copy_from_slice(source);
                    } else {
                        let offset = (dc * 1023 + dc.signum() * 438) / 876;
                        for (out, &v) in dst.iter_mut().zip(source) {
                            *out = ((v as i32 * gain) / 256 + offset).clamp(0, 1023) as u16;
                        }
                    }
                } else {
                    dst.copy_from_slice(&current[row * w + x..row * w + x1]);
                }
            }
        }
        if !stationary {
            std::mem::swap(&mut self.previous, &mut self.next);
        }
        if changed {
            fp.rects = component_rects(geometry, &dirty, nx, ny, block, w, h);
            fp.reuse_pixels = reused as u64;
        }
        if reused == 0 || (fp.rects.is_empty() && grid.iter().all(|m| *m == [0, 0, 0, 256])) {
            grid.clear();
        }
        Ok(grid)
    }
}

impl History {
    // The resident path consumes the corrected grid directly. The stream
    // writer applies tiles after computation, so a veto must also split
    // any merged copy that used to cover the newly computed area.
    pub(super) fn guard_stream(
        &mut self,
        fp: &mut FramePlan,
        current: &[u16],
        w: usize,
        h: usize,
        block: usize,
        threshold: f32,
        geometry: Geometry,
    ) -> Result<()> {
        let before = fp.reuse_pixels;
        let mut grid = self.refine(fp, current, w, h, block, threshold, geometry)?;
        if !grid.is_empty() && !fp.rects.is_empty() {
            // The streaming patch engine launches the model for every rect.
            // Include its padded input and the extra per-patch copy/dispatch.
            let area = (w * h) as u64;
            let patches = fp.rects.len().saturating_sub(1) as u64;
            let cost = rect_work(geometry, &fp.rects, w as u32, h as u32)
                + patches * 2 * PATCH_LAUNCH_EQUIV_PX;
            if cost >= area {
                fp.rects = vec![RectPlan {
                    x: 0,
                    y: 0,
                    w: w as u32,
                    h: h as u32,
                }];
                fp.tiles.clear();
                fp.compute_pixels = area;
                fp.reuse_pixels = 0;
                self.previous.copy_from_slice(current);
                return Ok(());
            }
            // Coalescing can enclose clean cells. A fresh prediction for
            // those pixels is already paid for, so don't copy stale data
            // back over it or keep a stale reference in the history.
            let cols = w.div_ceil(block);
            for r in &fp.rects {
                let right = (r.x + r.w) as usize;
                let bottom = (r.y + r.h) as usize;
                for y in (r.y as usize..bottom).step_by(block) {
                    for x in (r.x as usize..right).step_by(block) {
                        let cell = &mut grid[y / block * cols + x / block];
                        if cell[3] == 0 {
                            continue;
                        }
                        let x1 = (x + block).min(w);
                        let y1 = (y + block).min(h);
                        if x1 > right || y1 > bottom {
                            continue;
                        }
                        *cell = [0; 4];
                        fp.reuse_pixels -= ((x1 - x) * (y1 - y)) as u64;
                        for row in y..y1 {
                            let range = row * w + x..row * w + x1;
                            self.previous[range.clone()].copy_from_slice(&current[range]);
                        }
                    }
                }
            }
        }
        if before == fp.reuse_pixels {
            return Ok(());
        }
        fp.compute_pixels = (w * h) as u64 - fp.reuse_pixels;
        if fp.reuse_pixels == 0 {
            fp.tiles.clear();
            return Ok(());
        }
        let cols = w.div_ceil(block);
        for tile in std::mem::take(&mut fp.tiles) {
            let x0 = tile.x as usize;
            let x1 = x0 + tile.w as usize;
            let y1 = (tile.y + tile.h) as usize;
            for y in (tile.y as usize..y1).step_by(block) {
                let live = |x: usize| grid[y / block * cols + x / block][3] != 0;
                let mut x = x0;
                while x < x1 {
                    if !live(x) {
                        x += block;
                        continue;
                    }
                    let start = x;
                    while x < x1 && live(x) {
                        x += block;
                    }
                    fp.tiles.push(ReuseTile {
                        x: start as u32,
                        y: y as u32,
                        w: (x.min(x1) - start) as u32,
                        h: block.min(y1 - y) as u32,
                        ..tile
                    });
                }
            }
        }
        Ok(())
    }
}

#[test]
fn ten_bit_block_delta_matches_full_precision() {
    for (width, height) in [(1, 1), (15, 8), (16, 17), (32, 32), (64, 56), (128, 128)] {
        let stride = width + 3;
        let mut a = vec![0u16; stride * height + 2];
        let b = vec![1023u16; a.len()];
        let n = (width * height) as u64;
        let expected = (1023 * 1023 * n, 1023 * n as i64);
        assert_eq!(
            delta10(&b[1..], &a[1..], stride, width, height, u64::MAX),
            expected
        );
        assert_eq!(
            delta10(&a[1..], &b[1..], stride, width, height, u64::MAX),
            (expected.0, -expected.1)
        );
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i * 223 + i / 7) % 1024) as u16;
        }
        let (x, y) = (&a[1..], &a[2..]);
        let (mse, dc) = luma_block_error(x, y, stride, 0, 0, width, height, 0, 0).unwrap();
        let (sq, actual) = delta10(x, y, stride, width, height, u64::MAX);
        assert_eq!((sq as f64 / n as f64, actual), (mse, dc));
        assert!(delta10(x, y, stride, width, height, sq - 1).0 >= sq);
    }
}

#[test]
fn moving_cell_reads_the_old_frame_even_when_its_source_was_recomputed() {
    let mut state = History::default();
    let (w, h, block) = (128, 64, 64);
    let mut current = vec![0; w * h];
    state.previous.resize(w * h, 0);
    for row in 0..h {
        state.previous[row * w..row * w + block].fill(1023);
        current[row * w + block..(row + 1) * w].fill(1023);
    }
    let mut plan = FramePlan {
        index: 1,
        rects: vec![],
        tiles: vec![ReuseTile {
            x: 64,
            y: 0,
            w: 64,
            h: 64,
            dx: -64,
            dy: 0,
            dc: 0,
            gain: 256,
            reference: None,
        }],
        warp: None,
        compute_pixels: 4096,
        reuse_pixels: 4096,
    };
    let grid = state
        .refine(&mut plan, &current, w, h, block, 46., Geometry::default())
        .unwrap();
    assert_eq!(grid[1], [-64, 0, 0, 256]);
    assert_eq!(state.previous, current);
}

#[test]
fn stream_veto_preserves_the_other_cells_and_refreshes_the_anchor() {
    let mut state = History::default();
    let (w, h, block) = (642, 322, 32);
    let mut frame = vec![500; w * h];
    let mut plan = FramePlan {
        index: 0,
        rects: vec![],
        tiles: vec![],
        warp: None,
        compute_pixels: (w * h) as u64,
        reuse_pixels: 0,
    };
    state
        .guard_stream(&mut plan, &frame, w, h, block, 46., Geometry::default())
        .unwrap();
    let next = || FramePlan {
        index: 1,
        rects: vec![],
        tiles: vec![ReuseTile {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
            dx: 0,
            dy: 0,
            dc: 0,
            gain: 256,
            reference: None,
        }],
        warp: None,
        compute_pixels: 0,
        reuse_pixels: (w * h) as u64,
    };
    *frame.last_mut().unwrap() += 100;
    let mut first = next();
    state
        .guard_stream(&mut first, &frame, w, h, block, 46., Geometry::default())
        .unwrap();
    assert_eq!(first.compute_pixels, 4);
    assert_eq!(
        first.tiles.iter().map(|r| r.w * r.h).sum::<u32>() as usize,
        w * h - 4
    );
    assert!(
        !first
            .tiles
            .iter()
            .any(|r| r.x + r.w == w as u32 && r.y + r.h == h as u32)
    );
    let mut second = next();
    state
        .guard_stream(&mut second, &frame, w, h, block, 46., Geometry::default())
        .unwrap();
    assert_eq!(second.compute_pixels, 0);
}
