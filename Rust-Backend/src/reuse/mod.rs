//! STSR temporal prediction. Only genuine network outputs can become references.
//! Compare sampled luma on the input grid, before any lossy quantization.

mod matching;
pub(crate) use matching::*;
mod content;
mod stroke;
pub(super) use content::Content;

fn luma(rgb: &[f32], p: usize) -> f32 {
    let n = rgb.len() / 3;
    0.2126 * rgb[p] + 0.7152 * rgb[p + n] + 0.0722 * rgb[p + 2 * n]
}

#[derive(Default)]
pub(super) struct Pairs {
    previous: Vec<[f32; 2]>,
    anchors: Vec<Pair>,
    settle: u8,
}

struct Pair {
    samples: Vec<[f32; 2]>,
    correction: Vec<f32>,
    motion: f32,
}

pub(super) fn midpoint(a: f32, b: f32) -> f32 {
    ((a + b) * 0.5).clamp(0., 1.)
}

// A frame-wide mean hides moving outlines against a still background.
// Compare motion with the chosen pair, so a repeated moving pair remains
// reusable. Every sample represents 4x4 input pixels.
fn ghost_risk(current: &[[f32; 2]], reference: &[[f32; 2]], cols: usize) -> bool {
    let rows = current.len() / cols;
    let mut active = 0;
    let mut stripe = vec![0u8; cols.div_ceil(10)];
    for (y, (row, key)) in current
        .chunks_exact(cols)
        .zip(reference.chunks_exact(cols))
        .enumerate()
    {
        if y % 10 == 0 {
            stripe.fill(0);
        }
        let height = (rows - y / 10 * 10).min(10);
        for ((a, b), count) in row.chunks(10).zip(key.chunks(10)).zip(&mut stripe) {
            let edges = a
                .iter()
                .zip(b)
                .filter(|([x, y], [u, v])| ((x - y) - (u - v)).abs() > 0.10)
                .count();
            active += edges;
            *count += edges as u8;
            // Count lower-contrast outlines too. Scale the local motion
            // threshold for partial 40x40 cells at the right and bottom.
            if *count as usize * 6 >= a.len() * height || active * 250 > current.len() {
                return true;
            }
        }
    }
    false
}

impl Pairs {
    /// Bound the current motion with an unblended halo. Keep the global
    /// search for large changes and for the first pair of every shot.
    pub(super) fn strip(&self, w: usize, width: usize) -> Option<usize> {
        if self.anchors.is_empty() {
            return None;
        }
        let mut energy = 0.;
        let mut left = w;
        let mut right = 0;
        let cols = (w + 1) / 4;
        for (i, &[a, b]) in self.previous.iter().enumerate() {
            energy += (a - b).powi(2);
            if (a - b).abs() > 0.06 {
                let x = 4 * (i % cols);
                left = left.min(x);
                right = right.max(x + 4);
            }
        }
        if right == 0 || energy > 0.04 * 0.04 * self.previous.len() as f32 {
            return None;
        }
        let start = ((left + right).saturating_sub(width) / 2 + 16) / 32 * 32;
        let start = start.min(w - width);
        if start > 0 && left < start + 64 || start + width < w && right + 64 > start + width {
            return None;
        }
        Some(start)
    }

    pub fn predict(&mut self, a: &[f32], b: &[f32], w: usize, limit: f32) -> Option<Vec<f32>> {
        self.previous.clear();
        for y in (2..a.len() / 3 / w).step_by(4) {
            for x in (2..w).step_by(4) {
                let p = y * w + x;
                self.previous.push([luma(a, p), luma(b, p)]);
            }
        }
        if self.previous.is_empty() {
            return None;
        }
        // Re-establish a quiet reference after motion stops. Wait past the
        // common two duplicate pairs in animation, avoiding a refresh per cel.
        let moving = self
            .previous
            .iter()
            .map(|[x, y]| (x - y).powi(2))
            .sum::<f32>()
            > self.previous.len() as f32 * 0.00025;
        let settled = !moving && self.settle == 1;
        self.settle = if moving {
            3
        } else {
            self.settle.saturating_sub(1)
        };
        let (best, cost) = self
            .anchors
            .iter()
            .map(|anchor| {
                let mut sum = 0.;
                for (&[x, y], &[u, v]) in self.previous.iter().zip(&anchor.samples) {
                    // Give changes in motion more weight than slow exposure drift.
                    sum += ((x - y) - (u - v)).powi(2) + ((x + y - u - v) * 0.025).powi(2);
                }
                (anchor, sum / self.previous.len() as f32)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        if settled
            && self
                .previous
                .iter()
                .zip(&best.samples)
                .map(|(cur, key)| (cur[0] - key[0]).powi(2))
                .sum::<f32>()
                > self.previous.len() as f32 * limit.min(0.001)
        {
            // A quiet reference from before the move can otherwise beat
            // the new scene on codec noise alone.
            self.anchors.clear();
            return None;
        }
        let cols = (w + 1) / 4;
        if refresh(cost.into(), 1, limit.into()) || ghost_risk(&self.previous, &best.samples, cols) {
            return None;
        }
        // Attenuate detail that belonged to an occluded object. Retain the
        // network's treatment of stable boundaries and small source noise.
        let mut out = best.correction.clone();
        let h = a.len() / 3 / w;
        let rows = (h + 1) / 4;
        let confidence: Vec<f32> = self
            .previous
            .iter()
            .zip(&best.samples)
            .map(|([x, y], [u, v])| (1.25 - 8. * (x + y - u - v).abs()).clamp(0., 1.))
            .collect();
        for (y, ((dst, src0), src1)) in out
            .chunks_exact_mut(w)
            .zip(a.chunks_exact(w))
            .zip(b.chunks_exact(w))
            .enumerate()
        {
            let row = ((y % h) / 4).min(rows - 1) * cols;
            for (x, correction) in dst.chunks_mut(4).enumerate() {
                let gain = confidence[row + x.min(cols - 1)];
                for (j, value) in correction.iter_mut().enumerate() {
                    let p = 4 * x + j;
                    *value = (midpoint(src0[p], src1[p]) + gain * *value).clamp(0., 1.);
                }
            }
        }
        Some(out)
    }

    pub fn update(&mut self, a: &[f32], b: &[f32], output: &[f32]) {
        let key = Pair {
            samples: self.previous.clone(),
            correction: a
                .iter()
                .zip(b)
                .zip(output)
                .map(|((&x, &y), &v)| v - midpoint(x, y))
                .collect(),
            motion: self.previous.iter().map(|[x, y]| (x - y).powi(2)).sum(),
        };
        // Keep the quieter reference as well as the most recent full pair.
        if self.anchors.len() == 2 {
            let discard = usize::from(self.anchors[0].motion <= self.anchors[1].motion);
            self.anchors.swap_remove(discard);
        }
        self.anchors.push(key);
    }
}

#[derive(Default)]
pub(super) struct Patch {
    samples: Vec<f32>,
    sensitivity: f32,
    age: u8,
    key: Vec<f32>,
    detail: Vec<f32>,
    pub correction: Vec<f32>,
    reg: stroke::Stroke,
}

impl Patch {
    // The running blend contains this tile's previous prediction. Remove only
    // that contribution, even when a neighbouring tile is still in focus.
    pub fn bypass(&mut self, blended: &mut [f32], pitch: usize, origin: usize, side: usize) {
        if self.correction.is_empty() {
            return;
        }
        let plane = blended.len() / 3;
        for (c, old) in self.correction.chunks_exact(side * side).enumerate() {
            for (j, row) in old.chunks_exact(side).enumerate() {
                let p = c * plane + origin + pitch * j;
                for (v, part) in blended[p..p + side].iter_mut().zip(row) {
                    *v -= part;
                }
            }
        }
        *self = Self::default();
    }

    // Neighbours in a feathered overlap can be different ages. Remember
    // the actual input for each prediction, never the last blended frame.
    pub fn remember(&mut self, src: &[f32], w: usize, origin: usize, side: usize) {
        self.key.clear();
        for y in 0..side {
            self.key
                .extend((0..side).map(|x| luma(src, origin + y * w + x)));
        }
    }

    // Measure the model's contribution in each 32 px cell, with the same
    // feathering as the output. Flat source noise gets little priority.
    pub fn measure_detail(&mut self, side: usize) {
        let width = side / 4;
        self.detail.clear();
        self.reg = stroke::Stroke::fit(&self.key, &self.correction, side);
        for y in (0..width).step_by(8) {
            for x in (0..width).step_by(8) {
                let (mut lo, mut hi) = (1f32, 0f32);
                for j in y..y + 8 {
                    for &u in &self.samples[j * width + x..j * width + x + 8] {
                        lo = lo.min(u);
                        hi = hi.max(u);
                    }
                }
                let mut energy = 0.;
                for j in (8 * y + 2..8 * y + 64).step_by(4) {
                    for k in (8 * x + 2..8 * x + 64).step_by(4) {
                        energy += luma(&self.correction, j * 2 * side + k).powi(2);
                    }
                }
                self.detail.push(energy / 256. * (32. * (hi - lo)).min(1.));
            }
        }
    }

    pub fn reject_motion(
        &self,
        src: &[f32],
        w: usize,
        origin: usize,
        wx: &[f32],
        wy: &[f32],
        dst: &mut [f32],
    ) {
        let side = wx.len() / 2;
        // Include two source pixels on each side of a moving outline.
        let mut delta = vec![0f32; side * side];
        for (y, row) in delta.chunks_exact_mut(side).enumerate() {
            for (x, d) in row.iter_mut().enumerate() {
                *d = self.key[y * side + x] - luma(src, origin + y * w + x);
            }
        }
        let n = src.len() / 3;
        let start = 4 * (origin / w) * w + 2 * (origin % w);
        let mut row = vec![0f32; side + 4];
        let mut quiet = vec![0f32; 2 * side];
        for y in 0..side {
            row.fill(0.);
            quiet.fill(0.);
            for j in y.saturating_sub(2)..(y + 3).min(side) {
                for (m, &d) in row[2..].iter_mut().zip(&delta[j * side..(j + 1) * side]) {
                    *m = m.max(d.abs());
                }
            }
            for (x, window) in row.windows(5).enumerate() {
                let change = window.iter().copied().fold(0f32, f32::max);
                if change <= 0.015 {
                    // Dampen local noise, preserving global exposure changes.
                    // Fade this adjustment out before motion rejection starts.
                    if y >= 2 && y + 2 < side && x >= 2 && x + 2 < side {
                        let p = y * side + x;
                        let above = p - 2 * side;
                        let below = p + 2 * side;
                        let low = 0.25
                            * (delta[above - 2]
                                + delta[above + 2]
                                + delta[below - 2]
                                + delta[below + 2]);
                        let value = (delta[p] - low) * 0.5 * ((0.015 - change) / 0.006).min(1.);
                        quiet[2 * x] = value;
                        quiet[2 * x + 1] = value;
                    }
                    continue;
                }
                // A faint dark stroke can shift several pixels while its
                // absolute luma change stays below the usual motion ramp.
                let shadow = (2. - 7. * self.key[y * side + x]).clamp(0., 1.);
                let gain = ((change - 0.015) * (24. + 48. * shadow)).min(1.);
                let z = self.reg.predict(src, origin + y * w + x, w);
                // Each correction already includes this tile's feathering
                // weights. Keep both caches intact for a returning feature.
                for c in 0..3 {
                    let p = start + 4 * (y * w + c * n) + 2 * x;
                    let q = 4 * (c * side + y) * side + 2 * x;
                    for (u, (i, j)) in [(p, q), (p + 2 * w, q + 2 * side)].into_iter().enumerate() {
                        dst[i] +=
                            gain * (z[2 * u] * wx[2 * x] * wy[2 * y + u] - self.correction[j]);
                        dst[i + 1] += gain
                            * (z[2 * u + 1] * wx[2 * x + 1] * wy[2 * y + u]
                                - self.correction[j + 1]);
                    }
                }
            }
            // Apply the same luma change to all planes in contiguous rows.
            for (d, &weight) in quiet.iter_mut().zip(wx) {
                *d *= weight;
            }
            for plane in 0..3 {
                for u in 0..2 {
                    let p = start + 4 * (y * w + plane * n) + 2 * w * u;
                    let weight = wy[2 * y + u];
                    for (o, d) in dst[p..p + 2 * side].iter_mut().zip(&quiet) {
                        *o += d * weight;
                    }
                }
            }
        }
    }

    pub fn refresh(
        &mut self,
        input: &[&[f32]],
        stride: usize,
        offset: usize,
        side: usize,
        limit: f32,
    ) -> bool {
        let (samples, cost) = self.change(input, stride, offset, side);
        if refresh(cost.into(), samples.len(), limit.into()) {
            self.samples = samples;
            true
        } else {
            false
        }
    }

    pub fn change(
        &self,
        input: &[&[f32]],
        stride: usize,
        offset: usize,
        side: usize,
    ) -> (Vec<f32>, f32) {
        let mut samples = Vec::with_capacity(input.len() * side * side / 16);
        for frame in input {
            for y in (2..side).step_by(4) {
                for x in (2..side).step_by(4) {
                    samples.push(luma(frame, offset + y * stride + x));
                }
            }
        }
        let sum: f32 = samples
            .iter()
            .zip(&self.samples)
            .map(|(x, y)| (x - y).powi(2))
            .sum();
        let cost = if self.samples.is_empty() {
            f32::INFINITY
        } else {
            sum * self.sensitivity.max(1.)
        };
        (samples, cost)
    }

    // A moving outline can be much smaller than a diffusion tile. Check
    // 32×32 px cells on the existing quarter-resolution luma grid before
    // spending the frame budget. Compare against the last true inference.
    fn local_motion(&self, current: &[f32], limit: f32) -> (bool, f32) {
        let width = current.len().isqrt();
        if width < 8 {
            return (false, 0.);
        }
        let mut outline = 0.;
        let mut strokes = 0f32;
        let mut peak = 0f32;
        let delta = |p: usize| current[p] - self.samples[p];
        // The quarter-resolution samples straddle a line at about the
        // middle spatial frequencies of a 2x output. Clip each cell's
        // influence so one noisy edge cannot outrank an entire contour.
        for y in (0..width).step_by(8) {
            for x in (0..width).step_by(8) {
                let mut error = 0.;
                let mut absolute = 0.;
                let mut band = 0.;
                for j in y..y + 8 {
                    for k in x..x + 8 {
                        let p = j * width + k;
                        let d = delta(p);
                        let around = delta(j * width + k.saturating_sub(1))
                            + delta(j * width + (k + 1).min(width - 1))
                            + delta(j.saturating_sub(1) * width + k)
                            + delta((j + 1).min(width - 1) * width + k);
                        error += d * d;
                        absolute += d.abs();
                        band += (d - 0.25 * around).powi(2);
                    }
                }
                let i = (y / 8) * (width / 8) + x / 8;
                if let Some(&detail) = self.detail.get(i) {
                    // A small change can redraw fine lines. Saturate the
                    // weight before gross motion dominates the ranking.
                    strokes += detail * (absolute / (64. * 0.006)).min(1.).sqrt();
                }
                peak = peak.max(error / 64.);
                outline += (band / 64.).min(0.012) + 0.4 * (error / 64.).min(0.012);
            }
        }
        let motion_limit = limit.max(0.0001);
        let force = peak > motion_limit * 2.25 && (limit <= 0.0002 || outline > 12. * motion_limit);
        (force, strokes / self.detail.len().max(1) as f32)
    }

    // Charge the cheapest tiles to a frame-wide error budget. The local
    // ceiling still forces refreshes on isolated motion or disocclusions.
    pub fn select(anchors: &mut [Self], changes: Vec<(Vec<f32>, f32)>, limit: f32) -> Vec<bool> {
        // Empty sample sets are spatial bypasses, including at a cut.
        let mut refresh: Vec<_> = changes
            .iter()
            .map(|(samples, _)| !samples.is_empty())
            .collect();
        let mut order: Vec<_> = (0..changes.len()).filter(|&i| refresh[i]).collect();
        let Some(&first) = order.first() else {
            return refresh;
        };
        let per_tile = limit * changes[first].0.len() as f32;
        let mut remaining = per_tile * order.len() as f32;
        order.sort_unstable_by(|&a, &b| changes[a].1.total_cmp(&changes[b].1).then(a.cmp(&b)));
        // Reserve at most one extra prediction for the most fragile
        // contour. Motion and disocclusion checks are not capped.
        let mut strongest = 0.015 * limit.max(0.).sqrt();
        let mut priority = None;
        for i in order {
            let cost = changes[i].1;
            if cost > remaining || cost > per_tile * 8. {
                break;
            }
            if cost > 0. {
                let (force, risk) = anchors[i].local_motion(&changes[i].0, limit);
                if force {
                    continue;
                }
                // A skipped edge can remain just below threshold indefinitely.
                // Boost only measurable changes, capped after 48 skipped frames.
                let risk = risk * (1. + f32::from(anchors[i].age.min(48)) / 32.);
                if risk > strongest {
                    priority = Some(i);
                    strongest = risk;
                }
            }
            refresh[i] = false;
            remaining -= cost;
        }
        if let Some(i) = priority {
            refresh[i] = true;
        }
        for (i, (samples, _)) in changes.into_iter().enumerate() {
            if refresh[i] {
                anchors[i].samples = samples;
                anchors[i].age = 0;
            } else if !samples.is_empty() {
                anchors[i].age = anchors[i].age.saturating_add(1);
            }
        }
        refresh
    }

    // Diffusion can add strong texture to an almost flat tile. For those
    // tiles a small input difference is a poor predictor of output stability.
    // Tighten the match when model detail exceeds 15% of the input contrast.
    pub fn calibrate(
        &mut self,
        predicted: &[f32],
        base: &[Vec<f32>],
        pitch: usize,
        origin: usize,
        side: usize,
        first: usize,
    ) {
        let samples = &self.samples[first * (self.samples.len() / base.len())..];
        let mean = samples.iter().sum::<f32>() / samples.len() as f32;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / samples.len() as f32;
        let (mut sum, mut sq, mut n) = (0., 0., 0.);
        for (dst, src) in predicted
            .chunks_exact(3 * side * side)
            .zip(base)
            .skip(first)
        {
            for y in (2..side).step_by(4) {
                for x in (2..side).step_by(4) {
                    let d = luma(dst, y * side + x) - luma(src, origin + y * pitch + x);
                    sum += d;
                    sq += d * d;
                    n += 1.;
                }
            }
        }
        let added = sq / n - (sum / n).powi(2);
        // High contrast does not shield generated texture from source noise.
        let contrast = if base.len() == 1 { var.min(0.01) } else { var };
        self.sensitivity = added / (0.15 * 0.15 * contrast.max(1e-5));
    }
}

// At a cut, retain the window length of the reference model but discard
// any old patch corrections, even with a very loose matching threshold.
pub(super) fn scene(input: &[&[f32]], prev: &mut Vec<f32>, threshold: f32) -> Option<usize> {
    let step = (input[0].len() / 8192).max(1);
    let mut cut = None;
    for (i, frame) in input.iter().enumerate() {
        let mut error = 0.;
        let len = frame.len().div_ceil(step);
        if prev.is_empty() {
            prev.extend(frame.iter().step_by(step));
        } else {
            for (v, &q) in prev.iter_mut().zip(frame.iter().step_by(step)) {
                error += (*v - q).abs();
                *v = q;
            }
            if refresh(error.into(), len, threshold.into()) {
                cut = Some(i);
            }
        }
    }
    cut
}

// A cut can split a window. After emitting its real predictions, pad the
// prefix of the cache with the first reference from the newest shot. Keep
// each tile and the blended residual in sync for later partial refreshes.
pub(super) fn retain_scene(
    start: usize,
    anchors: &mut [Patch],
    blended: &mut [Vec<f32>],
    details: &mut [Detail],
) {
    for patch in anchors {
        for buf in [&mut patch.samples, &mut patch.correction] {
            let stride = buf.len() / blended.len();
            for i in 0..start {
                buf.copy_within(start * stride..(start + 1) * stride, i * stride);
            }
        }
    }
    let (old, new) = blended.split_at_mut(start);
    for row in old {
        row.copy_from_slice(&new[0]);
    }
    if !details.is_empty() {
        let (old, new) = details.split_at_mut(start);
        for detail in old {
            detail.key.copy_from_slice(&new[0].key);
            detail.slope = new[0].slope;
        }
    }
}

/// Model-driven edge prediction for changed pixels within a reused tile.
/// Keep the network's residual on stable lines. In motion, transfer its
/// measured sharpening strength to the current edge instead of leaving a ghost.
#[derive(Default)]
pub(super) struct Detail {
    key: Vec<f32>,
    slope: f32,
}

fn laplacian(y: &[f32], p: usize, w: usize) -> f32 {
    4. * y[p] - (y[p - 1] + y[p + 1] + y[p - w] + y[p + w])
}

impl Detail {
    pub fn update(&mut self, src: &[f32], w: usize, origin: usize, side: usize) {
        let n = src.len() / 3;
        self.key.resize(n, 0.);
        for i in 0..side {
            let p = origin + i * w;
            self.key[p..p + side].copy_from_slice(&src[n + p..n + p + side]);
        }
    }

    pub fn apply(&mut self, src: &[f32], w: usize, dst: &mut [f32], residual: &[f32], full: bool) {
        let n = src.len() / 3;
        let h = n / w;
        // Green is the strongest luma component. Fit once at a full refresh
        // and share the achromatic correction across all output channels.
        let image = &src[n..2 * n];
        if full {
            let (mut dot, mut energy) = (0., 0.001);
            for y in (2..h - 1).step_by(4) {
                for x in (2..w - 1).step_by(4) {
                    let d = laplacian(image, y * w + x, w);
                    let p = 4 * n + y * 4 * w + 2 * x;
                    let a = residual[p]
                        + residual[p + 1]
                        + residual[p + 2 * w]
                        + residual[p + 2 * w + 1];
                    dot += d * a * 0.25;
                    energy += d * d;
                }
            }
            self.slope = (dot / energy).clamp(0., 0.25);
            return;
        }
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let delta = (image[i] - self.key[i]).abs();
                if delta <= 0.015 {
                    continue;
                }
                let gain = ((delta - 0.015) * 24.).min(1.);
                let detail = self.slope * laplacian(image, i, w);
                let p = y * 4 * w + 2 * x;
                for c in 0..3 {
                    let j = p + c * n * 4;
                    for q in [j, j + 1, j + 2 * w, j + 2 * w + 1] {
                        dst[q] += gain * (detail - residual[q]);
                    }
                }
            }
        }
    }
}

pub(super) fn bilinear(
    input: &[f32],
    n: usize,
    height: usize,
    out: &mut [f32],
    correction: Option<&[f32]>,
) {
    if out.len() == input.len() * 16 {
        // REDS4 windows have a 4x residual. Preserve half-pixel centres at
        // the real input boundary, without interpolating across tile seams.
        let axis = |p: usize, len: usize| {
            let f = ((p as f32 + 0.5) * 0.25 - 0.5).max(0.);
            let i = f as usize;
            (i, (i + 1).min(len - 1), f.fract())
        };
        let xs: Vec<_> = (0..4*n).map(|x| axis(x, n)).collect();
        for (y, row) in out.chunks_exact_mut(4*n).enumerate() {
            let (a,b,fy) = axis(y % (4*height), height);
            let base = y / (4*height) * n * height;
            for (x, &(l,r,fx)) in xs.iter().enumerate() {
                let sample = |j| input[base+j*n+l]*(1.-fx) + input[base+j*n+r]*fx;
                row[x] = sample(a)*(1.-fy) + sample(b)*fy
                    + correction.map_or(0., |c| c[y*4*n+x]);
            }
        }
        return;
    }
    let width = n * 2;
    let size = width * height * 2;
    let plane = |ch: usize, up: &mut [f32]| {
        let plane = &input[ch * (size / 4)..(ch + 1) * (size / 4)];
        let mut line = vec![0.; width];
        let mut prev = vec![0.; width];
        let zero = vec![0.; width * 2];
        let extra = |offset: usize, count: usize| {
            let p = ch * size + offset;
            correction.map_or(&zero[..count], |v| &v[p..p + count])
        };
        for (y, row) in plane.chunks_exact(n).enumerate() {
            for x in 0..n {
                line[2 * x] = row[x] * 0.75 + row[x.saturating_sub(1)] * 0.25;
                line[2 * x + 1] = row[x] * 0.75 + row[(x + 1).min(n - 1)] * 0.25;
            }
            if y == 0 {
                let d = extra(0, width);
                for j in 0..width {
                    up[j] = line[j] + d[j];
                }
            } else {
                let p = (2 * y - 1) * width;
                let (a, b) = up[p..p + 2 * width].split_at_mut(width);
                let (da, db) = extra(p, 2 * width).split_at(width);
                for j in 0..width {
                    a[j] = prev[j] * 0.75 + line[j] * 0.25 + da[j];
                    b[j] = line[j] * 0.75 + prev[j] * 0.25 + db[j];
                }
            }
            std::mem::swap(&mut line, &mut prev);
        }
        let d = extra(size - width, width);
        for j in 0..width {
            up[size - width + j] = prev[j] + d[j];
        }
    };
    let planes = out.chunks_exact_mut(size).enumerate();
    if size < 3840 * 1080 {
        for (ch, up) in planes {
            plane(ch, up);
        }
    } else {
        std::thread::scope(|scope| {
            for (ch, up) in planes {
                scope.spawn(move || plane(ch, up));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypass_keeps_neighbour_weights_and_forces_fresh_detail_on_return() {
        let mut patch = Patch {
            samples: vec![0.25],
            correction: vec![0.125; 12],
            ..Patch::default()
        };
        let mut blend = vec![0.375; 3 * 4 * 4];
        patch.bypass(&mut blend, 4, 5, 2);
        patch.bypass(&mut blend, 4, 5, 2);
        for plane in blend.as_chunks::<16>().0 {
            for (i, &v) in plane.iter().enumerate() {
                assert_eq!(
                    v,
                    if [5, 6, 9, 10].contains(&i) {
                        0.25
                    } else {
                        0.375
                    }
                );
            }
        }
        assert!(patch.correction.is_empty());
        assert!(patch.change(&[&[0.25; 48]], 4, 0, 4).1.is_infinite());
    }

    #[test]
    fn skipped_fields_never_consume_the_refresh_budget_even_at_a_cut() {
        let mut tiles = [Patch::default(), Patch::default()];
        assert_eq!(
            Patch::select(
                &mut tiles,
                vec![(vec![0.25], f32::INFINITY), (vec![], 0.)],
                -1.
            ),
            [true, false]
        );
        assert_eq!(
            Patch::select(
                &mut tiles,
                vec![(vec![], 0.), (vec![0.25], f32::INFINITY)],
                -1.
            ),
            [false, true]
        );
        assert_eq!(
            Patch::select(&mut tiles, vec![(vec![], 0.), (vec![0.25], 0.)], 0.001),
            [false, false]
        );
        assert_eq!(
            Patch::select(&mut tiles, vec![(vec![], 0.); 2], -1.),
            [false, false]
        );
    }

    #[test]
    fn skipped_detail_eventually_refreshes_but_unchanged_input_never_does() {
        let mut tiles = [Patch {
            samples: vec![0.25; 64],
            detail: vec![0.00035],
            ..Patch::default()
        }];
        let step = |tiles: &mut [Patch], x: f32, cost| {
            Patch::select(tiles, vec![(vec![x; 64], cost)], 0.001)[0]
        };
        assert!(!step(&mut tiles, 0.255, 0.0016));
        assert!((0..48).any(|_| step(&mut tiles, 0.255, 0.0016)));
        assert!(!step(&mut tiles, 0.25, 0.0016));
        for _ in 0..300 {
            assert!(!step(&mut tiles, 0.255, 0.));
        }
    }

    #[test]
    fn frame_budget_keeps_unchanged_keys_and_bounds_local_error() {
        let mut tiles: Vec<_> = (0..10).map(|_| Patch::default()).collect();
        let changes = |cost| {
            (0..10)
                .map(|i| (vec![i as f32], if i == 3 { cost } else { 0. }))
                .collect()
        };
        assert_eq!(Patch::select(&mut tiles, changes(6.), 1.), vec![false; 10]);
        let selected = Patch::select(&mut tiles, changes(9.), 1.);
        assert!(selected[3] && tiles[3].samples == [3.] && tiles[1].samples.is_empty());
        assert_eq!(Patch::select(&mut tiles, changes(0.), -1.), vec![true; 10]);
        let changes = vec![(vec![1.], 1.5); 10];
        assert_eq!(
            Patch::select(&mut tiles, changes, 1.)
                .into_iter()
                .filter(|&v| v)
                .count(),
            4
        );
    }

    #[test]
    fn refreshing_one_tile_cannot_validate_an_old_neighbour() {
        let mut src = vec![0.; 3 * 16 * 16];
        let mut old = Patch {
            correction: vec![0.125; 12 * 12 * 12],
            ..Patch::default()
        };
        old.remember(&src, 16, 0, 12);
        src[16 * 16 + 8 * 16 + 8] = 1.;
        let mut fresh = Patch {
            correction: vec![0.25; 12 * 12 * 12],
            ..Patch::default()
        };
        fresh.remember(&src, 16, 4, 12);
        let mut frame = vec![0.375; 12 * 16 * 16];
        fresh.reject_motion(&src, 16, 4, &[1.; 24], &[1.; 24], &mut frame);
        old.reject_motion(&src, 16, 0, &[1.; 24], &[1.; 24], &mut frame);
        for p in frame.as_chunks::<1024>().0 {
            assert_eq!(p[16 * 32 + 16], 0.25);
            assert_eq!(p[17 * 32 + 21], 0.25);
            assert_eq!(p[17 * 32 + 22], 0.375);
        }
        src.fill(0.);
        frame.fill(0.375);
        old.reject_motion(&src, 16, 0, &[1.; 24], &[1.; 24], &mut frame);
        assert!(frame.iter().all(|&v| v == 0.375));
        assert!(old.correction.iter().all(|&v| v == 0.125));
    }

    #[test]
    fn a_faint_moving_dark_line_does_not_leave_a_second_contour() {
        let mut old = vec![0.17; 3 * 16 * 16];
        let mut src = old.clone();
        for row in old.as_chunks_mut::<16>().0 {
            row[6] = 0.137;
        }
        for row in src.as_chunks_mut::<16>().0 {
            row[8] = 0.137;
        }
        let mut tile = Patch {
            correction: vec![0.; 3 * 32 * 32],
            ..Patch::default()
        };
        tile.remember(&old, 16, 0, 16);
        for row in tile.correction.as_chunks_mut::<32>().0 {
            row[12] = -0.08;
            row[2] = -0.04;
        }
        let mut residual = tile.correction.clone();
        tile.reject_motion(&src, 16, 0, &[1.; 32], &[1.; 32], &mut residual);
        for row in residual.as_chunks::<32>().0 {
            assert_eq!(row[12], 0.);
            assert_eq!(row[2], -0.04);
        }
    }

    #[test]
    fn small_texture_fluctuations_are_damped_but_exposure_is_preserved() {
        let mut tile = Patch {
            correction: vec![0.; 3 * 32 * 32],
            ..Patch::default()
        };
        let mut input = vec![0.5; 3 * 16 * 16];
        tile.remember(&input, 16, 0, 16);
        let mut adjustment = vec![0.; 3 * 32 * 32];
        input.fill(0.508);
        tile.reject_motion(&input, 16, 0, &[1.; 32], &[1.; 32], &mut adjustment);
        assert!(adjustment.iter().all(|&v| v == 0.));
        input.fill(0.5);
        for plane in input.as_chunks_mut::<256>().0 {
            plane[7 * 16 + 7] = 0.508;
        }
        tile.reject_motion(&input, 16, 0, &[0.5; 32], &[1.; 32], &mut adjustment);
        for plane in adjustment.as_chunks::<1024>().0 {
            assert!((plane[14 * 32 + 14] + 0.002).abs() < 1e-6);
            assert_eq!(plane[4 * 32 + 4], 0.);
        }
    }

    #[test]
    fn fine_detail_matters_more_than_flat_source_noise() {
        let mut patch = Patch {
            samples: vec![0.25; 64],
            correction: vec![0.; 3 * 64 * 64],
            ..Patch::default()
        };
        for i in (0..64).step_by(2) {
            patch.samples[i] = 0.75;
            patch.correction[64 * 64 + (8 * (i / 8) + 2) * 64 + 8 * (i % 8) + 2] = 0.4;
        }
        patch.measure_detail(32);
        let noisy = patch.samples.iter().map(|s| s + 0.005).collect::<Vec<_>>();
        assert!(patch.local_motion(&noisy, 0.003).1 > 1e-8);
        assert_eq!(patch.local_motion(&patch.samples, 0.003), (false, 0.));
        let mut other = Patch {
            samples: patch.samples.clone(),
            detail: patch.detail.clone(),
            ..Patch::default()
        };
        other.detail[0] *= 2.;
        let mut patches = [other, patch];
        assert_eq!(
            Patch::select(&mut patches, vec![(noisy, 0.0016); 2], 0.003),
            [true, false]
        );
        let patch = &mut patches[1];
        patch.samples.fill(0.25);
        patch.measure_detail(32);
        assert_eq!(patch.local_motion(&[0.255; 64], 0.003), (false, 0.));
    }

    #[test]
    fn widespread_changed_detail_beats_one_strong_outlier() {
        let patch = |detail| Patch {
            samples: vec![0.25; 256],
            detail,
            ..Patch::default()
        };
        let mut tiles = [patch(vec![0.003, 0., 0., 0.]), patch(vec![0.0015; 4])];
        let change = (vec![0.255; 256], 256. * 0.005 * 0.005);
        assert_eq!(
            Patch::select(&mut tiles, vec![change; 2], 0.001),
            [false, true]
        );
    }

    #[test]
    fn diffusion_motion_cannot_hide_in_a_quiet_tile() {
        // Same squared error, either spread over 128 px or concentrated
        // in a single 32 px region at the bottom-right edge.
        let mut tiles = [Patch::default(), Patch::default()];
        for tile in &mut tiles {
            tile.samples = vec![0.; 32 * 32];
        }
        let mut moving = vec![0.; 32 * 32];
        for row in moving.chunks_mut(32).skip(24) {
            row[24..].fill(0.04);
        }
        let quiet = vec![0.01; 32 * 32];
        let cost = 0.01 * 0.01 * 1024.;
        let changes = vec![(moving.clone(), cost), (quiet, cost)];
        assert_eq!(Patch::select(&mut tiles, changes, 0.00016), [true, false]);
        assert_eq!(tiles[0].samples, moving);
        assert!(tiles[1].samples.iter().all(|&x| x == 0.));
        let same = vec![(moving, 0.), (vec![0.; 32 * 32], 0.)];
        assert_eq!(Patch::select(&mut tiles, same, 0.00016), [false, false]);
    }

    #[test]
    fn fourfold_residual_keeps_planes_and_half_pixel_centres() {
        let mut out = [0.;96];
        bilinear(&[0.,1.,2.,2.,3.,3.], 2, 1, &mut out, Some(&[1.;96]));
        assert_eq!(&out[..8], &[1.,1.,1.125,1.375,1.625,1.875,2.,2.]);
        assert_eq!(&out[32..64], &[3.;32]);
        assert_eq!(&out[64..], &[4.;32]);
    }

    #[test]
    fn bilinear_clamps_edges_and_separates_planes() {
        let mut output = [0.; 32];
        bilinear(&[0., 1., 2., 3., 1., 1., 1., 1.], 2, 2, &mut output, None);
        assert_eq!(&output[..4], &[0., 0.25, 0.75, 1.]);
        assert_eq!(&output[4..8], &[0.5, 0.75, 1.25, 1.5]);
        assert!(output[16..].iter().all(|&v| v == 1.));
        let mut fused = [0.; 32];
        let corrections = std::array::from_fn::<_, 32, _>(|i| i as f32);
        bilinear(
            &[0., 1., 2., 3., 1., 1., 1., 1.],
            2,
            2,
            &mut fused,
            Some(&corrections),
        );
        for i in 0..32 {
            assert_eq!(fused[i], output[i] + corrections[i]);
        }
    }

    #[test]
    fn patch_tests_against_last_evaluation_not_last_input() {
        let mut patch = Patch::default();
        let src = [0.1; 48];
        assert!(patch.refresh(&[&src], 4, 0, 4, 0.01));
        assert!(!patch.refresh(&[&[0.18; 48]], 4, 0, 4, 0.01));
        assert!(patch.refresh(&[&[0.25; 48]], 4, 0, 4, 0.01));
    }

    #[test]
    fn diffusion_texture_tightens_a_flat_tile_match() {
        let mut patch = Patch::default();
        let src = [0.5; 48];
        assert!(patch.refresh(&[&src], 4, 0, 4, 0.001));
        let mut output = [0.5; 3 * 64];
        output[2 * 8 + 2 + 64] += 0.1;
        patch.calibrate(&output, &[vec![0.5; 3 * 64]], 8, 0, 8, 0);
        assert!(!patch.refresh(&[&src], 4, 0, 4, 0.001));
        assert!(patch.refresh(&[&[0.51; 48]], 4, 0, 4, 0.001));
    }

    #[test]
    fn scene_checks_inside_a_window_and_across_windows() {
        let mut previous = Vec::new();
        let dark = [0.; 48];
        let light = [1.; 48];
        assert_eq!(scene(&[&dark, &dark], &mut previous, 0.2), None);
        assert_eq!(scene(&[&dark, &light], &mut previous, 0.2), Some(1));
        assert_eq!(scene(&[&dark], &mut previous, 0.2), Some(0));
        assert_eq!(scene(&[&light, &dark, &light], &mut previous, 0.2), Some(2));
    }

    #[test]
    fn reuse_after_a_mid_window_cut_never_replays_an_old_shot() {
        let mut anchors = [Patch {
            samples: vec![0., 1., 2.],
            correction: vec![3., 4., 5., 6., 7., 8.],
            ..Patch::default()
        }];
        let mut blended = vec![vec![3., 4.], vec![5., 6.], vec![7., 8.]];
        let mut details = [0., 1., 2.].map(|slope| Detail {
            key: vec![slope],
            slope,
        });
        retain_scene(1, &mut anchors, &mut blended, &mut details);
        assert_eq!(anchors[0].samples, [1., 1., 2.]);
        assert_eq!(anchors[0].correction, [5., 6., 5., 6., 7., 8.]);
        assert_eq!(blended.concat(), anchors[0].correction);
        assert_eq!(details[0].key, [1.]);
        assert_eq!(details[0].slope, 1.);
        retain_scene(2, &mut anchors, &mut blended, &mut []);
        assert_eq!(anchors[0].samples, [2.; 3]);
        assert_eq!(blended.concat(), [7., 8., 7., 8., 7., 8.]);
    }

    #[test]
    fn changed_pixels_lose_old_detail_while_stable_lines_keep_it() {
        let mut detail = Detail::default();
        let mut source = [0.; 3 * 16];
        let correction = [0.125; 3 * 64];
        let mut result = correction;
        detail.update(&source, 4, 0, 4);
        detail.apply(&source, 4, &mut result, &correction, true);
        assert_eq!(result, correction);
        source[16 + 5] = 0.5;
        detail.apply(&source, 4, &mut result, &correction, false);
        for plane in result.as_chunks::<64>().0 {
            assert_eq!(&plane[18..22], &[0., 0., 0.125, 0.125]);
            assert_eq!(&plane[26..30], &[0., 0., 0.125, 0.125]);
        }
    }

    #[test]
    fn pair_without_luma_samples_requires_full_inference() {
        let mut refs = Pairs::default();
        let frame = [0.5; 24];
        assert!(refs.predict(&frame, &frame, 2, 0.001).is_none());
        refs.update(&frame, &frame, &frame);
        assert!(refs.predict(&frame, &frame, 2, 0.001).is_none());
    }

    #[test]
    fn motion_settling_drops_old_quiet_reference() {
        let mut refs = Pairs::default();
        let a = [0.2; 48];
        let b = [0.6; 48];
        refs.predict(&a, &a, 4, 0.001);
        refs.update(&a, &a, &a);
        assert!(refs.predict(&a, &b, 4, 0.001).is_none());
        refs.update(&a, &b, &a);
        assert!(refs.predict(&b, &b, 4, 0.001).is_some());
        assert!(refs.predict(&b, &b, 4, 0.001).is_some());
        assert!(refs.predict(&b, &b, 4, 0.001).is_none());
        assert!(refs.anchors.is_empty());
    }

    #[test]
    fn concentrated_motion_cannot_hide_in_a_quiet_background() {
        let (w, h) = (640, 400);
        let a = vec![0.1; 3 * w * h];
        let mut b = a.clone();
        // A moving dark/light boundary occupies less than half a percent
        // of the frame, but a midpoint blend would show two contours.
        for plane in b.chunks_exact_mut(w * h) {
            for y in 80..100 {
                plane[y * w + 80..y * w + 100].fill(0.5);
                plane[y * w + 120..y * w + 140].fill(0.5);
            }
        }
        let mut refs = Pairs::default();
        assert!(refs.predict(&a, &a, w, 0.001).is_none());
        refs.update(&a, &a, &a);
        assert!(refs.predict(&a, &b, w, 0.001).is_none());
        refs.update(&a, &b, &a);
        // An exact repeat of the moving pair is safe to reuse.
        assert!(refs.predict(&a, &b, w, 0.001).is_some());
    }

    #[test]
    fn low_contrast_motion_in_a_small_region_needs_inference() {
        let (w, h) = (640, 400);
        let a = vec![0.4; 3 * w * h];
        let mut b = a.clone();
        // A moving strand at only 12% contrast. Its frame-wide error
        // is smaller than the normal reuse budget.
        for plane in b.chunks_exact_mut(w * h) {
            for y in 80..120 {
                plane[y * w + 80..y * w + 88].fill(0.52);
            }
        }
        let mut refs = Pairs::default();
        refs.predict(&a, &a, w, 0.001);
        refs.update(&a, &a, &a);
        assert!(refs.predict(&a, &b, w, 0.001).is_none());
        refs.update(&a, &b, &a);
        assert!(refs.predict(&a, &b, w, 0.001).is_some());
    }

    #[test]
    fn local_pair_needs_a_full_anchor_and_a_motion_halo() {
        let (w, h) = (640, 160);
        let a = vec![0.2; 3 * w * h];
        let mut b = a.clone();
        let mut refs = Pairs::default();
        for plane in b.chunks_exact_mut(w * h) {
            for row in plane.chunks_exact_mut(w).take(40) {
                row[302..322].fill(0.4);
            }
        }
        refs.predict(&a, &b, w, 0.001);
        assert_eq!(refs.strip(w, 256), None);
        refs.update(&a, &b, &a);
        assert_eq!(refs.strip(w, 256), Some(192));
        for plane in b.chunks_exact_mut(w * h) {
            plane[2 * w + 2] = 0.7;
        }
        refs.predict(&a, &b, w, 0.001);
        assert_eq!(refs.strip(w, 256), None);
        refs.predict(&a, &a, w, 0.001);
        assert_eq!(refs.strip(w, 256), None);
    }

    #[test]
    fn scattered_moving_edges_force_a_fresh_midpoint() {
        let w = 160;
        let a = vec![0.1; 3 * w * w];
        let mut b = a.clone();
        for plane in b.chunks_exact_mut(w * w) {
            for y in (0..w).step_by(40) {
                for x in (0..w).step_by(40) {
                    plane[(y + 2) * w + x + 2] = 0.35;
                }
            }
        }
        let mut refs = Pairs::default();
        refs.predict(&a, &a, w, 0.001);
        refs.update(&a, &a, &a);
        assert!(refs.predict(&a, &b, w, 0.001).is_none());
    }

    #[test]
    fn pair_corrects_current_frame() {
        let mut pairs = Pairs::default();
        let (a, b, c) = ([0.2; 48], [0.21; 48], [0.22; 48]);
        assert!(pairs.predict(&a, &b, 4, 0.001).is_none());
        pairs.update(&a, &b, &[0.31; 48]);
        let image = pairs.predict(&b, &c, 4, 0.001).unwrap();
        assert!((image[0] - 0.32).abs() < 1e-6);
    }
}
