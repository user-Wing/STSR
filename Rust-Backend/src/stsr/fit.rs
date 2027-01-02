//! Offline motion fitting for 2x Compact SR. A reference must have been
//! computed by the model, including the neighbors used by a displaced sample.
//! Displacements use 1/16 input pixel, local isotropic scale uses Q11.
use super::*;
#[derive(Clone, Copy, Default, Debug)]
struct V {
    x: i16,
    y: i16,
}
impl V {
    fn new(x: f32, y: f32) -> V {
        V { x: (x * 16.).round().clamp(-240., 240.) as i16, y: (y * 16.).round().clamp(-240., 240.) as i16 }
    }
}
#[derive(Clone, Debug)]
pub(super) struct Field {
    src: usize,
    vectors: Vec<Cell>,
    rim: Rim,
    alt: Option<(usize, Rim)>,
}
fn solve(a: &[u16], b: &[u16], w: usize, h: usize, cx: usize, cy: usize, step: usize) -> V {
    let mut fx = 0f32;
    let mut fy = 0f32;
    let margin = 4;
    let sx = cx.saturating_sub(step / 2).clamp(margin, w - step - margin);
    let sy = cy.saturating_sub(step / 2).clamp(margin, h - step - margin);
    for r in [3usize, 2, 1, 1] {
        let dx = (fx.round() as isize).clamp((r as isize) - (sx as isize), (w - sx - step - r) as isize);
        let dy = (fy.round() as isize).clamp((r as isize) - (sy as isize), (h - sy - step - r) as isize);
        let mut xx = 0i32;
        let mut xy = 0i32;
        let mut yy = 0i32;
        let mut xt = 0i32;
        let mut yt = 0i32;
        let off = dy * w as isize + dx;
        let p = sx + sy * w;
        let st = (step / 8).max(1);
        for j in (0..step).step_by(st) {
            let k = p + j * w;
            let m = k.wrapping_add_signed(off);
            for i in (0..step).step_by(st) {
                let k = k + i;
                let m = m + i;
                let gx = (b[m + r] as i32 - b[m - r] as i32) + (a[k + r] as i32 - a[k - r] as i32);
                let gy =
                    (b[m + w * r] as i32 - b[m - w * r] as i32) + (a[k + w * r] as i32 - a[k - w * r] as i32);
                let e = a[k] as i32 - b[m] as i32;
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
                xt += gx * e;
                yt += gy * e;
            }
        }
        let xx = xx as f32 + 2048.;
        let yy = yy as f32 + 2048.;
        let xy = xy as f32;
        let (xt, yt) = (xt as f32, yt as f32);
        let k = 4. * r as f32 / (xx * yy - xy * xy);
        let rx = ((xt * yy - yt * xy) * k).clamp(-(r as f32), r as f32);
        let ry = ((yt * xx - xt * xy) * k).clamp(-(r as f32), r as f32);
        fx = dx as f32 + rx;
        fy = dy as f32 + ry;
    }
    V::new(fx, fy)
}
#[inline]
fn sample(v: &[u16], idx: usize, stride: usize, gap: usize, shift: u32, f: V) -> i32 {
    let (dx, dy) = (f.x as isize, f.y as isize);
    let (x, y) = ((dx & 15) as i32, (dy & 15) as i32);
    let j = idx.wrapping_add_signed((dy >> 4) * stride as isize + (dx >> 4) * gap as isize);
    let val = |i: usize| (v[i] >> shift) as i32;
    let row = |i: usize| val(i) * (16 - x) + if x == 0 { 0 } else { val(i + gap) * x };
    (row(j) * (16 - y) + if y == 0 { 0 } else { row(j + stride) * y } + 128) >> 8
}
fn inside(v: V, x: usize, y: usize, w: usize, h: usize) -> V {
    V {
        x: (v.x as isize).clamp(-16 * (x as isize), 16 * (w - x - 1) as isize) as i16,
        y: (v.y as isize).clamp(-16 * (y as isize), 16 * (h - y - 1) as isize) as i16,
    }
}
pub(super) fn plan(
    opt: &Args,
    src: &Source,
    luma: &[u16],
    base: usize,
    threshold: f32,
    history: f32,
    cuts: Vec<usize>,
) -> Result<Plan> {
    let (w, h, s) = (src.w, src.h, opt.stsr_block as usize);

    let step = 16usize;
    ensure!(s > 0 && s.is_multiple_of(step), "--stsr-fit requires a multiple of 16 for --stsr-block");
    let wide = opt.stsr_fit.as_deref() == Some("zoom");
    let threads = 9usize;
    let gap = opt.stsr_bridge.unwrap() as usize;
    let key_q = (threshold + 2.5).round();
    let (edge_cap, truth, factor) = (12, 6f32, 20);
    let dual = 14u64;
    let (nx, ny) = (w.div_ceil(s), h.div_ceil(s));
    let area = w * h;
    let mut refs = vec![vec![None; nx * ny]; luma.len() / area];
    let mut fields = vec![vec![None; nx * ny]; luma.len() / area];
    let mut frames = Vec::with_capacity(luma.len() / area);
    let mut source = vec![0usize; nx * ny];
    let lim = |db: f32| 1023f64.powi(2) * 10f64.powf(-0.1 * db as f64);
    let (direct, warp) = (lim(history), lim(threshold));
    let part = |t: usize| &luma[t * area..(t + 1) * area];

    // Plan the endpoints first. Intermediate cells can then choose either
    // side of the same shot without chaining predictions.
    let mut sequence = vec![];
    for pair in cuts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if b <= a {
            continue;
        }
        let mut keys: Vec<_> = (a..b).step_by(gap).collect();
        if *keys.last().unwrap() != b - 1 {
            keys.push(b - 1);
        }
        for &k in &keys {
            sequence.push((k, k, k));
        }
        for lr in keys.windows(2) {
            let (l, r) = (lr[0], lr[1]);
            for t in l + 1..r {
                sequence.push((t, l, r));
            }
        }
    }
    let mut valid = vec![vec![]; luma.len() / area];
    let mut anchors = vec![vec![]; luma.len() / area];
    for (t, left, right) in sequence {
        let key = left == right;
        let warp = if gap > 1 && key { lim(key_q) } else { warp };
        let mut dirty = vec![true; nx * ny];
        if !cuts.contains(&t) {
            let length = (nx * ny).div_ceil(threads);
            let draw = |start: usize,
                        rs: &mut [Option<bridge::Pair>],
                        fs: &mut [Option<Field>],
                        d: &mut [bool]| {
                for (q, flag) in d.iter_mut().enumerate() {
                    let i = q + start;
                    let (x, y) = (i % nx * s, i / nx * s);
                    let (cw, ch) = (s.min(w - x), s.min(h - y));
                    let (mut s0, mut s1) =
                        if key { (source[i], source[i]) } else { (anchors[left][i], anchors[right][i]) };
                    if s0.abs_diff(t) > s1.abs_diff(t) {
                        std::mem::swap(&mut s0, &mut s1);
                    }
                    let a = part(t);
                    let mut best = u64::MAX;
                    let mut choices = vec![];
                    let mut main = None;
                    for ix in 0..=usize::from(s0 != s1) {
                        let anchor = if ix == 0 { s0 } else { s1 };
                        let b = part(anchor);
                        let cap = (direct * (cw * ch) as f64) as u64;
                        if history::delta10(&a[y * w + x..], &b[y * w + x..], w, cw, ch, cap).0 <= cap {
                            if ix == 0 || best > cap {
                                rs[q] = Some(bridge::Pair::single(anchor));
                                fs[q] = None;
                                *flag = false;
                            }
                            break;
                        }
                        let limit = best.min((warp * (cw * ch) as f64) as u64);

                        let rim = Rim::bounds(i, nx, &valid[anchor], x, y, w, h, cw, ch);
                        let broad = if wide {
                            let seed = solve(a, b, w, h, x + cw / 2, y + ch / 2, 48);
                            zoom_fit(a, b, w, h, x + cw / 2, y + ch / 2, 48, seed, 5)
                        } else {
                            Cell::default()
                        };
                        let mut total = 0u64;
                        let measure = dual > 0 && s0 != s1 && ix == 0;
                        if measure {
                            choices.reserve(cw.div_ceil(step) * ch.div_ceil(step));
                            main = Some((anchor, rim));
                        }
                        let paired = ix == 1 && main.is_some();
                        let mut vectors = Vec::with_capacity(cw.div_ceil(step) * ch.div_ceil(step));
                        'cells: for j in (0..ch).step_by(step) {
                            for k in (0..cw).step_by(step) {
                                let n = (ch - j).min(step);
                                let m = (cw - k).min(step);

                                let seed = if wide {
                                    broad.project(
                                        k as i32 * 2 + step as i32 - cw as i32,
                                        j as i32 * 2 + step as i32 - ch as i32,
                                    )
                                } else {
                                    solve(a, b, w, h, x + k + step / 2, y + j + step / 2, step)
                                };
                                let mut cell =
                                    zoom_fit(a, b, w, h, x + k + step / 2, y + j + step / 2, step, seed, 2);
                                let mut subtotal = 0u64;
                                let mut plaincost = 0u64;
                                for l in j..j + n {
                                    for p in k..k + m {
                                        let z = (y + l) * w + x + p;
                                        let f = rim.limit(cell.at(p - k, l - j, step), p, l, cw, ch);
                                        let e = a[z] as i32 - sample(b, z, w, 1, 0, f);
                                        let e0 = a[z] as i32 - b[z] as i32;
                                        subtotal += (e * e) as u64;
                                        plaincost += (e0 * e0) as u64;
                                    }
                                }

                                let mut price = if plaincost <= subtotal {
                                    cell = Cell::default();
                                    plaincost
                                } else {
                                    subtotal
                                };
                                if ch >= j + step
                                    && cw >= k + step
                                    && price > 20 * (step * step) as u64
                                    && let Some(line) = edge_fit(&a[(y + j) * w + x + k..], w, step)
                                    && line.error <= (edge_cap * edge_cap) as f32
                                {
                                    let price_line =
                                        ((line.error + 4. + line.change * line.change * truth / 1024.)
                                            * factor as f32
                                            * (step * step) as f32
                                            / 16.) as u64;
                                    if price_line < price {
                                        cell.line = Some(line);
                                        price = price_line;
                                    }
                                }
                                if measure {
                                    choices.push((cell, price));
                                }
                                if paired {
                                    let (left, cost) = choices[vectors.len()];
                                    if cost <= price {
                                        price = cost;
                                        cell = left;
                                    } else {
                                        cell.second = true;
                                    }
                                }
                                total += price;
                                vectors.push(cell);
                                if total > limit && !measure {
                                    break 'cells;
                                }
                            }
                        }
                        if total <= limit {
                            let (src, ext) = if paired { main.unwrap() } else { (anchor, rim) };
                            fs[q] =
                                Some(Field { src, vectors, rim: ext, alt: paired.then_some((anchor, rim)) });
                            *flag = false;
                            best = total;

                            if !measure || total * 16 <= limit * dual {
                                break;
                            }
                        }
                    }
                }
            };
            std::thread::scope(|scope| {
                let mut jobs = refs[t]
                    .chunks_mut(length)
                    .zip(fields[t].chunks_mut(length))
                    .zip(dirty.chunks_mut(length))
                    .enumerate();
                let (_, ((r, f), d)) = jobs.next().unwrap();
                for (j, ((r, f), d)) in jobs {
                    let run = &draw;
                    scope.spawn(move || run(j * length, r, f, d));
                }
                draw(0, r, f, d);
            });
        }

        // Horizontal runs are expanded once per convolution layer on Vulkan.
        let mut rects = vec![];
        if dirty.iter().all(|d| *d) {
            rects.push(RectPlan { x: 0, y: 0, w: w as u32, h: h as u32 });
        } else {
            for y in 0..ny {
                let mut x = 0;
                while x < nx {
                    if !dirty[y * nx + x] {
                        x += 1;
                        continue;
                    }
                    let start = x;
                    while x < nx && dirty[y * nx + x] {
                        x += 1;
                    }
                    rects.push(RectPlan {
                        x: (start * s) as u32,
                        y: (y * s) as u32,
                        w: ((x * s).min(w) - start * s) as u32,
                        h: (s.min(h - y * s)) as u32,
                    });
                }
            }
        }
        for r in &rects {
            for y in (r.y as usize..(r.y + r.h) as usize).step_by(s) {
                for x in (r.x as usize..(r.x + r.w) as usize).step_by(s) {
                    let i = y / s * nx + x / s;
                    dirty[i] = true;
                    refs[t][i] = None;
                    fields[t][i] = None;
                    if key {
                        source[i] = t;
                    }
                }
            }
        }
        if key {
            anchors[t] = source.clone();
            valid[t] = dirty.clone();
        }
        let reuse: usize = dirty
            .iter()
            .enumerate()
            .filter(|(_, x)| !**x)
            .map(|(i, _)| s.min(w - i % nx * s) * s.min(h - i / nx * s))
            .sum();
        frames.push(FramePlan {
            index: base + t,
            rects,
            tiles: vec![],
            warp: None,
            compute_pixels: (area - reuse) as u64,
            reuse_pixels: reuse as u64,
        });
    }
    frames.sort_unstable_by_key(|f| f.index);
    let mut out = finish_window_plan(opt, src, base, frames, threshold, cuts, vec![], 0)?;
    out.bridge = refs;
    out.flow = fields;
    Ok(out)
}
pub(super) fn render(plan: &Plan, t: usize, src: &[Vec<u16>], output: &[Option<Vec<u8>>], buf: &mut [u8]) {
    let (w, h, s) = (plan.width, plan.height, plan.block as usize);
    let n = w * h;
    let dst: &mut [u16] = bytemuck::cast_slice_mut(buf);

    let (gain, cg) = (12i32, 8i32);
    let (sharpen, detail) = (0.75f32, 0.5f32);
    let step = 16usize;
    let (lum, uvout) = dst.split_at_mut(4 * n);
    let count = plan.flow[t].iter().filter(|q| q.is_some()).count();
    if count == 0 {
        return;
    }
    let nthread = 11usize.min(count.div_ceil(6)).max(1);
    let rows = h.div_ceil(s).div_ceil(nthread) * s;
    let draw = |first: usize, lum: &mut [u16], uvout: &mut [u16]| {
        for (i, entry) in plan.flow[t].iter().enumerate().skip(first / s * plan.nx).take(rows / s * plan.nx) {
            let Some(field) = entry else { continue };
            let (x, y) = (i % plan.nx * s, i / plan.nx * s);
            let (cw, ch) = (s.min(w - x), s.min(h - y));
            let z = &src[t];
            let get = |cell: Cell| {
                let (id, rim) = if cell.second { field.alt.unwrap() } else { (field.src, field.rim) };
                let model: &[u16] = bytemuck::cast_slice(output[id].as_ref().unwrap());
                (&src[id], model, rim)
            };
            let mut block = 0;
            for j in (0..ch).step_by(step) {
                for k in (0..cw).step_by(step) {
                    let cell = field.vectors[block];
                    block += 1;
                    let (u, model, rim) = get(cell);
                    if cell.line.is_none() && cell.scale == 0 && cell.mv.x == 0 && cell.mv.y == 0 {
                        let m = (cw - k).min(step);
                        for l in j..ch.min(j + step) {
                            let a = (y + l) * w + x + k;
                            let y0 = 4 * (y + l) * w + 2 * (x + k);
                            for off in [0, 2 * w] {
                                let at = y0 + off;
                                let dest = &mut lum[at - first * 4 * w..][..2 * m];
                                let src = &model[at..at + 2 * m];
                                let cur = &z[a..a + m];
                                let old = &u[a..a + m];
                                for j in 0..m {
                                    let d = (gain * (cur[j] as i32 - old[j] as i32) + 8) >> 4;
                                    for i in 2 * j..2 * j + 2 {
                                        dest[i] = (((src[i] >> 6) as i32 + d).clamp(0, 1023) as u16) << 6;
                                    }
                                }
                            }
                            let uv = 4 * n + 2 * a;
                            let c = n + (y + l) / 2 * (w / 2) + (x + k) / 2;
                            for p in 0..m / 2 {
                                for ch in 0..2 {
                                    let src = c + ch * n / 4 + p;
                                    let d = (cg * (z[src] as i32 - u[src] as i32) + 8) >> 4;
                                    for t in [uv + 4 * p + ch, uv + 4 * p + ch + 2] {
                                        uvout[t - 4 * n - first * 2 * w] =
                                            (((model[t] >> 6) as i32 + d).clamp(0, 1023) as u16) << 6;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    for l in j..ch.min(j + step) {
                        for p in k..cw.min(k + step) {
                            let f = rim.limit(cell.at(p - k, l - j, step), p, l, cw, ch);
                            let a = (y + l) * w + x + p;
                            if let Some(line) = cell.line {
                                let (xx, yy) = ((p - k) as f32, (l - j) as f32);
                                let center = line.render(xx, yy, 1.);
                                let correction = ((z[a] as i32 - center) as f32 * detail).round() as i32;
                                let base = 4 * (y + l) * w + (x + p) * 2;
                                for q in 0..4 {
                                    let idx = base + q % 2 + (q / 2) * 2 * w;
                                    let pred = line.render(
                                        xx + if q % 2 == 0 { -0.25 } else { 0.25 },
                                        yy + if q < 2 { -0.25 } else { 0.25 },
                                        sharpen,
                                    );
                                    lum[idx - first * 4 * w] = (pred + correction).clamp(0, 1023) as u16 * 64;
                                }
                                for m in 0..2 {
                                    let c = n + m * n / 4 + (y + l) / 2 * (w / 2) + (x + p) / 2;
                                    let f = inside(
                                        V { x: ((x + p) % 2) as i16 * 8 - 2, y: ((y + l) % 2) as i16 * 8 - 4 },
                                        (x + p) / 2,
                                        (y + l) / 2,
                                        w / 2,
                                        h / 2,
                                    );
                                    uvout[a * 2 + m - first * 2 * w] = sample(z, c, w / 2, 1, 0, f) as u16 * 64;
                                }
                                continue;
                            }
                            let vf =
                                rim.half().limit(V { x: f.x / 2, y: f.y / 2 }, p / 2, l / 2, cw / 2, ch / 2);
                            let yy = 4 * (y + l) * w + (x + p) * 2;
                            compact(
                                u,
                                z,
                                model,
                                lum,
                                uvout,
                                first,
                                n,
                                w,
                                a,
                                yy,
                                n + (y + l) / 2 * (w / 2) + (x + p) / 2,
                                f,
                                vf,
                                gain,
                                cg,
                            );
                        }
                    }
                }
            }
        }
    };
    if nthread == 1 {
        draw(0, lum, uvout);
    } else {
        std::thread::scope(|scope| {
            let mut parts = lum.chunks_mut(4 * w * rows).zip(uvout.chunks_mut(2 * w * rows)).enumerate();
            let (_, (a, b)) = parts.next().unwrap();
            for (i, (y, uv)) in parts {
                scope.spawn(move || draw(i * rows, y, uv));
            }
            draw(0, a, b);
        });
    }
}

// Estimate the strongest signed gradient in each scan line, then compare
// one antialiased edge with a two-sided narrow stroke.
#[derive(Clone, Copy, Debug, Default)]
struct Edge {
    axis: u8,
    slope: f32,
    offset: f32,
    span: f32,
    radius: f32,
    level: f32,
    change: f32,
    error: f32,
}
impl Edge {
    #[inline(always)]
    fn coverage(self, x: f32, y: f32, sharpen: f32) -> f32 {
        let (u, v) = if self.axis == 0 { (x, y) } else { (y, x) };
        let d = v - self.offset - self.slope * u;
        let value = |x: f32| (0.5 + x * (0.5 * sharpen / self.radius)).clamp(0., 1.);
        let a = value(d);
        if self.span == 0. { a } else { a - value(d - self.span) }
    }
    fn render(self, x: f32, y: f32, sharpen: f32) -> i32 {
        let f = self.coverage(x, y, sharpen);
        (64. + (self.level + self.change * f) * 876. / 1023.).round().clamp(0., 1023.) as i32
    }
}
#[derive(Clone, Copy, Default)]
struct Moments {
    mass: f32,
    u: f32,
    v: f32,
    sq: f32,
    uv: f32,
    other: f32,
    count: usize,
}
impl Moments {
    fn add(&mut self, j: usize, v: f32, w: f32, span: f32) {
        let u = j as f32;
        self.mass += w;
        self.u += w * u;
        self.v += w * v;
        self.sq += w * u * u;
        self.uv += w * u * v;
        self.other += w * span;
        self.count += 1;
    }
    fn line(self, axis: u8, n: usize) -> Option<Edge> {
        let den = self.mass * self.sq - self.u * self.u;
        if self.count < n / 3 || den <= 0. {
            return None;
        }
        let slope = (self.uv * self.mass - self.u * self.v) / den;
        if slope.abs() > 1.14 {
            return None;
        }
        let offset = (self.v - self.u * slope) / self.mass;
        Some(Edge {
            axis,
            slope,
            offset,
            span: self.other / self.mass,
            radius: 0.58 + 0.4 * slope.abs(),
            ..Edge::default()
        })
    }
}
fn grade(mut edge: Edge, a: &[u16], w: usize, n: usize, sy: f32, syy: f32) -> Option<Edge> {
    let mut sf = 0.;
    let mut sff = 0.;
    let mut sfy = 0.;
    for v in 0..n {
        let row = &a[w * v..w * v + n];
        for (u, &y) in row.iter().enumerate() {
            let f = edge.coverage(u as f32, v as f32, 1.);
            sf += f;
            sff += f * f;
            sfy += f * (y as f32 - 512.);
        }
    }
    let area = (n * n) as f32;
    let energy = sff - sf * sf / area;
    if energy < 0.5 {
        return None;
    }
    let cov = sfy - sf * sy / area;
    let slope = cov / energy;
    let base = 512. + (sy - slope * sf) / area;
    if slope.abs() < 12. || base.min(base + slope) < -32. || base.max(base + slope) > 1055. {
        return None;
    }
    edge.level = base;
    edge.change = slope;
    edge.error = (syy - (sy * sy / area) - cov * slope).max(0.) / area;
    Some(edge)
}
fn edge_fit(a: &[u16], w: usize, n: usize) -> Option<Edge> {
    let mut sy = 0i32;
    let mut syy = 0i32;
    let mut hi = 0;
    let mut lo = 1023;
    for y in 0..n {
        for &k in &a[y * w..y * w + n] {
            let d = k as i32 - 512;
            sy += d;
            syy += d * d;
            lo = lo.min(k);
            hi = hi.max(k);
        }
    }
    let count = (n * n) as i32;
    if hi - lo < 25 || syy - sy / count * sy < 40 * count {
        return None;
    }
    let mut best: Option<Edge> = None;
    for axis in 0..2 {
        let (du, dv) = if axis == 0 { (1, w) } else { (w, 1) };
        let mut peaks = [Moments::default(); 3];
        for i in 0..n {
            let mut mag = [0i32; 2];
            let mut pos = [0usize; 2];
            let mut g = [0i32; 33];
            let mut prev = a[i * du] as i32;
            for v in 1..n {
                let next = a[i * du + v * dv] as i32;
                let d = next - prev;
                prev = next;
                g[v] = d;
                let c = usize::from(d < 0);
                if d.abs() > mag[c] {
                    pos[c] = v;
                    mag[c] = d.abs()
                }
            }
            let mut loc = [0.; 2];
            for k in 0..2 {
                if mag[k] < 9 {
                    continue;
                }
                let at = pos[k];
                let sign = 1 - 2 * k as i32;
                let l = (sign * g[at - 1]).max(0);
                let r = (sign * g[at + 1]).max(0);
                let z = at as f32 - 0.5 + ((r - l) as f32 / (mag[k] + l + r) as f32).clamp(-0.5, 0.5);
                loc[k] = z;
                peaks[k].add(i, z, mag[k].min(512) as f32, 0.);
            }
            let weaker = mag[0].min(mag[1]);
            let span = (loc[1] - loc[0]).abs();
            if weaker >= 9 && weaker * 4 >= mag[0].max(mag[1]) && span >= 0.4 {
                peaks[2].add(i, loc[0].min(loc[1]), weaker.min(512) as f32, span);
            }
        }
        for seed in peaks {
            if let Some(line) = seed.line(axis, n)
                && let Some(p) = grade(line, a, w, n, sy as f32, syy as f32)
                && best.is_none_or(|b| p.error < b.error)
            {
                best = Some(p);
            }
        }
    }
    let mut p = best?;
    if p.error > 800. {
        return None;
    }
    // Refine the anti-alias width and sub-pixel crossing around the fit.
    for radius in [0.56, 1.13, 1.64] {
        let v = Edge { radius: radius + 0.2 * p.slope.abs(), ..p };
        if let Some(z) = grade(v, a, w, n, sy as f32, syy as f32)
            && z.error < p.error
        {
            p = z;
        }
    }
    let seed = p;
    for bias in [-0.25, 0.25] {
        let v = Edge { offset: seed.offset + bias, ..seed };
        if let Some(z) = grade(v, a, w, n, sy as f32, syy as f32)
            && z.error < p.error
        {
            p = z;
        }
    }
    Some(p)
}

#[derive(Clone, Copy, Default, Debug)]
struct Cell {
    mv: V,
    scale: i16,
    line: Option<Edge>,
    second: bool,
}
impl Cell {
    fn project(self, x: i32, y: i32) -> V {
        let shift = |k: i32| ((self.scale as i32 * k + 128) >> 8) as i16;
        V { x: (self.mv.x + shift(x)).clamp(-240, 240), y: (self.mv.y + shift(y)).clamp(-240, 240) }
    }
    #[inline(always)]
    fn at(self, x: usize, y: usize, n: usize) -> V {
        if self.scale == 0 {
            return self.mv;
        }
        let offset = |p: usize| ((self.scale as i32 * (2 * p as i32 + 1 - n as i32) + 128) >> 8) as i16;
        V { x: self.mv.x + offset(x), y: self.mv.y + offset(y) }
    }
}
fn zoom_fit(
    a: &[u16],
    b: &[u16],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    n: usize,
    seed: V,
    mode: usize,
) -> Cell {
    let mut out = Cell { mv: seed, ..Cell::default() };

    let mut dx = seed.x as f32 / 16.;
    let mut dy = seed.y as f32 / 16.;
    let mut s = 0f32;
    let cx = cx as i32;
    let cy = cy as i32;
    let radius = n as i32 / 2;
    for _ in 0..if mode == 5 { 3 } else { 1 } {
        let (mut xx, mut yy, mut xy, mut xq, mut yq, mut qq) = (400., 400., 0., 0., 0., 120000.);
        let (mut xt, mut yt, mut qt) = (0., 0., 0.);
        for v in (-radius..radius).step_by((radius as usize / if mode == 5 { 10 } else { 4 }).max(1)) {
            let y = cy + v;
            for u in (-radius..radius).step_by((radius as usize / if mode == 5 { 10 } else { 4 }).max(1)) {
                let x = cx + u;
                let (px, py) = (u as f32 + 0.5, v as f32 + 0.5);
                let qx = dx + px * s;
                let qy = dy + py * s;
                let bx = x + qx.round() as i32;
                let by = y + qy.round() as i32;
                if x < 1
                    || y < 1
                    || x + 1 >= w as i32
                    || y + 1 >= h as i32
                    || bx < 2
                    || by < 2
                    || bx + 2 >= w as i32
                    || by + 2 >= h as i32
                {
                    continue;
                }
                let k = y as usize * w + x as usize;
                let m = by as usize * w + bx as usize;
                let e = a[k] as f32 - sample(b, k, w, 1, 0, V::new(qx, qy)) as f32;
                let gx = (a[k + 1] as i32 - a[k - 1] as i32 + b[m + 1] as i32 - b[m - 1] as i32) as f32 * 0.25;
                let gy = (a[k + w] as i32 - a[k - w] as i32 + b[m + w] as i32 - b[m - w] as i32) as f32 * 0.25;
                let f = gx * px + gy * py;
                let weight = 24. / (24. + e.abs());
                let (wx, wy, wf) = (gx * weight, gy * weight, f * weight);
                xx += gx * wx;
                xy += gx * wy;
                yy += gy * wy;
                xq += gx * wf;
                yq += gy * wf;
                qq += f * wf;
                xt += wx * e;
                yt += wy * e;
                qt += wf * e;
            }
        }
        let det = 1. / (xx * yy - xy * xy);
        let u = (xt * yy - yt * xy) * det;
        let v = (yt * xx - xt * xy) * det;
        let j = (xq * yy - yq * xy) * det;
        let k = (yq * xx - xq * xy) * det;
        let z = ((qt - u * xq - v * yq) / (qq - j * xq - k * yq).max(1.)).clamp(-0.05, 0.05);
        dx += (u - j * z).clamp(-1., 1.);
        dy += (v - k * z).clamp(-1., 1.);
        s = (s + z).clamp(-0.08, 0.08);
    }
    out.mv = V::new(dx, dy);
    out.scale = (s * 2048.).round() as i16;
    out
}

// Never sample across the boundary of a tile that was itself predicted.
#[derive(Clone, Copy, Default, Debug)]
struct Rim {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}
impl Rim {
    fn bounds(
        i: usize,
        nx: usize,
        m: &[bool],
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        cw: usize,
        ch: usize,
    ) -> Self {
        let a = usize::from(x > 0 && m[i - 1]);
        let b = usize::from(x + cw < w && m[i + 1]);
        let above = y > 0 && m[i - nx - a..=i - nx + b].iter().all(|f| *f);
        let below = y + ch < h && m[i + nx - a..=i + nx + b].iter().all(|f| *f);
        Self {
            left: x.min(16) * a,
            right: (w - x - cw).min(16) * b,
            top: y.min(16) * above as usize,
            bottom: (h - y - ch).min(16) * below as usize,
        }
    }
    #[inline(always)]
    fn limit(self, v: V, x: usize, y: usize, w: usize, h: usize) -> V {
        inside(v, x + self.left, y + self.top, w + self.left + self.right, h + self.top + self.bottom)
    }
    #[inline(always)]
    fn half(self) -> Self {
        Self { left: self.left / 2, top: self.top / 2, right: self.right / 2, bottom: self.bottom / 2 }
    }
}

// Share the four bilinear weights and addressing for a whole 2x2 luma
// footprint and the colocated chroma pair. Round P010 only after filtering.
#[inline(always)]
fn kernel(v: V, stride: usize, gap: usize) -> (isize, usize, usize, [i32; 4]) {
    let (x, y) = (v.x as i32 & 15, v.y as i32 & 15);
    (
        ((v.y as isize) >> 4) * stride as isize + ((v.x as isize) >> 4) * gap as isize,
        if x == 0 { 0 } else { gap },
        if y == 0 { 0 } else { stride },
        [(16 - x) * (16 - y), x * (16 - y), (16 - x) * y, x * y],
    )
}
#[inline(always)]
fn compact(
    u: &[u16],
    z: &[u16],
    model: &[u16],
    lum: &mut [u16],
    uvout: &mut [u16],
    first: usize,
    n: usize,
    w: usize,
    a: usize,
    yy: usize,
    c: usize,
    f: V,
    vf: V,
    gain: i32,
    cg: i32,
) {
    let (offset, x, y, h) = kernel(f, w, 1);
    let j = a.wrapping_add_signed(offset);
    let interp = |data: &[u16], a: usize, x: usize, y: usize, h: [i32; 4]| {
        (data[a] as i32 * h[0]
            + data[a + x] as i32 * h[1]
            + data[a + y] as i32 * h[2]
            + data[a + x + y] as i32 * h[3]
            + 128)
            >> 8
    };
    let d = (gain * (z[a] as i32 - interp(u, j, x, y, h)) + 8) >> 4;
    let pitch = w * 2;
    let (index, i, k, q) = kernel(V { x: 2 * f.x, y: 2 * f.y }, pitch, 1);
    let pos = yy.wrapping_add_signed(index);
    let src = &model[pos..pos + k + pitch + i + 2];
    let mut buf = [[0; 2]; 2];
    for t in 0..2 {
        for r in 0..2 {
            let a = t * pitch + r;
            let val = (src[a] as i32 * q[0]
                + src[a + i] as i32 * q[1]
                + src[a + k] as i32 * q[2]
                + src[a + k + i] as i32 * q[3]
                + 8192)
                >> 14;
            buf[t][r] = ((val + d).clamp(0, 1023) as u16) << 6;
        }
    }
    let base = yy - first * w * 4;
    lum[base..base + 2].copy_from_slice(&buf[0]);
    lum[base + pitch..base + pitch + 2].copy_from_slice(&buf[1]);
    let (off, dx, dy, q) = kernel(vf, w / 2, 1);
    let uv = 4 * n + 2 * a;
    let range = uv.wrapping_add_signed(offset * 2);
    let at = &model[range..range + 2 * (x + y) + 2];
    for m in 0..2 {
        let t = c + m * n / 4;
        let diff = (cg * (z[t] as i32 - interp(u, t.wrapping_add_signed(off), dx, dy, q)) + 8) >> 4;
        let val = (at[m] as i32 * h[0]
            + at[m + 2 * x] as i32 * h[1]
            + at[m + 2 * y] as i32 * h[2]
            + at[m + 2 * x + 2 * y] as i32 * h[3]
            + 8192)
            >> 14;
        uvout[2 * a + m - first * pitch] = ((val + diff).clamp(0, 1023) as u16) << 6;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_is_distinct_from_a_flat_cell() {
        let mut data = [128u16; 256];
        assert!(edge_fit(&data, 16, 16).is_none());
        for y in 0..16 {
            for x in 0..16 {
                data[y * 16 + x] = 128 + (x as i32 * 2 - y as i32 - 6).clamp(0, 2) as u16 * 160;
            }
        }
        let edge = edge_fit(&data, 16, 16).unwrap();
        assert_eq!(edge.span, 0.);
        assert!((edge.slope.abs() - 0.5).abs() < 0.1);
    }

    #[test]
    fn predicted_neighbors_cannot_supply_warped_samples() {
        let mut computed = [true; 9];
        computed[0] = false;
        computed[5] = false;
        let rim = Rim::bounds(4, 3, &computed, 48, 48, 144, 144, 48, 48);
        let v = rim.limit(V::new(2., -1.), 47, 0, 48, 48);
        assert_eq!((v.x, v.y), (0, 0));
        let v = rim.limit(V::new(-2., 1.), 0, 47, 48, 48);
        assert_eq!((v.x, v.y), (-32, 16));
    }
}
