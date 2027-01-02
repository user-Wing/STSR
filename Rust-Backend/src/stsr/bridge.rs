//! Offline, shot-local interpolation of 2x Compact SR patches.
//! Only cells actually computed by the model may be used as references.
//! Input is planar 10-bit, output is P010. Blend in code values before
//! applying the current frame's luma and chroma residuals.

use super::*;

const Y_GAIN: i16 = 12;
const UV_GAIN: i16 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pair {
    a: usize,
    b: usize,
    k: i16,
}
impl Pair {
    pub(super) fn single(t: usize) -> Self {
        Self { a: t, b: t, k: 0 }
    }
}

#[inline(always)]
fn blend(a: u16, b: u16, k: i16) -> i16 {
    (a as i16 * (16 - k) + b as i16 * k + 8) >> 4
}

fn interp_cost(
    x: &[u16],
    a: &[u16],
    b: &[u16],
    w: usize,
    h: usize,
    pitch: usize,
    k: i16,
    limit: u64,
) -> u64 {
    let mut total = 0u64;
    for j in 0..h {
        let i = j * pitch;
        let (x, a, b) = (&x[i..i + w], &a[i..i + w], &b[i..i + w]);
        let mut s = 0u32;
        for r in 0..w {
            let p = blend(a[r], b[r], k);
            let e = x[r] as i32 - p as i32;
            s += (e * e) as u32;
        }
        total += s as u64;
        if total > limit {
            break;
        }
    }
    total
}

pub(super) fn plan(
    opt: &Args,
    src: &Source,
    input: &[u16],
    base: usize,
    cuts: Vec<usize>,
    step: usize,
    history: f32,
) -> Result<Plan> {
    ensure!(
        history > 0.0,
        "--stsr-bridge requires a positive STSR_HISTORY_DB"
    );
    if opt.stsr_fit.is_some() {
        return fit::plan(opt, src, input, base, opt.stsr_threshold, history, cuts);
    }
    let (frames, refs) = decide(
        input,
        base,
        &cuts,
        step,
        history,
        opt.stsr_threshold,
        opt.sr_geometry,
        src.w,
        src.h,
        opt.stsr_block as usize,
    );
    let mut plan = finish_window_plan(opt, src, base, frames, opt.stsr_threshold, cuts, vec![], 0)?;
    plan.bridge = refs;
    Ok(plan)
}

fn decide(
    input: &[u16],
    base: usize,
    cuts: &[usize],
    step: usize,
    history: f32,
    threshold: f32,
    g: Geometry,
    w: usize,
    h: usize,
    s: usize,
) -> (Vec<FramePlan>, Vec<Vec<Option<Pair>>>) {
    let area = w * h;
    let n = input.len() / area;
    let (nx, ny) = (w.div_ceil(s), h.div_ceil(s));
    let lim = |db: f32| 1023f64.powi(2) * 10f64.powf(-0.1 * db as f64);
    let (direct, mix) = (lim(history), lim(threshold));
    let mut refs = vec![vec![None; nx * ny]; n];
    let mut result = vec![None; n];
    // Merging rectangles or falling back to a full frame upgrades every
    // covered cell to a fresh reference, even if it was initially clean.
    let mut mark = |t: usize, refs: &mut [Vec<Option<Pair>>]| {
        let cells = &mut refs[t];
        let dirty: Vec<_> = cells.iter().map(Option::is_none).collect();
        let mut rects = component_rects(g, &dirty, nx, ny, s, w, h);
        if !rects.is_empty()
            && rect_work(g, &rects, w as u32, h as u32)
                + (rects.len().saturating_sub(1) as u64) * 2 * PATCH_LAUNCH_EQUIV_PX
                >= area as u64
        {
            rects = vec![RectPlan {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            }];
        }
        for r in &rects {
            for y in (r.y as usize..(r.y + r.h) as usize).step_by(s) {
                for x in (r.x as usize..(r.x + r.w) as usize).step_by(s) {
                    cells[y / s * nx + x / s] = None;
                }
            }
        }
        let reuse: usize = cells
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_some())
            .map(|(i, _)| s.min(w - i % nx * s) * s.min(h - i / nx * s))
            .sum();
        result[t] = Some(FramePlan {
            index: base + t,
            rects,
            tiles: vec![],
            warp: None,
            compute_pixels: (area - reuse) as u64,
            reuse_pixels: reuse as u64,
        });
    };
    for span in cuts.windows(2) {
        let (start, end) = (span[0], span[1]);
        if start >= end {
            continue;
        }
        let mut keys: Vec<_> = (start..end).step_by(step).collect();
        if *keys.last().unwrap() != end - 1 {
            keys.push(end - 1);
        }
        // Compare each key to its last true source, never a reconstructed key.
        let mut source = vec![start; nx * ny];
        for &t in &keys {
            if t != start {
                for i in 0..nx * ny {
                    let (x, y) = (i % nx * s, i / nx * s);
                    let (cw, ch) = (s.min(w - x), s.min(h - y));
                    let at = |t: usize| &input[t * area + y * w + x..];
                    let limit = (direct * (cw * ch) as f64) as u64;
                    if history::delta10(at(t), at(source[i]), w, cw, ch, limit).0 <= limit {
                        refs[t][i] = Some(Pair::single(source[i]));
                    }
                }
            }
            mark(t, &mut refs);
            for i in 0..nx * ny {
                if refs[t][i].is_none() {
                    source[i] = t;
                }
            }
        }
        // Intermediate cells choose a single endpoint or a Q4 blend.
        // The first and last frame of each shot are always keys.
        for p in keys.windows(2) {
            let (l, r) = (p[0], p[1]);
            for t in l + 1..r {
                let k = ((16 * (t - l) + (r - l) / 2) / (r - l)) as i16;
                for i in 0..nx * ny {
                    let (x, y) = (i % nx * s, i / nx * s);
                    let (cw, ch) = (s.min(w - x), s.min(h - y));
                    let at = |t: usize| &input[t * area + y * w + x..];
                    let (a, b) = (refs[l][i].map_or(l, |v| v.a), refs[r][i].map_or(r, |v| v.a));
                    let cnt = (cw * ch) as f64;
                    let mut best = (mix * cnt) as u64;
                    let lim = best.max((direct * cnt) as u64);
                    let e = history::delta10(at(t), at(a), w, cw, ch, lim).0;
                    if e <= lim {
                        refs[t][i] = Some(Pair::single(a));
                        best = best.min(e);
                    }
                    if a == b || e <= cnt as u64 {
                        continue;
                    }
                    let f = history::delta10(at(t), at(b), w, cw, ch, lim.min(e)).0;
                    if f < e && f <= lim {
                        refs[t][i] = Some(Pair::single(b));
                        best = best.min(f);
                    }
                    if best > 0 && interp_cost(at(t), at(a), at(b), cw, ch, w, k, best) <= best {
                        refs[t][i] = Some(Pair { a, b, k });
                    }
                }
                mark(t, &mut refs);
            }
        }
    }
    (result.into_iter().map(Option::unwrap).collect(), refs)
}

fn held_frame(cells: &[Option<Pair>]) -> Option<usize> {
    let p = cells.first().copied().flatten()?;
    (p.k == 0 && cells.iter().all(|&x| x == Some(p))).then_some(p.a)
}

pub(super) fn write_window(
    plan: &Plan,
    src: &[Vec<u16>],
    mut outputs: Vec<Option<Vec<u8>>>,
    hold: bool,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
    mut recycle: impl FnMut(Vec<u8>),
) -> Result<(Duration, Duration)> {
    let (mut compute, mut io) = (Duration::ZERO, Duration::ZERO);
    let mut scratch = Vec::new();
    for i in 0..plan.frames {
        let start = Instant::now();
        if hold && let Some(a) = held_frame(&plan.bridge[i]) {
            let frame = outputs[a]
                .as_deref()
                .context("Missing STSR bridge source")?;
            compute += start.elapsed();
            let start = Instant::now();
            emit(frame)?;
            io += start.elapsed();
            continue;
        }
        let actual = outputs[i].take();
        let keep = actual.is_some();
        let mut frame = actual.unwrap_or_else(|| {
            scratch.resize(plan.width * plan.height * 12, 0);
            std::mem::take(&mut scratch)
        });
        render(plan, i, src, &outputs, &mut frame);
        compute += start.elapsed();
        let start = Instant::now();
        emit(&frame)?;
        io += start.elapsed();
        if keep {
            outputs[i] = Some(frame)
        } else {
            scratch = frame
        }
    }
    for frame in outputs.into_iter().flatten() {
        recycle(frame);
    }
    Ok((compute, io))
}

#[inline(always)]
fn predict(a: u16, b: u16, k: i16, d: i16) -> u16 {
    (blend(a >> 6, b >> 6, k) + d).clamp(0, 1023) as u16 * 64
}
fn render(plan: &Plan, t: usize, src: &[Vec<u16>], output: &[Option<Vec<u8>>], buf: &mut [u8]) {
    if !plan.flow.is_empty() {
        fit::render(plan, t, src, output, buf);
    }
    let (w, h, s) = (plan.width, plan.height, plan.block as usize);
    let dst: &mut [u16] = bytemuck::cast_slice_mut(buf);
    for (i, &pair) in plan.bridge[t].iter().enumerate() {
        let Some(Pair { a, b, k }) = pair else {
            continue;
        };
        let (x, y) = ((i % plan.nx) * s, (i / plan.nx) * s);
        let (cw, ch) = (s.min(w - x), s.min(h - y));
        let (u, v, z) = (&src[a], &src[b], &src[t]);
        let left: &[u16] = bytemuck::cast_slice(output[a].as_ref().unwrap());
        let right: &[u16] = bytemuck::cast_slice(output[b].as_ref().unwrap());
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && cw.is_multiple_of(8) {
            // SAFETY: runtime AVX2 check here, all dimensions checked in patch.
            unsafe {
                let f = match k {
                    0 => patch::<0>,
                    8 => patch::<1>,
                    _ => patch::<2>,
                };
                f(dst, left, right, u, v, z, k, w, h, x, y, cw, ch);
            }
            continue;
        }
        scalar(dst, left, right, u, v, z, k, w, h, x, y, cw, ch);
    }
}

fn scalar(
    dst: &mut [u16],
    left: &[u16],
    right: &[u16],
    u: &[u16],
    v: &[u16],
    z: &[u16],
    k: i16,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    cw: usize,
    ch: usize,
) {
    let n = w * h;
    let (luma, uv) = dst.split_at_mut(n * 4);
    for row in y..y + ch {
        let j = row * w + x;
        let (a, b, c) = (&u[j..j + cw], &v[j..j + cw], &z[j..j + cw]);
        let (lo, hi) = luma[4 * row * w + 2 * x..].split_at_mut(2 * w);
        let (lo, hi) = (&mut lo[..2 * cw], &mut hi[..2 * cw]);
        let r = 4 * row * w + 2 * x;
        let (p, q) = (&left[r..r + 2 * cw], &right[r..r + 2 * cw]);
        let (l, m) = (
            &left[r + 2 * w..r + 2 * w + 2 * cw],
            &right[r + 2 * w..r + 2 * w + 2 * cw],
        );
        for col in 0..cw {
            let d = ((c[col] as i16 - blend(a[col], b[col], k)) * Y_GAIN + 8) >> 4;
            for h in [2 * col, 2 * col + 1] {
                lo[h] = predict(p[h], q[h], k, d);
                hi[h] = predict(l[h], m[h], k, d);
            }
        }
    }
    for row in y..y + ch {
        for plane in 0..2 {
            let j = n + plane * n / 4 + (row / 2) * w / 2 + x / 2;
            let (u, v, z) = (&u[j..j + cw / 2], &v[j..j + cw / 2], &z[j..j + cw / 2]);
            let r = 2 * row * w + 2 * x;
            let out = &mut uv[r..r + 2 * cw];
            let (p, q) = (
                &left[4 * n + r..4 * n + r + 2 * cw],
                &right[4 * n + r..4 * n + r + 2 * cw],
            );
            for col in 0..cw / 2 {
                let d = ((z[col] as i16 - blend(u[col], v[col], k)) * UV_GAIN + 8) >> 4;
                for h in [4 * col + plane, 4 * col + plane + 2] {
                    out[h] = predict(p[h], q[h], k, d);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn patch<const MODE: u8>(
    dst: &mut [u16],
    left: &[u16],
    right: &[u16],
    u: &[u16],
    v: &[u16],
    z: &[u16],
    k: i16,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    cw: usize,
    ch: usize,
) {
    use std::arch::x86_64::*;
    let n = w * h;
    assert!(x + cw <= w && y + ch <= h && cw % 8 == 0 && ch % 2 == 0 && x % 2 == 0 && y % 2 == 0);
    assert!(
        dst.len().min(left.len()).min(right.len()) >= 6 * n
            && u.len().min(v.len()).min(z.len()) >= 3 * n / 2
    );
    let mv = _mm_set1_epi16(k);
    let kv = _mm256_set1_epi16(k);
    let zero = _mm256_setzero_si256();
    let top = _mm256_set1_epi16(1023);
    let blend8 = |a, b| match MODE {
        0 => a,
        1 => _mm_avg_epu16(a, b),
        _ => _mm_add_epi16(
            a,
            _mm_srai_epi16::<4>(_mm_add_epi16(
                _mm_mullo_epi16(_mm_sub_epi16(b, a), mv),
                _mm_set1_epi16(8),
            )),
        ),
    };
    let blend16 = |a, b| match MODE {
        0 => a,
        1 => _mm256_avg_epu16(a, b),
        _ => _mm256_add_epi16(
            a,
            _mm256_srai_epi16::<4>(_mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_sub_epi16(b, a), kv),
                _mm256_set1_epi16(8),
            )),
        ),
    };
    // Each iteration reads 8 Y or 4 U + 4 V codes. The paired rows of
    // 16 output codes lie inside the checked 2x rectangle. All loads are unaligned.
    unsafe {
        let ptr = dst.as_mut_ptr();
        let add = |off: usize, d: __m256i| {
            let a = _mm256_srli_epi16::<6>(_mm256_loadu_si256(left.as_ptr().add(off).cast()));
            let b = if MODE == 0 {
                a
            } else {
                _mm256_srli_epi16::<6>(_mm256_loadu_si256(right.as_ptr().add(off).cast()))
            };
            let r = _mm256_min_epi16(
                top,
                _mm256_max_epi16(zero, _mm256_add_epi16(blend16(a, b), d)),
            );
            _mm256_storeu_si256(ptr.add(off).cast(), _mm256_slli_epi16::<6>(r));
        };
        let delta = |idx: usize, offset: usize, g: i16| {
            let load = |f: &[u16]| {
                let address = f.as_ptr().add(idx);
                if offset == 0 {
                    _mm_loadu_si128(address.cast())
                } else {
                    _mm_unpacklo_epi16(
                        _mm_loadl_epi64(address.cast()),
                        _mm_loadl_epi64(address.add(offset).cast()),
                    )
                }
            };
            let a = load(u);
            let b = if MODE == 0 { a } else { load(v) };
            let e = _mm_sub_epi16(load(z), blend8(a, b));
            _mm_srai_epi16::<4>(_mm_add_epi16(
                _mm_mullo_epi16(e, _mm_set1_epi16(g)),
                _mm_set1_epi16(8),
            ))
        };
        for j in y..y + ch {
            for i in (x..x + cw).step_by(8) {
                let d = delta(j * w + i, 0, Y_GAIN);
                let dd = _mm256_set_m128i(_mm_unpackhi_epi16(d, d), _mm_unpacklo_epi16(d, d));
                let out = 4 * j * w + 2 * i;
                add(out, dd);
                add(out + 2 * w, dd);
            }
        }
        for j in (y..y + ch).step_by(2) {
            for i in (x..x + cw).step_by(8) {
                let d = delta(n + j / 2 * (w / 2) + i / 2, n / 4, UV_GAIN);
                let dd = _mm256_set_m128i(_mm_unpackhi_epi32(d, d), _mm_unpacklo_epi32(d, d));
                let out = 4 * n + 2 * j * w + 2 * i;
                add(out, dd);
                add(out + 2 * w, dd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_requires_one_direct_source_for_all_cells() {
        let a = Some(Pair::single(0));
        let b = Some(Pair::single(2));
        let mix = Some(Pair { a: 0, b: 2, k: 8 });
        assert_eq!(held_frame(&[a, a]), Some(0));
        assert_eq!(held_frame(&[a, b]), None);
        assert_eq!(held_frame(&[a, None]), None);
        assert_eq!(held_frame(&[mix, mix]), None);
    }

    #[test]
    fn references_are_computed_inside_the_shot() {
        let (w, h) = (68, 68);
        let levels = [100, 200, 300, 300, 300, 300, 300, 300, 300, 300];
        let luma: Vec<_> = levels
            .iter()
            .flat_map(|&x| std::iter::repeat_n(x, w * h))
            .collect();
        let (frames, refs) = decide(
            &luma,
            13,
            &[0, 5, 9, 10],
            2,
            44.,
            40.,
            Geometry::default(),
            w,
            h,
            32,
        );
        assert_eq!(frames[0].index, 13);
        assert!(
            refs[1]
                .iter()
                .all(|&x| x == Some(Pair { a: 0, b: 2, k: 8 }))
        );
        assert!(refs[4].iter().all(|&x| x == Some(Pair::single(2))));
        for start in [0, 5, 9] {
            assert_eq!(frames[start].compute_pixels, (w * h) as u64);
        }
        for (t, cells) in refs.iter().enumerate() {
            assert_eq!(
                frames[t].compute_pixels + frames[t].reuse_pixels,
                (w * h) as u64
            );
            for (i, pair) in cells.iter().enumerate() {
                if let Some(p) = pair {
                    for anchor in [p.a, p.b] {
                        assert!(refs[anchor][i].is_none());
                        assert_eq!(anchor >= 5, t >= 5);
                    }
                }
            }
        }
    }

    #[test]
    fn gap_three_keeps_the_short_last_interval() {
        let luma: Vec<_> = [100, 150, 210, 260, 260, 260]
            .into_iter()
            .flat_map(|x| std::iter::repeat_n(x, 64 * 64))
            .collect();
        let (_, refs) = decide(
            &luma,
            0,
            &[0, 6],
            3,
            44.,
            40.,
            Geometry::default(),
            64,
            64,
            32,
        );
        assert_eq!(refs[1][0], Some(Pair { a: 0, b: 3, k: 5 }));
        assert_eq!(refs[2][0], Some(Pair { a: 0, b: 3, k: 11 }));
        assert_eq!(refs[4][0], Some(Pair::single(3)));
        assert_eq!(refs[5][0], Some(Pair::single(3)));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_including_chroma_and_clipping() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (w, h) = (40usize, 18usize);
        let mut seed = 1u32;
        let mut data = |n: usize, shift: u32| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 22) as u16) << shift
                })
                .collect()
        };
        let (a, b, z) = (
            data(w * h * 3 / 2, 0),
            data(w * h * 3 / 2, 0),
            data(w * h * 3 / 2, 0),
        );
        let (l, r) = (data(w * h * 6, 6), data(w * h * 6, 6));
        for k in [0, 5, 8, 11] {
            let mut got = vec![0; w * h * 6];
            let mut want = got.clone();
            scalar(&mut want, &l, &r, &a, &b, &z, k, w, h, 8, 2, 32, 16);
            unsafe {
                let f = match k {
                    0 => patch::<0>,
                    8 => patch::<1>,
                    _ => patch::<2>,
                };
                f(&mut got, &l, &r, &a, &b, &z, k, w, h, 8, 2, 32, 16);
            }
            assert_eq!(got, want);
        }
    }
}
