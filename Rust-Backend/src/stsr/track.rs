//! Preserve part of the input detail on stationary P010 reuse tiles.
use super::FramePlan;

#[inline]
fn add(word: &mut u16, delta: i16) {
    let code = (*word >> 6) as i16;
    *word = (code + delta).clamp(0, 1023) as u16 * 64;
}

// Use differences of rounded bases, so a static tile returning to the same
// input is not subject to repeated rounding of small inter-frame changes.
pub(super) fn update(
    output: &mut [u8],
    input: &[Vec<u16>],
    index: usize,
    plan: &FramePlan,
    w: usize,
    h: usize,
) {
    if input.is_empty() || index == 0 || plan.tiles.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let avx = is_x86_feature_detected!("avx2");
    let n = w * h;
    let (prev, cur) = (&input[index - 1], &input[index]);
    let raw: &mut [u16] = bytemuck::cast_slice_mut(output);
    let (y, uv) = raw.split_at_mut(4 * n);
    for t in &plan.tiles {
        if t.reference.is_some() || t.dx != 0 || t.dy != 0 || t.dc != 0 || t.gain != 256 {
            continue;
        }
        let (x, top, width, height) = (t.x as usize, t.y as usize, t.w as usize, t.h as usize);
        for row in top..top + height {
            let i = row * w + x;
            let a = &prev[i..i + width];
            let b = &cur[i..i + width];
            let (first, next) = y[4 * row * w + 2 * x..].split_at_mut(2 * w);
            let first = &mut first[..2 * width];
            let next = &mut next[..2 * width];
            #[cfg(target_arch = "x86_64")]
            if avx && width.is_multiple_of(8) {
                unsafe { rows(a, b, first, next, 0) };
                continue;
            }
            for c in 0..width {
                let base = |v: u16| ((v * 3 + 2) >> 2) as i16;
                let d = base(b[c]) - base(a[c]);
                add(&mut first[2 * c], d);
                add(&mut first[2 * c + 1], d);
                add(&mut next[2 * c], d);
                add(&mut next[2 * c + 1], d);
            }
        }
        for row in top / 2..(top + height) / 2 {
            let i = row * (w / 2) + x / 2;
            let count = width / 2;
            let (first, next) = uv[4 * row * w + 2 * x..].split_at_mut(2 * w);
            let first = &mut first[..4 * count];
            let next = &mut next[..4 * count];
            #[cfg(target_arch = "x86_64")]
            if avx && width.is_multiple_of(8) {
                unsafe { rows(&prev[n + i..], &cur[n + i..], first, next, n / 4) };
                continue;
            }
            for p in 0..2 {
                let start = n + p * n / 4 + i;
                let a = &prev[start..start + count];
                let b = &cur[start..start + count];
                for c in 0..count {
                    let d = ((b[c] + 1) >> 1) as i16 - ((a[c] + 1) >> 1) as i16;
                    add(&mut first[4 * c + p], d);
                    add(&mut first[4 * c + p + 2], d);
                    add(&mut next[4 * c + p], d);
                    add(&mut next[4 * c + p + 2], d);
                }
            }
        }
    }
}
// One 256-bit result covers eight source Y samples or four U/V pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows(a: &[u16], b: &[u16], first: &mut [u16], next: &mut [u16], offset: usize) {
    use std::arch::x86_64::*;
    let n = first.len();
    let chroma = offset != 0;
    let stride = if chroma { 4 } else { 2 };
    assert!(n.is_multiple_of(16) && next.len() == n && a.len().min(b.len()) >= offset + n / stride);
    // Bounds above cover both planar reads and both P010 row writes.
    unsafe {
        for c in (0..n).step_by(16) {
            let base = |input: &[u16]| {
                let p = input.as_ptr().add(c / stride);
                if chroma {
                    let u = _mm_loadl_epi64(p.cast());
                    let v = _mm_loadl_epi64(p.add(offset).cast());
                    _mm_avg_epu16(_mm_unpacklo_epi16(u, v), _mm_setzero_si128())
                } else {
                    let x = _mm_loadu_si128(p.cast());
                    _mm_srli_epi16::<2>(_mm_add_epi16(
                        _mm_add_epi16(_mm_slli_epi16::<1>(x), x),
                        _mm_set1_epi16(2),
                    ))
                }
            };
            let delta = _mm_sub_epi16(base(b), base(a));
            let (lo, hi) = if chroma {
                (
                    _mm_unpacklo_epi32(delta, delta),
                    _mm_unpackhi_epi32(delta, delta),
                )
            } else {
                (
                    _mm_unpacklo_epi16(delta, delta),
                    _mm_unpackhi_epi16(delta, delta),
                )
            };
            let d = _mm256_set_m128i(hi, lo);
            for buf in [&mut *first, &mut *next] {
                let ptr = buf.as_mut_ptr().add(c).cast();
                let old = _mm256_srli_epi16::<6>(_mm256_loadu_si256(ptr));
                let code = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_add_epi16(old, d), _mm256_setzero_si256()),
                    _mm256_set1_epi16(1023),
                );
                _mm256_storeu_si256(ptr, _mm256_slli_epi16::<6>(code));
            }
        }
    }
}
#[test]
fn detail_follows_only_stationary_tiles_and_reverses() {
    use super::ReuseTile;
    let (w, h) = (54usize, 14usize);
    let n = w * h;
    // Rectangles exercise both a vector-sized region and the short right edge.
    let tile = |x, y, w, h| ReuseTile {
        x,
        y,
        w,
        h,
        dx: 0,
        dy: 0,
        gain: 256,
        dc: 0,
        reference: None,
    };
    let mut m = tile(0, 0, 16, 14);
    m.dx = 2;
    let plan = FramePlan {
        index: 1,
        warp: None,
        tiles: vec![m, tile(16, 2, 32, 12), tile(48, 2, 6, 12)],
        rects: vec![],
        compute_pixels: 0,
        reuse_pixels: 0,
    };
    let a = vec![478; 3 * n / 2];
    let b = (0..3 * n / 2)
        .map(|i| (450 + (i * 53 + 17) % 64) as u16)
        .collect();
    let inputs = vec![a, b];
    let mut out = vec![500u16 << 6; 6 * n];
    update(bytemuck::cast_slice_mut(&mut out), &inputs, 1, &plan, w, h);
    for (i, &word) in out.iter().enumerate() {
        let (j, x, y) = if i < 4 * n {
            let (x, y) = (i % (2 * w) / 2, i / (4 * w));
            (y * w + x, x, y)
        } else {
            let p = i - 4 * n;
            let (x, y) = (p % (2 * w) / 2, p / (2 * w));
            (n + (p % 2) * n / 4 + (y / 2) * (w / 2) + x / 2, x, y)
        };
        let base = |v: u16| if j < n { (3 * v + 2) / 4 } else { (v + 1) / 2 };
        let expected = if x >= 16 && y >= 2 {
            500 + base(inputs[1][j]) - base(inputs[0][j])
        } else {
            500
        };
        assert_eq!(word, expected << 6, "word {i}");
    }
    let mut inputs = inputs;
    inputs.reverse();
    update(bytemuck::cast_slice_mut(&mut out), &inputs, 1, &plan, w, h);
    assert!(out.iter().all(|&v| v == 500 << 6));
}

#[test]
fn detail_clips_at_ten_bits_and_does_not_touch_anchors() {
    let (w, h) = (16, 2);
    let mut buf = vec![0u16; 6 * w * h];
    let mut anchor = FramePlan {
        index: 0,
        warp: None,
        tiles: vec![],
        rects: vec![],
        compute_pixels: (w * h) as u64,
        reuse_pixels: 0,
    };
    let mut inputs = vec![vec![1023u16; 3 * w * h / 2], vec![0; 3 * w * h / 2]];
    update(
        bytemuck::cast_slice_mut(&mut buf),
        &inputs,
        0,
        &anchor,
        w,
        h,
    );
    anchor.tiles.push(super::ReuseTile {
        x: 0,
        y: 0,
        w: w as u32,
        h: h as u32,
        dx: 0,
        dy: 0,
        dc: 0,
        gain: 256,
        reference: None,
    });
    update(
        bytemuck::cast_slice_mut(&mut buf),
        &inputs,
        1,
        &anchor,
        w,
        h,
    );
    assert!(buf.iter().all(|&v| v == 0));
    buf.fill(1023 << 6);
    inputs.reverse();
    update(
        bytemuck::cast_slice_mut(&mut buf),
        &inputs,
        1,
        &anchor,
        w,
        h,
    );
    assert!(buf.iter().all(|&v| v == 1023 << 6));
}
