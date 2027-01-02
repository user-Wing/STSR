//! Model-independent matching in input space. MAD uses expanded code
//! values for legacy RIFE thresholds. MSE thresholds are normalized by peak.

// SeedVR2, RelayVSR and VOVR share a frame-wide budget. Cost is summed
// squared error for equally sized tiles, or a mean with a count of one.
// A count of zero is a bypass, infinity forces a fresh model prediction.
pub(crate) fn select_refresh(
    costs: &[(usize, f32)],
    limit: f32,
    motion: impl Fn(usize) -> (bool, f32),
) -> Vec<bool> {
    let mut refresh: Vec<_> = costs.iter().map(|&(n, _)| n != 0).collect();
    let mut order: Vec<_> = (0..costs.len()).filter(|&i| refresh[i]).collect();
    let Some(&first) = order.first() else {
        return refresh;
    };
    let per_tile = limit * costs[first].0 as f32;
    let mut remaining = per_tile * order.len() as f32;
    order.sort_unstable_by(|&a, &b| costs[a].1.total_cmp(&costs[b].1).then(a.cmp(&b)));
    // Reserve at most one extra prediction for the most fragile
    // contour. Motion and disocclusion checks are not capped.
    let mut strongest = 0.015 * limit.max(0.).sqrt();
    let mut priority = None;
    for i in order {
        let cost = costs[i].1;
        if cost > remaining || cost > per_tile * 8. {
            break;
        }
        if cost > 0. {
            let (force, risk) = motion(i);
            if force {
                continue;
            }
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
    refresh
}

#[test]
fn refresh_budget_keeps_bypasses_motion_and_the_highest_risk_distinct() {
    let costs = [(0, 0.), (1, f32::INFINITY), (1, 0.), (1, 0.5), (1, 0.5), (1, 2.), (1, 7.)];
    let mask = select_refresh(&costs, 1., |i| (i == 3, if i == 4 { 1. } else { 0. }));
    assert_eq!(mask, [false, true, false, true, true, false, true]);
}

pub(crate) fn mse_limit(db: f32) -> f32 {
    10f32.powf(-db / 10.)
}

// Compare accumulated error, including the actual number of edge samples.
#[inline]
pub(crate) fn refresh(error: f64, count: usize, limit: f64) -> bool {
    count == 0 || !error.is_finite() || error > limit * count as f64
}

// 低成本切镜判断，阻止黑白场等强跳变之间的伪帧。
pub(crate) fn scene_cut(a: &[f32], b: &[f32], threshold: f32) -> bool {
    let step = (a.len() / 8192).max(1);
    let delta = a
        .iter()
        .zip(b)
        .step_by(step)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>();
    refresh(delta.into(), a.len().div_ceil(step), threshold.into())
}

// The full-pel check also supplies the signed residual for the DC pass.
pub(crate) fn luma_block_error(
    cur: &[u16],
    prev: &[u16],
    w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dx: i32,
    dy: i32,
) -> Option<(f64, i64)> {
    let sx0 = x0 as i32 + dx;
    let sy0 = y0 as i32 + dy;
    let sx1 = x1 as i32 + dx;
    let sy1 = y1 as i32 + dy;
    if sx0 < 0 || sy0 < 0 || sx1 > w as i32 || sy1 > prev.len() as i32 / w as i32 {
        return None;
    }
    let (sx0, sy0) = (sx0 as usize, sy0 as usize);
    let mut sum = 0u64;
    let mut residual = 0i64;
    let width = x1 - x0;
    for y in 0..(y1 - y0) {
        let a = (y0 + y) * w + x0;
        let b = (sy0 + y) * w + sx0;
        let left = &cur[a..a + width];
        let right = &prev[b..b + width];
        for (&u, &v) in left.iter().zip(right) {
            let d = u as i32 - v as i32;
            residual += d as i64;
            sum += d.unsigned_abs().pow(2) as u64;
        }
    }
    let n = width * (y1 - y0);
    Some((sum as f64 / n.max(1) as f64, residual))
}

/// Compare every plane and every edge block against the last computed tile.
pub(crate) fn tile_matches(cur: &[u16], last: &[u16], w: usize, h: usize, threshold: f32) -> bool {
    if last.is_empty() || last.len() != cur.len() {
        return false;
    }
    let limit = f64::from(mse_limit(threshold)) * 65472f64.powi(2);
    for (a, b) in cur.chunks_exact(w * h).zip(last.chunks_exact(w * h)) {
        for y in (0..h).step_by(32) {
            for x in (0..w).step_by(32) {
                let (mse, _) =
                    luma_block_error(a, b, w, x, y, (x + 32).min(w), (y + 32).min(h), 0, 0).unwrap();
                // Peak is the 10-bit code 1023 expanded to 16-bit storage.
                if refresh(mse, 1, limit) {
                    return false;
                }
            }
        }
    }
    true
}

pub(crate) fn psnr_from_mse(mse: f64) -> f32 {
    if mse <= 0.0 {
        200.0
    } else {
        (10.0 * (1023.0f64 * 1023.0 / mse).log10()) as f32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sampled_sad32(a: &[u16], b: &[u16], w: usize, rows: usize) -> u32 {
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_si256();
    let mask = _mm256_set1_epi32(65535);
    assert!(rows > 0 && a.len().min(b.len()) >= (rows - 1) * w + 32);
    for y in (0..rows).step_by(2) {
        for x in [0, 16] {
            let load = |s: &[u16]| {
                // Low 16 bits of each lane contain the even-column sample.
                let v = unsafe { _mm256_loadu_si256(s.as_ptr().add(y * w + x).cast()) };
                _mm256_and_si256(v, mask)
            };
            sum = _mm256_add_epi32(sum, _mm256_abs_epi32(_mm256_sub_epi32(load(a), load(b))));
        }
    }
    let lanes: [u32; 8] = unsafe { std::mem::transmute(sum) };
    lanes.iter().sum()
}

/// Mark dirty blocks.  A block is dirty if either the previous input pair or
/// the current pair changed there, so a held frame after motion does not
/// reuse the old in-between ghost.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mark_dirty(
    previous: &mut [bool],
    a: &[u16],
    b: &[u16],
    w: usize,
    h: usize,
    block: usize,
    threshold: f32,
    psnr: Option<f32>,
    dirty: &mut [bool],
) -> (u64, u64) {
    let nx = w.div_ceil(block);
    let limit_mse = psnr.map(|db| f64::from(mse_limit(db)) * 65472f64.powi(2));
    let thr = threshold as f64 * 256.0; // 16-bit expanded codes, 8-bit units
    let mut moving = 0u64;
    let mut total = 0u64;
    let mut by0 = 0;
    while by0 < h {
        let y1 = (by0 + block).min(h);
        let mut bx0 = 0;
        while bx0 < w {
            let x1 = (bx0 + block).min(w);
            total += 1;
            let index = (by0 / block) * nx + bx0 / block;
            let changed = if let Some(limit) = limit_mse {
                let (mse, _) = luma_block_error(a, b, w, bx0, by0, x1, y1, 0, 0).unwrap();
                refresh(mse, 1, limit)
            } else {
                let count = (x1 - bx0).div_ceil(2) * (y1 - by0).div_ceil(2);
                let limit = thr * count as f64;
                let mut sum_ab = 0u32;
                let mut first = by0;
                #[cfg(target_arch = "x86_64")]
                if x1 - bx0 == 32 && is_x86_feature_detected!("avx2") {
                    let i = by0 * w + bx0;
                    sum_ab = unsafe { sampled_sad32(&a[i..], &b[i..], w, y1 - by0) };
                    first = y1;
                }
                for y in (first..y1).step_by(2) {
                    let row = y * w;
                    let src = &a[row + bx0..row + x1];
                    let dst = &b[row + bx0..row + x1];
                    sum_ab += src.iter().zip(dst).step_by(2)
                        .map(|(&x, &y)| x.abs_diff(y) as u32).sum::<u32>();
                    if sum_ab as f64 > limit { break; }
                }
                refresh(sum_ab.into(), count, thr)
            };
            dirty[index] = previous[index] || changed;
            previous[index] = changed;
            moving += u64::from(dirty[index]);
            bx0 += block;
        }
        by0 += block;
    }
    (moving, total)
}
