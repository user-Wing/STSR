//! Experimental temporal reuse for RIFE 2x interpolation.
//!
//! Only inserted frames are generated; original frames pass through.  For
//! pair (A_k, A_{k+1}) luma block analysis finds moving regions, while static
//! regions reuse the previously generated inserted frame X_{k-1} (the RIFE
//! midpoint of (A_{k-1}, A_k)).  Reusing X_{k-1} rather than A_k keeps RIFE's
//! own output statistics, which matters for PSNR against full-frame RIFE.
//!
//! Moving blocks are merged into row-run rectangles and greedily merged with
//! a RIFE patch-cost model (same idea as STSR's component/greedy rectangle
//! reuse).  Every rectangle is snapped to a small canonical 64-aligned patch
//! shape so the number of DirectML sessions stays bounded.

use crate::{Args, graphs::Graph};
use crate::vulkan::rife_net::RifeNet;
use crate::{reuse::mark_dirty, video::scene_samples};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::HashMap,
    io,
    time::Instant,
};

/// Canonical RIFE patch shapes (multiples of 64).  The last entry is the
/// 1080p full-frame padded shape.
const SHAPES: &[(usize, usize)] = &[
    (128, 128),
    (192, 128),
    (192, 192),
    (256, 192),
    (256, 256),
    (320, 256),
    (384, 256),
    (384, 320),
    (448, 320),
    (512, 384),
    (576, 448),
    (640, 448),
    (768, 512),
    (896, 576),
    (1024, 640),
    (1280, 768),
    (1536, 896),
    (1920, 1088),
];

const PATCH_OVERHEAD_MS: f64 = 4.5;
const PIXELS_PER_MS: f64 = 13500.0;

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

#[derive(Clone, Debug)]
struct Region {
    rect: Rect,
    pw: usize,
    ph: usize,
    win_x: usize,
    win_y: usize,
    off_x: usize,
    off_y: usize,
}

#[derive(Default, Serialize)]
struct Counters {
    source_frames: u64,
    pairs: u64,
    cut_pairs: u64,
    full_reuse_pairs: u64,
    rife_pairs: u64,
    anchor_pairs: u64,
    rife_patches: u64,
    rife_pixels: u64,
    regions_total: u64,
    atlas_batches: u64,
    atlas_items: u64,
    cut_indices: Vec<u64>,
    #[serde(default)]
    pair_ms: Vec<f64>,
    full_frame_pixels: u64,
    dirty_blocks: u64,
    total_blocks: u64,
}

#[derive(Default, Serialize)]
struct Times {
    open_ms: f64,
    analysis_ms: f64,
    extract_ms: f64,
    rife_ms: f64,
    paste_ms: f64,
    output_ms: f64,
    decode_ms: f64,
    merge_ms: f64,
    total_ms: f64,
}

#[inline]
fn round64(v: usize) -> usize {
    v.next_multiple_of(64)
}

fn snap_patch(need_w: usize, need_h: usize) -> (usize, usize) {
    for &(w, h) in SHAPES {
        if w >= need_w && h >= need_h {
            return (w, h);
        }
    }
    (round64(need_w), round64(need_h))
}

fn rect_cost(r: Rect, halo: usize) -> f64 {
    let (pw, ph) = snap_patch(round64(r.w + 2 * halo), round64(r.h + 2 * halo));
    PATCH_OVERHEAD_MS + (pw * ph) as f64 / PIXELS_PER_MS
}

fn make_region(r: Rect, w: usize, h: usize, halo: usize) -> Region {
    let (pw, ph) = snap_patch(round64(r.w + 2 * halo), round64(r.h + 2 * halo));
    let win_x = if w <= pw {
        0
    } else {
        (r.x as isize - halo as isize).clamp(0, (w - pw) as isize) as usize
    };
    let win_y = if h <= ph {
        0
    } else {
        (r.y as isize - halo as isize).clamp(0, (h - ph) as isize) as usize
    };
    Region {
        rect: r,
        pw,
        ph,
        win_x,
        win_y,
        off_x: r.x - win_x,
        off_y: r.y - win_y,
    }
}

// Keep the stride-64 pyramid on its full-frame sampling grid. Vulkan can
// run any aligned extent, including a narrow strip spanning one dimension.
fn inter_region(r: Rect, w: usize, h: usize, halo: usize) -> Region {
    let win_x = r.x.saturating_sub(halo) / 64 * 64;
    let win_y = r.y.saturating_sub(halo) / 64 * 64;
    Region {
        rect: r,
        win_x,
        win_y,
        pw: round64((r.x + r.w + halo).min(w)) - win_x,
        ph: round64((r.y + r.h + halo).min(h)) - win_y,
        off_x: r.x - win_x,
        off_y: r.y - win_y,
    }
}

/// Row-run rectangles over the dirty block mask, merged vertically when two
/// consecutive rows have the exact same x-range.
fn row_run_rects(
    dirty: &[bool],
    nx: usize,
    ny: usize,
    block: usize,
    w: usize,
    h: usize,
) -> Vec<Rect> {
    let mut rects: Vec<Rect> = Vec::new();
    let mut open: HashMap<(usize, usize), usize> = HashMap::new();
    for sy in 0..ny {
        let y0 = sy * block;
        let y1 = (y0 + block).min(h);
        let mut next: HashMap<(usize, usize), usize> = HashMap::new();
        let mut sx = 0usize;
        while sx < nx {
            if !dirty[sy * nx + sx] {
                sx += 1;
                continue;
            }
            let x0 = sx;
            while sx < nx && dirty[sy * nx + sx] {
                sx += 1;
            }
            let px0 = x0 * block;
            let px1 = (sx * block).min(w);
            if let Some(&idx) = open.get(&(x0, sx)) {
                rects[idx].h = y1 - rects[idx].y;
                next.insert((x0, sx), idx);
            } else {
                let idx = rects.len();
                rects.push(Rect {
                    x: px0,
                    y: y0,
                    w: px1 - px0,
                    h: y1 - y0,
                });
                next.insert((x0, sx), idx);
            }
        }
        open = next;
    }
    rects
}

fn union_rect(a: Rect, b: Rect) -> Rect {
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    let x2 = (a.x + a.w).max(b.x + b.w);
    let y2 = (a.y + a.h).max(b.y + b.h);
    Rect {
        x,
        y,
        w: x2 - x,
        h: y2 - y,
    }
}

#[derive(Clone, Copy)]
struct AtlasItem {
    region: usize,
    sx: usize,
    sy: usize,
}

struct Batch {
    aw: usize,
    ah: usize,
    items: Vec<AtlasItem>,
}

fn region_cost(reg: &Region) -> f64 {
    PATCH_OVERHEAD_MS + (reg.pw * reg.ph) as f64 / PIXELS_PER_MS
}

fn atlas_cost(aw: usize, ah: usize) -> f64 {
    PATCH_OVERHEAD_MS + (aw * ah) as f64 / PIXELS_PER_MS
}

/// Pack the given regions as shelves into a multiple-of-64 atlas.  Returns
/// the smallest-area feasible atlas for these items (no extra zero gap unless
/// `gap` is non-zero).
fn try_pack(
    regions: &[Region],
    idxs: &[usize],
    max_w: usize,
    max_h: usize,
    gap: usize,
) -> Option<Batch> {
    if idxs.is_empty() {
        return None;
    }
    let mut items: Vec<usize> = idxs.to_vec();
    items.sort_by_key(|&i| {
        let r = &regions[i];
        (std::cmp::Reverse(r.ph), std::cmp::Reverse(r.pw))
    });
    let min_w = round64(items.iter().map(|&i| regions[i].pw).max().unwrap_or(64));
    let sum_w = items.iter().map(|&i| regions[i].pw + gap).sum::<usize>() + gap;
    let max_candidate = min_w.max(round64(sum_w.min(max_w)));
    let mut best: Option<(usize, usize, Vec<AtlasItem>)> = None;
    let mut aw = min_w;
    while aw <= max_candidate && aw <= max_w {
        let mut x = 0usize;
        let mut y = 0usize;
        let mut row_h = 0usize;
        let mut placed = Vec::with_capacity(items.len());
        let mut ok = true;
        for &i in &items {
            let r = &regions[i];
            if x > 0 && x + r.pw > aw {
                y += row_h + gap;
                x = 0;
                row_h = 0;
            }
            if x + r.pw > aw || y + r.ph > max_h {
                ok = false;
                break;
            }
            placed.push(AtlasItem { region: i, sx: x, sy: y });
            x += r.pw + gap;
            row_h = row_h.max(r.ph);
        }
        if ok {
            let ah = round64(y + row_h);
            if ah <= max_h {
                let area = aw * ah;
                if best.as_ref().is_none_or(|(bw, bh, _)| area < bw * bh) {
                    best = Some((aw, ah, placed));
                }
            }
        }
        aw += 64;
    }
    best.map(|(aw, ah, items)| Batch { aw, ah, items })
}

/// Plan atlas groups for one pair: if packing all moving regions saves cost,
/// use one atlas; otherwise pack the best prefix of smallest regions and keep
/// the rest as standalone patches.
fn plan_batches(regions: &[Region], w: usize, h: usize, gap: usize) -> Vec<Batch> {
    let mut remaining: Vec<usize> = (0..regions.len()).collect();
    let mut out = Vec::new();
    while !remaining.is_empty() {
        if remaining.len() == 1 {
            let i = remaining[0];
            let r = &regions[i];
            out.push(Batch {
                aw: r.pw,
                ah: r.ph,
                items: vec![AtlasItem { region: i, sx: 0, sy: 0 }],
            });
            break;
        }
        let single_sum: f64 = remaining.iter().map(|&i| region_cost(&regions[i])).sum();
        if let Some(b) = try_pack(regions, &remaining, w, h, gap)
            && single_sum - atlas_cost(b.aw, b.ah) > 1.0
        {
            out.push(b);
            break;
        }
        let mut sorted = remaining.clone();
        sorted.sort_by(|&a, &b| {
            let aa = regions[a].pw * regions[a].ph;
            let bb = regions[b].pw * regions[b].ph;
            aa.cmp(&bb).then(a.cmp(&b))
        });
        let mut best: Option<(f64, Batch)> = None;
        for k in 2..sorted.len() {
            let subset = &sorted[..k];
            if let Some(b) = try_pack(regions, subset, w, h, gap) {
                let sum: f64 = subset.iter().map(|&i| region_cost(&regions[i])).sum();
                let saving = sum - atlas_cost(b.aw, b.ah);
                if saving > 1.0 && best.as_ref().is_none_or(|(s, _)| saving > *s) {
                    best = Some((saving, b));
                }
            }
        }
        if let Some((_, b)) = best {
            let taken: std::collections::HashSet<usize> =
                b.items.iter().map(|it| it.region).collect();
            remaining.retain(|i| !taken.contains(i));
            out.push(b);
        } else {
            for i in remaining {
                let r = &regions[i];
                out.push(Batch {
                    aw: r.pw,
                    ah: r.ph,
                    items: vec![AtlasItem { region: i, sx: 0, sy: 0 }],
                });
            }
            break;
        }
    }
    out
}

/// Greedily merge rectangles while the RIFE patch cost decreases.  Only a
/// nearby window of pairs is inspected after each merge to keep this cheap.
fn merge_rects(mut rects: Vec<Rect>, halo: usize, w: usize, h: usize, inter: bool) -> Vec<Rect> {
    let cost = |r| if inter {
        region_cost(&inter_region(r, w, h, halo))
    } else {
        rect_cost(r, halo)
    };
    loop {
        let n = rects.len();
        if n <= 1 {
            break;
        }
        let span = if n > 96 { 24 } else { n };
        let costs: Vec<f64> = rects.iter().copied().map(cost).collect();
        let mut best: Option<(f64, usize, usize, Rect)> = None;
        for i in 0..n {
            let a = rects[i];
            // Skip pairs that are far apart on the page; merging them would
            // almost never win and only burns planner time.
            for j in (i + 1)..n.min(i + span) {
                let b = rects[j];
                if a.x > b.x + b.w + 192
                    || b.x > a.x + a.w + 192
                    || a.y > b.y + b.h + 192
                    || b.y > a.y + a.h + 192
                {
                    continue;
                }
                let m = union_rect(a, b);
                let gain = costs[i] + costs[j] - cost(m);
                if gain > 0.05 && best.as_ref().is_none_or(|v| gain > v.0) {
                    best = Some((gain, i, j, m));
                }
            }
        }
        let Some((_, i, j, merged)) = best else {
            break;
        };
        rects[i] = merged;
        rects.remove(j);
    }
    rects.sort_by_key(|r| (r.y, r.x));
    let full_pw = round64(w);
    let full_ph = round64(h);
    if !inter && rects.iter().any(|&r| {
        let (pw, ph) = snap_patch(round64(r.w + 2 * halo), round64(r.h + 2 * halo));
        pw >= full_pw || ph >= full_ph
    }) {
        return vec![Rect {
            x: 0,
            y: 0,
            w,
            h,
        }];
    }
    let total: f64 = rects.iter().copied().map(cost).sum();
    let full_cost = PATCH_OVERHEAD_MS + (full_pw * full_ph) as f64 / PIXELS_PER_MS;
    if total >= full_cost * 0.98 {
        return vec![Rect {
            x: 0,
            y: 0,
            w,
            h,
        }];
    }
    rects
}

// Zero-motion compound prediction for the static background. A fresh pair
// prevents a moving foreground from persisting after it comes to a stop.
fn compound_midpoint(a: &[u16], b: &[u16], out: &mut [u16]) {
    let pixels = out.len() / 3;
    for (plane, ((dst, l), r)) in out.chunks_mut(pixels).zip(a.chunks(pixels)).zip(b.chunks(pixels)).enumerate() {
        let hi = if plane == 0 { 235 } else { 240 };
        for ((d, &x), &y) in dst.iter_mut().zip(l).zip(r) {
            // Average the two 16-bit decoder samples directly into the 12-bit RIFE plane.
            *d = (((u32::from(x) + u32::from(y) + 16) >> 5) as u16).clamp(16 << 4, hi << 4);
        }
    }
}

// Follow brightness and chroma changes in the two input frames while
// retaining the last inferred RIFE residual on stationary blocks.
// Differences of rounded midpoints telescope without accumulating rounding.
fn track_midpoint(a: &[u16], b: &[u16], prev: &mut [u16], x: &mut [u16], depth: u8) {
    let pixels = x.len() / 3;
    for plane in 0..3 {
        let start = pixels * plane;
        let range = start..start + pixels;
        let lo = 16 << (depth - 8);
        let hi = (if plane == 0 { 235 } else { 240 }) << (depth - 8);
        let src = a[range.clone()].iter().zip(&b[range.clone()]);
        for ((d, last), (&l, &r)) in x[range.clone()].iter_mut().zip(&mut prev[range]).zip(src) {
            let base = ((u32::from(l) + u32::from(r) + (1 << (16 - depth))) >> (17 - depth)) as u16;
            *d = (i32::from(*d) + i32::from(base) - i32::from(*last)).clamp(lo, hi) as u16;
            *last = base;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_patch(
    yuv: &[u16],
    w: usize,
    h: usize,
    win_x: usize,
    win_y: usize,
    pw: usize,
    ph: usize,
    out: &mut [f32],
) {
    let n = w * h;
    let plane = pw * ph;
    debug_assert_eq!(out.len(), 3 * plane);
    let (r, rest) = out.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for py in 0..ph {
        let sy = (win_y + py).min(h - 1);
        let row = sy * w;
        for px in 0..pw {
            let sx = (win_x + px).min(w - 1);
            let i = row + sx;
            let l = (yuv[i] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + i] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + i] as f32 - 32768.) * (1. / 57344.);
            let j = py * pw + px;
            r[j] = l + 1.5748 * v;
            g[j] = l - 0.18732427 * u - 0.46812427 * v;
            b[j] = l + 1.8556 * u;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paste_rgb(
    rgb: &[f32],
    pw: usize,
    ph: usize,
    off_x: usize,
    off_y: usize,
    rect: Rect,
    out: &mut [u16],
    w: usize,
    depth: u8,
) -> Result<()> {
    ensure!(rgb.len() == 3 * pw * ph, "RIFE patch shape mismatch");
    ensure!(rgb.iter().all(|v| v.is_finite()), "Non-finite RIFE output");
    let plane = pw * ph;
    let (r, rest) = rgb.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let n = out.len() / 3;
    let mul = (1u32 << (depth - 8)) as f32;
    let max = 256. * mul - 1.;
    ensure!(
        off_x + rect.w <= pw && off_y + rect.h <= ph,
        "RIFE patch core overflow"
    );
    for y in 0..rect.h {
        let src_row = (off_y + y) * pw + off_x;
        let dst_row = (rect.y + y) * w + rect.x;
        for x in 0..rect.w {
            let j = src_row + x;
            let rr = r[j];
            let gg = g[j];
            let bb = b[j];
            let l = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb;
            let code = |v: f32| -> u16 { (v * mul + 0.5).clamp(0., max) as u16 };
            out[dst_row + x] = code(16. + 219. * l);
            out[n + dst_row + x] = code(128. + (224. / 1.8556) * (bb - l));
            out[2 * n + dst_row + x] = code(128. + (224. / 1.5748) * (rr - l));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_pairs_match_scalar_rows_including_edges() {
        for (w, h) in [(2, 2), (34, 14), (1920, 70)] {
            let src: Vec<_> = (0..w * h / 4).map(|i| ((i * 613 + i / 13) % 1024) as u16).collect();
            let mut actual = vec![0; w * h];
            upsample_plane_parallel(&src, &mut actual, w, h);
            let mut expected = vec![0; w];
            for (y, row) in actual.chunks_exact(w).enumerate() {
                fill_chroma_row(&src, &mut expected, y, w, w / 2, h / 2);
                assert_eq!(row, expected);
            }
        }
    }

    #[test]
    fn fp16_atlas_keeps_gutters_and_replicates_the_last_pixel() {
        let (w, h) = (19, 3);
        let input: Vec<u16> = (0..3*w*h).map(|i| ((i * 337) % 1024 * 64) as u16).collect();
        let mut out = vec![u16::MAX; 4*26*3];
        extract_patch_f16(&input, w, h, 2, 1, 21, 4, &mut out[3..], 26, false);
        for y in 0..4 {
            for x in 0..26 {
                let pos = (y*26+x)*3;
                if !(1..=21).contains(&x) {
                    assert_eq!(&out[pos..pos+3], &[u16::MAX; 3]);
                    continue;
                }
                let i = (1+y).min(h-1)*w + (x+1).min(w-1);
                let l = (input[i] as f32-4096.)*(1./56064.);
                let u = (input[i+w*h] as f32-32768.)*(1./57344.);
                let v = (input[i+2*w*h] as f32-32768.)*(1./57344.);
                let expected = [l+1.5748*v, l-0.18732427*u-0.46812427*v, l+1.8556*u]
                    .map(|v| half::f16::from_f32(v.clamp(0., 1.)).to_bits());
                assert_eq!(&out[pos..pos+3], &expected);
            }
        }
    }

    #[test]
    fn paste_half_matches_scalar_for_offsets_and_odd_widths() {
        let (w, h) = (53, 13);
        let rgb: Vec<_> = (0..w*h*3).map(|i| {
            half::f16::from_f32((i * 2311 % 4096) as f32 / 3072. - 0.1).to_bits()
        }).collect();
        let rect = Rect { x: 1, y: 2, w: 45, h: 10 };
        for depth in [10, 12] {
            let mut got = vec![0; rgb.len()];
            let mut expected = got.clone();
            paste_rgb_hwc_f16(&rgb, w, h, 4, 1, rect, &mut got, w, depth).unwrap();
            for i in 0..rect.w {
                let strip = Rect { x: rect.x+i, w: 1, ..rect };
                paste_rgb_hwc_f16(&rgb, w, h, 4+i, 1, strip, &mut expected, w, depth).unwrap();
            }
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn psnr_motion_uses_squared_error_and_previous_pair() {
        let a = [0u16; 9];
        let mut b = a;
        b[8] = 655;
        let mut prev = [false; 4];
        let mut dirty = [false; 4];
        for (db, expected) in [(39., false), (41., true), (39., true), (39., false)] {
            mark_dirty(&mut prev, &a, &b, 3, 3, 2, 0., Some(db), &mut dirty);
            assert_eq!(dirty, [false, false, false, expected]);
        }
    }

    #[test]
    fn sampled_motion_matches_scalar_on_ragged_edges() {
        let (w, h) = (87, 41);
        let a: Vec<_> = (0..w*h).map(|i| (i * 5413) as u16).collect();
        let b: Vec<_> = (0..w*h).map(|i| (i * 5399) as u16).collect();
        for threshold in [0., 26., 48., 98., 255.] {
            let mut dirty = [false; 6];
            mark_dirty(&mut [false; 6], &a, &b, w, h, 32, threshold, None, &mut dirty);
            for (idx, &changed) in dirty.iter().enumerate() {
                let (x, y) = (idx % 3 * 32, idx / 3 * 32);
                let mut sum = 0;
                let mut count = 0;
                for j in (y..h.min(y+32)).step_by(2) {
                    for i in (j*w+x..j*w+w.min(x+32)).step_by(2) {
                        sum += a[i].abs_diff(b[i]) as u32;
                        count += 1;
                    }
                }
                assert_eq!(changed, sum as f32 > threshold * 256. * count as f32);
            }
        }
    }

    #[test]
    fn dirty_mask_expires_after_one_held_pair() {
        let a = [0u16; 16];
        let b = [257u16; 16];
        let mut prev = [false];
        let mut dirty = [false];
        for (left, right, expected) in [(&a, &b, true), (&b, &b, true), (&b, &b, false)] {
            assert_eq!(mark_dirty(&mut prev, left, right, 4, 4, 4, 1., None, &mut dirty),
                       (u64::from(expected), 1));
            assert_eq!(dirty[0], expected);
        }
    }

    #[test]
    fn tracking_midpoints_retains_the_residual_after_a_fade() {
        for depth in [10, 12] {
            let mut mid = [0; 3];
            let mut x = [0; 3];
            track_midpoint(&[24000; 3], &[24000; 3], &mut mid, &mut x, depth);
            x[0] += 3;
            x[1] -= 2;
            let first = x;
            for i in 1..101 {
                track_midpoint(&[24000 + 13 * i; 3], &[24000 + 33 * i; 3], &mut mid, &mut x, depth);
            }
            track_midpoint(&[24000; 3], &[24000; 3], &mut mid, &mut x, depth);
            assert_eq!(x, first);
        }
    }

    #[test]
    fn stationary_midpoint_tracks_both_inputs_and_legal_range() {
        let a = [0, 4096, 32000, 32000, 32768, 32768];
        let b = [0, 4224, 33000, 33000, 32768, 32768];
        let mut x = [0; 6];
        compound_midpoint(&a, &b, &mut x);
        assert_eq!(x, [256, 260, 2031, 2031, 2048, 2048]);
    }

    #[test]
    fn aligned_patch_preserves_phase_and_stays_inside_padded_frame() {
        let r = Rect { x: 1824, y: 960, w: 96, h: 120 };
        let reg = inter_region(r, 1920, 1080, 16);
        assert_eq!((reg.win_x, reg.win_y), (1792, 896));
        assert_eq!((reg.pw, reg.ph), (128, 192));
        assert_eq!((reg.off_x, reg.off_y), (32, 64));
    }

    #[test]
    fn snap_patch_picks_smallest_fitting_shape() {
        assert_eq!(snap_patch(100, 100), (128, 128));
        assert_eq!(snap_patch(150, 100), (192, 128));
        assert_eq!(snap_patch(400, 300), (448, 320));
        assert_eq!(snap_patch(1920, 1088), (1920, 1088));
    }

    #[test]
    fn row_runs_merge_vertically_and_greedy_keeps_cover() {
        // 4x4 block grid, block=16: a 2x2 dirty square becomes one rect.
        let nx = 4;
        let ny = 4;
        let mut dirty = vec![false; nx * ny];
        for y in 1..3 {
            for x in 1..3 {
                dirty[y * nx + x] = true;
            }
        }
        let rects = row_run_rects(&dirty, nx, ny, 16, 64, 64);
        assert_eq!(rects.len(), 1);
        assert_eq!((rects[0].x, rects[0].y, rects[0].w, rects[0].h), (16, 16, 32, 32));
        let merged = merge_rects(rects, 16, 1920, 1080, false);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].w, 32);
    }

    #[test]
    fn merge_never_increases_cost_for_sparse_corners() {
        let rects = vec![
            Rect { x: 0, y: 0, w: 32, h: 32 },
            Rect { x: 1600, y: 0, w: 32, h: 32 },
            Rect { x: 0, y: 900, w: 32, h: 32 },
            Rect { x: 1600, y: 900, w: 32, h: 32 },
        ];
        let before: f64 = rects.iter().map(|&r| rect_cost(r, 16)).sum();
        let merged = merge_rects(rects, 16, 1920, 1080, false);
        let after: f64 = merged.iter().map(|&r| rect_cost(r, 16)).sum();
        assert!(after <= before + 1e-9);
        assert!(merged.len() <= 4);
    }
}

fn narrow_into(src: &[u16], dst: &mut [u16], shift: u32) {
    debug_assert_eq!(src.len(), dst.len());
    if shift == 0 {
        dst.copy_from_slice(src);
    } else {
        let add = 1u16 << (shift - 1);
        for (s, d) in src.iter().zip(dst) {
            *d = s.saturating_add(add) >> shift;
        }
    }
}

pub(crate) fn fill_rgb_f16(yuv: &[u16], w: usize, h: usize, dst_w: usize, dst_h: usize, out: &mut [u16]) {
    debug_assert_eq!(out.len(), dst_w * dst_h * 3);
    extract_patch_f16(yuv, w, h, 0, 0, w, h, out, dst_w, false);
}

fn fill_chroma_row(src: &[u16], row: &mut [u16], y: usize, w: usize, cw: usize, ch: usize) {
    let (wtop, wbot, r0, r1) = if y == 0 {
        (4u32, 0u32, 0usize, 0usize)
    } else {
        let ky = (y - 1) / 2;
        let r0 = ky.min(ch - 1);
        let r1 = (ky + 1).min(ch - 1);
        if y & 1 == 1 {
            (3u32, 1u32, r0, r1)
        } else {
            (1u32, 3u32, r0, r1)
        }
    };
    let base0 = r0 * cw;
    let base1 = r1 * cw;
    let a = src[base0] as u32;
    let c = src[base1] as u32;
    row[0] = (((wtop * a + wbot * c + 2) >> 2) << 6) as u16;
    for x in 0..cw {
        let nx = (x + 1).min(cw - 1);
        let a = src[base0 + x] as u32;
        let b = src[base0 + nx] as u32;
        let c = src[base1 + x] as u32;
        let d = src[base1 + nx] as u32;
        let h0x1 = (3 * a + b + 2) >> 2;
        let h0x2 = (a + 3 * b + 2) >> 2;
        let h1x1 = (3 * c + d + 2) >> 2;
        let h1x2 = (c + 3 * d + 2) >> 2;
        let x1 = 2 * x + 1;
        let x2 = 2 * x + 2;
        if x1 < w {
            row[x1] = (((wtop * h0x1 + wbot * h1x1 + 2) >> 2) << 6) as u16;
        }
        if x2 < w {
            row[x2] = (((wtop * h0x2 + wbot * h1x2 + 2) >> 2) << 6) as u16;
        }
    }
}

/// Fill two consecutive output rows y1=2k+1 and y2=2k+2 from chroma cells.
fn fill_pair(
    src: &[u16],
    out0: &mut [u16],
    out1: &mut [u16],
    y1: usize,
    w: usize,
    cw: usize,
    ch: usize,
) {
    let ky = ((y1 - 1) / 2).min(ch - 1);
    let r0 = ky * cw;
    let r1 = (ky + 1).min(ch - 1) * cw;
    // For 10-bit samples the two rounded interpolation sums fit in u16.
    // Bounded slices let LLVM vectorize the row without per-pixel checks.
    let top = &src[r0..r0 + cw];
    let bottom = &src[r1..r1 + cw];
    let a = top[0];
    let c = bottom[0];
    out0[0] = (((3 * a + c + 2) >> 2) << 6) as u16;
    out1[0] = (((a + 3 * c + 2) >> 2) << 6) as u16;
    let a = top[cw - 1];
    let c = bottom[cw - 1];
    out0[w - 1] = ((3 * a + c + 2) >> 2) << 6;
    out1[w - 1] = ((a + 3 * c + 2) >> 2) << 6;
    let even = out0[1..w - 1].chunks_exact_mut(2);
    let odd = out1[1..w - 1].chunks_exact_mut(2);
    for ((ab, cd), (o0, o1)) in top.windows(2).zip(bottom.windows(2)).zip(even.zip(odd)) {
        let (a, b, c, d) = (ab[0], ab[1], cd[0], cd[1]);
        let h0x1 = (3 * a + b + 2) >> 2;
        let h0x2 = (a + 3 * b + 2) >> 2;
        let h1x1 = (3 * c + d + 2) >> 2;
        let h1x2 = (c + 3 * d + 2) >> 2;
        o0[0] = ((3 * h0x1 + h1x1 + 2) >> 2) << 6;
        o0[1] = ((3 * h0x2 + h1x2 + 2) >> 2) << 6;
        o1[0] = ((h0x1 + 3 * h1x1 + 2) >> 2) << 6;
        o1[1] = ((h0x2 + 3 * h1x2 + 2) >> 2) << 6;
    }
}

fn upsample_plane_parallel(src: &[u16], dst: &mut [u16], w: usize, h: usize) {
    let cw = w / 2;
    let ch = h / 2;
    fill_chroma_row(src, &mut dst[..w], 0, w, cw, ch);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 4);
    let pairs = (h - 1 + 1) / 2;
    let pairs_per = (pairs + threads - 1) / threads;
    let rows_per = (pairs_per * 2).max(2);
    let rest = &mut dst[w..];
    std::thread::scope(|scope| {
        let mut start_row = 1usize;
        for chunk in rest.chunks_mut(rows_per * w) {
            let nrows = chunk.len() / w;
            let sr = start_row;
            scope.spawn(move || {
                let mut i = 0usize;
                while i + 1 < nrows {
                    let (o0, o1) = chunk[i * w..(i + 2) * w].split_at_mut(w);
                    fill_pair(src, o0, o1, sr + i, w, cw, ch);
                    i += 2;
                }
                if i < nrows {
                    fill_chroma_row(src, &mut chunk[i * w..(i + 1) * w], sr + i, w, cw, ch);
                }
            });
            start_row += nrows;
        }
    });
}

fn upsample_420_to_444(raw: &[u16], w: usize, h: usize, out: &mut [u16]) {
    let n = w * h;
    let cw = w / 2;
    let ch = h / 2;
    debug_assert_eq!(raw.len(), n + 2 * cw * ch);
    debug_assert_eq!(out.len(), 3 * n);
    for (dst, &src) in out[..n].iter_mut().zip(&raw[..n]) {
        *dst = src << 6;
    }
    for plane in 0..2usize {
        let src = &raw[n + plane * cw * ch..n + (plane + 1) * cw * ch];
        let dst = &mut out[(1 + plane) * n..(2 + plane) * n];
        upsample_plane_parallel(src, dst, w, h);
    }
}

fn read_frame(
    decoder: &mut crate::video::Decoder,
    fast420: bool,
    w: usize,
    h: usize,
    out: &mut [u16],
    original: &mut [u16],
    shift: u32,
) -> Result<bool> {
    if !fast420 {
        if !decoder.read_into(out)? { return Ok(false); }
    } else {
        let Some(raw) = decoder.read_yuv()? else { return Ok(false); };
        upsample_420_to_444(raw, w, h, out);
        // Preserve the decoder's original chroma on the joint 420p10 path.
        if original.len() == raw.len() {
            original.copy_from_slice(raw);
            return Ok(true);
        }
    }
    narrow_into(out, original, shift);
    Ok(true)
}

fn original_len(len: usize, fast420: bool, shift: u32) -> usize {
    if fast420 && shift == 6 && std::env::var_os("RIFE_COMBO_420").is_some()
        && std::env::var_os("RIFE_COMBO_NATIVE_ORIG").is_some()
    { len / 2 } else { len }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn rgb_row(y: &[u16], u: &[u16], v: &[u16], out: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let end = y.len() / 8 * 8;
    assert!(u.len() >= end && v.len() >= end && out.len() >= end * 3);
    for i in (0..end).step_by(8) {
        // All loads cover exactly eight adjacent 16-bit codes. Keep the
        // original operation order and round once to nearest binary16.
        let read = |plane: &[u16], bias, scale| {
            let words = unsafe { _mm_loadu_si128(plane.as_ptr().add(i).cast()) };
            let a = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(words));
            _mm256_mul_ps(_mm256_sub_ps(a, _mm256_set1_ps(bias)), _mm256_set1_ps(scale))
        };
        let pack = |a| -> [u16; 8] {
            let b = _mm256_min_ps(_mm256_set1_ps(1.), _mm256_max_ps(a, _mm256_setzero_ps()));
            unsafe { std::mem::transmute(_mm256_cvtps_ph::<0>(b)) }
        };
        let l = read(y, 4096., 1. / 56064.);
        let cb = read(u, 32768., 1. / 57344.);
        let cr = read(v, 32768., 1. / 57344.);
        let mul = |a,b| _mm256_mul_ps(a, _mm256_set1_ps(b));
        let r = pack(_mm256_add_ps(l, mul(cr, 1.5748)));
        let g = pack(_mm256_sub_ps(_mm256_sub_ps(l, mul(cb, 0.18732427)), mul(cr, 0.46812427)));
        let b = pack(_mm256_add_ps(l, mul(cb, 1.8556)));
        let dst = &mut out[3*i..3*i+24];
        for k in 0..8 {
            dst[3*k..3*k+3].copy_from_slice(&[r[k],g[k],b[k]]);
        }
    }
    end
}

fn extract_patch_f16(
    yuv: &[u16],
    w: usize,
    h: usize,
    win_x: usize,
    win_y: usize,
    pw: usize,
    ph: usize,
    out: &mut [u16],
    stride: usize,
    zero_pad: bool,
) {
    let n = w * h;
    let inside = pw.min(w.saturating_sub(win_x));
    for py in 0..ph {
        let row = (win_y + py).min(h - 1) * w;
        let dst = &mut out[py*stride*3..(py*stride+pw)*3];
        if zero_pad && win_y + py >= h {
            dst.fill(0);
            continue;
        }
        if zero_pad { dst[inside*3..].fill(0); }
        let first = 0;
        #[cfg(target_arch = "x86_64")]
        let first = if inside > 0 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
            let plane = |p: usize| {
                let i = p * n + row + win_x;
                &yuv[i..i+inside]
            };
            unsafe { rgb_row(plane(0), plane(1), plane(2), dst) }
        } else { first };
        for px in first..if zero_pad { inside } else { pw } {
            let i = row + (win_x + px).min(w - 1);
            let l = (yuv[i] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + i] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + i] as f32 - 32768.) * (1. / 57344.);
            let f = |x: f32| half::f16::from_f32(x.clamp(0., 1.)).to_bits();
            dst[px*3] = f(l + 1.5748 * v);
            dst[px*3+1] = f(l - 0.18732427 * u - 0.46812427 * v);
            dst[px*3+2] = f(l + 1.8556 * u);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn paste_row(rgb: &[u16], out: &mut [u16], n: usize, mul: f32, max: f32) -> usize {
    use std::arch::x86_64::*;
    let end = rgb.len() / 24 * 8;
    assert!(out.len() >= 2*n + end);
    let scale = |v, k| _mm256_mul_ps(v, _mm256_set1_ps(k));
    for x in (0..end).step_by(8) {
        let src = &rgb[3*x..3*x+24];
        let channel = |c: usize| {
            let bits: [u16; 8] = std::array::from_fn(|i| src[3*i+c]);
            _mm256_cvtph_ps(unsafe { std::mem::transmute(bits) })
        };
        let (r, g, b) = (channel(0), channel(1), channel(2));
        let l = _mm256_add_ps(_mm256_add_ps(scale(r, 0.2126), scale(g, 0.7152)), scale(b, 0.0722));
        let mut store = |offset: usize, bias, value| {
            let v = scale(_mm256_add_ps(_mm256_set1_ps(bias), value), mul);
            let v = _mm256_max_ps(_mm256_add_ps(v, _mm256_set1_ps(0.5)), _mm256_setzero_ps());
            let v = _mm256_cvttps_epi32(_mm256_min_ps(v, _mm256_set1_ps(max)));
            let packed = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(offset+x).cast(), packed) };
        };
        store(0, 16., scale(l, 219.));
        store(n, 128., scale(_mm256_sub_ps(b, l), 224. / 1.8556));
        store(2*n, 128., scale(_mm256_sub_ps(r, l), 224. / 1.5748));
    }
    end
}

#[allow(clippy::too_many_arguments)]
fn paste_rgb_hwc_f16(
    rgb: &[u16],
    pw: usize,
    ph: usize,
    off_x: usize,
    off_y: usize,
    rect: Rect,
    out: &mut [u16],
    w: usize,
    depth: u8,
) -> Result<()> {
    ensure!(rgb.len() == pw * ph * 3, "RIFE f16 output shape mismatch");
    let n = out.len() / 3;
    let mul = (1u32 << (depth - 8)) as f32;
    let max = 256. * mul - 1.;
    ensure!(
        off_x + rect.w <= pw && off_y + rect.h <= ph,
        "RIFE f16 output core overflow"
    );
    for y in 0..rect.h {
        let src_row = (off_y + y) * pw + off_x;
        let dst_row = (rect.y + y) * w + rect.x;
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
            let row = &rgb[3*src_row..3*(src_row+rect.w)];
            start = unsafe { paste_row(row, &mut out[dst_row..], n, mul, max) };
        }
        for x in start..rect.w {
            let j = (src_row + x) * 3;
            let rr = half::f16::from_bits(rgb[j]).to_f32();
            let gg = half::f16::from_bits(rgb[j + 1]).to_f32();
            let bb = half::f16::from_bits(rgb[j + 2]).to_f32();
            let l = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb;
            let code = |v: f32| -> u16 { (v * mul + 0.5).clamp(0., max) as u16 };
            out[dst_row + x] = code(16. + 219. * l);
            out[n + dst_row + x] = code(128. + (224. / 1.8556) * (bb - l));
            out[2 * n + dst_row + x] = code(128. + (224. / 1.5748) * (rr - l));
        }
    }
    Ok(())
}

fn open_shape_graph(
    graphs: &mut HashMap<(usize, usize), Graph>,
    shape: (usize, usize),
    opt: &Args,
    open_ms: &mut f64,
) -> Result<()> {
    if graphs.contains_key(&shape) {
        return Ok(());
    }
    let t = Instant::now();
    let g = Graph::open(
        opt.rife.as_ref().unwrap(),
        shape.0,
        shape.1,
        opt.depth,
        0,
        true,
    )
    .with_context(|| format!("Open RIFE reuse session {}x{}", shape.0, shape.1))?;
    *open_ms += t.elapsed().as_secs_f64() * 1000.;
    graphs.insert(shape, g);
    Ok(())
}

fn open_full_graph(
    full: &mut Option<Graph>,
    w: usize,
    h: usize,
    opt: &Args,
    open_ms: &mut f64,
) -> Result<()> {
    if full.is_some() {
        return Ok(());
    }
    let t = Instant::now();
    let g = Graph::open(opt.rife.as_ref().unwrap(), w, h, opt.depth, 0, true)?;
    *open_ms += t.elapsed().as_secs_f64() * 1000.;
    *full = Some(g);
    Ok(())
}

/// Full-frame RIFE matching the baseline Graph::open(w, h) padding semantics:
/// the graph zero-pads the bottom/right to a multiple of 64 inside run().
#[allow(clippy::too_many_arguments)]
fn run_full_frame(
    full: &mut Option<Graph>,
    a16: &[u16],
    b16: &[u16],
    w: usize,
    h: usize,
    opt: &Args,
    out: &mut [u16],
    patch_a: &mut Vec<f32>,
    patch_b: &mut Vec<f32>,
    times: &mut Times,
    counters: &mut Counters,
) -> Result<()> {
    open_full_graph(full, w, h, opt, &mut times.open_ms)?;
    patch_a.resize(3 * w * h, 0.);
    patch_b.resize(3 * w * h, 0.);
    let t = Instant::now();
    extract_patch(a16, w, h, 0, 0, w, h, patch_a);
    extract_patch(b16, w, h, 0, 0, w, h, patch_b);
    times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
    let t = Instant::now();
    let rgb = full.as_mut().unwrap().run(patch_a, Some(patch_b), 0.5)?;
    times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
    let rect = Rect {
        x: 0,
        y: 0,
        w,
        h,
    };
    let t = Instant::now();
    paste_rgb(&rgb, w, h, 0, 0, rect, out, w, opt.depth)?;
    times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
    counters.rife_patches += 1;
    let pixels = round64(w) as u64 * round64(h) as u64;
    counters.rife_pixels += pixels;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_full_frame_vk(
    net: &mut Option<RifeNet>,
    a16: &[u16],
    b16: &[u16],
    w: usize,
    h: usize,
    opt: &Args,
    out: &mut [u16],
    pa: &mut Vec<u16>,
    pb: &mut Vec<u16>,
    times: &mut Times,
    counters: &mut Counters,
) -> Result<()> {
    let wp = round64(w);
    let hp = round64(h);
    let n = net.as_ref().context("RIFE Vulkan engine not opened")?;
    ensure!(
        wp <= n.max_shape().0 && hp <= n.max_shape().1,
        "RIFE Vulkan max shape smaller than video"
    );
    pa.resize(wp * hp * 3, 0);
    pb.resize(wp * hp * 3, 0);
    let t = Instant::now();
    pa.fill(0);
    pb.fill(0);
    fill_rgb_f16(a16, w, h, wp, hp, pa);
    fill_rgb_f16(b16, w, h, wp, hp, pb);
    times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
    let t = Instant::now();
    let rgb = net
        .as_mut()
        .unwrap()
        .run_rgb_f16_mapped(wp, hp, pa, pb, 0.5)?;
    times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
    let rect = Rect { x: 0, y: 0, w, h };
    let t = Instant::now();
    paste_rgb_hwc_f16(rgb, wp, hp, 0, 0, rect, out, w, opt.depth)?;
    times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
    counters.rife_patches += 1;
    counters.rife_pixels += (wp * hp) as u64;
    Ok(())
}

fn send_frame<W: std::io::Write>(
    output: &mut crate::video::Output<W>,
    planes: &[u16],
    times: &mut Times,
    limit: u64,
    tag: &'static str,
) -> Result<bool> {
    if output.count >= limit {
        return Ok(false);
    }
    let t = Instant::now();
    if tag.contains("XREUSE_FULL")
        && std::env::var_os("RIFE_COMBO_SPARSE_FRAMES").is_some()
    {
        output.send_alias(tag)?;
        times.output_ms += t.elapsed().as_secs_f64() * 1000.;
        return Ok(true);
    }
    if std::env::var_os("RIFE_COMBO_TAGS").is_some() {
        output.set_next_frame_tag(tag);
    }
    output.send_yuv(planes)?;
    times.output_ms += t.elapsed().as_secs_f64() * 1000.;
    Ok(true)
}

pub(crate) fn vk_weights_path(opt: &Args) -> Result<std::path::PathBuf> {
    if let Some(path) = opt.rife.as_ref().filter(|p| matches!(crate::ext(p).as_str(), "bin" | "rifevk")) {
        return Ok(path.clone());
    }
    if let Some(p) = std::env::var_os("RIFE_VK_WEIGHTS") {
        return Ok(std::path::PathBuf::from(p));
    }
    let name = opt
        .rife
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let file = if name.contains("heavy") {
        "rife-vk-heavy.bin"
    } else if name.contains("rife4.26") {
        "rife-vk-426.bin"
    } else {
        anyhow::bail!("--rife-vk supports rife4.26.pkl and rife4.26.heavy.pkl only");
    };
    Ok(crate::cache_dir("weights")?.join(file))
}

pub fn run(opt: &Args, source: &crate::video::Source, overall: Instant) -> Result<()> {
    ensure!(opt.rife.is_some(), "--rife-reuse needs --rife");
    ensure!(opt.factor == 2, "--rife-reuse currently supports --factor 2 only");
    ensure!(
        (8..=128).contains(&opt.rife_reuse_block),
        "--rife-reuse-block must be 8..=128"
    );
    ensure!(
        opt.rife_reuse_threshold.is_finite() && (0.0..=64.0).contains(&opt.rife_reuse_threshold),
        "--rife-reuse-threshold must be 0..=64 (8-bit mean absolute luma difference)"
    );
    ensure!(opt.rife_reuse_halo <= 128, "--rife-reuse-halo must be <= 128");
    let w = source.w;
    let h = source.h;
    ensure!(w > 0 && h > 0, "Invalid frame size");
    let halo = opt.rife_reuse_halo as usize;
    let block = opt.rife_reuse_block as usize;
    let threshold = opt.rife_reuse_threshold;
    let inter = std::env::var_os("RIFE_COMBO_INTER").is_some();
    let guard = !inter && std::env::var_os("RIFE_REUSE_GUARD").is_some();
    ensure!(!inter || (opt.rife_vk && opt.depth == 12), "RIFE inter requires Vulkan and C444p12");
    let shift = 16u32 - opt.depth as u32;
    ensure!((8..=16).contains(&opt.depth), "Invalid output depth");
    let nx = w.div_ceil(block);
    let ny = h.div_ceil(block);

    let fast420 = opt.rife_vk && !opt.rife_vk_full_decode && source.native420_supported();
    let mut decoder = if fast420 {
        crate::video::Decoder::start_420_fast(opt, source)?
    } else {
        crate::video::Decoder::start(opt, source, None, 1)?
    };
    let mut output = crate::video::Output::new(io::stdout().lock(), source, 1, 2, opt, false)?;
    let limit = opt.frames.unwrap_or(u64::MAX);

    let mut counters = Counters::default();
    let mut times = Times::default();
    let mut t = Instant::now();
    let mut a16 = vec![0u16; w * h * 3];
    let mut b16 = vec![0u16; a16.len()];
    let len = a16.len();
    let orig = original_len(len, fast420, shift);
    let mut a10 = vec![0u16; orig];
    let mut b10 = vec![0u16; orig];
    ensure!(read_frame(&mut decoder, fast420, w, h, &mut a16, &mut a10, shift)?, "No frames decoded");
    counters.source_frames += 1;
    times.decode_ms += t.elapsed().as_secs_f64() * 1000.;

    let mut x10 = vec![0u16; len];
    let mut midpoint = (guard && (10..=12).contains(&opt.depth) && std::env::var_os("RIFE_REUSE_TRACK").is_some())
        .then(|| vec![0u16; len]);
    let mut previous_motion = vec![false; nx * ny];
    let mut samples = scene_samples(&a16);
    let mut has_prev_x = false;
    let mut dirty_blocks = vec![false; nx * ny];
    let mut graphs: HashMap<(usize, usize), Graph> = HashMap::new();
    let mut opened_shapes: Vec<[usize; 2]> = Vec::new();
    let mut full_graph: Option<Graph> = None;
    let mut patch_a: Vec<f32> = Vec::new();
    let mut patch_b: Vec<f32> = Vec::new();
    let mut vk_net: Option<RifeNet> = if opt.rife_vk {
        let path = vk_weights_path(opt)?;
        let t = Instant::now();
        let n = RifeNet::open_on_adapter(&path, round64(w), round64(h), opt.adapter)
            .with_context(|| format!("Open RIFE Vulkan weights {}", path.display()))?;
        times.open_ms += t.elapsed().as_secs_f64() * 1000.;
        opened_shapes.push([round64(w), round64(h)]);
        Some(n)
    } else {
        None
    };
    let mut vk_a: Vec<u16> = Vec::new();
    let mut vk_b: Vec<u16> = Vec::new();
    let mut atlas_a = Vec::new();
    let mut atlas_b = Vec::new();

    std::thread::scope(|scope| -> Result<()> {
    // Keep at most one prepared frame queued. The second channel recycles
    // both planes after the preceding pair has finished using them.
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let (recycle, pool) = std::sync::mpsc::sync_channel::<(Vec<u16>, Vec<u16>)>(2);
    let mut sync = Some(decoder);
    if fast420 && opt.input.is_file() {
        let mut reader = sync.take().unwrap();
        scope.spawn(move || {
            for _ in 0..limit.div_ceil(2) {
                let (mut src, mut dst) = pool.try_recv().unwrap_or_else(|_| (vec![0; len], vec![0; orig]));
                match read_frame(&mut reader, fast420, w, h, &mut src, &mut dst, shift) {
                    Ok(true) => (),
                    Ok(false) => break,
                    Err(e) => { let _ = tx.send(Err(e)); break; }
                }
                if tx.send(Ok((src, dst))).is_err() { break; }
            }
        });
    }
    loop {
        let loop_start = Instant::now();
        let orig = if inter { " KTYPE=INTER_ORIG" } else { " KTYPE=ORIG" };
        let original = if shift == 0 { &a16 } else { &a10 };
        if !send_frame(&mut output, original, &mut times, limit, orig)? {
            break;
        }
        t = Instant::now();
        let next = if let Some(reader) = sync.as_mut() {
            let ok = read_frame(reader, fast420, w, h, &mut b16, &mut b10, shift)?;
            ok
        } else if let Ok(frame) = rx.recv() {
            let (src, dst) = frame?;
            let _ = recycle.try_send((b16, b10));
            (b16, b10) = (src, dst);
            true
        } else {
            false
        };
        times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
        if !next {
            let _ = send_frame(&mut output, original, &mut times, limit, orig)?;
            break;
        };
        counters.source_frames += 1;
        counters.pairs += 1;
        counters.full_frame_pixels += (w * h) as u64;
        // Same cut decision as baseline interpolate().
        t = Instant::now();
        let sb = scene_samples(&b16);
        let cut = crate::scene_cut(&samples, &sb, opt.scene_threshold);
        // Large displacements can leave the context of a local RIFE crop.
        // Fall back to the full network without changing scene cut decisions.
        let wide_motion = guard && samples.iter().zip(&sb)
            .map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
            > samples.len() as f32 * crate::reuse::mse_limit(24.);
        samples = sb;
        times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
        if cut {
            counters.cut_pairs += 1;
            counters.cut_indices.push(counters.pairs - 1);
            let ok = send_frame(&mut output, original, &mut times, limit,
                if inter { " KTYPE=INTER_CUT" } else { " KTYPE=ORIG" })?;
            has_prev_x = false;
            previous_motion.fill(false);
            std::mem::swap(&mut a16, &mut b16);
            std::mem::swap(&mut a10, &mut b10);
            counters.pair_ms.push(loop_start.elapsed().as_secs_f64() * 1000.0);
            if !ok {
                break;
            }
            continue;
        }

        // The previous pair's threshold decision is equivalent to comparing
        // its MAD again. Seed it on anchors too, including after a cut.
        t = Instant::now();
        if inter { previous_motion.fill(false); }
        let (moving, total) = mark_dirty(
            &mut previous_motion, &a16, &b16, w, h, block, threshold, opt.rife_reuse_psnr, &mut dirty_blocks,
        );
        if let Some(prev) = midpoint.as_mut() {
            track_midpoint(&a16, &b16, prev, &mut x10, opt.depth);
        }
        times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
        if !has_prev_x {
            counters.anchor_pairs += 1;
            if opt.rife_plan_only {
                counters.rife_patches += 1;
                counters.rife_pixels += round64(w) as u64 * round64(h) as u64;
            } else if vk_net.is_some() {
                run_full_frame_vk(
                    &mut vk_net,
                    &a16,
                    &b16,
                    w,
                    h,
                    opt,
                    &mut x10,
                    &mut vk_a,
                    &mut vk_b,
                    &mut times,
                    &mut counters,
                )?;
            } else {
                run_full_frame(
                    &mut full_graph,
                    &a16,
                    &b16,
                    w,
                    h,
                    opt,
                    &mut x10,
                    &mut patch_a,
                    &mut patch_b,
                    &mut times,
                    &mut counters,
                )?;
            }
            counters.rife_pairs += 1;
        } else {
            t = Instant::now();
            counters.dirty_blocks += moving;
            counters.total_blocks += total;
            let rects = if wide_motion {
                vec![Rect { x: 0, y: 0, w, h }]
            } else {
                row_run_rects(&dirty_blocks, nx, ny, block, w, h)
            };
            let regions: Vec<Region> = merge_rects(rects, halo, w, h, inter)
                .into_iter()
                .map(|r| if inter { inter_region(r, w, h, halo) } else { make_region(r, w, h, halo) })
                .collect();
            times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
            if regions.is_empty() && !inter {
                counters.full_reuse_pairs += 1;
                let ok = send_frame(
                    &mut output,
                    &x10,
                    &mut times,
                    limit,
                    " KTYPE=XREUSE_FULL",
                )?;
                std::mem::swap(&mut a16, &mut b16);
                std::mem::swap(&mut a10, &mut b10);
                counters.pair_ms.push(loop_start.elapsed().as_secs_f64() * 1000.0);
                if !ok {
                    break;
                }
                continue;
            }
            let is_full = regions.len() == 1
                && regions[0].rect.x == 0
                && regions[0].rect.y == 0
                && regions[0].rect.w == w
                && regions[0].rect.h == h;
            if is_full {
                if opt.rife_plan_only {
                    counters.rife_patches += 1;
                    counters.rife_pixels += round64(w) as u64 * round64(h) as u64;
                } else if vk_net.is_some() {
                    run_full_frame_vk(
                        &mut vk_net,
                        &a16,
                        &b16,
                        w,
                        h,
                        opt,
                        &mut x10,
                        &mut vk_a,
                        &mut vk_b,
                        &mut times,
                        &mut counters,
                    )?;
                } else {
                    run_full_frame(
                        &mut full_graph,
                        &a16,
                        &b16,
                        w,
                        h,
                        opt,
                        &mut x10,
                        &mut patch_a,
                        &mut patch_b,
                        &mut times,
                        &mut counters,
                    )?;
                }
                counters.rife_pairs += 1;
            } else {
                t = Instant::now();
                if inter {
                    compound_midpoint(&a16, &b16, &mut x10);
                }
                times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
                counters.rife_pairs += u64::from(!regions.is_empty());
                if vk_net.is_some() {
                    let (max_w, max_h) = vk_net.as_ref().unwrap().max_shape();
                    let gap: usize = std::env::var("RIFE_ATLAS_GAP")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let gap = if inter { round64(gap) } else { gap };
                    let batches: Vec<Batch> = if opt.rife_no_atlas {
                        regions
                            .iter()
                            .enumerate()
                            .map(|(i, r)| Batch {
                                aw: r.pw,
                                ah: r.ph,
                                items: vec![AtlasItem { region: i, sx: 0, sy: 0 }],
                            })
                            .collect()
                    } else {
                        plan_batches(&regions, max_w, max_h, gap)
                    };
                    for batch in &batches {
                        let aw = batch.aw;
                        let ah = batch.ah;
                        if !opened_shapes.contains(&[aw, ah]) {
                            opened_shapes.push([aw, ah]);
                        }
                        if opt.rife_plan_only {
                            counters.rife_patches += 1;
                            counters.rife_pixels += (aw * ah) as u64;
                            counters.regions_total += batch.items.len() as u64;
                            if batch.items.len() > 1 {
                                counters.atlas_batches += 1;
                                counters.atlas_items += batch.items.len() as u64;
                            }
                            continue;
                        }
                        if batch.items.len() == 1 {
                            let reg = &regions[batch.items[0].region];
                            vk_a.resize(reg.pw * reg.ph * 3, 0);
                            vk_b.resize(reg.pw * reg.ph * 3, 0);
                            t = Instant::now();
                            extract_patch_f16(
                                &a16,
                                w,
                                h,
                                reg.win_x,
                                reg.win_y,
                                reg.pw,
                                reg.ph,
                                &mut vk_a, reg.pw, inter,
                            );
                            extract_patch_f16(
                                &b16,
                                w,
                                h,
                                reg.win_x,
                                reg.win_y,
                                reg.pw,
                                reg.ph,
                                &mut vk_b, reg.pw, inter,
                            );
                            times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            let rgb = vk_net.as_mut().unwrap().run_rgb_f16_mapped(
                                reg.pw, reg.ph, &vk_a, &vk_b, 0.5,
                            )?;
                            times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            paste_rgb_hwc_f16(
                                rgb,
                                reg.pw,
                                reg.ph,
                                reg.off_x,
                                reg.off_y,
                                reg.rect,
                                &mut x10,
                                w,
                                opt.depth,
                            )?;
                            times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
                            counters.rife_pixels += (reg.pw * reg.ph) as u64;
                            counters.regions_total += 1;
                        } else {
                            atlas_a.clear();
                            atlas_a.resize(aw * ah * 3, 0);
                            atlas_b.clear();
                            atlas_b.resize(aw * ah * 3, 0);
                            t = Instant::now();
                            for item in &batch.items {
                                let reg = &regions[item.region];
                                let start = (item.sy * aw + item.sx) * 3;
                                extract_patch_f16(&a16, w, h, reg.win_x, reg.win_y,
                                    reg.pw, reg.ph, &mut atlas_a[start..], aw, inter);
                                extract_patch_f16(&b16, w, h, reg.win_x, reg.win_y,
                                    reg.pw, reg.ph, &mut atlas_b[start..], aw, inter);
                            }
                            times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            let rgb = vk_net
                                .as_mut()
                                .unwrap()
                                .run_rgb_f16_mapped(aw, ah, &atlas_a, &atlas_b, 0.5)?;
                            times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            for item in &batch.items {
                                let reg = &regions[item.region];
                                paste_rgb_hwc_f16(
                                    rgb,
                                    aw,
                                    ah,
                                    item.sx + reg.off_x,
                                    item.sy + reg.off_y,
                                    reg.rect,
                                    &mut x10,
                                    w,
                                    opt.depth,
                                )?;
                            }
                            times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
                            counters.rife_pixels += (aw * ah) as u64;
                            counters.atlas_batches += 1;
                            counters.atlas_items += batch.items.len() as u64;
                            counters.regions_total += batch.items.len() as u64;
                        }
                        counters.rife_patches += 1;
                    }
                } else {
                    for reg in &regions {
                        let shape = (reg.pw, reg.ph);
                        if !graphs.contains_key(&shape) {
                            open_shape_graph(&mut graphs, shape, opt, &mut times.open_ms)?;
                            opened_shapes.push([shape.0, shape.1]);
                        }
                        patch_a.resize(3 * reg.pw * reg.ph, 0.);
                        patch_b.resize(3 * reg.pw * reg.ph, 0.);
                        t = Instant::now();
                        extract_patch(
                            &a16,
                            w,
                            h,
                            reg.win_x,
                            reg.win_y,
                            reg.pw,
                            reg.ph,
                            &mut patch_a,
                        );
                        extract_patch(
                            &b16,
                            w,
                            h,
                            reg.win_x,
                            reg.win_y,
                            reg.pw,
                            reg.ph,
                            &mut patch_b,
                        );
                        times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
                        t = Instant::now();
                        let rgb = graphs
                            .get_mut(&shape)
                            .unwrap()
                            .run(&patch_a, Some(&patch_b), 0.5)?;
                        times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
                        t = Instant::now();
                        paste_rgb(
                            &rgb,
                            reg.pw,
                            reg.ph,
                            reg.off_x,
                            reg.off_y,
                            reg.rect,
                            &mut x10,
                            w,
                            opt.depth,
                        )?;
                        times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
                        counters.rife_patches += 1;
                        counters.rife_pixels += (reg.pw * reg.ph) as u64;
                        counters.regions_total += 1;
                    }
                }
            }
        }

        if !send_frame(
            &mut output,
            &x10,
            &mut times,
            limit,
            " KTYPE=XREUSE_RECOMPUTE",
        )? {
            break;
        }
        has_prev_x = true;
        std::mem::swap(&mut a16, &mut b16);
        std::mem::swap(&mut a10, &mut b10);
        counters.pair_ms.push(loop_start.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(())
    })?;
    output.finish()?;

    let total = overall.elapsed().as_secs_f64();
    times.total_ms = total * 1000.;
    let source_frames = counters.source_frames;
    eprintln!(
        "RIFE reuse: source={} output={} pairs={} cut={} anchor={} full_reuse={} rife_pairs={} patches={} work_ratio={:.4} elapsed={:.3}s fps={:.2}",
        source_frames,
        output.count,
        counters.pairs,
        counters.cut_pairs,
        counters.anchor_pairs,
        counters.full_reuse_pairs,
        counters.rife_pairs,
        counters.rife_patches,
        if counters.full_frame_pixels > 0 {
            counters.rife_pixels as f64 / counters.full_frame_pixels as f64
        } else {
            0.0
        },
        total,
        output.count as f64 / total
    );
    if let Some(path) = &opt.rife_reuse_report {
        let report = serde_json::json!({
            "input": opt.input.to_string_lossy(),
            "model": opt.rife.as_ref().map(|p| p.to_string_lossy().to_string()),
            "width": w,
            "height": h,
            "depth": opt.depth,
            "vk": opt.rife_vk,
            "fast420": fast420,
            "factor": opt.factor,
            "scene_threshold": opt.scene_threshold,
            "block": opt.rife_reuse_block,
            "threshold": opt.rife_reuse_threshold,
            "psnr_db": opt.rife_reuse_psnr,
            "halo": opt.rife_reuse_halo,
            "source_frames": source_frames,
            "output_frames": output.count,
            "counters": counters,
            "times": times,
            "wall_secs": total,
            "output_fps": output.count as f64 / total,
            "opened_shapes": opened_shapes,
            "mode": "reuse_previous_rife_frame_rect_planner",
        });
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

/// Standalone native-Vulkan RIFE 2x path (`--rife-vk` without `--rife-reuse`):
/// every inserted frame is computed on the full 1920x1080 frame (padded to
/// multiples of 64 internally), originals pass through untouched.
pub fn run_native(opt: &Args, source: &crate::video::Source, overall: Instant) -> Result<()> {
    ensure!(opt.rife.is_some() && opt.rife_vk, "--rife-vk requires --rife");
    ensure!(opt.factor == 2, "native Vulkan RIFE supports --factor 2 only");
    let w = source.w;
    let h = source.h;
    ensure!(w > 0 && h > 0, "Invalid frame size");
    let shift = 16u32 - opt.depth as u32;
    ensure!((8..=16).contains(&opt.depth), "Invalid output depth");
    let path = vk_weights_path(opt)?;
    let mut times = Times::default();
    let t = Instant::now();
    let mut net = RifeNet::open_on_adapter(&path, round64(w), round64(h), opt.adapter)
        .with_context(|| format!("Open RIFE Vulkan weights {}", path.display()))?;
    times.open_ms = t.elapsed().as_secs_f64() * 1000.;
    let fast420 = !opt.rife_vk_full_decode && source.native420_supported();
    let mut decoder = if fast420 {
        crate::video::Decoder::start_420_fast(opt, source)?
    } else {
        crate::video::Decoder::start(opt, source, None, 1)?
    };
    let mut output = crate::video::Output::new(io::stdout().lock(), source, 1, 2, opt, false)?;
    let limit = opt.frames.unwrap_or(u64::MAX);

    let t = Instant::now();
    let mut a16 = vec![0u16; w * h * 3];
    let mut b16 = vec![0u16; a16.len()];
    let len = a16.len();
    let orig = original_len(len, fast420, shift);
    let mut a10 = vec![0u16; orig];
    let mut b10 = vec![0u16; orig];
    ensure!(read_frame(&mut decoder, fast420, w, h, &mut a16, &mut a10, shift)?, "No frames decoded");
    times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
    let mut source_frames = 1u64;
    let mut x10 = vec![0u16; len];
    let wp = round64(w);
    let hp = round64(h);
    let mut pa: Vec<u16> = Vec::new();
    let mut pb: Vec<u16> = Vec::new();
    let mut pairs = 0u64;
    let mut cut_pairs = 0u64;
    let mut rife_calls = 0u64;
    let mut frame_count = 0u64;
    loop {
        if output.count >= limit {
            break;
        }
        let t = Instant::now();
        output.send_yuv(&a10)?;
        times.output_ms += t.elapsed().as_secs_f64() * 1000.;
        frame_count += 1;
        let t = Instant::now();
        let next = read_frame(&mut decoder, fast420, w, h, &mut b16, &mut b10, shift)?;
        times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
        if !next {
            if output.count < limit {
                let t = Instant::now();
                output.send_yuv(&a10)?;
                times.output_ms += t.elapsed().as_secs_f64() * 1000.;
                frame_count += 1;
            }
            break;
        };
        source_frames += 1;
        pairs += 1;
        let t = Instant::now();
        let sa = scene_samples(&a16);
        let sb = scene_samples(&b16);
        let cut = crate::scene_cut(&sa, &sb, opt.scene_threshold);
        times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
        if cut {
            cut_pairs += 1;
            if output.count < limit {
                let t = Instant::now();
                output.send_yuv(&a10)?;
                times.output_ms += t.elapsed().as_secs_f64() * 1000.;
                frame_count += 1;
            }
            std::mem::swap(&mut a16, &mut b16);
            std::mem::swap(&mut a10, &mut b10);
            continue;
        }
        pa.resize(wp * hp * 3, 0);
        pb.resize(wp * hp * 3, 0);
        pa.fill(0);
        pb.fill(0);
        let t = Instant::now();
        fill_rgb_f16(&a16, w, h, wp, hp, &mut pa);
        fill_rgb_f16(&b16, w, h, wp, hp, &mut pb);
        times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
        let t = Instant::now();
        let rgb = net.run_rgb_f16_mapped(wp, hp, &pa, &pb, 0.5)?;
        times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
        let t = Instant::now();
        paste_rgb_hwc_f16(
            rgb,
            wp,
            hp,
            0,
            0,
            Rect { x: 0, y: 0, w, h },
            &mut x10,
            w,
            opt.depth,
        )?;
        times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
        rife_calls += 1;
        if output.count < limit {
            let t = Instant::now();
            output.send_yuv(&x10)?;
            times.output_ms += t.elapsed().as_secs_f64() * 1000.;
            frame_count += 1;
        }
        std::mem::swap(&mut a16, &mut b16);
        std::mem::swap(&mut a10, &mut b10);
    }
    output.finish()?;
    let total = overall.elapsed().as_secs_f64();
    times.total_ms = total * 1000.;
    eprintln!(
        "RIFE VK: source={} output={} pairs={} cut={} rife_calls={} elapsed={:.3}s fps={:.2}",
        source_frames,
        frame_count,
        pairs,
        cut_pairs,
        rife_calls,
        total,
        frame_count as f64 / total
    );
    if let Some(report_path) = &opt.rife_reuse_report {
        let report = serde_json::json!({
            "input": opt.input.to_string_lossy(),
            "model": opt.rife.as_ref().map(|p| p.to_string_lossy().to_string()),
            "width": w,
            "height": h,
            "depth": opt.depth,
            "vk": true,
            "fast420": fast420,
            "source_frames": source_frames,
            "output_frames": frame_count,
            "pairs": pairs,
            "cut_pairs": cut_pairs,
            "rife_calls": rife_calls,
            "times": times,
            "wall_secs": total,
            "output_fps": frame_count as f64 / total,
            "mode": "native_vulkan_rife_full_frame",
        });
        if let Some(parent) = report_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(report_path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}
