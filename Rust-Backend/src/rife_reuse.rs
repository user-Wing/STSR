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
fn merge_rects(mut rects: Vec<Rect>, halo: usize, w: usize, h: usize) -> Vec<Rect> {
    loop {
        let n = rects.len();
        if n <= 1 {
            break;
        }
        let span = if n > 96 { 24 } else { n };
        let costs: Vec<f64> = rects.iter().map(|&r| rect_cost(r, halo)).collect();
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
                let gain = costs[i] + costs[j] - rect_cost(m, halo);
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
    if rects.iter().any(|&r| {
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
    let total: f64 = rects.iter().map(|&r| rect_cost(r, halo)).sum();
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

/// Mark dirty blocks.  A block is dirty if either the previous input pair or
/// the current pair changed there, so a held frame after motion does not
/// reuse the old in-between ghost.
#[allow(clippy::too_many_arguments)]
fn mark_dirty(
    prev_a: Option<&[u16]>,
    a: &[u16],
    b: &[u16],
    w: usize,
    h: usize,
    block: usize,
    threshold: f32,
    dirty: &mut [bool],
) -> (u64, u64) {
    let nx = w.div_ceil(block);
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
            let mut sum_ab = 0u64;
            let mut sum_pa = 0u64;
            let mut cnt = 0u64;
            let mut y = by0;
            while y < y1 {
                let row = y * w;
                let mut x = bx0;
                while x < x1 {
                    let i = row + x;
                    sum_ab += a[i].abs_diff(b[i]) as u64;
                    if let Some(p) = prev_a {
                        sum_pa += p[i].abs_diff(a[i]) as u64;
                    }
                    cnt += 1;
                    x += 2;
                }
                y += 2;
            }
            let mad = (sum_ab.max(sum_pa) as f64) / cnt.max(1) as f64;
            if mad > thr {
                moving += 1;
                dirty[(by0 / block) * nx + bx0 / block] = true;
            }
            bx0 += block;
        }
        by0 += block;
    }
    (moving, total)
}

fn scene_samples(yuv: &[u16]) -> Vec<f32> {
    let n = yuv.len() / 3;
    (0..yuv.len())
        .step_by((yuv.len() / 8192).max(1))
        .map(|i| {
            let j = i % n;
            let y = (yuv[j] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + j] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + j] as f32 - 32768.) * (1. / 57344.);
            match i / n {
                0 => y + 1.5748 * v,
                1 => y - 0.18732427 * u - 0.46812427 * v,
                _ => y + 1.8556 * u,
            }
        })
        .collect()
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
        let merged = merge_rects(rects, 16, 1920, 1080);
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
        let merged = merge_rects(rects, 16, 1920, 1080);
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

fn fill_rgb_f16(yuv: &[u16], w: usize, h: usize, dst_w: usize, dst_h: usize, out: &mut [u16]) {
    let n = w * h;
    for y in 0..h {
        let row = y * w;
        let drow = y * dst_w;
        for x in 0..w {
            let i = row + x;
            let l = (yuv[i] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + i] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + i] as f32 - 32768.) * (1. / 57344.);
            let r = (l + 1.5748 * v).clamp(0., 1.);
            let g = (l - 0.18732427 * u - 0.46812427 * v).clamp(0., 1.);
            let b = (l + 1.8556 * u).clamp(0., 1.);
            let o = (drow + x) * 3;
            out[o] = half::f16::from_f32(r).to_bits();
            out[o + 1] = half::f16::from_f32(g).to_bits();
            out[o + 2] = half::f16::from_f32(b).to_bits();
        }
    }
    let _ = dst_h;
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
    let a = src[r0] as u32;
    let c = src[r1] as u32;
    out0[0] = (((3 * a + c + 2) >> 2) << 6) as u16;
    out1[0] = (((a + 3 * c + 2) >> 2) << 6) as u16;
    for x in 0..cw - 1 {
        let a = src[r0 + x] as u32;
        let b = src[r0 + x + 1] as u32;
        let c = src[r1 + x] as u32;
        let d = src[r1 + x + 1] as u32;
        let h0x1 = (3 * a + b + 2) >> 2;
        let h0x2 = (a + 3 * b + 2) >> 2;
        let h1x1 = (3 * c + d + 2) >> 2;
        let h1x2 = (c + 3 * d + 2) >> 2;
        let x1 = 2 * x + 1;
        let x2 = x1 + 1;
        out0[x1] = (((3 * h0x1 + h1x1 + 2) >> 2) << 6) as u16;
        out0[x2] = (((3 * h0x2 + h1x2 + 2) >> 2) << 6) as u16;
        out1[x1] = (((h0x1 + 3 * h1x1 + 2) >> 2) << 6) as u16;
        out1[x2] = (((h0x2 + 3 * h1x2 + 2) >> 2) << 6) as u16;
    }
    let a = src[r0 + cw - 1] as u32;
    let c = src[r1 + cw - 1] as u32;
    out0[w - 1] = (((3 * a + c + 2) >> 2) << 6) as u16;
    out1[w - 1] = (((a + 3 * c + 2) >> 2) << 6) as u16;
}

fn upsample_plane_parallel(src: &[u16], dst: &mut [u16], w: usize, h: usize) {
    let cw = w / 2;
    let ch = h / 2;
    fill_chroma_row(src, &mut dst[..w], 0, w, cw, ch);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 12);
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
) -> Result<Option<Vec<u16>>> {
    let Some(raw) = decoder.read_yuv_owned()? else {
        return Ok(None);
    };
    if !fast420 {
        return Ok(Some(raw));
    }
    let mut out = vec![0u16; w * h * 3];
    upsample_420_to_444(&raw, w, h, &mut out);
    Ok(Some(out))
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
) {
    let n = w * h;
    debug_assert_eq!(out.len(), pw * ph * 3);
    for py in 0..ph {
        let sy = (win_y + py).min(h - 1);
        let row = sy * w;
        for px in 0..pw {
            let sx = (win_x + px).min(w - 1);
            let i = row + sx;
            let l = (yuv[i] as f32 - 4096.) * (1. / 56064.);
            let u = (yuv[n + i] as f32 - 32768.) * (1. / 57344.);
            let v = (yuv[2 * n + i] as f32 - 32768.) * (1. / 57344.);
            let o = (py * pw + px) * 3;
            out[o] = half::f16::from_f32((l + 1.5748 * v).clamp(0., 1.)).to_bits();
            out[o + 1] = half::f16::from_f32((l - 0.18732427 * u - 0.46812427 * v).clamp(0., 1.)).to_bits();
            out[o + 2] = half::f16::from_f32((l + 1.8556 * u).clamp(0., 1.)).to_bits();
        }
    }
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
        for x in 0..rect.w {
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
        .run_rgb_f16(wp, hp, pa, pb, 0.5)?;
    times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
    let rect = Rect { x: 0, y: 0, w, h };
    let t = Instant::now();
    paste_rgb_hwc_f16(&rgb, wp, hp, 0, 0, rect, out, w, opt.depth)?;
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

fn vk_weights_path(opt: &Args) -> Result<std::path::PathBuf> {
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
    let mut a16 = match read_frame(&mut decoder, fast420, w, h)? {
        Some(v) => v,
        None => anyhow::bail!("No frames decoded"),
    };
    counters.source_frames += 1;
    times.decode_ms += t.elapsed().as_secs_f64() * 1000.;

    let len = a16.len();
    let mut a10 = vec![0u16; len];
    let mut b10 = vec![0u16; len];
    let mut x10 = vec![0u16; len];
    let mut prev_x10 = vec![0u16; len];
    let mut prev_a16 = vec![0u16; len];
    let mut has_prev_x = false;
    t = Instant::now();
    narrow_into(&a16, &mut a10, shift);
    times.output_ms += t.elapsed().as_secs_f64() * 1000.;
    let mut dirty_blocks = vec![false; nx * ny];
    let mut graphs: HashMap<(usize, usize), Graph> = HashMap::new();
    let mut opened_shapes: Vec<[usize; 2]> = Vec::new();
    let mut full_graph: Option<Graph> = None;
    let mut patch_a: Vec<f32> = Vec::new();
    let mut patch_b: Vec<f32> = Vec::new();
    let mut vk_net: Option<RifeNet> = if opt.rife_vk {
        let path = vk_weights_path(opt)?;
        let t = Instant::now();
        let n = RifeNet::open(&path, round64(w), round64(h))
            .with_context(|| format!("Open RIFE Vulkan weights {}", path.display()))?;
        times.open_ms += t.elapsed().as_secs_f64() * 1000.;
        opened_shapes.push([round64(w), round64(h)]);
        Some(n)
    } else {
        None
    };
    let mut vk_a: Vec<u16> = Vec::new();
    let mut vk_b: Vec<u16> = Vec::new();

    loop {
        let loop_start = Instant::now();
        if !send_frame(&mut output, &a10, &mut times, limit, " KTYPE=ORIG")? {
            break;
        }
        t = Instant::now();
        let next = read_frame(&mut decoder, fast420, w, h)?;
        times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
        let Some(mut b16) = next else {
            let _ = send_frame(&mut output, &a10, &mut times, limit, " KTYPE=ORIG")?;
            break;
        };
        counters.source_frames += 1;
        counters.pairs += 1;
        counters.full_frame_pixels += (w * h) as u64;
        t = Instant::now();
        narrow_into(&b16, &mut b10, shift);
        times.output_ms += t.elapsed().as_secs_f64() * 1000.;

        // Same cut decision as baseline interpolate().
        t = Instant::now();
        let sa = scene_samples(&a16);
        let sb = scene_samples(&b16);
        let cut = crate::scene_cut(&sa, &sb, opt.scene_threshold);
        times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
        if cut {
            counters.cut_pairs += 1;
            counters.cut_indices.push(counters.pairs - 1);
            let ok = send_frame(&mut output, &a10, &mut times, limit, " KTYPE=ORIG")?;
            has_prev_x = false;
            prev_a16.copy_from_slice(&a16);
            std::mem::swap(&mut a16, &mut b16);
            std::mem::swap(&mut a10, &mut b10);
            counters.pair_ms.push(loop_start.elapsed().as_secs_f64() * 1000.0);
            if !ok {
                break;
            }
            continue;
        }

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
            dirty_blocks.fill(false);
            let (moving, total) = mark_dirty(
                Some(&prev_a16),
                &a16,
                &b16,
                w,
                h,
                block,
                threshold,
                &mut dirty_blocks,
            );
            counters.dirty_blocks += moving;
            counters.total_blocks += total;
            let rects = row_run_rects(&dirty_blocks, nx, ny, block, w, h);
            let regions: Vec<Region> = merge_rects(rects, halo, w, h)
                .into_iter()
                .map(|r| make_region(r, w, h, halo))
                .collect();
            times.analysis_ms += t.elapsed().as_secs_f64() * 1000.;
            if regions.is_empty() {
                counters.full_reuse_pairs += 1;
                let ok = send_frame(
                    &mut output,
                    &prev_x10,
                    &mut times,
                    limit,
                    " KTYPE=XREUSE_FULL",
                )?;
                prev_a16.copy_from_slice(&a16);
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
                x10.copy_from_slice(&prev_x10);
                times.paste_ms += t.elapsed().as_secs_f64() * 1000.;
                counters.rife_pairs += 1;
                if vk_net.is_some() {
                    let (max_w, max_h) = vk_net.as_ref().unwrap().max_shape();
                    let gap: usize = std::env::var("RIFE_ATLAS_GAP")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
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
                    let mut atlas_a: Vec<u16> = Vec::new();
                    let mut atlas_b: Vec<u16> = Vec::new();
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
                                &mut vk_a,
                            );
                            extract_patch_f16(
                                &b16,
                                w,
                                h,
                                reg.win_x,
                                reg.win_y,
                                reg.pw,
                                reg.ph,
                                &mut vk_b,
                            );
                            times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            let rgb = vk_net.as_mut().unwrap().run_rgb_f16(
                                reg.pw, reg.ph, &vk_a, &vk_b, 0.5,
                            )?;
                            times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            paste_rgb_hwc_f16(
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
                                vk_a.resize(reg.pw * reg.ph * 3, 0);
                                vk_b.resize(reg.pw * reg.ph * 3, 0);
                                extract_patch_f16(
                                    &a16,
                                    w,
                                    h,
                                    reg.win_x,
                                    reg.win_y,
                                    reg.pw,
                                    reg.ph,
                                    &mut vk_a,
                                );
                                extract_patch_f16(
                                    &b16,
                                    w,
                                    h,
                                    reg.win_x,
                                    reg.win_y,
                                    reg.pw,
                                    reg.ph,
                                    &mut vk_b,
                                );
                                for ry in 0..reg.ph {
                                    let src = ry * reg.pw * 3;
                                    let dst = ((item.sy + ry) * aw + item.sx) * 3;
                                    atlas_a[dst..dst + reg.pw * 3]
                                        .copy_from_slice(&vk_a[src..src + reg.pw * 3]);
                                    atlas_b[dst..dst + reg.pw * 3]
                                        .copy_from_slice(&vk_b[src..src + reg.pw * 3]);
                                }
                            }
                            times.extract_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            let rgb = vk_net
                                .as_mut()
                                .unwrap()
                                .run_rgb_f16(aw, ah, &atlas_a, &atlas_b, 0.5)?;
                            times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
                            t = Instant::now();
                            for item in &batch.items {
                                let reg = &regions[item.region];
                                paste_rgb_hwc_f16(
                                    &rgb,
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
        std::mem::swap(&mut x10, &mut prev_x10);
        has_prev_x = true;
        prev_a16.copy_from_slice(&a16);
        std::mem::swap(&mut a16, &mut b16);
        std::mem::swap(&mut a10, &mut b10);
        counters.pair_ms.push(loop_start.elapsed().as_secs_f64() * 1000.0);
    }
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
    let mut net = RifeNet::open(&path, round64(w), round64(h))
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
    let mut a16 = read_frame(&mut decoder, fast420, w, h)?.context("No frames decoded")?;
    times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
    let mut source_frames = 1u64;
    let len = a16.len();
    let mut a10 = vec![0u16; len];
    let mut b10 = vec![0u16; len];
    let mut x10 = vec![0u16; len];
    narrow_into(&a16, &mut a10, shift);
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
        let next = read_frame(&mut decoder, fast420, w, h)?;
        times.decode_ms += t.elapsed().as_secs_f64() * 1000.;
        let Some(mut b16) = next else {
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
        narrow_into(&b16, &mut b10, shift);
        times.output_ms += t.elapsed().as_secs_f64() * 1000.;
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
        let rgb = net.run_rgb_f16(wp, hp, &pa, &pb, 0.5)?;
        times.rife_ms += t.elapsed().as_secs_f64() * 1000.;
        let t = Instant::now();
        paste_rgb_hwc_f16(
            &rgb,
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
