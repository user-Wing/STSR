use super::FramePlan;

// Test the window boundary against the same quarter-resolution grid as SCD.
// A return to the previous scene within three frames rejects a flash.
pub(super) fn boundary_cut(prev: &[u16], frames: &[u16], size: usize) -> bool {
    let cur = &frames[..size];
    let sad = |a: &[u16], b: &[u16]| -> u64 {
        a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum()
    };
    let distance = sad(prev, cur);
    if distance <= 96 * size as u64 {
        return false;
    }
    let mut hist = [0i32; 32];
    for (&a, &b) in prev.iter().zip(cur) {
        hist[(a >> 5) as usize] += 1;
        hist[(b >> 5) as usize] -= 1;
    }
    hist.iter()
        .map(|x| x.unsigned_abs() as usize)
        .sum::<usize>()
        * 100
        > 32 * size
        && !frames
            .chunks_exact(size)
            .skip(1)
            .take(3)
            .any(|f| sad(prev, f) * 100 < distance * 55 && sad(cur, f) * 100 > distance * 70)
}

// Walk the causal chain backwards. Refresh referenced tiles from a patch
// already scheduled for inference. Never read the patch's invalid halo.
pub(super) fn refresh_references<'a>(
    chain: impl Iterator<Item = &'a mut FramePlan>,
    nx: usize,
    ny: usize,
    block: usize,
) {
    let mut uses = vec![0u8; nx * ny];
    let mut prev = uses.clone();
    let mut prev2 = uses.clone();
    for fp in chain {
        fp.tiles.retain(|t| {
            let cells = || {
                (t.y as usize..(t.y + t.h) as usize)
                    .step_by(block)
                    .flat_map(|y| {
                        (t.x as usize..(t.x + t.w) as usize)
                            .step_by(block)
                            .map(move |x| (x, y))
                    })
            };
            if fp.rects.iter().any(|r| {
                t.x >= r.x && t.y >= r.y && t.x + t.w <= r.x + r.w && t.y + t.h <= r.y + r.h
            }) && (t.dc != 0
                || t.dx != 0
                || t.dy != 0
                || cells().any(|(x, y)| uses[y / block * nx + x / block] >= 2))
            {
                let area = t.w as u64 * t.h as u64;
                fp.compute_pixels += area;
                fp.reuse_pixels -= area;
                return false;
            }
            // An interpolation may choose its own original (t-1) instead
            // of the previous interpolation (t-2). Follow the actual edge.
            let counts = if t.reference.is_some_and(|r| r + 2 == fp.index) {
                &mut prev2
            } else {
                &mut prev
            };
            for (x, y) in cells() {
                let sx = ((x as i32 + t.dx) as usize + block / 2) / block;
                let sy = ((y as i32 + t.dy) as usize + block / 2) / block;
                let idx = sy.min(ny - 1) * nx + sx.min(nx - 1);
                counts[idx] =
                    counts[idx].saturating_add(uses[y / block * nx + x / block].saturating_add(1));
            }
            true
        });
        uses.fill(0);
        std::mem::swap(&mut prev, &mut uses);
        std::mem::swap(&mut prev, &mut prev2);
    }
}

#[test]
fn boundary_distinguishes_flash_from_cut() {
    let prev = [200; 8];
    let mut frames = [750; 32];
    assert!(boundary_cut(&prev, &frames, 8));
    frames[24..].copy_from_slice(&prev);
    assert!(!boundary_cut(&prev, &frames, 8));
}

#[test]
fn dependent_tile_must_fit_the_valid_region_before_refresh() {
    use super::{RectPlan, ReuseTile};
    let tile = ReuseTile {
        x: 0,
        y: 0,
        w: 32,
        h: 32,
        dx: 0,
        dy: 0,
        dc: 0,
        gain: 256,
        reference: None,
    };
    let frame = FramePlan {
        index: 0,
        rects: vec![],
        tiles: vec![tile],
        warp: None,
        compute_pixels: 0,
        reuse_pixels: 1024,
    };
    for (width, expected) in [(16, 0), (32, 1024)] {
        let mut slots = vec![Some(frame.clone()); 3];
        for (i, f) in slots.iter_mut().flatten().enumerate() {
            f.index = i;
        }
        slots[0].as_mut().unwrap().rects.push(RectPlan {
            x: 0,
            y: 0,
            w: width,
            h: 32,
        });
        refresh_references(slots.iter_mut().rev().flatten(), 1, 1, 32);
        let first = slots[0].as_ref().unwrap();
        assert_eq!(
            (first.compute_pixels, first.reuse_pixels),
            (expected, 1024 - expected)
        );
        assert_eq!(first.tiles.is_empty(), expected != 0);
        assert_eq!(first.rects.len(), 1);
        assert_eq!(slots[1].as_ref().unwrap().tiles.len(), 1);
    }
    // Both the adjacent interpolation and the next original use frame 0.
    // No dependency on frame 1 should be invented.
    let mut mixed = vec![frame; 4];
    for (i, f) in mixed.iter_mut().enumerate() {
        f.index = i;
        f.rects.push(RectPlan { x: 0, y: 0, w: 32, h: 32 });
    }
    mixed[2].tiles[0].reference = Some(0);
    refresh_references(mixed.iter_mut().rev(), 1, 1, 32);
    assert!(mixed[0].tiles.is_empty());
    assert_eq!(mixed[1].tiles.len(), 1);
}
