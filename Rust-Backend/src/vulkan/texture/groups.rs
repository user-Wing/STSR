//! Union of the Compact workgroups needed by one frame's output rectangles.
//! The first, middle and last kernels share a 16×12 grid (12, 2×6, 3×4 rows).
use super::Rect;

pub(super) const PIXELS: usize = 16 * 12;

/// Pack (x, y) origins by increasing distance to the nearest valid pixel.
/// A layer with k convolutions left dispatches the first counts[k] groups.
pub(super) fn pack(
    width: usize,
    height: usize,
    rects: &[Rect],
    halo: usize,
    origins: &mut [u32],
) -> Vec<u32> {
    let (cols, rows) = (width / 16, height / 12);
    assert_eq!(origins.len(), cols * rows);
    let mut distance = vec![halo + 1; origins.len()];
    for r in rects {
        let (x, y) = (r.x as usize, r.y as usize);
        let (right, bottom) = (x + r.w as usize, y + r.h as usize);
        for j in y.saturating_sub(halo) / 12..rows.min((bottom + halo).div_ceil(12)) {
            let dy = y.saturating_sub(12 * j + 11).max((12 * j + 1).saturating_sub(bottom));
            for i in x.saturating_sub(halo) / 16..cols.min((right + halo).div_ceil(16)) {
                let dx = x.saturating_sub(16 * i + 15).max((16 * i + 1).saturating_sub(right));
                let d = &mut distance[j * cols + i];
                *d = (*d).min(dx.max(dy));
            }
        }
    }

    let mut counts = vec![0u32; halo + 1];
    for &d in &distance {
        if d <= halo {
            counts[d] += 1;
        }
    }
    let mut cursor = Vec::with_capacity(counts.len());
    let mut used = 0;
    for count in &mut counts {
        cursor.push(used);
        used += *count;
        *count = used;
    }
    for (i, d) in distance.into_iter().enumerate() {
        if d <= halo {
            origins[cursor[d] as usize] = (((i / cols * 12) << 16) | (i % cols * 16)) as u32;
            cursor[d] += 1;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_layer_matches_the_clipped_pixel_union() {
        let (w, h) = (128usize, 72usize);
        let rects = [
            Rect { x: 0, y: 0, w: 16, h: 12 },
            Rect { x: 18, y: 10, w: 6, h: 20 },
            Rect { x: 32, y: 24, w: 20, h: 18 },
            Rect { x: 126, y: 70, w: 2, h: 2 },
        ];
        let mut groups = vec![u32::MAX; w * h / PIXELS];
        for (radius, count) in pack(w, h, &rects, 19, &mut groups).into_iter().enumerate() {
            let mut expected = vec![];
            for y in (0..h).step_by(12) {
                for x in (0..w).step_by(16) {
                    if rects.iter().any(|r| {
                        x < (r.x + r.w) as usize + radius && x + 16 + radius > r.x as usize
                            && y < (r.y + r.h) as usize + radius && y + 12 + radius > r.y as usize
                    }) {
                        expected.push(((y << 16) | x) as u32);
                    }
                }
            }
            let mut actual = groups[..count as usize].to_vec();
            actual.sort_unstable();
            assert_eq!(actual, expected, "radius {radius}");
        }
    }
}
