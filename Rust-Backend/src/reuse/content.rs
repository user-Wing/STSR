//! Decide where to run single-image SeedVR2, before selecting temporal references.
//! Use the input, including chroma. Model-generated texture is not evidence of focus.
const CELL: usize = 32;
const RANGE: f32 = 876.; // BT.709 limited-range 10-bit luma span, without rounding.

pub(crate) struct Content {
    cols: usize,
    levels: Vec<u8>,
}

impl Content {
    pub(crate) fn new(rgb: &[f32], w: usize, h: usize) -> Self {
        let cols = w.div_ceil(CELL);
        let size = cols * h.div_ceil(CELL);
        if rgb.chunks_exact(w * h).all(|plane| {
            let (mut lo, mut hi) = (plane[0], plane[0]);
            plane.iter().all(|&v| {
                lo = lo.min(v);
                hi = hi.max(v);
                hi - lo < 14. / RANGE
            })
        }) {
            return Self {
                cols,
                levels: vec![0; size],
            };
        }
        let (red, gb) = rgb.split_at(w * h);
        let blue = &gb[w * h..];
        let y: Vec<_> = (0..w * h).map(|p| super::luma(rgb, p)).collect();
        // Resampling can leave a bright/dark step in the first two pixels.
        // Require broad support along the border and a quiet interior.
        let rim = |a: usize, b: usize, count: usize, step: usize| {
            let hits = (0..count)
                .filter(|&i| {
                    let p = a + i * step;
                    let q = b + i * step;
                    let jump = (y[p] - y[q]).abs();
                    jump > 24. / RANGE && jump > 3. * (y[q] - y[2 * q - p]).abs()
                })
                .count();
            if hits * 4 > count { 2 } else { 0 }
        };
        let left_edge = rim(0, 1, h, w);
        let right_edge = w - rim(w - 1, w - 2, h, w);
        // A bar must span at least three quarters of the width. Stop early
        // in each occupied column so a small subtitle keeps its own tile.
        let trim = |bottom: bool| {
            let mut rows: Vec<_> = (0..w)
                .step_by(CELL)
                .map(|x| {
                    (0..h)
                        .take_while(|&j| {
                            let first = (if bottom { h - 1 - j } else { j }) * w + x;
                            (first..first + CELL.min(w - x)).all(|p| {
                                let color = (red[p] - y[p]).abs().max((blue[p] - y[p]).abs());
                                if y[p] < -0.03 {
                                    color < 0.12
                                } else {
                                    y[p] < 0.025 && (y[p] - y[first]).abs() < 0.022 && color < 0.040
                                }
                            })
                        })
                        .count()
                })
                .collect();
            let common = *rows.clone().select_nth_unstable(cols / 4).1;
            let extra = if common + 2 < h {
                let row = |i: usize| (if bottom { h - 1 - i } else { i }) * w;
                rim(row(common), row(common + 1), w, 1)
            } else {
                0
            };
            for v in &mut rows {
                if *v >= common {
                    *v = common + extra;
                }
            }
            rows
        };
        let upper = trim(false);
        let lower = trim(true);
        let classify = |index: usize| {
            let top = (index / cols) * CELL;
            let left = (index % cols) * CELL;
            let start = upper[left / CELL];
            let end = h - lower[left / CELL];
            let first = top.max(start);
            let last = (top + CELL).min(end);
            let right = (left + CELL).min(right_edge);
            let left = left.max(left_edge);
            let (mut near, mut bend, mut color) = (0f32, 0f32, 0f32);
            let mut energy = 0.;
            for j in first..last {
                let down = if j + 1 < end { w } else { 0 };
                let up = if j > start { w } else { 0 };
                // Ignore vertical chroma bleed from 4:2:0 letterboxing.
                let inside = (start == 0 || j >= start + 2) && (end == h || j + 3 < end);
                for i in left..right {
                    let p = j * w + i;
                    let r = p + usize::from(i + 1 < right_edge);
                    let b = p + down;
                    let dx = y[r] - y[p];
                    let dy = y[b] - y[p];
                    near = near.max(dx.abs().max(dy.abs()));
                    let lap = 0.5
                        * (dx + y[p - usize::from(i > left_edge)] - y[p])
                            .abs()
                            .max((dy + y[p - up] - y[p]).abs());
                    bend = bend.max(lap);
                    energy += lap * lap;
                    for plane in [red, blue] {
                        color = color.max((plane[r] - plane[p] - dx).abs());
                        if inside {
                            color = color.max((plane[b] - plane[p] - dy).abs());
                        }
                    }
                }
                if near > 68. / RANGE || bend > 30. / RANGE || color > 52. / RANGE {
                    return 2;
                }
            }
            if near < 14. / RANGE && color < 13. / RANGE {
                return 0;
            }
            let count = ((right - left) * last.saturating_sub(first)).max(1) as f32;
            let rms = (energy / count).sqrt();
            // On a faint stroke the center differs from both flanks.
            // Blur spreads over a wider area, isolated noise lacks support.
            let mut line = false;
            if bend > 16. / RANGE && near > 22. / RANGE && rms > 4.5 / RANGE {
                let (mut mid, mut far) = (0f32, 0f32);
                for j in first..last {
                    for i in left..right {
                        let v = y[j * w + i];
                        let ridge = |a: f32, b: f32| (v - a.max(b)).max(a.min(b) - v) > 18. / RANGE;
                        line |= ridge(
                            y[j * w + i.saturating_sub(2).max(left_edge)],
                            y[j * w + (i + 2).min(right_edge - 1)],
                        ) || ridge(
                            y[j.saturating_sub(2).max(start) * w + i],
                            y[(j + 2).min(end - 1) * w + i],
                        );
                        if j % 4 == 2 && i % 4 == 2 {
                            let delta = |step: usize| {
                                (y[j * w + (i + step).min(right_edge - 1)] - v)
                                    .abs()
                                    .max((y[(j + step).min(end - 1) * w + i] - v).abs())
                            };
                            mid = mid.max(delta(4));
                            far = far.max(delta(8));
                        }
                    }
                }
                line &= far < near * 2.2 && mid < near * 1.9;
            }
            let weak =
                near > 51. / RANGE || bend > 23. / RANGE || color > 38. / RANGE || rms > 7. / RANGE;
            if rms > 10. / RANGE || line {
                2
            } else {
                u8::from(weak)
            }
        };
        let mut levels = vec![0; size];
        let scan = |first: usize, cells: &mut [u8]| {
            for (i, level) in cells.iter_mut().enumerate() {
                *level = classify(first + i);
            }
        };
        if size < 512 {
            scan(0, &mut levels);
        } else {
            let chunk = size.div_ceil(3);
            std::thread::scope(|scope| {
                for (i, cells) in levels.chunks_mut(chunk).enumerate() {
                    scope.spawn(move || scan(i * chunk, cells));
                }
            });
        }
        Self { cols, levels }
    }

    // Lower the threshold only for an already active tile in the same shot.
    pub(crate) fn needs_seed(&self, x: usize, y: usize, side: usize, active: bool) -> bool {
        let required = if active { 1 } else { 2 };
        (y / CELL..(y + side).div_ceil(CELL)).any(|j| {
            let row = &self.levels[j * self.cols..];
            row[x / CELL..(x + side).div_ceil(CELL)]
                .iter()
                .any(|&v| v >= required)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: usize = 128;
    fn need(src: &[f32], active: bool) -> bool {
        Content::new(src, W, W).needs_seed(0, 0, W, active)
    }

    #[test]
    fn bypass_flat_gradients_and_defocus_even_after_motion() {
        for level in [0.0, 0.5, 0.98] {
            let a: Vec<_> = (0..W * W).map(|i| level + (i % 3) as f32 * 0.002).collect();
            assert!(!need(&a.repeat(3), true));
        }
        let soft: Vec<_> = (0..W * W)
            .map(|i| {
                let x = (i % W) as f32 / W as f32;
                let y = (i / W) as f32 / W as f32;
                0.1 + 0.1 * x * x + 0.15 * y + 0.45 * ((x - 0.3) * 8.).clamp(0., 1.)
            })
            .collect();
        assert!(!need(&soft.repeat(3), true));
    }

    #[test]
    fn a_single_stroke_or_chroma_edge_is_sufficient() {
        let mut gray = vec![0.5; W * W];
        gray[W * W - 1] = 0.8;
        assert!(need(&gray.repeat(3), false));
        let mut rgb = vec![0.5; 3 * W * W];
        rgb[37] = 0.75;
        rgb[W * W + 37] -= 0.25 * 0.2126 / 0.7152;
        assert!(need(&rgb, false));
    }

    #[test]
    fn near_solid_quantization_noise_does_not_trigger_seed() {
        let a: Vec<_> = (0..W * W)
            .map(|i| 0.3 + ((i + i / W) % 2) as f32 * 12. / RANGE)
            .collect();
        assert!(!need(&a.repeat(3), true));
        let mut a = vec![0.3; W * W];
        for j in 0..W {
            a[W * j + 51] += 28. / RANGE;
        }
        assert!(need(&a.repeat(3), false));
    }

    #[test]
    fn superblack_padding_stays_quiet_with_codec_noise() {
        let mut a = vec![0.4; W * W];
        a[..22 * W].fill(-64. / RANGE);
        a[21 * W + 7] = -39. / RANGE;
        assert!(!need(&a.repeat(3), true));
    }

    #[test]
    fn a_caption_does_not_turn_the_entire_letterbox_into_an_edge() {
        let mut a = vec![0.5; 4 * W * W];
        a[4 * W * (W - 32)..].fill(0.);
        a[4 * W * (W - 20) + 37..4 * W * (W - 20) + 45].fill(0.9);
        let screen = Content::new(&a.repeat(3), 4 * W, W);
        assert!(screen.needs_seed(0, 0, W, false));
        assert!(!screen.needs_seed(W * 2, 0, W, false));
    }

    #[test]
    fn ignore_resampled_borders_but_keep_local_strokes() {
        let mut frame = vec![0.75; W * W];
        for row in frame.as_chunks_mut::<W>().0 {
            row[0] = 0.50;
            row[W - 1] = 0.55;
        }
        frame[..W].fill(0.45);
        frame[W * (W - 1)..].fill(0.60);
        assert!(!need(&frame.repeat(3), true));
        for i in 4..16 {
            frame[i * W + 3] = 0.2;
        }
        assert!(need(&frame.repeat(3), false));
    }

    #[test]
    fn ignore_matte_bleed_after_scaling() {
        let mut frame = vec![0.75; W * W];
        for (i, v) in [0., 0.004, 0., 0.10, 0.69].into_iter().enumerate() {
            frame[i * W..(i + 1) * W].fill(v);
            frame[(W - 1 - i) * W..(W - i) * W].fill(v);
        }
        assert!(!need(&frame.repeat(3), true));
        frame[W + 48..W + 59].fill(0.85);
        assert!(need(&frame.repeat(3), false));
    }

    #[test]
    fn ignore_empty_bars_but_keep_subtitles() {
        let mut a = vec![0.55; W * W];
        a[..W * 22].fill(0.);
        a[W * (W - 22)..].fill(0.);
        assert!(!need(&a.repeat(3), false));
        a[W * 7 + 60..W * 7 + 72].fill(0.9);
        assert!(need(&a.repeat(3), false));
    }
}
