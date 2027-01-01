//! Recover luminance detail on current contours when motion invalidates
//! the previous prediction. Constant input has zero features at every phase.
use super::luma;
const F: usize = 6;
fn shape(rgb: &[f32], p: usize, w: usize, plane: bool) -> [[f32; F]; 4] {
    let get = |i| if plane { rgb[i] } else { luma(rgb, i) };
    let c = get(p);
    let (w0, e0, n0, s0) = (get(p - 1), get(p + 1), get(p - w), get(p + w));
    let d = [
        [get(p - w - 1), get(p - w + 1)],
        [get(p + w - 1), get(p + w + 1)],
    ];
    let a = c - 0.25 * (w0 + e0 + n0 + s0);
    let b = c - 0.25 * (get(p - 2) + get(p + 2) + get(p - 2 * w) + get(p + 2 * w));
    let c1 = c - 0.25 * (d[0][0] + d[0][1] + d[1][0] + d[1][1]);
    let low = c - c.min(w0.min(e0)).min(n0.min(s0));
    let high = c - c.max(w0.max(e0)).max(n0.max(s0));
    std::array::from_fn(|u| {
        let x = u % 2;
        let y = u / 2;
        [
            a,
            b,
            c1,
            0.5 * ([w0, e0][x] + [n0, s0][y]) - c,
            d[y][x] - c,
            high + low,
        ]
    })
}
#[derive(Default)]
pub(super) struct Stroke([f32; F]);

impl Stroke {
    pub(super) fn fit(key: &[f32], correction: &[f32], side: usize) -> Self {
        // Ridge regression from actual model residuals. Reflect the feature
        // basis for each of the four 2x output phases, sharing a single fit.
        let mut mat = [[0f32; F + 1]; F];
        for y in (18..side - 16).step_by(4) {
            for x in (18..side - 16).step_by(4) {
                let feat = shape(key, y * side + x, side, true);
                for (k, row) in feat.iter().enumerate() {
                    let p = (2 * y + k / 2) * 2 * side + 2 * x + k % 2;
                    let target = luma(correction, p);
                    for i in 0..F {
                        for j in 0..F {
                            mat[i][j] += row[i] * row[j];
                        }
                        mat[i][F] += row[i] * target;
                    }
                }
            }
        }
        for (i, row) in mat.iter_mut().enumerate() {
            row[i] += 0.04;
        }
        for k in 0..F {
            let d = mat[k][k];
            for value in &mut mat[k][k..] {
                *value /= d;
            }
            let pivot = mat[k];
            for (i, row) in mat.iter_mut().enumerate() {
                if i != k {
                    let w = row[k];
                    for (value, &coeff) in row[k..].iter_mut().zip(&pivot[k..]) {
                        *value -= coeff * w;
                    }
                }
            }
        }
        Self(mat.map(|row| row[F].clamp(-2., 2.)))
    }

    pub(super) fn predict(&self, src: &[f32], p: usize, w: usize) -> [f32; 4] {
        if !(2..w - 2).contains(&(p % w)) || !(2..src.len() / 3 / w - 2).contains(&(p / w)) {
            return [0.; 4];
        }
        shape(src, p, w, false).map(|features| {
            let d: f32 = features.iter().zip(self.0).map(|(x, c)| x * c).sum();
            d.clamp(-0.18, 0.18)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_follows_a_mirrored_contour_and_preserves_flat_fields() {
        let w = 128;
        let key: Vec<f32> = (0..w * w)
            .map(|i| if i % w < 62 { 0.25 } else { 0.75 })
            .collect();
        let mut correction = vec![0.; 12 * w * w];
        for y in 0..2 * w {
            for plane in correction.chunks_exact_mut(4 * w * w) {
                plane[y * 2 * w + 124] = 0.02;
                plane[y * 2 * w + 125] = 0.08;
            }
        }
        let fit = Stroke::fit(&key, &correction, w);
        let src = key.repeat(3);
        let reverse: Vec<f32> = src.iter().rev().copied().collect();
        let p = fit.predict(&src, w * 4 + 62, w);
        let q = fit.predict(&reverse, w * 4 + w - 63, w);
        assert_eq!(p, [q[1], q[0], q[3], q[2]]);
        assert!(p[0] > 0.01 && p[1] > 0.07);
        assert_eq!(fit.predict(&src, w * 4 + 48, w), [0.; 4]);
        assert_eq!(fit.predict(&src, w * 4, w), [0.; 4]);
        assert_eq!(
            Stroke::fit(&key, &vec![0.; 12 * w * w], w).predict(&src, w * 4 + 62, w),
            [0.; 4]
        );
    }
}
