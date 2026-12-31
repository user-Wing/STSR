//! 显示参考 SDR → BT.2020 非恒定亮度 PQ。Vulkan 全帧路径在最后一层使用相同的公式。
const N: usize = 16384;
pub struct Hdr {
    peak: f32,
    linear: Vec<f32>,
    pq: Vec<f32>,
    pub pixels: Vec<u16>,
}

impl Hdr {
    pub fn new(peak: u16, len: usize) -> Self {
        let peak = peak as f32;
        // 用亮度平方根作索引，在接近黑场时仍保留精度。
        let samples = (0..=N).map(|i| i as f64 / N as f64);
        let linear = samples.clone().map(|v| v.powf(2.4) as f32).collect();
        let pq = samples
            .map(|x| {
                let l = (x * x * f64::from(peak) / 10000.).powf(2610. / 16384.);
                ((3424. / 4096. + 2413. / 128. * l) / (1. + 2392. / 128. * l)).powf(2523. / 32.)
                    as f32
            })
            .collect();
        Self {
            peak,
            linear,
            pq,
            pixels: vec![0; len],
        }
    }
    pub fn map(&mut self, frame: &[u16], from: u8, depth: u8) {
        let n = frame.len() / 3;
        let input = 1. / (1u32 << (from - 8)) as f32;
        let output = (1u32 << (depth - 8)) as f32;
        let lookup = |table: &[f32], x: f32| {
            let t = x.clamp(0., 1.) * N as f32;
            let at = (t as usize).min(N - 1);
            table[at] + (table[at + 1] - table[at]) * (t - at as f32)
        };
        let linear = |v| lookup(&self.linear, v);
        let pq = |v: f32| lookup(&self.pq, v.sqrt());
        let code = |v: f32| (v * output).round() as u16;
        let (y, uv) = self.pixels.split_at_mut(n);
        let (u, v) = uv.split_at_mut(n);
        for i in 0..n {
            let l = (frame[i] as f32 * input - 16.) / 219.;
            let cb = (frame[i + n] as f32 * input - 128.) / 224.;
            let cr = (frame[i + n * 2] as f32 * input - 128.) / 224.;
            let r = linear(l + 1.5748 * cr);
            let g = linear(l - 0.18732427 * cb - 0.46812427 * cr);
            let b = linear(l + 1.8556 * cb);
            // 中低亮度采用 203 nit 标尺，在线性亮度高于 50% 时平滑展开高光。
            let k = ((0.2126 * r + 0.7152 * g + 0.0722 * b) * 2. - 1.).max(0.);
            let gain = (203. + (self.peak - 203.) * k * k) / self.peak;
            let red = pq(gain * (0.627404 * r + 0.329283 * g + 0.043313 * b));
            let green = pq(gain * (0.069097 * r + 0.919540 * g + 0.011363 * b));
            let blue = pq(gain * (0.016391 * r + 0.088013 * g + 0.895596 * b));
            let l = 0.2627 * red + 0.6780 * green + 0.0593 * blue;
            y[i] = code(16. + 219. * l);
            u[i] = code(128. + (224. / 1.8814) * (blue - l));
            v[i] = code(128. + (224. / 1.4746) * (red - l));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pq_gray_ramp_at_all_depths() {
        for depth in [10, 12, 16] {
            let mut hdr = Hdr::new(1000, 3 * 220);
            let mut ramp = vec![128u16 << 8; 660];
            for (i, y) in ramp[..220].iter_mut().enumerate() {
                *y = (i as u16 + 16) << 8;
            }
            hdr.map(&ramp, 16, depth);
            assert_eq!(hdr.pixels[0], 16 << (depth - 8));
            assert!(hdr.pixels[..220].windows(2).all(|p| p[1] >= p[0]));
            assert!(hdr.pixels[220..].iter().all(|&c| c == 128 << (depth - 8)));
            let peak = (16. + 219. * 0.751827096) * (1u32 << (depth - 8)) as f64;
            assert_eq!(hdr.pixels[219], peak.round() as u16);
        }
    }
}
