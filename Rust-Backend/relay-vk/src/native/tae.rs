//! VOVR-Fast TAE-bi encoder and LR-conditioned super decoder.
use super::*;

// One previous input per memory block, plus the pending centre frame for
// bidirectional blocks. The next call supplies its right-hand neighbour.
pub(super) type Memory = [Option<Buf>; 9];

struct Window {
    source: Buf,
    first: usize,
    frames: usize,
    stride: usize,
}
impl Window {
    fn current(&self) -> Buf {
        self.source
            .slice(self.first * self.stride, self.frames * self.stride)
    }
}

impl Net<'_> {
    pub fn tae(&self, op: usize, b: &[&Buf], g: Grid, len: usize, extra: &[usize]) -> R {
        let y = self.alloc(len)?;
        let mut args = vec![len, op, g.w, g.h];
        args.extend_from_slice(extra);
        self.map(8, b, &y, &args, len)?;
        Ok(y)
    }
    fn normalize_latent(&self, x: &Buf, codec: &str, encode: bool) -> R {
        let m = self.get(&format!("{codec}.latent_mean"))?;
        let s = self.get(&format!("{codec}.latent_std"))?;
        let mean = self.get("dit.mean")?;
        let std = self.get("dit.std")?;
        if encode {
            let raw = self.point(6, &[x, &m, &s], 16, 0)?;
            self.point(5, &[&raw, &mean, &std], 16, 0)
        } else {
            let raw = self.point(6, &[x, &mean, &std], 16, 0)?;
            self.point(5, &[&raw, &m, &s], 16, 0)
        }
    }
    fn window(
        &self,
        x: &Buf,
        stride: usize,
        stage: usize,
        prev: &mut Option<Buf>,
        last: bool,
        compact: bool,
    ) -> Result<Window> {
        let future = usize::from(stage == 2);
        let old = prev
            .take()
            .map(|b| restore(self, &b, compact))
            .transpose()?;
        let first = usize::from(old.as_ref().is_some_and(|b| b.len > future * stride));
        let source = if let Some(h) = old {
            self.concat(&[&h, x], 0)?
        } else {
            x.clone()
        };
        let frames = source.len / stride - first - if last { 0 } else { future };
        if !last {
            let keep = source.len.min(stride * (1 + future));
            *prev = Some(save(self, &source.slice(source.len - keep, keep), compact)?);
        }
        Ok(Window {
            source,
            first,
            frames,
            stride,
        })
    }
    pub(super) fn encode_stage(
        &self,
        input: &Buf,
        mut g: Grid,
        first: bool,
        memory: &mut Memory,
        last: bool,
    ) -> Result<Option<Buf>> {
        let mut x = if first {
            self.conv("encoder.0", input, g, 1, 3)?
        } else {
            input.clone()
        };
        for stage in if first { 0..1 } else { 1..3 } {
            let i = 2 + stage * 5;
            if stage != 2 {
                x = self.tae(1, &[&x], g, x.len, &[64, 2])?;
            }
            x = self.linear(&format!("encoder.{i}.conv"), &x, 0)?;
            x = self.conv(&format!("encoder.{}", i + 1), &x, g, 2, 0)?;
            g = g.down(2);
            for block in i + 2..i + 5 {
                let p = format!("encoder.{block}.conv");
                let w = self.window(
                    &x,
                    g.n() * 64,
                    stage,
                    &mut memory[stage * 3 + block - i - 2],
                    last,
                    false,
                )?;
                if w.frames == 0 {
                    return Ok(None);
                }
                x = w.current();
                let f = if stage == 2 { 3 } else { 2 };
                let mut z = self.tae(
                    2,
                    &[&w.source],
                    g,
                    x.len * f,
                    &[64, f, w.source.len / w.stride, w.first],
                )?;
                for j in [0, 2, 4] {
                    z = self.conv(&format!("{p}.{j}"), &z, g, 1, if j == 4 { 0 } else { 3 })?;
                }
                x = self.point(8, &[&x, &z], 64, 0)?;
            }
        }
        if !first {
            x = self.normalize_latent(&self.conv("encoder.17", &x, g, 1, 0)?, "encoder", true)?;
        }
        Ok(Some(x))
    }
    fn inject(&self, i: usize, x: &Buf, canvas: &Buf, size: Grid) -> R {
        let (ft, fs) = match i {
            0 | 4 => (4, 8),
            11 => (4, 4),
            18 => (2, 2),
            22 => (1, 1),
            _ => unreachable!(),
        };
        let g = size.down(fs);
        let y = self.conv(&format!("decoder.{i}"), x, g, 1, 0)?;
        let cond = if i == 22 {
            canvas.clone()
        } else {
            self.tae(3, &[canvas], size, canvas.len, &[fs, ft])?
        };
        let residual = self.conv(&format!("cond.{i}"), &cond, g, 1, 0)?;
        ensure!(residual.len == y.len, "LR condition size");
        self.point(
            if i == 0 || i == 22 { 0 } else { 8 },
            &[&y, &residual],
            y.len,
            0,
        )
    }
    pub(super) fn decode(
        &self,
        z: &Buf,
        canvas: &Buf,
        late: &Buf,
        size: Grid,
        memory: &mut Memory,
        last: bool,
        compact: bool,
    ) -> R {
        let z = self.normalize_latent(z, "decoder", false)?;
        let mut x = self.inject(0, &z, canvas, size)?;
        for stage in 0..3 {
            let g = size.down(8 >> stage);
            let c = 512 >> stage;
            let base = 1 + stage * 7;
            for i in base..base + 3 {
                let p = format!("decoder.{i}.conv");
                let depthwise = self.get(&format!("{p}.0.weight"))?;
                let f = if stage == 2 { 3 } else { 2 };
                ensure!(depthwise.len == 49 * c * f, "Depthwise shape");
                let w = self.window(
                    &x,
                    g.n() * c,
                    stage,
                    &mut memory[stage * 3 + i - base],
                    last,
                    compact,
                )?;
                ensure!(w.frames > 0, "Incomplete decoder lookahead");
                x = w.current();
                // Draining the lookahead can expose seven half-resolution frames.
                // Keep their neighbours, but bound the two large projections.
                let project = |start: usize, frames: usize| -> R {
                    let y = self.alloc(frames * w.stride * f)?;
                    let count = frames * g.h * g.w.div_ceil(4) * c * f;
                    self.map(
                        17,
                        &[&w.source, &depthwise],
                        &y,
                        &[
                            count,
                            c,
                            g.w,
                            g.h,
                            f,
                            w.source.len / w.stride,
                            w.first + start,
                        ],
                        count,
                    )?;
                    let y = self.linear(&format!("{p}.1"), &y, 3)?;
                    self.linear(&format!("{p}.3"), &y, 0)
                };
                let y = if w.frames > 4 {
                    self.concat(&[&project(0, 4)?, &project(4, w.frames - 4)?], 0)?
                } else {
                    project(0, w.frames)?
                };
                x = self.add(&x, &y)?;
            }
            x = self.inject(base + 3, &x, if stage == 2 { late } else { canvas }, size)?;
            x = self.tae(4, &[&x], g, x.len, &[c / 2])?;
            x = self.linear(&format!("decoder.{}.conv", base + 6), &x, 0)?;
            if stage != 0 {
                x = self.tae(5, &[&x], size.down(4 >> stage), x.len, &[c / 2, 2])?;
            }
        }
        self.inject(22, &x, late, size)
    }
}
