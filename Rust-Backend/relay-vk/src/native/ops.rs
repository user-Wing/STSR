use super::*;
#[derive(Clone)]
pub struct Kv {
    pub k: Buf,
    pub v: Buf,
}
impl Net<'_> {
    pub fn linear(&self, key: &str, x: &Buf, act: usize) -> R {
        let w = self
            .weights
            .get(&format!("{key}.weight"))
            .with_context(|| format!("Missing {key}"))?;
        let k = w.dims[1..].iter().product::<usize>().next_multiple_of(16);
        let n = w.dims[0];
        ensure!(
            x.len.is_multiple_of(k) && w.b.len == k * n.next_multiple_of(16),
            "Invalid GEMM {key}: {} x {k} -> {n}",
            x.len
        );
        let m = x.len / k;
        let y = self.tensor(m * n, n)?;
        let mut g = self.device.borrow_mut();
        let weight = g.device(&w.b)?;
        let bias = self
            .weights
            .get(&format!("{key}.bias"))
            .map(|v| v.b.addr())
            .unwrap_or(0);
        let packed = m >= 256 && n >= 384;
        let x = if packed {
            let b = g.alloc(m.next_multiple_of(32) * k, false)?;
            let groups = (x.len / 8).div_ceil(256);
            g.run(
                9,
                &[x.addr(), 0, 0, 0, 0, 0, 0, b.addr()],
                &[(x.len / 8) as u32, k as u32],
                [groups.min(65535), groups.div_ceil(65535), 1],
            )?;
            b
        } else {
            g.padded(x, m.next_multiple_of(32) * k)?
        };
        let kernel = if g.registers && packed && n % 2 == 0 {
            18
        } else {
            0
        };
        g.run(
            kernel,
            &[x.addr(), weight.addr(), bias, 0, 0, 0, 0, y.addr()],
            &[k as u32, n as u32, m as u32, act as u32, packed as u32],
            [m.div_ceil(32), n.div_ceil(64), 1],
        )?;
        Ok(y)
    }
    pub fn conv(&self, key: &str, x: &Buf, g: Grid, s: usize, act: usize) -> R {
        let w = &self.weights[&format!("{key}.weight")];
        let c = w.dims[1];
        let k = w.dims[2];
        if k == 1 && c % 16 == 0 {
            return self.linear(key, x, act);
        }
        ensure!(x.len.is_multiple_of(g.n() * c), "Convolution shape {key}");
        let rows = x.len / c / s / s;
        let stride = (k * k * c).next_multiple_of(16);
        let n = w.dims[0];
        let y = self.tensor(rows * n, n)?;
        let block = (16 * 1024 * 1024 / stride / 32).max(1) * 32;
        let mut vk = self.device.borrow_mut();
        let weight = vk.device(&w.b)?;
        let bias = self
            .weights
            .get(&format!("{key}.bias"))
            .map(|v| v.b.addr())
            .unwrap_or(0);
        if vk.registers
            && c == 64
            && k == 3
            && s == 1
            && n == 3
            && g.w.is_multiple_of(16)
            && g.h.is_multiple_of(4)
        {
            vk.run(
                21,
                &[x.addr(), weight.addr(), bias, 0, 0, 0, 0, y.addr()],
                &[g.w as u32, g.h as u32, act as u32],
                [g.w / 16, rows / g.w / 4, 1],
            )?;
            return Ok(y);
        }
        drop(vk);
        for start in (0..rows).step_by(block) {
            let m = block.min(rows - start);
            let col = self.tensor(m * stride, stride)?;
            let wide = c % 8 == 0;
            let packed = wide && n >= 64;
            self.map(
                4,
                &[x],
                &col,
                &[
                    col.len,
                    g.w,
                    g.h,
                    c,
                    k,
                    s,
                    stride,
                    start,
                    if s == k { 0 } else { k / 2 },
                    packed as usize,
                ],
                if wide { col.len / 8 } else { col.len },
            )?;
            let dest = y.slice(start * n, m * n);
            let kernel = if self.device.borrow().registers && packed && n % 2 == 0 {
                18
            } else {
                0
            };
            self.device.borrow_mut().run(
                kernel,
                &[col.addr(), weight.addr(), bias, 0, 0, 0, 0, dest.addr()],
                &[stride as u32, n as u32, m as u32, act as u32, packed as u32],
                [m.div_ceil(32), n.div_ceil(64), 1],
            )?;
        }
        Ok(y)
    }
    pub fn point(&self, op: usize, b: &[&Buf], stride: usize, arg: usize) -> R {
        let n = if op == 3 { b[0].len / 2 } else { b[0].len };
        let y = self.tensor(n, stride.min(14336))?;
        self.map(2, b, &y, &[n, op, stride, arg], n)?;
        Ok(y)
    }
    pub fn add(&self, x: &Buf, y: &Buf) -> R {
        self.point(0, &[x, y], y.len, 0)
    }
    pub fn norm(&self, x: &Buf, mode: usize, w: &Buf, b: Option<&Buf>, eps: f32, act: usize) -> R {
        let n = w.len;
        ensure!(x.len.is_multiple_of(n), "Norm mismatch");
        let rows = x.len / n / if mode == 3 { 2 } else { 1 };
        let y = self.tensor(rows * n, n)?;
        let args = [n, rows, mode, eps.to_bits() as usize, act];
        let mut inputs = vec![x, w];
        if let Some(b) = b {
            inputs.push(b);
        }
        self.kernel(
            1,
            &inputs,
            &y,
            &args,
            [rows.min(65535), rows.div_ceil(65535), 1],
        )?;
        Ok(y)
    }
    pub fn rms(&self, x: &Buf, key: &str, eps: f32, act: usize) -> R {
        self.norm(x, 0, &self.get(&format!("{key}.weight"))?, None, eps, act)
    }
    pub fn affine(&self, x: &Buf, key: &str, eps: f32) -> R {
        self.norm(
            x,
            1,
            &self.get(&format!("{key}.weight"))?,
            Some(&self.get(&format!("{key}.bias"))?),
            eps,
            0,
        )
    }
    pub fn adaptive(&self, x: &Buf, m: &Buf, i: usize, d: usize) -> R {
        self.norm(
            x,
            2,
            &m.slice((i + 1) * d, d),
            Some(&m.slice(i * d, d)),
            1e-6,
            0,
        )
    }
    pub fn gated(&self, x: &Buf, r: &Buf, m: &Buf, i: usize, d: usize) -> R {
        self.point(1, &[x, r, &m.slice(i * d, d)], d, 0)
    }
    pub fn rope(&self, x: &Buf, g: Grid, time: i32, d: usize, c: usize) -> R {
        self.position(x, g, time, d, c, None, false)
    }
    pub fn position(
        &self,
        x: &Buf,
        g: Grid,
        time: i32,
        d: usize,
        c: usize,
        jobs: Option<&Buf>,
        temporal_only: bool,
    ) -> R {
        let y = self.tensor(x.len, c)?;
        let mut b = vec![x];
        b.extend(jobs);
        self.map(
            3,
            &b,
            &y,
            &[x.len, d, c, g.w, g.h, time as usize, temporal_only as usize],
            x.len / 2,
        )?;
        Ok(y)
    }
    pub fn gather(&self, x: &Buf, jobs: &Buf, g: Grid, c: usize) -> R {
        let y = self.tensor(jobs.len / 2 * 16 * c, c)?;
        self.map(16, &[x, jobs], &y, &[y.len / 8, c, g.w, 0], y.len / 8)?;
        Ok(y)
    }
    pub fn replace_rows(&self, x: &Buf, jobs: &Buf, anchor: &Buf, g: Grid, c: usize) -> R {
        ensure!(
            anchor.len == g.n() * c && x.len == jobs.len / 2 * 16 * c,
            "Invalid sparse token map"
        );
        let y = self.alloc(anchor.len)?;
        self.device.borrow_mut().copy(anchor, &y)?;
        self.map(16, &[x, jobs], &y, &[x.len / 8, c, g.w, 1], x.len / 8)?;
        Ok(y)
    }
    pub fn concat(&self, x: &[&Buf], tail: usize) -> R {
        let n = x.iter().map(|b| b.len).sum::<usize>();
        let y = self.alloc(n + tail)?;
        let mut g = self.device.borrow_mut();
        let mut at = 0;
        for b in x {
            g.copy(b, &y.slice(at, b.len))?;
            at += b.len;
        }
        if tail != 0 {
            g.clear(&y.slice(n, tail))?;
        }
        Ok(y.slice(0, n))
    }
    // Mode 0 is Wan's shifted local window. 1 is dense attention. 2 and 3
    // use Flash's truncated window for video and condition tokens respectively.
    pub fn attention(
        &self,
        q: &Buf,
        kv: &[&Kv],
        grid: Grid,
        heads: usize,
        groups: usize,
        d: usize,
        mode: usize,
        jobs: Option<&Buf>,
    ) -> R {
        let n = grid.n();
        let rows = jobs.map_or(n, |j| j.len / 2 * 16);
        let kcols = groups * d;
        let keys = if mode == 1 {
            kv.iter().map(|v| v.k.len / kcols).sum()
        } else {
            n
        };
        ensure!(
            q.len == rows * heads * d
                && kv.iter().all(|v| (mode == 1 || v.k.len == n * kcols)
                    && v.k.len == v.v.len
                    && v.k.len.is_multiple_of(kcols)),
            "Invalid attention shape"
        );
        let reg = self.device.borrow().registers;
        let tokens = kv.iter().map(|x| x.k.len / kcols).sum::<usize>();
        let stride = if mode == 1 {
            tokens.next_multiple_of(16)
        } else {
            tokens + 16
        };
        let (keys_buf, vals_buf) = if reg {
            let size = stride * kcols;
            let packed = self.alloc(size * 2)?;
            let mut offset = 0;
            for pair in kv {
                let k = self.device.borrow_mut().device(&pair.k)?;
                let v = self.device.borrow_mut().device(&pair.v)?;
                // Avoid undefined values in masked tails, including 0 * NaN in P.V.
                let count = k.len / 8
                    + if offset + k.len / kcols == tokens {
                        (stride - tokens) * kcols / 8
                    } else {
                        0
                    };
                self.map(
                    13,
                    &[&k, &v],
                    &packed,
                    &[k.len / 8, d, groups, offset, stride, count, mode],
                    count,
                )?;
                offset += k.len / kcols;
            }
            (packed.slice(0, size), packed.slice(size, size))
        } else {
            (
                self.concat(&kv.iter().map(|v| &v.k).collect::<Vec<_>>(), 16 * kcols)?,
                self.concat(&kv.iter().map(|v| &v.v).collect::<Vec<_>>(), 16 * kcols)?,
            )
        };
        let y = self.tensor(q.len, heads * d)?;
        let gx = jobs.map_or(grid.w.div_ceil(16) * grid.h, |j| j.len / 2);
        let q = self.device.borrow_mut().padded(q, q.len + 16 * heads * d)?;
        let mut inputs = vec![&q, &keys_buf, &vals_buf];
        inputs.extend(jobs);
        let op = match (reg, mode == 1, d) {
            (true, true, 64) => 19,
            (true, true, _) => 20,
            (true, false, 64) => 14,
            (true, false, _) => 15,
            (false, _, 64) => 5,
            (false, _, _) => 6,
        };
        for i in (0..gx).step_by(2048) {
            self.kernel(
                op,
                &inputs,
                &y,
                &[
                    grid.w,
                    grid.h,
                    if mode == 1 { 1 } else { kv.len() },
                    heads,
                    groups,
                    mode,
                    keys,
                    stride,
                    i,
                ],
                [(gx - i).min(2048), heads, 1],
            )?;
        }
        Ok(y)
    }
    pub fn image(&self, op: usize, b: &[&Buf], g: Grid, count: usize, extra: &[usize]) -> R {
        let y = self.alloc(count)?;
        let mut args = vec![count, op, g.w, g.h];
        args.extend(extra);
        self.map(7, b, &y, &args, count)?;
        Ok(y)
    }
}
