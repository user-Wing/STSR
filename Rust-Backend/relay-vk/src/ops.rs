use crate::gpu::{CAP, Gpu};
use anyhow::{Context, Result, ensure};
use bytemuck::cast_slice;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
pub type T = Vec<f32>;
pub struct Net<'a> {
    file: File,
    index: Value,
    base: u64,
    bf: bool,
    pub gpu: &'a RefCell<Gpu>,
}
impl<'a> Net<'a> {
    pub fn open(path: &Path, name: &str, gpu: &'a RefCell<Gpu>) -> Result<Self> {
        let mut file = File::open(path.join(format!("{name}.rvk")))?;
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        ensure!(&magic == b"RELAYVK1", "Bad weight format");
        file.read_exact(&mut magic)?;
        let n = u64::from_le_bytes(magic);
        ensure!(n <= 1048576, "Oversized index");
        let mut header = vec![0; n as usize];
        file.read_exact(&mut header)?;
        let index: Value = serde_json::from_slice(&header)?;
        let bf = name == "wan";
        ensure!(
            index["model"] == name && index["dtype"] == if bf { "BF16" } else { "F32" },
            "Unexpected model"
        );
        let base = (16 + n).next_multiple_of(256);
        Ok(Self {
            file,
            index,
            base,
            bf,
            gpu,
        })
    }
    fn entry(&self, key: &str) -> Result<(u64, usize, usize)> {
        let t = &self.index["tensors"][key];
        let shape = t[1].as_array().with_context(|| format!("Missing {key}"))?;
        let mut dims = shape.iter().map(|n| n.as_u64().unwrap() as usize);
        let rows = dims.next().unwrap();
        Ok((self.base + t[0].as_u64().unwrap(), rows, dims.product()))
    }
    fn raw(&self, key: &str) -> Result<(Vec<u8>, usize, usize)> {
        let (offset, rows, depth) = self.entry(key)?;
        let mut b = vec![0; rows * depth * if self.bf { 2 } else { 4 }];
        let mut f = &self.file;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(&mut b)?;
        Ok((b, rows, depth))
    }
    pub fn get(&self, key: &str) -> Result<T> {
        let (b, _, _) = self.raw(key)?;
        Ok(if self.bf {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|v| f32::from_bits((u16::from_le_bytes([v[0], v[1]]) as u32) << 16))
                .collect()
        } else {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect()
        })
    }
    pub fn linear(&self, key: &str, x: &[f32]) -> Result<T> {
        let (w, n, k) = self.raw(&format!("{key}.weight"))?;
        ensure!(x.len().is_multiple_of(k), "Input shape mismatch: {key}");
        let bias = format!("{key}.bias");
        let b = if self.index["tensors"].get(&bias).is_some() {
            self.get(&bias)?
        } else {
            vec![0.; n]
        };
        ensure!(b.len() == n, "Bias shape mismatch");
        let m = x.len() / k;
        let mut out = vec![0.; m * n];
        let stride = w.len() / n;
        let cn = (CAP / stride).min(n);
        let rm = (CAP / 4 / k.max(cn)).min(4096);
        for i in (0..m).step_by(rm) {
            let r = (m - i).min(rm);
            for j in (0..n).step_by(cn) {
                let c = (n - j).min(cn);
                let mut tile = vec![0.; r * c];
                self.gpu.borrow_mut().run(
                    0,
                    [
                        cast_slice(&x[i * k..(i + r) * k]),
                        &w[j * stride..(j + c) * stride],
                        cast_slice(&b[j..j + c]),
                    ],
                    &mut tile,
                    &[r as u32, c as u32, k as u32, self.bf as u32],
                    c.div_ceil(8) as u32,
                    r.div_ceil(8) as u32,
                )?;
                for (v, dst) in tile.chunks_exact(c).zip(out[i * n..].chunks_exact_mut(n)) {
                    dst[j..j + c].copy_from_slice(v);
                }
            }
        }
        Ok(out)
    }
    pub fn rms(&self, key: &str, mut x: T) -> Result<T> {
        let w = self.get(&format!("{key}.weight"))?;
        for row in x.chunks_exact_mut(w.len()) {
            let inv = (row.iter().map(|a| a * a).sum::<f32>() / w.len() as f32
                + if self.bf { 1e-6 } else { 1e-5 })
            .sqrt()
            .recip();
            for (a, b) in row.iter_mut().zip(&w) {
                *a *= inv * b;
            }
        }
        Ok(x)
    }
    pub fn conv(&self, key: &str, x: &[f32], g: Grid, stride: usize) -> Result<T> {
        let c = x.len() / g.n();
        let (_, _, k) = self.entry(&format!("{key}.weight"))?;
        if k == c {
            return self.linear(key, x);
        }
        ensure!(k == 9 * c, "Unsupported convolution {key}");
        let mut out = T::new();
        let width = g.w / stride;
        // im2col in strips, OIHW weights.
        for y in (0..g.h / stride).step_by(8) {
            let lines = 8.min(g.h / stride - y);
            let mut a = vec![0.; lines * width * k];
            for (i, row) in a.chunks_exact_mut(k).enumerate() {
                for dy in 0..3 {
                    for dx in 0..3 {
                        let sy = ((y + i / width) * stride + dy).wrapping_sub(1);
                        let sx = (i % width * stride + dx).wrapping_sub(1);
                        if sy < g.h && sx < g.w {
                            let pos = (sy * g.w + sx) * c;
                            for j in 0..c {
                                row[9 * j + dy * 3 + dx] = x[pos + j];
                            }
                        }
                    }
                }
            }
            out.extend(self.linear(key, &a)?);
        }
        Ok(out)
    }
}

pub fn verify(path: &Path, hash: &str) -> Result<()> {
    let mut f = File::open(path)?;
    let mut sha = Sha256::new();
    std::io::copy(&mut f, &mut sha)?;
    ensure!(
        format!("{:x}", sha.finalize()) == hash,
        "Corrupt or unsupported pack {}",
        path.display()
    );
    Ok(())
}
#[derive(Copy, Clone)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
}
impl Grid {
    pub fn n(self) -> usize {
        self.w * self.h
    }
    pub fn half(self) -> Self {
        Self {
            w: self.w / 2,
            h: self.h / 2,
        }
    }
}
pub fn add(x: &mut [f32], b: &[f32]) {
    assert_eq!(x.len() % b.len(), 0);
    for (v, w) in x.iter_mut().zip(b.iter().cycle()) {
        *v += w;
    }
}
pub fn silu(mut x: T) -> T {
    for a in &mut x {
        *a /= 1. + (-*a).exp();
    }
    x
}
pub fn gelu(mut x: T) -> T {
    for a in &mut x {
        *a *= 0.5 * (1. + (0.7978846 * (*a + 0.044715 * a.powi(3))).tanh());
    }
    x
}

pub struct Kv {
    pub k: T,
    pub v: T,
}
fn rotate(x: &mut [f32], g: Grid, t: i32, d: usize) {
    let spatial = if d == 64 { 24 } else { 42 };
    let temporal = d - 2 * spatial;
    let heads = x.len() / g.n() / d;
    for (i, row) in x.chunks_exact_mut(heads * d).enumerate() {
        for (start, len, pos) in [
            (0, temporal, t),
            (temporal, spatial, (i / g.w) as i32),
            (temporal + spatial, spatial, (i % g.w) as i32),
        ] {
            for j in (0..len).step_by(2) {
                let (s, c) = (pos as f32 * 10000f32.powf(-(j as f32) / len as f32)).sin_cos();
                for head in row.chunks_exact_mut(d) {
                    let a = start + j;
                    (head[a], head[a + 1]) =
                        (head[a] * c - head[a + 1] * s, head[a] * s + head[a + 1] * c);
                }
            }
        }
    }
}
fn slice_heads(x: &[f32], stride: usize, first: usize, len: usize) -> T {
    x.chunks_exact(stride)
        .flat_map(|row| row[first..first + len].iter().copied())
        .collect()
}
impl Net<'_> {
    // mode 0 Wan self, 1 text cross, 2 Flash video, 3 Flash endpoint.
    pub fn attend(
        &self,
        mut q: T,
        g: Grid,
        time: i32,
        planes: &[(&Kv, i32)],
        mode: u32,
    ) -> Result<T> {
        let (heads, groups, d) = if self.bf { (24, 24, 128) } else { (8, 2, 64) };
        let ratio = heads / groups;
        let keys = if mode == 1 { 512 } else { g.n() };
        ensure!(
            q.len() == g.n() * heads * d
                && planes
                    .iter()
                    .all(|(kv, _)| kv.k.len() == keys * groups * d && kv.k.len() == kv.v.len()),
            "Attention shape mismatch"
        );
        if mode != 1 {
            rotate(&mut q, g, time, d);
        }
        let step = (CAP / 4 / d / (keys * planes.len()).max(g.n() * ratio)).min(groups);
        ensure!(step > 0, "Grid exceeds attention buffer");
        let mut result = vec![0.; q.len()];
        for start in (0..groups).step_by(step) {
            let count = step.min(groups - start);
            let stride = count * ratio * d;
            let query = slice_heads(&q, heads * d, start * ratio * d, stride);
            let mut k = T::new();
            let mut v = T::new();
            for &(kv, t) in planes {
                let mut key = slice_heads(&kv.k, groups * d, start * d, count * d);
                if mode != 1 {
                    rotate(&mut key, g, t, d);
                }
                k.extend(key);
                v.extend(slice_heads(&kv.v, groups * d, start * d, count * d));
            }
            let mut out = vec![0.; query.len()];
            ensure!(g.n() <= 65535, "Attention grid too large");
            self.gpu.borrow_mut().run(
                1,
                [cast_slice(&query), cast_slice(&k), cast_slice(&v)],
                &mut out,
                &[
                    g.w as u32,
                    g.h as u32,
                    planes.len() as u32,
                    (count * ratio) as u32,
                    count as u32,
                    d as u32,
                    mode,
                    0,
                ],
                g.n() as u32,
                (count * ratio) as u32,
            )?;
            for (row, src) in result
                .chunks_exact_mut(heads * d)
                .zip(out.chunks_exact(stride))
            {
                row[start * ratio * d..start * ratio * d + stride].copy_from_slice(src);
            }
        }
        Ok(result)
    }
}
