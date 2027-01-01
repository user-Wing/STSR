use crate::{flash::resize4, ops::*};
use anyhow::Result;
use std::collections::VecDeque;

const D: usize = 3072;
pub struct State {
    text: T,
    time: T,
    modulation: T,
    history: [VecDeque<Kv>; 30],
    frame: usize,
}
fn norm(x: &[f32], shift: &[f32], scale: &[f32], adaptive: bool) -> T {
    let mut y = x.to_vec();
    for row in y.as_chunks_mut::<D>().0 {
        let mean = row.iter().sum::<f32>() / D as f32;
        let inv = (row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32 + 1e-6)
            .sqrt()
            .recip();
        for (j, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * (scale[j] + if adaptive { 1. } else { 0. }) + shift[j];
        }
    }
    y
}
fn gated(x: &mut [f32], y: T, gate: &[f32]) {
    for (i, (a, b)) in x.iter_mut().zip(y).enumerate() {
        *a += b * gate[i % D];
    }
}
fn patches(x: &[f32], g: Grid, size: usize, c: usize) -> T {
    let mut z = vec![0.; x.len()];
    for (i, pixel) in x.chunks_exact(c).enumerate() {
        let (y, x) = (i / g.w, i % g.w);
        let base =
            (y / size * (g.w / size) + x / size) * size * size * c + y % size * size + x % size;
        for j in 0..c {
            z[base + j * size * size] = pixel[j];
        }
    }
    z
}
fn qkv(net: &Net, p: &str, x: &[f32], context: &[f32]) -> Result<(T, Kv)> {
    let q = net.rms(&format!("{p}.norm_q"), net.linear(&format!("{p}.to_q"), x)?)?;
    let k = net.rms(
        &format!("{p}.norm_k"),
        net.linear(&format!("{p}.to_k"), context)?,
    )?;
    Ok((
        q,
        Kv {
            k,
            v: net.linear(&format!("{p}.to_v"), context)?,
        },
    ))
}

impl State {
    pub fn new(net: &Net) -> Result<Self> {
        let mut freq = vec![0.; 256];
        for j in 0..128 {
            let (s, c) = (1000. * 10000f32.powf(-(j as f32) / 128.)).sin_cos();
            freq[j] = c;
            freq[j + 128] = s;
        }
        let t = silu(net.linear("condition_embedder.time_embedder.linear_1", &freq)?);
        let time = net.linear("condition_embedder.time_embedder.linear_2", &t)?;
        let modulation = net.linear("condition_embedder.time_proj", &silu(time.clone()))?;
        let prompt = net.get("prompt_embeds")?;
        let a = gelu(net.linear("condition_embedder.text_embedder.linear_1", &prompt)?);
        let text = net.linear("condition_embedder.text_embedder.linear_2", &a)?;
        Ok(Self {
            text,
            time,
            modulation,
            history: Default::default(),
            frame: 0,
        })
    }
    pub fn endpoint(&mut self, net: &Net, g: Grid, lr: &[f32], mut noise: T) -> Result<T> {
        let latent = g.half().half();
        let grid = latent.half();
        let lq = patches(
            &resize4(lr, g, false),
            Grid {
                w: g.w * 4,
                h: g.h * 4,
            },
            16,
            3,
        );
        let lq = silu(net.rms("lq_proj.norm1", net.linear("lq_proj.conv1", &lq)?)?);
        let lq = silu(net.rms("lq_proj.norm2", net.conv("lq_proj.conv2", &lq, latent, 2)?)?);
        let mut x = net.linear("patch_embedding", &patches(&noise, latent, 2, 48))?;
        add(&mut x, &net.linear("lq_proj.out_proj", &lq)?);
        let time = self.frame.min(7) as i32;
        for (i, ring) in self.history.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            let mut m = net.get(&format!("{p}.scale_shift_table"))?;
            add(&mut m, &self.modulation);
            let h = norm(&x, &m, &m[D..], true);
            let (q, kv) = qkv(net, &format!("{p}.attn1"), &h, &h)?;
            if ring.len() == 4 {
                ring.pop_front();
            }
            ring.push_back(kv);
            let planes: Vec<_> = ring
                .iter()
                .enumerate()
                .map(|(j, kv)| (kv, time - (ring.len() - 1 - j) as i32))
                .collect();
            let y = net.attend(q, grid, time, &planes, 0)?;
            gated(
                &mut x,
                net.linear(&format!("{p}.attn1.to_out.0"), &y)?,
                &m[2 * D..],
            );
            let h = norm(
                &x,
                &net.get(&format!("{p}.norm2.bias"))?,
                &net.get(&format!("{p}.norm2.weight"))?,
                false,
            );
            let (q, kv) = qkv(net, &format!("{p}.attn2"), &h, &self.text)?;
            let y = net.attend(q, grid, 0, &[(&kv, 0)], 1)?;
            add(&mut x, &net.linear(&format!("{p}.attn2.to_out.0"), &y)?);
            let h = norm(&x, &m[3 * D..], &m[4 * D..], true);
            let y = gelu(net.linear(&format!("{p}.ffn.net.0.proj"), &h)?);
            gated(
                &mut x,
                net.linear(&format!("{p}.ffn.net.2"), &y)?,
                &m[5 * D..],
            );
        }
        let mut m = net.get("scale_shift_table")?;
        add(&mut m, &self.time);
        let y = net.linear("proj_out", &norm(&x, &m, &m[D..], true))?;
        // One Euler step, sigma 1 -> 0. Output order is patch_y,patch_x,channel.
        for (i, row) in noise.as_chunks_mut::<48>().0.iter_mut().enumerate() {
            let (a, b) = (i / latent.w, i % latent.w);
            let base = ((a / 2 * grid.w + b / 2) * 4 + a % 2 * 2 + b % 2) * 48;
            for j in 0..48 {
                row[j] -= y[base + j];
            }
        }
        self.frame += 1;
        Ok(noise)
    }
}
