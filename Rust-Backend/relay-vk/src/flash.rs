use crate::ops::*;
use anyhow::Result;
pub type Cache = Vec<Kv>;

fn blocks(
    net: &Net,
    g: Grid,
    mut x: T,
    ends: Option<(&Cache, &Cache)>,
    prev: &Cache,
) -> Result<(T, Cache)> {
    let mut next = Vec::new();
    for i in 0..10 {
        let p = format!("backbone.blocks.{i}");
        let a = format!("{p}.attention");
        let norm = net.rms(&format!("{a}_norm"), x.clone())?;
        let q = net.linear(&format!("{a}.query"), &norm)?;
        let prefix = if ends.is_some() { "" } else { "condition_" };
        let current = Kv {
            k: net.rms(
                &format!("{a}.key_norm"),
                net.linear(&format!("{a}.{prefix}key"), &norm)?,
            )?,
            v: net.rms(
                &format!("{a}.value_norm"),
                net.linear(&format!("{a}.{prefix}value"), &norm)?,
            )?,
        };
        let mut planes = vec![];
        if let Some((start, end)) = ends {
            planes.extend([(&start[i], 0), (&end[i], 0)]);
            if let Some(kv) = prev.get(i) {
                planes.push((kv, -1));
            }
        }
        planes.push((&current, 0));
        let y = net.attend(q, g, 0, &planes, if ends.is_some() { 2 } else { 3 })?;
        next.push(current);
        add(&mut x, &net.linear(&format!("{a}.output"), &y)?);
        let f = format!("{p}.feed_forward");
        let z = net.rms(&format!("{f}_norm"), x.clone())?;
        let gu = net.linear(&format!("{f}.gate_up_proj"), &z)?;
        let mut y = T::with_capacity(g.n() * 1408);
        for row in gu.as_chunks::<2816>().0 {
            for j in 0..1408 {
                y.push(row[j] / (1. + (-row[j]).exp()) * row[j + 1408]);
            }
        }
        add(&mut x, &net.linear(&format!("{f}.down"), &y)?);
    }
    Ok((x, next))
}

pub fn condition(net: &Net, g: Grid, latent: &[f32]) -> Result<Cache> {
    let mut x = net.rms(
        "condition_encoder.norm",
        net.linear("condition_encoder.projection", latent)?,
    )?;
    add(&mut x, &net.get("condition_type_embedding")?);
    Ok(blocks(net, g, x, None, &vec![])?.1)
}

pub fn decode(
    net: &Net,
    g: Grid,
    lr: &[f32],
    ends: (&Cache, &Cache),
    prev: &mut Cache,
) -> Result<T> {
    let a = silu(net.conv("lr_encoder.layers.0", lr, g, 2)?);
    let b = silu(net.conv("lr_encoder.layers.2", &a, g.half(), 2)?);
    let grid = g.half().half();
    let c = silu(net.conv("lr_encoder.layers.4", &b, grid, 1)?);
    let mut x = net.rms("lr_encoder.norm", net.linear("lr_encoder.layers.6", &c)?)?;
    add(&mut x, &net.get("video_type_embedding")?);
    let (h, next) = blocks(net, grid, x, Some(ends), prev)?;
    *prev = next;
    let residual = net.linear(
        "residual_projection",
        &silu(net.linear("spatial_head.0", &h)?),
    )?;
    let mut out = resize4(lr, g, true);
    for (i, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (y, x) = (i / (g.w * 4), i % (g.w * 4));
        let base = (y / 16 * grid.w + x / 16) * 768 + (y % 16) * 16 + x % 16;
        for c in 0..3 {
            pixel[c] += residual[base + c * 256];
        }
    }
    Ok(out)
}

// PyTorch align_corners=false. Bicubic uses Keys' coefficient -0.75.
pub fn resize4(src: &[f32], g: Grid, cubic: bool) -> T {
    let taps = |i: usize, limit: usize| {
        let p = (i as f32 + 0.5) * 0.25 - 0.5;
        [-1, 0, 1, 2].map(|off| {
            let j = p.floor() as i32 + off;
            let d = (p - j as f32).abs();
            let weight = if !cubic {
                (1. - d).max(0.)
            } else if d <= 1. {
                (1.25 * d - 2.25) * d * d + 1.
            } else {
                ((-0.75 * d + 3.75) * d - 6.) * d + 3.
            };
            (j.clamp(0, limit as i32 - 1) as usize, weight)
        })
    };
    let cols: Vec<_> = (0..g.w * 4).map(|i| taps(i, g.w)).collect();
    let mut out = vec![0.; g.n() * 48];
    for (y, row) in out.chunks_exact_mut(g.w * 12).enumerate() {
        let rows = taps(y, g.h);
        for (pixel, col) in row.as_chunks_mut::<3>().0.iter_mut().zip(&cols) {
            for (j, wy) in rows {
                for &(i, wx) in col {
                    for c in 0..3 {
                        pixel[c] += src[(j * g.w + i) * 3 + c] * wx * wy;
                    }
                }
            }
        }
    }
    out
}
