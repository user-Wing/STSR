use super::{ops::Kv, *};
use std::collections::VecDeque;
const D: usize = 3072;
type Cache = Vec<Kv>;

// The Flash warp computes 16 consecutive query tokens at once. Each
// token covers 4x4 LR pixels. Keep the exact LR patch behind every group.
#[derive(Default)]
pub struct FlashPlan {
    anchor: Vec<u8>,
}
impl FlashPlan {
    pub fn select(&mut self, frame: &[u8], size: Grid, grid: Grid, db: f32) -> Option<Vec<u32>> {
        if self.anchor.is_empty() {
            self.anchor.extend_from_slice(frame);
            return None;
        }
        let cols = grid.w.div_ceil(16);
        let mut dirty = vec![false; cols * grid.h];
        let (w, h) = (size.w, size.h);
        let a = bytemuck::cast_slice::<u8, u16>(frame);
        let b = bytemuck::cast_slice::<u8, u16>(&self.anchor);
        let limit = matching::mse_limit(db);
        let mut costs = Vec::with_capacity(cols * grid.h);
        let mut peaks = Vec::with_capacity(cols * grid.h);
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(64) {
                let (end, bottom) = ((x + 64).min(w), (y + 4).min(h));
                let mut sum = 0.;
                let mut peak = 0f32;
                let mut left = false;
                let mut right = false;
                for k in (x..end).step_by(16) {
                    let finish = (k + 16).min(end);
                    let (mse, _) =
                        matching::luma_block_error(a, b, w * 3, k * 3, y, finish * 3, bottom, 0, 0)
                            .unwrap();
                    let error = (mse / 65472f64.powi(2)) as f32;
                    peak = peak.max(error);
                    if k == x {
                        left = error > limit;
                    }
                    if finish == end {
                        right = error > limit;
                    }
                    sum += error * (finish - k) as f32;
                }
                costs.push((1, sum / (end - x) as f32));
                peaks.push((peak, left, right));
            }
        }
        let mask = matching::select_refresh(&costs, limit, |i| (peaks[i].0 > limit * 2.25, 0.));
        for (i, update) in mask.into_iter().enumerate() {
            if !update {
                continue;
            }
            let x = i % cols;
            let y = i / cols;
            // Refresh the halo only on the side where an edge actually moved.
            let (_, left, right) = peaks[i];
            for j in y.saturating_sub(2)..(y + 3).min(grid.h) {
                let row = &mut dirty[j * cols..(j + 1) * cols];
                row[x.saturating_sub(left as usize)..(x + 1 + right as usize).min(cols)].fill(true);
            }
        }
        let ids = dirty
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i as u32))
            .collect::<Vec<_>>();
        if ids.len() * 5 >= dirty.len() * 4 {
            self.anchor.copy_from_slice(frame);
            return None;
        }
        for &id in &ids {
            let x = id as usize % cols * 64;
            let y = id as usize / cols * 4;
            for j in y..(y + 4).min(h) {
                let l = (j * w + x) * 6;
                let r = (j * w + (x + 64).min(w)) * 6;
                self.anchor[l..r].copy_from_slice(&frame[l..r]);
            }
        }
        Some(ids)
    }
}

#[test]
fn flash_plan_tracks_the_last_rendered_pixels() {
    let size = Grid { w: 193, h: 29 };
    let grid = Grid { w: 50, h: 8 };
    let mut plan = FlashPlan::default();
    let mut rgb = vec![0u16; size.n() * 3];
    let mut select = |frame: &[u16]| plan.select(bytemuck::cast_slice(frame), size, grid, 46.);
    assert_eq!(select(&rgb), None);
    assert_eq!(select(&rgb), Some(vec![]));
    // This sub-threshold change must not become the new anchor.
    rgb.fill(240);
    assert_eq!(select(&rgb), Some(vec![]));
    rgb.fill(480);
    assert_eq!(select(&rgb), None);
    *rgb.last_mut().unwrap() = u16::MAX;
    assert_eq!(select(&rgb), Some(vec![22, 23, 26, 27, 30, 31]));
    assert_eq!(select(&rgb), Some(vec![]));
}

pub struct Relay<'a> {
    wan: Net<'a>,
    flash: Net<'a>,
    cross: Cache,
    time: Buf,
    modulation: Buf,
    staged: Vec<Vec<Buf>>,
    history: [VecDeque<Kv>; 30],
    frame: usize,
    grid: Grid,
    kv8: bool,
}
impl<'a> Relay<'a> {
    pub fn load(gpu: &'a RefCell<Device>, dir: &Path, grid: Grid, kv8: bool) -> Result<Self> {
        let flash = Net::load(gpu, dir, "flash", 128 << 20)?;
        let mut wan = Net::load(gpu, dir, "wan", 2600 << 20)?;
        let freq = wan.image(5, &[], grid, 256, &[])?;
        let time = wan.linear("condition_embedder.time_embedder.linear_1", &freq, 1)?;
        let time = wan.linear("condition_embedder.time_embedder.linear_2", &time, 0)?;
        let modulation = wan.linear(
            "condition_embedder.time_proj",
            &wan.point(2, &[&time], D, 1)?,
            0,
        )?;
        let text = wan.linear(
            "condition_embedder.text_embedder.linear_1",
            &wan.get("prompt_embeds")?,
            2,
        )?;
        let text = wan.linear("condition_embedder.text_embedder.linear_2", &text, 0)?;
        // The prompt is a tensor in the checkpoint. Its keys and values never
        // depend on video frames, so project once and release their dense weights.
        let mut cross = Vec::new();
        for i in 0..30 {
            let p = format!("blocks.{i}.attn2");
            cross.push(project_kv(&wan, &p, &text)?);
        }
        wan.sync()?;
        wan.weights.retain(|k, _| {
            !k.contains(".attn2.to_k.")
                && !k.contains(".attn2.to_v.")
                && !k.starts_with("condition_embedder.")
                && k != "prompt_embeds"
        });
        let staged = (0..30)
            .map(|i| {
                let prefix = format!("blocks.{i}.");
                wan.weights
                    .iter()
                    .filter(|(k, w)| k.starts_with(&prefix) && w.b.host_weight())
                    .map(|(_, w)| w.b.clone())
                    .collect()
            })
            .collect();
        Ok(Self {
            wan,
            flash,
            cross,
            time,
            modulation,
            staged,
            history: Default::default(),
            frame: 0,
            grid,
            kv8,
        })
    }
    fn endpoint(&mut self, lr: &Buf, noise: &Buf) -> R {
        let net = &self.wan;
        let latent = self.grid.down(4);
        let g = latent.down(2);
        let lq = net.image(1, &[lr], self.grid, latent.n() * 768, &[])?;
        let lq = net.rms(
            &net.linear("lq_proj.conv1", &lq, 0)?,
            "lq_proj.norm1",
            1e-6,
            1,
        )?;
        let lq = net.rms(
            &net.conv("lq_proj.conv2", &lq, latent, 2, 0)?,
            "lq_proj.norm2",
            1e-6,
            1,
        )?;
        let patch = net.image(2, &[noise], latent, g.n() * 192, &[])?;
        let mut x = net.add(
            &net.linear("patch_embedding", &patch, 0)?,
            &net.linear("lq_proj.out_proj", &lq, 0)?,
        )?;
        let time = self.frame.min(7) as i32;
        for (i, ring) in self.history.iter_mut().enumerate() {
            net.device
                .borrow_mut()
                .prefetch(self.staged.get(i + 1).map_or(&[], Vec::as_slice))?;
            let p = format!("blocks.{i}");
            let m = net.add(
                &net.get(&format!("{p}.scale_shift_table"))?,
                &self.modulation,
            )?;
            let h = net.adaptive(&x, &m, 0, D)?;
            let q = project_q(net, &format!("{p}.attn1"), &h)?;
            let kv = project_kv(net, &format!("{p}.attn1"), &h)?;
            let q = net.rope(&q, g, time, 128, D)?;
            let mut rotated = Vec::new();
            for (j, old) in ring.iter().enumerate() {
                let k = restore(net, &old.k, self.kv8)?;
                let v = if self.kv8 {
                    restore(net, &old.v, true)?
                } else {
                    old.v.clone()
                };
                rotated.push(Kv {
                    k: net.rope(&k, g, time - (ring.len() - j) as i32, 128, D)?,
                    v,
                });
            }
            rotated.push(Kv {
                k: net.rope(&kv.k, g, time, 128, D)?,
                v: kv.v.clone(),
            });
            let y = net.attention(
                &q,
                &rotated.iter().collect::<Vec<_>>(),
                g,
                24,
                24,
                128,
                0,
                None,
            )?;
            // Only three preceding endpoints survive. Store unrotated K/V.
            if ring.len() == 3 {
                ring.pop_front();
            }
            ring.push_back(Kv {
                k: save(net, &kv.k, self.kv8)?,
                v: save(net, &kv.v, self.kv8)?,
            });
            x = net.gated(
                &x,
                &net.linear(&format!("{p}.attn1.to_out.0"), &y, 0)?,
                &m,
                2,
                D,
            )?;
            let h = net.affine(&x, &format!("{p}.norm2"), 1e-6)?;
            let q = project_q(net, &format!("{p}.attn2"), &h)?;
            let y = net.attention(&q, &[&self.cross[i]], g, 24, 24, 128, 1, None)?;
            x = net.add(&x, &net.linear(&format!("{p}.attn2.to_out.0"), &y, 0)?)?;
            let h = net.adaptive(&x, &m, 3, D)?;
            let y = net.linear(&format!("{p}.ffn.net.0.proj"), &h, 2)?;
            x = net.gated(&x, &net.linear(&format!("{p}.ffn.net.2"), &y, 0)?, &m, 5, D)?;
        }
        net.device.borrow_mut().prefetch(&[])?;
        self.frame += 1;
        let m = net.add(&net.get("scale_shift_table")?, &self.time)?;
        let y = net.linear("proj_out", &net.adaptive(&x, &m, 0, D)?, 0)?;
        net.image(3, &[noise, &y], latent, latent.n() * 48, &[])
    }
    pub fn condition(&mut self, lr: &Buf, noise: Option<&[u8]>) -> Result<Cache> {
        let net = &self.wan;
        let grid = self.grid.down(4);
        let len = grid.n() * 48;
        let noise = if let Some(raw) = noise {
            ensure!(raw.len() == len * 4, "Noise shape mismatch");
            net.device.borrow_mut().upload(raw)?
        } else {
            let y = net.alloc(len * 2)?;
            net.map(7, &[], &y, &[len, 6, grid.w, grid.h, self.frame + 42], len)?;
            y
        };
        let start = std::time::Instant::now();
        let z = self.endpoint(lr, &noise)?;
        self.wan.sync()?;
        eprintln!(
            "Wan endpoint={} seconds={:.4} pool_mib={:?}",
            self.frame,
            start.elapsed().as_secs_f64(),
            self.wan.device.borrow().allocated()
        );
        let net = &self.flash;
        let x = net.rms(
            &net.linear("condition_encoder.projection", &z, 0)?,
            "condition_encoder.norm",
            1e-5,
            0,
        )?;
        let x = net.add(&x, &net.get("condition_type_embedding")?)?;
        let (_, cache) = blocks(net, grid, x, None, &[], None)?;
        net.sync()?;
        eprintln!("Endpoint total={:.4}", start.elapsed().as_secs_f64());
        Ok(cache)
    }
    pub fn update(
        &self,
        src: Grid,
        lr: &Buf,
        ends: (&Cache, &Cache),
        prev: &mut Cache,
        rows: Option<&[u32]>,
        output: &Buf,
    ) -> Result<()> {
        let net = &self.flash;
        let g = self.grid;
        let a = net.conv("lr_encoder.layers.0", lr, g, 2, 1)?;
        let b = net.conv("lr_encoder.layers.2", &a, g.down(2), 2, 1)?;
        let c = net.conv("lr_encoder.layers.4", &b, g.down(4), 1, 1)?;
        let x = net.rms(
            &net.linear("lr_encoder.layers.6", &c, 0)?,
            "lr_encoder.norm",
            1e-5,
            0,
        )?;
        let x = net.add(&x, &net.get("video_type_embedding")?)?;
        let grid = g.down(4);
        let jobs = if let Some(ids) = rows {
            Some(net.device.borrow_mut().upload(bytemuck::cast_slice(ids))?)
        } else {
            None
        };
        let x = if let Some(j) = &jobs {
            net.gather(&x, j, grid, 512)?
        } else {
            x
        };
        let (x, cache) = blocks(net, grid, x, Some(ends), prev, jobs.as_ref())?;
        *prev = cache;
        let x = net.linear("spatial_head.0", &x, 1)?;
        let r = net.linear("residual_projection", &x, 0)?;
        let mut inputs = vec![lr, &r];
        inputs.extend(jobs.as_ref());
        net.map(
            7,
            &inputs,
            output,
            &[r.len, 4, g.w, g.h, src.w, src.h],
            r.len,
        )
    }
    pub fn input(&self, src: Grid, b: &[u8]) -> R {
        let x = self.flash.device.borrow_mut().upload(b)?;
        self.flash
            .image(0, &[&x], self.grid, self.grid.n() * 3, &[src.w, src.h])
    }
}
fn project_q(net: &Net, p: &str, x: &Buf) -> R {
    net.rms(
        &net.linear(&format!("{p}.to_q"), x, 0)?,
        &format!("{p}.norm_q"),
        1e-6,
        0,
    )
}
fn project_kv(net: &Net, p: &str, ctx: &Buf) -> Result<Kv> {
    let k = net.rms(
        &net.linear(&format!("{p}.to_k"), ctx, 0)?,
        &format!("{p}.norm_k"),
        1e-6,
        0,
    )?;
    let v = net.linear(&format!("{p}.to_v"), ctx, 0)?;
    Ok(Kv { k, v })
}
fn blocks(
    net: &Net,
    g: Grid,
    mut x: Buf,
    ends: Option<(&Cache, &Cache)>,
    prev: &[Kv],
    jobs: Option<&Buf>,
) -> Result<(Buf, Cache)> {
    let mut cache = Vec::new();
    for i in 0..10 {
        let p = format!("backbone.blocks.{i}");
        let a = format!("{p}.attention");
        let z = net.rms(&x, &format!("{a}_norm"), 1e-5, 0)?;
        let q = net.position(
            &net.linear(&format!("{a}.query"), &z, 0)?,
            g,
            0,
            64,
            512,
            jobs,
            false,
        )?;
        let cp = if ends.is_none() { "condition_" } else { "" };
        let k = net.rms(
            &net.linear(&format!("{a}.{cp}key"), &z, 0)?,
            &format!("{a}.key_norm"),
            1e-5,
            0,
        )?;
        let v = net.rms(
            &net.linear(&format!("{a}.{cp}value"), &z, 0)?,
            &format!("{a}.value_norm"),
            1e-5,
            0,
        )?;
        let k = net.position(&k, g, 0, 64, 128, jobs, false)?;
        let current = if let Some(j) = jobs {
            Kv {
                k: net.replace_rows(&k, j, &prev[i].k, g, 128)?,
                v: net.replace_rows(&v, j, &prev[i].v, g, 128)?,
            }
        } else {
            Kv { k, v }
        };
        let mut planes = vec![];
        let past;
        if let Some((l, r)) = ends {
            planes.extend([&l[i], &r[i]]);
            if let Some(last) = prev.get(i) {
                // Stored keys already contain spatial RoPE. Move the time coordinate only.
                past = Kv {
                    k: net.position(&last.k, g, -1, 64, 128, None, true)?,
                    v: last.v.clone(),
                };
                planes.push(&past);
            }
        }
        planes.push(&current);
        let y = net.attention(
            &q,
            &planes,
            g,
            8,
            2,
            64,
            if ends.is_some() { 2 } else { 3 },
            jobs,
        )?;
        cache.push(current);
        x = net.add(&x, &net.linear(&format!("{a}.output"), &y, 0)?)?;
        let f = format!("{p}.feed_forward");
        let z = net.rms(&x, &format!("{f}_norm"), 1e-5, 0)?;
        let gu = net.linear(&format!("{f}.gate_up_proj"), &z, 0)?;
        let y = net.point(3, &[&gu], 1408, 0)?;
        x = net.add(&x, &net.linear(&format!("{f}.down"), &y, 0)?)?;
    }
    Ok((x, cache))
}
