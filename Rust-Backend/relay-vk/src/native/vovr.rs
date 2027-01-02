//! VOVR-Fast, release g02. Full DINOv2-B condition per spatial tile, then
//! one GAN step with bidirectional pairs of latent frames and two cached frames.
use super::{ops::Kv, *};
const D: usize = 1536;
const EPS: f32 = 1e-6;
pub struct Vovr<'a> {
    pub(super) net: Net<'a>,
    time: Buf,
    modulation: Buf,
    pub(super) threshold: Option<f32>,
    pub(super) kv8: bool,
}
impl<'a> Vovr<'a> {
    pub fn load(
        gpu: &'a RefCell<Device>,
        dir: &Path,
        threshold: Option<f32>,
        kv8: bool,
    ) -> Result<Self> {
        if !kv8 {
            gpu.borrow_mut().host_mib = 25600;
        }
        let net = Net::load(gpu, dir, "vovr", 3000 << 20)?;
        let freq = net.tae(9, &[], Grid { w: 1, h: 1 }, 256, &[])?;
        let hidden = net.linear("time_embedding.0", &freq, 1)?;
        let time = net.linear("time_embedding.2", &hidden, 0)?;
        let modulation = net.linear("time_projection.1", &net.point(2, &[&time], D, 1)?, 0)?;
        net.sync()?;
        Ok(Self {
            net,
            time,
            modulation,
            threshold,
            kv8,
        })
    }
    fn dino(&self, frame: &Buf, size: Grid) -> R {
        let net = &self.net;
        let wide = usize::from(frame.len == size.n() * 6);
        let img = net.tae(6, &[frame], size, 448 * 448 * 3, &[wide])?;
        let patch = net.conv(
            "dino.patch_embed.proj",
            &img,
            Grid { w: 448, h: 448 },
            14,
            0,
        )?;
        let mut x = net.tae(
            7,
            &[&patch, &net.get("dino.pos")?],
            size,
            (1 + wide) * 1025 * 768,
            &[wide],
        )?;
        let norm = |x: &Buf, p: String| {
            net.norm(
                x,
                if wide != 0 { 3 } else { 1 },
                &net.get(&format!("{p}.weight"))?,
                Some(&net.get(&format!("{p}.bias"))?),
                EPS,
                0,
            )
        };
        let residual = |x: &Buf, y: &Buf, scale: Buf| {
            if wide != 0 {
                net.tae(13, &[x, y, &scale], size, x.len, &[])
            } else {
                net.gated(x, y, &scale, 0, 768)
            }
        };
        for i in 0..9 {
            let p = format!("dino.blocks.{i}");
            let h = norm(&x, format!("{p}.norm1"))?;
            let q = net.linear(&format!("{p}.attn.q"), &h, 0)?;
            let k = net.linear(&format!("{p}.attn.k"), &h, 0)?;
            let v = net.linear(&format!("{p}.attn.v"), &h, 0)?;
            let out = net.attention(
                &q,
                &[&Kv { k, v }],
                Grid { w: 1025, h: 1 },
                12,
                12,
                64,
                1,
                None,
            )?;
            let y = net.linear(&format!("{p}.attn.proj"), &out, 0)?;
            x = residual(&x, &y, net.get(&format!("{p}.ls1.gamma"))?)?;
            let h = norm(&x, format!("{p}.norm2"))?;
            let y = net.linear(&format!("{p}.mlp.fc1"), &h, 4)?;
            let y = net.linear(&format!("{p}.mlp.fc2"), &y, 0)?;
            x = residual(&x, &y, net.get(&format!("{p}.ls2.gamma"))?)?;
        }
        if wide != 0 {
            net.tae(14, &[&x], size, 1024 * 768, &[])
        } else {
            Ok(x.slice(768, 1024 * 768))
        }
    }
    fn context(&self, features: &[Buf]) -> R {
        let net = &self.net;
        let x = net.tae(
            8,
            &features.iter().collect::<Vec<_>>(),
            Grid { w: 32, h: 32 },
            1024 * 768,
            &[features.len()],
        )?;
        let x = net.affine(&x, "img_emb.proj.0", 1e-5)?;
        let x = net.linear("img_emb.proj.1", &x, 4)?;
        let x = net.linear("img_emb.proj.3", &x, 0)?;
        net.affine(&x, "img_emb.proj.4", 1e-5)
    }
    fn qkv(&self, p: &str, x: &Buf, context: &Buf) -> Result<(Buf, Kv)> {
        let net = &self.net;
        let q = net.rms(
            &net.linear(&format!("{p}.q"), x, 0)?,
            &format!("{p}.norm_q"),
            EPS,
            0,
        )?;
        Ok((q, self.kv(p, context)?))
    }
    fn kv(&self, p: &str, context: &Buf) -> Result<Kv> {
        let net = &self.net;
        let k = net.rms(
            &net.linear(&format!("{p}.k"), context, 0)?,
            &format!("{p}.norm_k"),
            EPS,
            0,
        )?;
        let v = net.linear(&format!("{p}.v"), context, 0)?;
        Ok(Kv { k, v })
    }
    fn chunk(
        &self,
        latent: Grid,
        z: &Buf,
        noise: &Buf,
        ctx: &Buf,
        offset: usize,
        cache: &mut [Option<Buf>],
        keep: bool,
    ) -> R {
        let net = &self.net;
        let grid = latent.down(2);
        let patch = net.tae(10, &[z, noise], latent, z.len * 2, &[])?;
        let mut x = net.linear("patch_embedding", &patch, 0)?;
        let seq = Grid { w: x.len / D, h: 1 };
        for (i, last) in cache.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            let m = net.add(&net.get(&format!("{p}.modulation"))?, &self.modulation)?;
            let h = net.adaptive(&x, &m, 0, D)?;
            let (q, mut kv) = self.qkv(&format!("{p}.self_attn"), &h, &h)?;
            let q = net.rope(&q, grid, offset as i32, 128, D)?;
            kv.k = net.rope(&kv.k, grid, offset as i32, 128, D)?;
            let prev = if let Some(old) = last.take() {
                let source = restore(net, &old, self.kv8)?;
                let mut prev = self.kv(&format!("{p}.self_attn"), &source)?;
                prev.k = net.rope(&prev.k, grid, offset as i32 - 2, 128, D)?;
                Some(prev)
            } else {
                None
            };
            let views = if let Some(old) = prev.as_ref() {
                vec![old, &kv]
            } else {
                vec![&kv]
            };
            let y = net.attention(&q, &views, seq, 12, 12, 128, 1, None)?;
            if keep {
                // Both projections share the same normalized input. Rebuild them
                // from one history tensor, applying RoPE at the previous offset.
                *last = Some(save(net, &h, self.kv8)?);
            }
            x = net.gated(
                &x,
                &net.linear(&format!("{p}.self_attn.o"), &y, 0)?,
                &m,
                2,
                D,
            )?;
            let h = net.affine(&x, &format!("{p}.norm3"), EPS)?;
            let (q, cross) = self.qkv(&format!("{p}.cross_attn"), &h, ctx)?;
            let y = net.attention(&q, &[&cross], seq, 12, 12, 128, 1, None)?;
            x = net.add(&x, &net.linear(&format!("{p}.cross_attn.o"), &y, 0)?)?;
            let y = net.adaptive(&x, &m, 3, D)?;
            let y = net.linear(&format!("{p}.ffn.0"), &y, 2)?;
            x = net.gated(&x, &net.linear(&format!("{p}.ffn.2"), &y, 0)?, &m, 5, D)?;
        }
        let m = net.add(&net.get("head.modulation")?, &self.time)?;
        let out = net.linear("head.head", &net.adaptive(&x, &m, 0, D)?, 0)?;
        net.tae(11, &[noise, &out], latent, z.len, &[])
    }
    pub(super) fn denoise(
        &self,
        size: Grid,
        lq: &Buf,
        z: &Buf,
        noise: &Buf,
        reuse: &[bool; 2],
        offset: usize,
        keep: bool,
        state: &mut ContextCache,
    ) -> R {
        let latent = size.down(8);
        let n = z.len / (latent.n() * 16);
        let mut all = Vec::new();
        for f in state.features.drain(..) {
            all.push(self.net.device.borrow_mut().device(&f)?);
        }
        let start = all.len();
        for (t, &hit) in reuse.iter().take(n).enumerate() {
            let feature = if hit {
                all.last().context("Missing DINO anchor")?.clone()
            } else {
                let stride = lq.len / n;
                let frame = lq.slice(t * stride, stride);
                self.dino(&frame, size)?
            };
            all.push(feature);
        }
        let ctx = self.context(&all)?;
        if keep {
            for f in &all[start..] {
                state.features.push(save(&self.net, f, false)?);
            }
        }
        state.layers.resize_with(30, || None);
        self.chunk(latent, z, noise, &ctx, offset, &mut state.layers, keep)
    }
}
#[derive(Default)]
pub(super) struct ContextCache {
    features: Vec<Buf>,
    layers: Vec<Option<Buf>>,
}
