//! Batched sparse Compact engine (2×, FP16 matrix, planar 444/420 → P010).
//! Each patch uses one halo pixel per layer plus one for a bicubic tail.
use super::*;
use anyhow::{Result, ensure};
mod groups;
mod stellium;

use super::span::Span;
use crate::stsr::backend::Engine;
pub use crate::stsr::backend::Region as Rect;

#[derive(Clone, Copy)]
struct Patch {
    pw: u32,
    ph: u32,
    in_x: u32,
    in_y: u32,
    valid_off_x: u32,
    valid_off_y: u32,
}

pub(crate) enum TextureModel<'a> {
    Compact(&'a Weights),
    Span(Span, bool),
    Anime4K(&'a [u8]),
    Stellium(&'a [u8]),
}

impl<'a> TextureModel<'a> {
    pub(crate) fn shader(path: &std::path::Path, data: &'a [u8]) -> Result<Self> {
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(data));
        if crate::ext(path) == "stellium" {
            ensure!(digest == "8981c89ebcdd03cac8d7d13beb7eae7ad3af7477eec3b2c1bdd96c250c6d12c2",
                "Unverified Stellium CoreExpert 2x pack");
            Ok(Self::Stellium(data))
        } else {
            ensure!(digest == "f34b553d7e9b3ad6df2ba8c6c527958a541e75223525527a0724bebb435466b8",
                "Unverified Anime4K Mode A pack");
            Ok(Self::Anime4K(data))
        }
    }
}

pub struct TextureEngine {
    pub gpu: Compute,
    pub width: usize,
    pub height: usize,
    span: Option<(Span, bool)>,
    last: u32,
    tail: vk::Pipeline,
    native: u32,
    halo: i64,
    rows: u32,
    channels: u32,
    clip: bool,
    native420: bool,
    group_capacity: usize,
    matrix: bool,
    tile_size: Option<(usize, usize)>,
    cmds: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    sets: Vec<vk::DescriptorSet>,
    pending: [bool; 2],
    full_frame: [Option<(vk::CommandBuffer, u64)>; 2],
    pub submitted_rects: u64,
    pub submitted_pixels: u64,
    pub matrix_pixels: u64,
    pub uploaded_bytes: u64,
    pub submitted_patches: u64,
}

impl TextureEngine {
    pub(crate) fn new(
        model: TextureModel<'_>,
        width: usize,
        height: usize,
        adapter: usize,
        native420: bool,
    ) -> Result<Self> {
        Self::open(model, width, height, adapter, native420, false, false)
    }

    pub(crate) fn open(model: TextureModel<'_>, width: usize, height: usize, adapter: usize,
            native420: bool, export: bool, fit: bool) -> Result<Self> {
        let anime = matches!(model, TextureModel::Anime4K(_));
        let stellium = matches!(model, TextureModel::Stellium(_));
        let last = if let TextureModel::Compact(w) = &model { w.layers as u32 - 1 } else { 0 };
        let (channels, native, clip, halo, weight_size, param_size) = match &model {
            TextureModel::Span(s, _) => {
                ensure!(!native420 && width.is_multiple_of(s.geometry.alignment as usize) &&
                    height.is_multiple_of(s.down as usize), "Invalid SPAN input layout");
                (s.channels as usize, 2, false, s.geometry.halo as usize, s.weights.len()*2, s.biases.len()*4)
            }
            TextureModel::Compact(w) => {
                ensure!(
                    matches!((w.channels, w.native), (64, 2 | 4) | (32, 2))
                        && w.layers >= 2 && w.scale == 2,
                    "Sparse texture path expects a 32/64-channel 2× Compact pack"
                );
                (w.channels, w.native, w.clip, w.layers + usize::from(w.native == 4),
                 w.w.len() * 2, w.p.len() * 4)
            }
            TextureModel::Anime4K(data) => {
                ensure!(data.len() == 4370 * 8, "Invalid Anime4K weight size");
                (8, 2, false, 16, data.len(), 4)
            }
            TextureModel::Stellium(data) => {
                ensure!(data.len() == stellium::W + stellium::P, "Invalid Stellium weight size");
                (320, 2, true, 20, stellium::W, stellium::P)
            }
        };
        let (mut gpu, ph, family, matrix) =
            Compute::device(adapter, true, 10, !anime, export)?;
        unsafe {
            let info = gpu.instance.get_physical_device_properties(ph);
            let nvidia = info.vendor_id == 0x10de;
            ensure!(!export || nvidia, "NVENC requires an NVIDIA adapter");
            let mem = gpu.instance.get_physical_device_memory_properties(ph);
            // Limit each vector submission on low-throughput devices. A long
            // dispatch on the 610M can leave a stale mapped output slot.
            // Cap the 320-channel scratch footprint without splitting the
            // matrix batch into separate queue submissions.
            let tile_size = if let TextureModel::Span(s, _) = &model {
                ensure!(matrix, "SPAN requires KHR cooperative-matrix FP16");
                let down = s.down as usize;
                let row = (width / down + 2) * 6 * channels * 2;
                let rows = (info.limits.max_storage_buffer_range as usize / row).saturating_sub(2);
                ensure!(rows * down >= height || rows * down > 2 * halo, "SPAN strip exceeds buffer limit");
                (rows * down < height).then(|| (width, rows * down - 2 * halo))
            } else if matrix && stellium {
                Some((480usize, 360usize))
            } else {
                (!matrix && !anime).then_some(if stellium { (64usize, 64usize) } else { (256, 160) })
            };
            let (fw, fh) = tile_size.map(|(tw, th)| (
                width.min((tw + 2 * halo).div_ceil(16) * 16),
                height.min((th + 2 * halo).div_ceil(4) * 4),
            )).unwrap_or((width, height));
            let feature = if let TextureModel::Span(s, _) = &model {
                let down = s.down as usize;
                let rows = tile_size.map_or(height, |(_, h)| h + 2 * halo);
                (width / down + 2) * (rows / down + 2) * 6 * channels * 2
            } else { (fw + 2) * (fh + 2) * channels * 2 };
            // One packed (x, y) per group, after the native 10-bit input.
            let capacity = width * height / groups::PIXELS;
            let group_capacity = if (fit || std::env::var_os("STSR_COMPACT_GROUPS").is_some())
                && native420 && nvidia && matrix && !export
                && channels == 64 && matches!(model, TextureModel::Compact(_))
                && width.is_multiple_of(16) && height.is_multiple_of(12)
                && width <= u16::MAX as usize && height <= u16::MAX as usize
                && capacity <= info.limits.max_compute_work_group_count[0] as usize
            {
                capacity
            } else {
                0
            };
            let input = width * height * if native420 { 3 } else { 6 } + 4 * group_capacity;
            let output = width * height * if matches!(model, TextureModel::Span(_, true)) { 24 } else { 12 };
            for size in [
                (if anime { width * height * 128 } else { feature }) as u64,
                weight_size as u64,
                (if matches!(model, TextureModel::Span(..)) { 4 } else if stellium { (fw + 2) * (fh + 2) * 416 * 2 } else { feature }) as u64,
                param_size as u64,
                input as u64,
                output as u64,
                input as u64,
                output as u64,
            ] {
                ensure!(
                    size <= info.limits.max_storage_buffer_range as u64,
                    "Sparse texture buffers exceed the device storage limit"
                );
                if export && matches!(gpu.buffers.len(), 5 | 7) {
                    gpu.allocate(&mem, size, false, vk::MemoryPropertyFlags::DEVICE_LOCAL, true)?;
                } else if nvidia && matches!(gpu.buffers.len(), 4 | 6) {
                    gpu.allocate(&mem, size, true, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?;
                } else {
                    gpu.buffer(&mem, size)?;
                }
            }
            let mut span = None;
            match model {
                TextureModel::Span(s, planar) => {
                    ensure!(s.weights.iter().all(|v| v.is_finite()), "Weights exceed FP16 range");
                    gpu.upload(1, bytemuck::cast_slice(&s.weights));
                    gpu.upload(3, bytemuck::cast_slice(&s.biases));
                    span = Some((s, planar));
                }
                TextureModel::Compact(weights) => {
                    let packed: Vec<_> = weights.w.iter().copied().map(half::f16::from_f32).collect();
                    ensure!(packed.iter().all(|x| x.is_finite()), "Weights exceed FP16 range");
                    gpu.upload(1, bytemuck::cast_slice(&packed));
                    gpu.upload(3, bytemuck::cast_slice(&weights.p));
                }
                TextureModel::Anime4K(data) => gpu.upload(1, data),
                TextureModel::Stellium(data) => {
                    if matrix {
                        gpu.upload(1, &stellium::matrix_weights(&data[..weight_size]));
                    } else {
                        gpu.upload(1, &data[..weight_size]);
                    }
                    gpu.upload(3, &data[weight_size..]);
                }
            }
            let mut io = vec![[4, 5], [4, 5], [6, 7], [6, 7]];
            if export {
                io.extend([[7, 5], [5, 7]]);
            }
            let sets = gpu.setup_io_push(family, &io, 2, 80)?;
            let rows = if let Some((s, _)) = &span {
                gpu.pipeline(shader!("SPAN_INPUT"), false)?;
                gpu.pipeline(if s.channels == 48 { shader!("SPAN_48") } else { shader!("SPAN_64") }, true)?;
                gpu.pipeline(shader!("SPAN_OUTPUT"), false)?;
                1
            } else if stellium && !matrix {
                for code in [shader!("TEX_CLEAR96"), shader!("TEX_HEAD96"), shader!("TEX_CLEAR320"),
                             shader!("STELL_VECTOR"), shader!("TEX_TAIL16")] {
                    gpu.pipeline(code, false)?;
                }
                4
            } else if stellium {
                for (i, code) in [shader!("TEX_CLEAR96"), shader!("TEX_HEAD96"), shader!("TEX_CLEAR320"),
                    shader!("STELL_96_96"), shader!("STELL_96_320"), shader!("STELL_320_320"),
                    shader!("STELL_320_96"), shader!("STELL_96_16"), shader!("TEX_TAIL16")].into_iter().enumerate() {
                    gpu.pipeline(code, (3..=7).contains(&i))?;
                }
                4
            } else if anime {
                for code in [shader!("A4K_INPUT"), shader!("A4K_FIRST"), shader!("A4K_BODY"),
                             shader!("A4K_RESTORE"), shader!("A4K_OUTPUT")] {
                    gpu.pipeline(code, false)?;
                }
                4
            } else if !matrix {
                let shaders = if channels == 32 {
                    [shader!("TEX_CLEAR32"), shader!("TEX_HEAD32"), shader!("CONV16"), shader!("TEX_TAIL32")]
                } else {
                    [shader!("TEX_CLEAR64"), shader!("TEX_HEAD64"), shader!("CONV16"), shader!("TEX_TAIL64")]
                };
                for code in shaders { gpu.pipeline(code, false)?; }
                1
            } else if channels == 32 {
                gpu.pipeline(shader!("TEX_CLEAR32"), false)?;
                gpu.pipeline(shader!("TEX_HEAD32"), false)?;
                if nvidia {
                    gpu.pipeline(shader!("STREAM_MATRIX32"), true)?;
                    gpu.pipeline(shader!("STREAM_LAST32"), true)?;
                } else {
                    gpu.pipeline(shader!("STREAM_VERTICAL32"), true)?;
                    gpu.pipeline(shader!("LAST16"), true)?;
                }
                gpu.pipeline(shader!("TEX_TAIL32"), false)?;
                if nvidia { 4 } else { 2 }
            } else {
                gpu.pipeline(shader!("TEX_CLEAR64"), false)?;
                gpu.pipeline(shader!("TEX_HEAD64"), false)?;
                let vertical = nvidia && height.is_multiple_of(12);
                if vertical {
                    gpu.pipeline(shader!("STREAM_VERTICAL64"), true)?;
                    gpu.pipeline(shader!("STREAM_LAST64"), true)?;
                } else if nvidia {
                    gpu.pipeline(shader!("STREAM_MATRIX64"), true)?;
                    gpu.pipeline(shader!("STREAM_LAST64"), true)?;
                } else {
                    gpu.pipeline(shader!("WIDE16"), true)?;
                }
                gpu.pipeline(shader!("TEX_TAIL64"), false)?;
                if vertical { 6 } else if nvidia { 4 } else { 1 }
            };
            let tail = *gpu.pipelines.last().unwrap();
            let commands = [gpu.cmd, gpu.more[0]];
            let mk = || {
                gpu.dev.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            };
            let fences = [mk()?, mk()?];
            eprintln!(
                "Sparse texture engine: {} FP16/32 channels={channels} rows={rows}, {}×{} → {}×{}, {halo}px halo",
                if anime { "Anime4K Mode A Vulkan" } else if matrix { "KHR matrix" } else { "Vulkan vector" },
                width,
                height,
                width * 2,
                height * 2,
            );
            Ok(Self {
                gpu,
                width,
                height,
                span,
                last,
                tail,
                native: native as u32,
                rows,
                channels: channels as u32,
                clip,
                native420,
                group_capacity,
                matrix,
                tile_size,
                halo: halo as i64,
                cmds: commands,
                fences,
                sets,
                pending: [false; 2],
                full_frame: [None; 2],
                submitted_rects: 0,
                submitted_pixels: 0,
                matrix_pixels: 0,
                uploaded_bytes: 0,
                submitted_patches: 0,
            })
        }
    }

    #[cfg(windows)]
    pub(crate) fn encode(path: &std::path::Path, opt: &crate::Args, src: &crate::video::Source) -> Result<u64> {
        ensure!(opt.half() && opt.scale.unwrap_or(2) == 2, "Native textures need mixed precision 2x");
        let data = std::fs::read(path)?;
        let native = crate::ext(path) != "span";
        let kernel = if native {
            ensure!(src.left_420p10, "Vulkan packs require left 420p10 BT.709");
            TextureModel::shader(path, &data)?
        } else {
            TextureModel::Span(Span::parse(&data)?, false)
        };
        Self::encode_kernel(kernel, native, opt, src)
    }

    #[cfg(windows)]
    pub(crate) fn encode_compact(weights: &Weights, opt: &crate::Args, src: &crate::video::Source) -> Result<u64> {
        Self::encode_kernel(TextureModel::Compact(weights), src.left_420p10, opt, src)
    }

    #[cfg(windows)]
    fn encode_kernel(kernel: TextureModel<'_>, native: bool, opt: &crate::Args, src: &crate::video::Source) -> Result<u64> {
        let (w, h) = (src.w, src.h);
        let mut net = Self::open(kernel, w, h, opt.adapter, native, true, false)?;
        let mut encoder = net.gpu.vulkan_encoder(net.gpu.ph, src, opt, [5,7], [w as u32*2,h as u32*2])?;
        if let Some(threshold) = opt.stsr_tiles {
            let block = opt.stsr_block as usize;
            ensure!((16..=128).contains(&block) && block.is_multiple_of(16), "Invalid STSR block");
            let mem = unsafe { net.gpu.instance.get_physical_device_memory_properties(net.gpu.ph) };
            let bytes = (w.div_ceil(block) * h.div_ceil(block) * 16) as u64;
            net.gpu.host_buffer(&mem, bytes)?;
            for &set in &net.sets[4..6] {
                net.gpu.bind_slice(set, 0, 8, 0, bytes);
            }
            net.gpu.pipeline(shader!("RESIDENT"), false)?;
            net.gpu.pipeline(shader!("WARP"), false)?;
            return crate::stsr::resident::run(opt, src, native, threshold, &mut net, &mut encoder);
        }
        let mut decoder = if native {
            crate::video::Decoder::start_420(opt,src)?
        } else {
            crate::video::Decoder::start(opt,src,None,1)?
        };
        let area = [Rect { x: 0, y: 0, w: w as u32, h: h as u32 }];
        let mut count = 0;
        while count < opt.frames.unwrap_or(u64::MAX) {
            let Some(yuv) = decoder.read_yuv()? else { break };
            let slot = count as usize % 2;
            net.upload(slot,yuv,&area)?;
            net.submit(slot,&area,net.last)?;
            net.wait(slot)?;
            encoder.send(slot as i32)?;
            count += 1;
        }
        encoder.send(-1)?;
        Ok(count)
    }

    // Both external surfaces are idle here: send() synchronizes the CUDA copy.
    #[cfg(windows)]
    pub(crate) fn reconstruct(&mut self, slot: usize, motion: &[[i32; 4]], block: u32,
                              warp: Option<[f32; 11]>) -> Result<()> {
        let (w,h) = (self.width as u32,self.height as u32);
        let dims = [w,h,block,w.div_ceil(block)];
        let params = if let Some(ref affine) = warp {
            bytemuck::cast_slice(affine)
        } else {
            self.gpu.upload(8,bytemuck::cast_slice(motion));
            bytemuck::cast_slice(&dims)
        };
        let gpu = &self.gpu;
        let cmd = self.cmds[slot];
        let d = &gpu.dev;
        unsafe {
            d.reset_command_buffer(cmd,vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd,&vk::CommandBufferBeginInfo::default())?;
            for i in [5,7] { gpu.external_barrier(cmd,&gpu.buffers[i],gpu.family,false); }
            let pipeline = gpu.pipelines.len() - 2 + usize::from(warp.is_some());
            d.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,gpu.pipelines[pipeline]);
            d.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,gpu.layout,0,
                &[self.sets[4+slot]],&[]);
            d.cmd_push_constants(cmd,gpu.layout,vk::ShaderStageFlags::COMPUTE,0,params);
            d.cmd_dispatch(cmd,w.div_ceil(8),h.div_ceil(8),1);
            for i in [5,7] { gpu.external_barrier(cmd,&gpu.buffers[i],gpu.family,true); }
            d.end_command_buffer(cmd)?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            d.reset_fences(&[self.fences[slot]])?;
            d.queue_submit(gpu.queue,&[submit],self.fences[slot])?;
            self.pending[slot] = true;
        }
        self.wait(slot)
    }

    pub fn is_pending(&self, slot: usize) -> bool {
        self.pending[slot]
    }

    /// Upload one planar 444p16 or left-sited 420p10 frame to a free slot.
    pub fn upload(&mut self, slot: usize, yuv: &[u16], rects: &[Rect]) -> Result<()> {
        ensure!(!self.pending[slot], "Texture slot still in flight");
        ensure!(
            (std::mem::size_of_val(yuv) + self.group_capacity * 4) as u64
                == self.gpu.buffers[4 + slot * 2].size,
            "Texture input shape mismatch"
        );
        let slot = 4 + slot * 2;
        if self.group_capacity > 0 {
            // Group alignment can read outside the halo of an individual patch.
            // The size check above reserves the remaining bytes for its index.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(self.gpu.buffers[slot].mapped.cast::<u16>(), yuv.len())
            };
            dst.copy_from_slice(yuv);
            self.uploaded_bytes += std::mem::size_of_val(yuv) as u64;
            return Ok(());
        }
        let area: u64 = rects.iter().map(|r| r.w as u64 * r.h as u64).sum();
        if !self.native420 || (!self.matrix && self.tile_size.is_some()) || area >= (self.width * self.height / 2) as u64 {
            self.gpu.upload(slot, bytemuck::cast_slice(yuv));
            self.uploaded_bytes += std::mem::size_of_val(yuv) as u64;
            return Ok(());
        }
        // Copy only the aligned patches, including the neighbours read by
        // left-sited chroma interpolation. No shader reads the rest of the slot.
        let (w, h) = (self.width, self.height);
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.gpu.buffers[slot].mapped.cast::<u16>(), yuv.len())
        };
        for &r in rects {
            let p = self.patch(r)?;
            self.uploaded_bytes += upload_patch_420(dst, yuv, p, w, h);
        }
        Ok(())
    }

    /// Wait for a submitted job and reset its fence. The output buffer stays
    /// mapped until the slot is submitted again.
    pub fn wait(&mut self, slot: usize) -> Result<()> {
        if !self.pending[slot] {
            return Ok(());
        }
        unsafe {
            self.gpu
                .dev
                .wait_for_fences(&[self.fences[slot]], true, u64::MAX)?;
        }
        self.pending[slot] = false;
        Ok(())
    }

    pub fn output(&self, slot: usize) -> &[u8] {
        assert!(!self.pending[slot], "Texture output still in flight");
        let b = &self.gpu.buffers[5 + slot * 2];
        unsafe { std::slice::from_raw_parts(b.mapped.cast::<u8>(), b.size as usize) }
    }

    fn patch(&self, r: Rect) -> Result<Patch> {
        let (w, h) = (self.width as u32, self.height as u32);
        ensure!(
            r.w > 0 && r.h > 0 && r.x < w && r.y < h && r.x + r.w <= w && r.y + r.h <= h,
            "Invalid texture rectangle"
        );
        // Two output pixels per P010 word: all source rectangles must start
        // and end on even input columns.
        ensure!(
            r.x % 2 == 0 && r.w % 2 == 0,
            "Texture rectangle must be even-column aligned"
        );
        if let Some((s, _)) = &self.span {
            ensure!(r.y.is_multiple_of(s.down) && r.h.is_multiple_of(s.down), "Invalid SPAN unshuffle alignment");
            let (pw, ph) = s.geometry.dims(&r, w, h);
            let in_x = r.x.saturating_sub(s.geometry.halo).min(w - pw);
            let in_y = r.y.saturating_sub(s.geometry.halo);
            return Ok(Patch { pw, ph, in_x, in_y, valid_off_x: r.x - in_x, valid_off_y: r.y - in_y });
        }
        let halo = self.halo;
        let px0 = (r.x as i64 - halo).max(0) as u32;
        let py0 = (r.y as i64 - halo).max(0) as u32;
        let px1 = (r.x as i64 + r.w as i64 + halo).min(w as i64) as u32;
        let py1 = (r.y as i64 + r.h as i64 + halo).min(h as i64) as u32;
        let raw_w = px1 - px0;
        // Six-row body and four-row last layer need a common multiple.
        let rows = if self.rows == 6 { 12 } else { self.rows };
        let ph = (py1 - py0).div_ceil(rows) * rows;
        let pw = raw_w.div_ceil(16) * 16;
        ensure!(
            (pw as usize) <= self.width && ph as usize <= self.height,
            "Patch exceeds allocated feature buffers"
        );
        // Keep the aligned halo inside the image. Extra texels outside a
        // frame would propagate biases through every convolution at its edge.
        let px0 = px0.min(w - pw);
        let py0 = py0.min(h - ph);
        Ok(Patch {
            pw,
            ph,
            in_x: px0,
            in_y: py0,
            valid_off_x: r.x - px0,
            valid_off_y: r.y - py0,
        })
    }

    fn params(&self, p: Patch, r: Rect, layer: u32, last: u32) -> [u32; 20] {
        [
            p.pw,
            p.ph,
            self.channels,
            layer,
            last,
            self.native,
            2,
            self.clip as u32 | ((self.native420 as u32) << 1),
            p.in_x,
            p.in_y,
            self.width as u32,
            (self.width * self.height) as u32,
            r.x * 2,
            r.y * 2,
            self.width as u32 * 2,
            self.height as u32 * 2,
            p.valid_off_x,
            p.valid_off_y,
            r.w,
            r.h,
        ]
    }

    /// Record and submit all patches for one frame into the given slot.
    /// `rects` are disjoint valid rectangles in full-frame input coordinates.
    pub fn submit(&mut self, slot: usize, rects: &[Rect], last: u32) -> Result<()> {
        ensure!(!self.pending[slot], "Texture slot still in flight");
        if rects.is_empty() {
            return Ok(());
        }
        if let Some((tw, th)) = self.tile_size {
            if self.matrix && rects.iter().all(|r| r.w as usize <= tw && r.h as usize <= th) {
                return self.submit_batch(slot, rects, last);
            }
            let mut tiles = Vec::new();
            for r in rects {
                self.patch(*r)?;
                for y in (0..r.h).step_by(th) {
                    for x in (0..r.w).step_by(tw) {
                        let tile = Rect { x: r.x+x, y: r.y+y, w: (r.w-x).min(tw as u32), h: (r.h-y).min(th as u32) };
                        if self.matrix {
                            tiles.push(tile);
                        } else {
                            self.wait(slot)?;
                            self.submit_batch(slot, &[tile], last)?;
                        }
                    }
                }
            }
            if self.matrix {
                return self.submit_batch(slot, &tiles, last);
            }
            return Ok(());
        }
        self.submit_batch(slot, rects, last)
    }

    fn submit_batch(&mut self, slot: usize, rects: &[Rect], last: u32) -> Result<()> {
        let mut max_patches = rects
            .iter()
            .map(|&r| self.patch(r))
            .collect::<Result<Vec<_>>>()?;
        // For dense Compact jobs only the mapped input changes. Keep the recorded
        // dispatches per slot, separate from commands reset by the next patch.
        let full = self.matrix && self.channels == 64 && self.span.is_none() && !self.gpu.export
            && last == self.last && rects.len() == 1
            && rects[0].w as usize == self.width && rects[0].h as usize == self.height;
        if full && let Some((cmd, work)) = self.full_frame[slot] {
            self.matrix_pixels += work;
            self.submitted_pixels += (self.width * self.height) as u64;
            return self.enqueue(slot, cmd, 1, 1);
        }
        let nrects = rects.len();
        let frame = [Rect { x: 0, y: 0, w: self.width as u32, h: self.height as u32 }];
        let mut counts = Vec::new();
        let rects = if self.group_capacity > 0 && nrects > 1 && last == self.last {
            let origins = unsafe {
                let input = self.width * self.height * 3;
                let start = self.gpu.buffers[4 + slot * 2].mapped.add(input);
                std::slice::from_raw_parts_mut(start.cast::<u32>(), self.group_capacity)
            };
            counts = groups::pack(self.width, self.height, rects,
                (last + u32::from(self.native == 4)) as usize, origins);
            self.uploaded_bytes += 4 * u64::from(*counts.last().unwrap());
            max_patches.clear();
            max_patches.push(self.patch(frame[0])?);
            &frame[..]
        } else {
            rects
        };
        let before = self.matrix_pixels;
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        unsafe {
            let d = &self.gpu.dev;
            let cmd = if full {
                d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.gpu.commands).command_buffer_count(1))?[0]
            } else {
                d.reset_command_buffer(self.cmds[slot], vk::CommandBufferResetFlags::empty())?;
                self.cmds[slot]
            };
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let barrier = |from: S, to: S, src: A, dst: A| {
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst);
                d.cmd_pipeline_barrier(
                    cmd,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            };
            barrier(
                S::HOST,
                S::COMPUTE_SHADER,
                A::HOST_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
            );
            #[cfg(windows)]
            if self.gpu.export {
                self.gpu.external_barrier(cmd, &self.gpu.buffers[5 + slot*2], self.gpu.family, false);
            }
            let clear = self.gpu.pipelines[0];
            let head = self.gpu.pipelines[1];
            let body = self.gpu.pipelines[2];
            let tail = self.tail;
            for (r, p) in rects.iter().zip(max_patches) {
                self.submitted_pixels += counts.last().map_or(p.pw as u64 * p.ph as u64,
                    |&n| n as u64 * groups::PIXELS as u64);
                if let Some((s, planar)) = &self.span {
                    let dispatch = |index: usize, info: &[u32; 20], dx: u32, dy: u32| {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.pipelines[index]);
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE,
                            self.gpu.layout, 0, &[self.sets[slot * 2]], &[]);
                        d.cmd_push_constants(cmd, self.gpu.layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(info));
                        d.cmd_dispatch(cmd, dx, dy, 1);
                        barrier(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE,
                            A::SHADER_READ | A::SHADER_WRITE);
                    };
                    let (pw, ph) = (p.pw / s.down, p.ph / s.down);
                    let mut info = [pw, ph, s.down, self.width as u32, self.height as u32,
                        p.in_x, p.in_y, r.x, r.y, r.w, r.h, s.channels, 0, 0, 0, 0, 0, 0, 0, 0];
                    dispatch(0, &info, (pw + 2).div_ceil(16), (ph + 2).div_ceil(8));
                    for step in &s.steps {
                        info[12..].copy_from_slice(step);
                        dispatch(1, &info, pw / 16, ph);
                    }
                    info[12] = *planar as u32;
                    dispatch(2, &info, r.w.div_ceil(16), r.h.div_ceil(4));
                    continue;
                }
                if self.channels == 320 {
                    self.matrix_pixels += self.record_stellium(slot, p, *r);
                    continue;
                }
                if self.channels == 8 {
                    // Mode A retains all intermediate CNN outputs for both
                    // residual heads. The final pass only emits valid pixels.
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE,
                        self.gpu.layout, 0, &[self.sets[slot * 2]], &[]);
                    for layer in 0..=17 {
                        let stage = match layer { 0 => 0, 1 | 10 => 1, 9 => 3, 17 => 4, _ => 2 };
                        let (w, h) = if layer == 17 { (r.w, r.h) } else { (p.pw, p.ph) };
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.pipelines[stage]);
                        d.cmd_push_constants(cmd, self.gpu.layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&self.params(p, *r, layer, 17)));
                        d.cmd_dispatch(cmd, w.div_ceil(16), h.div_ceil(8), 1);
                        barrier(S::COMPUTE_SHADER, S::COMPUTE_SHADER,
                            A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE);
                    }
                    continue;
                }
                // A patch only writes feature interiors. Clear the ring of
                // both ping-pong buffers once for this patch's stride; all
                // layers preserve the ring, so per-layer clears are wasted.
                let border = 2 * (p.pw + 2 + p.ph) * self.channels;
                for parity in 0..2 {
                    let set = self.sets[slot * 2 + parity];
                    let info = self.params(p, *r, 0, last);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, clear);
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.gpu.layout,
                        0,
                        &[set],
                        &[],
                    );
                    d.cmd_push_constants(
                        cmd,
                        self.gpu.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&info),
                    );
                    d.cmd_dispatch(cmd, border.div_ceil(64), 1, 1);
                    barrier(
                        S::COMPUTE_SHADER,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        A::SHADER_READ | A::SHADER_WRITE,
                    );
                }
                for layer in 0..=last + 1 {
                    let set = self.sets[slot * 2 + (layer as usize & 1)];
                    let mut info = self.params(p, *r, layer, last);
                    let (pipeline, mut dx, mut dy, dz) = if layer == 0 {
                        (head, p.pw / 16, p.ph, 1)
                    } else if layer > last {
                        (tail, r.w.div_ceil(16), r.h.div_ceil(4), 1)
                    } else if !self.matrix {
                        (body, p.pw.div_ceil(32), p.ph, self.channels / 32)
                    } else if self.rows == 1 {
                        (body, p.pw / 16, p.ph, 1)
                    } else if layer == last {
                        let groups = if self.native == 2 { 1 } else { 3 };
                        (self.gpu.pipelines[3], p.pw / 16, p.ph / self.rows.min(4), groups)
                    } else {
                        (body, p.pw / 16, p.ph / self.rows, self.channels / 32)
                    };
                    if !counts.is_empty() {
                        let remaining = (last + u32::from(self.native == 4)).saturating_sub(layer);
                        dx = counts[remaining as usize];
                        dy = if layer == 0 { 12 } else if layer >= last { 3 } else { 2 };
                        info[6] = 0; // Read workgroup origins after the input frame.
                        if (1..=last).contains(&layer) {
                            info[5] = 1;
                            self.matrix_pixels += dx as u64 * groups::PIXELS as u64;
                        }
                    } else if (1..=last).contains(&layer) && self.rows > 1 {
                        let remaining = last - layer + u32::from(self.native == 4);
                        let rows = if layer == last { self.rows.min(4) } else { self.rows };
                        let (x, gx) = active_axis(p.valid_off_x, r.w, p.pw, remaining, 16);
                        let (y, gy) = active_axis(p.valid_off_y, r.h, p.ph, remaining, rows);
                        info[5] = 0;
                        info[6] = y * (p.pw + 2) + x;
                        dx = gx;
                        dy = gy;
                        self.matrix_pixels += (gx * gy * 16 * rows) as u64;
                    }
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.gpu.layout,
                        0,
                        &[set],
                        &[],
                    );
                    d.cmd_push_constants(
                        cmd,
                        self.gpu.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&info),
                    );
                    d.cmd_dispatch(cmd, dx, dy, dz);
                    barrier(
                        S::COMPUTE_SHADER,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        A::SHADER_READ | A::SHADER_WRITE,
                    );
                }
            }
            if self.gpu.export {
                #[cfg(windows)]
                self.gpu.external_barrier(cmd, &self.gpu.buffers[5 + slot*2], self.gpu.family, true);
            } else {
                barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
            }
            d.end_command_buffer(cmd)?;
            if full {
                self.full_frame[slot] = Some((cmd, self.matrix_pixels - before));
            }
            self.enqueue(slot, cmd, nrects, rects.len())
        }
    }

    fn enqueue(&mut self, slot: usize, cmd: vk::CommandBuffer, count: usize, patches: usize) -> Result<()> {
        unsafe {
            let d = &self.gpu.dev;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            d.reset_fences(&[self.fences[slot]])?;
            d.queue_submit(self.gpu.queue, &[submit], self.fences[slot])?;
            self.pending[slot] = true;
            self.submitted_rects += count as u64;
            self.submitted_patches += patches as u64;
        }
        Ok(())
    }
}

// Each remaining 3x3 convolution needs exactly one more input on each side.
// Align the extent, not the origin. All layers retain the original memory pitch.
fn active_axis(offset: u32, valid: u32, size: u32, remaining: u32, group: u32) -> (u32, u32) {
    let first = offset.saturating_sub(remaining);
    let end = (offset + valid + remaining).min(size);
    let groups = (end - first).div_ceil(group);
    (first.min(size - groups * group), groups)
}

fn upload_patch_420(dst: &mut [u16], src: &[u16], p: Patch, w: usize, h: usize) -> u64 {
    let (x, y) = (p.in_x as usize, p.in_y as usize);
    let (end_x, end_y) = (x + p.pw as usize, y + p.ph as usize);
    let mut bytes = 0;
    for (offset, scale) in [(0, 1), (w * h, 2), (w * h + w * h / 4, 2)] {
        let stride = w / scale;
        let pad = scale - 1;
        let left = (x / scale) & !31;
        let right = (end_x.div_ceil(scale) + pad).next_multiple_of(32).min(stride);
        let top = (y / scale).saturating_sub(pad);
        let bottom = (end_y.div_ceil(scale) + pad).min(h / scale);
        for row in top..bottom {
            let i = offset + row * stride;
            dst[i+left..i+right].copy_from_slice(&src[i+left..i+right]);
        }
        bytes += ((right - left) * (bottom - top) * 2) as u64;
    }
    bytes
}

#[test]
fn cropped_dispatch_covers_every_required_pixel_and_stays_inside_patch() {
    for (size, group) in [(80u32, 16), (72, 6), (72, 4)] {
        for left in 0..=size-32 {
            for remaining in 0..=19 {
                let (start, count) = active_axis(left, 32, size, remaining, group);
                assert!(start <= left.saturating_sub(remaining));
                assert!(start + count * group >= (left + 32 + remaining).min(size));
                assert!(start + count * group <= size);
            }
        }
    }
    assert_eq!(active_axis(19, 32, 80, 0, 16), (19, 2));
}

#[test]
fn patch_upload_includes_chroma_neighbours_at_odd_origins_and_edges() {
    let (w, h) = (160, 48);
    let src = vec![1023; w * h * 3 / 2];
    for (x, y) in [(0, 0), (61, 15), (144, 36)] {
        let mut dst = vec![0; src.len()];
        let patch = Patch { pw: 16, ph: 12, in_x: x, in_y: y, valid_off_x: 0, valid_off_y: 0 };
        let bytes = upload_patch_420(&mut dst, &src, patch, w, h);
        assert!(bytes < (src.len() * 2) as u64);
        for row in y as usize..y as usize + 12 {
            for col in x as usize..x as usize + 16 {
                assert_eq!(dst[row * w + col], 1023);
                for off in [w*h, w*h*5/4] {
                    for cy in [(row / 2).saturating_sub(1), row / 2, (row / 2 + 1).min(h/2-1)] {
                        for cx in [col / 2, (col / 2 + 1).min(w/2-1)] {
                            assert_eq!(dst[off + cy*w/2 + cx], 1023);
                        }
                    }
                }
            }
        }
    }
}

impl Engine for TextureEngine {
    fn upload(&mut self, slot: usize, yuv: &[u16], rects: &[Rect]) -> Result<()> {
        self.upload(slot, yuv, rects)
    }
    fn submit(&mut self, slot: usize, rects: &[Rect]) -> Result<()> {
        self.submit(slot, rects, self.last)
    }
    fn wait(&mut self, slot: usize) -> Result<()> { self.wait(slot) }
    fn output(&self, slot: usize) -> &[u8] { self.output(slot) }
    fn is_pending(&self, slot: usize) -> bool { self.is_pending(slot) }
    fn submitted_rects(&self) -> u64 { self.submitted_rects }
    fn uploaded_bytes(&self) -> u64 { self.uploaded_bytes }
    fn matrix_pixels(&self) -> u64 { self.matrix_pixels }
    fn submitted_pixels(&self) -> u64 { self.submitted_pixels }
}

impl Drop for TextureEngine {
    fn drop(&mut self) {
        unsafe {
            for &f in &self.fences {
                let _ = self.gpu.dev.device_wait_idle();
                self.gpu.dev.destroy_fence(f, None);
            }
        }
    }
}
