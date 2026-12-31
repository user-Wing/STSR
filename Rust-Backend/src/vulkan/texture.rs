//! Batched sparse Real-ESRGAN Compact 64-channel engine (2×, FP16 matrix,
//! YUV444P16 → P01010). Every patch is the same full model with a 19-pixel
//! receptive halo (19 input pixels for native-4→2 bicubic tail, 18 for
//! native-2→2 direct pixel shuffle); only requested rectangles are written.
use super::*;
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy)]
struct Patch {
    pw: u32,
    ph: u32,
    in_x: u32,
    in_y: u32,
    valid_off_x: u32,
    valid_off_y: u32,
}

pub struct TextureEngine {
    pub gpu: Compute,
    pub width: usize,
    pub height: usize,
    native: u32,
    halo: i64,
    cmds: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    sets: Vec<vk::DescriptorSet>,
    pending: [bool; 2],
    pub submitted_rects: u64,
    pub submitted_patches: u64,
}

impl TextureEngine {
    pub fn new(
        weights: &Weights,
        width: usize,
        height: usize,
        adapter: usize,
    ) -> Result<Self> {
        ensure!(
            weights.channels == 64
                && matches!(weights.native, 2 | 4)
                && weights.layers >= 2
                && weights.scale == 2,
            "Sparse texture path expects the 64-channel RealESR AnimeVideoV3 2× pack"
        );
        let (mut gpu, ph, family, matrix) =
            Compute::device(adapter, true, 10, true, false)?;
        unsafe {
            if !matrix {
                anyhow::bail!("Sparse texture path requires KHR cooperative-matrix FP16");
            }
            let info = gpu.instance.get_physical_device_properties(ph);
            ensure!(
                info.vendor_id != 0x10de,
                "Sparse texture path currently targets the 780M/WIDE64 matrix layout"
            );
            let mem = gpu.instance.get_physical_device_memory_properties(ph);
            let feature = (width + 2) * (height + 2) * 64 * 2;
            let input = width * height * 6;
            let output = width * height * 12;
            for size in [
                feature as u64,
                weights.w.len() as u64 * 2,
                feature as u64,
                weights.p.len() as u64 * 4,
                input as u64,
                output as u64,
                input as u64,
                output as u64,
            ] {
                ensure!(
                    size <= info.limits.max_storage_buffer_range as u64,
                    "Sparse texture buffers exceed the device storage limit"
                );
                gpu.buffer(&mem, size)?;
            }
            let packed: Vec<_> = weights.w.iter().copied().map(half::f16::from_f32).collect();
            ensure!(packed.iter().all(|x| x.is_finite()), "Weights exceed FP16 range");
            gpu.upload(1, bytemuck::cast_slice(&packed));
            gpu.upload(3, bytemuck::cast_slice(&weights.p));
            let sets = gpu.setup_io_push(
                family,
                &[[4, 5], [4, 5], [6, 7], [6, 7]],
                2,
                80,
            )?;
            gpu.pipeline(shader!("TEX_CLEAR64"), false)?;
            gpu.pipeline(shader!("TEX_HEAD64"), false)?;
            gpu.pipeline(shader!("WIDE16"), true)?;
            gpu.pipeline(shader!("TEX_TAIL64"), false)?;
            let commands = [gpu.cmd, gpu.more[0]];
            let mk = || {
                gpu.dev.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            };
            let fences = [mk()?, mk()?];
            eprintln!(
                "Sparse texture engine: AMD WIDE64 FP16/32, {}×{} → {}×{}, {}px halo, full model {} layers",
                width,
                height,
                width * 2,
                height * 2,
                if weights.native == 2 { 18 } else { 19 },
                weights.layers
            );
            Ok(Self {
                gpu,
                width,
                height,
                native: weights.native as u32,
                halo: if weights.native == 2 { 18 } else { 19 },
                cmds: commands,
                fences,
                sets,
                pending: [false; 2],
                submitted_rects: 0,
                submitted_patches: 0,
            })
        }
    }

    pub fn is_pending(&self, slot: usize) -> bool {
        self.pending[slot]
    }

    /// Upload a complete YUV444P16 frame to a free input slot.
    pub fn upload(&mut self, slot: usize, yuv: &[u16]) -> Result<()> {
        ensure!(!self.pending[slot], "Texture slot still in flight");
        ensure!(
            yuv.len() == self.width * self.height * 3,
            "Texture input shape mismatch"
        );
        self.gpu.upload(4 + slot * 2, bytemuck::cast_slice(yuv));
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
        let halo = self.halo;
        let px0 = (r.x as i64 - halo).max(0) as u32;
        let py0 = (r.y as i64 - halo).max(0) as u32;
        let px1 = (r.x as i64 + r.w as i64 + halo).min(w as i64) as u32;
        let py1 = (r.y as i64 + r.h as i64 + halo).min(h as i64) as u32;
        let raw_w = px1 - px0;
        let ph = py1 - py0;
        let pw = raw_w.div_ceil(16) * 16;
        ensure!(
            (pw as usize) <= self.width && ph as usize <= self.height,
            "Patch exceeds allocated feature buffers"
        );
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
            64,
            layer,
            last,
            self.native,
            2,
            1,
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
        let max_patches = rects
            .iter()
            .map(|&r| self.patch(r))
            .collect::<Result<Vec<_>>>()?;
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        unsafe {
            let d = &self.gpu.dev;
            let cmd = self.cmds[slot];
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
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
            let clear = self.gpu.pipelines[0];
            let head = self.gpu.pipelines[1];
            let body = self.gpu.pipelines[2];
            let tail = self.gpu.pipelines[3];
            for (r, p) in rects.iter().zip(max_patches) {
                // A patch only writes feature interiors. Clear the ring of
                // both ping-pong buffers once for this patch's stride; all
                // layers preserve the ring, so per-layer clears are wasted.
                let border = 2 * (p.pw + 2) * 64 + 2 * p.ph * 64;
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
                    let info = self.params(p, *r, layer, last);
                    let (pipeline, dx, dy) = if layer == 0 {
                        (head, p.pw / 16, p.ph)
                    } else if layer <= last {
                        (body, p.pw / 16, p.ph)
                    } else {
                        (tail, r.w.div_ceil(16), r.h.div_ceil(4))
                    };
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
                    d.cmd_dispatch(cmd, dx, dy, 1);
                    barrier(
                        S::COMPUTE_SHADER,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        A::SHADER_READ | A::SHADER_WRITE,
                    );
                }
            }
            barrier(
                S::COMPUTE_SHADER,
                S::HOST,
                A::SHADER_WRITE,
                A::HOST_READ,
            );
            d.end_command_buffer(cmd)?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            d.reset_fences(&[self.fences[slot]])?;
            d.queue_submit(self.gpu.queue, &[submit], self.fences[slot])?;
            self.pending[slot] = true;
            self.submitted_rects += rects.len() as u64;
            self.submitted_patches += rects.len() as u64;
        }
        Ok(())
    }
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
