//! GPU-resident assembly of planar float output. Only the status word is read back.
use super::*;
use crate::{Args, nvenc::Encoder, video::Source};
use vk::{AccessFlags as A, MemoryPropertyFlags as M, PipelineStageFlags as S};

pub(crate) struct Direct {
    encoder: Encoder,
    sets: [vk::DescriptorSet; 2],
    cmd: vk::CommandBuffer,
    pipeline: vk::Pipeline,
    image: usize,
    status: usize,
    size: [u32; 2],
    frames: u32,
    slot: usize,
}

impl Direct {
    pub fn new(
        gpu: &mut Compute,
        opt: &Args,
        src: &Source,
        scale: usize,
        frames: usize,
    ) -> Result<Self> {
        let (w, h) = (src.w * scale, src.h * scale);
        ensure!(
            w.is_multiple_of(2) && h.is_multiple_of(2),
            "P010 requires even dimensions"
        );
        let size = [w as u32, h as u32];
        let image = gpu.buffers.len();
        let status = image + 1;
        let slots = [image + 2, image + 3];
        let pixels = w as u64 * h as u64;
        let bytes = pixels * 16 * frames as u64;
        unsafe {
            let ph = gpu.ph;
            let info = gpu.instance.get_physical_device_properties(ph);
            ensure!(info.vendor_id == 0x10de, "NVENC requires an NVIDIA adapter");
            ensure!(
                bytes <= info.limits.max_storage_buffer_range as u64,
                "Direct frame window exceeds device storage limit"
            );
            let mem = gpu.instance.get_physical_device_memory_properties(ph);
            gpu.allocate(&mem, bytes, false, M::DEVICE_LOCAL, false)?;
            gpu.host_buffer(&mem, 4)?;
            for _ in slots {
                gpu.allocate(&mem, pixels * 3, false, M::DEVICE_LOCAL, true)?;
            }
            let sets = gpu.dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(gpu.pool)
                    .set_layouts(&[gpu.descriptors; 2]),
            )?;
            for (&set, slot) in sets.iter().zip(slots) {
                for (binding, index) in [5, image, slot, status].into_iter().enumerate() {
                    gpu.bind_slice(set, binding as u32, index, 0, gpu.buffers[index].size);
                }
            }
            gpu.pipeline(shader!("DIRECT"), false)?;
            let cmd = gpu.dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.commands)
                    .command_buffer_count(1),
            )?[0];
            let mut timed = *src;
            if opt.rife.is_some() {
                timed.fps[0] = timed.fps[0].checked_mul(2).context("Frame rate overflow")?;
            }
            let encoder = gpu.vulkan_encoder(ph, &timed, opt, slots, size)?;
            Ok(Self {
                encoder,
                sets: [sets[0], sets[1]],
                cmd,
                pipeline: *gpu.pipelines.last().unwrap(),
                image,
                status,
                size,
                frames: frames as u32,
                slot: 0,
            })
        }
    }

    // Origin, patch and retained rectangle are all in output pixels.
    pub fn tile(
        &self,
        gpu: &Compute,
        origin: [usize; 2],
        patch: [usize; 2],
        rect: [usize; 4],
        overlap: usize,
    ) -> Result<()> {
        let [x, y] = origin;
        let [tw, th] = patch;
        let [left, top, right, bottom] = rect;
        let [w, h] = self.size;
        ensure!(
            left >= x
                && top >= y
                && left < right
                && top < bottom
                && right <= (x + tw).min(w as usize)
                && bottom <= (y + th).min(h as usize)
                && tw * th * 12 * self.frames as usize <= gpu.buffers[5].size as usize,
            "Invalid direct tile extent"
        );
        let params = [
            0,
            w,
            h,
            self.frames,
            x as u32,
            y as u32,
            tw as u32,
            th as u32,
            left as u32,
            top as u32,
            right as u32,
            bottom as u32,
            overlap as u32,
            0,
        ];
        self.dispatch(
            gpu,
            &params,
            [(right - left) as u32, (bottom - top) as u32, self.frames],
        )
    }

    pub fn rife_frame(&mut self, gpu: &Compute, input: usize, [pw, ph]: [usize; 2]) -> Result<()> {
        let [w, h] = self.size;
        gpu.bind_slice(self.sets[self.slot], 0, input, 0, gpu.buffers[input].size);
        self.dispatch(
            gpu,
            &[2, w, h, 1, 0, 0, pw as u32, ph as u32, 0, 0, w, h, 0, 0],
            [w, h, 1],
        )?;
        self.send(gpu, 0)
    }

    pub fn send(&mut self, gpu: &Compute, frame: usize) -> Result<()> {
        ensure!(frame < self.frames as usize, "Invalid direct frame");
        let [w, h] = self.size;
        self.dispatch(
            gpu,
            &[
                1,
                w,
                h,
                self.frames,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                frame as u32,
            ],
            [w / 2, h / 2, 1],
        )?;
        ensure!(
            unsafe { gpu.buffers[self.status].mapped.cast::<u32>().read() } == 0,
            "Non-finite or missing direct output"
        );
        self.encoder.send(self.slot as i32)?;
        self.slot ^= 1;
        Ok(())
    }

    // Encoder::send completes its device copy before returning. A repeat
    // can submit the same exported P010 surface with a new timestamp.
    fn repeat(&mut self) -> Result<()> {
        self.encoder.send((self.slot ^ 1) as i32)
    }

    pub fn finish(&mut self) -> Result<()> {
        self.encoder.send(-1)
    }

    fn dispatch(&self, gpu: &Compute, params: &[u32; 14], extent: [u32; 3]) -> Result<()> {
        let cmd = self.cmd;
        let d = &gpu.dev;
        let encode = params[0] == 1;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let barrier = |from, to, src, dst| {
                let b = vk::MemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst);
                d.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &[b], &[], &[]);
            };
            let out = &gpu.buffers[self.status + 1 + self.slot];
            if encode {
                d.cmd_fill_buffer(cmd, gpu.buffers[self.status].buffer, 0, 4, 0);
                gpu.external_barrier(cmd, out, gpu.family, false);
            } else if params[8] == 0 && params[9] == 0 && params[12] != 0 {
                d.cmd_fill_buffer(cmd, gpu.buffers[self.image].buffer, 0, vk::WHOLE_SIZE, 0);
            }
            barrier(
                S::TRANSFER | S::HOST | S::COMPUTE_SHADER,
                S::COMPUTE_SHADER,
                A::TRANSFER_WRITE | A::HOST_WRITE | A::SHADER_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                gpu.layout,
                0,
                &[self.sets[self.slot]],
                &[],
            );
            d.cmd_push_constants(
                cmd,
                gpu.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(params),
            );
            d.cmd_dispatch(
                cmd,
                extent[0].div_ceil(16),
                extent[1].div_ceil(8),
                extent[2],
            );
            if encode {
                gpu.external_barrier(cmd, out, gpu.family, true);
                barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
            }
            d.end_command_buffer(cmd)?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            d.queue_submit(gpu.queue, &[submit], gpu.fence)?;
            d.wait_for_fences(&[gpu.fence], true, u64::MAX)?;
            d.reset_fences(&[gpu.fence])?;
        }
        Ok(())
    }
}

pub(crate) fn spatial(
    gpu: &mut Compute,
    opt: &Args,
    src: &Source,
    scale: usize,
    grid: crate::stsr::tiles::Grid,
    policy: super::graph::FramePolicy,
) -> Result<u64> {
    use super::graph::FramePolicy;
    let mut direct = Direct::new(gpu, opt, src, scale, 1)?;
    let mut decoder = crate::video::Decoder::start(opt, src, None, 1)?;
    let [(pw, xs), (ph, ys)] = &grid;
    let (w, h) = (src.w, src.h);
    let mut count = 0;
    let tiles = xs.len() * ys.len();
    let mut dirty = vec![true; tiles];
    let mut anchors = vec![Vec::new(); tiles];
    let mut patch = if opt.stsr_tiles.is_some() { vec![0; 3 * pw * ph] } else { Vec::new() };
    let mut refreshed = 0u64;
    while count < opt.frames.unwrap_or(u64::MAX) {
        let Some(yuv) = decoder.read_yuv()? else { break };
        if let Some(db) = opt.stsr_tiles {
            for (i, (&(y, _, _), &(x, _, _))) in ys.iter().flat_map(|y| xs.iter().map(move |x| (y, x))).enumerate() {
                crate::stsr::tiles::extract(yuv, &mut patch, [w, h], [*pw, *ph], [x, y]);
                dirty[i] = !crate::stsr::tiles::reuse(&patch, &anchors[i], *pw, *ph, db);
                if dirty[i] {
                    anchors[i].clone_from(&patch);
                }
            }
            if !dirty.contains(&true) {
                direct.repeat()?;
                count += 1;
                continue;
            }
            // CUGAN global statistics affect even otherwise unchanged tiles.
            if policy == FramePolicy::Cugan {
                dirty.fill(true);
                for (i, (&(y, _, _), &(x, _, _))) in ys.iter().flat_map(|y| xs.iter().map(move |x| (y, x))).enumerate() {
                    crate::stsr::tiles::extract(yuv, &mut anchors[i], [w, h], [*pw, *ph], [x, y]);
                }
            }
        }
        let rgb = crate::video::to_rgb(yuv);
        let extract =
            |x, y| crate::graphs::extract_tile(&rgb, [w, h], [*pw, *ph], [x, y], policy, false);
        let mut means = if policy == FramePolicy::Cugan {
            Some(super::graph::cugan_means(gpu, &grid, [w, h], extract)?)
        } else {
            None
        };
        for (iy, &(y, top, bottom)) in ys.iter().enumerate() {
            for (ix, &(x, left, right)) in xs.iter().enumerate() {
                if !dirty[iy * xs.len() + ix] { continue; }
                refreshed += 1;
                if let Some(stats) = &mut means {
                    stats.set_extent(gpu, w - x, h - y);
                }
                gpu.run(&extract(x, y))?;
                direct.tile(
                    gpu,
                    [x * scale, y * scale],
                    [pw * scale, ph * scale],
                    [left * scale, top * scale, right * scale, bottom * scale],
                    0,
                )?;
            }
        }
        direct.send(gpu, 0)?;
        count += 1;
    }
    if opt.stsr_tiles.is_some() {
        eprintln!("Direct STSR refreshed={refreshed}/{} tiles", count * tiles as u64);
    }
    direct.finish()?;
    Ok(count)
}
