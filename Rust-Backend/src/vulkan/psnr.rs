//! GPU PSNR for raw P010 4:2:0 frames using a Vulkan compute reduction.
use super::*;
use anyhow::{Context, Result, ensure};

pub struct GpuPsnr {
    gpu: Compute,
    set: vk::DescriptorSet,
    words: usize,
    groups: usize,
    partial_bytes: usize,
}

impl GpuPsnr {
    pub fn new(adapter: usize, width: usize, height: usize) -> Result<Self> {
        ensure!(
            width * height * 3 % 1024 == 0,
            "P010 word count must be divisible by 256"
        );
        let (mut gpu, ph, family, _) = Compute::device(adapter, false, 0, false, false)?;
        let input_bytes = width * height * 3;
        let words = width * height * 3 / 4; // u32 words, two u16 P010 words each
        let groups = words / 256;
        let partial_bytes = groups * 4;
        let mem = unsafe { gpu.instance.get_physical_device_memory_properties(ph) };
        gpu.host_buffer(&mem, input_bytes as u64)?;
        gpu.host_buffer(&mem, input_bytes as u64)?;
        gpu.host_buffer(&mem, partial_bytes as u64)?;
        gpu.host_buffer(&mem, 64)?;
        let sets = gpu.setup_io_push(family, &[[0, 1]], 1, 80)?;
        gpu.pipeline(shader!("PSNR"), false)?;
        Ok(Self { gpu, set: sets[0], words, groups, partial_bytes })
    }

    /// Returns (sum of squared errors over Y samples, over CbCr samples).
    pub fn frame_sse(&mut self, reference: &[u8], distorted: &[u8]) -> Result<(u64, u64)> {
        ensure!(
            reference.len() == self.words * 4 && distorted.len() == self.words * 4,
            "GPU PSNR input shape mismatch"
        );
        self.gpu.upload(0, reference);
        self.gpu.upload(1, distorted);
        unsafe {
            use vk::{AccessFlags as A, PipelineStageFlags as S};
            let d = &self.gpu.dev;
            let cmd = self.gpu.cmd;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.pipelines[0]);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.gpu.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_dispatch(cmd, self.groups as u32, 1, 1);
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(A::SHADER_WRITE)
                .dst_access_mask(A::HOST_READ);
            d.cmd_pipeline_barrier(
                cmd,
                S::COMPUTE_SHADER,
                S::HOST,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            d.end_command_buffer(cmd)?;
            d.reset_fences(&[self.gpu.fence])?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            d.queue_submit(self.gpu.queue, &[submit], self.gpu.fence)
                .context("Submit GPU PSNR")?;
            d.wait_for_fences(&[self.gpu.fence], true, u64::MAX)
                .context("Wait GPU PSNR")?;
            d.reset_fences(&[self.gpu.fence])?;
        }
        let mapped = self.gpu.buffers[2].mapped as *const u32;
        ensure!(
            !mapped.is_null() && self.partial_bytes == self.groups * 4,
            "GPU PSNR partial buffer missing"
        );
        let partial = unsafe { std::slice::from_raw_parts(mapped, self.groups) };
        let luma_groups = self.words * 2 / 3 / 256;
        let sy: u64 = partial[..luma_groups].iter().map(|&v| v as u64).sum();
        let sc: u64 = partial[luma_groups..].iter().map(|&v| v as u64).sum();
        Ok((sy, sc))
    }
}
