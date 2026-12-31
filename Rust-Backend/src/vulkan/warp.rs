//! Small standalone Vulkan compute path for full-frame P010 affine warps.
//! Keeps the anchor resident on the GPU and returns a host copy of the warped
//! output; texture/engine state is never touched.
use super::*;
use anyhow::{Context, Result, ensure};

pub struct GpuWarp {
    gpu: Compute,
    set: vk::DescriptorSet,
    width: usize,
    height: usize,
    bytes: usize,
    loaded_anchor: Option<usize>,
    cubic: bool,
}

impl GpuWarp {
    pub fn new(adapter: usize, width: usize, height: usize) -> Result<Self> {
        let (mut gpu, ph, family, _) = Compute::device(adapter, false, 0, false, false)?;
        let bytes = width * height * 12;
        let mem = unsafe { gpu.instance.get_physical_device_memory_properties(ph) };
        gpu.host_buffer(&mem, bytes as u64)?;
        gpu.host_buffer(&mem, bytes as u64)?;
        // setup_io_push clears its two feature ping-pong buffers (0 and 2)
        // once during initialization and binds the four legacy feature/weight
        // slots (0..3), although the warp shader only reads bindings 4 and 5.
        gpu.host_buffer(&mem, 64)?;
        gpu.host_buffer(&mem, 64)?;
        let sets = gpu.setup_io_push(family, &[[0, 1]], 1, 80)?;
        gpu.pipeline(shader!("WARP"), false)?;
        let set = sets[0];
        let cubic = std::env::var_os("STSR_WARP_BILINEAR").is_none();
        Ok(Self { gpu, set, width, height, bytes, loaded_anchor: None, cubic })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn warp(
        &mut self,
        anchor_id: usize,
        anchor: &[u8],
        a11: f32,
        a12: f32,
        tx: f32,
        a21: f32,
        a22: f32,
        ty: f32,
        integer_zoom: bool,
        dst: &mut [u8],
    ) -> Result<()> {
        ensure!(
            anchor.len() == self.bytes && dst.len() == self.bytes,
            "GPU warp P010 buffer shape mismatch"
        );
        if self.loaded_anchor != Some(anchor_id) {
            self.gpu.upload(0, anchor);
            self.loaded_anchor = Some(anchor_id);
        }
        let params: [f32; 11] = [
            self.width as f32,
            self.height as f32,
            (self.width * 2) as f32,
            (self.height * 2) as f32,
            a11,
            a12,
            tx,
            a21,
            a22,
            ty,
            if integer_zoom {
                2.0
            } else if self.cubic {
                1.0
            } else {
                0.0
            },
        ];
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
            d.cmd_push_constants(
                cmd,
                self.gpu.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&params),
            );
            d.cmd_dispatch(
                cmd,
                (self.width as u32).div_ceil(8),
                (self.height as u32).div_ceil(8),
                1,
            );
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
                .context("Submit GPU affine warp")?;
            d.wait_for_fences(&[self.gpu.fence], true, u64::MAX)
                .context("Wait GPU affine warp")?;
            d.reset_fences(&[self.gpu.fence])?;
            let mapped = self.gpu.buffers[1].mapped;
            ensure!(!mapped.is_null(), "GPU warp destination is not mapped");
            std::ptr::copy_nonoverlapping(mapped, dst.as_mut_ptr(), self.bytes);
        }
        Ok(())
    }
}
