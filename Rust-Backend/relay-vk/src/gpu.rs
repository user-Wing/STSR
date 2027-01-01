use anyhow::{Context, Result, ensure};
use ash::vk;
use std::{io::Cursor, ptr};

pub const CAP: usize = 128 * 1024 * 1024;
pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    descriptors: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default(), None)?;
            let (phy, family) = instance
                .enumerate_physical_devices()?
                .into_iter()
                .filter_map(|p| {
                    let i = instance
                        .get_physical_device_queue_family_properties(p)
                        .iter()
                        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                    Some((p, i as u32))
                })
                .max_by_key(|(p, _)| {
                    instance.get_physical_device_properties(*p).device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .context("No Vulkan compute queue")?;
            let props = instance.get_physical_device_properties(phy);
            ensure!(
                props.limits.max_storage_buffer_range as usize >= CAP,
                "128 MiB storage range required"
            );
            let info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.])];
            let device = instance.create_device(
                phy,
                &vk::DeviceCreateInfo::default().queue_create_infos(&info),
                None,
            )?;
            let queue = device.get_device_queue(family, 0);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            let stage = vk::ShaderStageFlags::COMPUTE;
            let ty = vk::DescriptorType::STORAGE_BUFFER;
            let bindings: Vec<_> = (0..4)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_count(1)
                        .descriptor_type(ty)
                        .stage_flags(stage)
                })
                .collect();
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let descriptors = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: 4,
                    }]),
                None,
            )?;
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptors)
                    .set_layouts(&[set_layout]),
            )?[0];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[vk::PushConstantRange {
                        stage_flags: stage,
                        offset: 0,
                        size: 32,
                    }]),
                None,
            )?;
            let mut gpu = Self {
                _entry: entry,
                instance,
                device,
                queue,
                pool,
                cmd,
                buffers: vec![],
                descriptors,
                set_layout,
                set,
                layout,
                pipes: vec![],
            };
            let mem = gpu.instance.get_physical_device_memory_properties(phy);
            let dev = &gpu.device;
            for binding in 0..4 {
                let buf = dev.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(CAP as u64)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )?;
                let req = dev.get_buffer_memory_requirements(buf);
                let flags =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let index = (0..mem.memory_type_count)
                    .filter(|&i| {
                        req.memory_type_bits & (1 << i) != 0
                            && mem.memory_types[i as usize].property_flags.contains(flags)
                    })
                    .max_by_key(|&i| {
                        mem.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_CACHED)
                    })
                    .context("No coherent host memory")?;
                let m = dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index),
                    None,
                )?;
                dev.bind_buffer_memory(buf, m, 0)?;
                let p = dev.map_memory(m, 0, CAP as u64, vk::MemoryMapFlags::empty())?;
                gpu.buffers.push((buf, m, p.cast()));
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(ty)
                        .buffer_info(&[vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .range(CAP as u64)])],
                    &[],
                );
            }
            for blob in [
                include_bytes!(concat!(env!("OUT_DIR"), "/linear.spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv")).as_slice(),
            ] {
                let words = ash::util::read_spv(&mut Cursor::new(blob))?;
                let module = dev.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?;
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(stage)
                            .module(module)
                            .name(c"main"),
                    );
                let result = dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
                dev.destroy_shader_module(module, None);
                gpu.pipes.push(result.map_err(|(_, e)| e)?[0]);
            }
            Ok(gpu)
        }
    }
    pub fn run(
        &mut self,
        op: usize,
        input: [&[u8]; 3],
        out: &mut [f32],
        args: &[u32],
        x: u32,
        y: u32,
    ) -> Result<()> {
        ensure!(
            input.iter().all(|b| b.len() <= CAP)
                && out.len() <= CAP / 4
                && x <= 65535
                && y <= 65535,
            "Vulkan tile overflow"
        );
        unsafe {
            for (b, src) in self.buffers.iter().zip(input) {
                ptr::copy_nonoverlapping(src.as_ptr(), b.2, src.len());
            }
            let d = &self.device;
            let cmd = self.cmd;
            // Bound work per submission without uploading the operands again.
            let mut constants = [0u32; 8];
            constants[..args.len()].copy_from_slice(args);
            let count = if op == 0 { y } else { x };
            let batch = if op == 0 {
                (1_000_000_000u32 / args[1] / args[2] / 8).max(1)
            } else {
                128
            };
            for first in (0..count).step_by(batch as usize) {
                let size = batch.min(count - first);
                constants[7] = if op == 0 { first * 8 } else { first };
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let bind = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_pipeline(cmd, bind, self.pipes[op]);
                d.cmd_bind_descriptor_sets(cmd, bind, self.layout, 0, &[self.set], &[]);
                d.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&constants),
                );
                if op == 0 {
                    d.cmd_dispatch(cmd, x, size, 1);
                } else {
                    d.cmd_dispatch(cmd, size, y, 1);
                }
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
                d.end_command_buffer(cmd)?;
                d.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    vk::Fence::null(),
                )?;
                d.queue_wait_idle(self.queue)?;
            }
            ptr::copy_nonoverlapping(self.buffers[3].2.cast::<f32>(), out.as_mut_ptr(), out.len());
        }
        Ok(())
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            for p in self.pipes.drain(..) {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            for (b, m, _) in self.buffers.drain(..) {
                d.unmap_memory(m);
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            d.destroy_command_pool(self.pool, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
