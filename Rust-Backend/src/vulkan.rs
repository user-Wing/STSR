//! 独立 Vulkan 计算队列。每种块大小只录制一次命令缓冲。
use crate::compact::Weights;
use anyhow::{Context, Result, ensure};
use ash::{Device, Entry, Instance, khr, vk};
use std::{ffi::CStr, io::Cursor, ptr};

macro_rules! shader {
    ($file:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $file, ".spv")).as_slice()
    };
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: u64,
}

pub struct Compute {
    #[cfg(windows)]
    ph: vk::PhysicalDevice,
    #[cfg(windows)]
    family: u32,
    export: bool,
    _entry: Entry,
    instance: Instance,
    dev: Device,
    queue: vk::Queue,
    buffers: Vec<Buffer>,
    pipelines: Vec<vk::Pipeline>,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    commands: vk::CommandPool,
    cmd: vk::CommandBuffer,
    more: Vec<vk::CommandBuffer>,
    fence: vk::Fence,
    second_fence: vk::Fence,
    queries: vk::QueryPool,
    tick_ns: f32,
}

fn supports_matrix(entry: &Entry, instance: &Instance, ph: vk::PhysicalDevice) -> Result<bool> {
    unsafe {
        let extensions = instance.enumerate_device_extension_properties(ph)?;
        if !extensions
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == khr::cooperative_matrix::NAME)
        {
            return Ok(false);
        }
        let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        instance.get_physical_device_features2(
            ph,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut sg)
                .push_next(&mut matrix),
        );
        let mut props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        instance.get_physical_device_properties2(
            ph,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
        );
        if matrix.cooperative_matrix == 0
            || sg.subgroup_size_control == 0
            || sg.compute_full_subgroups == 0
            || !(props.min_subgroup_size..=props.max_subgroup_size).contains(&32)
            || !props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
        {
            return Ok(false);
        }
        let loader = khr::cooperative_matrix::Instance::new(entry, instance);
        let get = loader
            .fp()
            .get_physical_device_cooperative_matrix_properties_khr;
        let mut n = 0;
        get(ph, &mut n, ptr::null_mut()).result()?;
        let mut shapes = vec![vk::CooperativeMatrixPropertiesKHR::default(); n as usize];
        get(ph, &mut n, shapes.as_mut_ptr()).result()?;
        let half = vk::ComponentTypeKHR::FLOAT16;
        Ok([half, vk::ComponentTypeKHR::FLOAT32].iter().all(|&ty| {
            shapes.iter().any(|m| {
                m.scope == vk::ScopeKHR::SUBGROUP
                    && (m.m_size, m.n_size, m.k_size) == (16, 16, 16)
                    && m.a_type == half
                    && m.b_type == half
                    && m.c_type == ty
                    && m.result_type == ty
                    && m.saturating_accumulation == 0
            })
        }))
    }
}

#[path = "hat.rs"]
mod hat;
#[cfg(windows)]
mod rife;
#[cfg(windows)]
pub mod stream;
#[cfg(windows)]
pub(crate) mod direct;
pub(crate) mod span;
pub(crate) mod graph;
pub mod texture;
pub mod warp;
pub mod psnr;
pub mod rife_net;
pub mod temporal;

impl Compute {
    fn device(
        adapter: usize,
        half: bool,
        yuv_depth: u8,
        request_matrix: bool,
        export: bool,
    ) -> Result<(Self, vk::PhysicalDevice, u32, bool)> {
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let ph = *instance
                .enumerate_physical_devices()?
                .get(adapter)
                .context("No such Vulkan adapter")?;
            let info = instance.get_physical_device_properties(ph);
            let family = instance
                .get_physical_device_queue_family_properties(ph)
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("No compute queue")? as u32;
            // 610M driver 24.10.36 advertises KHR but faults when compiling
            // the matrix pipeline. Use the same packed weights with CONV16.
            let broken_matrix = (info.vendor_id, info.device_id, info.driver_version)
                == (0x1002, 0x164e, 8388918);
            let matrix = request_matrix && !broken_matrix && supports_matrix(&entry, &instance, ph)?;
            let name = CStr::from_ptr(info.device_name.as_ptr()).to_string_lossy();
            eprintln!("Vulkan device: {name}");
            let queue_info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.])];
            let mut cm =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .maintenance4(true)
                .subgroup_size_control(matrix)
                .compute_full_subgroups(matrix);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(half);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(half || yuv_depth > 0);
            let features = vk::PhysicalDeviceFeatures::default().shader_int16(yuv_depth > 0);
            let mut names = Vec::new();
            if export {
                names.push(khr::external_memory_win32::NAME.as_ptr());
            }
            let mut req = vk::DeviceCreateInfo::default()
                .enabled_features(&features)
                .queue_create_infos(&queue_info)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if matrix {
                names.push(khr::cooperative_matrix::NAME.as_ptr());
                req = req.push_next(&mut cm);
            }
            let dev = instance
                .create_device(ph, &req.enabled_extension_names(&names), None)
                .context("Requires Vulkan 1.3, try --precision fp32 on hardware without FP16")?;
            let queue = dev.get_device_queue(family, 0);
            let mut gpu = Self {
                #[cfg(windows)]
                ph,
                #[cfg(windows)]
                family,
                export,
                _entry: entry,
                instance,
                dev,
                queue,
                buffers: vec![],
                pipelines: vec![],
                layout: Default::default(),
                descriptors: Default::default(),
                pool: Default::default(),
                commands: Default::default(),
                cmd: Default::default(),
                more: vec![],
                fence: Default::default(),
                second_fence: Default::default(),
                queries: Default::default(),
                tick_ns: info.limits.timestamp_period,
            };
            if std::env::var_os("FUI_PROFILE").is_some()
                && gpu.instance.get_physical_device_queue_family_properties(ph)[family as usize]
                    .timestamp_valid_bits
                    == 64
            {
                gpu.queries = gpu.dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(10),
                    None,
                )?;
            }
            Ok((gpu, ph, family, matrix))
        }
    }

    fn setup(&mut self, family: u32) -> Result<Vec<vk::DescriptorSet>> {
        self.setup_io_push(family, &[[4, 5], [4, 5]], 1, 32)
    }
    fn setup_io(
        &mut self,
        family: u32,
        io: &[[usize; 2]],
        commands: u32,
    ) -> Result<Vec<vk::DescriptorSet>> {
        self.setup_io_push(family, io, commands, 32)
    }
    fn setup_io_push(
        &mut self,
        family: u32,
        io: &[[usize; 2]],
        commands: u32,
        push_bytes: u32,
    ) -> Result<Vec<vk::DescriptorSet>> {
        let mappings: Vec<_> = io.iter().enumerate().map(|(i, &[a, b])| {
            if i % 2 == 0 { [0, 1, 2, 3, a, b] } else { [2, 1, 0, 3, a, b] }
        }).collect();
        self.setup_bindings(family, &mappings, commands, push_bytes)
    }

    fn bind_slice(
        &self,
        set: vk::DescriptorSet,
        binding: u32,
        index: usize,
        offset: u64,
        bytes: u64,
    ) {
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(self.buffers[index].buffer)
            .offset(offset)
            .range(bytes)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        unsafe { self.dev.update_descriptor_sets(&[write], &[]) };
    }

    fn init_commands(&mut self, family: u32) -> Result<()> {
        if self.commands == vk::CommandPool::null() {
            unsafe {
                self.commands = self.dev.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;
                self.fence = self.dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            }
        }
        Ok(())
    }

    fn setup_bindings(
        &mut self,
        family: u32,
        mappings: &[[usize; 6]],
        commands: u32,
        push_bytes: u32,
    ) -> Result<Vec<vk::DescriptorSet>> {
        unsafe {
            let ty = vk::DescriptorType::STORAGE_BUFFER;
            let compute = vk::ShaderStageFlags::COMPUTE;
            let bindings: Vec<_> = (0..6)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(compute)
                })
                .collect();
            self.descriptors = self.dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            // 每个输入输出槽对应两套交替读写特征图的描述符。
            let count = mappings.len() + if self.export { 2 } else { 0 };
            let sizes = [vk::DescriptorPoolSize {
                ty,
                descriptor_count: 6 * count as u32,
            }];
            self.pool = self.dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count as u32)
                    .pool_sizes(&sizes),
                None,
            )?;
            let sets = self.dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&vec![self.descriptors; mappings.len()]),
            )?;
            for (mapping, set) in mappings.iter().zip(&sets) {
                for (i, &index) in mapping.iter().enumerate() {
                    let b = &self.buffers[index];
                    self.bind_slice(*set, i as u32, index, 0, b.size);
                }
            }
            let range = [vk::PushConstantRange::default()
                .stage_flags(compute)
                .size(if self.export { push_bytes.max(56) } else { push_bytes })];
            self.layout = self.dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[self.descriptors])
                    .push_constant_ranges(&range),
                None,
            )?;
            self.init_commands(family)?;
            let d = &self.dev;
            let cmds = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.commands)
                    .command_buffer_count(1 + commands),
            )?;
            // 每层会覆盖整个有效区，边缘的零填充只需初始化一次。
            let init = cmds[0];
            d.begin_command_buffer(
                init,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for i in [0, 2] {
                d.cmd_fill_buffer(init, self.buffers[i].buffer, 0, vk::WHOLE_SIZE, 0);
            }
            d.end_command_buffer(init)?;
            let submit = vk::SubmitInfo::default().command_buffers(&cmds[..1]);
            d.queue_submit(self.queue, &[submit], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            d.reset_fences(&[self.fence])?;
            self.cmd = cmds[1];
            if commands > 1 {
                self.second_fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                self.more.extend_from_slice(&cmds[2..]);
            }
            Ok(sets)
        }
    }

    pub fn new(
        weights: &Weights,
        width: usize,
        height: usize,
        half: bool,
        yuv_depth: u8,
        adapter: usize,
        plain: bool,
    ) -> Result<Self> {
        Self::compact(weights, width, height, half, yuv_depth, adapter, plain, false)
    }

    pub(crate) fn compact(
        weights: &Weights, width: usize, height: usize, half: bool,
        yuv_depth: u8, adapter: usize, plain: bool, export: bool,
    ) -> Result<Self> {
        unsafe {
            let matrix = half
                && !plain
                && width.is_multiple_of(16)
                && (weights.channels == 64 || (weights.channels == 32 && height.is_multiple_of(2)));
            let (mut gpu, ph, family, matrix) =
                Self::device(adapter, half, yuv_depth, matrix, export)?;
            let info = gpu.instance.get_physical_device_properties(ph);
            // 4070 的 64 通道卷积按两行、32 通道分组，780M 按一行、64 通道。
            let rows = if !matrix {
                0
            } else if weights.channels == 32
                || (info.vendor_id == 0x10de && height.is_multiple_of(2))
            {
                2
            } else {
                1
            };
            eprintln!(
                "Vulkan {} rows={rows} {} {}x{} layers={} scale={}x",
                if matrix { "KHR matrix" } else { "compute" },
                if half { "FP16/32" } else { "FP32" },
                width,
                height,
                weights.layers,
                weights.scale
            );
            let bytes = if half { 2 } else { 4 };
            let feature = (width + 2) * (height + 2) * weights.channels * bytes;
            let frame = width * height * if yuv_depth > 0 { 6 } else { 12 };
            let mem = gpu.instance.get_physical_device_memory_properties(ph);
            for size in [
                feature,
                weights.w.len() * bytes,
                feature,
                weights.p.len() * 4,
                frame,
                frame * weights.scale.pow(2),
            ] {
                ensure!(
                    size <= info.limits.max_storage_buffer_range as usize,
                    "GPU storage limit exceeded, reduce --tile"
                );
                gpu.buffer(&mem, size as u64)?;
            }
            if half {
                let data: Vec<_> = weights.w.iter().copied().map(half::f16::from_f32).collect();
                ensure!(
                    data.iter().all(|x| x.is_finite()),
                    "Weights exceed FP16 range"
                );
                gpu.upload(1, bytemuck::cast_slice(&data));
            } else {
                gpu.upload(1, bytemuck::cast_slice(&weights.w));
            }
            gpu.upload(3, bytemuck::cast_slice(&weights.p));
            gpu.record(
                family,
                weights,
                [width as u32, height as u32],
                half,
                rows,
                yuv_depth,
            )?;
            Ok(gpu)
        }
    }

    fn buffer(&mut self, mem: &vk::PhysicalDeviceMemoryProperties, size: u64) -> Result<()> {
        use vk::MemoryPropertyFlags as M;
        let i = self.buffers.len();
        self.allocate(
            mem,
            size,
            !matches!(i, 0 | 2),
            if i >= 4 {
                M::HOST_CACHED
            } else {
                M::DEVICE_LOCAL
            },
            false,
        )
    }

    /// Mapped host-visible storage buffer for small, repeatedly reused GPU
    /// intermediates (e.g. the affine warp anchor and destination).
    fn host_buffer(&mut self, mem: &vk::PhysicalDeviceMemoryProperties, size: u64) -> Result<()> {
        use vk::MemoryPropertyFlags as M;
        self.allocate(mem, size, true, M::HOST_CACHED, false)
    }

    fn allocate(
        &mut self,
        mem: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        host: bool,
        prefer: vk::MemoryPropertyFlags,
        export: bool,
    ) -> Result<()> {
        use vk::MemoryPropertyFlags as M;
        let i = self.buffers.len();
        let flags = if host {
            let required = M::HOST_VISIBLE | M::HOST_COHERENT;
            if self.export && i == 5 { required | M::DEVICE_LOCAL } else { required }
        } else {
            M::DEVICE_LOCAL
        };
        unsafe {
            let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
            if i == 2 && host {
                usage |= vk::BufferUsageFlags::TRANSFER_SRC;
            }
            let handle = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let mut desc = vk::BufferCreateInfo::default().size(size).usage(usage);
            if export {
                desc = desc.push_next(&mut ext);
            }
            let buffer = self.dev.create_buffer(&desc, None)?;
            self.buffers.push(Buffer {
                buffer,
                memory: Default::default(),
                mapped: ptr::null_mut(),
                size,
            });
            let req = self.dev.get_buffer_memory_requirements(buffer);
            let index = (0..mem.memory_type_count)
                .filter(|&m| {
                    req.memory_type_bits & (1 << m) != 0
                        && mem.memory_types[m as usize].property_flags.contains(flags)
                })
                .max_by_key(|&m| {
                    let actual = mem.memory_types[m as usize].property_flags;
                    (actual.contains(prefer), actual.contains(M::HOST_VISIBLE) == host)
                })
                .context("No suitable Vulkan memory type")?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut external = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index);
            if export {
                alloc = alloc.push_next(&mut dedicated).push_next(&mut external);
            }
            let b = &mut self.buffers[i];
            b.memory = self.dev.allocate_memory(&alloc, None)?;
            self.dev.bind_buffer_memory(buffer, b.memory, 0)?;
            if host {
                b.mapped = self
                    .dev
                    .map_memory(b.memory, 0, size, vk::MemoryMapFlags::empty())?
                    .cast();
            }
        }
        Ok(())
    }

    fn upload(&self, slot: usize, data: &[u8]) {
        let b = &self.buffers[slot];
        assert!(!b.mapped.is_null() && data.len() as u64 == b.size);
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), b.mapped, data.len());
        }
    }

    fn pipeline(&mut self, code: &[u8], matrix: bool) -> Result<()> {
        self.pipeline_with_split(code, matrix, 0)
    }

    fn pipeline_with_split(&mut self, code: &[u8], matrix: bool, split: u32) -> Result<()> {
        let words = ash::util::read_spv(&mut Cursor::new(code))?;
        unsafe {
            let module = self
                .dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let entry = [vk::SpecializationMapEntry::default().constant_id(0).size(4)];
            let specialization = vk::SpecializationInfo::default()
                .map_entries(&entry)
                .data(bytemuck::bytes_of(&split));
            if split != 0 {
                stage = stage.specialization_info(&specialization);
            }
            if matrix {
                stage = stage
                    .push_next(&mut size)
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let ci = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(stage);
            let result = self
                .dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
            self.dev.destroy_shader_module(module, None);
            self.pipelines.push(result.map_err(|(_, e)| e)?[0]);
        }
        Ok(())
    }

    fn record(
        &mut self,
        family: u32,
        weights: &Weights,
        [width, height]: [u32; 2],
        half: bool,
        rows: u32,
        yuv_depth: u8,
    ) -> Result<()> {
        let matrix = rows > 0;
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        unsafe {
            let sets = self.setup(family)?;
            let compute = vk::ShaderStageFlags::COMPUTE;
            let io = match (yuv_depth > 0, half) {
                (true, true) => [shader!("HEAD_YUV16"), shader!("TAIL_YUV16")],
                (true, false) => [shader!("HEAD_YUV32"), shader!("TAIL_YUV32")],
                (false, true) => [shader!("HEAD16"), shader!("TAIL16")],
                (false, false) => [shader!("HEAD32"), shader!("TAIL32")],
            };
            self.pipeline(io[0], false)?;
            self.pipeline(
                if rows == 1 {
                    shader!("WIDE16")
                } else if matrix {
                    shader!("MATRIX16")
                } else if half {
                    shader!("CONV16")
                } else {
                    shader!("CONV32")
                },
                matrix,
            )?;
            self.pipeline(io[1], false)?;
            let narrow_last = matrix && weights.channels == 32 && weights.native <= 2;
            if narrow_last {
                self.pipeline(shader!("LAST16"), true)?;
            }
            let d = &self.dev;
            let cmd = self.cmd;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let barrier = |src, dst, from, to| {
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
                Access::TRANSFER_WRITE,
                Access::SHADER_READ | Access::SHADER_WRITE,
                Stage::TRANSFER,
                Stage::COMPUTE_SHADER,
            );
            let channels = weights.channels as u32;
            let scale = weights.scale as u32;
            let last = weights.layers as u32 - 1;
            let profiling = self.queries != vk::QueryPool::null();
            if profiling {
                d.cmd_reset_query_pool(cmd, self.queries, 0, 5);
                d.cmd_write_timestamp(cmd, Stage::TOP_OF_PIPE, self.queries, 0);
            }
            for layer in 0..=last + 1 {
                let tail = layer > last;
                let stage = if layer == 0 {
                    0
                } else if tail {
                    2
                } else if narrow_last && layer == last {
                    3
                } else {
                    1
                };
                let info = [
                    width,
                    height,
                    channels,
                    layer,
                    last,
                    weights.native as u32,
                    scale,
                    (weights.clip as u32) | ((yuv_depth as u32) << 8),
                ];
                let bind = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_pipeline(cmd, bind, self.pipelines[stage]);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    bind,
                    self.layout,
                    0,
                    &[sets[layer as usize % 2]],
                    &[],
                );
                d.cmd_push_constants(cmd, self.layout, compute, 0, bytemuck::cast_slice(&info));
                if tail {
                    d.cmd_dispatch(
                        cmd,
                        (width * scale).div_ceil(16),
                        (height * scale).div_ceil(8),
                        1,
                    );
                    barrier(
                        Access::SHADER_WRITE,
                        Access::HOST_READ,
                        Stage::COMPUTE_SHADER,
                        Stage::HOST,
                    );
                } else {
                    let cooperative = matrix && layer > 0;
                    let block = if !matrix && layer > 0 { 32 } else { 16 };
                    d.cmd_dispatch(
                        cmd,
                        width.div_ceil(block),
                        if cooperative { height / rows } else { height },
                        if cooperative {
                            channels * rows / 64
                        } else {
                            channels.div_ceil(block)
                        },
                    );
                    barrier(
                        Access::SHADER_WRITE,
                        Access::SHADER_READ,
                        Stage::COMPUTE_SHADER,
                        Stage::COMPUTE_SHADER,
                    );
                }
                if profiling {
                    for (i, mark) in [0, last - 1, last, last + 1].into_iter().enumerate() {
                        if layer == mark {
                            d.cmd_write_timestamp(
                                cmd,
                                Stage::BOTTOM_OF_PIPE,
                                self.queries,
                                i as u32 + 1,
                            );
                        }
                    }
                }
            }
            d.end_command_buffer(cmd)?;
        }
        Ok(())
    }

    pub fn run<T: bytemuck::Pod>(&mut self, rgb: &[T]) -> Result<&[T]> {
        self.run_prefix(rgb, 1 + self.more.len())
    }

    fn run_prefix<T: bytemuck::Pod>(&mut self, rgb: &[T], count: usize) -> Result<&[T]> {
        let start = std::time::Instant::now();
        self.upload(4, bytemuck::cast_slice(rgb));
        unsafe {
            for cmd in std::iter::once(&self.cmd).chain(&self.more).take(count) {
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(cmd));
                self.dev.queue_submit(self.queue, &[submit], self.fence)?;
                self.dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
                self.dev.reset_fences(&[self.fence])?;
            }
            if self.more.is_empty() && self.queries != vk::QueryPool::null() {
                let mut ts = [0_u64; 5];
                self.dev.get_query_pool_results(
                    self.queries,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64,
                )?;
                let ms = |i: usize| (ts[i + 1] - ts[i]) as f32 * self.tick_ns / 1e6;
                eprintln!(
                    "GPU head={:.2} body={:.2} last={:.2} tail={:.2} ms total={:?}",
                    ms(0),
                    ms(1),
                    ms(2),
                    ms(3),
                    start.elapsed()
                );
            }
            let out = &self.buffers[5];
            Ok(std::slice::from_raw_parts(
                out.mapped.cast::<T>(),
                out.size as usize / size_of::<T>(),
            ))
        }
    }
}

impl Drop for Compute {
    fn drop(&mut self) {
        unsafe {
            let d = &self.dev;
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_fence(self.second_fence, None);
            d.destroy_command_pool(self.commands, None);
            d.destroy_query_pool(self.queries, None);
            for &p in &self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.descriptors, None);
            for b in &self.buffers {
                if !b.mapped.is_null() {
                    d.unmap_memory(b.memory);
                }
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
