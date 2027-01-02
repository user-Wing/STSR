//! Vulkan 1.3 FP16 queue. Only the upload and readback pages are mapped.
//! Reuse device ranges in command order, separated by compute/transfer barriers.
use anyhow::{Context, Result, ensure};
use ash::{khr, vk};
use std::{cell::RefCell, io::Cursor, rc::Rc};
const MIB: usize = 1 << 20;
struct Profile {
    pool: vk::QueryPool,
    period: f64,
    labels: Vec<[u32; 4]>,
    times: std::collections::BTreeMap<[u32; 4], (usize, f64)>,
}

struct Page {
    size: usize,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    map: *mut u8,
    free: RefCell<Vec<(usize, usize)>>,
}
struct View {
    page: Rc<Page>,
    offset: usize,
    size: usize,
}
impl Drop for View {
    fn drop(&mut self) {
        let mut free = self.page.free.borrow_mut();
        let mut i = free.partition_point(|&(a, _)| a < self.offset);
        let (mut a, mut b) = (self.offset, self.offset + self.size);
        if i > 0 && free[i - 1].1 == a {
            i -= 1;
            a = free.remove(i).0;
        }
        if i < free.len() && free[i].0 == b {
            b = free.remove(i).1;
        }
        free.insert(i, (a, b));
    }
}
#[derive(Clone)]
pub struct Buf {
    view: Rc<View>,
    offset: usize,
    pub len: usize,
}
impl Buf {
    pub fn host_weight(&self) -> bool {
        !self.view.page.map.is_null()
    }
    pub fn addr(&self) -> u64 {
        self.view.page.address + self.offset as u64
    }
    pub fn slice(&self, first: usize, len: usize) -> Self {
        assert!(first + len <= self.len);
        Self {
            view: self.view.clone(),
            offset: self.offset + first * 2,
            len,
        }
    }
    pub fn host(&mut self) -> &mut [u8] {
        assert!(!self.view.page.map.is_null() && Rc::strong_count(&self.view) == 1);
        unsafe { std::slice::from_raw_parts_mut(self.view.page.map.add(self.offset), self.len * 2) }
    }
}
impl Page {
    fn release(&self, dev: &ash::Device) {
        unsafe {
            if !self.map.is_null() {
                dev.unmap_memory(self.memory);
            }
            dev.destroy_buffer(self.buffer, None);
            dev.free_memory(self.memory, None);
        }
    }
    fn alloc(self: &Rc<Self>, len: usize) -> Option<Buf> {
        let size = (len * 2).next_multiple_of(256);
        let mut free = self.free.borrow_mut();
        let i = free.iter().position(|&(a, b)| b - a >= size)?;
        let (offset, end) = free[i];
        if end - offset == size {
            free.remove(i);
        } else {
            free[i].0 += size;
        }
        Some(Buf {
            view: Rc::new(View {
                page: self.clone(),
                offset,
                size,
            }),
            offset,
            len,
        })
    }
}
// One dedicated copy queue. The current stage stays live until the
// compute submission consuming it has finished. Only immutable host-side
// weights may use the ahead stage, never the mutable time caches.
struct Prefetch {
    families: [u32; 2],
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    ready: vk::Semaphore,
    current: std::collections::HashMap<u64, Buf>,
    ahead: std::collections::HashMap<u64, Buf>,
}
pub struct Device {
    transfer: Option<Prefetch>,
    _entry: ash::Entry,
    inst: ash::Instance,
    dev: ash::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    bound: Option<usize>,
    pages: [Vec<Rc<Page>>; 2],
    allocated: [usize; 2],
    pub host_mib: usize,
    pending: Vec<Buf>,
    ops: usize,
    pub calls: usize,
    pub registers: bool,
    profile: Option<Profile>,
}
impl Device {
    pub fn new(blobs: &[&[u8]], prefetch: bool) -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let inst = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let (ph, family) = inst
                .enumerate_physical_devices()?
                .into_iter()
                .filter_map(|ph| {
                    let family = inst
                        .get_physical_device_queue_family_properties(ph)
                        .iter()
                        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                    Some((ph, family as u32))
                })
                .max_by_key(|(p, _)| {
                    inst.get_physical_device_properties(*p).device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .context("No Vulkan device")?;
            let props = inst.get_physical_device_properties(ph);
            eprintln!(
                "Vulkan FP16: {}",
                std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy()
            );
            ensure!(props.api_version >= vk::API_VERSION_1_3, "Vulkan 1.3 required");
            let loader = khr::cooperative_matrix::Instance::new(&entry, &inst);
            ensure!(
                inst.enumerate_device_extension_properties(ph)?
                    .iter()
                    .any(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr())
                        == khr::cooperative_matrix::NAME),
                "VK_KHR_cooperative_matrix required"
            );
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sizes = vk::PhysicalDeviceVulkan13Properties::default();
            let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
            inst.get_physical_device_properties2(
                ph,
                &mut vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut subgroup)
                    .push_next(&mut sizes)
                    .push_next(&mut stages),
            );
            let compute = vk::ShaderStageFlags::COMPUTE;
            ensure!(
                sizes.required_subgroup_size_stages.contains(compute)
                    && (sizes.min_subgroup_size..=sizes.max_subgroup_size).contains(&32)
                    && subgroup.supported_operations.contains(
                        vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE
                    )
                    && stages.cooperative_matrix_supported_stages.contains(compute),
                "32-lane compute subgroups with arithmetic, shuffle and cooperative matrices required"
            );
            ensure!(
                props.limits.max_compute_work_group_invocations >= 256
                    && props.limits.max_compute_work_group_size[0] >= 256
                    && sizes.max_compute_workgroup_subgroups >= 8,
                "256-thread compute workgroups required"
            );
            let get = loader
                .fp()
                .get_physical_device_cooperative_matrix_properties_khr;
            let mut n = 0;
            get(ph, &mut n, std::ptr::null_mut()).result()?;
            let mut ms = vec![vk::CooperativeMatrixPropertiesKHR::default(); n as usize];
            get(ph, &mut n, ms.as_mut_ptr()).result()?;
            ensure!(
                ms.iter().any(|m| m.scope == vk::ScopeKHR::SUBGROUP
                    && (m.m_size, m.n_size, m.k_size) == (16, 16, 16)
                    && m.a_type == vk::ComponentTypeKHR::FLOAT16
                    && m.b_type == vk::ComponentTypeKHR::FLOAT16
                    && m.c_type == vk::ComponentTypeKHR::FLOAT32
                    && m.result_type == vk::ComponentTypeKHR::FLOAT32
                    && m.saturating_accumulation == 0),
                "16x16x16 FP16/FP32 matrix required"
            );
            let mut queues = vec![
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&[1.]),
            ];
            let copy = inst
                .get_physical_device_queue_family_properties(ph)
                .iter()
                .position(|p| {
                    p.queue_flags.contains(vk::QueueFlags::TRANSFER)
                        && !p
                            .queue_flags
                            .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .map(|i| i as u32)
                .filter(|_| prefetch && std::env::var_os("VSR_SYNC_ONLY").is_none());
            if let Some(i) = copy {
                queues.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(i)
                        .queue_priorities(&[1.]),
                );
            }
            let mut matrix =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .maintenance4(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .buffer_device_address(true)
                .vulkan_memory_model(true);
            let mut f11 =
                vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let mem = inst.get_physical_device_memory_properties(ph);
            let dev = inst.create_device(
                ph,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&[khr::cooperative_matrix::NAME.as_ptr()])
                    .enabled_features(&features)
                    .push_next(&mut f11)
                    .push_next(&mut f12)
                    .push_next(&mut f13)
                    .push_next(&mut matrix),
                None,
            )?;
            let queue = dev.get_device_queue(family, 0);
            let pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            let layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[
                    vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::COMPUTE,
                        offset: 0,
                        size: 128,
                    },
                ]),
                None,
            )?;
            let profile = if std::env::var_os("VSR_PROFILE").is_some() {
                let pool = dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(91),
                    None,
                )?;
                Some(Profile {
                    pool,
                    period: props.limits.timestamp_period as f64 * 1e-6,
                    labels: vec![],
                    times: Default::default(),
                })
            } else {
                None
            };
            let transfer = if let Some(i) = copy {
                let pool = dev.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(i)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;
                let cmd = dev.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )?[0];
                let ready = dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                Some(Prefetch {
                    families: [family, i],
                    queue: dev.get_device_queue(i, 0),
                    pool,
                    cmd,
                    ready,
                    current: Default::default(),
                    ahead: Default::default(),
                })
            } else {
                None
            };
            eprintln!("Dedicated transfer: {}", transfer.is_some());
            let mut s = Self {
                transfer,
                registers: false,
                profile,
                _entry: entry,
                inst,
                dev,
                mem,
                queue,
                pool,
                cmd,
                layout,
                pipes: vec![],
                bound: None,
                pages: Default::default(),
                allocated: [0; 2],
                host_mib: 22400,
                pending: vec![],
                ops: 0,
                calls: 0,
            };
            for (i, blob) in blobs.iter().enumerate() {
                let words = ash::util::read_spv(&mut Cursor::new(blob))?;
                let module = s.dev.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?;
                let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(32);
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut sub);
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage);
                let res = s
                    .dev
                    .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
                s.dev.destroy_shader_module(module, None);
                s.pipes.push(
                    res.map_err(|(_, e)| e)
                        .with_context(|| format!("Pipeline {i}"))?[0],
                );
            }
            s.begin()?;
            Ok(s)
        }
    }
    fn begin(&mut self) -> Result<()> {
        unsafe {
            self.dev.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if let Some(p) = &self.profile {
                self.dev.cmd_reset_query_pool(self.cmd, p.pool, 0, 91);
                self.dev.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    p.pool,
                    0,
                );
            }
            self.ops = 0;
            self.bound = None;
            Ok(())
        }
    }
    pub fn sync(&mut self) -> Result<()> {
        unsafe {
            if self.ops == 0 {
                return Ok(());
            }
            self.stamp();
            self.dev.end_command_buffer(self.cmd)?;
            self.dev.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                vk::Fence::null(),
            )?;
            self.dev.queue_wait_idle(self.queue)?;
            if let Some(p) = &mut self.profile {
                let mut values = [0u64; 91];
                self.dev.get_query_pool_results(
                    p.pool,
                    0,
                    &mut values[..=self.ops],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                for (i, k) in p.labels.drain(..).enumerate() {
                    let v = p.times.entry(k).or_default();
                    v.0 += 1;
                    v.1 += (values[i + 1] - values[i]) as f64 * p.period;
                }
            }
            self.pending.clear();
            self.begin()
        }
    }
    pub fn allocated(&self) -> [usize; 2] {
        self.allocated.map(|b| b / MIB)
    }
    pub fn alloc(&mut self, len: usize, host: bool) -> Result<Buf> {
        ensure!(len > 0 && len <= 1 << 30, "Invalid FP16 allocation {len}");
        let i = host as usize;
        if let Some(b) = self.pages[i].iter().find_map(|p| p.alloc(len)) {
            return Ok(b);
        }
        let quantum = if host && (40 * MIB..=52 * MIB).contains(&(len * 2)) {
            256
        } else {
            128
        };
        let size = (len * 2).next_multiple_of(quantum * MIB);
        let limit = if host {
            self.host_mib * MIB
        } else {
            6016 * MIB
        };
        if self.allocated[i] + size > limit {
            // The last decoder group can require larger contiguous tensors.
            // Ranges are reused in command order, but releasing whole VkBuffers
            // requires a completed submission and no live views.
            self.sync()?;
            if let Some(b) = self.pages[i].iter().find_map(|p| p.alloc(len)) {
                return Ok(b);
            }
            self.pages[i].retain(|p| {
                if self.allocated[i] + size <= limit || Rc::strong_count(p) != 1 {
                    return true;
                }
                debug_assert_eq!(p.free.borrow().as_slice(), &[(0, p.size)]);
                self.allocated[i] -= p.size;
                p.release(&self.dev);
                false
            });
        }
        ensure!(
            self.allocated[i] + size <= limit,
            "VSR pool bound, host={host} allocated={:?} MiB request={} MiB",
            self.allocated(),
            size / MIB
        );
        unsafe {
            use vk::{BufferUsageFlags as U, MemoryPropertyFlags as M};
            let flags =
                U::STORAGE_BUFFER | U::SHADER_DEVICE_ADDRESS | U::TRANSFER_SRC | U::TRANSFER_DST;
            let mut info = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(flags);
            if let Some(t) = &self.transfer {
                info = info
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&t.families);
            }
            let buffer = self.dev.create_buffer(&info, None)?;
            let req = self.dev.get_buffer_memory_requirements(buffer);
            let types = &self.mem.memory_types;
            let want = if host {
                M::HOST_VISIBLE | M::HOST_COHERENT
            } else {
                M::DEVICE_LOCAL
            };
            let index = (0..self.mem.memory_type_count)
                .filter(|&j| {
                    req.memory_type_bits & (1 << j) != 0
                        && types[j as usize].property_flags.contains(want)
                })
                .max_by_key(|&j| {
                    let f = types[j as usize].property_flags;
                    if host {
                        (!f.contains(M::DEVICE_LOCAL), f.contains(M::HOST_CACHED))
                    } else {
                        (!f.contains(M::HOST_VISIBLE), false)
                    }
                })
                .context("No compatible memory")?;
            let mut addr = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = self.dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index)
                    .push_next(&mut addr),
                None,
            )?;
            self.dev.bind_buffer_memory(buffer, memory, 0)?;
            let address = self
                .dev
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            let map = if host {
                self.dev
                    .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())?
                    .cast()
            } else {
                std::ptr::null_mut()
            };
            let page = Rc::new(Page {
                size,
                buffer,
                memory,
                address,
                map,
                free: RefCell::new(vec![(0, size)]),
            });
            let b = page.alloc(len).unwrap();
            self.pages[i].push(page);
            self.allocated[i] += size;
            Ok(b)
        }
    }
    fn stamp(&self) {
        if let Some(p) = &self.profile {
            unsafe {
                self.dev.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    p.pool,
                    self.ops as u32,
                );
            }
        }
    }
    fn barrier(&mut self) -> Result<()> {
        unsafe {
            if self.ops >= 90 {
                self.sync()?;
            }
            if self.ops != 0 {
                self.stamp();
            }
            if let Some(p) = &mut self.profile {
                p.labels.push([99, 0, 0, 0]);
            }
            let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            self.dev.cmd_pipeline_barrier(
                self.cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)],
                &[],
                &[],
            );
            self.ops += 1;
            Ok(())
        }
    }
    pub fn clear(&mut self, b: &Buf) -> Result<()> {
        ensure!(b.offset % 4 == 0 && b.len % 2 == 0, "Unaligned clear");
        self.barrier()?;
        unsafe {
            self.dev.cmd_fill_buffer(
                self.cmd,
                b.view.page.buffer,
                b.offset as u64,
                (b.len * 2) as u64,
                0,
            );
        }
        Ok(())
    }
    pub fn padded(&mut self, x: &Buf, required: usize) -> Result<Buf> {
        if x.offset + required * 2 <= x.view.offset + x.view.size {
            return Ok(x.clone());
        }
        let b = self.alloc(required, false)?.slice(0, x.len);
        self.copy(x, &b)?;
        Ok(b)
    }
    pub fn copy(&mut self, src: &Buf, dst: &Buf) -> Result<()> {
        ensure!(src.len == dst.len, "Copy length");
        self.barrier()?;
        if let Some(p) = &mut self.profile {
            p.labels.last_mut().unwrap()[1] = if !src.view.page.map.is_null() {
                1
            } else if !dst.view.page.map.is_null() {
                2
            } else {
                0
            };
        }
        unsafe {
            self.dev.cmd_copy_buffer(
                self.cmd,
                src.view.page.buffer,
                dst.view.page.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(src.offset as u64)
                    .dst_offset(dst.offset as u64)
                    .size((src.len * 2) as u64)],
            );
        }
        for b in [src, dst] {
            if !b.view.page.map.is_null() {
                self.pending.push(b.clone());
            }
        }
        Ok(())
    }
    pub fn prefetch(&mut self, weights: &[Buf]) -> Result<()> {
        unsafe {
            let Some(t) = self.transfer.as_ref() else {
                return Ok(());
            };
            if weights.is_empty() && t.ahead.is_empty() && t.current.is_empty() {
                return Ok(());
            }
            // The previous uses of the ranges about to be borrowed by the copy
            // queue must be complete. Only then can those ranges change queues.
            self.sync()?;
            let t = self.transfer.as_mut().unwrap();
            if !t.ahead.is_empty() {
                let ready = [t.ready];
                let wait = [vk::PipelineStageFlags::ALL_COMMANDS];
                self.dev.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&ready)
                        .wait_dst_stage_mask(&wait)],
                    vk::Fence::null(),
                )?;
                self.dev.queue_wait_idle(self.queue)?;
            }
            t.current = std::mem::take(&mut t.ahead);
            if weights.is_empty() {
                return Ok(());
            }
            let cmd = t.cmd;
            self.dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let mut ahead = std::collections::HashMap::new();
            for src in weights {
                let dst = self.alloc(src.len, false)?;
                self.dev.cmd_copy_buffer(
                    cmd,
                    src.view.page.buffer,
                    dst.view.page.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(src.offset as u64)
                        .dst_offset(dst.offset as u64)
                        .size((src.len * 2) as u64)],
                );
                ahead.insert(src.addr(), dst);
            }
            self.dev.end_command_buffer(cmd)?;
            let t = self.transfer.as_mut().unwrap();
            t.ahead = ahead;
            self.dev.queue_submit(
                t.queue,
                &[vk::SubmitInfo::default()
                    .command_buffers(&[cmd])
                    .signal_semaphores(&[t.ready])],
                vk::Fence::null(),
            )?;
            Ok(())
        }
    }
    pub fn device(&mut self, b: &Buf) -> Result<Buf> {
        if b.view.page.map.is_null() {
            return Ok(b.clone());
        }
        if let Some(x) = self
            .transfer
            .as_ref()
            .and_then(|q| q.current.get(&b.addr()))
        {
            ensure!(b.len == x.len, "Invalid prefetched weight");
            return Ok(x.clone());
        }
        let out = self.alloc(b.len, false)?;
        self.copy(b, &out)?;
        Ok(out)
    }
    pub fn upload(&mut self, bytes: &[u8]) -> Result<Buf> {
        ensure!(bytes.len().is_multiple_of(2), "Uneven upload");
        let mut h = self.alloc(bytes.len() / 2, true)?;
        h.host().copy_from_slice(bytes);
        self.device(&h)
    }
    pub fn read(&mut self, b: &Buf) -> Result<Vec<u8>> {
        let mut h = self.alloc(b.len, true)?;
        self.copy(b, &h)?;
        self.sync()?;
        Ok(h.host().to_vec())
    }
    pub fn run(&mut self, id: usize, bufs: &[u64], args: &[u32], groups: [usize; 3]) -> Result<()> {
        ensure!(
            groups.iter().all(|&n| (1..=65535).contains(&n)),
            "Dispatch overflow {id}: {groups:?}"
        );
        let mut pc = [0u64; 16];
        pc[..bufs.len()].copy_from_slice(bufs);
        bytemuck::cast_slice_mut::<_, u32>(&mut pc)[16..16 + args.len()].copy_from_slice(args);
        self.barrier()?;
        unsafe {
            if let Some(p) = &mut self.profile {
                let k = if id == 0 || id == 18 {
                    [0, args[0], args[1], args[2]]
                } else if matches!(id, 5 | 6 | 14 | 15 | 19 | 20) {
                    [id as u32, args[5], args[2], args[6]]
                } else if matches!(id, 2 | 7 | 8 | 10) {
                    [id as u32, args[1], 0, 0]
                } else {
                    [id as u32, 0, 0, 0]
                };
                *p.labels.last_mut().unwrap() = k;
            }
            if self.bound != Some(id) {
                self.dev.cmd_bind_pipeline(
                    self.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipes[id],
                );
                self.bound = Some(id);
            }
            self.dev.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&pc),
            );
            self.dev
                .cmd_dispatch(self.cmd, groups[0] as _, groups[1] as _, groups[2] as _);
        }
        self.calls += 1;
        Ok(())
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            if let Some(p) = self.profile.take() {
                for (k, (n, ms)) in p.times {
                    eprintln!("profile {k:?} n={n} ms={ms:.4}");
                }
                self.dev.destroy_query_pool(p.pool, None);
            }
            if let Some(t) = &self.transfer {
                self.dev.destroy_semaphore(t.ready, None);
                self.dev.destroy_command_pool(t.pool, None);
            }
            self.dev.destroy_command_pool(self.pool, None);
            for p in self.pipes.drain(..) {
                self.dev.destroy_pipeline(p, None);
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
            for p in self.pages.iter().flatten() {
                p.release(&self.dev);
            }
            self.dev.destroy_device(None);
            self.inst.destroy_instance(None);
        }
    }
}
