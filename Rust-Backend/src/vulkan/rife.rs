//! DirectML 与 Vulkan 只共享三块 FP32 NCHW 张量。GPU 执行完以后再移交所有权。
use super::*;
use crate::{Args, graphs, linalg, video::Source};
use ort::{
    AsPointer, Error,
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{IoBinding, Session},
    sys::OrtDmlApi,
    value::{Tensor, TensorRefMut},
};
use std::{
    ffi::{CString, c_void},
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
};
use windows::{
    Win32::Graphics::{
        Direct3D12::*,
        Dxgi::{CreateDXGIFactory1, IDXGIFactory1},
    },
    core::{Interface, PCWSTR},
};

fn memory() -> ort::Result<MemoryInfo> {
    MemoryInfo::new(
        AllocationDevice::DIRECTML,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )
}

struct Shared {
    api: &'static OrtDmlApi,
    allocation: *mut c_void,
    resource: ID3D12Resource,
}
impl Drop for Shared {
    fn drop(&mut self) {
        // 所有 ORT 绑定先销毁，随后释放 DML 包装，最后释放 D3D12 引用。
        unsafe {
            let _ = Error::result_from_status((self.api.FreeGPUAllocation)(self.allocation));
        }
    }
}

pub(super) struct Rife {
    bindings: [IoBinding; 2],
    frames: [Shared; 3],
    session: Session,
    size: usize,
    shape: [usize; 2],
}

impl Rife {
    pub fn open(gpu: &Compute, ph: vk::PhysicalDevice, opt: &Args, s: &Source) -> Result<Self> {
        let w = s.w.next_multiple_of(64);
        let h = s.h.next_multiple_of(64);
        let size = w * h * 12;
        // 枚举顺序不保证相同，先匹配 LUID，再从会话的 DML 分配器取得同一个 D3D12 设备。
        unsafe {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            gpu.instance.get_physical_device_properties2(
                ph,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
            );
            ensure!(id.device_luid_valid != 0, "Missing Vulkan LUID");
            let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
            let index = (0..)
                .map_while(|i| factory.EnumAdapters1(i).ok())
                .position(|a| {
                    let Ok(info) = a.GetDesc1() else { return false };
                    let luid = info.AdapterLuid;
                    [luid.LowPart.to_le_bytes(), luid.HighPart.to_le_bytes()].concat()
                        == id.device_luid
                })
                .context("No matching DirectML adapter")?;
            let session =
                graphs::Graph::rife_gpu(opt.rife.as_ref().unwrap(), s.w, s.h, index as i32)?;
            let mut api = ptr::null();
            Error::result_from_status((ort::api().GetExecutionProviderApi)(
                c"DML".as_ptr(),
                0,
                &mut api,
            ))?;
            let api = api
                .cast::<OrtDmlApi>()
                .as_ref()
                .context("DirectML API unavailable")?;
            let mut alloc = Allocator::new(&session, memory()?)?;
            let mut test = Tensor::<f32>::new(&alloc, [1usize, 1, 64, 64])?;
            let mut resource = ptr::null_mut();
            Error::result_from_status((api.GetD3D12ResourceFromAllocation)(
                alloc.ptr_mut(),
                test.data_ptr_mut(),
                &mut resource,
            ))?;
            ensure!(!resource.is_null(), "Missing DML resource");
            let test_resource = ID3D12Resource::from_raw(resource);
            let mut dev: Option<ID3D12Device> = None;
            test_resource.GetDevice(&mut dev)?;
            let dev = dev.context("Missing DML device")?;
            let new_frame = || -> Result<Shared> {
                let resource = linalg::buffer(&dev, size, D3D12_HEAP_TYPE_DEFAULT, true)?;
                let mut allocation = ptr::null_mut();
                Error::result_from_status((api.CreateGPUAllocationFromD3DResource)(
                    resource.as_raw(),
                    &mut allocation,
                ))?;
                ensure!(!allocation.is_null(), "DML allocation failed");
                Ok(Shared {
                    api,
                    allocation,
                    resource,
                })
            };
            let frames = [new_frame()?, new_frame()?, new_frame()?];
            let bind = |i: usize| -> Result<IoBinding> {
                let mut binding = session.create_binding()?;
                let tensor = |j: usize| {
                    TensorRefMut::<f32>::from_raw(
                        memory()?,
                        frames[j].allocation,
                        [1, 3, h, w].into(),
                    )
                };
                binding.bind_input(session.inputs()[0].name(), &*tensor(i)?)?;
                binding.bind_input(session.inputs()[1].name(), &*tensor(1 - i)?)?;
                // 经过验证的补帧图只有一个等尺寸输出。BindOutput 持有绑定值的引用。
                let name = CString::new(session.outputs()[0].name())?;
                let out = tensor(2)?;
                Error::result_from_status((ort::api().BindOutput)(
                    binding.ptr_mut(),
                    name.as_ptr(),
                    out.ptr(),
                ))?;
                if opt.factor == 2 {
                    binding.bind_input(
                        session.inputs()[2].name(),
                        &Tensor::from_array(([1, 1, h, w], vec![0.5f32; w * h]))?,
                    )?;
                }
                Ok(binding)
            };
            Ok(Self {
                bindings: [bind(0)?, bind(1)?],
                session,
                frames,
                size,
                shape: [w, h],
            })
        }
    }
    pub fn run(&mut self, idx: usize, step: usize, factor: usize) -> Result<()> {
        let binding = &mut self.bindings[idx];
        if factor > 2 {
            let [w, h] = self.shape;
            let time =
                Tensor::from_array(([1, 1, h, w], vec![step as f32 / factor as f32; w * h]))?;
            binding.bind_input(self.session.inputs()[2].name(), &time)?;
        }
        self.session.run_binding(binding)?;
        binding.synchronize_outputs()?;
        Ok(())
    }
    pub fn import(&self, gpu: &mut Compute, frame: usize) -> Result<()> {
        let resource = &self.frames[frame].resource;
        let kind = vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE;
        let size = self.size as u64;
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            resource.GetDevice(&mut dev)?;
            let device = dev.context("Missing DML device")?;
            let handle = OwnedHandle::from_raw_handle(
                device
                    .CreateSharedHandle(resource, None, 0x10000000, PCWSTR::null())?
                    .0,
            );
            let raw = handle.as_raw_handle() as isize;
            let win = khr::external_memory_win32::Device::new(&gpu.instance, &gpu.dev);
            let mut props = vk::MemoryWin32HandlePropertiesKHR::default();
            win.get_memory_win32_handle_properties(kind, raw, &mut props)?;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let desc = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .push_next(&mut external);
            let buffer = gpu.dev.create_buffer(&desc, None)?;
            gpu.buffers.push(Buffer {
                buffer,
                memory: Default::default(),
                mapped: ptr::null_mut(),
                size,
            });
            let req = gpu.dev.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & props.memory_type_bits;
            ensure!(bits != 0, "No compatible D3D12 memory type");
            let allocation = device.GetResourceAllocationInfo(0, &[resource.GetDesc()]);
            ensure!(
                allocation.SizeInBytes >= req.size,
                "Incompatible buffer alignment"
            );
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(kind)
                .handle(raw);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(allocation.SizeInBytes)
                .memory_type_index(bits.trailing_zeros())
                .push_next(&mut dedicated)
                .push_next(&mut import);
            let memory = gpu.dev.allocate_memory(&alloc, None)?;
            gpu.buffers.last_mut().unwrap().memory = memory;
            gpu.dev.bind_buffer_memory(buffer, memory, 0)?;
        }
        Ok(())
    }
}

pub(super) fn handoff(
    gpu: &Compute,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    family: u32,
    access: vk::AccessFlags,
    release: bool,
) {
    use vk::PipelineStageFlags as S;
    let b = vk::BufferMemoryBarrier::default()
        .buffer(buffer)
        .size(vk::WHOLE_SIZE);
    let (b, src, dst) = if release {
        (
            b.src_access_mask(access)
                .src_queue_family_index(family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL),
            S::COMPUTE_SHADER,
            S::BOTTOM_OF_PIPE,
        )
    } else {
        (
            b.dst_access_mask(access)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(family),
            S::TOP_OF_PIPE,
            S::COMPUTE_SHADER,
        )
    };
    unsafe {
        gpu.dev
            .cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &[], &[b], &[]);
    }
}

impl Compute {
    pub(super) fn record_inputs(
        &mut self,
        sets: &[vk::DescriptorSet],
        family: u32,
        s: &Source,
    ) -> Result<()> {
        self.pipeline(shader!("RIFE"), false)?;
        for i in 0..2 {
            let cmd = self.more[2 + i];
            let buf = self.buffers[8 + i].buffer;
            let d = &self.dev;
            let bind = vk::PipelineBindPoint::COMPUTE;
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                handoff(self, cmd, buf, family, vk::AccessFlags::SHADER_WRITE, false);
                d.cmd_bind_pipeline(cmd, bind, *self.pipelines.last().unwrap());
                d.cmd_bind_descriptor_sets(cmd, bind, self.layout, 0, &[sets[6 + i]], &[]);
                d.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&[s.w as u32, s.h as u32]),
                );
                d.cmd_dispatch(
                    cmd,
                    s.w.div_ceil(64) as u32 * 4,
                    s.h.div_ceil(64) as u32 * 4,
                    1,
                );
                handoff(self, cmd, buf, family, vk::AccessFlags::SHADER_WRITE, true);
                d.end_command_buffer(cmd)?;
            }
        }
        Ok(())
    }
}
