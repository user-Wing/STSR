//! Native Vulkan RIFE 4.26 Heavy inference (FP16 storage/weights, FP32 accumulation).
//!
//! One workspace engine is bound to a maximum padded shape (multiple of 64).
//! `run(w, h, ..)` uses the first `w*h` elements of every buffer, so smaller
//! tile shapes reuse the same resources without recompilation.
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use anyhow::{Context, Result, ensure};
use ash::{Device, Entry, Instance, vk};
use std::{
    collections::HashMap,
    ffi::CStr,
    fs,
    path::Path,
    ptr,
};

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")).as_slice()
    };
}

const NBUF: usize = 22;
const B_IMG0: usize = 0;
const B_IMG1: usize = 1;
const B_OUT: usize = 2;
const B_F0: usize = 3;
const B_F1: usize = 4;
const B_WF0: usize = 5;
const B_WF1: usize = 6;
const B_W0: usize = 7;
const B_W1: usize = 8;
const B_FEAT: usize = 9;
const B_TMP_S: usize = 10;
const B_TMP_F: usize = 11;
const B_COMP: usize = 12;
const B_FLOW: usize = 13;
const B_MASK: usize = 14;
const B_H0: usize = 15;
const B_H1: usize = 16;
const B_C0: usize = 17;
const B_A: usize = 18;
const B_B: usize = 19;
const B_W: usize = 20;
const B_P: usize = 21;

const P_CONV1: usize = 0;
const P_CONV2: usize = 1;
const P_DECONV: usize = 2;
const P_PS: usize = 3;
const P_RESIZE: usize = 4;
const P_COMPOSE0: usize = 5;
const P_COMPOSE: usize = 6;
const P_WARP: usize = 7;
const P_EXTRACT: usize = 8;
const P_FUSE: usize = 9;
const P_COMPOSE1: usize = 10;
const P_WARP2: usize = 11;
const P_FUSEWARP: usize = 12;
const P_RE: usize = 13;
const P_DECONV4: usize = 14;

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: *mut u8,
}

#[derive(Clone, Copy)]
struct Layer {
    w: u32,
    b: u32,
    beta: u32,
}

#[derive(Clone, Copy)]
struct BlockWeights {
    c: usize,
    conv0a: (u32, u32),
    conv0b: (u32, u32),
    res: [Layer; 8],
    deconv: (u32, u32),
}

enum Kind {
    Conv {
        s2: bool,
        cin: usize,
        cout: usize,
        flags: u32,
        w_off: u32,
        p_off: u32,
        beta_off: u32,
        div_in: usize,
        div_out: usize,
    },
    Deconv {
        cin: usize,
        cout: usize,
        w_off: u32,
        p_off: u32,
        div_in: usize,
        div_out: usize,
    },
    Ps {
        cin: usize,
        w_off: u32,
        p_off: u32,
        div_out: usize,
    },
    Resize {
        in_div: usize,
    },
    Compose0 {
        f: usize,
    },
    Compose {
        scale: usize,
        f: usize,
    },
    Compose1 {
        f: usize,
    },
    ResizeExtract {
        in_div: usize,
        scale: usize,
        first: bool,
    },
    Warp2 {
        c: usize,
    },
    FuseWarp,
    Warp {
        c: usize,
        flow_off: u32,
    },
    Extract {
        scale: usize,
        first: bool,
    },
    Fuse,
}

struct OpSpec {
    pipe: usize,
    bufs: [usize; 8],
    kind: Kind,
}

struct Op {
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
    kind: Kind,
}

pub struct RifeNet {
    _entry: Entry,
    instance: Instance,
    dev: Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    pipelines: Vec<vk::Pipeline>,
    bufs: Vec<GpuBuffer>,
    ops: Vec<Op>,
    queries: vk::QueryPool,
    timestamp_period: f32,
    cache: HashMap<(usize, usize, u32), vk::CommandBuffer>,
    max_w: usize,
    max_h: usize,
}

fn create_device(
    adapter: usize,
) -> Result<(
    Entry,
    Instance,
    Device,
    vk::Queue,
    u32,
    vk::PhysicalDevice,
    vk::PhysicalDeviceMemoryProperties,
)> {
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
        let name = CStr::from_ptr(info.device_name.as_ptr()).to_string_lossy();
        let mut f16 = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(true)
            .uniform_and_storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .shader_subgroup_extended_types(true);
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let req = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .push_next(&mut f16)
            .push_next(&mut f12);
        let dev = instance.create_device(ph, &req, None)?;
        let queue = dev.get_device_queue(family, 0);
        let mem = instance.get_physical_device_memory_properties(ph);
        eprintln!(
            "Vulkan RIFE device: {name} family={family} storage16={} fp16={}",
            f16.storage_buffer16_bit_access != 0,
            f12.shader_float16 != 0
        );
        ensure!(
            info.limits.max_storage_buffer_range as u64 >= 256 * 1024 * 1024,
            "Vulkan device storage buffer range too small for RIFE workspace"
        );
        Ok((entry, instance, dev, queue, family, ph, mem))
    }
}

fn find_memory(
    mem: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
) -> Result<u32> {
    use vk::MemoryPropertyFlags as F;
    let need = F::HOST_VISIBLE | F::HOST_COHERENT;
    let mut best: Option<(u32, u32)> = None;
    for (i, ty) in mem.memory_types.iter().enumerate().take(mem.memory_type_count as usize) {
        if req.memory_type_bits & (1 << i) == 0 || !ty.property_flags.contains(need) {
            continue;
        }
        let mut score = 0u32;
        if ty.property_flags.contains(F::HOST_CACHED) {
            score += 10;
        }
        if ty.property_flags.contains(F::DEVICE_LOCAL) {
            score += 1;
        }
        if best.is_none_or(|(_, s)| score > s) {
            best = Some((i as u32, score));
        }
    }
    best.map(|(i, _)| i).context("No host-visible coherent Vulkan memory")
}

fn create_buffer(
    dev: &Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    size: usize,
) -> Result<GpuBuffer> {
    unsafe {
        let size = size.max(16);
        let buffer = dev.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                ),
            None,
        )?;
        let req = dev.get_buffer_memory_requirements(buffer);
        let index = find_memory(mem, req)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index);
        let memory = dev.allocate_memory(&alloc, None)?;
        dev.bind_buffer_memory(buffer, memory, 0)?;
        let mapped = dev.map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())?.cast();
        Ok(GpuBuffer {
            buffer,
            memory,
            size: size as u64,
            mapped,
        })
    }
}

fn conv_off(wo: &mut u32, po: &mut u32, cin: u32, cout: u32, deconv: bool) -> (u32, u32) {
    let w = *wo;
    *wo += cin * cout * if deconv { 16 } else { 9 };
    let b = *po;
    *po += cout;
    (w, b)
}

fn kind_name(kind: &Kind) -> &'static str {
    match kind {
        Kind::Conv { s2: false, flags, .. } if flags & 4 != 0 => "conv_res",
        Kind::Conv { s2: false, .. } => "conv_s1",
        Kind::Conv { s2: true, .. } => "conv_s2",
        Kind::Deconv { .. } => "deconv_head",
        Kind::Ps { .. } => "deconv_ps",
        Kind::Resize { .. } => "resize",
        Kind::Compose0 { .. } => "compose0",
        Kind::Compose { .. } => "compose",
        Kind::Compose1 { .. } => "compose1",
        Kind::ResizeExtract { .. } => "resize_extract",
        Kind::Warp2 { .. } => "warp2",
        Kind::FuseWarp => "fuse_warp",
        Kind::Warp { c: 3, .. } => "warp3",
        Kind::Warp { .. } => "warp16",
        Kind::Extract { .. } => "extract",
        Kind::Fuse => "fuse",
    }
}

fn build_ops(
    e0: (u32, u32),
    e1: (u32, u32),
    e2: (u32, u32),
    e3: (u32, u32),
    blocks: &[BlockWeights; 5],
    scales: [usize; 5],
    f: usize,
) -> Vec<OpSpec> {
    let mut ops: Vec<OpSpec> = Vec::new();
    let conv = |ops: &mut Vec<OpSpec>,
                s2: bool,
                x: usize,
                y: usize,
                w: usize,
                p: usize,
                cin: usize,
                cout: usize,
                flags: u32,
                w_off: u32,
                p_off: u32,
                beta_off: u32,
                div_in: usize,
                div_out: usize| {
        ops.push(OpSpec {
            pipe: if s2 { P_CONV2 } else { P_CONV1 },
            bufs: [x, w, p, y, 0, 0, 0, 0],
            kind: Kind::Conv {
                s2,
                cin,
                cout,
                flags,
                w_off,
                p_off,
                beta_off,
                div_in,
                div_out,
            },
        });
    };
    let deconv = |ops: &mut Vec<OpSpec>,
                  x: usize,
                  y: usize,
                  w: usize,
                  p: usize,
                  cin: usize,
                  cout: usize,
                  w_off: u32,
                  p_off: u32,
                  div_in: usize,
                  div_out: usize| {
        ops.push(OpSpec {
            pipe: if cout == 4 { P_DECONV4 } else { P_DECONV },
            bufs: [x, w, p, y, 0, 0, 0, 0],
            kind: Kind::Deconv {
                cin,
                cout,
                w_off,
                p_off,
                div_in,
                div_out,
            },
        });
    };
    let ps = |ops: &mut Vec<OpSpec>,
              x: usize,
              y: usize,
              w: usize,
              p: usize,
              cin: usize,
              w_off: u32,
              p_off: u32,
              div_out: usize| {
        ops.push(OpSpec {
            pipe: P_PS,
            bufs: [x, w, p, y, 0, 0, 0, 0],
            kind: Kind::Ps {
                cin,
                w_off,
                p_off,
                div_out,
            },
        });
    };
    let resize = |ops: &mut Vec<OpSpec>, x: usize, y: usize, in_div: usize| {
        ops.push(OpSpec {
            pipe: P_RESIZE,
            bufs: [x, y, 0, 0, 0, 0, 0, 0],
            kind: Kind::Resize { in_div },
        });
    };
    let warp = |ops: &mut Vec<OpSpec>, x: usize, y: usize, c: usize, off: u32| {
        ops.push(OpSpec {
            pipe: P_WARP,
            bufs: [x, B_FLOW, y, 0, 0, 0, 0, 0],
            kind: Kind::Warp { c, flow_off: off },
        });
    };
    let extract = |ops: &mut Vec<OpSpec>, tmp: usize, scale: usize, first: bool| {
        ops.push(OpSpec {
            pipe: P_EXTRACT,
            bufs: [tmp, B_FLOW, B_MASK, B_FEAT, 0, 0, 0, 0],
            kind: Kind::Extract { scale, first },
        });
    };
    let compose0 = |ops: &mut Vec<OpSpec>| {
        ops.push(OpSpec {
            pipe: P_COMPOSE0,
            bufs: [B_IMG0, B_IMG1, B_F0, B_F1, B_COMP, 0, 0, 0],
            kind: Kind::Compose0 { f },
        });
    };
    let compose = |ops: &mut Vec<OpSpec>, scale: usize| {
        if scale == 1 {
            ops.push(OpSpec {
                pipe: P_COMPOSE1,
                bufs: [B_W0, B_W1, B_WF0, B_WF1, B_MASK, B_FEAT, B_FLOW, B_COMP],
                kind: Kind::Compose1 { f },
            });
        } else {
            ops.push(OpSpec {
                pipe: P_COMPOSE,
                bufs: [B_W0, B_W1, B_WF0, B_WF1, B_MASK, B_FEAT, B_FLOW, B_COMP],
                kind: Kind::Compose { scale, f },
            });
        }
    };
    let re = |ops: &mut Vec<OpSpec>, in_div: usize, scale: usize, first: bool| {
        ops.push(OpSpec {
            pipe: P_RE,
            bufs: [B_TMP_S, B_FLOW, B_MASK, B_FEAT, 0, 0, 0, 0],
            kind: Kind::ResizeExtract {
                in_div,
                scale,
                first,
            },
        });
    };
    let warp2 = |ops: &mut Vec<OpSpec>, a: usize, b: usize, y0: usize, y1: usize, c: usize| {
        ops.push(OpSpec {
            pipe: P_WARP2,
            bufs: [a, b, B_FLOW, y0, y1, 0, 0, 0],
            kind: Kind::Warp2 { c },
        });
    };

    // Head encode for img0 -> f0 and img1 -> f1.
    for (img, fb) in [(B_IMG0, B_F0), (B_IMG1, B_F1)] {
        conv(&mut ops, true, img, B_H0, B_W, B_P, 3, 16, 2, e0.0, e0.1, 0, 1, 2);
        conv(&mut ops, false, B_H0, B_H1, B_W, B_P, 16, 16, 2, e1.0, e1.1, 0, 2, 2);
        conv(&mut ops, false, B_H1, B_H0, B_W, B_P, 16, 16, 2, e2.0, e2.1, 0, 2, 2);
        deconv(&mut ops, B_H0, fb, B_W, B_P, 16, f, e3.0, e3.1, 2, 1);
    }

    // Block 0, scale 16, input 39 channels.
    {
        let b = &blocks[0];
        let c = b.c;
        let s = scales[0];
        compose0(&mut ops);
        conv(&mut ops, true, B_COMP, B_C0, B_W, B_P, 7 + 2 * f, c / 2, 2, b.conv0a.0, b.conv0a.1, 0, s, 2 * s);
        conv(&mut ops, true, B_C0, B_A, B_W, B_P, c / 2, c, 2, b.conv0b.0, b.conv0b.1, 0, 2 * s, 4 * s);
        for r in 0..8 {
            let (x, y) = if r % 2 == 0 { (B_A, B_B) } else { (B_B, B_A) };
            let l = &b.res[r];
            conv(&mut ops, false, x, y, B_W, B_P, c, c, 6, l.w, l.b, l.beta, 4 * s, 4 * s);
        }
        ps(&mut ops, B_A, B_TMP_S, B_W, B_P, c, b.deconv.0, b.deconv.1, s);
        re(&mut ops, s, s, true);
        warp2(&mut ops, B_IMG0, B_IMG1, B_W0, B_W1, 3);
    }

    // Blocks 1..4.
    for i in 1..5 {
        let b = &blocks[i];
        let c = b.c;
        let s = scales[i];
        warp2(&mut ops, B_F0, B_F1, B_WF0, B_WF1, f);
        compose(&mut ops, s);
        conv(&mut ops, true, B_COMP, B_C0, B_W, B_P, 20 + 2 * f, c / 2, 2, b.conv0a.0, b.conv0a.1, 0, s, 2 * s);
        conv(&mut ops, true, B_C0, B_A, B_W, B_P, c / 2, c, 2, b.conv0b.0, b.conv0b.1, 0, 2 * s, 4 * s);
        for r in 0..8 {
            let (x, y) = if r % 2 == 0 { (B_A, B_B) } else { (B_B, B_A) };
            let l = &b.res[r];
            conv(&mut ops, false, x, y, B_W, B_P, c, c, 6, l.w, l.b, l.beta, 4 * s, 4 * s);
        }
        ps(&mut ops, B_A, B_TMP_S, B_W, B_P, c, b.deconv.0, b.deconv.1, s);
        re(&mut ops, s, s, false);
        if i < 4 {
            warp2(&mut ops, B_IMG0, B_IMG1, B_W0, B_W1, 3);
        }
    }
    ops.push(OpSpec {
        pipe: P_FUSEWARP,
        bufs: [B_IMG0, B_IMG1, B_FLOW, B_MASK, B_OUT, 0, 0, 0],
        kind: Kind::FuseWarp,
    });
    ops
}

impl RifeNet {
    pub fn open(weights_path: &Path, max_w: usize, max_h: usize) -> Result<Self> {
        ensure!(
            max_w.is_multiple_of(64) && max_h.is_multiple_of(64),
            "RifeNet max shape must be multiples of 64"
        );
        let raw = fs::read(weights_path)
            .with_context(|| format!("Cannot read {}", weights_path.display()))?;
        ensure!(
            raw.len() >= 20 && (&raw[..8] == b"RIFEVK01" || &raw[..8] == b"RIFEVK02"),
            "Invalid RIFE Vulkan weight file"
        );
        let is_v2 = &raw[..8] == b"RIFEVK02";
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let (variant, nw, np, data_off) = if is_v2 {
            ensure!(raw.len() >= 24, "Truncated RIFE Vulkan weight header");
            (
                u32::from_le_bytes(raw[12..16].try_into().unwrap()),
                u32::from_le_bytes(raw[16..20].try_into().unwrap()),
                u32::from_le_bytes(raw[20..24].try_into().unwrap()),
                24usize,
            )
        } else {
            (
                0u32,
                u32::from_le_bytes(raw[12..16].try_into().unwrap()),
                u32::from_le_bytes(raw[16..20].try_into().unwrap()),
                20usize,
            )
        };
        ensure!(version == 1, "Unsupported RIFE Vulkan weight version {version}");
        ensure!(variant <= 1, "Unsupported RIFE Vulkan weight variant {variant}");
        let f = if variant == 0 { 16usize } else { 4usize };
        ensure!(
            raw.len() == data_off + nw as usize * 2 + np as usize * 4,
            "RIFE Vulkan weight file size mismatch"
        );

        // Weight/param offsets in the exact export order.
        let mut wo = 0u32;
        let mut po = 0u32;
        let e0 = conv_off(&mut wo, &mut po, 3, 16, false);
        let e1 = conv_off(&mut wo, &mut po, 16, 16, false);
        let e2 = conv_off(&mut wo, &mut po, 16, 16, false);
        let e3 = conv_off(&mut wo, &mut po, 16, f as u32, true);
        let cs = [192u32, 128, 96, 64, 32];
        let ins = [7u32 + 2 * f as u32, 20 + 2 * f as u32, 20 + 2 * f as u32, 20 + 2 * f as u32, 20 + 2 * f as u32];
        let mut blocks_vec = Vec::new();
        for i in 0..5 {
            let c = cs[i];
            let a = conv_off(&mut wo, &mut po, ins[i], c / 2, false);
            let b = conv_off(&mut wo, &mut po, c / 2, c, false);
            let mut res = Vec::new();
            for _ in 0..8 {
                let (w, bias) = conv_off(&mut wo, &mut po, c, c, false);
                let beta = po;
                po += c;
                res.push((w, bias, beta));
            }
            let deconv = conv_off(&mut wo, &mut po, c, 52, true);
            let mut res_arr = [Layer { w: 0, b: 0, beta: 0 }; 8];
            for r in 0..8 {
                res_arr[r] = Layer { w: res[r].0, b: res[r].1, beta: res[r].2 };
            }
            blocks_vec.push(BlockWeights {
                c: c as usize,
                conv0a: a,
                conv0b: b,
                res: res_arr,
                deconv,
            });
        }
        ensure!(wo == nw && po == np, "RIFE Vulkan weight/param offset mismatch: {wo}/{po} vs {nw}/{np}");
        let blocks: [BlockWeights; 5] = blocks_vec.try_into().ok().unwrap();
        let specs = build_ops(e0, e1, e2, e3, &blocks, [16, 8, 4, 2, 1], f);

        let (entry, instance, dev, queue, family, ph, mem) = create_device(0)?;
        unsafe {
            let w = max_w;
            let h = max_h;
            let cap = |c: usize| w * h * c;
            let half = |c: usize| (w / 2) * (h / 2) * c;
            let mut c0_max = 0usize;
            let mut ab_max = 0usize;
            for i in 0..5 {
                let c = cs[i] as usize;
                let s = [16usize, 8, 4, 2, 1][i];
                c0_max = c0_max.max((w / (2 * s)) * (h / (2 * s)) * (c / 2));
                ab_max = ab_max.max((w / (4 * s)) * (h / (4 * s)) * c);
            }
            let sizes: [usize; NBUF] = [
                cap(3) * 2,
                cap(3) * 2,
                cap(3) * 2,
                cap(f) * 2,
                cap(f) * 2,
                cap(f) * 2,
                cap(f) * 2,
                cap(3) * 2,
                cap(3) * 2,
                cap(8) * 2,
                cap(13) * 2,
                cap(13) * 2,
                cap(52) * 2,
                cap(4) * 4,
                cap(1) * 4,
                half(16) * 2,
                half(16) * 2,
                c0_max * 2,
                ab_max * 2,
                ab_max * 2,
                nw as usize * 2,
                np as usize * 4,
            ];
            let mut bufs = Vec::with_capacity(NBUF);
            for &size in &sizes {
                bufs.push(create_buffer(&dev, &mem, size)?);
            }
            // Upload weights and params.
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr().add(data_off), bufs[B_W].mapped, nw as usize * 2);
                ptr::copy_nonoverlapping(
                    raw.as_ptr().add(data_off + nw as usize * 2),
                    bufs[B_P].mapped,
                    np as usize * 4,
                );
            }

            let compute = vk::ShaderStageFlags::COMPUTE;
            let bindings: Vec<_> = (0..8u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(compute)
                })
                .collect();
            let dsl = dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let range = [vk::PushConstantRange::default().stage_flags(compute).size(64)];
            let layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&range),
                None,
            )?;
            let pool_sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 8 * specs.len() as u32,
            }];
            let pool = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(specs.len() as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            let sets = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&vec![dsl; specs.len()]),
            )?;
            for (spec, &set) in specs.iter().zip(&sets) {
                for b in 0..8 {
                    let buf = &bufs[spec.bufs[b]];
                    let info = [vk::DescriptorBufferInfo::default()
                        .buffer(buf.buffer)
                        .range(buf.size)];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info);
                    dev.update_descriptor_sets(&[write], &[]);
                }
            }
            let codes = [
                spv!("RVK_CONV1"),
                spv!("RVK_CONV2"),
                spv!("RVK_DECONV"),
                spv!("RVK_PS"),
                spv!("RVK_RESIZE"),
                spv!("RVK_COMPOSE0"),
                spv!("RVK_COMPOSE"),
                spv!("RVK_WARP"),
                spv!("RVK_EXTRACT"),
                spv!("RVK_FUSE"),
                spv!("RVK_COMPOSE1"),
                spv!("RVK_WARP2"),
                spv!("RVK_FUSE_WARP"),
                spv!("RVK_RESIZE_EXTRACT"),
                spv!("RVK_DECONV4"),
            ];
            let mut pipelines = Vec::with_capacity(codes.len());
            for code in codes {
                let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
                let module = dev.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(compute)
                    .module(module)
                    .name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage);
                let result = dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
                dev.destroy_shader_module(module, None);
                pipelines.push(result.map_err(|(_, e)| e)?[0]);
            }
            let command_pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmds = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .command_buffer_count(1),
            )?;
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let ops: Vec<Op> = specs
                .into_iter()
                .zip(sets)
                .map(|(s, set)| Op {
                    pipeline: pipelines[s.pipe],
                    set,
                    kind: s.kind,
                })
                .collect();
            let timestamp_period = instance.get_physical_device_properties(ph).limits.timestamp_period;
            let queries = dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(ops.len() as u32 + 1),
                None,
            )?;
            Ok(Self {
                _entry: entry,
                instance,
                dev,
                queue,
                command_pool,
                cmd: cmds[0],
                fence,
                dsl,
                layout,
                pool,
                pipelines,
                bufs,
                ops,
                queries,
                timestamp_period,
                cache: HashMap::new(),
                max_w,
                max_h,
            })
        }
    }

    pub fn max_shape(&self) -> (usize, usize) {
        (self.max_w, self.max_h)
    }

    unsafe fn record_cmd(
        &self,
        cmd: vk::CommandBuffer,
        w: usize,
        h: usize,
        t: f32,
        profile: bool,
    ) -> Result<()> {
        let dev = &self.dev;
        let compute = vk::ShaderStageFlags::COMPUTE;
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        dev.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        let barrier = |src, dst, from, to| {
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst);
            dev.cmd_pipeline_barrier(
                cmd,
                from,
                to,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        };
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        barrier(
            A::HOST_WRITE,
            A::SHADER_READ | A::SHADER_WRITE,
            S::HOST,
            S::COMPUTE_SHADER,
        );
        if profile {
            dev.cmd_reset_query_pool(cmd, self.queries, 0, self.ops.len() as u32 + 1);
            dev.cmd_write_timestamp(cmd, S::TOP_OF_PIPE, self.queries, 0);
        }
        for (oi, op) in self.ops.iter().enumerate() {
            let mut pc = [0u32; 16];
            let grid = match &op.kind {
                Kind::Conv {
                    s2,
                    cin,
                    cout,
                    flags,
                    w_off,
                    p_off,
                    beta_off,
                    div_in,
                    div_out,
                } => {
                    let ow = w / div_out;
                    let oh = h / div_out;
                    pc[0] = ow as u32;
                    pc[1] = oh as u32;
                    pc[2] = *cin as u32;
                    pc[3] = *cout as u32;
                    pc[4] = *flags;
                    pc[5] = *w_off;
                    pc[6] = *p_off;
                    pc[7] = *beta_off;
                    pc[8] = (w / div_in) as u32;
                    pc[9] = (h / div_in) as u32;
                    let _ = s2;
                    (
                        ow.div_ceil(16) as u32,
                        oh.div_ceil(8) as u32,
                        (*cout).div_ceil(32) as u32,
                    )
                }
                Kind::Deconv {
                    cin,
                    cout,
                    w_off,
                    p_off,
                    div_in,
                    div_out,
                } => {
                    let ow = w / div_out;
                    let oh = h / div_out;
                    let iw = w / div_in;
                    let ih = h / div_in;
                    pc[0] = iw as u32;
                    pc[1] = ih as u32;
                    pc[2] = *cin as u32;
                    pc[3] = *cout as u32;
                    pc[4] = *w_off;
                    pc[5] = *p_off;
                    let per = if *cout == 4 { 128 } else { 32 };
                    (((ow * oh).div_ceil(per)) as u32, 1, 1)
                }
                Kind::Ps {
                    cin,
                    w_off,
                    p_off,
                    div_out,
                } => {
                    let ow = w / div_out;
                    let oh = h / div_out;
                    pc[0] = ow as u32;
                    pc[1] = oh as u32;
                    pc[2] = *cin as u32;
                    pc[3] = *w_off;
                    pc[4] = *p_off;
                    (((ow * oh).div_ceil(32)) as u32, 1, 1)
                }
                Kind::Resize { in_div } => {
                    let iw = w / in_div;
                    let ih = h / in_div;
                    pc[0] = iw as u32;
                    pc[1] = ih as u32;
                    pc[2] = w as u32;
                    pc[3] = h as u32;
                    (((w * h * 13).div_ceil(64)) as u32, 1, 1)
                }
                Kind::Compose0 { f } => {
                    let ow = w / 16;
                    let oh = h / 16;
                    pc[0] = ow as u32;
                    pc[1] = oh as u32;
                    pc[2] = w as u32;
                    pc[3] = h as u32;
                    pc[4] = t.to_bits();
                    pc[5] = *f as u32;
                    (((ow * oh).div_ceil(16)) as u32, 1, 1)
                }
                Kind::Compose { scale, f } => {
                    let ow = w / scale;
                    let oh = h / scale;
                    pc[0] = ow as u32;
                    pc[1] = oh as u32;
                    pc[2] = w as u32;
                    pc[3] = h as u32;
                    pc[4] = t.to_bits();
                    pc[5] = *f as u32;
                    (((ow * oh).div_ceil(16)) as u32, 1, 1)
                }
                Kind::Compose1 { f } => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    pc[2] = w as u32;
                    pc[3] = h as u32;
                    pc[4] = t.to_bits();
                    pc[5] = *f as u32;
                    (((w * h).div_ceil(16)) as u32, 1, 1)
                }
                Kind::ResizeExtract {
                    in_div,
                    scale,
                    first,
                } => {
                    pc[0] = (w / in_div) as u32;
                    pc[1] = (h / in_div) as u32;
                    pc[2] = w as u32;
                    pc[3] = h as u32;
                    pc[4] = *scale as u32;
                    pc[5] = *first as u32;
                    (((w * h).div_ceil(32)) as u32, 1, 1)
                }
                Kind::Warp2 { c } => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    pc[2] = *c as u32;
                    (((w * h * *c).div_ceil(64)) as u32, 1, 1)
                }
                Kind::FuseWarp => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    (((w * h * 3).div_ceil(64)) as u32, 1, 1)
                }
                Kind::Warp { c, flow_off } => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    pc[2] = *c as u32;
                    pc[3] = *flow_off;
                    (((w * h * *c).div_ceil(64)) as u32, 1, 1)
                }
                Kind::Extract { scale, first } => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    pc[2] = *scale as u32;
                    pc[3] = *first as u32;
                    (((w * h).div_ceil(32)) as u32, 1, 1)
                }
                Kind::Fuse => {
                    pc[0] = w as u32;
                    pc[1] = h as u32;
                    (((w * h * 3).div_ceil(64)) as u32, 1, 1)
                }
            };
            let bind = vk::PipelineBindPoint::COMPUTE;
            dev.cmd_bind_pipeline(cmd, bind, op.pipeline);
            dev.cmd_bind_descriptor_sets(cmd, bind, self.layout, 0, &[op.set], &[]);
            dev.cmd_push_constants(cmd, self.layout, compute, 0, bytemuck::cast_slice(&pc));
            dev.cmd_dispatch(cmd, grid.0.max(1), grid.1.max(1), grid.2.max(1));
            if profile {
                dev.cmd_write_timestamp(cmd, S::BOTTOM_OF_PIPE, self.queries, oi as u32 + 1);
            }
            barrier(
                A::SHADER_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
                S::COMPUTE_SHADER,
                S::COMPUTE_SHADER,
            );
        }
        barrier(A::SHADER_WRITE, A::HOST_READ, S::COMPUTE_SHADER, S::HOST);
        dev.end_command_buffer(cmd)?;
        Ok(())
    }

    /// Run RIFE on two HWC f16 RGB images of the same `w x h` shape (multiples
    /// of 64, at most the engine's max shape).  Inputs are raw f16 bit patterns.
    pub fn run_rgb_f16(
        &mut self,
        w: usize,
        h: usize,
        a: &[u16],
        b: &[u16],
        t: f32,
    ) -> Result<Vec<u16>> {
        ensure!(
            w.is_multiple_of(64) && h.is_multiple_of(64) && w <= self.max_w && h <= self.max_h,
            "RIFE Vulkan run shape must be a supported multiple of 64: got {w}x{h}, max {}x{}",
            self.max_w,
            self.max_h
        );
        ensure!(
            a.len() == w * h * 3 && b.len() == a.len(),
            "RIFE input shape mismatch"
        );
        unsafe {
            ptr::copy_nonoverlapping(
                a.as_ptr() as *const u8,
                self.bufs[B_IMG0].mapped,
                a.len() * 2,
            );
            ptr::copy_nonoverlapping(
                b.as_ptr() as *const u8,
                self.bufs[B_IMG1].mapped,
                b.len() * 2,
            );
            let dev = &self.dev;
            let profile = std::env::var_os("RIFE_VK_PROFILE").is_some();
            let cmd = if profile {
                self.record_cmd(self.cmd, w, h, t, true)?;
                self.cmd
            } else {
                let key = (w, h, t.to_bits());
                if !self.cache.contains_key(&key) {
                    let c = dev.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.command_pool)
                            .command_buffer_count(1),
                    )?[0];
                    self.record_cmd(c, w, h, t, false)?;
                    self.cache.insert(key, c);
                }
                *self.cache.get(&key).unwrap()
            };
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            dev.queue_submit(self.queue, &[submit], self.fence)?;
            dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            dev.reset_fences(&[self.fence])?;
            if profile {
                let mut ts = vec![0u64; self.ops.len() + 1];
                dev.get_query_pool_results(
                    self.queries,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64,
                )?;
                let mut cat = std::collections::BTreeMap::<&'static str, (f64, usize)>::new();
                let mut total = 0.0f64;
                for (i, op) in self.ops.iter().enumerate() {
                    let ms = (ts[i + 1].saturating_sub(ts[i])) as f64
                        * self.timestamp_period as f64
                        / 1e6;
                    total += ms;
                    let e = cat.entry(kind_name(&op.kind)).or_default();
                    e.0 += ms;
                    e.1 += 1;
                }
                eprintln!("RIFE VK profile: total_gpu={total:.2} ms");
                let mut items: Vec<_> = cat.into_iter().collect();
                items.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                for (name, (ms, n)) in items {
                    eprintln!("  {name:12} {ms:8.2} ms  x{n}");
                }
            }
            let len = w * h * 3;
            let mut out = vec![0u16; len];
            ptr::copy_nonoverlapping(self.bufs[B_OUT].mapped, out.as_mut_ptr() as *mut u8, len * 2);
            Ok(out)
        }
    }
}

impl Drop for RifeNet {
    fn drop(&mut self) {
        unsafe {
            let d = &self.dev;
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.command_pool, None);
            for &p in &self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_query_pool(self.queries, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
            for b in &self.bufs {
                d.unmap_memory(b.memory);
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
