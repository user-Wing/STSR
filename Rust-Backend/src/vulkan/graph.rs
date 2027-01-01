//! Portable single-image VG01 programs. The file selects fixed Vulkan kernels
//! and contains no platform binaries, device handles or externally loaded code.
use super::*;
use sha2::{Digest, Sha256};
const RECORD: usize = 36 * 4;

struct Program<'a> {
    patch: [usize; 2],
    scale: usize,
    alignment: usize,
    arena: usize,
    steps: &'a [u8],
    weights: &'a [u8],
    span: &'a [u8],
    policy: FramePolicy,
}

fn parse(bytes: &[u8]) -> Result<Program<'_>> {
    ensure!(
        bytes.len() >= 64 && (bytes.starts_with(b"VG01") || bytes.starts_with(b"VS01")),
        "Invalid Vulkan SR pack"
    );
    let (data, sum) = bytes.split_at(bytes.len() - 32);
    let digest = Sha256::digest(data);
    ensure!(digest[..] == *sum, "Vulkan SR checksum mismatch");
    let mut header = data[4..32]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()) as usize);
    let [w, h, scale, alignment, arena, weights, steps] =
        std::array::from_fn(|_| header.next().unwrap());
    ensure!(
        (1..=4096).contains(&w)
            && (1..=4096).contains(&h)
            && matches!(scale, 1 | 2 | 4)
            && matches!(alignment, 1 | 2 | 32)
            // Tile origins are aligned, fixed windows can be e.g. 320x240.
            && w.min(h) >= alignment
            && (2..=32768).contains(&steps)
            && (1..=1 << 29).contains(&weights)
            && (3 * w * h * scale * scale..=1 << 29).contains(&arena)
            && data.len() >= 32 + steps * RECORD + weights * 4,
        "Invalid Vulkan SR geometry or length"
    );
    let (steps, rest) = data[32..].split_at(steps * RECORD);
    let (weights, span) = rest.split_at(weights * 4);
    ensure!(
        if data.starts_with(b"VS01") {
            scale == 2 && span.starts_with(b"SP01")
        } else {
            span.is_empty()
        },
        "Invalid Vulkan SR extension"
    );
    for (i, r) in steps.chunks_exact(RECORD).enumerate() {
        let word = |i: usize| u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
        let (kernel, op, count) = (word(0), word(4), word(6));
        let param = |i| word(i + 4);
        let flat = |groups: u32| {
            let x = groups.min(65535);
            x != 0 && word(1) == x && word(2) == groups.div_ceil(x) && word(3) == 1
        };
        ensure!(
            kernel < 3
                && (1..=arena).contains(&(count as usize))
                && (1..=3).all(|i| (1..=65535).contains(&word(i)))
                && u64::from(word(1)) * u64::from(word(2)) * u64::from(word(3)) <= 16777216,
            "Invalid SR dispatch {i}"
        );
        ensure!(
            match kernel {
                0 =>
                    flat(count.div_ceil(128))
                        && match op {
                            0 => i == 0,
                            1 => (i + 1) * RECORD == steps.len(),
                            17 | 20 =>
                                param(4) <= 8 && (0..param(4) as usize).all(|j| param(5 + j) > 0),
                            18 => param(6) > 0 && param(7) > 0,
                            19 =>
                                param(4) > 0
                                    && param(5) > 0
                                    && param(6) >= param(4)
                                    && param(7) >= param(5),
                            22 | 23 | 27 =>
                                param(6) > 0
                                    && param(9) > 0
                                    && (1..=63).contains(&param(10))
                                    && (1..=63).contains(&param(11)),
                            28 => (5..=9).all(|j| param(j) > 0),
                            2..=16 | 24..=26 =>
                                param(5) <= 8 && (0..param(5) as usize).all(|j| param(6 + j) > 0),
                            _ => false,
                        },
                1 =>
                    op <= 2
                        && (1..=65536).contains(&param(8))
                        && word(1) == param(7).div_ceil(32)
                        && word(2) == param(6).div_ceil(32)
                        && param(6)
                            .checked_mul(param(7))
                            .and_then(|n| n.checked_mul(word(3)))
                            == Some(count)
                        && (op != 1 || (13..=15).all(|j| param(j) > 0)),
                _ =>
                    op <= 6
                        && flat(count)
                        && (1..=1 << 24).contains(&param(4))
                        && param(5) > 0
                        && param(9) > 0,
            },
            "Invalid SR instruction {i}"
        );
        if i == 0 || (i + 1) * RECORD == steps.len() {
            let (kind, len) = if i == 0 {
                (0, w * h * 3)
            } else {
                (1, w * h * 3 * scale * scale)
            };
            ensure!(
                kernel == 0 && op == kind && word(6) as usize == len,
                "Invalid Vulkan SR I/O"
            );
        }
    }
    let key = format!("{digest:x}");
    Ok(Program {
        patch: [w, h],
        scale,
        alignment,
        arena: arena * 4,
        steps,
        weights,
        span,
        // Precision approval covers the exact weights and dispatch graph.
        policy: match key.as_str() {
            // Real-CUGAN 2x: conservative, denoise 1-3, no denoise.
            "c363d2dd87cd299dd06a612110e7593a69a6923599253c84a748cc177712039c"
            | "fbab281fec0e8b449b4e22d610840f46772d78a7ed814eed52418df7d341df62"
            | "a6f7ec9d8c55bd732b381a75d73f6f7425d402d43eca1708221ee8049bf98c62"
            | "85515d325e1674fb0b355472b279fbffdf0750d4ab36b862d1f26d65b03a5854"
            | "3cd7d137f9d88f4a4392bc72221b8ed3312655ee15bc99c64bff61cbec291eac" => {
                FramePolicy::Cugan
            }
            // Waifu2x Art: UpConv7 2x (plain and noise 0-3), VGG7 1x (noise 0-3).
            "94b452064f5a88b33b47705007e19b763cf945cc2a158d75e0a37a1db1abce2a"
            | "a5d7c85692160865c179c986bf7661c749a90e3e8319df4830a3e91cd6bcebaf"
            | "8c00b834832995f2691e58405f2f96f202d7a915665da4327e699956966c94a5"
            | "6446fdbf61d74dfc9a6443eda460d3687b44bc61ebcd16c65ef7b3fb4f424eeb"
            | "057c29fe9db33bbd5df3e4a442a52c4dbaec7dc27b8418db18cbc922b973ecb0"
            | "ac57fff5cc92d3435bbd7d1532428834a261a5574425b236bd26baa90849c3a4"
            | "244e71bbb786da674bc68fb09e540d6ef1e423f1732617ca532bfe80c29290e6"
            | "fa120995ad1280e153d0ec2d16c4fb0f2ff4e85555035dc83457006e5e5b6222"
            | "6be5a5b4b6f1466dbb3d209458a7e39a4bb5e2c7fb76ea2a153a8d9cf1ff1a4e" => {
                FramePolicy::Replicate
            }
            _ => FramePolicy::Window,
        },
    })
}

pub(crate) fn native_span(path: &std::path::Path) -> Result<Option<Vec<u8>>> {
    use std::io::Read;
    let mut magic = [0; 4];
    std::fs::File::open(path)?.read_exact(&mut magic)?;
    if &magic != b"VS01" {
        return Ok(None);
    }
    Ok(Some(parse(&std::fs::read(path)?)?.span.to_vec()))
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum FramePolicy {
    Window,
    Cugan,
    Replicate,
}

pub(crate) fn open(
    bytes: &[u8],
    opt: &crate::Args,
    size: [usize; 2],
) -> Result<(Compute, [usize; 2], usize, usize, FramePolicy)> {
    let p = parse(bytes)?;
    let global = p.policy == FramePolicy::Cugan && size != p.patch;
    let policy = match p.policy {
        FramePolicy::Cugan if global => p.policy,
        FramePolicy::Replicate if size[0] < p.patch[0] || size[1] < p.patch[1] => p.policy,
        _ => FramePolicy::Window,
    };
    let [w, h] = p.patch;
    let request = p.policy != FramePolicy::Window && opt.half() && !opt.plain;
    let force = opt.precision == crate::Precision::Fp16;
    ensure!(
        !force || request,
        "This Vulkan SR graph requires --precision auto or fp32"
    );
    let (mut gpu, ph, family, matrix) =
        match Compute::device(opt.adapter, request, 0, request, opt.direct()) {
            Err(_) if request && !force => Compute::device(opt.adapter, false, 0, false, opt.direct())?,
            result => result?,
        };
    ensure!(
        !force || matrix,
        "FP16 graph convolution requires KHR cooperative matrices"
    );
    use vk::{AccessFlags as A, PipelineStageFlags as S};
    unsafe {
        let mem = gpu.instance.get_physical_device_memory_properties(ph);
        let limits = gpu.instance.get_physical_device_properties(ph).limits;
        ensure!(
            limits.max_compute_work_group_invocations >= 256,
            "Vulkan SR requires 256 threads per group"
        );
        let input = w * h * 12;
        for size in [
            p.arena,
            p.weights.len(),
            4,
            if global { CONTROL * 4 } else { 4 },
            input,
            input * p.scale * p.scale,
        ] {
            ensure!(
                size <= limits.max_storage_buffer_range as usize,
                "Vulkan SR buffer of {size} bytes exceeds device limit"
            );
            gpu.buffer(&mem, size as u64)?;
        }
        gpu.upload(1, p.weights);
        // Bound the amount of work submitted to the driver at once, especially
        // for the large attention windows in SwinIR.
        let mut chunks = Vec::new();
        let mut start = 0;
        for (i, step) in p.steps.chunks_exact(RECORD).enumerate() {
            let end = (i + 1) * RECORD;
            if (global && step[0] == 2) || end == p.steps.len() || end - start == 64 * RECORD {
                chunks.push(&p.steps[start..end]);
                start = end;
            }
        }
        ensure!(
            !global || chunks.len() == 5,
            "Unexpected RealCUGAN reductions"
        );
        let sets = gpu.setup_io_push(family, &[[4, 5]], chunks.len() as u32, 128)?;
        gpu.pipeline(shader!("VKSR_POINT"), false)?;
        if matrix {
            gpu.pipeline(shader!("VKSR_MATRIX"), true)?;
        } else {
            gpu.pipeline(shader!("VKSR_MATMUL"), false)?;
        }
        gpu.pipeline(shader!("VKSR_REDUCE"), false)?;
        let d = &gpu.dev;
        let cmds = std::iter::once(gpu.cmd).chain(gpu.more.iter().copied());
        for (stage, (cmd, steps)) in cmds.zip(chunks).enumerate() {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                gpu.layout,
                0,
                &sets,
                &[],
            );
            let barrier = |from, to, src, dst| {
                let b = vk::MemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst);
                d.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &[b], &[], &[]);
            };
            barrier(S::HOST, S::COMPUTE_SHADER, A::HOST_WRITE, A::SHADER_READ);
            let mut prev = usize::MAX;
            for r in steps.chunks_exact(RECORD) {
                let arg = |i: usize| u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
                let kernel = arg(0) as usize;
                if prev != kernel {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[kernel]);
                    prev = kernel;
                }
                d.cmd_push_constants(cmd, gpu.layout, vk::ShaderStageFlags::COMPUTE, 0, &r[16..]);
                if global && (kernel == 2 || (kernel == 0 && arg(4) == 18)) {
                    let slot = if kernel == 2 { 10 } else { 8 };
                    d.cmd_push_constants(
                        cmd,
                        gpu.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        slot * 4,
                        &(stage as u32 + 1).to_le_bytes(),
                    );
                }
                d.cmd_dispatch(cmd, arg(1), arg(2), arg(3));
                barrier(
                    S::COMPUTE_SHADER,
                    S::COMPUTE_SHADER,
                    A::SHADER_WRITE,
                    A::SHADER_WRITE | A::SHADER_READ,
                );
            }
            barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
            d.end_command_buffer(cmd)?;
        }
    }
    eprintln!(
        "Vulkan SR VG01 {} {w}x{h} {}x, {} dispatches",
        if matrix { "KHR FP16/32" } else { "FP32" },
        p.scale,
        p.steps.len() / RECORD
    );
    Ok((
        gpu,
        p.patch,
        p.scale,
        if global { 2 } else { p.alignment },
        policy,
    ))
}

// Four SE blocks use whole-frame channel means. Replay up to each reduction
// to avoid retaining every tile's live activations in device memory.
const CONTROL: usize = 7 + 64 + 128 + 128 + 64;
pub(crate) struct FrameMeans([u32; CONTROL]);

impl FrameMeans {
    pub(crate) fn set_extent(&mut self, gpu: &Compute, w: usize, h: usize) {
        self.0[5] = w.min(128) as u32;
        self.0[6] = h.min(128) as u32;
        gpu.upload(3, bytemuck::cast_slice(&self.0));
    }
}

pub(crate) fn cugan_means(
    gpu: &mut Compute,
    grid: &crate::stsr::tiles::Grid,
    size: [usize; 2],
    extract: impl Fn(usize, usize) -> Vec<f32>,
) -> Result<FrameMeans> {
    let mut ctrl = [0_u32; CONTROL];
    let mut offset = 7;
    let [(_, xs), (_, ys)] = grid;
    for (stage, (side, stride, channels)) in
        [(76, 2, 64), (142, 1, 128), (67, 2, 128), (130, 1, 64)]
            .into_iter()
            .enumerate()
    {
        let halo = side - 128 / stride;
        let bounds = |(origin, lo, hi): (usize, usize, usize), length: usize| {
            let a = if lo == 0 {
                0
            } else {
                (lo - origin) / stride + halo / 2
            };
            let b = if hi == length {
                (length.next_multiple_of(2) - origin) / stride + halo
            } else {
                (hi - origin) / stride + halo / 2
            };
            (a, b - a)
        };
        let mut sums = vec![0f64; channels];
        let mut count = 0;
        for &row in ys {
            for &col in xs {
                let (x, w) = bounds(col, size[0]);
                let (y, h) = bounds(row, size[1]);
                ctrl[..7].copy_from_slice(
                    &[
                        stage + 1,
                        x,
                        y,
                        w,
                        h,
                        (size[0] - col.0).min(128),
                        (size[1] - row.0).min(128),
                    ]
                    .map(|n| n as u32),
                );
                gpu.upload(3, bytemuck::cast_slice(&ctrl));
                let out = gpu.run_prefix(&extract(col.0, row.0), stage + 1)?;
                for (sum, v) in sums.iter_mut().zip(out) {
                    *sum += f64::from(*v);
                }
                count += w * h;
            }
        }
        for sum in sums {
            ctrl[offset] = ((sum / count as f64) as f32).to_bits();
            offset += 1;
        }
    }
    ctrl[0] = 5;
    Ok(FrameMeans(ctrl))
}

#[test]
fn invalid_program_rejected_before_vulkan() {
    assert!(parse(b"VG01").is_err());
    let mut v = vec![0; 64];
    v[..4].copy_from_slice(b"VG01");
    assert!(parse(&v).is_err());
    let check = Sha256::digest(&v[..32]);
    v[32..].copy_from_slice(&check);
    assert!(parse(&v).is_err());
}

#[test]
fn aligned_origins_allow_fixed_swinir_height() {
    let mut bytes = b"VG01".to_vec();
    let count = 320_u32 * 240 * 3;
    for word in [320, 240, 1, 32, count, 1, 2] {
        bytes.extend(word.to_le_bytes());
    }
    for op in [0, 1] {
        let mut r = [0; 36];
        r[..7].copy_from_slice(&[0, count.div_ceil(128), 1, 1, op, 0, count]);
        bytes.extend(r.into_iter().flat_map(u32::to_le_bytes));
    }
    bytes.extend(0_u32.to_le_bytes());
    bytes.extend(Sha256::digest(&bytes));
    assert_eq!(parse(&bytes).unwrap().patch, [320, 240]);
    bytes[32 + 4] ^= 1;
    assert!(parse(&bytes).is_err());
    bytes.truncate(bytes.len() - 32);
    bytes.extend(Sha256::digest(&bytes));
    assert!(parse(&bytes).is_err());
}
