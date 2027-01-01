//! Fixed-shape FP32 Vulkan graphs produced locally by graphs/export_temporal.py.
//! SeedVR2 pins linked matrices locally and streams the remainder in batches.
mod batch;
mod fp8;
mod tiles;
mod weights;
use super::Compute;
use anyhow::{Result, ensure};
use ash::vk;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
pub(crate) use tiles::Tiled;

type Op = [u32; 32];

fn dispatch(row: &Op) -> Result<(usize, [u32; 3])> {
    let n = row[1];
    ensure!(n > 0, "Empty temporal operation");
    let (pipeline, groups) = match row[0] {
        1..=36 => (0, n.div_ceil(256)),
        40..=42 => {
            ensure!(
                row[6..10].iter().all(|&x| x > 0)
                    && u64::from(row[6]) * u64::from(row[7]) <= u64::from(n)
                    && n.is_multiple_of(row[6] * row[7])
                    && n / row[6] / row[7] == row[9],
                "Invalid temporal matrix"
            );
            // FlowFormer attention has 69,120 independent products at 1080p.
            // Map tiny matrices to pixels so Z never exceeds 65,535 groups.
            if row[0] == 41 && row[27] == 0 && row[6] <= 8 && row[7] <= 16 && row[9] > 1 {
                (0, n.div_ceil(256))
            } else {
                return Ok((2, [row[7].div_ceil(32), row[6].div_ceil(32), row[9]]));
            }
        }
        53 => {
            ensure!(
                row[4] == 128 && row[7] > 0 && n.is_multiple_of(128),
                "Invalid head norm"
            );
            (1, n / 128)
        }
        50..=52 => {
            ensure!(row[4] > 0 && n.is_multiple_of(row[4]), "Invalid reduction");
            (1, n / row[4])
        }
        op => anyhow::bail!("Unknown temporal operation {op}"),
    };
    let x = groups.min(65535);
    Ok((pipeline, [x, groups.div_ceil(x), 1]))
}

fn fast_matrix(op: &Op) -> bool {
    op[0] != 40
        || op[19..22] == [1, 1, 1]
            && op[26] == 0
            && (op[16..19] == [3, 3, 1] && op[12] == 1 && op[15] == 1 && op[24] == 0
                || op[22..25] == [0, 0, 0] && matches!(&op[16..19], [1, 1, 1] | [3, 3, 3]))
}

/// One reusable tile graph. Input and output are planar RGB, [T,3,H,W].
pub struct Temporal {
    gpu: Compute,
    weights: Option<File>,
    seed: Option<weights::Seed>,
    blocks: Vec<[u32; 2]>,
    recorded: Vec<vk::CommandBuffer>,
    batch: batch::Batch,
    input: usize,
    output: usize,
    side: usize,
    height: usize,
    frames: usize,
    pair_key: Option<[u8; 32]>,
}

impl Temporal {
    /// Load a trusted, locally converted cache. No runtime Python or CUDA.
    pub fn open(path: &Path, adapter: usize) -> Result<Self> {
        Self::open_with_precision(path, adapter, false)
    }

    /// Optional FP16 operands with FP32 accumulation, only on compatible adapters.
    pub fn open_with_precision(path: &Path, adapter: usize, half: bool) -> Result<Self> {
        Self::load(path, adapter, half, false, true, false)
    }

    fn load(path: &Path, adapter: usize, half: bool, tiled: bool, host_cache: bool, direct: bool) -> Result<Self> {
        use vk::MemoryPropertyFlags as M;
        let mut weights = File::open(path)?;
        let end = weights.seek(SeekFrom::End(-28))?;
        let mut magic = [0; 8];
        weights.read_exact(&mut magic)?;
        let linked = &magic == b"FUITVK02";
        ensure!(linked || &magic == b"FUITVK01", "Invalid temporal cache");
        let mut header = [0u32; 5];
        weights.read_exact(bytemuck::cast_slice_mut(&mut header))?;
        let [input, output, arena, count, chunks] = header;
        ensure!(
            input > 0
                && output > 0
                && arena >= input
                && chunks > 0
                && chunks <= count
                && count <= 100_000,
            "Invalid temporal header"
        );
        let table = u64::from(count) * 128 + u64::from(chunks) * 8;
        ensure!(end >= table, "Truncated temporal table");
        weights.seek(SeekFrom::Start(end - table))?;
        let mut ops = vec![Op::default(); count as usize];
        let mut blocks = vec![[0u32; 2]; chunks as usize];
        weights.read_exact(bytemuck::cast_slice_mut(&mut ops))?;
        weights.read_exact(bytemuck::cast_slice_mut(&mut blocks))?;
        let mut total = 0;
        let mut last = 0;
        let mut max_weights = 1;
        for &[stop, words] in &blocks {
            ensure!(stop > last && stop <= count, "Invalid weight block");
            max_weights = max_weights.max(words);
            total += u64::from(words) * 4;
            last = stop;
        }
        ensure!(
            last == count
                && total == end - table
                && ops[0][..2] == [1, input]
                && ops.last().unwrap()[..2] == [2, output],
            "Temporal cache mismatch"
        );
        let (side, frames) = (ops[0][3], ops[0][4]);
        let height = if ops[0][5] == 0 { side } else { ops[0][5] };
        let whole = frames == 2
            && output == input / 2
            && side >= 128
            && height >= 128
            && side.is_multiple_of(64)
            && height.is_multiple_of(64);
        ensure!(
            (whole || matches!(side, 128 | 256) && height == side)
                && (1..=5).contains(&frames)
                && u64::from(input) == 3 * u64::from(side) * u64::from(height) * u64::from(frames),
            "Invalid temporal input dimensions"
        );
        ensure!(
            whole
                || u64::from(output) == u64::from(input) * 4
                || u64::from(output) == u64::from(input) * 16,
            "Invalid temporal output dimensions"
        );
        let (mut gpu, ph, family, matrix) = Compute::device(adapter, half, 0, half, direct)?;
        let info = unsafe { gpu.instance.get_physical_device_properties(ph) };
        // The Radeon 610M proprietary driver 2.0.310 advertises subgroup
        // matrices but fails to compile the packed projection. Use ordinary
        // shaderFloat16 operands and FP32 accumulators on that device.
        let matrix = matrix
            && arena <= info.limits.max_storage_buffer_range / 4
            && !(info.vendor_id == 0x1002
                && info.device_id == 0x164e
                && info.driver_version == vk::make_api_version(0, 2, 0, 310));
        if half {
            eprintln!(
                "Temporal FP16: {}",
                if matrix {
                    "cooperative matrix"
                } else {
                    "shared memory"
                }
            );
        }
        let limits = info.limits;
        let mem = unsafe { gpu.instance.get_physical_device_memory_properties(ph) };
        let discrete = info.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        let budget = if discrete {
            100_000_000_000
        } else {
            1_000_000_000
        };
        let resident = total <= (768 << 20) && total <= u64::from(limits.max_storage_buffer_range);
        let pair_key = (whole && tiled)
            .then(|| weights::pair_key(&mut weights, &ops, &blocks))
            .transpose()?;
        // Bound work per fence on low-power adapters. A continuation with no
        // new weights keeps using the previous block.
        let mut bases = Vec::with_capacity(ops.len());
        let mut weight_base = 0;
        let mut batches = Vec::new();
        let mut slices = Vec::new();
        let mut start = 0;
        for [stop, mut words] in blocks {
            bases.resize(stop as usize, weight_base);
            if resident {
                weight_base += words;
            }
            let mut macs = 0u64;
            let mut pending = start;
            for i in start..stop {
                let row = &ops[i as usize];
                if matches!(row[0], 40..=42) {
                    let cost = u64::from(row[1]) * u64::from(row[8]);
                    if macs != 0 && macs.saturating_add(cost) > budget {
                        batches.push([i, words]);
                        slices.push((0, 1));
                        pending = i;
                        words = 0;
                        macs = 0;
                    }
                    // A single VAE projection can exceed a low-power GPU's watchdog.
                    // Split along output columns, retaining the original K order.
                    let parts = cost.div_ceil(budget).min(u64::from(row[7].div_ceil(64))) as u32;
                    if parts > 1 {
                        for part in 0..parts {
                            batches.push([i + 1, words]);
                            slices.push((part, parts));
                            words = 0;
                        }
                        pending = i + 1;
                    } else {
                        macs += cost;
                    }
                }
            }
            if pending < stop {
                batches.push([stop, words]);
                slices.push((0, 1));
            }
            start = stop;
        }
        let blocks = batches;
        let mut seed = linked
            .then(|| weights::Seed::load(path, &mut ops, &blocks, matrix && resident))
            .transpose()?;
        // Keep GMFlow's coarse search in FP32, from the first image resize
        // through the last aligned 2x upsample (older graphs have one per
        // direction). A wrong coarse match can
        // move a whole line. Refinement and fusion may use mixed precision.
        let flow = ops.iter().rposition(|op| op[0] == 20).map_or(0..0, |end| {
            let first = ops[..end].iter().position(|op| op[0] == 7).unwrap_or(0);
            let last = ops[..end]
                .iter()
                .rposition(|op| op[0] == 7 && op[8] == 1 && op[6] == 2 * op[4])
                .unwrap_or(end + 1);
            first..last
        });
        let (packed, scratch) = if matrix && resident {
            weights::pack_conv(&mut weights, &mut ops, &bases, &flow, seed.as_ref())?
        } else {
            (Vec::new(), 0)
        };
        if linked && !packed.is_empty() {
            fp8::fuse_inputs(&mut ops);
        }
        // On FP32 adapters binding 4 has no packed kernels. Use it for
        // overflow on devices with a 128 MiB storage-buffer limit.
        let cap = limits.max_storage_buffer_range / 4;
        let split = if !matrix && arena > cap { cap } else { 0 };
        let overflow = if split == 0 { 0 } else { arena - split };
        let sizes = [
            arena - overflow,
            if resident {
                (total as u32 / 4).max(1)
            } else {
                max_weights
            },
            (seed.as_ref().map_or(0, |s| s.words) + scratch).max(1),
            count * 32,
            (packed.len() as u32).max(overflow).max(1),
            input
                .max(output)
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Tile too large"))?,
        ];
        let available = if tiled && !direct && linked && discrete && matrix && resident {
            weights::residency::budget(&gpu, ph, &mem)
        } else {
            0
        };
        let mut batch =
            batch::Batch::new(&ops, seed.as_ref(), &blocks, &sizes, &limits, available)?;
        for (i, words) in sizes.into_iter().enumerate() {
            let extra = batch.step(i) * (batch.count - 1);
            let bytes = (u64::from(words) + extra as u64) * 4;
            ensure!(
                bytes <= u64::from(limits.max_storage_buffer_range),
                "Temporal buffer {i} needs {bytes} bytes, adapter limit is {}",
                limits.max_storage_buffer_range
            );
            // SeedVR2 has large 3D-VAE workspaces. Prefer cached system RAM
            // so its activations do not displace a concurrent renderer.
            let host_arena = i == 0 && !resident;
            gpu.allocate(
                &mem,
                bytes,
                (i != 0 || host_arena)
                    && (i != 2 || linked || packed.is_empty())
                    && (i != 4 || split == 0),
                if i == 5 || host_arena {
                    M::HOST_CACHED
                } else {
                    M::DEVICE_LOCAL
                },
                false,
            )?;
        }
        let mut bindings = vec![[0, 1, 2, 3, 4, 5]];
        let pages = if let Some(seed) = &mut seed {
            gpu.init_commands(family)?;
            let pages = seed.pin(
                &mut gpu,
                ph,
                &mut ops,
                &blocks,
                &mut bindings,
                batch.middle.clone(),
                host_cache,
            )?;
            if discrete && resident && matrix {
                batch.stream(seed, &slices);
            }
            pages
        } else {
            Vec::new()
        };
        let page_count = bindings.len();
        for _ in 1..batch.count {
            bindings.extend_from_within(..page_count);
        }
        let sets = gpu.setup_bindings(family, &bindings, (blocks.len() * batch.count) as u32, 32)?;
        batch.bind(&gpu, &sets, &sizes);
        let recorded: Vec<_> = std::iter::once(gpu.cmd)
            .chain(gpu.more.iter().copied())
            .collect();
        weights.rewind()?;
        let weights = if resident {
            let dst =
                unsafe { std::slice::from_raw_parts_mut(gpu.buffers[1].mapped, total as usize) };
            weights.read_exact(dst)?;
            None
        } else {
            Some(weights)
        };
        gpu.upload(3, bytemuck::cast_slice(&ops));
        for code in [
            shader!("TEMPORAL_POINT"),
            shader!("TEMPORAL_NORM"),
            shader!("TEMPORAL_GEMM"),
            shader!("TEMPORAL_FAST"),
            shader!("TEMPORAL_UP"),
        ] {
            gpu.pipeline_with_split(code, false, split)?;
        }
        if matrix {
            gpu.pipeline(shader!("TEMPORAL_TENSOR"), true)?;
            if !packed.is_empty() {
                gpu.upload(4, bytemuck::cast_slice(&packed));
                gpu.pipeline(shader!("TEMPORAL_PACK"), false)?;
                gpu.pipeline(shader!("TEMPORAL_PROJECT"), true)?;
                gpu.pipeline(shader!("TEMPORAL_SHUFFLE"), true)?;
            }
        }
        if half && !matrix {
            gpu.pipeline_with_split(shader!("TEMPORAL_HALF"), false, split)?;
        }
        let rgb_kernel = gpu.pipelines.len();
        gpu.pipeline_with_split(shader!("TEMPORAL_RGB"), false, split)?;
        let group_kernel = gpu.pipelines.len();
        if linked && matrix && resident {
            gpu.pipeline(shader!("TEMPORAL_GROUP"), false)?;
            gpu.pipeline(shader!("TEMPORAL_LINEAR"), true)?;
            gpu.pipeline(shader!("TEMPORAL_VAE"), true)?;
            if ops.iter().any(|op| op[0] == 41 && op[27] == fp8::W8) {
                gpu.pipeline(shader!("TEMPORAL_FP8"), true)?;
            }
        }
        let d = &gpu.dev;
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        for (n, &cmd) in recorded.iter().enumerate() {
            let lane = n / blocks.len();
            let i = n % blocks.len();
            let [stop, _] = blocks[i];
            let (part, parts) = slices[i];
            let start = if part > 0 {
                stop - 1
            } else if i == 0 {
                0
            } else {
                blocks[i - 1][0]
            };
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                let mut bound = None;
                for idx in start..stop {
                    let op = &ops[idx as usize];
                    if matches!(op[0], 23 | 31) && op[31] == 1 {
                        continue;
                    }
                    if idx > 0 && ops[idx as usize - 1][0] == 50 && ops[idx as usize - 1][30] == 1 {
                        continue;
                    }
                    if op[0] == 0
                        && idx > 0
                        && ops[idx as usize - 1][0] == 40
                        && ops[idx as usize - 1][31] != 0
                    {
                        continue;
                    }
                    let page = pages.get(idx as usize).copied().unwrap_or(0);
                    if bound != Some(page) {
                        d.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            gpu.layout,
                            0,
                            &[sets[lane * page_count + page]],
                            &[],
                        );
                        bound = Some(page);
                    }
                    let (mut kernel, mut groups) = dispatch(op)?;
                    // Scalar FP16 rounding is driver-dependent. Narrow GMFSS's
                    // feature extractor and SeedVR2's linear layers only.
                    // Keep flow, fusion and VAE convolution inputs in FP32.
                    let mixed = half
                        && if matrix {
                            !flow.contains(&(idx as usize))
                        } else {
                            (flow.is_empty() || (idx as usize) < flow.start)
                                && (!linked || op[0] == 41)
                        };
                    if op[0] == 50 && linked && matrix && resident && op[31] != 0 {
                        kernel = group_kernel;
                        let n = op[1] / 2048;
                        let x = n.min(65535);
                        groups = [x, n.div_ceil(x), 1];
                    } else if op[0] == 41 && !packed.is_empty() && op[31] != 0 {
                        kernel = if linked && op[27] == fp8::W8 {
                            group_kernel + 3
                        } else if linked
                            && op[27] != 0
                            && op[6].is_multiple_of(64)
                            && op[5] == i32::MIN as u32
                        {
                            group_kernel + 1
                        } else {
                            7
                        };
                        groups = [op[6].div_ceil(64), op[7] / 64, 1];
                    } else if op[0] == 40
                        && linked
                        && !packed.is_empty()
                        && op[27] == weights::VAE_PANELS
                        && op[31] != 0
                    {
                        kernel = group_kernel + 2;
                        groups = [op[7] / 64, op[6] / 64, 1];
                    } else if weights::upsample(op) && !packed.is_empty() && op[31] != 0 {
                        kernel = 8;
                        groups = [op[7] / 64, op[6] / 64, op[9] * 4];
                    } else if op[0] == 40 && !packed.is_empty() && op[31] != 0 {
                        kernel = 7;
                        groups = [op[7] / 32, op[6].div_ceil(64), op[9]];
                    } else if weights::upsample(op) {
                        kernel = 4;
                        groups = [(op[7] / 4).div_ceil(64), op[6].div_ceil(64), op[9] * 4];
                    } else if op[0] == 40
                        && op[6] == 3
                        && op[16..25] == [3, 3, 1, 1, 1, 1, 1, 1, 0]
                        && op[26] == 0
                        && op[12] == 1
                        && op[10..13] == op[13..16]
                    {
                        kernel = rgb_kernel;
                        groups = [op[7].div_ceil(64), 1, op[9]];
                    } else if kernel == 2
                        && op[6] >= 16
                        && op[7] >= 16
                        && op[8] >= 16
                        && (matrix && mixed || fast_matrix(op))
                    {
                        kernel = if mixed { 5 } else { 3 };
                        groups = [op[7].div_ceil(64), op[6].div_ceil(64), op[9]];
                    }
                    let mut base_x = 0;
                    if idx + 1 == stop && parts > 1 {
                        base_x = groups[0] * part / parts;
                        groups[0] = groups[0] * (part + 1) / parts - base_x;
                    }
                    ensure!(
                        groups
                            .iter()
                            .zip(limits.max_compute_work_group_count)
                            .all(|(&v, max)| v <= max),
                        "Temporal dispatch exceeds adapter limit"
                    );
                    d.cmd_pipeline_barrier(
                        cmd,
                        stage,
                        stage,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                    if (matches!(kernel, 7 | 8) || kernel > group_kernel)
                        && part == 0
                        && !(op[0] == 40 && op[4] == u32::MAX)
                    {
                        let (x, y) = if op[0] == 41 {
                            let n = (op[6].next_multiple_of(64) * op[8]).div_ceil(256);
                            let w = n.min(65535);
                            (w, n.div_ceil(w))
                        } else {
                            let plane = (op[10] + 2 * op[22]) * (op[11] + 2 * op[23]) * op[12];
                            (plane.div_ceil(16), op[25].div_ceil(16))
                        };
                        ensure!(
                            x <= limits.max_compute_work_group_count[0]
                                && y <= limits.max_compute_work_group_count[1],
                            "Temporal pack exceeds adapter limit"
                        );
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[6]);
                        d.cmd_push_constants(
                            cmd,
                            gpu.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::cast_slice(&[idx * 32, 0, 0]),
                        );
                        d.cmd_dispatch(cmd, x, y, op[9]);
                        d.cmd_pipeline_barrier(
                            cmd,
                            stage,
                            stage,
                            vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                    }
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[kernel]);
                    if kernel == group_kernel {
                        for (pass, [x, y]) in [(0, [groups[0], groups[1]]), (1, [op[1] / op[4], 1])]
                        {
                            d.cmd_push_constants(
                                cmd,
                                gpu.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::cast_slice(&[idx * 32, bases[idx as usize], pass]),
                            );
                            d.cmd_dispatch(cmd, x, y, 1);
                            d.cmd_pipeline_barrier(
                                cmd,
                                stage,
                                stage,
                                vk::DependencyFlags::empty(),
                                &barrier,
                                &[],
                                &[],
                            );
                        }
                        base_x = 2;
                    }
                    d.cmd_push_constants(
                        cmd,
                        gpu.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&if kernel == group_kernel + 1 {
                            [op[8], op[7], base_x, op[31], op[30] * 2, op[2]]
                        } else {
                            [idx * 32, bases[idx as usize], base_x, 0, 0, 0]
                        }),
                    );
                    d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                }
                d.end_command_buffer(cmd)?;
            }
        }
        Ok(Self {
            gpu,
            recorded,
            batch,
            weights,
            seed,
            blocks,
            input: input as usize,
            output: output as usize,
            side: side as usize,
            height: height as usize,
            frames: frames as usize,
            pair_key,
        })
    }

    pub fn output_frames(&self) -> usize {
        if self.output < self.input {
            1
        } else {
            self.frames
        }
    }

    pub fn run(&mut self, rgb: &[f32]) -> Result<&[f32]> {
        ensure!(
            rgb.len() == self.input,
            "Tile input mismatch, expected {} floats",
            self.input
        );
        Ok(self.run_batch(rgb)?[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_handles_large_feature_planes() {
        let mut op = Op::default();
        op[..2].copy_from_slice(&[3, 256 * 256 * 512]);
        assert_eq!(dispatch(&op).unwrap(), (0, [65535, 3, 1]));
        op[0] = 50;
        op[4] = 128;
        assert_eq!(dispatch(&op).unwrap(), (1, [65535, 5, 1]));
    }

    #[test]
    fn flowformer_attention_uses_flat_groups() {
        let mut op = Op::default();
        op[..2].copy_from_slice(&[41, 69120 * 8 * 16]);
        op[6..10].copy_from_slice(&[8, 16, 135, 69120]);
        assert_eq!(dispatch(&op).unwrap(), (0, [34560, 1, 1]));
    }

    #[test]
    fn dispatch_rejects_bad_shapes() {
        let mut op = Op::default();
        op[..2].copy_from_slice(&[51, 129]);
        assert!(dispatch(&op).is_err());
        op[4] = 128;
        assert!(dispatch(&op).is_err());
        op[0] = 41;
        op[6..10].copy_from_slice(&[16, 8, 64, 1]);
        assert!(dispatch(&op).is_err());
        op[1] = 128;
        assert_eq!(dispatch(&op).unwrap(), (2, [1, 1, 1]));
    }
}
