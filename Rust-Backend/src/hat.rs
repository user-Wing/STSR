//! 专用于已核对的 RealHatGAN-JP-Illustration-2x-fix1 和 SPAN，直接读取原 ONNX 的 FP32 权重。
//! 文件摘要固定了算子顺序、常量和所有张量。其它图仍由图执行器负责。
use super::*;
use half::f16;
use prost::Message;
use std::collections::HashMap;

#[derive(Message)]
struct Model {
    #[prost(message, required, tag = "7")]
    graph: Graph,
}
#[derive(Message)]
struct Graph {
    #[prost(message, repeated, tag = "5")]
    tensors: Vec<Tensor>,
}
#[derive(Message)]
struct Tensor {
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "vec", tag = "9")]
    raw: Vec<u8>,
}

#[derive(Clone, Copy)]
enum Kernel {
    Dense,
    Norm,
    Pool,
    Gate,
    Pack,
    Attention,
    Point,
}

struct Plan {
    weights: Vec<f16>,
    params: Vec<f32>,
    steps: Vec<(Kernel, [u32; 3], [u32; 8])>,
}

impl Plan {
    fn param(&mut self, v: &[f32]) -> u32 {
        let offset = self.params.len();
        self.params.extend(v);
        offset as u32
    }
    fn norm(&mut self, input: u32, output: u32, named: &HashMap<String, Vec<f32>>, name: &str) {
        let w = self.param(&named[&format!("{name}.weight")]);
        let b = self.param(&named[&format!("{name}.bias")]);
        self.steps.push((
            Kernel::Norm,
            [16384, 1, 1],
            [input, output, w, b, 0, 0, 0, 0],
        ));
    }
    fn point(&mut self, args: [u32; 5]) {
        let [op, a, b, c, d] = args;
        self.steps.push((
            Kernel::Point,
            [16384, if op == 3 { 4 } else { 1 }, 1],
            [op, a, b, c, d, 0, 0, 0],
        ));
    }
    // OIHW 3x3 与行主序线性层统一排成 [kernel, in, out]。QKV 每个头补两个零通道。
    fn dense(&mut self, slots: [u32; 2], shape: [usize; 3], w: &[f32], bias: &[f32], act: u32) {
        let [cin, cout, k] = shape;
        let [input, output] = slots;
        let ic = if cin == 48 {
            64
        } else if cin == 360 {
            384
        } else {
            cin.next_multiple_of(16)
        };
        let oc = if cout == 540 {
            576
        } else {
            cout.next_multiple_of(32)
        };
        let index = |n: usize| n + n / 30 * 2;
        let wo = self.weights.len();
        let bo = self.params.len();
        self.weights.resize(wo + k * ic * oc, f16::ZERO);
        self.params.resize(bo + oc, 0.);
        for (o, &value) in bias.iter().enumerate() {
            let col = if cout == 540 { index(o) } else { o };
            self.params[bo + col] = value;
            for i in 0..cin {
                let row = if input == 6 { index(i) } else { i };
                for r in 0..k {
                    let idx = if k == 1 {
                        i * cout + o
                    } else {
                        (o * cin + i) * k + r
                    };
                    self.weights[wo + (r * ic + row) * oc + col] = f16::from_f32(w[idx]);
                }
            }
        }
        let size = if act == 3 { 256 } else { 128 };
        self.steps.push((
            Kernel::Dense,
            [size / 16, size, oc as u32 / 32],
            [
                input, output, ic as u32, oc as u32, wo as u32, bo as u32, k as u32, act,
            ],
        ));
    }

    fn parse(data: &[u8], span: bool) -> Result<Self> {
        let mut named = HashMap::new();
        let mut linear = Vec::new();
        for t in Model::decode(data)?.graph.tensors {
            let values: Vec<_> = t
                .raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&v| f32::from_le_bytes(v))
                .collect();
            if t.name.starts_with("onnx::") {
                linear.push(values);
            } else {
                named.insert(t.name, values);
            }
        }
        let mut plan = Self {
            weights: vec![],
            params: vec![0.; 384],
            steps: vec![],
        };
        let conv = |p: &mut Self, name: &str, slots: [u32; 2], i, o, act| {
            p.dense(
                slots,
                [i, o, 9],
                &named[&format!("{name}.weight")],
                &named[&format!("{name}.bias")],
                act,
            );
        };
        if span {
            plan.point([4, 0, 0, 0, 0]);
            conv(&mut plan, "conv_1.eval_conv", [0, 1], 3, 48, 0);
            plan.point([5, 1, 2, 0, 0]);
            for block in 1..=6 {
                for (i, slots) in [[2, 3], [3, 4], [4, 2]].into_iter().enumerate() {
                    conv(
                        &mut plan,
                        &format!("block_{block}.c{}_r.eval_conv", i + 1),
                        slots,
                        48,
                        48,
                        if i == 2 { 5 } else { 4 },
                    );
                }
                if block == 1 {
                    plan.point([5, 2, 7, 0, 0]);
                }
            }
            conv(&mut plan, "conv_2.eval_conv", [2, 5], 48, 48, 0);
            // 按原 Concat 顺序拼接浅层、末层、首块和第六块第一个 SiLU。
            plan.point([6, 0, 0, 0, 0]);
            let projection: Vec<_> = (0..192 * 48)
                .map(|i| named["conv_cat.weight"][(i % 48) * 192 + i / 48])
                .collect();
            plan.dense(
                [8, 4],
                [192, 48, 1],
                &projection,
                &named["conv_cat.bias"],
                0,
            );
            conv(&mut plan, "upsampler.0", [4, 9], 48, 12, 0);
            plan.point([7, 0, 0, 0, 0]);
            return Ok(plan);
        }
        plan.point([0, 0, 0, 0, 0]);
        conv(&mut plan, "conv_first", [17, 0], 3, 180, 0);
        plan.norm(0, 1, &named, "patch_embed.norm");
        for group in 0..6 {
            plan.point([1, 1, 2, 0, 0]);
            for block in 0..7 {
                let overlap = block == 6;
                let suffix = if overlap {
                    "overlap_attn".into()
                } else {
                    format!("blocks.{block}")
                };
                let path = format!("layers.{group}.residual_group.{suffix}");
                let attn = if overlap {
                    path.clone()
                } else {
                    format!("{path}.attn")
                };
                let m = &linear[(group * 7 + block) * 5..];
                plan.norm(2, 3, &named, &format!("{path}.norm1"));
                if !overlap {
                    let cab = format!("{path}.conv_block.cab");
                    conv(&mut plan, &format!("{cab}.0"), [3, 4], 180, 60, 1);
                    conv(&mut plan, &format!("{cab}.2"), [4, 5], 60, 180, 0);
                    plan.steps.push((Kernel::Pool, [180, 1, 1], [0; 8]));
                    let mut gate = [0; 8];
                    for (arg, key) in gate
                        .iter_mut()
                        .zip(["1.weight", "1.bias", "3.weight", "3.bias"])
                    {
                        *arg = plan.param(&named[&format!("{cab}.3.attention.{key}")]);
                    }
                    plan.steps.push((Kernel::Gate, [1, 1, 1], gate));
                }
                plan.dense(
                    [3, 10],
                    [180, 540, 1],
                    &m[0],
                    &named[&format!("{attn}.qkv.bias")],
                    0,
                );
                let n = if overlap { 576 } else { 256 };
                let shift = if block % 2 == 1 { 8 } else { 0 };
                let bias = plan.weights.len() as u32;
                plan.weights.extend(m[1].iter().copied().map(f16::from_f32));
                plan.steps
                    .push((Kernel::Pack, [n, 64, 1], [n, shift, 0, 0, 0, 0, 0, 0]));
                plan.steps.push((
                    Kernel::Attention,
                    [16, 6, 64],
                    [n, shift, bias, 0, 0, 0, 0, 0],
                ));
                plan.steps
                    .push((Kernel::Pack, [256, 64, 1], [n, shift, 1, 0, 0, 0, 0, 0]));
                plan.dense(
                    [6, 7],
                    [180, 180, 1],
                    &m[2],
                    &named[&format!("{attn}.proj.bias")],
                    0,
                );
                plan.point([2, 2, 7, 2, u32::from(!overlap)]);
                plan.norm(2, 3, &named, &format!("{path}.norm2"));
                plan.dense(
                    [3, 8],
                    [180, 360, 1],
                    &m[3],
                    &named[&format!("{path}.mlp.fc1.bias")],
                    1,
                );
                plan.dense(
                    [8, 7],
                    [360, 180, 1],
                    &m[4],
                    &named[&format!("{path}.mlp.fc2.bias")],
                    0,
                );
                plan.point([2, 2, 7, 2, 0]);
            }
            conv(
                &mut plan,
                &format!("layers.{group}.conv"),
                [2, 7],
                180,
                180,
                0,
            );
            plan.point([2, 1, 7, 1, 0]);
        }
        plan.norm(1, 3, &named, "norm");
        conv(&mut plan, "conv_after_body", [3, 7], 180, 180, 0);
        plan.point([2, 0, 7, 2, 0]);
        conv(&mut plan, "conv_before_upsample.0", [2, 4], 180, 64, 2);
        conv(&mut plan, "upsample.0", [4, 13], 64, 256, 0);
        plan.point([3, 0, 0, 0, 0]);
        conv(&mut plan, "conv_last", [15, 0], 64, 3, 3);
        Ok(plan)
    }
}

impl Compute {
    pub fn native_graph(data: &[u8], adapter: usize) -> Result<Option<(Self, usize)>> {
        use sha2::{Digest, Sha256};
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        let span = match format!("{:x}", Sha256::digest(data)).as_str() {
            "7e06cc65537c812d469a142ee8503a7c2cb065caa53d01945f776960d76c6ed1" => false,
            "51331a482e82a741ab7f97f933ecbfba03c15f27842d5c4eb24934819c6b0195"
            | "65acfaba6abce611c3574378c56ca65ddb48eb1e191b80947d18a179bba6029d"
            | "42efab6f1fa74b60668a2bd600123a92fccfd45c2a95322d243ee0d70ea863bb" => true,
            _ => return Ok(None),
        };
        let name = if span { "SPAN" } else { "RealHatGAN" };
        let (mut gpu, ph, family, matrix) = Self::device(adapter, true, 0, true, false)?;
        ensure!(matrix, "{name} requires KHR 16x16x16 matrices");
        unsafe {
            let limits = gpu.instance.get_physical_device_properties(ph).limits;
            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            gpu.instance.get_physical_device_properties2(
                ph,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sub),
            );
            ensure!(
                sub.supported_operations.contains(
                    vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE
                ) && limits.max_compute_shared_memory_size >= 18432
                    && limits.max_compute_work_group_invocations >= 256
                    && limits.max_compute_work_group_size[0] >= 256,
                "Insufficient subgroup support"
            );
            let plan = Plan::parse(data, span)?;
            let mem = gpu.instance.get_physical_device_memory_properties(ph);
            let frame = 128 * 128 * 3 * 4;
            for size in [
                (if span { 10 } else { 18 }) * 130 * 130 * 192 * 2,
                plan.weights.len() * 2,
                if span {
                    4
                } else {
                    64 * (256 + 576) * 192 * 2 * 2
                },
                plan.params.len() * 4,
                frame,
                frame * 4,
            ] {
                ensure!(
                    size <= limits.max_storage_buffer_range as usize,
                    "{name} exceeds Vulkan buffer limit"
                );
                gpu.buffer(&mem, size as u64)?;
            }
            gpu.upload(1, bytemuck::cast_slice(&plan.weights));
            gpu.upload(3, bytemuck::cast_slice(&plan.params));
            let sets = gpu.setup(family)?;
            for code in [
                shader!("DENSE"),
                shader!("NORM"),
                shader!("POOL"),
                shader!("GATE"),
                shader!("PACK"),
                shader!("ATTN"),
                shader!("POINT"),
            ] {
                gpu.pipeline(code, true)?;
            }
            let d = &gpu.dev;
            // 分段提交，避免 Windows 显示队列长时间无法调度。
            let segments = plan.steps.chunks(if span { 16 } else { 64 });
            gpu.more = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.commands)
                    .command_buffer_count(segments.len() as u32 - 1),
            )?;
            for (cmd, steps) in std::iter::once(gpu.cmd)
                .chain(gpu.more.iter().copied())
                .zip(segments)
            {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                let bind = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_descriptor_sets(cmd, bind, gpu.layout, 0, &sets[..1], &[]);
                for &(op, [x, y, z], args) in steps {
                    d.cmd_pipeline_barrier(
                        cmd,
                        Stage::COMPUTE_SHADER | Stage::TRANSFER,
                        Stage::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(Access::SHADER_WRITE | Access::TRANSFER_WRITE)
                            .dst_access_mask(Access::SHADER_READ | Access::SHADER_WRITE)],
                        &[],
                        &[],
                    );
                    d.cmd_bind_pipeline(cmd, bind, gpu.pipelines[op as usize]);
                    d.cmd_push_constants(
                        cmd,
                        gpu.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&args),
                    );
                    d.cmd_dispatch(cmd, x, y, z);
                }
                d.cmd_pipeline_barrier(
                    cmd,
                    Stage::COMPUTE_SHADER,
                    Stage::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(Access::SHADER_WRITE)
                        .dst_access_mask(Access::HOST_READ)],
                    &[],
                    &[],
                );
                d.end_command_buffer(cmd)?;
            }
            eprintln!(
                "Vulkan {name} 128x128 2x KHR mixed FP16/32, {} dispatches",
                plan.steps.len()
            );
        }
        Ok(Some((gpu, if span { 1 } else { 32 })))
    }
}
