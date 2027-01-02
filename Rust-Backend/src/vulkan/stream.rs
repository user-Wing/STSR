//! 全帧 Compact 2×。两组输入输出共用卷积缓冲，在同一条队列中顺序执行。
use super::*;
use crate::{
    Args, compact,
    nvenc::Encoder,
    video::{Decoder, Output, Source},
};
use std::{
    io::{self, Write},
    os::windows::io::{FromRawHandle, OwnedHandle},
    time::{Duration, Instant},
};

// 按相邻源帧对实测。可以让 RIFE 与原帧超分重叠，也可以先让编码器接收原帧。
// 跳过冷启动，每 128 对用对称的两组样本重新选择，不重复推理或改变画质参数。
#[derive(Default)]
struct Schedule {
    pair: usize,
    times: [Duration; 2],
    encoder_first: bool,
}

impl Schedule {
    fn early(&self) -> bool {
        match self.pair % 128 {
            2..=3 | 8..=9 => false,
            4..=7 => true,
            _ => self.encoder_first,
        }
    }

    fn record(&mut self, elapsed: Duration) {
        let index = self.pair % 128;
        if (2..=9).contains(&index) {
            let slot = usize::from(self.early());
            self.times[slot] += elapsed;
        }
        if index == 9 {
            let [overlap, early] = self.times;
            self.encoder_first = early < overlap;
            eprintln!(
                "RIFE schedule: overlap={:.2}ms encoder-first={:.2}ms selected={}",
                overlap.as_secs_f64() * 250.,
                early.as_secs_f64() * 250.,
                if self.encoder_first {
                    "encoder-first"
                } else {
                    "overlap"
                }
            );
            self.times = Default::default();
        }
        self.pair += 1;
    }
}

#[cfg(test)]
#[test]
fn schedule_adapts_without_counting_startup() {
    let mut s = Schedule::default();
    for i in 0..138 {
        let is_fast = s.early() == (i < 128);
        s.record(Duration::from_millis(if is_fast { 5 } else { 20 }));
        if i == 9 {
            assert!(s.early());
        }
    }
    assert!(!s.early());
}

// 最多借出两块已经映射的输出。编码器读完归还后才允许 GPU 写同一槽。
struct Pipe<'a> {
    frames: std::sync::mpsc::SyncSender<(usize, &'a [u16])>,
    done: std::sync::mpsc::Receiver<Result<(usize, Duration)>>,
    busy: [usize; 2],
    depth: usize,
    since: Instant,
    write: Duration,
    count: u64,
    peak: usize,
}

impl<'a> Pipe<'a> {
    fn new(scope: &'a std::thread::Scope<'a, '_>, mut output: Output<io::Stdout>) -> Self {
        let (frames, incoming) = std::sync::mpsc::sync_channel::<(usize, &'a [u16])>(2);
        let (ack, done) = std::sync::mpsc::channel();
        scope.spawn(move || {
            for (slot, data) in incoming {
                let t = Instant::now();
                let status = output.send_yuv(data).map(|_| (slot, t.elapsed()));
                let failed = status.is_err();
                if ack.send(status).is_err() || failed {
                    break;
                }
            }
        });
        Self {
            frames,
            done,
            busy: [0; 2],
            depth: 1,
            since: Instant::now(),
            write: Default::default(),
            count: 0,
            peak: 1,
        }
    }

    fn wait(&mut self) -> Result<()> {
        let (slot, elapsed) = self.done.recv().context("Frame writer stopped")??;
        self.busy[slot] -= 1;
        self.write += elapsed;
        self.count += 1;
        // 用连续 8 帧实测的管道占用率调节在途帧数。慢编码器由管道反压限速。
        if self.count.is_multiple_of(8) {
            let share = self.write.as_secs_f64() / self.since.elapsed().as_secs_f64();
            if share > 0.12 {
                self.depth = 2;
            }
            if share < 0.04 {
                self.depth = 1;
            }
            self.peak = self.peak.max(self.depth);
            self.since = Instant::now();
            self.write = Default::default();
        }
        Ok(())
    }

    fn release(&mut self, slot: usize) -> Result<()> {
        while self.busy[slot] != 0 {
            self.wait()?;
        }
        Ok(())
    }

    fn send(&mut self, slot: usize, data: &'a [u16]) -> Result<()> {
        while self.busy[0] + self.busy[1] >= self.depth {
            self.wait()?;
        }
        self.frames
            .send((slot, data))
            .map_err(|_| anyhow::anyhow!("Frame writer stopped"))?;
        self.busy[slot] += 1;
        Ok(())
    }
}

pub(crate) fn eligible(opt: &Args, s: &Source) -> bool {
    opt.half()
        && !opt.plain
        && opt.tile.is_none()
        && (opt.rife.is_none()
            || (opt.order == crate::Order::RifeFirst
                && std::env::var_os("FUI_GRAPH_DEVICE").is_none()))
        && opt.scale.is_none_or(|v| v == 2)
        && s.w.is_multiple_of(16)
        && s.h.is_multiple_of(8)
        && s.w * s.h <= 1920 * 1080
}

pub fn try_run(opt: &Args, s: &Source, start: Instant) -> Result<bool> {
    let packed = opt.av1_nvenc || opt.p010 || opt.y412;
    if !eligible(opt, s) {
        ensure!(
            !packed,
            "Vulkan packed output needs 2x, auto tiling, mixed precision, width multiple of 16, height multiple of 8, up to 2073600 pixels"
        );
        return Ok(false);
    }
    let Some(model) = opt.model.as_deref() else {
        return Ok(false);
    };
    let name = model
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let path = if crate::ext(model) == "compact" {
        model.to_owned()
    } else if matches!(
        name.as_str(),
        "moesr-50k.glsl"
            | "moesr-50k.hlsl"
            | "realesr-animevideov3.pth"
            | "animejanai-v3-2x-hd-sharp1-compact-430k.pth"
            | "openproteus-compact-i2-2x-70k.pth"
    ) || (opt.p010 && crate::ext(model) == "pth") {
        compact::key(model)?.with_extension("compact")
    } else {
        ensure!(
            !packed,
            "Vulkan packed output needs a supported Compact model"
        );
        return Ok(false);
    };
    if !packed && !path.is_file() {
        return Ok(false);
    }
    let data = std::fs::read(&path).with_context(|| path.display().to_string())?;
    if !compact::verified(&data) {
        ensure!(!packed, "Unverified Vulkan packed weights");
        return Ok(false);
    }
    let net = Weights::parse(&data, opt.scale)?;
    if net.scale != 2 {
        ensure!(!packed, "Specify --scale 2 for AnimeVideoV3");
        return Ok(false);
    }
    ensure!(!opt.y412 || opt.depth == 12, "Y412 requires --depth 12");
    ensure!(
        !(opt.p010 || opt.av1_nvenc) || opt.depth == 10,
        "P010 requires --depth 10"
    );
    let (mut gpu, ph, family, matrix) = match Compute::device(
        opt.adapter,
        true,
        opt.depth,
        true,
        opt.av1_nvenc || opt.rife.is_some(),
    ) {
        Err(e) if !packed && opt.rife.is_some() => {
            eprintln!("RIFE shared Vulkan device unavailable ({e:#}), using standard stream");
            return Ok(false);
        }
        other => other?,
    };
    let info = unsafe { gpu.instance.get_physical_device_properties(ph) };
    let limits = info.limits;
    let channels = net.channels;
    let feature = (s.w + 2) * (s.h + 2) * channels * 2;
    if feature > limits.max_storage_buffer_range as usize
        || limits.max_compute_work_group_invocations < (4 * channels) as u32
        || (channels == 64 && limits.max_compute_shared_memory_size < 19008)
    {
        ensure!(
            !packed,
            "Vulkan device limits too small for full-frame packed output"
        );
        return Ok(false);
    }
    let fmt = if opt.y412 {
        2
    } else if packed {
        1
    } else {
        0
    };
    eprintln!(
        "Vulkan streaming {} FP16/32 {}x{} channels={channels} layers={} 2x layout={fmt}",
        if matrix { "KHR matrix" } else { "compute" },
        s.w,
        s.h,
        net.layers
    );
    let mem = unsafe { gpu.instance.get_physical_device_memory_properties(ph) };
    let weights: Vec<_> = net.w.iter().copied().map(half::f16::from_f32).collect();
    for size in [feature, weights.len() * 2, feature, net.p.len() * 4] {
        gpu.buffer(&mem, size as u64)?;
    }
    gpu.upload(1, bytemuck::cast_slice(&weights));
    gpu.upload(3, bytemuck::cast_slice(&net.p));
    let bytes = (s.w * s.h) as u64;
    let out = bytes
        * 4
        * match fmt {
            1 => 3,
            2 => 8,
            _ => 6,
        };
    let mut rife = None;
    let factor = if opt.rife.is_some() { opt.factor } else { 1 };
    // 原帧各有一个上传槽，两个帧间插值共用一个输出张量。与普通流相同，输出槽仍为 5、7。
    let setup = (|| -> Result<()> {
        if opt.rife.is_some() {
            rife = Some(rife::Rife::open(&gpu, ph, opt, s)?);
        }
        for i in 0..2 {
            if i == 1
                && let Some(engine) = &rife
            {
                engine.import(&mut gpu, 2)?;
            } else {
                gpu.allocate(
                    &mem,
                    bytes * 6,
                    true,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
            }
            gpu.allocate(
                &mem,
                out,
                !opt.av1_nvenc,
                if opt.av1_nvenc {
                    vk::MemoryPropertyFlags::DEVICE_LOCAL
                } else {
                    vk::MemoryPropertyFlags::HOST_CACHED
                },
                opt.av1_nvenc,
            )?;
        }
        if let Some(engine) = &rife {
            engine.import(&mut gpu, 0)?;
            engine.import(&mut gpu, 1)?;
            gpu.allocate(
                &mem,
                bytes * 6,
                true,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
        }
        Ok(())
    })();
    if let Err(e) = setup {
        if packed || opt.rife.is_none() {
            return Err(e);
        }
        eprintln!("RIFE shared GPU buffers unavailable ({e:#}), using standard stream");
        return Ok(false);
    }
    let sets = if rife.is_some() {
        gpu.setup_io(
            family,
            &[
                [4, 5],
                [4, 5],
                [6, 7],
                [6, 7],
                [10, 5],
                [10, 5],
                [4, 8],
                [10, 9],
            ],
            5,
        )?
    } else {
        gpu.setup_io(family, &[[4, 5], [4, 5], [6, 7], [6, 7]], 2)?
    };
    // NVIDIA 的 64 通道主体可复用六行邻域，末层仍用四行。
    let nvidia = info.vendor_id == 0x10de;
    let (head, tail) = if channels == 32 {
        (
            shader!("STREAM_HEAD32"),
            [
                shader!("STREAM_TAIL32"),
                shader!("STREAM_P01032"),
                shader!("STREAM_Y41232"),
            ],
        )
    } else {
        (
            shader!("STREAM_HEAD64"),
            [
                shader!("STREAM_TAIL64"),
                shader!("STREAM_P01064"),
                shader!("STREAM_Y41264"),
            ],
        )
    };
    let (body, last, rows) = match (channels, nvidia) {
        (32, true) => (shader!("STREAM_MATRIX32"), shader!("STREAM_LAST32"), 4),
        (32, false) => (shader!("STREAM_VERTICAL32"), shader!("LAST16"), 2),
        (_, true) if s.h.is_multiple_of(6) => (shader!("STREAM_VERTICAL64"), shader!("STREAM_LAST64"), 6),
        (_, true) => (shader!("STREAM_MATRIX64"), shader!("STREAM_LAST64"), 4),
        (_, false) => (shader!("WIDE16"), shader!("WIDE16"), 1),
    };
    gpu.pipeline(head, false)?;
    gpu.pipeline(if matrix { body } else { shader!("CONV16") }, matrix)?;
    if matrix && rows > 1 {
        gpu.pipeline(last, true)?;
    }
    gpu.pipeline(tail[fmt], false)?;
    let mut encoder = if opt.av1_nvenc {
        let mut timed = *s;
        timed.fps[0] = timed.fps[0]
            .checked_mul(factor as u32)
            .context("Frame rate overflow")?;
        Some(gpu.vulkan_encoder(ph, &timed, opt, [5, 7], [s.w as u32 * 2, s.h as u32 * 2])?)
    } else {
        None
    };
    let cmds = [gpu.cmd, gpu.more[0]];
    let fences = [gpu.fence, gpu.second_fence];
    for index in 0..if rife.is_some() { 3 } else { 2 } {
        let slot = index % 2;
        let shared = rife.is_some() && slot == 1;
        gpu.record_stream(
            if index == 0 {
                gpu.cmd
            } else {
                gpu.more[index - 1]
            },
            &sets[index * 2..index * 2 + 2],
            slot,
            [
                s.w as u32,
                s.h as u32,
                channels as u32,
                0,
                net.layers as u32 - 1,
                net.native as u32,
                2,
                net.clip as u32
                    | (shared as u32) << 1
                    | (opt.depth as u32) << 8
                    | u32::from(opt.hdr_peak.unwrap_or(0)) << 16,
            ],
            family,
            if matrix { rows } else { 0 },
        )?;
    }
    if rife.is_some() {
        gpu.record_inputs(&sets, family, s)?;
    }
    let mut decoder = Decoder::start(opt, s, None, 1)?;
    let mut stdout = io::stdout();
    let mut y4m = if packed {
        None
    } else {
        Some(Output::new(io::stdout(), s, 2, factor, opt, true)?)
    };
    let mut received = 0u64;
    let limit = opt.frames.unwrap_or(u64::MAX);
    let submit = |cmd: vk::CommandBuffer, slot: usize| -> Result<()> {
        let info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        unsafe {
            gpu.dev.queue_submit(gpu.queue, &[info], fences[slot])?;
        }
        Ok(())
    };
    let wait = |slot: usize, profile: bool| -> Result<()> {
        unsafe {
            gpu.dev.wait_for_fences(&[fences[slot]], true, u64::MAX)?;
            gpu.dev.reset_fences(&[fences[slot]])?;
            if profile && gpu.queries != vk::QueryPool::null() {
                let mut t = [0u64; 5];
                gpu.dev.get_query_pool_results(
                    gpu.queries,
                    5 * slot as u32,
                    &mut t,
                    vk::QueryResultFlags::TYPE_64,
                )?;
                let ms = |i: usize| (t[i + 1] - t[i]) as f32 * gpu.tick_ns / 1e6;
                eprintln!(
                    "GPU head={:.3} body={:.3} last={:.3} tail={:.3} ms",
                    ms(0),
                    ms(1),
                    ms(2),
                    ms(3)
                );
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| -> Result<()> {
        let mut pipe = if rife.is_some() {
            y4m.take().map(|output| Pipe::new(scope, output))
        } else {
            None
        };
        let mut send = |slot: usize, pipe: &mut Option<Pipe<'_>>| -> Result<()> {
            if let Some(enc) = &mut encoder {
                enc.send(slot as i32)?;
            } else {
                let b = &gpu.buffers[5 + slot * 2];
                let data = unsafe {
                    std::slice::from_raw_parts(b.mapped.cast::<u16>(), b.size as usize / 2)
                };
                // 已等待 Vulkan 栅栏。借给写线程时，下一次提交复用此槽前必须 release。
                if let Some(pipe) = pipe {
                    pipe.send(slot, data)?;
                } else if let Some(output) = &mut y4m {
                    output.send_yuv(data)?;
                } else if !opt.discard {
                    stdout.write_all(bytemuck::cast_slice(data))?;
                }
            }
            Ok(())
        };
        if let Some(engine) = rife.as_mut() {
            eprintln!("RIFE DirectML -> Vulkan shared FP32, originals bypass RIFE, {factor}x");
            let prepare = |idx: usize, frame: &[u16]| -> Result<Vec<f32>> {
                gpu.upload([4, 10][idx], bytemuck::cast_slice(frame));
                submit(gpu.more[2 + idx], 1)?;
                let samples = crate::video::scene_samples(frame);
                wait(1, false)?;
                Ok(samples)
            };
            let mut idx = 0;
            let mut a = prepare(idx, decoder.read_yuv()?.context("No frames decoded")?)?;
            let mut schedule = Schedule::default();
            let mut generated = 0;
            let mut inference = Duration::ZERO;
            let mut generate = |idx, step, pipe: &mut Option<Pipe<'_>>| -> Result<()> {
                let t = Instant::now();
                engine.run(idx, step, factor)?;
                inference += t.elapsed();
                generated += 1;
                if let Some(p) = pipe {
                    p.release(1)?;
                }
                submit(cmds[1], 1)
            };
            loop {
                let time = Instant::now();
                let count = (limit - received).min(factor as u64) as usize;
                let next = if count > 1 {
                    decoder
                        .read_yuv()?
                        .map(|b| prepare(1 - idx, b))
                        .transpose()?
                } else {
                    None
                };
                let cut = next
                    .as_ref()
                    .is_none_or(|b| crate::scene_cut(&a, b, opt.scene_threshold));
                if let Some(p) = &mut pipe {
                    p.release(0)?;
                }
                submit(if idx == 0 { gpu.cmd } else { gpu.more[1] }, 0)?;
                // 原帧先入 Vulkan 队列；推理只处理两个原帧之间的时刻。
                if !cut && !schedule.early() {
                    generate(idx, 1, &mut pipe)?;
                }
                wait(0, true)?;
                send(0, &mut pipe)?;
                if !cut && schedule.early() {
                    generate(idx, 1, &mut pipe)?;
                }
                received += 1;
                for step in 1..count {
                    if cut {
                        send(0, &mut pipe)?;
                    } else {
                        wait(1, true)?;
                        send(1, &mut pipe)?;
                        if step + 1 < count {
                            generate(idx, step + 1, &mut pipe)?;
                        }
                    }
                    received += 1;
                }
                if !cut && count == factor {
                    schedule.record(time.elapsed());
                }
                if received >= limit {
                    break;
                }
                let Some(b) = next else { break };
                a = b;
                idx = 1 - idx;
            }
            if let Some(p) = &mut pipe {
                p.release(0)?;
                p.release(1)?;
                eprintln!("Y4M adaptive queue depth={} peak={}", p.depth, p.peak);
            }
            eprintln!(
                "RIFE generated={generated} output={received} DML={:.3}s",
                inference.as_secs_f64()
            );
        } else {
            let mut sent = 0u64;
            loop {
                if sent < limit
                    && let Some(frame) = decoder.read_yuv()?
                {
                    let slot = sent as usize % 2;
                    gpu.upload(4 + slot * 2, bytemuck::cast_slice(frame));
                    submit(cmds[slot], slot)?;
                    sent += 1;
                    if sent == 1 {
                        continue;
                    }
                }
                if sent == received {
                    break;
                }
                let slot = received as usize % 2;
                wait(slot, true)?;
                send(slot, &mut pipe)?;
                received += 1;
                if received == sent {
                    break;
                }
            }
        }
        Ok(())
    })?;
    ensure!(received > 0, "No frames decoded");
    if let Some(enc) = &mut encoder {
        enc.send(-1)?;
    }
    stdout.flush()?;
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "frames={received} elapsed={elapsed:.3}s fps={:.2}",
        received as f64 / elapsed
    );
    Ok(true)
}
impl Compute {
    pub(super) fn external_barrier(&self, cmd: vk::CommandBuffer, dest: &Buffer, family: u32, release: bool) {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let d = &self.dev;
        unsafe {
            let mut b = vk::BufferMemoryBarrier::default()
                .buffer(dest.buffer)
                .size(vk::WHOLE_SIZE);
            let (src, dst) = if release {
                b = b
                    .src_access_mask(A::SHADER_READ | A::SHADER_WRITE)
                    .src_queue_family_index(family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL);
                (S::COMPUTE_SHADER, S::BOTTOM_OF_PIPE)
            } else {
                b = b
                    .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(family);
                (S::TOP_OF_PIPE, S::COMPUTE_SHADER)
            };
            d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &[], &[b], &[]);
        }
    }

    pub(super) fn vulkan_encoder(&self, ph: vk::PhysicalDevice, s: &Source, opt: &Args,
        slots: [usize; 2], size: [u32; 2]) -> Result<Encoder> {
        let root = std::env::current_exe()?.parent().unwrap().to_owned();
        let path = if root.join("tools/linalg").is_dir() {
            root.join("tools/linalg")
        } else {
            root.join("linalg")
        };
        unsafe {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            self.instance.get_physical_device_properties2(
                ph,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
            );
            ensure!(
                id.device_luid_valid != 0,
                "Vulkan device has no Windows LUID"
            );
            let api = khr::external_memory_win32::Device::new(&self.instance, &self.dev);
            let handle = |i: usize| -> Result<OwnedHandle> {
                let h = api.get_memory_win32_handle(
                    &vk::MemoryGetWin32HandleInfoKHR::default()
                        .memory(self.buffers[i].memory)
                        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32),
                )?;
                Ok(OwnedHandle::from_raw_handle(h as _))
            };
            let sizes = slots.map(|i| {
                self.dev
                    .get_buffer_memory_requirements(self.buffers[i].buffer)
                    .size
            });
            Encoder::open_vulkan(
                &path,
                id.device_luid,
                [handle(slots[0])?, handle(slots[1])?],
                sizes,
                size,
                s,
                opt,
            )
        }
    }

    fn record_stream(
        &self,
        cmd: vk::CommandBuffer,
        sets: &[vk::DescriptorSet],
        slot: usize,
        mut shape: [u32; 8],
        family: u32,
        rows: u32,
    ) -> Result<()> {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let [width, height, ch, _, last, ..] = shape;
        let d = &self.dev;
        let dest = &self.buffers[5 + slot * 2];
        let query = 5 * slot as u32;
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let barrier = |from, to, src, dst| {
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
            let transfer = |release| self.external_barrier(cmd, dest, family, release);
            // 两个列表复用同一对特征图。首帧之前的填零和前帧尾部读取均须完成。
            barrier(
                S::TRANSFER | S::COMPUTE_SHADER,
                S::COMPUTE_SHADER,
                A::TRANSFER_WRITE | A::SHADER_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
            );
            if dest.mapped.is_null() {
                transfer(false)
            }
            if shape[7] & 2 != 0 {
                rife::handoff(
                    self,
                    cmd,
                    self.buffers[6].buffer,
                    family,
                    A::SHADER_READ,
                    false,
                );
            }
            let profile = self.queries != vk::QueryPool::null();
            if profile {
                d.cmd_reset_query_pool(cmd, self.queries, query, 5);
                d.cmd_write_timestamp(cmd, S::TOP_OF_PIPE, self.queries, query);
            }
            for layer in 0..=last + 1 {
                let (stage, x, y, z) = if layer == 0 {
                    (0, width / 16, height, 1)
                } else if layer > last {
                    (self.pipelines.len() - 1, width / 16, height / 4, 1)
                } else if rows == 0 {
                    (1, width.div_ceil(32), height, ch / 32)
                } else if rows == 1 {
                    (1, width / 16, height, 1)
                } else if layer == last {
                    (2, width / 16, height / rows.min(4), if ch == 32 { 1 } else { 3 })
                } else {
                    (1, width / 16, height / rows, ch / 32)
                };
                shape[3] = layer;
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
                d.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&shape),
                );
                d.cmd_dispatch(cmd, x, y, z);
                if layer <= last {
                    barrier(
                        S::COMPUTE_SHADER,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        A::SHADER_READ,
                    );
                } else if dest.mapped.is_null() {
                    transfer(true)
                } else {
                    barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
                }
                if profile
                    && let Some(i) = [0, last - 1, last, last + 1]
                        .iter()
                        .position(|&n| n == layer)
                {
                    d.cmd_write_timestamp(
                        cmd,
                        S::BOTTOM_OF_PIPE,
                        self.queries,
                        query + i as u32 + 1,
                    );
                }
            }
            if shape[7] & 2 != 0 {
                rife::handoff(
                    self,
                    cmd,
                    self.buffers[6].buffer,
                    family,
                    A::SHADER_READ,
                    true,
                );
            }
            d.end_command_buffer(cmd)?;
        }
        Ok(())
    }
}
