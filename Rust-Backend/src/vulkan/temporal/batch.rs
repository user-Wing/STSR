//! Share streamed transformer matrices across tiles. Each encoder leaves its
//! live features at the bottom of its workspace. Process encoders forwards
//! and decoders backwards so their large temporary regions can overlap.
use super::{Compute, Op, Temporal, weights};
use anyhow::{Result, ensure};
use ash::vk;
use std::{
    io::{Read, Seek},
    ops::Range,
};

pub(super) struct Batch {
    pub count: usize,
    pub middle: Range<usize>,
    stride: usize,
    io: usize,
}

impl Batch {
    pub fn new(
        ops: &[Op],
        seed: Option<&weights::Seed>,
        blocks: &[[u32; 2]],
        sizes: &[u32; 6],
        limits: &vk::PhysicalDeviceLimits,
        available: usize,
    ) -> Result<Self> {
        let mut batch = Self {
            count: 1,
            middle: 0..blocks.len(),
            stride: 0,
            io: sizes[5] as usize,
        };
        let header = &ops[0];
        let [first, end, step] = [header[6], header[7], header[8]];
        if available == 0 || step == 0 {
            return Ok(batch);
        }
        ensure!(
            first > 0 && first < end && end < blocks.last().unwrap()[0] && step <= sizes[0],
            "Invalid SeedVR2 workspace span"
        );
        let left = blocks.partition_point(|b| b[0] < first) + 1;
        let right = blocks.partition_point(|b| b[0] <= end);
        if left >= right {
            return Ok(batch);
        }
        batch.middle = left..right;
        let align = (limits.min_storage_buffer_offset_alignment as usize / 4).max(1);
        batch.stride = (step as usize).next_multiple_of(align);
        batch.io = batch.io.next_multiple_of(align);
        let base: usize = sizes.iter().map(|&n| n as usize * 4).sum();
        let left = available.saturating_sub(base);
        // Do this before allocating any extra workspaces. Even when one
        // workspace would fit with all the weights, five may force a spill.
        let requested = match std::env::var("FUI_SEED_BATCH") {
            Ok(n) => n.parse::<usize>()?,
            Err(_) => {
                if let Some(seed) = seed
                    && seed.plan(ops, limits, left, batch.middle.clone())?.complete
                {
                    return Ok(batch);
                }
                5
            }
        };
        let cap = limits.max_storage_buffer_range as usize / 4;
        let extra = (left / 4 / 4 / batch.stride)
            .min(cap.saturating_sub(sizes[0] as usize) / batch.stride)
            .min(cap.saturating_sub(sizes[5] as usize) / batch.io);
        batch.count = requested.clamp(1, 12).min(extra + 1);
        Ok(batch)
    }

    pub fn step(&self, buffer: usize) -> usize {
        match buffer {
            0 => self.stride,
            5 => self.io,
            _ => 0,
        }
    }

    pub fn stream(&mut self, seed: &weights::Seed, slices: &[(u32, u32)]) {
        let mut uploads = (0..slices.len()).filter(|&i| seed.slot(i).is_some());
        if let Some(first) = uploads.next() {
            let last = uploads.next_back().unwrap_or(first);
            if !self.middle.contains(&first)
                || !self.middle.contains(&last)
                || slices[first..=last].iter().any(|&(_, n)| n != 1)
            {
                self.count = 1;
            }
            self.middle = first..last + 1;
        } else {
            self.count = 1;
            self.middle = 0..0;
        }
        eprintln!(
            "SeedVR2 tiles per upload: {}, workspace step={} KiB",
            self.count,
            self.stride / 256
        );
    }

    pub fn bind(&self, gpu: &Compute, sets: &[vk::DescriptorSet], sizes: &[u32; 6]) {
        // The allocated batch may have shrunk after pinning. The shader
        // writes its sentinel at the last float of the descriptor window.
        if self.count == 1 && gpu.buffers[5].size == u64::from(sizes[5]) * 4 {
            return;
        }
        for (lane, pages) in sets.chunks_exact(sets.len() / self.count).enumerate() {
            for &set in pages {
                for i in [0, 5] {
                    let offset = (lane * self.step(i) * 4) as u64;
                    gpu.bind_slice(set, i as u32, i, offset, u64::from(sizes[i]) * 4);
                }
            }
        }
    }
}

impl Temporal {
    pub(super) fn run_batch(&mut self, rgb: &[f32]) -> Result<Vec<&[f32]>> {
        let start = std::time::Instant::now();
        let n = rgb.len() / self.input;
        ensure!(
            (1..=self.batch.count).contains(&n) && rgb.len() == n * self.input,
            "Invalid temporal batch"
        );
        if let Some(file) = &mut self.weights {
            file.rewind()?;
        }
        let gpu = &self.gpu;
        let io = gpu.buffers[5].mapped.cast::<f32>();
        let sentinel = self.input.max(self.output);
        let len = self.blocks.len();
        let stream = self.batch.middle.clone();
        unsafe {
            for (lane, input) in rgb.chunks_exact(self.input).enumerate() {
                let ptr = io.add(self.batch.io * lane);
                std::ptr::copy_nonoverlapping(input.as_ptr(), ptr, self.input);
                ptr.add(sentinel).write(f32::NAN);
            }
            let uploaded = std::cell::Cell::new(0usize);
            let stage = |i| {
                if let Some(seed) = &self.seed
                    && let Some(slot) = seed.slot(i)
                {
                    let dst = gpu.buffers[2].mapped.add(slot.start);
                    let bytes = seed.upload(i, std::slice::from_raw_parts_mut(dst, slot.len()));
                    uploaded.set(uploaded.get() + bytes);
                }
            };
            let submit = |cmds: &[vk::CommandBuffer], preload: usize| -> Result<()> {
                if cmds.is_empty() {
                    return Ok(());
                }
                let info = vk::SubmitInfo::default().command_buffers(cmds);
                gpu.dev.queue_submit(gpu.queue, &[info], gpu.fence)?;
                stage(preload);
                gpu.dev.wait_for_fences(&[gpu.fence], true, u64::MAX)?;
                gpu.dev.reset_fences(&[gpu.fence])?;
                Ok(())
            };
            let commands = &self.recorded[..len * n];
            for lane in commands.chunks_exact(len) {
                submit(&lane[..stream.start], len)?;
            }
            stage(stream.start);
            let mut group = Vec::with_capacity(n);
            for i in stream.clone() {
                if let Some(file) = &mut self.weights {
                    let bytes = self.blocks[i][1] as usize * 4;
                    file.read_exact(std::slice::from_raw_parts_mut(gpu.buffers[1].mapped, bytes))?;
                }
                group.clear();
                group.extend(commands.chunks_exact(len).map(|lane| lane[i]));
                submit(&group, i + 1)?;
            }
            for lane in commands.rchunks_exact(len) {
                submit(&lane[stream.end..], len)?;
            }
            let mut results = Vec::with_capacity(n);
            for lane in 0..n {
                let ptr = io.add(self.batch.io * lane);
                ensure!(
                    ptr.add(sentinel).read() == 1.0,
                    "Temporal output was not written"
                );
                if gpu.export {
                    // The packing pass checks non-finite pixels on the GPU.
                    continue;
                }
                let tile = std::slice::from_raw_parts(ptr, self.output);
                ensure!(
                    tile.iter().all(|v| v.is_finite()),
                    "Non-finite Vulkan output"
                );
                results.push(tile);
            }
            if gpu.queries != vk::QueryPool::null() && self.seed.is_some() {
                eprintln!(
                    "SeedVR2 tiles={n} upload={} us={}",
                    uploaded.get(),
                    start.elapsed().as_micros()
                );
            }
            Ok(results)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformer_windows_exclude_straddling_blocks_and_align_views() {
        let mut header = [0; 32];
        let sizes = [1024, 8, 128, 96, 64, 25];
        let blocks = [[2, 0], [6, 0], [9, 0], [13, 0], [17, 0]];
        let limits = vk::PhysicalDeviceLimits {
            min_storage_buffer_offset_alignment: 256,
            max_storage_buffer_range: 1 << 20,
            ..Default::default()
        };
        let plan = |op: &Op| {
            Batch::new(
                std::slice::from_ref(op),
                None,
                &blocks,
                &sizes,
                &limits,
                1 << 20,
            )
        };
        assert_eq!(plan(&header).unwrap().count, 1);
        header[6..9].copy_from_slice(&[4, 15, 180]);
        let batch = plan(&header).unwrap();
        assert_eq!(batch.middle, 2..4);
        assert_eq!(batch.step(0), 192);
        assert_eq!(batch.step(5), 64);
        assert_eq!(batch.step(2), 0);
        header[8] = 1025;
        assert!(plan(&header).is_err());
    }
}
