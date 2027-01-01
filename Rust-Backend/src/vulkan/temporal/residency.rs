//! Immutable matrix pages shared by every tile. Binding 2 also holds the
//! input panel of a packed linear operation, so reserve that panel per page.
use super::{Parts, SLOTS, Seed, Upload};
use crate::vulkan::{Compute, temporal::Op};
use anyhow::Result;
use ash::vk;
use std::{collections::HashMap, ffi::CStr, ops::Range};

const MIB: usize = 1 << 20;

struct Page {
    size: usize,
    entries: Vec<usize>,
}

pub(in crate::vulkan::temporal) struct Plan {
    pages: Vec<Page>,
    panel: usize,
    pub complete: bool,
}

fn pages(
    copies: &[Upload],
    mut available: usize,
    limit: usize,
    panel: usize,
    middle: Range<usize>,
) -> Plan {
    let mut complete = true;
    let mut pages: Vec<Page> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    // Keep encoder/decoder weights local before filling up with
    // transformer projections. Only the middle can run layer by layer.
    for i in (middle.end..copies.len())
        .rev()
        .chain((0..middle.start).rev())
        .chain(middle.rev())
    {
        let upload = &copies[i];
        if upload.parts.is_empty() || !seen.insert(&upload.parts) {
            continue;
        }
        let bytes = upload
            .parts
            .iter()
            .map(|(_, r, _)| r.len())
            .sum::<usize>()
            .next_multiple_of(256);
        if bytes + panel > limit || bytes > available {
            complete = false;
            continue;
        }
        let idx = match pages.iter().position(|p| p.size + bytes <= limit) {
            Some(idx) => idx,
            None if panel + bytes <= available => {
                pages.push(Page {
                    size: panel,
                    entries: Vec::new(),
                });
                available -= panel;
                pages.len() - 1
            }
            None => {
                complete = false;
                continue;
            }
        };
        pages[idx].entries.push(i);
        pages[idx].size += bytes;
        available -= bytes;
    }
    Plan {
        pages,
        panel,
        complete,
    }
}

pub(in crate::vulkan::temporal) fn budget(
    gpu: &Compute,
    ph: vk::PhysicalDevice,
    mem: &vk::PhysicalDeviceMemoryProperties,
) -> usize {
    let (budget, used) = heap_info(gpu, ph, mem, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    if budget != 0 {
        eprintln!(
            "SeedVR2 local heap: budget={} MiB used={} MiB",
            budget >> 20,
            used >> 20
        );
    }
    // Leave room for the desktop compositor and changing heap budgets.
    budget.saturating_sub(used).saturating_sub(448 * MIB)
}

fn heap_info(
    gpu: &Compute,
    ph: vk::PhysicalDevice,
    mem: &vk::PhysicalDeviceMemoryProperties,
    flags: vk::MemoryPropertyFlags,
) -> (usize, usize) {
    let Some(ty) = mem
        .memory_types_as_slice()
        .iter()
        .find(|m| m.property_flags.contains(flags))
    else {
        return (0, 0);
    };
    let heap = ty.heap_index as usize;
    let mut info = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    unsafe {
        let Ok(exts) = gpu.instance.enumerate_device_extension_properties(ph) else {
            return (0, 0);
        };
        if !exts
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME)
        {
            return (0, 0);
        }
        gpu.instance.get_physical_device_memory_properties2(
            ph,
            &mut vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut info),
        );
    }
    (
        info.heap_budget[heap] as usize,
        info.heap_usage[heap] as usize,
    )
}

impl Seed {
    pub(in crate::vulkan::temporal) fn plan(
        &self,
        ops: &[Op],
        limits: &vk::PhysicalDeviceLimits,
        mut available: usize,
        middle: Range<usize>,
    ) -> Result<Plan> {
        let limit = (limits.max_storage_buffer_range as usize).min(1536 * MIB);
        if let Some(cap) = std::env::var_os("FUI_SEED_CACHE_MIB") {
            available = available.min(cap.to_string_lossy().parse::<usize>()?.saturating_mul(MIB));
        }
        let panel = ops
            .iter()
            .filter(|op| op[0] == 41 && op[31] != 0)
            .map(|op| op[6].next_multiple_of(64) as usize * op[8] as usize * 2 + 256)
            .max()
            .unwrap_or_default()
            .next_multiple_of(256);
        Ok(pages(&self.copies, available, limit, panel, middle))
    }

    pub(in crate::vulkan::temporal) fn pin(
        &mut self,
        gpu: &mut Compute,
        ph: vk::PhysicalDevice,
        ops: &mut [Op],
        blocks: &[[u32; 2]],
        bindings: &mut Vec<[usize; 6]>,
        middle: Range<usize>,
        host_cache: bool,
    ) -> Result<Vec<usize>> {
        let props = unsafe { gpu.instance.get_physical_device_properties(ph) };
        let mem = unsafe { gpu.instance.get_physical_device_memory_properties(ph) };
        let available = if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            budget(gpu, ph, &mem)
        } else {
            0
        };
        let mut map = HashMap::<Parts, (usize, u32)>::new();
        let mut allocated = 0;
        let mut transferred = 0;
        let Plan { pages, panel, .. } = self.plan(ops, &props.limits, available, middle)?;
        for page in pages {
            let idx = gpu.buffers.len();
            if let Err(e) = gpu.allocate(
                &mem,
                page.size as u64,
                false,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            ) {
                eprintln!("SeedVR2 cache allocation stopped: {e}");
                break;
            }
            let set = bindings.len();
            bindings.push([0, 1, idx, 3, 4, 5]);
            let mut offset = panel;
            for i in page.entries {
                map.insert(self.copies[i].parts.clone(), (set, (offset / 4) as u32));
                let copied = self.copy_to_page(gpu, i, idx, offset)?;
                transferred += copied;
                offset += copied;
                offset = offset.next_multiple_of(256);
            }
            allocated += page.size;
        }
        let sets = self.redirect(ops, blocks, &map);
        if host_cache && allocated != 0 && panel != 0 {
            use vk::MemoryPropertyFlags as M;
            let (cap, used) = heap_info(gpu, ph, &mem, M::HOST_VISIBLE | M::HOST_CACHED);
            let bytes = self.pack_spill(cap.saturating_sub(used) / 4);
            eprintln!("SeedVR2 host panels: {} MiB", bytes >> 20);
        }
        let remaining = self
            .copies
            .iter()
            .flat_map(|c| &c.parts)
            .map(|(_, r, _)| r.len())
            .sum::<usize>();
        eprintln!(
            "SeedVR2 cache: {} pages, {} MiB, {} bytes streamed per batch",
            bindings.len() - 1,
            allocated >> 20,
            remaining
        );
        if gpu.queries != vk::QueryPool::null() {
            eprintln!("SeedVR2 resident upload: {transferred} bytes");
        }
        Ok(sets)
    }

    // Keep only the nonresident projections in host panel order. On
    // memory pressure the remaining matrices can still be packed on demand.
    fn pack_spill(&mut self, mut room: usize) -> usize {
        let initial = room;
        for (i, copy) in self.copies.iter().enumerate() {
            if !copy.parts.iter().any(|p| p.2 != 0) || self.host.contains_key(&copy.parts) {
                continue;
            }
            let bytes = copy.parts.iter().map(|p| p.1.len()).sum();
            if bytes > room {
                continue;
            }
            let mut packed = Vec::new();
            if packed.try_reserve_exact(bytes).is_err() {
                break;
            }
            packed.resize(bytes, 0);
            self.upload(i, &mut packed);
            self.host.insert(copy.parts.clone(), packed);
            room -= bytes;
        }
        initial - room
    }

    // Use the existing upload ring once during initialization. Mapping
    // multi-GiB weight pages directly can put them in shared system RAM.
    fn copy_to_page(&self, gpu: &Compute, i: usize, page: usize, offset: usize) -> Result<usize> {
        let n: usize = self.copies[i].parts.iter().map(|(_, r, _)| r.len()).sum();
        let staging = &gpu.buffers[2];
        let d = &gpu.dev;
        unsafe {
            self.upload(i, std::slice::from_raw_parts_mut(staging.mapped, n));
            let cmds = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.commands)
                    .command_buffer_count(1),
            )?;
            let cmd = cmds[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_copy_buffer(
                cmd,
                staging.buffer,
                gpu.buffers[page].buffer,
                &[vk::BufferCopy::default()
                    .dst_offset(offset as u64)
                    .size(n as u64)],
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
                &[],
            );
            d.end_command_buffer(cmd)?;
            d.queue_submit(
                gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                gpu.fence,
            )?;
            d.wait_for_fences(&[gpu.fence], true, u64::MAX)?;
            d.reset_fences(&[gpu.fence])?;
            d.free_command_buffers(gpu.commands, &cmds);
        }
        Ok(n)
    }

    fn redirect(
        &mut self,
        ops: &mut [Op],
        blocks: &[[u32; 2]],
        map: &HashMap<Parts, (usize, u32)>,
    ) -> Vec<usize> {
        let mut sets = vec![0; ops.len()];
        let mut hot = [None; SLOTS];
        let stride = self.words / SLOTS as u32;
        let mut first = 0;
        for (copy, &[end, _]) in self.copies.iter_mut().zip(blocks) {
            // Empty uploads are either cache hits or split dispatches.
            // Follow the original slot until a real upload replaces it.
            if !copy.parts.is_empty() {
                hot[copy.slot] = map.get(&copy.parts).copied();
                if hot[copy.slot].is_some() {
                    copy.parts.clear();
                }
            }
            if let Some((set, offset)) = hot[copy.slot] {
                for i in first..end as usize {
                    let op = &mut ops[i];
                    if op[27] != 0 && (op[0] == 41 || op[0] == 40 && op[31] == 0) {
                        op[30] = op[30] - copy.slot as u32 * stride + offset;
                        if op[31] != 0 {
                            op[31] = 128;
                        }
                        sets[i] = set;
                    }
                }
            }
            first = end as usize;
        }
        sets
    }
}

#[cfg(test)]
mod tests {
    use super::super::schedule;
    use super::*;

    #[test]
    fn host_spill_preserves_panels_once_and_leaves_unpacked_weights_mapped() {
        let file = || {
            let mut data = memmap2::MmapMut::map_anon(2048).unwrap();
            for (i, v) in data.iter_mut().enumerate() {
                *v = (i % 251) as u8;
            }
            data.make_read_only().unwrap()
        };
        let proj = vec![(0, 0..1024, 32)];
        let mut seed = Seed {
            files: vec![file(), file()],
            copies: [
                proj.clone(),
                vec![(1, 0..512, 0)],
                proj,
                vec![(0, 1024..2048, 32)],
            ]
            .map(|parts| Upload { slot: 0, parts })
            .into(),
            host: HashMap::new(),
            words: 3 * 256,
        };
        let mut expected = [0; 1024];
        seed.upload(0, &mut expected);
        assert_ne!(expected, seed.files[0][..1024]);
        assert_eq!(seed.pack_spill(1023), 0);
        assert_eq!(seed.pack_spill(1600), 1024);
        assert_eq!(seed.host.len(), 1);
        let mut dst = [0; 1024];
        seed.upload(2, &mut dst);
        assert_eq!(dst, expected);
        assert_eq!(seed.pack_spill(2048), 1024);
        assert_eq!(seed.host.len(), 2);
    }

    #[test]
    fn paging_respects_total_and_descriptor_limits() {
        let a = vec![(0, 0..320, 0)];
        let b = vec![(0, 320..576, 0)];
        let c = vec![(0, 576..832, 0)];
        let uploads = [a.clone(), b, c, a].map(|parts| Upload { slot: 0, parts });
        assert!(
            pages(&uploads, 0, 768, 256, 0..uploads.len())
                .pages
                .is_empty()
        );
        let Plan {
            pages: p, complete, ..
        } = pages(&uploads, 1536, 768, 256, 0..uploads.len());
        assert!(complete);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].entries, [3]);
        assert_eq!(p[1].entries, [2, 1]);
        assert!(p.iter().all(|p| p.size == 768));
        let Plan {
            pages: p, complete, ..
        } = pages(&uploads, 1024, 768, 256, 0..uploads.len());
        assert!(!complete);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].entries, [3]);
        assert!(!pages(&uploads, 4096, 640, 256, 0..uploads.len()).complete);
        assert!(!pages(&uploads, 1535, 768, 256, 0..uploads.len()).complete);
        let p = pages(&uploads, 768, 768, 256, 1..4).pages;
        assert_eq!(p[0].entries, [0]);
    }

    #[test]
    fn pinned_hits_and_slot_replacement_leave_packed_convolutions_alone() {
        let file = || {
            memmap2::MmapMut::map_anon(128)
                .unwrap()
                .make_read_only()
                .unwrap()
        };
        let hot = vec![(0, 8..16, 0)];
        let cold = vec![(0, 32..40, 0)];
        let mut seed = Seed {
            files: vec![file(), file()],
            host: HashMap::new(),
            words: 3 * 64,
            copies: schedule(vec![
                cold.clone(),
                hot.clone(),
                vec![],
                hot.clone(),
                cold,
                vec![(0, 64..72, 0)],
                vec![(0, 72..80, 0)],
            ]),
        };
        let mut linear = [0; 32];
        linear[0] = 41;
        linear[27] = 5;
        linear[31] = 384;
        let mut ops = [linear; 7];
        for (op, c) in ops.iter_mut().zip(&seed.copies) {
            op[30] = c.slot as u32 * 64;
        }
        ops[2][0] = 40;
        ops[2][27] = 10;
        ops[2][30] = 384;
        ops[2][31] = 128;
        let original = ops;
        let pages = seed.redirect(
            &mut ops,
            &std::array::from_fn::<_, 7, _>(|i| [i as u32 + 1, 0]),
            &HashMap::from([(hot, (2, 4096))]),
        );
        assert_eq!(pages, [0, 2, 0, 2, 0, 0, 0]);
        assert_eq!(ops[1][30..], [4096, 128]);
        assert_eq!(ops[1], ops[3]);
        for i in [0, 2, 4, 5, 6] {
            assert_eq!(ops[i], original[i]);
        }
        assert!(seed.slot(1).is_none() && seed.slot(3).is_none() && seed.slot(6).is_some());
    }
}
