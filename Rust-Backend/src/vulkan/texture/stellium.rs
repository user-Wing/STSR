use super::{Patch, Rect, TextureEngine, active_axis, vk};

// The 303-channel expert and 12-channel reconstruction are zero-padded.
pub(super) const W: usize = (7 * 9 * 96 * 96 + 2 * 96 * 320 + 12 * 9 * 320 * 320 + 9 * 96 * 16) * 2;
pub(super) const P: usize = (7 * 96 + 13 * 320 + 96 + 16) * 32 * 4;

// Keep the shared file in model order. Reblock only the 12 wide layers
// consumed by 16 × 16 cooperative loads on the matrix device.
pub(super) fn matrix_weights(data: &[u8]) -> Vec<u8> {
    let mut dst = data.to_vec();
    let start = (7 * 9 * 96 * 96 + 96 * 320) * 2;
    let mut pos = start;
    for kernel in data[start..start + 12 * 9 * 320 * 320 * 2].chunks_exact(320 * 320 * 2) {
        for rows in kernel.chunks_exact(16 * 320 * 2) {
            for col in (0..320 * 2).step_by(32) {
                for row in rows.chunks_exact(320 * 2) {
                    dst[pos..pos + 32].copy_from_slice(&row[col..col + 32]);
                    pos += 32;
                }
            }
        }
    }
    dst
}

impl TextureEngine {
    pub(super) fn record_stellium(&self, slot: usize, p: Patch, r: Rect) -> u64 {
        use vk::{AccessFlags as A, PipelineBindPoint as BP, PipelineStageFlags as S};
        let gpu = &self.gpu;
        let d = &gpu.dev;
        let cmd = self.cmds[slot];
        let dispatch = |stage: usize, parity: usize, info: [u32; 20], x, y, z| unsafe {
            d.cmd_bind_pipeline(cmd, BP::COMPUTE, gpu.pipelines[stage]);
            d.cmd_bind_descriptor_sets(
                cmd,
                BP::COMPUTE,
                gpu.layout,
                0,
                &[self.sets[slot * 2 + parity]],
                &[],
            );
            d.cmd_push_constants(
                cmd,
                gpu.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&info),
            );
            d.cmd_dispatch(cmd, x, y, z);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(A::SHADER_WRITE)
                .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE);
            d.cmd_pipeline_barrier(
                cmd,
                S::COMPUTE_SHADER,
                S::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        };
        let info = self.params(p, r, 0, 21);
        let clear = |parity, ch: u32| {
            let ring = 2 * (p.pw + 2 + p.ph) * ch;
            let mut info = info;
            info[3] = u32::from(self.matrix && ch == 320);
            dispatch(
                if ch == 96 { 0 } else { 2 },
                parity,
                info,
                ring.div_ceil(64),
                1,
                1,
            );
        };
        clear(0, 96);
        clear(1, 96);
        dispatch(1, 0, info, p.pw / 16, p.ph, 1);
        // Store the last shared features above the wide scratch area. The
        // two 1x1 projections never read the shared tensor's padding ring.
        let shared = (p.pw + 2) * (p.ph + 2) * 320;
        let mut weight = 9 * 96 * 96;
        let mut param = 32 * 96;
        let mut pixels = 0;
        for layer in 1..=21 {
            let (stage, ic, oc, k, mode, radius): (usize, u32, u32, u32, u32, u32) = match layer {
                1..=6 => (3, 96, 96, 3, 1, 19 - layer),
                7 => {
                    clear(0, 320);
                    clear(1, 320);
                    (4, 96, 320, 1, 0, 13)
                }
                8..=19 => (5, 320, 320, 3, 1 + layer % 2, 20 - layer),
                20 => (6, 320, 96, 1, 3, 1),
                _ => {
                    clear(0, 96);
                    (7, 96, 16, 3, 0, 0)
                }
            };
            let (x, gx) = active_axis(p.valid_off_x, r.w, p.pw, radius, 16);
            let (y, gy) = active_axis(p.valid_off_y, r.h, p.ph, radius, 4);
            let mut pc = info;
            pc[2..8].copy_from_slice(&[
                weight,
                param,
                mode,
                y * (p.pw + 2) + x,
                if layer == 7 { shared } else { 0 },
                if layer == 6 { shared } else { 0 },
            ]);
            let parity = (layer % 2) as usize;
            if self.matrix {
                let group = if ic == 320 && oc == 320 { 64 } else { 32 };
                dispatch(stage, parity, pc, gx, gy, oc.div_ceil(group));
                pixels += (gx * gy * 64) as u64;
            } else {
                pc[8..11].copy_from_slice(&[ic, oc, k]);
                dispatch(3, parity, pc, p.pw.div_ceil(32), p.ph, oc.div_ceil(32));
            }
            weight += k * k * ic * oc;
            param += 32 * oc;
        }
        debug_assert_eq!(weight as usize * 2, W);
        debug_assert_eq!(param as usize * 4, P);
        dispatch(gpu.pipelines.len()-1, 0, info, r.w.div_ceil(16), r.h.div_ceil(4), 1);
        pixels
    }
}
