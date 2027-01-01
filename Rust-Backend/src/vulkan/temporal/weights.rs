//! SeedVR2 v2 caches keep small constants inline and reference the original
//! safetensors by byte range. A small staging cache overlaps upload and inference.
#[path = "residency.rs"]
pub(super) mod residency;
use super::{
    Op,
    fp8::{self, KEEP, W8},
};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, ops::Range, path::Path};

// GMFSS graphs also contain size-dependent grids. Compare only model
// parameters, so a narrower local graph must still use the same network.
pub(super) fn pair_key(file: &mut fs::File, ops: &[Op], blocks: &[[u32; 2]]) -> Result<[u8; 32]> {
    use std::io::{Read, Seek, SeekFrom};
    let mut hash = Sha256::new();
    let (mut base, mut start) = (0u64, 0usize);
    for &[stop, words] in blocks {
        for row in &ops[start..stop as usize] {
            if row[0] != 40 {
                continue;
            }
            let n = u64::from(row[6]);
            for (src, len) in [(row[3], n * u64::from(row[8])), (row[5], n)] {
                if src == i32::MIN as u32 {
                    continue;
                }
                let offset = u64::from(!src);
                ensure!(
                    offset + len <= u64::from(words),
                    "Invalid GMFSS parameter range"
                );
                file.seek(SeekFrom::Start((base + offset) * 4))?;
                hash.update(len.to_le_bytes());
                ensure!(
                    std::io::copy(&mut file.take(len * 4), &mut hash)? == len * 4,
                    "Truncated GMFSS weights"
                );
            }
        }
        start = stop as usize;
        base += u64::from(words);
    }
    Ok(hash.finalize().into())
}

// Video and text projections reuse either one or three adjacent matrices.
const SLOTS: usize = 3;
// File, source bytes and signed K (positive FP16, negative FP8, zero raw).
type Parts = Vec<(usize, Range<usize>, isize)>;

struct Upload {
    slot: usize,
    parts: Parts,
}

fn schedule(copies: Vec<Parts>) -> Vec<Upload> {
    let mut resident: [Parts; SLOTS] = Default::default();
    let mut used = [0; SLOTS];
    copies
        .into_iter()
        .enumerate()
        .map(|(i, mut parts)| {
            // Split dispatches still read the previous slot. Neither an empty
            // batch nor a cache hit may overwrite an in-flight matrix.
            let slot = if parts.is_empty() {
                0
            } else if let Some(slot) = resident.iter().position(|p| *p == parts) {
                parts.clear();
                used[slot] = i + 1;
                slot
            } else {
                let slot = (0..SLOTS).min_by_key(|&s| used[s]).unwrap();
                resident[slot].clone_from(&parts);
                used[slot] = i + 1;
                slot
            };
            Upload { slot, parts }
        })
        .collect()
}

pub(super) struct Seed {
    files: Vec<Mmap>,
    copies: Vec<Upload>,
    host: HashMap<Parts, Vec<u8>>,
    pub words: u32,
}

impl Seed {
    pub fn load(path: &Path, ops: &mut [Op], blocks: &[[u32; 2]], pack: bool) -> Result<Self> {
        let dir = path.parent().unwrap().join("weights");
        let read = |name: &str, expected: &str| -> Result<Mmap> {
            let path = dir.join(name);
            let mut opts = fs::File::options();
            opts.read(true);
            #[cfg(windows)]
            std::os::windows::fs::OpenOptionsExt::share_mode(&mut opts, 1);
            let file = opts
                .open(&path)
                .with_context(|| format!("Read {}", path.display()))?;
            // SAFETY: linked checkpoints are immutable for the entire graph
            // lifetime. The OS can share their clean pages between processes.
            let data = unsafe { Mmap::map(&file)? };
            ensure!(
                format!("{:x}", Sha256::digest(&data[..])) == expected,
                "SeedVR2 weight checksum mismatch: {name}"
            );
            Ok(data)
        };
        let has_fp8 = ops.iter().any(|r| r[0] == 41 && r[27] == W8);
        let has_original = !has_fp8
            || ops
                .iter()
                .any(|r| matches!(r[0], 40 | 41) && matches!(r[27], 1 | 5));
        let original = || {
            read(
                "seedvr2_3b_fp16.safetensors",
                "98669fd2c06df5eca88baf68cd5c478775c8e61fc110e598c52b350145ea2660",
            )
        };
        let quantized = || {
            read(
                "seedvr2_3b_stsr_fp8_e4m3fn_row.safetensors",
                "1faaebbbeb5db9ba9f3bf47a411fc65ec6c80ed383861b7d1b38e1735e4c344d",
            )
        };
        let mut files = vec![
            if has_original {
                original()?
            } else {
                quantized()?
            },
            read(
                "seedvr2_ema_vae_fp16.safetensors",
                "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
            )?,
        ];
        let qfile = if has_fp8 && has_original {
            files.push(quantized()?);
            2
        } else {
            0
        };
        let rows = has_fp8
            .then(|| fp8::Rows::parse(&files[qfile]))
            .transpose()?;
        let mut copies = Vec::new();
        let mut words = 1;
        let mut start = 0;
        for &[stop, _] in blocks {
            let mut batch = Vec::new();
            let mut size = 0usize;
            for row in &mut ops[start..stop as usize] {
                if !matches!(row[0], 40 | 41) || row[27] == 0 {
                    continue;
                }
                ensure!(
                    (row[0] == 40 && matches!(row[27], 1 | 2 | 10))
                        || (row[0] == 41 && matches!(row[27], 5 | 6 | W8 | KEEP) && row[9] == 1),
                    "Invalid SeedVR2 matrix storage"
                );
                let q = row[27] == W8;
                let source = if matches!(row[27], W8 | KEEP) {
                    ensure!(has_fp8, "Missing SeedVR2 E4M3FN checkpoint");
                    qfile
                } else {
                    (row[27] as usize & 3) - 1
                };
                let offset = row[28] as usize + ((row[29] as usize) << 30);
                let n = row[if row[0] == 40 { 6 } else { 7 }] as usize;
                let len = n
                    .checked_mul(row[8] as usize)
                    .and_then(|x| {
                        x.checked_mul(if q {
                            1
                        } else if row[27] == 10 {
                            6
                        } else {
                            2
                        })
                    })
                    .context("SeedVR2 matrix overflow")?;
                ensure!(
                    len.is_multiple_of(4)
                        && offset <= files[source].len()
                        && len <= files[source].len() - offset
                        && len + size <= 1 << 30,
                    "Invalid SeedVR2 matrix range"
                );
                if pack && packable(row) {
                    continue;
                }
                row[30] = (size / 4) as u32;
                let panel = if pack && linear(row, true) {
                    row[8] as isize
                } else {
                    0
                };
                batch.push((source, offset..offset + len, if q { -panel } else { panel }));
                size += len;
                if q {
                    let first = rows.as_ref().unwrap().scale(offset, n, row[8] as usize)?;
                    batch.push((source, first..first + 4 * n, 0));
                    size += 4 * n;
                }
            }
            words = words.max((size / 4) as u32);
            copies.push(batch);
            start = stop as usize;
        }
        let stride = words.next_multiple_of(64);
        let copies = schedule(copies);
        let mut start = 0;
        for (upload, &[stop, _]) in copies.iter().zip(blocks) {
            for op in &mut ops[start..stop as usize] {
                if matches!(op[0], 40 | 41) && op[27] != 0 {
                    op[30] += upload.slot as u32 * stride;
                }
            }
            start = stop as usize;
        }
        Ok(Self {
            files,
            copies,
            host: HashMap::new(),
            words: SLOTS as u32 * stride,
        })
    }

    /// The caller only lends the slot not being read by the GPU.
    pub fn slot(&self, i: usize) -> Option<Range<usize>> {
        let upload = self.copies.get(i)?;
        let bytes = self.words as usize / SLOTS * 4;
        let first = upload.slot * bytes;
        (!upload.parts.is_empty()).then_some(first..first + bytes)
    }

    pub fn upload(&self, i: usize, dst: &mut [u8]) -> usize {
        if let Some(packed) = self.host.get(&self.copies[i].parts) {
            dst[..packed.len()].copy_from_slice(packed);
            return packed.len();
        }
        let mut start = 0;
        for (source, range, k) in &self.copies[i].parts {
            let end = start + range.len();
            let src = &self.files[*source][range.clone()];
            match k.cmp(&0) {
                std::cmp::Ordering::Equal => dst[start..end].copy_from_slice(src),
                std::cmp::Ordering::Less => {
                    fp8::panels(&mut dst[start..end], src, k.unsigned_abs())
                }
                std::cmp::Ordering::Greater => panels(&mut dst[start..end], src, *k as usize),
            }
            start = end;
        }
        start
    }
}

// Read a whole 16x16 panel in contiguous order during coopMatLoad.
fn panels(dst: &mut [u8], src: &[u8], k: usize) {
    for (out, rows) in dst.chunks_exact_mut(32 * k).zip(src.chunks_exact(32 * k)) {
        for (col, panel) in out.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            for (line, row) in panel
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(rows.chunks_exact(2 * k))
            {
                line.copy_from_slice(&row[col * 32..col * 32 + 32]);
            }
        }
    }
}

fn linear(op: &Op, linked: bool) -> bool {
    op[0] == 41
        && op[9] == 1
        && (op[3] as i32) >= 0
        && (op[5] == i32::MIN as u32 || linked && (op[5] as i32) < 0)
        && (op[6].is_multiple_of(64) || linked && op[6] == 58)
        && op[7].is_multiple_of(64)
        && op[8].is_multiple_of(16)
}

pub(super) fn upsample(op: &Op) -> bool {
    op[0] == 40
        && op[16..25] == [4, 4, 1, 2, 2, 1, 1, 1, 0]
        && op[26] == 1
        && op[13] == op[10] * 2
        && op[14] == op[11] * 2
}

fn vae_downsample(op: &Op) -> bool {
    matches!(op[27], 2 | 10)
        && op[9] == 1
        && op[12] == 1
        && op[15] == 1
        && op[16..25] == [3, 3, 1, 2, 2, 1, 0, 0, 0]
        && op[10] == op[13] * 2 + 1
        && op[11] == op[14] * 2 + 1
        && op[25].is_multiple_of(32)
        && op[6].is_multiple_of(64)
        && op[7].is_multiple_of(64)
        && op[13].is_multiple_of(16)
}

fn packable(op: &Op) -> bool {
    op[0] == 40
        && (matches!(op[27], 2 | 10) || op[27] == 0 && (op[3] as i32) < 0)
        && (op[4] as i32) >= 0
        && (op[5] as i32) < 0
        && (upsample(op)
            && op[10].is_multiple_of(16)
            && op[6].is_multiple_of(64)
            && op[25].is_multiple_of(16)
            && op[27] == 0
            || op[26] == 0 && vae_downsample(op)
            || op[26] == 0
                && op[19..22] == [1, 1, 1]
                && op[24] == 0
                && (0..3).all(|i| op[13 + i] + op[16 + i] == op[10 + i] + 2 * op[22 + i] + 1)
                && op[13].is_multiple_of(16)
                && op[7].is_multiple_of(32))
        && op[25] >= 8
        && op[6].is_multiple_of(16)
}

// Internal tag for the VAE's 16x16 panels. Only used after checking
// the original file range and packing the whole filter.
pub(super) const VAE_PANELS: u32 = 16;

/// Pack channel-major filters once for HWC cooperative matrices.
/// The input activation layout is changed by the PACK shader at dispatch.
pub(super) fn pack_conv(
    file: &mut fs::File,
    ops: &mut [Op],
    bases: &[u32],
    flow: &std::ops::Range<usize>,
    seed: Option<&Seed>,
) -> Result<(Vec<u32>, u32)> {
    use half::{f16, slice::HalfFloatSliceExt};
    use std::io::{Read, Seek, SeekFrom};
    let mut scratch = 0;
    let mut packed = Vec::<u32>::new();
    for (i, (op, &base)) in ops.iter_mut().zip(bases).enumerate() {
        if flow.contains(&i) || !matches!(op[0], 40 | 41) {
            continue;
        }
        op[31] = 0;
        if linear(op, seed.is_some()) {
            let words = op[6].next_multiple_of(64) * op[8] / 2;
            if let Some(seed) = seed
                && matches!(op[27], 5 | 6 | W8 | KEEP)
            {
                op[31] = 2 * seed.words;
                scratch = scratch.max(words);
            } else if seed.is_none() && op[27] == 0 && (op[4] as i32) < 0 {
                let len = (op[8] * op[7]) as usize;
                let mut kernel = vec![0f32; len];
                file.seek(SeekFrom::Start(u64::from(base + !op[4]) * 4))?;
                file.read_exact(bytemuck::cast_slice_mut(&mut kernel))?;
                let start = packed.len();
                op[28] = 2 * start as u32;
                packed.resize(start + len / 2, 0);
                let dst: &mut [f16] = bytemuck::cast_slice_mut(&mut packed[start..]);
                dst.convert_from_f32_slice(&kernel);
                // The first aligned nonzero half offset marks this as packed.
                op[31] = 16;
                scratch = scratch.max(words + 8);
            }
            continue;
        }
        if !packable(op) {
            continue;
        }
        let m = op[6] as usize;
        let channels = op[25] as usize;
        let padded = channels.next_multiple_of(16);
        let taps = (op[16] * op[17] * op[18]) as usize;
        let outputs = m.next_multiple_of(64);
        let start = packed.len();
        let weights = start + 16 * outputs;
        packed.resize(weights + outputs * padded * taps / 2, 0);
        if op[5] != i32::MIN as u32 {
            file.seek(SeekFrom::Start(u64::from(base + !op[5]) * 4))?;
            file.read_exact(bytemuck::cast_slice_mut(&mut packed[start..start + m]))?;
            for i in 1..16 {
                packed.copy_within(start..start + m, start + i * outputs);
            }
        }
        let len = m * channels * taps;
        ensure!(
            channels * taps == op[8] as usize,
            "Invalid temporal convolution dimensions"
        );
        let mut half = vec![f16::ZERO; len];
        if matches!(op[27], 2 | 10) {
            // This range was validated in Seed::load before changing the op.
            let vae = &seed.context("Missing SeedVR2 VAE")?.files[1];
            let offset = op[28] as usize + ((op[29] as usize) << 30);
            if op[27] == 10 {
                // The first causal image repeats at each temporal tap. Sum in
                // FP32 before the single rounding used by the tensor kernels.
                ensure!(taps == 9, "Invalid SeedVR2 head convolution");
                let raw: &[f16] = bytemuck::cast_slice(&vae[offset..offset + 6 * len]);
                for (src, dst) in raw
                    .as_chunks::<27>()
                    .0
                    .iter()
                    .zip(half.as_chunks_mut::<9>().0)
                {
                    for k in 0..9 {
                        dst[k] = f16::from_f32(
                            src[k].to_f32() + src[k + 9].to_f32() + src[k + 18].to_f32(),
                        );
                    }
                }
            } else {
                bytemuck::cast_slice_mut(&mut half).copy_from_slice(&vae[offset..offset + 2 * len]);
            }
        } else {
            let mut kernel = vec![0f32; len];
            file.seek(SeekFrom::Start(u64::from(base + !op[3]) * 4))?;
            file.read_exact(bytemuck::cast_slice_mut(&mut kernel))?;
            half.convert_from_f32_slice(&kernel);
        }
        let vae = matches!(op[27], 2 | 10)
            && channels.is_multiple_of(32)
            && m == outputs
            && op[7].is_multiple_of(64)
            && op[9] == 1
            && op[12] == 1
            && (op[10..13] == op[13..16] || vae_downsample(op))
            && op[22] == op[23];
        if vae {
            op[27] = VAE_PANELS;
        }
        let dst: &mut [f16] = bytemuck::cast_slice_mut(&mut packed[weights..]);
        for (j, src) in half.chunks_exact(channels * taps).enumerate() {
            for (i, &v) in src.iter().enumerate() {
                let c = i / taps;
                let at = if vae {
                    (i % taps * padded + (c & !15)) * outputs + j * 16 + c % 16
                } else {
                    (i % taps * padded + c) * outputs + j
                };
                dst[at] = v;
            }
        }
        op[28] = (weights * 2) as u32;
        op[29] = start as u32;
        op[30] = seed.map_or(0, |s| 2 * s.words);
        op[31] = outputs as u32;
        scratch = scratch.max(
            (op[10] + 2 * op[22]) * (op[11] + 2 * op[23]) * op[12] * padded as u32 / 2 * op[9],
        );
    }
    // PACK consumed the original source before the projection. Its result
    // may now reuse that memory. Last-use activations and additions
    // can be applied in the matrix accumulator before the global write.
    for i in 0..ops.len().saturating_sub(1) {
        let post = ops[i + 1];
        let op = &mut ops[i];
        if op[0] != 40 || op[31] == 0 || op[26] != 0 || op[1] != post[1] {
            continue;
        }
        if op[27] != VAE_PANELS
            && post[0] == 18
            && post[4] <= 1
            && post[3] == op[2]
            && (post[2] == op[2] || post[31] == 3)
        {
            op[3] = 1 + post[4];
            op[5] = post[5];
            op[2] = post[2];
        } else if post[0] == 16
            && matches!(post[31], 3 | 4)
            && post[post[31] as usize] == op[2]
            && post[5..7] == [0, 0]
        {
            op[3] = 3;
            op[5] = post[7 - post[31] as usize];
            op[2] = post[2];
        } else {
            continue;
        }
        ops[i + 1][0] = 0;
    }
    if seed.is_none() && flow.is_empty() {
        scratch = scratch.max(pack_residual_pairs(ops));
    }
    if let Some(seed) = seed {
        for i in 0..ops.len().saturating_sub(1) {
            let post = ops[i + 1];
            let op = &mut ops[i];
            if op[0] == 50
                && op[4] >= 8192
                && op[4].is_multiple_of(2048)
                && op[8] > 1
                && op[9] != 0
                && op[6] != i32::MIN as u32
                && op[7] != i32::MIN as u32
            {
                op[31] = seed.words;
                op[30] = u32::from(
                    post[0] == 18 && post[4] == 9 && post[1..3] == op[1..3] && post[3] == op[2],
                );
                scratch = scratch.max(2 * (op[1] / 2048 + op[1] / op[4]));
            }
        }
    }
    Ok((packed, scratch))
}

// The ReLU has no other readers. Its successor would round the input to
// FP16 anyway. Write it directly to the second padded panel. Only pair
// with an addition so two consecutive ReLUs cannot overwrite the same input.
fn pack_residual_pairs(ops: &mut [Op]) -> u32 {
    let mut scratch = 0;
    let panel = |op: &Op| {
        op[0] == 40
            && op[31] == 64
            && op[27] == 0
            && op[6] == 64
            && op[25] == 64
            && op[16..25] == [3, 3, 1, 1, 1, 1, 1, 1, 0]
            && op[12] == 1
            && op[10..13] == op[13..16]
    };
    for i in 0..ops.len().saturating_sub(2) {
        let (src, post, dst) = (ops[i], ops[i + 1], ops[i + 2]);
        if post[0] != 0
            || post[30] != 1
            || src[3] != 1
            || dst[3] != 3
            || src[2] != dst[4]
            || !panel(&src)
            || !panel(&dst)
            || src[9..12] != dst[9..12]
        {
            continue;
        }
        let panel_len = (src[10] + 2) * (src[11] + 2) * src[9] * 64;
        ops[i][2] = panel_len;
        ops[i][3] = 4;
        ops[i + 2][4] = u32::MAX;
        ops[i + 2][30] = panel_len;
        scratch = scratch.max(panel_len);
    }
    scratch
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_panels_preserve_half_bits_across_rows_and_columns() {
        let raw: Vec<u16> = (0..32 * 48).collect();
        let mut packed = vec![0u16; raw.len()];
        panels(
            bytemuck::cast_slice_mut(&mut packed),
            bytemuck::cast_slice(&raw),
            48,
        );
        for r in 0..32 {
            for k in 0..48 {
                let dst = (r / 16 * 3 + k / 16) * 256 + r % 16 * 16 + k % 16;
                assert_eq!(raw[r * 48 + k], packed[dst]);
            }
        }
    }

    #[test]
    fn strided_panels_need_a_complete_last_pixel_and_full_channel_groups() {
        let mut op = [0; 32];
        op[0] = 40;
        op[6..16].copy_from_slice(&[128, 65536, 1152, 1, 513, 513, 1, 256, 256, 1]);
        op[16..26].copy_from_slice(&[3, 3, 1, 2, 2, 1, 0, 0, 0, 128]);
        op[27] = 2;
        op[5] = i32::MIN as u32;
        assert!(packable(&op));
        for (index, value) in [(10, 512), (11, 512), (25, 48), (6, 96), (27, 0)] {
            let mut invalid = op;
            invalid[index] = value;
            assert!(!packable(&invalid));
        }
    }

    #[test]
    fn packed_pair_requires_one_relu_reader_and_a_residual_destination() {
        let mut conv = [0; 32];
        conv[0] = 40;
        conv[3] = 1;
        conv[6] = 64;
        conv[9..16].copy_from_slice(&[3, 256, 256, 1, 256, 256, 1]);
        conv[16..26].copy_from_slice(&[3, 3, 1, 1, 1, 1, 1, 1, 0, 64]);
        conv[31] = 64;
        let mut ops = [conv, [0; 32], conv];
        ops[1][30] = 1;
        assert_eq!(pack_residual_pairs(&mut ops), 0);
        ops[2][3] = 3;
        ops[1][30] = 0;
        assert_eq!(pack_residual_pairs(&mut ops), 0);
        ops[1][30] = 1;
        let size = 3 * 258 * 258 * 64;
        assert_eq!(pack_residual_pairs(&mut ops), size);
        assert_eq!(ops[0][2], size);
        assert_eq!(ops[2][30], size);
        assert_eq!(ops[2][4], u32::MAX);
    }

    #[test]
    fn repeated_text_projection_keeps_the_video_matrix() {
        let a = vec![(0, 0..16, 0)];
        let b = vec![(0, 16..32, 0)];
        let c = vec![(0, 32..48, 0)];
        let d = vec![(1, 0..16, 0)];
        let plan = schedule(vec![a.clone(), b.clone(), c, vec![], a, b, d]);
        assert_eq!(plan[4].slot, plan[0].slot);
        assert_eq!(plan[5].slot, plan[1].slot);
        assert!(plan[4].parts.is_empty() && plan[5].parts.is_empty());
        assert_eq!(plan[6].slot, plan[2].slot);
        assert!(!plan[6].parts.is_empty());
    }

    #[test]
    fn uploads_skip_continuations_and_do_not_alias() {
        let map = |bytes: &[u8]| {
            let mut buf = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
            buf.copy_from_slice(bytes);
            buf.make_read_only().unwrap()
        };
        let seed = Seed {
            files: vec![map(&[1, 2, 3, 4]), map(&[9, 8])],
            host: HashMap::new(),
            words: 2 * SLOTS as u32,
            copies: vec![
                Upload {
                    slot: 0,
                    parts: vec![(0, 1..3, 0), (1, 0..2, 0)],
                },
                Upload {
                    slot: 1,
                    parts: vec![],
                },
                Upload {
                    slot: 1,
                    parts: vec![(0, 0..4, 0)],
                },
            ],
        };
        let mut staging = [0u8; 16];
        for i in 0..4 {
            if let Some(range) = seed.slot(i) {
                assert_eq!(seed.upload(i, &mut staging[range]), 4);
            }
        }
        assert_eq!(seed.slot(1), None);
        assert_eq!(seed.slot(3), None);
        assert_eq!(&staging[0..4], &[2, 3, 9, 8]);
        assert_eq!(&staging[8..12], &[1, 2, 3, 4]);
    }
}
