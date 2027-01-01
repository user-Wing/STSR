//! Per-output-row E4M3FN weights. Byte offsets refer to the original
//! checkpoint, including its header. The row scales follow the matrix
//! in each upload, so resident and streamed descriptors use the same ABI.
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub(super) const W8: u32 = 7;
pub(super) const KEEP: u32 = 11; // unquantized matrix in the W8 checkpoint

// Only use exporter-proven single-consumer edges. Keep the original
// commands for devices that have no cooperative input packer.
pub(super) fn fuse_inputs(ops: &mut [super::Op]) {
    let packed = |op: &super::Op| op[0] == 41 && op[27] == W8 && op[31] != 0;
    for i in 1..ops.len() {
        let (left, right) = ops.split_at_mut(i);
        let (a, b) = (&mut left[i - 1], &mut right[0]);
        if a[0] == 31 && a[26] == 1 && packed(b) && a[2] == b[3] && a[1] == b[6] * b[8] {
            b[3] = a[3];
            b[25] = a[4];
            b[26] = 31;
            a[31] = 1;
        } else if b[0] == 23
            && b[26] == 1
            && packed(a)
            && a[26] == 0
            && a[2] == b[3]
            && a[1] == b[1]
            && a[7] == b[5]
            && (b[4] as i32) < 0
        {
            // The full input panel is ready before any of the outputs
            // are written, including when the gather reuses input storage.
            a[2] = b[2];
            a[25] = !b[4];
            a[26] = 23;
            b[31] = 1;
        }
    }
}

pub(super) struct Rows(HashMap<usize, (usize, usize, usize)>);

impl Rows {
    // The caller has already verified the full SHA-256 of this checkpoint.
    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let doc: serde_json::Value = serde_json::from_slice(&bytes[8..start])?;
        let mut rows = HashMap::new();
        for (name, item) in doc.as_object().unwrap() {
            if item["dtype"] != "F8_E4M3" {
                continue;
            }
            let scale = &doc[format!("{name}.scale")];
            let n = item["shape"][0].as_u64().unwrap() as usize;
            let k = item["shape"][1].as_u64().unwrap() as usize;
            let range = |t: &serde_json::Value, i: usize| {
                start + t["data_offsets"][i].as_u64().unwrap() as usize
            };
            let offset = range(item, 0);
            let first = range(scale, 0);
            ensure!(
                scale["dtype"] == "F32"
                    && scale["shape"][0] == n
                    && range(scale, 1) == first + 4 * n
                    && range(scale, 1) <= bytes.len()
                    && range(item, 1) == offset + n * k
                    && range(item, 1) <= bytes.len(),
                "Invalid E4M3FN row scales for {name}"
            );
            rows.insert(offset, (n, k, first));
        }
        Ok(Self(rows))
    }

    pub(super) fn scale(&self, offset: usize, n: usize, k: usize) -> Result<usize> {
        if let Some(&(rows, cols, first)) = self.0.get(&offset)
            && (rows, cols) == (n, k)
        {
            return Ok(first);
        }
        anyhow::bail!("SeedVR2 E4M3FN matrix shape or offset mismatch")
    }
}

pub(super) fn panels(dst: &mut [u8], src: &[u8], k: usize) {
    for (block, rows) in dst.chunks_exact_mut(16 * k).zip(src.chunks_exact(16 * k)) {
        for (col, panel) in block.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            for (line, row) in panel
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(rows.chunks_exact(k))
            {
                // Bytes 0 and 2 become adjacent half operands in one GPU
                // shift. Store the second pair in the two unused byte lanes.
                let at = 16 * col;
                for (dst, &[a, b, c, d]) in line
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row[at..at + 16].as_chunks::<4>().0)
                {
                    *dst = [a, c, b, d];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_scale_follows_output_orientation_and_checked_range() {
        let doc = br#"{"w":{"dtype":"F8_E4M3","shape":[2,8],"data_offsets":[0,16]},"w.scale":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}"#;
        let mut data = (doc.len() as u64).to_le_bytes().to_vec();
        data.extend(doc);
        let at = data.len();
        data.resize(at + 24, 0);
        let rows = Rows::parse(&data).unwrap();
        assert_eq!(rows.scale(at, 2, 8).unwrap(), at + 16);
        assert!(rows.scale(at, 8, 2).is_err());
        assert!(rows.scale(at + 1, 2, 8).is_err());
        assert!(Rows::parse(&data[..data.len() - 1]).is_err());
    }

    #[test]
    fn fusion_requires_marked_consumers_and_a_packed_projection() {
        let mut ops = [[0; 32]; 4];
        ops[0][..5].copy_from_slice(&[31, 1024, 11, 3, 7]);
        ops[1][..9].copy_from_slice(&[41, 2048, 20, 11, 0, 0, 16, 128, 64]);
        ops[1][27] = W8;
        ops[2] = ops[1];
        ops[3][..6].copy_from_slice(&[23, 2048, 11, 20, !13, 128]);
        for (mark, scratch) in [(0, 128), (1, 0), (1, 128)] {
            let mut p = ops;
            p[0][26] = mark;
            p[3][26] = mark;
            p[1][31] = scratch;
            p[2][31] = scratch;
            let before = p;
            fuse_inputs(&mut p);
            if mark * scratch == 0 {
                assert_eq!(before, p);
            } else {
                assert_eq!((p[0][31], p[1][3], p[1][25], p[1][26]), (1, 3, 7, 31));
                assert_eq!((p[3][31], p[2][2], p[2][25], p[2][26]), (1, 11, 13, 23));
            }
        }
    }

    #[test]
    fn packed_e4m3_preserves_row_order_and_sign_across_panels() {
        let src: Vec<u8> = (0..32 * 48).map(|i| (i * 17 + i / 256) as u8).collect();
        let mut packed = vec![0; src.len()];
        panels(&mut packed, &src, 48);
        for row in 0..32 {
            for col in 0..48 {
                let idx = (row / 16 * 3 + col / 16) * 256
                    + row % 16 * 16
                    + col % 16 / 4 * 4
                    + [0, 2, 1, 3][col % 4];
                assert_eq!(packed[idx], src[row * 48 + col]);
            }
        }
    }
}
