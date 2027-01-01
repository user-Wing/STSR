//! Native, stateless SPAN and SPANF3. Layer slots are local to one patch.
use crate::stsr::backend::Geometry;
use anyhow::{Result, ensure};
use half::f16;

pub(crate) struct Span {
    pub down: u32,
    pub channels: u32,
    pub geometry: Geometry,
    pub weights: Vec<f16>,
    pub biases: Vec<f32>,
    pub steps: Vec<[u32; 8]>,
}

impl Span {
    pub(crate) fn parse(data: &[u8]) -> Result<Self> {
        ensure!(
            data.len() >= 16 && data.starts_with(b"SP01"),
            "Invalid SPAN pack"
        );
        let word = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        let (down, blocks, ch) = (word(4), word(8), word(12));
        ensure!(
            matches!((down, blocks, ch), (1, 6, 48) | (2, 5, 48) | (2, 8, 64)),
            "Unsupported SPAN shape"
        );
        let f3 = down == 2;
        let radius = 3 * blocks + if f3 { 2 } else { 3 };
        let mut plan = Self {
            down,
            channels: ch,
            geometry: Geometry {
                halo: radius * down,
                alignment: 16 * down,
            },
            weights: Vec::new(),
            biases: Vec::new(),
            steps: Vec::new(),
        };
        let mut raw = &data[16..];
        let mut conv = |a: u32, b: u32, cin: u32, taps: u32, act: u32, res: u32| -> Result<()> {
            let n = (taps * ch * cin * 2) as usize;
            let size = n + 4 * ch as usize;
            ensure!(raw.len() >= size, "Truncated SPAN layer");
            plan.steps.push([
                a,
                b,
                cin,
                taps,
                plan.weights.len() as u32,
                plan.biases.len() as u32,
                act,
                res,
            ]);
            plan.weights.extend(
                raw[..n]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&v| f16::from_le_bytes(v)),
            );
            let biases = raw[n..size].as_chunks::<4>().0;
            for _ in 0..16 {
                plan.biases
                    .extend(biases.iter().map(|&v| f32::from_le_bytes(v)));
            }
            raw = &raw[size..];
            Ok(())
        };
        // 0 = stem, 1 = first block, 2 = current block, 3 = first activation.
        // 4 and 5 are scratch. No per-layer feature copies or separate Concat.
        conv(3, 0, 16, 9, 0, 0)?;
        let mut prev = 0;
        let activation = if f3 { 1 } else { 2 };
        for i in 0..blocks {
            let next = if i == 0 { 1 } else { 2 };
            conv(prev, 3, ch, 9, activation, 0)?;
            conv(3, 4, ch, 9, activation, 0)?;
            if f3 {
                conv(4, 5, ch, 9, 0, 0)?;
                conv(5, next, ch, 1, 4, prev)?;
            } else {
                conv(4, next, ch, 9, 3, prev)?;
            }
            prev = next;
        }
        if !f3 {
            conv(2, 4, ch, 9, 0, 0)?;
        }
        conv(0, 5, 4 * ch, 1, 0, 0)?;
        conv(5, 4, ch, 9, 0, 0)?;
        ensure!(
            raw.is_empty()
                && plan.weights.iter().all(|v| v.is_finite())
                && plan.biases.iter().all(|v| v.is_finite()),
            "Invalid SPAN payload"
        );
        Ok(plan)
    }
}

#[test]
fn rejects_truncated_and_unknown_span() {
    assert!(Span::parse(b"SP01").is_err());
    let mut v = b"SP01".to_vec();
    for x in [2u32, 5, 48] {
        v.extend(x.to_le_bytes());
    }
    assert!(Span::parse(&v).is_err());
    v[12] = 128;
    assert!(Span::parse(&v).is_err());
}
