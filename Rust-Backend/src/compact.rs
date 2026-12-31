use crate::vulkan::Compute;
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub fn key(model: &Path) -> Result<PathBuf> {
    let dir = match env::var_os("FUI_WEIGHT_CACHE").filter(|p| !p.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => crate::cache_dir("weights")?,
    };
    let mut hash = Sha256::new();
    hash.update(fs::read(model).with_context(|| model.display().to_string())?);
    if model
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("param"))
    {
        hash.update(fs::read(model.with_extension("bin"))?);
    }
    Ok(dir.join(format!("{:x}", hash.finalize())))
}

pub struct Weights {
    pub layers: usize,
    pub channels: usize,
    pub native: usize,
    pub scale: usize,
    pub clip: bool,
    pub w: Vec<f32>,
    pub p: Vec<f32>,
}

impl Weights {
    pub(crate) fn parse(data: &[u8], requested: Option<usize>) -> Result<Self> {
        ensure!(
            data.len() >= 24 && &data[..4] == b"SR01",
            "Invalid compact pack"
        );
        let int =
            |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        let (layers, channels, native, scale, clip) = (
            int(1),
            int(2),
            int(3),
            requested.unwrap_or(int(4)),
            int(5) != 0,
        );
        ensure!(
            (2..=128).contains(&layers)
                && (16..=128).contains(&channels)
                && channels.is_multiple_of(16)
                && (1..=4).contains(&native)
                && channels >= native * native * 3,
            "Invalid compact dimensions"
        );
        ensure!(
            scale == native || (native == 4 && matches!(scale, 2 | 3)),
            "Expected {native}x, requested {scale}x"
        );
        let count = layers * channels * channels * 9;
        ensure!(
            data.len() == 24 + 4 * (count + layers * 32 * channels),
            "Invalid compact weight count"
        );
        let floats = |s: &[u8]| {
            s.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        Ok(Self {
            layers,
            channels,
            native,
            scale,
            clip,
            w: floats(&data[24..24 + count * 4]),
            p: floats(&data[24 + count * 4..]),
        })
    }
}

pub struct Network {
    width: usize,
    height: usize,
    pub scale: usize,
    tw: usize,
    th: usize,
    halo: usize,
    gpu: Compute,
}

fn spans(size: usize, tile: usize, halo: usize) -> Vec<(usize, usize, usize)> {
    if size == tile {
        return vec![(0, 0, size)];
    }
    // 末块向左移动，保留真实图像边界，不在图外生成激活。
    let mut v = vec![];
    let mut left = 0;
    while left < size {
        let origin = left.saturating_sub(halo).min(size - tile);
        let right = if origin + tile == size {
            size
        } else {
            origin + tile - halo
        };
        v.push((origin, left, right));
        left = right;
    }
    v
}

impl Network {
    pub fn open(path: &Path, width: usize, height: usize, opts: &crate::Args) -> Result<Self> {
        let w = Weights::parse(&fs::read(path)?, opts.scale)?;
        let half = opts.half();
        let halo = w.layers + usize::from(w.scale != w.native);
        let max_bytes = 128 * 1024 * 1024;
        let mut edge = opts.tile.unwrap_or(2048);
        let tw;
        let th;
        loop {
            let a = edge.min(width);
            let b = edge.min(height);
            if (a + 2) * (b + 2) * w.channels * if half { 2 } else { 4 } <= max_bytes
                && a * b * (if opts.rife.is_none() { 6 } else { 12 }) * w.scale.pow(2) <= max_bytes
            {
                // 均分长边，避免最后一小条也重复处理整个大块。
                let fit = |dim: usize, align: usize| {
                    if dim <= edge || edge <= 2 * halo {
                        return edge.min(dim);
                    }
                    let n = (dim - 2 * halo).div_ceil(edge - 2 * halo);
                    ((dim - 2 * halo).div_ceil(n) + 2 * halo)
                        .next_multiple_of(align)
                        .min(edge)
                };
                tw = fit(width, 16);
                th = fit(height, 2);
                break;
            }
            edge -= 16;
        }
        ensure!(
            edge > 2 * halo || (width == tw && height == th),
            "--tile must exceed {} for this network",
            2 * halo
        );
        let gpu = Compute::new(
            &w,
            tw,
            th,
            half,
            if opts.rife.is_none() { opts.depth } else { 0 },
            opts.adapter,
            opts.plain,
        )?;
        Ok(Self {
            width,
            height,
            tw,
            th,
            halo,
            scale: w.scale,
            gpu,
        })
    }

    pub fn yuv<'a>(&'a mut self, input: &[u16]) -> Result<std::borrow::Cow<'a, [u16]>> {
        if (self.tw, self.th) == (self.width, self.height) {
            ensure!(
                input.len() == 3 * self.width * self.height,
                "Input shape mismatch"
            );
            return Ok(std::borrow::Cow::Borrowed(self.gpu.run(input)?));
        }
        Ok(std::borrow::Cow::Owned(self.run(input)?))
    }

    pub fn run<T: bytemuck::Pod + Default>(&mut self, rgb: &[T]) -> Result<Vec<T>> {
        let (w, h, tw, th, s) = (self.width, self.height, self.tw, self.th, self.scale);
        ensure!(rgb.len() == w * h * 3, "Input shape mismatch");
        if (tw, th) == (w, h) {
            return Ok(self.gpu.run(rgb)?.to_vec());
        }
        let mut input = vec![T::default(); tw * th * 3];
        let mut out = vec![T::default(); w * h * 3 * s * s];
        let xs = spans(w, tw, self.halo);
        for (oy, y0, y1) in spans(h, th, self.halo) {
            for &(ox, x0, x1) in &xs {
                for c in 0..3 {
                    for y in 0..th {
                        let a = (c * th + y) * tw;
                        let b = (c * h + oy + y) * w + ox;
                        input[a..a + tw].copy_from_slice(&rgb[b..b + tw]);
                    }
                }
                let generated = self.gpu.run(&input)?;
                for c in 0..3 {
                    for y in y0 * s..y1 * s {
                        let a = (c * h * s + y) * w * s + x0 * s;
                        let b = (c * th * s + y - oy * s) * tw * s + (x0 - ox) * s;
                        let n = (x1 - x0) * s;
                        out[a..a + n].copy_from_slice(&generated[b..b + n]);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weights_default_to_the_executable_directory() {
        if std::env::var_os("FUI_WEIGHT_CACHE").is_none() {
            let path = key(Path::new("Cargo.toml")).unwrap();
            let dir = std::env::current_exe().unwrap().with_file_name("cache");
            assert_eq!(path.parent().unwrap(), dir.join("weights"));
        }
    }

    #[test]
    fn partitions() {
        for width in 128..800 {
            let mut next = 0;
            for (start, x0, x1) in spans(width, 128, 19) {
                assert_eq!(next, x0);
                assert!(x1 > x0);
                assert!(start == 0 || start + 19 <= x0);
                assert!(start + 128 == width || start + 128 >= x1 + 19);
                next = x1;
            }
            assert_eq!(next, width);
        }
    }
    #[test]
    fn malformed() {
        assert!(Weights::parse(b"SR01", None).is_err());
    }
}
