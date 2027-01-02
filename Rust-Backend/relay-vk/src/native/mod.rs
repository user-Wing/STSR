mod canvas;
mod device;
#[allow(dead_code)]
#[path = "../../../src/reuse/matching.rs"]
mod matching;
mod ops;
mod relay;
mod tae;
mod vovr;
use anyhow::{Context, Result, ensure};
use device::{Buf, Device};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
type R = Result<Buf>;
macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".vk.spv")).as_slice()
    };
}
pub fn open(prefetch: bool) -> Result<RefCell<Device>> {
    let mut g = Device::new(
        &[
            shader!("gemm"),
            shader!("norm"),
            shader!("point"),
            shader!("rope"),
            shader!("im2col"),
            shader!("att64"),
            shader!("att128"),
            shader!("image"),
            shader!("tae"),
            shader!("panel"),
            shader!("canvas"),
            shader!("kv"),
            shader!("fragment"),
            shader!("attpack"),
            shader!("reg64"),
            shader!("reg128"),
            shader!("rows"),
            shader!("depth"),
            shader!("direct"),
            shader!("dense64"),
            shader!("dense128"),
            shader!("rgb"),
            shader!("fc"),
            shader!("fcatt"),
        ],
        prefetch,
    )?;
    let probe = g.alloc(32, false)?;
    g.run(12, &[0, 0, 0, 0, 0, 0, 0, probe.addr()], &[], [1, 1, 1])?;
    g.registers = g.read(&probe)?.chunks_exact(2).all(|v| v == [1, 0])
        && std::env::var_os("VSR_PORTABLE_ATTN").is_none();
    eprintln!("Register attention: {}", g.registers);
    Ok(RefCell::new(g))
}
struct Weight {
    b: Buf,
    dims: Vec<usize>,
}
pub struct Net<'a> {
    device: &'a RefCell<Device>,
    weights: HashMap<String, Weight>,
}
#[derive(Clone, Copy)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
}
impl Grid {
    pub fn n(self) -> usize {
        self.w * self.h
    }
    pub fn down(self, d: usize) -> Self {
        Self {
            w: self.w / d,
            h: self.h / d,
        }
    }
}
impl<'a> Net<'a> {
    pub fn load(
        device: &'a RefCell<Device>,
        dir: &Path,
        name: &str,
        resident: usize,
    ) -> Result<Self> {
        let path = dir.join(format!("{name}.rvh"));
        let mut file = File::open(&path)?;
        let end = file.seek(SeekFrom::End(-16))?;
        let mut trailer = [0; 16];
        file.read_exact(&mut trailer)?;
        let n = u64::from_le_bytes(trailer[..8].try_into()?);
        ensure!(
            &trailer[8..] == b"VSRHALF1" && n <= 4 << 20 && end > n,
            "Invalid FP16 weights"
        );
        file.seek(SeekFrom::Start(end - n))?;
        let mut raw = vec![0; n as usize];
        file.read_exact(&mut raw)?;
        // Shader buffer references have no bounds metadata. Bind the compiled
        // graph to the exact names, shapes and offsets produced by the packers.
        let (data_size, digest) = match name {
            "flash" => (
                63_871_744,
                "c19f5f8650ae40b4639e209bd0d999e395a5c5f52bc231502002d372b03e3b85",
            ),
            "wan" => (
                10_066_312_704,
                "52b643d85140516b69a3c14683f7fcff947afbfdfb9658e9860d648aa32af491",
            ),
            "vovr" => (
                3_012_916_224,
                "9dd6547b0727d770cf23818efeedf6e42a5926d4afc64f83c4967496e1370c3b",
            ),
            "fc" => (
                146_660_870,
                "20ba767c3ec737d5b550bb979b10071b84c0aeb4f92e5c7d6b5d081f202836d3",
            ),
            _ => anyhow::bail!("Unknown graph {name}"),
        };
        ensure!(
            end - n == data_size && format!("{:x}", Sha256::digest(&raw)) == digest,
            "Unexpected {name} weight layout"
        );
        let idx: Value = serde_json::from_slice(&raw)?;
        let mut rows: Vec<_> = idx.as_object().context("Invalid index")?.iter().collect();
        rows.sort_by_key(|(_, v)| v[0].as_u64());
        let mut weights = HashMap::new();
        let mut g = device.borrow_mut();
        let mut used = 0;
        for (key, r) in rows {
            let off = r[0].as_u64().context("Missing tensor offset")?;
            let len = r[1].as_u64().context("Missing tensor length")? as usize;
            let dims: Vec<usize> = serde_json::from_value(r[2].clone())?;
            ensure!(
                off <= end - n && len <= (end - n - off) as usize / 2 && !dims.is_empty(),
                "Invalid tensor {key}"
            );
            file.seek(SeekFrom::Start(off))?;
            let mut h = g.alloc(len, true)?;
            file.read_exact(h.host())?;
            let b = if len < 65536 || used + len * 2 <= resident {
                used += len * 2;
                let b = g.device(&h)?;
                if len >= 1 << 22 {
                    g.sync()?;
                }
                b
            } else {
                h
            };
            weights.insert(key.clone(), Weight { b, dims });
        }
        g.sync()?;
        eprintln!(
            "{name}: {} tensors, {} MiB resident, pools {:?} MiB",
            weights.len(),
            used >> 20,
            g.allocated()
        );
        Ok(Self { device, weights })
    }
    fn get(&self, key: &str) -> R {
        let b = &self
            .weights
            .get(key)
            .with_context(|| format!("Missing {key}"))?
            .b;
        self.device.borrow_mut().device(b)
    }
    fn alloc(&self, len: usize) -> R {
        self.device.borrow_mut().alloc(len, false)
    }
    // The matrix kernels consume a padded final row panel; the view only exposes live elements.
    fn tensor(&self, len: usize, stride: usize) -> R {
        Ok(self.alloc(len + 32 * stride)?.slice(0, len))
    }
    fn kernel(
        &self,
        op: usize,
        b: &[&Buf],
        out: &Buf,
        args: &[usize],
        groups: [usize; 3],
    ) -> Result<()> {
        let mut p = [0; 8];
        for (x, y) in p.iter_mut().zip(b) {
            *x = y.addr();
        }
        p[7] = out.addr();
        let mut pc = [0; 16];
        for (x, &y) in pc.iter_mut().zip(args) {
            *x = y as u32;
        }
        self.device.borrow_mut().run(op, &p, &pc, groups)
    }
    fn map(&self, op: usize, b: &[&Buf], out: &Buf, args: &[usize], count: usize) -> Result<()> {
        let n = count.div_ceil(256);
        self.kernel(op, b, out, args, [n.min(65535), n.div_ceil(65535), 1])
    }
    fn sync(&self) -> Result<()> {
        self.device.borrow_mut().sync()
    }
}
pub use canvas::Stream;
pub use relay::{FlashPlan, Relay};
pub use vovr::Vovr;
fn save(net: &Net, x: &Buf, compact: bool) -> R {
    let b = if compact {
        let y = net.alloc(x.len / 64 * 34)?;
        net.map(11, &[x], &y, &[x.len, 0], x.len / 2)?;
        y
    } else {
        x.clone()
    };
    let mut gpu = net.device.borrow_mut();
    let host = gpu.alloc(b.len, true)?;
    gpu.copy(&b, &host)?;
    Ok(host)
}
fn restore(net: &Net, x: &Buf, compact: bool) -> R {
    let b = net.device.borrow_mut().device(x)?;
    if !compact {
        return Ok(b);
    }
    let y = net.alloc(x.len / 34 * 64)?;
    net.map(11, &[&b], &y, &[y.len, 1], y.len / 2)?;
    Ok(y)
}
