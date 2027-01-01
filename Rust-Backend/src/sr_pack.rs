//! Offline and in-memory compilation of vetted, single-image 2x ONNX graphs.
//! The source digest binds tensor names, topology, activation and shuffle order.
use anyhow::{Context, Result, ensure};
use half::f16;
use prost::Message;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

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
pub(crate) struct Tensor {
    #[prost(int32, tag = "2")]
    dtype: i32,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes = "vec", tag = "9")]
    pub raw: Vec<u8>,
}

pub(crate) fn tensors(data: &[u8]) -> Result<Vec<Tensor>> {
    Ok(Model::decode(data)?.graph.tensors)
}

type Values = HashMap<String, Vec<f32>>;

fn compile(data: &[u8]) -> Result<Option<Vec<u8>>> {
    // (unshuffle factor, block count, feature channels). Zero blocks = Compact.
    let (down, blocks, ch) = match format!("{:x}", Sha256::digest(data)).as_str() {
        "c2a22a9cd9d301c48f07576a773c3408a32ae558c5e03d59b297959045916c80"
        | "f870985962094b2ac78c2835b32b4c55d1a565c685ec92be8808897f132a6f09"
        | "26da454ed389b1cec20f039cd438089c7ee7978c8f2480d2298a1d1908e0d756"
        | "ded46591ddfaeb22b3daaf84ad7b36838335aa3efca66acfa36177ce4ab21eb5" => (1, 0, 64),
        "c0d52ae736a41803af7389911333f6a70f4b8f4bee795c01713a3b8bd81b284d"
        | "2a6aafadccfa7d910361016843b2691f827863e08853dd81e5bd49facc6933c3"
        | "ec446acf6fde4a23a27625ef1102d72f41eba2c2f6a2e84a45848b986f08fedf" => (1, 6, 48),
        "7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716"
        | "72246eded3aab52f8d1a71613c0a1d900734b358d1820b62eb36f1ed376e1cf4" => (2, 5, 48),
        "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c"
        | "dde763c8202cfebac5ec030ea6644f3ee339ea35bbda8a76e257405399552f0f" => (2, 8, 64),
        _ => return Ok(None),
    };
    let mut named = Values::new();
    for t in tensors(data)? {
        let values = match t.dtype {
            1 => t
                .raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&x| f32::from_le_bytes(x))
                .collect(),
            10 => t
                .raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&x| f16::from_le_bytes(x).to_f32())
                .collect(),
            _ => continue,
        };
        named.insert(t.name, values);
    }
    if blocks == 0 {
        Ok(Some(compact(&named)))
    } else {
        Ok(Some(span(&named, down, blocks, ch)))
    }
}

// SR01 is also used by tools/prepare.py. Preserve the ONNX input domain:
// no implicit clipping of out-of-gamut BT.709 RGB.
fn compact(t: &Values) -> Vec<u8> {
    let mut out = b"SR01".to_vec();
    for x in [18u32, 64, 2, 2, 0] {
        out.extend(x.to_le_bytes());
    }
    let mut params = Vec::new();
    for i in 0..18 {
        let w = &t[&format!("body.{}.weight", 2 * i)];
        let b = &t[&format!("body.{}.bias", 2 * i)];
        let n = if i == 0 { 3 } else { 64 };
        for k in 0..9 {
            for j in 0..64 {
                for c in 0..64 {
                    let v = if j < n && c < b.len() {
                        w[(c * n + j) * 9 + k]
                    } else {
                        0.
                    };
                    out.extend(v.to_le_bytes());
                }
            }
        }
        let slope: &[f32] = if i == 17 {
            &[1.; 12]
        } else {
            t.get(&format!("body.{}.weight", 2 * i + 1))
                .unwrap_or_else(|| &t[&format!("val_{}", i + 5)])
        };
        for v in [b, slope] {
            for _ in 0..16 {
                for j in 0..64 {
                    params.extend(v.get(j).copied().unwrap_or(0.).to_le_bytes());
                }
            }
        }
    }
    out.extend(params);
    out
}

// SP01 stores each convolution in [kernel, input, output] order, followed
// by FP32 bias. Only the input and output of the network need zero padding.
fn span(t: &Values, down: usize, blocks: usize, ch: usize) -> Vec<u8> {
    let mut out = b"SP01".to_vec();
    for n in [down, blocks, ch] {
        out.extend((n as u32).to_le_bytes());
    }
    let mut conv = |name: &str, cin: usize, k: usize| {
        let w = &t[&format!("{name}.weight")];
        let b = &t[&format!("{name}.bias")];
        for i in 0..k {
            for j in 0..cin.next_multiple_of(16) {
                for c in 0..ch {
                    let v = if j < cin && c < b.len() {
                        w[(c * cin + j) * k + i]
                    } else {
                        0.
                    };
                    out.extend(f16::from_f32(v).to_le_bytes());
                }
            }
        }
        for c in 0..ch {
            out.extend(b.get(c).copied().unwrap_or(0.).to_le_bytes());
        }
    };
    conv(
        if down == 2 {
            "conv_1.1.eval_conv"
        } else {
            "conv_1.eval_conv"
        },
        3 * down * down,
        9,
    );
    for block in 1..=blocks {
        for i in 1..=3 {
            conv(&format!("block_{block}.c{i}_r.eval_conv"), ch, 9);
        }
        if down == 2 {
            conv(&format!("block_{block}.att_conv"), ch, 1);
        }
    }
    if down == 1 {
        conv("conv_2.eval_conv", ch, 9);
    }
    conv("conv_cat", 4 * ch, 1);
    conv(
        if down == 2 {
            "to_pixel.eval_conv"
        } else {
            "upsampler.0"
        },
        ch,
        9,
    );
    out
}

pub(crate) fn native(opt: &crate::Args, path: &Path) -> Result<Option<Vec<u8>>> {
    if !opt.half()
        || opt.rife.is_some()
        || opt.plain
        || opt.tile.is_some()
        || opt.stsr_tiles.is_some()
        || opt.hdr_model.is_some()
        || opt.hdr_peak.is_some()
        || std::env::var_os("FUI_GRAPH_DEVICE").is_some()
    {
        return Ok(None);
    }
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vksr")) {
        return crate::vulkan::graph::native_span(path);
    }
    onnx(path)
}

fn onnx(path: &Path) -> Result<Option<Vec<u8>>> {
    if !matches!(
        fs::metadata(path)?.len(),
        740318 | 1971970 | 1212903 | 1656315 | 2413474
    ) {
        return Ok(None);
    }
    compile(&fs::read(path)?)
}

/// Produce a standalone little-endian weight file without a GPU or inference runtime.
pub fn export(path: &Path, dir: &Path) -> Result<PathBuf> {
    let data = onnx(path)?.context("Unsupported ONNX graph or unverified weights")?;
    let ext = if data.starts_with(b"SR01") {
        "compact"
    } else {
        "span"
    };
    let file = dir
        .join(path.file_name().context("Missing file name")?)
        .with_extension(ext);
    fs::create_dir_all(dir)?;
    if file.exists() {
        ensure!(
            fs::read(&file)? == data,
            "Refusing to replace a different pack: {}",
            file.display()
        );
    } else {
        fs::File::create_new(&file)?.write_all(&data)?;
    }
    Ok(file)
}

#[test]
fn unknown_onnx_is_not_a_native_graph() {
    assert!(compile(b"unverified model").unwrap().is_none());
}
