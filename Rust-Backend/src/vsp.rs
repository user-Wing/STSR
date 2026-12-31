//! 读取 VS Player 的 VSRHLSL1 像素着色器包。兼容已核对的 MAIN、PREKERNEL 和尾部 LUMA 链。
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub fn fused(file: &Path) -> Option<PathBuf> {
    // 只为未修改的 Mode A 文件自动选择已知的融合包。
    let digest = |p: &Path| {
        std::fs::read(p)
            .ok()
            .map(|v| format!("{:x}", Sha256::digest(v)))
    };
    match digest(file)?.as_str() {
        "8aab34125058b707ada430cea04d31c373c159102f3e0e33ee35569c30f4599a"
        | "27264a412fbebf203253f280d39acc4cacd42be58bc01d0cf719d61dd6d12adf" => (),
        _ => return None,
    }
    let path = file.with_extension("glsl.vsrhlsl");
    (digest(&path)? == "a14cb74a0ad55e702c897ac13ad3f9d40e1ecce39480bfb444ff201140ca4e67")
        .then_some(path)
}

pub struct Stage<'a> {
    pub hook: &'a str,
    pub save: &'a str,
    pub dims: [&'a str; 2],
    pub condition: &'a str,
    pub binds: Vec<&'a str>,
    pub code: &'a [u8],
}
fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (v, rest) = data
        .split_at_checked(n)
        .context("Incomplete VSRHLSL1 package")?;
    *data = rest;
    Ok(v)
}
fn number(data: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(data, 4)?.try_into().unwrap()) as usize)
}
fn string<'a>(data: &mut &'a [u8]) -> Result<&'a str> {
    let n = number(data)?;
    ensure!(n <= 4096, "VSRHLSL1 string too long");
    Ok(std::str::from_utf8(take(data, n)?)?)
}

pub fn parse(mut data: &[u8]) -> Result<Vec<Stage<'_>>> {
    ensure!(
        data.len() <= 64 << 20 && take(&mut data, 8)? == b"VSRHLSL1",
        "Bad VSRHLSL1 header"
    );
    let n = number(&mut data)?;
    ensure!((1..=128).contains(&n), "Invalid pass count");
    let mut stages = Vec::with_capacity(n);
    for _ in 0..n {
        let hook = string(&mut data)?;
        let save = string(&mut data)?;
        let dims = [string(&mut data)?, string(&mut data)?];
        let condition = string(&mut data)?;
        let nbind = number(&mut data)?;
        ensure!(nbind <= 16, "Too many bindings");
        let binds = (0..nbind)
            .map(|_| string(&mut data))
            .collect::<Result<_>>()?;
        let bytes = number(&mut data)?;
        ensure!(bytes <= 16 << 20, "Program too large");
        let code = take(&mut data, bytes)?;
        ensure!(code.starts_with(b"DXBC"), "Missing DXBC");
        stages.push(Stage {
            hook,
            save,
            dims,
            condition,
            binds,
            code,
        });
    }
    ensure!(data.is_empty(), "Extra VSRHLSL1 data");
    Ok(stages)
}

#[test]
fn malformed_packages() {
    for data in [
        b"VSRHLSL1".as_slice(),
        b"VSRHLSL1\x01\0\0\0\xFF\xFF\xFF\xFF",
        b"VSRHLSL1\0\0\0\0",
    ] {
        assert!(parse(data).is_err());
    }
}
