use anyhow::{Result, ensure};
use relay_vk::{Grid, Model};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    let mut a: Vec<_> = std::env::args_os().collect();
    let mut threshold = None;
    let mut kv8 = false;
    let mut fc = false;
    if let Some(i) = a.iter().position(|x| x == "--decoder") {
        ensure!(
            i + 1 < a.len() && a[1] == "vovr",
            "Expected vovr --decoder lr|fc"
        );
        let decoder = a.remove(i + 1);
        ensure!(decoder == "lr" || decoder == "fc", "Expected lr or fc");
        fc = decoder == "fc";
        a.remove(i);
    }
    if let Some(i) = a.iter().position(|x| x == "--stsr") {
        ensure!(i + 1 < a.len(), "Expected --stsr DB");
        let db: f32 = a.remove(i + 1).to_string_lossy().parse()?;
        ensure!((0.0..=80.0).contains(&db), "Invalid STSR threshold");
        threshold = Some(db);
        a.remove(i);
    }
    if let Some(i) = a.iter().position(|x| x == "--kv8") {
        kv8 = true;
        a.remove(i);
    }
    ensure!(
        a.len() >= 7,
        "vsr-vk relay DIR W H INPUT.rgb48le OUTPUT.gbrp12le [NOISE.f32le] or vsr-vk vovr DIR W H INPUT.rgb48le OUTPUT.gbrp12le SCALE SIDE OVERLAP [NOISE.f32le] [--decoder lr|fc]"
    );
    let dir = Path::new(&a[2]);
    let src = Grid {
        w: a[3].to_string_lossy().parse()?,
        h: a[4].to_string_lossy().parse()?,
    };
    ensure!(
        src.w > 0 && src.h > 0 && src.w <= 1920 && src.h <= 1080,
        "Invalid input dimensions"
    );
    let mut f: Box<dyn Read> = if a[5] == "-" {
        Box::new(std::io::stdin().lock())
    } else {
        Box::new(File::open(&a[5])?)
    };
    ensure!(
        a[1] == "relay" || a[1] == "vovr",
        "Expected relay [--stsr DB] [--kv8] or vovr"
    );
    let mut writer: Box<dyn Write> = if a[6] == "-" {
        Box::new(std::io::stdout().lock())
    } else if a[6] == "NUL" {
        Box::new(std::io::sink())
    } else {
        Box::new(File::create_new(&a[6])?)
    };
    let (model, noise) = if a[1] == "vovr" {
        ensure!(
            (10..=11).contains(&a.len()),
            "Expected SCALE SIDE OVERLAP [NOISE.f32le]"
        );
        (
            Model::Vovr {
                scale: a[7].to_string_lossy().parse()?,
                side: a[8].to_string_lossy().parse()?,
                overlap: a[9].to_string_lossy().parse()?,
                fc,
            },
            a.get(10),
        )
    } else {
        ensure!(a.len() <= 8, "Unexpected RelayVSR arguments");
        (Model::Relay, a.get(7))
    };
    relay_vk::infer(
        model,
        dir,
        src,
        &mut f,
        &mut writer,
        noise.map(File::open).transpose()?,
        threshold,
        kv8,
    )
}
