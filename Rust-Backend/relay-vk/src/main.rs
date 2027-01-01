mod flash;
mod gpu;
mod ops;
mod wan;
use anyhow::{Result, ensure};
use ops::{Grid, Net, T};
use std::{
    cell::RefCell,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

fn frame(file: &mut File, i: u64, src: Grid, g: Grid) -> Result<T> {
    let mut b = vec![0; src.n() * 6];
    file.seek(SeekFrom::Start(i * b.len() as u64))?;
    file.read_exact(&mut b)?;
    let mut x = vec![0.; g.n() * 3];
    for (j, pixel) in x.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let pos = ((j / g.w).min(src.h - 1) * src.w + (j % g.w).min(src.w - 1)) * 6;
        for (c, value) in pixel.iter_mut().enumerate() {
            let a = pos + 2 * c;
            *value = u16::from_le_bytes([b[a], b[a + 1]]) as f32 / 32767.5 - 1.;
        }
    }
    Ok(x)
}
fn write_frame(f: &mut File, src: Grid, g: Grid, x: &[f32]) -> Result<()> {
    let mut row = Vec::with_capacity(src.w * 24);
    for r in x.chunks_exact(g.w * 12).take(src.h * 4) {
        row.clear();
        for &v in &r[..src.w * 12] {
            ensure!(v.is_finite(), "Non-finite output");
            row.extend_from_slice(&(((v + 1.) * 32767.5).round() as u16).to_le_bytes());
        }
        f.write_all(&row)?;
    }
    Ok(())
}
// The optional noise file gives reference runs exactly the same latent input.
fn noise(n: usize, source: &mut Option<File>, state: &mut u64) -> Result<T> {
    let mut x = vec![0f32; n];
    if let Some(f) = source {
        f.read_exact(bytemuck::cast_slice_mut(&mut x))?;
        ensure!(x.iter().all(|v| v.is_finite()), "Invalid noise");
    } else {
        let mut uniform = || {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 40) as f32 + 0.5) / 16777216.
        };
        for pair in x.as_chunks_mut::<2>().0 {
            let r = (-2. * uniform().ln()).sqrt();
            let (s, c) = (std::f32::consts::TAU * uniform()).sin_cos();
            pair[0] = r * c;
            pair[1] = r * s;
        }
    }
    Ok(x)
}

fn main() -> Result<()> {
    ensure!(
        cfg!(target_endian = "little"),
        "Little-endian host required"
    );
    let args: Vec<_> = std::env::args_os().collect();
    let check = args.len() == 3 && args[1] == "check";
    ensure!(
        check || ((args.len() == 7 || args.len() == 8) && args[1] == "run"),
        "relay-vk check WEIGHTS | run WEIGHTS WIDTH HEIGHT INPUT.rgb48le OUTPUT.rgb48le [NOISE.f32le]"
    );
    let dir = Path::new(&args[2]);
    ops::verify(
        &dir.join("flash.rvk"),
        "e670e63aa4ca968209ca5c93159ed816740f0c18a6290e03fa8188cdb4917114",
    )?;
    ops::verify(
        &dir.join("wan.rvk"),
        "33a6708483029e1d4be072553c38a1babb4da70a72d02185bd96bfd858154577",
    )?;
    if check {
        println!("RelayVSR weight hashes OK");
        return Ok(());
    }
    let src = Grid {
        w: args[3].to_string_lossy().parse()?,
        h: args[4].to_string_lossy().parse()?,
    };
    ensure!(
        (1..=8192).contains(&src.w) && (1..=8192).contains(&src.h),
        "Invalid dimensions"
    );
    let g = Grid {
        w: src.w.next_multiple_of(8),
        h: src.h.next_multiple_of(8),
    };
    let latent = g.half().half();
    ensure!(latent.n() <= 65535, "Too many Flash tokens");
    let mut input = File::open(&args[5])?;
    let bytes = input.metadata()?.len();
    let unit = (src.n() * 6) as u64;
    ensure!(bytes > 0 && bytes % unit == 0, "Incomplete RGB48 frame");
    let frames = bytes / unit;
    let mut source = args.get(7).map(File::open).transpose()?;
    if let Some(f) = &source {
        ensure!(
            f.metadata()?.len() == ((frames - 1).div_ceil(15) + 1) * latent.n() as u64 * 48 * 4,
            "Wrong latent noise size"
        );
    }
    let gpu = RefCell::new(gpu::Gpu::new()?);
    let wan = Net::open(dir, "wan", &gpu)?;
    let flash = Net::open(dir, "flash", &gpu)?;
    let mut output = File::create_new(&args[6])?;
    let mut state = wan::State::new(&wan)?;
    let mut seed = 42;
    let mut endpoint = |lr: &[f32]| {
        let z = noise(latent.n() * 48, &mut source, &mut seed)?;
        flash::condition(&flash, latent, &state.endpoint(&wan, g, lr, z)?)
    };
    let mut start = 0;
    let mut left = endpoint(&frame(&mut input, 0, src, g)?)?;
    loop {
        let end = (start + 15).min(frames - 1);
        let right = if end > start {
            Some(endpoint(&frame(&mut input, end, src, g)?)?)
        } else {
            None
        };
        let mut prev = vec![];
        for i in start..=end {
            let lr = frame(&mut input, i, src, g)?;
            let x = flash::decode(
                &flash,
                g,
                &lr,
                (&left, right.as_ref().unwrap_or(&left)),
                &mut prev,
            )?;
            if start == 0 || i != start {
                write_frame(&mut output, src, g, &x)?;
            }
        }
        if end == frames - 1 {
            break;
        }
        start = end;
        left = right.unwrap();
    }
    Ok(())
}
