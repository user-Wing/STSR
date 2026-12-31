//! Standalone native-Vulkan RIFE smoke/benchmark example.
//! Usage: rife_vk <weights.bin> <max_w> <max_h> <w> <h> <a.f16raw> <b.f16raw> <out.f16raw> [iters] [t]

use anyhow::Result;
use enhance::vulkan::rife_net::RifeNet;
use std::{env, fs, time::Instant};

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let weights = &args[1];
    let max_w: usize = args[2].parse()?;
    let max_h: usize = args[3].parse()?;
    let w: usize = args[4].parse()?;
    let h: usize = args[5].parse()?;
    let a_raw = fs::read(&args[6])?;
    let b_raw = fs::read(&args[7])?;
    let out_path = &args[8];
    let iters: usize = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(1);
    let t: f32 = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let a: Vec<u16> = bytemuck::cast_slice(&a_raw).to_vec();
    let b: Vec<u16> = bytemuck::cast_slice(&b_raw).to_vec();
    assert_eq!(a.len(), w * h * 3);
    assert_eq!(b.len(), w * h * 3);
    let t0 = Instant::now();
    let mut net = RifeNet::open(weights.as_ref(), max_w, max_h)?;
    eprintln!("open {:.3}s", t0.elapsed().as_secs_f64());
    let mut out = Vec::new();
    for i in 0..iters {
        let timer = Instant::now();
        out = net.run_rgb_f16(w, h, &a, &b, t)?;
        eprintln!(
            "iter {i}: {:.3} ms ({:.2} MP/s)",
            timer.elapsed().as_secs_f64() * 1000.0,
            (w * h) as f64 / 1e6 / timer.elapsed().as_secs_f64()
        );
    }
    fs::write(out_path, bytemuck::cast_slice(&out))?;
    eprintln!("wrote {} u16 -> {}", out.len(), out_path);
    Ok(())
}
