//! GPU PSNR for two raw P010 files (Vulkan compute reduction).
use anyhow::{Result, ensure};
use enhance::vulkan::psnr::GpuPsnr;
use std::fs::File;
use std::io::{Read, Write};
use std::time::Instant;

fn db(mse: f64) -> f64 {
    10.0 * (1023.0 * 1023.0 / mse).log10()
}

// JSON has no infinity literal. Preserve exact matches separately from very
// small non-zero errors, which also exceed 120 dB on a 4K frame.
fn json_db(value: f64) -> serde_json::Value {
    if value.is_infinite() { "+inf".into() } else { value.into() }
}

fn read_frame<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut got = 0usize;
    while got < buf.len() {
        let n = r.read(&mut buf[got..])?;
        if n == 0 {
            return if got == 0 {
                Ok(false)
            } else {
                anyhow::bail!("partial P010 frame")
            };
        }
        got += n;
    }
    Ok(true)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 7, "usage: psnr_gpu REF TEST WIDTH HEIGHT FRAMES OUT_JSON [ADAPTER=0]");
    let w: usize = a[3].parse()?;
    let h: usize = a[4].parse()?;
    let limit: usize = a[5].parse()?;
    let adapter: usize = std::env::var("STSR_ADAPTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let words = w * h * 3 / 4; // u32 words per P010 frame
    let frame_bytes = words * 4;
    let y_samples = w * h;
    let c_samples = w * h / 2;
    let u16_samples = y_samples + c_samples;
    let mut gpu = GpuPsnr::new(adapter, w, h)?;
    let mut rf = File::open(&a[1])?;
    let mut tf = File::open(&a[2])?;
    let mut rb = vec![0u8; frame_bytes];
    let mut tb = vec![0u8; frame_bytes];
    let mut rows = Vec::new();
    let (mut sy, mut sc) = (0u64, 0u64);
    let mut py = Vec::new();
    let t0 = Instant::now();
    let mut n = 0usize;
    while n < limit && read_frame(&mut rf, &mut rb)? && read_frame(&mut tf, &mut tb)? {
        let (fy, fc) = gpu.frame_sse(&rb, &tb)?;
        sy += fy;
        sc += fc;
        let my = fy as f64 / y_samples as f64;
        let mc = fc as f64 / c_samples as f64;
        let mo = (my * y_samples as f64 + mc * c_samples as f64) / u16_samples as f64;
        rows.push(serde_json::json!({
            "frame": n, "psnr_db": json_db(db(mo)), "psnr_y_db": json_db(db(my)),
            "psnr_chroma_db": json_db(db(mc)), "mse": mo,
        }));
        py.push(db(mo));
        n += 1;
    }
    ensure!(n > 0, "no complete frames");
    let elapsed = t0.elapsed().as_secs_f64();
    let my = sy as f64 / (n * y_samples) as f64;
    let mc = sc as f64 / (n * c_samples) as f64;
    let summary = serde_json::json!({
        "backend": "Vulkan compute PSNR (P010 10-bit; sample-weighted YUV420)",
        "device": gpu_device_name(),
        "frames": n,
        "elapsed_seconds": elapsed,
        "fps": n as f64 / elapsed,
        "overall_psnr_db": json_db(db((sy + sc) as f64 / (n * u16_samples) as f64)),
        "mean_frame_psnr_db": json_db(py.iter().sum::<f64>() / n as f64),
        "min_frame_psnr_db": json_db(py.iter().cloned().fold(f64::INFINITY, f64::min)),
        "mean_y_psnr_db": json_db(db(my)),
        "mean_chroma_psnr_db": json_db(db(mc)),
        "frames_below_30db": py.iter().filter(|&&v| v < 30.0).count(),
        "frames_below_40db": py.iter().filter(|&&v| v < 40.0).count(),
        "exact_zero_mse_frames": py.iter().filter(|v| v.is_infinite()).count(),
    });
    let out = serde_json::json!({"summary": summary, "frames": rows});
    let mut f = File::create(&a[6])?;
    f.write_all(&serde_json::to_vec(&out)?)?;
    eprintln!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

fn gpu_device_name() -> String {
    std::env::var("STSR_GPU_LABEL").unwrap_or_else(|_| "Radeon 780M / Vulkan compute".into())
}
