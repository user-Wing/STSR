use anyhow::{Result, ensure};
use clap::Parser;
use std::{fs, path::PathBuf};

#[derive(Parser)]
struct Args {
    cache: PathBuf,
    input: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    adapter: usize,
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long)]
    fp16: bool,
    #[arg(long, default_value_t = 1)]
    repeat: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = std::time::Instant::now();
    let mut graph = enhance::Temporal::open_with_precision(&args.cache, args.adapter, args.fp16)?;
    eprintln!("load={:.3}s", start.elapsed().as_secs_f64());
    let bytes = fs::read(args.input)?;
    ensure!(bytes.len().is_multiple_of(4), "Expected raw FP32 RGB");
    let input = bytemuck::pod_collect_to_vec::<u8, f32>(&bytes);
    let frames = graph.output_frames();
    ensure!(args.repeat > 0, "Invalid repeat count");
    let start = std::time::Instant::now();
    for _ in 1..args.repeat {
        graph.run(&input)?;
    }
    let output = graph.run(&input)?;
    eprintln!(
        "mean={:.6}s",
        start.elapsed().as_secs_f64() / args.repeat as f64
    );
    fs::write(args.output, bytemuck::cast_slice(output))?;
    if let Some(path) = args.reference {
        let reference = fs::read(path)?;
        ensure!(reference.len().is_multiple_of(4), "Expected FP32 reference");
        let reference = bytemuck::pod_collect_to_vec::<u8, f32>(&reference);
        ensure!(reference.len() == output.len(), "Reference shape mismatch");
        let stride = output.len() / frames;
        let mut passed = true;
        for (i, (a, b)) in output
            .chunks_exact(stride)
            .zip(reference.chunks_exact(stride))
            .enumerate()
        {
            let mse = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
                .sum::<f64>()
                / stride as f64;
            let psnr = -10.0 * mse.log10();
            eprintln!("frame={i} psnr={psnr:.5} dB");
            passed &= psnr >= 60.0;
        }
        ensure!(passed, "Model conversion PSNR below 60 dB");
    }
    Ok(())
}
