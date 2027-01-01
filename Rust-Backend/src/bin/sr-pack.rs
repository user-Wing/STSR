use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

/// Compile verified 2x ONNX SR models to portable Vulkan weight packs.
#[derive(Parser)]
struct Args {
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(required = true)]
    models: Vec<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    for model in args.models {
        let path = enhance::sr_pack::export(&model, &args.out_dir)?;
        println!("{}", path.display());
    }
    Ok(())
}
