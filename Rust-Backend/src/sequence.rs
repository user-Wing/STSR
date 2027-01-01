//! A single encoder consumes consecutive high-depth streams. Preload one complete
//! frame of the next segment, then let the bounded OS pipe apply back pressure.
use super::*;
use std::os::windows::process::CommandExt;
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Child, Command, Stdio},
};

struct Part(Child);
impl Drop for Part {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
pub(super) fn parse(json: &str) -> Result<Vec<(u64, Option<PathBuf>)>> {
    let mut v: Vec<(u64, Option<PathBuf>)> = serde_json::from_str(json)?;
    ensure!(
        v.first().is_some_and(|p| p.0 == 0) && v.windows(2).all(|p| p[0].0 < p[1].0),
        "Invalid segment order"
    );
    v.dedup_by(|a, b| a.1 == b.1);
    Ok(v)
}

pub(super) fn render(opt: &Args, source: &Source, json: &str) -> Result<()> {
    let parts = parse(json)?;
    let factor = if opt.rife.is_some() { opt.factor } else { 1 };
    let [num, den] = source.fps;
    let spawn = |i: usize| -> Result<Part> {
        let (frame, model) = &parts[i];
        let mut c = Command::new(std::env::current_exe()?);
        c.creation_flags(0x08000000)
            .arg("--input")
            .arg(&opt.input)
            .arg("--depth")
            .arg(opt.depth.to_string())
            .arg("--precision")
            .arg(if opt.half() { "auto" } else { "fp32" })
            .arg("--adapter")
            .arg(opt.adapter.to_string());
        if *frame > 0 {
            c.arg("--seek").arg(format!(
                "{:.9}",
                (*frame as f64 - 0.15) * den as f64 / num as f64
            ));
        }
        if let Some((end, _)) = parts.get(i + 1) {
            c.arg("--frames")
                .arg(((end - frame) * factor as u64).to_string());
        }
        if let Some(p) = model {
            c.arg("--model").arg(p).args(["--scale", "2"]);
        } else {
            ensure!(
                opt.rife.is_none(),
                "Lanczos with interpolation requires separate jobs"
            );
            c.arg("--lanczos");
        }
        if opt.plain {
            c.arg("--plain");
        }
        if let Some(p) = &opt.rife {
            c.arg("--rife")
                .arg(p)
                .arg("--factor")
                .arg(factor.to_string())
                .arg("--order")
                .arg(if opt.order == Order::RifeFirst {
                    "rife-first"
                } else {
                    "sr-first"
                })
                .arg("--scene-threshold")
                .arg(opt.scene_threshold.to_string());
        }
        if let Some(p) = &opt.hdr_model {
            c.arg("--hdr-model").arg(p);
        }
        if let Some(n) = opt.hdr_peak {
            c.arg("--hdr-peak").arg(n.to_string());
        }
        Ok(Part(c.stdin(Stdio::null()).stdout(Stdio::piped()).spawn()?))
    };
    let size = 6 + source.w * source.h * 24;
    let start = |mut part: Part| {
        let stdout = part.0.stdout.take().unwrap();
        let ready = std::thread::spawn(move || -> Result<_> {
            let mut pipe = BufReader::with_capacity(1024 * 1024, stdout);
            let mut line = String::new();
            pipe.read_line(&mut line)?;
            let mut frame = vec![0; size];
            pipe.read_exact(&mut frame)?;
            Ok((line, frame, pipe))
        });
        (part, ready)
    };
    let mut active = Some(start(spawn(0)?));
    let mut out = io::stdout().lock();
    let mut header = String::new();
    let mut preview = None;
    let mut cleanup: Option<std::thread::JoinHandle<Result<()>>> = None;
    for i in 0..parts.len() {
        let (mut part, ready) = active.take().unwrap();
        let (line, mut frame, mut pipe) = ready
            .join()
            .map_err(|_| anyhow::anyhow!("Prefetch failed"))??;
        if i == 0 {
            ensure!(
                line.starts_with(&format!("YUV4MPEG2 W{} H{} ", source.w * 2, source.h * 2)),
                "Sequence requires 2x output"
            );
            header = line.clone();
            out.write_all(header.as_bytes())?;
            preview = opt
                .preview_file
                .as_deref()
                .map(|p| video::Preview::new(p, &header));
        }
        ensure!(
            line == header,
            "Incompatible segment header at part {}",
            i + 1
        );
        if i + 1 < parts.len() {
            active = Some(start(spawn(i + 1)?));
        }
        let limit = parts
            .get(i + 1)
            .map(|p| {
                (p.0 - parts[i].0)
                    .checked_mul(factor as u64)
                    .context("Segment length overflow")
            })
            .transpose()?;
        let mut frames = 0u64;
        loop {
            ensure!(
                frame.starts_with(b"FRAME\n"),
                "Invalid frame at part {}",
                i + 1
            );
            out.write_all(&frame)?;
            frames += 1;
            if let Some(p) = &mut preview {
                if let Err(e) = p.publish(&frame[6..]) {
                    eprintln!("Preview disabled: {e}");
                    preview = None;
                }
            }
            if Some(frames) == limit || pipe.fill_buf()?.is_empty() {
                break;
            }
            pipe.read_exact(&mut frame)?;
        }
        ensure!(
            limit.is_none_or(|expected| frames == expected),
            "Segment frame count mismatch"
        );
        // The decoder and GPU may take longer to shut down than a frame.
        // Start forwarding the next segment at the exact byte boundary.
        if let Some(job) = cleanup.take() {
            job.join()
                .map_err(|_| anyhow::anyhow!("Segment cleanup failed"))??;
        }
        let finish = move || -> Result<()> {
            ensure!(
                pipe.fill_buf()?.is_empty() && part.0.wait()?.success(),
                "Failed segment {}",
                i + 1
            );
            Ok(())
        };
        if i + 1 < parts.len() {
            cleanup = Some(std::thread::spawn(finish));
        } else {
            let mut finish = finish;
            finish()?;
        }
        eprintln!("segment={} start={} frames={}", i + 1, parts[i].0, frames);
    }
    out.flush()?;
    Ok(())
}

#[test]
fn schedule() {
    assert!(parse("[[1,null]]").is_err());
    assert!(parse("[[0,null],[0,null]]").is_err());
    assert_eq!(parse("[[0,null],[5,null],[10,\"a\"]]").unwrap().len(), 2);
}
