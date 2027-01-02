//! FP16 Vulkan video models. Keep the desktop Y4M contract and source cadence.
use super::*;
use relay_vk::{Grid, Model};
use std::process::Stdio;

pub(super) fn weights(path: &Path) -> Result<Vec<PathBuf>> {
    match path.file_name().and_then(|v| v.to_str()) {
        Some("wan.rvh") => Ok(vec![path.to_owned(), path.with_file_name("flash.rvh")]),
        Some("vovr.rvh") => Ok(vec![path.to_owned()]),
        _ => bail!("Choose wan.rvh or vovr.rvh as the main weight"),
    }
}

fn geometry(source: Grid, relay: bool, scale: usize) -> Result<(Grid, Grid)> {
    ensure!(
        matches!(scale, 2 | 4) && source.w <= 3840 / scale && source.h <= 2160 / scale,
        "RVH requires 2x or 4x output up to 3840x2160"
    );
    let out = Grid {
        w: source.w * scale,
        h: source.h * scale,
    };
    let native = if relay { 4 } else { scale };
    ensure!(
        out.w.is_multiple_of(native) && out.h.is_multiple_of(native),
        "Output dimensions must be divisible by the native scale"
    );
    Ok((
        Grid {
            w: out.w / native,
            h: out.h / native,
        },
        out,
    ))
}

pub(super) fn run(opt: &Args, source: &Source, path: &Path) -> Result<()> {
    ensure!(
        opt.half()
            && opt.adapter == 0
            && !opt.direct()
            && !opt.p010
            && !opt.y412
            && !opt.plain
            && opt.tile.is_none()
            && opt.rife.is_none()
            && opt.hdr_peak.is_none()
            && opt.hdr_model.is_none(),
        "RVH requires standalone SDR video, GPU 0, FP16 auto tiles and 10/12-bit Y4M"
    );
    #[cfg(windows)]
    ensure!(!opt.linalg, "RVH requires Vulkan");
    let files = weights(path)?;
    for file in &files {
        ensure!(file.is_file(), "Missing weight {}", file.display());
    }
    let relay = path.ends_with("wan.rvh");
    let scale = opt.scale.unwrap_or(2);
    let (grid, out) = geometry(
        Grid {
            w: source.w,
            h: source.h,
        },
        relay,
        scale,
    )?;
    let model = if relay {
        Model::Relay
    } else {
        Model::Vovr {
            scale,
            side: 512,
            overlap: 128,
            fc: false,
        }
    };
    let db = (opt.stsr && !opt.stsr_no_reuse).then_some(opt.stsr_threshold);
    ensure!(
        db.is_none_or(|v| (0.0..=80.).contains(&v)),
        "Invalid STSR threshold"
    );
    let mut decode = video::ff_tool("ffmpeg");
    decode
        .args([
            "-nostdin",
            "-v",
            "error",
            "-ss",
            &opt.seek.unwrap_or(0.).to_string(),
            "-i",
        ])
        .arg(&opt.input)
        .args([
            "-map",
            "0:v:0",
            "-vf",
            &format!(
                "scale={}:{}:flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_range=full",
                grid.w, grid.h
            ),
            "-fps_mode",
            "passthrough",
        ]);
    if let Some(n) = opt.frames {
        decode.arg("-frames:v").arg(n.to_string());
    }
    let [num, den] = source.fps;
    let [sw, sh] = source.sar;
    let mut sink=video::ff_tool("ffmpeg")
        .args(["-nostdin","-v","error","-f","rawvideo","-pixel_format","gbrp12le",
            "-video_size",&format!("{}x{}",out.w,out.h),"-framerate",&format!("{num}/{den}"),
            "-i","pipe:0","-vf",&format!("zscale=rangein=full:range=limited:matrixin=gbr:matrix=709:dither=none,format=yuv444p{}le,setsar={sw}/{sh}",opt.depth),
            "-strict","-1","-f","yuv4mpegpipe","pipe:1"])
        .stdin(Stdio::piped())
        .stdout(if opt.preview_file.is_some() {Stdio::piped()} else {Stdio::inherit()}).spawn()?;
    let preview = opt.preview_file.clone().map(|path| {
        let input = sink.stdout.take().unwrap();
        std::thread::spawn(move || -> Result<()> {
            use std::io::{BufRead, Read, Write};
            let mut input = std::io::BufReader::new(input);
            let mut header = String::new();
            input.read_line(&mut header)?;
            ensure!(header.starts_with("YUV4MPEG2 "), "Missing Y4M header");
            let mut output = std::io::stdout().lock();
            output.write_all(header.as_bytes())?;
            let mut monitor = video::Preview::new(&path, &header);
            let mut pixels = vec![0; out.n() * 6];
            let mut marker = String::new();
            while input.read_line(&mut marker)? != 0 {
                ensure!(marker.starts_with("FRAME"), "Invalid Y4M frame");
                input.read_exact(&mut pixels)?;
                monitor.publish(&pixels)?;
                output.write_all(marker.as_bytes())?;
                output.write_all(&pixels)?;
                marker.clear();
            }
            Ok(())
        })
    });
    let result = (|| -> Result<()> {
        let mut input = decode
            .args(["-pix_fmt", "rgb48le", "-f", "rawvideo", "pipe:1"])
            .stdout(Stdio::piped())
            .spawn()?;
        let r = relay_vk::infer(
            model,
            path.parent().unwrap(),
            grid,
            input.stdout.as_mut().unwrap(),
            sink.stdin.as_mut().unwrap(),
            None,
            db,
            true,
        );
        drop(input.stdout.take());
        if r.is_err() {
            let _ = input.kill();
        }
        let status = input.wait()?;
        r?;
        ensure!(status.success(), "RVH decoder failed: {status}");
        Ok(())
    })();
    let status = sink.wait()?;
    if let Some(thread) = preview {
        let result_preview = thread
            .join()
            .map_err(|_| anyhow::anyhow!("Preview worker failed"))?;
        result?;
        result_preview?;
    } else {
        result?;
    }
    ensure!(status.success(), "RVH output conversion failed: {status}");
    Ok(())
}

#[test]
fn relay_downsamples_only_for_two_x() {
    let (input, out) = geometry(Grid { w: 1920, h: 1080 }, true, 2).unwrap();
    assert_eq!((input.w, input.h, out.w, out.h), (960, 540, 3840, 2160));
    assert_eq!(
        geometry(Grid { w: 1920, h: 1080 }, false, 2).unwrap().0.w,
        1920
    );
    assert!(geometry(Grid { w: 1920, h: 1080 }, true, 4).is_err());
}
