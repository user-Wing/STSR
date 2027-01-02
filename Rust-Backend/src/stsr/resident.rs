//! The window planner sees decoded inputs only. The two external P010
//! surfaces alternate between reference and destination; a drift shot keeps
//! its anchor pinned and rewrites the other surface until the next anchor.
use super::*;
use crate::nvenc::Encoder;

use super::history::History;
#[cfg(test)]
use super::history::motion_map;

// Verify a proposed global warp against the actual input before pinning
// the reference surface. An invalid fit breaks its anchor chain.
fn warp_matches(
    spec: WarpSpec,
    anchor: &[u16],
    cur: &[u16],
    w: usize,
    h: usize,
    block: usize,
    threshold: f32,
) -> bool {
    let (cx, cy) = (w as f32 / 2., h as f32 / 2.);
    for by in (0..h).step_by(block) {
        for bx in (0..w).step_by(block) {
            let mut error = 0.;
            let mut count = 0;
            for y in (by..(by + block).min(h)).step_by(4) {
                for x in (bx..(bx + block).min(w)).step_by(4) {
                    let (u, v) = (x as f32 - cx, y as f32 - cy);
                    let sx = (spec.a11 * u + spec.a12 * v + cx + spec.tx).clamp(0., (w - 1) as f32);
                    let sy = (spec.a21 * u + spec.a22 * v + cy + spec.ty).clamp(0., (h - 1) as f32);
                    let (x0, y0) = (sx as usize, sy as usize);
                    let row = |j: usize| {
                        let a = anchor[j * w + x0] as f32;
                        a + (anchor[j * w + (x0 + 1).min(w - 1)] as f32 - a) * sx.fract()
                    };
                    let predicted = if spec.integer_zoom == Some(2) {
                        anchor[y0 * w + x0] as f32
                    } else {
                        row(y0) + (row((y0 + 1).min(h - 1)) - row(y0)) * sy.fract()
                    };
                    error += f64::from(predicted - cur[y * w + x] as f32).powi(2);
                    count += 1;
                }
            }
            if psnr_from_mse(error / count as f64) < threshold {
                return false;
            }
        }
    }
    true
}

pub(crate) fn run(
    opt: &Args,
    src: &Source,
    native: bool,
    threshold: f32,
    net: &mut TextureEngine,
    encoder: &mut Encoder,
) -> Result<u64> {
    let (w, h) = (src.w, src.h);
    let pixels = w * h;
    let block = opt.stsr_block as usize;

    let window = opt.stsr_stream_window;
    ensure!(window > 0, "Missing direct STSR window");
    let limit = opt.frames.unwrap_or(u64::MAX) as usize;
    let mut count = 0usize;
    let mut prev = 1usize;
    let mut anchor = None;
    let (mut physical, mut reused, mut warps, mut identity) = (0u64, 0u64, 0usize, 0usize);
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(0);
        let (free, pool) = mpsc::channel();
        let worker = scope.spawn(move || -> Result<()> {
            let mut decoder = if native {
                Decoder::start_420(opt, src)?
            } else {
                Decoder::start(opt, src, None, 1)?
            };
            let mut history = History::default();
            let mut base = 0;
            let mut prev_y: Option<Vec<u16>> = None;
            let mut luma = Vec::with_capacity(pixels * window.min(limit));
            while base < limit {
                let mut frames = Vec::new();
                luma.clear();
                let size = if base == 0 && opt.stsr_first_window > 0 {
                    opt.stsr_first_window
                } else {
                    window
                };
                for _ in 0..size.min(limit - base) {
                    let Some(frame) =
                        decoder.read_yuv_owned_with(pool.try_recv().unwrap_or_default())?
                    else {
                        break;
                    };
                    if native {
                        append_luma10(&mut luma, &frame[..pixels]);
                    } else {
                        luma.extend(plan_luma10(&frame, pixels));
                    }
                    frames.push(frame);
                }
                if frames.is_empty() {
                    break;
                }
                let mut plan = build_window_plan(
                    opt,
                    src,
                    &luma,
                    prev_y.as_deref(),
                    None,
                    Some(threshold),
                    Some(false),
                    base,
                )?;
                let mut maps = Vec::with_capacity(frames.len());
                let mut available = None;
                for (fp, y) in plan
                    .groups
                    .iter_mut()
                    .flat_map(|g| &mut g.frames)
                    .zip(luma.chunks_exact(pixels))
                {
                    if let Some(spec) = fp.warp {
                        let id = spec.anchor as usize;
                        if available != Some(id)
                            || !warp_matches(
                                spec,
                                &luma[(id - base) * pixels..][..pixels],
                                y,
                                w,
                                h,
                                block,
                                threshold,
                            )
                        {
                            fp.warp = None;
                            fp.rects = vec![RectPlan {
                                x: 0,
                                y: 0,
                                w: w as u32,
                                h: h as u32,
                            }];
                            fp.reuse_pixels = 0;
                        }
                    }
                    if fp.warp.is_none() {
                        available = Some(fp.index);
                    }
                    maps.push(history.refine(fp, y, w, h, block, threshold, opt.sr_geometry)?);
                    fp.tiles.clear();
                }
                prev_y = Some(luma[luma.len() - pixels..].to_vec());
                base += frames.len();
                if tx.send((plan, frames, maps)).is_err() {
                    break;
                }
            }
            Ok(())
        });
        for (plan, frames, maps) in rx {
            for ((fp, frame), grid) in plan
                .groups
                .iter()
                .flat_map(|g| &g.frames)
                .zip(frames)
                .zip(maps)
            {
                for rect in &fp.rects {
                    let (pw, ph) = opt.sr_geometry.dims(rect, w as u32, h as u32);
                    physical += u64::from(pw) * u64::from(ph);
                }
                reused += fp.reuse_pixels;
                ensure!(fp.index == count, "Non-contiguous STSR plan");
                let same = fp.rects.is_empty() && fp.warp.is_none() && grid.is_empty();
                if same {
                    ensure!(count > 0, "Missing STSR previous frame");
                    identity += 1;
                } else if let Some(spec) = fp.warp {
                    let (id, slot) = anchor.context("Missing resident warp anchor")?;
                    ensure!(id == spec.anchor as usize, "Stale STSR warp anchor");
                    prev = 1 - slot;
                    let mode = if spec.integer_zoom == Some(2) {
                        2.
                    } else if std::env::var_os("STSR_WARP_BILINEAR").is_some() {
                        0.
                    } else {
                        1.
                    };
                    net.reconstruct(
                        prev,
                        &[],
                        block as u32,
                        Some([
                            w as f32,
                            h as f32,
                            (2 * w) as f32,
                            (2 * h) as f32,
                            spec.a11,
                            spec.a12,
                            spec.tx,
                            spec.a21,
                            spec.a22,
                            spec.ty,
                            mode,
                        ]),
                    )?;
                    warps += 1;
                } else {
                    let slot = 1 - prev;
                    if !fp.rects.is_empty() {
                        net.upload(slot, &frame, &fp.rects)?;
                        Engine::submit(net, slot, &fp.rects)?;
                        net.wait(slot)?;
                    }
                    if !grid.is_empty() {
                        ensure!(count > 0, "Missing STSR tile reference");
                        net.reconstruct(slot, &grid, block as u32, None)?;
                    }
                    anchor = Some((count, slot));
                    prev = slot;
                }
                let _ = free.send(frame);
                encoder.send(prev as i32)?;
                count += 1;
            }
        }
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("STSR planner thread failed"))?
    })?;
    encoder.send(-1)?;
    eprintln!(
        "Direct STSR window={window} T{threshold} frames={count} reused={reused} physical={physical}/{} identity={identity} warp={warps}",
        count * pixels
    );
    Ok(count as u64)
}

#[test]
fn motion_grid_covers_partial_edges_and_clears_computed_cells() {
    let mut grid = [[1; 4]; 6];
    let mut fp = FramePlan {
        index: 1,
        rects: vec![],
        warp: None,
        compute_pixels: 0,
        reuse_pixels: 0,
        tiles: vec![ReuseTile {
            x: 32,
            y: 32,
            w: 34,
            h: 2,
            dx: -2,
            dy: -1,
            dc: -7,
            gain: 256,
            reference: None,
        }],
    };
    motion_map(&fp, &mut grid, 66, 34, 32).unwrap();
    assert_eq!(
        grid,
        [
            [0; 4],
            [0; 4],
            [0; 4],
            [0; 4],
            [-2, -1, -6, 256],
            [-2, -1, -6, 256]
        ]
    );
    fp.tiles[0].dx = 1;
    assert!(motion_map(&fp, &mut grid, 66, 34, 32).is_err());
}

#[test]
fn repeated_small_input_changes_eventually_refresh() {
    let mut state = History::default();
    let mut fp = FramePlan {
        index: 0,
        rects: vec![],
        tiles: vec![],
        warp: None,
        compute_pixels: 1024,
        reuse_pixels: 0,
    };
    let mut step = |fp: &mut FramePlan, v| {
        state
            .refine(fp, &vec![v; 1024], 32, 32, 32, 42., Geometry::default())
            .unwrap()
    };
    step(&mut fp, 500);
    fp.tiles.push(ReuseTile {
        x: 0,
        y: 0,
        w: 32,
        h: 32,
        dx: 0,
        dy: 0,
        dc: 0,
        gain: 256,
        reference: None,
    });
    assert!(step(&mut fp, 501).is_empty());
    assert!(fp.rects.is_empty());
    step(&mut fp, 510);
    assert_eq!(fp.rects.len(), 1);
    assert_eq!(fp.reuse_pixels, 0);
}

#[test]
fn a_local_warp_error_cannot_hide_in_a_static_background() {
    let spec = WarpSpec {
        anchor: 0,
        a11: 1.,
        a12: 0.,
        tx: 0.,
        a21: 0.,
        a22: 1.,
        ty: 0.,
        integer_zoom: None,
    };
    let anchor = vec![512; 128 * 128];
    let mut frame = anchor.clone();
    assert!(warp_matches(spec, &anchor, &frame, 128, 128, 32, 42.));
    for row in frame.chunks_exact_mut(128).take(32) {
        row[..32].fill(530);
    }
    assert!(!warp_matches(spec, &anchor, &frame, 128, 128, 32, 42.));
}
