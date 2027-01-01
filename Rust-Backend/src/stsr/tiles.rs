//! Zero-motion STSR for models with fixed inference windows. Each reference
//! includes the actual halo seen by its model, even where adjacent tiles overlap.
use crate::reuse::{luma_block_error, mse_limit, refresh};
use crate::graphs::reflect;
use crate::video::{Decoder, Output, Source};
use crate::{Args, Sr};
use anyhow::{Result, bail, ensure};
use std::{io, time::Instant};

// Per axis: inference size and (origin, first retained pixel, exclusive end).
pub(crate) type Grid = [(usize, Vec<(usize, usize, usize)>); 2];

pub(super) fn extract(
    input: &[u16],
    patch: &mut [u16],
    [w, h]: [usize; 2],
    [pw, ph]: [usize; 2],
    [x, y]: [usize; 2],
) {
    for c in 0..3 {
        for j in 0..ph {
            let row = (c * h + reflect(y + j, h)) * w;
            let dst = (c * ph + j) * pw;
            let n = pw.min(w - x);
            patch[dst..dst + n].copy_from_slice(&input[row + x..row + x + n]);
            for i in n..pw {
                patch[dst + i] = input[row + reflect(x + i, w)];
            }
        }
    }
}

fn reuse(cur: &[u16], last: &[u16], w: usize, h: usize, threshold: f32) -> bool {
    if last.is_empty() {
        return false;
    }
    let limit = f64::from(mse_limit(threshold)) * 65472f64.powi(2);
    for (a, b) in cur.chunks_exact(w * h).zip(last.chunks_exact(w * h)) {
        for y in (0..h).step_by(32) {
            for x in (0..w).step_by(32) {
                let (mse, _) =
                    luma_block_error(a, b, w, x, y, (x + 32).min(w), (y + 32).min(h), 0, 0).unwrap();
                // Decode is 16-bit limited-range YUV. Compare in 10-bit code units.
                if refresh(mse, 1, limit) {
                    return false;
                }
            }
        }
    }
    true
}

pub(crate) fn run(
    opt: &Args,
    src: &Source,
    sr: &mut Sr,
    threshold: f32,
    start: Instant,
) -> Result<()> {
    ensure!((0.0..=80.0).contains(&threshold), "Invalid tile PSNR");
    let [(pw, xs), (ph, ys)] = match sr {
        Sr::Graph(net) => net.grid(),
        Sr::Compact(net) => net.grid(),
        _ => bail!("--stsr-tiles requires a single-frame graph or Compact model"),
    };
    let (w, h, s) = (src.w, src.h, sr.scale());
    let mut decoder = Decoder::start(opt, src, None, 1)?;
    let mut output = Output::new(io::stdout().lock(), src, s, 1, opt, false)?;
    let mut anchors = vec![Vec::new(); xs.len() * ys.len()];
    let mut patch = vec![0u16; 3 * pw * ph];
    let mut up = vec![0u16; patch.len() * s * s];
    let mut frame = vec![0u16; 3 * w * h * s * s];
    let mut refreshed = 0;
    while output.count < opt.frames.unwrap_or(u64::MAX) {
        let t = Instant::now();
        let Some(input) = decoder.read_yuv()? else {
            break;
        };
        let mut dirty = 0;
        for (iy, &(y, top, end)) in ys.iter().enumerate() {
            for (ix, &(x, left, right)) in xs.iter().enumerate() {
                extract(input, &mut patch, [w, h], [pw, ph], [x, y]);
                let anchor = &mut anchors[iy * xs.len() + ix];
                if reuse(&patch, anchor, pw, ph, threshold) {
                    continue;
                }
                dirty += 1;
                let data = match sr {
                    Sr::Graph(net) => {
                        net.patch_yuv(&patch, &mut up, opt.depth)?;
                        &up[..]
                    }
                    Sr::Compact(net) => net.patch_yuv(&patch)?,
                    _ => unreachable!(),
                };
                for c in 0..3 {
                    for j in top * s..end * s {
                        let dst = (c * h * s + j) * w * s + left * s;
                        let pos = (c * ph * s + j - y * s) * pw * s + (left - x) * s;
                        let n = (right - left) * s;
                        frame[dst..dst + n].copy_from_slice(&data[pos..pos + n]);
                    }
                }
                std::mem::swap(anchor, &mut patch);
                patch.resize(3 * pw * ph, 0);
            }
        }
        output.send_yuv(&frame)?;
        refreshed += dirty;
        if std::env::var_os("FUI_PROFILE").is_some() {
            eprintln!(
                "frame={} refresh={dirty}/{} elapsed={:?}",
                output.count,
                anchors.len(),
                t.elapsed()
            );
        }
    }
    ensure!(output.count > 0, "No frames decoded");
    output.finish()?;
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "STSR tiles {pw}x{ph} refresh={refreshed}/{} frames={} elapsed={elapsed:.3}s fps={:.2}",
        anchors.len() as u64 * output.count,
        output.count,
        output.count as f64 / elapsed
    );
    Ok(())
}

#[test]
fn tile_checks_first_frame_chroma_edges_and_accumulated_drift() {
    let a = vec![32768; 3 * 35 * 33];
    let accept = |v: &[u16], last: &[u16]| reuse(v, last, 35, 33, 50.);
    assert!(!accept(&a, &[]));
    assert!(accept(&a, &a));
    let mut b = a.clone();
    *b.last_mut().unwrap() += 1024;
    assert!(!accept(&b, &a));
    b.fill(32768 + 128);
    let c = vec![32768 + 256; a.len()];
    assert!(accept(&b, &a) && accept(&c, &b) && !accept(&c, &a));
}
