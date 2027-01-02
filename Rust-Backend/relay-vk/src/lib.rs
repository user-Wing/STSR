mod native;
use anyhow::{Result, ensure};
pub use native::Grid;
use native::Relay;
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

fn read_window(
    r: &mut dyn Read,
    bytes: &mut Vec<u8>,
    size: usize,
    capacity: usize,
) -> Result<usize> {
    let mut end = bytes.len();
    bytes.resize(size * capacity, 0);
    while end < bytes.len() {
        let count = r.read(&mut bytes[end..])?;
        if count == 0 {
            break;
        }
        end += count;
    }
    ensure!(end.is_multiple_of(size), "Incomplete RGB48 frame");
    bytes.truncate(end);
    Ok(end / size)
}

// Keep one lookahead frame until EOF is known. The encoder flushes only
// when the last actual input group has been received.
fn read_vovr(
    r: &mut dyn Read,
    size: usize,
    mut push: impl FnMut(&[u8], bool) -> Result<()>,
) -> Result<usize> {
    let mut frames = 0;
    let mut bytes = vec![];
    loop {
        let capacity = if frames == 0 { 9 } else { 8 };
        let n = read_window(r, &mut bytes, size, capacity + 1)?;
        if n == 0 {
            break;
        }
        let last = n <= capacity;
        let count = n.min(capacity);
        push(&bytes[..count * size], last)?;
        frames += count;
        if last {
            break;
        }
        bytes.drain(..count * size);
    }
    ensure!(frames != 0, "No input frames");
    Ok(frames)
}

#[test]
fn vovr_lookahead_and_partial_frames() {
    for n in 1..=50 {
        let source: Vec<u8> = (0..n).flat_map(|x| [x; 6]).collect();
        let mut actual = vec![];
        let mut ends = vec![];
        let count = read_vovr(&mut source.as_slice(), 6, |buf, last| {
            let capacity = if actual.is_empty() { 9 } else { 8 };
            assert!(buf.len() <= capacity * 6);
            if !last {
                assert_eq!(buf.len(), capacity * 6);
            }
            actual.extend_from_slice(buf);
            if last {
                ends.push(actual.len());
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(count, n as usize);
        assert_eq!(actual, source);
        assert_eq!(ends, [source.len()]);
    }
    for n in [0, 5, 55, 109] {
        assert!(read_vovr(&mut vec![0; n].as_slice(), 6, |_, _| Ok(())).is_err());
    }
}

pub enum Model {
    Relay,
    Vovr {
        scale: usize,
        side: usize,
        overlap: usize,
        fc: bool,
    },
}

/// Stream packed RGB48LE into planar GBRP12LE. No encoded media or audio here.
pub fn infer(
    model: Model,
    dir: &Path,
    src: Grid,
    mut f: &mut dyn Read,
    mut writer: &mut dyn Write,
    mut noise: Option<File>,
    threshold: Option<f32>,
    kv8: bool,
) -> Result<()> {
    let t = Instant::now();
    ensure!(
        src.w > 0 && src.h > 0 && src.w <= 1920 && src.h <= 1080,
        "Invalid input dimensions"
    );
    let size = src.n() * 6;
    let mut frames = 0;
    let mut bytes = vec![];
    let gpu = native::open(matches!(model, Model::Relay))?;
    if let Model::Vovr {
        scale,
        side,
        overlap,
        fc,
    } = model
    {
        ensure!(matches!(scale, 2 | 4), "Expected scale 2 or 4");
        let mut stream = native::Stream::new(src, scale, side, overlap, threshold.is_some())?;
        if fc {
            stream.enable_fc(dir)?;
        }
        let net = native::Vovr::load(&gpu, dir, threshold, kv8)?;
        let begin = Instant::now();
        eprintln!("Initialized in {:.4}s", t.elapsed().as_secs_f64());
        frames = read_vovr(&mut f, size, |buf, last| {
            stream.push(&net, buf, last, &mut noise, &mut writer)
        })?;
        if let Some(mut f) = noise {
            ensure!(f.read(&mut [0])? == 0, "Unused noise");
        }
        if fc {
            drop(net);
            stream.finish_fc(&gpu, dir, &mut writer)?;
        }
        writer.flush()?;
        let secs = begin.elapsed().as_secs_f64();
        eprintln!(
            "frames={frames} seconds={secs:.5} fps={:.5} wall={:.4} pool_mib={:?} calls={}",
            frames as f64 / secs,
            t.elapsed().as_secs_f64(),
            gpu.borrow().allocated(),
            gpu.borrow().calls
        );
        return Ok(());
    }
    let grid = Grid {
        w: src.w.next_multiple_of(8),
        h: src.h.next_multiple_of(8),
    };
    ensure!(
        grid.down(4).n() <= 65535,
        "RelayVSR requires a native 4x input up to 65535 latent tokens"
    );
    let nz = grid.down(4).n() * 48 * 4;
    let mut next_noise = || -> Result<Option<Vec<u8>>> {
        let Some(f) = &mut noise else { return Ok(None) };
        let mut z = vec![0; nz];
        f.read_exact(&mut z)?;
        Ok(Some(z))
    };
    let mut net = Relay::load(&gpu, dir, grid, kv8)?;
    let init = t.elapsed().as_secs_f64();
    let begin = Instant::now();
    eprintln!("Initialized in {init:.4}s");
    let mut start = 0;
    let mut hits = 0;
    let mut work = 0;
    let mut total = 0;
    let tokens = grid.down(4);
    let groups = tokens.w.div_ceil(16) * tokens.h;
    ensure!(
        read_window(&mut f, &mut bytes, size, 16)? > 0,
        "No input frames"
    );
    let mut left = net.condition(&net.input(src, &bytes[..size])?, next_noise()?.as_deref())?;
    loop {
        let count = bytes.len() / size;
        let end = start + count - 1;
        let right = if end > start {
            Some(net.condition(
                &net.input(src, &bytes[(count - 1) * size..])?,
                next_noise()?.as_deref(),
            )?)
        } else {
            None
        };
        let mut prev = vec![];
        let mut plan = native::FlashPlan::default();
        let out = gpu.borrow_mut().alloc(src.n() * 48, false)?;
        let mut pixels = gpu.borrow_mut().alloc(out.len, true)?;
        let mut changed = false;
        for i in start..=end {
            let tick = Instant::now();
            let row = &bytes[(i - start) * size..(i - start + 1) * size];
            let dirty = threshold.and_then(|db| plan.select(row, src, tokens, db));
            let count = dirty.as_ref().map_or(groups, Vec::len);
            work += count;
            total += groups;
            if count == 0 {
                hits += 1;
            } else {
                changed = true;
                let x = net.input(src, row)?;
                net.update(
                    src,
                    &x,
                    (&left, right.as_ref().unwrap_or(&left)),
                    &mut prev,
                    dirty.as_deref(),
                    &out,
                )?;
            }
            // Prime the next Flash window with its own left endpoint. Emit once.
            if i == 0 || i != start {
                // An unchanged frame already has a complete mapped copy.
                // A freshly primed window must download before its first write.
                if changed {
                    let mut device = gpu.borrow_mut();
                    device.copy(&out, &pixels)?;
                    device.sync()?;
                    changed = false;
                }
                writer.write_all(pixels.host())?;
                frames += 1;
            }
            eprintln!(
                "Flash frame={i} seconds={:.4}",
                tick.elapsed().as_secs_f64()
            );
        }
        if count < 16 {
            break;
        }
        bytes.copy_within(15 * size.., 0);
        bytes.truncate(size);
        if read_window(&mut f, &mut bytes, size, 16)? == 1 {
            break;
        }
        start = end;
        left = right.unwrap();
    }
    if let Some(mut f) = noise {
        ensure!(f.read(&mut [0])? == 0, "Unused noise");
    }
    eprintln!("Relay KV8={kv8} threshold={threshold:?} reused={hits} query_groups={work}/{total}");
    writer.flush()?;
    let secs = begin.elapsed().as_secs_f64();
    eprintln!(
        "frames={frames} seconds={secs:.5} fps={:.5} wall={:.4} pool_mib={:?} calls={}",
        frames as f64 / secs,
        t.elapsed().as_secs_f64(),
        gpu.borrow().allocated(),
        gpu.borrow().calls
    );
    Ok(())
}
