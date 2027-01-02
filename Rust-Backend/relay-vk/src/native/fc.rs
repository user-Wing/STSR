//! VOVR's optional FutureCache decoder. One tile is live at a time.
//! The first frame is isolated at every temporal layer. Each later frame
//! waits for one future neighbour and EOF flushes layers in forward order.
use super::*;
use std::{fs, path::PathBuf};

struct Frame {
    data: Buf,
    residual: Option<Buf>,
}
impl From<Buf> for Frame {
    fn from(data: Buf) -> Self {
        Self {
            data,
            residual: None,
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Input,
    First,
    Second,
    Attention,
    TimeUp,
    SpaceUp,
    Output,
}
use Kind::*;

struct Layer {
    key: String,
    op: Kind,
    grid: Grid,
    left: Option<Buf>,
    pending: Option<Frame>,
}
fn layers(grid: Grid) -> Vec<Layer> {
    let mut out = vec![];
    let mut add = |key: &str, op, grid| {
        out.push(Layer {
            key: key.into(),
            op,
            grid,
            left: None,
            pending: None,
        })
    };
    let mut g = grid.down(8);
    add("conv_in", Input, g);
    for i in 0..2 {
        let p = format!("mid_block.resnets.{i}");
        add(&p, First, g);
        add(&p, Second, g);
        if i == 0 {
            add("mid_block.attentions.0", Attention, g);
        }
    }
    for i in 0..4 {
        for j in 0..3 {
            let p = format!("up_blocks.{i}.resnets.{j}");
            add(&p, First, g);
            add(&p, Second, g);
        }
        if i < 3 {
            add(
                &format!("up_blocks.{i}.upsamplers.0"),
                if i < 2 { TimeUp } else { SpaceUp },
                g,
            );
            g = Grid {
                w: g.w * 2,
                h: g.h * 2,
            };
        }
    }
    add("conv_out", Output, grid);
    out
}
impl Layer {
    fn resize(&self, net: &Net, x: &Buf, parts: usize) -> Result<Vec<Frame>> {
        let g = self.grid;
        let c = x.len / parts / g.n();
        let dst = Grid {
            w: g.w * 2,
            h: g.h * 2,
        };
        let mut out = Vec::with_capacity(parts);
        for i in 0..parts {
            let y = net.alloc(dst.n() * c)?;
            let n = y.len / 8;
            net.map(22, &[x], &y, &[n, 1, c / 8, g.w, parts, i], n)?;
            out.push(
                net.conv(&format!("{}.resample.1", self.key), &y, dst, 1, 0)?
                    .into(),
            );
        }
        Ok(out)
    }
    fn push(&mut self, net: &Net, mut input: Option<Frame>) -> Result<Vec<Frame>> {
        let p = &self.key;
        let g = self.grid;
        let norm = |x: &Buf, key: &str, act| {
            net.norm(x, 0, &net.get(&format!("{key}.gamma"))?, None, 1e-24, act)
        };
        if let Some(frame) = &mut input {
            let x = &frame.data;
            match self.op {
                First => {
                    let proj = format!("{p}.conv_shortcut");
                    frame.residual = Some(if net.weights.contains_key(&format!("{proj}.weight")) {
                        net.linear(&proj, x, 0)?
                    } else {
                        x.clone()
                    });
                    frame.data = norm(x, &format!("{p}.norm1"), 1)?;
                }
                Second => frame.data = norm(x, &format!("{p}.norm2"), 1)?,
                Output => frame.data = norm(x, "norm_out", 1)?,
                SpaceUp => return self.resize(net, x, 1),
                Attention => {
                    let h = norm(x, &format!("{p}.norm"), 0)?;
                    let qkv = net.linear(&format!("{p}.to_qkv"), &h, 0)?;
                    let y = net.alloc(x.len)?;
                    net.kernel(23, &[&qkv], &y, &[g.n()], [g.n(), 1, 1])?;
                    let a = net.linear(&format!("{p}.proj"), &y, 0)?;
                    return Ok(vec![net.add(x, &a)?.into()]);
                }
                Input | TimeUp => {}
            }
        }
        let first = self.left.is_none();
        let current = if first {
            input
        } else {
            std::mem::replace(&mut self.pending, input)
        };
        let Some(mut frame) = current else {
            return Ok(vec![]);
        };
        let centre = frame.data;
        let prev = self.left.replace(centre.clone());
        if matches!(self.op, TimeUp) && first {
            return self.resize(net, &centre, 1);
        }
        let mut sources = vec![prev.as_ref().unwrap_or(&centre), &centre];
        if let Some(right) = &self.pending {
            sources.push(&right.data);
        }
        let stack = net.alloc(centre.len * 3)?;
        let n = stack.len / 8;
        net.map(
            22,
            &sources,
            &stack,
            &[n, 0, centre.len / g.n() / 8, (!first) as usize],
            n,
        )?;
        let key = match self.op {
            First => format!("{p}.conv1"),
            Second => format!("{p}.conv2"),
            TimeUp => format!("{p}.time_conv"),
            _ => p.clone(),
        };
        let y = net.conv(&key, &stack, g, 1, 0)?;
        frame.data = match self.op {
            Second => net.add(&y, &frame.residual.take().context("Missing FC residual")?)?,
            TimeUp => return self.resize(net, &y, 2),
            Output => {
                let rgb = net.alloc(y.len)?;
                let half = 0.5f32.to_bits() as usize;
                net.map(2, &[&y], &rgb, &[y.len, 7, 3, half, half], y.len)?;
                rgb
            }
            _ => y,
        };
        Ok(vec![frame])
    }
}

// A flush pushes only the tail of the current layer through all later ones.
// Flushing all layers at once would materialize dozens of full-resolution images.
fn propagate(
    net: &Net,
    stages: &mut [Layer],
    x: Option<Frame>,
    emit: &mut impl FnMut(Buf) -> Result<()>,
) -> Result<()> {
    let Some((layer, tail)) = stages.split_first_mut() else {
        if let Some(frame) = x {
            emit(frame.data)?;
        }
        return Ok(());
    };
    for frame in layer.push(net, x)? {
        propagate(net, tail, Some(frame), emit)?;
    }
    Ok(())
}

// The release decoder attends to a whole tile; never shrink its overlap.
// Store the already blended FP16 latent stream, not the full RGB clip.
pub(super) struct Spool {
    file: Option<File>,
    path: PathBuf,
}
impl Drop for Spool {
    fn drop(&mut self) {
        self.file.take();
        let _ = fs::remove_file(&self.path);
    }
}
impl Spool {
    pub(super) fn write(&mut self, net: &Net, z: &Buf) -> Result<()> {
        let raw = net.point(6, &[z, &net.get("dit.mean")?, &net.get("dit.std")?], 16, 0)?;
        self.file
            .as_mut()
            .unwrap()
            .write_all(&net.device.borrow_mut().read(&raw)?)?;
        Ok(())
    }
}

// Eleven centred convolutions before the first time upsample, seven more
// at the next rate (including time_conv), then thirteen at full rate.
// Allow one latent for the first time_conv plus rounding at both splits.
fn latent_range(start: usize, end: usize, count: usize) -> std::ops::Range<usize> {
    (start / 4).saturating_sub(22)..(end.div_ceil(4) + 22).min(count)
}
#[test]
fn slab_boundaries_preserve_full_temporal_context() {
    // Propagate the inclusive range of input indices reaching each output
    // through the actual layer order, including frame-zero masking.
    let dependencies = |range: std::ops::Range<usize>| {
        let mut values: Vec<_> = range.map(|i| (i, i)).collect();
        for stage in layers(Grid { w: 64, h: 64 }) {
            if matches!(stage.op, Attention | SpaceUp) {
                continue;
            }
            let mut next = vec![values[0]];
            for i in 1..values.len() {
                let span = (values[i - 1].0, values[(i + 1).min(values.len() - 1)].1);
                next.push(span);
                if matches!(stage.op, TimeUp) {
                    next.push(span);
                }
            }
            values = next;
        }
        values
    };
    for count in [1, 2, 9, 130, 361] {
        let full = dependencies(0..count);
        assert_eq!(full.len(), count * 4 - 3);
        for step in [35, 158, 512] {
            for start in (0..full.len()).step_by(step) {
                let end = (start + step).min(full.len());
                let range = latent_range(start, end, count);
                let base = 4 * range.start;
                let local = dependencies(range);
                assert_eq!(full[start..end], local[start - base..end - base]);
            }
        }
    }
}

impl Stream {
    pub fn enable_fc(&mut self, dir: &Path) -> Result<()> {
        File::open(dir.join("fc.rvh")).context("Missing FC decoder")?;
        let path = std::env::temp_dir().join(format!(
            "vsr-fc-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        self.fc = Some(Spool {
            file: Some(file),
            path,
        });
        Ok(())
    }
    pub fn finish_fc(
        mut self,
        device: &RefCell<Device>,
        dir: &Path,
        out: &mut dyn Write,
    ) -> Result<()> {
        self.refs.clear();
        self.encoder.clear();
        self.queue.clear();
        let net = Net::load(device, dir, "fc", 256 << 20)?;
        let file = self
            .fc
            .as_mut()
            .context("Missing FC stream")?
            .file
            .as_mut()
            .unwrap();
        let (w, h) = (self.src.w * self.scale, self.src.h * self.scale);
        let full = self.size;
        let lat = full.down(8);
        let plane = lat.n() * 16;
        ensure!(
            self.offset == (self.seen - 1).div_ceil(4) + 1
                && file.metadata()?.len() == (2 * plane * self.offset) as u64,
            "FC latent count"
        );
        let ring = self.plan[0].size.h;
        // Mapped output and rolling FP32 row sums stay below 12 GiB at 4K.
        let block = ((12usize << 30) / (full.w * ring * 16 + w * h * 6)).min(512);
        for start in (0..self.seen).step_by(block) {
            let end = (start + block).min(self.seen);
            let range = latent_range(start, end, self.offset);
            file.seek(SeekFrom::Start((2 * plane * range.start) as u64))?;
            let mut bytes = vec![0; 2 * plane * range.len()];
            file.read_exact(&mut bytes)?;
            let z = device.borrow_mut().upload(&bytes)?;
            drop(bytes);
            let mut frames = Vec::with_capacity(end - start);
            for _ in start..end {
                let mut gpu = device.borrow_mut();
                let sums = gpu.alloc(full.w * ring * 8, true)?;
                gpu.clear(&sums)?;
                frames.push((sums, gpu.alloc(w * h * 3, true)?));
            }
            for (i, tile) in self.plan.iter().enumerate() {
                let mut stages = layers(tile.size);
                let next = self.plan.get(i + 1).map_or(full.h, |r| r.y);
                let rows = next - tile.y;
                let mut t = range.start * 4;
                let mut emit = |rgb: Buf| -> Result<()> {
                    if (start..end).contains(&t) {
                        let (sums, output) = &frames[t - start];
                        tile.blend(&net, &rgb, sums, full, 3)?;
                        if rows > 0 {
                            let n = full.w * rows;
                            net.map(
                                10,
                                &[sums],
                                output,
                                &[n, 4, full.w, full.h, w, h, ring, tile.y, 3, rows],
                                n,
                            )?;
                        }
                    }
                    t += 1;
                    Ok(())
                };
                for j in 0..range.len() {
                    let x = tile
                        .down(8)
                        .crop(&net, &z.slice(j * plane, plane), lat, 16)?;
                    propagate(&net, &mut stages, Some(x.into()), &mut emit)?;
                }
                for j in 0..stages.len() {
                    propagate(&net, &mut stages[j..], None, &mut emit)?;
                }
                ensure!(t == range.end * 4 - 3 && t >= end, "FC output count");
                net.sync()?;
                eprintln!(
                    "FC frames={start}..{end} tile={}/{} pool_mib={:?}",
                    i + 1,
                    self.plan.len(),
                    device.borrow().allocated()
                );
            }
            for (_, mut output) in frames {
                out.write_all(output.host())?;
            }
        }
        Ok(())
    }
}
