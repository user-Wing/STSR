//! Bounded, advisory workload preview for the 2x RIFE + shader path.
//! Predictions affect queue depth and batch size only.
use crate::{Args, realtime::frames_for_window, video::ff_tool};
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read};
use std::process::{Child, Stdio};
use std::sync::mpsc::{Receiver, SyncSender};
use std::time::Instant;

pub(super) const LOOKAHEAD_SECS: f64 = 45.0;

pub(super) fn windows(
    limit: usize,
    first: usize,
    size: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        let start = pos;
        let n = if start == 0 && first > 0 { first } else { size }.min(limit - pos);
        pos += n;
        (n > 0).then_some((start, n))
    })
}

fn active_blocks(a: &[u16], b: &[u16]) -> usize {
    let mut active = 0;
    for y in (0..90).step_by(10) {
        for x in (0..160).step_by(10) {
            let mut sad = 0u32;
            for row in y..y + 10 {
                for i in row * 160 + x..row * 160 + x + 10 {
                    sad += a[i].abs_diff(b[i]) as u32;
                }
            }
            active += usize::from(sad > 384 * 100);
        }
    }
    active
}

// Approximate Radeon 780M costs in seconds per output frame. Cap at the
// full-frame path. A large I packet alone cannot trigger a burst.
fn seconds(frames: usize, activity: f64, density: f64) -> f64 {
    frames as f64 * (0.008 + (activity * (0.5 + 0.4 * density)).min(0.24))
}

fn reserve(
    costs: impl Iterator<Item = (usize, f64)>,
    fps: f64,
    preload: usize,
    normal: usize,
    cap: usize,
) -> usize {
    // Worst contiguous deficit, including partial recovery between spikes.
    let mut debt = 0.0_f64;
    let mut worst = 0.0_f64;
    for (n, secs) in costs {
        debt = (debt + secs * fps - n as f64).max(0.0);
        worst = worst.max(debt);
    }
    (preload + worst.ceil() as usize).clamp(normal, cap)
}

pub(super) struct Cost {
    start: usize,
    frames: usize,
    secs: f64,
    activity: f64,
    packet_bytes: f64,
}

// Stop both pipe producers on EOF, a bounded run or early writer exit.
struct Pipe(Child);
impl Drop for Pipe {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn preview(opt: &Args, pixels: usize, tx: SyncSender<Cost>) -> io::Result<()> {
    let seek = opt.seek.unwrap_or(0.0);
    let mut video = Pipe(
        ff_tool("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-filter_threads",
                "1",
                "-ss",
            ])
            .arg(seek.to_string())
            .arg("-i")
            .arg(&opt.input)
            .args([
                "-map",
                "0:V:0",
                "-an",
                "-sn",
                "-vf",
                "scale=160:90:flags=area,format=gray16le",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let gray = video.0.stdout.as_mut().unwrap();
    let mut probe = Pipe(
        ff_tool("ffprobe")
            .args([
                "-v",
                "error",
                "-read_intervals",
                &format!("{seek}%"),
                "-select_streams",
                "V:0",
                "-show_entries",
                "packet=pts_time,size",
                "-of",
                "csv=p=0",
            ])
            .arg(&opt.input)
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let mut packets = BufReader::new(probe.0.stdout.as_mut().unwrap())
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let mut fields = line.split(',');
            let pts = fields.next()?.parse::<f64>().ok()?;
            (pts >= seek).then_some((pts, fields.next()?.parse::<u32>().ok()?))
        });
    // Reorder packets by presentation time after discarding keyframe preroll.
    let mut reorder = Vec::new();
    let mut next_size = || {
        reorder.extend(packets.by_ref().take(32 - reorder.len()));
        let i = reorder
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))?
            .0;
        Some(reorder.swap_remove(i).1.min(50_000))
    };
    let mut prev = vec![0u16; 160 * 90];
    let mut curr = prev.clone();
    gray.read_exact(bytemuck::cast_slice_mut(&mut prev))?;
    next_size();
    let limit = opt.frames.unwrap_or(u64::MAX) as usize;
    for (start, frames) in windows(limit, opt.stsr_first_window, opt.stsr_stream_window) {
        let mut active = 0;
        let mut peak = 0;
        let mut bytes = 0;
        let pairs = (start + frames) / 2 - start / 2;
        for _ in 0..pairs {
            gray.read_exact(bytemuck::cast_slice_mut(&mut curr))?;
            let blocks = active_blocks(&prev, &curr);
            active += blocks;
            peak = peak.max(blocks);
            bytes += next_size().unwrap_or(0);
            std::mem::swap(&mut curr, &mut prev);
        }
        // A single abrupt cut followed by still frames costs a fresh anchor,
        // not sustained motion. Keep consecutive large changes at full weight.
        if peak > 130 && active - peak < 36 {
            active = active - peak + 48;
        }
        let activity = active as f64 / (144 * pairs.max(1)) as f64;
        let packet_bytes = bytes as f64 / pairs.max(1) as f64;
        let density = (packet_bytes * 32.0 / pixels as f64).min(1.0);
        let secs = seconds(frames, activity, density);
        if tx
            .send(Cost {
                start,
                frames,
                secs,
                activity,
                packet_bytes,
            })
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

pub(super) struct Forecast {
    rx: Receiver<Cost>,
    future: VecDeque<Cost>,
    fps: f64,
    preload: usize,
    normal: usize,
    cap: usize,
    target: usize,
    trace: bool,
    origin: Instant,
}

impl Forecast {
    pub(super) fn new(
        rx: Receiver<Cost>,
        fps: f64,
        preload: usize,
        normal: usize,
        cap: usize,
        origin: Instant,
    ) -> Self {
        Self {
            rx,
            future: VecDeque::new(),
            fps,
            preload,
            normal,
            cap,
            target: normal,
            trace: std::env::var_os("STSR_LIVE_TRACE").is_some(),
            origin,
        }
    }

    pub(super) fn schedule(&mut self, start: usize, frames: usize) -> (usize, usize) {
        self.future.retain(|c| c.start >= start);
        let end = start.saturating_add(frames_for_window(LOOKAHEAD_SECS, self.fps));
        while self.future.back().is_none_or(|c| c.start + c.frames < end) {
            let Ok(c) = self.rx.try_recv() else { break };
            if c.start < start {
                continue;
            }
            if self.trace {
                eprintln!(
                    "FORECAST at={start} frame={} frames={} secs={:.3} active={:.4} packet_bytes={:.0} t={:.6}",
                    c.start,
                    c.frames,
                    c.secs,
                    c.activity,
                    c.packet_bytes,
                    self.origin.elapsed().as_secs_f64()
                );
            }
            self.future.push_back(c);
        }
        let needed = reserve(
            self.future.iter().map(|c| (c.frames, c.secs)),
            self.fps,
            self.preload,
            self.normal,
            self.cap,
        );
        // Grow immediately, taper off by at most a quarter window per step.
        let target = needed.max(self.target.saturating_sub(frames.div_ceil(4)));
        let heavy = self
            .future
            .front()
            .is_some_and(|c| c.start == start && c.secs * self.fps > 3.0 * frames as f64);
        if self.trace && (target != self.target || heavy) {
            eprintln!(
                "FORECAST schedule frame={start} limit={target} split={heavy} t={:.6}",
                self.origin.elapsed().as_secs_f64()
            );
        }
        self.target = target;
        // The writer starts at preload. With no extra room a window that
        // straddles it would otherwise block both producer and writer.
        let mut step = if heavy { 6 } else { frames }.min(target);
        if start < self.preload && start + frames > target {
            step = step.min(self.preload - start);
        }
        (step, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_bitrate_alone_does_not_predict_motion() {
        let mut y = [0_u16; 160 * 90];
        let prev = y;
        y[..160 * 10].fill(512);
        assert_eq!(active_blocks(&prev, &y), 16);
        assert!(seconds(24, 0.0, 1.0) < 0.5);
        assert!(seconds(24, 0.27, 0.45) > 4.0);
        assert!(seconds(24, 0.27, 0.45) > seconds(24, 0.27, 0.0));
    }

    #[test]
    fn reserve_looks_through_quiet_windows_and_limits_consecutive_spikes() {
        let target = |costs: &[f64]| reserve(costs.iter().map(|&s| (24, s)), 48.0, 144, 336, 720);
        assert_eq!(target(&[0.2, 0.3]), 336);
        assert_eq!(target(&[0.2, 0.2, 4.75]), 348);
        assert_eq!(target(&[0.2, 4.75, 0.25, 3.5]), 480);
        assert_eq!(target(&[5.0; 8]), 720);
    }

    #[test]
    fn schedule_fills_before_motion_and_releases_gradually() {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let mut f = Forecast::new(rx, 48.0, 144, 336, 720, Instant::now());
        assert_eq!(f.schedule(0, 24), (24, 336));
        for start in [48, 72] {
            tx.send(Cost {
                start,
                frames: 24,
                secs: 5.0,
                activity: 0.3,
                packet_bytes: 28000.0,
            })
            .unwrap();
        }
        assert_eq!(f.schedule(24, 24), (24, 576));
        assert_eq!(f.schedule(48, 24), (6, 576));
        assert_eq!(f.schedule(72, 24), (6, 570));
        assert_eq!(f.schedule(96, 24), (24, 564));
        for start in (120..1200).step_by(24) {
            f.schedule(start, 24);
        }
        assert_eq!(f.schedule(1200, 24), (24, 336));
    }

    #[test]
    fn tight_capacity_can_reach_preload_without_waiting_for_playback() {
        let (_tx, rx) = std::sync::mpsc::sync_channel(1);
        let mut f = Forecast::new(rx, 48.0, 144, 144, 144, Instant::now());
        assert_eq!(f.schedule(136, 24), (8, 144));
        assert_eq!(f.schedule(160, 24), (24, 144));
    }

    #[test]
    fn layout_does_not_materialize_the_rest_of_a_movie() {
        let first = windows(usize::MAX, 16, 24).take(3).collect::<Vec<_>>();
        assert_eq!(first, [(0, 16), (16, 24), (40, 24)]);
        assert_eq!(windows(43, 16, 24).last(), Some((40, 3)));
        assert_eq!(windows(12, 0, 24).last(), Some((0, 12)));
    }
}
