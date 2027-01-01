//! Real-time presentation policy shared by the paced STSR pipeline.
//!
//! The producer may decode and plan a bounded look-ahead, but playback always
//! runs at a fixed cadence. Compute slots first serve the oldest unsent window;
//! any otherwise idle slot is backfilled with a future full-frame job from that
//! look-ahead. Partial jobs never displace the head window's work.

use std::sync::atomic::{AtomicU64, Ordering};

pub const REALTIME_FPS: f64 = 24.0;
pub const DEFAULT_PRELOAD_SECS: f64 = 2.0;
pub const MIN_PRELOAD_SECS: f64 = 1.0;
pub const MAX_PRELOAD_SECS: f64 = 10.0;

/// Keep the Windows scheduler timer at 1 ms while paced output is active.
/// The pacing loop still spin-waits the final margin, but sleep wakeups become
/// short enough to avoid multi-millisecond cadence jitter on a busy desktop.
pub struct TimerResolution {
    active: bool,
}

impl TimerResolution {
    pub fn new() -> Self {
        #[cfg(windows)]
        {
            let active = unsafe { windows::Win32::Media::timeBeginPeriod(1) == 0 };
            Self { active }
        }
        #[cfg(not(windows))]
        {
            Self { active: false }
        }
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            unsafe {
                windows::Win32::Media::timeEndPeriod(1);
            }
        }
    }
}

/// Raise only the paced writer thread to time-critical for the duration of
/// playback. Its final spin margin is short, while decode, planning and GPU
/// submission keep their normal priorities on the other threads.
pub struct PlaybackPriority {
    active: bool,
}

impl PlaybackPriority {
    pub fn new() -> Self {
        #[cfg(windows)]
        {
            use windows::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
            };
            let active = unsafe {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL).is_ok()
            };
            Self { active }
        }
        #[cfg(not(windows))]
        {
            Self { active: false }
        }
    }
}

impl Drop for PlaybackPriority {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            use windows::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
            };
            unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobLane {
    Foreground,
    FutureFull,
}

/// Number of output frames represented by a preload/look-ahead duration.
pub fn frames_for_window(secs: f64, fps: f64) -> usize {
    (secs * fps).ceil().max(0.0) as usize
}

/// A full-frame job is one that evaluates the model over the complete input
/// frame, regardless of whether it is encoded as one rectangle or several.
pub fn is_full_frame_compute(compute_pixels: u64, width: usize, height: usize) -> bool {
    compute_pixels >= (width as u64).saturating_mul(height as u64)
}

/// Pick the GPU job lane. The head window always keeps first claim on every
/// slot; spare capacity is used only for full-frame work in later windows.
pub fn choose_lane(has_foreground: bool, has_future_full: bool) -> Option<JobLane> {
    if has_foreground {
        Some(JobLane::Foreground)
    } else if has_future_full {
        Some(JobLane::FutureFull)
    } else {
        None
    }
}

/// Producer/consumer inventory shared by the scheduler, writer and report.
#[derive(Debug)]
pub struct LiveBuffer {
    pub target_frames: usize,
    pub preload_secs: f64,
    /// Hard cap on completed frames waiting for the writer. The surplus above
    /// `target_frames` is the burst reserve: fast low-motion windows fill it,
    /// and expensive windows later drain it instead of missing a deadline.
    pub max_frames: usize,
    queued_frames: AtomicU64,
    peak_frames: AtomicU64,
}

impl LiveBuffer {
    pub fn new(target_frames: usize, preload_secs: f64, max_frames: usize) -> Self {
        Self {
            target_frames,
            preload_secs,
            max_frames: max_frames.max(target_frames.max(1)),
            queued_frames: AtomicU64::new(0),
            peak_frames: AtomicU64::new(0),
        }
    }

    pub fn queued_frames(&self) -> usize {
        self.queued_frames.load(Ordering::Acquire) as usize
    }

    pub fn add_queued(&self, frames: usize) {
        let queued = self
            .queued_frames
            .fetch_add(frames as u64, Ordering::AcqRel)
            + frames as u64;
        self.peak_frames.fetch_max(queued, Ordering::AcqRel);
    }

    pub fn peak_frames(&self) -> usize {
        self.peak_frames.load(Ordering::Acquire) as usize
    }

    /// Wait for writer/delivery backpressure to make room. Called by the
    /// producer before publishing a finished window, so hot windows can fill
    /// the reserve but cannot grow the 4K ring without bound and exhaust RAM.
    pub fn wait_for_room(&self, frames: usize, target: usize) -> bool {
        let limit = target.min(self.max_frames);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while self.queued_frames().saturating_add(frames) > limit {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_micros(250));
        }
        true
    }

    pub fn take_queued(&self, frames: usize) {
        let _ = self.queued_frames.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |queued| Some(queued.saturating_sub(frames as u64)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_frames_cover_fractional_seconds() {
        assert_eq!(frames_for_window(1.0, 24.0), 24);
        assert_eq!(frames_for_window(1.5, 24.0), 36);
        assert_eq!(frames_for_window(2.0, 24.0), 48);
        assert_eq!(frames_for_window(3.0, 24.0), 72);
        assert_eq!(frames_for_window(1.0 / 24.0, 24.0), 1);
        assert_eq!(frames_for_window(6.0, 48.0), 288);
        assert_eq!(frames_for_window(8.0, 48.0), 384);
    }

    #[test]
    fn full_frame_jobs_are_detected_by_evaluated_area() {
        assert!(is_full_frame_compute(1920 * 1080, 1920, 1080));
        assert!(is_full_frame_compute(1920 * 1080 + 1, 1920, 1080));
        assert!(!is_full_frame_compute(1920 * 1080 - 1, 1920, 1080));
        assert!(!is_full_frame_compute(0, 1920, 1080));
    }

    #[test]
    fn foreground_always_preempts_future_full_work() {
        assert_eq!(choose_lane(true, true), Some(JobLane::Foreground));
        assert_eq!(choose_lane(true, false), Some(JobLane::Foreground));
        assert_eq!(choose_lane(false, true), Some(JobLane::FutureFull));
        assert_eq!(choose_lane(false, false), None);
    }

    #[test]
    fn live_buffer_tracks_inventory_without_underflow() {
        let b = LiveBuffer::new(48, 2.0, 72);
        b.add_queued(24);
        b.add_queued(24);
        assert_eq!(b.queued_frames(), 48);
        assert_eq!(b.peak_frames(), 48);
        b.add_queued(24);
        assert_eq!(b.peak_frames(), 72);
        b.take_queued(24);
        assert_eq!(b.queued_frames(), 48);
        b.take_queued(24);
        assert_eq!(b.queued_frames(), 24);
        b.take_queued(999);
        assert_eq!(b.queued_frames(), 0);
    }
}
