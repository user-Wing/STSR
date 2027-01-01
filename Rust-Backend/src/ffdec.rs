//! In-process FFmpeg decoder bridge. Loads the bundled FFmpeg runtime DLLs and
//! the small `ffdec_shim.dll` helper so STSR can pull decoded 4:2:0 10-bit
//! frames straight from libavcodec without an OS pipe.

use anyhow::{Result, bail, ensure};
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[repr(C)]
struct ShFrame {
    data: [*const u8; 4],
    linesize: [c_int; 4],
    width: c_int,
    height: c_int,
    fmt: c_int,
    pts: i64,
    best_ts: i64,
}

type OpenFn = unsafe extern "C" fn(*const c_char, f64, c_int, c_int) -> *mut c_void;
type NextFn = unsafe extern "C" fn(*mut c_void, *mut ShFrame) -> c_int;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type ErrFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;

struct Api {
    open: OpenFn,
    next: NextFn,
    close: CloseFn,
    last_error: ErrFn,
    _libs: Vec<Library>,
}
// Function pointers and loaded module handles are safe to share; decoder
// instances themselves are only used by one thread at a time.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Option<Api>> = OnceLock::new();

fn find_dll(dir: &Path, prefix: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with(prefix) && name.ends_with(".dll") {
            return Some(e.path());
        }
    }
    None
}

fn ffmpeg_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("STSR_FFMPEG_DIR").or_else(|| std::env::var_os("FREEUI_FFMPEG_DIR")) {
        candidates.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tools").join("ffmpeg"));
            candidates.push(dir.to_path_buf());
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for p in std::env::split_paths(&path) {
            candidates.push(p);
        }
    }
    candidates.into_iter().find(|dir| {
        dir.join("ffmpeg.exe").is_file()
            && find_dll(dir, "avcodec-").is_some()
            && find_dll(dir, "avformat-").is_some()
            && find_dll(dir, "avutil-").is_some()
    })
}

fn shim_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STSR_FFDEC_SHIM") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    for cand in [
        dir.join("ffdec_shim.dll"),
        dir.join("tools").join("ffdec_shim").join("build").join("ffdec_shim.dll"),
    ] {
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn load_api() -> Option<&'static Api> {
    API.get_or_init(|| {
        let dir = ffmpeg_dir()?;
        let shim = shim_path()?;
        let mut libs = Vec::new();
        // Load dependencies first, by full path, so the loader can resolve
        // the shim's imports by base name.
        for prefix in ["avutil-", "avcodec-", "avformat-"] {
            let path = find_dll(&dir, prefix)?;
            // Resolve FFmpeg's transitive dependencies beside the selected DLL.
            // PATH can contain another build with the same DLL names.
            #[cfg(windows)]
            let lib: Library = {
                use libloading::os::windows::{self, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR};
                let path = std::path::absolute(path).ok()?;
                unsafe {
                    windows::Library::load_with_flags(
                        &path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    )
                }.ok()?.into()
            };
            #[cfg(not(windows))]
            let lib = unsafe { Library::new(&path) }.ok()?;
            libs.push(lib);
        }
        let lib = unsafe { Library::new(&shim) }.ok()?;
        let open: OpenFn = unsafe { *lib.get::<OpenFn>(b"shdec_open\0").ok()? };
        let next: NextFn = unsafe { *lib.get::<NextFn>(b"shdec_next\0").ok()? };
        let close: CloseFn = unsafe { *lib.get::<CloseFn>(b"shdec_close\0").ok()? };
        let last_error: ErrFn = unsafe { *lib.get::<ErrFn>(b"shdec_last_error\0").ok()? };
        libs.push(lib);
        Some(Api {
            open,
            next,
            close,
            last_error,
            _libs: libs,
        })
    })
    .as_ref()
}

pub fn available() -> bool {
    load_api().is_some()
}

/// In-process decode is on by default when the shim and FFmpeg DLLs are
/// present; `STSR_FFDEC=0` (or `cli`) forces the external FFmpeg CLI path.
pub fn wanted() -> bool {
    match std::env::var("STSR_FFDEC") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("cli") || v.eq_ignore_ascii_case("off")),
        Err(_) => true,
    }
}

pub struct FrameMeta {
    pub p010: bool,
}

pub struct LibDecoder {
    handle: *mut c_void,
    api: &'static Api,
}
unsafe impl Send for LibDecoder {}

impl LibDecoder {
    pub fn open(path: &Path, start_sec: f64, hw: bool, threads: i32) -> Result<Self> {
        let api = load_api().ok_or_else(|| anyhow::anyhow!("ffdec shim or FFmpeg DLLs unavailable"))?;
        let p = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| anyhow::anyhow!("input path contains NUL"))?;
        let start = if start_sec > 0.0 { start_sec } else { 0.0 };
        let h = unsafe { (api.open)(p.as_ptr(), start, hw as c_int, threads) };
        if h.is_null() {
            bail!("in-process decoder open failed for {}", path.display());
        }
        Ok(Self {
            handle: h,
            api,
        })
    }

    fn err(&self) -> String {
        unsafe {
            let p = (self.api.last_error)(self.handle);
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    /// Decode the next frame into a tightly packed 4:2:0 buffer:
    /// - software: planar 10-bit low codes, `[Y w*h][U w*h/4][V w*h/4]` u16;
    /// - hardware D3D11VA: P010 semiplanar, `[Y w*h][UV w*h/2]` u16 with codes<<6.
    pub fn next_into(&mut self, dst: &mut [u16]) -> Result<Option<FrameMeta>> {
        let mut fr: ShFrame = unsafe { std::mem::zeroed() };
        let r = unsafe { (self.api.next)(self.handle, &mut fr) };
        if r == 0 {
            return Ok(None);
        }
        if r < 0 {
            bail!("in-process decode failed: {}", self.err());
        }
        let w = fr.width as usize;
        let h = fr.height as usize;
        ensure!(w * h * 3 / 2 == dst.len(), "in-process frame size {w}x{h} does not match buffer");
        let bytes = bytemuck::cast_slice_mut::<u16, u8>(dst);
        let y_bytes = w * h * 2;
        match fr.fmt {
            0 => {
                copy_plane(&mut bytes[..y_bytes], fr.data[0], fr.linesize[0] as usize, w * 2, h)?;
                let u_bytes = w * h / 2;
                copy_plane(&mut bytes[y_bytes..y_bytes + u_bytes], fr.data[1], fr.linesize[1] as usize, w, h / 2)?;
                copy_plane(&mut bytes[y_bytes + u_bytes..], fr.data[2], fr.linesize[2] as usize, w, h / 2)?;
            }
            1 => {
                // P010: Y plane, then one semiplanar interleaved UV plane
                // (row bytes = w*2, rows = h/2, total bytes = w*h).
                copy_plane(&mut bytes[..y_bytes], fr.data[0], fr.linesize[0] as usize, w * 2, h)?;
                copy_plane(&mut bytes[y_bytes..], fr.data[1], fr.linesize[1] as usize, w * 2, h / 2)?;
            }
            other => bail!("unexpected decoded frame format id {other}"),
        }
        Ok(Some(FrameMeta { p010: fr.fmt == 1 }))
    }
}

impl Drop for LibDecoder {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.handle) };
    }
}

fn copy_plane(dst: &mut [u8], src: *const u8, stride: usize, row_bytes: usize, rows: usize) -> Result<()> {
    ensure!(dst.len() >= row_bytes * rows, "plane copy buffer too small");
    ensure!(!src.is_null() && stride >= row_bytes, "invalid plane layout");
    unsafe {
        if stride == row_bytes {
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), row_bytes * rows);
        } else {
            for y in 0..rows {
                std::ptr::copy_nonoverlapping(
                    src.add(y * stride),
                    dst.as_mut_ptr().add(y * row_bytes),
                    row_bytes,
                );
            }
        }
    }
    Ok(())
}
