use crate::{Args, video::Source};
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::{CString, c_char, c_void},
    os::windows::io::{AsRawHandle, OwnedHandle},
    path::Path,
};
use windows::{
    Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource},
    core::Interface,
};

type Ptr = *mut c_void;
type Open = unsafe extern "C" fn(Ptr, *const Ptr, u32, u32, u32, u32, u32, u32) -> Ptr;
type OpenVulkan =
    unsafe extern "C" fn(*const u8, *const Ptr, *const u64, u32, u32, u32, u32, u32, u32) -> Ptr;
type OpenEx = unsafe extern "C" fn(
    Ptr,
    *const Ptr,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const *const c_char,
) -> Ptr;
type OpenVulkanEx = unsafe extern "C" fn(
    *const u8,
    *const Ptr,
    *const u64,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const *const c_char,
) -> Ptr;
type SendFrame = unsafe extern "C" fn(Ptr, i32) -> i32;
type Close = unsafe extern "C" fn(Ptr);

pub struct Encoder {
    _library: Library,
    instance: Ptr,
    send: SendFrame,
    close: Close,
}

// The bridge reads these pointers synchronously during initialization.
fn options(opt: &Args) -> Result<Vec<CString>> {
    opt.nvenc_codec
        .iter()
        .chain(&opt.nvenc_option)
        .map(|v| CString::new(v.as_bytes()).context("Invalid NUL in NVENC option"))
        .collect()
}

impl Encoder {
    pub fn open(
        path: &Path,
        device: &ID3D12Device,
        buffers: &[ID3D12Resource],
        source: &Source,
        opt: &Args,
    ) -> Result<Self> {
        let slots = [buffers[0].as_raw(), buffers[1].as_raw()];
        let config = options(opt)?;
        let mut argv: Vec<_> = config.iter().map(|s| s.as_ptr()).collect();
        argv.push(std::ptr::null());
        Self::load(path, |dll| unsafe {
            if config.is_empty() {
                let open = dll.get::<Open>(b"open_encoder")?;
                return Ok(open(
                    device.as_raw(),
                    slots.as_ptr(),
                    source.w as u32 * 2,
                    source.h as u32 * 2,
                    source.fps[0],
                    source.fps[1],
                    opt.nvenc_preset.into(),
                    opt.nvenc_cq.into(),
                ));
            }
            let open = dll
                .get::<OpenEx>(b"open_encoder_ex")
                .context("Update tools/linalg/encode.dll for configurable NVENC")?;
            Ok(open(
                device.as_raw(),
                slots.as_ptr(),
                source.w as u32 * 2,
                source.h as u32 * 2,
                source.fps[0],
                source.fps[1],
                opt.nvenc_preset.into(),
                opt.nvenc_cq.into(),
                argv.as_ptr(),
            ))
        })
    }

    pub fn open_vulkan(
        path: &Path,
        luid: [u8; 8],
        handles: [OwnedHandle; 2],
        sizes: [u64; 2],
        size: [u32; 2],
        source: &Source,
        opt: &Args,
    ) -> Result<Self> {
        let slots = handles.each_ref().map(AsRawHandle::as_raw_handle);
        let config = options(opt)?;
        let mut argv: Vec<_> = config.iter().map(|s| s.as_ptr()).collect();
        argv.push(std::ptr::null());
        Self::load(path, |dll| unsafe {
            if config.is_empty() {
                let open = dll.get::<OpenVulkan>(b"open_vulkan_encoder")?;
                return Ok(open(
                    luid.as_ptr(),
                    slots.as_ptr(),
                    sizes.as_ptr(),
                    size[0],
                    size[1],
                    source.fps[0],
                    source.fps[1],
                    opt.nvenc_preset.into(),
                    opt.nvenc_cq.into(),
                ));
            }
            let open = dll
                .get::<OpenVulkanEx>(b"open_vulkan_encoder_ex")
                .context("Update tools/linalg/encode.dll for configurable NVENC")?;
            Ok(open(
                luid.as_ptr(),
                slots.as_ptr(),
                sizes.as_ptr(),
                size[0],
                size[1],
                source.fps[0],
                source.fps[1],
                opt.nvenc_preset.into(),
                opt.nvenc_cq.into(),
                argv.as_ptr(),
            ))
        })
    }

    fn load(path: &Path, init: impl FnOnce(&Library) -> Result<Ptr>) -> Result<Self> {
        unsafe {
            let lib = Library::new(path.join("encode.dll")).context(
                "Need linalg/encode.dll, FFmpeg avformat-63/avcodec-63/avutil-61 and NVIDIA driver",
            )?;
            let send = *lib.get::<SendFrame>(b"send_frame")?;
            let close = *lib.get::<Close>(b"close_encoder")?;
            let instance = init(&lib)?;
            ensure!(
                !instance.is_null(),
                "Cannot initialize NVENC, see FFmpeg log"
            );
            Ok(Self {
                _library: lib,
                instance,
                send,
                close,
            })
        }
    }
    pub fn send(&mut self, slot: i32) -> Result<()> {
        ensure!(
            unsafe { (self.send)(self.instance, slot) } == 0,
            "NVENC output failed"
        );
        Ok(())
    }
}
impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { (self.close)(self.instance) }
    }
}
