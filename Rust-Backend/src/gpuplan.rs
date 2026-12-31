//! GPU compute planner for STSR's causal motion/block analysis.
//!
//! The CPU planner used to touch every pixel of every block (zero-motion MSE,
//! quarter-res motion search, full-res refinement, DC/gain sums) on all
//! decoded luma frames. This module uploads only the Y plane of each decoded
//! frame to a D3D11 compute device and evaluates all block statistics there.
//! The CPU receives a small per-block stats table (60 bytes per 64x64 block)
//! and keeps only the cheap decision/quadtree/tile-building logic.

use anyhow::{Context, Result, ensure};
use windows::{
    Win32::Graphics::{
        Direct3D::*,
        Direct3D11::*,
        Dxgi::Common::*,
    },
    core::{Interface, PCSTR, s},
};

const SHADER: &str = include_str!("gpuplan.hlsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOut {
    pub mse0: u32,
    pub mse_motion: u32,
    pub dx: i32,
    pub dy: i32,
    pub flags: u32,
    pub z_bma: i32,
    pub z_sx: u32,
    pub z_sy: u32,
    pub z_sxx: u32,
    pub z_sxy: u32,
    pub m_bma: i32,
    pub m_sx: u32,
    pub m_sy: u32,
    pub m_sxx: u32,
    pub m_sxy: u32,
}
const _: () = assert!(std::mem::size_of::<BlockOut>() == 60);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CutOut {
    pub hist: [u32; 32],
    pub mad4: u32,
    pub bright_sum: u32,
    pub bright_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    w: u32,
    h: u32,
    cw: u32,
    ch: u32,
    block: u32,
    radius: i32,
    frames: u32,
    carry: u32,
    p010: u32,
    do_mse: u32,
    nx: u32,
    ny: u32,
    slices: u32,
    search_mse_factor: f32,
    pad1: u32,
    pad2: u32,
}

pub fn pair_index(a: usize, b: usize, slices: usize) -> usize {
    debug_assert!(a < b && b < slices);
    a * (slices - 1) - a * a.saturating_sub(1) / 2 + (b - a - 1)
}

pub struct GpuAnalysis {
    pub blocks: Vec<BlockOut>,
    pub cuts: Vec<CutOut>,
    pub pair_mad8: Vec<u32>,
    pub pair_mse: Vec<u64>,
    pub slices: usize,
}

impl GpuAnalysis {
    pub fn pair_mad8(&self, a: usize, b: usize) -> u32 {
        self.pair_mad8[pair_index(a, b, self.slices)]
    }
    pub fn pair_mse(&self, a: usize, b: usize) -> u64 {
        self.pair_mse[pair_index(a, b, self.slices)]
    }
}

pub struct GpuPlanner {
    _device: ID3D11Device,
    ctx: ID3D11DeviceContext,
    cs_blocks: ID3D11ComputeShader,
    cs_coarse: ID3D11ComputeShader,
    cs_cuts: ID3D11ComputeShader,
    cs_pairs: ID3D11ComputeShader,
    luma: ID3D11Texture2D,
    luma_srv: ID3D11ShaderResourceView,
    _coarse_buf: ID3D11Buffer,
    coarse_srv: ID3D11ShaderResourceView,
    coarse_uav: ID3D11UnorderedAccessView,
    cb: ID3D11Buffer,
    max_slices: usize,
    max_frames: usize,
    max_pairs: usize,

    blocks_buf: ID3D11Buffer,
    blocks_uav: ID3D11UnorderedAccessView,
    blocks_stage: ID3D11Buffer,
    blocks_cap: usize,

    cuts_buf: ID3D11Buffer,
    cuts_uav: ID3D11UnorderedAccessView,
    cuts_stage: ID3D11Buffer,
    cuts_cap: usize,

    pairs_buf: ID3D11Buffer,
    pairs_srv: ID3D11ShaderResourceView,
    pair_mad_buf: ID3D11Buffer,
    pair_mad_uav: ID3D11UnorderedAccessView,
    pair_mad_stage: ID3D11Buffer,
    pair_mse_buf: ID3D11Buffer,
    pair_mse_uav: ID3D11UnorderedAccessView,
    pair_mse_stage: ID3D11Buffer,

    pub w: usize,
    pub h: usize,
    pub block: usize,
    radius: i32,
    search_mse_factor: f32,
    nx: usize,
    ny: usize,
}

fn buffer_desc(bytes: usize, bind: u32, misc: u32, cpu_read: bool, stride: u32) -> D3D11_BUFFER_DESC {
    D3D11_BUFFER_DESC {
        ByteWidth: bytes as u32,
        Usage: if cpu_read { D3D11_USAGE_STAGING } else { D3D11_USAGE_DEFAULT },
        BindFlags: bind,
        CPUAccessFlags: if cpu_read { D3D11_CPU_ACCESS_READ.0 as u32 } else { 0 },
        MiscFlags: misc,
        StructureByteStride: stride,
    }
}

fn structured_uav(device: &ID3D11Device, buf: &ID3D11Buffer, count: usize) -> Result<ID3D11UnorderedAccessView> {
    let mut desc = D3D11_UNORDERED_ACCESS_VIEW_DESC::default();
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    desc.Anonymous.Buffer = D3D11_BUFFER_UAV {
        FirstElement: 0,
        NumElements: count as u32,
        Flags: 0,
    };
    let mut uav = None;
    unsafe { device.CreateUnorderedAccessView(buf, Some(&desc), Some(&mut uav))?; }
    uav.context("CreateUnorderedAccessView")
}

fn structured_srv(device: &ID3D11Device, buf: &ID3D11Buffer, count: usize) -> Result<ID3D11ShaderResourceView> {
    let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.ViewDimension = D3D_SRV_DIMENSION_BUFFER;
    desc.Anonymous.Buffer = D3D11_BUFFER_SRV {
        Anonymous1: D3D11_BUFFER_SRV_0 { FirstElement: 0 },
        Anonymous2: D3D11_BUFFER_SRV_1 { NumElements: count as u32 },
    };
    let mut srv = None;
    unsafe { device.CreateShaderResourceView(buf, Some(&desc), Some(&mut srv))?; }
    srv.context("CreateShaderResourceView")
}

fn readback_vec<T: Copy + Default>(
    ctx: &ID3D11DeviceContext,
    stage: &ID3D11Buffer,
    count: usize,
) -> Result<Vec<T>> {
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    unsafe {
        ctx.Map(stage, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let mut out = vec![T::default(); count];
        if count > 0 {
            std::ptr::copy_nonoverlapping(
                mapped.pData as *const T,
                out.as_mut_ptr(),
                count,
            );
        }
        ctx.Unmap(stage, 0);
        Ok(out)
    }
}

impl GpuPlanner {
    pub fn new(
        w: usize,
        h: usize,
        block: usize,
        max_frames: usize,
        radius: u32,
        _p010: bool,
    ) -> Result<Self> {
        ensure!(block <= 64 && block % 16 == 0, "GPU planner supports block <= 64");
        let nx = w.div_ceil(block);
        let ny = h.div_ceil(block);
        let nblocks = nx * ny;
        let max_slices = max_frames + 1;
        let max_pairs = max_slices * (max_slices - 1) / 2;
        let (mut d, mut c) = (None, None);
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                Default::default(),
                Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&mut d),
                None,
                Some(&mut c),
            )?;
        }
        let device: ID3D11Device = d.context("D3D11 device (planner)")?;
        let ctx: ID3D11DeviceContext = c.context("D3D11 context (planner)")?;
        if std::env::var_os("STSR_GPU_PLAN_TRACE").is_some()
            && let Ok(dxgi) = device.cast::<windows::Win32::Graphics::Dxgi::IDXGIDevice>()
            && let Ok(adapter) = unsafe { dxgi.GetAdapter() }
            && let Ok(desc) = unsafe { adapter.GetDesc() }
        {
            let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            eprintln!(
                "STSR GPU planner adapter: {} (vendor {:04x}, device {:04x})",
                String::from_utf16_lossy(&desc.Description[..end]),
                desc.VendorId,
                desc.DeviceId
            );
        }
        let shader = |entry: PCSTR| -> Result<ID3D11ComputeShader> {
            let bytes = crate::hlsl::compile_entry(SHADER, s!("cs_5_0"), entry)?;
            let mut sh = None;
            unsafe { device.CreateComputeShader(&bytes, None, Some(&mut sh))?; }
            sh.context("CreateComputeShader")
        };
        let cs_blocks = shader(s!("blocks_main"))?;
        let cs_coarse = shader(s!("coarse_main"))?;
        let cs_cuts = shader(s!("cuts_main"))?;
        let cs_pairs = shader(s!("pairs_main"))?;

        // Luma array texture: one R16_UINT slice per frame (plus optional prev).
        let tex_desc = D3D11_TEXTURE2D_DESC {
            Width: w as u32,
            Height: h as u32,
            MipLevels: 1,
            ArraySize: max_slices as u32,
            Format: DXGI_FORMAT_R16_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut luma = None;
        unsafe { device.CreateTexture2D(&tex_desc, None, Some(&mut luma))?; }
        let luma: ID3D11Texture2D = luma.context("CreateTexture2D (luma array)")?;
        let mut srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
        srv_desc.Format = DXGI_FORMAT_R16_UINT;
        srv_desc.ViewDimension = D3D_SRV_DIMENSION_TEXTURE2DARRAY;
        srv_desc.Anonymous.Texture2DArray = D3D11_TEX2D_ARRAY_SRV {
            MostDetailedMip: 0,
            MipLevels: 1,
            FirstArraySlice: 0,
            ArraySize: max_slices as u32,
        };
        let mut luma_srv = None;
        unsafe { device.CreateShaderResourceView(&luma, Some(&srv_desc), Some(&mut luma_srv))?; }
        let luma_srv = luma_srv.context("CreateShaderResourceView (luma array)")?;
        let coarse_elems = max_slices * (w / 4) * (h / 4);
        let (coarse_buf, coarse_srv, coarse_uav) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        coarse_elems * 4,
                        (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS).0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        4,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (coarse luma)")?;
            let srv = structured_srv(&device, &b, coarse_elems)?;
            let uav = structured_uav(&device, &b, coarse_elems)?;
            (b, srv, uav)
        };

        let cb_desc = D3D11_BUFFER_DESC {
            ByteWidth: std::mem::size_of::<Constants>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        let mut cb = None;
        unsafe { device.CreateBuffer(&cb_desc, None, Some(&mut cb))?; }
        let cb = cb.context("CreateBuffer (planner cbuffer)")?;

        let blocks_cap = max_frames * nblocks;
        let blocks_bytes = blocks_cap * std::mem::size_of::<BlockOut>();
        let (blocks_buf, blocks_stage, blocks_uav) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        blocks_bytes,
                        D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        std::mem::size_of::<BlockOut>() as u32,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (blocks)")?;
            let mut s = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        blocks_bytes,
                        0,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        true,
                        std::mem::size_of::<BlockOut>() as u32,
                    ),
                    None,
                    Some(&mut s),
                )?;
            }
            let s: ID3D11Buffer = s.context("CreateBuffer (blocks staging)")?;
            let uav = structured_uav(&device, &b, blocks_cap)?;
            (b, s, uav)
        };

        let cuts_cap = max_slices;
        let cuts_bytes = cuts_cap * std::mem::size_of::<CutOut>();
        let (cuts_buf, cuts_stage, cuts_uav) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        cuts_bytes,
                        D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        std::mem::size_of::<CutOut>() as u32,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (cuts)")?;
            let mut s = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        cuts_bytes,
                        0,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        true,
                        std::mem::size_of::<CutOut>() as u32,
                    ),
                    None,
                    Some(&mut s),
                )?;
            }
            let s = s.context("CreateBuffer (cuts staging)")?;
            let uav = structured_uav(&device, &b, cuts_cap)?;
            (b, s, uav)
        };

        let pairs_bytes = max_pairs.max(1) * 8;
        let (pairs_buf, pairs_srv) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        pairs_bytes,
                        D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        8,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (pairs)")?;
            let srv = structured_srv(&device, &b, max_pairs.max(1))?;
            (b, srv)
        };
        let pair_mad_bytes = max_pairs.max(1) * 4;
        let (pair_mad_buf, pair_mad_stage, pair_mad_uav) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        pair_mad_bytes,
                        D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        4,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (pair mad)")?;
            let mut s = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        pair_mad_bytes,
                        0,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        true,
                        4,
                    ),
                    None,
                    Some(&mut s),
                )?;
            }
            let s = s.context("CreateBuffer (pair mad staging)")?;
            let uav = structured_uav(&device, &b, max_pairs.max(1))?;
            (b, s, uav)
        };
        let pair_mse_bytes = max_pairs.max(1) * 8;
        let (pair_mse_buf, pair_mse_stage, pair_mse_uav) = {
            let mut b = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        pair_mse_bytes,
                        D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        false,
                        8,
                    ),
                    None,
                    Some(&mut b),
                )?;
            }
            let b: ID3D11Buffer = b.context("CreateBuffer (pair mse)")?;
            let mut s = None;
            unsafe {
                device.CreateBuffer(
                    &buffer_desc(
                        pair_mse_bytes,
                        0,
                        D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                        true,
                        8,
                    ),
                    None,
                    Some(&mut s),
                )?;
            }
            let s = s.context("CreateBuffer (pair mse staging)")?;
            let uav = structured_uav(&device, &b, max_pairs.max(1))?;
            (b, s, uav)
        };

        // Conservative motion-search gate: search when block MSE is above
        // this value (i.e. input PSNR is near or below STSR_SEARCH_CEILING).
        let ceiling = std::env::var("STSR_SEARCH_CEILING")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(36.0) as f64;
        let search_mse_factor =
            (((1023.0f64 * 1023.0) / 10f64.powf(ceiling / 10.0)) * 0.98) as f32;
        Ok(Self {
            _device: device,
            ctx,
            cs_blocks,
            cs_coarse,
            cs_cuts,
            cs_pairs,
            luma,
            luma_srv,
            _coarse_buf: coarse_buf,
            coarse_srv,
            coarse_uav,
            cb,
            max_slices,
            max_frames,
            max_pairs,
            blocks_buf,
            blocks_uav,
            blocks_stage,
            blocks_cap,
            cuts_buf,
            cuts_uav,
            cuts_stage,
            cuts_cap,
            pairs_buf,
            pairs_srv,
            pair_mad_buf,
            pair_mad_uav,
            pair_mad_stage,
            pair_mse_buf,
            pair_mse_uav,
            pair_mse_stage,
            w,
            h,
            block,
            radius: radius as i32,
            search_mse_factor,
            nx,
            ny,
        })
    }

    pub fn analyze(
        &self,
        frames: &[Vec<u16>],
        prev_y: Option<&[u16]>,
        p010: bool,
        do_mse: bool,
    ) -> Result<GpuAnalysis> {
        let frames_n = frames.len();
        ensure!(frames_n > 0 && frames_n <= self.max_frames, "GPU planner frame count out of range");
        let carry = prev_y.is_some();
        let slices = frames_n + usize::from(carry);
        ensure!(slices <= self.max_slices, "GPU planner slice count out of range");
        let pixels = self.w * self.h;
        let trace = std::env::var_os("STSR_GPU_PLAN_TRACE").is_some();
        let trace_start = std::time::Instant::now();
        for f in frames {
            ensure!(f.len() >= pixels, "GPU planner frame is shorter than its Y plane");
        }
        if let Some(p) = prev_y {
            ensure!(p.len() >= pixels, "GPU planner prev Y plane too short");
        }
        // Upload Y planes. Layout: with carry, slice 0 = previous frame and
        // frame i lives at slice i+1; without carry, frame i lives at slice i.
        unsafe {
            if let Some(p) = prev_y {
                self.ctx.UpdateSubresource(
                    &self.luma,
                    0,
                    None,
                    p.as_ptr().cast(),
                    (self.w * 2) as u32,
                    0,
                );
            }
            for (i, f) in frames.iter().enumerate() {
                let slice = (i + usize::from(carry)) as u32;
                self.ctx.UpdateSubresource(
                    &self.luma,
                    slice,
                    None,
                    f.as_ptr().cast(),
                    (self.w * 2) as u32,
                    0,
                );
            }
        }
        // Pair list covers all a < b among the uploaded slices.
        let mut pairs: Vec<[u32; 2]> = Vec::with_capacity(self.max_pairs);
        for a in 0..slices {
            for b in a + 1..slices {
                pairs.push([a as u32, b as u32]);
            }
        }
        let pair_count = pairs.len();
        debug_assert!(pair_count <= self.max_pairs);
        {
            let mut bytes = vec![0u8; self.max_pairs.max(1) * 8];
            for (i, p) in pairs.iter().enumerate() {
                bytes[i * 8..i * 8 + 4].copy_from_slice(&p[0].to_le_bytes());
                bytes[i * 8 + 4..i * 8 + 8].copy_from_slice(&p[1].to_le_bytes());
            }
            unsafe {
                self.ctx.UpdateSubresource(
                    &self.pairs_buf,
                    0,
                    None,
                    bytes.as_ptr().cast(),
                    0,
                    0,
                );
            }
        }
        let t_upload = trace_start.elapsed();
        let cw = self.w / 4;
        let ch = self.h / 4;
        let constants = Constants {
            w: self.w as u32,
            h: self.h as u32,
            cw: cw as u32,
            ch: ch as u32,
            block: self.block as u32,
            radius: self.radius,
            frames: frames_n as u32,
            carry: u32::from(carry),
            p010: u32::from(p010),
            do_mse: u32::from(do_mse),
            nx: self.nx as u32,
            ny: self.ny as u32,
            slices: slices as u32,
            search_mse_factor: self.search_mse_factor,
            ..Default::default()
        };
        unsafe {
            self.ctx.UpdateSubresource(
                &self.cb,
                0,
                None,
                (&constants as *const Constants).cast(),
                0,
                0,
            );
        }
        let cb_ref = Some(self.cb.clone());
        let luma_ref = Some(self.luma_srv.clone());
        let pairs_ref = Some(self.pairs_srv.clone());
        let coarse_ref = Some(self.coarse_srv.clone());
        let srv_none: Option<ID3D11ShaderResourceView> = None;

        let t_before_submit = std::time::Instant::now();
        unsafe {
            // K0: quarter-resolution expanded luma for the motion search.
            self.ctx.CSSetShader(&self.cs_coarse, None);
            self.ctx.CSSetConstantBuffers(0, Some(std::slice::from_ref(&cb_ref)));
            self.ctx.CSSetShaderResources(0, Some(&[luma_ref.clone()]));
            let coarse_uav_ref = [Some(self.coarse_uav.clone())];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(coarse_uav_ref.as_ptr()), None);
            let coarse_total = slices * cw * ch;
            self.ctx.Dispatch(((coarse_total + 255) / 256) as u32, 1, 1);
            let none_uavs = [None::<ID3D11UnorderedAccessView>, None::<ID3D11UnorderedAccessView>];
            self.ctx.CSSetUnorderedAccessViews(0, 2, Some(none_uavs.as_ptr()), None);

            // K1: block statistics.
            self.ctx.CSSetShader(&self.cs_blocks, None);
            self.ctx.CSSetConstantBuffers(0, Some(std::slice::from_ref(&cb_ref)));
            self.ctx.CSSetShaderResources(
                0,
                Some(&[luma_ref.clone(), srv_none.clone(), coarse_ref.clone()]),
            );
            let blocks_uav_ref = [Some(self.blocks_uav.clone())];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(blocks_uav_ref.as_ptr()), None);
            let block_total = frames_n * self.nx * self.ny;
            self.ctx.Dispatch(((block_total + 7) / 8) as u32, 1, 1);

            // K2: per-slice histogram / mad4 / brightness sample sum.
            self.ctx.CSSetShader(&self.cs_cuts, None);
            self.ctx.CSSetShaderResources(0, Some(&[luma_ref.clone()]));
            let cuts_uav_ref = [Some(self.cuts_uav.clone())];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(cuts_uav_ref.as_ptr()), None);
            self.ctx.Dispatch(slices as u32, 1, 1);

            // K3: pairwise mad8 (+ optional full-frame MSE).
            self.ctx.CSSetShader(&self.cs_pairs, None);
            self.ctx.CSSetShaderResources(0, Some(&[luma_ref, pairs_ref]));
            let pair_uavs = [
                Some(self.pair_mad_uav.clone()),
                Some(self.pair_mse_uav.clone()),
            ];
            self.ctx.CSSetUnorderedAccessViews(0, 2, Some(pair_uavs.as_ptr()), None);
            self.ctx.Dispatch(pair_count.max(1) as u32, 1, 1);

            // Unbind UAVs, copy results to staging, then map.
            self.ctx.CopyResource(&self.blocks_stage, &self.blocks_buf);
            self.ctx.CopyResource(&self.cuts_stage, &self.cuts_buf);
            self.ctx.CopyResource(&self.pair_mad_stage, &self.pair_mad_buf);
            if do_mse {
                self.ctx.CopyResource(&self.pair_mse_stage, &self.pair_mse_buf);
            }
        }
        let t_submitted = std::time::Instant::now();
        let blocks_count = frames_n * self.nx * self.ny;
        let blocks: Vec<BlockOut> = readback_vec(&self.ctx, &self.blocks_stage, blocks_count)?;
        let t_blocks_map = std::time::Instant::now();
        let cuts: Vec<CutOut> = readback_vec(&self.ctx, &self.cuts_stage, slices)?;
        let pair_mad8: Vec<u32> = readback_vec(&self.ctx, &self.pair_mad_stage, pair_count)?;
        let pair_mse_raw: Vec<[u32; 2]> = if do_mse {
            readback_vec(&self.ctx, &self.pair_mse_stage, pair_count)?
        } else {
            vec![[0, 0]; pair_count]
        };
        let pair_mse: Vec<u64> = pair_mse_raw
            .into_iter()
            .map(|v| (v[0] as u64) | ((v[1] as u64) << 32))
            .collect();
        let _ = (&self.blocks_cap, &self.cuts_cap);
        if trace {
            let end = std::time::Instant::now();
            eprintln!(
                "STSR GPU planner analyze frames={} slices={}: upload={:.4}s submit={:.4}s wait_blocks={:.4}s read_rest={:.4}s total={:.4}s",
                frames_n,
                slices,
                t_upload.as_secs_f64(),
                t_submitted.duration_since(t_before_submit).as_secs_f64(),
                t_blocks_map.duration_since(t_before_submit).as_secs_f64(),
                end.duration_since(t_blocks_map).as_secs_f64(),
                end.duration_since(trace_start).as_secs_f64(),
            );
        }
        Ok(GpuAnalysis {
            blocks,
            cuts,
            pair_mad8,
            pair_mse,
            slices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(v: u16) -> u32 {
        (((v as i32 - 64) * 1023 + 438) / 876).clamp(0, 1023) as u32
    }

    fn frame_with_motion(w: usize, h: usize, shift_x: i32, shift_y: i32, seed: u32) -> Vec<u16> {
        let mut f = vec![0u16; w * h * 3 / 2];
        for y in 0..h {
            for x in 0..w {
                let sx = (x as i32 - shift_x).rem_euclid(w as i32) as usize;
                let sy = (y as i32 - shift_y).rem_euclid(h as i32) as usize;
                let v = ((sx * 37 + sy * 91 + ((sx * sx + sy * 17) % 53) + seed as usize * 19) % 900) + 40;
                f[y * w + x] = v as u16;
            }
        }
        f
    }

    fn cpu_block(
        cur: &[u16],
        prev: &[u16],
        w: usize,
        h: usize,
        block: usize,
        bx: usize,
        by: usize,
        radius: i32,
    ) -> BlockOut {
        let x0 = bx * block;
        let y0 = by * block;
        let x1 = (x0 + block).min(w);
        let y1 = (y0 + block).min(h);
        let mut o = BlockOut::default();
        let mut z = (0i64, 0i64, 0i64, 0i64, 0i64);
        for y in y0..y1 {
            for x in x0..x1 {
                let a = cur[y * w + x] as i64;
                let b = prev[y * w + x] as i64;
                let d = a - b;
                o.mse0 = o.mse0.wrapping_add((d * d) as u32);
                z.0 += d;
                z.1 += b;
                z.2 += a;
                z.3 += b * b;
                z.4 += b * a;
            }
        }
        o.z_bma = z.0 as i32;
        o.z_sx = z.1 as u32;
        o.z_sy = z.2 as u32;
        o.z_sxx = z.3 as u32;
        o.z_sxy = z.4 as u32;
        if radius > 0 {
            let (cw, ch) = (w / 4, h / 4);
            let (qx0, qy0, qx1, qy1): (i32, i32, i32, i32) = (
                (x0 / 4) as i32,
                (y0 / 4) as i32,
                ((x1 / 4).min(cw)) as i32,
                ((y1 / 4).min(ch)) as i32,
            );
            if qx1 > qx0 && qy1 > qy0 {
                let sr = radius / 4 + 1;
                let mut best = (0i32, 0i32, u32::MAX);
                for dy in -sr..=sr {
                    for dx in -sr..=sr {
                        if (dx * 4).abs() > radius || (dy * 4).abs() > radius {
                            continue;
                        }
                        if qx0 + dx < 0
                            || qx1 - 1 + dx >= cw as i32
                            || qy0 + dy < 0
                            || qy1 - 1 + dy >= ch as i32
                        {
                            continue;
                        }
                        let mut sad = 0u32;
                        for y in qy0..qy1 {
                            for x in qx0..qx1 {
                                let a = cur[(y * 4) as usize * w + (x * 4) as usize] as i32;
                                let b = prev[((y as i32 + dy) * 4) as usize * w + ((x as i32 + dx) * 4) as usize] as i32;
                                sad += (a - b).unsigned_abs();
                            }
                        }
                        if sad < best.2 {
                            best = (dx * 4, dy * 4, sad);
                        }
                    }
                }
                if best.2 != u32::MAX {
                    let step = ((x1 - x0).max(y1 - y0) / 16).max(1);
                    let mut bf = (best.0, best.1, u32::MAX);
                    for dy in (best.1 - 3)..=(best.1 + 3) {
                        for dx in (best.0 - 3)..=(best.0 + 3) {
                            if dx.abs() > radius || dy.abs() > radius {
                                continue;
                            }
                            let sx0 = x0 as i32 + dx;
                            let sy0 = y0 as i32 + dy;
                            if sx0 < 0
                                || sy0 < 0
                                || sx0 as usize + (x1 - x0) > w
                                || sy0 as usize + (y1 - y0) > h
                            {
                                continue;
                            }
                            let mut sad = 0u32;
                            for y in (y0..y1).step_by(step) {
                                for x in (x0..x1).step_by(step) {
                                    let a = cur[y * w + x] as i32;
                                    let b = prev[(sy0 as usize + (y - y0)) * w + sx0 as usize + (x - x0)] as i32;
                                    sad += (a - b).unsigned_abs();
                                }
                            }
                            if sad < bf.2 {
                                bf = (dx, dy, sad);
                            }
                        }
                    }
                    if bf.2 != u32::MAX {
                        o.dx = bf.0;
                        o.dy = bf.1;
                        o.flags = 1;
                        let mut m = (0i64, 0i64, 0i64, 0i64, 0i64);
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let a = cur[y * w + x] as i64;
                                let b = prev[(y as i32 + bf.1) as usize * w + (x as i32 + bf.0) as usize] as i64;
                                let d = a - b;
                                o.mse_motion = o.mse_motion.wrapping_add((d * d) as u32);
                                m.0 += d;
                                m.1 += b;
                                m.2 += a;
                                m.3 += b * b;
                                m.4 += b * a;
                            }
                        }
                        o.m_bma = m.0 as i32;
                        o.m_sx = m.1 as u32;
                        o.m_sy = m.2 as u32;
                        o.m_sxx = m.3 as u32;
                        o.m_sxy = m.4 as u32;
                    }
                }
            }
        }
        o
    }

    #[test]
    fn gpu_planner_matches_cpu_reference() {
        let (w, h, block, radius) = (192usize, 128usize, 64usize, 12u32);
        let frames = vec![
            frame_with_motion(w, h, 0, 0, 1),
            frame_with_motion(w, h, 3, -2, 1),
            frame_with_motion(w, h, 2, 1, 2),
        ];
        let planner = GpuPlanner::new(w, h, block, 4, radius, false).expect("planner");
        let analysis = planner.analyze(&frames, None, false, true).expect("analyze");
        let nx = w.div_ceil(block);
        let ny = h.div_ceil(block);
        let expanded: Vec<Vec<u16>> = frames
            .iter()
            .map(|f| f[..w * h].iter().map(|&v| expand(v) as u16).collect())
            .collect();
        for t in 0..frames.len() {
            let frame_slice = t;
            for by in 0..ny {
                for bx in 0..nx {
                    let idx = frame_slice * nx * ny + by * nx + bx;
                    let got = analysis.blocks[idx];
                    if t == 0 {
                        assert_eq!(got, BlockOut::default(), "frame 0 without carry must be zero");
                        continue;
                    }
                    let want = cpu_block(
                        &expanded[t],
                        &expanded[t - 1],
                        w,
                        h,
                        block,
                        bx,
                        by,
                        radius as i32,
                    );
                    assert_eq!(got, want, "block t={t} bx={bx} by={by}");
                }
            }
        }
        // Cut statistics on expanded luma.
        let (cols, rows) = ((w + 3) / 4, (h + 3) / 4);
        for (t, f) in expanded.iter().enumerate() {
            let mut hist = [0u32; 32];
            for y in (0..h).step_by(4) {
                for x in (0..w).step_by(4) {
                    hist[(f[y * w + x] >> 5) as usize] += 1;
                }
            }
            let mut mad = 0u32;
            if t > 0 {
                let p = &expanded[t - 1];
                for y in (0..h).step_by(4) {
                    for x in (0..w).step_by(4) {
                        mad += f[y * w + x].abs_diff(p[y * w + x]) as u32;
                    }
                }
            }
            let cut = analysis.cuts[t];
            assert_eq!(cut.hist, hist, "hist t={t}");
            assert_eq!(cut.mad4, mad, "mad4 t={t}");
            let bstep = (w * h / 16384).max(1);
            let mut bsum = 0u32;
            let mut n = 0u32;
            for i in (0..w * h).step_by(bstep) {
                bsum += f[i] as u32;
                n += 1;
            }
            assert_eq!(cut.bright_sum, bsum, "bright sum t={t}");
            assert_eq!(cut.bright_count, n, "bright count t={t}");
            let _ = (cols, rows);
        }
        // Pairwise mad8 and MSE.
        let (cols8, rows8) = ((w + 7) / 8, (h + 7) / 8);
        for a in 0..expanded.len() {
            for b in a + 1..expanded.len() {
                let mut mad = 0u32;
                for y in (0..h).step_by(8) {
                    for x in (0..w).step_by(8) {
                        mad += expanded[a][y * w + x].abs_diff(expanded[b][y * w + x]) as u32;
                    }
                }
                assert_eq!(analysis.pair_mad8(a, b), mad, "pair mad8 {a},{b}");
                let mut mse = 0u64;
                for i in 0..w * h {
                    let d = expanded[a][i].abs_diff(expanded[b][i]) as u64;
                    mse += d * d;
                }
                assert_eq!(analysis.pair_mse(a, b), mse, "pair mse {a},{b}");
                let _ = (cols8, rows8);
            }
        }
        // With a carried previous frame, frame 0 is compared against prev.
        let prev = frame_with_motion(w, h, 1, 0, 3);
        let carry_analysis = planner.analyze(&frames[..2], Some(&prev[..w * h]), false, false).expect("analyze carry");
        let exp_prev: Vec<u16> = prev[..w * h].iter().map(|&v| expand(v) as u16).collect();
        for by in 0..ny {
            for bx in 0..nx {
                let got = carry_analysis.blocks[by * nx + bx];
                let want = cpu_block(&expanded[0], &exp_prev, w, h, block, bx, by, radius as i32);
                assert_eq!(got, want, "carry block bx={bx} by={by}");
            }
        }
        // P010 input (codes in high bits) must produce identical stats.
        let p010_frames: Vec<Vec<u16>> = frames
            .iter()
            .map(|f| {
                let mut g = f.clone();
                for v in &mut g[..w * h] {
                    *v <<= 6;
                }
                g
            })
            .collect();
        let p010_analysis = planner
            .analyze(&p010_frames, None, true, true)
            .expect("p010 analyze");
        assert_eq!(p010_analysis.blocks, analysis.blocks, "P010 block stats");
        assert_eq!(p010_analysis.pair_mad8, analysis.pair_mad8, "P010 pair mad");
        assert_eq!(p010_analysis.pair_mse, analysis.pair_mse, "P010 pair mse");
    }

    #[test]
    #[ignore]
    fn gpu_planner_bench() {
        let (w, h, block, radius) = (1920usize, 1080usize, 64usize, 24u32);
        let make = |shift: i32, seed: u32| -> Vec<u16> {
            let mut f = vec![0u16; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    let sx = (x as i32 + shift).rem_euclid(w as i32) as usize;
                    let v = (((sx * 13 + y * 7 + (sx * sx + y * 3) % 97 + seed as usize) % 900) + 40) as u16;
                    f[y * w + x] = v;
                }
            }
            f
        };
        let planner = GpuPlanner::new(w, h, block, 32, radius, false).unwrap();
        for label in ["static", "pan"] {
            let frames: Vec<Vec<u16>> = (0..24)
                .map(|i| make(if label == "pan" { i } else { 0 }, 1))
                .collect();
            for rep in 0..3 {
                let t = std::time::Instant::now();
                let a = planner.analyze(&frames, None, false, false).unwrap();
                let moving = a.blocks.iter().filter(|b| b.flags & 1 != 0).count();
                println!(
                    "{label} rep{rep}: total {:.3}s moving={moving}/{}",
                    t.elapsed().as_secs_f64(),
                    a.blocks.len()
                );
            }
        }
        let planner0 = GpuPlanner::new(w, h, block, 32, 0, false).unwrap();
        let pan_frames: Vec<Vec<u16>> = (0..24).map(|i| make(i, 1)).collect();
        for rep in 0..3 {
            let t = std::time::Instant::now();
            let _ = planner0.analyze(&pan_frames, None, false, false).unwrap();
            println!("pan radius0 rep{rep}: total {:.3}s", t.elapsed().as_secs_f64());
        }
    }
}
