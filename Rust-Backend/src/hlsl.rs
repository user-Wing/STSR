//! VS Player 的 MAIN / PREKERNEL 多阶段着色器。每个任务独立的离屏 D3D11 设备。
use anyhow::{Context, Result, bail, ensure};
use std::{collections::HashMap, path::Path, slice};
use windows::{
    Win32::Graphics::{
        Direct3D::{Fxc::D3DCompile, *},
        Direct3D11::*,
        Dxgi::Common::*,
    },
    core::{PCSTR, s},
};

const TRIANGLE: &str = "
struct V { float2 uv:TEXCOORD0; float4 p:SV_Position; };
V main(uint i:SV_VertexID) {
    V o;
    o.uv=float2((i%2)*2,(i/2)*2);
    o.p=float4(o.uv.x*2-1,1-o.uv.y*2,0,1);
    return o;
}";

pub(crate) fn compile(text: &str, target: PCSTR) -> Result<Vec<u8>> {
    compile_entry(text, target, s!("main"))
}

/// Compile a shader entry point (e.g. a compute shader kernel) with the same
/// on-disk DXBC cache used by the pixel shader pipeline.
pub(crate) fn compile_entry(text: &str, target: PCSTR, entry: PCSTR) -> Result<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(unsafe { target.as_bytes() });
    hash.update(unsafe { entry.as_bytes() });
    hash.update(text.as_bytes());
    let path = crate::cache_dir("dxbc")?.join(format!("{:x}.bin", hash.finalize()));
    if let Ok(data) = std::fs::read(&path)
        && let Some((sum, code)) = data.split_at_checked(32)
        && code.starts_with(b"DXBC")
        && Sha256::digest(code)[..] == *sum
    {
        return Ok(code.to_vec());
    }
    unsafe {
        let (mut blob, mut err) = (None, None);
        let code = |b: ID3DBlob| {
            slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec()
        };
        let status = D3DCompile(
            text.as_ptr().cast(),
            text.len(),
            PCSTR::null(),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut blob,
            Some(&mut err),
        );
        if let Some(msg) = err
            && status.is_err()
        {
            bail!("HLSL: {}", String::from_utf8_lossy(&code(msg)));
        }
        status?;
        let output = code(blob.context("No bytecode")?);
        let mut data = Sha256::digest(&output).to_vec();
        data.extend_from_slice(&output);
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        let _ = std::fs::write(path, data);
        Ok(output)
    }
}

fn eval(expr: &str, sizes: &HashMap<&str, [u32; 2]>) -> Result<f32> {
    let mut v: Vec<f32> = Vec::new();
    for token in expr.split_whitespace() {
        if let Ok(n) = token.parse::<f32>() {
            v.push(n);
            continue;
        }
        if let Some((name, suffix)) = token.rsplit_once('.') {
            let i = match suffix {
                "w" | "width" => 0,
                "h" | "height" => 1,
                _ => bail!("Bad dimension {token}"),
            };
            v.push(
                sizes
                    .get(name)
                    .with_context(|| format!("No texture {name}"))?[i] as f32,
            );
            continue;
        }
        let b = v.pop().context("Malformed expression")?;
        if token == "!" {
            v.push((b == 0.) as u8 as f32);
            continue;
        }
        let a = v.pop().context("Missing operand")?;
        v.push(match token {
            "+" => a + b,
            "-" => a - b,
            "*" => a * b,
            "/" => a / b,
            "=" => (a == b) as u8 as f32,
            ">" => (a > b) as u8 as f32,
            "<" => (a < b) as u8 as f32,
            _ => bail!("Unknown HLSL directive {token}"),
        });
    }
    ensure!(v.len() == 1 && v[0].is_finite(), "Bad expression {expr}");
    Ok(v[0])
}

struct Surface {
    tex: ID3D11Texture2D,
    read: ID3D11ShaderResourceView,
    target: ID3D11RenderTargetView,
    size: [u32; 2],
    fmt: DXGI_FORMAT,
}
fn texture(
    device: &ID3D11Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    staging: bool,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: size[0],
        Height: size[1],
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: if staging {
            D3D11_USAGE_STAGING
        } else {
            D3D11_USAGE_DEFAULT
        },
        BindFlags: if staging {
            0
        } else {
            (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET).0 as u32
        },
        CPUAccessFlags: if staging {
            D3D11_CPU_ACCESS_READ.0 as u32
        } else {
            0
        },
        ..Default::default()
    };
    let mut tex = None;
    unsafe {
        device.CreateTexture2D(&desc, None, Some(&mut tex))?;
    }
    tex.context("CreateTexture2D")
}
impl Surface {
    fn new(device: &ID3D11Device, size: [u32; 2], fmt: DXGI_FORMAT) -> Result<Self> {
        let tex = texture(device, size, fmt, false)?;
        let (mut read, mut target) = (None, None);
        unsafe {
            device.CreateShaderResourceView(&tex, None, Some(&mut read))?;
            device.CreateRenderTargetView(&tex, None, Some(&mut target))?;
        }
        Ok(Self {
            tex,
            read: read.context("CreateShaderResourceView")?,
            target: target.context("CreateRenderTargetView")?,
            size,
            fmt,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassKind {
    /// A stage from the shader package. Sampling offsets are assumed to stay
    /// within `mag` texels of the uv-mapped position of the hooked image.
    Shader,
    /// Pointwise helper stage (LUMA / MERGE) on the same pixel grid.
    Utility,
    /// Planar P010-ish input converted to RGB; the raw surface is fully
    /// refreshed on every compute frame, so it never needs a dirty region.
    FromPlanar,
    /// RGB result converted to three stacked planar luma rows.
    ToPlanar,
}

struct Pass {
    inputs: Vec<usize>,
    result: usize,
    constants: [f32; 8],
    ps: ID3D11PixelShader,
    /// Size of the hooked image in hooked pixels.
    hook: [u32; 2],
    /// Size of this pass's output texture in texels.
    dims: [u32; 2],
    kind: PassKind,
    /// Largest sampling offset in bind texels (offset + bilinear support is
    /// bounded by this value).
    mag: i32,
    bilinear: bool,
}

/// Conservative dependency footprint of one pass: a rectangle `r` of the
/// pass's output texture in texel coordinates is mapped through the uv frame
/// (center of target pixel `t` is at uv `(t + 0.5) / dims`) into the bind
/// texture and expanded by the pass sampling reach. Returns `None` for the
/// always-fresh planar input.
fn expand_reach(pass: &Pass, bind_size: [u32; 2], r: [u32; 4]) -> Option<[u32; 4]> {
    reach_rect(
        pass.kind,
        pass.mag,
        pass.bilinear,
        pass.hook,
        pass.dims,
        bind_size,
        r,
    )
}

fn reach_rect(
    kind: PassKind,
    mag: i32,
    bilinear: bool,
    hook: [u32; 2],
    dims: [u32; 2],
    bind_size: [u32; 2],
    r: [u32; 4],
) -> Option<[u32; 4]> {
    let (x, y, w, h) = (r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64);
    let (tw, th) = (dims[0] as f64, dims[1] as f64);
    let (bw, bh) = (bind_size[0] as f64, bind_size[1] as f64);
    let (mut x0, mut y0, mut x1, mut y1): (f64, f64, f64, f64);
    match kind {
        PassKind::FromPlanar => return None,
        PassKind::ToPlanar => {
            let plane_h = hook[1];
            let mut ry = y as u32;
            if ry >= 2 * plane_h {
                ry -= 2 * plane_h;
            } else if ry >= plane_h {
                ry -= plane_h;
            }
            // Callers only request rectangles that stay inside one luma/U/V plane.
            if ry >= plane_h || ry + r[3] > plane_h {
                return None;
            }
            x0 = x;
            x1 = x + w;
            y0 = ry as f64;
            y1 = ry as f64 + h;
        }
        PassKind::Utility => {
            let sx = bw / tw;
            let sy = bh / th;
            x0 = (x * sx).floor();
            x1 = ((x + w) * sx).ceil();
            y0 = (y * sy).floor();
            y1 = ((y + h) * sy).ceil();
        }
        PassKind::Shader => {
            let lx = bw / tw;
            let ly = bh / th;
            let m = mag as f64;
            if bilinear {
                // pixel center uv -> bind texel coordinate, sample offsets in
                // [-mag, +mag], then bilinear taps floor(c - 0.5), +1.
                x0 = ((x + 0.5) * lx - m - 0.5).floor();
                x1 = ((x + w - 0.5) * lx + m - 0.5).floor() + 2.0;
                y0 = ((y + 0.5) * ly - m - 0.5).floor();
                y1 = ((y + h - 0.5) * ly + m - 0.5).floor() + 2.0;
            } else {
                x0 = (x * lx).floor() - m;
                x1 = ((x + w) * lx).ceil() + m;
                y0 = (y * ly).floor() - m;
                y1 = ((y + h) * ly).ceil() + m;
            }
        }
    }
    x0 = x0.max(0.0);
    y0 = y0.max(0.0);
    x1 = x1.min(bw);
    y1 = y1.min(bh);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (ix0, iy0) = (x0 as u32, y0 as u32);
    let (ix1, iy1) = ((x1.ceil() as u32).min(bind_size[0]), (y1.ceil() as u32).min(bind_size[1]));
    if ix1 <= ix0 || iy1 <= iy0 {
        None
    } else {
        Some([ix0, iy0, ix1 - ix0, iy1 - iy0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_matches_load_and_bilinear_conventions() {
        // MoeSR-style integer Load neighbourhood: exactly one texel each side.
        assert_eq!(
            reach_rect(PassKind::Shader, 1, false, [1920, 1080], [1920, 1080], [1920, 1080], [10, 10, 8, 8]),
            Some([9, 9, 10, 10])
        );
        // Anime4K-style bilinear conv with offsets in [-1, 1]: centre uv adds
        // the bilinear right/bottom tap, so the growth is +1/+2 per pass.
        assert_eq!(
            reach_rect(PassKind::Shader, 1, true, [1920, 1080], [1920, 1080], [1920, 1080], [10, 10, 8, 8]),
            Some([9, 9, 11, 11])
        );
        // 2x upscale pass samples the hooked 1080p frame at bilinear centres.
        assert_eq!(
            reach_rect(PassKind::Shader, 0, true, [1920, 1080], [3840, 2160], [1920, 1080], [20, 20, 16, 16]),
            Some([9, 9, 10, 10])
        );
        // Never negative at the frame border.
        assert_eq!(
            reach_rect(PassKind::Shader, 1, true, [1920, 1080], [1920, 1080], [1920, 1080], [0, 0, 8, 8]),
            Some([0, 0, 10, 10])
        );
    }

    #[test]
    fn planar_output_maps_each_stacked_plane_to_rgb() {
        let hook = [100, 50];
        let dims = [100, 150];
        let bind = [100, 50];
        assert_eq!(
            reach_rect(PassKind::ToPlanar, 0, false, hook, dims, bind, [5, 60, 10, 4]),
            Some([5, 10, 10, 4])
        );
        assert_eq!(
            reach_rect(PassKind::ToPlanar, 0, false, hook, dims, bind, [5, 102, 10, 4]),
            Some([5, 2, 10, 4])
        );
        // The raw planar input is fully refreshed and never propagated into.
        assert_eq!(
            reach_rect(PassKind::FromPlanar, 0, false, [100, 50], [100, 50], [100, 150], [0, 0, 10, 10]),
            None
        );
    }

    #[test]
    fn merge_respects_padding_limit() {
        let near = merge_draw_rects(vec![[0, 0, 4, 4], [6, 0, 4, 4]], 16, 0);
        assert_eq!(near, vec![[0, 0, 10, 4]]);
        let far = merge_draw_rects(vec![[0, 0, 4, 4], [100, 100, 4, 4]], 16, 0);
        assert_eq!(far.len(), 2);
        let gapped = merge_draw_rects(vec![[0, 0, 4, 4], [8, 0, 4, 4]], 8, 4);
        assert_eq!(gapped, vec![[0, 0, 12, 4]]);
    }
}

/// Merge dirty rectangles when the binding box wastes at most `limit` pixels.
/// Scissored draws carry a fixed per-draw cost on integrated GPUs, so one
/// slightly padded draw is much cheaper than several small disjoint draws.
fn merge_draw_rects(mut rects: Vec<[u32; 4]>, limit: u64, gap: u32) -> Vec<[u32; 4]> {
    loop {
        let mut best: Option<(usize, usize, u64, [u32; 4])> = None;
        for i in 0..rects.len() {
            let a = rects[i];
            let (ax1, ay1) = (a[0] + a[2], a[1] + a[3]);
            let area_a = a[2] as u64 * a[3] as u64;
            for j in i + 1..rects.len() {
                let b = rects[j];
                let (bx1, by1) = (b[0] + b[2], b[1] + b[3]);
                let (nx0, ny0) = (a[0].min(b[0]), a[1].min(b[1]));
                let (nx1, ny1) = (ax1.max(bx1), ay1.max(by1));
                let union = (nx1 - nx0) as u64 * (ny1 - ny0) as u64;
                let area = area_a + b[2] as u64 * b[3] as u64;
                let extra = union.saturating_sub(area);
                let near = a[0] <= bx1 + gap
                    && b[0] <= ax1 + gap
                    && a[1] <= by1 + gap
                    && b[1] <= ay1 + gap;
                if (extra <= limit || (near && extra <= limit.saturating_mul(3)))
                    && best.is_none_or(|x| extra < x.2)
                {
                    best = Some((i, j, extra, [nx0, ny0, nx1 - nx0, ny1 - ny0]));
                }
            }
        }
        match best {
            Some((i, j, _, bbox)) => {
                rects[i] = bbox;
                rects.swap_remove(j);
            }
            None => break,
        }
    }
    rects
}
// 先按逻辑纹理建图。最后一次读取结束后，同尺寸同格式的表面可交给下一阶段。
fn allocate(
    device: &ID3D11Device,
    desc: &[([u32; 2], DXGI_FORMAT)],
    passes: &mut [Pass],
    result: usize,
) -> Result<(Vec<Surface>, usize)> {
    let mut last = vec![0; desc.len()];
    for pass in passes.iter() {
        for &input in &pass.inputs {
            last[input] = pass.result;
        }
    }
    last[result] = desc.len();
    let mut pool = Vec::new();
    let mut slots = Vec::new();
    let mut owner = Vec::<usize>::new();
    for (i, &(size, fmt)) in desc.iter().enumerate() {
        let slot = match owner
            .iter()
            .position(|&j| last[j] < i && desc[j] == desc[i])
        {
            Some(k) => {
                owner[k] = i;
                k
            }
            None => {
                pool.push(Surface::new(device, size, fmt)?);
                owner.push(i);
                pool.len() - 1
            }
        };
        slots.push(slot);
    }
    for pass in passes {
        for input in &mut pass.inputs {
            *input = slots[*input];
        }
        pass.result = slots[pass.result];
    }
    Ok((pool, slots[result]))
}

const TO_RGB: &str = "
Texture2D<uint> src:register(t0);
cbuffer Info:register(b0){float w,h;};
float4 main(float4 pos:SV_Position):SV_Target {
    int3 a=int3(pos.xy,0), d=int3(0,h,0);
    float3 yuv=(float3(src.Load(a),src.Load(a+d),src.Load(a+d+d))
                 - float3(4096,32768,32768))/float3(56064,57344,57344);
    float l=yuv.x,u=yuv.y,v=yuv.z;
    return float4(l+1.5748*v,l-.18732427*u-.46812427*v,l+1.8556*u,1);
}";

// GPU 4:2:0 10-bit (Y plane + half-size UV plane with U then V rows) ->
// 4:4:4 16-bit planar source texture (3 stacked planes, codes << 6).
// Bilinear chroma phase matches the CPU/zscale-verified reference:
// horizontal sample position x/2, vertical position (y - 0.5)/2.
const TO_444_420: &str = "
Texture2D<uint> Y420:register(t0);
Texture2D<uint> UV420:register(t1);
cbuffer Info:register(b0){float w,h;};
uint main(float4 pos:SV_Position):SV_Target {
    int x=int(pos.x), y=int(pos.y);
    int W=int(w), H=int(h);
    if (y < H) {
        uint v=Y420.Load(int3(x,y,0));
        return min(v,1023u) << 6;
    }
    int plane=y < 2*H ? 1 : 2;
    int oy=y-plane*H;
    float px=float(x)*0.5;
    int ix=int(floor(px));
    float fx=px-float(ix);
    float py=(float(oy)-0.5)*0.5;
    int iy=int(floor(py));
    float fy=py-float(iy);
    int cw=W/2, ch=H/2;
    int row0=(plane-1)*ch;
    int x0=min(max(ix,0),cw-1);
    int x1=min(max(ix+1,0),cw-1);
    int y0=min(max(iy,0),ch-1);
    int y1=min(max(iy+1,0),ch-1);
    float v00=float(UV420.Load(int3(x0,row0+y0,0)));
    float v01=float(UV420.Load(int3(x1,row0+y0,0)));
    float v10=float(UV420.Load(int3(x0,row0+y1,0)));
    float v11=float(UV420.Load(int3(x1,row0+y1,0)));
    float top=v00+(v01-v00)*fx;
    float bot=v10+(v11-v10)*fx;
    float val=top+(bot-top)*fy;
    return uint(val*64.0+0.5);
}";

// Same conversion for a P010 semiplanar source: the Y plane already carries
// 10-bit codes in the high bits, and the chroma plane interleaves U,V pairs
// (texture width = W, height = H/2). Output textures keep the engine's
// code<<6 convention, so Y needs no shift and chroma interpolation needs no
// scaling.
const TO_444_420_P010: &str = "
Texture2D<uint> Y420:register(t0);
Texture2D<uint> UV420:register(t1);
cbuffer Info:register(b0){float w,h;};
uint main(float4 pos:SV_Position):SV_Target {
    int x=int(pos.x), y=int(pos.y);
    int W=int(w), H=int(h);
    if (y < H) {
        uint v=Y420.Load(int3(x,y,0));
        return min(v,65472u);
    }
    int plane=y < 2*H ? 1 : 2;
    int oy=y-plane*H;
    float px=float(x)*0.5;
    int ix=int(floor(px));
    float fx=px-float(ix);
    float py=(float(oy)-0.5)*0.5;
    int iy=int(floor(py));
    float fy=py-float(iy);
    int cw=W/2, ch=H/2;
    int x0=min(max(ix,0),cw-1);
    int x1=min(max(ix+1,0),cw-1);
    int y0=min(max(iy,0),ch-1);
    int y1=min(max(iy+1,0),ch-1);
    int lane=plane-1;
    float v00=float(UV420.Load(int3(2*x0+lane,y0,0)));
    float v01=float(UV420.Load(int3(2*x1+lane,y0,0)));
    float v10=float(UV420.Load(int3(2*x0+lane,y1,0)));
    float v11=float(UV420.Load(int3(2*x1+lane,y1,0)));
    float top=v00+(v01-v00)*fx;
    float bot=v10+(v11-v10)*fx;
    float val=top+(bot-top)*fy;
    return uint(val+0.5);
}";

struct Src420 {
    y: ID3D11Texture2D,
    uv: ID3D11Texture2D,
    y_read: ID3D11ShaderResourceView,
    uv_read: ID3D11ShaderResourceView,
    ps: ID3D11PixelShader,
}

const TO_YUV: &str = "
Texture2D<float4> src:register(t0);
cbuffer Info:register(b0){float w,h,mul;};
uint main(float4 pos:SV_Position):SV_Target {
    uint plane=pos.y>=2*h?2:(pos.y>=h?1:0);
    float3 rgb=src.Load(int3(pos.x,pos.y-plane*h,0)).xyz;
    float l=dot(rgb,float3(.2126,.7152,.0722));
    float code=plane==0?16+219*l:128+(plane==1?(224/1.8556)*(rgb.b-l):(224/1.5748)*(rgb.r-l));
    return (uint)round(clamp(code*mul,0,256*mul-1));
}";

fn pixel(device: &ID3D11Device, code: &str) -> Result<ID3D11PixelShader> {
    let mut ps = None;
    unsafe {
        device.CreatePixelShader(&compile(code, s!("ps_5_0"))?, None, Some(&mut ps))?;
    }
    ps.context("CreatePixelShader")
}

fn source_stages(text: &str) -> Result<Vec<crate::vsp::Stage<'_>>> {
    let mut stages = Vec::new();
    for body in text.split("//!HOOK ").skip(1) {
        let hook = body.lines().next().context("No hook")?.trim();
        let mut save = hook;
        let mut dims = ["HOOKED.w", "HOOKED.h"];
        let mut condition = "1";
        let mut binds = Vec::new();
        for line in body.lines().filter_map(|l| l.trim().strip_prefix("//!")) {
            let (key, v) = line.split_once(' ').context("Malformed HLSL metadata")?;
            match key {
                "WIDTH" => dims[0] = v.trim(),
                "HEIGHT" => dims[1] = v.trim(),
                "WHEN" => condition = v.trim(),
                "BIND" => binds.push(v.trim()),
                "SAVE" => save = v.trim(),
                "DESC" | "COMPONENTS" => (),
                _ => bail!("Unsupported HLSL directive {key}"),
            }
        }

        let code = body
            .split_once('\n')
            .context("Missing source")?
            .1
            .as_bytes();
        stages.push(crate::vsp::Stage {
            hook,
            save,
            dims,
            condition,
            binds,
            code,
        });
    }
    Ok(stages)
}

const LUMA: &str = "
Texture2D<float4> image:register(t0);
float4 main(float4 position:SV_Position):SV_Target {
    return float4(dot(image.Load(int3(position.xy,0)).rgb,float3(.2126,.7152,.0722))*(219./255.)+16./255.,0,0,1);
}";
const MERGE: &str = "
Texture2D<float4> image:register(t0);
Texture2D<float4> luma:register(t1);
float4 main(float4 position:SV_Position):SV_Target {
    int3 i=int3(position.xy,0);
    float4 v=image.Load(i);
    float oldY=dot(v.rgb,float3(.2126,.7152,.0722))*(219./255.)+16./255.;
    return float4(v.rgb+(luma.Load(i).r-oldY)/(219./255.),v.a);
}";

struct Timing {
    disjoint: ID3D11Query,
    marks: [ID3D11Query; 4],
}
impl Timing {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let query = |kind| -> Result<_> {
            let mut q = None;
            unsafe {
                device.CreateQuery(
                    &D3D11_QUERY_DESC {
                        Query: kind,
                        MiscFlags: 0,
                    },
                    Some(&mut q),
                )?;
            }
            q.context("CreateQuery")
        };
        let time = || query(D3D11_QUERY_TIMESTAMP);
        Ok(Self {
            disjoint: query(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
            marks: [time()?, time()?, time()?, time()?],
        })
    }
    fn report(&self, ctx: &ID3D11DeviceContext) -> Result<()> {
        fn get<T: Default>(ctx: &ID3D11DeviceContext, q: &ID3D11Query) -> Result<T> {
            let mut value = T::default();
            unsafe {
                ctx.GetData(
                    q,
                    Some(std::ptr::from_mut(&mut value).cast()),
                    size_of::<T>() as u32,
                    0,
                )?;
            }
            Ok(value)
        }
        let d: D3D11_QUERY_DATA_TIMESTAMP_DISJOINT = get(ctx, &self.disjoint)?;
        if !d.Disjoint.as_bool() && d.Frequency > 0 {
            let mut t = [0u64; 4];
            for (v, q) in t.iter_mut().zip(&self.marks) {
                *v = get(ctx, q)?;
            }
            let ms = |i: usize| t[i + 1].saturating_sub(t[i]) as f64 * 1000. / d.Frequency as f64;
            eprintln!(
                "D3D11 upload+rgb={:.3} shader={:.3} yuv+copy={:.3} ms",
                ms(0),
                ms(1),
                ms(2)
            );
        }
        Ok(())
    }
}

pub struct Renderer {
    ctx: ID3D11DeviceContext,
    constants: ID3D11Buffer,
    textures: Vec<Surface>,
    passes: Vec<Pass>,
    result: usize,
    staging: Vec<ID3D11Texture2D>,
    readback: Option<ID3D11Texture2D>,
    timing: Vec<Timing>,
    _rasterizer: ID3D11RasterizerState,
    tile_safe: bool,
    prof: std::cell::Cell<[u64; 6]>,
    src420: Option<Src420>,
    p010_input: bool,
    pub scale: usize,
    pub planar: bool,
}
impl Renderer {
    pub fn open(
        file: &Path,
        width: usize,
        height: usize,
        scale: usize,
        half: bool,
        depth: Option<u8>,
    ) -> Result<Self> {
        Self::build(file,width,height,scale,half,depth,std::fs::read(file)?,false)
    }
    /// Open with an explicit native-420 input layout: planar low-bit
    /// yuv420p10le (`p010_input=false`) or P010 semiplanar high-bit codes.
    pub fn open_420_fmt(
        file: &Path,
        width: usize,
        height: usize,
        scale: usize,
        half: bool,
        depth: Option<u8>,
        p010_input: bool,
    ) -> Result<Self> {
        Self::build(file,width,height,scale,half,depth,std::fs::read(file)?,p010_input)
    }
    pub fn lanczos(width:usize,height:usize,depth:u8)->Result<Self>{
        Self::build(Path::new("Lanczos3"),width,height,2,false,Some(depth),include_bytes!("../shaders/lanczos.hlsl").to_vec(),false)
    }
    fn build(file:&Path,width:usize,height:usize,scale:usize,half:bool,depth:Option<u8>,bytes:Vec<u8>,p010_input:bool)->Result<Self>{
        let package = file
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("vsrhlsl"));
        ensure!(!package || half, "VSRHLSL1 requires mixed precision");
        let mut text = if package {
            String::new()
        } else {
            std::str::from_utf8(&bytes)?.to_owned()
        };
        if !half {
            // OpenNGU 在返回处显式往返半精度，FP32 档移除这个舍入。
            text = text.replace("f16tof32(f32tof16(v))", "v");
            ensure!(
                !["f32tof16", "f16tof32", "min16float", "float16_t"]
                    .iter()
                    .any(|s| text.contains(s)),
                "Shader contains explicit FP16 operations"
            );
        }
        let (mut d, mut c) = (None, None);
        let mut cb = None;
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
        let (device, ctx) = (d.context("D3D11 device")?, c.context("D3D11 context")?);
        unsafe {
            let mut vs = None;
            device.CreateVertexShader(&compile(TRIANGLE, s!("vs_5_0"))?, None, Some(&mut vs))?;
            ctx.VSSetShader(vs.as_ref(), None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            let mut sampler = None;
            let clamp = D3D11_TEXTURE_ADDRESS_CLAMP;
            device.CreateSamplerState(
                &D3D11_SAMPLER_DESC {
                    Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                    AddressU: clamp,
                    AddressV: clamp,
                    AddressW: clamp,
                    MaxLOD: f32::MAX,
                    ..Default::default()
                },
                Some(&mut sampler),
            )?;
            ctx.PSSetSamplers(0, Some(&vec![sampler; 16]));
            device.CreateBuffer(
                &D3D11_BUFFER_DESC {
                    ByteWidth: 32,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut cb),
            )?;
            ctx.PSSetConstantBuffers(0, Some(&[cb.clone()]));
        }
        let mut rasterizer = None;
        let mut tile_safe = true;
        let input = [width as u32, height as u32];
        let output = [(width * scale) as u32, (height * scale) as u32];
        let mut sizes = HashMap::from([("NATIVE", input), ("MAIN", input), ("OUTPUT", output)]);
        let fp32 = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let planar = depth.filter(|_| output[1] * 3 <= 16384);
        let mut desc = Vec::new();
        let mut passes = Vec::new();
        if planar.is_some() {
            desc.push(([input[0], input[1] * 3], DXGI_FORMAT_R16_UINT));
            passes.push(Pass {
                inputs: vec![0],
                result: 1,
                constants: [width as f32, height as f32, 0., 0., 0., 0., 0., 0.],
                ps: pixel(&device, TO_RGB)?,
                hook: input,
                dims: input,
                kind: PassKind::FromPlanar,
                mag: 0,
                bilinear: false,
            });
        }
        let source = desc.len();
        let mut named = HashMap::from([("MAIN", source), ("NATIVE", source)]);
        let half_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let rgb_fmt = if half { half_fmt } else { fp32 };
        let y_fmt = if half {
            DXGI_FORMAT_R16_FLOAT
        } else {
            DXGI_FORMAT_R32_FLOAT
        };
        desc.push((input, if package { half_fmt } else { fp32 }));
        let stages = if package {
            crate::vsp::parse(&bytes)?
        } else {
            source_stages(&text)?
        };
        let mut luma_source = None;
        for crate::vsp::Stage {
            hook,
            save,
            dims,
            condition,
            binds,
            code,
        } in stages
        {
            ensure!(
                matches!(hook, "MAIN" | "PREKERNEL" | "LUMA"),
                "Unsupported hook {hook}"
            );
            if hook == "LUMA" {
                ensure!(save == "LUMA", "Expected post-processing LUMA");
                if luma_source.is_none() {
                    let from = *named.get("PREKERNEL").unwrap_or(&named["MAIN"]);
                    let size = desc[from].0;
                    let slot = desc.len();
                    desc.push((size, y_fmt));
                    passes.push(Pass {
                        inputs: vec![from],
                        result: slot,
                        constants: [0.; 8],
                        ps: pixel(&device, LUMA)?,
                        hook: size,
                        dims: size,
                        kind: PassKind::Utility,
                        mag: 0,
                        bilinear: false,
                    });
                    named.insert("LUMA", slot);
                    sizes.insert("LUMA", size);
                    luma_source = Some(from);
                }
            } else {
                ensure!(
                    luma_source.is_none(),
                    "Only final LUMA stages are supported"
                );
            }
            if hook == "PREKERNEL" && !named.contains_key(hook) {
                named.insert(hook, named["MAIN"]);
                sizes.insert(hook, sizes["MAIN"]);
            }
            let (hooked, slot) = (sizes[hook], named[hook]);
            named.insert("HOOKED", slot);
            sizes.insert("HOOKED", hooked);
            if eval(condition, &sizes)? == 0. {
                continue;
            }
            let shape = [
                eval(dims[0], &sizes)?.round() as u32,
                eval(dims[1], &sizes)?.round() as u32,
            ];
            ensure!(
                shape.iter().all(|d| (1..=16384).contains(d)) && binds.len() <= 16,
                "Invalid target"
            );
            let inputs = binds
                .iter()
                .map(|x| {
                    named
                        .get(x)
                        .copied()
                        .with_context(|| format!("Unknown binding {x}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let ps = if package {
                let mut program = None;
                unsafe {
                    device.CreatePixelShader(code, None, Some(&mut program))?;
                }
                program.context("VSRHLSL1 pixel shader")?
            } else {
                pixel(&device, std::str::from_utf8(code)?)?
            };
            let [w, h] = hooked.map(|x| x as f32);
            let [tw, th] = shape.map(|x| x as f32);
            let constants = [w, h, 1. / w, 1. / h, tw, th, 1. / tw, 1. / th];
            let fmt = if hook == "LUMA" {
                ensure!(shape == hooked, "LUMA resize unsupported");
                y_fmt
            } else {
                rgb_fmt
            };
            let (kind, mag, bilinear) = if hook == "LUMA" {
                (PassKind::Utility, 0, false)
            } else {
                let double = [hooked[0].saturating_mul(2), hooked[1].saturating_mul(2)];
                if shape == hooked || shape == double {
                    let mag = if save == "STATSMAX" {
                        2
                    } else if shape == hooked {
                        1
                    } else {
                        0
                    };
                    // MoeSR-50K layer passes read with integer Texture.Load
                    // offsets (save names L<layer>_<neuron>); they need no
                    // bilinear fringe. All other package stages (Anime4K
                    // CNN stages, upscale combines, PREKERNEL) sample with
                    // bilinear filtering.
                    let load_style = save.len() >= 2
                        && save.as_bytes()[0] == b'L'
                        && save.as_bytes()[1].is_ascii_digit();
                    // Texture.Load convolution reads a 3x3 neighbourhood even
                    // when its output is 2x the input (pixel-shuffle layers).
                    // Treating those layers as reach 0 left a one-pixel stale
                    // fringe around every dirty tile; parallel layers amplified
                    // it into visible 64-pixel blocks.
                    let load_reach = if load_style {
                        std::env::var("STSR_LOAD_REACH")
                            .ok()
                            .and_then(|v| v.parse::<i32>().ok())
                            .unwrap_or(1)
                            .clamp(0, 4)
                    } else {
                        mag
                    };
                    (PassKind::Shader, load_reach, !load_style)
                } else {
                    // Unknown scale factor: partial region propagation cannot
                    // be bounded, so fall back to drawing the whole frame.
                    tile_safe = false;
                    (PassKind::Shader, 0, false)
                }
            };
            let result = desc.len();
            desc.push((shape, fmt));
            passes.push(Pass {
                inputs,
                result,
                constants,
                ps,
                hook: hooked,
                dims: shape,
                kind,
                mag,
                bilinear,
            });
            named.insert(save, result);
            sizes.insert(save, shape);
        }
        let mut result = *named.get("PREKERNEL").unwrap_or(&named["MAIN"]);
        ensure!(
            result != source && desc[result].0 == output,
            "Shader does not produce requested {scale}x output"
        );
        if let Some(from) = luma_source {
            result = desc.len();
            passes.push(Pass {
                inputs: vec![from, named["LUMA"]],
                result,
                constants: [0.; 8],
                ps: pixel(&device, MERGE)?,
                hook: output,
                dims: output,
                kind: PassKind::Utility,
                mag: 0,
                bilinear: false,
            });
            desc.push((output, rgb_fmt));
        }
        if let Some(d) = planar {
            passes.push(Pass {
                inputs: vec![result],
                result: desc.len(),
                constants: [
                    output[0] as f32,
                    output[1] as f32,
                    (1u32 << (d - 8)) as f32,
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                ],
                ps: pixel(&device, TO_YUV)?,
                hook: output,
                dims: [output[0], output[1] * 3],
                kind: PassKind::ToPlanar,
                mag: 0,
                bilinear: false,
            });
            result = desc.len();
            desc.push(([output[0], output[1] * 3], DXGI_FORMAT_R16_UINT));
        }
        let (size, fmt) = desc[result];
        let (textures, result) = allocate(&device, &desc, &mut passes, result)?;
        unsafe {
            device.CreateRasterizerState(
                &D3D11_RASTERIZER_DESC {
                    FillMode: D3D11_FILL_SOLID,
                    CullMode: D3D11_CULL_NONE,
                    FrontCounterClockwise: false.into(),
                    DepthClipEnable: true.into(),
                    ScissorEnable: true.into(),
                    MultisampleEnable: false.into(),
                    AntialiasedLineEnable: false.into(),
                    ..Default::default()
                },
                Some(&mut rasterizer),
            )?;
            ctx.RSSetState(rasterizer.as_ref());
        }
        let rasterizer = rasterizer.context("CreateRasterizerState")?;
        let src420 = if planar.is_some() {
            let y = texture(&device, [input[0], input[1]], DXGI_FORMAT_R16_UINT, false)?;
            let uv_size = if p010_input {
                [input[0], input[1] / 2]
            } else {
                [input[0] / 2, input[1]]
            };
            let uv = texture(&device, uv_size, DXGI_FORMAT_R16_UINT, false)?;
            let (mut y_read, mut uv_read) = (None, None);
            unsafe {
                device.CreateShaderResourceView(&y, None, Some(&mut y_read))?;
                device.CreateShaderResourceView(&uv, None, Some(&mut uv_read))?;
            }
            Some(Src420 {
                y,
                uv,
                y_read: y_read.context("CreateShaderResourceView(Y420)")?,
                uv_read: uv_read.context("CreateShaderResourceView(UV420)")?,
                ps: pixel(&device, if p010_input { TO_444_420_P010 } else { TO_444_420 })?,
            })
        } else {
            None
        };
        eprintln!(
            "D3D11 {} passes={} surfaces={} storage={} scale={scale}x",
            file.display(),
            passes.len(),
            textures.len(),
            if half { "FP16" } else { "FP32" }
        );
        Ok(Self {
            ctx,
            constants: cb.context("CreateBuffer")?,
            textures,
            passes,
            result,
            staging: (0..if planar.is_some() { 2 } else { 1 })
                .map(|_| texture(&device, size, fmt, true))
                .collect::<Result<_>>()?,
            readback: if planar.is_some() {
                Some(texture(&device, [size[0], size[1] * 2], fmt, true)?)
            } else {
                None
            },
            timing: if planar.is_some() && std::env::var_os("FUI_PROFILE").is_some() {
                vec![Timing::new(&device)?, Timing::new(&device)?]
            } else {
                vec![]
            },
            _rasterizer: rasterizer,
            tile_safe,
            prof: std::cell::Cell::new([0; 6]),
            src420,
            p010_input,
            planar: planar.is_some(),
            scale,
        })
    }
    pub fn run(&self, frame: &[f32]) -> Result<Vec<f32>> {
        let src = &self.textures[0];
        let n = (src.size[0] * src.size[1]) as usize;
        ensure!(frame.len() == 3 * n, "Texture input size");
        let rgba = (0..n).map(|i| [frame[i], frame[i + n], frame[i + 2 * n], 1.]);
        // 补帧组合走 RGB 上传。VSRHLSL1 的输入纹理每像素 8 字节，源码路径为 16 字节。
        if src.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            let data: Vec<_> = rgba.map(|v| v.map(half::f16::from_f32)).collect();
            self.draw(bytemuck::cast_slice(&data), 8 * src.size[0], 0)?;
        } else {
            let data: Vec<_> = rgba.collect();
            self.draw(bytemuck::cast_slice(&data), 16 * src.size[0], 0)?;
        }
        let c = &self.ctx;
        unsafe {
            let target = &self.textures[self.result];
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            c.Map(&self.staging[0], 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let [w, h] = target.size.map(|v| v as usize);
            let mut rgb = vec![0.; w * h * 3];
            for y in 0..h {
                let row = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                for x in 0..w {
                    for ch in 0..3 {
                        let i = 4 * x + ch;
                        rgb[(ch * h + y) * w + x] = if target.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT
                        {
                            (*row.cast::<half::f16>().add(i)).to_f32()
                        } else {
                            *row.cast::<f32>().add(i)
                        };
                    }
                }
            }
            c.Unmap(&self.staging[0], 0);
            Ok(rgb)
        }
    }

    pub fn submit(&self, frame: &[u16], index: u64) -> Result<()> {
        self.draw(
            bytemuck::cast_slice(frame),
            self.textures[0].size[0] * 2,
            index as usize % 2,
        )
    }

    pub fn read<W: std::io::Write>(&self, output: &mut crate::video::Output<W>) -> Result<()> {
        let slot = output.count as usize % 2;
        let tex = &self.staging[slot];
        let [w, h] = self.textures[self.result].size.map(|n| n as usize);
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx.Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let pitch = mapped.RowPitch as usize / 2;
            let send = if pitch == w {
                output.send_yuv(slice::from_raw_parts(mapped.pData.cast::<u16>(), w * h))
            } else {
                output.render_yuv(|dst| {
                    for (i, row) in dst.chunks_exact_mut(w).enumerate() {
                        let data = mapped.pData.cast::<u16>().add(i * pitch);
                        row.copy_from_slice(slice::from_raw_parts(data, w));
                    }
                    Ok(())
                })
            };
            self.ctx.Unmap(tex, 0);
            send?;
            if let Some(q) = self.timing.get(slot) {
                q.report(&self.ctx)?;
            }
        }
        Ok(())
    }

    /// Read slot 0's planar YUV result into CPU memory. `submit(frame, 0)`
    /// followed by this call is the synchronous hybrid-fallback entry point.
    pub fn read_planar(&self) -> Result<Vec<u16>> {
        ensure!(self.planar, "Planar readback requires a depth-enabled shader renderer");
        let tex = &self.staging[0];
        let [w, rows] = self.textures[self.result].size.map(|v| v as usize);
        let mut planes = vec![0u16; w * rows];
        let c = &self.ctx;
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            c.Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let pitch = mapped.RowPitch as usize / 2;
            for y in 0..rows {
                let src = slice::from_raw_parts(mapped.pData.cast::<u16>().add(y * pitch), w);
                planes[y * w..(y + 1) * w].copy_from_slice(src);
            }
            c.Unmap(tex, 0);
        }
        Ok(planes)
    }

    /// Upload the full planar YUV444P16 source frame (10-bit codes << 6 in
    /// 16-bit containers, planes stacked as [w, 3h]). Only the shader's
    /// input surface is refreshed; every intermediate surface keeps its
    /// previous contents and is repaired by `refresh_regions`.
    pub fn upload_planar(&self, frame: &[u16]) -> Result<()> {
        let t = std::time::Instant::now();
        ensure!(self.planar, "Planar upload requires a planar shader renderer");
        let src = &self.textures[0];
        ensure!(
            frame.len() == src.size[0] as usize * src.size[1] as usize,
            "Texture input size"
        );
        unsafe {
            self.ctx.UpdateSubresource(
                &src.tex,
                0,
                None,
                frame.as_ptr().cast(),
                src.size[0] * 2,
                0,
            );
        }
        let mut p = self.prof.get();
        p[0] += t.elapsed().as_nanos() as u64;
        self.prof.set(p);
        Ok(())
    }

    /// Upload a native 4:2:0 10-bit frame (Y plane of w*h samples, then U
    /// and V at w/2 x h/2; 10-bit codes in the low bits of u16).
    pub fn upload_420(&self, frame: &[u16]) -> Result<()> {
        ensure!(self.planar, "4:2:0 upload requires a planar shader renderer");
        let s = self
            .src420
            .as_ref()
            .context("Missing 4:2:0 source surfaces")?;
        let src = &self.textures[0];
        let w = src.size[0] as usize;
        let h = src.size[1] as usize / 3;
        ensure!(frame.len() == w * h + w * h / 2, "4:2:0 input size mismatch");
        let cw = w / 2;
        unsafe {
            self.ctx.UpdateSubresource(&s.y, 0, None, frame.as_ptr().cast(), (w * 2) as u32, 0);
            let uv_pitch = if self.p010_input { (w * 2) as u32 } else { (cw * 2) as u32 };
            self.ctx.UpdateSubresource(
                &s.uv,
                0,
                None,
                frame[w * h..].as_ptr().cast(),
                uv_pitch,
                0,
            );
        }
        Ok(())
    }

    /// Convert the uploaded 4:2:0 frame on the GPU into the renderer's 4:4:4
    /// 16-bit source texture. Only rows `[y0, y1)` of each of the three
    /// stacked planes are refreshed (three scissored draws with a full
    /// viewport so SV_Position stays global). The pixel shader reproduces
    /// the CPU-verified bilinear phase and rounding.
    pub fn convert_420_to_444_gpu_band(&self, y0: usize, y1: usize) -> Result<()> {
        ensure!(self.planar, "4:2:0 conversion requires a planar shader renderer");
        let s = self
            .src420
            .as_ref()
            .context("Missing 4:2:0 source surfaces")?;
        let dst = &self.textures[0];
        let w = dst.size[0];
        let h = dst.size[1] / 3;
        ensure!(y0 < y1 && y1 <= h as usize, "Invalid 4:2:0 conversion row band");
        let cb: [f32; 8] = [w as f32, h as f32, 0., 0., 0., 0., 0., 0.];
        unsafe {
            self.ctx
                .UpdateSubresource(&self.constants, 0, None, cb.as_ptr().cast(), 0, 0);
            self.ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                Width: w as f32,
                Height: (h * 3) as f32,
                MaxDepth: 1.,
                ..Default::default()
            }]));
            self.ctx
                .OMSetRenderTargets(Some(&[Some(dst.target.clone())]), None);
            self.ctx.PSSetShader(&s.ps, None);
            let inputs = [
                Some(s.y_read.clone()),
                Some(s.uv_read.clone()),
                None,
                None,
            ];
            self.ctx.PSSetShaderResources(0, Some(&inputs));
            for plane in 0..3u32 {
                let top = (plane * h + y0 as u32) as i32;
                let bottom = (plane * h + y1 as u32) as i32;
                self.ctx
                    .RSSetScissorRects(Some(&[windows::Win32::Foundation::RECT {
                        left: 0,
                        top,
                        right: w as i32,
                        bottom,
                    }]));
                self.ctx.Draw(3, 0);
            }
            let empty: Vec<Option<ID3D11ShaderResourceView>> = vec![None; 16];
            self.ctx.PSSetShaderResources(0, Some(&empty));
            self.ctx.OMSetRenderTargets(None, None);
        }
        Ok(())
    }

    /// Convert the whole uploaded 4:2:0 frame into the 4:4:4 source texture.
    pub fn convert_420_to_444_gpu(&self) -> Result<()> {
        let h = self.textures[0].size[1] / 3;
        self.convert_420_to_444_gpu_band(0, h as usize)
    }

    /// Upload a native 4:2:0 10-bit frame, convert it on the GPU and refresh
    /// the requested 2x output rectangles into P010 `dst`.
    pub fn render_420_p010_rects(
        &self,
        frame420: &[u16],
        dst: &mut [u8],
        out_w: usize,
        out_h: usize,
        rects: &[[u32; 4]],
    ) -> Result<(u64, u64)> {
        self.upload_420(frame420)?;
        self.convert_420_to_444_gpu()?;
        let stats = self.refresh_regions(rects)?;
        self.read_p010_rects(dst, out_w, out_h, rects)?;
        Ok(stats)
    }

    /// Accumulated nanoseconds of [upload, propagate, draw, readback] since
    /// the last call.
    pub fn take_profile(&self) -> [u64; 6] {
        self.prof.replace([0; 6])
    }

    /// Replay the persistent pass graph only where the final result must be
    /// refreshed. `out_rects` are rectangles of the 2x luma result in output
    /// pixels. Backward propagation expands every pass's required region by
    /// that pass's sampling reach; drawing uses a full-canvas viewport plus a
    /// scissor rectangle so SV_Position/uv stay in global coordinates.
    /// Returns (scissor draw calls, rasterized pixels).
    pub fn refresh_regions(&self, out_rects: &[[u32; 4]]) -> Result<(u64, u64)> {
        let t = std::time::Instant::now();
        ensure!(self.planar, "Partial shader rendering requires a planar result");
        if !self.tile_safe || std::env::var_os("STSR_FULL_PASSES").is_some() {
            unsafe {
                for pass in &self.passes {
                    self.draw_one(pass, &[]);
                }
            }
            let full = self.textures[self.result].size;
            return Ok((self.passes.len() as u64, full[0] as u64 * full[1] as u64 / 3));
        }
        let (textures, passes, result) = (&self.textures, &self.passes, self.result);
        let merge_pct: u64 = std::env::var("STSR_MERGE_PCT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let merge_gap: u32 = std::env::var("STSR_MERGE_GAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let out_size = textures[result].size;
        let out_h = out_size[1] as u32 / 3;
        let mut needs: Vec<Vec<[u32; 4]>> = vec![Vec::new(); textures.len()];
        for r in out_rects {
            if r[2] == 0 || r[3] == 0 {
                continue;
            }
            ensure!(
                r[0] + r[2] <= out_size[0] && r[1] + r[3] <= out_h,
                "Shader output rectangle out of range"
            );
            // The planar result stacks Y, U and V as three full-size planes.
            needs[result].push([r[0], r[1], r[2], r[3]]);
            needs[result].push([r[0], out_h + r[1], r[2], r[3]]);
            needs[result].push([r[0], 2 * out_h + r[1], r[2], r[3]]);
        }
        let mut draws: Vec<Vec<[u32; 4]>> = vec![Vec::new(); passes.len()];
        for (pi, pass) in passes.iter().enumerate().rev() {
            let req = std::mem::take(&mut needs[pass.result]);
            if req.is_empty() {
                continue;
            }
            let size = textures[pass.result].size;
            let mut clipped = Vec::with_capacity(req.len());
            for r in req {
                if r[2] == 0 || r[3] == 0 {
                    continue;
                }
                let x1 = (r[0] + r[2]).min(size[0]);
                let y1 = (r[1] + r[3]).min(size[1]);
                if r[0] < x1 && r[1] < y1 {
                    clipped.push([r[0], r[1], x1 - r[0], y1 - r[1]]);
                }
            }
            if clipped.is_empty() {
                continue;
            }
            // Never merge across the stacked Y/U/V planes of the final
            // planar output: each plane maps to its own RGB rectangle.
            let clipped = if pass.kind == PassKind::ToPlanar {
                clipped
            } else {
                merge_draw_rects(
                    clipped,
                    ((size[0] as u64 * size[1] as u64) * merge_pct / 100).max(65_536),
                    merge_gap,
                )
            };
            for &input in &pass.inputs {
                let bsize = textures[input].size;
                for r in &clipped {
                    if let Some(nr) = expand_reach(pass, bsize, *r) {
                        needs[input].push(nr);
                    }
                }
            }
            draws[pi] = clipped;
        }
        let t_draw = std::time::Instant::now();
        if std::env::var_os("STSR_DEBUG_SHADER").is_some() {
            for (pi, pass) in passes.iter().enumerate() {
                if !draws[pi].is_empty() {
                    eprintln!(
                        "shader pass {pi} kind={:?} out={:?} -> {} draws {:?}",
                        pass.kind,
                        textures[pass.result].size,
                        draws[pi].len(),
                        draws[pi]
                    );
                }
            }
        }
        let mut p = self.prof.get();
        p[1] += (t_draw - t).as_nanos() as u64;
        let mut calls = 0u64;
        let mut pixels = 0u64;
        unsafe {
            for (pi, pass) in passes.iter().enumerate() {
                if draws[pi].is_empty() {
                    continue;
                }
                for r in &draws[pi] {
                    calls += 1;
                    pixels += r[2] as u64 * r[3] as u64;
                }
                self.draw_one(pass, &draws[pi]);
            }
        }
        p[2] += t_draw.elapsed().as_nanos() as u64;
        self.prof.set(p);
        Ok((calls, pixels))
    }

    /// Greedy grouping of rectangles into readback-staging-height batches.
    /// Both copy and extract phases derive the identical layout from `rects`.
    fn readback_layout(
        rects: &[[u32; 4]],
        capacity: u32,
    ) -> Result<Vec<(usize, usize, Vec<[u32; 3]>)>> {
        let mut batches = Vec::new();
        let mut begin = 0usize;
        while begin < rects.len() {
            let mut rows: Vec<[u32; 3]> = Vec::new();
            let mut next_row = 0u32;
            let mut end = begin;
            while end < rects.len() {
                let h = rects[end][3];
                if next_row + 3 * h > capacity {
                    break;
                }
                let mut starts = [0u32; 3];
                for slot in starts.iter_mut() {
                    *slot = next_row;
                    next_row += h;
                }
                rows.push(starts);
                end += 1;
            }
            ensure!(end > begin, "P010 rectangle exceeds readback staging height");
            batches.push((begin, end, rows));
            begin = end;
        }
        Ok(batches)
    }

    /// Copy the requested Y/U/V rows of the planar result into the readback
    /// staging texture without mapping it yet. Call `extract_p010_rows` later;
    /// this lets a second renderer queue another frame before the Map blocks.
    pub fn copy_p010_rows(&self, rects: &[[u32; 4]]) -> Result<()> {
        ensure!(self.planar, "P010 readback requires a planar result");
        let tex = self
            .readback
            .as_ref()
            .context("Missing planar readback staging")?;
        let out_size = self.textures[self.result].size;
        let ow = out_size[0];
        let oh = out_size[1] / 3;
        for r in rects {
            ensure!(
                r[0] % 2 == 0 && r[1] % 2 == 0 && r[2] % 2 == 0 && r[3] % 2 == 0
                    && r[0] + r[2] <= ow && r[1] + r[3] <= oh,
                "P010 rectangle must be even-aligned and inside the frame"
            );
        }
        let batches = Self::readback_layout(rects, oh * 6)?;
        unsafe {
            for (begin, end, rows) in &batches {
                for k in *begin..*end {
                    let r = rects[k];
                    let starts = rows[k - begin];
                    for plane in 0..3u32 {
                        let source_y = plane * oh + r[1];
                        let bx = D3D11_BOX {
                            left: r[0],
                            top: source_y,
                            front: 0,
                            right: r[0] + r[2],
                            bottom: source_y + r[3],
                            back: 1,
                        };
                        self.ctx.CopySubresourceRegion(
                            tex,
                            0,
                            0,
                            starts[plane as usize],
                            0,
                            &self.textures[self.result].tex,
                            0,
                            Some(&bx),
                        );
                    }
                }
            }
            // Submit this device's queued convert/draw/copy commands now so
            // the GPU can run them while the other renderer's staging Map
            // blocks and extracts the previous frame.
            self.ctx.Flush();
        }
        Ok(())
    }

    /// Map the staging texture prepared by `copy_p010_rows` (batch by batch)
    /// and write the P010 rectangles into `dst`. Chroma uses a 2x2 box average
    /// of the 4:4:4 planar result; luma is copied with four packed u16 lanes
    /// shifted by 6 at a time (values are already clamped to 10 bits).
    pub fn extract_p010_rows(
        &self,
        dst: &mut [u8],
        out_w: usize,
        out_h: usize,
        rects: &[[u32; 4]],
    ) -> Result<()> {
        ensure!(self.planar, "P010 readback requires a planar result");
        ensure!(dst.len() == out_w * out_h * 3, "P010 output buffer shape mismatch");
        ensure!(
            self.textures[self.result].size == [out_w as u32, out_h as u32 * 3],
            "Planar result shape mismatch"
        );
        let tex = self
            .readback
            .as_ref()
            .context("Missing planar readback staging")?;
        let batches = Self::readback_layout(rects, out_h as u32 * 6)?;
        for (begin, end, rows) in &batches {
            let t_batch = std::time::Instant::now();
            unsafe {
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.ctx.Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
                let t_extract = std::time::Instant::now();
                let mut p = self.prof.get();
                p[3] += (t_extract - t_batch).as_nanos() as u64;
                let base_addr = mapped.pData as usize;
                let pitch = mapped.RowPitch as usize;
                let dst_addr = dst.as_mut_ptr() as usize;
                let nrect = *end - *begin;
                let workers = std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(4)
                    .clamp(1, 4)
                    .min(nrect.max(1));
                let batch_rects = &rects[*begin..*end];
                let rows_ref: &[[u32; 3]] = rows;
                // Rectangles in a plan are disjoint, so each worker owns a
                // disjoint set of destination P010 pixels.
                std::thread::scope(|scope| {
                    for tid in 0..workers {
                        let lo = tid * nrect / workers;
                        let hi = (tid + 1) * nrect / workers;
                        if lo >= hi {
                            continue;
                        }
                        let my_rects = &batch_rects[lo..hi];
                        let my_rows = &rows_ref[lo..hi];
                        scope.spawn(move || {
                            let base = base_addr as *const u8;
                            let row_u16 =
                                |row: usize| -> *const u16 { base.add(row * pitch).cast::<u16>() };
                            let dst_u16 = dst_addr as *mut u16;
                            let dst_u32 = dst_addr as *mut u32;
                            let luma_words = out_w * out_h;
                            let cw = out_w / 2;
                            for (r, starts) in my_rects.iter().zip(my_rows) {
                                let (ox, oy, rw, rh) = (
                                    r[0] as usize,
                                    r[1] as usize,
                                    r[2] as usize,
                                    r[3] as usize,
                                );
                                for i in 0..rh {
                                    let src =
                                        slice::from_raw_parts(row_u16(starts[0] as usize + i), rw);
                                    let drow = slice::from_raw_parts_mut(
                                        dst_u16.add((oy + i) * out_w + ox),
                                        rw,
                                    );
                                    let mut k = 0usize;
                                    while k + 4 <= rw {
                                        let s =
                                            (src.as_ptr().add(k) as *const u64).read_unaligned();
                                        (drow.as_mut_ptr().add(k) as *mut u64)
                                            .write_unaligned(s.wrapping_shl(6));
                                        k += 4;
                                    }
                                    while k < rw {
                                        drow[k] = src[k] << 6;
                                        k += 1;
                                    }
                                }
                                for cy in 0..rh / 2 {
                                    let u0 = row_u16(starts[1] as usize + 2 * cy);
                                    let u1 = row_u16(starts[1] as usize + 2 * cy + 1);
                                    let v0 = row_u16(starts[2] as usize + 2 * cy);
                                    let v1 = row_u16(starts[2] as usize + 2 * cy + 1);
                                    for cx in 0..rw / 2 {
                                        let (x0, x1) = (2 * cx, 2 * cx + 1);
                                        let avg = |a: *const u16, b: *const u16| -> u32 {
                                            (*a.add(x0) as u32
                                                + *a.add(x1) as u32
                                                + *b.add(x0) as u32
                                                + *b.add(x1) as u32
                                                + 2)
                                                / 4
                                        };
                                        let u = avg(u0, u1);
                                        let v = avg(v0, v1);
                                        *dst_u32.add(
                                            luma_words / 2 + (oy / 2 + cy) * cw + (ox / 2 + cx),
                                        ) = (u << 6) | ((v << 6) << 16);
                                    }
                                }
                            }
                        });
                    }
                });
                self.ctx.Unmap(tex, 0);
                p[4] += t_extract.elapsed().as_nanos() as u64;
                self.prof.set(p);
            }
        }
        Ok(())
    }

    /// Extract the refreshed 4:4:4 planar result into P010 rectangles of a
    /// full-size P010 frame buffer (copy + extract in one blocking call).
    pub fn read_p010_rects(
        &self,
        dst: &mut [u8],
        out_w: usize,
        out_h: usize,
        rects: &[[u32; 4]],
    ) -> Result<()> {
        self.copy_p010_rows(rects)?;
        self.extract_p010_rows(dst, out_w, out_h, rects)
    }

    /// Upload a new source frame, refresh `rects` (2x luma coordinates) and
    /// write the resulting P010 patches into `dst`.
    pub fn render_p010_rects(
        &self,
        frame: &[u16],
        dst: &mut [u8],
        out_w: usize,
        out_h: usize,
        rects: &[[u32; 4]],
    ) -> Result<(u64, u64)> {
        self.upload_planar(frame)?;
        let stats = self.refresh_regions(rects)?;
        self.read_p010_rects(dst, out_w, out_h, rects)?;
        Ok(stats)
    }

    /// Draw one pass into a full-size viewport restricted by the scissor
    /// rectangles. Empty `regions` means the whole target.
    unsafe fn draw_one(&self, pass: &Pass, regions: &[[u32; 4]]) {
        let c = &self.ctx;
        let dst = &self.textures[pass.result];
        unsafe {
            c.UpdateSubresource(
                &self.constants,
                0,
                None,
                pass.constants.as_ptr().cast(),
                0,
                0,
            );
            c.RSSetViewports(Some(&[D3D11_VIEWPORT {
                Width: dst.size[0] as f32,
                Height: dst.size[1] as f32,
                MaxDepth: 1.,
                ..Default::default()
            }]));
            c.OMSetRenderTargets(Some(&[Some(dst.target.clone())]), None);
            let inputs: Vec<_> = pass
                .inputs
                .iter()
                .map(|&i| Some(self.textures[i].read.clone()))
                .collect();
            c.PSSetShaderResources(0, Some(&inputs));
            c.PSSetShader(&pass.ps, None);
            if regions.is_empty() {
                c.RSSetScissorRects(Some(&[windows::Win32::Foundation::RECT {
                    left: 0,
                    top: 0,
                    right: dst.size[0] as i32,
                    bottom: dst.size[1] as i32,
                }]));
                c.Draw(3, 0);
            } else {
                // D3D11 only honours the first scissor rectangle per draw on
                // this path, so issue one scissored draw per dirty rectangle.
                for r in regions {
                    c.RSSetScissorRects(Some(&[windows::Win32::Foundation::RECT {
                        left: r[0] as i32,
                        top: r[1] as i32,
                        right: (r[0] + r[2]) as i32,
                        bottom: (r[1] + r[3]) as i32,
                    }]));
                    c.Draw(3, 0);
                }
            }
            let empty: Vec<Option<ID3D11ShaderResourceView>> = vec![None; 16];
            c.PSSetShaderResources(0, Some(&empty));
            c.OMSetRenderTargets(None, None);
        }
    }

    fn draw(&self, data: &[u8], pitch: u32, slot: usize) -> Result<()> {
        let src = &self.textures[0];
        ensure!(
            data.len() == pitch as usize * src.size[1] as usize,
            "Texture input size"
        );
        let c = &self.ctx;
        unsafe {
            let timing = self.timing.get(slot);
            if let Some(q) = timing {
                c.Begin(&q.disjoint);
                c.End(&q.marks[0]);
            }
            c.UpdateSubresource(&src.tex, 0, None, data.as_ptr().cast(), pitch, 0);
            let empty: Vec<Option<ID3D11ShaderResourceView>> = vec![None; 16];
            for (i, pass) in self.passes.iter().enumerate() {
                if let Some(q) = timing {
                    if i == 1 {
                        c.End(&q.marks[1]);
                    }
                    if i == self.passes.len() - 1 {
                        c.End(&q.marks[2]);
                    }
                }
                let dst = &self.textures[pass.result];
                c.UpdateSubresource(
                    &self.constants,
                    0,
                    None,
                    pass.constants.as_ptr().cast(),
                    0,
                    0,
                );
                c.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    Width: dst.size[0] as f32,
                    Height: dst.size[1] as f32,
                    MaxDepth: 1.,
                    ..Default::default()
                }]));
                c.OMSetRenderTargets(Some(&[Some(dst.target.clone())]), None);
                let inputs: Vec<_> = pass
                    .inputs
                    .iter()
                    .map(|&i| Some(self.textures[i].read.clone()))
                    .collect();
                c.PSSetShaderResources(0, Some(&inputs));
                c.PSSetShader(&pass.ps, None);
                c.RSSetScissorRects(Some(&[windows::Win32::Foundation::RECT {
                    left: 0,
                    top: 0,
                    right: dst.size[0] as i32,
                    bottom: dst.size[1] as i32,
                }]));
                c.Draw(3, 0);
                c.PSSetShaderResources(0, Some(&empty));
                c.OMSetRenderTargets(None, None);
            }
            let target = &self.textures[self.result];
            c.CopyResource(&self.staging[slot], &target.tex);
            if let Some(q) = timing {
                c.End(&q.marks[3]);
                c.End(&q.disjoint);
            }
            if self.planar {
                c.Flush();
            }
        }
        Ok(())
    }
}
