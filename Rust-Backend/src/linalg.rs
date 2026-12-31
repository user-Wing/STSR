//! D3D12 Agility 1.621，预录两份计算列表。普通帧和 P010 共用卷积与颜色变换。
use crate::{
    Args, compact,
    video::{Decoder, Output, Source},
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    mem::ManuallyDrop,
    ptr, slice,
    time::Instant,
};
use windows::{
    Win32::{
        Foundation::HANDLE,
        Graphics::{
            Direct3D::D3D_FEATURE_LEVEL_12_0,
            Direct3D12::*,
            Dxgi::{CreateDXGIFactory1, IDXGIFactory1},
        },
    },
    core::{Interface, s},
};

pub(crate) fn buffer(
    dev: &ID3D12Device,
    size: usize,
    kind: D3D12_HEAP_TYPE,
    shared: bool,
) -> Result<ID3D12Resource> {
    let (flags, state) = match kind {
        D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_GPU_UPLOAD => {
            (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)
        }
        D3D12_HEAP_TYPE_READBACK => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST),
        _ => (
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    };
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    desc.SampleDesc.Count = 1;
    let mut resource = None;
    unsafe {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            },
            if shared {
                D3D12_HEAP_FLAG_SHARED
            } else {
                D3D12_HEAP_FLAG_NONE
            },
            &desc,
            state,
            None,
            &mut resource,
        )?;
    }
    resource.context("D3D12 buffer")
}

fn map(b: &ID3D12Resource) -> Result<*mut u8> {
    let mut data = ptr::null_mut();
    unsafe {
        b.Map(0, None, Some(&mut data))?;
    }
    Ok(data.cast())
}

fn transition(
    list: &ID3D12GraphicsCommandList,
    b: &ID3D12Resource,
    from: D3D12_RESOURCE_STATES,
    to: D3D12_RESOURCE_STATES,
) {
    unsafe {
        let mut barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(b.clone())),
                    Subresource: 0,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(slice::from_ref(&barrier));
        ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

struct Slot {
    _input: ID3D12Resource,
    _readback: ID3D12Resource,
    upload: *mut u8,
    data: *const u8,
    cmd: ID3D12CommandList,
}

struct Work {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    sent: u64,
}
impl Work {
    fn wait(&self, value: u64) -> Result<()> {
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, HANDLE::default())?;
            }
            ensure!(
                self.fence.GetCompletedValue() != u64::MAX,
                "D3D12 device removed"
            );
        }
        Ok(())
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = self.wait(self.sent);
    }
}

pub fn run(opt: &Args, source: &Source, start: Instant) -> Result<()> {
    let model = opt.model.as_ref().context("--linalg requires --model")?;
    let pack = if super::ext(model) == "compact" {
        model.clone()
    } else {
        compact::key(model)?.with_extension("compact")
    };
    let bytes = fs::read(&pack).with_context(|| pack.display().to_string())?;
    ensure!(
        matches!(
            format!("{:x}", Sha256::digest(&bytes)).as_str(),
            "ef14c396c590246e928578b70223248cd292e68cb6dac180f9fb9ca6b9b53fea"
                | "2b9ab1ca55ad91f6b838ecff83860943bcd50253223317beedb177610bbf3ff6"
        ),
        "Unverified LinAlg weights"
    );
    let net = compact::Weights::parse(&bytes, Some(opt.scale.unwrap_or(2)))?;
    let (w, h) = (source.w, source.h);
    let p010 = opt.p010 || opt.av1_nvenc;
    ensure!(!opt.y412 || opt.depth == 12, "Y412 requires --depth 12");
    ensure!(
        opt.half() && net.scale == 2 && (!p010 || opt.depth == 10),
        "LinAlg requires 2x, mixed precision and 10/12-bit (P010: 10-bit)"
    );
    ensure!(
        w.is_multiple_of(16) && h.is_multiple_of(8) && w * h <= 1920 * 1080,
        "LinAlg needs width multiple of 16, height multiple of 8, up to 2073600 pixels"
    );
    let root = std::env::current_exe()?.parent().unwrap().to_owned();
    let path = if root.join("tools/linalg").is_dir() {
        root.join("tools/linalg")
    } else {
        root.join("linalg")
    };
    let ch = net.channels;
    let params = bytemuck::cast_slice::<_, u8>(&net.p);
    let weights: Vec<_> = net.w.iter().copied().map(half::f16::from_f32).collect();
    let weights = bytemuck::cast_slice::<_, u8>(&weights);
    let in_bytes = w * h * 6;
    let out_bytes = w
        * h
        * 4
        * if opt.y412 {
            8
        } else if p010 {
            3
        } else {
            6
        };
    let read_bytes = if opt.av1_nvenc { 0 } else { out_bytes };
    let profile = std::env::var_os("FUI_PROFILE").is_some();

    unsafe {
        let dxgi: IDXGIFactory1 = CreateDXGIFactory1()?;
        let adapter = dxgi.EnumAdapters1(opt.adapter as u32)?;
        let info = adapter.GetDesc1()?;
        let mut sdk: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut sdk)?;
        let factory: ID3D12DeviceFactory = sdk
            .context("Agility SDK")?
            .CreateDeviceFactory(621, s!(".\\linalg\\"))?;
        let mut dev: Option<ID3D12Device> = None;
        factory.CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev)?;
        let dev = dev.context("D3D12 device")?;
        // 1.621: D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT = 77, TIER_1_0 = 0x10.
        let mut tier = 0u32;
        dev.CheckFeatureSupport(D3D12_FEATURE(77), ptr::from_mut(&mut tier).cast(), 4)
            .context("Driver does not expose D3D12 LinAlg")?;
        ensure!(tier >= 0x10, "LinAlg tier 1.0 required");
        let name = String::from_utf16_lossy(&info.Description);
        eprintln!(
            "D3D12 LinAlg tier={tier:#x} {} FP16/32 {w}x{h} channels={ch} layers={} 2x",
            name.trim_end_matches('\0'),
            net.layers
        );
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
        let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let freq = queue.GetTimestampFrequency()? as f64;
        let mut queries: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 7,
                ..Default::default()
            },
            &mut queries,
        )?;
        let queries = queries.context("D3D12 query heap")?;
        let allocator: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let load = |stage: &str| fs::read(path.join(format!("{stage}{ch}.dxil")));
        let root: ID3D12RootSignature = dev.CreateRootSignature(0, &load("head")?)?;
        let mut pipelines = Vec::<ID3D12PipelineState>::new();
        for stage in ["head", "conv", "last", "tail"] {
            let code = load(stage)?;
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            let pipeline = dev.CreateComputePipelineState(&desc);
            ManuallyDrop::drop(&mut desc.pRootSignature);
            pipelines.push(pipeline.with_context(|| format!("Compile {stage}{ch}"))?);
        }
        let gpu = D3D12_HEAP_TYPE_DEFAULT;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        let direct = dev
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                ptr::from_mut(&mut options).cast(),
                size_of_val(&options) as u32,
            )
            .is_ok()
            && options.GPUUploadHeapSupported.as_bool();
        let host = if direct {
            D3D12_HEAP_TYPE_GPU_UPLOAD
        } else {
            D3D12_HEAP_TYPE_UPLOAD
        };
        let input = if direct {
            None
        } else {
            Some(buffer(&dev, in_bytes, gpu, false)?)
        };
        eprintln!("GPU upload heap: {direct}");
        let results = (0..if opt.av1_nvenc { 2 } else { 1 })
            .map(|_| buffer(&dev, out_bytes, gpu, opt.av1_nvenc))
            .collect::<Result<Vec<_>>>()?;
        let striped = ch == 32;
        let plane = (w + 2) * (if striped { 65 } else { h + 2 }) * ch * 2;
        let features = buffer(
            &dev,
            plane * if striped { net.layers } else { 2 },
            gpu,
            false,
        )?;
        // 保留上一块的末五行，56 行新数据在 64 行的循环缓冲区内不会覆盖它们。
        let stripe = if striped { 56 } else { h };
        let coeff = buffer(&dev, weights.len() + params.len(), host, false)?;
        let mapped = map(&coeff)?;
        ptr::copy_nonoverlapping(weights.as_ptr(), mapped, weights.len());
        ptr::copy_nonoverlapping(params.as_ptr(), mapped.add(weights.len()), params.len());
        coeff.Unmap(0, None);
        let mut slots = Vec::new();
        let last = net.layers - 1;
        for index in 0..2 {
            let result = &results[index % results.len()];
            let upload = buffer(&dev, in_bytes, host, false)?;
            let readback = buffer(&dev, read_bytes + 56, D3D12_HEAP_TYPE_READBACK, false)?;
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            let stamp = |i| {
                if profile {
                    list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, i)
                }
            };
            stamp(0);
            if let Some(input) = &input {
                list.CopyBufferRegion(input, 0, &upload, 0, in_bytes as u64);
                transition(
                    &list,
                    input,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
            }
            list.SetComputeRootSignature(&root);
            list.SetComputeRootShaderResourceView(
                1,
                input.as_ref().unwrap_or(&upload).GetGPUVirtualAddress(),
            );
            list.SetComputeRootShaderResourceView(2, coeff.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(
                3,
                coeff.GetGPUVirtualAddress() + weights.len() as u64,
            );
            list.SetComputeRootUnorderedAccessView(6, result.GetGPUVirtualAddress());
            let constants = [
                w as u32,
                h as u32,
                0,
                last as u32,
                opt.depth as u32,
                if opt.y412 { 2 } else { p010 as u32 },
            ];
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            stamp(1);
            // 每层落后四行，3x3 的底部相邻行已计算。保留前一块最末五行。
            let lag = if striped { 4 } else { 0 };
            for start in (0..h + (last + 1) * lag).step_by(stripe) {
                for layer in 0..=last + 1 {
                    let lo = start.saturating_sub(layer * lag);
                    let hi = (start + stripe).saturating_sub(layer * lag).min(h);
                    if hi <= lo {
                        continue;
                    }
                    let rows = hi - lo;
                    list.SetComputeRoot32BitConstant(0, lo as u32, 6);
                    let (ps, y, z) = if layer == 0 {
                        (0, rows, 1)
                    } else if layer == last + 1 {
                        (3, rows / 4, 1)
                    } else if layer == last && ch == 64 {
                        (2, rows / 4, 3)
                    } else {
                        (if layer == last { 2 } else { 1 }, rows / 4, ch / 32)
                    };
                    let base = features.GetGPUVirtualAddress();
                    let src = if striped {
                        layer.saturating_sub(1)
                    } else {
                        layer % 2
                    };
                    let dst = if striped {
                        layer.min(last)
                    } else {
                        1 - layer % 2
                    };
                    list.SetComputeRootUnorderedAccessView(4, base + (src * plane) as u64);
                    list.SetComputeRootUnorderedAccessView(5, base + (dst * plane) as u64);
                    list.SetComputeRoot32BitConstant(0, layer as u32, 2);
                    list.SetPipelineState(&pipelines[ps]);
                    list.Dispatch(w as u32 / 16, y as u32, z as u32);
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        ..Default::default()
                    }]);
                    if hi < h {
                        continue;
                    }
                    if layer == 0 {
                        stamp(2)
                    } else if layer >= last - 1 {
                        stamp((layer + 4 - last) as u32)
                    }
                }
            }
            if opt.av1_nvenc {
                transition(
                    &list,
                    result,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                );
            } else {
                transition(
                    &list,
                    result,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                list.CopyBufferRegion(&readback, 0, result, 0, out_bytes as u64);
            }
            stamp(6);
            if profile {
                list.ResolveQueryData(
                    &queries,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    7,
                    &readback,
                    read_bytes as u64,
                );
            }
            list.Close()?;
            slots.push(Slot {
                upload: map(&upload)?,
                data: map(&readback)?,
                _input: upload,
                _readback: readback,
                cmd: list.cast()?,
            });
        }

        let mut encoder = if opt.av1_nvenc {
            Some(crate::nvenc::Encoder::open(
                &path, &dev, &results, source, opt,
            )?)
        } else {
            None
        };
        let mut work = Work {
            queue,
            fence,
            sent: 0,
        };
        let mut decoder = Decoder::start(opt, source, None, 1)?;
        let mut out = io::stdout();
        let mut y4m = if p010 || opt.y412 {
            None
        } else {
            Some(Output::new(io::stdout(), source, 2, 1, opt, false)?)
        };
        let mut received = 0;
        loop {
            let frame = if work.sent < opt.frames.unwrap_or(u64::MAX) {
                decoder.read_yuv()?
            } else {
                None
            };
            if let Some(data) = frame {
                ensure!(data.len() * 2 == in_bytes, "Bad input size");
                let slot = &slots[work.sent as usize % 2];
                ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), slot.upload, in_bytes);
                work.queue.ExecuteCommandLists(&[Some(slot.cmd.clone())]);
                work.queue.Signal(&work.fence, work.sent + 1)?;
                work.sent += 1;
                if work.sent == 1 {
                    continue;
                }
            }
            if received == work.sent {
                break;
            }
            let slot = &slots[received as usize % 2];
            work.wait(received + 1)?;
            if profile {
                let times = slice::from_raw_parts(slot.data.add(read_bytes).cast::<u64>(), 7);
                let ms = |a: usize, b: usize| (times[b] - times[a]) as f64 * 1000. / freq;
                if striped {
                    eprintln!(
                        "GPU upload={:.3} readback={:.3} net={:.3} ms",
                        ms(0, 1),
                        ms(5, 6),
                        ms(1, 5)
                    )
                } else {
                    eprintln!(
                        "GPU upload={:.3} head={:.3} body={:.3} last={:.3} tail={:.3} readback={:.3} net={:.3} ms",
                        ms(0, 1),
                        ms(1, 2),
                        ms(2, 3),
                        ms(3, 4),
                        ms(4, 5),
                        ms(5, 6),
                        ms(1, 5)
                    );
                }
            }
            if let Some(enc) = &mut encoder {
                enc.send((received % 2) as i32)?;
            } else if let Some(output) = &mut y4m {
                output.send_yuv(slice::from_raw_parts(
                    slot.data.cast::<u16>(),
                    out_bytes / 2,
                ))?;
            } else {
                out.write_all(slice::from_raw_parts(slot.data, out_bytes))?;
            }
            received += 1;
            if frame.is_none() {
                break;
            }
        }
        ensure!(received > 0, "No frames decoded");
        if let Some(enc) = &mut encoder {
            enc.send(-1)?;
        }
        out.flush()?;
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "frames={received} elapsed={elapsed:.3}s fps={:.2}",
            received as f64 / elapsed
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[test]
    fn vulkan_output_options() {
        let base = ["enhance", "--input", "v.mkv", "--model", "m", "--av1-nvenc"];
        let opt = Args::try_parse_from(base).unwrap();
        assert!(opt.av1_nvenc && !opt.linalg);
        let pair = Args::try_parse_from(base.into_iter().chain(["--rife", "r.pkl"])).unwrap();
        assert_eq!(pair.order, crate::Order::RifeFirst);
        assert!(pair.validate().is_ok());
        let hdr = Args::try_parse_from(base.into_iter().chain(["--hdr-peak", "650"])).unwrap();
        assert!(hdr.validate().is_err());
        for bad in [
            &["--tile", "128"][..],
            &["--linalg", "--rife", "r.pkl"],
            &["--plain"],
            &["--p010"],
            &["--y412"],
            &["--preview-file", "probe.y4m"],
        ] {
            assert!(Args::try_parse_from(base.into_iter().chain(bad.iter().copied())).is_err());
        }
    }

    #[test]
    fn reject_incompatible_output() {
        for bad in [
            vec!["--av1-nvenc"],
            vec!["--linalg", "--rife", "r.pkl"],
            vec!["--linalg", "--y412", "--p010"],
            vec!["--linalg", "--av1-nvenc", "--p010"],
            vec!["--linalg", "--av1-nvenc", "--nvenc-preset", "8"],
        ] {
            assert!(
                Args::try_parse_from(["enhance", "--input", "v.mkv"].into_iter().chain(bad))
                    .is_err()
            );
        }
        // --p010 no longer requires --model at clap parse time because the
        // pure-shader STSR path supplies its own shader; validation still
        // rejects it when neither --model nor --stsr-shader is present.
        let p010 = Args::try_parse_from(["enhance", "--input", "v.mkv", "--p010"]).unwrap();
        assert!(p010.validate().is_err());
    }
}
