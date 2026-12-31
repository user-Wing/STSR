# 4070 Laptop 的 2× 增强与 AV1 压制

2026-12-26，AgentDock-PC，NVIDIA GeForce RTX 4070 Laptop 8 GB，驱动 635.05。D3D12 LinAlg Tier 1.0、Shader Model 6.10、GPU upload heap 均可用。RealESR 用 `realesr-animevideov3.pth`，MoeSR 用 `moesr-50k.glsl`，复用按源文件散列生成的离线权重。生产推理由 Rust 调用 D3D12，不依赖 TensorRT、ONNX 或 Python。

## 在 PC 上使用

打开 `%LOCALAPPDATA%\3fui-rs-extend\LinAlg-20261226\freeui.exe`，进入「参数面板 → 预设管理 → 本机预设」。选中下列一个预设，再将视频加入队列。两个预设都输出到源文件夹，使用 AV1 NVENC P4、VBR CQ28、10 位 4:2:0、MKV、音轨复制。原便携版 3FUI 保留。该目录使用 PC 已有的 FFmpeg 和 RealESR 原模型。

| 预设 | 输出后缀 | 48 帧合成样片 |
|---|---|---|
| LinAlg - MoeSR 50K 2x - AV1 P4 | `_MoeSR_2x.mkv` | [MoeSR](runs/4070-demo-moe.mkv) |
| LinAlg - RealESR AnimeVideoV3 2x - AV1 P4 | `_RealESR_2x.mkv` | [RealESR](runs/4070-demo-real.mkv) |

另从部署目录的两份 JSON 读取实际参数，分别调用安装好的增强器和 FFmpeg。[各 50 帧的回读记录](runs/4070-profiles.log)确认了 4K、10 位、居中色度和 FLAC 音轨。

也可在「视频超分 → 超分参数 → 计算设备」依次开启「D3D12 LinAlg 2×」和「AV1 NVENC 显存直连」。切换模型会重置这两个开关。MoeSR 选原生倍率，AnimeVideoV3 明确选 2×。中间位深选 10，精度自动，分块自动，关闭普通核、补帧和额外视频滤镜。参数总览应出现 `--linalg --av1-nvenc`，FFmpeg 端用 `-c:v copy`。只开 LinAlg 时可用 10/12 位 Y4M 交给其他编码器。直连关闭实时监看和 B 帧。

当前仅验证上述两个权重包、2×、逐行 SDR 恒定帧率、方形像素。输入宽必须是 16 的倍数，高是 8 的倍数，总像素数不超过 2,073,600。直连要求支持 AV1 10 位的 NVIDIA 设备，FFmpeg CUDA 和 DXGI 必须匹配同一显卡。设备号 `--adapter` 按 DXGI 枚举，PC 为 0。LinAlg 不可用或参数不兼容时会报错。780M、3×/4×、FP32、16 位及补帧继续走原路径。RealHatGAN 本轮没有改动。

## 1080p → 4K 实测

输入为 [240 帧合成 HEVC](runs/hd-hevc10.mkv)，1920×1080、24000/1001 fps、yuv420p10le、BT.709 有限范围。长样本循环同一片源，音轨为 48 kHz 双声道静音 FLAC。以下按进程外墙钟计时，含启动、探测、软件解码、升到 yuv444p16le、增强、输出及退出。每项为独立运行，GPU 频率和其他负载会变化。样本不足以预测任意实拍、动画片源或数小时散热表现。

### RealESR 的 CPU 交付

同一份 PTH、同一段 120 帧。CPU 管道由独立进程以 1 MiB 缓冲读取至 EOF，校验总字节数。Y412 共 7,962,624,000 字节。空设备测试仍有 GPU → CPU 读回，省去下游进程取走全部字节的成本。

| 路径 | 输出 | 秒 | 帧/秒 |
|---|---|---:|---:|
| 原 Vulkan，CPU 管道 | 10 位 4:4:4 | 25.3713 | 4.730 |
| LinAlg，CPU 管道 | 10 位 4:4:4 | 11.9812 | **10.016** |
| LinAlg，CPU 管道 | 12 位 Y412 | 12.3830 | **9.691** |
| LinAlg，空设备 | 12 位 Y412 | 10.4085 | 11.529 |
| LinAlg，空设备 | 10 位 4:4:4 | 10.2601 | 11.696 |
| LinAlg，空设备 | 12 位 4:4:4 | 10.5044 | 11.424 |

[管道计时与字节数](runs/4070-cpu-read.log) · [空设备与直连](runs/4070-finalbench.log) · [旧核 8 帧短测](runs/4070-base.log)。同配置 CPU 10 位管道提升约 2.12 倍。Y412 在外部接收端完整读走数据时超过 9 帧/秒。

另用 TensorRT 10.12.0.36 搭建相同 18 层卷积及 PReLU，batch 1、FP16、1080p 随机 RGB 常驻显存，输出 48 通道残差。保留原计划，在非默认 CUDA 流预热 8 次，每组 24 帧，四组 **10.582–10.688 帧/秒**。该测试仅含网络，未计解码、重排、加残差、4× 转 2×、YUV 转换或读回。结果用于估计这个网络的计算成本，不能直接推算 TensorRT 整条管道的吞吐。[原计划复测](runs/4070-trt-cached.log) · [重新构建](runs/4070-trt-stream.log) · [初测默认流](runs/4070-trt.log)

### AV1 NVENC 输出

增强器将 4K P010 放在显存中，经 CUDA 设备内复制给 FFmpeg 的硬件帧池。IVF 行只保存编码器输出。MKV 行用 GPUI 的 `Plan::new` 和 `Plan::run`，计入 FLAC 复制、封装、保存及 ffprobe 格式检查，不含桌面窗口启动与事后的全片解码检查。测试执行于 PC 上的宿主测试进程，未操作远端桌面窗口。

| 模型 | 路径 | 帧数 | 墙钟秒数 | 帧/秒 |
|---|---|---:|---:|---:|
| RealESR | P010 经 CPU 管道 → P4 IVF | 120 | 11.4307 | 10.498 |
| RealESR | P4 直连 IVF | 120 | 10.4268 | 11.509 |
| RealESR | [P4 直连 MKV](runs/4070-host-anime.log) | 240 | 20.7301 | **11.577** |
| MoeSR | P010 经 CPU 管道 → P4 IVF | 960 | 12.8592 | 74.655 |
| MoeSR | P1 直连 IVF | 960 | 9.7772 | 98.187 |
| MoeSR | P4 直连 IVF | 960 | 9.7493 / 9.7229 | **98.469 / 98.736** |
| MoeSR | P7 直连 IVF | 960 | 10.7795 | 89.058 |
| MoeSR | [P4 直连 MKV](runs/4070-host-960.log) / [复测](runs/4070-host-repeat.log) | 960 | 11.0285 / 10.5134 | 87.047 / 91.312 |
| MoeSR | [P4 直连 MKV](runs/4070-host-sustained.log) | 3,840 | 38.3269 | **100.191** |

[直连两轮](runs/4070-pilot.log) · [各档数据](runs/4070-finalbench.log) · [同参数 CPU 管道和包核验](runs/4070-cpu-pipe.log)。短片受到 CUDA、设备和编码器启动耗时影响。实测 960 帧的 MKV 有一轮低于 90 帧/秒。完整解码回读长片 3,840 帧、160.160 秒，RealESR 240 帧、10.010 秒，均为 3840×2160、AV1 Main、yuv420p10le、BT.709 有限范围、居中色度。960 帧 MKV 的 FLAC 复制前后 SHA-256 一致。

**编码器瓶颈取决于预设。** 同设备用 32 帧 4K P010 上传到 CUDA 后循环 30 轮，只做 AV1 编码到空设备，P4 约 162.13 帧/秒，P7 约 95.42 帧/秒。[编码器对照](runs/4070-solo.log)。该测试用重复画面，仅作参考。MoeSR 的计算与 P010 转换不接编码器约 8.44 ms，接 P4 约 9.38 ms，接 P7 约 9.81 ms。P4 受增强和数据供应限制，换 P1 收益很小。P7 已接近独立编码速度，未证明 NVENC 是唯一瓶颈。

**核对颜色与顺序。** 裸 P010 要在 FFmpeg 的 `-i` 前声明 `-colorspace bt709 -color_range tv -color_primaries bt709 -color_trc bt709 -chroma_sample_location center`，并用 `-noauto_conversion_filters` 阻止额外转换。初次漏标输入的[对照及成片回读](runs/4070-framecheck.log)出现色值偏差。纠正后每个模型 25 帧的解码结果均[逐帧一致](runs/4070-confirm.log)。再把同参数 CPU 管道与直连的 AV1 包逐个对齐，MoeSR 960/960、RealESR 120/120 的数据散列和 PTS 一致。[早期未对齐参数的试验](runs/4070-bench02.log)及[一次负载异常的 180 帧试验](runs/4070-bench01.log)不用于上表的同条件比较。

## 编码前精度

使用 [离线核验脚本](tools/verify_linalg.py)，同一 YUV444P16 解码结果、权重和尺寸，独立执行 PyTorch CPU FP32 卷积、PReLU、重排、残差、缩放、BT.709 转换和目标量化。所有实际存储的 Y/U/V 样本合并计算逐帧 MSE，峰值为 1023 或 4095。P010 先对 2×2 色度求均值再量化。Y412 剥离常量 Alpha，另检查位对齐。判定线为编码前逐帧 PSNR ≥ 60 dB。

| 1080p 合成首帧 → 4K | 10 位 4:4:4 | 12 位 4:4:4 | P010 | Y412 |
|---|---:|---:|---:|---:|
| MoeSR 50K | 75.759 | 79.623 | 76.684 | 79.623 |
| RealESR AnimeVideoV3 | 69.610 | 74.158 | 69.684 | 74.158 |

[1080p 逐项记录](runs/4070-psnr-hd.log) · [另测 192×128 三帧](runs/4070-psnr-small.log)，小图最低 71.760 dB。以上结果对应已测的编码前样本。未将有损 AV1 文件或其他片源算作通过 60 dB 验收。

## 实现

- [Rust 设备与调度](src/linalg.rs)预录两份命令列表，双缓冲提交，按 fence 回收。支持时直接写 GPU upload heap。FFmpeg 软件解码和 16 位升采样仍在 CPU，省去的是增强后 4K 帧回到 CPU 再次上传的往返。
- [计算着色器](shaders/linalg.hlsl)参考 [VS Renderer](https://github.com/user-Wing/VS-Renderer-GUI) 的波矩阵布局，使用 16×16×16 FP16 乘法和 FP32 累加。RealESR 全帧计算，复用纵向邻域，末层只算 48 通道。4× 重排与 2× 双三次缩放合并在共享内存里。MoeSR 每层独立使用 64 行环形缓冲，每次推进 56 行，相邻层错开 4 行保留卷积邻域。
- [Rust 编码端](src/nvenc.rs)按需加载 [FFmpeg/CUDA 桥](native/nvenc.cpp)。两块 D3D12 P010 资源导入同一显卡的 CUDA 上下文，复制到硬件帧池后复用槽位。只把压缩视频包传给宿主。宿主用 FFmpeg 复制视频、合并音轨和字幕。没有二次视频编码。

## 构建和复测

常规 Rust 构建见 [README](README.md)。额外准备 NuGet 的 [Agility SDK 1.621.0](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.621.0) 和 [DXC 1.10.2611.19](https://www.nuget.org/packages/Microsoft.Direct3D.DXC/1.10.2611.19)。在 x64 MSVC 开发者 PowerShell 中执行下列脚本。`$sdk` 和 `$dxc` 指向相应解包目录，`$ff` 指向含 libavcodec 和 libavutil 的已配置 FFmpeg 头文件根目录，`$cuda` 下需有 include 和 lib/x64/cuda.lib。编码桥使用 avcodec-63.dll、avutil-61.dll 和驱动的 nvcuda.dll，FFmpeg 须支持 CUDA 与 av1_nvenc。PC 运行库为 avcodec 63.28、avutil 61.20，构建头文件为 63.36、61.22。更换 ABI 主版本需重新适配。

```powershell
.\tools\build_linalg.ps1 -Dxc "$dxc\build\native\bin\x64\dxc.exe" -Core "$sdk\build\native\bin\x64\D3D12Core.dll"
.\tools\build_nvenc.ps1 -FFmpegInclude $ff -CudaRoot $cuda
```

将 `linalg` 目录与 `enhance.exe` 放在同一级。目录含 8 个 DXIL、D3D12Core.dll、许可文本以及直连需要的 encode.dll。仅重建 Rust 不会生成这些文件。权重使用 [prepare.py](tools/prepare.py) 离线准备，增强器默认读取程序旁的 `cache/weights`。

以下在 PC 部署目录用 PowerShell 7.4 或更新版本执行。用新的输出文件名，避免重定向覆盖已有文件。PowerShell 5.1 请使用 GPUI，避免二进制管道被当作文本处理。

```powershell
$moe = '.\shaders\moesr-50k.glsl'
$real = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\realesr-animevideov3.pth'
.\enhance.exe --input clip.mkv --model $real --linalg --scale 2 --depth 12 --frames 1 --y412 > frame.y412
.\enhance.exe --input clip.mkv --model $moe --linalg --depth 10 --av1-nvenc --nvenc-preset 4 --nvenc-cq 28 |
    ffmpeg -n -f ivf -i pipe:0 -i clip.mkv -map 0:v:0 -map '1:a?' -map '1:s?' -c copy -chroma_sample_location center clip-4k.mkv
```

Y412 按 U、Y、V、A 顺序，每分量占小端 16 位字的高 12 位，A 为 4095，FFmpeg 读取三分量可用 `xv36le`。P010 置于高 10 位。两种裸帧都需外部提供尺寸与帧率。直接调用管道时分别检查两端退出码，GPUI 已做检查。通过 `FUI_PROFILE=1` 读取 GPU 时间戳，另用墙钟记录进程外速度。

在 Rust-Backend 下离线复测时，`$moe` 与 `$real` 改为模型的绝对路径，`$py` 为安装 NumPy、PyTorch 的解释器。最后一项还需 NVIDIA CUDA、TensorRT 10.12 和相应的 GPU 版 PyTorch。

```powershell
& $py -B tools\prepare.py $moe $real
$cache = Join-Path $PWD "cache\weights"
$m = Join-Path $cache ((Get-FileHash $moe).Hash.ToLowerInvariant() + '.compact')
$r = Join-Path $cache ((Get-FileHash $real).Hash.ToLowerInvariant() + '.compact')
& $py -B tools\verify_linalg.py --input runs\source.mkv --frames 3 $m $r
& $py -B tools\verify_linalg.py --input runs\hd-hevc10.mkv --frames 1 $m $r
& $py -B tools\bench_trt.py $r
```
