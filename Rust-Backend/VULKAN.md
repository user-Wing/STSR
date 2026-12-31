# Vulkan 全帧 2× 与 AV1 NVENC

2026-12-26。RTX 4070 Laptop 上，MoeSR 50K 从解码到带音轨的 4K AV1 成片为 **81.09 帧/秒**，达到同版 LinAlg 的 **83.5%**。只交付 P010 至空设备为 89.34 帧/秒。两者的带宽、封装开销和计时终点不同。

[GPUI 用法](../GPUI-3FUI/VideoEnhancer.md) · [MoeSR 成片片段](runs/4070-vk-moe.mkv) · [AnimeVideoV3 成片片段](runs/4070-vk-real.mkv) · [LinAlg 上轮实测](LINALG.md)

## 直接使用

AgentDock-PC 已在 `%LOCALAPPDATA%\3fui-rs-extend\Vulkan-20261226` 单独部署。运行其中的 `freeui.exe`，在「参数面板 → 预设管理」双击名称以 Vulkan 开头的 MoeSR 或 RealESR 预设，再向队列添加视频。两个预设均使用本机模型路径、AV1 NVENC P4、VBR CQ28、无 B 帧、MKV、复制音轨。该目录配置了这两款模型所需的运行材料，图模型和补帧的运行库需另备。

- 手动配置时，开启「插件总开关」「视频超分」「优先半精度」，选择 MoeSR 50K GLSL/HLSL 或 `realesr-animevideov3.pth`。RealESR 需指定 2×，MoeSR 可选原生。选自动分块，关闭强制普通计算核、补帧和「D3D12 LinAlg 2×」。
- 交给外部编码器时关闭「AV1 NVENC 显存直连」。默认输出 10/12 位 Y4M 4:4:4，可接 SVT-AV1，实际输出位深和色度另在编码面板配置。
- 有支持 AV1 的 NVIDIA 显卡时可开启直连，增强位深选 10，压制面板选择 `av1_nvenc`、`p010le`、P1–P7、VBR 和 CQ。普通视频队列直接复制压缩视频，保留原片音轨。实时监看、额外视频滤镜、补帧、分段任务使用常规帧管道。
- 测试用的 RTX 4070 Laptop 8 GB 保持驱动 635.05 测试版。在部署目录仅含 `linalg\encode.dll`、没有本地 D3D12Core 和 DXIL 时先完成 Vulkan 实测，之后补回可选 LinAlg 文件做对照。Vulkan 不调用 D3D12 LinAlg。**尚未在换装正式版驱动的 4070 上实测**，不能以此保证每种驱动组合的速度和稳定性。

## 同机同版对照

[素材](runs/hd-hevc10.mkv)为 240 帧合成 HEVC，1920×1080、24000/1001 fps、10 位 4:2:0、BT.709 有限范围。长测使用同一视频无损循环 16 次，添加 48 kHz 双声道静音 FLAC。输出为 3840×2160、AV1 Main、`yuv420p10le`、BT.709 有限范围、色度居中。单位均为帧/秒，按进程外墙钟计算。两后端依次跑，GPU 功耗与频率没有锁定。

| GPUI 队列核心，P4 CQ28 | 帧数 | Vulkan | LinAlg | Vulkan / LinAlg |
|---|---:|---:|---:|---:|
| MoeSR 50K | 3,840 | [81.091](runs/4070-vk-host-sustained.log) | [97.096](runs/4070-vk-host-la-sustained.log) | 83.5% |
| RealESR AnimeVideoV3 | 240 | [11.020](runs/4070-vk-host-anime.log) | [11.111](runs/4070-vk-host-la-anime.log) | 99.2% |

调用 [GPUI 的直接编码测试](../GPUI-3FUI/src/encode.rs)，含进程启动、探测、软件解码与升位、推理、编码、FLAC 复制、MKV 封装及成品探测，不计桌面绘制和后续独立全片解码。另一次 [960 帧 MoeSR](runs/4070-vk-host-long.log) 为 74.081 帧/秒。三份 Vulkan 成片都经 [NVDEC 全片回读](runs/4070-vk-verify.log)，合计 5,040 帧，视频时间戳与目标时刻相差不超过半个毫秒，FLAC 包数据和时间戳与输入一致。两份可下载片段各截取开头 48 帧。未测实际长片内容及小时级散热。

| 4070 MoeSR 10 位输出 | 帧数 | Vulkan | LinAlg |
|---|---:|---:|---:|
| Y4M 4:4:4 至空设备 | 240 | 64.969 | 56.019 |
| Y4M 4:4:4，CPU 管道读完全部字节 | 240 | 53.712 | 49.564 |
| P010 至空设备 | 960 | 89.336 | 89.872 |

[帧服务器对照](runs/4070-vk-compare.log)。空设备包含读回，不模拟下游消费速度。另测 240 帧 P010，打开 GPU 时间戳后排除前 16 帧，Vulkan 首层、主体、末层、输出分别为 1.559、6.004、0.918、2.194 ms。LinAlg 的计时切分不同，网络和读回分别为 8.473、1.927 ms。无法从这些结果断定 NVENC 已经成为唯一瓶颈。

[IVF 单测](runs/4070-vk-final.log)中，MoeSR 960 帧 P4 为 76.961，P7 为 77.274。RealESR 120 帧 P4 为 10.748，12 位 Y412 至空设备为 10.429。另将同版 Vulkan 的 CPU P010 管道交给 FFmpeg，打开 `-noauto_conversion_filters`，输入和输出都声明 BT.709、有限范围与居中色度，P4、VBR CQ28、无 B 帧。MoeSR 和 RealESR 分别为 78.782 和 10.517。两次共 [1,080 个 AV1 包的 SHA-256 及 PTS](runs/4070-vk-pipe.log) 逐一匹配显存直连结果。这只检查传递与编码的一致性。直连减少 CPU 往返，在该轮 IVF 短测中并未稳定领先。

## 同片源的新旧 Vulkan 出帧

以下统一为 10 位 Y4M 4:4:4，除标明 CPU 的一行外均送空设备。与上表为不同轮次。旧版程序摘要前缀为 `E04B0F31`，新版为 `DACD5055`。4070 这轮关闭 GPU 时间戳，780M 两版都开启。

| 设备及模型 | 帧数 | 上版 | 本版 | 加速 |
|---|---:|---:|---:|---:|
| 4070 Laptop · MoeSR | 240 | 37.895 | 67.522 | 1.78× |
| 4070 Laptop · MoeSR，CPU 读完 11,943,937,510 字节 | 240 | 29.713 | 53.867 | 1.81× |
| 4070 Laptop · RealESR | 48 | 5.676 | 9.910 | 1.75× |
| Radeon 780M · MoeSR | 96 | 9.685 | 14.019 | 1.45× |
| Radeon 780M · RealESR | 12 | 1.262 | 1.421 | 1.13× |

[4070 配对测试](runs/4070-vk-paired.log) · [780M 配对测试](runs/780m-vk-final.log)。RealESR 旧版每帧拆为四个有重叠的 992×560 输入块，新版在两张卡上均以整帧执行。780M 没有 NVENC，其成绩仅代表出帧。

## 编码前精度

[独立对照脚本](tools/verify_linalg.py)在 CPU 用 PyTorch FP32 从同一份 Compact 权重执行逐层卷积、PReLU、像素重排、残差及双三次缩放。FFmpeg 解码至 BT.709 有限范围 YUV444P16，按目标位深与采样分别量化比较。P010 的色度在量化前按 2×2 均值居中采样。Y412 校验高 12 位布局及满码 A，PSNR 只统计 YUV。逐帧合并所有有效分量计算 MSE，满码为峰值。

取上述 240 帧素材的第 0、60、120、180、239 帧，后四帧分别无损抽取到 FFV1，逐个运行，避免整批 FP32 特征图占用过量内存。下表单位为 dB，每格为五帧中的最低值，**80 个比较值均达到 60 dB**。最低为 Radeon 780M 的 RealESR 10 位 4:4:4 末帧 63.984 dB。结果只覆盖所测帧与权重，未对全部 5,040 帧计算 PSNR。有损 AV1 成片不参加这项精度验收。

| 显卡与模型 | 10 位 4:4:4 | 12 位 4:4:4 | P010 | Y412 |
|---|---:|---:|---:|---:|
| 4070 · MoeSR | 73.199 | 77.914 | 74.646 | 77.914 |
| 4070 · RealESR | 63.998 | 65.163 | 65.592 | 65.163 |
| 780M · MoeSR | 73.201 | 77.910 | 74.615 | 77.910 |
| 780M · RealESR | 63.984 | 65.158 | 65.592 | 65.158 |

[4070 首帧](runs/4070-vk-hd.log) · [4070 其余四帧](runs/4070-vk-more-hd.log) · [780M 首帧](runs/780m-vk-hd.log) · [780M 其余四帧](runs/780m-vk-more-hd.log) · [4070 三帧小图](runs/4070-vk-small.log) · [780M 三帧小图](runs/780m-vk-check.log)

另用临时构建强制关闭协作矩阵，780M 的 [普通计算核三帧 192×128 对照](runs/780m-vk-no-khr.log)最低 71.796 dB。尚未测物理上缺少该扩展的设备。另测[附带封面、非方形像素、首尾排空及不兼容选项](runs/780m-vk-smoke.log)。Y4M 保持像素宽高比，直连拒绝非方形像素。

## 执行范围与实现

- [调度](src/vulkan/stream.rs)只对 Windows 上已核对源文件路径和缓存摘要的两种 Compact 网络启用。使用原始文件时需匹配文件名与离线缓存，直接指定 `.compact` 时按内容校验。需要 Vulkan 1.3、FP16 计算与 16 位存储，2×、10/12 位、自动分块、不补帧、源宽为 16 的倍数、高为 8 的倍数，总像素不超过 2,073,600。普通 Y4M 未命中时使用原路径。手动 `--plain`、`--tile`、16 位或 FP32 保留原路径，16 位只用 FP32。显式请求裸帧或直连而条件不满足会报错。
- [着色器](shaders/compact.comp)按 32 或 64 通道编译。优先走 KHR 协作矩阵，采用 FP16 权重和特征、FP32 累加。NVIDIA 每组覆盖四行，末层只计算 16 或 48 通道。780M 的 32 通道核复用相邻两行的输入，64 通道核一组覆盖一行。末端合并重排、缩放、色彩转换与打包。RealESR 在共享内存内对原生 4× 重排结果做双三次缩放到 2×。Y412 成对写出像素，减少零散写入。
- [设备与资源](src/vulkan.rs)预录两套命令与输入输出槽，同一队列复用两份中间特征，按 fence 等待。Y4M、P010、Y412 输出到主机可见缓冲。NVENC 通过 [Win32 外部内存](src/nvenc.rs)共享两份显存 P010，按 LUID 匹配同一 GPU。[编码桥](native/nvenc.cpp)将 P010 在设备内复制到 FFmpeg CUDA 帧池，复制完成后复用槽位。避免 4K 原始帧经 CPU 回传，仍有一次 GPU 内复制。解码与输入升位仍在 CPU。

## 重建与复测

常规编译见 [README](README.md)。普通帧服务器无需编译 DXIL、安装 Agility SDK 或 CUDA 工具包。直连需额外在 MSVC x64 环境执行 `.\tools\build_nvenc.ps1 -FFmpegInclude $ff -CudaRoot $cuda`，生成程序旁的 `linalg\encode.dll`。此目录名沿用原有布局。运行时需可加载 avcodec-63、avutil-61、nvcuda 及 AV1 NVENC 支持。头文件和版本见 [LinAlg 构建说明](LINALG.md#构建和复测)。

在 Rust-Backend 目录用 PowerShell 7.4 以上执行。先确认样片输出路径空闲。开关 `--linalg` 仅用于已具备条件时做同机对照。使用 PowerShell 5.1 请通过 GPUI 避免二进制管道被转成文本。

```powershell
$exe = '.\target\release\enhance.exe'
$moe = 'C:\PortableSoft\VS-GUI-Full\shaders\moesr-50k.glsl'
$ve = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer'
$real = Join-Path $ve 'models\PTH\realesr-animevideov3.pth'
$src = '.\runs\hd-hevc10.mkv'
& $exe --input $src --model $moe --depth 10 --av1-nvenc |
    ffmpeg -v error -n -f ivf -i pipe:0 -i $src -map 0:v:0 -map '1:a?' -c copy -chroma_sample_location center moe-vk.mkv
& $exe --input $src --model $real --scale 2 --depth 12 --frames 1 --y412 > real-vk.y412
```

裸帧 P010 为高 10 位，Y412 每分量采用小端 16 位字的高 12 位，顺序 U、Y、V、A。两者均需外部指定尺寸和帧率。单独运行时检查两端退出状态。GPUI 负责检查进程与成品格式。

以下只用于离线验收。测速脚本以完成的帧数为准，进程退出时由帧服务器在 stderr 打印实际帧数。管道读完计时把 `sp.DEVNULL` 换成 `sp.PIPE` 并逐块读取，避免把整片存入内存。GPUI 同机复测见[宿主测试说明](../GPUI-3FUI/README.md)，对应变量为 `TEST_BACKEND=vulkan` 和 `TEST_BACKEND=linalg`，每次使用相同内容、单独的输入文件名以保留成品。

```powershell
$py = Join-Path $ve 'python\python\python.exe'
$cache = Join-Path (Split-Path $exe) "cache\weights"
$m = Join-Path $cache ((Get-FileHash $moe).Hash.ToLowerInvariant() + '.compact')
$r = Join-Path $cache ((Get-FileHash $real).Hash.ToLowerInvariant() + '.compact')
& $py -B tools\verify_linalg.py --vulkan --input runs\source.mkv --frames 3 $m $r
& $py -B tools\verify_linalg.py --vulkan --input $src --frames 1 $m $r
foreach ($n in 60,120,180,239) {
    $frame = Join-Path $env:TEMP ("vk-$n-" + [guid]::NewGuid() + '.mkv')
    ffmpeg -nostdin -v error -n -i $src -map 0:V:0 -vf "select=eq(n\,$n),setpts=PTS-STARTPTS" -frames:v 1 -c:v ffv1 -pix_fmt yuv420p10le -colorspace bt709 -color_range tv $frame
    if ($LASTEXITCODE) { throw 'Frame extraction failed' }
    try {
        & $py -B tools\verify_linalg.py --vulkan --input $frame --frames 1 $m $r
        if ($LASTEXITCODE) { throw 'Verification failed' }
    } finally { Remove-Item -LiteralPath $frame }
}
@'
import re, subprocess as sp, sys, time
exe, src, moe, real = sys.argv[1:]
for model, n in ((moe, 240), (real, 48)):
    cmd = [exe, '--input', src, '--model', model, '--scale', '2', '--depth', '10', '--frames', str(n)]
    t = time.perf_counter()
    p = sp.run(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE, check=True)
    seconds = time.perf_counter() - t
    count = int(re.search(rb'frames=(\d+)', p.stderr)[1])
    print(count, 'frames', round(count / seconds, 3), 'fps wall')
'@ | & $py -B - $exe $src $m $r
```
