# 780M 上的 Anime4K A、原生模型和 SVT 压制实测

2026-12-26，Windows x64，Ryzen 7 7840HS、Radeon 780M。另在 AgentDock-PC 的 RTX 4070 Laptop 8 GB 测了部分模型。下文把 GPU 执行、帧服务器出帧与编码落盘分开计时。运行入口见 [README](README.md)。

## 为什么上次只有 11.54 帧/秒

上次 [16 帧记录](runs/ab.txt) 测的是普通 Mode A 的源码，计入初始化、解码、逐帧同步读回与输出，早期两个版本分别用了 5.769 和 1.386 秒。把 11.54 帧/秒当作 780M 的稳定吞吐会低估性能。按 [VS Player 源码](https://github.com/user-Wing/VS-Renderer-GUI/blob/10e557048b46810317800c789676da4f949a4b74/src/player/PlayerWindow.cpp#L487-L493) 核对档位，9 是普通 A，8 是 A 加边缘锐化（强度 0.3，阈值 2.0）和细节增强（强度 0.3）。两者均使用完整的 Anime4K A CNN，没有改用 A Fast。

[上游融合说明](https://github.com/user-Wing/VS-Renderer-GUI/blob/10e557048b46810317800c789676da4f949a4b74/docs/780m-hlsl-performance-20261111.md) 中，普通 A 把三路重建与像素重排合并。1080p → 2160p 实际执行 38 → 35 个着色阶段。Rust 单独超分另计两次颜色转换，所以日志显示 40 → 37，额外增强为 41。当前走 D3D11 和 DXBC，无需 D3D12 LinAlg 或测试版驱动。

### 同一段 128 帧的处理速度

使用 32 帧 1920×1080、24 fps 的合成 FFV1 循环 4 次。输出为 3840×2160、12 位 4:4:4 Y4M，stdout 直接指向空设备。进程内时间从探测输入前开始，含初始化、解码、读回和末帧排空。另列进程外墙钟，含进程启动和退出。以下均未压制或显示。

| 版本和模型 | 进程内秒数 | 进程内帧/秒 | 外部墙钟秒数 |
|---|---:|---:|---:|
| 最早版本，普通 A 源码 | 27.603 | 4.64 | 27.638 |
| 上次报 11.54 的版本，普通 A 源码 | 6.639 | 19.28 | 6.771 |
| 现版普通 A 源码，`--plain` | 4.775 | 26.80 | 4.889 |
| 现版普通 A 融合包 | 4.837 / 4.566 | **26.46 / 28.03** | 4.982 / 4.679 |
| 现版 A 加额外增强包 | 5.168 / 5.090 | **24.77 / 25.15** | 5.306 / 5.202 |

[同输入版本对照](runs/vscompare.txt) · [另一次及分段计时](runs/vsrun.txt)。源码路径也达到 26.80 帧/秒。主要收益来自把颜色转换移至 GPU、交替提交和读取两张暂存纹理、复用不再被引用的中间纹理、直接交付映射的 YUV 平面以及缓存编译结果。没给这些改动逐一做独立计时。额外增强另测开启 `FUI_PROFILE=1`，去掉前 8 帧后，上传加转换平均 0.81 ms，着色 30.51 ms，输出转换和复制 3.99 ms。整段含前 8 帧为 24.87 帧/秒。

### 再用 10 位 HEVC 测一次

[240 帧 HEVC 合成片](runs/hd-hevc10.mkv)，1920×1080，24000/1001 fps，BT.709 有限范围，yuv420p10le。顺序为 A、A 加额外增强、A 加额外增强、A。输出同上，计入软件解码和色度升采样。[原始记录](runs/hevc10-check.log)

| 模型 | 进程内帧/秒 | 外部墙钟帧/秒 |
|---|---:|---:|
| 普通 A | 27.77 / 26.89 | 27.41 / 26.55 |
| A 加额外增强 | 25.14 / 25.06 | **24.85 / 24.77** |

这些合成短片验证了平均吞吐。未测长时间散热、真实片源、呈现节奏或播放掉帧。空设备也无法模拟编码器持续读取 4K 帧时的内存带宽竞争。

### VS Player 独立对照与精度

使用上游 [bench11.cpp](https://github.com/user-Wing/VS-Renderer-GUI/blob/10e557048b46810317800c789676da4f949a4b74/tests/performance/hlsl/bench11.cpp) 和原版 `CustomShader.h`，去掉未用的 Fast 入口，精度测试改为直接读 RGBA16F，保留超出 0–1 的 RGB。常驻 GPU 的单张 1080p 输入，预热 8 次后取 60 次硬件时间戳。首轮普通 A 为 25.87 ms（38.65 帧/秒），A 加额外增强为 31.79 ms（31.45 帧/秒）。[用 FFV1 首帧复测](runs/vsp-current.log) 分别为 23.74 和 29.21 ms。[HEVC 首帧](runs/vsp-hevc10.log) 为 24.25 和 29.52 ms。纯 GPU 计时排除解码、输入上传、输出读回、显示和压制。未运行完整 Qt 播放器计帧。

按 [AGENTS.md](../AGENTS.md) 的 60 dB 线验收。在有损编码前用同一解码输入和相同包，独立将参考 RGBA16F 结果按 BT.709 有限范围量化为三平面 YUV。比较所有像素和通道，取满码为峰值。各行仅代表一张 4K 输出。

| 输入和配置 | 10 位 PSNR | 12 位 PSNR |
|---|---:|---:|
| FFV1 普通 A | 65.830 | 71.556 |
| FFV1 A 加额外增强 | 67.509 | 69.895 |
| HEVC 普通 A | 67.652 | 70.879 |
| HEVC A 加额外增强 | 67.160 | 71.440 |

组合 RIFE 4.26 时，按包输入纹理格式上传半精度 RGBA，修正了之前将 FP32 数据按 FP16 解读的问题。取 192×128 合成片前 4 帧，用原渲染器与 ORT CPU 的 FP32 RIFE 分别复现两种顺序，按 12 位比较 2 倍补帧的第 1、3、5 帧（从 0 开始）。只统计插入帧。普通 A 先补帧和先超分的最低 PSNR 为 88.978、88.569 dB，额外增强为 86.167、86.146 dB。[逐帧结果](runs/vsp-rife-accuracy.log)

### 接 SVT-AV1 落盘

[32 帧 FFV1 输入](runs/hd.mkv)，Rust 与 FFmpeg 进程直连，单遍 P6、CRF 36、`lp=4:hierarchical-levels=4:lookahead=16`。后两项用于限制内存，GUI 默认仅设 `lp=4`。回读两份样片均为 32 帧、3840×2160、24 fps、AV1 Professional、BT.709 有限范围、yuv444p12le。成片只用于确认流程和格式。

| 链路 | 增强进程退出 | 编码器退出 | 落盘帧/秒 |
|---|---:|---:|---:|
| [A 加额外增强](runs/anime4k-a-extra-lp4.mkv) | 2.381 s | 7.005 s | **4.57** |
| [MoeSR 50K](runs/lp4.mkv) | 4.524 s | 8.499 s | **3.77** |

两列为相同起点的墙钟读数，增强和编码有重叠。A 加额外增强的 FFmpeg 峰值约 12.81 GiB。单独提高着色速度不能使本次 4K 12 位 4:4:4 的软压达到实时。

## RealESR、MoeSR 与图模型

### 4070 Laptop 的 LinAlg 与硬件压制

更新后的 [LinAlg 实测、精度和复现步骤](LINALG.md) 单列了 CPU 读回、TensorRT 纯网络、IVF 落盘、带音轨的 MKV 和编码器独立吞吐。1080p → 4K，RealESR 12 位 Y412 读回至空设备为 11.53 帧/秒。显存直连 AV1 NVENC P4、VBR CQ28、10 位，GPUI 队列核心含音轨复制和封装，RealESR 240 帧为 11.58 帧/秒，MoeSR 960 帧为 87.05–91.31 帧/秒，3,840 帧为 100.19 帧/秒。下表仍保留 Vulkan 各倍率的原始短测。

### 原生 Compact 的 Vulkan 路径

同一份 `realesr-animevideov3.pth`，1080p 输入，每档 6 帧，10 位，含解码和读回，送空设备。2× 和 3× 由原生 4× 重排加残差后在 GPU 做双三次缩放。单位为帧/秒。

| 设备 | 2× 优化前 → 后 | 3× 优化前 → 后 | 4× 优化前 → 后 |
|---|---:|---:|---:|
| Radeon 780M | 0.95 → 1.35 | 0.82 → 1.07 | 0.79 → 1.20 |
| RTX 4070 Laptop | 1.78 → 4.21 | 1.68 → 3.44 | 1.64 → 3.19 |

780M 的 64 通道协作矩阵核一组覆盖一行、64 通道。NVIDIA 在偶数高度上采用两行、32 通道。特征缓冲的零边界初始化一次。普通计算核分块复用输入和权重，FP32 累加。[960×540 放大 2 倍，强制普通核，4 帧](runs/fp32.txt) 的 16 位速度由 0.47 到 2.20 帧/秒，12 位由 0.34 到 2.21 帧/秒。780M 的 192×128 单图与 PyTorch FP32 比较三倍率三位深，最低 71.810 dB。[完整对照数据](graphs/native.csv)。4070 的 128×128 样本三倍率 10 位分别为 71.643、71.661、71.655 dB。

MoeSR 50K 优化了首层取样与尾部输出通道。780M 的 1080p → 4K、12 位、32 帧由 8.90 到 9.95 帧/秒。[本机短测](runs/ab.txt)。4070 Laptop 上 128 帧出帧，MoeSR 为 36.16 帧/秒，普通 Anime4K A 为 61.49 帧/秒。这组历史数据未启用 LinAlg 或编码器。

### RealHatGAN 与 SPAN 原生 Vulkan

已核验 SHA-256 的模型可直接从 ONNX 或 PTH 转换缓存读取权重。要求混合精度、10 或 12 位、分块 128、宽高均大于 96、支持 16×16×16 KHR 协作矩阵、未设 `FUI_GRAPH_DEVICE` 或 `--plain`。不满足时使用原图。16 位走 FP32。该路径只覆盖已核验的网络结构和权重。

- **RealHatGAN-JP-Illustration-2x-fix1.onnx**。36 个常规窗口注意力层和 6 个重叠窗口注意力层，分段提交共 634 次计算派发。[128×128 → 256×256，12 位，3 帧](runs/hatinput.mkv) 在 780M 的 DirectML 路径共 24.980 秒，Vulkan 两次共用时分别为 3.008、2.427 秒。后两帧约 0.59–0.61 秒/块，编码前对原路径最低 77.554 dB。4070 Laptop 共 1.847 秒，后两帧 0.149、0.110 秒/块，对 780M 原图最低 77.547 dB。780M 独立与 ORT CPU FP32 比较，RGB 水平梯度 78.734 dB，伪随机图 69.678 dB。
- **分块影响**。用 192×128 合成首帧，两个 128 块，12 位，对 CPU 同样分块结果为 78.059 dB，对 CPU 192×128 整图为 63.813 dB。单看 384×256 输出中间跨接缝的 16 列，两种比较各为 77.451、63.650 dB。CPU 分块和 CPU 整图自身也只有 63.974 dB。[记录](runs/hat-tiles.log)。窗口上下文变化的误差远高于该样本的数值精度误差。1080p 输入在当前边界 32、步长 64、对齐 32 下要跑 29×16 共 464 块。仍不适合实时整帧，实际素材和长片未验收。
- **SPAN**。三份不同权重覆盖 `AniSD-AC-G6i2b-SPAN-190K-2x`、`AniSD-G6i1-SPAN-215K-2x`（与 `AniSD-G6i1-SPAN-2x-215K` 相同）和 `ModernSpanimation-V2-2x`。采用 21 像素卷积边界。384×224 → 768×448，4 帧，12 位由 3.94、4.09、4.20 提至 5.10、5.31、5.30 帧/秒。多块对 DirectML 的 [12 位](runs/span384-check.log) 最低 76.604 dB，[10 位](runs/span384-10.log) 最低 69.294 dB。单块 RGB 伪随机样本对 CPU FP32 最低 69.216 dB。
- **未通过的权重**。`AniSD-DC-SPAN-92500-2x` 与 Nomos8k 4× medium、weak 的实验混合精度最低约 59.67、36.44、32.57 dB，均已排除，保留原图计算。另一个全 FP16 图实验中 DirectML 出现设备错误，未采用该图。

## 复测

在 Rust-Backend 目录使用已配置 MSVC x64 的 PowerShell，准备好 FFmpeg、VS Player 安装目录与上述提交的上游源码。示例中 `$vsp` 指向本地源码根目录，`$py` 和 `$env:FUI_MODELS` 的定义见 [README](README.md)。测试脚本需要 Python，帧服务器和 GPUI 均无需 Python 参与日常推理。上游基准使用 AMD 适配器。

```powershell
$shaders = 'C:\PortableSoft\VS-GUI-Full\shaders'
$mode = Join-Path $shaders 'anime4k-mode-a.hlsl'
$pkg = Join-Path $shaders 'anime4k-mode-a.glsl.vsrhlsl'
$post = Join-Path $shaders '..\config\shaders\custom\cache\d6dfbf7076b64752b7999e0e73716a297a9109d931bea25cee2a325e6d3b678e-post.vsrhlsl'
$rife = Join-Path $env:FUI_MODELS 'Frame-Interpolation\RIFE\rife4.26.pkl'
& $py -B tools\verify_vsp.py --vsp $vsp $pkg $post
& $py -B tools\verify_vsp.py --vsp $vsp --input runs\hd-hevc10.mkv $pkg $post
& $py -B tools\verify_vsp.py --vsp $vsp --input runs\source.mkv --rife $rife $pkg $post
@'
import subprocess as sp, sys, time
for model in sys.argv[1:]:
    t = time.perf_counter()
    sp.run(["target/release/enhance.exe", "--input", "runs/hd-hevc10.mkv",
            "--model", model, "--depth", "12"], stdout=sp.DEVNULL, check=True)
    print("wall seconds", time.perf_counter() - t, flush=True)
'@ | & $py -B - $mode $post $post $mode
```

把输入换成 `runs/continuous.mkv` 可复测 128 帧。源码对照给 `$mode` 加 `--plain`。单独设 `$env:FUI_PROFILE='1'` 查看每帧分段，测试总吞吐前移除它。没有额外增强包的安装需先在 VS Player 运行相应档位生成缓存，核对包和后处理参数后再选择。
