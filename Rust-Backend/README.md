# Rust 视频增强帧服务器

启动 GPUI（宿主界面保留在 3FUI-RS 仓库） · [命令行程序](target/release/enhance.exe) · [780M、4070 Laptop 测速与精度](PERFORMANCE.md) · [Anime4K A 加额外增强，4K 12 位 AV1 合成测试片](runs/anime4k-a-extra-lp4.mkv)

[Vulkan 优化、显存直连及同机对照](VULKAN.md) · [Vulkan MoeSR 样片](runs/4070-vk-moe.mkv) · [Vulkan RealESR 样片](runs/4070-vk-real.mkv) · [VideoEnhancer 1.4.3 技术对照](VIDEOENHANCER-1.4.3.md)

[4070 Laptop 的 LinAlg 与 AV1 NVENC 显存直连](LINALG.md) · [MoeSR 4K 样片](runs/4070-demo-moe.mkv) · [RealESR 4K 样片](runs/4070-demo-real.mkv)

[Real-ESRGAN 单模型纹理复用 v4](STSR.md)：D3D11VA 10-bit 预处理 <3 s、35 dB 质量档、窗口化长片与 GPU 并行；[v5 最终验证](STSR-v5-final.md)：Liz 60秒安静短窗 T36 含分析窗口后端30.28×、GPU YUV总体49.72dB/逐帧平均51.88dB/最低41.14dB、VMAFx V1 4K 1.5H均值93.61/最低60.35；[v5 实验报告](STSR-v5.md)保留阈值曲线、解码极限与失败边界；不经过有损编码计时。

[RIFE 4.26 Heavy + MoeSR-50K 联合基线与实时播放验收](RIFE-MOESR-JOINT.md)：60 秒严格逐帧基线、同相位 `t-2` 复用、三渲染器流水与有界缓冲池；60 秒实时 0 欠载，完整 60 秒质量未达 50+95，150 秒 soak 失败边界均保留。

[RIFE 4.26 Heavy 原生 Vulkan 2× 时空复用实验](RIFE-REUSE.md)：独立基线分支，原生 Vulkan FP16 存储+FP32 累加 RIFE 引擎（非 DirectML），进程内 571 fps 解码、只生成插入帧、静态块复用上一张 RIFE 输出、运动块矩形规划；Liz 1080p 1200 源帧 discard 439.16 s → 36.87/39.00 s（11.91×/11.26×），对全帧 RIFE 生成帧 overall PSNR 51.018 dB、VMAFx V1 1d5h mean 97.451；0.5× 分辨率/小块的加速未达预期及原因见报告。

Round 2：`rife4.26.pkl` 同接入原生 Vulkan（4.26 复用 33.79 s / PSNR 50.99 / VMAF 97.50，2400f 长窗 76.91 s = 12.66×）；atlas 合批把 1200f RIFE 调用 1585→718、墙钟 37.53→35.98 s，PSNR/VMAF 不变；转场阈值 0.06–0.32 扫描；最安静 2400f 窗（seek 4416.9）work 9.40%，Heavy/4.26 12.03×/12.66×——20× 未达，原因与数据见报告 Round 2 节。

## 本机使用

直接运行 GPUI，在「视频超分」打开总开关，按需选择视频超分和运动补帧，再到「参数面板」设置编码器。复现 VS Player 时选择「VS Player (.vsrhlsl) → Anime4K A CNN + 额外增强（VS Player）」，倍率选原生（2×），中间 12 位，优先半精度。普通 A 直接选 `anime4k-mode-a.hlsl` 或配套 GLSL。要保留 4:4:4，请同时把编码器像素格式选为 `yuv444p12le`。压制进程拿到的视频流由 Rust 合成，原片音轨和字幕由宿主另行映射。两个进程都成功且输出格式回读正确后才提交成片。

也可以在本目录用 PowerShell 7.4 以上生成 Y4M。输出文件名请使用空闲路径。Y4M 不完整携带色彩矩阵标签，单独调用编码器要补齐 BT.709 有限范围。

```powershell
$exe = '.\target\release\enhance.exe'
$models = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models'
$sr = Join-Path $models 'PTH\realesr-animevideov3.pth'
$rife = Join-Path $models 'Frame-Interpolation\RIFE\rife4.26.pkl'
& $exe --input .\runs\source.mkv --model $sr --scale 3 --depth 12 --rife $rife --factor 2 --order rife-first > sample.y4m
ffmpeg.exe -n -noauto_conversion_filters -f yuv4mpegpipe -i sample.y4m -vf 'setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709' -c:v libsvtav1 -preset 6 -crf 36 -svtav1-params lp=4 -pix_fmt yuv444p12le sample.mkv
```

大文件用 GPUI 直连管道。上面的例子为了检查中间帧，先保存完整 Y4M。插件或其他宿主应将增强程序的 stdout 直接接到编码器 stdin，分别读取两端 stderr 和退出码。Y4M 输出按 `C444p10`、`C444p12` 或 `C444p16` 存放，三个平面都是小端 16 位字，视频之外的诊断只写 stderr。启用 `--av1-nvenc` 时增强器负责视频编码，宿主从 IVF 复制视频并合并原片音轨。

| 参数 | 行为 |
|---|---|
| `--input` | 输入视频或图片路径。要求 FFmpeg、ffprobe 在 PATH 中。GPUI 会传入配置的 FFmpeg 目录。 |
| `--model` | 原模型、VS Player `.vsrhlsl` 包或转换后的 `.compact` 路径。省略时可单独补帧或映射 HDR。 |
| `--scale` | 默认模型原生倍率。AnimeVideoV3 原生为 4×，2×/3× 复用同一权重，GPU 在重排和加残差后按像素中心做双三次缩放。NCNN 2×/3× 文件默认读最后的缩放层。固定倍率图拒绝不匹配参数。 |
| `--rife`、`--factor` | RIFE 权重或兼容图。整数 2–8 倍，默认 2。保留原始时隙，强切镜和结尾保持帧。 |
| `--order` | 默认 `rife-first`，可选 `sr-first`。先补帧时支持 [DirectML 与 Vulkan 共享显存](RIFE-HDR.md)。 |
| `--hdr-peak` | 400–2000 nit，将 SDR 最后映射至 BT.2020 PQ，限 Y4M 输出。独立使用时无需超分模型。 |
| `--depth`、`--precision` | 默认 10 和 `auto`。10/12 位 Vulkan 可用混合精度或 `fp32`。16 位拒绝 `fp16`，计算走 FP32。图执行保留原图类型，FP16 选项不会自动把 FP32 图改写为 FP16。10/12 位使用相同平面字长与默认内核，速度可能相近。 |
| `--tile` | 图模型的动态尺寸默认 128，固定图用声明尺寸。原生核自动根据特征图和读回空间选块，指定值为上限。RIFE 和 AnimeSR 保留帧间上下文。 |
| `--adapter`、`--plain` | `--adapter` 指定原生 Vulkan 设备，LinAlg 下指定 DXGI 设备，默认 0。`--plain` 对 Compact 强制普通核，对图模型跳过专用 Vulkan 加速，对 Mode A 源文件禁用自动换包。直接指定包时仍运行该包。DirectML 和 D3D11 各用默认设备。 |
| `--linalg` | Windows 的 D3D12 LinAlg，限定已验证的 MoeSR 50K 和 RealESR AnimeVideoV3，固定 2×、10/12 位混合精度。与补帧、普通计算核、手动分块互斥。 |
| `--p010`、`--y412` | Windows 上两款已验证 2× 模型的裸帧输出，默认 Vulkan，可选 LinAlg。分别需要 10 位 4:2:0 或 12 位 4:4:4，互斥，均无 Y4M 头。 |
| `--av1-nvenc` | Windows 上两款已验证 2× 模型的 10 位显存直连，默认 [Vulkan](VULKAN.md)，可选 LinAlg。方形像素，输出 IVF。可选 `--nvenc-preset 1..7` 和 `--nvenc-cq 0..63`，默认 P4、VBR CQ28、无 B 帧。与裸帧及监看输出互斥。 |
| `--frames`、`--seek` | 限制输出帧数、从输入的指定秒数开始。设置环境变量 `FUI_PROFILE=1` 可查看阶段时间。 |
| `--scene-threshold` | 取 0–1，默认 0.32。用于 RIFE 切镜保持与 AnimeSR 历史重置。 |
| `--preview-file` | 指定一个尚不存在的路径，每秒最多原子更新一张高位深 Y4M 监看帧。 |

## 实际执行路径

- **MoeSR 与 Compact。** 默认由 Rust 通过 ash 管理 Vulkan 1.3，首层复用邻域，卷积与 PReLU 融合，交替复用两个 HWC 特征缓冲。首选 32 线程子组的 16×16×16 协作矩阵，其他形状走普通计算。单独超分时 GPU 直接接收 YUV444P16、执行颜色转换和末端量化，整帧可放下时直接传出映射平面。组合补帧使用 FP32 RGB 平面，符合条件时共享 DirectML 与 Vulkan 缓冲区。按卷积深度保留重叠边界。Windows 下 MoeSR 50K 与 AnimeVideoV3 的 2×、10/12 位超分可自动使用[双缓冲全帧路径](VULKAN.md)。直连及裸帧要求自动分块、宽 16 对齐、高 8 对齐、最多 2,073,600 个输入像素，AnimeVideoV3 需指定 `--scale 2`。还可显式选择 [D3D12 LinAlg](LINALG.md)，通过同一份离线权重缓存加载原始 GLSL 或 PTH。
- **Anime4K Mode A 与 VS Player。** Windows 下，2×、10/12 位自动或 FP16 模式会匹配原始 HLSL/GLSL 与同目录 `anime4k-mode-a.glsl.vsrhlsl` 的 SHA-256，均匹配才自动换包。额外增强须显式选择对应包。支持 VSRHLSL1 的 MAIN、PREKERNEL 与尾部 LUMA 链，直接选包不支持 FP32。D3D11 复用中间纹理、缓存编译结果，单独超分时使用 GPU 颜色转换和双缓冲读回。详细测法和限制见[实测报告](PERFORMANCE.md)。
- **其他着色器。** Windows 直接以 D3D11 离屏执行 VS Player 风格的 HLSL `MAIN` 和 `PREKERNEL` 多阶段指令。GLSL 由解码端 FFmpeg + libplacebo 处理。OpenNGU 已知版本在本机出现重复宏，加载时缓存去重后的副本。FP32 或先补帧的 GLSL 路径只在校验过配套 HLSL 内容时才切换，OpenNGU 的 FP32 路径去掉显式半精度往返。任意自定义 shader 仍需单独审核其内部精度。通用 GLSL 只适用于兼容的 libplacebo 钩子，尚无任意 HLSL/GLSL 模型互转。
- **RealHatGAN 与部分 SPAN。** 原生 Vulkan 仅加速[已验证的权重](PERFORMANCE.md)，要求支持 KHR 协作矩阵、10/12 位混合精度、输入宽高均大于 96、128 分块且未设置 `FUI_GRAPH_DEVICE`。直接使用原 ONNX 或已存在的 PTH 离线缓存。其他情况按原图执行，16 位坚持 FP32。
- **RIFE、AnimeSR、其他 PTH、ONNX、部分 NCNN。** Rust 负责时序、分块、帧和调度，兼容图由 ORT DirectML 执行，默认禁止自动 CPU 回退。RIFE 处理图像对、时间平面和网格。AnimeSR 保留前中后三帧、超分反馈和隐藏状态，强切镜时清空历史。RIFE 4.6/4.7 的 NCNN 入口、GMFSS、GIMM 和场景分类模型未接入。APISR 已排除，FlashVSR 和 BasicVSR++ 仍在原有程序运行。
- **输入边界。** 本版适用 SDR、逐行、恒定帧率视频或单帧图片。8 位源解码后立即升至 16 位，缺失矩阵时假设 BT.709。已标记 BT.601 的输入转为 BT.709 矩阵。可将 SDR 映射到 BT.2020 PQ。没有完整的输入色域管理、HDR 源处理、旋转、去隔行或 VFR 时间戳管线。帧率声明有明显差异时拒绝，两个声明相同仍不能排除 VFR。镜头判断使用稀疏采样差值阈值，闪光与渐变可能误判。

## 本机验收

2026-12-26，Windows x64，Ryzen 7 7840HS、Radeon 780M。执行 [AGENTS.md](../AGENTS.md) 的 **PSNR ≥ 60 dB** 准则。比较发生在编码前，使用对齐后的参考输出。YUV 对照按全帧三个平面合并均方误差，峰值取目标位深满码，RGB 浮点对照取 1。不同测试集合的最低值不能用来给模型画质排名。

| 项目 | 样本与对照 | 最低 PSNR |
|---|---|---:|
| 7 对 GLSL/HLSL | 192×128 测试图的 12 位输出。MoeSR 两种源分别对原始 GLSL，其余 6 对比较 D3D11 与 libplacebo | 66.105 dB |
| VS Player 普通 A 和 A 加额外增强 | 1080p 首帧 → 4K，10/12 位，原版 `CustomShader.h` | 65.830 dB |
| 原生 RealHatGAN、3 份不同内容的 SPAN | 128×128 RGB，ORT CPU FP32 参考 | 69.678 / 69.216 dB |
| 3 份 RIFE | 4.25、4.26、4.26 Heavy 各 3 个插值时刻，与 PyTorch 对照 | 136.77 dB |
| Vulkan 全帧 2×，MoeSR 50K 与 AnimeVideoV3 | [780M 与 4070 各抽测 5 帧 1080p](VULKAN.md)，对 PyTorch FP32，覆盖 10/12 位 4:4:4、P010 和 Y412 | 63.984 dB |
| 11 份 Compact PTH | Vulkan 与 PyTorch FP32，所有模型各测 12 位，AnimeVideoV3 扩展到三倍率三位深 | 71.81 dB |
| 26 份单帧 PTH 的原图路径 | 25 份不同内容，128×128，PyTorch FP32 对照，[AniScale2 DITN 按训练时 SDPA 复测](VIDEOENHANCER-1.4.3.md) | 99.35 dB |
| AnimeSR-V2-4x.pth | 24 个递归时刻，与原始 PyTorch 对照 | 67.84 dB |
| 28 份 ONNX | DirectML 与 CPU 单块对照，包含 5 份 FP16 接口图 | 69.76 dB |
| 21 组 NCNN | 8 组原生 Vulkan、13 组转换图，三种位深，NCNN 浮点参考 | 71.206 dB |

[原生和着色器数据](graphs/native.csv) · [图执行器数据](graphs/psnr.csv) · [RIFE、AnimeSR 与单帧图说明](graphs/README.md) · [NCNN 的处理细节与参考差异](graphs/ncnn.md)

### AnimeVideoV3 重点结果

同一份 `realesr-animevideov3.pth`，192×128 的合成首帧。对 PyTorch FP32 参考，在输出量化后比较。普通计算核强制 112 像素分块时，4× 12 位另测为 77.50 dB。

| 输出倍率 | 10 位 | 12 位 | 16 位 |
|---|---:|---:|---:|
| 2× | 71.820 | 77.245 | 118.128 |
| 3× | 71.818 | 77.380 | 111.402 |
| 4× | 71.810 | 77.519 | 118.900 |

### 性能边界

- Radeon 780M，1080p → 4K，12 位 4:4:4，128 帧含解码和读回，普通 Anime4K A 为 26.46–28.03 帧/秒，A 加额外增强为 24.77–25.15 帧/秒。VS Player 独立渲染器的纯 GPU 时间折算为 31.45–34.39 帧/秒（含额外增强）。32 帧再接 SVT P6、CRF 36、`lp=4:hierarchical-levels=4:lookahead=16` 落盘为 4.57 帧/秒。
- [Vulkan 全帧路径](VULKAN.md)，1080p → 4K，10 位 4:4:4 至空设备，780M 和 RTX 4070 Laptop 分别测得 MoeSR 14.02、67.52 帧/秒，AnimeVideoV3 1.42、9.91 帧/秒。4070 直连 AV1 NVENC P4、复制 FLAC、封装 MKV 并探测，Vulkan 与 LinAlg 同版对照分别为 MoeSR 81.09 / 97.10、RealESR 11.02 / 11.11 帧/秒。RealHatGAN 在 780M 上预热后约 0.59–0.61 秒每个 128×128 块。多块开销和窗口边界仍需验证，详见[完整数据](PERFORMANCE.md)。
- 8 帧 192×128 测试片，MoeSR + RIFE 4.26 两种顺序均压制出 16 帧 384×256、48 fps、12 位 4:4:4 的 AV1，时长 0.334 秒。[先补帧](runs/rife-first.mkv) · [先超分](runs/sr-first.mkv)。单块数值通过不代表 HAT 等全局模型能无缝分块，也不能保证长片无时序漂移。上线前需要真实素材逐段复核。

## 重建与复测

增强器默认使用可执行文件旁的 `cache/weights` 与 `cache/graphs`，按源内容散列匹配，NCNN 的散列包含参数和权重两份文件。更换权重后需重新转换。更改转换器时应对目标文件另建缓存复核。直接执行源码中的转换脚本时默认写入 `Rust-Backend/cache`。如果增强器在其他目录，可用 `FUI_WEIGHT_CACHE` 和 `FUI_GRAPH_CACHE` 为转换和推理指定相同的绝对路径。软件和模型授权分别核对，不要把用户权重连同构建产物分发。

编译需 Rust stable MSVC、Visual Studio C++ Build Tools 和支持协作矩阵的 glslc。构建脚本先查 `GLSLC` 环境变量，再查本机 VS-GUI-Full 自带编译器及 PATH。清空 target 后需要按[运行库说明](graphs/README.md)恢复 ORT DLL 或指定 `ORT_DYLIB_PATH`。常规运行无需 Python。

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
cargo build --locked --release
cargo clippy --locked --release --all-targets -- -D warnings
$ve = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer'
$py = Join-Path $ve 'python\python\python.exe'
$env:FUI_MODELS = Join-Path $ve 'models'
$env:ORT_DYLIB_PATH = (Resolve-Path .\target\release\onnxruntime.dll).Path
cargo test --release -- --include-ignored --test-threads=1
& $py -B tools\verify.py --all --models $env:FUI_MODELS --shaders 'C:\PortableSoft\VS-GUI-Full\shaders'
```

本机后端 19 项测试和 Clippy 严格模式通过。[GPUI 宿主](../GPUI-3FUI/README.md)另有桌面端、编码队列与硬件验证。需要在新环境重建所列原始模型的缓存时，从本目录执行 `.\tools\prepare_local.ps1`。脚本按本机模型文件名分组，使用 VideoEnhancer 的 Python 和模型架构，仅用于离线准备。普通 ONNX 直接加载。NCNN 三位深验证另见 [ncnn.md](graphs/ncnn.md)。仅用 Vulkan 输出 Y4M、P010、Y412 无需 DXIL 或编码桥。直连 NVENC 需重建 [encode.dll](VULKAN.md)。重新构建 LinAlg 时还要准备 [DXIL、Agility 和可选的编码桥](LINALG.md#构建和复测)。
