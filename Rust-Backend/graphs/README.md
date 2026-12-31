# RIFE、AnimeSR 和单帧图执行

主程序用 Rust 调度帧和模型。RealHatGAN-JP-Illustration-2x-fix1 和三份已校验内容的 SPAN 在 10/12 位、混合精度、宽高均大于 96、分块 128 时优先使用原生 Vulkan 协作矩阵。具体权重、分块误差和限制见[性能报告](../PERFORMANCE.md)。`--plain` 可让这些模型使用原图。

其余图通过 ONNX Runtime 的原生接口执行。Windows 默认使用 DirectML，禁用自动回退到 CPU。设置 `FUI_GRAPH_DEVICE=cpu` 可显式使用 CPU 作为对照，`FUI_GRAPH_DEVICE=dml` 可指定 DirectML，两者都跳过原生图优化。切换设备或运行库需要重启进程。下表记录原图路径的精度。

## 本机准备

运行时要求 x64 的 ONNX Runtime 1.24 或更新版本。指定 `ORT_DYLIB_PATH` 为 `onnxruntime.dll` 的完整路径，或将同一发行版的运行库放在程序旁。DirectML 版要一同提供 `DirectML.dll` 等配套文件。可在 Rust-Backend 下用 PowerShell 7 准备独立目录，示例使用本次验证的 1.24.4 版本。

```powershell
$ve = "C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer"
$py = Join-Path $ve "python\python\python.exe"
$env:FUI_MODELS = Join-Path $ve "models"
$runtime = Join-Path $PWD "tools\ort-1.24.4"
$env:FUI_WEIGHT_CACHE = Join-Path $PWD "cache\weights"
$env:FUI_GRAPH_CACHE = Join-Path $PWD "cache\graphs"
python -m pip install --no-deps --no-compile --only-binary=:all: --python-version 3.12 --target $runtime onnxruntime-directml==1.24.4
$env:ORT_DYLIB_PATH = Join-Path $runtime "onnxruntime\capi\onnxruntime.dll"
$pairs = (Get-ChildItem -Path "$env:FUI_MODELS\Frame-Interpolation\RIFE\*.pkl").FullName
& $py -B graphs/export_rife.py @pairs
& $py -B graphs/export_animesr.py "$env:FUI_MODELS\PTH\AnimeSR-V2-4x.pth"
& $py -B tools/export_sr.py "$env:FUI_MODELS\PTH\AniScale2-DITN-i16-75K-2x.pth"
cargo test --release graphs:: -- --include-ignored --test-threads=1 --nocapture
```

准备运行库、离线转换权重及生成 PyTorch 对照时需要 Python。RIFE 和 AnimeSR 的导出脚本默认从权重所在的 VideoEnhancer 安装中读取网络定义。若移动了原始权重，用 `--videoenhancer` 指定安装目录。两者缓存存放于 `cache/graphs`，也可以设置 `FUI_GRAPH_CACHE`。文件名包含原始文件的 SHA-256。更换权重后需重新导出。常规运行传原始文件路径即可。

### AniScale2 DITN 缓存迁移

本次只修正 SHA-256 为 `783d332ee5049c5a60fedd6f20573838751cca9d3476b9de55a061a7358b145a` 的 2× 权重。按上面的 `tools/export_sr.py` 命令重新导出一次。若权重已移走，追加 `--backend "$ve\python\backend"`。默认在 `cache/weights` 或 `FUI_WEIGHT_CACHE` 下生成 `<SHA-256>.ditn-v2.onnx`。原 PTH 和普通 `<SHA-256>.onnx` 文件保留。通过 PTH 加载时只查新图，缺失时明确报错。直接打开旧 ONNX 文件仍会按文件原样执行。

旧缓存对旧 Spandrel 参考的 85.6264 dB 已作废，两边都使用未训练的注意力缩放。新缓存针对四个 ISA 层将缩放修正为 1/8。[离线参考](ditn_reference.py)直接用 PyTorch 的 SDPA 求注意力。按上述 VideoEnhancer 目录准备后，可运行 `cargo test --release ditn -- --include-ignored --nocapture` 重测。相同输入、独立参考下，旧图仅 8.2133 dB，新图为 139.1328 dB。详见[上游对照与验证方法](../VIDEOENHANCER-1.4.3.md)。

## 模型边界

- RIFE 4.25、4.26 和 4.26 Heavy 可直接选择相应的 `.pkl`。每组权重只需一份动态图。两张 RGB 帧和时间平面均为 FP32，右侧与底部补零至 64 倍数，生成后裁回。也接受同一输入输出约定的 RIFE ONNX。
- AnimeSR V2 按前、中、后三帧加上一次 4 倍输出和 64 通道隐藏状态运行。向右、向下镜像补齐至 4 倍数。镜头切换时由帧服务器重置状态。模型保留整帧反馈，1080p 下仅两块 FP32 反馈就约 886 MiB，大分辨率先验收内存占用。
- 单帧 ONNX 读取 NCHW RGB、同类型 FP32 或 FP16 输入输出，要求单一等比例整数倍率。直接从绑定输入尺寸后的图推导倍率，无法推导时才使用探针。默认动态块约 128 像素，静态图使用模型原尺寸。相邻块裁去交叠区外半段，超出图像边界处镜像补齐。窗口注意力和全局归一化会受块大小影响。
- 单帧 PTH 见 `../tools/export_sr.py`。六份 PLKSR 导出时对部分通道做卷积再拼接，避免原位更新产生不兼容的散射操作。OmniSR 在导出后通过 `lower_omni.py` 把固定单批次的五维矩阵乘转为四维，再还原批次轴。
- 运行前检查已声明的张量、权重和类型转换，拒绝 8 位量化和 16 位档下的 FP16 图。图内整数索引与布尔掩码不代表图像降位。该检查无法证明任意第三方自定义算子的内部精度。

## 本机验证

2026-12-26，Radeon 780M、ONNX Runtime DirectML 1.24.4。详细记录见 [psnr.csv](psnr.csv)。测试在编码前直接读取 RGB 浮点输出，以 1 为峰值，汇总同一帧全部通道的均方误差再计算 `-10 log10(MSE)`。结果相同时记正无穷。验收线为 60 dB。表中数值仅限这些输入和执行条件。

| 组别 | 参考与样本 | 最低 PSNR |
|---|---|---:|
| RIFE 三份权重 | 原始 PyTorch FP32，192×128 平移 6 像素，分别检测 t = 0.25、0.5、0.75 的生成帧 | 136.77 dB |
| AnimeSR V2 | 原始 PyTorch FP32，93×61，连续 24 个递归步骤，首尾重复边界帧 | 67.84 dB |
| 26 份单帧 PTH，经去重为 25 张图 | PyTorch FP32，各 128×128 一帧，本次仅重测 AniScale2 DITN，使用 SDPA 参考 | 99.35 dB |
| 本机 28 份 ONNX | 同一模型的 ORT CPU 路径。5 份 FP16 接口仅用 12 位档，23 份 FP32 接口用 16 位档 | 69.76 dB |
| 其中 RealHatGAN-JP-Illustration-2x-fix1 | 128×128 → 256×256，单块 | 138.27 dB |

RIFE、单帧 PTH 与 ONNX 的测试输入为各像素在单个平面内的行优先序号分别乘 3、5、7，再对 65536 取余并除以 65535。RIFE 第二帧循环右移 6 像素。AnimeSR 从零号帧开始，平面连续序号乘 7，加上帧号乘 999，再按同样方式取余和归一化。除指定的 RealHatGAN 外，动态 ONNX 使用 64×64 样本，静态 ONNX 按原生输入尺寸测试。

组合测试以 191×109 输入验证 RIFE 4.26 与两份 Compact 图共存。Compact 128 分块相对整帧的 PSNR 为 154.22 dB。以上精度测试不覆盖真实长片、多块 HAT 画面的接缝、编码损失或其他硬件。应按相同区间、精度和帧时刻另行验证实际素材。
