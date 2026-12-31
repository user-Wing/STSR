# VideoEnhancer 1.4.3 与 Rust 增强链对照

**最优先的修复是 AniScale2 DITN 的注意力缩放。** 本机权重与上游明确修正的文件相同。旧图和旧参考共享同一错误，迁移分数一度高达 85.63 dB。改用独立注意力参考后，旧图只有 8.21 dB。本轮已修复离线导出与 PTH 缓存选择，新图在 780M 单块测试中达到 139.13 dB。

后续优先补齐分块接缝与切镜测试，再考虑移植窄带融合和 NCNN RIFE。上游没有同条件的 4070 MoeSR 实测，不能把短片总耗时的改善换算成 Vulkan 稳态帧率。

## 对照范围

比较 [1.4.2 到 1.4.3 的发行提交](https://github.com/maxzrb/VideoEnhancer/compare/12dbc8a020f444e841550edb61218d5f9e290bb3...034adc335e883b4359688a9d3e4d27c559e09ecf)，共改动 97 个文件。[发布记录](https://github.com/maxzrb/VideoEnhancer/blob/29deb11fe7660672e085db1db7723c5a01bc317a/docs/codex/STATUS.md#L10)说明 22 个更新的 Python 脚本随主程序发布，独立后端沿用 `2026.12.13.2`。本地仅对源码和 CSV 做静态核对，未运行上游二进制。下文明确区分上游公布的数据、本项目实测以及尚未实施的建议。

## 一、DITN 的修复和证据

[上游的权重处理](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/pytorch/UpscaleTorch.py#L33-L46)同时核对 `DITN_Real` 和文件 SHA-256，[TensorRT 转换](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/convert_tensorrt.py#L211-L218)也使用该修复。训练时 SDPA 按向量维度自动缩放。本机 `AniScale2-DITN-i16-75K-2x.pth` 的四个 ISA 层都保存了未参与训练的 `temperature=1`。每个 8×8 局部窗口的向量维度为 64，正确倍率为 `1/√64 = 0.125`。[上游开发版实测](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-introduction-sources.md#L49-L56)给出的线条 SSIM 从 0.04712 升至 0.96472。

本项目用 [export_sr.py](tools/export_sr.py) 只对指定 SHA-256、架构与窗口执行修复。[Rust 缓存选择](src/graphs.rs)使用 `<摘要>.ditn-v2.onnx`，保留旧文件，不自动回退。用户仍传原始 PTH。其他权重的缓存名不变。旧 ONNX 若被直接作为模型指定，仍按其原图执行。重新导出与复测见[缓存迁移说明](graphs/README.md)。

### 本机实测

| 对照项 | SHA-256 |
|---|---|
| 原始 PTH | `783d332ee5049c5a60fedd6f20573838751cca9d3476b9de55a061a7358b145a` |
| 旧图 | `6a72d5b237182f545fb5fb6f876040751f3f19cdac2b2f94d7e718fec07f0b95` |
| 本机重新导出的图 | `02eec70f29a5cadac5509f77efe7e27115cf2c2f8b3641ba60c9c8c13c72bde4` |

[独立参考](graphs/ditn_reference.py)使用 PyTorch 2.9.0 CPU FP32，在相同模型的四个 ISA 层里执行 `scaled_dot_product_attention`，不读取导出器的缩放常量。输入为 128×128 平面 RGB，每个平面按行编号从 0 开始，依次乘 3、5、7，再对 65536 取余并除以 65535。输出为 256×256。按 16 位档比较量化和编码前的浮点值，保留超出 0 到 1 的结果。所有通道共同计算 MSE，峰值取 1，PSNR 为 `−10 log10(MSE)`。

| 同帧同参考 | 旧图 | 新图 |
|---|---:|---:|
| Rust 图执行器，ORT DirectML 1.24.4，Radeon 780M | 8.2133 dB | 139.1328 dB |
| 离线 ORT CPU 1.29.0 | 8.2133 dB | 143.9097 dB |

旧图在临时目录中作为负例输入，确认 `ditn_sdpa_reference` 会拒绝低于 60 dB 的结果。另从原始 PTH 走完整命令行，用 128×128、12 位 4:4:4、BT.709 的两帧 FFV1 测试片验证 256×256、`yuv444p16le` 输出，只有旧缓存时拒绝启动。后者只验证加载和格式。多块、长片、其他位深和显卡的精度尚未验证。

## 二、分块与时序超分

[分块坐标与拼接](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/utils/TiledInference.py#L6-L88)由 [ONNX](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/onnx/UpscaleONNX.py#L191-L218) 和 [PyTorch](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/pytorch/UpscaleTorch.py#L482-L503) 共用。固定窗贴住首尾，按网络栅格均摊中间窗口。动态窗尽量读取真实邻域。交叠区外半用于上下文，内侧窄带按 `i/(n+1)` 加权，先横向再纵向，交点自然合并四块。只需保存上一行交叠窄带。NumPy 路径先按浮点做差，避免无符号回绕。

[Rust 的 tiles](src/graphs.rs) 保持起点对齐，末块需要时镜像补边，在重叠中线一次切换。[图解析](graphs/onnx.rs)根据 Softmax、SpaceToDepth 或其他算子分别推测 32、2、1 的对齐要求。以宽 960、窗 320、边距 32、对齐 32 为例，现有起点为 0、256、512、640。上游的 SwinIR 专项使用 0、216、424、640。两边使用的栅格与分布均有差别，不能直接把上游旧版本的测量套在 Rust 上。

[上游专项](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-introduction-sources.md#L65-L90)用 16 帧 960×540 输入分别按 256 和 320 分块输出 1920×1080。在两份输出的差图上，计算跨接缝的跳变与距缝 4 至 16 像素处的邻近跳变。AniToon RPLKSRS 的 256 分块结果由 1.620 / 0.327 改为 0.266 / 0.282。另一项固定窗测试中，SwinIR AC 相邻窗口的重叠带预测差由 0.48770 降至 0.00095。两项都是 8 位码值尺度的诊断指标。

**建议的复测顺序**为先比较同配置的 16 位参考和候选实现，再单独诊断窗口接缝。对动态网络可改变分块尺寸，对固定图应移动窗口起点或改变重叠宽度。至少覆盖横缝、纵缝、交点、不整除的尾部和小于窗口的输入。实测逐帧达到 60 dB 之后再考虑替换策略。窗口注意力、全局归一化与纯卷积应分开检验。[Compact](src/compact.rs) 已按卷积层数和缩放留出邻域，直接加权混合会增加读写成本，尚无证据能加速 MoeSR。

### AnimeSR 的状态边界

[上游按源帧组装邻居](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-ordered-backend.py#L223-L289)，[切镜处以本帧替代跨镜邻居](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-ordered-backend.py#L89-L102)。不补帧时，[切镜判断](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/temporal_video.py#L38-L53)同时检查 64×36 预览平均差至少 40 和颜色分布移动至少 40%。补帧时用原有场景检测器。[AnimeSR 的反馈](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/pytorch/UpscaleTorch.py#L424-L476)以块坐标保存上一帧输出与 64 通道状态，首帧或切镜时清空。

[本项目](src/main.rs)已有三帧邻居和切镜重置，[AnimeSR](graphs/animesr.rs)保留整帧反馈。`--tile` 不拆分该状态。当前切镜以稀疏 RGB 平均差判断，默认阈值 0.32。先超再补时，RIFE 的切镜判断发生在超分之后。建议固定源时间轴的切镜标记，并以横移、闪白、硬切和分段续接测试状态是否泄漏。若移植分块，需按镜头与块坐标隔离反馈，尺寸或分块布局变化时重置。

## 三、补帧的坐标、精度与帧时刻

[新版 NCNN RIFE](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/ncnn/InterpolateNCNN.py#L26-L118)按 `flownet.param` 摘要识别五张图。4.25、4.26、4.26 Heavy 按 64 补齐，4.6 与 4.7 按 32 补齐。`rife.Warp` 被改写为位移乘步长、加归一化网格、双线性 GridSample，边缘复制并对齐角点。步长 `[2/(W−1), 2/(H−1)]` 使用补齐后的宽高并以一维向量按通道广播。上游记录的 Vulkan 问题在非方形画面上会混用两项系数，正方形测试难以察觉。

识别到的图用 RGB48 传入传出，按该权重约定交换红蓝通道，禁用 NCNN FP16 存储和计算。[后端选择及插值循环](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/ncnn/InterpolateNCNN.py#L182-L231)按时间顺序执行，4.7 的指定图因曾出现设备丢失走 CPU。未知图会进入 [RGB24 兼容分支](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/ncnn/InterpolateNCNN.py#L120-L165)。本项目增强链禁用该降位路径。目前 [Rust 图执行器](src/graphs.rs)支持已转换的 RIFE PKL 及匹配的 FP32 ONNX，尚未接入 NCNN RIFE。

| 对齐项目 | 上游所核路径 | 本项目 |
|---|---|---|
| 末尾处理 | [长测](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-introduction-sources.md#L60-L63)中 1120 帧二倍补帧输出 2239 帧 | [interpolate](src/main.rs)保持最后一帧至 `N×k`，同例输出 2240 帧 |
| 硬切过渡 | 所核 NCNN 路径在插值时隙填新画面 | 保持上一张原画 |
| 评测帧 | 隐去真实中间帧，用其评运动恢复效果 | 迁移精度须使用同一模型、同一时间点的独立参考，仅比较真实生成帧 |

[GPUI 评测](../GPUI-3FUI/src/encode/integrated.rs)会核对两份文件的帧数和逐帧时间戳，支持两边都采用 `(N−1)k+1` 或都采用 `Nk` 的序列，剔除原画和末尾复制。两份序列长度不一致时需先对齐。按索引筛选尚不能辨认内部切镜直通帧，验证时应排除这些区间。移植 NCNN 前至少用非正方形、非整倍尺寸、水平与垂直独立运动、红蓝色块测试，分别比较 1/4、1/2、3/4 时刻。

[GIMM-VFI](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/pytorch/InterpolateGimmVideo.py#L144-L165)会按权重选择 FlowFormer。[GMFSS](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/pytorch/InterpolateGMFSS.py#L172-L200)对同一对原画复用双向光流与置信度，并让后一张原画的特征延用至下一对。切镜时清空特征。这类优化要求能访问网络中间张量，现有整图 RIFE 接口不能直接复用这些结果。

## 四、选流、像素比例及色彩

| 项目 | 上游行为 | Rust 对应行为及限制 |
|---|---|---|
| 正片与封面 | [探测](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/utils/VideoInfo.py#L108-L118)、[视频解码](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/FFmpegBuffers.py#L98-L110)、[分段解码](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-segmented-backend.py#L151-L159)统一使用 `V:0` 或 `0:V:0`，排除封面与缩略图 | [增强器探测及解码](src/video.rs)、[分段](../GPUI-3FUI/src/video_enhancer/segments.rs)和评测已跟进。增强读取第一条有效视频，普通压制的显式选轨仍有独立编号语义 |
| 非方形像素 | [读取 SAR 与旋转](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/Program.cs#L4966-L5002)，[在宿主滤镜前恢复 SAR](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/FfmpegSettings.cs#L86-L103)，旋转 90° 时取倒数 | Y4M 携带 SAR。裸 P010、Y412 需要外部传参。直连 NVENC 的 IVF 不携带该比例，[当前入口](src/main.rs)拒绝非方形像素，源旋转需先处理 |
| 颜色 | [输出标签](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/utils/VideoInfo.py#L70-L105)覆盖矩阵、原色、传递、范围与色度位置 | 当前增强器面向 SDR，将 RGB 或已识别的 YUV 转为 BT.709 有限范围 4:4:4 16 位。矩阵与范围转换、标签重写不保证已完成任意原色及传递函数转换。禁止把原片标签直接覆盖处理结果 |
| 位深与色度 | [上游高位深参数](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/third-party/RVE/high-bit-depth/src/utils/PixelFormat.py#L80-L105)提升常见 8 位格式名，仍允许 FFmpeg 协商输出。[RTX 分支](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/Program.cs#L415-L456)传输用 P010 或 HDR 的 `x2bgr10le`，未指定输出格式的 H.264 NVENC 仍可能导出 NV12 | 本项目要求增强和成品至少 10 位，16 位档仅用 FP32。P010 按 2×2 平均后量化，对应居中色度。比较时两路应使用相同的采样位置，详见[输出核验](LINALG.md) |

## 五、静态图片及批量处理

新版 [ImageUpscaler](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-image-backend.py#L105-L155)在普通批处理时复用模型，每张图重新建立实际尺寸的帧。ONNX 与 PyTorch 可复用视频的补边和分块逻辑。[主循环](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-image-backend.py#L287-L324)对 CUDA 和 TensorRT 的异常近纯色检查改用 OpenCV 统计，减少大图临时内存。透明通道分离、16 位线性缩放再合并在 [1.4.2](https://github.com/maxzrb/VideoEnhancer/blob/12dbc8a020f444e841550edb61218d5f9e290bb3/cli/embedded-tools/rve-image-backend.py#L237-L246)就已存在，[1.4.3](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/embedded-tools/rve-image-backend.py#L246-L255)延续该处理。

[GPUI 图片输出](../GPUI-3FUI/src/video_enhancer/frames.rs)通过 Y4M 与 RGB48 生成 PNG 或 TIFF，当前无法保留透明通道。[批处理](../GPUI-3FUI/src/video_enhancer/media.rs)每张图独立启动增强器，已有临时文件和同名跳过保护。建议先解决透明通道丢失，再用不同分辨率、透明边缘、纯黑原图、混合宽高比测试批量模型复用。相互独立的图片必须清除时序状态。

## 六、质量评分与速度数据的边界

上游[实测说明](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-introduction-sources.md#L16-L47)的主表来自开发版 `472486a0…`，RTX 3060 Laptop 6 GB，自动精度。后续另有分块等专项。[评测脚本](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/cli/tests/model_quality_audit.py#L59-L152)使用四段 AniDoc 素材，超分每段四帧，分别检查线条结构、色渗、纹理与暗场闪烁。补帧用 13 帧中隔帧取出的七张原画还原六张隐藏真帧，运动区按前后帧差的灰度至少 24 筛选。文件以 FFV1 的 `gbrp16le` 保存，画质误差按 8 位码值尺度统计。模型观感与迁移精度需分开验收。

本地重新读取[质量表](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-quality-2026-12-26.csv)、[补帧分镜表](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-motion-2026-12-26.csv)和[版本配对表](https://github.com/maxzrb/VideoEnhancer/blob/034adc335e883b4359688a9d3e4d27c559e09ecf/docs/model-pairs-2026-12-26.csv)，分别有 135、192、115 条记录。排除旧版 RIFE 4.7 的黑帧与 FlashVSR 失败后，113 项可配对，其中 95 项输出摘要相同。下表为按状态筛选后重新计算的组内中位数，每项只跑过一次。

| 上游短片任务 | 项数 | 总耗时，秒，1.4.2 → 开发版 | 后端渲染，秒，1.4.2 → 开发版 |
|---|---:|---:|---:|
| NCNN 超分 | 21 | 12.898 → 3.879 | 0.540 → 0.520 |
| CUDA 超分 | 47 | 13.944 → 11.999 | 0.580 → 0.530 |
| ONNX 超分 | 28 | 10.712 → 10.350 | 5.565 → 5.430 |
| NCNN 补帧 | 4 | 9.974 → 5.499 | 0.210 → 0.390 |
| CUDA 补帧 | 12 | 14.1505 → 12.1695 | 0.580 → 0.910 |
| BasicVSR++ | 1 | 18.854 → 16.847 | 未报告 |

NCNN 超分总耗时减少约 9 秒，渲染中位数仅减少 0.020 秒。NCNN 补帧改用浮点后，短片总耗时下降，渲染中位数上升。评估 Vulkan 与 LinAlg 时，应在同设备、同输入、同权重、同精度和相同编码预设下分开记录冷启动、预热后出帧、带编码落盘的速度。

### 本机核对 60 dB 判定

FFmpeg 合成十帧 64×64 的 `yuv444p10le`，参考全片 `Y=256、U=V=512`，候选仅第 5 帧将全幅 Y 改成 258。按 `psnr=shortest=1:repeatlast=0` 比较，日志为 `average:68.948125 min:58.948125`。平均数会漏掉这一帧。[GPUI 当前判定](../GPUI-3FUI/src/main.rs)显示平均值和最低值，以最低值判定是否达到 60 dB，评测前也核对色度位置及 SAR。这里实测的是 FFmpeg 滤镜，界面行为按源码核对。验收仍须在有损编码前，对齐所有输入条件，真生成帧单独计分，未测组合保持未验证。
