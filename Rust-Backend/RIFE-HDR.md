# RIFE、超分与 SDR 转 HDR

2026-12-27，Windows x64，3FUI-RS 1.0.0。下面的数值只覆盖表内组合，其他权重、位深、倍率、适配器和片源均需单独验证。

## 使用方法

在「视频超分」开启总开关，选择 RIFE 4.26、补帧倍率 2、先补帧再超分。超分选择 MoeSR 50K GLSL/HLSL 或 RealESR AnimeVideoV3 2×。分块选自动、精度选自动或 FP16、中间位深选 10 或 12。关闭强制普通计算核和 LinAlg。普通编码无需开 NVENC 直连。发布包旁的工具、模型和已准备的权重缓存仍然需要保留。

以 A、B、C 三张原帧为例，时序为 A、X、B、Y、C。RIFE 读取 A/B 和 B/C 作为条件，只推理 X、Y。原帧直接超分，插帧也走同一超分网络。整片恒定帧率输出时，末尾再保持 C 一个时隙以保留时长。跨强切镜不插值，保持前帧。2–8 倍通过同一调度器驱动。普通视频无需在补帧与超分之间生成视频文件。主动使用分段续编时，仍会保留用户要求的分段成片。

| 环节 | 实际路径 |
|---|---|
| 解码 | FFmpeg 解码后得到 16 位 YUV 4:4:4。此处仍有 CPU 与 GPU 之间的数据传输。 |
| 原帧与补帧 | [共享资源](src/vulkan/rife.rs)按 LUID 匹配同一显卡。两个输入和一个输出为共享 FP32 NCHW 张量。Vulkan 预处理，ORT DirectML 运行 RIFE，Vulkan 直接读取插帧。切换显卡或不支持共享时，常规视频可回到兼容路径。 |
| 超分 | [流式引擎](src/vulkan/stream.rs)处理已验证的 2× 权重。宽为 16 的倍数、高为 8 的倍数，输入最多 2,073,600 像素。指定普通核、手动分块、先超分、16 位或其他支持的模型时仍可走常规流式路径，其间可能回读内存。 |
| 交付 | 常规管道提供 10/12/16 位 Y4M。硬件支持时可选 Vulkan → AV1 NVENC 10 位 P010 显存直连，交付 IVF 包并由宿主封装。直连要求先补帧、方形像素，不支持 HDR 映射、分段和实时预览。指定直连但不满足条件时会报错。 |
| 自适应 | 每 128 对有效原帧重新取样，跳过头两对，用 2+4+2 对样本比较重叠执行和先交付原帧。Y4M 每 8 帧依据写入占用调整 1 或 2 个在途缓冲。不会自动改变倍率、位深或编码质量。此策略只在已有调度方式中选择，不能保证全局最优。 |

日志出现 `RIFE DirectML -> Vulkan shared FP32` 表示启用共享。查看 `RIFE generated` 核对实际推理帧数，`RIFE schedule` 显示每对帧的平均时间和选择结果。

## HDR 映射做了什么

当前 [Rust 实现](src/hdr.rs)采用固定的逆色调映射。使用 SDR BT.709 的显示参考假设，以 2.4 次幂还原线性 RGB。设归一化线性亮度为 Y，峰值为 P nit，线性 RGB 各通道乘以 `203 + (P - 203) × max(2Y - 1, 0)²`，再转至 BT.2020 原色、ST 2084 PQ 和 BT.2020 非恒定亮度有限范围。P 可设为 400–2000，界面默认 650。Vulkan 全帧 2× 在[最后一层](shaders/compact.comp)量化前融合，其他常规视频输出使用 CPU FP32 与查找表，无需 NVIDIA 硬件。

原始高光仍有差异时，这种处理可以拉开亮度。已经截断成同一个白值的云层、灯光或字幕无法凭一条曲线区分，纯白字幕也可能被提到峰值。转换原色不会凭空增加原片颜色细节。手动和实时预览会转回 SDR，实际亮度请以 HDR 设备播放成片为准。

- 本机随包 FFmpeg 通过 `ffmpeg -h filter=libplacebo` 可查到 `inverse_tonemapping`。这是可比较的非神经网络方案。增强页使用上面的自有曲线，和杜比页使用已有 HDR 信息的 libplacebo 转换分开。
- [HDRTVNet](https://github.com/chxy95/HDRTVNet) 和 [HDRTVNet++](https://github.com/xiaom233/HDRTVNet-plus) 使用学习型 SDR 到 HDR 重建。模型可以估计缺失内容，不能证明与原母版一致。本版未集成这些模型或 RTX Video HDR。评估学习方案还需对齐 SDR/HDR 对照素材，检查切镜与运动时的闪烁、肤色、字幕和局部高光。

## 数值验收

[RIFE 对照脚本](tools/verify_rife_stream.py)仅用于离线 QA。取 [source.mkv](runs/source.mkv) 开头 3 张连续画面，192×128、24 fps，升至 YUV444P16。PyTorch 运行原版 IFNet 4.26 和同一份 Compact 权重的 FP32 参考实现，插值时刻为 0.5。独立 NumPy 双精度公式生成 PQ 参考值。取编码前 384×256 的 5 帧 4:4:4 数据，按各目标位深满码和每帧三个平面的合并 MSE 计算 PSNR。原帧 A/B/C 与生成帧 X/Y 单独取最小值，排除切镜与尾帧保持。相同输出记为正无穷。

| Radeon 780M | 输出 | 原帧最低 dB | 生成帧最低 dB |
|---|---|---:|---:|
| MoeSR 50K GLSL / HLSL | SDR 10 | 78.729 | 78.810 |
| MoeSR 50K GLSL / HLSL | SDR 12 | 84.282 | 84.528 |
| MoeSR 50K GLSL / HLSL | PQ 650 nit 10 | 84.925 | 81.311 |
| MoeSR 50K GLSL / HLSL | PQ 650 nit 12 | 89.273 | 90.291 |
| RealESR AnimeVideoV3 | SDR 10 | 71.821 | 71.861 |
| RealESR AnimeVideoV3 | SDR 12 | 77.245 | 77.308 |
| RealESR AnimeVideoV3 | PQ 650 nit 10 | 77.803 | 77.940 |
| RealESR AnimeVideoV3 | PQ 650 nit 12 | 83.922 | 84.008 |

MoeSR 两种后缀分别从原文件进入，均验证共享路径和实际生成帧数，表内精度一致。独立 CPU 映射使用同一输入的三张原帧，400/650/2000 nit 和 10/12/16 位共 9 组，最低 86.45 dB。达到 60 dB 说明表内实现与同算法参考输出一致到生产容差。真实 HDR 内容的还原程度需要另行评价。

640×360 的 24 fps、10 位 FFV1 测试图前 32 个输出时隙与同机兼容路径对照，按 16 张原帧与 16 张生成帧分开统计。780M 上 MoeSR 10 位生成帧最低 87.03 dB，RealESR 12 位最低 86.19 dB。RTX 4070 Laptop 上使用 FFmpeg 逐帧 PSNR，两者 10 位生成帧分别最低 89.43、80.46 dB。此处对照为编码前的 YUV444P10/12，未据此推断 NVENC 的有损输出质量。另以 7 帧含强切镜素材验证 14 帧输出、只推理 5 帧。测试了 1 和 3 帧截取，实际生成 0 和 1 帧。

```powershell
# 在 Rust-Backend 中，已离线准备本机模型后运行。
$ve = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer'
$pkg = (Resolve-Path '..\GPUI-3FUI\dist\3fui-rs').Path
$env:Path = "$pkg\tools\ffmpeg;" + $env:Path
& "$ve\python\python\python.exe" -B .\tools\verify_rife_stream.py --exe "$pkg\3fui-rs.exe" --videoenhancer $ve --input .\runs\source.mkv "$pkg\models\shaders\moesr-50k.glsl" "$pkg\models\shaders\moesr-50k.hlsl" "$pkg\models\PTH\realesr-animevideov3.pth"
```

## 含编码的短片吞吐

780M 短片使用旧 1.0.0 和本轮 1.0.0 内核，同一模型和片段，RIFE 4.26 2× 后超分 2×，10 位 Y4M 管道，FFmpeg Lanczos 转 4:2:0，libsvtav1 CRF 36、LP=4、请求 preset 10，4K 实际选用 9。帧数除以启动进程至 MKV 写完的总秒数，单位为输出帧/秒。4K 记录两轮原始测量，第一轮 RealESR 期间有短暂编译负载。短片受冷启动和显存压力影响，不代表长片稳态上限。

| 输入与输出 | 模型 | 旧版 | 新版 |
|---|---|---:|---:|
| 640×360 → 1280×720，72 帧 | MoeSR | 15.01 | 18.36 |
| 640×360 → 1280×720，72 帧 | RealESR | 8.76 | 10.33 |
| [1080p](runs/hd-hevc10.mkv) → 2160p，24 帧 | MoeSR | 1.64 / 2.00 | 3.10 / 3.51 |
| 1080p → 2160p，24 帧 | RealESR | 0.94 / 0.87 | 1.21 / 1.20 |

4070 Laptop 上的独立后端以 640×360 的 24 fps 测试图运行 RIFE 2× → 超分 2× → AV1 NVENC P4、VBR CQ28。两款模型均由 ffprobe 回读 1280×720、48 fps、72 帧、yuv420p10le，各生成 36 帧。两次调度分别选中重叠执行、先交付原帧。该机有其他 GPU 负载，此次不报告 4K 稳态吞吐。
