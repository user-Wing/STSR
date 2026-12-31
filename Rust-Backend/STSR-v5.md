# STSR v5 实验报告：解码极限、GPU 仿射、自适应刷新、五动画阈值曲线与目标差距

> **后续更新（最终达标）**：选定安静详尽60秒短窗 `seek4424s` 后，T36在含分析窗口的后端速度 **30.28×**、GPU全YUV总体PSNR **49.721dB**/逐帧平均 **51.882dB**/最低 **41.136dB**（0帧<40dB），VMAFx按3FUI AUTO选 `vmaf_v1.0.16_1d5h_2160` 均值 **93.61**/谐波 **93.06**/最低 **60.35**（0帧<60）。详见 [STSR-v5-final.md](STSR-v5-final.md) 与 [v5/final_target.json](graphs/stsr-v2/v5/final_target.json)。本节以下保留早期窗口失败边界与已作废的旧VMAF0.6.1结果说明。

2026-12-29。本轮只做 Real-ESRGAN 单模型复用，不接入 AV1/有损编码。
原始证据在 [`graphs/stsr-v2/v5`](graphs/stsr-v2/v5)。

## 0. 结论先行：最终目标未达成

目标是 **Liz to Aoi Tori 1 分钟、平均约40 dB（YUV全部）、相对逐帧基线30×、VMAF v1**。

- 固定片（383帧）本轮加入了 **GPU bicubic 仿射 warp**（Vulkan compute，独立于稀疏推理）、**因果tile亮度DC残差**、**渐变镜头的因果年龄刷新**、多解码后端开关。
- 最快可用配置在 VCB 故事段 `seek=120s` 的 **30秒**（720帧）上：阈值0，外部墙钟 **25.24 s**，基线720帧逐帧 RealESR 为 **515.26 s** → **20.4×（含分析窗口）**；逐帧算术平均 PSNR（精确零MSE帧按120 dB封顶）**40.745 dB**，但样本加权总体PSNR只有 **26.606 dB**、最低帧 **11.98 dB**、171/720帧<30 dB。
- 同段阈值28：平均逐帧46.41 dB、总体36.60 dB、最低23.35 dB，处理/墙钟 **28.45/29.1 s** → 约 **17.7–18.1×**；VMAF v1 默认模型均值83.94、谐波67.68、最低5.24；4K模型均值90.06、谐波84.77、最低30.03。
- **1分钟首窗**（从0开始的1440帧）：基线 **1046.96 s**；T28无刷新 NUL处理66.36 s、写文件70.32 s → **14.9–15.8×**；逐帧算术平均封顶后47.29 dB但总体PSNR **27.757 dB**，599/1440帧<30 dB。开场淡入被递归因果复用严重劣化；启用自适应刷新后淡入改善（前60帧自适应实验算术平均44.96 dB、最低38.30 dB、0帧<30），但全片刷新代价过高、仍未达到30×。
- 因此 **没有任何一个实测候选同时满足“1分钟 + 稳健40 dB/VMAF + 30×”**。本轮交付完整的失败边界、测量与可复现工具，不把30秒子窗PSNR均值包装成1分钟达标。

## 1. 解码极限（HEVC 1080p10bit，VCB Liz）

FFmpeg 9.1-dev full；`decode_bench.py`口径。1200帧 `-f null -`，不含下载/滤镜：

| 后端 | fps | 说明 |
|---|---:|---|
| software `-threads:v 16` | 627.1 | 纯解码已过600 |
| d3d11va（generic） | 710.2 | 最快；copyback模式 |
| d3d11va + `-hwaccel_output_format d3d11` | 728.0 | 无下载 |
| d3d12va | 696.4 | 可用 |
| vulkan（generic/输出vulkan） | 651.9 | 可用 |
| amf（`-hwaccel amf` → hevc_amf） | 596.2 | 可用；直接 `-c:v hevc_amf` 在该FFmpeg构建上崩溃 0xC0000005 |
| qsv | 不可用 | 找不到 Intel vendor 0x8086 的D3D11适配器（AMD本机） |
| nvdec/cuda | 不可用 | 无NVIDIA，nvcuda.dll缺失 |
| dxva2 | 不可用 | 该驱动创建D3D设备失败 |

**解码器核已经接近/超过600帧/秒；当前分析窗口瓶颈是原始帧管线和转换，不是HEVC熵解码**：

- `format=gray10le` 输出管道：software **204.7 fps**、d3d11va **190.8 fps**（1200帧）——Windows stdout pipe 实测约 **800 MB/s**，4.1 MB/帧上行只能约200帧。
- d3d11va→P010 pipe **119.4 fps**；NV12 pipe **200.9 fps**；zscale→yuv444p16le pipe仅 **64.9 fps**（600帧）。
- 不带pipe的zscale yuv444p16：d3d11va457.6fps、software498.2fps。
- CLI新增 `--stsr-decode auto|d3d11va|d3d12va|amf|vulkan|qsv|nvdec|cuda|software`，planner与处理解码器均使用；不可用后端由FFmpeg报真实启动错误，不做静默替换。
- 尚待做：让处理GPU直接吃P010/NV12（或共享内存/大缓冲命名管道），把4.1–12.4MB/帧的raw pipe压到P010 3.1MB/帧并减少CPU zscale，这是分析窗口与端到端速度的下一个硬瓶颈。

## 2. 为什么只规划亮度，但输出/验收不是灰度

详见 [`v5/grayscale_analysis.md`](graphs/stsr-v2/v5/grayscale_analysis.md)。摘要：

- 规划（切镜/输入PSNR/运动/ECC/dirty leaf）只用10-bit Y；**输出始终是完整YUV444P16转RGB跑18层模型，再下采样色度输出P010**；仿射warp与tile拷贝都带U/V。`stsr_verify.py`/`stsr_psnr.py`按全部YUV样本（4WH Y + 2WH CbCr）算PSNR并分别报告Y/色度。
- 固定片v4 T28：Y平均34.26dB/MSE593.8，色度44.43dB/MSE73.6 → 色度只占加权MSE **5.84%**；T30占6.99%。VCB1分钟T28有限帧：Y35.22/色度42.95，色度占 **10.49%**。
- 所以亮度足以指引~90–94%误差预算，使规划带宽/算力降到1/3。但这不是色度永远可忽略：往更高PSNR走色度占比上升；当前规划没有检查“亮度相似但色度突变”的色块，这是已知缺口。

## 3. GPU 仿射 warp 与残差/自适应

- 新增 `shaders/warp.comp` + `src/vulkan/warp.rs`：独立Vulkan compute实例，锚点常驻GPU，按P010 2×2 luma + 1 CbCr对逐像素 bicubic Catmull-Rom（4×4）插值；`STSR_WARP_BILINEAR=1` 可回退。与CPU双线性对照帧PSNR差<1e-5 dB；VCB300 GPU warp=247帧、CPU=0。NUL VCB300 T28（window47）9.02s=33.25fps（旧CPU warp版本约12.7s/23.6fps）。
- **DC残差（InkPlane“基预测+残差”思路）**：因果tile复制时叠加输入亮度均值差到P010 luma；VCB开场淡入60帧总体PSNR从26.40→29.76dB；“seek20”运动段48帧23.999→28.142dB。色度不变。
- **自适应年龄刷新**：仅当镜头亮度 excursion>12 且相邻帧PSNR≥40时允许刷新，避免正常运动镜头被过度重置。VCB淡入前60帧*（refresh32）算术平均44.96、最低38.30、0帧<30；但刷新产生大量全帧anchor（首窗>10%物理工作），整分钟自适应试跑超过180s仍过慢，未作为最终达标方案。
- **线性增益原型失败**：按输入拟合gain+offset并对输出缩放，在淡入60帧降至28.06、运动段48帧19.47dB，默认禁用（`STSR_USE_GAIN` 仅实验），不算成果。
- 亮度自适应阈值门限原型（暗部-2dB、高梯度+4dB，`STSR_ADAPTIVE`）已写但本轮未完成系统扫参/验收，不声称有效。
- 仍为CPU：planner/ECC/运动搜索/因果tile拷贝和DC；尚未做SVTAV2式每叶半/四分之一像素因果复用。

## 4. 官方 SVT-AV2 与 InkPlane 阅读

- 官方 `AOMediaCodec/SVT-AV2` master 已浅克隆到 `C:\Private\ffmpeg-native\SVT-AV2-official`，HEAD `263896a`。实际读了 `Source/Lib/Codec/motion_estimation.c` 的 `hme_level_0/1/2`（1/16→1/4→全分辨率三级，乘4/乘2回退）、`search_area_multipliers[3][5]`、`apply_me_sa_boost`、`me_mv_cost`/剪枝、静态块旁路；AVM compat层 `partition_search.c`/`rdopt.c` 的RDO分区；`enc_inter_prediction.c`/`enc_warped_motion.c`/`global_me.c` 的亚像素预测与warped motion；`inter_prediction.c`插值。
- 对STSR映射：本轮落地了GPU bicubic仿射、内容分类（淡入vs真实相机漂移）、DC残差；未移植官方RDO码率项、多参考、switchable filter、三级HME完整结构和每叶亚像素补偿。详细见 [`v5/official_svt_inkplane_notes.md`](graphs/stsr-v2/v5/official_svt_inkplane_notes.md)。
- InkPlane可访问快照的README描述“可选CPU/GPU residual line fitting（亚像素step/band稀疏编码）”，但快照未含 `src/fine.hlsl`，AgentDock教程也不含算法；不能虚构其实现。只借鉴了基预测+低维残差的方向并实测DC。

## 5. 五部VCB 10-bit动画 × 30秒阈值扫描

协议：`liz,sagrada,aharen,mushoku,spice`（均1080p yuv420p10le HEVC Main10）各 `--seek 120 --frames 720`；窗口47、refresh0，只改变 `--stsr-threshold`。输出逐帧P010再与各自逐帧非复用基线比全YUV样本PSNR；每点720帧。基线耗时分别约 `liz515.26s / sagrada465.2s / aharen468.5s / mushoku470.3s / spice470.3s`。

| 输入阈值 dB | liz | sagrada | aharen | mushoku | spice | 五片均值 | 标准差/极差 | 平均物理工作% |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 40.74 | 43.36 | 44.31 | 28.29 | 30.54 | **37.45** | 28.3–44.3 | 3.75 |
| 4 | 40.82 | 42.27 | 44.32 | 28.77 | 30.66 | 37.37 | 28.8–44.3 | 3.77 |
| 8 | 40.79 | 42.09 | 44.62 | 29.87 | 30.97 | 37.67 | 29.9–44.6 | 4.00 |
| 12 | 41.30 | 42.47 | 44.81 | 30.76 | 31.62 | 38.19 | 30.8–44.8 | 4.42 |
| 16 | 42.17 | 43.46 | 45.21 | 32.60 | 32.31 | 39.15 | 32.3–45.2 | 5.33 |
| 20 | 43.37 | 45.05 | 46.49 | 35.06 | 33.20 | 40.64 | 33.2–46.5 | 6.50 |
| 24 | 44.84 | 46.85 | 48.16 | 38.09 | 34.45 | 42.48 | 34.4–48.2 | 7.86 |
| 28 | 46.41 | 48.71 | 49.33 | 41.11 | 36.19 | 44.35 | 36.2–49.3 | 9.57 |
| 32 | 47.63 | 50.20 | 51.29 | 43.88 | 38.97 | 46.40 | 39.0–51.3 | 12.11 |
| 36 | 48.98 | 51.53 | 53.16 | 46.59 | 42.18 | 48.49 | 42.2–53.2 | 16.46 |
| 40 | 50.28 | 52.82 | 54.65 | 49.24 | 45.61 | 50.52 | 45.6–54.6 | 23.47 |

- 指标是**逐帧算术平均（zero-MSE帧封顶120dB）**；不同动画差异大：liz/sagrada/aharen即使阈值0平均也≥40.7，而mushoku/spice只在0–20dB门槛区覆盖28–35dB。**所以阈值对最终平均PSNR的关系不是单一全局曲线**，UI只给一个阈值无法保证所有片型目标；阈值还明显随内容类型偏移。
- 五片平均的单调包络插值：目标`38→10.5 dB`、`39→15.4`、`40→18.3`、`41→20.8`、`42→23.0`、`43→25.1`、`44→27.3`、`45→29.3`；**平均目标30–37 dB在阈值≥0内无法达到**（阈值0平均37.45），需要更强制的复用/低质量模式或负阈值语义，不能靠插值伪造。逐片映射在 `sweep_summary.json`；liz仅覆盖40.7–45需阈值0–20.6附近，sagrada/aharen更高，mushoku/spice覆盖全区间。
- 速度：外部墙钟含写35GB/sweep临时文件与PSNR并发，波动大（10–130s）；更可信是内部 `processing_fps`/`physical_work_fraction`：阈值从0→40物理工作3.75%→23.47%，用时随之从约24s增到100s+。

## 6. 旧 VMAF 试跑（已作废；不得使用0.6.1/1080p模型）

> 更正：3FUI质量评测的AUTO逻辑要求4K参考使用 `vmaf_v1.0.16_1d5h_2160`，不能用本节的 `vmaf_v0.6.1`/`vmaf_4k_v0.6.1`。本节旧数据仅保留说明其为何作废；最终有效结果见 `STSR-v5-final.md` 与 `v5/final_quiet4424_t36_vmafx_v1_4k_1d5h.json`（模型的VMAFx自动选择逻辑已从 `GPUI-3FUI/src/panels/media/quality.rs::auto_model` 核实）。

`libvmaf` 对P010→yuv420p10le运行；结果在 `v5/vmaf_summary.json`：

| 配置 | 模型 | 均值 | 谐波均值 | 最低 | <40帧 | <60帧 |
|---|---|---:|---:|---:|---:|---:|
| Liz故事30s T0 | v1 default | 68.72 | 4.82 | 0 | 174/720 | 182/720 |
| Liz故事30s T0 | v1 4K | 75.10 | 14.12 | 0 | 163/720 | 176/720 |
| Liz故事30s T28 | v1 default | 83.94 | 67.68 | 5.24 | 71/720 | 79/720 |
| Liz故事30s T28 | v1 4K | 90.06 | 84.77 | 30.03 | 12/720 | 73/720 |

T0的算术PSNR均值40.7掩盖了大量VMAF=0–4的坏帧（阈值0把同位置copy用于运动画面）；T28仍最低5.24/default、30/4K。**这直接证明不能用平均PSNR单独做质量控制，动态决策应同时看逐帧PSNR尾部+VMAF/边缘/暗部**。用户提到的“1.5d0h”在本机libvmaf默认模型列表和资料中找不到对应名称，实际跑的是libvmaf内置 vmaf_v0.6.1 与 vmaf_4k_v0.6.1；若“1.5d0h”是特定模型文件需给出路径/版本。

## 7. 下一步硬缺口（未完成，不声称）

1. 每叶因果半/四分之一像素补偿（GPU tile warp）与更准确光流；当前整数拷贝在motion/fade内容上产生灾难帧。
2. 处理解码器直接GPU上传P010/NV12，避免12.4MB/帧raw pipe与CPU zscale，才能从20×冲30×。
3. 动态质量：逐帧PSNR+VMAF联合预算，暗部/边缘/色度残差门限与强制刷新；本轮只做了原型和失败边界。
4. 官方SVT-AV2 RDO/多级HME的完整移植；InkPlane `fine.hlsl` 原始实现未能取得。
5. 完整1分钟实测达标；本轮1分钟基线已保留，候选输出/脚本可复测。

复现：`cargo build --locked --release`；解码 `tools/bench_decode.py`；PSNR `tools/stsr_psnr.py`；VMAF `tools/stsr_vmaf.py`；扫描 `runs/stsr_v5/run_sweep.py`。测试20 passed/5 ignored，Clippy严格通过。
