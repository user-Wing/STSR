# Real-ESRGAN 单模型复用：硬件 10-bit 预处理、窗口化长片流水线与 35 dB 质量（v4）

> 2026-12-29 后续 v5 实验（多后端解码极限、GPU bicubic仿射、自适应刷新、五动画阈值曲线、VMAF与最终目标差距）见 [STSR-v5.md](STSR-v5.md) 与 [graphs/stsr-v2/v5](graphs/stsr-v2/v5/README.md)。本节以下保留 v4 硬件解码/窗口版本的实测记录。

固定片：`C:\Private\ffmpeg-native\deps-full\AV2\SVT-AV2-Media\Original-MKV\1080p-2D.mkv`
（1920×1080、24000/1001 fps、383 帧、15.974 s，SHA-256
`2b3b806a4e058c336b031249fba39dc07713fe35348140466a0ea0a646e73742`）。
模型：`realesr-animevideov3.pth`（Compact pack `2b9ab1ca55ad91f6b838ecff83860943bcd50253223317beedb177610bbf3ff6`）。
机器：Ryzen 7 7840HS / Radeon 780M / 31 GB RAM / Windows x64 / Rust 1.101.0。
**只做 Real-ESRGAN 单模型复用；没有混合模型、没有 AV1/有损编码进入计时；所有速度均为后端链。**
大体积 P010 测完均已删除，证据在 [`graphs/stsr-v2/v4`](graphs/stsr-v2/v4)。

## 1. 当前实测结论（固定片）

默认参数已改为：`--stsr-block 32 --stsr-threshold 28 --stsr-motion-radius 24 --stsr-warp-interval 47`。
阈值提高是质量/速度权衡：输入亮度块 PSNR ≥28 dB 才复用。

| 口径 | 实测 |
|---|---:|
| **默认预处理（`--stsr-plan-only`，build_plan）** | **2.613–2.649 s**；进程墙钟 2.766–2.807 s（两次） |
| **stage2 预载计划（NUL，P010 输出）** | **13.137 s → 29.155 fps** |
| 相对全帧非复用整片基线（245.251 s → 1.562 fps） | **18.66×**（较旧 34.2 fps 下降，见下） |
| 含预处理端到端（2.807+13.137 估） | 约 15.9 s → 24.1 fps（7.9×） |
| 复用像素率 / dirty leaf | **97.306%** / 2.69% |
| 需 GPU 计算帧 / 全复用帧 / 仿射 warp 帧 | 85 / 298 / 91 |
| 全帧 anchor / 调度计算矩形 | 5 / 689 |
| 物理 patch 工作 | **4.973%**（19.05 满帧等价） |
| GPU fence wait | 11.425 s（浮点/稀疏引擎是主瓶颈） |
| CPU warp / assembler / decode 线程 | 2.904 s / 4.653 s / 10.013 s（均与 GPU 重叠） |

**质量（全 383 帧对同模型、同输入、非复用基线 P010，3840×2160 PSNR，峰值 1023）**

| 阈值 | 总体样本加权 PSNR | 逐帧平均 PSNR | 最低逐帧 | <30 dB 帧数 | 平均 SSIM-Y | 最低 SSIM-Y |
|---|---:|---:|---:|---:|---:|---:|
| 24（旧默认） | 30.46 dB | 32.57 dB | 27.96 dB | 225/383 | 0.9454 | 0.9165 |
| **28（新默认）** | **33.96 dB** | **35.66 dB** | **30.49 dB** | **0/383** | **0.9696** | **0.9450** |
| 30（更高质量档） | 35.57 dB | 37.29 dB | 30.49 dB | 0/383 | 0.9773 | 0.9450 |

阈值 28 达到“平均逐帧 PSNR 约 35 dB”且每一帧都 ≥30 dB；代价是计算帧 85/383、物理工作 4.97%，
stage2 由旧 34.2 fps 降到 29.15 fps（18.66×，不再达到 20×）。阈值 30 为 26.49 fps / 16.96×。
**没有把 28 的 35.66 dB 说成 30 dB 逐帧全过：实际最低 30.49 dB，全部过线。**

## 2. 预处理提速到 <3 s 做了什么

`STSR preprocess profile` 最近一次默认档实测：

| 阶段 | 时间 | 说明 |
|---|---:|---|
| `hash` | 0.004 s | 计划版本 8：输入改为常量开销指纹 `v9:size:sha256(head1MiB+middle1MiB+tail1MiB)`，不再整片/整模型重复扫大文件；模型仍整文件 SHA-256。 |
| `decode_luma` | **1.843 s** | `ffmpeg -hwaccel d3d11va -vf format=gray10le -pix_fmt gray10le`，硬件解码后直接取 Y，转成 **full-range 10-bit** 0..1023；与旧 `format=gray` 的 full-range 语义对齐（旧 8-bit 值 ×4），不再做 8-bit gray，也不额外跑 `extractplanes` 的 limited→full 后处理。 |
| `cuts`（含并行 coarse） | 0.120 s | 32-bin 直方图+MAD 切镜与 480×270 采样在 `thread::scope` 中并发。 |
| `keyframes` | 0.000 s | FFprobe 关键帧线程与亮度解码并行，join 时已完成。 |
| `adj_psnr` | 0.060 s | 全片相邻帧 PSNR 用 8 线程分块并行。 |
| `ecc_affine` | 0.396 s | 漂移镜头仿射估计改为**16 个连续帧块并行链**，每帧仍做全 coarse 网格采样、10 次 Gauss-Newton 迭代；每块从 identity 重启。比逐迭代 16 线程 spawn 的 10k+ 线程更稳，且仿射矩阵与旧 14 次全采样版本差在 1e-5 量级。 |
| `causal_frames` | 0.190 s | 非漂移镜头的叶块判定/运动搜索/四叉树合并/矩形调度按镜头内帧并行。 |
| **合计** | **2.613 s** | 计划 JSON 序列化+写盘约 0.004 s；总墙钟约 2.77–2.81 s（含进程启动）。 |

**硬件解码链的关键坑**：

1. 去掉了 `-noauto_conversion_filters`（仅 STSR 路径），否则 D3D11VA 的 NV12/P010 不能直接进 zscale。
2. 最终处理解码器（`src/video.rs`）改为 `-hwaccel d3d11va` + 直接 `zscale...,format=yuv444p16le`。尝试过先 `format=yuv420p10le` 再 zscale：虽然 Y 一致，但 8-bit 源色度上采样舍入使 U/V 每个样本最大差 32（16-bit 容器的半 10-bit 步），整体 PSNR 掉约 1.3 dB；去掉前缀后硬件解码与软件解码在 VCB 10-bit 实测的 Y/U/V 平面**逐样本相等**（测试片与 VCB 样本 min/max diff 均 0）。
3. `std::process::Command::output()` 在 Windows 读 1.59 GB 管道会花约 41 s；已改为 8 MiB 手动分块读写，同数据约 1.3–1.8 s。不能改回 `output()`。
4. 预处理只做一次的量级从旧 18.5 s 降到 **2.6 s**；其中硬件解码占约 70%。

## 3. 长片：硬件解码一次、窗口化规划与 GPU 并行

新增 `--stsr-stream-window N`（16..256，本报告用 48）。结构与实测直接运行验证：

```
硬件 FFmpeg 解码线程（读 YUV444P16，冻结完整帧 + 从同一帧 Y 平面抽 10-bit full-range 亮度）
   -> sync_channel(1)
规划线程：make_window_plan 只对当前窗口（不依赖后续帧，不跨窗口复用）
   -> sync_channel(1)
主线程：TextureEngine(Vulkan RealESR) 上传/提交/等待
   -> sync_channel(1)
写线程：P010 装配（仿射 warp 锚点在本窗口、因果 tile 复制上一帧）-> stdout
```

- **一份硬件解码资源**同时服务预处理（亮度提取）与超分（YUV444P16 输入），不再为 planning 再开一路软件解码。
- 每个窗口独立：窗口内首个 local shot 段的首帧为全帧 anchor；因果 tile 不跨窗口引用，因此窗口可在线生成、可并行；窗口边界会多出全计算 anchor（W=48 约每 48 帧多一次）。
- 有界通道让“解码下一窗 / 规划下一窗 / GPU 处理当前窗 / 写上一窗”同时进行；monitor 输出 `planner_total` 与 `first_plan_latency`。
- 固定片 48 帧窗口正确性：对非复用基线总体 37.35 dB、平均逐帧 41.09 dB、最低 34.35 dB、0 帧 <30 dB（窗口首帧 anchor 使短片质量更高）。

### VCB 10-bit 长片实测

文件：`F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv`
HEVC Main10、yuv420p10le、1920×1080、24000/1001 fps、129,624 帧、5406.411 s、4.86 GB。
以下为**真实运行**不同帧数前缀（非整片 129,624 帧；输出 P010→NUL）：

| 输入帧数（≈时长） | 窗口数 | 处理墙钟 | 处理 fps | 规划线程累计 | 规划/流水线 | 首窗规划暴露延迟 | **暴露预处理占比** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300（12.5 s） | 7 | 12.688 s | 23.64 | 1.894 s | 14.93% | 0.797 s | **6.283%** |
| 900（37.5 s） | 19 | 35.955 s | 25.03 | 3.991 s | 11.10% | 0.763 s | **2.121%** |
| 1800（75.0 s） | 38 | 83.405 s | 21.58 | 6.615 s | 7.93% | 0.751 s | **0.900%** |

- 随输入变长：**首窗暴露预处理占比 6.28% → 2.12% → 0.90%**；原因是流水线重叠后只有首窗 lookahead 是可见成本，其绝对值近似常数 0.75 s，而 GPU 处理随时长线性增长。
- 规划线程总 CPU 工作也在重叠里（例如 1800 帧 6.61 s，但处理墙钟 83.4 s），其占总墙钟比例也由 14.9% 降到 7.9%（内容难度不同，策略 mix 变化使该比例不是严格常数；暴露占比严格单调下降）。
- 外推（**标明为外推，未跑整片**）：按 1800 帧的 21.58 fps，全 129,624 帧约需 6001 s（100 分钟）GPU 链；固定首窗延迟 0.75 s → 暴露占比约 **0.0125%**；规划累计按 7.93% 约 476 s，仍可被 6001 s 的 GPU 处理完全遮住。没有伪称已跑完整长片质量/速度。
- 质量验证范围：VCB 只测了流水线速度/复用统计与 10-bit 硬件解码数值一致性；**没有跑 VCB 全片对同模型非复用基线的 PSNR**（那需数小时及 TB 级临时输出）。VCB 的 10-bit 输出/复用正确性由 300/900/1800 帧真实处理退出码 0、输出字节数与帧数核对；固定片完成全片 PSNR/SSIM 对照。

## 4. SVT-AV2 官方本地源码阅读与采用

本地源码树：`C:\Private\ffmpeg-native\deps-full\AV2\SVT-AV2-Local`，HEAD `bae0329 Archive the R278 inter prediction experiment (tail budget and DRL)`。
实际读了：
- `Source/Lib/Encoder/motion_estimation.c/.h`：显式定义 `SAD` 行扫描、`SVT_AV2_ME_SEARCH_RADIUS 8`；4×4 盒平均生成 quarter-resolution pyramid（`svt_av2_motion_downsample4`）；粗搜索结束后只在位移显著时全分辨率细化；`svt_av2_motion_estimate_list` 保底 top-3+zero，`candidate_sad` 有界 SAD 提前终止；多候选 tie-break 偏好小 MV；temporal field 按参考距离缩放再 ±1 细化；wide search 外侧网格+中心细化（最多80位置）。
- `Source/Lib/Encoder/rd_frame.c`：亚像素使用**半像素 8 邻域环**粗筛，再在最佳半像素附近做**四分之一像素环**；先按 luma SAD 排前二，再用三平面重建+码率 RD 代价重放选胜者（`refine_halfpel`、`quarter_mv_sad`）；分区叶最多 16 个 16×16，支持对先前整数 MV/leaf seed 复用；有界 SAD 限制只在候选可能进前二时计算。
- `Source/Lib/Prediction/inter_prediction.c`：半/四/八分之一像素插值核及有界 luma SAD 入口（`svt_av2_inter_predict_half/quarter/eighth...`, sharp/regular filter）。
- `Source/Lib/Common/block_geometry.c`：边界隐含分区、分区树遍历与合法计划校验。

**本轮落地到 STSR 的**：
1. 按“RDO 不应只看 luma SAD/单个阈值，要给质量留速率”的思路，把默认输入块 PSNR 门槛从24→28；实测把逐帧平均 32.57→**35.66 dB**、总体30.45→**33.96 dB**、最低27.98→**30.49 dB**、全383帧过30 dB；代价是 fps 33.9→29.15（已如实报告，不再宣称20×）。
2. 保留并强化现有与 SVT 同构的两级运动：粗分辨率 SAD 候选→全分辨率块 MSE 判决；混合四叉树/叶块合并；patch 启动成本并入矩形合并。
3. 漂移镜头继续用全局仿射亚像素 warp；因果块复用仍是整数位移，本轮**没有**实现每叶块的半/四分像素补偿与重采样（需重写 P010 tile 生成；CPU 全帧 bilinear warp 已经约2.9 s/91帧，贸然全帧化会更慢）。这是下一步能真正再提 PSNR 的方向。

## 5. GPU 运算迁移现状（不夸大）

- **已经在 GPU**：D3D11VA 硬件视频解码、Real-ESRGAN 稀疏 18 层 Vulkan compute 推理和分块调度（AMD WIDE64 FP16/32）。
- **仍在 CPU**：解码后的亮度读取/全范围映射、切镜、相邻 PSNR、coarse 采样、ECC Gauss-Newton 仿射、整数运动搜索、块判定/矩形调度、P010 仿射 warp（16 CPU线程）和因果 tile 拷贝/装配。
- 本轮未完成 Vulkan 规划/运动搜索 kernel；之前 GPU affine warp 试验已回退、不在代码中，也不声称可用。长片方案只做到“硬件解码一份共享 + CPU 规划与 GPU 推理流水线重叠”，没有把 CPU 规划算法搬到 Vulkan。Vulkan 迁移的难点是 N算子的 6×6 归约/多尺度搜索调度和 CPU/GPU P010 复用路径同步，下一步优先级高于继续微调 CPU ECC。

## 6. 代码位置与复现

- 预处理/10-bit planner/窗口流水线：`src/stsr.rs`（`decode_luma_full`、`input_fingerprint`、`plan_drift_frames`、`build_plan`、`build_window_plan`、`run_windowed`、`run`）
- 处理解码器硬件化与 10-bit 保真：`src/video.rs`（`Decoder::start`，STSR 加 `-hwaccel d3d11va`；保持 zscale 前的原生格式）
- CLI 新参数与默认阈值：`src/lib.rs`（`--stsr-threshold` 默认28、`--stsr-stream-window`）
- 证据：`graphs/stsr-v2/v4/measurements.json`、`quality_t28.json/csv`、`quality_t30.json/csv`、`plan_t28.json`、`stage2_t28_nul.json`、`window48_*`、`vcb{300,900,1800}_stream48.json`

```powershell
Set-Location 'C:\Private\Open Source Projects\3fui-rs-extend\Rust-Backend'
cargo build --locked --release
cargo test --locked --release --lib          # 20 passed, 5 ignored(external old tests)
cargo clippy --locked --release --all-targets -- -D warnings -A clippy::collapsible_if

$exe = '.\target\release\enhance.exe'
$clip = 'C:\Private\ffmpeg-native\deps-full\AV2\SVT-AV2-Media\Original-MKV\1080p-2D.mkv'
$real = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\realesr-animevideov3.pth'
# 默认=阈值28，预处理 <3s：
& $exe --input $clip --model $real --scale 2 --depth 10 --p010 --stsr --stsr-plan-only --stsr-plan-out runs\stsr_v4\plan.json
# stage2（NUL）：
& $exe --input $clip --model $real --scale 2 --depth 10 --p010 --stsr --stsr-plan-in runs\stsr_v4\plan.json --stsr-report runs\stsr_v4\repro.json
# 长片窗口在线流水：48帧窗口、预处理与GPU并行、一份硬件解码：
& $exe --input $clip --model $real --scale 2 --depth 10 --p010 --stsr --frames 300 --stsr-stream-window 48 --stsr-report runs\stsr_v4\stream.json
```

测试：`cargo test --locked --release --lib` 20 passed / 5 ignored；`cargo clippy ... -D warnings -A clippy::collapsible_if` 通过（仅放行基线 `sequence.rs` 既有 lint）。

## 7. 诚实边界与清理

- **20× 口径**：旧阈值24为 34.2 fps（21.9×）；新默认阈值28为 29.15 fps（18.66×），为了平均 PSNR 35 dB 付出了速度；阈值30为26.49 fps（16.96×）。三个数都已实测，未混用。
- **质量口径**：PSNR/SSIM 仅固定片全383帧对非复用基线 P010；T28 平均逐帧35.66 dB、总体33.96 dB、最低30.49 dB。VCB 未做全片非复用 PSNR 对照。
- **长片口径**：VCB 实际只跑300/900/1800帧前缀；整片129,624帧的占比是外推。窗口模式每窗独立会略增 anchor；未测整片热稳定/内存峰值上限。
- **GPU 口径**：没有完成 Vulkan 规划器；见第5节。`format=gray10le` 的有限→全范围映射对齐旧8-bit语义，不等于原生 HDR/色彩管理。
- 大体积临时文件：`D:\stsr_eval`（ref.p010、hw10_test、t30_test、t28_test、win48_test 合计约38 GB）与 scratch exe/pdb 已删除；只保留小体积 JSON/CSV/计划。
- 历史 v2/v3 证据仍在 `graphs/stsr-v2/v3/` 与 `graphs/stsr-v2/followup/`，是 30 dB / 17.95s CPU 版本的记录，不代表当前默认。
