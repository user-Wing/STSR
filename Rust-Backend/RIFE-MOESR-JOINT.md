# RIFE 4.26 Heavy + MoeSR-50K：60 秒严格基线、同相位复用与缓冲池验收

日期：2026-12-31。机器：Ryzen 7 7840HS（8C/16T）/ Radeon 780M（Vulkan + D3D11）/ 31.3 GiB RAM / NVMe。  
素材：`Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv`，`--seek 4424`，源 23.976 fps。  
目标：1080p24 → 1080p48 的逐帧 RIFE + MoeSR 无损基线；以及 1080p24 → 2160p48 的在线联合输出质量与实时播放。

## 结论先行

| 项目 | 实测 | 判定 |
|---|---|---|
| 60 秒严格基线（全帧 RIFE 16-bit → 禁止复用的 MoeSR） | RIFE 2880 帧 / 9.02 fps，MoeSR 2880 帧 / 6.54 fps；P010 72 GB 级输出尺寸正确 | **完成** |
| 当前阈值 28 混合策略 vs 基线（336 帧抽样） | 总体 PSNR **40.403 dB**、VMAF V1 1d5h mean **79.923**、min 42.908 | **失败**，远低于 50 + 95 |
| 当前阈值 28 混合策略 vs 基线（完整 60 秒） | PSNR overall **37.095 dB**、mean 40.520、min 31.877；VMAF mean **68.813**、min 0.0；1985/2880 帧 <40 dB、2066/2880 帧 VMAF <95 | **失败** |
| 同相位 `t-2` 复用 + RIFE 6.0 / MoeSR 39.5（336 帧抽样） | PSNR **50.305 dB**、VMAF mean **95.125**（harmonic 94.749） | 仅抽样点通过，harmonic 未过 95 |
| 同样配置的**完整 60 秒**质量 | PSNR **44.931 dB**、VMAF mean **90.804**、minimum 26.913；982/2880 帧 VMAF <95 | **失败**，不能宣称 50 + 95 |
| 对齐困难 80 帧段（RIFE 2.0 / MoeSR 55） | PSNR **55.960 dB**、min 50.836，但 shader 8.58 s / 80 帧（约 9.3 fps） | 质量可过 PSNR，实时预算不够 |
| 完整 60 秒实时播放（2880 输出帧，48 fps 目标） | **0 次欠载**，最大交付晚点 **0.368 ms**，p99 间隔 **20.834 ms**，2880/2880 交付 | **通过**（限该 60 秒窗口） |
| 缓冲池积累与爆发 | 启动库存 304 帧 → 最低 216 → 最高 **480/480**（10 秒上限）；单窗最多消耗 48 帧，全程 0 欠载 | 通过（该窗口） |
| 150 秒 soak（7200 输出帧，同样配置） | **3282 次欠载**，最大晚点 226.8 s，总体 18.63 fps；2680/7200 帧需计算 | **失败**，无法外推到长时段/全片 |
| 动态阈值 refill 策略（high 42 / mid 36 / low 20），60 秒 | 最终构建：**0 欠载**，最大交付晚点 0.299 ms，p99 20.834 ms；high 42 用了 98/121 窗、mid 36 用 1 窗、low 20 用 22 窗。按记录的 94/2/25 调度回放做质量复核：PSNR **41.863**、VMAF mean **85.748** / harmonic 50.397 / min 0.230；1096/2880 帧 VMAF <95 | 实时通过，质量失败且低于固定 39.5 |
| 同动态策略，150 秒 soak（USB 源） | **1443 次欠载**、38.06 fps、shader 66.3 s、planner 36.4 s；比固定策略（3282 欠载 / 18.63 fps）快 2×，仍低于 48 | **失败** |
| 同动态策略，150 秒 soak（本地 NVMe 源，禁用联合 drift-warp） | **1424 次欠载**、37.94 fps、shader 64.7 s、planner 29.6 s、assembler 28.0 s；把 high 降到 38 / mid 32 后仍为 37.90 fps | **失败**；瓶颈转为 RIFE 桥接/共享 CPU-GPU，而非 MoeSR 阈值 |
| 孤立 RIFE reuse 6.0 跑 7200 帧（USB 源，`--discard`） | **148.33 s = 48.54 fps**；decode 34.9 s、`rife_ms 83.0 s`、patches 1381 | 仅 1% 余量 |
| 孤立 RIFE reuse 6.0 跑 7200 帧（本地 NVMe 源，`--discard`） | **122.24 s = 58.90 fps**；decode 14.5 s、`rife_ms 80.6 s` | 单独有 22% 余量，但并入联合流水并共享 CPU/GPU 后 RIFE 阶段降到约 38 fps |
| **高负载尾段孤立 RIFE**（`--seek 4544 --frames 1440`，本地源，`--discard`，无 MoeSR/无管道） | reuse 6.0：**52.59 s = 27.38 fps**，work_ratio 29.2%、rife_pairs 436；reuse 10：32.52 fps；reuse 20：46.62 fps；reuse 40：90.41 fps | **即使零 MoeSR，reuse 6.0 的尾段 RIFE 本身也不到 48 fps**；这是后段欠载的决定性边界 |
| 资源/调度改进 | 同相位引用、跨窗口双相位携带、零负载 RIFE 别名帧、2→3 渲染器队列、有界 25 MB 帧池、RIFE 阈值 6、MoeSR 阈值 39.5 | 已落地；60 秒窗口从失败（2040 欠载）修正为 0 欠载 |

**最终判定：** 60 秒目标窗口做到了实时不丢帧且缓冲池确实积累了 4 秒冗余库存；动态阈值策略也能在 60 秒内达到 0 欠载，并把 150 秒有效吞吐从 18.63 提高到 37.9–38.1 fps，但完整 60 秒质量仍不足 50 + 95，150 秒连续播放仍欠载。150 秒孤立 RIFE reuse 6.0 在 USB 源上为 48.54 fps、本地 NVMe 源上为 58.90 fps（不是全程 65 fps）；并入联合流水后 RIFE 阶段跌到约 38 fps，即使把 MoeSR 阈值降到 38/32 也仍是 37.90 fps。因此不能标“完整 1080p24→2160p48 实时 + 50+95 双达标”。下面给出可复现证据和失败边界。

## 1. 严格基线与质量对照

### 1.1 基线生成协议

1. `3fui-rs-rife-reuse` 原生 Vulkan RIFE 4.26 Heavy，`--rife-vk` **不带** `--rife-reuse`：每对源帧都计算插入帧，输出 `C444p16` Y4M（16-bit 容器保存 10-bit 级计算值）。
2. `3fui-rs-extend` 用 MoeSR-50K VSRHLSL 对 2880 张 4K 帧逐帧运行，`--stsr-shader ... --stsr-no-reuse`，输出 P010 10-bit。
3. 未采用任何复用路径的基线文件与报告在 `D:\rife-combo\baseline60\`；小型报告已归档至 `graphs/stsr-v2/v6/realtime/joint60/`。

基线实测：RIFE `source=1441 output=2880 pairs=1440 cut=11`，**319.38 s = 9.02 fps**；MoeSR `frames=2880 compute_frames=2880`，**440.37 s = 6.54 fps**；P010 大小 71,663,616,000 B，Y4M 35,831,825,350 B。

### 1.2 336 帧抽样：阈值 28 与同相位/量化的边界

| 配置 | PSNR overall / mean / min (dB) | VMAF mean / harmonic / min | 说明 |
|---|---:|---:|---|
| 旧阈值 28 联合（RIFE reuse 2.0 / MoeSR 28） | 40.403 / 43.117 / 36.144 | 79.923 / 76.322 / 42.908 | 阈值 28 的当前策略 |
| 全帧 RIFE + MoeSR 28（隔离 MoeSR 复用） | 40.330 / 42.953 / 36.390 | 79.736 / 76.281 / 42.775 | MoeSR 复用是主因，不是 RIFE 数值误差 |
| 全帧 RIFE + 同相位 MoeSR 28 | 47.645 / 57.082 / 38.140 | — | 同相位比旧邻居引用好，但门限过松 |
| 全帧 RIFE + 同相位 MoeSR 35 | 51.292 / 59.259 / 39.041 | — | 此抽样点可通过 |
| 联合 RIFE reuse 2.0 / 同相位 MoeSR 38 | 51.297 / 56.335 / 39.035 | 96.225 / 96.005 / 70.572 | 336 帧点通过 |
| 联合 RIFE reuse 6.0 / 同相位 MoeSR 38 + 零负载别名 | 50.106 / 55.589 / 39.424 | 94.706 / 94.295 / 72.964 | VMAF mean 低 0.294 |
| 联合 RIFE reuse 6.0 / 同相位 MoeSR 39.5 | 50.305 / 55.753 / 39.434 | 95.125 / 94.749 / 73.993 | 336 帧点 PSNR/VMAF mean 刚过线 |

抽样证据：`graphs/stsr-v2/v6/realtime/joint60/pilot336/summary.json`；原始 PSNR/VMAF JSON 在同目录。

**根因**：48 fps 输出相邻帧只有源 24 fps 的一半运动步长，旧 `t-1` 邻居引用在相同的输入 PSNR 门限下会复用更多块；MoeSR 输出对这些块的重建比输入差异敏感得多。即使输入 luma PSNR 达标，复用上一张 MoeSR 输出仍会使插入帧误差放大。336 帧抽样中的阈值 28 直接给出 40.4 dB / 79.9，说明不能靠“阈值 28 + 现有复用”宣称 50 + 95。

### 1.3 完整 60 秒质量结果（同配置实时输出）

对 `D:\rife-combo\joint60\joint60_rt6_t39p5.p010` 与严格基线整片 2880 帧评分（`psnr_gpu` 112.8 s；VMAFx CPU 约 892 s，期间无其他验证任务）：

| 分组 | 帧数 | PSNR overall | PSNR mean frame | min frame | VMAF mean | VMAF harmonic | VMAF min |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 2880 | **44.931** | 53.454 | 26.913 | **90.804** | 87.817 | 23.006 |
| 原帧偶数位 | 1440 | 47.409 | 59.530 | 26.913 | 97.645 | 96.263 | 23.006 |
| 插入帧奇数位 | 1440 | 43.363 | 47.378 | 30.999 | 83.964 | 80.733 | 30.620 |

同一 60 秒窗口的**原始阈值 28 策略**（RIFE 2.0 + MoeSR 28，非同位相位，2880 帧）完整评分为：

| 配置 | PSNR overall | PSNR mean frame | min frame | VMAF mean / min |
|---|---:|---:|---:|---:|
| 阈值 28 完整 60 秒 | **37.095** | 40.520 | 31.877 | **68.813 / 0.0**（2066/2880 帧 <95；含 0 分帧，harmonic 被拉到 0） |

- 低分集中在后段连续窗口（例如输出帧 803 起、2836–2878 段）以及少部分早期窗口；最小帧低到 26.9 dB，982/2880 帧 VMAF <95。
- **完整 60 秒不通过 50 + 95**，且不是 PSNR 与 VMAF 取舍问题，两项都失败。336 帧抽样通过不可外推到整段。

### 1.4 对齐困难 80 帧段的门限边界

为避免 seek 取整偏移，先用同一基线的第 2800–2879 帧切片，确认 `--seek 4482.375 --frames 80` 的完整全帧基线对切片 **80/80 帧逐位一致**，再进行扫描（小段证据见 `joint60/hard80/summary.json`）：

| 对齐 80 帧配置 | PSNR overall | PSNR mean | PSNR min | compute frames | physical work | shader |
|---|---:|---:|---:|---:|---:|---:|
| 全帧 RIFE + MoeSR 39.5（同相位） | 32.095 | 45.422 | 25.826 | 43/80 | 17.3% | 3.73 s |
| RIFE 6.0 + MoeSR 39.5（采用配置） | 34.531 | 46.724 | 25.826 | 43/80 | 16.6% | 6.46 s |
| RIFE 6.0 + MoeSR 45 | 42.102 | 51.931 | 28.251 | 46/80 | 19.9% | 6.67 s |
| RIFE 6.0 + MoeSR 55 | 46.542 | 60.651 | 40.219 | 66/80 | 58.4% | 8.24 s |
| RIFE 2.0 + MoeSR 55 | **55.960** | 65.808 | **50.836** | 66/80 | 65.6% | 8.58 s |
| 全帧 RIFE + MoeSR 65 | 88.741 | 92.061 | 83.041 | 80/80 | 100% | 13.38 s |

这说明：

1. 即便 RIFE 输入完全逐帧，MoeSR 同相位 39.5 在该段仍只有 32.1 dB；问题确实在 MoeSR 复用门限，而非仅 RIFE 复用。
2. 将 RIFE 复用阈值放宽到 6.0 会显著压低该段误差门限：即使 MoeSR 阈值升到 65 也只有 46.55 dB；**保持 RIFE 2.0 + MoeSR 55** 才能在该段过 50 dB。
3. 该“质量可过”的配置 shader 8.58 s / 80 帧（约 9.3 fps），无法直接进入 48 fps 实时预算；需要更大的持久缓冲或显著更强的 GPU / 更快的 MoeSR 内核。

## 2. 实时链路与缓冲池验收

### 2.1 持续吞吐（1200 帧，无 pacing，stdout NUL，含启动）

| 配置 | 处理 fps | shader s | compute frames | 备注 |
|---|---:|---:|---:|---|
| 同相位 38，RIFE 2.0，无额外优化 | 37.64 | 17.52 | 263 | 初始基线 |
| + 跨窗口同相位、scissor merge 5/gap32 | 40.43 | 16.74 | 263 | |
| + RIFE 6.0，RIFE atlas gap16，merge | 47.90 | 16.26 | 269 | RIFE 输出 ≈49.4 fps |
| + 隐藏零负载别名帧（空像素传输，仅 1 次/别名） | 49.14 | 16.42 | 269 | RIFE 输出 50.69 fps |
| + MoeSR 39.5（质量安全配置） | 47.84 | 16.70 | 308 | |
| + 三 D3D11 渲染器流水队列（`STSR_SHADER_RENDERERS=3`） | **48.31** | 16.46 | 308 | 输出与二渲染器逐字节一致 |
| 三渲染器 + reach 0 | 48.11 | 16.16 | 308 | 不采用 reach 0 |
| 紧凑 C420p10 传输（可选实验） | 42.38 | 19.26 | 269 | native420 GPU 转换反而更慢，不采用 |

证据：`graphs/stsr-v2/v6/realtime/joint60/sustained_1200_summary.json` 及 `graphs/stsr-v2/v6/realtime/benches/` 原始报告。  
采用配置：`RIFE_COMBO_REUSE_THRESHOLD=6.0`、`RIFE_ATLAS_GAP=16`、`RIFE_COMBO_SPARSE_FRAMES=1`、`STSR_SHADER_RENDERERS=3`、`STSR_PLAN_WORKERS=4`、`STSR_MERGE_PCT=5`、`STSR_MERGE_GAP=32`、`--stsr-threshold 39.5 --stsr-rife-parity --stsr-cross-window`。

### 2.2 60 秒实时播放（最终构建，输出 NUL）

命令参数：`--frames 2880 --seek 4424 --realtime --fps 48 --prebuffer 6 --extra-buffer-secs 4 --buffer-max-frames 480`。

| 指标 | 实测 |
|---|---:|
| 交付帧 / 目标帧 | **2880 / 2880** |
| 欠载 `pace_deadline_misses` | **0** |
| 最大交付晚点 `pace_max_delivery_late_ms` | **0.368 ms** |
| 最大间隔 / p99 间隔 | 21.201 ms / **20.834 ms** |
| 交付跨度 | 59.979 s（48 帧/秒固定节拍） |
| 启动预载 | 7.245 s，库存 304 帧 |
| 实际处理总时长 | 67.94 s（含 7.25 s 预载与 60 s 播放） |
| 处理阶段 compute_frames / full_reuse_frames | 882 / 1998 |
| 缓冲容量 / 峰值库存 | **480 / 480 帧**（10 秒） |
| 缓冲库存轨迹 | 启动 304 → 约 20 s 最低 **216** → 约 47.5 s 达到 **480** 并维持 |
| 高压力窗口最大单窗消耗 | 48 帧（2 帧窗口库存）；之后仍零欠载并回补到上限 |

对应 60 秒内生产链 `decode_thread_secs=57.54 s`、`shader_render_secs=38.65 s`、`preprocess_secs=10.21 s`、`assembler_copy_secs=6.41 s`。完整报告与 121 个逐窗 trace：
`graphs/stsr-v2/v6/realtime/joint60/rt60_poolfix_pre6_extra4.json`、`.log`、`rt60_poolfix_pre6_extra4_buffer_summary.json`。

### 2.3 150 秒 soak 的失败边界

同配置改为 `--frames 7200` 连续 150 秒（seek 4424，480 帧缓冲上限）：

| 指标 | 实测 |
|---|---:|
| 交付帧 | 7200 |
| 欠载 | **3282** |
| 最大交付晚点 | 226.8 s |
| 处理总时长 / 有效 fps | 386.4 s / **18.63 fps** |
| compute_frames / full_reuse_frames | 2680 / 4520 |
| 缓冲峰值 | 480（长期靠滞后交付维持满队列，非实时） |

结论：seek 4424 前 60 秒窗口可通过 48 fps 固定节拍；后 60–150 秒内容含更高代价窗口，平均生产仅约 18.6 fps，480 帧缓冲不足以覆盖持续赤字。**不能宣称 150 秒、整片或任意素材连续不丢帧。** 报告：`joint60/rt150_poolfix_pre6_extra4.json`。

### 2.4 本次修复的真实瓶颈

1. **无界复用缓冲池导致长跑内存膨胀**：paced 模式下每交付一帧都会通过 `recycle_tx` 回传 25 MB P010 缓冲，旧代码把取出的缓冲不断 `send` 到无界 `outbuf_tx`，主线程只按计算帧消费，导致缓冲在通道中持续累积；最初 60 秒 paced 运行因此从 48 fps 退化到 37.4 fps、2040 次欠载。
2. **修复**：`outbuf` 改为容量 6 的 `sync_channel`；`take_writer_buffer` 用 `try_send`，满时把该缓冲直接用于当前帧；writer 回传旧帧缓冲也用 `try_send`。修复后相同 60 秒配置从 2040 欠载变为 **0 欠载**，缓冲库存与内存占用有界。
3. **多渲染器流水**：两个/三个独立 D3D11 设备各自持有持久 pass 状态，主线程以 `pending` 队列排队当前帧 upload→convert→refresh→copy 与较早帧的 `Map`/P010 提取重叠；`STSR_SHADER_RENDERERS=3` 把 1200 帧吞吐从 47.84 提到 48.31 fps，输出与二渲染器 **SHA-256 一致**。
4. **零负载别名帧**：RIFE 复用对 `XREUSE_FULL` 只发送帧头标签，不发送 12.4 MB 像素负载；STSR 在写入端直接 aliases 到两帧前的成品，`apply_full_reuse_hints` 取消该帧所有计算。`RIFE_ATLAS_GAP=16`、零拷贝读入 `Vec<u16>` 进一步降低 RIFE 管道开销。
5. **有界库存与背压**：`LiveBuffer` 新增 `max_frames`、`peak_frames`、`wait_for_room`；生产者发布已完成窗口前必须等到 `queued + window <= capacity`。`STSR_BUFFER_EXTRA_SECS`/`STSR_BUFFER_MAX_FRAMES` 控制预载之上的冗余库存，日志和报告输出 `buffer_peak_frames`。

### 2.5 第二轮：动态阈值、成本预测与 150 秒仍欠载的原因

实现了窗口级动态阈值控制器（`STSR_DYNAMIC_THRESHOLD=1`）：

- 规划前读取库存 `q`、启动目标 `target`、容量 `cap`；
- 每个窗口的成本代理为 `compute_rects + 0.5 × compute_frames`，用 EWMA 预测下一窗口的“重窗口”概率（`STSR_FORECAST_HEAVY`，默认 1.8）；
- `target` 以上用高阈值（同相位 `t-2`）；低于 `target` 时直接切换到低阈值 + **相邻帧 `t-1` 引用**，先回补库存，避免在缺库存时继续花高价同相位重算；
- 可选 `STSR_DYNAMIC_REPLAN=1` 在超预算时按“高→中→低”重规划；默认关闭以省 planner CPU；
- `STSR_THRESHOLD_SCHEDULE` 可回放每个窗口实际选中的阈值/引用模式，用于离线做 PSNR/VMAF 复核（`joint60/dynamic60/schedule.txt`）。

实测：

- **60 秒，high=42 / mid=36 / low=20**：最终构建（禁用联合 drift-warp）0 欠载、最大交付晚点 0.299 ms、p99 20.834 ms；121 个窗口中 high 42 使用 98 次、mid 36 使用 1 次、low 20 使用 22 次；峰值库存 480；compute_frames 837、compute_rects 2146。对前一版记录调度（high 94 / mid 2 / low 25，compute_frames 809、rects 2109）回放做质量复核：PSNR 41.863 dB、VMAF mean 85.748 / harmonic 50.397 / min 0.230，比固定 39.5 的 44.931 / 90.804 更差：低阈值回补窗口集中在后段，拉低了全片质量。**动态阈值改善的是稳定性和资源分配，不是这组参数下的全片质量。**
- **150 秒，同动态策略**：USB 源时 1443 次欠载、38.06 fps、shader 66.32 s、planner 36.41 s；固定 39.5 策略为 3282 欠载、18.63 fps。动态卸载了约 2 倍持续吞吐，但仍达不到 48 fps。
- **本地 NVMe 源 + 联合路径禁用 drift-warp**：RIFE 孤立从 48.54 提升到 58.90 fps；但联合动态 150 秒仍为 1424 次欠载、37.94 fps（shader 64.65 s、planner 29.62 s、assembler 28.02 s、warp 0）。随后把 high/mid 从 42/36 降到 38/32，结果仍 37.90 fps：降低 MoeSR 阈值不再改变总时长，瓶颈已转为 RIFE 桥接与共享 CPU/GPU 执行，而非 MoeSR 重算量。
- 降低线程过订阅（`STSR_FFDEC_THREADS=8`、`STSR_ASSEMBLY_THREADS=2`、`STSR_PLAN_WORKERS=2`）也没有改善：150 秒动态为 37.65 fps / 191.2 s（planner 48.6 s 反而变慢），说明不是简单线程数问题。
- **高负载尾段的决定性测量**：在 150 秒窗口的尾段（输出 5760–7199，30 秒）直接孤立运行 RIFE reuse 6.0（本地 NVMe、`--discard`，无 MoeSR、无管道），只有 **27.38 fps**：`rife_ms=38.95 s`、`rife_pairs=436`、work_ratio **29.2%**（全 150 秒平均 10.16%）。同一尾段 reuse 10 为 32.52 fps、reuse 20 为 46.62 fps、reuse 40 才到 90.41 fps。也就是说，无论怎样合并调度、降低 MoeSR 阈值或增加缓冲，reuse 6.0 的尾段 RIFE 自身都低于 48 fps；要稳定 48 必须提高尾段 RIFE 复用阈值（约 ≥25–30）或优化 RIFE 计算本身，这必然继续损失质量。  
- 本轮把联合路径的调度决策上下文统一到了同一个 planner/库存/成本预测器，并清掉了联合路径的 dead work：`--rife-combo` 禁用 drift-warp 后进一步跳过了相邻帧 PSNR/drift 统计（本地 150 秒 planner 时间从 36.4 s 降到 27.1 s），但尾段 RIFE 27.38 fps 的上限仍无法靠这些 CPU 优化跨过。
- **为什么“RIFE 65、MoeSR 200 以上，合起来却不行”**：
  1. 这里的 65 fps 只适用于前 60 秒较易窗口的 RIFE 复用。150 秒窗口孤立运行 RIFE reuse 6.0（`--discard`，无 MoeSR、无管道）实测：USB 源 **148.33 s = 48.54 fps**，本地 NVMe 源 **122.24 s = 58.90 fps**；本地源时 `rife_ms=80.62 s`、软件解码 14.50 s、extract 9.51 s、analysis 5.46 s，work_ratio 从 60 秒的 3.6% 升到 10.16%，patches 1381。
  2. MoeSR 稀疏成本不是固定常数：`threshold 39.5` 时 60 秒后段集中出现“输入几乎不变、但 MoeSR 输出对微小输入差异高度敏感”的高纹理/暗段，单位计算帧成本从约 44 ms 升到近 100 ms；同一阈值在每个窗口的实际 GPU 成本可差 3–5 倍。RIFE 与 MoeSR 共享同一块 780M 与 CPU 内存带宽，RIFE 独立 48.54 fps 的 1% 余量会被 MoeSR 的 GPU 提交与 planner/拷贝争用吃掉。
  3. 在联合动态 150 秒中，RIFE 子进程 `elapsed` 约 188–190 s（≈38 fps），显著慢于本地源孤立 122 s；planner、assembler、桥接解析和 D3D11 与 RIFE 的 CPU/GPU 争用把 RIFE 的独立余量吃光。把 MoeSR 阈值降到 38/32 后总时长不变（37.90 fps），直接证明此时瓶颈已从 MoeSR 转移到 RIFE 桥接与共享资源。
- 曾被否定的方向：按梯度把高 edge 块阈值提高 12–24 dB 的“纹理感知”门限在困难 80 帧段只有 29.5–31.5 dB（全局 55 是 46.5 dB），说明输入梯度不能预测 MoeSR 的输出敏感性；C420p10 紧凑传输在 150 秒动态策略中更慢（native420 逐帧 GPU 420→444 转换成本超过管道节省），已中止且不用于验收。

## 3. SVT-AV1 / SVT-AV2 主线对照与本实现映射

源目录：`C:\Private\ffmpeg-native\svt-mainline-src`（SVT-AV1 主线 01304cfc0 + 本地 444/SCD 保留）、`C:\Private\ffmpeg-native\SVT-AV2-official`（2026-12-23 主线 263896a）。

| SVT 主线机制 | 源码位置 | 本实现对应 |
|---|---|---|
| 前瞻重排队列与 mini-GOP 动态结构；`pd_process.c` 维护 DPB 槽、`ref_order_hint`、RPS 与 reference refresh mask（`svt_aom_update_dpb` / `svt_aom_finalize_rps`） | `svt-mainline-src/Source/Lib/Codec/pd_process.h`、`pd_process.c`；`SVT-AV2-official/Source/Lib/Codec/pd_process_internal.h` | 不按 `t-1` 半速运动步长判断，而是选同相位 `t-2` 引用；跨窗口携带前两帧规划数据，保持两条 24 fps 相位链连续 |
| SVT-AV2 多视图对每个 view 使用各自参考结构；dependent view 从对应 view/base slot 预测，不混用其他视图背景 | `SVT-AV2-official/Source/Lib/Codec/pd_multiview.c`（`svt_multiview_pd_complete_base_rps`、`svt_multiview_pd_apply_dpb`） | 原帧/插入帧按相位分开引用；RIFE `XREUSE_FULL` 显式别名跳过跨模型重算 |
| `EbSystemResource`：固定 `object_total_count`、`empty/full FIFO` 双向背压、对象 `live_count` 归零且 `release_enable` 后才回池 | `svt-mainline-src/Source/Lib/Codec/sys_resource_manager.h/.c` | `LiveBuffer.max_frames` + `wait_for_room` 作为 4K 帧池硬上限；writer 用有界 `outbuf` 池和 `recent_frames` Arc 环保护引用帧不被回收 |
| 参考对象按用途拆分（重建、PA、TPL），各自的降采样参考和 mutex 生命周期分离 | `svt-mainline-src/Source/Lib/Codec/reference_object.h` | `recent_frames` 仅保留最近 4 帧像素供 `t-2` tile 引用；RIFE 输出、规划 luma、P010 成品分别是独立缓冲/所有权层次 |
| 编码段任务切分与工作队列并行，参考帧完成前 task 等待（`enc_dec_process.c` / `enc_dec_tasks.c`） | `svt-mainline-src/Source/Lib/Codec/enc_dec_process.c`、`enc_dec_tasks.c` | `pending` 渲染器队列按窗口顺序提交、按队列前沿提取；规划线程最多 4 个避免与 RIFE 子进程争用 CPU |

这些是帧间引用、对象池和流水调度的架构对照；没有把 SVT 代码搬进本项目，也不声称达到 SVT 的编码流水效率。

## 4. 代码改动清单

### `3fui-rs-extend`（工作树）

- `Rust-Backend/src/lib.rs`：新增 `--stsr-rife-parity`（要求 `--rife-combo`），控制同相位引用；保留旧阈值/窗口默认行为。
- `Rust-Backend/src/stsr.rs`：
  - `build_window_plan` 同相位 `t-2` 规划、跨窗口 `prev2_luma`/coarse 携带和切镜处两帧全算；
  - writer `recent_frames` Arc 环、跨窗口别名引用、RIFE `XREUSE_FULL` 显式别名；
  - 零负载别名桥（空帧 payload）、零拷贝读入 `Vec<u16>`；
  - 多渲染器 `pending` 队列（`STSR_SHADER_RENDERERS=2..4`）；
  - 有界 25 MB 输出回收池（修复无界通道）；
  - `LiveBuffer` 容量、峰值和等待；环境开关 `STSR_BUFFER_EXTRA_SECS`、`STSR_BUFFER_MAX_FRAMES`、`RIFE_COMBO_REUSE_THRESHOLD`、`RIFE_COMBO_SPARSE_FRAMES`、`RIFE_COMBO_FULL`、`STSR_DISABLE_RIFE_ALIAS`；
  - 窗口级动态阈值：`STSR_DYNAMIC_THRESHOLD`、`STSR_THRESHOLD_HIGH/MID/LOW`、`STSR_DYNAMIC_BUDGET`、`STSR_DYNAMIC_REPLAN`、`STSR_FORECAST_HEAVY`、`STSR_THRESHOLD_SCHEDULE`（回放选定阈值/引用模式做离线质量复核）；库存低于 target 时用相邻引用低阈值回补，高/中阈值用同相位引用；
  - 联合 RIFE 组合路径禁用 drift-warp/仿射规划（`--rife-combo` 下不再走 `anchor_*_warp`），并跳过仅用于 drift 判定的 adjacent-luma-PSNR 统计，避免低阈值模式触发额外 warp/规划成本；
  - 复用 tile 合并修正：只合并位移、DC、gain 完全相同的块（旧实现平均 DC 会在高阈值/高对比块制造非单调误差）。
- `Rust-Backend/src/realtime.rs`：`LiveBuffer.max_frames`、`peak_frames()`、`wait_for_room()` 与测试。
- `Rust-Backend/src/hlsl.rs`：MoeSR `L<n>_<n>` 整数 `Texture.Load` 卷积层 reach 从 0 修正为 1（防止 tile 边界旧纹素）；`STSR_LOAD_REACH` 仅用于实验。
- `Rust-Backend/tools/joint_rife_moesr_bench.py`：严格基线、联合流、PSNR/VMAF 及 parity 分解的统一离线脚本。

### `3fui-rs-rife-reuse`（工作树）

- `Rust-Backend/src/video.rs`：`RIFEP01010` C420p10 紧凑传输（实验，未用于验收）；`send_alias` 只写帧头；pack helper。
- `Rust-Backend/src/rife_reuse.rs`：`RIFE_COMBO_SPARSE_FRAMES=1` 时全复用别名只发帧头；`RIFE_COMBO_TAGS` 已有标签继续工作。

## 5. 复现命令

先把需要的环境变量设好（PowerShell）：

```powershell
$liz = 'F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv'
$h = '.\tools\joint_rife_moesr_bench.py' # 在 3fui-rs-extend\Rust-Backend 下
$rifeExe = 'C:\Private\Open Source Projects\3fui-rs-rife-reuse\Rust-Backend\target\release\enhance.exe'
$srExe = '.\target\release\enhance.exe'
$rifeModel = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\Frame-Interpolation\RIFE\rife4.26.heavy.pkl'
$model = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\OpenProteus-Compact-i2-2x-70K.pth'
$shader = 'C:\PortableSoft\VS-GUI-Full\shaders\moesr-50k.hlsl.vsrhlsl'
$env:PATH = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\bin\ffmpeg;' + $env:PATH
$env:STSR_FFDEC = '1'
$env:FREEUI_FFMPEG_DIR = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\bin\ffmpeg'
$env:STSR_FFMPEG_DIR = $env:FREEUI_FFMPEG_DIR
```

### 60 秒严格基线（约 13 分钟，输出约 108 GB）

```powershell
python -B $h baseline --out-dir D:\rife-combo\baseline60 --label baseline --input $liz --seek 4424 --frames 2880 `
  --rife-exe $rifeExe --sr-exe $srExe --rife-model $rifeModel --model $model --shader $shader --block 64
```

### 60 秒质量对照（约 4–5 分钟，输出 72 GB）

```powershell
$env:RIFE_COMBO_SPARSE_FRAMES='1'; $env:RIFE_COMBO_REUSE_THRESHOLD='6.0'; $env:RIFE_ATLAS_GAP='16'; $env:STSR_SHADER_RENDERERS='3'
python -B $h joint --out-dir D:\rife-combo\joint60 --label joint60_rt6_t39p5 --input $liz --seek 4424 --frames 2880 `
  --rife-exe $rifeExe --sr-exe $srExe --rife-model $rifeModel --model $model --shader $shader `
  --threshold 39.5 --parity --cross-window --merge-pct 5 --merge-gap 32 --plan-workers 4 --pipe-depth 1
python -B $h score --out-dir D:\rife-combo\joint60 --label quality_vs_baseline `
  --reference D:\rife-combo\baseline60\baseline_moe_full_2880.p010 --distorted D:\rife-combo\joint60\joint60_rt6_t39p5.p010 `
  --frames 2880 --psnr-exe .\target\release\psnr_gpu.exe --vmaf-threads 12
```

### 60 秒实时播放（NUL，约 68 秒）

```powershell
python -B $h joint --out-dir .\graphs\stsr-v2\v6\realtime\benches --label rt60_poolfix_pre6_extra4 --nul `
  --input $liz --seek 4424 --frames 2880 --rife-exe $rifeExe --sr-exe $srExe --rife-model $rifeModel --model $model --shader $shader `
  --threshold 39.5 --parity --cross-window --merge-pct 5 --merge-gap 32 --plan-workers 4 `
  --realtime --fps 48 --prebuffer 6 --extra-buffer-secs 4 --buffer-max-frames 480 --live-trace
```

150 秒 soak 将 `--frames` 改为 `7200`，其余相同；其结果见 `rt150_poolfix_pre6_extra4.json`（失败，3282 欠载）。

### 动态阈值 60 秒（本轮最终策略）

```powershell
$env:RIFE_COMBO_SPARSE_FRAMES='1'; $env:RIFE_COMBO_REUSE_THRESHOLD='6.0'; $env:RIFE_ATLAS_GAP='16'; $env:STSR_SHADER_RENDERERS='3'
$env:STSR_DYNAMIC_THRESHOLD='1'; $env:STSR_THRESHOLD_HIGH='42'; $env:STSR_THRESHOLD_MID='36'; $env:STSR_THRESHOLD_LOW='20'
$env:STSR_DYNAMIC_BUDGET='0.8'; $env:STSR_DYNAMIC_TRACE='1'
python -B $h joint --out-dir .\graphs\stsr-v2\v6\realtime\benches --label rt60_dyn_refill --nul `
  --input $liz --seek 4424 --frames 2880 --rife-exe $rifeExe --sr-exe $srExe --rife-model $rifeModel --model $model --shader $shader `
  --threshold 42 --parity --cross-window --merge-pct 5 --merge-gap 32 --plan-workers 4 `
  --realtime --fps 48 --prebuffer 6 --extra-buffer-secs 4 --buffer-max-frames 480 --live-trace
```

本地源 150 秒复测时先复制素材到 NVMe（例如 `D:\rife-combo\liz_local.mkv`），把 `--input` 指向副本、`--frames 7200`；实测动态 150 秒仍欠载（1424 / 37.94 fps），见 `rt150_dyn_local.json`。  

## 6. 限制与下一步

- **50 + 95 未在完整 60 秒达成**：采用配置 44.93 dB / VMAF 90.80；严格段研究显示需要 RIFE 2.0 + MoeSR 55 才在该困难段过 50，但这会把 shader 压到约 9 fps。下一步应优化 MoeSR 稀疏路径本身（减少 54 pass 的依赖 halo、TVM/AVX/D3D12 或 Vulkan compact 的分块更新），或在该段使用更大持久库存/更强 GPU；否则 50 + 95 与 48 fps 在本机互斥。
- **60 秒通过不能外推到整片**：150 秒 soak 已失败；所用素材是 Liz 的一个窗口，未测全 90 分钟，也未测其他片源。
- **帧率口径**：素材 24000/1001，RIFE 输出 48000/1001（47.952 fps）；实时验收按 48.0 fps 固定节拍执行，比真实源节拍更严格约 0.1%。未验证 47.952/47.95 的精确墙钟，也未验证显示设备 vsync。
- **VMAF harmonic**：336 帧抽样点 mean 95.125、harmonic 94.749；按 mean 口径过 95，按 harmonic 口径未过。60 秒整片两项均失败。
- **基线和解码**：基线全部用软件进程内解码（`ffdec`），没有验证硬件解码器；P010 为 10-bit，中间没有 8-bit 降位。
- 证据中的 `graphs/stsr-v2/v6/realtime/benches/` 保留了各轮实验报告（含失败点）；`joint60/` 是被验收的 60 秒最终证据包。
