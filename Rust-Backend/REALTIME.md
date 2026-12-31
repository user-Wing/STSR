# STSR 实时 24/48 fps：库存预载与整帧优先调度

> **Round 31 更新**：`--stsr-realtime` 已推广到任意 `--stsr-pace-fps 1..=240`（已验 30/60fps），并新增预算驱动的 `STSR_HYBRID_POLICY=dynamic` RealESR/OpenProteus/AnimeJaNai + MoeSR 混合；还加入了 RIFE 4.26 Heavy→RealESR 的顺序组合基线。新结果与限制见文末 Round 31 两节。

本轮把「离线平均吞吐」改成可验收的播放节奏：RealESR 复用链路由
`--stsr-realtime` 启用固定 24 或 48 fps，`--stsr-prebuffer-secs` 指定
1–10 秒的画面库存（默认 2 秒）。播放在库存凑齐后开始；生产端较慢时允许
延长准备时间，时钟启动后每个输出帧的截止时间固定在
`origin + n / fps`，不会因某一帧晚到而重置节奏。

## 调度规则

1. **固定每秒 24/48 帧**：`--stsr-pace-fps 24|48`；默认 24。主时钟使用
   Windows 1 ms 定时器精度、播放线程高优先级及每帧末尾 1.5–3 ms 自旋。
2. **有界流式前瞻**：RealESR 调度器最多把 `preload_secs × fps` 帧的已解码
   / 已规划窗口留在前瞻队列中（包含最老未发送窗口）。这就是决策视野。
3. **整帧先计数**：一个窗口进入队列时立即统计
   `compute_pixels >= width × height` 的整帧任务（切镜、刷新、anchor），
   不需要等轮到它才判断。
4. **库存全额优先**：GPU 有两个在途槽位。最老未发送窗口的待提交任务永远
   优先；当它没有待提交任务时，空出的槽位只用于前瞻队列中更靠后的整帧
   任务。部分重算任务不会越过最老窗口抢占 GPU。
5. **输出保持因果顺序**：提前完成的未来整帧结果留在所属窗口；只有最老窗口
   的全部 GPU 任务完成后才交给写端。因此跨窗口参考的上一帧、因果 tile
   复用与输出顺序都不变。
6. **库存门槛**：写端等到 `queued_frames >= preload_frames` 后才启动播放
   时钟。超过安全上限仍未凑齐会标记 `preload_timed_out` 并如实计欠载。
7. **组装与交付解耦**：组装线程把完成的帧放入深度 8 的队列
   （`STSR_PACE_QUEUE_DEPTH`），独立交付线程只做截止等待和写出。P010 帧通过
   引用计数共享，写完后经回传通道复用缓冲；这样单次 tile 组装尾延迟（实测
   可达 12–15 ms）不会直接吃掉下一帧的期限。交付线程才设置 1 ms 定时器精度
   与 `TIME_CRITICAL` 优先级。
8. **复用快路径**：整帧零运动 / 零 DC / 零 gain 的 identity 帧在 paced 模式
   下也写上一帧缓冲，不重复分配、拷贝 25 MB。计算越连贯，结果越接近逐字节
   不变的同一 P010 流（见下）。

纯着色器路径（`--stsr-shader`）也支持相同的库存门槛、24/48 fps 固定节拍和
identity 快路径，但它沿用逐窗 FIFO 生产端；报告中的
`realtime.frame_scheduler=false`，`full_frame_*` 计数为 0，不冒充整帧前瞻
优先调度。`--stsr-hybrid-shader` 暂不与 `--stsr-realtime` 混用。

## 报告字段

- `pace_frames / pace_deadline_misses / pace_max_lateness_ms`：截止时刻的
  ready 检查。
- `pace_max_delivery_late_ms`：实际交付晚于绝对截止的最大值，本轮 48 fps
  验收边界为 **≤ 2 ms**。
- `pace_max_interval_ms / pace_p99_interval_ms / pace_delivery_span_secs`：
  真实交付间隔；48 fps 完整序列均值应为 20.833 ms（24 fps 为 41.667 ms）。
- `preload_actual_secs / preload_inventory_frames / preload_timed_out`：实际
  加载等待、启动时已经完成的帧数、是否到达等待安全上限。
- `realtime.full_frame_jobs_counted`：进入前瞻视野的整帧任务总数。
- `realtime.full_frame_jobs_prefetched /
  full_prefetch_mean_lead_frames / full_prefetch_max_lead_frames`：在非最老
  窗口提前提交的整帧数及相对当前最老窗口的领先帧数。
- `realtime.max_pending_frames / max_pending_windows / max_in_flight`：有界
  前瞻与 GPU 在途上界。

## 验收结果（Liz 1080p → 4K P010，输出 NUL，软件进程内解码）

24/48 fps 均以「0 次 deadline miss + 最大实际交付晚点 ≤ 2 ms」为通过线。
输入窗口、模型与阈值保持既有质量点；本轮只改调度和写端缓冲回收，不改变
模型或计划内容。

| 样本 | 模型 / 路径 | 目标 | 预载(请求→实际 / 启动库存) | 欠载 | 最大交付晚点 | 平均 / p99 / 最大间隔 | 整帧计数 / 提前 |
|---|---|---:|---|---:|---:|---|---:|
| Liz 720f，24 fps | OpenProteus T34，block32，跨窗口 | 24 | 2→3.160 s / 48f | **0** | **0.004 ms** | 41.667 / 41.667 / 41.670 ms | 6 / 4，平均领先33f、最大40f |
| Liz 720f，48 fps | OpenProteus T34，block32，跨窗口 | 48 | 6→4.656 s / 288f | **0** | **0.014 ms** | 20.833 / 20.834 / 20.847 ms | 6 / 5，平均领先173.8f、最大281f |
| Liz 720f，48 fps | AnimeJaNai V3 T35，block32，跨窗口 | 48 | 6→4.812 s / 288f | **0** | **0.058 ms** | 20.833 / 20.834 / 20.891 ms | 6 / 5，平均领先173.8f、最大281f |
| Liz 720f，48 fps | MoeSR-50K 着色器 T36，block64，窗24/首16 | 48 | 6→1.899 s / 304f | **0** | **0.028 ms** | 20.833 / 20.834 / 20.861 ms | FIFO；132 个着色器帧 |
| 辉夜姬 1080p48 `seek8480` 336f，48 fps | OpenProteus T34，block32，跨窗口 | 48 | 6→5.183 s / 288f | **0** | **0.017 ms** | 20.833 / 20.834 / 20.850 ms | 1 / 0（整帧在首个窗口，无更后整帧） |

对应原始报告与 `accepted_summary.json` 均位于
`graphs/stsr-v2/v6/realtime/`；辉夜姬报告在 `kaguya/` 子目录。时间口径均为
stdout 写 NUL 的逐帧交付，不计编码或显示设备呈现。

- 48 fps OpenProteus 的 2/4/6/8 秒预载扫描：2 s（4 s 安全超时，72/96 帧）
  7 miss / 12.691 ms；4 s 2 miss / 6.730 ms；6 s **0 miss / 0.125 ms**；8 s
  0 miss / 0.036 ms。本轮推荐 6 s，因为 AnimeJaNai 的 8 s 预载在本机出现过
  80 miss / 145 ms 的坏样本（疑似内存压力，未隔离根因），不能把更长预载当作
  无条件稳定。
- 48 fps 输出一致性：OpenProteus 96 帧（2,388,787,200 B）普通复用与实时
  48 fps 调度的 SHA-256 完全相同：
  `1c499a2dca05d866be8de7502e84b53a7bdf99d1fa7a8335e30646f72d8281a8`。
  该次用 Python 管道 + 哈希消费端，只作字节一致性证据，**不作节奏计时**。
- 质量点沿用既有实测：OpenProteus T34 跨窗口 188f 总体 PSNR 50.6278 /
  VMAFx V1 均值 95.2508；AnimeJaNai V3 T35 跨窗口 51.0130 / 95.2235；
  MoeSR-50K T36 流式 50.6801 / 95.6419。调度输出与普通复用逐字节一致，
  但辉夜姬这轮的 48 fps 样本只验节奏，未重算该片的 PSNR/VMAF。

- 辉夜姬 `seek8480` 的 720f（15 s）在「修复缓冲泄漏后、独立交付线程前」曾
  实测 0 miss / 0.042 ms；最终交付线程构建在本机外部 RIFE 基准持续争用期间
  重跑多次 720f 均因生产平均不足而失败，因此最终构建的干净验收样本改用同起点
  336f（7 s，0 miss / 0.017 ms）。独立交付线程解决组装尾延迟，不增加持续
  低于目标帧率时的平均算力。

## 失败边界（不隐藏）

- **辉夜姬不是全片 48 fps 通过。** 同一 1080p48 文件（探测帧率
  7001/146≈47.952）的 `seek8480` 336/720 帧样本通过；`seek0` 960 帧六秒预载
  样本出现 912 次欠载、最大晚点约 22.4 s，`seek7800` 960 帧样本出现 625 次
  欠载。原因是这些窗口的整帧/部分重算量使稳态生产低于 48 fps，固定 6 秒库存
  只能吸收短时突发，不能无限覆盖持续赤字。更长预载受内存容量限制，不能用
  “等更久” 掩盖低于目标帧率的平均算力。
- **播放写端修复的真实缺陷**：计算帧的旧 P010 缓冲此前全部发送到纯着色器
  回收通道，而 RealESR 路径无人消费，连续计算帧会按每帧 25 MB 累积。辉夜姬
  `seek8480` 720 帧修复前组装耗时 17.77 s、682 次欠载；只对真正消费缓冲的
  纯着色器路径回收后，同段组装降到约 1.85 s，720f 复测 0 miss / 0.042 ms。
- **组装尾延迟需要独立交付线程**：即便平均组装约 1–3 ms/帧，单个非 identity
  帧仍可出现 12–15 ms 的尾部；组装与节拍同线程时偶发 1–5 次 4–15 ms 晚点。
  最终实现用深度 8 队列把组装与交付隔离，最终构建的五个验收样本全部 0 欠载、
  最大晚点 ≤0.058 ms；队列只能吸收有限尾部，不能修复平均生产不足。
- **短片段通过不等于整片/编码通过。** 本轮只验证选定 720/960 帧窗口的节奏；
  未验证全片逐帧稳定性、编码器背压、音频同步、显示设备 vsync、整片
  PSNR/VMAFx，也不把 NUL 结果写成播放器整机验收。
- **并行 GPU 工作会污染计时。** 本机同时存在其它 RIFE 基准时，同一配置曾
  出现 1–335 次晚帧；`tools/stsr_realtime_bench.py` 会记录运行期间出现的外部
  `enhance/ffmpeg/python` 进程，原始重复报告和失败样本均保留，不用单次最好值
  掩盖外部争用。

## 复现命令

先在 PowerShell 设置：

```powershell
$env:FREEUI_FFMPEG_DIR = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\bin\ffmpeg'
$env:STSR_FFMPEG_DIR = $env:FREEUI_FFMPEG_DIR
$env:STSR_FFDEC = '1'
$exe = '.\target\release\enhance.exe'
$liz = 'F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv'
$op = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\OpenProteus-Compact-i2-2x-70K.pth'
$aj = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\AnimeJaNai-V3-2x-HD-Sharp1-Compact-430K.pth'
$moe = 'C:\PortableSoft\VS-GUI-Full\shaders\moesr-50k.hlsl.vsrhlsl'
$kaguya = 'F:\Media\4K电影+电视剧\Chou.Kaguya-hime.the.Movie 超时空辉夜姬\辉夜姬 V31080-48-HEVC.mkv'
```

24 fps（两秒预载）：

```powershell
& $exe --input $liz --seek 4424 --frames 720 --model $op --scale 2 --depth 10 --p010 `
  --stsr --stsr-block 32 --stsr-threshold 34 --stsr-refresh-psnr 0 `
  --stsr-stream-window 24 --stsr-first-window 24 --stsr-cross-window `
  --stsr-decode software --stsr-realtime --stsr-prebuffer-secs 2 `
  --stsr-report .\graphs\stsr-v2\v6\realtime\my_24f.json > $null
```

48 fps（六秒预载；把 `--model` 换成 AnimeJaNai 路径即可切换模型）：

```powershell
& $exe --input $liz --seek 4424 --frames 720 --model $op --scale 2 --depth 10 --p010 `
  --stsr --stsr-block 32 --stsr-threshold 34 --stsr-refresh-psnr 0 `
  --stsr-stream-window 24 --stsr-first-window 24 --stsr-cross-window `
  --stsr-decode software --stsr-pace-fps 48 --stsr-realtime --stsr-prebuffer-secs 6 `
  --stsr-report .\graphs\stsr-v2\v6\realtime\my_48f.json > $null
```

AnimeJaNai V3 使用 `--stsr-threshold 35`。

纯 MoeSR 着色器 48 fps（不加载模型权重）：

```powershell
$env:STSR_NATIVE420 = '1'
$env:STSR_FFDEC_THREADS = '16'
$env:STSR_PLAN_WORKERS = '8'
$env:STSR_ASSEMBLY_THREADS = '6'
& $exe --input $liz --seek 4424 --frames 720 --scale 2 --depth 10 --p010 `
  --stsr --stsr-shader $moe --stsr-block 64 --stsr-threshold 36 --stsr-refresh-psnr 0 `
  --stsr-stream-window 24 --stsr-first-window 16 --stsr-cross-window `
  --stsr-decode software --stsr-pace-fps 48 --stsr-realtime --stsr-prebuffer-secs 6 `
  --stsr-report .\graphs\stsr-v2\v6\realtime\my_moesr_48f.json > $null
```

辉夜姬 1080p48 通过窗口（其它源文件参数相同）：

```powershell
& $exe --input $kaguya --seek 8480 --frames 336 --model $op --scale 2 --depth 10 --p010 `
  --stsr --stsr-block 32 --stsr-threshold 34 --stsr-refresh-psnr 0 `
  --stsr-stream-window 24 --stsr-first-window 24 --stsr-cross-window `
  --stsr-decode software --stsr-pace-fps 48 --stsr-realtime --stsr-prebuffer-secs 6 `
  --stsr-report .\graphs\stsr-v2\v6\realtime\kaguya\my_kaguya_48f.json > $null
```

自动化单次测量（含外部进程争用标记）：

```powershell
python .\tools\stsr_realtime_bench.py --exe $exe --input $liz --model $op `
  --seek 4424 --frames 720 --fps 48 --preload 6 --block 32 --threshold 34 `
  --window 24 --first-window 24 --out-dir .\graphs\stsr-v2\v6\realtime `
  --label my_op48 --env STSR_FFDEC=1 --require-quiet
```

## Round 31：任意帧率与预算驱动 RealESR/MoeSR 动态混合

### 任意帧率

`--stsr-pace-fps` 不再限于 24/48；实时路径接受任意 `1..240` 的有限帧率，截止时间仍为 `origin + n/fps`，预载帧数为 `ceil(preload_secs * fps)`，全部计算/缓冲逻辑使用同一公式。已实测（Liz，OpenProteus T34，720 帧，输出 NUL）：

| 目标 | 预载(请求/实际/库存) | 欠载 | 最大交付晚点 | 平均 / p99 / 最大间隔 | 整帧计数/提前 |
|---|---|---:|---:|---|---:|
| 30 fps | 3s / 3.612s / 96f | **0** | **0.002 ms** | 33.333 / 33.334 / 33.335 ms | 6 / 4 |
| 60 fps | 4s / 4.799s / 240f | **0** | **0.005 ms** | 16.667 / 16.667 / 16.671 ms | 6 / 5 |

证据在 `graphs/stsr-v2/v6/realtime/fps_sweep/`。60fps 需要 4 秒库存才稳定；120fps 需要约 2 倍于 60fps 的生产冗余，本轮未声称可跑。

### 动态混合（`STSR_HYBRID_POLICY=dynamic|budget`）

复用引擎保持帧级预算控制器：

1. 每个窗口按 `real_frame_proxy_ms = 0.8 + 0.9×rect数 + 物理patch像素/4300` 估算 RealESR 相对成本；用上一窗口实测 wall 时间在线校正 `real_scale`。
2. 每帧候选只在 `!rects.is_empty()`、非 warp、非显式 anchor 的帧中选；MoeSR 实际单帧时间用 EWMA 维护（本机约 180–210 ms）。
3. 若窗口估算总时间超过 `window_frames / fps × budget_fraction`（默认 0.80；可调 `STSR_HYBRID_BUDGET_FRACTION`），按 `RealESR成本 - MoeSR成本` 从大到小贪心选帧交给 MoeSR，直到回到预算内；只有 MoeSR 更便宜（节省>0）才可被选。该贪心在同样覆盖率下优先用更少的 MoeSR 帧（单测覆盖）。
4. 动态混合走逐窗 FIFO + 库存预载 + 独立交付线程，不启用 RealESR 前瞻整帧抢占器（报告 `realtime.frame_scheduler=false`，不把两者混为同一调度器）。

**辉夜姬 `seek3000`（1080p48 源，OP/AJ 均 48fps，输出 NUL，进程内软件解码）**

| 样本 | 模型 / 配置 | 预载请求→实际/库存 | 启动延迟 | 欠载 | 最大交付晚点 | MoeSR 帧/计算帧 | RealESR 帧覆盖率（全部 / 仅计算帧） |
|---|---|---:|---:|---:|---:|---:|---:|
| 336f 动态混合 | OpenProteus T34 b32，MoeSR | 6→8.513s/288f | 8.662s | **0** | **0.001 ms** | 5/99 | **98.51% / 94.95%** |
| 336f 动态混合 | AnimeJaNai V3 T35 b32，MoeSR | 6→9.073s/288f | 9.243s | **0** | **0.001 ms** | 5/104 | **98.51% / 95.19%** |
| 480f 动态混合 | OpenProteus T34 b32，MoeSR | 6→8.975s/288f | 9.141s | **0** | **0.290 ms** | 19/141 | 96.04% / 86.52% |
| 480f 动态混合 | OpenProteus T34 b32，MoeSR | 8→9.762s/384f | 9.913s | **0** | **0.003 ms** | 20/141 | 95.83% / 85.82% |
| 480f 纯 RealESR 对照 | OpenProteus T34 b32，无混合 | 6→15.572s/288f | 15.634s | **0** | 0.012 ms | 0/141 | 100% / 100% |
| 480f 纯 RealESR 对照 | OpenProteus T34 b32，无混合 | 8→15.987s/384f | 16.05s | **0** | 0.006 ms | 0/141 | 100% / 100% |

结论：动态混合在 336/480 帧样本上 0 欠载、最大交付晚点 ≤0.29ms；480 帧 6s 预载时把启动等待从纯 RealESR 的 15.6s 降到 9.1s，同时保留约 95.8% 全帧覆盖率（按计算帧计约 85.8%）。但 `hybrid_budget_deficit_ms` 仍为正（336f 约 3.4s、480f 约 7.9s）：控制器判断窗口预测工作量仍高于 48fps 预算，只是库存、并行与预热吸收了这一段；更长片段不是无限稳定。动态选择可能落在切镜/锚点帧上，混合输出的 PSNR/VMAFx 尚未重算；既有 tail 混合质量结论不能直接外推到 dynamic。

证据在 `graphs/stsr-v2/v6/realtime/hybrid_dynamic/`，汇总 `accepted_summary.json` 与逐窗 `HYBRID dynamic/fit` trace（`.stderr.log`）。

## Round 31：RIFE 4.26 Heavy + RealESR 组合基线

已新增顺序组合脚本 `tools/rife_realesr_combo.py`：复用 `3fui-rs-rife-reuse` 已验证的 RIFE Heavy Vulkan 引擎与 X_{k-1} 时域复用，输出 1080p48 无损 Y4M，再交给本仓库 STSR RealESR 实时路径。**这不是最终在线组合**：两阶段是顺序执行、通过磁盘 Y4M 交换，没有共享复用状态、没有流水线重叠；因此不能把顺序 wall 时间当作在线稳态。

| 输出帧（源帧） | 阶段 | RIFE 输出墙钟 / fps | STSR 预载实际/库存 | STSR 欠载/最大晚点 | 组合顺序总墙钟 / 等效fps |
|---:|---|---:|---:|---:|---:|
| 336（168） | RIFE 复用→Y4M→STSR 48fps | 7.107s / 47.28fps | 5.062s / 288f | **0 / 0.016ms** | 19.656s / 17.09fps |
| 480（240） | 同上，10s 目标预载 | 9.404s / 51.04fps | 6.027s / 480f | **0 / 0.054ms** | 25.925s / 18.51fps |
| 720（360） | 同上，10s 目标预载 | 16.847s / 42.74fps | 6.283s / 480f | **0 / 0.012ms** | 39.275s / 18.33fps |

- RIFE 计算阶段不落盘（stdout NUL）的 720 帧实测 **62.37fps**（耗时11.543s，360 对，X 复用152对全复用，work_ratio 5.90%）；落盘 Y4M 写出占用使 720 帧组合里的 RIFE 阶段降到42.74fps。也就是说 RIFE 计算够覆盖48fps，顺序文件交换的磁盘写出（及 STSR 阶段）才是当前瓶颈。
- STSR 对 RIFE 组合片（48fps）的 336/480/720 帧样本全部 0 miss；720 帧样本 320/720 计算帧、4 anchor，库存480帧后按20.833ms交付。STSR 阶段预载6.28s、墙钟22.43s（含10s目标库存/15s播放）。
- 顺序组合每输出帧仍约54ms（720f：39.275s/720），尚未达到在线48fps；达到“Liz 1080p24 直接到 2160p48 实时”还需要把 RIFE 帧生产直接接入 STSR RawWindow 生成端、共享 RIFE 全复用/部分复用结果与 STSR 的零变化帧判断，并去掉中间 Y4M。当前结果证明两阶段各自可 ≥48fps 计算（RIFE 62fps、STSR 阶段单独 0 miss），不能标为联合在线达标。

证据在 `graphs/stsr-v2/v6/realtime/combo/`，汇总 `accepted_summary.json`。

## Round 32：在线 RIFE Heavy→RealESR 管道（Y4M stdout 直连）与无丢帧时长

新增 `--rife-combo --rife-combo-exe <rife-reuse-enhance.exe>`：STSR 的 decoding 端不再调用普通 Decoder，而是启动 rife-reuse 进程，从其 stdout 逐帧解析 `YUV4MPEG2 ... C444p16`，转换为 `RawWindow` 直接送入 STSR planner/RealESR。**无中间文件、无磁盘落盘，RIFE 与 STSR 真正流式重叠**。RIFE reuse 的结果通过帧内容自然影响 STSR 的复用判定；RIFE 全复用/部分复用的显式信号尚未接入 STSR（仍由 STSR planner 从像素检测）。`--rife-combo` 支持同时加 `--stsr-hybrid-shader` 做 MoeSR 辅助。

**Liz `seek4424`，24→48 插帧 + 2× RealESR，1080p→4K，NUL，48fps，`--rife-combo`：**

| 输出帧（播放秒） | 预载(请求→实际/库存) | 启动延迟 | 欠载 | 最大交付晚点 | 平均/p99 间隔 | 组合墙钟 | RIFE 阶段 fps |
|---:|---|---:|---:|---:|---|---:|---:|
| 336（7s） | 6→8.371s/288f | 8.440s | **0** | **0.025 ms** | 20.833/20.834ms | 15.75s | 37.77 |
| 480（10s） | 10→12.373s/480f | 12.438s | **0** | **0.005 ms** | 20.833/20.834ms | 22.74s | 39.85 |
| 720（15s） | 10→12.320s/480f | 12.387s | **0** | **0.019 ms** | 20.833/20.834ms | 27.90s | 36.89 |
| 960（20s） | 10→12.627s/480f | 12.693s | **0** | **0.064 ms** | 20.833/20.834ms | 33.16s | 33.58 |
| 1200（25s） | 10→12.310s/480f | 12.373s | **0** | **0.003 ms** | 20.833/20.834ms | 37.82s | 38.45 |
| 1440（30s） | 10→12.317s/480f | 12.384s | **272** | 4854.133 ms | — | 44.01s | 35.50 |
| 1440 + MoeSR dynamic | 10→11.278s/480f | 11.451s | **393** | 7006.201 ms | — | 45.14s | 37.13 |

结论：在线组合在 336–1200 输出帧（最长 **25 秒**播放切片）全部 0 欠载、最大交付晚点 ≤0.064ms；1440 帧（30 秒）在 10 秒缓冲下耗尽库存，出现 272 次欠载。加入现有动态 MoeSR（判据认为 20 帧可卸载，覆盖全部98.6%/计算97.0%，但额外 shader 耗时4.39s）反而退化为 393 次欠载，当前贪心策略在 RIFE 合流场景不减轻持续赤字。实测无丢帧边界在 25s 与 30s 之间；未扫描更细粒度。此结果把此前“顺序 Y4M 盘交换”的在线缺口推进到真实管道并定位了持续阈值，但显式共享 RIFE/STSR 零变化复用信号仍未完成，所以目标尚未全完成。

证据在 `graphs/stsr-v2/v6/realtime/combo_online/`，汇总 `accepted_summary.json`。

### Round 32 追加：显式共享 RIFE 全复用提示

rife-reuse 生产者新增 `RIFE_COMBO_TAGS=1`：每帧 Y4M `FRAME` 头携带 `KTYPE=ORIG|XREUSE_FULL|XREUSE_RECOMPUTE`。STSR 桥解析这些共享复用点；对 `XREUSE_FULL` 帧（RIFE 明确表示它与前两个输出位置的插入帧逐字节相同），直接复制两帧前的规划 luma，跳过当前帧的 luma 重映射。复测：

- 336f 在线：`shared reuse hints orig=170 full=94 recompute=72 luma_remaps_skipped=94`，0 miss / 最大晚点 **0.001 ms**，预载8.329s/288f，墙钟15.712s。
- 1200f（25s）在线：`orig=605 full=285 recompute=310 luma_remaps_skipped=285`，0 miss / 最大晚点 **0.204 ms**，预载11.699s/480f，墙钟37.219s，RIFE阶段39.20fps。
- 仍未做：STSR planner/GPU 不直接跳过/别名这些全复用帧（只共享了 luma 预处理层复用提示）；1440f/30s 的272次欠载与 MoeSR 负结果不变。

## Round 33：严格全帧基线、同相位复用与有界缓冲池

完整的 60 秒验收报告见 [RIFE-MOESR-JOINT.md](RIFE-MOESR-JOINT.md)。摘要：

- 严格基线：全帧 RIFE 4.26 Heavy（无 reuse）→ 全帧 MoeSR-50K（`--stsr-no-reuse`），2880 输出帧；RIFE 9.02 fps、MoeSR 6.54 fps。
- 当前阈值 28 联合策略：336 帧抽样 PSNR 40.403 / VMAF V1 1d5h mean 79.923；完整 60 秒 37.095 / 68.813（PSNR min 31.877、VMAF min 0）。同相位 `t-2` 引用 + RIFE 6.0 / MoeSR 39.5 在 336 帧点达到 50.305 / 95.125，但**完整 60 秒只有 44.931 / 90.804**，均失败。
- 60 秒固定 48 fps 实时验收（2880 帧，NUL）：**0 欠载**、最大交付晚点 0.368 ms、p99 间隔 20.834 ms；6 秒预载后，库存最低 216 帧并在高压力窗口后回补到 480/480 帧（10 秒上限，4 秒冗余）。
- 同配置 150 秒 soak（7200 帧）出现 3282 次欠载、有效 18.63 fps；因此仅能标 60 秒窗口通过，不能外推到整片。
- 修复了 paced 模式下无界 `outbuf` 缓冲池导致的内存膨胀（修复前 60 秒运行 2040 欠载，修复后 0 欠载），并加入同相位规划、跨窗口相位携带、零负载 RIFE 别名帧、二/三/四渲染器流水、有界 `LiveBuffer` 与 `--stsr-rife-parity`。
- **动态阈值（第二轮）**：`STSR_DYNAMIC_THRESHOLD=1` 按库存与成本 EWMA 在 high/mid/low 阈值间切换，库存低于 target 时直接改用相邻引用低阈值回补；`STSR_THRESHOLD_SCHEDULE` 可回放选定阈值做离线质量复核。high 42 / mid 36 / low 20 的 60 秒运行 0 欠载（最大晚点 0.709 ms，high 42 用 94/121 窗、low 20 用 25 窗，库存峰值 480），但质量 PSNR 41.863 / VMAF mean 85.748，低于固定 39.5，说明该参数下动态策略只改善稳定性、不改善整片质量。
- 150 秒动态策略从 18.63 提升到 38.06 fps（仍 1443 欠载）；USB 源换本地 NVMe 后孤立 RIFE reuse 6.0 从 48.54 提升到 58.90 fps，但联合动态仍只有 37.94 fps（1424 欠载；禁用联合 drift-warp 后 planner 29.6 s、assembler 28.0 s）。把 high/mid 降到 38/32 后仍 37.90 fps，证明 150 秒瓶颈已转到 RIFE 桥接与共享 CPU/GPU，而不是 MoeSR 阈值。
- **尾段硬边界**：对 150 秒窗口尾段（输出 5760–7199，30 秒）在本地 NVMe 源上孤立跑 RIFE reuse 6.0 只有 **27.38 fps**（`rife_pairs=436`、work_ratio 29.2%）；同一尾段 reuse 10 为 32.52 fps、reuse 20 为 46.62 fps、reuse 40 为 90.41 fps。故即使完全去掉 MoeSR/管道和调度争用，reuse 6.0 的尾段 RIFE 本身也过不了 48 fps；提升尾段 RIFE 阈值必然牺牲质量。
