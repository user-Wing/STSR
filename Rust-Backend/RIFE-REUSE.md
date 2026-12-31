# RIFE 4.26 Heavy 原生 Vulkan 2× 时空复用（独立基线）

2026-12-30。分支 `rife-reuse-baseline`，从 `98017f7` 开出；原 STSR 工作树不参与。本报告只覆盖 Liz to Aoi Tori 1080p、seek 4424、1200 源帧这一窗口；2160p 未测。

## 结论先行

| 目标（Liz 1080p，seek 4424，1200 源帧，无压制） | 实测 | 判定 |
|---|---|---|
| 10× 速度（对全帧 RIFE 基线，`--discard` 纯计算通道） | 基线 **439.16 s**；原生 Vulkan 复用两次 **36.87 / 39.00 s = 11.91× / 11.26×** | **达成**（中位约 11.6×） |
| 同口径质量通道（写 Y4M→ffmpeg 取生成帧） | 基线 **460.25 s** → **55.37 s = 8.31×**（两个方向都包含同样的 30 GB 管道/抽取开销） | 说明口径差异 |
| PSNR（对全帧 RIFE，仅 1199 张生成帧） | **51.018 dB**（逐帧平均 51.391、最低 46.442；Y 49.704 / U 56.168 / V 56.526；0 帧 <40，257 帧 <50） | **达成**（整体/平均口径） |
| VMAF v1 1d5h（仅生成帧，`vmaf_v1.0.16_1d5h_2160.json`） | mean **97.451** / harmonic 97.369 / min 83.164（152 帧 <95、40 帧 <90、0 帧 <80） | **达成**（pooled 均值/谐波口径） |
| 原生 Vulkan、禁止 DirectML 跑 RIFE | `--rife-vk` 走 `src/vulkan/rife_net.rs` + `shaders/rife_vk.comp`，ash 管理设备/命令/描述符；DirectML 只保留作旧基线与参考 | **达成** |
| 10bit 以上精度 | FP16 权重 + FP16 HWC 特征存储 + **FP32 卷积累加**（bias/beta/flow/mask 为 FP32），输出 Y4M 10/12/16 bit；对 PyTorch FP32 IFNet 256² PSNR **79.11 dB**，对 ORT 全帧 RIFE 真实 60 帧 overall **66.88 dB**（逐帧最低 62.94 dB，Y 71.79） | **达成**（全帧生成帧 ≥60 dB） |
| 0.5× 分辨率推理比 1080p 快 >4× | 原生引擎 1920×1088 **155–174 ms**；960×576（1080p 半分辨率内部补齐到 64 倍数）**43–48 ms → 3.6×**；960×512 43.2 ms → 4.0×。**没有达到 >4×** | 未达；见后文 |
| 小块比大块快 | 单像素吞吐随尺寸下降（256×192 4.77 MP/s、128×128 1.81 MP/s，对比 1080p 13.4 MP/s）；每 patch 固定开销约 8–9 ms（81 次已缓存 dispatch） | 未达；见后文 |
| 1080p HEVC 解码 >600 fps | 本机实测 in-process ffdec 软件 packed 4:2:0：**1200 帧 2.102 s = 571 fps**（含每帧分配/拷贝）；D3D11VA shim 246 fps；CLI packed 299 fps；旧 yuv444p16 CLI 路径 134 fps | 571 fps，未复现 >600 |
| 只补中间帧（A-X-B-Y-C 只算 X/Y） | 原帧直通；1200 源帧 2× 只生成 1199 张插入帧（`--frames 2400` 会多读 1 源帧凑 1200 对）；复用模式 1200 对中 554 对 0 次 RIFE | **达成/已实测** |

- **复用核心**：静态区域复用**上一张已生成的 RIFE 插入帧 X_{k-1}**，不是复制源帧 A（复制 A 对全帧 RIFE 只有约 40 dB；复用 X 在同一 60 帧样例为 51.8 dB）。运动块用上一对/当前对的 32×32 亮度 MAD 双向检测标脏，切镜和首个插入帧走与基线一致的全帧锚点。
- **区域规划**：脏块→行连续段→按原生引擎实测成本（`9.0 ms + 面积/14000 px per ms`）贪心合并→吸附到 13 个固定 64 对齐 shape；全帧回退阈值。全片 **1234 个 patch**，实际 RIFE 计算面积 **6.70%**（166.79 M / 2488.32 M 像素）；149 个 320/576/640 等形状会话由同一 RifeNet 工作区前缀执行，不需要重新编译。
- **10× 余量**：第二次复用 discard 采样 39.00 s 仍为 11.26×；质量通道 55.37 s 对基线 460.25 s 为 8.31×，差额主要是基线 30 GB Y4M 输出与 ffmpeg 抽取被 460 s 计算掩盖，而复用通道只有 55 s，管道/抽取变成瓶颈；`--discard` 不计输出字节是双方一致的“不压制、只计算”口径。

## 关键改动

1. **原生 Vulkan RIFE 4.26 Heavy 引擎** `src/vulkan/rife_net.rs` + `shaders/rife_vk.comp`（`build.rs` 编译 17 个 stage spv）：
   - 完整 IFNet 图：Head encode（3→16 s2 conv、两层 16→16、4×4 s2 转置卷积）+ 5 个 IFBlock（c=192/128/96/64/32，2 层 stride2 conv0、8 层 ResConv、4×4 s2 转置卷积 + PixelShuffle 融合）+ 跨块 warp（16ch 特征/3ch 图像、flow 4ch FP32）+ 多尺度 bilinear align_corners=False 的降采样/上采样 + sigmoid mask 融合。
   - 权重离线导出 `graphs/export_rife_vk.py`：5,713,872 个 FP16 权重 + 9,284 个 FP32 bias/beta（11,464,900 字节）。运行时只读二进制，不依赖 PyTorch/Python。
   - 卷积：HWC FP16 存储，256 线程 workgroup，16×8 像素 tile ×32 输出通道块，1 像素 → 4 像素 ×4 输出通道寄存器累加（FP32），共享内存输入 tile + `f16vec4` 权重；stride1/stride2 两个变体；ResConv 的 beta+残差+LeakyReLU 并入 epilogue。
   - 转置卷积：Head 采用共享权重 4 通道向量累加（40 ms→12 ms）；IFBlock 的 ConvTranspose+PixelShuffle 合并（只算需要的 13 个通道）；`resize+extract`、双路 `warp`（img0/img1、f0/f1 合并）、最终 `warp+fuse` 都已融合；全片 97 次 dispatch → 81 次。
   - 资源：统一设备/队列，工作区按最大 padded 形状分配，`run(w,h)` 只使用缓冲区前缀，已有 shape 的命令缓冲缓存，避免每次重新录制；边界用 16 字节对齐的 f16 数组；权重/输入/输出是 HOST_CACHED 映射内存（CPU 读写快；非缓存映射曾造成每次 40+ ms 的隐藏拷贝开销）。
2. **精度**：FP16 特征/权重、FP32 累加，flow/mask 缓冲区 FP32，bias/beta FP32。256×256 合成样例对 PyTorch FP32 `rife425_heavyIFNET.IFNet`（同输入取整到 FP16 再喂 FP32 参考）：PSNR **79.11 dB**，最大绝对误差 5.57×10⁻⁴；60 帧真实样例对旧 ORT DirectML 全帧基线：overall **66.88 dB**、最低帧 **62.94 dB**、Y 71.79 dB。对全帧 RIFE 的复用质量 51.018 dB 中差异主要是复用策略本身，不是引擎数值。
3. **解码**：新增 `Decoder::start_420_fast`，RIFE Vulkan 路径默认走进程内 libavcodec 软件 packed 4:2:0（`ffdec_shim.dll`，571 fps 实测），CPU 420→444 上采样改为 2×2 单元定点 + 12 线程行段并行（每帧约 2.7 ms）；支持 `--rife-vk-full-decode` 回退旧 yuv444p16 FFmpeg 路径。`--decode-bench` 可复测（`--stsr-decode software|d3d11va`）。
4. **复用模式**：`--rife-reuse --rife-vk`（推荐）或旧 `--rife-reuse`（ORT DirectML 对照）；`--rife-reuse-block 32 --rife-reuse-threshold 2.0 --rife-reuse-halo 16`；`--rife-vk` 单独运行时是原生 Vulkan 全帧 2× 补帧（无复用），同样只算插入帧。
5. **已有行为保持**：输出 2400 帧时 `--frames 2400` 会消耗 1201 个源帧（1200 对，质量对比取 X0..X1198 共 1199 帧）；原帧从不经 RIFE；场景阈值 0.1373 是本项目对“RVE 转场 3.5”的近似映射（35/255），两路一致；`--discard` 跳过输出字节但保留计数/量化以纯计时。

## 原生引擎速度（`examples/rife_vk`，零输入、缓存命令）

| shape | 稳态 ms | 等效 MP/s | 说明 |
|---|---:|---:|---|
| 1920×1088 | 155–174 | 12.0–13.4 | 1080p 实际帧（内部补 8 行到 64 倍数，输出裁回 1080） |
| 960×576 | 43.0–47.7 | 11.6–12.9 | 0.5× 半分辨率（内部补齐；对 1080p 约 3.6×，非 >4×） |
| 960×512 | 43.2 | 11.4 | 4.0× |
| 640×384 | 26.0 | 9.4 | |
| 512×384 | 19.6 | 10.0 | |
| 384×256 | 14.8 | 6.7 | |
| 320×256 | 13.1 | 6.3 | |
| 256×192 | 10.3 | 4.8 | |
| 192×128 | 8.8 | 2.8 | |
| 128×128 | 9.1 | 1.8 | 固定 81 次 dispatch/barrier 约 8–9 ms 主导 |

全片复用报告（`full_reuse_vk_final.json`）：`rife_ms 24283`、`decode_ms 5356`（ffdec 2.1 s + 上采样约 3.2 s）、`extract 2002`、`analysis 1631`、`paste 1002`、`output 1015`、`open 189`；`pairs 1200, cut 9, anchor 10, full_reuse 554, rife_pairs 637, patches 1234, work_ratio 0.0670`。早期 `work 5.18%/patches 1959` 版本 discard 64.8 s（DML 引擎）与 38.6 s（Vulkan 引擎）说明主要收益来自原生 Vulkan 引擎，成本模型微调只再省约 2 s。

## 解码实测

| 路径（1200 帧，seek 4424，1080p HEVC Main10） | 耗时 / 吞吐 |
|---|---:|
| 旧 RIFE 的 FFmpeg CLI `zscale+format=yuv444p16le`（复用旧报告 decode_ms） | 8.95 s / 约 134 fps |
| FFmpeg CLI packed 4:2:0（`STSR_FFDEC=0 --stsr-decode software`） | 4.01 s / 299 fps |
| in-process ffdec 软件 packed 4:2:0（`STSR_FFDEC=1 --stsr-decode software --decode-bench`） | **2.10 s / 571 fps** |
| in-process ffdec D3D11VA（同步读回） | 4.87 s / 246 fps |

`--decode-bench` 含每帧 `read_yuv_owned` 分配与拷贝；纯 FFmpeg null 解码在 STSR 早期测试约 540–588 fps。Anime4K 测试所称 >600 fps 在本机本 harness 未复现（571 fps 已接近；继续提高需复用解码帧缓冲、去掉每帧分配/拷贝或直接让 GPU 消费 native 420）。当前复用端到端 decode+CPU 上采样 5.36 s 已比旧的 8.95 s 省 3.6 s。

## 未完成/限制

- **0.5× 分辨率没有 >4×**：本机原生 Vulkan 引擎 0.5× 版（960×576 padded）是 3.6×；小于 512×384 后固定 81 次 dispatch/barrier（约 8–9 ms）导致每像素变慢。要达到“越小越快”，需要把多个空间块合批进一个更大 shape（atlas）或把 8 层 ResConv 改成 cooperative matrix/persistent kernel；本次只做了融合与命令缓存，未实现这两项。
- **VMAF 模型**：按要求用 `vmaf_v1.0.16_1d5h_2160.json` 评 1080p 输入（不是 1080p AUTO 的 3d0h）；149→152 帧 <95，达标是 pooled 均值/谐波口径。
- **单窗口、单素材**：seek 4424 的 1200 源帧；其它窗口运动更大时复用收益下降（60 帧样例 work 12.1% vs 全片 6.70%）。未做 2160p、未做长片/全片。
- **复用质量对全帧 RIFE（ORT/DirectML FP32 图）**：不是对 PyTorch 全帧 1080p 的逐帧 PSNR（PyTorch CPU 全帧太慢未跑）；引擎数值本身对 ORT 全帧是 66.9 dB。
- **硬件解码**：in-process D3D11VA 同步读回 246 fps（shim 限制），没有采用；未优化成异步多帧管线；因此当前“571 fps”是软件解码。
- 测速未锁频，重复采样 36.87–39.00 s（约 ±3%），偶发系统负载会让 rife_ms 上浮 8%；结论按两次采样报告。

## 复现

```powershell
cd 'C:\Private\Open Source Projects\3fui-rs-rife-reuse\Rust-Backend'
cargo build --locked --release

# 1) 导出原生 Vulkan RIFE Heavy 权重（离线，VE Python + PyTorch）
$ve = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer'
$py = Join-Path $ve 'python\python\python.exe'
& $py -B .\graphs\export_rife_vk.py (Join-Path $ve 'models\Frame-Interpolation\RIFE\rife4.26.heavy.pkl') `
  --out .\target\release\cache\weights\rife-vk-heavy.bin

# 2) 复用主测速（不写输出字节）
$src = 'F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv'
$rife = Join-Path $ve 'models\Frame-Interpolation\RIFE\rife4.26.heavy.pkl'
.\target\release\enhance.exe --input $src --seek 4424 --frames 2400 --rife $rife --factor 2 `
  --scene-threshold 0.1373 --discard --rife-reuse --rife-vk `
  --rife-reuse-block 32 --rife-reuse-threshold 2.0 --rife-reuse-halo 16 `
  --rife-reuse-report .\runs\rife_reuse\full_reuse_vk_final.json

# 3) 纯原生 Vulkan 全帧补帧（无复用）
.\target\release\enhance.exe --input $src --seek 4424 --frames 2400 --rife $rife --factor 2 `
  --scene-threshold 0.1373 --discard --rife-vk

# 4) 解码基准
$env:STSR_FFDEC = '1'
.\target\release\enhance.exe --input $src --seek 4424 --frames 1200 --decode-bench --stsr-decode software

# 5) 原生引擎数值对照（256² 合成，对比 PyTorch FP32）
& $py -B .\tools\test_rife_vk.py --w 256 --h 256 --iters 3
```

证据：`C:\Private\Open Source Projects\3fui-rs-rife-reuse\Rust-Backend\runs\rife_reuse_vk\`、`D:\rife-reuse\`（`full_score_vk_final.json`、`full_reuse_vk_final*.json`、`vk_engine_sizes.json`、`q60_vkfull.json`）、`C:\rife-reuse-data\full_ref_1080.yuv` 与 `full_reuse_vk_final_1080.yuv`。

## Round 2（2026-12-31）：4.26、atlas、转场阈值、更长片段与 20× 复核

### 4.26 非 Heavy 原生 Vulkan

- 权重头升级为 `RIFEVK02` + variant（0=Heavy F=16，1=4.26 F=4），`export_rife_vk.py` 同时导出 `rife-vk-heavy.bin` 与 `rife-vk-426.bin`（5,655,504 f16 + 9,272 f32）。`build_ops`/`kernels` 的 encode 输出通道、block0 输入 15/39、后续 block 输入 28/52、compose 通道数和布局都按 variant 参数化；新增 `K_DECONV4`（4 输出通道）并复用同一 RifeNet 工作区。
- 数值：256² 合成对 PyTorch FP32 `rife425IFNET.IFNet` 为 **78.81 dB**（Heavy 仍为 79.11 dB）。
- 1200f 复用（seek 4424，atlas gap16，threshold 2.0/halo16）：`--discard` **33.79 s**，`rife_ms 20866`、`work 0.0651`、`patches 718`（重负载引擎相对 Heavy 约快 8–10%）。相对 Heavy-ORT 基线 439.16 s 为 **13.00×**（跨模型比较，仅说明吞吐；4.26 自己的全帧参考只用于质量）。
- 4.26 复用质量对**纯 4.26 全帧原生参考**（scene 1.0 无切镜，1190 个非切镜公共生成帧）：PSNR **overall 50.990 dB**、最低 47.426 dB、Y 49.419 / U 59.569 / V 60.261；VMAF v1 1d5h（1190 帧）mean **97.500**、harmonic **97.398**、min 88.212（150 帧 <95、97 帧 <90）。
- 4.26 在 2400f 长窗（seek 4416.9）`--discard` 76.91 s（`rife_ms 49404`、work 0.0940、patches 1461），见下节长片段。

### Atlas 合批

- 实现：每对帧的多个 `Region` 通过 64 对齐 shelf packing 装进一个或多个 atlas（`plan_batches`，全打包优先，否则按最小区域前缀打包），输入 patch 以 HWC f16 行拷贝进 atlas 输入张量，整张 atlas 只跑一次 RifeNet，再按 `(sx+off_x, sy+off_y)` 回贴各 rect；`RIFE_ATLAS_GAP`（默认 0；推荐 16）为 item 间零填充间隔；`--rife-no-atlas` 可关闭。仅当 `9 ms + 面积/14 MP/s` 成本下降 >1 ms 才合批。
- 60 帧样例（同一 low-cost 规划器，cost 4.5 ms/13.5 MP/s）：off `patches 74 / rife 2570 ms / PSNR 51.911`；gap0 `42 / 2516 ms / 51.872`（-0.039 dB）；gap16 `48 / 2492 ms / 51.976`。PSNR 基本不降（差异在噪声/像素增多范围，-0.04~+0.07 dB）。
- 1200f 全片同规划器对比（排除 9 个参考切镜帧的 1190 公共生成帧）：

| 配置 | RIFE 调用 | work | rife_ms | discard 墙钟 | PSNR overall | VMAF mean/harm | 最低帧 PSNR/VMAF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--rife-no-atlas` | 1585 | 5.68% | 24733 | 37.53 s | 50.842 | 97.136 / 97.027 | 45.51 / 80.10 |
| atlas gap16 | **718**（393 批 +315 单 +10 锚） | 6.51% | 23068 | **35.98 s** | **50.842** | **97.136 / 97.028** | **46.80 / 83.58** |

  Atlas 把 RIFE 调用减少 55%、`rife_ms` 降 6.7%、端到端约 4.1%；整体 PSNR/VMAF 不变（+0.0003），最低帧 PSNR/VMAF 反而更高。代价是 work pixels +15%（因为 atlas 内部零间隙/尺寸填充）与额外 CPU 拼装/回贴（已计入 extract/paste）。

### 转场阈值扫描（Heavy，1200f，seek 4424，atlas gap16）

| `--scene-threshold` | 切镜对数 | cut 索引 | work | RIFE 调用 | PSNR overall* | VMAF mean/harm/min* |
|---|---:|---|---:|---:|---:|---:|
| 0.06 | 9 | 51,159,322,460,592,748,796,922,1120 | 6.51% | 718 | 50.842 | 97.136 / 97.028 / 83.58 |
| 0.08 / 0.1373 / 0.16 / 0.18 | 9 | 同上 | 6.51% | 718 | 50.842 | 97.136 / 97.028 / 83.58 |
| 0.22 | 4 | 51,159,322,1120 | 6.93% | 723 | 未单跑（公共帧同上） | 同左 |
| 0.32 | 1 | 51 | 7.18% | 726 | 50.842 | 97.136 / 97.028 / 83.58 |

\* 质量只在 1190 个双方都实际插值的公共非切镜生成帧上统计（与 full_ref 相同参考）；0.32 会去 RIFE 插值 8 个原切镜对，公共帧以外会出现越切镜伪影，所以“同分”不代表切镜帧观感相同。本片场景差呈双峰：≤0.18 都判 9 个切镜，0.22 判 4 个，0.32 只判 1 个；阈值升高使 RIFE 调用/工作量略升（+1% 调用、work +10%），没有速度收益，反而更可能跨硬切插帧。质量公共帧不变；选择 0.1373 作为默认（RVE 3.5 映射）仍是稳妥点。

### 更长片段与 20× 复核

- 全片 129,624 帧低分辨率活动扫描后，用 `--rife-plan-only` 扫了 8 个 2400f 候选窗；最安静 2400f 窗是 **seek 4416.9**：work 9.40%（467.6 M / 4.976 G px）、patches 1461、regions 3255、atlas 677 批/2519 项、full_reuse 1182/2400、cut 20、anchor 21。
- 同窗 Heavy ORT 基线抽样 120 对：48.67 s → 0.4056 s/对；按 2400 对折算 ≈ **973.5 s**。
- Heavy 2400f `--discard` **80.93 s**（rife 53.38 s、decode 11.07、extract 5.24、analysis 3.32、paste 2.53、output 2.06）→ **12.03×**。
- 4.26 2400f `--discard` **76.91 s**（rife 49.40 s）→ **12.66×**。
- 20× 要求 ≤48.7 s；4.26 仅 RIFE 一项就 49.4 s（Heavy 53.4 s），即使把 decode/analysis/extract/paste/output 全部降到 0 也过不了 20×。按理想 14 MP/s 连续算力，467.6 M 复用像素需 33.4 s 再加 1461 次调用固定开销 ≈13 s，理论下限约 46 s，紧贴 48.7 s；必须同时把单引擎吞吐提高约 2×（cooperative matrix/persistent ResConv）并把调用固定开销降到接近 0 才有希望。**结论：当前架构在 2400f 更长片段上达不到 20×+双质量判据，实测双模最好 12.0×/12.7×；双质量判据仅在 1200f 窗口验证通过（Heavy 与 4.26）。**
- 反例：seek 4404 的 3000f 窗 work 12.27%、141.75 s（rife 100.1 s）仅约 8×，说明延长片段本身不会带来 20×，复用率由内容决定。

### Round 2 文件与后续

- 新/改动：`src/vulkan/rife_net.rs`（variant 参数化、K_DECONV4、compose 动态 F）、`shaders/rife_vk.comp`（动态 F compose、K_DECONV4、atlas 相关不变）、`graphs/export_rife_vk.py`（双模型 RIFEVK02）、`tools/test_rife_vk.py --arch`、`src/rife_reuse.rs`（atlas、`--rife-no-atlas`、`--rife-plan-only`、`cut_indices`、cost 4.5/13.5k）、`src/lib.rs`（`--rife-no-atlas/--rife-plan-only`，允许 `rife4.26.pkl`）。
- 证据：`D:\rife-reuse\longrefs\ref426_1200.yuv`、`reuse426_1200.yuv`、`score426.json`、`thr_plan\*.json`、`long2400_heavy.json`、`long2400_426.json`、`full_reuse_vk_noatlas_final.json`、`full_reuse_vk_atlas.json`、`atlas60.json`、`atlas60_low.json`、`plan_windows2400.json`，以及 `runs/rife_reuse_vk/round2/`（复制的摘要/JSON）。
- 未做：2160p；长片段 20× 的完整参考质量评测；atlas 跨对批处理；cooperative matrix RIFE 卷积（要到 20× 需要的内核级优化）。
