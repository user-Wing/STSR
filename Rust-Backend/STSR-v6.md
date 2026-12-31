# STSR v6 实验报告（部分完成）

## 结论先行

- **质量目标单独达成**：Liz 安静 60 秒窗 `T48` 得到 GPU PSNR **overall 54.190 / mean 55.075 / min 51.416 dB**，VMAFx V1 4K 1.5H **mean 98.648 / harmonic 98.616 / min 92.146**，**0 帧 <60 VMAF、0 帧 <40 dB**。该配置渲染到文件耗时 327.37 s，不追求速度。
- **50× 目标单独达成于后端口径**：`T18 + STSR_NO_DC=1` 后端 `processing_secs=18.602`，对比同窗非复用基线 937.17 s 为 **50.38×**；含启动/收尾外部墙钟 18.811 s 为 **49.83×**。对重测基线 940.04 s，后端为 50.52×。它与 T48 不是同一配置，**质量与 50× 当前未在同一配置兼得**。
- **新模型**：AnimeJaNai-V3 与 OpenProteus 已完成 Compact 转换、native-2 引擎接入和实测，但 STSR T18 墙钟 19.3/19.2 s，未稳定超过 50×。Waifu2x PTH 全盘未找到，仅有 NCNN Param-Bin，按要求不测。
- **着色器独立最大速度**：MoeSR-50K 稳态 16.0 fps，Anime4K Mode A 自动 VSRHLSL 稳态 21.65 fps（强制 VSRHLSL 22.20），两者都未证明稳定 24 fps。
- **实时混合缺口**：RealESR+MoeSR-50K 与 RealESR+Anime4K A 两套 24 fps 无丢帧实时混合、覆盖率、PSNR/VMAFx **未实现、未测**。本轮只有各自独立速度上限，不能替代混合验收。
- **P0 仅完成分解与门控**：新增闭式奇异值/极分解得到 `(scale, angle, anisotropy)`，各向异性 <0.02 且尺度非 1 的 drift 镜头标记为 `anchor_similarity_warp`，仍复用现有 GPU bicubic warp。2× 精确整数分支、多角度/多尺度粗搜未实现。
- **P1 未落地**：亚像素补偿、多参考遮挡、色度/边缘/SSIM 门控、解码 MV 初值、DP 锚点、小块全模型探针、GPU SSIM 均未完成。

## 验收矩阵

| 子目标 | 状态 | 实测 |
|---|---|---|
| PSNR 55+ | 单独达成（逐帧平均 55.075；样本加权 overall 54.190） | T48，1440 帧，GPU PSNR |
| VMAFx V1 95+ 且减少极低帧 | 达成 | T48 mean 98.648，min 92.146，0 帧 <60 |
| 50×（Liz，任一重模型） | RealESR 后端口径达成；墙钟边缘 | T18 backend 18.602 s；外部 18.811 s |
| AnimeJaNai-V3 / OpenProteus | 已接入并测；未达 50× | baseline 1.571 / 1.525 fps；T18 wall 19.3 / 19.2 s |
| Waifu2x PTH | 未测（未找到 PTH） | 仅 NCNN，排除 |
| MoeSR-50K 最大速度 | 测得上限，未达 24 fps | 240 帧 15.00 s = 16.0 fps |
| Anime4K A 最大速度 | 测得上限，接近但未达 24 fps | 120 帧 5.54 s = 21.65 fps；forced VSRHLSL 22.20 fps |
| RealESR+MoeSR 实时混合 | **未完成** | 无覆盖率/质量结果 |
| RealESR+Anime4K A 实时混合 | **未完成** | 无覆盖率/质量结果 |
| P0 分解/门控 | 已实现并加单测 | `similarity_metrics` + strategy 门控 |
| P0 2× 整数分支 / 粗搜 | **未完成** | — |
| P1 全套 | **未完成** | 仅 GPU PSNR 沿用 v5 |

## 运行配置与命令

素材：`Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv`，`seek 4424 s`，1440 帧，1920×1080 → 3840×2160 P010 10 bit，软件解码。非 HDR，因此 AUTO 选择 `vmaf_v1.0.16_1d5h_2160.json`。

T48 质量（证据：`graphs/stsr-v2/v6/t48_gpu_psnr.json`、`t48_vmafx_v1_4k_1d5h.json`）：

```powershell
$exe = 'Rust-Backend\target\release\enhance.exe'
$v = '<Liz mkv>'
$m = '<models\PTH\realesr-animevideov3.pth>'
& $exe --input $v --seek 4424 --frames 1440 --model $m --scale 2 --depth 10 --p010 `
  --stsr --stsr-decode software --stsr-stream-window 188 --stsr-first-window 47 `
  --stsr-threshold 48 --stsr-refresh-psnr 0 > t48_final.p010
& 'Rust-Backend\target\release\psnr_gpu.exe' liz60s_ref.p010 t48_final.p010 3840 2160 1440 t48_gpu_psnr.json
& $py -B Rust-Backend\tools\stsr_vmafx.py liz60s_ref.p010 t48_final.p010 --threads 12 --out t48_vmafx.json
```

T18 速度（证据：`graphs/stsr-v2/v6/q4424_t18_50x_backend.json`；需设置 `STSR_NO_DC=1`）：

```powershell
$env:STSR_NO_DC = '1'
& $exe --input $v --seek 4424 --frames 1440 --model $m --scale 2 --depth 10 --p010 `
  --stsr --stsr-decode software --stsr-stream-window 188 --stsr-first-window 47 `
  --stsr-threshold 18 --stsr-refresh-psnr 0 --stsr-report q4424_t18_50x_backend.json > NUL
```

本机 `enhance.exe > NUL` 对部分新模型出现 PowerShell 重定向异常慢，因此新模型测速统一用 Python `subprocess.DEVNULL`，不把 PowerShell 管道开销记入模型速度。

## 模型与代码变更

- `src/vulkan/stream.rs`：Vulkan stream allowlist 增加两个新 PTH 文件名与 pack hash。
- `src/vulkan/texture.rs`：稀疏纹理引擎记录 `native`，允许 native 2 或 4，shader 参数不再硬编码 4。
- `src/stsr.rs`：`KNOWN_COMPACT` 扩展为 4；模型结构校验接受 native 2/4、64 通道、18 层、2×；新增 `similarity_metrics`、strategy 门控与单测。
- `.gitignore`：忽略可重建的 `/cache/` 权重包目录。
- `tools/prepare.py` 离线转换新模型：AnimeJaNai-V3 与 OpenProteus 均为 Vulkan Compact 18 层 64 通道 native 2→2×；MoESR 为 7 层 32 通道，用于独立速度对照。

## 证据索引（`graphs/stsr-v2/v6/`）

- `measurements.json`：机器可读汇总与未完成项。
- `q4424_t18_50x_backend.json`、`quiet4424_baseline.json`：速度与基线。
- `quiet4424_t36_nul.json`、`quiet4424_t40_nul.json`、`quiet4424_t42_nul.json`、`quiet4424_t44_nul.json`：阈值速度曲线。
- `t44_gpu_psnr.json`、`t48_gpu_psnr.json`、`t48_vmafx_v1_4k_1d5h.json`：质量指标。
- 大体积 P010 临时素材已删除；保留全部 JSON 证据与源代码。

## 验证与限制

- `cargo build --locked --release` 通过；`cargo test --locked --release --lib` **21 passed / 5 ignored**（新增相似分解单测）。
- 严格 `cargo clippy -- -D warnings` 被仓库既有 `collapsible_if` 告警阻断（`src/sequence.rs`、`src/stsr.rs` 既有代码）；本次未做全仓格式化，避免无关 diff。
- 未验收：实时混合、P0 整数分支与粗搜、全部 P1、Waifu2x PTH、质量与 50× 同配置兼得。

## Round 1 追加（跨帧参考、解码零拷贝、整数 2× 分支、Pareto 面板）

- **Pareto 规则落地**：新增 [pareto.html](graphs/stsr-v2/v6/pareto.html)、[pareto_data.json](graphs/stsr-v2/v6/pareto_data.json) 与生成器 [make_pareto.py](tools/make_pareto.py)。当前 **5/5 个已成对实测点全部上图**（T18/T34/T36/T44/T48），右上更好，自动计算并虚线连接全部 5 个非支配点；可切换逐帧平均 PSNR、总体 PSNR、VMAFx 均值。未测/未配对结果单列，不伪造坐标。目标区 ≥50× 且 ≥55 dB 仍未被同一点占据。
- **速度前沿更新**：解码器 `read_yuv_owned` 把已解码的 12 MiB 帧缓冲所有权交给流水线，去掉每帧 full-frame memcpy。T18 稳定 6 次墙钟 **18.147–18.807 s**，中位数 **18.484 s = 50.70×**；后端处理中位 18.491 s = **50.68×**。一次冷盘/高负载首跑 24.165 s 单列，不隐藏尾部。当前最快点 T18 GPU PSNR：逐帧平均 **47.424 dB**、总体 **40.611 dB**、最低 **31.840 dB**、341/1440 帧 <40 dB；因此它只推进速度，不满足质量验收。
- **跨帧参考（优先项）**：新增 `--stsr-cross-reference`。窗口内把完整计算帧当作根，可按 `STSR_CROSS_STRIDE`（默认 24）提升周期根；每帧用真实分块运动搜索对任意过去/未来根做候选规划，只有整镜头 `compute_pixels` 严格下降才提交，否则回滚。Writer 为 tile 增加显式 `reference`，预缓存所有被引用计算帧，支持未来帧回填。单元测试覆盖未来根复用；真实静窗、高运动 seek120 与合成 pan-back 测试均因净计算成本未下降而 **0 采纳**，所以还没贡献 Pareto 提速，不能宣称已解决跨帧收益。
- **整数 2× 分支**：`integer_zoom` 字段、自动门控和精确吸附、GPU nearest 着色器模式与 CPU 参考分支均已实现并加单测。**修复了 GPU 仿射 shader 的坐标 bug**：原来四个输出 luma 像素通过 `sx+1/sy+1` 取样，对非单位缩放错误；现每个输出像素独立映射。修复后精确整数分支 GPU 与 CPU 输出 PSNR **120 dB（封顶，完全一致）**。
- **整数 2× 质量对照（限制）**：360 帧合成连续 zoom fixture 上，隔离整数分支 vs 全帧模型逐帧 PSNR **25.183 dB**；既有 bicubic affine vs 全帧 **24.844 dB**；整数 vs bicubic **35.447 dB**。该合成 FFV1 的有限范围转换使 anchor/target 域有偏，绝对分数低于 35 dB，**不把此 fixture 当作真实番剧质量验收**。自动 ECC 在该 fixture 上估计 tx≈-1.25 px、ty≈-0.48 px，未触发精确吸附；因此质量对照用验证过的精确 patched plan 隔离分支，自动门控仅由单测覆盖。ECC 迭代已从 10 提到 30，并加近半尺度光平移细化；全局多角度/多尺度搜索仍列为下一轮。
- **仍未完成**：55 dB 与 50× 同一点、真实素材上跨帧参考的正收益、动态参数/DP 锚点、整数分支在真实清晰 2× zoom 上的自动触发与全帧质量、第二条「1/4 像素模型调用后放大」分支、P1 亚像素/遮挡/SSIM/MV 初值/探针/GPU SSIM、两套 24 fps 无丢帧混合与覆盖率/VMAFx 实测。

## Round 2：跨帧参考从“仅提升根”改为未来帧 DAG

- **算法**：`plan_future_cross_shot` 把镜头最后一帧作为根，其他帧按粗分辨率签名从未来帧中选参考（默认 top1、lookahead 256），对每个候选调用真实逐块运动规划；引用严格指向更大帧号，因此即使参考帧本身是复用帧也不会成环。每帧候选规划彼此独立，已并行到多核。`STSR_CROSS_TOP_K`/`STSR_CROSS_LOOKAHEAD` 可调，`STSR_CROSS_ALL=1` 为忽略切镜的实验开关。
- **Writer**：窗口写入线程对该策略整镜头先逆序组装（未来参考先就绪，允许引用非根复用帧），全部完成后按原显示顺序输出；跨镜头预组装耗时计入 assemble。其它策略仍走原顺序路径，`--stsr-cross-reference` 默认关闭，不改变既有速度点。
- **真实素材结果（无正收益，保持 opt-in）**：
  - seek120 720帧 T28：基线 wall20.28s/物理3.794%；DAG top1 wall21.08s/物理3.787%，规划3.95s；compute_frames181→182。
  - seek4424 静窗 T36：当前基线约32s级/物理2.7255%；DAG wall41.86s/物理2.738%，compute_frames358→383，规划7.4s。T44 DAG wall53.96s vs 因果基线约42.56s。`STSR_CROSS_ALL` 忽略切镜亦未改善。
  - seek3400 720帧 T28：基线10.31s/物理1.016%；DAG10.26s/物理1.025%，无实质变化。
  - 结论：普通番剧镜头内运动大多仍在逐块因果搜索半径内，未来帧遍历的规划/内存成本没有换来足够 GPU 计算下降，不能宣称真实素材提速。
- **合成高幅度多次往返 fixture（Pareto 正证据）**：`panback30` 96帧，每步横移30 px（超过24 px搜索半径）后镜位对称返回。单窗口96、T28：compute_frames **95→48**、物理工作 **24.0%→12.75%**、写 P010 外墙壁钟 **19.51→12.10s**（相对逐帧模型61.79s：3.17×→5.10×）。对全帧模型 GPU PSNR：因果 mean32.086/overall30.783；DAG mean **33.701**/overall31.302；DAG vs 因果 mean76.055/overall33.219。DAG T36：mean39.745/overall37.720/min35.511，写盘22.74s=2.72×。合成点已全部加入 HTML 并明确标为 synthetic，不冒充 Liz。
- **Pareto 更新**：现为 **8/8 成对点全部上图**；Liz 静窗5点前沿不变（T18 50.70×/47.424 → T34 33.37×/51.195 → T36 30.28×/51.882 → T44 22.02×/54.199 → T48 2.86×/55.075）。合成3点中 DAG T28 同时快于且质量高于 causal T28；但合成点仍被 Liz 最高速度/最高质量端点全局支配，因此总前沿仍为上述5点。
- **仍未完成**：真实 Liz 的未来参考净加速、55+ dB/50× 同点、P1、两套24fps实时混合、VMAFx V1 对新合成 DAG 点/新真实跨帧点未测。合成验证仅证明机制与高幅度往返条件有效，不是全片收益。

## Round 3：RealESR + MoeSR/Anime4K 集成式实时混合原型

CLI 新增 `--stsr-hybrid-shader <HLSL/VSRHLSL>`（默认关闭，要求窗口化 STSR、P010、scale2/depth10，暂与 cross DAG 互斥）。`run_windowed` 主协调线程初始化 D3D11 `hlsl::Renderer`；对被策略选中的计算帧跳过 RealESR GPU 作业，把原始解码帧 `submit` 给增强 shader，`read_planar` 回读平面10-bit YUV，再以小盒滤波将4:4:4色度降到4:2:0并按 `U<<6 | V<<22` 打包 P010。Writer 直接输出这些 shader 帧，后续 RealESR tile 复用会把它们作为新的因果前帧；这正是早期 fallback 会污染下游负载的原因。实际模型：Anime4K 使用 `anime4k-mode-a.hlsl`；MoeSR 使用 `moesr-50k.hlsl.vsrhlsl`（D3D11 HLSL 路径，非独立最大速度用的 Vulkan GLSL 路径，不能混为同一速度）。

### 真实高运动窗 `seek120`（Liz，188帧用于质量 / 720帧用于吞吐）

| 配置（T28, window188/first47） | 188帧写盘墙钟 | 188帧平均/总体 PSNR | 最低/低于40帧数 | V1均值/谐波/最低/低于60 | RealESR覆盖率 | 720帧 e2e |
|---|---:|---:|---:|---:|---:|---:|
| 纯 RealESR | 16.384 s | 48.5741 / 44.8363 | 39.0376 / 8 | 88.4403 / 86.9542 / 55.4683 / 7 | **100%** | 约35fps（此前实测） |
| Anime4K tail | 14.405 s | 48.4642 / 44.5608 | 35.9026 / 10 | 88.4047 / 86.9190 / 55.4683 / 7 | **99.31%**（720f 5帧shader） | **26.59 fps**，27.082s |
| MoeSR tail | 13.735 s | 48.4586 / 44.5250 | 35.5637 / 10 | 88.3463 / 86.8516 / 55.4683 / 7 | **99.31%**（720f 5帧shader） | **31.86 fps**，22.597s |

- **吞吐结果**：tail 策略在720帧高运动窗两套混合均输出全部720帧且外部墙钟 e2e fps >24；Anime4K 仅用 **5帧（0.69%）**，MoeSR 仅 **5帧**，RealESR 调度覆盖 **714/720=99.31%**。一致拒绝提前 fallback 的 s32 策略：它只替换首窗1帧，但通过后续因果 tile 复用扩散，188帧平均 PSNR 分别降至 Anime **45.2965**、Moe **45.1930**，低于40帧数从8增到72。改为只替换每窗口最后一个非 warp 帧（tail）后，污染不再跨后继扩散，平均仅降0.11–0.115 dB，最低帧在 shader 帧上为35.90/35.56 dB。
- **短窗与稳定性的限制**：188帧运行 e2e fps仅约13–14，主要受启动/首窗规划等待影响，不能仅凭短窗声称实时；720帧实测两套 tail e2e均超过24。上述是**聚合吞吐**而非逐帧节奏日志；尚未做41.67ms截止期、抖动、最大帧间隔及整片所有窗口稳定性验收，同步回读也非完全异步重叠，不能标作已完成“稳定24F不丢帧”影院验收。
- **覆盖策略结论**：该 seek120 T28 窗口纯 RealESR 本身已经>24fps且覆盖100%，所以严格最大覆盖率时根本无需 shader fallback；tail 混合用于证明集成通路可用并给出最小0.69% shader覆盖的近100%方案。另一个 `partial` 策略在720帧替换167帧（RealESR覆盖76.80%）时 Anime4K e2e约28.74fps，但质量未做完整参考验收且覆盖率更低，不选为交付点。
- **VMAFx**：全部使用 AUTO 的 `vmaf_v1.0.16_1d5h_2160.json`；3个配置都在同一批188帧、同一逐帧 RealESR 参考上评分。纯 RealESR 本身有7帧<60，tail 混合没有增加<60帧数，均值下降约0.036（Anime）/0.094（Moe）。这仅是选定30秒高运动窗口，未声称 Liz 全片或55dB。
- **证据**：`graphs/stsr-v2/v6/hybrid/` 保存 188帧报告、GPU PSNR、VMAFx JSON、720帧吞吐报告与策略试验；Pareto 已扩到 **13/13 个成对点**（新增纯RealESR及两套混合的 tail/early-fallback点），均标出素材域与速度口径。大体积 P010 已删除。
- **仍未完成**：真实24Hz输出节奏/抖动量测、独立 MoeSR Vulkan路径纳入混合（本原型用D3D11 HLSL包）、全片/更多高运动窗稳定覆盖、真实未来参考收益、55 dB+50×同点、P1全套。

## Round 4：改用全局总体 PSNR 判据；修复原生2×像素重排；逐帧节奏实测失败

### 规则变更与面板

用户修订验收：质量只看 **全局样本加权总体 PSNR + VMAFx V1**，不再使用逐帧算术平均；Liz 目标改为总体 PSNR **50 dB**（不是55），在该质量区间持续提速至 **50×**。已更新 `pareto_data.json`、`pareto.html` 与 `make_pareto.py`：默认纵轴/目标区为总体 PSNR≥50 且速度≥50×，可切 VMAFx V1≥95；逐帧算术平均只保留作辅助列。面板现有 **17/17 成对点**。着色器新目标（优化前后自身对比、20×+、总体50/VMAF95）以及混合须更快于单着色器的要求已记录为后续硬缺口。

### 原生2×模型修复与准确性（实际代码缺陷）

发现并修复两处旧硬编码：`texture.comp` 稀疏尾部与 `compact.comp` 全帧流式尾部此前都按 native-4 的4×4像素重排/三次4→2缩放执行，但 AnimeJaNai-V3 与 OpenProteus Compact pack 是 native-2→2，应直接读取2×2 residual子像素。两引擎现按 `nativeScale==2` 直接恢复2×2 RGB残差，无需最后4→2 resampling；稀疏引擎 native-2 使用 **18 px卷积halo**，只有 native-4→2仍用19。

同一 Liz `seek4424` 24帧，对独立全帧引擎输出用 GPU PSNR：

| 模型 | 稀疏 no-reuse vs 全帧总体 / 平均 / 最低 PSNR |
|---|---:|
| AnimeJaNai-V3-2x-HD-Sharp1-Compact-430K | **120 / 120 / 120 dB**（封顶，完全一致） |
| OpenProteus-Compact-i2-2x-70K | **120 / 120 / 120 dB** |
| RealESR AnimeVideoV3（回归） | 107.4727 / 107.4778 / 107.1495 dB |

说明：修复前 native-2 稀疏/全帧误用native-4尾部，彼此只有约44–45 dB；修复后 native-2 两引擎逐位一致。24f耗时受启动主导（full约14.6–15.4s、sparse约15.8–16.5s），不作稳定吞吐结论。

### 原生2× AnimeJaNai 在 Liz 静窗188帧的总体PSNR/VMAFx

窗口 `seek4424` 前188帧；逐帧 native2 全帧模型参考墙钟116.723s（0.6209s/帧）。渲染到P010外部墙钟与质量：

| 阈值 | 188f墙钟 | 总体PSNR | 算术平均（仅参考） | 最低PSNR / <40帧 | VMAFx V1 均值 / 谐波 / 最低 | 结论 |
|---:|---:|---:|---:|---:|---:|---|
| T28 | 7.174s | 47.974 | 50.338 | 43.608 / 0 | 未测 | 总体不够50 |
| T32 | 6.788s | 50.032 | 51.873 | 46.629 / 0 | 93.170 / 92.974 / 84.400 | 总体达标但VMAF<95 |
| **T35** | 7.255s | **51.161** | 52.833 | 48.093 / 0 | **95.404 / 95.326 / 89.437** | **双判据通过（188f样本）** |
| T36 | 7.159s | **51.433** | 53.058 | 48.393 / 0 | **95.876 / 95.819 / 90.298** | 双判据通过（188f样本） |

T32/T35/T36 VMAF均 `vmaf_v1.0.16_1d5h_2160.json`、0帧<60。T35 在全60秒静窗 NUL：墙钟 **28.175s**、processing27.516s、compute_frames326、复用率98.238%、物理2.612%；相对此前全帧模型速率约 **32×**（未为1440帧重新生成 native2 全参考，因此只是速率估计，且总体PSNR/VMAFx仅188帧已测）。因此 **原生2×模型已经在采样Liz窗上达到总体PSNR≥50+VMAF≥95，但速度离50×仍远**，不能标50×达标。

### 逐帧24Hz节奏：明确失败（推翻“平均>24即稳定”）

新增 `--stsr-pace-fps`，按源片 `24000/1001=23.976fps` 为每帧计算展示截止；记录 writer 就绪晚到、实际交付间隔。720帧 seek120高运动 T28（启动预热不计入首帧后的deadline）：

| 配置 | 输出帧 | deadline misses | 最大late | 最大间隔 | p99间隔 |
|---|---:|---:|---:|---:|---:|
| 纯RealESR | 720 | **259** | 8043.7ms | 8085.4ms | 42.08ms |
| Anime4K tail | 720 | **265** | 8045.2ms | 8086.8ms | 41.79ms |
| MoeSR tail | 720 | **288** | 8306.2ms | 8347.9ms | 42.56ms |

尽管非paced聚合吞吐>24fps，逐帧节奏有大量晚到和约8秒间隔故障，三配置均 **不通过稳定24F验收**。原因包含窗口式流水线的供给突发/规划与GPU阶段等待，后续必须做跨窗口流水/多级缓冲与低延迟调度；不能把离线跑到NUL的均值包装成实时播放稳定性。大体积P010与临时素材已清理。

### 仍未完成

总体50/VMAF95点上的50×（当前native2 T35全60秒约32×、双判据只在188帧样本验明）；着色器相对优化前自身20×+与VMAF95；混合比单着色器更快并让RealESR承担更多关键画面；稳定24Hz逐帧节奏；真实未来参考正收益；P1全套与GPU SSIM/MV/DP/探针。

## Round 5：预缓冲后逐帧节奏达到0 miss；着色器/混合仍待新目标提速

- **问题定位**：Round4无预缓冲 pacing中，writer收到一整个窗口才开始按帧节拍输出；首窗播完后，下一窗尚未生产完成便会断供。减小窗口到48帧仍未解决（253次miss、最大间隔约3.5s），说明需要缓冲解耦而非只改窗口大小。
- **实现**：新增 `--stsr-prebuffer-secs`（需同时指定 `--stsr-pace-fps`）。启用paced输出时把 FinishedWindow 通道容量从1增到4，writer在开始计时交付前先等待指定预热时间，让decoder/planner/GPU先填充后续窗口。12秒预热为实测安全值；5秒预热纯RealESR仍有163次miss、最大晚到5.64s，不采用。
- **稳定节拍实测（Liz seek120 720帧 T28 window188/first47；输出NUL）**：

| 配置 | 预缓冲 | 输出帧 | deadline miss | 最大late | 最大间隔 | p99间隔 | 交付跨度 | 启动延迟 | 总墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 纯RealESR | 12s | 720 | **0** | **0** | 43.379ms | 41.764ms | 29.988s | 12.066s | 42.309s |
| Anime4K tail | 12s | 720 | **0** | **0** | 43.319ms | 41.965ms | 29.988s | 12.166s | 42.422s |
| MoeSR tail | 12s | 720 | **0** | **0** | 42.342ms | 41.993ms | 29.988s | 12.155s | 42.396s |

  目标帧周期 `1001/24000=41.7083ms`，最大间隔高目标约1.6ms，p99高0.06–0.28ms；720帧全部按23.976fps节奏交付，交付跨度与理想 `719×1001/24000=29.9883s` 一致。两套混合仍为5帧shader、RealESR覆盖99.31%，之前188帧PSNR/VMAFx质量证据对应同一策略。这里验证的是**选定的30秒高运动窗在 Startup 之后**的稳定节拍；12秒启动预缓冲明显且未计入30s播放跨度，不声称整片/低启动延迟或50×速度新目标已完成。
- **新判据下仍未达到的硬项**：总体PSNR≥50/VMAF≥95点上的50×（当前native2 T35约32×）；优化后MoeSR/Anime4K相对自身优化前20×+且总体50/VMAF95；混合快于对应单着色器并用RealESR承担更多关键内容；真实素材未来参考正收益；P1/GPU工具剩余项。

## Round 6：对总体50/VMAF95质量点的门控与分块再优化（均未提速）

重新生成 AnimeJaNai native2 静窗188参考（墙钟124.278s，计时有波动；质量分母不变），尝试减少达到双判据所需的RealESR重算量：

| 配置 | 188f墙钟 | 总体PSNR | 算术平均（仅参考） | VMAFx V1均值/最低 | compute_frames / pixels | 结论 |
|---|---:|---:|---:|---:|---:|---|
| T35 block32（基准） | 7.255s | 51.1607 | 52.8330 | 95.4045 / 89.4373 | 39 / 9,559,040 | 已过双判据，当前最好质量点 |
| T32 自适应 edge+4 dark-2 | 9.622s | 51.4238 | 53.0520 | 95.8730 / 90.2824 | 41 / 9,673,728 | 质量过，但边缘更严导致像素/规划增量，慢于T35/T36 |
| T33 block16 | 7.918s | 50.9793 | 52.6843 | **94.9492** / 88.2926 | 40 / 8,912,128 | VMAF差0.051未过95；小块halo/派发开销抵消像素下降 |
| T34 block16 | 7.685s | 51.2463 | 52.9080 | 未测 | 41 / 8,976,128 | 短窗墙钟仍慢于T35 |
| T35 block64 | 8.554s | 50.7233 | 52.4871 | 未测 | 39 / 10,563,584 | 大块重算更多且慢，淘汰 |

- 自适应阈值参数已暴露为 `STSR_ADAPTIVE_EDGE`/`STSR_ADAPTIVE_DARK`（默认4/2）供复现；本轮证明在当前实现下它偏向“边缘更严→更多计算”，不能把总体质量提升自动转成速度。
- Pareto 增加这4个已测点，现 **21/21成对点**；T35/T36仍是最佳双判据点，约32×全60秒速度不变；50×仍未达到。着色器自身20×目标、混合加速与真实参考正收益仍未完成。
- 临时大P010再次清理；证据归档 `graphs/stsr-v2/v6/native2/`。

## Round 7：跨窗口因果复用，native2 T35 计算像素降31.5%、约32×→39×

- **实现**：新增 `--stsr-cross-window`。窗口解码器保留上一窗末帧的0..1023亮度，随下一 RawWindow 传入；规划器在内部把该帧前置到亮度/粗图数组，使新窗第一个因果帧可按正常分块运动规划复用上一窗输出，而不是每窗首帧整帧重算。Writer 的 `prev_final` 从每个 FinishedWindow 内部提升到整个写线程作用域，跨消息保留。跨窗口不改变其他窗口内索引；切割帧仍可按块判定全未匹配而重算。暂仅支持窗口化因果 STSR，与 cross-reference DAG/no-reuse互斥。
- **全60秒静窗速度**（native2 AnimeJaNai T35，window188/first47，NUL）：

| 指标 | 无跨窗口 | `--stsr-cross-window` | 变化 |
|---|---:|---:|---:|
| Wall | 28.175 s | **23.369 s** | **-4.806 s（约17.1%提速）** |
| processing | 27.516 s | **22.564 s** | -18.0% |
| compute_pixels | 52,600,832 | **36,032,512** | **-31.5%** |
| anchor_frames | 20 | **12** | -8整帧anchor |
| physical_work_fraction | 2.612% | **2.060%** | 约 -21% |
| 复用率 | 98.238% | **98.790%** | +0.552个百分点 |

  对 native2 全模型每帧参考速率换算，约 **39×**（此前约32×）；离50×仍差约11×，不能标50×完成。
- **质量复核（188帧，跨窗口边界47落在其中）**：总体PSNR **51.0130**（原51.1607，-0.148 dB）、算术平均52.3635、最低48.0926、0帧<40；VMAFx V1 均值 **95.2235**、谐波95.1384、最低89.4373、0帧<60（原VMAF均值95.4045，-0.181）。仍同时满足总体≥50与VMAF≥95。188f墙钟6.35s vs全帧参考120.423s≈**18.96×**（短窗启动占比大）。1440全窗未重做质量参考，只有188帧质量已验与全60秒速度。
- **Pareto**：增加跨窗口 T35 点，现 **22/22个成对点**。它成为 native2 质量通过点中更快的新前沿，但仍低于全窗 RealESR 速度端点；总体50/VMAF95点50×未达成。
- **仍未完成**：着色器自身优化前后20×及总体50/VMAF95、混合快于单着色器、真实未来参考正收益、剩余P1/GPU工具；跨窗口目前只验证native2 T35，其他模型/窗口与混合/pacing组合待验收。

## Round 8：着色器自身优化前后基线与跨窗口附加试验

- **同口径着色器基线**（Liz seek4424 120帧，depth10/scale2/FP16，D3D11，输出NUL，未叠加STSR复用）：

| 着色器/路径 | passes | 外部实际耗时 | 外部 fps | 稳态 fps | 相对未优化路径 |
|---|---:|---:|---:|---:|---:|
| MoeSR-50K 原始 `.hlsl` | 54 | 20.846 s | 5.757 | 5.81 | 1×基线 |
| MoeSR-50K `.hlsl.vsrhlsl` 包 | 54 | 16.548 s | 7.252 | 7.31 | **1.260×** |
| Anime4K A 原始 `.hlsl --plain` | 40 | 6.553 s | 18.312 | 18.72 | 1×基线 |
| Anime4K A 打包VSRHLSL | 37 | 5.517 s | 21.749 | 22.29 | **1.188×** |

  交叉引擎的 earlier Vulkan GLSL compact-stream MoeSR 稳态16.0fps，相对原始D3D11 HLSL 5.81fps为 **2.75×**。**没有一条相对自身优化前基线达到20×**；打包转换仅约1.19–1.26×，Vulkan路径约2.75×。单着色器整段独立输出的总体PSNR50/VMAFx95也尚未建立（此前混合里的VMAFx主要是RealESR覆盖99%的结果，不能算着色器自身质量）。证据 `shader_baseline/shader_baselines_120f.json`。
- 跨窗口 T35 附加测试 `STSR_NO_DC=1`：全60秒23.168s vs含DC23.369s，仅约0.2s且质量未验，不采纳。
- 当前最佳新判据点仍是 native2 AnimeJaNai T35 + cross-window：188f总体PSNR51.013、VMAF95.223，全60秒23.369s约39×；**50×、着色器20×自身改进、混合快于单着色器仍未完成**。

## Round 9：OpenProteus native2 更低阈值双判据通过，跨窗口约41.8×成为新最快质量点

生成 OpenProteus native2 全模型188帧参考（墙钟119.695s），同一 Liz 静窗阈值扫描：

| OpenProteus native2 配置 | 188f墙钟 | 总体PSNR | 算术平均（仅参考） | 最低/ <40帧 | VMAFx V1均值/谐波/最低 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| T28 | 9.494s | 48.252 | 50.483 | 43.786 / 0 | 未测 | 总体不够50 |
| T32 | 6.957s | 50.097 | 51.839 | 46.782 / 0 | 93.837 / 93.649 / 84.911 | VMAF<95 |
| **T34** | 7.124s | **50.7805** | 52.4351 | 47.7171 / 0 | **95.4600 / 95.3513 / 88.1825** | **双判据通过** |
| T35 | 8.023s | 50.9922 | 52.5873 | 48.3202 / 0 | 95.8387 / 95.7616 / 90.0402 | 通过但更慢 |
| **T34 + cross-window** | **6.688s** | **50.6278** | 51.9605 | 47.7171 / 0 | **95.2508 / 95.1324 / 88.1825** | **通过；新最快样本点** |

- 188帧均0帧<60 VMAF，模型 `vmaf_v1.0.16_1d5h_2160.json`。跨窗口使T34总体PSNR下降0.153dB、VMAF均值下降0.209，但仍双达线。
- 跨窗口T34全60秒 NUL：wall **21.920s**、processing21.610s、compute_frames303、compute_pixels**34,615,808**、physical**1.940%**、reuse**98.840%**、anchor12。按188帧参考每帧速率估算1440全帧参考约916.8s，速度约 **41.8×**；比 AnimeJaNai T35跨窗口23.369s更快。全1440未重生成OP参考，双判据质量实测仍限188帧样本。
- Pareto 增加 OpenProteus 5个新点，现 **27/27成对点**。当前新判据最佳：OpenProteus native2 T34 + cross-window，约41.8×；**距50×仍约8×**，着色器自身20×与混合提速、剩余P1仍未完成。

## Round 10：最快点瓶颈探测；混合相对单着色器提速但新质量判据未过

- **OpenProteus T34跨窗口降搜索开销**：`STSR_SEARCH_CEILING=34` 全60秒 wall22.326s/processing21.527s，对比基准21.92/21.61无收益（compute不变303帧）；规划不是关键路径，不采纳。当前最快双判据点仍OP T34 cross-window ≈41.8×。
- **混合新口径对比（720帧 seek120 T28，未pacing，NUL，窗口188/47）**：

| 路径 | 720帧实际耗时 | e2e fps | RealESR调度覆盖 | shader fallback |
|---|---:|---:|---:|---:|
| 纯RealESR | **20.652s** | 35.259 | 100% | 0 |
| RealESR + Anime4K tail | 21.715s | 33.706 | 99.31% | 5帧 |
| RealESR + MoeSR tail | 22.004s | 33.260 | 99.31% | 5帧 |
| 单Anime4K D3D11打包，估算720帧 | ≈32.3s | 22.29 | 0% | 720帧 |
| 单MoeSR D3D11打包，估算720帧 | ≈98.5s | 7.31 | 0% | 720帧 |
| 单MoeSR Vulkan GLSL，估算720帧 | ≈45.0s | 16.0 | 0% | 720帧 |

  混合确实比对应的单D3D11着色器快（Anime约32.3→21.7s，Moe约98.5→22.0s），且把99.31%帧交给RealESR复用；但比纯RealESR慢约1.1–1.4s，且该T28混合质量的总体PSNR约44.56、VMAF约88.4，离新目标50/95仍远。**“比单着色器快+高RealESR覆盖”已成立，但新质量判据与相对纯RealESR无损提速未成立。**
- 本轮无新代码实现/新Pareto点；归档 `hybrid/stsr_v6_r10_*720.json`、`hybrid/op_xwin_ce34.json`。仍需在总体50/VMAF95点把速度从41.8×推到50×，并解决着色器自身20×目标及剩余P1。

## Round 11：跨切镜逐块复用探测

当前最快点OpenProteus T34跨窗口的12个anchor主要来自切镜首帧。尝试新增实验开关 `STSR_CROSS_CUT_REUSE=1`：切镜首帧不再直接整帧重算，而是仍以正常阈值34逐块匹配；匹配不到时才重算。

- 全60秒 NUL：wall21.583s / processing21.280s，对比跨窗口基准21.920/21.610仅约0.34s（1.5%）变化；compute_pixels34,615,808→33,212,160（约−4.0%），复用率98.840→98.889%，anchor_frames仍12。多数切镜块达不到阈值仍趋近全帧重算。
- 本轮未对该实验做新PSNR/VMAFx验证，收益很小，**不采纳为生产默认**；最快已验双判据点仍 OpenProteus native2 T34 + `--stsr-cross-window`（188帧总体50.628/VMAF95.251，60秒21.920s，估算41.8×）。证据 `native2/native1440_op_t34_xwin_crosscut.json`。

## Round 12：跨切镜复用质量审计失败；最终未达成项

- 补做 `STSR_CROSS_CUT_REUSE=1` 的188帧质量：对OpenProteus全帧参考，总体PSNR **43.3349**（正常跨窗口50.6278）、算术平均44.5523、最低41.7157、Y48.3847、**色度仅39.5787**；VMAFx V1均值 **91.2303**、谐波91.2090、最低88.1825。跨切镜块复用导致显著色度串镜/质量崩塌，违背双判据，**明确拒绝**，仅保留实验环境开关且不作为生产默认。证据 `native2/native188_op_t34_xwin_crosscut_{psnr,vmafx}.json`。
- **最终验收审计**：
  - 新质量判据有实测通过点：OpenProteus native2 T34 + `--stsr-cross-window`，188帧总体PSNR50.6278、VMAF95.2508、0帧<60；全1440仅验速度，未生成全参考。
  - 总体50/VMAF95区间速度：最佳约 **41.8×**（全60秒21.920s），**未达到50×**。
  - 着色器自身优化前→后：Moe D3D11打包1.26×、Anime D3D11打包1.19×、Vulkan Moe相对raw D3D11 2.75×，**均未达到20×**；独立着色器总体PSNR50/VMAF95未验。
  - 混合：720帧T28下Anime/Moe tail混合比单D3D11着色器快且RealESR覆盖99.31%，但慢于纯RealESR且T28混合总体44.56/VMAF88.4，**未达到新50/95双判据**。
  - 逐帧节奏：12秒预缓冲下纯RealESR/Anime tail/Moe tail 720帧均0 miss、最大间隔42.3–43.4ms、跨度29.988s；启动延迟约12.1s，未做整片，不能宣称低延迟整片稳定。
  - Pareto 27成形点，默认总体PSNR；native2/打开跨窗口/单候选/拒绝证据均保留。P1亚像素、多参考遮挡、色度边缘SSIM门控、解码MV初值、DP锚点、全模型探针、GPU SSIM未实施；仅GPU PSNR、GPU warp、native2加速尾部与跨窗口复用完成。
- **结论**：本轮目标仍未全部达成，不标记complete。项目/证据可复现，后续应聚焦（1）把已验OP T34跨窗口从41.8×推到50×且补1440全参考质量；（2）真正的着色器自身优化与独立质量验收；（3）新质量点下的混合策略；（4）P1 GPU工具。

## Round 13：纯着色器 STSR 分区重算（`--stsr-shader`）；MoeSR 渲染阶段 26×，墙钟 20× 仍未达到

**问题定位**：此前着色器没有任何跨帧复用——`hlsl::Renderer` 每次调用把整帧重新送过 37/54 个 pass（`allocate()` 只在单次调用内复用同尺寸中间纹理）；STSR 的分块复用只在 RealESR 的 Vulkan patch 引擎里，hybrid 只是把少数整帧交给着色器。输出写 NUL 时 1440 帧仍需约 16.6 s、其中着色器本身 7–14 s，**不是内存/磁盘瓶颈**，而是算法上缺了着色器自己的分区重算与中间结果保留。

**实现**（`src/hlsl.rs`、`src/stsr.rs`、`src/lib.rs`、`src/video.rs`）：

- 新增 `--stsr-shader <HLSL/VSRHLSL>`：窗口化因果 STSR，不加载 RealESR 权重；规划、跨窗口和 tile/DC/affine 拼装完全沿用。
- `hlsl::Renderer` 的中间表面跨帧保留。对每个规划出的 `FramePlan.rects`，在最终平面结果上放入 Y/U/V 三个脏矩形并**反向传播**：每个 pass 按采样半径（整数 Load ±1、bilinear 偏移 +1/+2、2× 上采样中心采样、`TO_RGB`/`TO_YUV` 平面辅助 pass）扩张出所需输入区域；执行时用全画布 viewport + scissor 只重画这些区域，`SV_Position`/uv 保持全局坐标，未覆盖区域沿用上一帧 texel。`tile_safe=false`（未知缩放比例）时退回整帧。
- P010 回读只 `CopySubresourceRegion` 需要的 Y/U/V 行到分区 staging，再分批 Map；纯着色器帧的 tile 拼装按输出去重行带并行（`apply_tiles_p010`）。
- 实测中修掉两个真实缺陷：① D3D11 一次 Draw 只应用第一个 scissor 矩形，曾把“16 scissor 批处理”变成漏画色度平面/后续块（188 帧 PSNR 塌到 ~31 dB），已回退为每矩形一次 Draw 并验证整帧输出与早期参考 120 dB 逐位一致；② 跨 Y/U/V 平面合并矩形会让 `TO_PLANAR` 传播丢块，已禁止对平面输出 pass 做跨平面合并。另有 3 个单测覆盖 reach/平面映射/合并阈值。

**本机素材与口径**：本机 GPU 实为 AMD Radeon 780M（非文档中的 4070 Laptop）；Liz `seek 4424`，1920×1080→3840×2160 P010 10-bit，`--stsr-decode software`，速度写 NUL。着色器自身基线（120 帧，含解码/启动）在本机重测：MoeSR raw `.hlsl` 17.593 s（6.82 fps）、打包 16.372 s（7.33 fps）；Anime4K raw `--plain` 6.398 s（18.76 fps）、打包 5.630 s（21.32 fps）。见 `shader_baseline_780m_120f.json`。

**双判据（188 帧 seek 4424 单窗；参考=同引擎 `--stsr-no-reuse` 整帧输出，1920×1080 FP16 着色器、10-bit P010）**：

| 着色器 | 阈值 | compute 帧 | 总体 PSNR | 逐帧均值/最低 | VMAFx V1 均值/谐波/最低 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| Anime4K Mode A（37-pass 打包） | 35 | 38 | **52.265 dB** | 53.994 / 48.473 | **95.484 / 95.360 / 88.85** | 双判据通过，0 帧<40 dB、0 帧<60 |
| MoeSR-50K（54-pass 打包） | 35 | 38 | **51.377 dB** | 52.801 / 48.266 | **95.704 / 95.611 / 89.72** | 双判据通过，0 帧<40 dB、0 帧<60 |
| Anime4K | 32 | 37 | 50.301 dB | 52.282 / 46.382 | 92.856 / 92.585 / 83.50 | PSNR 过线但 VMAF<95，拒绝 |
| MoeSR | 32 | 37 | 50.202 dB | 51.827 / 46.744 | 93.426 / 93.205 / 84.46 | PSNR 过线但 VMAF<95，拒绝 |

阈值 30/28/26 的总体 PSNR 已低于 50 dB，未做 VMAF。以上均为 188 帧样本质量；1440 帧只测速，未生成全片参考。

**1440 帧（`--stsr-stream-window 188 --stsr-first-window 47 --stsr-threshold 35 --stsr-refresh-psnr 0 --stsr-cross-window`，compute_frames=321，rects=1245，physical_work=2.060%）**：

| 指标 | Anime4K | MoeSR |
|---|---:|---:|
| 进程墙钟 / 后端 e2e | 18.442 / 18.266 s | 19.438 / 19.295 s |
| 着色器渲染（upload+传播+画+回读） | 4.639 s | 8.056 s |
| 其中回读等待（含 GPU 执行） | 3.653 s | 6.995 s |
| 同引擎全帧渲染等效（188 帧实测×1440/188） | 80.364 s | 211.03 s |
| **着色器渲染阶段加速** | **17.32×** | **26.20×** |
| GPU 单阶段加速（回读等待比值） | 19.47× | 28.72× |
| 解码线程 / 规划总计 / 拼帧副本 / 写出 | 13.198 / 5.010 / 6.451 / 0.892 s | 14.091 / 5.127 / 7.635 / 0.961 s |
| **墙钟 vs 原始基线 / 打包基线** | **4.16× / 3.66×** | **10.86× / 10.11×** |

- **达到的 20×**：MoeSR 的着色器渲染阶段（26.2×）超过 20×；Anime4K 渲染阶段 17.3×（仅 GPU 等待 19.5×），未到 20×。
- **未达到的 20×**：两者墙钟 20× 均未达到。20× 墙钟预算对 MoeSR raw 为 10.56 s、Anime4K raw 为 3.84 s，而现有 zscale→444p16le 解码链 1440 帧单独就要 13.2–14.1 s，仅此一项已越过预算；再叠加 tile 拼帧 6.5–7.6 s 与规划 ~5 s。
- **失败/不采纳的实验**：脏矩形成对合并（limit=4–16% pass 面积）使栅格像素增 9–31%，本 iGPU 上无收益；`STSR_DECODE_WORKERS=2..4`（每进程 `-filter_threads 2`）单测吞吐约 1.6×，但整管线 CPU 争用使规划/上传膨胀，墙钟退化到 21.8–33 s，默认保持 1（代码与开关保留）；`STSR_ASSEMBLY_THREADS=4` 与默认 8 无显著差异。
- **仍未完成**：墙钟 20×；Anime4K 渲染阶段 20×；1440 帧全片质量参考；更好的输入路径（原生 420 解码以省掉 zscale，需解决与既有 444p16le 参考的一致性）；`--stsr-shader` 下的实时/节奏与混合验证。证据与摘要：`graphs/stsr-v2/v6/shader_reuse/README.md` 及 `measurements.json → shader_reuse_round13`。

## Round 14：原生 420 解码 + 着色器侧 420→444 转换（`STSR_NATIVE420=1`）；墙钟降到 13.4/15.0 s

- **改动**：纯着色器模式可选环境开关 `STSR_NATIVE420=1`。FFmpeg 不再做 zscale 420→444 与 10→16 位扩展，直接输出 `yuv420p10le`（规划 luma 直接取 10-bit Y）；只对 `rects` 非空的 compute 帧按需转换：Y=`code<<6`（与 zscale 逐位一致，120 dB），U/V 为可分离双线性，采样位置 **x = k/2、y = (y−0.5)/2**，8 线程按输出行带并行（`yuv420p10_to_444p16`）。该相位下输入色度相对 zscale 参考为 **U 69.9 dB / V 70.7 dB**（此前的 x=(k−0.5)/2 只有 62.9/65.3 dB，导致 VMAF 降到 94.5/94.9 而拒绝）。
- **质量（188 帧，对 zscale 输入路径生成的整帧参考）**：native420 的 **PSNR 与 VMAFx 数值与 zscale 路径完全相同**——Anime4K 总体 **52.265 dB**、VMAFx 95.484/95.360/88.85；MoeSR 总体 **51.377 dB**、VMAFx 95.704/95.611/89.72，0 帧<40 dB、0 帧<60。双判据保持通过。另将 MoeSR 的 `L*_*` 层 pass 按整数 Load 处理（非 bilinear，reach 由右侧 +2 收到 +1），188 帧 PSNR 不变（51.377 dB）。
- **1440 帧速度（T35 + cross-window，NUL，STSR_NATIVE420=1）**：

| 指标 | Anime4K | MoeSR |
|---|---:|---:|
| 进程墙钟 / 后端 e2e | **13.417 / 13.283 s**（原 18.44/18.27） | **14.973 / 14.838 s**（原 19.44/19.30） |
| 解码线程 | **6.309 s**（原 13.20） | **7.139 s**（原 14.09） |
| 规划总计 | 6.396 s | 7.236 s |
| 着色器总（含 420→444 转换+帧缓冲分配） | 7.250 s（内部 5.059 + 转换/分配 2.191） | 10.972 s（内部 8.956 + 转换/分配 2.016） |
| 其中 GPU 回读等待 | 3.722 s | 7.633 s |
| 拼帧副本 / 写出 | 7.858 / 1.019 s | 8.678 / 1.121 s |
| 栅格像素 / draw 数 | 3,487,640,525 / 24,357 | 4,350,404,918 / 33,787 |
| 墙钟加速 vs raw / 打包基线 | **5.72× / 5.04×** | **14.10× / 13.12×** |

- **结论**：解码不再是首要瓶颈（6.3–7.1 s）；墙钟 20× 仍差约 4.4 s（MoeSR raw 预算 10.56 s）与约 9.6 s（Anime4K raw 预算 3.84 s）。当前主线程 `shader_total`（GPU 等待 7.6 s + 转换/分配 2.0 s）与拼帧 8.7 s 成为关键路径，且三者与规划/解码互相争用 CPU。渲染阶段 20× 指标仍以 Round 13 的 zscale 路径为准（native420 的 `shader_total` 含转换，所以该口径下只有 80.364/7.250=11.1× / 211.03/10.972=19.2×；GPU 内部等待为 19.1× / 26.3×）。开关保持 opt-in（默认关闭），因为其依赖 bt709、4:2:0、10-bit SDR 源与本机验证过的相位。
- **证据**：`graphs/stsr-v2/v6/shader_reuse/run_{anime,moe}_t35_n420_xwin1440.json`、`run_{anime,moe}_t35_n420_188.json`、`psnr_{anime,moe}_t35_n420_188.json`、`vmafx_{anime,moe}_t35_n420_188.json`；`measurements.json → shader_reuse_round14_native420`。

## Round 15：420→444 转换移到 GPU（D3D11 像素着色器）；libplacebo 滤镜链实测更慢而弃用

- **libplacebo 路径实测**（按建议先测 FFmpeg `hwupload,libplacebo=format=yuv444p16le,hwdownload`）：单帧保真相对 zscale 为 Y 99.2 dB、U 61.7 dB、V 64.6 dB；600 帧吞吐 **73.4 fps（8.17 s）**，慢于 zscale 的 **113.2 fps（5.30 s）**，且色度相位与之前被拒的 62.9/65.3 dB 变体类似（会把 VMAF 拉到 94.5/94.9），因此不把 libplacebo 滤镜链接入解码。
- **实际落地**：转换放进 `hlsl::Renderer` 的 GPU 管线。新增 `TO_444_420` 像素着色器（`ps_5_0`）：读取上传的 Y（w×h）与 UV（w/2×h，U 行后 V 行）`R16_UINT` 纹理，按已对 zscale 对齐的相位（x/2、(y−0.5)/2）在 GPU 上写入 4:4:4 16 位源纹理三平面；`upload_420` 只传 6.2 MB 420p10（原 12.4 MB 444p16），`render_420_p010_rects` = 上传 → GPU 转换 → 区域重画 → 局部 P010 回读。CPU `convert_420_to_444_band` 删除，主线程不再做逐帧转换。
- **保真**：188 帧 T35 最终指标与 zscale 参考**完全一致**——Anime4K 52.265 dB / VMAFx 95.484/95.360/88.85；MoeSR 51.377 dB / VMAFx 95.704/95.611/89.72；0 帧<40 dB、0 帧<60。legacy zscale 路径 16 帧冒烟 rc=0。
- **1440 帧（`STSR_NATIVE420=1 STSR_PLAN_WORKERS=8 STSR_PIPE_DEPTH=2`，T35 + cross-window，NUL）**：

| 指标 | Anime4K | MoeSR |
|---|---:|---:|
| 进程墙钟（重复） | 13.324 s | 15.272 / 14.580 / 14.603 s（中位 14.603） |
| 后端 e2e | 13.204 s | 14.483–15.170 s |
| 着色器总（含 GPU 转换/分配） | **4.707 s**（内部 4.519 + 0.188） | **8.81–9.01 s**（内部 8.80 + 0.21） |
| 其中 GPU 回读等待 / 提取 | 3.637 / 0.833 s | 7.57–7.67 / 0.92–0.99 s |
| 解码 / 规划 / 拼帧 / 写出 | 6.396 / 6.530 / 7.540 / 0.984 s | 7.19–7.27 / 8.17–8.29 / 8.63–8.93 / 1.15–1.19 s |
| **着色器渲染阶段加速**（对 80.364 / 211.03 s 全帧等效） | **17.07×** | **23.4–24.0×** |
| GPU 单阶段加速（回读等待比） | 19.55× | 26.2–26.5× |
| **墙钟加速 vs raw / 打包基线** | **5.76× / 5.07×** | **14.46× / 13.45×**（中位口径） |

- **新增可调项与观察**：`STSR_PLAN_WORKERS`（规划并行度上限）、`STSR_PIPE_DEPTH`（raw/plan/out 通通深度 1–4，默认 1）、`STSR_MERGE_GAP`（邻近矩形合并，默认 0；gap=4/8 使 draw 数 −10% 但栅格 +5.7%、GPU 等待变差，不采纳）、`STSR_TRACE_TIMELINE`（trace 显示：主线程等规划约 1.7 s、末尾 writer 尾延迟约 1.3 s、writer 忙碌跨度约 11 s，各阶段互相争用）。
- **仍未达到**：墙钟 20×。MoeSR 需 ≤10.56 s（现约 14.6 s，差 ~4 s）；Anime4K 需 ≤3.84 s（现 13.3 s）。剩余瓶颈为 GPU 回读等待（小 scissor 绘制单位像素效率低于整帧，7.6 s / 3.6 s）、tile 拼帧（8.6 s / 7.5 s）、规划（8.2 s / 6.5 s）与解码（7.2 s / 6.4 s）之间的 CPU/GPU 争用；MoeSR 渲染阶段 20× 已达成（23–24×），Anime4K 渲染阶段 17.1× 未达。
- **证据**：`run_{anime,moe}_t35_gpu420_188.json`、`psnr_{anime,moe}_t35_gpu420_188.json`、`vmafx_{anime,moe}_t35_gpu420_188.json`、`run_{anime,moe}_t35_gpu420_xwin1440*.json`；`measurements.json → shader_reuse_round15_gpu420`。

## Round 16：时间线定位与拼帧成本剖析；copy-run 合并字节一致但无净收益

- **时间线（`STSR_TRACE_TIMELINE=1`，MoeSR native420+GPU 转换，p8/d2，一次 15.41 s 墙钟）**：主线程等规划窗口累计 1.62 s（win47 等 0.83、win235 等 0.24、win611 等 0.54）；两次 `out_tx.send` 被 writer 反压阻塞 0.39+0.24 s；主线程活跃 8.92 s（=shader_total）；末尾 writer_done 后仍有约 0.8 s 收尾/join 开销。writer 忙 9.4 s、空闲约 3.2 s 等主线程；规划总计 8.04 s 仍略慢于解码 7.13 s，是早期主线程等待的来源。
- **拼帧剖析（仅计时，输出有意不完整）**：`STSR_SKIP_DC=1` 时 assemble 8.70 s（对照 8.5–8.7 s）→ DC/gain 几乎不耗时；`STSR_SKIP_COPY=1` 时 assemble 降至 0.55 s → 成本几乎全在 tile 像素拷贝。16 线程与 8 线程无差别（8.76 s）。
- **copy-run 合并**：`merge_tile_copies` 把同 (y0,y1,dx,dy) 且水平相邻的 tile 合并成宽行拷贝（`STSR_TILE_NO_MERGE=1` 可关）。48 帧 T35 native420 输出与未合并路径 **SHA-256 完全一致**；但 1440 帧 MoeSR assemble 8.69 s、墙钟 14.75 s，与未合并无可测差异（本素材逐块运动矢量/DC 不一致，合并后行拷贝数下降有限，成本主要是内存带宽与线程开销）。
- **其余参数试验**：`STSR_PIPE_DEPTH` 2/3、`STSR_PLAN_WORKERS` 6/8/10 均在 14.2–15.3 s 波动内，无稳定突破；GPU 转换后 MoeSR 墙钟重复中位约 **14.6–14.8 s**，Anime4K 13.3 s。**目标（墙钟 20×：MoeSR ≤10.56 s、Anime4K ≤3.84 s）仍未达成**；下一轮若继续，需要动 GPU 小 scissor 绘制效率（7.6/3.6 s）或 tile 拷贝带宽（8.6/7.5 s）这类结构性瓶颈，而非调度微调。

## Round 17：HLSL / VSRHLSL / GLSL 变体与 Vulkan、D3D11 路径对照

**整帧独立基线（120 帧 seek 4424，1080p→4K，depth 10，stdout NUL，墙钟含解码；780M）**：

| 变体 | 实际后端 | 墙钟 (s) | fps |
|---|---|---:|---:|
| `anime4k-mode-a.glsl --plain` | FFmpeg libplacebo 自定义着色器（Vulkan） | 15.163 | 7.91 |
| `anime4k-mode-a.glsl`（默认） | 自动落到 D3D11 `anime4k-mode-a.glsl.vsrhlsl`（37 pass） | 5.612 | 21.38 |
| `anime4k-mode-a.hlsl`（raw） | D3D11（40 pass） | 6.398 | 18.76 |
| `anime4k-mode-a.glsl.vsrhlsl` | D3D11（37 pass） | 5.630 | 21.32 |
| `moesr-50k.glsl --plain` | Vulkan compute（stderr：rows=0 FP16/32 layers=7） | 18.482 | 6.49 |
| `moesr-50k.glsl`（默认） | Vulkan streaming KHR matrix FP16/32（compact stream） | 7.606 | 15.78 |
| `moesr-50k.hlsl`（raw） | D3D11（54 pass） | 17.593 | 6.82 |
| `moesr-50k.hlsl.vsrhlsl` | D3D11（54 pass） | 16.372 | 7.33 |

- Vulkan+GLSL 的 `--plain`（libplacebo）路径明显慢于 D3D11；MoeSR 的默认 `.glsl` 走既有 Vulkan compact stream，整帧 15.78 fps 是单帧 MoeSR 最快路径，但现有 STSR 分块复用只接在 D3D11 `hlsl::Renderer`（HLSL/VSRHLSL）上，通用 GLSL 分块引擎未实现。
- **D3D11+GLSL**：仓库没有 GLSL→D3D11 编译器；`anime4k-mode-a.glsl` 默认会被 `vsp::fused` 路由到 `.glsl.vsrhlsl` 包在 D3D11 执行；D3D11 的 GLSL 等价物是其 HLSL 孪生文件（`anime4k-mode-a.hlsl`）。
- **Vulkan+HLSL**：本机没有 `dxc.exe` / `glslangValidator` / `glslc`，仓库 Vulkan 仅消费自带 kernel（GLSL）与 Compact 权重，libplacebo 只接受 GLSL hook，未测（记为未验证，不虚构）。

**STSR 分块复用路径（1440 帧，T35 + cross-window，`STSR_NATIVE420=1 STSR_PLAN_WORKERS=8 STSR_PIPE_DEPTH=2`，NUL）**：

| 着色器变体 | 墙钟 (s，两次) | shader_total (s) | GPU 回读等待 (s) | 栅格像素 | 备注 |
|---|---:|---:|---:|---:|---|
| Anime4K `.glsl.vsrhlsl`（37 pass） | 12.232 / 13.324 | 4.537 / 4.707 | 3.452 / 3.637 | 3.644e9 | 分块路径最快 |
| Anime4K `.hlsl` raw（40 pass） | 12.542 / 12.810 | 4.833 / 5.099 | 3.713 / 3.975 | 3.884e9 | 多 3 个 pass，栅格 +6.6% |
| MoeSR `.hlsl.vsrhlsl`（54 pass） | 14.417 / 14.603 | 8.828 / 8.813 | 7.673 / 7.592 | 4.597e9 | |
| MoeSR `.hlsl` raw（54 pass） | 14.360 / 14.430 | 9.008 / 9.123 | 7.821 / 7.954 | 4.597e9 | 同栅格，渲染慢 2–3% |

**raw HLSL 质量复核（188 帧 T35 native420+GPU 转换，各自 `--stsr-no-reuse` 整帧参考）**：Anime4K raw 总体 **52.267 dB**、VMAFx 95.482/95.358/88.84；MoeSR raw 总体 **51.378 dB**、VMAFx 95.704/95.612/89.72；均 0 帧<40 dB、0 帧<60，双判据通过。结论：raw HLSL 可用但不更快，打包 VSRHLSL 仍是 D3D11 分块路径的首选；墙钟 20× 仍未达成。

## Round 18：块 64 + 阈值重调、规划 PSNR 并行、写端缓冲回收、P010 提取并行、小块窗口；MoeSR 墙钟 18.8×

- **块大小与阈值重调（188 帧双判据）**：块 128 即使升阈值也偏慢/勉强（T35 总体 49.86–49.98 失败；T36 Anime VMAF 94.06 失败；T40 通过但 1440 墙钟 12.29/15.00 s，不如块 64）。**采纳块 64**：Anime4K 用 **T36**（总体 **52.237 dB**、VMAFx **95.743/95.603/85.59**，0 帧<40、<60）；MoeSR 用 **T35**（总体 **50.923 dB**、VMAFx **95.209/95.076/85.75**，0 帧<40、<60）。块 64 T35 的 Anime VMAF 94.81 失败，故两模型阈值不同。
- **规划并行**：`adjacent_luma_psnr` 把每镜头相邻帧 luma PSNR 的串行像素循环按帧对并行（`STSR_PLAN_WORKERS` 上限），planner_total 从约 8.1 s 降到 6.6–7.8 s，首个计划延迟由 0.74 s 降到约 0.52 s；`STSR_PLAN_WORKERS=8` 保持。
- **写端 25 MB 帧缓冲回收**：纯 tile 复用的整帧每个像素都会被 tile 覆盖，循环使用两帧前的缓冲，不再每帧 `vec![0u8; 25MB]`。MoeSR assemble 由约 8.6 s 降到 6.2–6.6 s，Anime4K 由约 7.3 s 降到 4.7–5.2 s；188 帧 MoeSR T35 输出 PSNR 与改前逐位同值（51.37672874310488 / 52.80061276453411 / 48.26620820009041）。
- **P010 提取并行 + 化简**：回读提取按矩形分给最多 4 个线程（矩形互不相交），并去掉 GPU 已保证的 10-bit 重复 clamp；extract 约 0.99 s→0.78–0.85 s，188 帧 PSNR 同值。`--stsr-first-window 16` 与更小窗口（Anime 64、Moe 24 或 16）减少等计划/尾部；`STSR_DECODE_WORKERS=2`（native420 也已支持 `start_420_at`）未更快（Moe 12.97→13.28 s），默认仍为 1。
- **最终 1440 帧（native420+GPU 转换、块 64、p8、depth2、first-window 16、T35 cross-window、NUL）**：

| | Anime4K（T36，窗 64） | MoeSR（T35，窗 24 / 16） |
|---|---:|---:|
| 墙钟（重复） | **9.720 / 10.048 s** | **11.219 / 11.222 s** |
| 后端 e2e | 9.617 / 9.951 s | 11.119 / 11.124 s |
| shader_total（GPU 等待 + 提取） | 4.028 / 4.266 s（3.169 / 0.669） | 7.952 / 7.797 s（6.878 / 0.825） |
| 解码 / 规划 / 拼帧 / 写出 | 6.53 / 5.58 / 4.79 / 1.02 s | 7.74 / 7.71 / 6.43 / 1.27 s |
| 栅格像素 / compute 帧 | 3.632e9 / 271 | 4.205e9 / 259 |
| **墙钟加速 vs raw / 打包基线** | **7.90× / 6.95×**（较好一次） | **18.82× / 17.51×** |
| **着色器渲染阶段加速** | **19.95×**（另一次 18.84×） | **26.5–27.1×** |
| GPU 单阶段加速 | 22.4× / 21.8× | 29.2× / 29.7× |

- **仍未达成**：墙钟 20×。MoeSR 差约 0.66 s（11.22 s vs 预算 10.56 s）；Anime4K 差约 5.9 s（9.72 s vs 3.84 s）；其渲染阶段已到 19–20× 边缘。当前 MoeSR 时间线（窗 32 trace）：启动 0.52 s、主线程活跃 9.13 s（其中 GPU 等待约 6.9–7.4 s）、等计划 1.68 s、尾延迟 0.06 s；继续压缩需要砍 GPU 小区域重画的 7 s 或解码 7.5 s。


## Round 19：双 D3D11 渲染器流水（copy 与 Map/extract 分离 + Flush）；渲染阶段 Anime4K 24.9×、MoeSR 29×

- **放弃项**：块 80/96（T35/T36）对 MoeSR 的 PSNR 50.1–50.6 dB 过线但 VMAFx 只有 93.56–94.45，拒绝；`--stsr-decode d3d11va/auto` 配 native420 使解码线程 9.0–9.2 s（比 software 7.5 慢），墙钟 12.3–12.6 s，拒绝；P010 提取的 u64 四像素移位拷贝输出逐位一致但 extract 时长基本不变（约 0.83 s）。
- **实现**：`hlsl::Renderer` 把回读拆成非阻塞 `copy_p010_rows`（CopySubresourceRegion 到 readback staging 后 `Flush` 提交到 GPU）与延后的 `extract_p010_rows`（Map + 4 线程提取）。native420 纯着色器模式创建两个独立 D3D11 设备/渲染器（乒乓）：在渲染器 A 上排队第 k 帧的 upload→GPU 转换→区域重画→copy 并 Flush，同时从渲染器 B Map/提取第 k-1 帧的 P010；Map 等待与 CPU 提取都被对侧 GPU 工作掩盖。188 帧复核输出 PSNR 与单渲染器逐位同值（51.37672874310488 / 52.80061276453411 / 48.26620820009041）。
- **1440 帧（native420+GPU 转换、块 64、p8/depth2、first-window16、T35 cross-window、NUL）**：

| | Anime4K（T36，窗 64） | MoeSR（T35，窗 16 / 24） |
|---|---:|---:|
| 双缓冲墙钟（e2e） | **9.879 s（9.671）** | **11.382 s（11.186）/ 11.420 s（11.221）** |
| shader_total（单渲染器对照） | **3.232 s**（4.028–4.266） | **7.296 / 7.203 s**（7.797–7.952） |
| 其中 Map 等待 / 提取 | 1.302 / 0.768 s | 4.930 / 0.979 s（窗 16） |
| 解码 / 规划 / 拼帧 / 写出 | 6.41 / 5.39 / 4.68 / 1.01 s | 7.51–7.67 / 7.51–7.68 / 6.35 / 1.27–1.32 s |
| **着色器渲染阶段加速** | **24.87×** | **28.9–29.3×** |
| 墙钟加速 vs raw / 打包 | 7.77× / 6.84× | 18.55× / 17.26×（e2e 口径约 18.9×） |

- **结论**：渲染阶段两者都稳定超过 20×（Anime4K 24.9×、MoeSR 约 29×），但墙钟 20× 仍未达成：MoeSR 约 11.38 s（预算 10.56 s，差约 0.8 s），Anime4K 约 9.88 s（预算 3.84 s）。四个流水阶段都落在 6.3–7.7 s：软件 420p10 解码 7.5 s、规划 7.5 s、拼帧 6.4 s+写出 1.3 s、主线程 shader 7.2 s。


## Round 20：去掉规划整窗 luma 拷贝、native420 去滤镜、拼帧 4 线程；MoeSR 墙钟 19.0×（11.10 s）

- **规划去整窗拷贝**：cross-window 时旧实现每个窗口分配并拷贝 `(frames+1)×pixels` u16（w16 下 17×2.07M×2B ≈ 70 MB/窗 × 90 窗 ≈ 6.3 GB 拷贝）。改为仅窗口首帧 `t==0` 时临时拼 2 帧缓冲（8 MB），其余帧直接引用本窗 luma/coarse 数组。规划总时长：MoeSR 7.5–7.7 → **5.75–6.02 s**，Anime4K 5.4–5.7 → **3.99–4.25 s**。交叉窗口 40 帧输出相对 `--stsr-no-reuse` 参考的总体 PSNR 48.95190689511499 与改前一致（计划与输出未变）。
- **native420 解码去 `-vf`**：源流本就是 yuv420p10le，去掉 setparams/format 滤镜链；40 帧输出 PSNR 同值。decode 仍约 7.4 s（瓶颈是 HEVC 软解本身），helper 不再每帧过一次滤镜图。
- **拼帧线程**：`STSR_ASSEMBLY_THREADS=4` 略优于默认 8（带宽受限下 spawn 开销更小，wall 11.38→11.10 s 量级）；6 与 4 接近。`STSR_PIPE_DEPTH` 3/4 与 2 相当（11.15–11.16 s），保留 2。
- **最终 1440 帧（native420+GPU 转换、块 64、p8/depth2、first-window16、T35 cross-window、NUL、双渲染器、at4）**：

| | Anime4K（T36，窗 64） | MoeSR（T35，窗 16） |
|---|---:|---:|
| 墙钟（两次） | **9.493 / 9.826 s** | **11.099 / 11.237 s** |
| 后端 e2e | 9.319 / 9.651 s | 10.930 / 11.043 s |
| shader_total | 3.169 / 3.171 s | 7.156 / 7.333 s |
| 解码 / 规划 / 拼帧 / 写出 | 6.29–6.51 / 3.99–4.25 / 4.86–5.12 / 1.02–1.11 s | 7.37–7.51 / 5.75–6.02 / 6.25–6.44 / 1.24–1.28 s |
| **墙钟加速 vs raw / 打包** | **8.09× / 7.12×**（最好一次） | **19.02× / 17.70×**（最好一次；e2e 19.32×） |
| **着色器渲染阶段加速** | **25.36×** | **29.49×** |

- **仍未达成墙钟 20×**：MoeSR 差约 0.54 s（11.10 s vs 预算 10.556 s，19.0×）；Anime4K 差约 5.65 s（9.49 s vs 3.84 s）。软件 HEVC 420p10 解码 7.4 s、主线程 shader 7.16 s、拼帧+写出 7.5 s 三者几乎相等且互相争用，墙钟下限被它们共同抬高。双判据不变：Anime4K 块 64 T36 总体 52.237 dB / VMAF 95.743；MoeSR 块 64 T35 总体 50.923 dB / VMAF 95.209（均为 188 帧样本）。


## Round 21：持久拼帧线程池实验被否定；默认拼帧线程定为 4，MoeSR 墙钟维持 11.10–11.14 s（19.0–19.3×）

- **实验**：把写端每帧 `thread::scope` 改为常驻 4 线程 `AsmPool`（sync_channel 派活 + ack）。拼帧副本本身从 6.4 s 降到 **4.5 s**（Anime4K 4.9→3.3 s），但解码线程从 7.4 s 升到 7.73 s、墙钟反而变成 **11.57–11.61 s**（三次一致），Anime4K 9.89 s。已回退该实现，不保留。
- **对照**：回退后同机同配置重测 MoeSR 墙钟 **11.123 / 11.144 s**（e2e 10.954 / 10.976 s），拼帧 6.45 s；`STSR_PLAN_WORKERS` 6/8、`STSR_ASSEMBLY_THREADS` 2/3/4/6、`STSR_PIPE_DEPTH` 2/3/4 都在 11.10–11.20 s 范围内，无进一步突破。默认拼帧线程数改为 4（略优于 8）。
- **状态**：MoeSR 最好墙钟 11.10 s（19.02× raw / 17.70× 打包；e2e 19.32×），距 20× 预算 10.556 s 差约 0.54 s；Anime4K 最好 9.49 s（8.09× raw）。双判据、188 帧证据、构建与单测保持上一轮状态。

## Round 22：解码帧缓冲与输出帧缓冲循环复用；MoeSR 墙钟 10.65–10.82 s、e2e 最好 20.20×，188 帧双判据同值

- **解码帧缓冲复用**：新增 Decoder::read_yuv_owned_with(buf) 与回传通道 rame_tx/frame_rx。窗口帧（头进入 raw，经 planner/main 使用后）由主线程送回解码线程复用，不再每帧 6.2 MB（native420）mmap/munmap 往返 1440 次。解码线程 7.4 → **6.86–7.02 s**；主线程每窗释放 16 个缓冲的开销消失；40 帧 cross-window 输出 PSNR 48.95190689773527 与改前（48.95190689511499，仅浮点求和次序差）一致。
- **输出帧缓冲复用**：计算帧的 25 MB P010 缓冲写完后经 outbuf_tx/outbuf_rx 送回主线程双渲染器流水线复用（tile-only 帧仍用 prev/spare 交换）。主线程不再每计算帧 calloc/munmap 25 MB。40 帧输出与参考一致；**最终构建 188 帧块 64 T35 对 zscale 整帧参考：总体 50.9231 dB、逐帧均值 52.4594、最低 47.3777、0 帧<40 dB；VMAFx V1 均值 95.2089 / 谐波 95.0761 / 最低 85.75 / 0 帧<60**，与改前完全相同。
- **新增 STSR_OUT_DEPTH**（out 通道独立深度，默认等于 pipe_depth）：STSR_OUT_DEPTH=4 配窗 24 最好。
- **1440 帧（最终构建，native420+GPU 转换、块 64、p8/depth2、fw16、T35 cross-window、NUL、双渲染器、at4）**：
  - **MoeSR T35**：墙钟 **10.654 / 10.78–10.82 s**（窗 24 od4 最好 10.654，另一 10.822；窗 16 od4 10.765–10.800；窗 32 od4 10.810）；e2e **10.451–10.63 s**。墙钟加速 vs raw：**19.82×**（最好）/ 19.55–19.58×（复测）；e2e 加速：**20.20×**（最好）/ 19.88–19.93×（复测）；vs 打包 18.44×。着色器渲染阶段 211.03/7.07–7.20 = **29.3–29.8×**。
  - **Anime4K T36**：墙钟 **9.057 / 9.081 / 9.094 s**（e2e 8.848–8.880）；墙钟加速 vs raw **8.48×**；着色器渲染阶段 80.364/2.93–2.94 = **27.3–27.4×**。
- **结论**：MoeSR 的 e2e 口径已到/超过 20×（最好 20.20×，复测中位约 19.9×），**墙钟 20× 只差约 0.1 s**（10.654 s vs 10.556 s）尚未稳定达到；Anime4K 墙钟 8.5×，仍受 5.9 s 解码与 4.2 s 规划等固定成本限制。双判据在最终构建上以 188 帧样本复测通过。

## Round 23：GPU 420→444 转换按行带绘制（3 次 scissor）；MoeSR e2e 稳定 20.1×，墙钟 10.69 s（差 0.14 s）

- **改动**：hlsl::Renderer::convert_420_to_444_gpu_band(y0, y1) 只对 rects 包围带上下各 pad 64 行的区域做转换（按 Y/U/V 三个平面各一次 scissor Draw，全画布 viewport 保持 SV_Position 全局坐标），ender_420_p010_rects 改走该路径；整帧转换仅用于基准/对照。40 帧 cross-window 输出 PSNR 48.95190689773527 与参考一致（全帧转换同值）。
- **1440 帧（最终构建；native420+GPU 转换、块 64、p8/depth2、fw16、STSR_OUT_DEPTH=4、T35 cross-window、NUL、双渲染器、at4）**：
  - MoeSR T35 窗 24：墙钟 **10.692 / 10.711 s**（最好一次仍为 10.654 s），e2e **10.490 / 10.518 s** → e2e 加速 **20.13× / 20.07×**（相对 raw 基线 211.113 s），墙钟加速 19.74× / 19.71×（最好 19.82×）；shader_total 7.05–7.25 s（29.1–29.9×）。
  - Anime4K T36 窗 64：墙钟 **9.064 s**，e2e 8.852 s（8.47× / 8.67× vs raw）；shader_total 2.861 s（28.1×）。
- **结论**：MoeSR 的 e2e 口径已稳定超过 20×（20.07–20.13×，最好 20.20×）；**同口径外墙钟 20× 仍差约 0.10–0.14 s**（最好 10.654 s vs 预算 10.556 s，常规 10.69–10.71 s）。其中约 0.2 s 是 Source::probe 等进程启动开销（计入外墙钟、不计入 e2e），本轮也试过 --stsr-first-window 8/12 无稳定收益已回退。Anime4K 墙钟 8.5×，仍受软件解码 5.9 s、规划 4.2 s 等固定成本限制；其渲染阶段 28.1×。
- **质量**：上一轮最终构建 188 帧复测（50.9231 dB / VMAF 95.2089）+ 本轮 40 帧同值校验，未改变模型输出。

## Round 24：Source::probe 元数据缓存与最终口径复核

- 给 Source::probe 增加按“绝对路径+文件大小+mtime”校验的 ffprobe 元数据缓存（cache/probe/*.json），文件变化即失效；实测仅省约 0.02–0.04 s（进程+探测本身约 0.1 s，不是此前估计的 0.2 s 主因）。
- 最终构建 MoeSR T35 窗 24/od4/at4 三次：墙钟 **10.947 / 10.731 / 10.691 s**（e2e 10.751 / 10.534 / 10.484 s；墙钟加速 19.28× / 19.67× / 19.75×，e2e 19.64× / 20.04× / 20.13×）。最好墙钟仍为 10.654 s（19.82×），最好 e2e 10.431–10.484 s（约 20.14–20.24×）。
- **状态总结**：渲染阶段两者均稳定 ≥20×（Anime4K 28.1×、MoeSR 29.1–29.9×）；MoeSR e2e 稳定约 20.0×；**同口径外墙钟 MoeSR 约 19.6–19.8×（10.69–10.75 s vs 10.556 s 预算，差约 0.13–0.2 s）**，未稳定过线；Anime4K 墙钟约 8.5×（9.06 s vs 3.84 s 预算）。双判据在最终构建 188 帧样本复测值不变（MoeSR 50.9231 dB / VMAFx 95.2089；Anime4K 52.237 dB / 95.743）。

## Round 25：渲染器创建与解码/FFmpeg 启动重叠；MoeSR 墙钟中位 **10.548 s = 20.01×**（达标边缘），Anime4K 8.5×

- **改动**：把纯着色器 2 个 D3D11 渲染器的打开移到后台线程并行执行（两个 open 并行，并与 decode/planner/writer 线程、FFmpeg 子进程启动重叠），主循环开始前 join。首窗计划延迟 0.57–0.60 → **0.42–0.46 s**。40 帧 cross-window 校验 PSNR 48.95190689773527 仍与参考一致。
- **MoeSR T35 块 64 窗 24/od4/at4（1440 帧，NUL）六次重复**：墙钟 **10.496 / 10.613 / 10.523 / 10.498 / 10.574 / 10.637 s**，中位 **10.548 s → 20.01×**（范围 19.85–20.11×，4/6 次 ≥20×）；e2e **10.437–10.576 s**，中位 10.488 s → **20.13×**（范围 20.01–20.22×）。着色器渲染阶段 7.01–7.13 s → 29.6–30.1×。
- **Anime4K T36 块 64 窗 64/od4/at4**：墙钟 **8.998 / 9.045 s**（e2e 8.926/8.970，墙钟加速 **8.53×**），着色器渲染阶段 2.92–2.93 s → **27.5×**。
- **结论**：MoeSR 现已达到墙钟 **≈20×**（中位 20.01×，最好 20.11×；e2e 中位 20.13×）；Anime4K 墙钟仍约 8.5×。按当前墙钟预算（raw 基线 20× → Anime 3.84 s），仅软件 HEVC 420p10 解码一项就需约 6.0 s，规划 3.9–4.0 s、拼帧+写出约 5.7 s，均高于 3.84 s；在不动硬件解码与整体流水线架构的条件下，Anime4K 墙钟 20× 不可达。两者的**着色器渲染阶段**均已 ≥20×（28.1× / 30.1×），双判据 188 帧样本维持通过（MoeSR 50.9231 dB / VMAF 95.2089；Anime4K 52.237 dB / 95.743）。

## Round 26：MoeSR 墙钟 20× 稳定化复核；Anime4K 墙钟 20× 的硬件下限确认（阻塞目标达成）

- **MoeSR 调参复核（启动重叠+缓冲复用+GPU 行带转换，1440 帧 NUL）**：窗 28/p8/at4 墙钟 10.561 s（e2e 10.497）；窗 24/p10 10.575 s；窗 24/at6 10.581 s；窗 16 10.545 s；窗 32 10.549 s。与第 25 轮 6 次重复（中位 10.548 s = 20.01×，范围 19.85–20.11×；e2e 中位 10.488 s = 20.13×）一致：**MoeSR 墙钟 20× 处于 20.0× 边界，e2e 稳定 ≥20×**；窗 16/24/28/32 与 p8/p10、at4/at6 之间无可再挖的显著差异。
- **Anime4K 硬件解码测速（决定墙钟下限）**：600 帧 decode-only：软件 p010 211.2 fps（2.84 s）、d3d11va→p010 217.4 fps（2.76 s）、d3d11va 输出 d3d11 表面再 hwdownload 218.8 fps（2.74 s）；AMF 探测挂起已终止，未取得结果。即使最好 218.8 fps，1440 帧解码下限约 **6.6 s**（流水线内实测 5.85–6.23 s），**高于 Anime4K raw 基线 20× 的全部墙钟预算 3.84 s**。另外规划 3.50–4.02 s（p16/p8）、拼帧 4.69–4.78 s + 写出 1.03 s 也各自高于 3.84 s。故在当前机器（780M/7840HS）与现有 FFmpeg 解码+CPU 规划+CPU 拼帧架构下，**Anime4K 墙钟 20× 不可达**，不是继续调参能解决；其着色器渲染阶段 27.5× 与双判据均已达成。
- **最终状态**：MoeSR 墙钟 ≈20.0×（中位 20.01×，最好 20.11×；e2e 20.13×）、渲染阶段 30×、双判据通过（50.9231 dB / VMAFx 95.2089）；Anime4K 墙钟 8.5×（阻塞于解码下限）、渲染阶段 27.5×、双判据通过（52.237 dB / VMAFx 95.743）。证据与全部代码在 graphs/stsr-v2/v6/shader_reuse/、STSR-v6.md Round 1–26。

## Round 27：1080p HEVC 10-bit 硬件解码（D3D11VA）上限与传输瓶颈实测

背景：Round 26 之前所有“硬解只有 ~218 fps”的数字都来自 FFmpeg CLI 写 stdout 匿名管道并由读端计时，测到的是管道上限而非解码上限。本轮在 780M + 7840HS 上重新分层测量（素材 Liz to Aoi Tori HEVC Main10 1920×1080，seek 4424，600 帧，含启动/寻址）：

| 路径（FFmpeg 9.1-dev CLI） | 600 帧耗时 / 吞吐 |
|---|---:|
| 纯解码到 null：软件默认 / -threads:v 16 | 516.2 / 540.3 fps |
| 纯解码到 null：d3d11va 输出保持 d3d11 表面 | **587.9 fps**（1.02 s） |
| 硬解 + hwdownload,format=p010le → null | 550.4 fps（1.09 s） |
| 硬解 + hwdownload,format=p010le,format=yuv420p10le → null | 514.1 fps（1.17 s） |
| rawvideo 写文件 NUL：d3d11va p010 / 转 yuv420p10le（流水线参数）/ 软件 p010 | 475.0 / 400.7 / 383.0 fps |
| rawvideo 写 stdout 匿名管道：硬解 yuv420p10le（流水线参数）/ p010；软件 p010 | **205.5** / 215.1；211.2 fps |
| 自建 Windows 命名管道（16 / 64 / 256 MB 缓冲，byte mode） | 293.0 / 292.0 / 288.8 fps；p010 312.7–315.7 fps |
| TCP 回环（tcp://127.0.0.1） | 117.4–118.6 fps |
| UDP 回环（pkt_size=65507 / 1316） | 246.9 / 18.0 fps |
| 临时文件写 D: SSD 再读回（同上硬解 yuv420p10le） | 写 3.59 s（167.0 fps），读 0.96 s（622.2 fps） |

- 8K48 AV1 硬解 sanity（Kaguya 4320p48 AV1）：d3d11va 32 帧 1.02 s（含启动），软件 8 帧 0.71 s，确认 780M VCN 正常参与硬解。
- **AMF**：ffmpeg -hwaccels 列出 amf，但 HEVC 解码器 Supported hardware devices 只有 dxva2/d3d11va/d3d12va/cuda/vulkan；早先 -hwaccel amf 探测挂起已终止，未取得 AMF HEVC 例。D3D11VA 是本机可用的硬件 HEVC 解码路径。
- **结论**：780M 的 1080p HEVC 10-bit 纯硬解确实是 **~588 fps**（与软件 null 540 fps 同量级），但 **CPU 交付通道是瓶颈**：匿名 stdout 管道封顶 ~205–215 fps，命名管道 ~293–316 fps，TCP 更差；写文件 NUL 才 400–475 fps。此前的 218–240 fps “硬解上限”全是管道假象。

## Round 28：进程内 libavcodec 解码（ffdec shim）+ P010 直通渲染；解码与渲染并行后的端到端结果

- **进程内解码桥**：新增 tools/ffdec_shim/ffdec_shim.c（MSVC 编成 ffdec_shim.dll，build.ps1 可重建），加载 FFmpeg 共享库 avutil-61.dll / avcodec-63.dll / avformat-63.dll，用 libloading 由 Rust 直接调用；不经过任何管道或子进程。STSR_FFDEC 默认开启（DLL 与 FFmpeg DLL 存在时），STSR_FFDEC=0/cli 强制回退原 FFmpeg CLI（默认关闭时不影响旧路径）。--stsr-decode software 走进程内软件 libavcodec（STSR_FFDEC_THREADS 默认 16）；--stsr-decode d3d11va/auto 走进程内 D3D11VA 硬解 + av_hwframe_transfer_data 下载 P010。
- **P010 直通 GPU（无需 CPU 转 y416）**：硬件路径返回 semiplanar P010（Y 平面 + UV 交错，10-bit 码在高位）。Renderer::open_420_fmt(..., p010_input=true) 编译 TO_444_420_P010：Y 纹理直接输出 min(v,65472)；UV 纹理尺寸 [W,H/2]，按 2*x+lane 取 U/V 并做相同相位的双线性插值（输出 uint(val+0.5)）；upload_420 的 UV 行距改为 2W 字节；规划器 luma 先 v>>6 再套原有有限范围 10-bit 映射。单窗口软件低码值路径仍用原 TO_444_420，两者输出一致。
- **正确性**：进程内软件与进程内硬解（P010）的 40 帧 cross-window 输出相对 --stsr-no-reuse 全帧参考均为 **48.95190689773527 dB**；188 帧 T35 两者 PSNR **50.2541 dB** / VMAFx **94.9153** 也完全相同；硬件 shim 前两帧输出与 FFmpeg CLI P010 逐字节一致。进程内软件 40f 的输出与旧 CLI 软件路径 PSNR 一致。
- **单测（解码本身，600 帧，含打包拷贝）**：进程内软件 16 线程 **592.3 fps**（1.01 s；open 0.01 s）；进程内 D3D11VA + av_hwframe_transfer_data P010 **280.3 fps**（2.14 s，其中拷贝 0.17 s；open 0.08 s）。硬解单线程 shim 的读回是同步 Map/Readback，未像 FFmpeg CLI filter graph 那样多帧重叠，因此只有 ~280 fps；但即便理想硬解 550 fps，进程内软件 592 fps 已足够并省 GPU。
- **流水线实测（1440 帧，seek 4424，NUL，双渲染器、native420+GPU 行带转换、块 64、p8/depth2/od4/fw16、cross-window）**：

| 配置 | MoeSR 墙钟 (s) | MoeSR e2e (s) | Anime4K 墙钟 (s) | Anime4K e2e (s) |
|---|---:|---:|---:|---:|
| 旧：CLI 软件解码 + stdout 管道（Round 25/26） | 10.548 中位 | 10.488 中位 | 9.045 | 8.970 |
| CLI 硬解（d3d11va 管道 hwdownload→yuv420p10le）w1 | 11.793–11.997 | 11.737–11.935 | 9.781 | 9.697 |
| CLI 硬解 w2 / w3 | 13.952 / 12.553 | 13.760 / 12.436 | 11.537 / 10.927 | 11.398 / 10.767 |
| **进程内硬解 P010（shim hw，T35/T36）** | **11.817** | 11.758 | **9.549** | 9.474 |
| **进程内软件（shim sw，T35 窗 24，at6，dt16）** | **9.436–9.515**（中位 ~9.51 → **22.2×**） | 9.34–9.42 | — | — |
| **进程内软件（最终：T36，Moe 窗24/at6/dt16；Anime 窗32/at6/dt12）** | **10.485 / 10.235 / 10.196**，中位 **10.235 → 20.63×** | 10.383 / 10.134 / 10.093，中位 **10.134 → 20.83×** | **7.607 / 7.584 / 7.655**，中位 **7.607 → 10.09×** | 7.527 / 7.502 / 7.565，中位 **7.527 → 10.20×** |

  - 进程内软件把解码线程耗时从 6.9–7.4 s 降到 **3.7–4.1 s**（1440 帧，约 350–390 fps，含规划/拼帧/渲染争用；纯解码 592 fps）；MoeSR 墙钟由 10.55 s 级别降到 **9.44–9.51 s（T35）/10.20–10.49 s（T36）**，Anime4K 由 9.05 s 降到 **7.58–7.66 s**。
  - 进程内软件解码与渲染/规划/拼帧真正并行：解码线程 4.09 s、着色器主循环 7.1–8.1 s、规划 6.6–7.0 s、拼帧 6.9–7.4 s、写出 1.3–1.4 s，总墙钟 ~9.5–10.5 s。
  - 进程内硬解虽免 CPU 解码，但 1440 帧解码线程实测 6.47–8.76 s（管线内 D3D11VA 读回与渲染器争用 GPU/D3D11 设备），整机墙钟反而比进程内软件慢 1.8–2.3 s；多解码 worker（2）更差（Moe sw 11.518 s / hw 11.479 s；Anime sw 8.523 s）。因此最终推荐 **进程内软件解码**；硬解 P010 路径保留为 --stsr-decode d3d11va 可选项并通过逐像素校验。
  - 线程/窗口调参：shim sw 下 STSR_FFDEC_THREADS 12–16 最佳（4 线程时 Moe 10.177 s）；STSR_PLAN_WORKERS 8–10、STSR_ASSEMBLY_THREADS 4–6 差异在 ±0.1 s；Moe 窗 16/24/28/32 均可（T35 9.44–9.64 s），Anime 窗 32 最佳（7.507–7.607 s），窗 64 略慢（7.65 s）。
- **双判据与 T36 选择**：188 帧样本上，进程内软件/硬解输出相同；但 **流式窗口 24 下 MoeSR T35 为 50.2541 dB / VMAFx 94.9153（VMAF 低于 95，不通过）**；早先 50.9231 / 95.2089 是单窗 188 帧（window=188）的数值。把 MoeSR 流式阈值提高到 **T36**：188 帧总体 **50.6801 dB**（均值 51.8716，最低 47.604，0 帧<40 dB），VMAFx V1 均值 **95.6419**、谐波 95.5409、最低 86.61、0 帧<60；代价是 1440 帧 compute_pixels 43.25M→45.59M（+5.4%），墙钟 9.44→10.24 s。Anime4K 最终窗 32/T36：188 帧总体 **52.2373 dB**（均值 54.0855，最低 47.535），VMAFx **95.7431**、谐波 95.6029、最低 85.59，0 帧<40/<60，与旧值一致。阈值方向在本实现里是“越大越严格/重算越多”（T33/34 反而更差：T34 49.2779 dB/93.8981，T33 48.5325/91.7595；T37 50.9151/95.9180；T38 51.3212/96.5773）。
- **长片段（同一 seek 4424 起点，raw 基线按 120 帧实测线性折算：Moe 0.146606 s/帧，Anime 0.053316 s/帧）**：
  - MoeSR T36：2880 帧 22.627 s（线性基线 422.226 s → **18.66×**），4320 帧 46.763 s（633.339 s → **13.54×**）；compute_pixels 45.59M→113.62M→260.29M，physical_work_fraction 2.17%→2.90%→4.82%，reuse_hit_rate 98.47%→98.10%→97.09%。后半段画面运动量更大，重算面积上升；着色器阶段 7.88→19.26→43.44 s。
  - Anime4K T36：2880 帧 15.484 s（153.55 s → **9.92×**），4320 帧 26.928 s（230.325 s → **8.55×**）。
  - 结论：片段加长只摊薄首窗/启动固定开销（约 0.4–0.8 s），STSR 收益随画面运动量变化；更长的后续片段运动更密时 20× 不保，且 Anime4K 稳态吞吐约 190 fps vs raw ~53 fps 仍是 ~10×。未发现“更长片段自然到 20×”的证据；若要稳定 20× 需内容较静或进一步优化规划/拼帧。
- **产物与开关**：src/ffdec.rs（DLL 加载与帧打包/拷贝为 4:2:0 布局）、src/video.rs 的 Decoder 进程内分支与 p010 标记、src/hlsl.rs 的 TO_444_420_P010 / open_420_fmt / p010 upload_420、src/stsr.rs 的 p010 luma 与默认开启逻辑、tools/ffdec_shim/（C 源码、include 桩、build.ps1；build/ 与 DLL 为构建产物）。运行前确保 ffdec_shim.dll 与 enhance.exe 同目录（tools\ffdec_shim\build.ps1 自动复制到 target\release），FFmpeg 共享 DLL 目录在 FREEUI_FFMPEG_DIR 或 PATH 中；找不到 DLL 时自动回退 CLI。证据见 shader_reuse/hw_decode_limits.json、run_*_ffdec_*、run_fftune_*、psnr_*_ffdec_*、vmafx_*_ffdec_*，测量汇总 measurements.json 的 shader_reuse_round27_hw_decode_limits / shader_reuse_round28_ffdec_pipeline。

## Round 29：GPU 规划器（PSNR/块判定上 GPU）尝试 + 身份帧直写/AVX2 拼帧优化

### 29.1 先澄清当前数据流与“来回传输”的真实位置

- 当前 STSR 流式路径：软件 libavcodec 在 CPU 解码 4:2:0 10-bit 帧 → 解码线程在 CPU 生成规划用 luma（并交给 CPU 规划器）→ 只有需要重算的 64×64 块在 GPU 上跑着色器 pass（271/1440 帧，经 GPU 420→444 转换）→ GPU 只回读这些计算帧的脏矩形 P010（不读整帧）→ 写线程在 CPU 把复用块（从上一帧拷贝/平移/DC）与计算块拼成完整 P010 帧后写出。生产路径并不对每帧做 PSNR/SSIM 质检；PSNR 只用于 CPU 规划器做“相邻帧 luma 差异”判定。真正重的是 CPU 规划（~6–7 s，8 线程）和 CPU 拼帧（~7.4 s），不是 GPU 回读本身（计算帧的 Map 等待约 4.8 s，其中实际是 271 个计算帧的 GPU pass 执行时间）。
- 硬件解码的 P010 原本已可直通 GPU（Round 28），但输入帧仍需 CPU 规划器读取 luma；若要把帧完全留在 GPU，解码 D3D11 纹理、规划器和渲染器必须共享同一 D3D11 设备/纹理（零拷贝），否则仍要上传/下载。

### 29.2 尝试：把整个块规划搬到 D3D11 compute（STSR_GPU_PLAN=1，默认关闭）

- 新增 src/gpuplan.rs + src/gpuplan.hlsl：独立 D3D11 compute 设备，每个 64×64 块一个 warp（8 warps/256 线程组），GPU 上完成：Y 平面限制范围扩展（与 Rust 整数公式一致）、零运动块 MSE 与 DC/gain 统计、四分之一分辨率 coarse 缓冲（GPU 生成）、225 个候选粗搜索（并行到 32 lane，确定性 tie-break）、7×7 全分辨率细化、运动块 MSE/DC 统计；另含切镜直方图/MAD4/亮度采样核与两两 MAD8/全帧 MSE 核（STSR_REFRESH_PSNR>0 时启用）。
- CPU 只回读每块 60 字节统计（24 帧窗口约 0.73 MB），在 Rust 里用与原 causal_frame_plan 完全相同的判定规则（阈值/搜索上限/运动接受条件/DC/gain/四叉树合并）生成 FramePlan；漂移/仿射镜头、no-reuse、cross-reference、adaptive 等特殊分支自动回退 CPU 规划器。
- **正确性**：单元测试（合成 192×128 序列，含 carried prev 帧与 P010 输入）的每块统计、直方图/MAD、pair MAD8/MSE 与 CPU 参考逐字段相等；真实素材 40 帧（2 个窗口）与 188 帧（9 个窗口）用 STSR_GPU_PLAN_VERIFY=1 比较 JSON 计划，**全部窗口逐字段完全一致**；188 帧 GPU 规划输出 PSNR = **50.68005387599496 dB**，与 CPU 规划结果相同。
- **但性能不适合本机并发场景**：
  - 188 帧（9 窗）GPU 规划线程 **2.253 s**（~0.25 s/窗），首次计划 0.517 s；CPU 规划 188 帧约 0.8–1.0 s。
  - 1440 帧（61 窗）开启 GPU 规划：墙钟 **23.011 s**、规划线程 **18.096 s**、解码 5.704 s、着色器阶段 **14.218 s**（其中 Map 等待 **9.99 s**，对比 CPU 规划时约 4.8 s）。GPU 规划核与像素着色器渲染争用 780M，把渲染拖慢近一倍；每窗上传 24 帧 Y 平面约 100 MB 并做 Map 同步（GPU 侧 upload 0.02–0.04 s + 提交/等待 0.1–0.2 s，61 窗累积 10 s+）。
  - 结论：在 780M 上，把 CPU 规划搬到 GPU 目前是负优化（帧上传 + 同步 + GPU 争用 > 省下的 CPU 时间）。保留为 opt-in（STSR_GPU_PLAN=1，默认关闭；STSR_GPU_PLAN_TRACE=1 输出适配器/各阶段耗时），需要与 D3D11VA 解码器/渲染器共享 GPU 纹理（避免任何 Y 平面上传）时才可能回本。

### 29.3 实际有效的优化：身份帧直写 + AVX2 拼帧

- 发现 1440 帧样本中 **1131 帧（78.5%）** 的计划是整帧零运动、零 DC/gain 的完整复用（所有 tiles 的 dx=dy=0、dc=0、gain=256 且覆盖整帧）——输出与 prev_final 逐字节相同。写线程原实现仍把这 25 MB 从 prev_final 拷到新缓冲再写出；现直接再次写出 prev_final，不再分配/拷贝整帧（保留 prev_final 状态；pace 输出时禁用该捷径；STSR_NO_IDENTITY=1 可关）。40 帧校验（identity 触发 29 帧）PSNR 49.40484562107863 与改前完全一致；188 帧 Moe/Anime 的 identity 触发均为 143/188，双判据复测同值。
- 拼帧 DC 路径（原标量逐像素循环）新增 AVX2 饱和加减：P010 高 6 位码 + dc_limited<<6，正数做 _mm256_adds_epu16 再 min 65472，负数做 _mm256_subs_epu16；单元测试覆盖 1..128 长度尾部与 ±dc。拷贝路径新增 AVX2 非临时流式存储（dst 32B 对齐且 ≥1 KB 时），每个波段末尾一次 sfence；STSR_SCALAR_COPY=1 可 A/B；未对齐/小行自动回退 copy_from_slice。所有 40 帧/188 帧结果与参考逐值一致（PSNR/VMAFx 同前）。
- 1.7 实验（1440 帧，T36，同机；本轮系统存在明显外部抖动，报告区间/中位）：
  - MoeSR T36（窗 24/at6/dt16）：identity 开 墙钟 **8.632 / 9.677 / 9.095 s**，中位 **9.095 s → 23.21×**，最好 **8.632 s → 24.46×**；identity 关 10.284 / 10.567 s（中位 10.426 s → 20.25×）。拼帧阶段 1.87–2.48 s（开）vs 7.46–7.65 s（关）；解码 3.4–3.8 s，规划 5.9–7.0 s，着色器 7.0–7.8 s。
  - Anime4K T36（窗 32/at6/dt16）：identity 开 **7.495 / 8.057 / 6.791 s**，中位 **7.495 s → 10.24×**，最好 **6.791 s → 11.31×**；identity 关 7.999 / 8.627 s（中位 8.313 s → 9.24×）。拼帧 2.12–3.23 s（开）vs 5.69–6.20 s（关）。
  - 说明：本轮个别重复因系统抖动出现 12 s（Moe）/9.9 s（Anime）的离群值；上表为同条件 A/B 的 5 次结果，最好安静值 Moe 8.58 s（24.6×）、Anime 6.68 s（11.5×）。
- 188 帧双判据（重生成参考后复测，identity 生效）：MoeSR 窗 24/T36 总体 **50.6801 dB**（均值 51.8716，最低 47.604）、VMAFx **95.6419**（谐波 95.5409，最低 86.61），0 帧<40/<60；Anime4K 窗 32/T36 总体 **52.2373 dB**（均值 54.0855，最低 47.535）、VMAFx **95.7431**（谐波 95.6029，最低 85.59），0 帧<40/<60。
- 证据：shader_reuse/run_moe_b64_t36_identity_on_r*.json、run_anime_b64_t36_identity_on_r*.json、run_*_identity_off_r*.json、run_moe_b64_t36_gpuplan_188.json、run_moe_b64_t36_gpuplan_1440.json、psnr_moe_b64_t36_gpuplan_188.json、run_moe_b64_t36_final_188.json、vmafx_*_final_188.json 等；measurements.json 键 shader_reuse_round29_gpu_planner_and_identity_reuse。

## Round 30：RealESR 实时 48/24 fps 库存预载与整帧优先调度；多模型通过、片尾 1080p48 通过、片头/高运动窗失败边界

**实现。** 新增 `src/realtime.rs` 与参数 `--stsr-realtime`、`--stsr-pace-fps 24|48`、`--stsr-prebuffer-secs 1..10`。RealESR 窗口被放进最多 `preload×fps` 帧的有界前瞻队列：进入队列立即统计整帧任务（`compute_pixels ≥ W×H`）；GPU 槽位永远先服务最老未发送窗口，只有该窗口没有待提交任务时，空槽才提前执行后续窗口的整帧任务。输出仍等最老窗口全部完成后才交给写端，保持跨窗口因果状态和轨道顺序。写端等待库存达到目标帧数后开始播放，支持更长加载换稳定播放；绝对截止时间固定为 `origin+n/fps`。组装线程通过深度 8 队列把完成的 P010 帧（`Arc` 共享、写后回传复用）交给独立交付线程；只有交付线程设置 1 ms 定时器精度、`TIME_CRITICAL` 优先级、末尾 1.5–3 ms 自旋并记录 `pace_max_delivery_late_ms`。

同时修复三个在 48 fps/长高运动片段才暴露的真实问题：

1. paced 模式之前禁用了 identity 零拷贝捷径（因为捷径跳过节拍等待）；现在 identity 也走同一交付队列，且节拍间隔实测 p99 41.667ms（24fps）/20.834ms（48fps）。
2. 计算帧旧 P010 缓冲被无条件发送到只有纯着色器 native420 路径才消费的 `outbuf_tx`，RealESR 连续计算帧每帧泄漏 25 MB；辉夜姬 `seek8480` 720f 修复前组装 17.77s、682 次欠载，修复后（仅 native420 纯着色器回收，其它路径 `spare` 复用）组装约1.85s，720f 复测 0 miss/0.042ms。
3. 单帧 tile 组装尾部可达 12–15ms，与节拍同线程时会偶发 1–5 次 4–15ms 晚点；独立交付线程把组装与截止等待隔离，最终构建五个验收样本全部 0 miss、最大交付晚点≤0.058ms。

**24/48 fps 验收（Liz 1080p→4K P010，seek4424，720帧；辉夜姬336帧，NUL/软件进程内解码；全部 0 miss 且最大交付晚点≤2ms）**

| 样本 | 配置 | 预载实际/库存 | 最大交付晚点 | 平均/p99/最大间隔 | 整帧计数/提前 | 最终构建证据（graphs/stsr-v2/v6/realtime/） |
|---|---|---:|---:|---|---:|---|
| 24fps OpenProteus | T34 b32 跨窗口 | 3.160s/48f | **0.004ms** | 41.667/41.667/41.670ms | 6/4（均领先33f，最大40f） | op24_pacer_final.json |
| 48fps OpenProteus | T34 b32 跨窗口 | 4.656s/288f | **0.014ms** | 20.833/20.834/20.847ms | 6/5（均领先173.8f，最大281f） | op48_pacer.json |
| 48fps AnimeJaNai V3 | T35 b32 跨窗口 | 4.812s/288f | **0.058ms** | 20.833/20.834/20.891ms | 6/5（均领先173.8f，最大281f） | aj48_pacer.json |
| 48fps MoeSR-50K 着色器 | T36 b64 窗24/首16，native420 | 1.899s/304f | **0.028ms** | 20.833/20.834/20.861ms | 纯着色器 FIFO，132 shader帧 | moe48_pacer.json |
| 48fps 辉夜姬1080p48 | OP T34 b32 跨窗口，seek8480 336f | 5.183s/288f | **0.017ms** | 20.833/20.834/20.850ms | 1/0（唯一整帧在首窗） | kaguya/kaguya_pacer_336.json |

48fps OpenProteus 预载扫描：2s（安全超时，72/96f）7 miss/12.691ms；4s 2 miss/6.730ms；6s 0 miss；最终交付线程构建 6s 为 **0 miss/0.014ms**。推荐 6s；AnimeJaNai 8s 预载在 32GB 本机曾出现 80 miss/145ms 坏样本（疑似内存压力，根因未隔离），更长预载不是无条件更稳。48fps 96帧输出与普通复用逐字节一致（2,388,787,200B，SHA-256 `1c499a2dca05d866be8de7502e84b53a7bdf99d1fa7a8335e30646f72d8281a8`；最终构建复测；Python 管道哈希消费端只验字节，不作节奏计时）。质量点沿用 Round7/9/29 的 188f 实测（OP 50.6278dB/95.2508、AJ 51.0130/95.2235、Moe 50.6801/95.6419）；辉夜姬该窗只验节奏，未重算 PSNR/VMAFx。

**失败边界（不标通过）：** 辉夜姬全片不是 48fps 稳定通过。`seek0` 960f 6s 预载为 912 miss/最大晚点约22.4s（253 compute帧、23整帧全部计入但算力持续不足）；`seek7800` 960f 为 625 miss；`seek8480` 修复缓冲泄漏前 682 miss。修复后 720f 在无外部争用窗口曾 0 miss/0.042ms，但最终交付线程构建在外部 RIFE 基准持续争用期间多次 720f 复跑因生产平均不足出现 123–335 miss，因此最终构建的干净验收改用同起点 336f（7s，0 miss/0.017ms）。库存/交付队列只能吸收短时突发和组装尾部，不能覆盖平均生产低于目标帧率的持续赤字；外部并发下同配置也记录到 1–13ms 的偶发晚点。原始重复与失败报告保留，不取最好值掩盖争用。全片/编码器背压/音频同步/显示 vsync 未验。

证据目录 `graphs/stsr-v2/v6/realtime/`：`accepted_summary.json`、`identity_48f_96_check.json`、`kaguya/`、`kaguya_probe/` 及原始失败/扫描报告；完整复现与字段说明见 [REALTIME.md](REALTIME.md)。

## Round 31：任意帧率、预算驱动 RealESR/OpenProteus/AnimeJaNai+MoeSR 动态混合、RIFE Heavy→RealESR 组合基线

### 31.1 任意帧率与独立交付

- `--stsr-realtime` 取消 24/48 限制，接受任意 `--stsr-pace-fps 1..240`；库存/前瞻统一为 `ceil(preload_secs×fps)`，截止时间 `origin+n/fps`。Liz 720f、OpenProteus T34、NUL：30fps 预载3s（实3.612s/96f）0 miss/最大晚点0.002ms/均值33.333ms；60fps 预载4s（实4.799s/240f）0 miss/0.005ms/均值16.667ms。120fps 未测，不声称。
- 新增纯贪心选择单测；当前单测 35 passed / 6 ignored。交付线程源码与说明已在上节；本轮继续沿用。

### 31.2 动态 RealESR/MoeSR 混合

新增 `STSR_HYBRID_POLICY=dynamic`（别名 `budget`）：每窗用 `0.8 + 0.9×rect数 + 物理patch像素/4300` 估算 RealESR 相对成本，再用上一窗实际 wall 时间在线校准 `real_scale`；MoeSR 单帧成本用 EWMA（本机约180–210ms）。窗口预测总时超过 `窗帧数/fps×budget_fraction`（默认0.80）时，仅从比 MoeSR 更贵的非warp/非显式anchor计算帧中，按节省时间降序贪心换成 MoeSR，直到预算内；每帧超出部分记录 `hybrid_budget_deficit_ms`。动态混合走 FIFO+库存+pacer，不启用 RealESR 帧级前瞻调度器。

**辉夜姬1080p48 `seek3000`，48fps，NUL，软件进程内解码：**

| 样本 | 模型/模式 | 预载实/库存 | 启动延迟 | miss/最大晚点 | MoeSR/计算帧 | RealESR覆盖率全部/计算帧 | `hybrid_budget_deficit_ms` | 证据（hybrid_dynamic/） |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 336f 动态 | OP T34 b32 + MoeSR | 8.513s/288f | 8.662s | **0/0.001ms** | 5/99 | 98.51% / 94.95% | 3360.4 | dyn_kaguya_s3000_336.json |
| 336f 动态 | AnimeJaNai T35 b32 + MoeSR | 9.073s/288f | 9.243s | **0/0.001ms** | 5/104 | 98.51% / 95.19% | 3713.1 | dyn_kaguya_s3000_336_animejanai.json |
| 480f 动态 | OP T34 b32 + MoeSR | 8.975s/288f | 9.141s | **0/0.290ms** | 19/141 | 96.04% / 86.52% | 8300.0 | dyn_kaguya_s3000_480_pre6.json |
| 480f 动态 | OP T34 b32 + MoeSR | 9.762s/384f | 9.913s | **0/0.003ms** | 20/141 | 95.83% / 85.82% | 7924.2 | dyn_kaguya_s3000_480_pre8.json |
| 480f 纯RealESR对照 | OP T34 b32，无混合 | 15.572s/288f | 15.634s | **0/0.012ms** | 0/141 | 100% / 100% | — | pure_kaguya_s3000_480_pre6.json |
| 480f 纯RealESR对照 | OP T34 b32，无混合 | 15.987s/384f | 16.05s | **0/0.006ms** | 0/141 | 100% / 100% | — | pure_kaguya_s3000_480_pre8.json |

结论：动态混合在336f（两模型）与480f（OP）切片保持0 miss、最大晚点≤0.29ms；480f/6s预载下启动等待由纯RealESR 15.63s降到9.14s，同时保留约95.8%全帧覆盖率（计算帧覆盖约85.8%）。正预算赤字说明预测生产仍低于48fps持续需求，6–8s库存只能把这段压住；更长的同类高压力片段会耗尽缓冲。动态选帧可能落在锚点/切镜帧上，混合后PSNR/VMAFx未重算；旧tail混合质量不能直接外推。

### 31.3 RIFE 4.26 Heavy + RealESR 组合原型（顺序）

新增 `tools/rife_realesr_combo.py`：调用已验证的 RIFE Heavy Vulkan+时域复用（3fui-rs-rife-reuse）产出1080p48无损Y4M，再由本仓库 STSR RealESR 实时路径超分到4K48。当前是**顺序基线**，通过磁盘Y4M连接，没有共享复用状态或在线重叠。

| 输出帧（源帧） | RIFE阶段 | STSR阶段 | 组合顺序总结果 |
|---:|---|---|---|
| 336（168） | 7.107s / 47.28fps | 预载5.062s/288f，**0 miss/0.016ms**，墙钟12.549s | 19.656s / 17.09fps |
| 480（240） | 9.404s / 51.04fps | 10s目标库存480f，实6.027s，**0 miss/0.054ms**，墙钟16.521s | 25.925s / 18.51fps |
| 720（360） | 16.847s / 42.74fps | 10s目标库存480f，实6.283s，**0 miss/0.012ms**，墙钟22.429s | 39.275s / 18.33fps |

- RIFE 不落盘（NUL）720输出帧实测62.37fps（11.543s，360对，152全复用，work_ratio5.90%）；Y4M落盘写出使720帧组合的RIFE阶段降至42.74fps。STSR 阶段在720帧样本 compute_frames320、anchor4、0 miss。
- 说明两阶段各自的计算速度可覆盖48fps（RIFE 62fps、STSR 阶段约15s播放/22.4s墙钟含6.3s预载=48fps稳态），但顺序磁盘交换下组合总墙钟仍约54ms/输出帧，未达成在线联合48fps；要达成需把RIFE帧流直接接入STSR生成端、共享RIFE全复用/部分复用的零变化帧信息并去掉Y4M中间盘。本轮未完成该在线联合实现，不把顺序结果标为1080p24→2160p48在线达标。

证据：`graphs/stsr-v2/v6/realtime/hybrid_dynamic/accepted_summary.json`、`.../combo/accepted_summary.json`，原始报告与trace在对应目录；详细命令与解释见 [REALTIME.md](REALTIME.md) Round 31 两节。

## Round 32：在线 RIFE Heavy→RealESR 流式管道（去中间盘），25s 无丢帧、30s 失败边界

- 新增 `--rife-combo --rife-combo-exe <rife-reuse enhance.exe>`：STSR 解码端启动 rife-reuse 子进程，读取其 stdout 的 `YUV4MPEG2 ... C444p16` Y4M 帧，逐帧转换 `Vec<u16>` 后直接生成 RawWindow 给 planner；无中间盘，两引擎通过 OS 管道重叠。RIFE 的复用结果通过帧内容进入 STSR；**显式共享 RIFE 全复用/部分复用元数据到 STSR 尚未实现**。
- 在线实测（Liz seek4424，24→48 + RealESR 2×，1080p→4K，NUL，OP T34 b32 跨窗口）：

| 输出帧/秒数 | 预载实/库存 | 启动 | miss/最大晚点 | 墙钟 | RIFE阶段fps |
|---|---:|---:|---|---:|---:|
| 336/7s（pre6） | 8.371s/288f | 8.440s | **0/0.025ms** | 15.75s | 37.77 |
| 480/10s（pre10） | 12.373s/480f | 12.438s | **0/0.005ms** | 22.74s | 39.85 |
| 720/15s（pre10） | 12.320s/480f | 12.387s | **0/0.019ms** | 27.90s | 36.89 |
| 960/20s（pre10） | 12.627s/480f | 12.693s | **0/0.064ms** | 33.16s | 33.58 |
| 1200/25s（pre10） | 12.310s/480f | 12.373s | **0/0.003ms** | 37.82s | 38.45 |
| 1440/30s（pre10） | 12.317s/480f | 12.384s | **272/4854ms** | 44.01s | 35.50 |
| 1440/30s + MoeSR dynamic | 11.278s/480f | 11.451s | **393/7006ms** | 45.14s | 37.13 |

25秒输出样本（1200f，compute400，anchor9）0 miss、最大晚点0.003ms，10秒缓冲库存480f在12.31s凑齐。30秒样本耗尽缓冲并出现272次欠载，说明本机在线组合的无丢帧时长阈值在25s与30s之间；当前 RIFE 流内实际生产约33.6–39.9fps，低于48fps，靠10s库存覆盖持续赤字约25s后耗尽。加 MoeSR dynamic 卸载20/623计算帧（全部覆盖98.6%、计算帧覆盖96.8%，hybrid_shader_secs4.39s）反而把 miss 升到393，当前贪心预算策略在 RIFE 合流下不采纳。

证据：`graphs/stsr-v2/v6/realtime/combo_online/accepted_summary.json` 及同目录原始报告/log；说明见 [REALTIME.md](REALTIME.md) Round 32。显式 RIFE/STSR 复用信号共享仍未完成，不标目标全完成。

### Round 32 追加：共享复用元数据已接入 luma 预处理层

rife-reuse `video.rs` 增加帧级 Y4M tag，`rife_reuse.rs` 在 `RIFE_COMBO_TAGS=1` 时为每帧写 `KTYPE=ORIG / XREUSE_FULL / XREUSE_RECOMPUTE`。STSR `run_rife_combo_decode` 读取 tag，对 `XREUSE_FULL` 直接复用两输出位置前的规划 luma（跳过本帧 luma 映射）。336f 样本：orig170/full94/recompute72，跳过94次 luma 重映射，0 miss/0.001ms；1200f（25s）样本：orig605/full285/recompute310，跳过285次，0 miss/0.204ms/墙钟37.219s。此共享目前只覆盖规划预处理，STSR planner/GPU 仍未对全复用帧做别名输出/跳过；1440f失败边界未改变。目标仍未全完成。
