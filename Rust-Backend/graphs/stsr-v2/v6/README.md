# STSR v6 证据（部分完成；未达成本轮全部目标）

> **后续更新（Round 30 实时调度）**：新增 `--stsr-realtime`，固定 24/48 fps、1–10 秒库存预载、整帧先计数与前瞻优先调度，并用独立交付线程隔离组装尾延迟。最终构建上 Liz 720 帧的 OpenProteus（24fps 两秒预载、48fps 六秒预载）、AnimeJaNai V3（48fps）、MoeSR 着色器（48fps）及辉夜姬 1080p48 `seek8480` 336 帧均 0 欠载、最大交付晚点 0.004–0.058ms；辉夜姬片头/高运动窗未通过，全片稳定性未验。详见 `STSR-v6.md` Round 30 与 [REALTIME.md](../../../REALTIME.md)；原始证据在 `realtime/`。
>
> **Round 31 更新**：实时帧率已推广到任意 1–240 fps（30/60fps 各 0 miss/最大晚点 0.002–0.005ms）；预算驱动 RealESR/OpenProteus/AnimeJaNai+MoeSR 动态混合在辉夜姬 `seek3000` 336–480 帧样本 0 miss/最大晚点≤0.29ms，480f/6s 预载下启动等待由 15.6s 降至 9.1s、RealESR 全帧覆盖约 95.8%；RIFE 4.26 Heavy→RealESR 顺序组合两阶段分别可跑 48fps、STSR 样本 0 miss，但通过磁盘 Y4M 的联合墙钟仍约 54ms/帧，未实现共享复用/在线重叠。详见 `STSR-v6.md` Round 31、`REALTIME.md` 与 `realtime/hybrid_dynamic/accepted_summary.json`、`realtime/combo/accepted_summary.json`。
>
> **Round 32 更新**：新增 `--rife-combo`（Y4M pipe 直连、无中间盘），Liz 24→48 + RealESR 2× 在线管道在 336–1200 输出帧（最长 25s）全部 0 欠载、最大交付晚点 ≤0.064ms；1440 帧（30s）0/10s 缓冲仍有 272 次欠载，加动态 MoeSR 后为 393 次（负结果）。显式共享 RIFE/STSR 复用元数据尚未实现。证据见 `realtime/combo_online/accepted_summary.json`。

## 已实测

- **质量目标（单独配置）**：Liz `seek4424s` 60.06s 安静短窗、threshold48、window188/first47、software decode、refresh0、RealESR AnimeVideoV3：
  - Vulkan GPU PSNR（1440帧）：**overall 54.190 dB、逐帧平均 55.075 dB、最低 51.416 dB、0帧<40dB**；`t48_gpu_psnr.json`。
  - VMAFx AUTO模型 `vmaf_v1.0.16_1d5h_2160`：**mean 98.648、harmonic 98.616、min 92.146、0帧<60**；`t48_vmafx_v1_4k_1d5h.json`。
  - 这是55+dB/VMAFx95+且无极端低帧的实证；代价是速度大幅下降（渲染到P010文件327s；不满足50×）。
- **50×速度（单独配置）**：同窗 T18、`STSR_NO_DC=1`、window188/first47、software decoder：
  - 后端 `processing_secs=18.513`，对同窗逐帧非复用基线937.17s = **50.62×**（backend口径含分析窗口）；
  - 外部墙钟18.81s =49.8×（含进程启动/收尾）；第二次基线940.04s则50.0×。`q4424_t18_50x_backend.json`。
  - 该配置不是55dB/95质量配置；质量与50×当前无法同时满足。
- **T44**：GPU PSNR overall53.312/mean54.199/min49.761（`t44_gpu_psnr.json`），NUL墙钟42.63s（`quiet4424_t44_nul.json`）。
- **更多模型**：
  - AnimeJaNai-V3-2x-HD-Sharp1-Compact-430K.pth 与 OpenProteus-Compact-i2-2x-70K.pth 已由 `tools/prepare.py` 转成18层64通道2x compact并加入 native2 支持、stream allowlist；全帧120帧基线分别76.37s(1.571fps)、78.69s(1.525fps)。STSR T18同窗墙钟19.3/19.2s、物理1.42%，未达到稳定50×（约48–50× backend边界，外推）。
  - Waifu2x：PTH列表和全盘搜索未发现 `.pth`，只有 Param-Bin 的 NCNN 模型（用户明确排除 ncnn），按要求不测。
- **MoeSR/Anime4K 最大速度（独立模型、含解码/输出、240或120帧）**：
  - MoeSR-50K GLSL Vulkan：240帧15.00s=**16.0fps**；低于24fps。
  - Anime4K Mode A（默认自动匹配VSRHLSL）：120帧5.54s=**21.65fps**；强制VSRHLSL 5.41s=22.20fps；`--plain` HLSL约15.6fps；A+额外增强约13.3fps。仍未稳定24fps（本轮 stdout 到NUL口径；未做实时混流）。
  - 因此 RealESR+MoeSR / RealESR+Anime4K 两套24fps无丢帧实时混合、模型覆盖率和混合PSNR/VMAFx **未实现/未测**；不虚构结果。
- **SCD**：读取本地增强SVT-AV1 `svt-tritium-src/Source/Lib/Codec/pd_process.c` 区域直方图运行均值、flash/fade区分和 `scd_confirm_candidate` 未来帧确认；STSR内容切镜已加未来帧flash抑制，编码关键帧仅分组。
- **GPU PSNR**：`psnr_gpu.exe` Vulkan compute，180帧对CPU最大差0.0043dB；1440帧约57s。VMAFx正确模型为 `vmaf_v1.0.16_1d5h_2160`（AUTO规则见v5）。
- **P0 部分**：`similarity_metrics` 做2x2极分解/闭式奇异值得到(scale, angle, anisotropy)，drift镜头按各向异性<0.02门控为 `anchor_similarity_warp` 或 `anchor_affine_warp`（仍使用同一GPU bicubic warp实现）。显式多角度/多尺度/log-polar初值、s≈2整数映射（0次推理/四分之一推理）及参考对照 **未完成**。
- **P1 未完成**：每叶1/2与1/4像素因果补偿、多参考前向-后向遮挡、色度+边缘/SSIM门控、解码MV初值、DP锚点、小块全模型探针、SSIM GPU化均未落地；仅记录为下一轮任务。

## 结论

本轮完成：55+dB/VMAFx95/无低帧（T48）、RealESR backend 50×（T18，含分析窗口）、GPU PSNR、更多PTH模型接入/测试、SCD学习与flash确认、P0相似分解门控、MoeSR/Anime4K速度上限实测。未完成：质量与50×同配置兼得、P0整数2x分支、全部P1、两套24fps实时混合与覆盖率/质量实测。

## Round 1 追加

- **`pareto.html`**：独立 HTML Pareto 图，右上更好；当前 5 个已成对点全部展示并连出 5 点前沿。数据在 `pareto_data.json`，生成工具 `tools/make_pareto.py`；未配对测试单列不造点。默认纵轴逐帧平均 PSNR，可切总体 PSNR/VMAFx。
- **最快点 T18**：decoder `read_yuv_owned` 零拷贝后稳定墙钟中位 18.484 s=50.70×（范围18.147–18.807），后端中位50.68×；对应 GPU PSNR mean47.4238125 / overall40.6108572 / min31.8399535 / 341帧<40，因此速度端点不是质量通过。
- **跨帧参考**：`--stsr-cross-reference` 支持同镜头过去/未来完整根、周期提升根、真实分块运动候选、全场仅净计算下降才采纳、writer 显式 tile reference 与未来帧输出缓存。实际静窗/高运动/合成 pan-back 均0采纳（净成本不降）；无速度收益宣称。
- **整数2x分支**：自动门控+精确吸附、GPU `cubic=2` nearest replication、CPU fallback 与单测。修复 warp shader 对缩放素材的邻像素坐标错误；CPU/GPU 整数输出完全一致（120 dB封顶）。隔离合成 fixture：int2 vs full25.1835 dB，bicubic vs full24.8443，int2 vs bicubic35.4471；fixture范围转换不匹配限制绝对质量，仅作分支机制/对照证据，不冒充真实素材通过。
- **证据**：`integer2/` 保留 GPU PSNR JSON 与计划；`t18_*.json`、`t44_nul_repeat.json` 为新增计时/质量原始结果。

## Round 2 追加

- `--stsr-cross-reference` 升级为严格向未来帧引用的回退 DAG（允许引用非根帧），并行候选规划，窗口 writer 逆序组装后按放映顺序输出。真实 seek120/seek3400/seek4424 静窗未得到净加速，保持默认关闭。
- 合成 `panback30`（96帧，每步30px往返）单窗 T28：compute_frames 95→48、物理24.0%→12.75%、写盘实测 causal 19.51s vs DAG 12.10s；DAG mean33.7006 vs causal32.0856（对全帧模型），已把 causal/DAG T28/DAG T36 三点加入 Pareto（总计8/8配对点）。证据在 `cross_reference/`。

## Round 3 追加

- 集成 RealESR + HLSL 着色器混合原型：`--stsr-hybrid-shader`，窗口协调线程同步运行 D3D11 HLSL 增强、回读平面YUV、盒滤波420并打包P010。Anime4K A 与 MoeSR-50K HLSL/VSR 包均可运行。
- 真实高运动 seek120 188帧质量域（对逐帧全模型参考）与720帧吞吐域见 `hybrid/`。tail策略在720帧：Anime4K e2e **26.59fps**、MoeSR **31.86fps**，均输出720帧、RealESR调度覆盖 **99.31%**（仅5帧shader）；短188帧因启动仅约13–14fps，不能声称短窗实时。聚合吞吐>24不等于逐帧稳定节奏验收。
- 188帧 PSNR/VMAFx：纯RealESR mean48.5741/V1 88.4403；Anime tail mean48.4642/V1 88.4047；Moe tail mean48.4586/V1 88.3463，vmaf模型均 `vmaf_v1.0.16_1d5h_2160.json`。早期fallback使下游因果复用质量骤降至45.3/45.2dB，已拒绝并记录反例。
- Pareto 更新为 **13/13 成对点**（新增5个seek120混合域点）。证据索引 `measurements.json`、`hybrid/`。

## Round 4 追加（新判据）

- 用户新规则：只用 **全局样本加权总体 PSNR + VMAFx V1**，算术平均仅辅助；Liz目标总体50dB，在质量区间提速至50×。Pareto默认/目标区已改总体PSNR50；现有 **17/17** 成对点，`pareto_data.json`/`pareto.html`/`make_pareto.py`同步。
- 修复 native-4硬编码尾部：`texture.comp` 与 `compact.comp` 对 native-2→2直接2×2像素重排；稀疏native2 halo18、native4仍19。24帧 no-reuse vs全帧：AnimeJaNai/OpenProteus均 **120dB封顶完全一致**，RealESR回归107.47dB。
- AnimeJaNai native2 quiet188（全帧参考116.723s）：T35总体PSNR **51.161**、VMAFx均值 **95.404**、最低89.437、0帧<60；T36总体51.433/VMAF95.876。T35全60秒 NUL墙钟28.175s、物理2.612%、约32×（仅188帧质量已验，不是50×达标）。证据 `native2/`。
- 新 `--stsr-pace-fps 23.976023976` 逐帧节奏审计：720帧纯RealESR/Anime tail/Moe tail分别 **259/265/288帧deadline missed**，最大晚到/间隔约 **8.0–8.35s**；聚合>24fps≠稳定24F。稳定播放未通过，详见 `measurements.json` 的 `pacing_round4`。

## Round 5 追加

- 新 `--stsr-prebuffer-secs 12` + paced时输出通道容量4：先让生产端预填充再按23.976fps节拍交付。720帧 seek120 T28纯RealESR、Anime4K tail、MoeSR tail均 **0 deadline miss、0 late、最大间隔42.34–43.38ms、交付跨度29.988s**。12秒启动延迟单独披露且不计入播放跨度；5秒预热仍163 miss不采用。此为选定30秒窗启动后稳定节奏通过，不是整片/低延迟通过。证据 `pacing/*_pre12.json`。

## Round 6 追加

- native2 AnimeJaNai静窗188继续在总体50/VMAF95点优化门控/分块：自适应T32(edge+4,dark-2)总体51.424/VMAF95.873但墙钟9.622s慢于T35；T33 block16总体50.979但VMAF94.949差0.051且7.918s更慢；T34 block16 7.685s；T35 block64 8.554s。均未超过T35 block32基准（7.255s/总体51.161/VMAF95.404）。Pareto现 **21/21** 点。证据 `native2/`。

## Round 7 追加

- 新增 `--stsr-cross-window`：保留上一窗重建前帧并让下一窗首帧继续分块复用。native2 AnimeJaNai T35全60秒静窗 NUL：28.175→**23.369s**，compute_pixels52.60M→**36.03M（-31.5%）**，anchor20→12，physical2.612%→2.060%，复用98.238%→98.790%；估算约 **39×**，仍低于50×。
- 跨窗口188帧质量：总体PSNR **51.0130**、VMAFx V1均值 **95.2235**、最低89.4373、0帧<60；仍过双判据，较无跨窗口分别-0.148dB/-0.181VMAF。188墙钟6.35s（参考120.423s）。Pareto现 **22/22** 点，证据 `native2/*xwin*`。

## Round 8 追加

- 着色器自身原始→打包路径同口径测速（120f Liz）：MoeSR raw HLSL5.757fps→vsrhlsl7.252fps=**1.260×**；Anime4K raw plain18.312→packaged21.749fps=**1.188×**；Vulkan Moe GLSL16.0fps相对raw HLSL5.81=**2.75×**。均未达20×自身改进目标，独立着色器总体PSNR50/VMAF95亦未建立。证据 `shader_baseline/`。
- 跨窗口T35加NO_DC仅0.2s变化且质量未验，未采纳。

## Round 9 追加

- 第二原生2模型 OpenProteus：quiet188全帧参考119.695s；T34通过总体PSNR50.7805/VMAF95.460，T32 VMAF93.837不够。T34+cross-window 188质量总体50.6278/VMAF95.2508/VMAF最低88.1825、0帧<60，仍过双判据；全60秒 NUL wall **21.920s**、compute34.616M pixels、physical1.940%、复用98.840%，估算 **41.8×**，成为当前最快双判据点（仍低于50×）。Pareto现 **27/27** 点；证据 `native2/native*_op_*`。

## Round 10 追加

- OP T34跨窗口将 `STSR_SEARCH_CEILING=34`：wall22.326s无收益，搜索规划不是瓶颈。
- 720f seek120 T28未paced：纯RealESR20.652s，Anime tail混合21.715s（5 shader帧，RealESR覆盖99.31%），Moe tail22.004s（5帧），均快于单D3D11打包着色器估算（Anime≈32.3s、Moe≈98.5s），但慢于纯RealESR，且T28混合总体44.56/VMAF88.4未过新50/95判据。证据 `hybrid/stsr_v6_r10_*`。

## Round 11 追加

- `STSR_CROSS_CUT_REUSE=1` 跨切镜逐块复用探测：OP T34跨窗口全60秒wall21.583s vs基准21.92s，compute pixels33.212M vs34.616M（-4%），anchor仍12；收益小且未做新质量验证，不采纳。最快已验双判据点不变（约41.8×）。

## Round 12 追加（最终审计）

- 跨切镜复用质量审计失败：188帧总体PSNR43.335、色度39.579、VMAFx均值91.230，较正常跨窗口50.628/95.251严重下降；拒绝该实验，不设默认。
- 最终最佳双判据点仍OP native2 T34+cross-window：188帧总体50.628/VMAF95.251，全60秒21.92s约41.8×（未达50×，全1440未做全质量参考）。
- 未完成：着色器自身20×改进及独立50/95质量；混合满足50/95并快于单着色器/纯RealESR；P1剩余工具；整片与低启动稳定播放。详见 `measurements.json`、`STSR-v6.md`。
