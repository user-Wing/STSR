# 官方 SVT-AV2 与 InkPlane 阅读记录（2026-12-29）

## 官方 SVT-AV2

- 仓库：`https://github.com/AOMediaCodec/SVT-AV2`，浅克隆到 `C:\Private\ffmpeg-native\SVT-AV2-official`。
- 实际 HEAD：`263896a MDS0: the M3 level for screen content at M4 and M5`（master）。
- 这是真正官方代码树（`Source/Lib/Codec`），区别于之前阅读的本地实验 `SVT-AV2-Local@bae0329`。

### 实际读取的帧间部分

1. `Source/Lib/Codec/motion_estimation.c`
   - 三级 HME：`hme_level_0` 在 1/16 分辨率（注释明确 sixteenth resolution，结果乘4回1/4），`hme_level_1` 在 1/4 分辨率（结果乘2回1/2），`hme_level_2` 全分辨率细化；每级只在上一级候选中心附近开窗，并使用快速搜索路径隔行/隔点采样，`FULL_SAD_SEARCH` 时才全点。
   - 搜索面积不是固定半径：`search_area_multipliers[3][5]` 依据上采样 SAD 分档（>2/3/4×64²）与内容分类 boost 将搜索窗扩大2–5×，并有 `apply_me_sa_boost`、按参考距离 `MIN(sa*dist,sa_max)`、按 MV 调整、按缩减因子降采样搜索等。
   - 运动估计带 MV 码率代价：`me_mv_cost`/`me_mv_cost_row` 将 MV bits/代价纳入候选比较；`me_mv_cost_remove`、`me_prune_ref`、`hme_prune_ref_and_adjust_sr` 做参考/搜索窗剪枝；`me_static_b64_bypass` 对静态块直接旁路。
   - 多候选/替代入口：wide search、temporal MV 投影在 `motion_search_facade.c` 与 AVM compat 层。
2. `Source/Lib/Codec/avm_compat/av2/encoder/partition_search.c`、`rdopt.c`、`rdopt_utils.h`：
   - 真正的 RDO 分区搜索在 AVM 兼容层；RD 代价组合失真与码率（`svt_aom_rd_cost` 等），分区树、前后向分区/编码候选都会进入 RD 比较，而不是只看SAD阈值。
   - 分区/预测模式/变换/参考选择共享 RD 预算，搜索顺序与提前剪枝由 classify/RD 上下文控制。
3. `Source/Lib/Codec/enc_inter_prediction.c`、`enc_warped_motion.c`、`global_me.c`、`inter_prediction.c`：
   - 半像素/四分之一像素插值预测、switchable filter、全局仿射/ warped motion 候选；`warp_error` 评估 warped motion 误差。
4. 本地实验版本 `motion_estimation.c` 中的 1/4 盒平均金字塔、有界SAD短路、半像素8邻域→1/4像素环、三平面重建重放与整数MV seed，在官方树中能看到对应思想的三级HME/RDO/剪枝来源，但官方实现更完整且分区搜索放在AVM兼容层。

### 对 STSR 的落地与候选

已落地本轮：
- **GPU 仿射 warp 的 bicubic (Catmull-Rom 4×4) 选项**，替代之前CPU双线性/CPU仿射；GPU warp 输出在未启用bicubic的对照帧上与CPU双线性逐样本一致（同一VCF opening窗口 PSNR差0.000005 dB以内）。`STSR_WARP_BILINEAR=1` 可回退双线性；当前默认bicubic。
- **运动复杂度/内容自适应**：不是把所有帧同一策略；平滑曝光渐变禁用全局仿射（仿射不能表达亮度对比度变化），改用因果+年龄刷新；静态hold不刷新；快运动由块复用处理。见 `shot_brightness_excursion`、`causal_refresh_flags`。
- **块级残差/亮度拟合（InkPlane 思路）**：在因果tile上计算输入亮度均值差 `dc` 并叠加到复制的P10输出，已实测能显著改善fade与运动段（VCB frame0–60整体PSNR 26.40→29.76 dB，x264段48帧23.999→28.142 dB）。线性gain原型在fade上会过冲（60帧28.06 dB、480段19.47 dB），当前默认关闭（`STSR_USE_GAIN` 仅保留实验开关），不能当成有效成果。

尚未落地（不能声称）：
- 每叶块半/四分之一像素因果复用重采样（只做了全局仿射的亚像素warp；因果块仍是整数像素拷贝）。
- 官方SVTAV2的RDO码率项、多参考/双向预测、switchable filter等价移植；STSR无码率约束，直接照搬RD代价不合适，需要把质量-复用成本重定义为“GPU物理像素成本+输出误差”。
- 官方HME三级金字塔与搜索面积自适应目前只有局部对应（现有coarse采样+全分辨率运动搜索），没有完整移植。

## InkPlane

- 可访问的本地快照：`C:\Users\ARXChem\AgentDock\task-data\inkplane-neural-publish-20261208\repo`（`IPL17-D3D12` 研究分支），README明确 `fine.hlsl` 属主项目源码未随快照发布；`C:\Private\ARXChem's Blog\2026-12-29\content\articles\doc-3-2-agentdock.md` 只是 AgentDock 教程，不含 InkPlane codec 内核。实际读到 README 对前端的描述：
  - 神经base（learned latents）之上，可选CPU/GPU **residual "line" fitting**：搜索亚像素 step/band，稀疏编码残差，即“InkPlane hybrid”，对应 `src/fine.hlsl` / `IPL15-baseline/official/model_codec.py` lineage；快照里 `model_codec.py` 仅含 BT.709全范围YUV420P10↔RGB与模型推理封装，`fine.hlsl` 未提供。
  - 对本项目的借鉴不是照搬神经codec，而是把“基预测 + 稀疏残差/分段拟合”用于复用输出：先由上一帧/锚点产生全色P10基预测，再用低维输入域残差（DC/增益、未来可扩展为分段线性/边缘带）修正，避免所有误差都靠重新跑18层模型解决。本轮已做DC原型与亮度系数原型；边缘/分段拟合尚未在快照中找到可读算法实现，不能虚构具体公式。
