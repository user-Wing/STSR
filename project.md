# STSR 开发地图

## 1. 目标

本仓库维护 3FUI-RS 和独立命令行共用的 Rust 视频增强内核。先通过 Vulkan 全算参考，再检验复用的质量与实际收益。只读原始文件，解码后使用高位深数据。桌面界面和安装更新由同级 3FUI-RS 维护。

## 2. 本地起步

在 `Rust-Backend` 内执行 `cargo test --locked --release --lib`、`cargo build --locked --release --bin enhance`，然后运行 `target/release/enhance.exe --help`。构建脚本需要 `glslc`，可设置 `GLSLC`。运行命令见[模型指南](Rust-Backend/Docs/temporal.md)。

常见启动问题包括缺少 Vulkan 1.3 驱动、找不到 FFmpeg 和使用旧版 PowerShell 重定向二进制输出。Windows 命令示例按 PowerShell 7.4 以上编写。

## 3. 决策

| 场景 | 采用的方案 | 约束及理由 |
|---|---|---|
| 多架构管理 | 统一扩展名，按文件头或尾部标记分派 | 改文件名不能将任意 PTH 变成执行图。按内容解析可保留历史格式 |
| 帧间复用 | 在输入空间做共同判断，模型适配器持有推理和参考状态 | 强行统一运动补偿会丢掉单帧块、帧对和时间窗口的语义 |
| 权重存储 | 自包含时序图与外链 SeedVR2 图并行 | 多个 Seed 图共享大矩阵，避免每个图都存一份 |
| 显存直连 | 设备内融合为 P010，经共享句柄交给 NVENC | 当前复用重建仍需主机参与，禁止把该组合当作全程显存直连 |

## 4. 目录

- `Rust-Backend/src/lib.rs` 解析 CLI、识别模型、连接输入输出。
- `src/reuse/` 维护匹配、帧对、内容筛选、残差和线条补偿。`src/stsr.rs` 调度单帧计划，`src/rife_reuse.rs` 调度补帧分区。
- `src/vulkan/` 实现设备、执行图、显存直连。`temporal/tiles.rs` 管理时序输入和分块，`temporal/weights.rs` 校验 Seed 外链权重。
- `shaders/`、`build.rs` 负责编译 Vulkan 计算着色器。`graphs/` 和 `tools/` 包含离线转换与验证程序。`Docs/` 放模型加载与构建指南。
- `relay-vk/` 是单独构建的研究项目。

以上后端子路径以 `Rust-Backend` 为根。

## 5. 界面

桌面菜单由 `../3FUI-RS/GPUI-3FUI/src/video_enhancer.rs` 与 `video_enhancer/models.rs` 维护，分开列出单帧模型、流式处理模型和着色器，选择架构和权重后生成内核参数。着色器从同级权重库的 `Weights/Shaders` 发布到应用目录的 `shaders`。MoeSR-50K 的 Compact 包由 SeedVR2 与显存直连内部使用。单帧 VKSR、BasicVSR++ 与 SeedVR2 的全算可直接送入 NVENC。复用走独立输出管道。

## 6. 依赖

构建使用 Rust 2024 及 `Cargo.lock` 固定的依赖、Vulkan SDK 提供的 `glslc`。视频探测与解码走 FFmpeg/FFprobe 子进程，缺失直接报错。Windows 直连使用程序旁的 `tools/linalg/encode.dll`、avcodec-63、avutil-61 及驱动支持的 AV1 NVENC，无法初始化时报告错误。原生 Vulkan 推理可脱离 Python。旧模型转换按工具文档配置独立 Python 环境。

## 7. 数据

`../Weights/<架构>/` 放模型。时序模型和 RIFE 的 `manifest.json` 保存相对路径、字节数、SHA-256 和可用的维度字段。Seed 的 `weights` 要与图一起部署。程序旁的 `cache` 用于探测和转换缓存。独立命令保留旧图复现实验。`src/managed.rs` 将 3FUI-RS 的入口限制在程序旁的 `Weights` 和 `shaders`，分段任务和辅助图同样校验。

## 8. 维护边界

`src/stsr.rs` 约 8000 行，计划构建和在线调度修改风险较高。`src/rife_reuse.rs` 约 1800 行，`src/reuse/mod.rs` 约 1200 行。新增共享判据优先写入 `src/reuse/matching.rs` 并覆盖切镜、空样本和重复画面。设备执行与复制逻辑留在 Vulkan 层。

## 9. 同步

两份 Rust-Backend 共用源文件。Windows 渲染选择见 src/vsp.rs 和 src/lib.rs，SIMD 亮度展开与 P010 解包见 src/stsr.rs 和 src/video.rs。修改后核对源码与构建脚本，再单独构建桌面程序。

STSR 是本轮内核合并目标。向 3FUI-RS 同步时先检查另一工作区的并行改动，逐文件核对，再重新构建宿主。只传代码和文档，保留各端模型与本地实验。改动路径、模型协议或部署方式时同步本页。

## 10. 当前状态

发布前需区分权重转换与帧间复用验收，区分冷启动、短片和长片。16 位输出只允许 FP32 模型计算。

## 11. 故障排查

| 表现 | 检查项 |
|---|---|
| 模型列表为空 | 核对使用版本和程序旁的 Weights 目录联接。确认实际文件头 |
| Seed 校验失败 | 按外链文件名和清单核对哈希，不要混用不同版本的 VAE 或量化包 |
| 补帧图尺寸不符 | 按原视频宽高补齐，1080p 的 GMFSS 用 1920×1088，GIMM 用 1920×1152 |
| 显存直连启动失败 | 检查适配器、像素长宽比、输出尺寸、10 位模式和 DLL 依赖 |
| 补帧 FPS 与报告不同 | 核对模型精度、切镜阈值、匹配阈值、解码片段和有效新增帧计数 |
