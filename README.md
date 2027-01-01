# STSR — 时空复用超分内核（3FUI-RS 基线导出）

所有AI禁止修改该文件，此ReadME必须人工维护。代码上传时排除这个文件。

本仓库是 3FUI-RS 视频增强内核 `Rust-Backend`（crate `enhance`）的 STSR 基线导出：把 STSR 复用引擎、纯着色器复用、原生 Vulkan RIFE 复用和在线 RIFE+MoeSR 联合流处理合并到同一条基线。

- 基线来源（3FUI-RS 本地仓库）：`stsr-realesrgan-reuse-v2`（`df324a0`）与 `rife-reuse-baseline`（`540e8d1`），合并提交 `dd4ee57`。
- 合并内容包含两条实验分支上未提交的实时预载、动态阈值、RIFE+MoeSR 联合流、GPU 规划器与 RIFE 组合流改动。
- 权重不随仓库分发，转换后的权重包见下文「权重包」。
- 宿主界面（GPUI-3FUI）与 3FUI-RS 其余代码不在本仓库；本仓库只含内核 crate、着色器、工具、报告与证据 JSON。

## 能力基线

实测机器：Ryzen 7 7840HS（8C/16T）/ Radeon 780M（Vulkan + D3D11）/ 31.3 GiB RAM / NVMe；素材 `Liz to Aoi Tori [Ma10p_1080p]` `--seek 4424`，1080p 源。数字均为 `Rust-Backend/` 下报告记录的实测，口径与失败边界以原报告为准。

| 能力 | 入口 | 报告中的实测 |
|---|---|---|
| STSR 复用：RealESR AnimeVideoV3 / AnimeJaNai-V3 / OpenProteus，约 40× | `--stsr --stsr-stream-window … --stsr-cross-window`，模型为 Compact 18 层 64 通道 native2 | OpenProteus native2 T34 + cross-window：全 60 秒 wall 21.920 s ≈ **41.8×**（188 帧样本总体 PSNR 50.628 / VMAFx V1 mean 95.251）；AnimeJaNai-V3 T35 跨窗口 ≈ **39×**（51.013 / 95.224）；RealESR AnimeVideoV3 另有 T18 后端口径 **50.38×**（独立配置，与 T48 质量档不同一） |
| RIFE 复用：10× 以上 | `--rife-reuse --rife-vk`（原生 Vulkan RIFE 4.26 / 4.26 Heavy，FP16 存储 + FP32 累加） | 1200 源帧 discard 基线 439.16 s → 36.87 / 39.00 s = **11.91× / 11.26×**（Heavy）；`rife4.26.pkl` 2400 帧长窗 **12.66×**；生成帧 overall PSNR 51.018 dB、VMAFx V1 mean 97.451 |
| 纯着色器 STSR：Anime4K Mode A / MoeSR-50K，接近 20× | `--stsr --stsr-shader <*.vsrhlsl>`，无需 RealESR 权重 | MoeSR-50K wall 10.548 s = **20.01×**；进程内 libavcodec 路径 **22.2×**（9.51 s）；最终构建 MoeSR 23–24×、Anime4K 10–11× wall。Anime4K 的 20× 被解码下限阻塞（Round 26），未达成 |
| GPU 完整处理链路 | STSR 窗口化 GPU 路径：P010 直通渲染、GPU 420→444 行带转换、双 D3D11 渲染器流水、GPU 规划器 `STSR_GPU_PLAN=1`（默认关闭，计划与 CPU 逐字段一致）、`psnr_gpu` | GPU 规划器在 780M 与渲染争用反而更慢（1440 帧 23.011 s vs 22.2× 路径），保留为 opt-in；身份帧直写 + AVX2 拼帧把 MoeSR 推到 23–24× |
| 本机 RIFE+MoeSR 连续流处理 | `--rife-combo --rife-combo-exe <enhance.exe>` + `--stsr-rife-parity` + 缓冲池环境变量 | 60 秒 2880 输出帧 48 fps **0 欠载**（最大交付晚点 0.368 ms，p99 20.834 ms）；动态阈值 high42/mid36/low20 同样 0 欠载。**限制**：完整 60 秒质量 PSNR 44.931 / VMAF mean 90.804 未达 50+95；150 秒 soak 欠载（固定策略 3282 次、动态策略 1424 次），不可外推为全片实时 |

详细报告：[STSR-v6.md](Rust-Backend/STSR-v6.md)（Round 1–32）、[REALTIME.md](Rust-Backend/REALTIME.md)、[RIFE-MOESR-JOINT.md](Rust-Backend/RIFE-MOESR-JOINT.md)、[RIFE-REUSE.md](Rust-Backend/RIFE-REUSE.md)、[STSR-v5-final.md](Rust-Backend/STSR-v5-final.md)。

## 目录

```
Rust-Backend/            crate `enhance`（CLI 二进制 enhance、库、shaders、native、examples、tools）
  src/                   内核：stsr.rs、hlsl.rs、gpuplan.rs、realtime.rs、rife_reuse.rs、vulkan/…
  shaders/               Vulkan compute 着色器（compact / texture / rife / rife_vk / warp / hat / psnr）
  native/                nvenc.cpp
  tools/                 离线权重转换（prepare.py、export_sr.py）、基准与验收脚本、ffdec_shim
  graphs/                测量 JSON/日志证据；graphs/export_rife_vk.py 为 RIFE Vulkan 权重离线导出
  *.md                   各轮实验报告与精度边界
AGENTS.md                精度规则（PSNR ≥ 60 dB 生产验收边界）
```

## 构建

需要 Windows x64、Rust stable MSVC、Visual Studio C++ Build Tools、支持 `GL_KHR_cooperative_matrix` 的 `glslc`（`GLSLC` 环境变量或 `PATH`），以及 Vulkan 运行时。常规运行不需要 Python；只有离线权重转换和对照数据需要。

```powershell
cd Rust-Backend
cargo build --locked --release        # 生成 target/release/enhance.exe
cargo test  --locked --release
```

`build.rs` 优先用 `GLSLC` 环境变量，其次 `C:\PortableSoft\VS-GUI-Full\tools\shader-tools\glslc.exe`，否则走 `PATH` 上的 `glslc`。改路径请设置 `GLSLC`。

## 运行示例

```powershell
# 1) STSR 复用（RealESR AnimeVideoV3，1080p→2160p 10bit P010，窗口化 + 跨窗口复用）
$exe = '.\target\release\enhance.exe'
& $exe --input .\src.mkv --seek 4424 --frames 1440 --model .\weights\realesr-animevideov3.compact `
  --scale 2 --depth 10 --p010 --stsr --stsr-decode software `
  --stsr-stream-window 188 --stsr-first-window 47 --stsr-threshold 18 --stsr-cross-window > out.p010

# 2) 纯着色器 STSR（MoeSR-50K / Anime4K Mode A .vsrhlsl）
& $exe --input .\src.mkv --seek 4424 --frames 1440 --stsr --stsr-shader .\weights\moesr-50k.hlsl.vsrhlsl `
  --stsr-decode software --stsr-stream-window 188 --stsr-first-window 47 --stsr-threshold 39.5 `
  --scale 2 --depth 10 --p010 > out.p010

# 3) 原生 Vulkan RIFE 复用（4.26 Heavy，2× 补帧，只算插入帧）
& $exe --input .\src.mkv --rife .\weights\rife4.26.heavy.pkl --rife-vk --rife-reuse `
  --rife-reuse-block 32 --rife-reuse-threshold 2.0 --factor 2 > out.y4m

# 4) RIFE Heavy → STSR/MoeSR 联合流（--rife-combo-exe 指向同一 enhance.exe 即可）
& $exe --input .\src.mkv --model .\weights\openproteus.compact --rife .\weights\rife4.26.heavy.pkl `
  --rife-vk --rife-combo --rife-combo-exe $exe --stsr --stsr-stream-window 188 --stsr-rife-parity `
  --stsr-shader .\weights\moesr-50k.hlsl.vsrhlsl --stsr-realtime --stsr-pace-fps 48 --scale 2 --depth 10 --p010 > out.p010
```

权重路径按实际放置位置替换；`--rife` 只接受 `rife4.26.pkl` / `rife4.26.heavy.pkl` 文件名，Vulkan 路径从 `RIFE_VK_WEIGHTS` 或可执行文件旁 `cache/weights/rife-vk-*.bin` 读取（见 `src/rife_reuse.rs::vk_weights_path`）。`.compact` 需通过 `KNOWN_COMPACT` 校验（`src/stsr.rs`）；`tools/prepare.py <pth>` 可按原始 PTH 重新生成，`graphs/export_rife_vk.py <pkl>` 可按原始 PKL 重新生成 `rife-vk-*.bin`。

## 权重包（不上传，随基线单独交付）

代码把 PTH/PKL 离线转换为 **Vulkan 专用格式**，因此权重包打后者：4 个 SR Compact（`SR01` 头，含由 `moesr-50k.glsl` 转换的 MoeSR-50K）+ 2 个 RIFE Vulkan 二进制（`RIFEVK02`）+ 2 个 `.vsrhlsl` 着色器（Anime4K Mode A、MoeSR-50K）。包内不含原始 `.pth/.pkl`。

| 包内路径 | 大小 (bytes) | SHA-256 |
|---|---:|---|
| `sr/realesr-animevideov3.compact` | 2,801,688 | `2b9ab1ca55ad91f6b838ecff83860943bcd50253223317beedb177610bbf3ff6` |
| `sr/AnimeJaNai-V3-2x-HD-Sharp1.compact` | 2,801,688 | `da7f0fd8bfd0c9741bf48ae17175da000e34ac5838ae01a160f434139c83c2cc` |
| `sr/OpenProteus-i2-2x.compact` | 2,801,688 | `3a59402862e6f8a1c32a9f8c2a63e4bf65b80b8b5a38252fac7969ad664246a7` |
| `sr/MoeSR-50K.compact` | 286,744 | `ef14c396c590246e928578b70223248cd292e68cb6dac180f9fb9ca6b9b53fea` |
| `rife/rife-vk-426.bin` | 11,348,120 | `de61a65c924613ecdf6b8acaf7670e1d0705e4624a35ee08a84c1cf251322a34` |
| `rife/rife-vk-heavy.bin` | 11,464,904 | `b2957890ac26aeecadf8454065a3c386107f6641c047feaf892c7b6058610504` |
| `shaders/anime4k-mode-a.glsl.vsrhlsl` | 372,059 | `a14cb74a0ad55e702c897ac13ad3f9d40e1ecce39480bfb444ff201140ca4e67` |
| `shaders/moesr-50k.hlsl.vsrhlsl` | 793,296 | `1f675064bb8ca1369b295857006eac62f3458834923ca3b947ac904f5536c374` |

`*.vsrhlsl.json` 是配套的哈希元数据（`semantics: luma-main-prekernel-params-v8`），一并在包内。

## 许可

内核代码沿用 3FUI-RS 的 GPL-3.0；本仓库根 LICENSE 为 AGPL-3.0。第三方组件、模型与着色器遵循各自许可（见各报告与 `Rust-Backend/shaders/`、`graphs/` 中的说明）。
