# 时序模型的 Vulkan 推理

从 [ModelScope · STSR-Models](https://www.modelscope.cn/datasets/ARXChem/STSR-Models/tree/master/) 下载所需模型，按原目录结构放到与 `STSR` 同级的 `Weights` 目录。Git 仓库不附带模型权重。SeedVR2 的外链图须同时下载对应的 safetensors 并保留相对路径。

在 `Rust-Backend` 下构建。命令行后端直接执行统一管理的 `.vksr` 和原有 `.tvk`，推理不依赖 Python、CUDA 或 DirectML。每次运行选择一个时序模型。下列命令使用 PowerShell 7.4 以上保留二进制输出，要求已有 Rust、FFmpeg、Vulkan 驱动及能编译项目着色器的 glslc。

## 从本机 Weights 仓库加载

在 `STSR/Rust-Backend` 或 `3FUI-RS/Rust-Backend` 中运行。以下命令使用 PowerShell 7.4 以上的原生二进制重定向。示例补帧图对应 1920×1080 输入。先用 `cargo build --locked --release --bin enhance` 构建后端。

```powershell
$exe = ".\target\release\enhance.exe"
$w = (Resolve-Path ..\..\Weights).Path
& $exe --input video.mkv --rife "$w\RIFE\rife4.26.vksr" --rife-reuse --depth 12 > rife.y4m
& $exe --input video.mkv --rife "$w\GMFSS\gmfss-1920x1088.vksr" --precision fp16 --stsr --stsr-threshold 44 --scene-threshold 0.16 --depth 12 > gm.y4m
& $exe --input video.mkv --rife "$w\GIMM-VFI\GIMM-VFI-R-1920x1152.vksr" --precision fp16 --stsr --stsr-threshold 44 --scene-threshold 0.16 --depth 12 > gimm.y4m
& $exe --input video.mkv --model "$w\BasicVSR++\basic-x2-t3.vksr" --stsr --depth 12 > basic.y4m
& $exe --input video.mkv --model "$w\SeedVR2\seed-e4q-256.vksr" --precision fp16 --depth 12 --stsr --stsr-base "$w\Compact\realesr-animevideov3.vksr" > seed.y4m
```

`FUITVK01` 已包含运行时常量，BasicVSR++、GMFSS 和 GIMM-VFI 独立运行不读取 `original`。SeedVR2 的 `FUITVK02` 按同级 `weights` 子目录中的张量偏移取权重，名称和内容哈希必须匹配。RIFE 原生包头为 `RIFEVK01` 或 `RIFEVK02`，使用 10/12 位输出，插帧倍率为 2。RIFE 4.25、4.26 和 4.26 Heavy 都有独立的 VKSR。

复用默认为关闭。单帧区域复用、时序块或帧对复用、RIFE 运动补偿分别保留各自的参考状态，公用 `src/reuse` 的输入误差与切镜判断。单帧区域匹配默认 42 dB，GMFSS 和 GIMM-VFI 帧对默认 44 dB，时序超分默认 36 dB，SeedVR2 关闭辅助底图时默认 55 dB。输入匹配阈值无法保证输出质量，必须与同设置的全算结果对照。

### 桌面端复用与输出

在超分或补帧设置中下滚到「STSR 复用加速」。小块 PSNR 可手动输入 0–50 dB，填 -1 或按「默认」使用模型预设。阈值越高，允许复用的输入差异越小。预设的质量目标为总体 PSNR ≥ 50 dB、平均 VMAF V1 2160p 1d5H ≥ 95 且无极低异常。不同片源仍需对照全算，补帧只统计生成帧。

- 单帧 VKSR 使用 `--stsr-tiles` 对固定推理窗口内的小块做判断。复用时需要同时检查重叠边缘。
- RIFE 默认沿用已验证的平均绝对差判据。手动值使用 `--rife-reuse-psnr`，逐块计算亮度均方误差，同时考虑上一对帧的运动。该参数与旧的 `--rife-reuse-threshold` 互斥。
- SeedVR2 的单帧窗口可选 MoeSR-50K 或 RealESR-AVV3 作为次模型。五帧窗口使用自身的时序复用。
- 桌面着色器复用使用 2×、10 位、自动分块。`--stsr-y4m` 将窗口复用的 P010 转为可预览的 10 位 4:2:0 Y4M。省略此开关时 `--p010` 仍输出裸帧。解包与亮度展开按处理器能力选择 AVX-512、AVX2 或标量实现。
- Windows 在默认设备上按源文件与内核校验结果选择已适配的渲染路径。MoeSR 使用 Vulkan，LinAlg 需单独开启。Anime4K Mode A 的复用使用 Vulkan 包，要求左置 10 位 BT.709 限幅 4:2:0 输入。OpenNGU 与 Lanczos 的着色器复用使用 Windows 内核。其他平台仅启用 Vulkan 支持的路径。

### Windows 显存直连

```powershell
& $exe --input video.mkv --model "$w\BasicVSR++\basic-x2-t3.vksr" --depth 10 --av1-nvenc > basic.ivf
& $exe --input video.mkv --rife "$w\RIFE\rife4.26.heavy.vksr" --depth 10 --av1-nvenc > rife.ivf
```

直连需支持 AV1 编码的 NVIDIA 设备、可执行文件旁的 `tools/linalg/encode.dll` 和匹配的 FFmpeg 动态库。输出尺寸与倍率由图决定。单帧 Vulkan 图、Compact、原生 SPAN、Anime4K、Stellium、BasicVSR++、SeedVR2、GMFSS、GIMM-VFI 与原生 RIFE 可以独立送编。模型输出留在 GPU，拼块、融合和 P010 封装后交给 NVENC。解码和输入上传仍可能经过 CPU。此路径不与 `--stsr`、`--rife-reuse`、HDR、Y412 或手动分块同用。直连使用方形像素，插帧整图每个方向的输出尺寸需符合 NVENC 设备限制。两个原生着色器包使用 `--model` 且要求左置 4:2:0、10 位、BT.709 限幅源。

### GIMM-VFI 离线导出

```powershell
python graphs/export_temporal.py gimm $backend "$w\GIMM-VFI\original\GIMM-VFI-R.pth" 1920 pair.rgb mid.rgb --height 1152 --export "GIMM-VFI-R-1920x1152.vksr"
```

输入为两帧平面 RGB FP32，小端，右侧和底部补零至 128 的倍数，两个方向至少 256。输出为中点一帧。R 系列走 VideoEnhancer 的 RAFT。F 系列另需 `--gimm-source` 指向 [GIMM-VFI 源码](https://github.com/GSeanCDAT/GIMM-VFI/tree/dbc56449994a3c2e045d46fd46bed570239913f8)，使用其中的 FlowFormer 和本地合成网络。导出环境需要 PyTorch、NumPy、timm 0.4.12、einops、yacs、loguru 等依赖。去掉 `--export` 可得到未追踪的同一适配器输出。F 系列另以官方网络配合 CPU 软投影核验，未经原版 CuPy 内核对照。R 系列存在大帧差输入未过权重转换线的记录。

## 独立开发程序复现原有图

```powershell
cargo build --release --locked --bin enhance --example temporal
$exe = '.\target\release\enhance.exe'
$d = '.\runs\temporal'
& $exe --input video.mkv --rife "$d\gmfss-1920x1088.tvk" --factor 2 --depth 12 --frames 12 > mid.y4m
& $exe --input video.mkv --model "$d\basic-x2-t3-redsflow.tvk" --depth 12 --frames 6 --stsr --stsr-threshold 36 --scene-threshold 0.16 > sr.y4m
& $exe --input video.mkv --model "$d\seedvr2-3b-t1-256.tvk" --depth 16 --frames 1 > seed.y4m
& $exe --input video.mkv --model "$d\seedvr2-3b-t1-256.tvk" --precision fp16 --depth 12 --frames 12 > seed-full.y4m
& $exe --input video.mkv --model "$d\seed-e4-256.tvk" --precision fp16 --depth 12 --frames 12 > seed-e4-full.y4m
```

| 模型 | 图输入 | 输出与限制 |
|---|---|---|
| GMFSS Fortuna Base、Union、Union AnimeRun | 两帧，固定 t=0.5 | `--rife` 沿用补帧参数。原帧直通，切镜和片尾重复前帧。1080p 按 1920×1088 补零，生成后裁回 1920×1080 |
| GIMM-VFI R、F 及 LPIPS | 两帧，固定 t=0.5 | 1080p 补零到 1920×1152，输出裁回原尺寸，沿用 GMFSS 的整帧复用 |
| BasicVSR++ REDS4 | 2 至 5 帧 | 原模型 4×，保持原实现 |
| BasicVSR++ 社区 2× | 1 至 5 帧 | 三帧用于时序基线。单帧不使用相邻帧传播，单独评估 |
| SeedVR2 3B + EMA VAE | 单帧或五帧 | 2×，窗口间不传递隐状态 |

超分用 128 或 256 正方形固定图。输入两边须不小于块宽，重叠区按到边界的距离平方归一化融合，尾窗复制末帧后截断。GMFSS 需保留全局光流上下文，优先导出整图。显式指定 `--tile 256` 只用于研究，分块补帧与整图偏差较大。

`--adapter` 选择 Vulkan 设备。默认 FP32，可在 10/12 位下加 `--precision fp16` 选用部分半精度矩阵乘法、FP32 累加。驱动支持 32 线程子组和对应的 `VK_KHR_cooperative_matrix` 形状时，优先使用协作矩阵。其他支持原生 FP16 的设备可走共享内存计算。Radeon 610M 的 Vulkan 驱动 2.0.310 在编译协作矩阵时出现异常，使用共享内存路径。该路径仅在 GMFSS 光流前的特征提取、SeedVR2 线性层和 BasicVSR++ 部分卷积等位置降低精度。日志会报告所选路径，缺少必要能力时请改用 FP32。16 位始终要求 FP32。默认输出 BT.709 有限范围 Y4M 4:4:4。

时序模型在 Windows 和 Linux 均可用 `--depth 12 --y412` 输出无头原始流，每像素 8 字节，U/Y/V/A 小端各取高 12 位。FFmpeg 以 `-f rawvideo -pixel_format xv36le` 读取，须显式指定输出尺寸、帧率，并确认编码器接受 `yuv444p12le`。补帧流按两倍帧率读取，超分流按放大后尺寸读取。

以下命令适用于 1920×1080、24000/1001 的 SDR 片源和支持 12 位 4:4:4 的 SVT-AV1 构建。示例只写视频，处理其他源时同步调整输入尺寸与帧率。示例针对低运动动画，将阈值设为 10 以复用更多分块。运动多的素材建议先提高阈值、与全算对照。Linux 使用同名无扩展名的二进制，路径分隔符换成 `/`。

```powershell
& $exe --input video.mkv --model "$d\basic-x2-t3-redsflow.tvk" --precision fp16 --depth 12 --y412 --stsr --stsr-threshold 10 --scene-threshold 0.16 |
  ffmpeg -f rawvideo -pixel_format xv36le -video_size 3840x2160 -framerate 24000/1001 -i pipe:0 -vf format=yuv444p12le -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libsvtav1 -preset 6 -crf 12 -svtav1-params lp=4 -pix_fmt yuv444p12le -n output.mkv
```

## STSR

默认全算。`--stsr` 启用复用，`--stsr-threshold` 越高通常重算越多。输入匹配阈值按上文中的任务类型决定，与输出 PSNR 验收线分开。切镜阈值由 `--scene-threshold` 指定。日志的 `STSR full=… total=…` 按补帧对或超分窗口的分块统计。

- GMFSS 与 GIMM-VFI 保留较静和最近的真实推理结果，比较帧间变化，给当前帧对的中点加上匹配参考的模型修正。先检查帧间亮度变化与参考帧对的差异。强变化集中在一个小区域或散布在多处边缘时，优先重算，避免移动轮廓在中点重叠。精确重复的运动帧对仍可复用。按局部差异衰减遮挡区，切镜时清空历史。
- GMFSS 可选 `--stsr --stsr-region narrow.tvk`。用相同权重和流分辨率设置另导一张等高窄图，例如把 1920×1088 改为 896×1088。局部运动可完整放入带上下文的竖条时，单独重算竖条并融合边缘，其余情况仍用整图。局部结果不写入全局参考。日志中的 `region=起点+宽度` 单列这类计算。
- 2× 和 4× 时序超分将模型输出与底图的差存入参考块。单帧 SeedVR2 使用轻量超分底图，其他时序超分图沿用双线性底图。每个窗口逐块对比上次真实计算的亮度采样，只重算变化块并更新重叠区。遇到切镜时刷新本窗口需要模型的分块。若窗口跨过切镜，当前窗口先输出真实推理结果，再用最后一个镜头的首个参考填充切镜之前的缓存位置，避免旧镜头的修正周期性地重现。4× 使用半像素中心对齐的双线性底图。
- BasicVSR++ 2× 在整窗重算时估算模型的锐化强度，用当前变化区域的边缘修正残差。SeedVR2 按上次真实输出的新增纹理和输入对比度调整匹配阈值。单帧图优先复用变化最小的分块，同时约束全帧累计变化和局部最大变化。

## 离线转换

只加载可信的本地权重、Python 实现和自产缓存。转换器在 CPU 上执行模型，记录依赖图像的算子，保存固定形状的计算指令和常量。输入和参考均为小端 FP32 平面 RGB，形状为 T×3×H×W，标称范围 0 至 1。每种尺寸、帧数和权重各导出一次。生成参考时省略 `--export` 可独立运行原模型。使用受支持的指定模型，避免对其他存在数据依赖分支的模型套用该转换器。

本轮使用 Python 3.12、PyTorch 2.9.0、torchvision 0.24.0 和 NumPy。GMFSS、BasicVSR++ 的源码目录指向 [VideoEnhancer](https://github.com/maxzrb/VideoEnhancer) 安装中的 python/backend。SeedVR2 采用 [ComfyUI 507b583](https://github.com/Comfy-Org/ComfyUI/tree/507b58302b1a4c466d64be50aca5173c88c30da6/comfy/ldm/seedvr) 及其 CPU 依赖，包括 comfy-kitchen 0.2.45、comfy-aimdo 0.6.2 和 safetensors。

从 [ModelScope](https://www.modelscope.cn/models/Comfy-Org/SeedVR2) 取 diffusion_models/seedvr2_3b_fp16.safetensors 和 vae/seedvr2_ema_vae_fp16.safetensors 放在同一目录。参考路径由双线性放大、VAE 均值编码、正条件和固定种子 0 的单步 Euler 推理、VAE 解码组成，未附加颜色修正。相同初始噪声会随图导出。CPU 参考计算使用 FP32。每张图使用的两份 safetensors 放在图同级的 `weights/` 下。

已有逐输出行缩放的 3B FP8 权重时，用 `--seed-fp8` 导出独立图。该图只需 `seedvr2_3b_stsr_fp8_e4m3fn_row.safetensors` 和原 EMA VAE。导出器校验 `seedvr_fp8.py` 指定的 SHA-256，仅支持这份 E4M3FN 检查点。210 个投影的权重和同名 `.scale` 向量均来自该文件。固定提示的首个文本 QKV 在导出时用相同权重预计算。生成独立参考时也须传 `--seed-fp8`。转换精度、STSR 画质和加速比都以相同 FP8 权重为基准。

[MCFT-Net 的 2× 检查点](https://huggingface.co/yyektin/MCFT-Net/blob/b05ef64219dc149d04db917d50d33de2f34db4b7/checkpoints/basicvsrpp_public_x2_net_g_5000.pth) 为社区训练版本，SHA-256 为 `f7f171bb2ff56e424c9997134555d855e50c023a8b8a7a2fe6cbfab2dfa3f561`。根据检查点结构采用旧 BasicVSR++ 主干、一级像素重排和 2× 双线性残差。对照结果只适用于这一实现和权重。用同一检查点分别导出三帧和单帧图即可比较。

这份社区权重在测试块上出现光流大面积越界，改变邻帧后中心帧不变。原权重图保留用于复现。建议另导出下方的 `basic-x2-t3-redsflow.tvk` 做时序评测。`--spynet-from` 只从 [REDS4 检查点](https://github.com/open-mmlab/mmagic/tree/main/configs/basicvsr_pp) 读取 `generator.spynet.*`，严格匹配光流子网。传播、对齐和 2× 重建仍用社区权重。这是实验性混合模型，需用相同选项生成独立对照，单独记录质量。单帧图不运行光流。

```powershell
# 用本机参考环境的 Python，$backend 和 $models 分别指向 VideoEnhancer 后端和模型根目录。
$reds = "$models\BasicVSR++\basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
python graphs/export_temporal.py basicvsr-x2 $backend "$d\weights\basicvsrpp_public_x2_net_g_5000.pth" 256 triple.rgb triple.ref --export "$d\basic-x2-t3.tvk"
python graphs/export_temporal.py basicvsr-x2 $backend "$d\weights\basicvsrpp_public_x2_net_g_5000.pth" 256 triple.rgb redsflow.ref --spynet-from $reds --export "$d\basic-x2-t3-redsflow.tvk"
python graphs/export_temporal.py basicvsr-x2 $backend "$d\weights\basicvsrpp_public_x2_net_g_5000.pth" 256 one.rgb one.ref --export "$d\basic-x2-t1.tvk"
python graphs/export_temporal.py gmfss $backend "$models\Frame-Interpolation\GMFSS\GMFSS-Fortuna-Base.pth" 1920 --height 1088 pair1088.rgb pair1088.ref --export "$d\gmfss-1920x1088.tvk"
python graphs/export_temporal.py gmfss $backend "$models\Frame-Interpolation\GMFSS\GMFSS-Fortuna-Base.pth" 128 pair.rgb pair.ref --export pair.tvk
python graphs/export_temporal.py basicvsr $backend "$models\BasicVSR++\basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth" 128 clip.rgb clip.ref --export clip.tvk
python graphs/export_temporal.py seedvr2 "$d\ComfyUI" "$d\weights" 256 one.rgb one.ref --export "$d\seedvr2-3b-t1-256.tvk"
python graphs/export_temporal.py seedvr2 "$d\ComfyUI" "$d\weights" 256 one.rgb one-e4.ref --seed-fp8 --export "$d\seed-e4-256.tvk"
python graphs/export_temporal.py seedvr2 "$d\ComfyUI" "$d\weights" 128 five.rgb five.ref --export "$d\seedvr2-3b-t5-128.tvk"
& .\target\release\examples\temporal.exe pair.tvk pair.rgb pair.vk --reference pair.ref --adapter 0
```

GMFSS 在导出时用 GMFlow 自带的双向求解共享特征提取，独立参考保留两次单向调用。粗光流搜索仍使用 FP32。协作矩阵路径可在细化和融合中的部分卷积及线性层使用半精度矩阵乘法。实验参数 `--flow-scale 0.5` 会改变光流搜索分辨率，宽高需补齐到 128 倍数，1080p 用 1920×1152。使用该模式需单独验证相对原倍率的画质。

转换器在同一常量区中按 FP32 字节去重，重复的网格、全零张量和滤波器只保留一份。SeedVR2 的 `FUITVK02` 图在各批上传指令间共享常量区，另保存大矩阵的原文件编号和字节范围。启动时只读映射两份原始权重并校验 SHA-256，按需把矩阵分批上传，多个网格位置共用一份权重。运行期间请保持源文件不变。不同分块和帧数的图可共用同一个 `weights` 目录。对于 BasicVSR++ 残差块，只有导出时证实中间激活由下一层独占，才可将它直接写入下一层的半精度输入区。SeedVR2 单帧图利用首帧重复的特性合并时间卷积核，直接从共享的 QKV 投影计算各注意力头的归一化。多帧图保留完整时间卷积。设备仍需容纳激活、常量、在用矩阵和临时缓冲。图格式处于开发阶段，转换器与运行时请配套使用。

## SeedVR2 跨分块复用

显存缓存和 STSR 可独立工作。不带 `--stsr` 时所有分块仍执行完整模型，适合测全算基线。启用 `--stsr` 后，仅需刷新的分块参加本次推理，跨块共享权重，不共享画面特征。

单帧图与五帧图的时间范围不同。五帧图把相邻帧一起交给模型，输出原有的五个时刻，窗口之间不传递隐藏状态。单帧图每次只接收一个时刻。其 STSR 路径与每个分块上次实际推理时的输入比较。运动轮廓和新显露区域优先重算。对其余候选按 32×32 输入区域估计变化，结合局部亮度范围和上次模型新增的细节强度，最多再刷新一个分块。排序只用当前输入和已有参考。

### 单帧 SeedVR2 与轻量超分混合

`--stsr --seed-no-base` 保留时域复用并改用双线性底图，不使用辅助网络的内容筛选。`--seed-no-host-cache` 可独立关闭未驻留矩阵的第二级主存缓存，不改变模型或判据。全算可省略 `--stsr`。五帧图不能配置单帧辅助模型。

单帧图开启 STSR 后，每帧先用 Vulkan 轻量超分生成完整的 2× 底图。每个分块保存 Seed 推理与同一时刻底图的差异。复用时把可信差异加到**当前帧**的底图，失焦或近平坦区域只保留轻量超分的输出。全帧绕过 Seed 时仍有一次初始化开销，连续绕过时不再读写整帧差异缓存。

用 `--stsr-base` 指向支持 2× 的 `SR01` 包（`.vksr` 或 `.compact`）。省略时，统一图读取相对路径 `../Compact/MoeSR-50K.vksr`，旧 `.tvk` 图读取同目录的 `seed-base.compact`。缺失或不兼容时直接报错。可选原生 2× 的 MoeSR 50K，也可用 RealESR AnimeVideoV3 的 4× 包以 2× 输出。离线打包沿用 `tools/prepare.py`。推理时两个 Vulkan 网络各加载一次，使用同一适配器。关闭 STSR 可直接运行未经筛选的 Seed 全算，此时不需要轻量模型。

```powershell
python tools/prepare.py .\realesr-animevideov3.pth
$hash = (Get-FileHash .\realesr-animevideov3.pth).Hash.ToLowerInvariant()
$cache = if ($env:FUI_WEIGHT_CACHE) { $env:FUI_WEIGHT_CACHE } else { ".\cache\weights" }
& $exe --input video.mkv --model "$d\seed-e4-256.tvk" --precision fp16 --depth 12 --stsr --stsr-base "$cache\$hash.compact" --stsr-threshold 28 --scene-threshold 0.16 > mixed.y4m
```

`src/reuse/content.rs` 先按三色通道范围筛出近纯色帧，再以 32×32 输入单元检查亮度、色度、线条两侧对比和多种间距的亮度变化。边框处只有成片过渡且内侧平缓才忽略缩放产生的边缘。字幕会中断所在列的黑边判断。切镜和首帧也做空间筛选。分块失焦时只移除该块的旧差异，重新清晰时强制推理。

设置 `FUI_PROFILE=1` 后，用 `SeedVR2 base_us` 查看轻量模型单帧耗时。`SeedVR2 bypass=… route=…` 从左到右、从上到下标明每块的选择。`B` 只用当前帧底图，`S` 重新推理 Seed，`R` 复用可信的 Seed 差异。分块之间有重叠，块数不能直接换成像素面积。

重叠处分别检查各块的来源，只移除发生变化的旧细节。对几乎静止的区域，只衰减相对周围像素的局部亮度波动，保留整体明暗变化。暗线位移的绝对亮度变化可能很小，暗部会更早放弃旧轮廓。需要补回线条时，使用该块上次真实推理的亮度残差拟合局部滤波系数，在当前输入上重建四个子像素。复用结果不回写为新参考。输入持续有变化的细节随未更新的时长提高重算优先级，完全重复的输入不因等待而刷新。

`--stsr-threshold` 设置输入变化的容忍程度，数值越高通常重算越多。该参数不等于输出 PSNR。对比时保持同一份权重、窗口、分块与种子，分别运行全算和复用。短片应计入冷启动，并单列分块运算和文件写出时间。

- 对 FP8 图，`--precision fp16` 选择 W8A16 运算。预排的投影仍以 8 位存储，每次只在工作组内解包当前片段，以 FP32 累加，先应用行缩放再加偏置。无需原生 FP8 指令。启动设置 `FUI_PROFILE=1` 可在标准错误中核对首次权重上传字节数和每批实际追加上传量。
- 支持 `VK_EXT_memory_budget` 的独显优先为工作区分配空间，预留桌面余量后用剩余预算常驻矩阵。初始化时用上传缓冲复制到设备本地显存，权重页无需映射到 CPU。未常驻的投影矩阵在系统内存预算内只重排一次。其余矩阵按需从原始权重映射上传。设备不提供预算信息时保留原分批上传路径。
- 新导出的图记录 Transformer 激活区范围。支持协作矩阵的独显配合 `--precision fp16` 可让多个分块按层共用上传结果。编码按正序、解码按逆序使用重叠工作区，最终按网格原顺序融合。旧图仍可加载，重新导出小图即可启用紧凑的多分块布局，无需重新下载权重。
- 启动日志中的 `SeedVR2 cache` 给出常驻页和每批的上传量，`host panels` 给出系统内存中预先重排的矩阵大小，`tiles per upload` 给出每批可容纳的分块数。最后一批可能不足。显存紧张时可用进程环境变量 `FUI_SEED_CACHE_MIB` 限制常驻页的 MiB 数，设为 0 可禁用常驻页。`FUI_SEED_BATCH=1` 可单独关闭跨块批处理。取消变量即可恢复自动选择。

## 验收口径

整帧对照须使用与 `src/video.rs` 一致的解码路径。对 BT.709 有限范围 YUV，保留 `zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le` 和输出端的 `-threads:v 2`，再按 `to_rgb` 转平面 RGB。本机 FFmpeg 在省略输出线程设置时会改变部分色度样本。建议先核对输入张量，再比较模型输出。

编码前与同权重、输入、分辨率、色彩、采样和帧时刻的 CPU PyTorch 实现比较。按每张输出的所有 RGB 样本用 FP64 累加平方误差，PSNR = −10 log₁₀(MSE)，相同记为正无穷。补帧只比较生成帧。任一帧低于 60 dB 时对照程序返回失败。STSR 加速与同一输入的 Vulkan 全算对照，要求整段 PSNR ≥ 50 dB 且平均 VMAF V1 2160 1d5h ≥ 95。单帧 PSNR 低于 30 dB 或 VMAF 低于 70 时复核对应画面，存在明显重影、破损等异常的档位不通过。编码前使用无损留样，编码后把成品解码并对照同一份全算参考。两者统一 BT.709 有限范围。PSNR 按原尺寸 12 位 YUV 4:4:4 的全部有效帧和三平面统一计算均方误差后再换算为 dB，VMAF 输入统一到 3840×2160 的 10 位 YUV 4:2:0。补帧只取生成帧，剔除切镜复制对。

调速时以含读写的 FPS 和后续帧 VMAF 画出前沿。只从后续帧统计中排除预先确定的片段起点和切镜首帧，速度、总体 PSNR 和全段均分均保留这些帧。另列第 5 百分位、最低值、最弱连续窗口，以及每个镜头头尾的分数变化。纯色和失焦分块可能主动舍弃模型生成的纹理。额外使用相同空间筛选、全部入选分块逐帧推理的参考来隔离时序误差，逐帧核查推理数与跳过数之和等于总数。原生全算对照单独保留。35 dB 是快速探索下限，复核移动轮廓和眼睛等局部时也要看未触发低分线的帧。
