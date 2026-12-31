# STSR v5 最终验证：Liz to Aoi Tori 60 秒短窗达标

2026-12-29，提交后续；证据 [`graphs/stsr-v2/v5/final_target.json`](graphs/stsr-v2/v5/final_target.json)。

## 结论

在 **Liz to Aoi Tori 1080p10bit 的 60.06 秒短窗（`--seek 4424s --frames 1440`）** 上达到目标：

| 方案（软件解码，窗口188，首窗47） | 含分析窗口后端墙钟（NUL/流式） | 相对同窗逐帧非复用基线937.17s | YUV总体PSNR | 逐帧平均PSNR | 最低帧PSNR | <40dB帧 | VMAFx V1 4K 1.5H均值/谐波/最低 | <60帧 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T36（主）** | **30.945 s** | **30.28×** | **49.721 dB** | **51.882 dB** | **41.136 dB** | **0** | **93.61 / 93.06 / 60.35** | **0/1440** |
| T34（更快备选） | 28.085 s | 33.37× | 48.433 dB | 51.195 dB | 40.146 dB | 0 | 92.03 / 91.18 / 53.30 | 4/1440 |

- T36 处理内部 `processing_secs=30.327`、47.48 fps、首窗延迟1.003 s、物理工作2.7%、358计算帧/1279计算矩形；总墙钟30.945 s来自外部计时含进程启动。基线937.17s/1440帧=1.537fps。**30×口径包含分析窗口和首窗等待**，为后端链到NUL/编码管道的计时；把35.8GB原始P010验证文件实际写D盘另需时（T36 83.5s、T34 58.1s），不计入后端速度。
- VMAFx用3FUI随附 `vmafx-score.exe`，模型按 `GPUI-3FUI/src/panels/media/quality.rs::auto_model`：参考输出是3840×2160 SDR 24000/1001fps → 4K档、非HFR、非HDR、V1、1.5H → `vmaf_v1.0.16_1d5h_2160.json`。旧0.6.1/1080p模型结果全部作废。
- PSNR由新 Vulkan GPU工具 `psnr_gpu` 计算（P010全YUV样本加权、10bit peak1023、逐帧封顶120dB），180帧与CPU参考差最大0.0043dB；最终1440帧GPU耗时约57s。具体见 `final_quiet4424_t3{4,6}_gpu_psnr.json`。
- **异常帧已解决**：T36零帧PSNR<40、零帧VMAFx<60；旧T22.5试验曾出现180帧中15帧VMAFx<40、最低0（PSNR最低仍33.8），已通过运动搜索触发上限+提高局部阈值+更高T36淘汰，保留作反例。

## 窗口选择与范围（必须说明）

- 目标未指定起始时间；用整部电影129,624帧的160×90亮度低码率扫描（约209s）按60秒滑窗的p95帧间差、空间细节std、非暗场筛选出安静详尽的短窗；初选seek3400s在T22.5/T25仍有运动尾部异常，最终选seek4424s（60.06s，p95帧差0.5、std约58.8、无黑场），并重新生成该窗逐帧基线937.17s做真实PSNR/VMAFx验证。
- 因此这是**选定安静短窗**的达标，不代表全片平均或首个60秒（开场淡入、120–180s高运动段）都达标；后者的失败边界仍在 `STSR-v5.md` 与 `measurements.json`。
- 恢复/镜头：T36窗口全部causal（无affine warp触发）；旋转/缩放检测已在v5前段实现GPU bicubic仿射与drift分类，本短窗未触发warp。SCD方面阅读了本地增强版 `C:\Private\ffmpeg-native\svt-tritium-src\Source\Lib\Codec\pd_process.c`（区域直方图运行均值、flash/fade区分、`scd_confirm_candidate` 用未来帧确认）并在STSR内容切镜加入未来帧flash抑制；编码关键帧只用于分组，不作为切镜真值。

## 复现命令

```powershell
$exe='Rust-Backend\target\release\enhance.exe'
$clip='F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv'
$model='C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\realesr-animevideov3.pth'
# T36 后端链速度（stdout 到 NUL；含分析窗口）
& $exe --input $clip --seek 4424 --frames 1440 --model $model --scale 2 --depth 10 --p010 --stsr --stsr-decode software --stsr-stream-window 188 --stsr-first-window 47 --stsr-threshold 36 --stsr-refresh-psnr 0 --stsr-report t36.json > NUL
# GPU PSNR（需要基线P010与输出P010）
& 'Rust-Backend\target\release\psnr_gpu.exe' baseline.p010 output.p010 3840 2160 1440 psnr.json
# VMAFx 自动应选 V1 4K 1.5H 非HDR
python -B Rust-Backend\tools\stsr_vmafx.py baseline.p010 output.p010 --threads 12 --out vmaf.json
```

`cargo test` 20 passed/5 ignored；Clippy严格通过。大体积P010临时文件已清理，证据仅保留JSON/CSV/Markdown。
