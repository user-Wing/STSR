# Param-Bin 模型迁移与核验

本机共 22 组 `.param` 与 `.bin` 文件。21 组生成 RGB 图像，另 1 组 `EfficientNet-SceneDetect` 输出场景分类，不作为超分或降噪模型。

## 离线准备与复测

在 `Rust-Backend` 目录使用 PowerShell 7。需要本机 VideoEnhancer 随带的 Python、NumPy、ONNX、NCNN、PyTorch，测试时还需要 FFmpeg、编译后的 `enhance.exe` 及其图运行库。下面的命令使用本机模型目录和程序默认缓存。

```powershell
$ve = 'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer'
$py = Join-Path $ve 'python\python\python.exe'
$all = Get-ChildItem "$ve\models\Param-Bin" -Recurse -Filter '*.param' |
    Where-Object BaseName -NotMatch '^EfficientNet' | Select-Object -ExpandProperty FullName
$compact = $all | Where-Object { [IO.Path]::GetFileName($_) -match 'Compact|AnimeVideoV3|General' }
& $py -B tools\prepare.py @compact
& $py -B tools\export_ncnn.py --verify .\target\release\enhance.exe @all
```

- **8 组 Compact** 用 `prepare.py` 生成 Vulkan 权重包。已有权重包时，`export_ncnn.py --verify` 直接用原 `.param` 调用内核复测。10 和 12 位默认使用混合精度，16 位用 FP32。
- **13 组其他网络** 用 `export_ncnn.py` 从每组原始文件独立重建 128×128 的静态 FP32 ONNX 模型。启用 `--verify` 后先用 Rust 逐档测试，三档都通过才替换缓存。单独转换也可将 `@all` 换成一个 `.param` 或 `.bin` 路径。省略 `--verify` 仅导出，不表示精度通过。
- 运行时 `--model` 仍传原 `.param` 或 `.bin`，两者必须同名同目录。缓存键覆盖两份文件的内容。转换器只接受浮点卷积权重，遇到 INT8 标记或无法识别的算子会报错。Nomos8k 的 `×255` 是浮点缩放，全程没有 8 位取整。
- Waifu2x 按有效卷积边界每侧复制 7 个像素，得到精确的 2× 尺寸。CUGAN 原始负填充会使本机 NCNN 参考进程退出，因此参考实现仅在内存中用对应的 `Crop` 替换负填充，导出图用 `Slice` 保留相同边界。不修改用户源文件。

## 2026-12-26 单帧验收

Radeon 780M。输入是 FFmpeg `testsrc2` 的首帧，128×128、12 位 4:4:4、BT.709 有限范围，经 FFV1 无损保存后解码至 16 位。对照为 NCNN 1.0.20261020 的 CPU 浮点推理，关闭 FP16、INT8 和 Winograd。对两路输出按同一规则转换为目标位深，在编码前计算三个 YUV 平面所有样本的合并均方差。PSNR 的峰值为 `2^位深 − 1`，门槛为 60 dB。另已从 21 个原始 `.param` 路径各启动一次 16 位出帧核对缓存命中。

| 模型 | 10 位 dB | 12 位 dB | 16 位 dB |
|---|---:|---:|---:|
| AnimeJaNai-V2-2x-Compact-36K | 76.350 | 82.347 | 118.984 |
| AnimeJaNai-V3-2x-HD-Sharp1-Compact-430K | 79.699 | 85.720 | 123.170 |
| AniSD-DC-SPAN-2x-92500 | 97.693 | 103.658 | 115.424 |
| CUGAN-Conservative-2x | 95.352 | 101.583 | 113.303 |
| DenoiseH264-SuperUltraCompact-1x-float16 | 78.546 | 84.079 | 122.207 |
| DnCNN-ColorBlind-1x | 92.342 | 99.476 | 110.869 |
| ModernSpanimation-V2-2x | 98.662 | 104.042 | 116.089 |
| Nomos8k-span-otf-4x-medium | 89.322 | 93.492 | 95.311 |
| Nomos8k-span-otf-4x-strong | 88.577 | 92.268 | 93.920 |
| OpenProteus-Compact-i2-2x-70K | 77.640 | 83.562 | 121.823 |
| RealESRGAN-AnimeVideoV3-2x | 73.375 | 78.976 | 118.017 |
| RealESRGAN-AnimeVideoV3-3x | 73.470 | 79.265 | 112.947 |
| RealESRGAN-AnimeVideoV3-4x | 73.588 | 79.475 | 118.651 |
| RealESRGAN-General-x4v3 | 71.206 | 76.740 | 116.510 |
| RealESRGAN-x4plus-Anime-4x | 95.830 | 102.365 | 114.400 |
| Waifu2x-2x | 104.103 | 107.622 | 117.438 |
| Waifu2x-Noise0-2x | 100.581 | 107.119 | 112.181 |
| Waifu2x-Noise1-2x | 99.516 | 108.846 | 117.287 |
| Waifu2x-Noise2-2x | 101.373 | 107.257 | 117.162 |
| Waifu2x-Noise3-2x | 102.342 | 102.801 | 115.344 |
| Waifu2x-Photo-2x | 100.123 | 107.699 | 116.297 |

本次共 63 档单块输出达到 60 dB，10、12、16 位最小值分别为 71.206、76.74、93.92 dB。没有据此认定多块大图或长片通过。CUGAN 的全局池化、RealESRGAN-x4plus 的长感受野等会使分块结果与整帧存在额外差异，部署前应在实际分辨率复测接缝。
