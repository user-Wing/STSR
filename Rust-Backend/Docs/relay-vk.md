# RelayVSR 离线 4× 超分

独立 Rust 实验程序，使用 [RelayVSR 推理代码](https://github.com/kopperx/RelayVSR/tree/a9c72a88f4c68c3df31f315ea8972feba640e3d0) 的双端参考流程。仅完成构建和权重静态检查。尚未启动 Vulkan 推理、验证精度或测量资源占用。没有接入 enhance CLI 或 STSR 变化区域复用。

## 构建与封装

在本目录使用 Rust 1.98 和 Vulkan SDK 的 glslc，编译器可通过 GLSLC 指定。封装使用 Python 3.11+ 标准库。请先把[指定版本的两份权重](https://huggingface.co/kopper/RelayVSR/tree/751954dc8adf34aa1d636a39fc548b9089703c85)放在 weights 下，并创建空目录 vulkan。

```text
cargo build --release --locked
python pack.py weights/flash.safetensors vulkan
python pack.py weights/wan.safetensors vulkan
target/release/relay-vk check vulkan
```

Windows x64 版需要 MSVC 运行库（VCRUNTIME140.dll）。部署时携带对应平台的程序和两个 .rvk 文件，目标机需安装 Vulkan 驱动。check 在创建 Vulkan 实例前返回，仅核对包的 SHA-256。程序锁定这两份权重。文件头为 RELAYVK1、小端 u64 索引字节数、UTF-8 JSON 索引。数据区起点和张量偏移按 256 字节对齐，偏移相对数据区。保留 Wan BF16 与 Flash F32 原始位模式，不含设备地址或驱动缓存。面向小端平台，当前仅构建 Windows x64。

## 离线输入与输出

```text
relay-vk run WEIGHTS WIDTH HEIGHT INPUT.rgb48le OUTPUT.rgb48le [NOISE.f32le]
```

输入为可随机读取的整帧文件，RGB 全范围、小端、每通道 16 位、行紧密排列。输出必须为新文件，宽高各放大 4 倍，帧数不变，无音频或时间戳。输入边缘复制至 8 的倍数，结果裁回。Flash 网格最多 65535 个 token，计算为 ceil(W/4) × ceil(H/4)，其中 W 和 H 已补边。960×540 输入可容纳，1920×1080 输入超限。

默认噪声使用固定种子的 Box–Muller 采样，与官方随机数序列不同。对照时须提供同一份 FP32 小端噪声，按关键帧顺序连续写入 H/4 × W/4 × 48 的 HWC 数据。首帧起每隔 15 帧取端点，尾帧补齐，不重复取样。以相同噪声和 FP32 参考在有损编码前比较，模型迁移验收需 PSNR ≥ 60 dB。

## 实现与资源

- src/main.rs 负责文件、噪声和窗口。重叠帧参与历史更新，只输出一次。
- src/wan.rs 处理 30 层 Wan、四个关键帧的 KV 和单步采样。src/flash.rs 处理 10 层 Flash、双端参考、前一帧历史和像素重建。
- src/ops.rs 按层读取权重。src/gpu.rs 调用 linear.comp 和 attention.comp，执行 FP32 矩阵乘、展开后的卷积乘积和注意力。BF16 权重按位展开到 FP32。归一化、RoPE、激活、像素变换和缓存管理在 CPU 侧完成。
- 需要 Vulkan 计算队列、128 MiB 存储缓冲区范围和主机可见的一致性内存。四个 128 MiB 缓冲区仅是计算工作区。Wan 的 FP32 KV 在系统内存中，960×540 输入时四帧缓存理论值约 22.4 GiB，另需 Flash、临时张量和系统内存。高分辨率有内存压力，尚无实测峰值。

上游代码采用 Apache-2.0，权重及第三方组件遵循各自许可。
