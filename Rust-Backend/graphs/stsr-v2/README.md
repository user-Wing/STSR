# STSR 实测证据

## 最新：v5（解码极限 / GPU仿射 / 自适应 / 五动画阈值 / VMAF）

见 [v5/README.md](v5/README.md)、[v5/measurements.json](v5/measurements.json) 与仓库根报告 [../STSR-v5.md](../STSR-v5.md)。

- 解码核：software627fps / d3d11va710 / d3d12va696 / vulkan652 / amf596；1080p gray10 raw pipe仅191–205fps（~800MB/s pipe瓶颈）。
- 五部VCB 10-bit动画×30秒阈值扫描：阈值0–40平均PSNR37.45→50.52dB；均值插值目标38/39/40/45对应阈值10.54/15.38/18.29/29.27dB；目标30–37低于阈值0的最小平均可达值。
- VMAF v1：Liz故事30秒T0均值68.72/谐波4.82，T28均值83.94/谐波67.68；4K模型分别75.10/14.12与90.06/84.77。
- **最终目标未达成**：见 v5 measurements 的 target_attempt 与诚实边界；不把失败包装成通过。

## 当前版本：v4（硬件10-bit预处理 / 窗口化长片 / 35 dB 质量档）

见 [v4/README.md](v4/README.md) 与 [v4/measurements.json](v4/measurements.json)：
- 默认阈值28；build_plan 2.61–2.65 s，进程墙钟2.77–2.81 s；
- stage2 NUL 13.137 s = 29.155 fps，对全帧非复用约18.66×；
- 复用97.306%，85计算帧/298全复用/91仿射warp/5 anchor/689矩形，物理工作4.973%；
- 全片对非复用基线：总体33.961 dB、平均逐帧35.665 dB、最低30.488 dB、0帧<30 dB；
- VCB 10-bit 300/900/1800帧真实运行，首窗暴露预处理占比6.283%→2.121%→0.900%；整片为外推；
- GPU：D3D11VA硬件解码 + Vulkan稀疏RealESR；规划/ECC/运动搜索/CPU warp仍CPU，未完成新的Vulkan规划kernel。

详细架构、SVT-AV2源码阅读、长片流水、GPU现状与复现命令见 [../STSR.md](../STSR.md)。

## 历史版本

- `v3/`：阈值24、旧 CPU 8-bit 预处理17.95 s、stage2 34.177 fps、平均32.56 dB 的30 dB档历史证据（不代表当前默认）。
- `followup/`：首轮/二轮（v2、v2.1）50–60 dB 模式实测、三张多模态对比图与 `compare.html`、tile ladder、`measurements_v21.json`。
- 旧大体积 P010/Y4M 已删除，仅保留小体积 JSON/CSV/图片。
