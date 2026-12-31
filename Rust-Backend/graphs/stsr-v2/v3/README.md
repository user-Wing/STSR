# STSR v3 证据（30 dB、运动补偿、混合分块）

当前默认（`--stsr-block 32 --stsr-threshold 24 --stsr-motion-radius 24 --stsr-warp-interval 47`）的实测证据：

- `measurements.json`：当前结论、阶段耗时、质量、基线与策略列表汇总。
- `final_plan.json`：预计算的完整计划（version 7，含每帧 dirty rects、混合大小 reuse tiles + 运动向量、漂移镜头 affine `WarpSpec`）。
- `final_stage2.json`：预载计划后的处理链 NUL 计时（11.206 s，34.177 fps）；`final_r24_fastwarp.json` 是同参数另一次 11.135 s 结果。
- `final_integrated.json`：含 17.951 s 离线预处理的端到端 NUL 计时（30.146 s，12.705 fps）。
- `quality_final.json` / `quality_final.csv`：全 383 帧对非复用基线 P010 的 PSNR/SSIM；总体 30.452 dB、平均逐帧 32.563 dB、最低 27.982 dB、225 帧个体<30 dB、SSIM 平均 0.9451。
- `sim_*.json`：运动/锚点间距/age/全局 warp/因果链策略仿真结果（详见 `STSR.md` 第 2 节的 10 组策略对比）。
- `tile_ladder.json`：同 4 帧小分块/大分块/全帧流式墙钟 ladder（tile64 比全帧慢 6.18×）。

大体积无损 P010 与 D 盘临时目录已删除。报告与复现命令见 [`../../STSR.md`](../../STSR.md)。
