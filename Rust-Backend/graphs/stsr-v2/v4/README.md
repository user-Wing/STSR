# STSR v4 证据：硬件10-bit预处理、窗口化长片流水线、35 dB 质量档

- `measurements.json`：汇总指标、硬件解码链、固定片/VCB各窗口实测、SVT-AV2 阅读与 GPU 边界。
- `plan_t28.json` / `stage2_t28_nul.json` / `quality_t28.json|csv`：当前默认（阈值28）。
  - 预处理 build_plan 2.613–2.649 s（墙钟2.766–2.807 s）；
  - stage2 13.137 s = 29.155 fps（对全帧非复用1.562 fps约18.66×）；
  - 复用97.306%，计算帧85，全复用298，warp 91，anchor 5，rects 689，物理工作4.973%；
  - 总体PSNR 33.961 dB、平均逐帧35.665 dB、最低30.488 dB、0帧<30 dB，平均SSIM-Y 0.96965。
- `plan_t30.json` / `stage2_t30_nul.json` / `quality_t30.json|csv`：更高质量档，平均37.285 dB、总体35.572 dB、最低30.488 dB，stage2 26.487 fps（16.96×）。
- `window48_fixed.json` / `window48_quality.json|csv`：固定片48帧窗口模式，处理5.842 s，首窗暴露0.927 s，对非复用基线总体37.35 dB/平均41.09 dB/最低34.35 dB。
- `vcb300_stream48.json`、`vcb900_stream48.json`、`vcb1800_stream48.json`：VCB Liz to Aoi Tori 1080p10bit 前缀真实运行；
  - 300帧：处理12.688 s / 23.64fps；规划累计1.894 s；首窗暴露0.797 s = 6.283%；
  - 900帧：处理35.955 s / 25.03fps；规划累计3.991 s；首窗暴露0.763 s = 2.121%；
  - 1800帧：处理83.405 s / 21.58fps；规划累计6.615 s；首窗暴露0.751 s = 0.900%；
  - 129,624帧全片未实跑；按1800帧吞吐外推约6001 s、首窗暴露约0.0125%。
- 没有 VCB 全片非复用 PSNR 对照；没有完成新的 Vulkan 规划器。详见 `../../STSR.md`。
- 大体积参考/测试 P010 已全部删除，仅保留本目录 JSON/CSV/计划。
