# STSR v5 证据：解码极限、GPU仿射、阈值曲线、VMAF与目标差距

> **最终达标证据**：`final_target.json`、`final_quiet4424_t36_gpu_psnr.json`、`final_quiet4424_t36_vmafx_v1_4k_1d5h.json`、`final_quiet4424_t34_*`。选定安静详尽60秒窗 `seek4424s`，T36总体PSNR49.721dB/逐帧平均51.882/min41.136（0帧<40），含分析窗口后端速度30.28×，VMAFx AUTO模型 `vmaf_v1.0.16_1d5h_2160` 均值93.61/最低60.35。T34备选速度33.37×、PSNR48.433/min40.146、VMAFx均值92.03/最低53.30。详见 `../../STSR-v5-final.md`。旧VMAF0.6.1数据已作废。

完整报告见 [`../../STSR-v5.md`](../../STSR-v5.md)。

- `decode_bench.json` / `tools/bench_decode.py`：HEVC 1080p 10-bit多后端解码与raw pipe极限（software627fps、d3d11va710、d3d12va696、vulkan652、amf596；gray10 pipe~191-205fps，受~800MB/s Windows pipe限制）。
- `grayscale_analysis.md`：规划只用Y但输出/验收完整YUV的代码证据与MSE占比（固定片色度占5.84%/6.99%，VCB有限帧10.49%）。
- `official_svt_inkplane_notes.md`：官方 SVT-AV2 master `263896a` 的HME/RDO/亚像素源码阅读与InkPlane快照限制。
- `sweep_curve.csv` / `sweep_summary.json`：五部VCB 10-bit动画各`seek120s` 30秒、阈值0–40的逐片和均值PSNR、物理工作比例、均值插值（38→10.54dB、39→15.38、40→18.29、45→29.27；30–37低于最小平均可达值）。
- `vmaf_summary.json`：Liz故事30秒 T0/T28 的 `vmaf_v0.6.1` 与 `vmaf_4k_v0.6.1` 结果；T0虽算术PSNR均值40.745但VMAF均值68.72/谐波4.82，VMAF4K75.10/14.12；T28默认83.94/67.68、4K90.06/84.77。
- `measurements.json`：全部指标、最终目标失败边界、清理记录。

最终目标（Liz 1分钟稳健40dB+30×+VMAF）**未达成**：1分钟首窗T28 NUL处理66.36s、含写盘70.32s对基线1046.96s约14.9–15.8×，总体PSNR27.757dB、599/1440帧<30；故事30秒T0为20.4×、算术PSNR均值40.745但总体26.606、VMAF差、最低PSNR11.98；T28故事30秒约17.7–18.1×、算术46.41、总体36.60、最低23.35。没有候选同时满足所有条件。
