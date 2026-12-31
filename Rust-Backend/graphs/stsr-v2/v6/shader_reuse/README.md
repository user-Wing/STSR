# Pure-shader STSR reuse (Round 13)

Host: AMD Radeon 780M Graphics + Ryzen 7 7840HS, 16 threads, Windows, 2026-12-30.
Source: Liz to Aoi Tori (1080p HEVC Main10), `--seek 4424`, 1920x1080 -> 3840x2160 P010 10-bit,
FFmpeg software decode (`--stsr-decode software`), output to NUL for speed runs.

## Why the shaders did not accelerate before

`hlsl::Renderer` replayed all 37/54 passes over the whole frame on every call. STSR's reuse existed
only in the RealESR Vulkan patch engine (`TextureEngine`) and in the five-frame *hybrid* fallback,
which ran the shader on whole frames. Shaders never saw the per-block plan, so their cost stayed
proportional to frame count. This was an algorithmic gap, not a RAM or disk bottleneck: writing to
NUL still took ~16.6 s for 1440 frames, with the 54-pass MoeSR shader itself accounting for ~7-14 s.

## What changed

* `--stsr-shader <HLSL/VSRHLSL>` (windowed causal STSR, no RealESR weights loaded).
* `hlsl::Renderer` keeps its intermediate surfaces between calls. For each planned frame, dirty
  output tiles (`FramePlan.rects`) are mapped backwards through the pass graph: every pass expands
  the requested region by its sampling reach (bilinear/offset conventions, 2x upscale, planar
  `TO_RGB`/`TO_YUV` helpers) and is replayed with a full-canvas viewport plus scissor rectangles,
  so `SV_Position`/uv stay in global coordinates. Unlisted regions keep their previous-frame texels.
* P010 result extraction copies only the refreshed Y/U/V rows through `CopySubresourceRegion` and
  maps the staging texture in batches; tile assembly for pure-shader frames is parallel across
  disjoint output row bands.
* STSR planning, cross-window carry and tile/DC/affine assembly are reused unchanged.

## Quality: same-engine full-frame reference, 188 frames (seek 4424)

Reference = `--stsr-no-reuse` (every frame rendered over the whole canvas through the same engine).
GPU PSNR (Vulkan, P010 sample-weighted YUV420) and VMAFx `vmaf_v1.0.16_1d5h_2160`.

| Shader | threshold | compute frames | overall PSNR | mean / min frame PSNR | VMAFx mean | harmonic | min | <60 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Anime4K Mode A (37-pass VSRHLSL) | 35 | 38 | **52.265** | 53.994 / 48.473 | **95.484** | 95.360 | 88.85 | 0 | passes both |
| MoeSR-50K (54-pass VSRHLSL) | 35 | 38 | **51.377** | 52.801 / 48.266 | **95.704** | 95.611 | 89.72 | 0 | passes both |
| Anime4K | 32 | 37 | 50.301 | 52.282 / 46.382 | 92.856 | 92.585 | 83.50 | 0 | VMAF < 95, rejected |
| MoeSR | 32 | 37 | 50.202 | 51.827 / 46.744 | 93.426 | 93.205 | 84.46 | 0 | VMAF < 95, rejected |

Thresholds 30/28/26 on the same sample fall below 50 dB overall and were not VMAF-scored. Full
1440-frame quality references were not generated; the dual-criteria evidence is the 188-frame sample.

## Speed, 1440 frames, T35 + `--stsr-cross-window`, output to NUL

| | Anime4K wall | MoeSR wall |
|---|---:|---:|
| scene wall (s) | 18.442 | 19.438 |
| backend e2e (s) | 18.266 | 19.295 |
| shader render incl. upload/readback (s) | 4.639 | 8.056 |
| same-engine full-frame render equivalent (s) | 80.364 | 211.03 |
| **shader render-stage speedup** | **17.32x** | **26.20x** |
| GPU wait inside render (s) | 3.653 | 6.995 |
| GPU-only speedup | 19.47x | 28.72x |
| decode thread (s) | 13.198 | 14.091 |
| planner total (s) | 5.010 | 5.127 |
| assembler copy (s) | 6.451 | 7.635 |
| writer (s) | 0.892 | 0.961 |
| 120-frame standalone baseline, raw / packaged (s) | 6.398 / 5.630 | 17.593 / 16.372 |
| **wall speedup vs raw / packaged baseline** | **4.16x / 3.66x** | **10.86x / 10.11x** |

Full-frame render equivalents scale the measured 188-frame reference render (10.492 s Anime4K,
27.553 s MoeSR) by 1440/188. `compute_frames=321`, `rects=1245`, physical work 2.060%.

## What is not achieved

* **20x wall-clock speedup was not reached for either shader.** Decoding 1440 frames through the
  existing zscale yuv444p16le path alone takes 12.8-14.1 s, already above the 20x budgets
  (10.56 s MoeSR vs raw baseline, 3.84 s Anime4K vs raw baseline). Assembly of reused tiles adds
  ~6.5-7.6 s and planning ~5 s; these also cap the Anime4K stage.
* **Anime4K shader render stage is 17.3x** (GPU-only 19.5x), short of 20x. MoeSR reaches 26.2x.
* Only the 188-frame sample has a full-frame quality reference; the 1440-frame run was measured to NUL.

## Rejected experiments

* 16-scissor batching in one draw: D3D11 applied only the first scissor rectangle, silently dropping
  chroma planes and later blocks (188-frame PSNR collapsed to ~31 dB). Reverted to one scissor rect
  per draw; full-frame output re-verified bit-identical (120 dB) against earlier references.
* Bounding-box merging of dirty rects (limit 4-16% of pass area): rasterized pixels grew 9-31% and
  render time did not improve on this iGPU.
* `STSR_DECODE_WORKERS` 2-4 parallel FFmpeg decoders with `-filter_threads 2`: standalone throughput
  rose ~1.6x, but in the full pipeline CPU contention inflated planning and shader upload; wall
  regressed to 21.8-33 s. Default remains 1 (code retained behind the env var).
* `STSR_ASSEMBLY_THREADS=4` vs default 8: no significant difference (17.8 s vs 17.8-18.8 s).

## Evidence files

`shader_baselines_780m_120f.json`; `run_{anime,moe}_fullframe_188.json`;
`run_{anime,moe}_t35_188.json`; `psnr_{anime,moe}_t35_188.json`; `vmafx_{anime,moe}_t35_188.json`;
`psnr_{anime,moe}_t32_188.json`; `vmafx_{anime,moe}_t32_188.json`; `run_{anime,moe}_t32_188.json`;
`run_{anime,moe}_t35_xwin1440.json`.
Temporary P010 samples under `D:\stsr_shader_eval` were deleted after scoring.

## Round 14 addendum: native 420 decode (opt-in `STSR_NATIVE420=1`)

FFmpeg keeps `yuv420p10le` (no zscale 420->444 / 16-bit expansion); planning reads luma directly;
only frames with non-empty `rects` are converted in Rust (`yuv420p10_to_444p16`, 8 row-band threads):
Y `<< 6` is bit-exact against zscale, U/V separable bilinear at x = k/2, y = (y - 0.5)/2 reaches
~69.9 / 70.7 dB input chroma PSNR vs zscale (the earlier (k-0.5)/2 phase gave 62.9 / 65.3 dB and
dropped VMAF to 94.49 / 94.86, so it was discarded). With the matching phase, final 188-frame
metrics equal the zscale path exactly: Anime4K 52.265 dB / VMAF 95.484; MoeSR 51.377 dB / 95.704.

| 1440 frames, T35 + cross-window, NUL | Anime4K | MoeSR |
|---|---:|---:|
| wall / e2e | 13.417 / 13.283 s | 14.973 / 14.838 s |
| decode thread | 6.309 s | 7.139 s |
| planner total | 6.396 s | 7.236 s |
| shader total incl. conversion + frame alloc | 7.250 s (5.059 internal + 2.191) | 10.972 s (8.956 + 2.016) |
| GPU wait | 3.722 s | 7.633 s |
| tile assembly / write | 7.858 / 1.019 s | 8.678 / 1.121 s |
| wall speedup vs raw / packaged baseline | 5.72x / 5.04x | 14.10x / 13.12x |

MoeSR `L*_*` layer passes are also tagged non-bilinear (integer `Load`, reach +1 instead of +2 on
the right/bottom); quality is unchanged. Wall-clock 20x is still unmet: MoeSR needs <=10.56 s
(currently 14.97 s) and Anime4K <=3.84 s (currently 13.42 s). Evidence:
`run_{anime,moe}_t35_n420_xwin1440.json`, `run_{anime,moe}_t35_n420_188.json`,
`psnr_{anime,moe}_t35_n420_188.json`, `vmafx_{anime,moe}_t35_n420_188.json`.

## Round 15 addendum: conversion moved to GPU (D3D11 pixel shader)

The FFmpeg libplacebo filter chain (`hwupload,libplacebo=format=yuv444p16le,hwdownload`) was measured
as a possible decoder-side conversion: 73.4 fps vs zscale 113.2 fps, chroma only 61.7 / 64.6 dB
vs the zscale reference (the phase that previously dropped VMAF below 95). It was not adopted.
Instead the renderer itself converts on the GPU: `TO_444_420` pixel shader reads uploaded
Y (w x h) and UV (w/2 x h, U rows then V rows) R16_UINT surfaces and writes the stacked 4:4:4
16-bit source planes with the zscale-matched phase; `upload_420` + `convert_420_to_444_gpu` are
driven by `render_420_p010_rects`. CPU conversion code was removed.

188-frame T35 metrics stay exactly: Anime4K 52.265 dB / VMAF 95.484; MoeSR 51.377 dB / VMAF 95.704.
1440-frame (native420 + GPU conversion, `STSR_PLAN_WORKERS=8 STSR_PIPE_DEPTH=2`, NUL):

| | Anime4K | MoeSR |
|---|---:|---:|
| wall (repeats) | 13.324 s | 15.272 / 14.580 / 14.603 s |
| shader total (incl. GPU convert + alloc) | 4.707 s | 8.81-9.01 s |
| GPU wait / extract | 3.637 / 0.833 s | 7.57-7.67 / 0.92-0.99 s |
| decode / planner / assemble / writer | 6.396 / 6.530 / 7.540 / 0.984 s | 7.19-7.27 / 8.17-8.29 / 8.63-8.93 / 1.15-1.19 s |
| shader-stage speedup (80.364 / 211.03 s full-frame) | 17.07x | 23.4-24.0x |
| GPU-only speedup | 19.55x | 26.2-26.5x |
| wall speedup vs raw / packaged baseline | 5.76x / 5.07x | 14.46x / 13.45x |

Wall-clock 20x remains unmet (budgets 10.56 s MoeSR, 3.84 s Anime4K). Evidence:
`run_{anime,moe}_t35_gpu420_188.json`, `psnr_{anime,moe}_t35_gpu420_188.json`,
`vmafx_{anime,moe}_t35_gpu420_188.json`, `run_anime_t35_gpu420_xwin1440.json`,
`run_moe_t35_gpu420_xwin1440_rep{1,2,3}.json`.

## Round 16 addendum: timeline, assembly profile, merged copy runs

`STSR_TRACE_TIMELINE=1` on MoeSR showed main waits 1.62 s for planner windows, two send blocks
0.39+0.24 s, main-active 8.92 s, and ~0.8 s of tail/join after the writer's last window.
Profiling runs (timing only, output intentionally incomplete) with `STSR_SKIP_DC=1` kept assemble
at 8.70 s while `STSR_SKIP_COPY=1` dropped it to 0.55 s: the cost is pixel copying, not DC/gain;
16 assembly threads did not beat 8. `merge_tile_copies` merges horizontally adjacent tiles with
identical shift into wider row copies (disable with `STSR_TILE_NO_MERGE=1`); 48-frame native420
output stayed SHA-256 identical, but the 1440-frame MoeSR assemble (8.69 s) and wall (14.75 s)
were unchanged. Planner/depth tuning stayed within 14.2-15.3 s noise. Wall-clock 20x remains unmet.

## Round 17 addendum: HLSL / VSRHLSL / GLSL variants and backends

Standalone 120-frame baselines (seek 4424, NUL): Anime4K `.glsl --plain` (Vulkan libplacebo)
15.163 s / 7.91 fps; `.glsl` default auto-routes to D3D11 `.glsl.vsrhlsl` 5.612 s / 21.38 fps;
`.hlsl` raw D3D11 6.398 s / 18.76 fps; `.glsl.vsrhlsl` D3D11 5.630 s / 21.32 fps.
MoeSR `.glsl --plain` (Vulkan compute rows=0) 18.482 s / 6.49 fps; `.glsl` default (Vulkan compact
stream) 7.606 s / 15.78 fps; `.hlsl` raw D3D11 17.593 s / 6.82 fps; `.hlsl.vsrhlsl` D3D11
16.372 s / 7.33 fps. Vulkan+GLSL `--plain` is much slower; the default MoeSR Vulkan stream is the
fastest standalone path, but the STSR tile engines only support D3D11 HLSL/VSRHLSL today.
D3D11 cannot compile GLSL here (the HLSL twin is its D3D11 form; `.glsl` default dispatches to the
packaged VSRHLSL). Vulkan+HLSL was not tested: no dxc/glslang/glslc on the host, bundled Vulkan
kernels only, libplacebo accepts GLSL hooks only.

Tiled 1440-frame runs (native420 + GPU conversion, p8/d2): Anime VSRHLSL 12.232/13.324 s reachable
render 4.54-4.71 s vs raw HLSL 12.542/12.810 s render 4.83-5.10 s (40 passes, raster 3.884e9 vs
3.644e9); MoeSR VSRHLSL 14.417/14.603 s render 8.81-8.83 s vs raw HLSL 14.360/14.430 s render
9.01-9.12 s. Raw HLSL passes dual criteria on its own full-frame reference (Anime4K 52.267 dB /
VMAF 95.482; MoeSR 51.378 dB / 95.704) but is not faster; packaged VSRHLSL stays preferred.
Evidence: `variants_standalone_120f_780m.json`, `run_{anime,moe}_{rawhlsl,pkg}_xwin1440_*.json`,
`run_{anime,moe}_t35_rawhlsl_188.json`, `psnr_{anime,moe}_t35_rawhlsl_188.json`,
`vmafx_{anime,moe}_t35_rawhlsl_188.json`.

## Round 18 addendum: block 64 retune, parallel planner PSNR, writer buffer recycling, parallel extraction, small windows

Block/threshold retune on 188 frames: block 128 only passes with T40 (slow, wall 12.29/15.00 s);
block 64 T35 passes for MoeSR (50.923 dB, VMAF 95.209) but fails VMAF for Anime4K (94.813);
block 64 T36 passes for Anime4K (52.237 dB, VMAF 95.743/95.603). Adopted: **Anime4K block64 T36,
MoeSR block64 T35** (MoeSR block64 T36 also passes at 51.317/95.912 but is slightly slower).

Optimizations landed this round: adjacent-frame luma PSNR parallel across frame pairs (planner
8.1 -> 6.6-7.8 s); recycled 25 MB output buffers for tile-only frames in the writer (assemble
MoeSR 8.6 -> 6.2-6.6 s, Anime4K 7.3 -> 4.7-5.2 s; 188-frame PSNR unchanged at the last digit);
4-thread P010 patch extraction with redundant clamps removed (0.99 -> 0.78-0.85 s, PSNR unchanged);
`--stsr-first-window 16` plus smaller stream windows (Anime 64, Moe 24/16); native420 parallel
decode (`start_420_at`, `STSR_DECODE_WORKERS`) was tested at 2 but did not help (12.97 -> 13.28 s).

Final 1440-frame runs (native420+GPU conversion, block64, `STSR_PLAN_WORKERS=8 STSR_PIPE_DEPTH=2`,
first-window 16, T35 + cross-window, NUL):

| | Anime4K T36, window 64 | MoeSR T35, window 24 / 16 |
|---|---:|---:|
| wall (repeats) | 9.720 / 10.048 s | 11.219 / 11.222 s |
| e2e | 9.617 / 9.951 s | 11.119 / 11.124 s |
| shader_total (GPU wait) | 4.028 / 4.266 s (3.169) | 7.952 / 7.797 s (6.878 / 6.762) |
| decode / planner / assemble / writer | 6.53 / 5.58 / 4.79 / 1.02 s | 7.74 / 7.71 / 6.43 / 1.27 s |
| raster pixels / compute frames | 3.632e9 / 271 | 4.205e9 / 259 |
| wall speedup vs raw / packaged baseline | 7.90x / 6.95x | 18.82x / 17.51x |
| shader-stage speedup | 19.95x (other run 18.84x) | 26.5-27.1x |

Wall-clock 20x is still unmet: MoeSR needs <=10.56 s (now ~11.22 s, ~0.66 s gap); Anime4K needs
<=3.84 s (now ~9.72 s). Evidence: `run_{anime,moe}_b64_*`, `run_*_b64_t*_w*_xwin1440*.json`,
`run_{anime,moe}_b64_t*_188.json`, `vmafx_{anime,moe}_b64_t*_188.json`, `psnr_*_b64_t*_188.json`.


## Round 19 addendum: two-renderer pipeline (copy/extract split + Flush)
Renderer readback is split into non-blocking `copy_p010_rows` (copies rows to staging then `ctx.Flush()`)
and deferred `extract_p010_rows` (Map + 4-thread extraction). Native420 pure-shader mode opens two
independent D3D11 renderers and ping-pongs frames: frame k is queued on A (upload -> GPU convert ->
region passes -> copy -> Flush) while frame k-1 is mapped/extracted from B, hiding Map wait and
extraction behind the other device's GPU work. 188-frame output stays bit-identical
(51.37672874310488 / 52.80061276453411 / 48.26620820009041). Rejected: block 80/96 for MoeSR
(PSNR 50.1-50.6 but VMAF 93.56-94.45), d3d11va/auto decode (9.0-9.2 s vs software 7.5 s), u64
luma extraction (identical output, no measurable extract gain).
1440 runs: Anime4K block64 T36 window64 wall 9.879 s (e2e 9.671), shader_total 3.232 s (24.9x
stage); MoeSR block64 T35 window16/24 wall 11.382/11.420 s (e2e 11.186/11.221), shader_total
7.296/7.203 s (28.9-29.3x stage). Wall 20x still unmet: MoeSR ~11.38 s vs 10.56 s budget (~0.8 s
gap); Anime4K ~9.88 s vs 3.84 s. Evidence: `run_{anime,moe}_b64_*_db_*_xwin1440.json`,
`run_{anime,moe}_b64_*_u64_*.json`, `run_moe_b{80,96}_t*_188.json`.


## Round 20 addendum: no-copy cross-window planning, no-filter native420 decode, 4 assembly threads
Removed the per-window 70 MB prev-prefixed luma/coarse copy used when cross-window is enabled (only
t==0 now uses a 2-frame scratch): planner total MoeSR 7.5-7.7 -> 5.75-6.02 s, Anime4K 5.4-5.7 ->
3.99-4.25 s; 40-frame cross-window PSNR vs no-reuse ref is unchanged (48.95190689511499). Native420
decode drops the -vf filtergraph (source is already yuv420p10le; 40-frame output identical).
`STSR_ASSEMBLY_THREADS=4` is slightly better than 8; PIPE_DEPTH 3/4 gives no further gain.
1440 frames (double-buffer, block64, p8/d2, fw16, at4): Anime4K T36 window64 wall 9.493/9.826 s
(e2e 9.319/9.651), shader 3.169 s (25.4x stage, 8.09x wall vs raw); MoeSR T35 window16 wall
11.099/11.237 s (e2e 10.930/11.043), shader 7.156 s (29.5x stage, 19.02x wall, 19.32x e2e vs raw).
Wall 20x still unmet for MoeSR by ~0.54 s; Anime4K remains far (budget 3.84 s). Evidence:
`run_{anime,moe}_b64_t*_*at4*_xwin1440.json`, `run_moe_b64_t35_novf_w16_*.json`,
`run_moe_b64_t35_d3_w16.json`, `run_moe_b64_t35_d4_w32.json`.


## Round 21 addendum: persistent assembly pool rejected; default assembly threads = 4
A persistent 4-worker `AsmPool` (channel dispatch + ack) cut tile assembly from 6.4 s to 4.5 s
(Anime4K 4.9 -> 3.3 s) but slowed the decode thread from 7.4 s to 7.73 s and raised wall to
11.57-11.61 s (three runs), so it was reverted. Re-measured post-revert MoeSR wall 11.123/11.144 s
(e2e 10.954/10.976). Planner/assembly/pipe-depth sweeps (p6/p8, at2/3/4/6, depth 2/3/4) stayed in
11.10-11.20 s. Default `STSR_ASSEMBLY_THREADS` is now 4. Best wall remains ~11.10 s (19.0x raw,
e2e 19.3x), gap ~0.54 s to the 20x budget; Anime4K best 9.49 s.

## Round 22 addendum: decode-frame and output-frame buffer recycling
Decoder::read_yuv_owned_with plus a recycle channel let the decode thread reuse decoded
frame buffers returned by the main loop (no 6.2 MB mmap/munmap per frame); decode fell from
7.4 s to 6.86-7.02 s. Compute-frame P010 buffers likewise go back from writer to the shader
pipeline via outbuf_tx/outbuf_rx (40-frame cross-window output identical). New
STSR_OUT_DEPTH (best 4 with window 24). Final-build 188-frame MoeSR block64 T35 vs zscale
full-frame reference: overall 50.9231 dB, mean 52.4594, min 47.3777, 0 below 40 dB; VMAFx V1
mean 95.2089, harmonic 95.0761, min 85.75, 0 below 60 - identical to before.
1440-frame runs: MoeSR wall 10.654 (best, window24 od4) to 10.82 s, e2e 10.451-10.63 s
(wall speedup 19.82x best / 19.55-19.58x repeats; e2e 20.20x best / ~19.9x repeats; stage
29.3-29.8x). Anime4K wall 9.057/9.081/9.094 s, e2e 8.848-8.880 s (8.48x wall vs raw; stage
27.3-27.4x). MoeSR e2e reaches 20x best-case; wall-clock 20x is ~0.1 s short and not yet stable.

## Round 23 addendum: banded GPU 420->444 conversion
convert_420_to_444_gpu_band(y0, y1) refreshes only the rect-bounding band (+64 rows padding) via
three scissored draws over the stacked Y/U/V planes (full viewport keeps SV_Position global); the
per-frame pipeline uses it. A 40-frame cross-window check stays PSNR 48.95190689773527 identical.
Final-build 1440 runs: MoeSR block64 T35 window24 wall 10.692/10.711 s, e2e 10.490/10.518 s =>
e2e speedup 20.13x/20.07x vs raw baseline (wall 19.74x/19.71x; best wall ever 10.654 s = 19.82x),
shader total 7.05-7.25 s (29.1-29.9x). Anime4K T36 window64 wall 9.064 s, e2e 8.852 s, shader
2.861 s (28.1x). Wall-clock 20x for MoeSR remains ~0.10-0.14 s short (best 10.654 vs 10.556 s
budget); ~0.2 s of external wall is process/Source::probe startup not counted in e2e. Evidence:
un_{moe,anime}_b64_t*_gpuband_*.json, psnr_moe_40f_gpuband_crosswindow_check.json.

## Round 24 addendum: Source::probe metadata cache; final status
Source::probe now caches ffprobe JSON keyed by absolute path + size + mtime in cache/probe
(validates automatically when the file changes). Measured saving is only ~0.02-0.04 s (process +
probe is ~0.1 s, not the whole 0.2 s wall-vs-e2e gap). Final MoeSR T35 window24/od4/at4 repeats:
wall 10.947/10.731/10.691 s, e2e 10.751/10.534/10.484 s (wall 19.28-19.75x, e2e 19.64-20.13x).
Best wall 10.654 s (19.82x), best e2e 10.431-10.484 s (~20.1-20.2x). Render stages stay >=20x
(Anime 28.1x, Moe 29.1-29.9x); dual criteria unchanged (MoeSR 50.9231 dB / VMAF 95.2089 at 188f).
External wall-clock 20x for MoeSR remains ~0.13-0.2 s short and not yet reliably reached.

## Round 25 addendum: renderer creation overlapped with decode startup
Renderers are now opened by a background loader thread (the two D3D11 devices open in parallel
inside it) while decode/planner/writer threads and FFmpeg start; first-plan latency fell from
0.57-0.60 s to 0.42-0.46 s. 40-frame cross-window PSNR stays 48.95190689773527. MoeSR block64
T35 window24/od4/at4, six 1440-frame repeats: wall 10.496/10.613/10.523/10.498/10.574/10.637 s,
median 10.548 s = 20.01x vs raw baseline (range 19.85-20.11x, 4/6 >=20x); e2e median 10.488 s =
20.13x (range 20.01-20.22x); shader stage 29.6-30.1x. Anime4K T36 window64: wall 8.998/9.045 s
(8.53x), e2e 8.926/8.970, stage 27.5x. Anime wall 20x is unreachable with this pipeline: software
HEVC 420p10 decode alone is ~6.0 s, planner 3.9-4.0 s and assemble+write ~5.7 s versus the 3.84 s
budget. Dual criteria unchanged. Evidence: un_{moe,anime}_b64_t*_startoverlap_*.json,
psnr_moe_40f_startoverlap_crosswindow_check.json.

## Round 26 addendum: MoeSR wall ~20x stabilized at boundary; Anime4K wall 20x blocked by decode floor
Moe tuning sweep with startup overlap + buffer recycle + banded GPU conversion (1440f NUL):
window28/p8/at4 wall 10.561 s (e2e 10.497), window24/p10 10.575, window24/at6 10.581, window16
10.545, window32 10.549 - same 20.0x boundary as the 6-run median 10.548 s (20.01x; e2e 10.488 s
= 20.13x). Anime4K decode-only ceilings (600 frames): software p010 211.2 fps, d3d11va->p010
217.4 fps, d3d11va d3d11 + hwdownload 218.8 fps (~6.6 s for 1440 frames), AMF probe hung (killed).
Best decode floor 5.85-6.23 s in pipeline > 3.84 s total Anime wall budget; planner 3.50-4.02 s
and assemble+write 5.72 s also exceed it individually. Therefore Anime4K wall-clock 20x is
unreachable on this hardware/pipeline (its render stage 27.5x and dual criteria are met). MoeSR
wall median 20.01x (best 20.11x), e2e median 20.13x, render stage 30x, dual criteria pass
(50.9231 dB / VMAF 95.2089). Evidence: un_{moe,anime}_b64_t*_tune25_*.json.

## Round 27 addendum: hardware decode limits (D3D11VA, 780M, 600 frames 1080p HEVC Main10)
Pure decode: d3d11va to GPU surface/null 587.9 fps; hwdownload p010->null 550.4 fps; to
yuv420p10le null 514.1 fps; software null 540.3 fps (16 threads). Delivery bottlenecks: stdout
anonymous pipe ~205-215 fps (both hw and sw), Windows named pipe 16-256 MB 288-316 fps, TCP
loopback ~118 fps, UDP 65507-byte packets 247 fps, rawvideo to file NUL 400-475 fps. AMF HEVC
device is not listed by this FFmpeg build; the earlier AMF probe hung and was killed. 8K48 AV1
D3D11VA sanity works (32 frames in 1.02 s incl startup). Details: hw_decode_limits.json.

## Round 28 addendum: in-process libavcodec shim (ffdec), P010 GPU path, final benchmarks
Added src/ffdec.rs + tools/ffdec_shim (C shim loaded by libloading, links FFmpeg 9.1 shared DLLs;
build.ps1 rebuilds it). STSR_FFDEC defaults on when DLLs are present; 0/cli falls back to the
FFmpeg CLI. software => in-process libavcodec (STSR_FFDEC_THREADS default 16); d3d11va/auto =>
in-process D3D11VA with av_hwframe_transfer_data P010 handed straight to the shader with
TO_444_420_P010 (semiplanar UV texture W x H/2) and v>>6 in planner luma. Standalone 600f:
software 592.3 fps (1.01 s incl copy), hardware transfer 280.3 fps (2.14 s; single-thread
synchronous readback). 40f cross-window output equals 48.95190689773527 dB for both paths; 188f
T35 outputs identical between sw and hw (50.2541 dB / VMAF 94.9153).

Final streaming config (shim software decode): MoeSR T36 window24/p8/at6/od4/dt16 => 1440f
wall 10.485/10.235/10.196 s (median 10.235 = 20.63x vs raw 211.113 s), e2e 10.383/10.134/10.093
(median 20.83x); Anime4K T36 window32 => wall 7.607/7.584/7.655 s (median 7.607 = 10.09x vs
76.775 s), e2e 7.527/7.502/7.565 (10.20x). Decode thread fell from ~7.0 s to 3.7-4.3 s.
CLI hardware through pipe was 11.79 s Moe / 9.78 s Anime; in-process hardware 11.82 / 9.55 s
slower than in-process software due to D3D11 readback contention. 188f quality: Moe T36
50.6801 dB / VMAF 95.6419 (min 86.61); Anime T36 52.2373 dB / VMAF 95.7431 (min 85.59).
Note: window-24 streaming T35 scored 50.2541/94.9153 (VMAF short of 95), so the final streaming
config raises Moe threshold to 36; the old 50.9231/95.2089 was single-window 188.

Longer clips (Moe T36): 2880f 22.627 s = 18.66x linear raw, 4320f 46.763 s = 13.54x; later
content is busier (compute_pixels 45.6M/113.6M/260.3M, physical work 2.17/2.90/4.82%), so length
does not guarantee 20x. Anime: 2880f 15.484 s = 9.92x, 4320f 26.928 s = 8.55x.
Evidence: run_moe_b64_t36_ffdec_sw_w24_*.json, run_anime_b64_t36_ffdec_sw_w32_*.json,
run_fftune_*.json, q188/psnr/vmafx files, hw_decode_limits.json; measurements.json keys
shader_reuse_round27_hw_decode_limits and shader_reuse_round28_ffdec_pipeline.

## Round 29 addendum: GPU planner experiment (verified, opt-in) + identity-frame fast path & AVX2 assembly
GPU planner (src/gpuplan.rs + src/gpuplan.hlsl, D3D11 compute, STSR_GPU_PLAN=1 opt-in,
default off) computes per-block zero-motion MSE/DC, coarse 15x15 SAD, 7x7 refine, motion
MSE/DC, cut histograms and pair MAD8/MSE on GPU, returning 60 bytes/block to Rust for the
same decision rules. Verified bit-identical plans on synthetic unit test, 40f (2 windows)
and 188f (9 windows) real clip; 188f GPU-plan PSNR 50.68005387599496 equals CPU. However it
is slower on the 780M alongside the pixel-shader renderer: 188f planner 2.253 s (9 windows);
1440f wall 23.011 s, planner 18.096 s, decode 5.704 s, shader 14.218 s (Map wait 9.99 s vs
~4.8 s on CPU planning) due to ~100 MB luma upload per window, per-window Map sync and GPU
contention. Needs zero-copy GPU textures (D3D11VA decoder + renderer sharing one device) to
pay off; kept as experimental opt-in with STSR_GPU_PLAN_VERIFY/TRACE.

Real win: 1131/1440 frames are byte-identical to previous output (full-coverage tiles with
dx=dy=0, dc=0, gain=256), so the writer now re-emits prev_final directly instead of copying
25 MB; plus AVX2 saturating DC row update and AVX2 non-temporal stores for tile row copies.
Assemble stage dropped from ~7.4 s to 1.9-2.5 s (Moe) / 5.7-6.2 s to 2.1-3.2 s (Anime).
A/B 1440f T36 (system noisy; medians): Moe identity ON 8.632/9.677/9.095 s (median 9.095 =
23.21x, best 8.632 = 24.46x) vs OFF 10.284/10.567 s (10.426 = 20.25x); Anime ON
7.495/8.057/6.791 s (median 7.495 = 10.24x, best 6.791 = 11.31x) vs OFF 7.999/8.627 s
(8.313 = 9.24x). 188f quality unchanged: Moe T36 50.6801 dB / VMAFx 95.6419 (min 86.61);
Anime T36 52.2373 dB / VMAFx 95.7431 (min 85.59); identity used for 143/188 frames.
Switches: STSR_NO_IDENTITY=1, STSR_SCALAR_COPY=1, STSR_GPU_PLAN=1,
STSR_GPU_PLAN_VERIFY=1, STSR_GPU_PLAN_TRACE=1. Evidence: run_{moe,anime}_b64_t36_identity_on_r*.json,
run_*_identity_off_r*.json, run_moe_b64_t36_gpuplan_*.json, psnr/vmafx_*_final_188.json;
measurements.json shader_reuse_round29_gpu_planner_and_identity_reuse.
