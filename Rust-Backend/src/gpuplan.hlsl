cbuffer Info : register(b0) {
    uint W;
    uint H;
    uint CW;
    uint CH;
    uint Block;
    int Radius;
    uint Frames;
    uint Carry;
    uint P010;
    uint DoMSE;
    uint Nx;
    uint Ny;
    uint Slices;
    float SearchMseFactor;
    uint Pad1;
    uint Pad2;
};
Texture2DArray<uint> Luma : register(t0);
StructuredBuffer<uint2> Pairs : register(t1);
StructuredBuffer<uint> Coarse : register(t2);

uint sample_luma(int x, int y, int slice) {
    uint v = Luma.Load(int4(x, y, slice, 0));
    int code = P010 != 0 ? int(v >> 6) : int(v);
    int e = ((code - 64) * 1023 + 438) / 876;
    return uint(clamp(e, 0, 1023));
}

// Quarter-resolution point-sampled luma (same phase as make_coarse_sampled).
RWStructuredBuffer<uint> CoarseOut : register(u0);

[numthreads(256,1,1)]
void coarse_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x * 256 + gtid.x;
    uint total = Slices * CW * CH;
    if (idx >= total) return;
    uint slice = idx / (CW * CH);
    uint rem = idx % (CW * CH);
    int y = int(rem / CW) * 4;
    int x = int(rem % CW) * 4;
    CoarseOut[idx] = sample_luma(x, y, int(slice));
}

struct BlockOut {
    uint mse0;
    uint mse_motion;
    int dx;
    int dy;
    uint flags;
    int z_bma; uint z_sx; uint z_sy; uint z_sxx; uint z_sxy;
    int m_bma; uint m_sx; uint m_sy; uint m_sxx; uint m_sxy;
};
RWStructuredBuffer<BlockOut> Blocks : register(u0);

// One warp (32 lanes) per 64x64 block. Eight warps share a 256-thread group.
// Shared arrays are indexed by warp-in-group [0..7].
groupshared uint su[8][16];
groupshared int si[8][4];
groupshared uint ssad[8][32];
groupshared uint sidx[8][32];

[numthreads(256,1,1)]
void blocks_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint warp = tid >> 5;
    uint lane = tid & 31;
    uint block_idx = gid.x * 8 + warp;
    uint total = Frames * Nx * Ny;
    bool valid = block_idx < total;
    if (lane == 0) {
        for (int k = 0; k < 16; ++k) su[warp][k] = 0;
        si[warp][0] = 0;
        si[warp][1] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint frame = 0, bidx = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0, bw = 0, bh = 0, n = 0;
    int slice = 0;
    if (valid) {
        frame = block_idx / (Nx * Ny);
        bidx = block_idx % (Nx * Ny);
        int bx = int(bidx % Nx), by = int(bidx / Nx);
        x0 = bx * int(Block); y0 = by * int(Block);
        x1 = min(x0 + int(Block), int(W)); y1 = min(y0 + int(Block), int(H));
        bw = x1 - x0; bh = y1 - y0; n = bw * bh;
        slice = int(frame) + int(Carry);
    }
    bool has_slice = valid && slice >= 1;
    if (has_slice) {
        uint l_mse = 0, l_sx = 0, l_sy = 0, l_sxx = 0, l_sxy = 0;
        int l_bma = 0;
        for (int p = int(lane); p < n; p += 32) {
            int yy = p / bw;
            int xx = p - yy * bw;
            int a = int(sample_luma(x0 + xx, y0 + yy, slice));
            int b = int(sample_luma(x0 + xx, y0 + yy, slice - 1));
            int d = a - b;
            l_mse += uint(d * d);
            l_bma += d;
            l_sx += uint(b); l_sy += uint(a);
            l_sxx += uint(b * b); l_sxy += uint(b * a);
        }
        InterlockedAdd(su[warp][0], l_mse);
        InterlockedAdd(su[warp][1], l_sx);
        InterlockedAdd(su[warp][2], l_sy);
        InterlockedAdd(su[warp][3], l_sxx);
        InterlockedAdd(su[warp][4], l_sxy);
        InterlockedAdd(si[warp][0], l_bma);
    }
    GroupMemoryBarrierWithGroupSync();

    // Static/high-PSNR blocks skip motion search just like the CPU planner.
    // SearchMseFactor carries a small guard band so every block the CPU would
    // search is searched; extra results are ignored by the CPU decision step.
    bool need_search = has_slice && Radius > 0 &&
                       float(su[warp][0]) > float(n) * SearchMseFactor;
    uint local_sad = 0xFFFFFFFFu, local_idx = 0xFFFFFFFFu;
    if (need_search) {
        int sr = Radius / 4 + 1;
        int side = 2 * sr + 1;
        int ncand = side * side;
        int qx0 = x0 / 4, qy0 = y0 / 4;
        int qx1 = min(x1 / 4, int(CW)), qy1 = min(y1 / 4, int(CH));
        if (qx1 > qx0 && qy1 > qy0) {
            for (int c = int(lane); c < ncand; c += 32) {
                int dx = c % side - sr;
                int dy = c / side - sr;
                if (abs(dx * 4) > Radius || abs(dy * 4) > Radius) continue;
                if (qx0 + dx < 0 || qx1 - 1 + dx >= int(CW) ||
                    qy0 + dy < 0 || qy1 - 1 + dy >= int(CH)) continue;
                int base_s = slice * int(CW * CH);
                int base_p = (slice - 1) * int(CW * CH);
                uint sad = 0;
                for (int y = qy0; y < qy1; ++y) {
                    int row_cur = base_s + y * int(CW);
                    int row_prev = base_p + (y + dy) * int(CW);
                    for (int x = qx0; x < qx1; ++x) {
                        int a = int(Coarse[row_cur + x]);
                        int b = int(Coarse[row_prev + x + dx]);
                        sad += uint(abs(a - b));
                    }
                }
                if (sad < local_sad) { local_sad = sad; local_idx = uint(c); }
            }
        }
    }
    ssad[warp][lane] = local_sad;
    sidx[warp][lane] = local_idx;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint bs = 0xFFFFFFFFu, bi = 0xFFFFFFFFu;
        for (uint k = 0; k < 32; ++k) {
            uint s = ssad[warp][k], ii = sidx[warp][k];
            if (s < bs || (s == bs && ii < bi)) { bs = s; bi = ii; }
        }
        if (bi != 0xFFFFFFFFu) {
            int sr = Radius / 4 + 1;
            int side = 2 * sr + 1;
            su[warp][10] = uint((int(bi % uint(side)) - sr) * 4);
            su[warp][11] = uint((int(bi / uint(side)) - sr) * 4);
            su[warp][15] = 1;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool coarse_ok = need_search && su[warp][15] != 0;
    uint r_sad = 0xFFFFFFFFu, r_idx = 0xFFFFFFFFu;
    if (coarse_ok) {
        int bdx = int(su[warp][10]);
        int bdy = int(su[warp][11]);
        int step = max(bw, bh) / 16;
        if (step < 1) step = 1;
        for (int j = int(lane); j < 49; j += 32) {
            int dx = bdx - 3 + (j % 7);
            int dy = bdy - 3 + (j / 7);
            if (abs(dx) > Radius || abs(dy) > Radius) continue;
            int sx0 = x0 + dx, sy0 = y0 + dy;
            if (sx0 < 0 || sy0 < 0 || sx0 + bw > int(W) || sy0 + bh > int(H)) continue;
            uint sad = 0;
            for (int y = y0; y < y1; y += step) {
                for (int x = x0; x < x1; x += step) {
                    int a = int(sample_luma(x, y, slice));
                    int b = int(sample_luma(sx0 + (x - x0), sy0 + (y - y0), slice - 1));
                    sad += uint(abs(a - b));
                }
            }
            if (sad < r_sad) { r_sad = sad; r_idx = uint(j); }
        }
    }
    ssad[warp][lane] = r_sad;
    sidx[warp][lane] = r_idx;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0 && coarse_ok) {
        uint bs = 0xFFFFFFFFu, bi = 0xFFFFFFFFu;
        for (uint k = 0; k < 32; ++k) {
            uint s = ssad[warp][k], ii = sidx[warp][k];
            if (s < bs || (s == bs && ii < bi)) { bs = s; bi = ii; }
        }
        if (bi != 0xFFFFFFFFu) {
            int bdx = int(su[warp][10]);
            int bdy = int(su[warp][11]);
            su[warp][12] = uint(bdx - 3 + int(bi % 7));
            su[warp][13] = uint(bdy - 3 + int(bi / 7));
            su[warp][14] = 1;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (need_search && su[warp][14] == 1) {
        int dx = int(su[warp][12]);
        int dy = int(su[warp][13]);
        uint l_mse = 0, l_sx = 0, l_sy = 0, l_sxx = 0, l_sxy = 0;
        int l_bma = 0;
        for (int p = int(lane); p < n; p += 32) {
            int yy = p / bw;
            int xx = p - yy * bw;
            int a = int(sample_luma(x0 + xx, y0 + yy, slice));
            int b = int(sample_luma(x0 + xx + dx, y0 + yy + dy, slice - 1));
            int d = a - b;
            l_mse += uint(d * d);
            l_bma += d;
            l_sx += uint(b); l_sy += uint(a);
            l_sxx += uint(b * b); l_sxy += uint(b * a);
        }
        InterlockedAdd(su[warp][5], l_mse);
        InterlockedAdd(su[warp][6], l_sx);
        InterlockedAdd(su[warp][7], l_sy);
        InterlockedAdd(su[warp][8], l_sxx);
        InterlockedAdd(su[warp][9], l_sxy);
        InterlockedAdd(si[warp][1], l_bma);
    }
    GroupMemoryBarrierWithGroupSync();

    if (valid && lane == 0) {
        BlockOut o;
        o.mse0 = su[warp][0];
        o.mse_motion = su[warp][5];
        o.dx = int(su[warp][12]);
        o.dy = int(su[warp][13]);
        o.flags = (has_slice && su[warp][14] == 1) ? 1u : 0u;
        o.z_bma = si[warp][0];
        o.z_sx = su[warp][1];
        o.z_sy = su[warp][2];
        o.z_sxx = su[warp][3];
        o.z_sxy = su[warp][4];
        o.m_bma = si[warp][1];
        o.m_sx = su[warp][6];
        o.m_sy = su[warp][7];
        o.m_sxx = su[warp][8];
        o.m_sxy = su[warp][9];
        Blocks[block_idx] = o;
    }
}

struct CutOut {
    uint hist[32];
    uint mad4;
    uint bright_sum;
    uint bright_count;
};
RWStructuredBuffer<CutOut> Cuts : register(u0);
groupshared uint sh_hist[32];
groupshared uint sh_mad;
groupshared uint sh_bsum;

[numthreads(256,1,1)]
void cuts_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    int slice = int(gid.x);
    if (tid < 32) sh_hist[tid] = 0;
    if (tid == 0) { sh_mad = 0; sh_bsum = 0; }
    GroupMemoryBarrierWithGroupSync();
    uint cols = (W + 3) / 4, rows = (H + 3) / 4;
    uint mad = 0;
    for (uint j = tid; j < cols * rows; j += 256) {
        int x = int(j % cols) * 4, y = int(j / cols) * 4;
        uint v = sample_luma(x, y, slice);
        InterlockedAdd(sh_hist[v >> 5], 1);
        if (slice > 0) {
            uint p = sample_luma(x, y, slice - 1);
            mad += uint(abs(int(v) - int(p)));
        }
    }
    if (mad != 0) InterlockedAdd(sh_mad, mad);
    uint bstep = (W * H) / 16384;
    if (bstep < 1) bstep = 1;
    uint bcount = (W * H + bstep - 1) / bstep;
    uint bsum = 0;
    for (uint j = tid; j < bcount; j += 256) {
        uint i = j * bstep;
        int y = int(i / W), x = int(i % W);
        bsum += sample_luma(x, y, slice);
    }
    if (bsum != 0) InterlockedAdd(sh_bsum, bsum);
    GroupMemoryBarrierWithGroupSync();
    if (tid < 32) Cuts[slice].hist[tid] = sh_hist[tid];
    if (tid == 0) {
        Cuts[slice].mad4 = sh_mad;
        Cuts[slice].bright_sum = sh_bsum;
        Cuts[slice].bright_count = bcount;
    }
}

RWStructuredBuffer<uint> PairMad : register(u0);
RWStructuredBuffer<uint2> PairMse : register(u1);
groupshared uint sh_mad_p[256];
groupshared uint sh_lo[256];
groupshared uint sh_hi[256];

[numthreads(256,1,1)]
void pairs_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint2 pr = Pairs[gid.x];
    int a = int(pr.x), b = int(pr.y);
    uint cols = (W + 7) / 8, rows = (H + 7) / 8;
    uint mad = 0;
    for (uint j = tid; j < cols * rows; j += 256) {
        int x = int(j % cols) * 8, y = int(j / cols) * 8;
        mad += uint(abs(int(sample_luma(x, y, a)) - int(sample_luma(x, y, b))));
    }
    sh_mad_p[tid] = mad;
    sh_lo[tid] = 0;
    sh_hi[tid] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_mad_p[tid] += sh_mad_p[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) PairMad[gid.x] = sh_mad_p[0];
    if (DoMSE != 0) {
        uint lo = 0, hi = 0;
        uint total = W * H;
        for (uint j = tid; j < total; j += 256) {
            int y = int(j / W), x = int(j % W);
            int d = int(sample_luma(x, y, a)) - int(sample_luma(x, y, b));
            uint prod = uint(d * d);
            uint old = lo;
            lo += prod;
            if (lo < old) hi += 1;
        }
        sh_lo[tid] = lo;
        sh_hi[tid] = hi;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                uint old = sh_lo[tid];
                sh_lo[tid] += sh_lo[tid + s];
                if (sh_lo[tid] < old) sh_hi[tid] += 1;
                sh_hi[tid] += sh_hi[tid + s];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0) PairMse[gid.x] = uint2(sh_lo[0], sh_hi[0]);
    }
}
