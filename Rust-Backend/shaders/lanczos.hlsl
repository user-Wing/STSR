//!HOOK MAIN
//!BIND HOOKED
//!WIDTH HOOKED.w 2 *
Texture2D<float4> src : register(t0);
cbuffer Info:register(b0){float width,height;};
float4 main(float4 pos:SV_Position):SV_Target {
    int2 p = int2(pos.xy);
    int phase = p.x & 1;
    p.x >>= 1;
    int sign = phase * 2 - 1;
    int2 size = int2(width,height);
    float4 sum = 0;
    static const float coeff[6] = {0.0301122854, -0.1332746355, 0.8927707741, 0.2710105683, -0.0679972630, 0.0073782709};
    [unroll] for(int j=0;j<6;j++){
        int2 q = p;
        q.x += (j-2)*sign;
        q = max(q,-q-1);
        q = min(q,2*size-q-1);
        sum += coeff[j] * src.Load(int3(q,0));
    }
    return sum;
}
//!HOOK MAIN
//!BIND HOOKED
//!HEIGHT HOOKED.h 2 *
Texture2D<float4> src : register(t0);
cbuffer Info:register(b0){float width,height;};
float4 main(float4 pos:SV_Position):SV_Target {
    int2 p = int2(pos.xy);
    int phase = p.y & 1;
    p.y >>= 1;
    int sign = phase * 2 - 1;
    int2 size = int2(width,height);
    float4 sum = 0;
    static const float coeff[6] = {0.0301122854, -0.1332746355, 0.8927707741, 0.2710105683, -0.0679972630, 0.0073782709};
    [unroll] for(int j=0;j<6;j++){
        int2 q = p;
        q.y += (j-2)*sign;
        q = max(q,-q-1);
        q = min(q,2*size-q-1);
        sum += coeff[j] * src.Load(int3(q,0));
    }
    return sum;
}
