// Wave matrix layout adapted from user-Wing/VS-Renderer-GUI (MIT, VS-Renderer-LICENSE.txt).
#include <dx/linalg.h>
using namespace dx::linalg;

#define ROOT "RootConstants(num32BitConstants=7,b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Shape : register(b0) { uint width, height, layer, last, depth, layoutId, firstRow; }
ByteAddressBuffer frame : register(t0);
ByteAddressBuffer weights : register(t1);
ByteAddressBuffer params : register(t2);
RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);
RWByteAddressBuffer outputFrame : register(u2);
static const uint C = CHANNELS;
uint row(uint y) {
#if CHANNELS==32
    return (y==0 || y==height+1) ? 64 : (y-1)&63;
#else
    return y;
#endif
}
uint offset(uint2 p) { return (row(p.y+1)*(width+2)+p.x+1)*C*2; }
float3 inputRgb(uint2 p) {
    uint i = p.y*width+p.x, n=width*height;
    float3 yuv = float3(frame.Load<uint16_t>(2*i), frame.Load<uint16_t>(2*(i+n)), frame.Load<uint16_t>(2*(i+2*n)));
    float3 z=(yuv-float3(4096,32768,32768))/float3(56064,57344,57344);
    float3 rgb=float3(z.x+1.5748*z.z,z.x-.18732427*z.y-.46812427*z.z,z.x+1.8556*z.y);
    return C==64 ? saturate(rgb) : rgb;
}

groupshared float3 samples[54];
[RootSignature(ROOT)]
[numthreads(16,C/4,1)]
void head(uint3 id:SV_GroupID, uint t:SV_GroupIndex) {
    id.y+=firstRow;
    if(t<54) {
        uint2 q=uint2(id.x*16+t%18,id.y+t/18)-1;
        samples[t]=all(q<uint2(width,height)) ? inputRgb(q) : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint col=t/(C/4), c=(t*4)%C;
    float4 v=params.Load<float4>(c*4);
    [unroll]for(uint k=0;k<9;k++){
        float3 a=samples[col+k%3+18*(k/3)];
        [unroll]for(uint i=0;i<3;i++)
            v=mad(a[i],float4(weights.Load<half4>(((k*C+i)*C+c)*2)),v);
    }
    v=max(v,0)+min(v,0)*params.Load<float4>((16*C+c)*4);
    dst.Store<half4>(offset(uint2(id.x*16+col,id.y))+c*2,half4(v));
}

using A=Matrix<ComponentType::F16,16,16,MatrixUse::A,MatrixScope::Wave>;
using B=Matrix<ComponentType::F16,16,16,MatrixUse::B,MatrixScope::Wave>;
using D=Matrix<ComponentType::F32,16,16,MatrixUse::Accumulator,MatrixScope::Wave>;
[RootSignature(ROOT)]
[WaveSize(32)]
[numthreads(32,1,1)]
void conv(uint3 g:SV_GroupID) {
    uint x=g.x*16,y=g.y*ROWS+firstRow, c=g.z*GROUPS*16;
    D acc[ROWS][GROUPS];
    [unroll]for(uint i=0;i<ROWS;i++)[unroll]for(uint j=0;j<GROUPS;j++)acc[i][j]=D::Splat(0.0);
#if CHANNELS == 32
    [unroll]for(uint k=0;k<9;k++)[unroll]for(uint h=0;h<C;h+=16){
        B w[GROUPS];
        [unroll]for(uint j=0;j<GROUPS;j++)
            w[j]=B::Load(weights,2*(((layer*9+k)*C+h)*C+c+j*16),2*C,MatrixLayout::RowMajor);
        [unroll]for(uint i=0;i<ROWS;i++){
            uint at=row(y+i+k/3)*(width+2)+x+k%3;
            A a=A::Load(src,2*(at*C+h),2*C,MatrixLayout::RowMajor);
            [unroll]for(uint j=0;j<GROUPS;j++)acc[i][j].MultiplyAccumulate(a,w[j]);
        }
    }
#else
    // 每列采样 ROWS+2 行，复用相邻输出行的输入矩阵。
    [unroll]for(uint dx=0;dx<3;dx++)[unroll]for(uint h=0;h<C;h+=16){
        A a[ROWS+2];
        [unroll]for(uint i=0;i<ROWS+2;i++){
            uint at=(y+i)*(width+2)+x+dx;
            a[i]=A::Load(src,2*(at*C+h),2*C,MatrixLayout::RowMajor);
        }
        [unroll]for(uint dy=0;dy<3;dy++)[unroll]for(uint j=0;j<GROUPS;j++){
            B b=B::Load(weights,2*(((layer*9+3*dy+dx)*C+h)*C+c+j*16),2*C,MatrixLayout::RowMajor);
            [unroll]for(uint i=0;i<ROWS;i++)acc[i][j].MultiplyAccumulate(a[i+dy],b);
        }
    }
#endif
    [unroll]for(uint i=0;i<ROWS;i++)[unroll]for(uint j=0;j<GROUPS;j++){
        D d=acc[i][j];
        [unroll]for(uint n=0;n<8;n++){
            uint b=(layer*32*C+c+j*16+d.GetCoordinate(n).y)*4;
            float v=d.Get(n)+params.Load<float>(b);
            if(layer!=last)v=max(v,0)+min(v,0)*params.Load<float>(b+64*C);
            d.Set(n,v);
        }
        d.Cast<ComponentType::F16>().Store(dst,offset(uint2(x,y+i))+2*(c+j*16),2*C,MatrixLayout::RowMajor);
    }
}

float3 color(float3 v) {
    float y=dot(v,float3(.2126,.7152,.0722));
    return float3(16+219*y,128+(224/1.8556)*(v.b-y),128+(224/1.5748)*(v.r-y));
}
uint2 quantize(float2 v) {
    uint m=1u<<(depth-8);
    return uint2(round(clamp(v*m,0,256*m-1)));
}
void store2(uint index, float2 v) {
    uint2 a=quantize(v)<<(layoutId==1?6:0);
    outputFrame.Store(index*2,a.x|(a.y<<16));
}
// One workgroup reconstructs a 64 x 16 block plus the one-pixel bicubic border.
groupshared float3 block[66*18];
[RootSignature(ROOT)]
[numthreads(16,4,1)]
void tail(uint3 t:SV_DispatchThreadID,uint3 gid:SV_GroupID,uint tid:SV_GroupIndex) {
    t.y+=firstRow;
    float3 v[4];
#if CHANNELS == 32
    uint at=offset(t.xy);
    float4 r=src.Load<half4>(at),g=src.Load<half4>(at+8),b=src.Load<half4>(at+16);
    float3 a=inputRgb(t.xy);
    [unroll]for(uint k=0;k<4;k++)v[k]=color(a+float3(r[k],g[k],b[k]));
#else
    [loop]for(uint n=tid;n<66*18;n+=64){
        int2 q=int2(gid.xy*uint2(64,16))+int2(n%66,n/66)-1;
        uint2 uv=uint2(clamp(q,int2(0,0),int2(4*width-1,4*height-1)));
        uint a=offset(uv/4)+2*(uv.x%4+4*(uv.y%4));
        block[n]=inputRgb(uv/4)+float3(src.Load<half>(a),src.Load<half>(a+32),src.Load<half>(a+64));
    }
    GroupMemoryBarrierWithGroupSync();
    static const float w[4]={-3./32,19./32,19./32,-3./32};
    [unroll]for(uint k=0;k<4;k++){
        uint base=(tid/16*4+2*(k/2))*66+tid%16*4+2*(k%2);
        float3 z=0;
        [unroll]for(int i=0;i<4;i++)[unroll]for(int j=0;j<4;j++)
            z+=block[base+i*66+j]*(w[i]*w[j]);
        v[k]=color(z);
    }
#endif
    uint ix=4*t.y*width+2*t.x,n=4*width*height;
    if(layoutId==2) {
        [unroll]for(uint k=0;k<4;k++) {
            uint3 code=uint3(round(clamp(v[k].yxz*16,0,4095)))<<4;
            outputFrame.Store2(8*(ix+2*width*(k/2)+k%2),uint2(code.x|(code.y<<16),code.z|0xfff00000u));
        }
        return;
    }
    [unroll]for(uint i=0;i<2;i++){
        uint a=ix+2*width*i;
        store2(a,float2(v[i*2].x,v[i*2+1].x));
        if(layoutId==0){
            store2(a+n,float2(v[i*2].y,v[i*2+1].y));
            store2(a+2*n,float2(v[i*2].z,v[i*2+1].z));
        }
    }
    if(layoutId==1)store2(n+2*(t.y*width+t.x),.25*(v[0]+v[1]+v[2]+v[3]).yz);
}
