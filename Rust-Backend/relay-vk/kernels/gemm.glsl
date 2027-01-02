#include "common.glsl"
#include "matrix.glsl"
layout(local_size_x=32) in;
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Fast {float16_t v[];};
#ifdef DIRECT
// Only after the fragment layout probe. Keep the current 1024-row
// stripe in L2 and write pairs directly from accumulator registers.
layout(buffer_reference,std430,buffer_reference_align=4) buffer Pair{f16vec2 v[];};
void main(){
 int k=a[0],n=a[1],m=a[2],row=0,col=0;
 int gx=int(gl_NumWorkGroups.x),gy=int(gl_NumWorkGroups.y),gid=int(gl_WorkGroupID.x)+gx*int(gl_WorkGroupID.y);
 int group=gid/(gy*32);
 int rows=min(32,gx-group*32);
 row=(group*32+(gid%(gy*32))%rows)*32;
 col=((gid%(gy*32))/rows)*64;
#else
shared float panel[32*64];
void main(){
 int k=a[0],n=a[1],m=a[2],row=int(gl_WorkGroupID.x)*32,col=int(gl_WorkGroupID.y)*64;
#endif
 MD acc[2][4];
 [[unroll]]for(int r=0;r<2;r++)[[unroll]]for(int j=0;j<4;j++)acc[r][j]=MD(0.);
 for(int i=0;i<k;i+=16){
    MA l[2];
    [[unroll]]for(int r=0;r<2;r++)
#ifdef DIRECT
        coopMatLoad(l[r],Fast(ptr[0]).v,(row+16*r)*k+16*i,16,gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(l[r],X,(row+16*r)*k+i*(a[4]==0?1:16),a[4]==0?k:16,gl_CooperativeMatrixLayoutRowMajor);
#endif
    [[unroll]]for(int j=0;j<4;j++){
        MB b;
        int start=min(col+16*j,((n-1)/16)*16);
        coopMatLoad(b,Fast(ptr[1]).v,start*k+i*16,16,gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]]for(int r=0;r<2;r++)acc[r][j]=coopMatMulAdd(l[r],b,acc[r][j]);
    }
 }
#ifdef DIRECT
 int lane=int(gl_LocalInvocationIndex);
 [[unroll]]for(int r=0;r<2;r++)[[unroll]]for(int j=0;j<4;j++){
    [[unroll]]for(int l=0;l<8;l+=2){
        int rr=row+r*16+lane/4+l/4*8;
        int c=col+j*16+lane%4*2+l/2%2*8;
        if(c<n&&rr<m){
            vec2 v=vec2(acc[r][j][l],acc[r][j][l+1]);
            if(ptr[2]!=0)v+=vec2(Pair(ptr[2]).v[c/2]);
            Pair(ptr[7]).v[(rr*n+c)/2]=f16vec2(halfsafe(activate(v.x,a[3])),halfsafe(activate(v.y,a[3])));
        }
    }
 }
#else
 [[unroll]]for(int r=0;r<2;r++)[[unroll]]for(int j=0;j<4;j++)
    coopMatStore(acc[r][j],panel,16*r*64+16*j,64,gl_CooperativeMatrixLayoutRowMajor);
 barrier();
 for(int i=int(gl_LocalInvocationIndex);i<2048;i+=32){
    int r=row+i/64,c=col+i%64;
    if(c<n&&r<m){
        float v=panel[i];
        if(ptr[2]!=0)v+=float(Z[c]);
        D[r*n+c]=halfsafe(activate(v,a[3]));
    }
 }
#endif
}
