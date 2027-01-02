#include "common.glsl"
#include "matrix.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Fast {float16_t v[];};
layout(local_size_x=32) in;
// Four lanes share a pair of query rows. Keep Q, the running sum, and
// the weighted value fragments in registers throughout online softmax.
#ifdef DENSE
#define LOAD_MAT(m,slot,b,j,l) coopMatLoad(m,Fast(ptr[slot]).v,base[b]+256*j,16,l)
#else
#define LOAD_MAT(m,slot,b,j,l) coopMatLoad(m,Fast(ptr[slot]).v,base[b]+16*j,DIM,l)
#endif
#define B 4
#define S (DIM/16)
void main(){
 int lane=int(gl_SubgroupInvocationID),head=int(gl_WorkGroupID.y);
 int width=a[0],height=a[1],planes=a[2],heads=a[3],groups=a[4],mode=a[5];
 int qs=heads*DIM;
 int job=int(gl_WorkGroupID.x)+a[8];
 int gx=ptr[3]==0?job:int(Indices(ptr[3]).v[job]);
 int bx=(gx%((width+15)/16))*16,by=gx/((width+15)/16);
 int qbase=(ptr[3]==0?by*width+bx:job*16)*qs+head*DIM;
 int n=width*height;
 int kbase=head/(heads/groups)*a[7]*DIM;
 MA query[S];
 MD outv[S];
 [[unroll]]for(int j=0;j<S;j++){
    coopMatLoad(query[j],X,qbase+16*j,qs,gl_CooperativeMatrixLayoutRowMajor);
    outv[j]=MD(0.);
 }
 ivec2 px=ivec2(bx+lane/4)+ivec2(0,8);
 vec2 peak=vec2(-1.e30),den=vec2(0.);
#ifdef DENSE
 // Each head is a sequence of 16x16 K/V panels. Unused lanes in the
 // final panel contain zeroes and receive a zero softmax weight.
 {
    int blocks=(a[6]+15)/16,segments=blocks;
    int first=0,p=0,y0=0;
    ivec2 left=ivec2(0),right=ivec2(a[6]);
#else
 for(int p=0;p<planes;p++){
    int ww=(mode==2&&p>=2)?24:48,wh=ww;
    int y0=max(0,by-wh/2),y1=min(height,by+wh/2);
    ivec2 left=max(ivec2(0),px-ww/2),right=min(ivec2(width),px+ww/2);
    int first=max(0,bx-ww/2),last=min(width,bx+15+ww/2);
    if(mode==0){
        wh=min(height,22);ww=min(width,40);
        y0=clamp(by-wh/2,0,height-wh);y1=y0+wh;
        left=clamp(px-ww/2,ivec2(0),ivec2(width-ww));right=left+ww;
        first=clamp(bx-ww/2,0,width-ww);
        last=clamp(bx+15-ww/2,0,width-ww)+ww;
    }
    int segments=(last-first+15)/16;
    int blocks=segments*(y1-y0);
#endif
    for(int t=0;t<blocks;t+=B){
        int base[B];
        MD scores[B];
        vec2 best=peak;
        [[unroll]]for(int b=0;b<B;b++){
            int pos=min(t+b,blocks-1);
            int x=first+16*(pos%segments);
            base[b]=kbase+(p*n+(y0+pos/segments)*width+x)*DIM;
            MD dotp=MD(0.);
            [[unroll]]for(int j=0;j<S;j++){
                MB key;
                LOAD_MAT(key,1,b,j,gl_CooperativeMatrixLayoutColumnMajor);
                dotp=coopMatMulAdd(query[j],key,dotp);
            }
            [[unroll]]for(int i=0;i<8;i++){
                int col=x+lane%4*2+i%2+(i/2%2)*8;
                bool valid=t+b<blocks&&col>=left[i/4]&&col<right[i/4];
                float score=valid?dotp[i]*inversesqrt(float(DIM)):-1.e30;
                scores[b][i]=score;
                best[i/4]=max(best[i/4],score);
            }
        }
        best=max(best,subgroupShuffleXor(best,1));
        best=max(best,subgroupShuffleXor(best,2));
        vec2 old=exp(peak-best);
        vec2 sum=vec2(0.);
        MA pr[B];
        [[unroll]]for(int b=0;b<B;b++){
            [[unroll]]for(int i=0;i<8;i++){
                float s=scores[b][i];
                float v=s<=-1.e29?0.:exp(s-best[i/4]);
                sum[i/4]+=v;
                pr[b][i]=float16_t(v);
            }
        }
        sum+=subgroupShuffleXor(sum,1);
        sum+=subgroupShuffleXor(sum,2);
        den=den*old+sum;
        peak=best;
        [[unroll]]for(int j=0;j<S;j++){
            MD part=outv[j];
            [[unroll]]for(int i=0;i<8;i++)part[i]*=old[i/4];
            [[unroll]]for(int b=0;b<B;b++){
                MB val;
                LOAD_MAT(val,2,b,j,gl_CooperativeMatrixLayoutRowMajor);
                part=coopMatMulAdd(pr[b],val,part);
            }
            outv[j]=part;
        }
    }
 }
 [[unroll]]for(int j=0;j<S;j++){
    [[unroll]]for(int i=0;i<8;i++){
        int row=lane/4+i/4*8;
        int col=lane%4*2+i%2+i/2%2*8;
        if(bx+row<width)D[qbase+row*qs+j*16+col]=halfsafe(outv[j][i]/den[i/4]);
    }
 }
}
