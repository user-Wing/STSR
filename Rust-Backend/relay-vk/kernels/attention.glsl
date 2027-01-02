#include "common.glsl"
#include "matrix.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=32) in;
// 16 queries per warp. Accumulate the normalized values in FP32 without
// materializing a quadratic score tensor. Data layout is [position,head,dim].
shared float scores[16*64];
shared float16_t probs[16*64];
shared float partial[16*DIM];
void main(){
 int lane=int(gl_LocalInvocationIndex),r=lane/2,head=int(gl_WorkGroupID.y);
 int width=a[0],height=a[1],planes=a[2],heads=a[3],groups=a[4],mode=a[5];
 int qs=heads*DIM,ks=groups*DIM,ghead=head/(heads/groups);
 int job=int(gl_WorkGroupID.x)+a[8];
 int gx=ptr[3]==0?job:int(Indices(ptr[3]).v[job]);
 int bx=(gx%((width+15)/16))*16,by=gx/((width+15)/16);
 int q0=by*width+bx,px=bx+r;
 int qbase=(ptr[3]==0?by*width+bx:job*16)*qs+head*DIM;
 float peak=-1.e30,den=0.;
 float outputRow[DIM/2];
 [[unroll]] for(int j=0;j<DIM/2;j++)outputRow[j]=0.;
 int n=width*height;
 int side=lane%2;
 MA query[DIM/16];
 [[unroll]]for(int j=0;j<DIM/16;j++)coopMatLoad(query[j],X,qbase+16*j,qs,gl_CooperativeMatrixLayoutRowMajor);
 for(int p=0;p<planes;p++){
    int ww=(mode==2&&p>=2)?24:48,wh=ww;
    int y0=max(0,by-wh/2),y1=min(height,by+wh/2);
    int left=max(0,px-ww/2),right=min(width,px+ww/2);
    int first=max(0,bx-ww/2),last=min(width,bx+15+ww/2);
    if(mode==0){
        wh=min(height,22);ww=min(width,40);
        y0=clamp(by-wh/2,0,height-wh);y1=y0+wh;
        left=clamp(px-ww/2,0,width-ww);right=left+ww;
        first=clamp(bx-ww/2,0,width-ww);
        last=clamp(bx+15-ww/2,0,width-ww)+ww;
    }
    int segments=(last-first+15)/16;
    int blocks=segments*(y1-y0);
    if(mode==1){
        first=0;left=0;right=a[6];y0=0;
        blocks=(right+15)/16;segments=blocks;
    }
    for(int t=0;t<blocks;t+=4){
        int base[4];
        [[unroll]]for(int u=0;u<4;u++){
            int b=min(t+u,blocks-1);
            base[u]=((p*n+(y0+b/segments)*width+first+16*(b%segments))*groups+ghead)*DIM;
            MD acc=MD(0.);
            [[unroll]]for(int j=0;j<DIM/16;j++){
                MB key;
                coopMatLoad(key,Y,base[u]+16*j,ks,gl_CooperativeMatrixLayoutColumnMajor);
                acc=coopMatMulAdd(query[j],key,acc);
            }
            coopMatStore(acc,scores,16*u,64,gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
        float w[32];float best=peak;
        [[unroll]]for(int j=0;j<32;j++){
            int col=side*32+j;
            int seg=t+col/16;
            int x=first+16*(seg%segments)+col%16;
            float v=seg<blocks&&x>=left&&x<right?scores[64*r+col]*inversesqrt(float(DIM)):-1.e30;
            w[j]=v;best=max(best,v);
        }
        best=max(best,subgroupShuffleXor(best,1));
        float old=exp(peak-best),sum=0.;
        [[unroll]]for(int j=0;j<32;j++){
            float v=w[j]<=-1.e29?0.:exp(w[j]-best);
            probs[r*64+side*32+j]=float16_t(v);sum+=v;
        }
        den=den*old+sum+subgroupShuffleXor(sum,1);peak=best;
        barrier();
        MA pr[4];
        [[unroll]]for(int u=0;u<4;u++)coopMatLoad(pr[u],probs,16*u,64,gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]]for(int j=0;j<DIM/16;j++){
            MD tile=MD(0.);
            [[unroll]]for(int u=0;u<4;u++){
                MB val;
                coopMatLoad(val,Z,base[u]+16*j,ks,gl_CooperativeMatrixLayoutRowMajor);
                tile=coopMatMulAdd(pr[u],val,tile);
            }
            coopMatStore(tile,partial,16*j,DIM,gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
        [[unroll]]for(int j=0;j<DIM/2;j++)outputRow[j]=old*outputRow[j]+partial[r*DIM+side*DIM/2+j];
        barrier();
    }
 }
 if(px<width){
    [[unroll]]for(int j=0;j<DIM/2;j++)D[qbase+r*qs+side*DIM/2+j]=halfsafe(outputRow[j]/den);
 }
}
