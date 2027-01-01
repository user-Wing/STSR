// Anime4K Mode A, fixed 2x graph. Coefficients are extracted offline from
// the user's GLSL. Keep all residual inputs in FP16, accumulate in FP32.
layout(local_size_x=16, local_size_y=8) in;
layout(std430, binding=0) buffer History { f16vec4 features[]; };
layout(std430, binding=1) readonly buffer Coefficients { f16vec4 coeff[]; };
layout(std430, binding=2) buffer Images { f16vec4 images[]; };

uint pixel(ivec2 q) {
    q=clamp(q,ivec2(0),ivec2(pc.width,pc.height)-1);
    return q.y*pc.width+q.x;
}
vec4 mul4(uint b, vec4 v) {
    return vec4(coeff[b])*v.x + vec4(coeff[b+1])*v.y +
           vec4(coeff[b+2])*v.z + vec4(coeff[b+3])*v.w;
}
float luma(vec3 c) { return dot(c,vec3(.299,.587,.114)); }
vec3 yuv(vec3 c) {
    float y=dot(c,vec3(.2126,.7152,.0722));
    vec3 v=vec3(16.+219.*y,128.+(224./1.8556)*(c.b-y),128.+(224./1.5748)*(c.r-y));
    return roundEven(clamp(v*4.,0.,1023.));
}
uint pack2(float a,float b) { return (uint(a)<<6) | (uint(b)<<22); }

// Two 4-channel blocks of feature maps, then their negative parts.
vec4 splitRelu(vec4 v, uint g) { return max(g<2?v:-v,vec4(0)); }

void main() {
    uvec2 p=gl_GlobalInvocationID.xy;
    uint n=pc.width*pc.height;
#ifdef A4K_OUTPUT
    if (p.x>=pc.validW || p.y>=pc.validH) return;
    ivec2 q=ivec2(p+uvec2(pc.validOffX,pc.validOffY));
#else
    if (p.x>=pc.width || p.y>=pc.height) return;
    ivec2 q=ivec2(p);
#endif
    uint i=pixel(q);
#if defined(A4K_INPUT)
    images[i]=f16vec4(rgb(q),1.);
#elif defined(A4K_FIRST) || defined(A4K_BODY)
    // Restore has eight convolution layers, upscale has seven. A pair of
    // outputs shares every input neighbourhood and sign split.
    bool up=pc.layer>=10;
    uint layer=pc.layer-(up?10:1);
    vec4 a=vec4(0), b=vec4(0);
#ifdef A4K_FIRST
    uint off=up?2217:0;
    [[unroll]] for (int j=0;j<9;j++) {
        uint pos=pixel(q+ivec2(j/3-1,j%3-1));
        vec4 v=vec4(images[(up?n:0)+pos]);
        v.w=1.;
        a+=mul4(off+4*j,v);
        b+=mul4(off+37+4*j,v);
    }
    a+=vec4(coeff[off+36]);
    b+=vec4(coeff[off+73]);
#else
    uint off=(up?2291:74)+(layer-1)*290;
    [[unroll]] for (uint g=0;g<4;g++) {
        [[unroll]] for (int j=0;j<9;j++) {
            uint pos=pixel(q+ivec2(j/3-1,j%3-1));
            vec4 v=splitRelu(vec4(features[(2*(layer-1)+g%2)*n+pos]),g);
            uint k=off+36*g+4*j;
            a+=mul4(k,v);
            b+=mul4(k+145,v);
        }
    }
    a+=vec4(coeff[off+144]);
    b+=vec4(coeff[off+289]);
#endif
    features[(2*layer)*n+i]=f16vec4(a);
    features[(2*layer+1)*n+i]=f16vec4(b);
#elif defined(A4K_RESTORE)
    vec4 v=vec4(0);
    for (uint j=0;j<28;j++) {
        uint plane=2+2*(j/4)+j%2;
        v+=mul4(2104+4*j,splitRelu(vec4(features[plane*n+i]),j%4));
    }
    float peak=0.;
    for (int y=-2;y<=2;y++) for (int x=-2;x<=2;x++)
        peak=max(peak,luma(vec3(images[pixel(q+ivec2(x,y))].xyz)));
    images[n+i]=f16vec4(vec3(images[i].xyz)+v.xyz+vec3(coeff[2216].xyz),peak);
#elif defined(A4K_OUTPUT)
    vec4 r=vec4(0), g=vec4(0), b=vec4(0);
    for (uint j=0;j<28;j++) {
        vec4 v=splitRelu(vec4(features[(2*(j/4)+j%2)*n+i]),j%4);
        r+=mul4(4031+4*j,v);
        g+=mul4(4144+4*j,v);
        b+=mul4(4257+4*j,v);
    }
    r=vec4(f16vec4(r+vec4(coeff[4143])));
    g=vec4(f16vec4(g+vec4(coeff[4256])));
    b=vec4(f16vec4(b+vec4(coeff[4369])));
    vec3 code[4];
    [[unroll]] for(int k=0;k<4;k++) {
        int dx=2*(k%2)-1, dy=2*(k/2)-1;
        vec4 base=(9.*vec4(images[n+i]) +
                   3.*vec4(images[n+pixel(q+ivec2(dx,0))]) +
                   3.*vec4(images[n+pixel(q+ivec2(0,dy))]) +
                   vec4(images[n+pixel(q+ivec2(dx,dy))]))*(1./16.);
        vec3 c=vec3(f16vec3(base.xyz+vec3(r[k],g[k],b[k])));
        c-=max(luma(c)-base.w,0.);
        code[k]=yuv(vec3(f16vec3(c)));
    }
    uint stride=pc.outW/2, col=pc.outX/2+p.x, row=pc.outY+2*p.y;
    dst[row*stride+col]=pack2(code[0].x,code[1].x);
    dst[(row+1)*stride+col]=pack2(code[2].x,code[3].x);
    vec2 uv=floor(((code[0]+code[1]+code[2]+code[3]).yz+2.)*.25);
    dst[(pc.outH+row/2)*stride+col]=pack2(uv.x,uv.y);
#endif
}
