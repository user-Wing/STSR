#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_control_flow_attributes : require
layout(buffer_reference,std430,buffer_reference_align=2) buffer Half {float16_t v[];};
layout(buffer_reference,std430,buffer_reference_align=2) buffer Code {uint16_t v[];};
layout(buffer_reference,std430,buffer_reference_align=4) buffer Float {float v[];};
layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer Indices {uint v[];};
layout(push_constant) uniform Params {uint64_t ptr[8]; int a[16];};
float activate(float x,int op){
 if(op==1)return x/(1.+exp(-x));
 if(op==2)return .5*x*(1.+tanh(.79788456*x*(1.+.044715*x*x)));
 if(op==3)return max(0.,x);
 if(op==4){
    float u=abs(x)*.70710678, t=1./(1.+.3275911*u);
    float erfc=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*exp(-u*u);
    return .5*x*(x<0.?erfc:2.-erfc);
 }
 return x;
}
float16_t halfsafe(float x){return float16_t(clamp(x,-65504.,65504.));}
#define X Half(ptr[0]).v
#define Y Half(ptr[1]).v
#define Z Half(ptr[2]).v
#define W Half(ptr[3]).v
#define D Half(ptr[7]).v
#define globalId() int(gl_GlobalInvocationID.x+gl_GlobalInvocationID.y*gl_NumWorkGroups.x*gl_WorkGroupSize.x)
