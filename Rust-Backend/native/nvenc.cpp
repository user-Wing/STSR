// Optional Windows bridge. Shares Vulkan or D3D12 P010 with FFmpeg's CUDA frame pool.
// Only compressed packets cross the CPU boundary on the encoder side.
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
}
static_assert(LIBAVCODEC_VERSION_MAJOR == 63 && LIBAVUTIL_VERSION_MAJOR == 61);

namespace {
void check(int result, int line) {
    if (result) {
        std::fprintf(stderr, "av1_nvenc bridge line %d: error %d\n",line,result);
        throw result;
    }
}
#define TRY(op) check((op),__LINE__)
struct Current {
    Current(CUcontext ctx) { TRY(cuCtxPushCurrent(ctx)); }
    ~Current() { CUcontext ctx; cuCtxPopCurrent(&ctx); }
};
void write_bytes(const void* p, DWORD size) {
    while(size) {
        DWORD n=0;
        if (!WriteFile(GetStdHandle(STD_OUTPUT_HANDLE),p,size,&n,nullptr) || !n) throw -1;
        p=static_cast<const char*>(p)+n;
        size-=n;
    }
}
struct Encoder {
    AVBufferRef *device=nullptr;
    AVCodecContext *ctx=nullptr;
    AVPacket *packet=nullptr;
    AVFrame *frame=nullptr;
    CUcontext cuda=nullptr;
    CUexternalMemory memory[2]{};
    CUdeviceptr input[2]{};
    uint64_t count=0;

    ~Encoder() {
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&ctx);
        if (cuda && !cuCtxPushCurrent(cuda)) {
            for(int i=0;i<2;++i) {
                if(input[i]) cuMemFree(input[i]);
                if(memory[i]) cuDestroyExternalMemory(memory[i]);
            }
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
        av_buffer_unref(&device);
    }

    void init_device(const void* luid) {
        TRY(cuInit(0));
        int devices=0;
        TRY(cuDeviceGetCount(&devices));
        int ordinal=0;
        for(;ordinal<devices;++ordinal) {
            CUdevice id;
            LUID candidate{};
            unsigned mask;
            TRY(cuDeviceGet(&id,ordinal));
            if(!cuDeviceGetLuid(reinterpret_cast<char*>(&candidate),&mask,id) && !std::memcmp(&candidate,luid,8)) break;
        }
        TRY(ordinal==devices);
        char index[16];
        sprintf_s(index,"%d",ordinal);
        TRY(av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA,index,nullptr,0));
        auto dc=reinterpret_cast<AVHWDeviceContext*>(device->data);
        cuda=static_cast<AVCUDADeviceContext*>(dc->hwctx)->cuda_ctx;
    }

    void map_slot(int i, CUDA_EXTERNAL_MEMORY_HANDLE_DESC& share, uint64_t bytes) {
        share.flags=CUDA_EXTERNAL_MEMORY_DEDICATED;
        CUresult rc=cuImportExternalMemory(&memory[i],&share);
        // Vulkan handles are borrowed from Rust's OwnedHandle.
        if(share.type==CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE) CloseHandle(share.handle.win32.handle);
        TRY(rc);
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC span{};
        span.size=bytes;
        TRY(cuExternalMemoryGetMappedBuffer(&input[i],memory[i],&span));
    }

    void start(int w, int h, int num, int den, int preset, int cq) {
        const AVCodec* codec=avcodec_find_encoder_by_name("av1_nvenc");
        TRY(!codec);
        ctx=avcodec_alloc_context3(codec);
        packet=av_packet_alloc();
        frame=av_frame_alloc();
        TRY(!ctx || !packet || !frame);
        ctx->hw_frames_ctx=av_hwframe_ctx_alloc(device);
        TRY(!ctx->hw_frames_ctx);
        auto frames=reinterpret_cast<AVHWFramesContext*>(ctx->hw_frames_ctx->data);
        frames->format=ctx->pix_fmt=AV_PIX_FMT_CUDA;
        frames->sw_format=AV_PIX_FMT_P010LE;
        frames->width=ctx->width=w;
        frames->height=ctx->height=h;
        TRY(av_hwframe_ctx_init(ctx->hw_frames_ctx));
        ctx->time_base={den,num};
        ctx->framerate={num,den};
        ctx->colorspace=AVCOL_SPC_BT709;
        ctx->color_primaries=AVCOL_PRI_BT709;
        ctx->color_trc=AVCOL_TRC_BT709;
        ctx->color_range=AVCOL_RANGE_MPEG;
        ctx->chroma_sample_location=AVCHROMA_LOC_CENTER;
        ctx->bit_rate=0;
        ctx->max_b_frames=0;
        char speed[]={'p',char('0'+preset),0};
        TRY(av_opt_set(ctx->priv_data,"preset",speed,0));
        TRY(av_opt_set(ctx->priv_data,"rc","vbr",0));
        TRY(av_opt_set_int(ctx->priv_data,"cq",cq,0));
        TRY(avcodec_open2(ctx,codec,nullptr));
        fprintf(stderr,"FFmpeg av1_nvenc CUDA P010 p%d VBR CQ%d bf=0, %dx%d %d/%d\n",preset,cq,w,h,num,den);
        const uint32_t header[]={0x46494b44,32u<<16,0x31305641,uint32_t(h<<16|w),uint32_t(num),uint32_t(den),0,0};
        write_bytes(header,sizeof(header));
    }

    void send(int slot) {
        if(slot>=0) {
            TRY(av_hwframe_get_buffer(ctx->hw_frames_ctx,frame,0));
            Current current(cuda);
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType=copy.dstMemoryType=CU_MEMORYTYPE_DEVICE;
            copy.srcDevice=input[slot];
            copy.srcPitch=copy.WidthInBytes=ctx->width*2;
            copy.dstDevice=reinterpret_cast<CUdeviceptr>(frame->data[0]);
            copy.dstPitch=frame->linesize[0];
            copy.Height=ctx->height*3/2;
            TRY(frame->linesize[1]!=frame->linesize[0] ||
                frame->data[1]!=frame->data[0]+copy.dstPitch*ctx->height);
            TRY(cuMemcpy2DAsync(&copy,nullptr));
            // Do not recycle the shared slot before its device-to-device copy completes.
            TRY(cuStreamSynchronize(nullptr));
            frame->pts=count++;
        }
        TRY(avcodec_send_frame(ctx,slot<0?nullptr:frame));
        av_frame_unref(frame);
        for(;;) {
            int rc=avcodec_receive_packet(ctx,packet);
            if(rc==(slot<0?AVERROR_EOF:AVERROR(EAGAIN))) break;
            TRY(rc);
            write_bytes(&packet->size,4);
            write_bytes(&packet->pts,8);
            write_bytes(packet->data,packet->size);
            av_packet_unref(packet);
        }
    }
};
}

extern "C" __declspec(dllexport) void* open_encoder(ID3D12Device* gpu, ID3D12Resource** slots,
                                                     int w,int h,int num,int den,int preset,int cq) {
    try {
        auto enc=std::make_unique<Encoder>();
        const LUID luid=gpu->GetAdapterLuid();
        enc->init_device(&luid);
        {
            Current current(enc->cuda);
            for(int i=0;i<2;++i) {
                auto desc=slots[i]->GetDesc();
                CUDA_EXTERNAL_MEMORY_HANDLE_DESC share{};
                share.type=CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
                share.size=gpu->GetResourceAllocationInfo(0,1,&desc).SizeInBytes;
                TRY(gpu->CreateSharedHandle(slots[i],nullptr,GENERIC_ALL,nullptr,&share.handle.win32.handle));
                enc->map_slot(i,share,desc.Width);
            }
        }
        enc->start(w,h,num,den,preset,cq);
        return enc.release();
    } catch(...) {return nullptr;}
}
extern "C" __declspec(dllexport) void* open_vulkan_encoder(const uint8_t* luid, const HANDLE* handles,
        const uint64_t* sizes, int w,int h,int num,int den,int preset,int cq) {
    try {
        auto enc=std::make_unique<Encoder>();
        enc->init_device(luid);
        {
            Current current(enc->cuda);
            const uint64_t bytes=uint64_t(w)*h*3;
            for(int i=0;i<2;++i) {
                TRY(sizes[i]<bytes);
                CUDA_EXTERNAL_MEMORY_HANDLE_DESC share{};
                share.type=CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
                share.size=sizes[i];
                share.handle.win32.handle=handles[i];
                enc->map_slot(i,share,bytes);
            }
        }
        enc->start(w,h,num,den,preset,cq);
        return enc.release();
    } catch(...) {return nullptr;}
}
extern "C" __declspec(dllexport) int send_frame(void* p,int slot) {
    try {static_cast<Encoder*>(p)->send(slot);return 0;}
    catch(...) {return -1;}
}
extern "C" __declspec(dllexport) void close_encoder(void* p) {
    delete static_cast<Encoder*>(p);
}
