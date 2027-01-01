// Small in-process FFmpeg decoder shim for STSR's hardware (D3D11VA) and
// software decode paths. It exposes a flat C ABI so the Rust backend can load
// it with libloading and pull decoded 4:2:0 10-bit frames without a pipe.
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "libavformat/avformat.h"
#include "libavcodec/avcodec.h"
#include "libavutil/frame.h"
#include "libavutil/hwcontext.h"
#include "libavutil/imgutils.h"
#include "libavutil/pixdesc.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"

#ifdef _WIN32
#define SHAPI __declspec(dllexport)
#else
#define SHAPI
#endif

typedef struct ShFrame {
    const uint8_t *data[4];
    int linesize[4];
    int width;
    int height;
    int fmt; // 0 = yuv420p10le, 1 = p010le
    int64_t pts;
    int64_t best_ts;
} ShFrame;

typedef struct ShDec {
    AVFormatContext *fmt;
    AVCodecContext *ctx;
    AVBufferRef *hw_device;
    AVPacket *pkt;
    AVFrame *frame;
    AVFrame *sw_frame;
    int stream;
    int64_t start_ts;
    int eof_sent;
    int hw;
    char errmsg[512];
} ShDec;

static void sh_error(ShDec *d, int code, const char *what) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(code, buf, sizeof(buf));
    if (d) {
        snprintf(d->errmsg, sizeof(d->errmsg), "%s: %s (%d)", what, buf, code);
    }
}

SHAPI void shdec_close(ShDec *d);

static enum AVPixelFormat pick_d3d11(AVCodecContext *ctx, const enum AVPixelFormat *fmts) {
    (void)ctx;
    for (const enum AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_D3D11) return *p;
    }
    return fmts[0];
}

SHAPI const char *shdec_last_error(ShDec *d) {
    return d ? d->errmsg : "";
}

SHAPI ShDec *shdec_open(const char *path, double start_sec, int hw, int threads) {
    ShDec *d = (ShDec *)calloc(1, sizeof(ShDec));
    if (!d) return NULL;
    d->stream = -1;
    av_log_set_level(AV_LOG_PANIC);
    int ret = avformat_open_input(&d->fmt, path, NULL, NULL);
    if (ret < 0) { sh_error(d, ret, "avformat_open_input"); goto fail; }
    ret = avformat_find_stream_info(d->fmt, NULL);
    if (ret < 0) { sh_error(d, ret, "avformat_find_stream_info"); goto fail; }
    ret = av_find_best_stream(d->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (ret < 0) { sh_error(d, ret, "av_find_best_stream"); goto fail; }
    d->stream = ret;
    AVStream *st = d->fmt->streams[d->stream];
    const AVCodec *codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) { sh_error(d, AVERROR_DECODER_NOT_FOUND, "avcodec_find_decoder"); goto fail; }
    d->ctx = avcodec_alloc_context3(codec);
    if (!d->ctx) { sh_error(d, AVERROR(ENOMEM), "avcodec_alloc_context3"); goto fail; }
    ret = avcodec_parameters_to_context(d->ctx, st->codecpar);
    if (ret < 0) { sh_error(d, ret, "avcodec_parameters_to_context"); goto fail; }
    if (threads > 0) d->ctx->thread_count = threads;
    d->hw = hw;
    if (hw) {
        ret = av_hwdevice_ctx_create(&d->hw_device, AV_HWDEVICE_TYPE_D3D11VA, NULL, NULL, 0);
        if (ret < 0) { sh_error(d, ret, "av_hwdevice_ctx_create(D3D11VA)"); goto fail; }
        d->ctx->hw_device_ctx = av_buffer_ref(d->hw_device);
        if (!d->ctx->hw_device_ctx) { sh_error(d, AVERROR(ENOMEM), "av_buffer_ref"); goto fail; }
        d->ctx->get_format = pick_d3d11;
    }
    ret = avcodec_open2(d->ctx, codec, NULL);
    if (ret < 0) { sh_error(d, ret, "avcodec_open2"); goto fail; }
    d->pkt = av_packet_alloc();
    d->frame = av_frame_alloc();
    d->sw_frame = av_frame_alloc();
    if (!d->pkt || !d->frame || !d->sw_frame) {
        sh_error(d, AVERROR(ENOMEM), "alloc packet/frame");
        goto fail;
    }
    d->start_ts = AV_NOPTS_VALUE;
    if (start_sec > 0.0 && st->time_base.den > 0) {
        int64_t us = (int64_t)llround(start_sec * 1000000.0);
        // FFmpeg input -ss is relative to the container's presentation start.
        if (d->fmt->start_time != AV_NOPTS_VALUE) us += d->fmt->start_time;
        AVRational tb = st->time_base;
        d->start_ts = av_rescale_q(us, (AVRational){1, 1000000}, tb);
        ret = av_seek_frame(d->fmt, d->stream, d->start_ts, AVSEEK_FLAG_BACKWARD);
        if (ret < 0) { sh_error(d, ret, "av_seek_frame"); goto fail; }
        avcodec_flush_buffers(d->ctx);
    }
    return d;
fail:
    shdec_close(d);
    return NULL;
}

// Returns 1 on a decoded frame, 0 on EOF, -1 on error.
SHAPI int shdec_next(ShDec *d, ShFrame *out) {
    if (!d) return -1;
    memset(out, 0, sizeof(*out));
    for (;;) {
        int ret = avcodec_receive_frame(d->ctx, d->frame);
        if (ret == 0) {
            AVFrame *f = d->frame;
            int64_t ts = f->best_effort_timestamp != AV_NOPTS_VALUE
                             ? f->best_effort_timestamp
                             : f->pts;
            if (d->start_ts != AV_NOPTS_VALUE && ts != AV_NOPTS_VALUE && ts < d->start_ts) {
                av_frame_unref(f);
                continue;
            }
            if (f->format == AV_PIX_FMT_D3D11) {
                av_frame_unref(d->sw_frame);
                ret = av_hwframe_transfer_data(d->sw_frame, f, 0);
                if (ret < 0) { sh_error(d, ret, "av_hwframe_transfer_data"); av_frame_unref(f); return -1; }
                d->sw_frame->pts = f->pts;
                d->sw_frame->best_effort_timestamp = f->best_effort_timestamp;
                f = d->sw_frame;
            }
            if (f->format == AV_PIX_FMT_YUV420P10LE) {
                out->fmt = 0;
            } else if (f->format == AV_PIX_FMT_P010LE) {
                out->fmt = 1;
            } else {
                const char *name = av_get_pix_fmt_name(f->format);
                snprintf(d->errmsg, sizeof(d->errmsg), "unexpected decoded pixel format %s (%d)",
                         name ? name : "?", (int)f->format);
                av_frame_unref(d->frame);
                return -1;
            }
            out->width = f->width;
            out->height = f->height;
            out->pts = f->pts;
            out->best_ts = f->best_effort_timestamp;
            for (int i = 0; i < 4; ++i) {
                out->data[i] = f->data[i];
                out->linesize[i] = f->linesize[i];
            }
            return 1;
        }
        if (ret == AVERROR_EOF) return 0;
        if (ret != AVERROR(EAGAIN)) { sh_error(d, ret, "avcodec_receive_frame"); return -1; }
        if (d->eof_sent) return 0;
        // Feed one video packet, or signal EOF to the decoder.
        for (;;) {
            ret = av_read_frame(d->fmt, d->pkt);
            if (ret < 0) {
                ret = avcodec_send_packet(d->ctx, NULL);
                d->eof_sent = 1;
                if (ret < 0 && ret != AVERROR_EOF) { sh_error(d, ret, "avcodec_send_packet(NULL)"); return -1; }
                break;
            }
            if (d->pkt->stream_index != d->stream) {
                av_packet_unref(d->pkt);
                continue;
            }
            ret = avcodec_send_packet(d->ctx, d->pkt);
            av_packet_unref(d->pkt);
            if (ret < 0 && ret != AVERROR(EAGAIN)) { sh_error(d, ret, "avcodec_send_packet"); return -1; }
            if (ret == 0) break;
            // EAGAIN from send_packet means the decoder wants us to receive
            // first; go back around and drain it before reading more input.
            if (ret == AVERROR(EAGAIN)) break;
        }
    }
}

SHAPI void shdec_close(ShDec *d) {
    if (!d) return;
    av_frame_free(&d->frame);
    av_frame_free(&d->sw_frame);
    av_packet_free(&d->pkt);
    avcodec_free_context(&d->ctx);
    if (d->hw_device) av_buffer_unref(&d->hw_device);
    if (d->fmt) avformat_close_input(&d->fmt);
    free(d);
}
