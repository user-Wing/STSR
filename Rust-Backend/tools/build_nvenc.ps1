param(
    [Parameter(Mandatory=$true)][string] $FFmpegInclude,
    [Parameter(Mandatory=$true)][string] $CudaRoot,
    [string] $Output = "$PSScriptRoot\..\target\release\linalg"
)
$ErrorActionPreference = 'Stop'
$work = "$PSScriptRoot\..\target\nvenc"
New-Item -ItemType Directory -Path $work,$Output -Force | Out-Null
$libs = @{
    'avcodec-63'='avcodec_find_encoder_by_name avcodec_alloc_context3 avcodec_open2 avcodec_send_frame avcodec_receive_packet avcodec_free_context av_packet_alloc av_packet_free av_packet_unref'
    'avutil-61'='av_hwdevice_ctx_create av_hwframe_ctx_alloc av_hwframe_ctx_init av_hwframe_get_buffer av_buffer_unref av_frame_alloc av_frame_free av_frame_unref av_opt_set av_opt_set_int'
}
foreach($dll in $libs.Keys) {
    @("LIBRARY $dll.dll",'EXPORTS') + ($libs[$dll] -split ' ') | Set-Content -Encoding ascii "$work\$dll.def"
    & lib.exe /nologo /machine:x64 "/def:$work\$dll.def" "/out:$work\$dll.lib"
    if ($LASTEXITCODE) { throw "lib failed for $dll" }
}
& cl.exe /nologo /std:c++20 /utf-8 /EHsc /O2 /MT /LD "/I$CudaRoot\include" "/I$FFmpegInclude" "$PSScriptRoot\..\native\nvenc.cpp" "/Fo:$work\nvenc.obj" "/Fe:$Output\encode.dll" /link "/IMPLIB:$work\encode.lib" "$work\avutil-61.lib" "$work\avcodec-63.lib" "$CudaRoot\lib\x64\cuda.lib"
if ($LASTEXITCODE) { throw 'NVENC bridge build failed' }
