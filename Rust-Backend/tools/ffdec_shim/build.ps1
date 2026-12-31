# Build ffdec_shim.dll against the shared FFmpeg DLLs and copy it beside
# enhance.exe. Requires MSVC Build Tools (cl/lib/dumpbin) and the FFmpeg
# shared distribution (avcodec-63.dll, avformat-63.dll, avutil-61.dll).
param(
    [string]$FfmpegDir = $env:FREEUI_FFMPEG_DIR,
    [string]$OutDir = ""
)
$ErrorActionPreference = "Stop"
if (-not $FfmpegDir) { $FfmpegDir = "C:\PortableSoft\FFmpegFreeUI ReadyToRun x64" }
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $here "build"
New-Item -ItemType Directory -Force $build | Out-Null

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ Build Tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found: $vcvars" }

$dlls = @{
    avcodec  = Get-ChildItem $FfmpegDir -Filter "avcodec-*.dll"  | Select-Object -First 1
    avformat = Get-ChildItem $FfmpegDir -Filter "avformat-*.dll" | Select-Object -First 1
    avutil   = Get-ChildItem $FfmpegDir -Filter "avutil-*.dll"   | Select-Object -First 1
}
foreach ($k in $dlls.Keys) {
    if (-not $dlls[$k]) { throw "Missing $k DLL under $FfmpegDir" }
}

foreach ($name in @("avcodec", "avformat", "avutil")) {
    $dll = $dlls[$name]
    $exports = & cmd /c "`"$vcvars`" >nul && dumpbin /EXPORTS `"$($dll.FullName)`""
    $syms = New-Object System.Collections.Generic.List[string]
    foreach ($line in $exports) {
        if ($line -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$') {
            $s = $Matches[1]
            if (-not $syms.Contains($s)) { $syms.Add($s) }
        }
    }
    if ($syms.Count -eq 0) { throw "No exports parsed from $($dll.Name)" }
    $def = Join-Path $build "$name.def"
    $lines = @("LIBRARY $($dll.Name)", "EXPORTS") + ($syms | ForEach-Object { "  $_" })
    Set-Content -Path $def -Value $lines -Encoding ascii
    Write-Host "$name`: $($syms.Count) exports from $($dll.Name)"
}

# The FFmpeg source headers are normally not shipped with the runtime. Use
# FFMPEG_SOURCE for the include root, or the local source tree by default.
if ($env:FFMPEG_SOURCE) { $src = $env:FFMPEG_SOURCE } else { $src = "C:\Private\ffmpeg-native\FFmpeg" }
$cmd = "`"$vcvars`" >nul && cd /d `"$build`" && " +
    "lib /nologo /def:avcodec.def /machine:x64 /out:avcodec.lib && " +
    "lib /nologo /def:avformat.def /machine:x64 /out:avformat.lib && " +
    "lib /nologo /def:avutil.def /machine:x64 /out:avutil.lib && " +
    "cd /d `"$here`" && cl /nologo /O2 /MD /LD ffdec_shim.c /I include /I `"$src`" " +
    "/link build\avcodec.lib build\avformat.lib build\avutil.lib /OUT:build\ffdec_shim.dll"
& cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "cl/link failed with exit code $LASTEXITCODE" }

$dst = Join-Path $here "build\ffdec_shim.dll"
if (-not (Test-Path $dst)) { throw "Build finished without $dst" }
$targets = @()
$repoTarget = Join-Path $here "..\..\target\release"
if (Test-Path $repoTarget) { $targets += (Resolve-Path $repoTarget).Path }
if ($OutDir) { $targets += $OutDir }
foreach ($t in $targets) {
    Copy-Item $dst (Join-Path $t "ffdec_shim.dll") -Force
    Write-Host "Copied ffdec_shim.dll -> $t"
}
