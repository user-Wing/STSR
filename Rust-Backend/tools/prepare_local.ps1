# 在本机安装或全新模型缓存上使用。仅转换已知模型，原文件保持原样。
param(
    [string]$VideoEnhancer = (Join-Path $PSScriptRoot '..\plugin\videoenhancer'),
    [string]$Shaders = (Join-Path $PSScriptRoot '..\models\shaders')
)
$ErrorActionPreference = 'Stop'
$py = Join-Path $VideoEnhancer 'python\python\python.exe'
if (!(Test-Path -LiteralPath $py -PathType Leaf)) {
    $py = (Get-Command python.exe -CommandType Application -TotalCount 1 -ErrorAction Stop).Source
}
$models = Join-Path $VideoEnhancer 'models'
if (!(Test-Path -LiteralPath $models -PathType Container)) {
    $models = Join-Path $PSScriptRoot '..\models'
}
function Invoke-ModelConversion([string]$ScriptName, [string[]]$Files, [string[]]$Options = @()) {
    if ($Files.Count -eq 0) { return }
    & $py -B (Join-Path $PSScriptRoot $ScriptName) @Files @Options
    if ($LASTEXITCODE -ne 0) { throw "Conversion failed for $ScriptName" }
}
$moe = Get-ChildItem -LiteralPath $Shaders -File | Where-Object Name -In 'moesr-50k.glsl','moesr-50k.hlsl'
Invoke-ModelConversion 'prepare.py' $moe.FullName
$rife = Get-ChildItem -LiteralPath (Join-Path $models 'Frame-Interpolation\RIFE') -Filter '*.pkl' |
    Where-Object Name -In 'rife4.25.pkl','rife4.26.pkl','rife4.26.heavy.pkl'
Invoke-ModelConversion '..\graphs\export_rife.py' $rife.FullName @('--videoenhancer', $VideoEnhancer)
$pth = Get-ChildItem -LiteralPath (Join-Path $models 'PTH') -Filter '*.pth' |
    Where-Object Name -NotMatch '^APISR'
$compact = $pth | Where-Object Name -Match 'Compact|realesr-animevideov3|RealESRGAN-General|AniScale2-Refiner|AniSD-DB-i2'
Invoke-ModelConversion 'prepare.py' $compact.FullName
$anime = $pth | Where-Object Name -EQ 'AnimeSR-V2-4x.pth'
Invoke-ModelConversion '..\graphs\export_animesr.py' $anime.FullName @('--videoenhancer', $VideoEnhancer)
$other = $pth | Where-Object { $_ -notin $compact -and $_ -notin $anime }
Invoke-ModelConversion 'export_sr.py' $other.FullName @('--backend', (Join-Path $VideoEnhancer 'python\backend'))
$param = Get-ChildItem -LiteralPath (Join-Path $models 'Param-Bin') -Recurse -Filter '*.param' |
    Where-Object Name -NotMatch 'EfficientNet|int8'
$native = $param | Where-Object Name -Match 'Compact|AnimeVideoV3|General-x4v3'
Invoke-ModelConversion 'prepare.py' $native.FullName
$graph = $param | Where-Object { $_ -notin $native }
Invoke-ModelConversion 'export_ncnn.py' $graph.FullName
