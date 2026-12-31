param(
    [Parameter(Mandatory=$true)][string] $Dxc,
    [Parameter(Mandatory=$true)][string] $Core,
    [string] $Output = "$PSScriptRoot\..\target\release\linalg"
)
$ErrorActionPreference = 'Stop'
if ((Get-Item -LiteralPath $Core).VersionInfo.FileVersion -notlike '1.621.*') { throw 'Agility SDK 1.621 required' }
New-Item -ItemType Directory -Path $Output -Force | Out-Null
foreach($ch in 32,64) {
    foreach($stage in 'head','conv','last','tail') {
        $entry = if ($stage -eq 'last') { 'conv' } else { $stage }
        $groups = if ($stage -eq 'last') { 1 } else { 2 }
        & $Dxc -E $entry -T cs_6_10 -HV 2021 -enable-16bit-types -O3 "-DCHANNELS=$ch" -DROWS=4 "-DGROUPS=$groups" -Fo "$Output\$stage$ch.dxil" "$PSScriptRoot\..\shaders\linalg.hlsl"
        if ($LASTEXITCODE) { throw "DXC failed for $stage$ch" }
    }
}
Copy-Item -LiteralPath $Core -Destination "$Output\D3D12Core.dll"
$license = Join-Path (Split-Path -Parent $Core) '..\..\..\..\LICENSE.txt'
if (Test-Path -LiteralPath $license) {
    Copy-Item -LiteralPath $license -Destination "$Output\D3D12-LICENSE.txt"
}
Copy-Item -LiteralPath "$PSScriptRoot\..\shaders\VS-Renderer-LICENSE.txt" -Destination $Output
