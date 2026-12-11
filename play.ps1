# Open the live window.
#
#   .\play.ps1                      -> every trained picture in brains\ (LGU emblem first; keys 1-9 switch)
#   .\play.ps1 brains\lizard.bin    -> just that one
param([string[]]$brains)
Set-Location $PSScriptRoot
if (-not (Test-Path grownet.exe)) { & .\build.ps1; if ($LASTEXITCODE -ne 0) { exit 1 } }
if (-not $brains) {
    $brains = @(Get-ChildItem brains\*.bin | Sort-Object { $_.BaseName -ne "lgu" }, BaseName | ForEach-Object { "brains\" + $_.Name })
}
.\grownet.exe play @brains
