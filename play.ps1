# Open the live window with a trained brain.
#
#   .\play.ps1                    -> the LGU emblem (brains\lgu.bin)
#   .\play.ps1 brains\lizard.bin
param([string]$brain = "brains\lgu.bin")
Set-Location $PSScriptRoot
if (-not (Test-Path grownet.exe)) { & .\build.ps1; if ($LASTEXITCODE -ne 0) { exit 1 } }
.\grownet.exe play $brain
