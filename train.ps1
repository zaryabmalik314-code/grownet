# Teach GrowNet a new picture. A window shows the training live, then lets you play with the result.
#
#   .\train.ps1 C:\path\to\picture.png            -> brains\picture.bin, 4000 rounds
#   .\train.ps1 C:\path\to\picture.png 2000       -> fewer rounds (faster, rougher)
#
# Works best with a simple picture on a transparent or plain background. Needs ffmpeg.
param([Parameter(Mandatory = $true)][string]$picture, [int]$rounds = 4000)
$picture = (Resolve-Path $picture).Path
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force targets, brains, out | Out-Null
if (-not (Test-Path grownet.exe)) { & .\build.ps1; if ($LASTEXITCODE -ne 0) { exit 1 } }
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Write-Host "ffmpeg not found: winget install ffmpeg" -ForegroundColor Red; exit 1 }
$name = [IO.Path]::GetFileNameWithoutExtension($picture)
ffmpeg -y -loglevel error -i $picture -pix_fmt rgba "targets\$name.pam"
if ($LASTEXITCODE -ne 0) { Write-Host "Could not read $picture" -ForegroundColor Red; exit 1 }
.\grownet.exe train "targets\$name.pam" "brains\$name.bin" $rounds
