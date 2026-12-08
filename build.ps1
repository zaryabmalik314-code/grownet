# Compile GrowNet. Needs g++ (winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT).
Set-Location $PSScriptRoot
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) { Write-Host "g++ not found" -ForegroundColor Red; exit 1 }
g++ -std=c++17 -O3 -march=native -ffast-math -fno-finite-math-only -Wall -Wextra src/main.cpp -o grownet.exe -lgdi32 -luser32
if ($LASTEXITCODE -ne 0) { Write-Host "Compile failed" -ForegroundColor Red; exit 1 }
Write-Host "Built grownet.exe" -ForegroundColor Green
