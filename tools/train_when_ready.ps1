# Waits until PyTorch is installed in .venv, then trains the LGU emblem on the graphics card.
Set-Location (Split-Path $PSScriptRoot)
$py = ".venv\Scripts\python.exe"
while ($true) {
    & $py -c "import torch, numpy, PIL" 2>$null
    if ($LASTEXITCODE -eq 0) { break }
    if (-not (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'pip install' })) {
        & $py -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
        & $py -m pip install -q numpy pillow
    }
    Start-Sleep -Seconds 30
}
& $py tools\train_gpu.py targets\lgu.png brains\lgu_gpu.bin --size 64 --rounds 12000 *> out\gpu_train.log
