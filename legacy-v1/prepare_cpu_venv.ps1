[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

$localTmp = Join-Path $repoRoot ".tmp\cpu_build_tmp"
New-Item -Path $localTmp -ItemType Directory -Force | Out-Null
$env:TEMP = $localTmp
$env:TMP = $localTmp

$venvPath = Join-Path $repoRoot ".venv_cpu"
$pythonExe = Join-Path $venvPath "Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    py -3.13 -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv_cpu" }
}

& $pythonExe -m ensurepip --upgrade --default-pip
if ($LASTEXITCODE -ne 0) { throw "ensurepip failed in .venv_cpu" }

& $pythonExe -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed" }

& $pythonExe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
if ($LASTEXITCODE -ne 0) { throw "CPU torch install failed" }

& $pythonExe -m pip install numpy scipy pillow einops pybind11 pyinstaller
if ($LASTEXITCODE -ne 0) { throw "Runtime dependency install failed" }

Write-Host "CPU venv ready:"
Write-Host "  $pythonExe"
