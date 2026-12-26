[CmdletBinding()]
param(
    [string]$Flavor = "cuda",
    [switch]$SkipCoderBuild,
    [string]$PythonPath = "",
    [string]$CheckpointPath = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

$Flavor = ($Flavor ?? "cuda").ToLower()
if ($Flavor.StartsWith("-")) {
    $Flavor = "cuda"
}
if ($Flavor -notin @("cuda", "cpu")) {
    throw "Flavor must be 'cuda' or 'cpu'."
}

if (-not $PythonPath) {
    if ($Flavor -eq "cpu") {
        $PythonPath = Join-Path $repoRoot ".venv_cpu\Scripts\python.exe"
    } else {
        $PythonPath = Join-Path $repoRoot ".venv\Scripts\python.exe"
    }
}
if (-not (Test-Path $PythonPath)) {
    throw "Missing Python runtime: $PythonPath"
}

function Get-CoderPyd {
    param([string]$Pattern)
    return Get-ChildItem -Path (Join-Path $repoRoot "src\entropy_models") -Filter $Pattern -ErrorAction SilentlyContinue |
        Select-Object -First 1
}

function Get-BestCheckpoint {
    if ($CheckpointPath -and (Test-Path $CheckpointPath)) {
        return (Resolve-Path $CheckpointPath).Path
    }
    $candidates = Get-ChildItem -Path (Join-Path $repoRoot "output") -Recurse -Filter "epoch_best.pth.tar" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    if ($candidates -and $candidates.Count -gt 0) {
        return $candidates[0].FullName
    }
    $fallback = Get-ChildItem -Path (Join-Path $repoRoot "output") -Recurse -Filter "*.pth.tar" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    if ($fallback -and $fallback.Count -gt 0) {
        return $fallback[0].FullName
    }
    throw "No checkpoint found in .\output. Add at least one .pth.tar checkpoint."
}

$cxxPyd = Get-CoderPyd "_CXX*.pyd"
$ansPyd = Get-CoderPyd "unbounded_ans*.pyd"

if ((-not $cxxPyd -or -not $ansPyd) -and -not $SkipCoderBuild) {
    Write-Host "Coder extensions missing. Building unbounded_rans extensions..."
    $coderDir = Join-Path $repoRoot "src\entropy_models\entropy_coders\unbounded_rans"
    Push-Location $coderDir
    try {
        & $PythonPath "setup.py" "build_ext" "--inplace"
        if ($LASTEXITCODE -ne 0) {
            throw "setup.py build_ext failed."
        }
        Copy-Item ".\_CXX*.pyd" (Join-Path $repoRoot "src\entropy_models") -Force
        Copy-Item ".\unbounded_ans*.pyd" (Join-Path $repoRoot "src\entropy_models") -Force
    }
    finally {
        Pop-Location
    }
    $cxxPyd = Get-CoderPyd "_CXX*.pyd"
    $ansPyd = Get-CoderPyd "unbounded_ans*.pyd"
}

if (-not $cxxPyd -or -not $ansPyd) {
    throw "Missing coder extensions in src\entropy_models. Build failed or skipped."
}

$bestCkpt = Get-BestCheckpoint
$distPath = Join-Path $repoRoot ("dist\" + $Flavor)
$tmpRoot = Join-Path $repoRoot (".tmp\pyinstaller_" + $Flavor)
$workPath = Join-Path $tmpRoot "work"
$specPath = Join-Path $tmpRoot "spec"

if (Test-Path $workPath) { Remove-Item $workPath -Recurse -Force }
if (Test-Path $specPath) { Remove-Item $specPath -Recurse -Force }
if (Test-Path (Join-Path $distPath "HPCMTool")) { Remove-Item (Join-Path $distPath "HPCMTool") -Recurse -Force }

New-Item -Path $workPath -ItemType Directory -Force | Out-Null
New-Item -Path $specPath -ItemType Directory -Force | Out-Null
New-Item -Path $distPath -ItemType Directory -Force | Out-Null

$args = @(
    "-m", "PyInstaller",
    "hpcm_tool.py",
    "--noconfirm",
    "--clean",
    "--windowed",
    "--name", "HPCMTool",
    "--distpath", $distPath,
    "--workpath", $workPath,
    "--specpath", $specPath,
    "--collect-submodules", "src.models",
    "--collect-submodules", "src.layers",
    "--collect-submodules", "src.entropy_models",
    "--collect-submodules", "src.ops",
    "--add-binary", "$($cxxPyd.FullName);src/entropy_models",
    "--add-binary", "$($ansPyd.FullName);src/entropy_models",
    "--add-data", "$bestCkpt;checkpoints"
)

Write-Host "Building HPCMTool.exe with PyInstaller ($Flavor)..."
Write-Host "Bundled checkpoint: $bestCkpt"
& $PythonPath @args
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$exePath = Join-Path $distPath "HPCMTool\HPCMTool.exe"
if (-not (Test-Path $exePath)) {
    throw "Build completed but exe not found at: $exePath"
}

Write-Host ""
Write-Host "Build complete:"
Write-Host "  $exePath"
