[CmdletBinding()]
param(
    [string]$Flavor = "cuda",
    [switch]$SkipBuild,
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

if (-not $SkipBuild) {
    $buildArgs = @{ Flavor = $Flavor }
    if ($PythonPath) { $buildArgs["PythonPath"] = $PythonPath }
    if ($CheckpointPath) { $buildArgs["CheckpointPath"] = $CheckpointPath }
    & (Join-Path $repoRoot "build_windows_app.ps1") @buildArgs
    if ($LASTEXITCODE -ne 0) {
        throw "App build failed."
    }
}

$issPath = Join-Path $repoRoot "installer\HPCMTool.iss"
if (-not (Test-Path $issPath)) {
    throw "Missing installer script: $issPath"
}

$isccCandidates = @(
    (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)
$iscc = $null
foreach ($candidate in $isccCandidates) {
    if (Test-Path $candidate) {
        $iscc = $candidate
        break
    }
}
if (-not $iscc) {
    throw "ISCC.exe not found. Install Inno Setup 6 first."
}

$srcDir = Join-Path $repoRoot ("dist\" + $Flavor + "\HPCMTool")
if (-not (Test-Path $srcDir)) {
    throw "Packaged app directory not found: $srcDir"
}

$outBase = if ($Flavor -eq "cpu") { "HPCMTool-Setup-CPU" } else { "HPCMTool-Setup-CUDA" }
$appName = if ($Flavor -eq "cpu") { "HPCM Tool (CPU)" } else { "HPCM Tool (CUDA)" }

Write-Host "Compiling installer with Inno Setup ($Flavor)..."
Push-Location (Join-Path $repoRoot "installer")
try {
    & $iscc "/DMySourceDir=$srcDir" "/DMyOutputBase=$outBase" "/DMyAppName=$appName" $issPath
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup compile failed."
    }
}
finally {
    Pop-Location
}

$setupPath = Join-Path $repoRoot ("installer\dist\" + $outBase + ".exe")
if (-not (Test-Path $setupPath)) {
    throw "Installer compile completed but output not found: $setupPath"
}

Write-Host ""
Write-Host "Installer ready:"
Write-Host "  $setupPath"
