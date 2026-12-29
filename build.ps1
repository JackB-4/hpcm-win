# One-command native C++20 build script for HPCM v2 (Zero Python / Zero CUDA runtime!)
# Produces: hpcm_core.dll, hpcm_wic.dll, hpcm_svc.exe, hpcm.exe, hpcm_gui.exe, HPCMImageExtension.msix, and release zip!
[CmdletBinding()]
param(
    [switch]$SignMsix,
    [switch]$PackageRelease
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$native   = Join-Path $repoRoot "native"
$buildDir = Join-Path $repoRoot "build"
$objDir   = Join-Path $buildDir "obj"
$binDir   = Join-Path $buildDir "bin"

New-Item -ItemType Directory -Force -Path $objDir, $binDir | Out-Null

# 1. Compile HLSL SM 6.4 & Vulkan 1.3 CoopMatrix compute shaders -> embedded headers
Write-Host "=== [1/6] Compiling HLSL SM 6.4 & Vulkan 1.3 SPIR-V shaders ===" -ForegroundColor Cyan
& powershell -ExecutionPolicy Bypass -File (Join-Path $native "core\shaders\compile_shaders.ps1")
if ($LASTEXITCODE -ne 0) { throw "HLSL shader compilation failed." }
& powershell -ExecutionPolicy Bypass -File (Join-Path $native "core\shaders\vulkan\compile_spv.ps1")
if ($LASTEXITCODE -ne 0) { throw "Vulkan SPIR-V shader compilation failed." }

# Locate VS 2022 vcvars64.bat
$vcvars = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) { throw "Visual Studio 2022 C++ Build Tools (vcvars64.bat) not found." }

function Invoke-MSVC([string]$Title, [string]$Cmd) {
    Write-Host "=== $Title ===" -ForegroundColor Cyan
    & cmd /c "`"$vcvars`" >nul && $Cmd"
    if ($LASTEXITCODE -ne 0) { throw "$Title failed (exit $LASTEXITCODE)." }
}

$inc = "/I`"$native\include`" /I`"$native\core`""
# Universal x64 baseline (NO /arch:AVX2) so binaries launch crash-free on EVERY 64-bit Windows CPU since 2003!
# /utf-8 ensures all Unicode literals (em-dash, arrows, filenames) render cleanly with zero mojibake!
$cflags      = "/nologo /utf-8 /O2 /Oi /EHsc /std:c++20 /MD /DNDEBUG $inc"
$cflagsAvx2  = "$cflags /arch:AVX2"
$cflagsAvx5  = "$cflags /arch:AVX512"

# Compile per-binary Win32 resources (VS_VERSION_INFO on all 5 PE binaries + Fluent photo icon + asInvoker/DPI manifest)
$resCore = Join-Path $objDir "hpcm_core.res"
$resWic  = Join-Path $objDir "hpcm_wic.res"
$resSvc  = Join-Path $objDir "hpcm_svc.res"
$resCli  = Join-Path $objDir "hpcm_cli.res"
$resGui  = Join-Path $objDir "hpcm_gui.res"
$verRc   = "$native\assets\hpcm_ver.rc"
Invoke-MSVC "[1b/6] Compiling Win32 VERSIONINFO, icons & asInvoker manifests" (
    "rc /nologo /DVER_TARGET=1 /fo `"$resCore`" `"$verRc`" && " +
    "rc /nologo /DVER_TARGET=2 /fo `"$resWic`" `"$verRc`" && " +
    "rc /nologo /DVER_TARGET=3 /fo `"$resSvc`" `"$verRc`" && " +
    "rc /nologo /DVER_TARGET=4 /fo `"$resCli`" `"$verRc`" && " +
    "rc /nologo /DVER_TARGET=5 /fo `"$resGui`" `"$verRc`""
)

# 2. Build hpcm_core.dll (Zero-bloat CUDA PTX + Vulkan XMX/WMMA + D3D12 SM6.4 + 5-tier CPU)
Invoke-MSVC "[2/6] Building hpcm_core.dll" (
    "cl $cflags /DHPCM_CORE_EXPORTS /c " +
    "`"$native\core\hpcm_model.cpp`" `"$native\core\hpcm_codec.cpp`" `"$native\core\hpcm_gpu_cuda.cpp`" `"$native\core\hpcm_gpu_vulkan.cpp`" `"$native\core\hpcm_gpu_d3d12.cpp`" `"$native\core\hpcm_cpu_sse.cpp`" " +
    "/Fo:`"$objDir\\`" && " +
    "cl $cflagsAvx2 /DHPCM_CORE_EXPORTS /c `"$native\core\hpcm_cpu.cpp`" `"$native\core\hpcm_cpu_vnni.cpp`" /Fo:`"$objDir\\`" && " +
    "cl $cflagsAvx5 /DHPCM_CORE_EXPORTS /c `"$native\core\hpcm_cpu_avx512.cpp`" /Fo:`"$objDir\\`" && " +
    "link /nologo /DLL /OUT:`"$binDir\hpcm_core.dll`" /IMPLIB:`"$binDir\hpcm_core.lib`" " +
    "`"$resCore`" `"$objDir\hpcm_model.obj`" `"$objDir\hpcm_codec.obj`" `"$objDir\hpcm_gpu_cuda.obj`" `"$objDir\hpcm_gpu_vulkan.obj`" `"$objDir\hpcm_gpu_d3d12.obj`" " +
    "`"$objDir\hpcm_cpu_sse.obj`" `"$objDir\hpcm_cpu.obj`" `"$objDir\hpcm_cpu_vnni.obj`" `"$objDir\hpcm_cpu_avx512.obj`" " +
    "ole32.lib oleaut32.lib windowscodecs.lib d3d12.lib dxgi.lib cabinet.lib"
)

# 3. Build hpcm_wic.dll (Windows Imaging Component IWICBitmapDecoder + Explorer IThumbnailProvider)
Invoke-MSVC "[3/6] Building hpcm_wic.dll" (
    "cl $cflags /LD `"$native\wic\hpcm_wic.cpp`" " +
    "/Fo:`"$objDir\\`" /Fe:`"$binDir\hpcm_wic.dll`" /link `"$resWic`" /DEF:`"$native\wic\hpcm_wic.def`" `"$binDir\hpcm_core.lib`" ole32.lib oleaut32.lib windowscodecs.lib advapi32.lib shell32.lib gdi32.lib"
)

# 4. Build hpcm_svc.exe (Warm background codec service + opt-in Rename-to-Convert watcher)
Invoke-MSVC "[4/6] Building hpcm_svc.exe" (
    "cl $cflags `"$native\service\hpcm_svc.cpp`" " +
    "/Fo:`"$objDir\\`" /Fe:`"$binDir\hpcm_svc.exe`" /link /SUBSYSTEM:WINDOWS /MANIFEST:NO `"$resSvc`" `"$binDir\hpcm_core.lib`" user32.lib gdi32.lib ole32.lib oleaut32.lib shell32.lib advapi32.lib windowscodecs.lib comctl32.lib"
)

# 5. Build hpcm.exe (CLI + Bench + OTA Updater) & hpcm_gui.exe (Native Win32 GUI + Photos Launcher)
Invoke-MSVC "[5/6] Building hpcm.exe & hpcm_gui.exe" (
    "cl $cflags `"$native\cli\hpcm_cli.cpp`" " +
    "/Fo:`"$objDir\\`" /Fe:`"$binDir\hpcm.exe`" /link /MANIFEST:NO `"$resCli`" `"$binDir\hpcm_core.lib`" advapi32.lib ole32.lib oleaut32.lib shell32.lib windowscodecs.lib winhttp.lib && " +
    "cl $cflags `"$native\gui\hpcm_gui.cpp`" " +
    "/Fo:`"$objDir\\`" /Fe:`"$binDir\hpcm_gui.exe`" /link /SUBSYSTEM:WINDOWS /MANIFEST:NO `"$resGui`" `"$binDir\hpcm_core.lib`" user32.lib gdi32.lib comctl32.lib comdlg32.lib shell32.lib ole32.lib oleaut32.lib windowscodecs.lib advapi32.lib"
)

# 6. Build MSIX Windows Image Extension package
Write-Host "=== [6/6] Packaging MSIX Windows Image Extension ===" -ForegroundColor Cyan
$msixArgs = @("-BinDir", $binDir, "-OutMsix", (Join-Path $buildDir "HPCMImageExtension.msix"))
if ($SignMsix) { $msixArgs += "-SelfSign" }
& powershell -ExecutionPolicy Bypass -File (Join-Path $native "msix\build_msix.ps1") @msixArgs
if ($LASTEXITCODE -ne 0) { throw "MSIX packaging failed." }

Write-Host ""
Write-Host "Build succeeded! Native binary footprint:" -ForegroundColor Green
$totalBytes = 0
foreach ($f in @("hpcm_core.dll", "hpcm_wic.dll", "hpcm_svc.exe", "hpcm.exe", "hpcm_gui.exe")) {
    $it = Get-Item (Join-Path $binDir $f)
    $totalBytes += $it.Length
    Write-Host ("  {0,-18} {1,8:N1} KB" -f $f, ($it.Length / 1KB))
}
Write-Host ("  {0,-18} {1,8:N1} KB  (vs 461,525 KB old PyTorch installer!)" -f "TOTAL RUNTIME", ($totalBytes / 1KB))

if ($PackageRelease) {
    $relZip = Join-Path $buildDir "hpcm-win-x64.zip"
    if (Test-Path $relZip) { Remove-Item -Force $relZip }
    $stage = Join-Path $buildDir "_rel_stage"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    foreach ($f in @("hpcm_core.dll", "hpcm_wic.dll", "hpcm_svc.exe", "hpcm.exe", "hpcm_gui.exe")) {
        Copy-Item (Join-Path $binDir $f) $stage -Force
    }
    Copy-Item (Join-Path $buildDir "HPCMImageExtension.msix") $stage -Force
    Copy-Item (Join-Path $repoRoot "native\msix\AppxManifest.xml") $stage -Force
    $stageAssets = Join-Path $stage "Assets"
    New-Item -ItemType Directory -Force -Path $stageAssets | Out-Null
    Copy-Item (Join-Path $repoRoot "native\msix\Assets\*.png") $stageAssets -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $repoRoot "install.ps1") $stage -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $repoRoot "uninstall.ps1") $stage -Force -ErrorAction SilentlyContinue
    Compress-Archive -Path "$stage\*" -DestinationPath $relZip -CompressionLevel Optimal
    Remove-Item -Recurse -Force $stage
    Write-Host ("Packaged release zip: {0} ({1:N1} KB)" -f $relZip, ((Get-Item $relZip).Length / 1KB)) -ForegroundColor Green
}
