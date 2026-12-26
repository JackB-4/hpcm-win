<#
.SYNOPSIS
    HPCM v2 One-Line Installer & Over-The-Air (OTA) Updater for Windows 10/11.
.DESCRIPTION
    Run once to install; run again anytime to update in-place over the air (preserving models & settings).
    One-liner:
      irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipModel,
    [switch]$NoMsix,
    [string]$LocalBuildDir = "",
    [string]$Version = "latest"
)

$ErrorActionPreference = "Stop"
$Repo = "JackB-4/hpcm-win"
$InstallRoot = Join-Path $env:LOCALAPPDATA "HPCM"
$BinDir      = Join-Path $InstallRoot "bin"
$ModelsDir   = Join-Path $InstallRoot "models"
$VersionFile = Join-Path $InstallRoot "version.txt"

function Write-Step([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Ok([string]$Msg)   { Write-Host "  [OK] $Msg" -ForegroundColor Green }
function Write-Warn([string]$Msg) { Write-Host "  [!] $Msg" -ForegroundColor Yellow }

Write-Host ""
Write-Host "  HPCM v2.1 - Native GPU (CUDA PTX / D3D12 SM6.4) & Multi-ISA CPU Neural Image Codec" -ForegroundColor White
Write-Host "  Install / Over-The-Air Updater" -ForegroundColor DarkGray
Write-Host ""

New-Item -ItemType Directory -Force -Path $InstallRoot, $BinDir, $ModelsDir | Out-Null

# Clean up any leftover .old hot-swapped DLLs from previous updates
Get-ChildItem -Path $BinDir -Filter "*.old" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

$installedVer = if (Test-Path $VersionFile) { (Get-Content $VersionFile -Raw).Trim() } else { "" }
$isUpdate = -not [string]::IsNullOrWhiteSpace($installedVer)

# Resolve release metadata (remote GitHub OTA or local build directory)
$targetTag = ""
$zipUrl = ""
$modelUrl = ""
$localZip = ""

if ($LocalBuildDir) {
    $targetTag = "v2.1.0-local"
    $localZip = Join-Path $LocalBuildDir "hpcm-win-x64.zip"
    if (-not (Test-Path $localZip)) { throw "Local release zip not found: $localZip" }
    Write-Step "Installing from local build: $LocalBuildDir"
} else {
    Write-Step "Checking latest release from github.com/$Repo..."
    $apiUrl = if ($Version -eq "latest") {
        "https://api.github.com/repos/$Repo/releases/latest"
    } else {
        "https://api.github.com/repos/$Repo/releases/tags/$Version"
    }
    $headers = @{ "User-Agent" = "HPCM-Installer/2.0"; "Accept" = "application/vnd.github+json" }
    $rel = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 30
    $targetTag = [string]$rel.tag_name
    $zipAsset = $rel.assets | Where-Object { $_.name -eq "hpcm-win-x64.zip" } | Select-Object -First 1
    $modelAsset = $rel.assets | Where-Object { $_.name -eq "General-v1.hpcmq" } | Select-Object -First 1
    if (-not $zipAsset) { throw "Release $targetTag is missing hpcm-win-x64.zip asset." }
    $zipUrl = $zipAsset.browser_download_url
    if ($modelAsset) { $modelUrl = $modelAsset.browser_download_url }
}

$needBinaryInstall = $true
if ($isUpdate -and ($installedVer -eq $targetTag) -and (-not $Force)) {
    Write-Ok "HPCM is already up to date ($installedVer)."
    Write-Step "Verifying Windows WIC, Explorer & model setup..."
    $needBinaryInstall = $false
} elseif ($isUpdate) {
    Write-Step "Updating HPCM: $installedVer -> $targetTag (models & settings preserved)"
} else {
    Write-Step "Installing HPCM $targetTag -> $InstallRoot"
}

if ($needBinaryInstall) {
    # Gracefully stop warm background service if running
    $hpcmExe = Join-Path $BinDir "hpcm.exe"
    if (Test-Path $hpcmExe) {
        try { & $hpcmExe service stop | Out-Null } catch {}
    }
    Get-Process -Name "hpcm_svc" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 250

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hpcm_install_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    try {
        $zipPath = if ($localZip) { $localZip } else { Join-Path $tmpDir "hpcm-win-x64.zip" }
        if (-not $localZip) {
            Write-Step "Downloading native runtime ($targetTag)..."
            Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
        }
        $extractDir = Join-Path $tmpDir "pkg"
        if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)

        # Safe hot-swap of binaries (if Explorer holds hpcm_wic.dll open, rename to .old first!)
        foreach ($item in Get-ChildItem -Path $extractDir -File) {
            $dst = Join-Path $BinDir $item.Name
            if (Test-Path $dst) {
                try {
                    Remove-Item -Force $dst -ErrorAction Stop
                } catch {
                    $bak = "$dst.$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()).old"
                    Move-Item -Force $dst $bak
                }
            }
            Copy-Item -Force $item.FullName $dst
        }
        Set-Content -Path $VersionFile -Value $targetTag -Encoding ASCII -NoNewline
        Write-Ok "Installed native runtime ($targetTag)"
    }
    finally {
        Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    }
}

# Download default quantized model if no .hpcmq model exists yet
$existingModels = @(Get-ChildItem -Path $ModelsDir -Filter "*.hpcmq" -ErrorAction SilentlyContinue)
if (-not $SkipModel -and $existingModels.Count -eq 0) {
    if ($LocalBuildDir) {
        $localModel = Get-ChildItem -Path (Join-Path (Split-Path -Parent $LocalBuildDir) "..\Trained Models") -Filter "General-v1.hpcmq" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($localModel) {
            Write-Step "Copying quantized model $($localModel.Name) (~87 MB)..."
            Copy-Item -Force $localModel.FullName (Join-Path $ModelsDir $localModel.Name)
            Write-Ok "Installed model: $($localModel.Name)"
        }
    } elseif ($modelUrl) {
        $dstModel = Join-Path $ModelsDir "General-v1.hpcmq"
        Write-Step "Downloading quantized General-v1 model (~87 MB, 4x smaller than PyTorch FP32)..."
        Invoke-WebRequest -Uri $modelUrl -OutFile $dstModel -UseBasicParsing
        Write-Ok "Downloaded General-v1.hpcmq"
    } else {
        Write-Warn "No .hpcmq model found in $ModelsDir. Place any .hpcmq model there (convert .pth.tar with tools/convert_hpcmq.py)."
    }
} else {
    Write-Ok "Found $($existingModels.Count) quantized model(s) in $ModelsDir"
}

# Grant ALL APPLICATION PACKAGES (Windows 11 Photos AppContainer sandbox) Read & Execute access!
Write-Step "Configuring AppContainer permissions for Windows Photos..."
try {
    & icacls $InstallRoot /grant "*S-1-15-2-1:(OI)(CI)RX" /T /Q | Out-Null
    Write-Ok "Granted AppContainer read/execute ACLs on $InstallRoot"
} catch {
    Write-Warn "Could not update ACLs (non-fatal): $_"
}

# Store ModelsDir in HKCU\Software\HPCM so hpcm_wic.dll always finds models even from MSIX sandbox
New-Item -Path "HKCU:\Software\HPCM" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "ModelsDir" -Value $ModelsDir
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "InstallDir" -Value $InstallRoot
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "Version" -Value $targetTag

# Add bin dir to User PATH (idempotent)
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathParts = @($userPath -split ";" | Where-Object { $_ -ne "" })
if ($pathParts -notcontains $BinDir) {
    $newPath = ($pathParts + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path = "$BinDir;$env:Path"
    Write-Ok "Added $BinDir to User PATH"
}

# Register native WIC Codec + Explorer Thumbnail Provider (per-user + machine if elevated)
Write-Step "Registering Windows Imaging Component (WIC) codec & File Explorer thumbnails..."
$wicDll = Join-Path $BinDir "hpcm_wic.dll"
$regProc = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$wicDll`"" -Wait -PassThru
if ($regProc.ExitCode -eq 0) {
    Write-Ok "Registered WIC Decoder & Explorer IThumbnailProvider"
} else {
    Write-Warn "regsvr32 returned exit code $($regProc.ExitCode)"
}

# Register Explorer right-click context menus & .hpcm file type
$hpcmExe = Join-Path $BinDir "hpcm.exe"
$guiExe  = Join-Path $BinDir "hpcm_gui.exe"

New-Item -Path "HKCU:\Software\Classes\.hpcm" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "(default)" -Value "HPCM.Image.2"
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "Content Type" -Value "image/x-hpcm"
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "PerceivedType" -Value "image"

New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2" -Name "(default)" -Value "HPCM Neural Compressed Image"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open" -Name "(default)" -Value "Open with HPCM"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open\command" -Name "(default)" -Value "`"$hpcmExe`" `"%1`""

New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG" -Name "(default)" -Value "Convert to PNG (HPCM)"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG\command" -Name "(default)" -Value "`"$hpcmExe`" decode `"%1`""

New-Item -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM" -Name "(default)" -Value "Compress to .hpcm (HPCM v2)"
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command" -Name "(default)" -Value "`"$hpcmExe`" encode `"%1`""

# Register MSIX Windows Image Extension (enables sandboxed Windows 11 Photos app!)
if (-not $NoMsix) {
    Write-Step "Registering Windows 11 Photos MSIX Image Extension..."
    $manifestPath = Join-Path $BinDir "AppxManifest.xml"
    $msixPath     = Join-Path $BinDir "HPCMImageExtension.msix"
    $msixOk = $false

    # Ensure minimal PNG assets exist next to AppxManifest.xml for loose Developer-Mode registration
    $assetsDir = Join-Path $BinDir "Assets"
    if ((Test-Path $manifestPath) -and (-not (Test-Path (Join-Path $assetsDir "StoreLogo.png")))) {
        New-Item -ItemType Directory -Force -Path $assetsDir | Out-Null
        try {
            Add-Type -AssemblyName System.Drawing
            foreach ($pair in @(@("StoreLogo.png",50), @("AppList.png",44), @("MedTile.png",150))) {
                $bmp = New-Object System.Drawing.Bitmap($pair[1], $pair[1])
                $g = [System.Drawing.Graphics]::FromImage($bmp)
                $g.Clear([System.Drawing.Color]::FromArgb(255, 22, 92, 168))
                $g.Dispose()
                $bmp.Save((Join-Path $assetsDir $pair[0]), [System.Drawing.Imaging.ImageFormat]::Png)
                $bmp.Dispose()
            }
        } catch {}
    }

    # Try 1: Register AppxManifest directly (works seamlessly if Windows Developer Mode is enabled!)
    if (Test-Path $manifestPath) {
        try {
            Add-AppxPackage -Register $manifestPath -ForceApplicationShutdown -ErrorAction Stop
            $msixOk = $true
            Write-Ok "Registered HPCMImageExtension for Windows 11 Photos (MSIX AppExtension)"
        } catch {
            # Try 2: Sideload signed .msix if present
            if (Test-Path $msixPath) {
                try {
                    Add-AppxPackage -Path $msixPath -ForceApplicationShutdown -ErrorAction Stop
                    $msixOk = $true
                    Write-Ok "Installed HPCMImageExtension.msix for Windows 11 Photos"
                } catch {
                    Write-Warn "Windows 11 Photos MSIX extension requires Developer Mode enabled (Settings -> System -> For developers -> Developer Mode) or trusting the local cert."
                    Write-Warn "File Explorer thumbnails, classic WIC apps, right-click Compress/Convert, CLI & GUI are already active!"
                }
            }
        }
    }
}

# Create Start Menu shortcut for native GUI
try {
    $startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $startMenu "HPCM.lnk"))
    $sc.TargetPath = $guiExe
    $sc.WorkingDirectory = $BinDir
    $sc.Description = "HPCM v2 Neural Image Codec"
    $sc.Save()
    Write-Ok "Created Start Menu shortcut (HPCM)"
} catch {}

# Start warm background codec service (auto-sleeps after 5 min idle)
try { & $hpcmExe service start | Out-Null } catch {}

Write-Host ""
Write-Host "  Done! HPCM $targetTag is installed." -ForegroundColor Green
Write-Host "  - Open a new terminal and run:  hpcm bench" -ForegroundColor Gray
Write-Host "  - Update anytime with:          hpcm update   (or re-run this one-liner)" -ForegroundColor Gray
Write-Host "  - Right-click any photo -> 'Compress to .hpcm (HPCM v2)'" -ForegroundColor Gray
Write-Host ""
