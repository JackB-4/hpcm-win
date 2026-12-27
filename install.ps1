<#
.SYNOPSIS
    HPCM v2.2 One-Line Installer & Over-The-Air (OTA) Updater for Windows 10/11.
.DESCRIPTION
    Run once to install; run again anytime to update in-place over the air (preserving custom models & settings).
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
$DefaultModelName = "HPCM-v2.hpcmq"
$InstallRoot = Join-Path $env:LOCALAPPDATA "HPCM"
$BinDir      = Join-Path $InstallRoot "bin"
$ModelsDir   = Join-Path $InstallRoot "models"
$VersionFile = Join-Path $InstallRoot "version.txt"
$UninstPath  = Join-Path $InstallRoot "uninstall.ps1"

function Write-Step([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Ok([string]$Msg)   { Write-Host "  [OK] $Msg" -ForegroundColor Green }
function Write-Warn([string]$Msg) { Write-Host "  [!] $Msg" -ForegroundColor Yellow }

function Broadcast-EnvChange {
    try {
        Add-Type -Namespace HpcmWin32 -Name NativeNotify -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError=true, CharSet=System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam, uint fuFlags, uint uTimeout, out System.UIntPtr lpdwResult);
"@ -ErrorAction SilentlyContinue | Out-Null
        $res = [System.UIntPtr]::Zero
        [HpcmWin32.NativeNotify]::SendMessageTimeout([System.IntPtr]0xFFFF, 0x001A, [System.UIntPtr]::Zero, "Environment", 0x0002, 2000, [ref]$res) | Out-Null
    } catch {}
}

Write-Host ""
Write-Host "  HPCM v2.2 - Native GPU (CUDA PTX / D3D12 SM6.4) & Multi-ISA CPU Neural Image Codec" -ForegroundColor White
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
$modelFileName = $DefaultModelName
$localZip = ""

if ($LocalBuildDir) {
    $LocalBuildDir = (Resolve-Path $LocalBuildDir).Path
    $targetTag = "v2.2.0-local"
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
    $headers = @{ "User-Agent" = "HPCM-Installer/2.2"; "Accept" = "application/vnd.github+json" }
    $rel = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 30
    $targetTag = [string]$rel.tag_name
    $zipAsset = $rel.assets | Where-Object { $_.name -eq "hpcm-win-x64.zip" } | Select-Object -First 1
    $modelAsset = $rel.assets | Where-Object { $_.name -eq $DefaultModelName } | Select-Object -First 1
    if (-not $modelAsset) {
        $modelAsset = $rel.assets | Where-Object { $_.name -eq "General-v1.hpcmq" } | Select-Object -First 1
    }
    if (-not $zipAsset) { throw "Release $targetTag is missing hpcm-win-x64.zip asset." }
    $zipUrl = $zipAsset.browser_download_url
    if ($modelAsset) {
        $modelUrl = $modelAsset.browser_download_url
        $modelFileName = [string]$modelAsset.name
    }
}

$needBinaryInstall = $true
if ($isUpdate -and ($installedVer -eq $targetTag) -and (-not $Force)) {
    Write-Ok "HPCM is already up to date ($installedVer)."
    Write-Step "Verifying Windows WIC, Explorer & model setup..."
    $needBinaryInstall = $false
} elseif ($isUpdate) {
    Write-Step "Updating HPCM: $installedVer -> $targetTag (custom models & settings preserved)"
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
            if ($item.Name -eq "uninstall.ps1") {
                Copy-Item -Force $item.FullName $UninstPath
                continue
            }
            if ($item.Name -eq "install.ps1") {
                continue
            }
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

# Ensure local offline uninstaller exists at %LOCALAPPDATA%\HPCM\uninstall.ps1
if (-not (Test-Path $UninstPath)) {
    if ($LocalBuildDir) {
        $repoUninst = Join-Path (Split-Path -Parent $LocalBuildDir) "uninstall.ps1"
        if (Test-Path $repoUninst) { Copy-Item -Force $repoUninst $UninstPath }
    } else {
        try {
            Invoke-WebRequest -Uri "https://raw.githubusercontent.com/$Repo/main/uninstall.ps1" -OutFile $UninstPath -UseBasicParsing
        } catch {}
    }
}

# Download default quantized model (HPCM-v2.hpcmq) if not installed yet (also upgrades v2.1 installs smoothly!)
$dstDefaultModel = Join-Path $ModelsDir $modelFileName
if (-not $SkipModel -and (-not (Test-Path $dstDefaultModel))) {
    if ($LocalBuildDir) {
        $searchRoots = @(
            $LocalBuildDir,
            (Join-Path (Split-Path -Parent $LocalBuildDir) "..\Trained Models")
        )
        $localModel = $null
        foreach ($sr in $searchRoots) {
            if (Test-Path $sr) {
                $localModel = Get-ChildItem -Path $sr -Filter $modelFileName -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($localModel) { break }
            }
        }
        if ($localModel) {
            Write-Step "Copying default quantized model $($localModel.Name) (~87 MB)..."
            Copy-Item -Force $localModel.FullName $dstDefaultModel
            Write-Ok "Installed default model: $($localModel.Name)"
        }
    } elseif ($modelUrl) {
        Write-Step "Downloading default quantized model $modelFileName (~87 MB, 4x smaller than PyTorch FP32)..."
        Invoke-WebRequest -Uri $modelUrl -OutFile $dstDefaultModel -UseBasicParsing
        Write-Ok "Downloaded $modelFileName"
    } else {
        Write-Warn "No default .hpcmq model asset found. Place any .hpcmq model in $ModelsDir."
    }
} else {
    $existingModels = @(Get-ChildItem -Path $ModelsDir -Filter "*.hpcmq" -ErrorAction SilentlyContinue)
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

# Add bin dir to User PATH (idempotent, case-insensitive)
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathParts = @($userPath -split ";" | Where-Object { $_ -ne "" })
$hasBin = $false
foreach ($pp in $pathParts) {
    if ($pp.TrimEnd('\') -ieq $BinDir.TrimEnd('\')) { $hasBin = $true; break }
}
if (-not $hasBin) {
    $newPath = ($pathParts + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path = "$BinDir;$env:Path"
    Broadcast-EnvChange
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
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM" -Name "(default)" -Value "Compress to .hpcm (HPCM)"
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command" -Name "(default)" -Value "`"$hpcmExe`" encode `"%1`""

# Register Windows Settings -> Apps -> Installed apps (Add/Remove Programs) entry
$arpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HPCMWin"
New-Item -Path $arpKey -Force | Out-Null
$cleanVer = $targetTag.TrimStart('v', 'V')
$totalKb = [int](((Get-ChildItem -Path $InstallRoot -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum) / 1KB)
if ($totalKb -lt 1024) { $totalKb = 1200 }
Set-ItemProperty -Path $arpKey -Name "DisplayName"          -Value "HPCM Win"
Set-ItemProperty -Path $arpKey -Name "DisplayVersion"       -Value $cleanVer
Set-ItemProperty -Path $arpKey -Name "Publisher"            -Value "JackB-4"
Set-ItemProperty -Path $arpKey -Name "InstallLocation"      -Value $InstallRoot
Set-ItemProperty -Path $arpKey -Name "DisplayIcon"          -Value "$guiExe,0"
Set-ItemProperty -Path $arpKey -Name "URLInfoAbout"         -Value "https://github.com/$Repo"
Set-ItemProperty -Path $arpKey -Name "UninstallString"      -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$UninstPath`" -Yes"
Set-ItemProperty -Path $arpKey -Name "QuietUninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$UninstPath`" -Yes"
Set-ItemProperty -Path $arpKey -Name "EstimatedSize"        -Type DWord -Value $totalKb
Set-ItemProperty -Path $arpKey -Name "NoModify"             -Type DWord -Value 1
Set-ItemProperty -Path $arpKey -Name "NoRepair"             -Type DWord -Value 1
Write-Ok "Registered in Windows Settings -> Installed apps (one-click uninstall)"

# Register MSIX Windows Image Extension (enables sandboxed Windows 11 Photos app!)
if (-not $NoMsix) {
    Write-Step "Registering Windows 11 Photos MSIX Image Extension..."
    $manifestPath = Join-Path $BinDir "AppxManifest.xml"
    $msixPath     = Join-Path $BinDir "HPCMImageExtension.msix"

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
            Write-Ok "Registered HPCMImageExtension for Windows 11 Photos (MSIX AppExtension)"
        } catch {
            # Try 2: Sideload signed .msix if present
            if (Test-Path $msixPath) {
                try {
                    Add-AppxPackage -Path $msixPath -ForceApplicationShutdown -ErrorAction Stop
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
    $sc.Description = "HPCM v2.2 Neural Image Codec"
    $sc.Save()
    Write-Ok "Created Start Menu shortcut (HPCM)"
} catch {}

# Start warm background codec service (auto-sleeps after 5 min idle)
try { & $hpcmExe service start | Out-Null } catch {}

Write-Host ""
Write-Host "  Done! HPCM $targetTag is installed (default model: $modelFileName)." -ForegroundColor Green
Write-Host "  - Open a new terminal and run:  hpcm bench" -ForegroundColor Gray
Write-Host "  - Update anytime with:          hpcm update   (or re-run this one-liner)" -ForegroundColor Gray
Write-Host "  - Uninstall anytime with:       hpcm uninstall  (or Settings -> Installed apps)" -ForegroundColor Gray
Write-Host "  - Right-click any photo -> 'Compress to .hpcm (HPCM)'" -ForegroundColor Gray
Write-Host ""
