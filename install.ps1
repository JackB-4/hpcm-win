<#
.SYNOPSIS
    HPCM v2.6 One-Line Installer & Over-The-Air (OTA) Updater for Windows 10/11.
.DESCRIPTION
    Run once to install; run again anytime to update in-place over the air.
    One-liner:
      irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipModel,
    [switch]$NoMsix,
    [switch]$Watch,
    [switch]$NoWatch,
    [switch]$NonInteractive,
    [string]$LocalBuildDir = "",
    [string]$Version = "latest"
)

$ErrorActionPreference = "Stop"
$Repo = "JackB-4/hpcm-win"
$DefaultModelName = "HPCM.hpcmq"
$InstallRoot = Join-Path $env:LOCALAPPDATA "HPCM"
$BinDir      = Join-Path $InstallRoot "bin"
$ModelsDir   = Join-Path $InstallRoot "models"
$VersionFile = Join-Path $InstallRoot "version.txt"
$UninstPath  = Join-Path $InstallRoot "uninstall.ps1"

function Write-Step([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Ok([string]$Msg)   { Write-Host "  [OK] $Msg" -ForegroundColor Green }
function Write-Warn([string]$Msg) { Write-Host "  [!] $Msg" -ForegroundColor Yellow }

function Get-FileSha256Hex([string]$Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            $bytes = $sha.ComputeHash($fs)
            return ([System.BitConverter]::ToString($bytes) -replace "-", "").ToLowerInvariant()
        } finally { $fs.Dispose() }
    } finally { $sha.Dispose() }
}

function Test-DeveloperModeEnabled {
    try {
        $val = (Get-ItemProperty -Path "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock" -Name "AllowDevelopmentWithoutDevLicense" -ErrorAction SilentlyContinue).AllowDevelopmentWithoutDevLicense
        return ($val -eq 1)
    } catch {
        return $false
    }
}

function Broadcast-ShellAndEnvChange {
    try {
        Add-Type -Namespace HpcmWin32 -Name NativeNotify -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError=true, CharSet=System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam, uint fuFlags, uint uTimeout, out System.UIntPtr lpdwResult);
[System.Runtime.InteropServices.DllImport("shell32.dll")]
public static extern void SHChangeNotify(int wEventId, uint uFlags, System.IntPtr dwItem1, System.IntPtr dwItem2);
"@ -ErrorAction SilentlyContinue | Out-Null
        $res = [System.UIntPtr]::Zero
        [HpcmWin32.NativeNotify]::SendMessageTimeout([System.IntPtr]0xFFFF, 0x001A, [System.UIntPtr]::Zero, "Environment", 0x0002, 2000, [ref]$res) | Out-Null
        [HpcmWin32.NativeNotify]::SHChangeNotify(0x08000000, 0x0000, [System.IntPtr]::Zero, [System.IntPtr]::Zero)
    } catch {}
}

Write-Host ""
Write-Host "  HPCM v2.6 - Native GPU (CUDA / Vulkan XMX+WMMA / D3D12) & Multi-ISA CPU Neural Image Codec" -ForegroundColor White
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
$modelExpectedSha256 = ""
$modelExpectedSize = 0
$localZip = ""

if ($LocalBuildDir) {
    $LocalBuildDir = (Resolve-Path $LocalBuildDir).Path
    $targetTag = "v2.6.0-local"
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
    $headers = @{ "User-Agent" = "HPCM-Installer/2.6.0"; "Accept" = "application/vnd.github+json" }
    $rel = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 30
    $targetTag = [string]$rel.tag_name
    $zipAsset = $rel.assets | Where-Object { $_.name -eq "hpcm-win-x64.zip" } | Select-Object -First 1
    $modelAsset = $rel.assets | Where-Object { $_.name -eq $DefaultModelName } | Select-Object -First 1
    if (-not $zipAsset) { throw "Release $targetTag is missing hpcm-win-x64.zip asset." }
    $zipUrl = $zipAsset.browser_download_url
    $modelExpectedSha256 = ""
    $modelExpectedSize = 0
    if ($modelAsset) {
        $modelUrl = $modelAsset.browser_download_url
        $modelFileName = [string]$modelAsset.name
        if ($modelAsset.size) { $modelExpectedSize = [int64]$modelAsset.size }
        if ($modelAsset.digest -and ([string]$modelAsset.digest).StartsWith("sha256:", [System.StringComparison]::OrdinalIgnoreCase)) {
            $modelExpectedSha256 = ([string]$modelAsset.digest).Substring(7).ToLowerInvariant()
        }
    }
}

$needBinaryInstall = $true
if ($isUpdate -and ($installedVer -eq $targetTag) -and (-not $Force)) {
    Write-Ok "HPCM is already up to date ($installedVer)."
    Write-Step "Verifying Windows Photos, WIC, Explorer, rename-watcher & model setup..."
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
        $pkgAssets = Join-Path $extractDir "Assets"
        if (Test-Path $pkgAssets) {
            $dstAssets = Join-Path $BinDir "Assets"
            New-Item -ItemType Directory -Force -Path $dstAssets | Out-Null
            Copy-Item -Force (Join-Path $pkgAssets "*") $dstAssets -ErrorAction SilentlyContinue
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

# Download or refresh the single default quantized model (HPCM.hpcmq) ONLY if missing or actually changed!
$dstDefaultModel = Join-Path $ModelsDir $modelFileName
$needModel = (-not (Test-Path $dstDefaultModel)) -or $Force
if ((-not $needModel) -and (Test-Path $dstDefaultModel)) {
    if ($modelExpectedSha256) {
        $localHash = Get-FileSha256Hex $dstDefaultModel
        if ($localHash -ne $modelExpectedSha256) { $needModel = $true }
    } elseif ($modelExpectedSize -gt 0) {
        $localSize = (Get-Item -Path $dstDefaultModel).Length
        if ($localSize -ne $modelExpectedSize) { $needModel = $true }
    }
}
if (-not $SkipModel -and $needModel) {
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
            Write-Step "Installing quantized model $($localModel.Name) (~87 MB)..."
            Copy-Item -Force $localModel.FullName $dstDefaultModel
            Write-Ok "Installed model: $($localModel.Name)"
        }
    } elseif ($modelUrl) {
        Write-Step "Downloading quantized model $modelFileName (~87 MB, 4x smaller than PyTorch FP32)..."
        Invoke-WebRequest -Uri $modelUrl -OutFile $dstDefaultModel -UseBasicParsing
        Write-Ok "Downloaded $modelFileName"
    } else {
        Write-Warn "Default model asset $modelFileName was not found in release $targetTag."
    }
    # Remove retired legacy default models so only the active HPCM.hpcmq model remains
    if (Test-Path $dstDefaultModel) {
        foreach ($oldName in @("HPCM-v2.hpcmq", "General-v1.hpcmq", "Cat-FINAL.hpcmq")) {
            $oldPath = Join-Path $ModelsDir $oldName
            if (($oldName -ine $modelFileName) -and (Test-Path $oldPath)) {
                Remove-Item -Force $oldPath -ErrorAction SilentlyContinue
            }
        }
    }
} else {
    Write-Ok "Model already up to date: $modelFileName (skipped download)"
}

# Grant ALL APPLICATION PACKAGES (Windows 11 Photos AppContainer sandbox) Read & Execute access!
Write-Step "Configuring AppContainer permissions for Windows Photos..."
try {
    & icacls $InstallRoot /grant "*S-1-15-2-1:(OI)(CI)RX" /T /Q | Out-Null
    Write-Ok "Granted AppContainer read/execute ACLs on $InstallRoot"
} catch {
    Write-Warn "Could not update ACLs (non-fatal): $_"
}

# Store configuration in HKCU\Software\HPCM
New-Item -Path "HKCU:\Software\HPCM" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "ModelsDir"    -Value $ModelsDir
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "InstallDir"   -Value $InstallRoot
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "Version"      -Value $targetTag
$watchVal = if ($Watch -and (-not $NoWatch)) { 1 } else { 0 }
Set-ItemProperty -Path "HKCU:\Software\HPCM" -Name "WatchEnabled" -Type DWord -Value $watchVal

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
    Write-Ok "Added $BinDir to User PATH"
}

# Check Windows Developer Mode and register MSIX Image Extension BEFORE WIC/file associations
# (removing any previous MSIX first prevents 0x80073CFB reinstall errors and prevents old MSIX cleanup from erasing WIC/ShellEx keys!)
if (-not $NoMsix) {
    $skipMsixThisRun = $false
    Write-Step "Checking Windows Developer Mode for MSIX Image Extension..."
    if (Test-DeveloperModeEnabled) {
        Write-Ok "Windows Developer Mode is enabled"
    } else {
        $canPrompt = (-not $NonInteractive) -and [Environment]::UserInteractive
        try { if ([Console]::IsInputRedirected) { $canPrompt = $false } } catch {}

        if ($canPrompt) {
            Write-Host ""
            Write-Host "  [Action Needed] Windows Developer Mode is currently OFF." -ForegroundColor Yellow
            Write-Host "  Windows 11 requires Developer Mode to register the native Photos MSIX Image Extension." -ForegroundColor Gray
            Write-Host "  Opening Windows Settings -> System -> For developers..." -ForegroundColor Cyan
            try { Start-Process "ms-settings:developers" } catch {}

            while (-not (Test-DeveloperModeEnabled)) {
                Write-Host ""
                $reply = ""
                try {
                    $reply = Read-Host "  Toggle 'Developer Mode' ON in Settings, then press Enter to continue (or type 's' to skip MSIX)"
                } catch {
                    $skipMsixThisRun = $true
                    break
                }
                if ($reply -and $reply.Trim().ToLower() -eq "s") {
                    Write-Warn "Skipping MSIX registration (double-clicking .hpcm still opens in Windows Photos, and Explorer thumbnails remain active)."
                    $skipMsixThisRun = $true
                    break
                }
                if (-not (Test-DeveloperModeEnabled)) {
                    Write-Warn "Developer Mode still appears OFF. Flip 'Developer Mode' ON and confirm the prompt, then press Enter (or 's' to skip)."
                }
            }
            if (-not $skipMsixThisRun) {
                Write-Ok "Windows Developer Mode enabled! Continuing installation..."
            }
        } else {
            Write-Warn "Windows Developer Mode is OFF (non-interactive session). Enable Settings -> System -> For developers -> Developer Mode and re-run to register the MSIX extension."
        }
    }

    if (-not $skipMsixThisRun) {
        Write-Step "Registering Windows 11 Photos MSIX Image Extension..."
        $manifestPath = Join-Path $BinDir "AppxManifest.xml"
        $msixPath     = Join-Path $BinDir "HPCMImageExtension.msix"

        # Remove any existing dev-mode registration first so same-version or manifest updates always succeed cleanly
        Get-AppxPackage -Name "JackB4.HPCMImageExtension" -ErrorAction SilentlyContinue | Remove-AppxPackage -ErrorAction SilentlyContinue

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

        if (Test-Path $manifestPath) {
            try {
                Add-AppxPackage -Register $manifestPath -ForceApplicationShutdown -ErrorAction Stop
                Write-Ok "Registered HPCMImageExtension for Windows 11 Photos (MSIX AppExtension)"
            } catch {
                if (Test-Path $msixPath) {
                    try {
                        Add-AppxPackage -Path $msixPath -ForceApplicationShutdown -ErrorAction Stop
                        Write-Ok "Installed HPCMImageExtension.msix for Windows 11 Photos"
                    } catch {
                        Write-Warn "MSIX registration skipped (Developer Mode or trusted cert required). Windows Photos double-click open, Explorer thumbnails, rename-to-convert, CLI & GUI are all active!"
                    }
                }
            }
        }
    }
}

# Register .hpcm default app -> Windows Photos (silent launcher, zero console flash) + Explorer context menus
$hpcmExe = Join-Path $BinDir "hpcm.exe"
$guiExe  = Join-Path $BinDir "hpcm_gui.exe"
$svcExe  = Join-Path $BinDir "hpcm_svc.exe"

Write-Step "Setting Windows Photos as default app for .hpcm files..."
if (-not (Test-Path "HKCU:\Software\Classes\.hpcm")) {
    New-Item -Path "HKCU:\Software\Classes\.hpcm" -Force | Out-Null
}
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "(default)"     -Value "HPCM.Image.2"
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "Content Type"  -Value "image/x-hpcm"
Set-ItemProperty -Path "HKCU:\Software\Classes\.hpcm" -Name "PerceivedType" -Value "image"

# Remove competing OpenWithProgids on .hpcm so Windows 11 resolves HPCM.Image.2 unambiguously without an OpenWith popup!
if (Test-Path "HKCU:\Software\Classes\.hpcm\OpenWithProgids") {
    Remove-Item -Recurse -Force "HKCU:\Software\Classes\.hpcm\OpenWithProgids" -ErrorAction SilentlyContinue
}

New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\DefaultIcon" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2"             -Name "(default)" -Value "HPCM Neural Compressed Image"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\DefaultIcon" -Name "(default)" -Value "`"$guiExe`",0"

# Default double-click action -> decode via warm GPU service & open seamlessly in Windows Photos
New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open"         -Name "(default)" -Value "Open in Photos"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\open\command" -Name "(default)" -Value "`"$guiExe`" --open-photos `"%1`""

# Secondary context menu actions for .hpcm
New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\OpenInHPCM\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\OpenInHPCM"         -Name "(default)" -Value "Open in HPCM App"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\OpenInHPCM"         -Name "Icon"      -Value "`"$guiExe`",0"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\OpenInHPCM\command" -Name "(default)" -Value "`"$guiExe`" --gui `"%1`""

New-Item -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG"         -Name "(default)" -Value "Convert to PNG (HPCM)"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG"         -Name "Icon"      -Value "`"$guiExe`",0"
Set-ItemProperty -Path "HKCU:\Software\Classes\HPCM.Image.2\shell\ConvertToPNG\command" -Name "(default)" -Value "`"$guiExe`" --decode `"%1`""

# Context menu on standard images -> Compress to .hpcm (uses native Windows progress dialog, zero terminal window!)
New-Item -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM"         -Name "(default)" -Value "Compress to .hpcm (HPCM)"
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM"         -Name "Icon"      -Value "`"$guiExe`",0"
Set-ItemProperty -Path "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command" -Name "(default)" -Value "`"$guiExe`" --encode `"%1`""

# Scrub stale legacy v1/v2.2 Explorer .hpcm overrides (e.g. HPCMTool.hpcm / console hpcm.exe) so double-click ALWAYS uses silent Photos launcher!
if (Test-Path "HKCU:\Software\Classes\HPCMTool.hpcm") {
    Remove-Item -Recurse -Force "HKCU:\Software\Classes\HPCMTool.hpcm" -ErrorAction SilentlyContinue
}
$fileExtsHpcm = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\.hpcm"
if (Test-Path $fileExtsHpcm) {
    $ucKey = Join-Path $fileExtsHpcm "UserChoice"
    $keepUserChoice = $false
    if (Test-Path $ucKey) {
        $ucProgId = (Get-ItemProperty -Path $ucKey -Name "ProgId" -ErrorAction SilentlyContinue).ProgId
        if ($ucProgId -in @("HPCMTool.hpcm", "Applications\hpcm.exe", "hpcm_auto_file") -or ($ucProgId -like "AppX*")) {
            Remove-Item -Recurse -Force $ucKey -ErrorAction SilentlyContinue
        } else {
            $keepUserChoice = $true
        }
    }
    if (-not $keepUserChoice) {
        Remove-Item -Recurse -Force $fileExtsHpcm -ErrorAction SilentlyContinue
    }
}

# Clean up any orphaned legacy %TEMP%\*_decoded.png files from older versions
Get-ChildItem -Path ([System.IO.Path]::GetTempPath()) -Filter "*_decoded.png" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

Write-Ok "Configured Windows Photos as default app for .hpcm & registered context menus"

# Register native WIC Codec + Explorer Thumbnail Provider AFTER .hpcm key setup so ShellEx thumbnail keys are preserved!
Write-Step "Registering Windows Imaging Component (WIC) codec & File Explorer thumbnails..."
$wicDll = Join-Path $BinDir "hpcm_wic.dll"
$regProc = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$wicDll`"" -Wait -PassThru
if ($regProc.ExitCode -eq 0) {
    Write-Ok "Registered WIC Decoder & Explorer IThumbnailProvider"
} else {
    Write-Warn "regsvr32 returned exit code $($regProc.ExitCode)"
}

# Configure optional Rename-to-Convert login auto-start (opt-in OFF by default to stay clean with Windows Security)
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
if ($Watch -and (-not $NoWatch)) {
    New-Item -Path $runKey -Force | Out-Null
    Set-ItemProperty -Path $runKey -Name "HPCMService" -Value "`"$svcExe`" --idle-timeout 300 --lazy"
    Write-Ok "Enabled opt-in rename-to-convert (Desktop, Downloads, Pictures, Documents)"
} else {
    Remove-ItemProperty -Path $runKey -Name "HPCMService" -ErrorAction SilentlyContinue
    Write-Ok "Rename-to-convert watcher is OFF by default (enable anytime with 'hpcm watch on')"
}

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

# Notify Windows Explorer of PATH & file association updates (and refresh icon cache for new .hpcm icon)
Broadcast-ShellAndEnvChange
try { & ie4uinit.exe -show 2>$null | Out-Null } catch {}

# Create Start Menu shortcut for native GUI
try {
    $startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $startMenu "HPCM.lnk"))
    $sc.TargetPath = $guiExe
    $sc.IconLocation = "$guiExe,0"
    $sc.WorkingDirectory = $BinDir
    $sc.Description = "HPCM v2.6 Neural Image Codec"
    $sc.Save()
    Write-Ok "Created Start Menu shortcut (HPCM)"
} catch {}

# Only pre-start background service if user opted in with -Watch (otherwise starts cleanly on demand!)
if (($Watch -and (-not $NoWatch)) -and (Test-Path $svcExe)) {
    try {
        Start-Process -FilePath $svcExe -ArgumentList "--idle-timeout", "300", "--lazy"
    } catch {}
}

Write-Host ""
Write-Host "  Done! HPCM $targetTag is installed (default model: $modelFileName)." -ForegroundColor Green
Write-Host "  - Double-click any .hpcm file to open directly in Windows Photos" -ForegroundColor Gray
Write-Host "  - Right-click any image -> Compress to .hpcm (GPU-accelerated, supports 500+ MP panoramas!)" -ForegroundColor Gray
if ($Watch -and (-not $NoWatch)) {
    Write-Host "  - Rename-to-convert ON (Desktop, Downloads, Pictures, Documents); toggle with 'hpcm watch off'" -ForegroundColor Gray
} else {
    Write-Host "  - Optional rename-to-convert (photo.png <-> photo.hpcm): run 'hpcm watch on' anytime" -ForegroundColor Gray
}
Write-Host "  - Benchmark your GPU/CPU with:            hpcm bench" -ForegroundColor Gray
Write-Host "  - Update anytime with:                    hpcm update   (or re-run this one-liner)" -ForegroundColor Gray
Write-Host "  - Uninstall anytime with:                 hpcm uninstall  (or Settings -> Installed apps)" -ForegroundColor Gray
Write-Host ""
