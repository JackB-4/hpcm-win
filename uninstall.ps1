<#
.SYNOPSIS
    Complete uninstaller for HPCM Win.
.DESCRIPTION
    Cleanly removes HPCM Win binaries, warm background service, Windows Photos MSIX extension,
    WIC decoder & File Explorer thumbnail registrations, right-click context menus, User PATH entry,
    Start Menu shortcut, Installed Apps entry, and downloaded models (pass -KeepModels to preserve models).
    One-liner:
      irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1 | iex
#>
[CmdletBinding()]
param(
    [switch]$KeepModels,
    [switch]$RemoveModels,   # Legacy compatibility alias (full removal is now the default)
    [switch]$Yes,
    [int]$WaitPid = 0,
    [switch]$SelfDelete
)

$ErrorActionPreference = "Continue"

$InstallRoot = Join-Path $env:LOCALAPPDATA "HPCM"
$BinDir      = Join-Path $InstallRoot "bin"
$ModelsDir   = Join-Path $InstallRoot "models"
$hpcmExe     = Join-Path $BinDir "hpcm.exe"
$wicDll      = Join-Path $BinDir "hpcm_wic.dll"

function Write-Step([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Ok([string]$Msg)   { Write-Host "  [OK] $Msg" -ForegroundColor Green }
function Write-Warn([string]$Msg) { Write-Host "  [!] $Msg" -ForegroundColor Yellow }

Write-Host ""
Write-Host "  HPCM Win — Complete Uninstaller" -ForegroundColor White
Write-Host ""

# If launched from hpcm_gui.exe or detached hpcm.exe, wait briefly for parent process to exit
if ($WaitPid -gt 0) {
    for ($i = 0; $i -lt 50; $i++) {
        $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Start-Sleep -Milliseconds 100
    }
}

# 1. Stop background service & GUI cleanly
Write-Step "Stopping HPCM processes..."
if (Test-Path $hpcmExe) {
    try { & $hpcmExe service stop 2>$null | Out-Null } catch {}
}
foreach ($pname in @("hpcm_svc", "hpcm_gui")) {
    Get-Process -Name $pname -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
# Stop any other hpcm.exe running from InstallRoot\bin
Get-Process -Name "hpcm" -ErrorAction SilentlyContinue | Where-Object {
    $_.Id -ne $PID -and $_.Path -and ($_.Path.StartsWith($BinDir, [System.StringComparison]::OrdinalIgnoreCase))
} | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 250
Write-Ok "Stopped HPCM services"

# 2. Remove MSIX Windows Photos Image Extension
Write-Step "Removing Windows 11 Photos MSIX Image Extension..."
try {
    $pkgs = @(Get-AppxPackage -Name "JackB4.HPCMImageExtension" -ErrorAction SilentlyContinue)
    if ($pkgs.Count -gt 0) {
        $pkgs | Remove-AppxPackage -ErrorAction SilentlyContinue
        Write-Ok "Removed JackB4.HPCMImageExtension"
    } else {
        Write-Ok "MSIX extension not installed (skipped)"
    }
} catch {
    Write-Warn "Could not remove MSIX package (non-fatal): $_"
}

# 3. Unregister native WIC Decoder & File Explorer Thumbnail Provider
Write-Step "Unregistering WIC codec & File Explorer thumbnail handler..."
if (Test-Path $wicDll) {
    try {
        Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$wicDll`"" -Wait -ErrorAction SilentlyContinue
    } catch {}
}
# Belt-and-suspenders registry cleanup even if hpcm_wic.dll was already removed
$regKeys = @(
    "HKCU:\Software\Classes\CLSID\{B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}",
    "HKCU:\Software\Classes\CLSID\{7ED96837-96F0-4812-B211-F13C24117ED3}\Instance\{B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}",
    "HKCU:\Software\Classes\CLSID\{C8D32E5B-9F4A-4C12-8A6E-3E7C5D9B2A03}",
    "HKCU:\Software\Classes\.hpcm",
    "HKCU:\Software\Classes\HPCM.Image.2",
    "HKCU:\Software\Classes\HPCMTool.hpcm",
    "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\.hpcm",
    "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM",
    "HKCU:\Software\HPCM",
    "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HPCMWin"
)
foreach ($k in $regKeys) {
    if (Test-Path $k) {
        Remove-Item -Recurse -Force $k -ErrorAction SilentlyContinue
    }
}
# Remove Windows login auto-start entry for rename-to-convert watcher
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "HPCMService" -ErrorAction SilentlyContinue
Write-Ok "Removed WIC, file associations, context menus, startup watcher & Installed Apps entries"

# 4. Remove from User PATH & notify Windows Shell / Explorer
Write-Step "Cleaning User PATH & refreshing Windows Shell..."
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $normBin = $BinDir.TrimEnd('\')
    $parts = @($userPath -split ";" | Where-Object { $_ -ne "" -and ($_.TrimEnd('\') -ine $normBin) })
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), "User")
}
try {
    Add-Type -Namespace HpcmUninst -Name Win32 -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError=true, CharSet=System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam, uint fuFlags, uint uTimeout, out System.UIntPtr lpdwResult);
[System.Runtime.InteropServices.DllImport("shell32.dll")]
public static extern void SHChangeNotify(int wEventId, uint uFlags, System.IntPtr dwItem1, System.IntPtr dwItem2);
[System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError=true, CharSet=System.Runtime.InteropServices.CharSet.Unicode)]
public static extern bool MoveFileExW(string lpExistingFileName, string lpNewFileName, uint dwFlags);
"@ -ErrorAction SilentlyContinue | Out-Null
    $res = [System.UIntPtr]::Zero
    [HpcmUninst.Win32]::SendMessageTimeout([System.IntPtr]0xFFFF, 0x001A, [System.UIntPtr]::Zero, "Environment", 0x0002, 2000, [ref]$res) | Out-Null
    [HpcmUninst.Win32]::SHChangeNotify(0x08000000, 0x0000, [System.IntPtr]::Zero, [System.IntPtr]::Zero)
} catch {}
Write-Ok "Cleaned User PATH & notified Explorer"

# 5. Remove Start Menu shortcut & temporary Photos preview cache
$lnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\HPCM.lnk"
if (Test-Path $lnk) {
    Remove-Item -Force $lnk -ErrorAction SilentlyContinue
    Write-Ok "Removed Start Menu shortcut"
}
$viewCache = Join-Path ([System.IO.Path]::GetTempPath()) "hpcm_view"
if (Test-Path $viewCache) {
    Remove-Item -Recurse -Force $viewCache -ErrorAction SilentlyContinue
}

# 6. Remove installed files (gracefully relocate any Explorer-locked hpcm_wic.dll so %LOCALAPPDATA%\HPCM deletes cleanly!)
function Remove-DirSafe([string]$DirPath) {
    if (-not (Test-Path $DirPath)) { return $true }
    try {
        Remove-Item -Recurse -Force $DirPath -ErrorAction Stop
        return $true
    } catch {
        # If Explorer still has hpcm_wic.dll (or .old) mapped in memory, move locked files to %TEMP% and delete on reboot
        $tmpTrash = [System.IO.Path]::GetTempPath()
        foreach ($f in Get-ChildItem -Path $DirPath -Recurse -File -ErrorAction SilentlyContinue) {
            try {
                Remove-Item -Force $f.FullName -ErrorAction Stop
            } catch {
                $moved = Join-Path $tmpTrash ("hpcm_del_" + [Guid]::NewGuid().ToString("N") + "_" + $f.Name)
                try {
                    Move-Item -Force $f.FullName $moved -ErrorAction Stop
                    try { [HpcmUninst.Win32]::MoveFileExW($moved, $null, 0x00000004) | Out-Null } catch {}
                } catch {}
            }
        }
        Remove-Item -Recurse -Force $DirPath -ErrorAction SilentlyContinue
        return (-not (Test-Path $DirPath))
    }
}

Write-Step "Removing installed files from $InstallRoot..."
if ($KeepModels -and (-not $RemoveModels)) {
    Remove-DirSafe $BinDir | Out-Null
    Remove-Item -Force (Join-Path $InstallRoot "version.txt") -ErrorAction SilentlyContinue
    Remove-Item -Force (Join-Path $InstallRoot "uninstall.ps1") -ErrorAction SilentlyContinue
    Write-Ok "Removed runtime; preserved quantized models in $ModelsDir"
} else {
    $gone = Remove-DirSafe $InstallRoot
    if ($gone) {
        Write-Ok "Completely removed $InstallRoot (including models)"
    } else {
        Write-Warn "Some locked files in $InstallRoot were scheduled for automatic removal after Explorer restarts or on next sign-in."
    }
}

Write-Host ""
Write-Host "  HPCM Win has been completely uninstalled." -ForegroundColor Green
Write-Host ""

# Clean up temporary copy of uninstall.ps1 if invoked with -SelfDelete
if ($SelfDelete -and $PSCommandPath) {
    $tmpNorm = ([System.IO.Path]::GetTempPath()).TrimEnd('\')
    if ($PSCommandPath.StartsWith($tmpNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
        try { Remove-Item -Force $PSCommandPath -ErrorAction SilentlyContinue } catch {}
    }
}
