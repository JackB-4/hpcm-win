[CmdletBinding()]
param([switch]$RemoveModels)
$ErrorActionPreference = "Stop"

$InstallRoot = Join-Path $env:LOCALAPPDATA "HPCM"
$BinDir      = Join-Path $InstallRoot "bin"
$hpcmExe     = Join-Path $BinDir "hpcm.exe"
$wicDll      = Join-Path $BinDir "hpcm_wic.dll"

Write-Host "Uninstalling HPCM v2..." -ForegroundColor Cyan

if (Test-Path $hpcmExe) { try { & $hpcmExe service stop | Out-Null } catch {} }
Get-Process -Name "hpcm_svc" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 200

# Remove MSIX Image Extension if installed
try {
    Get-AppxPackage -Name "JackB4.HPCMImageExtension" -ErrorAction SilentlyContinue | Remove-AppxPackage -ErrorAction SilentlyContinue
} catch {}

# Unregister WIC & Shell Thumbnail Provider
if (Test-Path $wicDll) {
    Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$wicDll`"" -Wait
}

# Clean registry entries
foreach ($k in @(
    "HKCU:\Software\HPCM",
    "HKCU:\Software\Classes\HPCM.Image.2",
    "HKCU:\Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM"
)) {
    if (Test-Path $k) { Remove-Item -Recurse -Force $k -ErrorAction SilentlyContinue }
}

# Remove from User PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$parts = @($userPath -split ";" | Where-Object { $_ -ne "" -and $_ -ne $BinDir })
[Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), "User")

# Remove Start Menu shortcut
$lnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\HPCM.lnk"
if (Test-Path $lnk) { Remove-Item -Force $lnk -ErrorAction SilentlyContinue }

if ($RemoveModels) {
    Remove-Item -Recurse -Force $InstallRoot -ErrorAction SilentlyContinue
} else {
    Remove-Item -Recurse -Force $BinDir -ErrorAction SilentlyContinue
    Remove-Item -Force (Join-Path $InstallRoot "version.txt") -ErrorAction SilentlyContinue
    Write-Host "Preserved quantized models in $(Join-Path $InstallRoot 'models'). Pass -RemoveModels to delete them too." -ForegroundColor Gray
}

Write-Host "HPCM v2 uninstalled cleanly." -ForegroundColor Green
