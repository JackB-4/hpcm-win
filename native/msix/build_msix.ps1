[CmdletBinding()]
param(
    [string]$BinDir = "",
    [string]$OutMsix = "",
    [switch]$SelfSign
)
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
if (-not $BinDir) { $BinDir = Join-Path $repoRoot "build\bin" }
if (-not $OutMsix) { $OutMsix = Join-Path $repoRoot "build\HPCMImageExtension.msix" }

$makeappx = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\makeappx.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
$signtool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
if (-not $makeappx) { throw "makeappx.exe not found in Windows SDK." }

$stage = Join-Path $repoRoot "build\_msix_stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path (Join-Path $stage "Assets") | Out-Null

# Copy manifest + native codec binaries into MSIX staging folder
Copy-Item (Join-Path $scriptDir "AppxManifest.xml") (Join-Path $stage "AppxManifest.xml") -Force
foreach ($f in @("hpcm_core.dll", "hpcm_wic.dll", "hpcm.exe", "hpcm_gui.exe", "hpcm_svc.exe")) {
    $src = Join-Path $BinDir $f
    if (-not (Test-Path $src)) { throw "Missing required binary for MSIX: $src" }
    Copy-Item $src (Join-Path $stage $f) -Force
}

# Copy crisp Fluent photo icon PNG assets if pre-generated; fallback to System.Drawing otherwise
$srcAssets = Join-Path $scriptDir "Assets"
if ((Test-Path (Join-Path $srcAssets "StoreLogo.png")) -and
    (Test-Path (Join-Path $srcAssets "AppList.png")) -and
    (Test-Path (Join-Path $srcAssets "MedTile.png"))) {
    Copy-Item (Join-Path $srcAssets "*.png") (Join-Path $stage "Assets") -Force
} else {
    Add-Type -AssemblyName System.Drawing
    function New-HpcmLogo([string]$Path, [int]$Size) {
        $bmp = New-Object System.Drawing.Bitmap($Size, $Size)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
        $rect = New-Object System.Drawing.Rectangle(0, 0, $Size, $Size)
        $br = New-Object System.Drawing.Drawing2D.LinearGradientBrush($rect, [System.Drawing.Color]::FromArgb(255, 24, 34, 62), [System.Drawing.Color]::FromArgb(255, 16, 132, 215), 45)
        $g.FillRectangle($br, $rect)
        $font = New-Object System.Drawing.Font("Segoe UI", [float]($Size * 0.24), [System.Drawing.FontStyle]::Bold)
        $sf = New-Object System.Drawing.StringFormat
        $sf.Alignment = [System.Drawing.StringAlignment]::Center
        $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
        $g.DrawString("HPCM", $font, [System.Drawing.Brushes]::White, [System.Drawing.RectangleF]$rect, $sf)
        $g.Dispose(); $br.Dispose(); $font.Dispose()
        $bmp.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
        $bmp.Dispose()
    }
    New-HpcmLogo (Join-Path $stage "Assets\StoreLogo.png") 50
    New-HpcmLogo (Join-Path $stage "Assets\AppList.png") 44
    New-HpcmLogo (Join-Path $stage "Assets\MedTile.png") 150
}

if (Test-Path $OutMsix) { Remove-Item -Force $OutMsix }
& $makeappx pack /d $stage /p $OutMsix /o
if ($LASTEXITCODE -ne 0) { throw "makeappx pack failed." }

if ($SelfSign -and $signtool) {
    $cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq "CN=HPCMImageExtension" } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type Custom -Subject "CN=HPCMImageExtension" `
            -KeyUsage DigitalSignature -FriendlyName "HPCM Image Extension Local Dev Cert" `
            -CertStoreLocation "Cert:\CurrentUser\My" `
            -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
    }
    $pfxPath = Join-Path $repoRoot "build\HPCMImageExtension.cer"
    Export-Certificate -Cert $cert -FilePath $pfxPath -Force | Out-Null
    & $signtool sign /fd SHA256 /sha1 $cert.Thumbprint $OutMsix
    if ($LASTEXITCODE -ne 0) { throw "signtool failed." }
    Write-Host "Signed MSIX with local cert ($($cert.Thumbprint)) -> $OutMsix"
}

Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
Write-Host ("Built MSIX package: {0} ({1:N1} KB)" -f $OutMsix, ((Get-Item $OutMsix).Length / 1KB))
