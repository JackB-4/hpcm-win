$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$hlsl = Join-Path $dir "hpcm_kernels.hlsl"
$outHeader = Join-Path $dir "hpcm_shaders_dxil.h"

# Find dxc.exe from Windows SDK
$dxc = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
if (-not $dxc) {
    $dxc = (Get-Command dxc.exe -ErrorAction Stop).Source
}
Write-Host "Using DXC: $dxc"

$entries = @(
    "cs_quant_act_64",
    "cs_quant_act_256",
    "cs_gemm_i8_128",
    "cs_gemm_i8_64",
    "cs_im2col_quant_pconv",
    "cs_merge_quant_pconv",
    "cs_pack2x2_quant",
    "cs_unpack_2x2",
    "cs_concat960_quant",
    "cs_dwconv3x3_quant_960",
    "cs_conv4x4_down_u8_f16",
    "cs_deconv4x4_up_u8_f16",
    "cs_cross_attn",
    "cs_extract_s1_ctx",
    "cs_extract_y_s1_s2",
    "cs_trans_s1_to_s2",
    "cs_trans_s2_to_s3",
    "cs_encode_step",
    "cs_gather_step_sidx",
    "cs_scatter_yq_add_mn",
    "cs_zero_u4"
)

$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("#pragma once")
[void]$sb.AppendLine("// Auto-generated precompiled DXIL SM 6.4 shaders from hpcm_kernels.hlsl")
[void]$sb.AppendLine("#include <cstdint>")
[void]$sb.AppendLine("#include <cstddef>")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("namespace hpcm_shaders {")

$tmpDir = Join-Path $dir "_tmp_dxil"
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    foreach ($ep in $entries) {
        $dxilPath = Join-Path $tmpDir "$ep.dxil"
        & $dxc -T cs_6_4 -E $ep -O3 -Gis -Qstrip_reflect -Qstrip_debug $hlsl -Fo $dxilPath
        if ($LASTEXITCODE -ne 0) {
            throw "DXC failed compiling $ep"
        }
        $bytes = [System.IO.File]::ReadAllBytes($dxilPath)
        Write-Host ("  Compiled {0,-22} -> {1,6} bytes" -f $ep, $bytes.Length)
        [void]$sb.AppendLine("alignas(16) static const uint8_t ${ep}_dxil[] = {")
        for ($i = 0; $i -lt $bytes.Length; $i += 16) {
            $end = [Math]::Min($i + 16, $bytes.Length)
            $line = "    "
            for ($j = $i; $j -lt $end; ++$j) {
                $line += ("0x{0:X2}," -f $bytes[$j])
            }
            [void]$sb.AppendLine($line)
        }
        [void]$sb.AppendLine("};")
        [void]$sb.AppendLine("static constexpr size_t ${ep}_dxil_size = sizeof(${ep}_dxil);")
        [void]$sb.AppendLine("")
    }
    [void]$sb.AppendLine("} // namespace hpcm_shaders")
    [System.IO.File]::WriteAllText($outHeader, $sb.ToString(), [System.Text.Encoding]::ASCII)
    Write-Host "Wrote $outHeader"
}
finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
