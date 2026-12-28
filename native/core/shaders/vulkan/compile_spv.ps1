$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$shadersDir = Split-Path -Parent $dir
$repoRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $shadersDir))
$outHeader = Join-Path $shadersDir "hpcm_shaders_spv.h"

# Find glslang.exe (local dev tool in build/tools/glslang/bin or system PATH / VULKAN_SDK)
$glslang = @(
    (Join-Path $repoRoot "build\tools\glslang\bin\glslang.exe"),
    (Join-Path $repoRoot "build\tools\glslang\bin\glslangValidator.exe"),
    $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK "Bin\glslangValidator.exe" } else { "" })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $glslang) {
    $cmd = Get-Command glslang.exe, glslangValidator.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { $glslang = $cmd.Source }
}
if (-not $glslang) {
    if (Test-Path $outHeader) {
        Write-Host "glslang not found; using existing precompiled $outHeader" -ForegroundColor Yellow
        exit 0
    }
    throw "glslang.exe / glslangValidator.exe not found and $outHeader missing."
}
Write-Host "Using glslang: $glslang"

$auxSrc  = Join-Path $dir "aux_vk.comp"
$gemmSrc = Join-Path $dir "gemm_coopmat.comp"
$tmpDir  = Join-Path $dir "_tmp_spv"
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$jobs = @(
    # 19 Auxiliary compute kernels
    @{ name="vk_quant_act_64";        src=$auxSrc;  defs=@("-DK_QUANT_ACT_64") },
    @{ name="vk_quant_act_256";       src=$auxSrc;  defs=@("-DK_QUANT_ACT_256") },
    @{ name="vk_im2col_quant_pconv";  src=$auxSrc;  defs=@("-DK_IM2COL_QUANT_PCONV") },
    @{ name="vk_merge_quant_pconv";   src=$auxSrc;  defs=@("-DK_MERGE_QUANT_PCONV") },
    @{ name="vk_pack2x2_quant";       src=$auxSrc;  defs=@("-DK_PACK2X2_QUANT") },
    @{ name="vk_unpack_2x2";          src=$auxSrc;  defs=@("-DK_UNPACK_2X2") },
    @{ name="vk_concat960_quant";     src=$auxSrc;  defs=@("-DK_CONCAT960_QUANT") },
    @{ name="vk_dwconv3x3_quant_960"; src=$auxSrc;  defs=@("-DK_DWCONV3X3_QUANT_960") },
    @{ name="vk_conv4x4_down_u8_f16"; src=$auxSrc;  defs=@("-DK_CONV4X4_DOWN_U8_F16") },
    @{ name="vk_deconv4x4_up_u8_f16"; src=$auxSrc;  defs=@("-DK_DECONV4X4_UP_U8_F16") },
    @{ name="vk_cross_attn";          src=$auxSrc;  defs=@("-DK_CROSS_ATTN") },
    @{ name="vk_extract_s1_ctx";      src=$auxSrc;  defs=@("-DK_EXTRACT_S1_CTX") },
    @{ name="vk_extract_y_s1_s2";     src=$auxSrc;  defs=@("-DK_EXTRACT_Y_S1_S2") },
    @{ name="vk_trans_s1_to_s2";      src=$auxSrc;  defs=@("-DK_TRANS_S1_TO_S2") },
    @{ name="vk_trans_s2_to_s3";      src=$auxSrc;  defs=@("-DK_TRANS_S2_TO_S3") },
    @{ name="vk_encode_step";         src=$auxSrc;  defs=@("-DK_ENCODE_STEP") },
    @{ name="vk_gather_step_sidx";    src=$auxSrc;  defs=@("-DK_GATHER_STEP_SIDX") },
    @{ name="vk_scatter_yq_add_mn";   src=$auxSrc;  defs=@("-DK_SCATTER_YQ_ADD_MN") },
    @{ name="vk_zero_u4";             src=$auxSrc;  defs=@("-DK_ZERO_U4") },

    # Intel Arc Xe / Xe2 XMX (8x16x32 S8xS8->S32): SIMD16 (native DPAS) + SIMD32
    @{ name="vk_gemm_8x16x32_64x64_sg16";   src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=64","-DTILE_N=64","-DWARPS_M=2","-DWARPS_N=4","-DSG_SIZE=16") },
    @{ name="vk_gemm_8x16x32_64x128_sg16";  src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=64","-DTILE_N=128","-DWARPS_M=2","-DWARPS_N=4","-DSG_SIZE=16") },
    @{ name="vk_gemm_8x16x32_128x128_sg16"; src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=128","-DTILE_N=128","-DWARPS_M=4","-DWARPS_N=4","-DSG_SIZE=16") },
    @{ name="vk_gemm_8x16x32_64x64_sg32";   src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=64","-DTILE_N=64","-DWARPS_M=2","-DWARPS_N=2","-DSG_SIZE=32") },
    @{ name="vk_gemm_8x16x32_64x128_sg32";  src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=64","-DTILE_N=128","-DWARPS_M=2","-DWARPS_N=4","-DSG_SIZE=32") },
    @{ name="vk_gemm_8x16x32_128x128_sg32"; src=$gemmSrc; defs=@("-DCOOP_M=8","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=128","-DTILE_N=128","-DWARPS_M=4","-DWARPS_N=2","-DSG_SIZE=32") },

    # AMD RDNA 3 / 3.5 / 4 WMMA (16x16x16 S8xS8->S32, Wave32)
    @{ name="vk_gemm_16x16x16_64x64_sg32";   src=$gemmSrc; defs=@("-DCOOP_M=16","-DCOOP_N=16","-DCOOP_K=16","-DTILE_M=64","-DTILE_N=64","-DWARPS_M=2","-DWARPS_N=2","-DSG_SIZE=32") },
    @{ name="vk_gemm_16x16x16_128x128_sg32"; src=$gemmSrc; defs=@("-DCOOP_M=16","-DCOOP_N=16","-DCOOP_K=16","-DTILE_M=128","-DTILE_N=128","-DWARPS_M=4","-DWARPS_N=2","-DSG_SIZE=32") },

    # NVIDIA Turing / Ampere / Ada / Blackwell (16x16x32 S8xS8->S32, Warp32)
    @{ name="vk_gemm_16x16x32_64x64_sg32";   src=$gemmSrc; defs=@("-DCOOP_M=16","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=64","-DTILE_N=64","-DWARPS_M=2","-DWARPS_N=2","-DSG_SIZE=32") },
    @{ name="vk_gemm_16x16x32_128x128_sg32"; src=$gemmSrc; defs=@("-DCOOP_M=16","-DCOOP_N=16","-DCOOP_K=32","-DTILE_M=128","-DTILE_N=128","-DWARPS_M=4","-DWARPS_N=2","-DSG_SIZE=32") }
)

$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("#pragma once")
[void]$sb.AppendLine("// Auto-generated precompiled Vulkan 1.3 SPIR-V shaders (VK_KHR_cooperative_matrix + BDA)")
[void]$sb.AppendLine("#include <cstdint>")
[void]$sb.AppendLine("#include <cstddef>")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("namespace hpcm_vk_shaders {")

$totalBytes = 0
try {
    foreach ($j in $jobs) {
        $name = $j.name
        $spvPath = Join-Path $tmpDir "$name.spv"
        $argsList = @("-V", "--target-env", "vulkan1.3", "-g0", "-O", "-I$dir") + $j.defs + @($j.src, "-o", $spvPath)
        & $glslang @argsList
        if ($LASTEXITCODE -ne 0) {
            throw "glslang failed compiling $name"
        }
        $bytes = [System.IO.File]::ReadAllBytes($spvPath)
        $totalBytes += $bytes.Length
        Write-Host ("  Compiled {0,-30} -> {1,6} bytes" -f $name, $bytes.Length)
        [void]$sb.AppendLine("alignas(16) static const uint32_t ${name}_spv[] = {")
        $nWords = $bytes.Length / 4
        for ($i = 0; $i -lt $nWords; $i += 8) {
            $end = [Math]::Min($i + 8, $nWords)
            $line = "    "
            for ($k = $i; $k -lt $end; ++$k) {
                $w = [BitConverter]::ToUInt32($bytes, $k * 4)
                $line += ("0x{0:X8}u," -f $w)
            }
            [void]$sb.AppendLine($line)
        }
        [void]$sb.AppendLine("};")
        [void]$sb.AppendLine("static constexpr size_t ${name}_spv_size = sizeof(${name}_spv);")
        [void]$sb.AppendLine("")
    }
    [void]$sb.AppendLine("} // namespace hpcm_vk_shaders")
    [System.IO.File]::WriteAllText($outHeader, $sb.ToString(), [System.Text.Encoding]::ASCII)
    Write-Host ("Wrote {0} (total SPIR-V: {1:N1} KB)" -f $outHeader, ($totalBytes / 1KB)) -ForegroundColor Green
}
finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
