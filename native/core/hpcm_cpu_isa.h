#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <intrin.h>

namespace hpcm {

enum class CpuIsa : int32_t {
    SSE2        = 0, // Universal x86-64 baseline (every 64-bit Windows CPU since 2003)
    SSSE3       = 1, // 128-bit pmaddubsw (Core 2 / Sandy / Ivy Bridge / Celeron / Pentium / Atom / Bulldozer / VMs)
    AVX2        = 2, // 256-bit vpmaddubsw (Intel Haswell 4th-11th Gen, AMD Zen 1/2/3)
    AVX_VNNI    = 3, // 256-bit VEX vpdpbusd (Intel 12th-14th Gen Alder/Raptor Lake, Core Ultra)
    AVX512_VNNI = 4, // 512-bit EVEX vpdpbusd (AMD Zen 4/5 Ryzen 7000/9000, Intel AVX-512 VNNI)
};

enum EpilogueFlags : uint32_t {
    EPI_NONE         = 0,
    EPI_LEAKY_RELU   = 1u << 0,
    EPI_ADD_RESIDUAL = 1u << 1,
    EPI_MUL_ADAPT    = 1u << 2,
};

// Runtime CPUID + OS XCR0 detection (NEVER executes any instruction unsupported by the host CPU!)
inline CpuIsa detect_cpu_isa() {
    static const CpuIsa cached = []() -> CpuIsa {
        int info[4] = {};
        __cpuid(info, 0);
        int max_leaf = info[0];

        __cpuid(info, 1);
        bool has_ssse3   = (info[2] & (1 << 9))  != 0;
        bool has_osxsave = (info[2] & (1 << 27)) != 0;
        bool has_avx     = (info[2] & (1 << 28)) != 0;

        CpuIsa hw = has_ssse3 ? CpuIsa::SSSE3 : CpuIsa::SSE2;

        if (has_osxsave && has_avx && max_leaf >= 7) {
            uint64_t xcr0 = _xgetbv(0);
            bool os_avx    = (xcr0 & 0x6ull)  == 0x6ull;   // XMM + YMM
            bool os_avx512 = (xcr0 & 0xE6ull) == 0xE6ull;  // XMM + YMM + OPMASK + ZMM

            int leaf7_0[4] = {};
            __cpuidex(leaf7_0, 7, 0);
            bool has_avx2 = (leaf7_0[1] & (1 << 5)) != 0;

            if (os_avx && has_avx2) {
                hw = CpuIsa::AVX2;

                if (leaf7_0[0] >= 1) {
                    int leaf7_1[4] = {};
                    __cpuidex(leaf7_1, 7, 1);
                    if ((leaf7_1[0] & (1 << 4)) != 0) {
                        hw = CpuIsa::AVX_VNNI;
                    }
                }

                bool has_avx512f    = (leaf7_0[1] & (1 << 16)) != 0;
                bool has_avx512bw   = (leaf7_0[1] & (1 << 30)) != 0;
                bool has_avx512vl   = (leaf7_0[1] & (1 << 31)) != 0;
                bool has_avx512vnni = (leaf7_0[2] & (1 << 11)) != 0;
                if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl && has_avx512vnni) {
                    hw = CpuIsa::AVX512_VNNI;
                }
            }
        }

        // Optional downgrade override for testing compatibility paths (never upgrades above hardware!)
        if (const char* env = std::getenv("HPCM_CPU_ISA")) {
            if (std::strcmp(env, "sse2") == 0)  return CpuIsa::SSE2;
            if (std::strcmp(env, "ssse3") == 0 && hw >= CpuIsa::SSSE3) return CpuIsa::SSSE3;
            if (std::strcmp(env, "avx2") == 0  && hw >= CpuIsa::AVX2)  return CpuIsa::AVX2;
            if (std::strcmp(env, "vnni") == 0  && hw >= CpuIsa::AVX_VNNI) return CpuIsa::AVX_VNNI;
        }
        return hw;
    }();
    return cached;
}

// Single-thread tile GEMM signature (called per thread inside parallel_for with NO internal synchronization!)
using GemmStripFn = void(*)(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K_cpu,
    float* Out, uint32_t flags, const float* res, const float* adapt,
    int32_t out_stride, int32_t out_offset);

void gemm_strip_avx_vnni(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K_cpu,
    float* Out, uint32_t flags, const float* res, const float* adapt,
    int32_t out_stride, int32_t out_offset);

void gemm_strip_avx512_vnni(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K_cpu,
    float* Out, uint32_t flags, const float* res, const float* adapt,
    int32_t out_stride, int32_t out_offset);

} // namespace hpcm
