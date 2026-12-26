// Runtime-dispatched EVEX AVX-512 VNNI W7xA8 GEMM microkernel (AMD Zen 4/5, Intel AVX-512 VNNI CPUs).
// Compiled in an isolated translation unit with /arch:AVX512 — ONLY called when detect_cpu_isa() == AVX512_VNNI!
// Zero-spill 4x4 register blocking across 32 ZMM registers: 16 ZMM acc + 4 va + 4 vb = 24 ZMM (64 MACs/instr!).
#define NOMINMAX
#pragma fp_contract(off)

#include "hpcm_cpu_isa.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace hpcm {

namespace {

static inline __m128i hsum4_epi32_512(__m512i z0, __m512i z1, __m512i z2, __m512i z3) {
    __m256i c0 = _mm256_add_epi32(_mm512_castsi512_si256(z0), _mm512_extracti64x4_epi64(z0, 1));
    __m256i c1 = _mm256_add_epi32(_mm512_castsi512_si256(z1), _mm512_extracti64x4_epi64(z1, 1));
    __m256i c2 = _mm256_add_epi32(_mm512_castsi512_si256(z2), _mm512_extracti64x4_epi64(z2, 1));
    __m256i c3 = _mm256_add_epi32(_mm512_castsi512_si256(z3), _mm512_extracti64x4_epi64(z3, 1));
    __m256i h01   = _mm256_hadd_epi32(c0, c1);
    __m256i h23   = _mm256_hadd_epi32(c2, c3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

template <uint32_t FLAGS>
static inline void epilogue4_f32_512(
    __m128i sum4, float a_sc, float a_mn,
    const int32_t* wsum_i, const float* b_sc, const float* b_ws, const float* b_bi,
    const float* res_ptr, const float* adp_ptr, float* out_ptr, int32_t lim)
{
    __m128i acc_c = _mm_sub_epi32(sum4, _mm_slli_epi32(_mm_loadu_si128((const __m128i*)wsum_i), 7));
    __m128 t0 = _mm_mul_ps(_mm_cvtepi32_ps(acc_c), _mm_set1_ps(a_sc));
    __m128 t1 = _mm_mul_ps(t0, _mm_loadu_ps(b_sc));
    __m128 t2 = _mm_mul_ps(_mm_set1_ps(a_mn), _mm_loadu_ps(b_ws));
    __m128 v  = _mm_add_ps(_mm_add_ps(t1, t2), _mm_loadu_ps(b_bi));
    if constexpr ((FLAGS & EPI_LEAKY_RELU) != 0u) {
        v = _mm_blendv_ps(v, _mm_mul_ps(v, _mm_set1_ps(0.01f)), v);
    }
    if constexpr ((FLAGS & EPI_ADD_RESIDUAL) != 0u) {
        v = _mm_add_ps(v, _mm_loadu_ps(res_ptr));
    }
    if constexpr ((FLAGS & EPI_MUL_ADAPT) != 0u) {
        v = _mm_mul_ps(v, _mm_loadu_ps(adp_ptr));
    }
    if (lim == 4) {
        _mm_storeu_ps(out_ptr, v);
    } else {
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, v);
        for (int32_t j = 0; j < lim; ++j) out_ptr[j] = tmp[j];
    }
}

template <uint32_t FLAGS>
static void gemm_avx512_impl(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K64,
    float* Out, const float* res, const float* adapt,
    int32_t stride, int32_t out_offset)
{
    constexpr int32_t MB = 32;
    constexpr int32_t NB = 32;
    for (int32_t mb = 0; mb < M; mb += MB) {
        const int32_t mb_end = std::min(M, mb + MB);
        for (int32_t nb = 0; nb < N; nb += NB) {
            const int32_t n_end = std::min(N, nb + NB);
            int32_t m = mb;
            for (; m + 3 < mb_end; m += 4) {
                const uint8_t* a0 = A_u8 + (size_t)(m + 0) * K64;
                const uint8_t* a1 = A_u8 + (size_t)(m + 1) * K64;
                const uint8_t* a2 = A_u8 + (size_t)(m + 2) * K64;
                const uint8_t* a3 = A_u8 + (size_t)(m + 3) * K64;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K64;
                    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
                    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
                    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
                    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
                    for (int32_t k = 0; k < K64; k += 64) {
                        __m512i va0 = _mm512_loadu_si512(a0 + k);
                        __m512i va1 = _mm512_loadu_si512(a1 + k);
                        __m512i va2 = _mm512_loadu_si512(a2 + k);
                        __m512i va3 = _mm512_loadu_si512(a3 + k);

                        __m512i vb0 = _mm512_load_si512(bp +   0);
                        __m512i vb1 = _mm512_load_si512(bp +  64);
                        __m512i vb2 = _mm512_load_si512(bp + 128);
                        __m512i vb3 = _mm512_load_si512(bp + 192);

                        c00 = _mm512_dpbusd_epi32(c00, va0, vb0); c10 = _mm512_dpbusd_epi32(c10, va1, vb0);
                        c20 = _mm512_dpbusd_epi32(c20, va2, vb0); c30 = _mm512_dpbusd_epi32(c30, va3, vb0);
                        c01 = _mm512_dpbusd_epi32(c01, va0, vb1); c11 = _mm512_dpbusd_epi32(c11, va1, vb1);
                        c21 = _mm512_dpbusd_epi32(c21, va2, vb1); c31 = _mm512_dpbusd_epi32(c31, va3, vb1);
                        c02 = _mm512_dpbusd_epi32(c02, va0, vb2); c12 = _mm512_dpbusd_epi32(c12, va1, vb2);
                        c22 = _mm512_dpbusd_epi32(c22, va2, vb2); c32 = _mm512_dpbusd_epi32(c32, va3, vb2);
                        c03 = _mm512_dpbusd_epi32(c03, va0, vb3); c13 = _mm512_dpbusd_epi32(c13, va1, vb3);
                        c23 = _mm512_dpbusd_epi32(c23, va2, vb3); c33 = _mm512_dpbusd_epi32(c33, va3, vb3);
                        bp += 256;
                    }
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)(m + 0) * stride + out_offset + n;
                    size_t o1 = (size_t)(m + 1) * stride + out_offset + n;
                    size_t o2 = (size_t)(m + 2) * stride + out_offset + n;
                    size_t o3 = (size_t)(m + 3) * stride + out_offset + n;
                    epilogue4_f32_512<FLAGS>(hsum4_epi32_512(c00, c01, c02, c03), A_scale[m+0], A_center[m+0], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                    epilogue4_f32_512<FLAGS>(hsum4_epi32_512(c10, c11, c12, c13), A_scale[m+1], A_center[m+1], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o1 : nullptr, adapt ? adapt+n : nullptr, Out+o1, lim);
                    epilogue4_f32_512<FLAGS>(hsum4_epi32_512(c20, c21, c22, c23), A_scale[m+2], A_center[m+2], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o2 : nullptr, adapt ? adapt+n : nullptr, Out+o2, lim);
                    epilogue4_f32_512<FLAGS>(hsum4_epi32_512(c30, c31, c32, c33), A_scale[m+3], A_center[m+3], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o3 : nullptr, adapt ? adapt+n : nullptr, Out+o3, lim);
                }
            }
            for (; m < mb_end; ++m) {
                const uint8_t* a0 = A_u8 + (size_t)m * K64;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K64;
                    __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512(), c2 = _mm512_setzero_si512(), c3 = _mm512_setzero_si512();
                    for (int32_t k = 0; k < K64; k += 64) {
                        __m512i va0 = _mm512_loadu_si512(a0 + k);
                        c0 = _mm512_dpbusd_epi32(c0, va0, _mm512_load_si512(bp +   0));
                        c1 = _mm512_dpbusd_epi32(c1, va0, _mm512_load_si512(bp +  64));
                        c2 = _mm512_dpbusd_epi32(c2, va0, _mm512_load_si512(bp + 128));
                        c3 = _mm512_dpbusd_epi32(c3, va0, _mm512_load_si512(bp + 192));
                        bp += 256;
                    }
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)m * stride + out_offset + n;
                    epilogue4_f32_512<FLAGS>(hsum4_epi32_512(c0, c1, c2, c3), A_scale[m], A_center[m], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                }
            }
        }
    }
}

} // namespace

void gemm_strip_avx512_vnni(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K_cpu,
    float* Out, uint32_t flags, const float* res, const float* adapt,
    int32_t out_stride, int32_t out_offset)
{
    const int32_t stride = (out_stride > 0) ? out_stride : N;
    switch (flags) {
        case EPI_NONE:                        gemm_avx512_impl<EPI_NONE>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_LEAKY_RELU:                  gemm_avx512_impl<EPI_LEAKY_RELU>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL:                gemm_avx512_impl<EPI_ADD_RESIDUAL>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL|EPI_MUL_ADAPT:  gemm_avx512_impl<EPI_ADD_RESIDUAL|EPI_MUL_ADAPT>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        default:                              gemm_avx512_impl<EPI_NONE>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
    }
}

} // namespace hpcm
