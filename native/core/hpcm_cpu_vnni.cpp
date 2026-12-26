// Runtime-dispatched VEX AVX-VNNI W7xA8 GEMM microkernel (Intel 12th/13th/14th Gen, Core Ultra, AMD Zen 5).
// Compiled with /arch:AVX2 and uses VEX-encoded _mm256_dpbusd_avx_epi32 (works even when AVX-512 is fused off!).
// Zero-spill 3x4 register blocking: 12 acc + 3 va + 1 vb = 16 YMM (no 'ones' register needed!), 3x fewer ALU ops than AVX2!
#define NOMINMAX
#pragma fp_contract(off)

#include "hpcm_cpu_isa.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace hpcm {

namespace {

static inline __m128i hsum4_epi32(__m256i c0, __m256i c1, __m256i c2, __m256i c3) {
    __m256i h01   = _mm256_hadd_epi32(c0, c1);
    __m256i h23   = _mm256_hadd_epi32(c2, c3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

template <uint32_t FLAGS>
static inline void epilogue4_f32(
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
static void gemm_vnni_impl(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K,
    float* Out, const float* res, const float* adapt,
    int32_t stride, int32_t out_offset)
{
    constexpr int32_t MB = 24;
    constexpr int32_t NB = 32;
    for (int32_t mb = 0; mb < M; mb += MB) {
        const int32_t mb_end = std::min(M, mb + MB);
        for (int32_t nb = 0; nb < N; nb += NB) {
            const int32_t n_end = std::min(N, nb + NB);
            int32_t m = mb;
            for (; m + 2 < mb_end; m += 3) {
                const uint8_t* a0 = A_u8 + (size_t)(m + 0) * K;
                const uint8_t* a1 = A_u8 + (size_t)(m + 1) * K;
                const uint8_t* a2 = A_u8 + (size_t)(m + 2) * K;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K;
                    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
                    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
                    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256(), c22 = _mm256_setzero_si256(), c23 = _mm256_setzero_si256();
                    for (int32_t k = 0; k < K; k += 32) {
                        __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
                        __m256i va1 = _mm256_loadu_si256((const __m256i*)(a1 + k));
                        __m256i va2 = _mm256_loadu_si256((const __m256i*)(a2 + k));

                        __m256i vb = _mm256_load_si256((const __m256i*)(bp + 0));
                        c00 = _mm256_dpbusd_avx_epi32(c00, va0, vb);
                        c10 = _mm256_dpbusd_avx_epi32(c10, va1, vb);
                        c20 = _mm256_dpbusd_avx_epi32(c20, va2, vb);

                        vb = _mm256_load_si256((const __m256i*)(bp + 32));
                        c01 = _mm256_dpbusd_avx_epi32(c01, va0, vb);
                        c11 = _mm256_dpbusd_avx_epi32(c11, va1, vb);
                        c21 = _mm256_dpbusd_avx_epi32(c21, va2, vb);

                        vb = _mm256_load_si256((const __m256i*)(bp + 64));
                        c02 = _mm256_dpbusd_avx_epi32(c02, va0, vb);
                        c12 = _mm256_dpbusd_avx_epi32(c12, va1, vb);
                        c22 = _mm256_dpbusd_avx_epi32(c22, va2, vb);

                        vb = _mm256_load_si256((const __m256i*)(bp + 96));
                        c03 = _mm256_dpbusd_avx_epi32(c03, va0, vb);
                        c13 = _mm256_dpbusd_avx_epi32(c13, va1, vb);
                        c23 = _mm256_dpbusd_avx_epi32(c23, va2, vb);
                        bp += 128;
                    }
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)(m + 0) * stride + out_offset + n;
                    size_t o1 = (size_t)(m + 1) * stride + out_offset + n;
                    size_t o2 = (size_t)(m + 2) * stride + out_offset + n;
                    epilogue4_f32<FLAGS>(hsum4_epi32(c00, c01, c02, c03), A_scale[m+0], A_center[m+0], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                    epilogue4_f32<FLAGS>(hsum4_epi32(c10, c11, c12, c13), A_scale[m+1], A_center[m+1], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o1 : nullptr, adapt ? adapt+n : nullptr, Out+o1, lim);
                    epilogue4_f32<FLAGS>(hsum4_epi32(c20, c21, c22, c23), A_scale[m+2], A_center[m+2], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o2 : nullptr, adapt ? adapt+n : nullptr, Out+o2, lim);
                }
            }
            for (; m < mb_end; ++m) {
                const uint8_t* a0 = A_u8 + (size_t)m * K;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K;
                    __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256(), c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
                    for (int32_t k = 0; k < K; k += 32) {
                        __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
                        c0 = _mm256_dpbusd_avx_epi32(c0, va0, _mm256_load_si256((const __m256i*)(bp + 0)));
                        c1 = _mm256_dpbusd_avx_epi32(c1, va0, _mm256_load_si256((const __m256i*)(bp + 32)));
                        c2 = _mm256_dpbusd_avx_epi32(c2, va0, _mm256_load_si256((const __m256i*)(bp + 64)));
                        c3 = _mm256_dpbusd_avx_epi32(c3, va0, _mm256_load_si256((const __m256i*)(bp + 96)));
                        bp += 128;
                    }
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)m * stride + out_offset + n;
                    epilogue4_f32<FLAGS>(hsum4_epi32(c0, c1, c2, c3), A_scale[m], A_center[m], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                }
            }
        }
    }
}

} // namespace

void gemm_strip_avx_vnni(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K_cpu,
    float* Out, uint32_t flags, const float* res, const float* adapt,
    int32_t out_stride, int32_t out_offset)
{
    const int32_t stride = (out_stride > 0) ? out_stride : N;
    switch (flags) {
        case EPI_NONE:                        gemm_vnni_impl<EPI_NONE>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_LEAKY_RELU:                  gemm_vnni_impl<EPI_LEAKY_RELU>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL:                gemm_vnni_impl<EPI_ADD_RESIDUAL>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL|EPI_MUL_ADAPT:  gemm_vnni_impl<EPI_ADD_RESIDUAL|EPI_MUL_ADAPT>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
        default:                              gemm_vnni_impl<EPI_NONE>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K_cpu, Out, res, adapt, stride, out_offset); break;
    }
}

} // namespace hpcm
