// Universal x86-64 SSE2 / SSSE3 CPU Fallback Backend for LIC-HPCM v2.1+.
// Compiled WITHOUT /arch:AVX2 (pure baseline x86-64 SSE2 ABI) so the binary runs crash-free on EVERY
// 64-bit Windows CPU since 2003 (Core 2, Nehalem, Sandy/Ivy Bridge, Pentium, Celeron, Atom, Bulldozer, VMs).
// Automatically uses SSSE3 pmaddubsw (128-bit W7xA8 SIMD) when available, or pure SSE2 pmaddwd otherwise.
// Guarantees 100% BIT-EXACT entropy parity with AVX2 / AVX-VNNI / AVX-512 VNNI / D3D12 / CUDA!
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include "../include/hpcm_profile.h"
#include "hpcm_cpu_isa.h"

#include <emmintrin.h> // SSE2 (universal x86-64)
#include <tmmintrin.h> // SSSE3 (_mm_maddubs_epi16, gated strictly by runtime CPUID!)
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hpcm {

// Defined in hpcm_cpu.cpp (compiled with /arch:AVX2; only entered when detect_cpu_isa() >= AVX2!)
std::unique_ptr<HpcmBackend> create_cpu_avx2_backend(const HpcmModel& model, int32_t num_threads);

namespace {

class SseThreadPool {
public:
    explicit SseThreadPool(int32_t n_threads) {
        if (n_threads <= 0) n_threads = (int32_t)std::thread::hardware_concurrency();
        if (n_threads < 1) n_threads = 1;
        n_threads_ = n_threads;
        workers_.reserve(n_threads_ - 1);
        for (int32_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~SseThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    int32_t num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(int32_t total, const Fn& fn) {
        if (total <= 0) return;
        if (n_threads_ == 1 || total < 4) { fn(0, 0, total); return; }
        int32_t active = std::min(n_threads_, total);
        int32_t grain = (total >= active * 64)
            ? std::max(16, ((total / (active * 6) + 15) & ~15))
            : std::max(1, total / (active * 4));
        struct CallCtx {
            static void invoke(const void* p, int32_t tid, int32_t s, int32_t e) {
                (*static_cast<const Fn*>(p))(tid, s, e);
            }
        };
        call_ptr_ = &fn;
        call_fn_  = &CallCtx::invoke;
        total_    = total;
        grain_    = grain;
        active_   = active;
        next_item_.store(0, std::memory_order_relaxed);
        remaining_.store(active - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_.notify_all();
        }
        for (;;) {
            int32_t s = next_item_.fetch_add(grain, std::memory_order_relaxed);
            if (s >= total) break;
            fn(0, s, std::min(total, s + grain));
        }
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4000) _mm_pause();
            else std::this_thread::yield();
        }
    }

private:
    void worker_loop(int32_t tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                for (int s = 0; s < 4000; ++s) {
                    _mm_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen) break;
                }
            }
            if (g == seen) {
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_.wait(lk, [&]() { return stop_ || gen_.load(std::memory_order_acquire) != seen; });
                }
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                if (stop_) return;
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            seen = g;
            if (tid < active_) {
                int32_t tot = total_, gr = grain_;
                for (;;) {
                    int32_t s = next_item_.fetch_add(gr, std::memory_order_relaxed);
                    if (s >= tot) break;
                    call_fn_(call_ptr_, tid, s, std::min(tot, s + gr));
                }
                remaining_.fetch_sub(1, std::memory_order_release);
            }
        }
    }
    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool stop_ = false;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int32_t> next_item_{0};
    alignas(64) std::atomic<int32_t> remaining_{0};
    alignas(64) std::atomic<int32_t> sleeping_{0};
    const void* call_ptr_ = nullptr;
    void (*call_fn_)(const void*, int32_t, int32_t, int32_t) = nullptr;
    int32_t total_ = 0, grain_ = 1, active_ = 1;
};

struct alignas(64) SseScratch {
    std::vector<float> f32;
    std::vector<uint8_t> u8;
    float sc[64], mn[64];
};

static constexpr float QUANT_SC_TBL[16] = {
    16.0f / (16.0f * 255.0f), 17.0f / (16.0f * 255.0f), 18.0f / (16.0f * 255.0f), 19.0f / (16.0f * 255.0f),
    20.0f / (16.0f * 255.0f), 21.0f / (16.0f * 255.0f), 22.0f / (16.0f * 255.0f), 23.0f / (16.0f * 255.0f),
    24.0f / (16.0f * 255.0f), 25.0f / (16.0f * 255.0f), 26.0f / (16.0f * 255.0f), 27.0f / (16.0f * 255.0f),
    28.0f / (16.0f * 255.0f), 29.0f / (16.0f * 255.0f), 30.0f / (16.0f * 255.0f), 31.0f / (16.0f * 255.0f),
};
static constexpr float QUANT_INV_TBL[16] = {
    (16.0f * 255.0f) / 16.0f, (16.0f * 255.0f) / 17.0f, (16.0f * 255.0f) / 18.0f, (16.0f * 255.0f) / 19.0f,
    (16.0f * 255.0f) / 20.0f, (16.0f * 255.0f) / 21.0f, (16.0f * 255.0f) / 22.0f, (16.0f * 255.0f) / 23.0f,
    (16.0f * 255.0f) / 24.0f, (16.0f * 255.0f) / 25.0f, (16.0f * 255.0f) / 26.0f, (16.0f * 255.0f) / 27.0f,
    (16.0f * 255.0f) / 28.0f, (16.0f * 255.0f) / 29.0f, (16.0f * 255.0f) / 30.0f, (16.0f * 255.0f) / 31.0f,
};

static inline void det_quant_scales(float range, float& sc, float& inv_sc) {
    if (range < 1e-8f) range = 1e-8f;
    uint32_t bits = std::bit_cast<uint32_t>(range);
    uint32_t ceil_bits = (bits + 0x0007FFFFu) & 0xFFF80000u;
    uint32_t E = ceil_bits >> 23;
    uint32_t idx = (ceil_bits >> 19) & 15u;
    sc     = QUANT_SC_TBL[idx]  * std::bit_cast<float>(E << 23);
    inv_sc = QUANT_INV_TBL[idx] * std::bit_cast<float>((254u - E) << 23);
}

static inline float det_rcpf(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    uint32_t E = bits >> 23, idx = (bits >> 19) & 15u;
    static constexpr float INIT_RCP[16] = {
        32.0f/33.0f, 32.0f/35.0f, 32.0f/37.0f, 32.0f/39.0f, 32.0f/41.0f, 32.0f/43.0f, 32.0f/45.0f, 32.0f/47.0f,
        32.0f/49.0f, 32.0f/51.0f, 32.0f/53.0f, 32.0f/55.0f, 32.0f/57.0f, 32.0f/59.0f, 32.0f/61.0f, 32.0f/63.0f,
    };
    float y = INIT_RCP[idx] * std::bit_cast<float>((254u - E) << 23);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline float det_expf(float x) {
    if (x < -80.0f) return 0.0f;
    const float LOG2E = 1.4426950408889634f, LN2_HI = 0.693145751953125f, LN2_LO = 1.4286067653301870e-6f;
    float fn = std::floor(x * LOG2E + 0.5f);
    int32_t n = (int32_t)fn;
    float r = (x - fn * LN2_HI) - fn * LN2_LO;
    float p = 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * std::bit_cast<float>((uint32_t)(n + 127) << 23);
}

static inline int32_t round_even_i32(float x) { return _mm_cvtss_si32(_mm_set_ss(x)); }

static inline float hmin128_ps(__m128 v) {
    v = _mm_min_ps(v, _mm_movehl_ps(v, v));
    v = _mm_min_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}
static inline float hmax128_ps(__m128 v) {
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    v = _mm_max_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}
static inline float hsum128_ps(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}
static inline int32_t hsum128_epi32(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Pure SSE2 row quantization (ZERO SSE4.1/AVX instructions!)
static inline void quantize_row_sse2(const float* row, int32_t K_in, int32_t K_pad,
                                     uint8_t* dst, float& out_sc, float& out_center) {
    __m128 vmin = _mm_loadu_ps(row), vmax = vmin;
    int32_t k = 4;
    for (; k + 4 <= K_in; k += 4) {
        __m128 v = _mm_loadu_ps(row + k);
        vmin = _mm_min_ps(vmin, v);
        vmax = _mm_max_ps(vmax, v);
    }
    float xmin = hmin128_ps(vmin), xmax = hmax128_ps(vmax);
    for (; k < K_in; ++k) {
        if (row[k] < xmin) xmin = row[k];
        if (row[k] > xmax) xmax = row[k];
    }
    float sc = 0.0f, inv_sc = 0.0f;
    det_quant_scales(xmax - xmin, sc, inv_sc);
    out_sc = sc;
    out_center = xmin + 128.0f * sc;

    const __m128 vxmin = _mm_set1_ps(xmin), vinv = _mm_set1_ps(inv_sc);
    const __m128 v0f = _mm_setzero_ps(), v255f = _mm_set1_ps(255.0f);
    k = 0;
    for (; k + 8 <= K_in; k += 8) {
        __m128 f0 = _mm_min_ps(v255f, _mm_max_ps(v0f, _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(row + k),     vxmin), vinv)));
        __m128 f1 = _mm_min_ps(v255f, _mm_max_ps(v0f, _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(row + k + 4), vxmin), vinv)));
        __m128i q0 = _mm_cvtps_epi32(f0), q1 = _mm_cvtps_epi32(f1); // SSE2 RNE!
        __m128i p16 = _mm_packs_epi32(q0, q1);  // SSE2 signed 32->16 (values in [0,255] -> exact!)
        __m128i p8  = _mm_packus_epi16(p16, p16); // SSE2 16->u8
        _mm_storel_epi64((__m128i*)(dst + k), p8);
    }
    for (; k < K_in; ++k) {
        int32_t q = round_even_i32((row[k] - xmin) * inv_sc);
        dst[k] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    if (k < K_pad) std::memset(dst + k, 128, (size_t)(K_pad - k));
}

// Pure SSE2 epilogue (ZERO SSE4.1 blendvps!)
template <uint32_t FLAGS>
static inline void epilogue4_sse2(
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
        __m128 mask = _mm_cmplt_ps(v, _mm_setzero_ps());
        __m128 vneg = _mm_mul_ps(v, _mm_set1_ps(0.01f));
        v = _mm_or_ps(_mm_and_ps(mask, vneg), _mm_andnot_ps(mask, v));
    }
    if constexpr ((FLAGS & EPI_ADD_RESIDUAL) != 0u) {
        v = _mm_add_ps(v, _mm_loadu_ps(res_ptr));
    }
    if constexpr ((FLAGS & EPI_MUL_ADAPT) != 0u) {
        v = _mm_mul_ps(v, _mm_loadu_ps(adp_ptr));
    }
    if (lim == 4) _mm_storeu_ps(out_ptr, v);
    else {
        alignas(16) float tmp[4]; _mm_store_ps(tmp, v);
        for (int32_t j = 0; j < lim; ++j) out_ptr[j] = tmp[j];
    }
}

// Helper: 16-byte dot product using pure SSE2 (uint8 a * int8 b -> int32 acc)
static inline __m128i dot16_u8i8_sse2(__m128i va, __m128i vb, __m128i zero, __m128i acc) {
    __m128i a_lo = _mm_unpacklo_epi8(va, zero);
    __m128i a_hi = _mm_unpackhi_epi8(va, zero);
    __m128i b_sign = _mm_cmpgt_epi8(zero, vb); // 0xFF if vb < 0, 0x00 otherwise
    __m128i b_lo = _mm_unpacklo_epi8(vb, b_sign);
    __m128i b_hi = _mm_unpackhi_epi8(vb, b_sign);
    acc = _mm_add_epi32(acc, _mm_madd_epi16(a_lo, b_lo));
    acc = _mm_add_epi32(acc, _mm_madd_epi16(a_hi, b_hi));
    return acc;
}

// SSSE3 2x4 GEMM strip (uses 128-bit _mm_maddubs_epi16, ZERO AVX2/SSE4.1!)
template <uint32_t FLAGS, bool USE_SSSE3>
static void gemm_sse_impl(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K,
    float* Out, const float* res, const float* adapt, int32_t stride, int32_t out_offset)
{
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();
    constexpr int32_t MB = 24, NB = 32;

    for (int32_t mb = 0; mb < M; mb += MB) {
        int32_t mb_end = std::min(M, mb + MB);
        for (int32_t nb = 0; nb < N; nb += NB) {
            int32_t n_end = std::min(N, nb + NB);
            int32_t m = mb;
            for (; m + 1 < mb_end; m += 2) {
                const uint8_t* a0 = A_u8 + (size_t)(m + 0) * K;
                const uint8_t* a1 = A_u8 + (size_t)(m + 1) * K;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K; // 4x32 packed!
                    __m128i c00 = zero, c01 = zero, c02 = zero, c03 = zero;
                    __m128i c10 = zero, c11 = zero, c12 = zero, c13 = zero;
                    for (int32_t k = 0; k < K; k += 32) {
                        for (int half = 0; half < 2; ++half) {
                            int ho = half * 16;
                            __m128i va0 = _mm_loadu_si128((const __m128i*)(a0 + k + ho));
                            __m128i va1 = _mm_loadu_si128((const __m128i*)(a1 + k + ho));
                            __m128i vb0 = _mm_load_si128((const __m128i*)(bp +   0 + ho));
                            __m128i vb1 = _mm_load_si128((const __m128i*)(bp +  32 + ho));
                            __m128i vb2 = _mm_load_si128((const __m128i*)(bp +  64 + ho));
                            __m128i vb3 = _mm_load_si128((const __m128i*)(bp +  96 + ho));
                            if constexpr (USE_SSSE3) {
                                c00 = _mm_add_epi32(c00, _mm_madd_epi16(_mm_maddubs_epi16(va0, vb0), ones));
                                c10 = _mm_add_epi32(c10, _mm_madd_epi16(_mm_maddubs_epi16(va1, vb0), ones));
                                c01 = _mm_add_epi32(c01, _mm_madd_epi16(_mm_maddubs_epi16(va0, vb1), ones));
                                c11 = _mm_add_epi32(c11, _mm_madd_epi16(_mm_maddubs_epi16(va1, vb1), ones));
                                c02 = _mm_add_epi32(c02, _mm_madd_epi16(_mm_maddubs_epi16(va0, vb2), ones));
                                c12 = _mm_add_epi32(c12, _mm_madd_epi16(_mm_maddubs_epi16(va1, vb2), ones));
                                c03 = _mm_add_epi32(c03, _mm_madd_epi16(_mm_maddubs_epi16(va0, vb3), ones));
                                c13 = _mm_add_epi32(c13, _mm_madd_epi16(_mm_maddubs_epi16(va1, vb3), ones));
                            } else {
                                c00 = dot16_u8i8_sse2(va0, vb0, zero, c00); c10 = dot16_u8i8_sse2(va1, vb0, zero, c10);
                                c01 = dot16_u8i8_sse2(va0, vb1, zero, c01); c11 = dot16_u8i8_sse2(va1, vb1, zero, c11);
                                c02 = dot16_u8i8_sse2(va0, vb2, zero, c02); c12 = dot16_u8i8_sse2(va1, vb2, zero, c12);
                                c03 = dot16_u8i8_sse2(va0, vb3, zero, c03); c13 = dot16_u8i8_sse2(va1, vb3, zero, c13);
                            }
                        }
                        bp += 128;
                    }
                    __m128i s0 = _mm_set_epi32(hsum128_epi32(c03), hsum128_epi32(c02), hsum128_epi32(c01), hsum128_epi32(c00));
                    __m128i s1 = _mm_set_epi32(hsum128_epi32(c13), hsum128_epi32(c12), hsum128_epi32(c11), hsum128_epi32(c10));
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)(m + 0) * stride + out_offset + n;
                    size_t o1 = (size_t)(m + 1) * stride + out_offset + n;
                    epilogue4_sse2<FLAGS>(s0, A_scale[m+0], A_center[m+0], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                    epilogue4_sse2<FLAGS>(s1, A_scale[m+1], A_center[m+1], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o1 : nullptr, adapt ? adapt+n : nullptr, Out+o1, lim);
                }
            }
            for (; m < mb_end; ++m) {
                const uint8_t* a0 = A_u8 + (size_t)m * K;
                for (int32_t n = nb; n < n_end; n += 4) {
                    const int8_t* bp = Bp + (size_t)n * K;
                    __m128i c0 = zero, c1 = zero, c2 = zero, c3 = zero;
                    for (int32_t k = 0; k < K; k += 32) {
                        for (int half = 0; half < 2; ++half) {
                            int ho = half * 16;
                            __m128i va = _mm_loadu_si128((const __m128i*)(a0 + k + ho));
                            __m128i vb0 = _mm_load_si128((const __m128i*)(bp +  0 + ho));
                            __m128i vb1 = _mm_load_si128((const __m128i*)(bp + 32 + ho));
                            __m128i vb2 = _mm_load_si128((const __m128i*)(bp + 64 + ho));
                            __m128i vb3 = _mm_load_si128((const __m128i*)(bp + 96 + ho));
                            if constexpr (USE_SSSE3) {
                                c0 = _mm_add_epi32(c0, _mm_madd_epi16(_mm_maddubs_epi16(va, vb0), ones));
                                c1 = _mm_add_epi32(c1, _mm_madd_epi16(_mm_maddubs_epi16(va, vb1), ones));
                                c2 = _mm_add_epi32(c2, _mm_madd_epi16(_mm_maddubs_epi16(va, vb2), ones));
                                c3 = _mm_add_epi32(c3, _mm_madd_epi16(_mm_maddubs_epi16(va, vb3), ones));
                            } else {
                                c0 = dot16_u8i8_sse2(va, vb0, zero, c0);
                                c1 = dot16_u8i8_sse2(va, vb1, zero, c1);
                                c2 = dot16_u8i8_sse2(va, vb2, zero, c2);
                                c3 = dot16_u8i8_sse2(va, vb3, zero, c3);
                            }
                        }
                        bp += 128;
                    }
                    __m128i s0 = _mm_set_epi32(hsum128_epi32(c3), hsum128_epi32(c2), hsum128_epi32(c1), hsum128_epi32(c0));
                    int32_t lim = std::min(4, n_end - n);
                    size_t o0 = (size_t)m * stride + out_offset + n;
                    epilogue4_sse2<FLAGS>(s0, A_scale[m], A_center[m], wsum_i+n, b_scale+n, b_wsum_s+n, b_bias+n, res ? res+o0 : nullptr, adapt ? adapt+n : nullptr, Out+o0, lim);
                }
            }
        }
    }
}

template <bool USE_SSSE3>
static void gemm_strip_sse_dispatch(
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const int8_t* Bp, const int32_t* wsum_i, const float* b_scale, const float* b_wsum_s, const float* b_bias,
    int32_t M, int32_t N, int32_t K,
    float* Out, uint32_t flags, const float* res, const float* adapt, int32_t out_stride, int32_t out_offset)
{
    int32_t stride = (out_stride > 0) ? out_stride : N;
    switch (flags) {
        case EPI_NONE:                       gemm_sse_impl<EPI_NONE, USE_SSSE3>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K, Out, res, adapt, stride, out_offset); break;
        case EPI_LEAKY_RELU:                 gemm_sse_impl<EPI_LEAKY_RELU, USE_SSSE3>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL:               gemm_sse_impl<EPI_ADD_RESIDUAL, USE_SSSE3>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K, Out, res, adapt, stride, out_offset); break;
        case EPI_ADD_RESIDUAL|EPI_MUL_ADAPT: gemm_sse_impl<EPI_ADD_RESIDUAL|EPI_MUL_ADAPT, USE_SSSE3>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K, Out, res, adapt, stride, out_offset); break;
        default:                             gemm_sse_impl<EPI_NONE, USE_SSSE3>(A_u8, A_scale, A_center, Bp, wsum_i, b_scale, b_wsum_s, b_bias, M, N, K, Out, res, adapt, stride, out_offset); break;
    }
}

static constexpr int S2_DY[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static constexpr int S2_DX[8] = {0, 1, 1, 0, 0, 1, 1, 0};
static constexpr int PAT_4X4[4][4] = {{0, 4, 1, 5}, {6, 2, 7, 3}, {1, 5, 0, 4}, {7, 3, 6, 2}};
static constexpr int INV_CAT[8][8] = {
    {0, 4, 1, 5, 2, 6, 3, 7}, {4, 0, 5, 1, 6, 2, 7, 3},
    {3, 7, 0, 4, 1, 5, 2, 6}, {7, 3, 4, 0, 5, 1, 6, 2},
    {2, 6, 3, 7, 0, 4, 1, 5}, {6, 2, 7, 3, 4, 0, 5, 1},
    {1, 5, 2, 6, 3, 7, 0, 4}, {5, 1, 6, 2, 7, 3, 4, 0},
};

class HpcmCpuSseBackend final : public HpcmBackend {
public:
    HpcmCpuSseBackend(const HpcmModel& model, int32_t num_threads, bool use_ssse3)
        : m_(model), pool_(num_threads), use_ssse3_(use_ssse3), tls_(pool_.num_threads())
    {
        gemm_ = use_ssse3_ ? &gemm_strip_sse_dispatch<true> : &gemm_strip_sse_dispatch<false>;
    }

    bool is_gpu() const override { return false; }
    std::string device_name() const override {
        return std::string(use_ssse3_ ? "CPU SSSE3 (" : "CPU SSE2 (") + std::to_string(pool_.num_threads()) + "T)";
    }

    inline void call_gemm(const uint8_t* qu, const float* sc, const float* mn, const QLinearWeights& W,
                          int32_t cm, float* out, uint32_t flags = EPI_NONE, const float* res = nullptr, const float* adp = nullptr) {
        gemm_(qu, sc, mn, W.w_packed_ptr, W.w_sum_i32.data(), W.scale, W.wsum_s, W.bias,
              cm, W.N, W.K_cpu, out, flags, res, adp, 0, 0);
    }

    void run_qlinear(const float* X, int32_t M, const QLinearWeights& W, float* Out,
                     uint32_t flags = EPI_NONE, const float* res = nullptr, const float* adp = nullptr) {
        constexpr int32_t STRIP = 24;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.u8.resize((size_t)STRIP * W.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i)
                    quantize_row_sse2(X + (size_t)(m0 + i) * W.K, W.K, W.K_cpu, ts.u8.data() + (size_t)i * W.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, W, cm, Out + (size_t)m0 * W.N, flags, res ? res + (size_t)m0 * W.N : nullptr, adp);
            }
        });
    }

    void run_adaptor_960(const float* ctx640, const float* yhat320, int32_t M, const QLinearWeights& W, float* out960) {
        constexpr int32_t STRIP = 24;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.u8.resize((size_t)STRIP * W.K_cpu);
            float row[960];
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i) {
                    size_t m = (size_t)(m0 + i);
                    std::memcpy(row,       ctx640  + m * 640, 640 * sizeof(float));
                    std::memcpy(row + 640, yhat320 + m * 320, 320 * sizeof(float));
                    quantize_row_sse2(row, 960, W.K_cpu, ts.u8.data() + (size_t)i * W.K_cpu, ts.sc[i], ts.mn[i]);
                }
                call_gemm(ts.u8.data(), ts.sc, ts.mn, W, cm, out960 + (size_t)m0 * 960);
            }
        });
    }

    void run_conv4x4_down_u8(const uint8_t* rgb, uint32_t orig_w, uint32_t orig_h, uint32_t stride,
                             int32_t Hp, int32_t Wp, float* out,
                             int32_t in_y0 = 0, int32_t pad_t_override = -1) {
        int32_t Ho = Hp / 2, Wo = Wp / 2;
        int32_t pad_l = (Wp - (int32_t)orig_w) / 2;
        int32_t pad_t = (pad_t_override >= 0) ? pad_t_override : ((Hp - (int32_t)orig_h) / 2);
        const float* wt = m_.ga_c0_w, *bi = m_.ga_c0_b;
        const float inv255 = 1.0f / 255.0f;
        pool_.parallel_for(Ho, [&](int32_t, int32_t ys, int32_t ye) {
            float patch[48];
            for (int32_t yo = ys; yo < ye; ++yo) {
                for (int32_t xo = 0; xo < Wo; ++xo) {
                    int idx = 0;
                    for (int ky = 0; ky < 4; ++ky) {
                        int32_t iy = yo * 2 - 1 + ky + in_y0 - pad_t;
                        bool y_ok = (iy >= 0 && iy < (int32_t)orig_h);
                        const uint8_t* rp = y_ok ? (rgb + (size_t)iy * stride) : nullptr;
                        for (int kx = 0; kx < 4; ++kx) {
                            int32_t ix = xo * 2 - 1 + kx - pad_l;
                            if (y_ok && ix >= 0 && ix < (int32_t)orig_w) {
                                const uint8_t* p = rp + (size_t)ix * 3;
                                patch[idx++] = (float)p[0] * inv255;
                                patch[idx++] = (float)p[1] * inv255;
                                patch[idx++] = (float)p[2] * inv255;
                            } else { patch[idx++] = 0.0f; patch[idx++] = 0.0f; patch[idx++] = 0.0f; }
                        }
                    }
                    float* dst = out + ((size_t)yo * Wo + xo) * 96;
                    for (int co = 0; co < 96; ++co) {
                        const float* w = wt + (size_t)co * 48;
                        __m128 acc = _mm_setzero_ps();
                        for (int k = 0; k < 48; k += 4)
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(patch + k), _mm_loadu_ps(w + k)));
                        dst[co] = hsum128_ps(acc) + bi[co];
                    }
                }
            }
        });
    }

    void run_deconv4x4_up_u8(const float* in, int32_t H, int32_t W,
                             uint32_t orig_w, uint32_t orig_h, bool output_bgra, uint8_t* out_rgba,
                             int32_t pad_t_override = -1) {
        int32_t Hp = H * 2, Wp = W * 2;
        int32_t pad_l = (Wp - (int32_t)orig_w) / 2;
        int32_t pad_t = (pad_t_override >= 0) ? pad_t_override : ((Hp - (int32_t)orig_h) / 2);
        const float* wt = m_.gs_cl_w;
        const float b0 = m_.gs_cl_b[0], b1 = m_.gs_cl_b[1], b2 = m_.gs_cl_b[2];
        pool_.parallel_for((int32_t)orig_h, [&](int32_t, int32_t ys, int32_t ye) {
            auto to_u8 = [](float v) -> uint8_t {
                if (v <= 0.0f) return 0; if (v >= 1.0f) return 255;
                return (uint8_t)round_even_i32(v * 255.0f);
            };
            for (int32_t oy = ys; oy < ye; ++oy) {
                int32_t yo = oy + pad_t; int ky0 = ((yo + 1) & 1);
                uint8_t* dr = out_rgba + (size_t)oy * orig_w * 4;
                for (int32_t ox = 0; ox < (int32_t)orig_w; ++ox) {
                    int32_t xo = ox + pad_l; int kx0 = ((xo + 1) & 1);
                    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps();
                    for (int ky = ky0; ky < 4; ky += 2) {
                        int32_t iy = (yo + 1 - ky) >> 1; if (iy < 0 || iy >= H) continue;
                        for (int kx = kx0; kx < 4; kx += 2) {
                            int32_t ix = (xo + 1 - kx) >> 1; if (ix < 0 || ix >= W) continue;
                            const float* inp = in + ((size_t)iy * W + ix) * 96;
                            const float* w0 = wt + (((size_t)0 * 4 + ky) * 4 + kx) * 96;
                            const float* w1 = wt + (((size_t)1 * 4 + ky) * 4 + kx) * 96;
                            const float* w2 = wt + (((size_t)2 * 4 + ky) * 4 + kx) * 96;
                            for (int c = 0; c < 96; c += 4) {
                                __m128 vx = _mm_loadu_ps(inp + c);
                                a0 = _mm_add_ps(a0, _mm_mul_ps(vx, _mm_loadu_ps(w0 + c)));
                                a1 = _mm_add_ps(a1, _mm_mul_ps(vx, _mm_loadu_ps(w1 + c)));
                                a2 = _mm_add_ps(a2, _mm_mul_ps(vx, _mm_loadu_ps(w2 + c)));
                            }
                        }
                    }
                    uint8_t r = to_u8(hsum128_ps(a0) + b0), g = to_u8(hsum128_ps(a1) + b1), b = to_u8(hsum128_ps(a2) + b2);
                    uint8_t* p = dr + (size_t)ox * 4;
                    if (output_bgra) { p[0] = b; p[1] = g; p[2] = r; p[3] = 255; }
                    else             { p[0] = r; p[1] = g; p[2] = b; p[3] = 255; }
                }
            }
        });
    }

    void run_conv2x2_down(const float* in, int32_t H, int32_t W, int32_t Cin, const QLinearWeights& Wq, float* out) {
        int32_t Ho = H / 2, Wo = W / 2, M = Ho * Wo, K_in = 4 * Cin;
        constexpr int32_t STRIP = 24;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.f32.resize((size_t)K_in);
            ts.u8.resize((size_t)STRIP * Wq.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i) {
                    int32_t m = m0 + i, yo = m / Wo, xo = m % Wo;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            std::memcpy(ts.f32.data() + (dy * 2 + dx) * Cin,
                                        in + ((size_t)(yo * 2 + dy) * W + (xo * 2 + dx)) * Cin, (size_t)Cin * sizeof(float));
                    quantize_row_sse2(ts.f32.data(), K_in, Wq.K_cpu, ts.u8.data() + (size_t)i * Wq.K_cpu, ts.sc[i], ts.mn[i]);
                }
                call_gemm(ts.u8.data(), ts.sc, ts.mn, Wq, cm, out + (size_t)m0 * Wq.N);
            }
        });
    }

    void run_deconv2x2_up(const float* in, int32_t H, int32_t W, int32_t Cout, const QLinearWeights& Wq, float* out) {
        int32_t M = H * W, Wo = W * 2;
        constexpr int32_t STRIP = 24;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.f32.resize((size_t)STRIP * Wq.N);
            ts.u8.resize((size_t)STRIP * Wq.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i)
                    quantize_row_sse2(in + (size_t)(m0 + i) * Wq.K, Wq.K, Wq.K_cpu, ts.u8.data() + (size_t)i * Wq.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, Wq, cm, ts.f32.data());
                for (int32_t i = 0; i < cm; ++i) {
                    int32_t m = m0 + i, y = m / W, x = m % W;
                    const float* s = ts.f32.data() + (size_t)i * Wq.N;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            std::memcpy(out + ((size_t)(y * 2 + dy) * Wo + (x * 2 + dx)) * Cout,
                                        s + (dy * 2 + dx) * Cout, (size_t)Cout * sizeof(float));
                }
            }
        });
    }

    void run_pconv_rb(float* x, int32_t H, int32_t W, const PConvRBWeights& rb) {
        int32_t C = rb.C, N1 = rb.N1, M = H * W, K_im = 9 * N1;
        constexpr int32_t STRIP = 24;
        tmp1_.resize((size_t)M * N1);
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.f32.resize((size_t)K_im);
            ts.u8.resize((size_t)STRIP * rb.pconv.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i) {
                    int32_t m = m0 + i, y = m / W, x0 = m % W;
                    for (int ky = -1; ky <= 1; ++ky) {
                        int32_t iy = y + ky;
                        for (int kx = -1; kx <= 1; ++kx) {
                            int32_t ix = x0 + kx;
                            float* sl = ts.f32.data() + ((ky + 1) * 3 + (kx + 1)) * N1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                std::memcpy(sl, x + ((size_t)iy * W + ix) * C, (size_t)N1 * sizeof(float));
                            else std::memset(sl, 0, (size_t)N1 * sizeof(float));
                        }
                    }
                    quantize_row_sse2(ts.f32.data(), K_im, rb.pconv.K_cpu, ts.u8.data() + (size_t)i * rb.pconv.K_cpu, ts.sc[i], ts.mn[i]);
                }
                call_gemm(ts.u8.data(), ts.sc, ts.mn, rb.pconv, cm, tmp1_.data() + (size_t)m0 * N1);
            }
        });
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.f32.resize((size_t)STRIP * rb.c1.N);
            ts.u8.resize((size_t)STRIP * std::max(rb.c1.K_cpu, rb.c2.K_cpu));
            float mrow[640];
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i) {
                    size_t m = (size_t)(m0 + i);
                    std::memcpy(mrow,      tmp1_.data() + m * N1, (size_t)N1 * sizeof(float));
                    std::memcpy(mrow + N1, x + m * C + N1,        (size_t)(C - N1) * sizeof(float));
                    quantize_row_sse2(mrow, C, rb.c1.K_cpu, ts.u8.data() + (size_t)i * rb.c1.K_cpu, ts.sc[i], ts.mn[i]);
                }
                call_gemm(ts.u8.data(), ts.sc, ts.mn, rb.c1, cm, ts.f32.data(), EPI_LEAKY_RELU);
                for (int32_t i = 0; i < cm; ++i)
                    quantize_row_sse2(ts.f32.data() + (size_t)i * rb.c1.N, rb.c1.N, rb.c2.K_cpu, ts.u8.data() + (size_t)i * rb.c2.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, rb.c2, cm, x + (size_t)m0 * C, EPI_ADD_RESIDUAL, x + (size_t)m0 * C);
            }
        });
    }

    void run_dwconv_rb(float* x, int32_t H, int32_t W, const DWConvRBWeights& rb, const float* post_mul = nullptr) {
        int32_t M = H * W, C = rb.C;
        constexpr int32_t STRIP = 24;
        q_u8_.resize((size_t)M * rb.c1.K_cpu);
        a_scale_.resize(M); a_center_.resize(M);
        pool_.parallel_for(H, [&](int32_t, int32_t ys, int32_t ye) {
            float pix[960];
            for (int32_t y = ys; y < ye; ++y) {
                for (int32_t x0 = 0; x0 < W; ++x0) {
                    const float* sp[9], *wp[9]; int nv = 0;
                    for (int ky = -1; ky <= 1; ++ky) {
                        int32_t iy = y + ky; if (iy < 0 || iy >= H) continue;
                        for (int kx = -1; kx <= 1; ++kx) {
                            int32_t ix = x0 + kx; if (ix < 0 || ix >= W) continue;
                            sp[nv] = x + ((size_t)iy * W + ix) * C;
                            wp[nv] = rb.dw_w + (size_t)((ky + 1) * 3 + (kx + 1)) * C;
                            ++nv;
                        }
                    }
                    for (int32_t c = 0; c < C; c += 4) {
                        __m128 acc = _mm_loadu_ps(rb.dw_b + c);
                        for (int t = 0; t < nv; ++t)
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(sp[t] + c), _mm_loadu_ps(wp[t] + c)));
                        _mm_storeu_ps(pix + c, acc);
                    }
                    int32_t m = y * W + x0;
                    quantize_row_sse2(pix, C, rb.c1.K_cpu, q_u8_.data() + (size_t)m * rb.c1.K_cpu, a_scale_[m], a_center_[m]);
                }
            }
        });
        uint32_t c2_fl = post_mul ? (EPI_ADD_RESIDUAL | EPI_MUL_ADAPT) : EPI_ADD_RESIDUAL;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.f32.resize((size_t)STRIP * rb.c1.N);
            ts.u8.resize((size_t)STRIP * rb.c2.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                call_gemm(q_u8_.data() + (size_t)m0 * rb.c1.K_cpu, a_scale_.data() + m0, a_center_.data() + m0,
                          rb.c1, cm, ts.f32.data(), EPI_LEAKY_RELU);
                for (int32_t i = 0; i < cm; ++i)
                    quantize_row_sse2(ts.f32.data() + (size_t)i * rb.c1.N, rb.c1.N, rb.c2.K_cpu, ts.u8.data() + (size_t)i * rb.c2.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, rb.c2, cm, x + (size_t)m0 * C, c2_fl, x + (size_t)m0 * C, post_mul);
            }
        });
    }

    void run_cross_attn(const float* x_t, const float* h_prev, int32_t H, int32_t W,
                        const CrossAttnWeights& a, float* h_out) {
        int32_t M = H * W, C = a.C, ws = a.window_size, nh = a.num_heads, n_tok = ws * ws;
        float inv_sqrt = 1.0f / std::sqrt(20.0f);
        attn_q_.resize((size_t)M * C); attn_k_.resize((size_t)M * C);
        attn_v_.resize((size_t)M * C); attn_o_.resize((size_t)M * C);
        constexpr int32_t STRIP = 24;
        pool_.parallel_for(M, [&](int32_t tid, int32_t ms, int32_t me) {
            SseScratch& ts = tls_[tid];
            ts.u8.resize((size_t)STRIP * a.q.K_cpu);
            for (int32_t m0 = ms; m0 < me; m0 += STRIP) {
                int32_t cm = std::min(STRIP, me - m0);
                for (int32_t i = 0; i < cm; ++i) quantize_row_sse2(x_t + (size_t)(m0 + i) * C, C, a.q.K_cpu, ts.u8.data() + (size_t)i * a.q.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, a.q, cm, attn_q_.data() + (size_t)m0 * C);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, a.o, cm, attn_o_.data() + (size_t)m0 * C);
                for (int32_t i = 0; i < cm; ++i) quantize_row_sse2(h_prev + (size_t)(m0 + i) * C, C, a.k.K_cpu, ts.u8.data() + (size_t)i * a.k.K_cpu, ts.sc[i], ts.mn[i]);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, a.k, cm, attn_k_.data() + (size_t)m0 * C);
                call_gemm(ts.u8.data(), ts.sc, ts.mn, a.v, cm, attn_v_.data() + (size_t)m0 * C);
            }
        });
        int32_t w1 = H / ws, w2 = W / ws;
        pool_.parallel_for(w1 * w2 * nh, [&](int32_t, int32_t s, int32_t e) {
            float scores[64], lk[64 * 20], lv[64 * 20];
            size_t poff[64];
            for (int32_t idx = s; idx < e; ++idx) {
                int32_t head = idx % nh, win = idx / nh, wy = win / w2, wx = win % w2, c0 = head * 20;
                for (int32_t py = 0; py < ws; ++py) for (int32_t px = 0; px < ws; ++px) {
                    int32_t t = py * ws + px;
                    size_t off = ((size_t)(wy * ws + py) * W + (wx * ws + px)) * C + c0;
                    poff[t] = off;
                    std::memcpy(lk + t * 20, attn_k_.data() + off, 20 * sizeof(float));
                    std::memcpy(lv + t * 20, attn_v_.data() + off, 20 * sizeof(float));
                }
                for (int32_t i = 0; i < n_tok; ++i) {
                    const float* qi = attn_q_.data() + poff[i];
                    float max_s = -1e30f;
                    for (int32_t j = 0; j < n_tok; ++j) {
                        const float* kj = lk + j * 20;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < 20; ++d) dot = dot + qi[d] * kj[d];
                        float sv = dot * inv_sqrt;
                        scores[j] = sv;
                        if (sv > max_s) max_s = sv;
                    }
                    float sum_e = 0.0f;
                    for (int32_t j = 0; j < n_tok; ++j) { float ev = det_expf(scores[j] - max_s); scores[j] = ev; sum_e = sum_e + ev; }
                    float inv_sum = det_rcpf(sum_e);
                    for (int32_t j = 0; j < n_tok; ++j) scores[j] = scores[j] * inv_sum;
                    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps(), a4 = _mm_setzero_ps();
                    for (int32_t j = 0; j < n_tok; ++j) {
                        __m128 sj = _mm_set1_ps(scores[j]);
                        const float* vj = lv + j * 20;
                        a0 = _mm_add_ps(a0, _mm_mul_ps(sj, _mm_loadu_ps(vj +  0)));
                        a1 = _mm_add_ps(a1, _mm_mul_ps(sj, _mm_loadu_ps(vj +  4)));
                        a2 = _mm_add_ps(a2, _mm_mul_ps(sj, _mm_loadu_ps(vj +  8)));
                        a3 = _mm_add_ps(a3, _mm_mul_ps(sj, _mm_loadu_ps(vj + 12)));
                        a4 = _mm_add_ps(a4, _mm_mul_ps(sj, _mm_loadu_ps(vj + 16)));
                    }
                    const float* pr = attn_o_.data() + poff[i];
                    float* dst = h_out + poff[i];
                    _mm_storeu_ps(dst +  0, _mm_add_ps(a0, _mm_loadu_ps(pr +  0)));
                    _mm_storeu_ps(dst +  4, _mm_add_ps(a1, _mm_loadu_ps(pr +  4)));
                    _mm_storeu_ps(dst +  8, _mm_add_ps(a2, _mm_loadu_ps(pr +  8)));
                    _mm_storeu_ps(dst + 12, _mm_add_ps(a3, _mm_loadu_ps(pr + 12)));
                    _mm_storeu_ps(dst + 16, _mm_add_ps(a4, _mm_loadu_ps(pr + 16)));
                }
            }
        });
    }

    void run_spatial_prior(float* buf, int32_t H, int32_t W,
                           const std::vector<DWConvRBWeights>& b1, const std::vector<DWConvRBWeights>& b2,
                           const QLinearWeights& out_conv, const float* adapt_param, float* out_640) {
        for (size_t k = 0; k < b1.size(); ++k) run_dwconv_rb(buf, H, W, b1[k], (k + 1 == b1.size()) ? adapt_param : nullptr);
        for (size_t k = 0; k < b2.size(); ++k) run_dwconv_rb(buf, H, W, b2[k], nullptr);
        run_qlinear(buf, H * W, out_conv, out_640);
    }

    void extract_s1_ctx(const float* common640, int32_t Hy, int32_t Wy, float* ctx_s1) {
        int32_t H4 = Hy >> 2, W4 = Wy >> 2;
        for (int32_t y1 = 0; y1 < H4; ++y1) for (int32_t x1 = 0; x1 < W4; ++x1) {
            float* d = ctx_s1 + ((size_t)y1 * W4 + x1) * 640;
            for (int g = 0; g < 8; ++g) {
                int q = g >> 1;
                int32_t sy = 2 * (2 * y1 + (q >> 1)) + S2_DY[g], sx = 2 * (2 * x1 + (q & 1)) + S2_DX[g];
                const float* s = common640 + ((size_t)sy * Wy + sx) * 640;
                std::memcpy(d + g * 40, s + g * 40, 40 * sizeof(float));
                std::memcpy(d + 320 + g * 40, s + 320 + g * 40, 40 * sizeof(float));
            }
        }
    }

    void trans_s1_to_s2(const float* ctx_s1, const float* yhat_s1, const float* common640,
                        int32_t Hy, int32_t Wy, float* ctx_in_s2, float* yhat_s2) {
        int32_t H2 = Hy >> 1, W2 = Wy >> 1, W4 = W2 >> 1, halfW2 = W2 >> 1;
        for (int32_t y2 = 0; y2 < H2; ++y2) {
            int32_t pair = y2 >> 1;
            for (int32_t x2 = 0; x2 < W2; ++x2) {
                size_t p2 = (size_t)y2 * W2 + x2;
                float* dc = ctx_in_s2 + p2 * 640, *dy = yhat_s2 + p2 * 320;
                for (int g = 0; g < 8; ++g) {
                    int q = g >> 1, skip_qy = q >> 1, skip_qx = q & 1;
                    if ((y2 & 1) == skip_qy && (x2 & 1) == skip_qx) {
                        size_t p1 = (size_t)(y2 >> 1) * W4 + (x2 >> 1);
                        std::memcpy(dc + g * 40,       ctx_s1  + p1 * 640 + g * 40,       40 * sizeof(float));
                        std::memcpy(dc + 320 + g * 40, ctx_s1  + p1 * 640 + 320 + g * 40, 40 * sizeof(float));
                        std::memcpy(dy + g * 40,       yhat_s1 + p1 * 320 + g * 40,       40 * sizeof(float));
                    } else {
                        int32_t rem = (skip_qy == 0) ? (((y2 & 1) == 0) ? (x2 >> 1) : (halfW2 + x2))
                                                     : (((y2 & 1) == 0) ? x2        : (W2 + (x2 >> 1)));
                        int32_t src_skip_x = (g >= 4) ? 1 : 0;
                        int32_t sy2 = (rem < halfW2) ? (2 * pair) : (2 * pair + 1);
                        int32_t sx2 = (rem < halfW2) ? (2 * rem + (1 - src_skip_x)) : (rem - halfW2);
                        size_t sp = (size_t)(2 * sy2 + S2_DY[g]) * Wy + (2 * sx2 + S2_DX[g]);
                        std::memcpy(dc + g * 40,       common640 + sp * 640 + g * 40,       40 * sizeof(float));
                        std::memcpy(dc + 320 + g * 40, common640 + sp * 640 + 320 + g * 40, 40 * sizeof(float));
                        std::memset(dy + g * 40, 0, 40 * sizeof(float));
                    }
                }
            }
        }
    }

    void trans_s2_to_s3(const float* ctx_s2, const float* yhat_s2, const float* common640,
                        int32_t Hy, int32_t Wy, float* ctx_in_s3, float* yhat_s3) {
        int32_t W2 = Wy >> 1;
        for (int32_t y = 0; y < Hy; ++y) for (int32_t x = 0; x < Wy; ++x) {
            size_t p3 = (size_t)y * Wy + x;
            float* dc = ctx_in_s3 + p3 * 640, *dy = yhat_s3 + p3 * 320;
            for (int g = 0; g < 8; ++g) {
                if ((y & 1) == S2_DY[g] && (x & 1) == S2_DX[g]) {
                    size_t p2 = (size_t)(y >> 1) * W2 + (x >> 1);
                    std::memcpy(dc + g * 40,       ctx_s2  + p2 * 640 + g * 40,       40 * sizeof(float));
                    std::memcpy(dc + 320 + g * 40, ctx_s2  + p2 * 640 + 320 + g * 40, 40 * sizeof(float));
                    std::memcpy(dy + g * 40,       yhat_s2 + p2 * 320 + g * 40,       40 * sizeof(float));
                } else {
                    std::memcpy(dc + g * 40,       common640 + p3 * 640 + g * 40,       40 * sizeof(float));
                    std::memcpy(dc + 320 + g * 40, common640 + p3 * 640 + 320 + g * 40, 40 * sizeof(float));
                    std::memset(dy + g * 40, 0, 40 * sizeof(float));
                }
            }
        }
    }

    static int32_t calc_band_hy(int32_t Hy, int32_t Wp, uint64_t max_band_px, int32_t halo_ly, bool force_tile) {
        if (force_tile) {
            int32_t b = std::max(4, std::min(Hy / 2, 16));
            b = std::max(4, (b / 4) * 4);
            return std::min(Hy, b);
        }
        uint64_t total_hy = max_band_px / (16ull * (uint64_t)std::max(1, Wp));
        uint64_t pad2 = (uint64_t)(2 * halo_ly);
        int32_t out_hy = (total_hy > pad2 + 4ull) ? (int32_t)(total_hy - pad2) : 4;
        out_hy = std::max(4, (out_hy / 4) * 4);
        return std::min(Hy, out_hy);
    }

    template <typename T>
    static void free_vec(std::vector<T>& v) { std::vector<T>().swap(v); }

    void release_large_scratch() {
        free_vec(q_u8_); free_vec(a_scale_); free_vec(a_center_);
        free_vec(tmp1_); free_vec(buf_a_); free_vec(buf_b_);
        free_vec(attn_q_); free_vec(attn_k_); free_vec(attn_v_); free_vec(attn_o_);
        free_vec(y_buf_); free_vec(z_buf_); free_vec(common_buf_);
        free_vec(y_s1_); free_vec(y_s2_);
        free_vec(ctx_next_); free_vec(ctx_out_); free_vec(ctx_new_);
        free_vec(yhat_s1_); free_vec(yhat_s2_); free_vec(yhat_s3_); free_vec(adp_960_);
    }

    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride, EncodedStreams& out, std::string& err) override {
        const uint32_t p = 256;
        uint32_t Hp = (h + p - 1) / p * p, Wp = (w + p - 1) / p * p;
        int32_t h1 = Hp / 2, w1 = Wp / 2, h2 = h1 / 2, w2 = w1 / 2, h3 = h2 / 2, w3 = w2 / 2;
        int32_t Hy = h3 / 2, Wy = w3 / 2, H2 = Hy / 2, W2 = Wy / 2, H4 = Hy / 4, W4 = Wy / 4;
        const bool force_tile = (std::getenv("HPCM_FORCE_TILE_G") != nullptr);
        const bool huge_ram = ((uint64_t)Hp * (uint64_t)Wp > 16000000ull);
        const bool use_tiled = huge_ram || force_tile;

        if (!report_progress(1, 135, "Analyzing image (1 of 4)...")) { err = "Cancelled by user"; return false; }
        if (!use_tiled) {
            buf_a_.resize((size_t)h1 * w1 * 96);
            run_conv4x4_down_u8(rgb, w, h, stride, (int32_t)Hp, (int32_t)Wp, buf_a_.data());
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            run_pconv_rb(buf_a_.data(), h1, w1, m_.ga_rb0);
            if (!report_progress(70, 135, "Analyzing image (1 of 4)...")) { err = "Cancelled by user"; return false; }
            run_pconv_rb(buf_a_.data(), h1, w1, m_.ga_rb1);
            if (!report_progress(135, 240, "Analyzing image (2 of 4)...")) { err = "Cancelled by user"; return false; }
            buf_b_.resize((size_t)h2 * w2 * 192);
            run_conv2x2_down(buf_a_.data(), h1, w1, 96, m_.ga_d1, buf_b_.data());
            run_pconv_rb(buf_b_.data(), h2, w2, m_.ga_rb2);
            if (!report_progress(190, 240, "Analyzing image (2 of 4)...")) { err = "Cancelled by user"; return false; }
            run_pconv_rb(buf_b_.data(), h2, w2, m_.ga_rb3);
            if (!report_progress(240, 295, "Analyzing image (3 of 4)...")) { err = "Cancelled by user"; return false; }
            buf_a_.resize((size_t)h3 * w3 * 384);
            run_conv2x2_down(buf_b_.data(), h2, w2, 192, m_.ga_d2, buf_a_.data());
            for (size_t k = 0; k < m_.ga_rbm.size(); ++k) {
                if (is_cancelled()) { err = "Cancelled by user"; return false; }
                run_pconv_rb(buf_a_.data(), h3, w3, m_.ga_rbm[k]);
                if (k == 1 && !report_progress(295, 350, "Analyzing image (4 of 4)...")) { err = "Cancelled by user"; return false; }
            }
            y_buf_.resize((size_t)Hy * Wy * 320);
            run_conv2x2_down(buf_a_.data(), h3, w3, 384, m_.ga_d3, y_buf_.data());
        } else {
            int32_t pad_t = ((int32_t)Hp - (int32_t)h) / 2;
            y_buf_.resize((size_t)Hy * Wy * 320);
            int32_t halo_ly = (int32_t)((m_.ga_rbm.size() + 3) / 2) + 1;
            int32_t band_Hy = calc_band_hy(Hy, (int32_t)Wp, 12000000ull, halo_ly, force_tile);
            int32_t num_bands = (Hy + band_Hy - 1) / band_Hy;
            for (int32_t bi = 0; bi < num_bands; ++bi) {
                int32_t ly0 = bi * band_Hy, ly1 = std::min(Hy, ly0 + band_Hy);
                int32_t top_lh = (ly0 > 0) ? std::min(ly0, halo_ly) : 0;
                int32_t bot_lh = (ly1 < Hy) ? std::min(Hy - ly1, halo_ly) : 0;
                int32_t in_y0 = (ly0 - top_lh) * 16, bHp = (ly1 + bot_lh) * 16 - in_y0;
                int32_t bh1 = bHp / 2, bh2 = bh1 / 2, bh3 = bh2 / 2, bHy = bh3 / 2;
                char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Analyzing image (%d of %d)...", bi + 1, num_bands);
                if (!report_progress(1 + (int32_t)((349ll * bi) / num_bands), 1 + (int32_t)((349ll * (bi + 1)) / num_bands), lbl)) {
                    if (huge_ram) release_large_scratch();
                    err = "Cancelled by user"; return false;
                }
                buf_a_.resize((size_t)bh1 * w1 * 96);
                run_conv4x4_down_u8(rgb, w, h, stride, bHp, (int32_t)Wp, buf_a_.data(), in_y0, pad_t);
                run_pconv_rb(buf_a_.data(), bh1, w1, m_.ga_rb0); run_pconv_rb(buf_a_.data(), bh1, w1, m_.ga_rb1);
                buf_b_.resize((size_t)bh2 * w2 * 192);
                run_conv2x2_down(buf_a_.data(), bh1, w1, 96, m_.ga_d1, buf_b_.data());
                run_pconv_rb(buf_b_.data(), bh2, w2, m_.ga_rb2); run_pconv_rb(buf_b_.data(), bh2, w2, m_.ga_rb3);
                buf_a_.resize((size_t)bh3 * w3 * 384);
                run_conv2x2_down(buf_b_.data(), bh2, w2, 192, m_.ga_d2, buf_a_.data());
                for (size_t k = 0; k < m_.ga_rbm.size(); ++k) run_pconv_rb(buf_a_.data(), bh3, w3, m_.ga_rbm[k]);
                buf_b_.resize((size_t)bHy * Wy * 320);
                run_conv2x2_down(buf_a_.data(), bh3, w3, 384, m_.ga_d3, buf_b_.data());
                std::memcpy(y_buf_.data() + (size_t)ly0 * Wy * 320, buf_b_.data() + (size_t)top_lh * Wy * 320,
                            (size_t)(ly1 - ly0) * Wy * 320 * sizeof(float));
            }
            if (huge_ram) { free_vec(buf_a_); free_vec(buf_b_); free_vec(tmp1_); }
        }

        // h_a
        if (!report_progress(350, 375, "Encoding hyperprior...")) { err = "Cancelled by user"; return false; }
        buf_a_.assign(y_buf_.begin(), y_buf_.end());
        run_pconv_rb(buf_a_.data(), Hy, Wy, m_.ha_rb0);
        buf_b_.resize((size_t)H2 * W2 * 256);
        run_conv2x2_down(buf_a_.data(), Hy, Wy, 320, m_.ha_d1, buf_b_.data());
        run_pconv_rb(buf_b_.data(), H2, W2, m_.ha_rb1); run_pconv_rb(buf_b_.data(), H2, W2, m_.ha_rb2); run_pconv_rb(buf_b_.data(), H2, W2, m_.ha_rb3);
        z_buf_.resize((size_t)H4 * W4 * 256);
        run_conv2x2_down(buf_b_.data(), H2, W2, 256, m_.ha_d2, z_buf_.data());

        enc_z_.clear(); enc_z_.reserve(z_buf_.size());
        for (int32_t m = 0; m < H4 * W4; ++m) for (int32_t c = 0; c < 256; ++c) {
            int32_t q = round_even_i32(z_buf_[(size_t)m * 256 + c] - m_.means_hyper[c]);
            enc_z_.encode_symbol(q, c, m_.cdf_z);
            z_buf_[(size_t)m * 256 + c] = (float)q + m_.means_hyper[c];
        }
        out.z_stream = enc_z_.flush(m_.cdf_z);
        out.shape_h = (uint32_t)H4; out.shape_w = (uint32_t)W4; out.pad_h = Hp; out.pad_w = Wp;

        // h_s
        buf_b_.resize((size_t)H2 * W2 * 256);
        run_deconv2x2_up(z_buf_.data(), H4, W4, 256, m_.hs_u0, buf_b_.data());
        run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb0); run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb1); run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb2);
        common_buf_.resize((size_t)Hy * Wy * 640);
        run_deconv2x2_up(buf_b_.data(), H2, W2, 640, m_.hs_u1, common_buf_.data());
        run_pconv_rb(common_buf_.data(), Hy, Wy, m_.hs_rb3);
        if (!report_progress(375, 430, "Encoding coarse context...")) { err = "Cancelled by user"; return false; }

        // Extract y_s1, y_s2
        y_s2_.resize((size_t)H2 * W2 * 320); y_s1_.resize((size_t)H4 * W4 * 320);
        for (int32_t y2 = 0; y2 < H2; ++y2) for (int32_t x2 = 0; x2 < W2; ++x2) {
            float* d2 = y_s2_.data() + ((size_t)y2 * W2 + x2) * 320;
            for (int g = 0; g < 8; ++g) {
                const float* s = y_buf_.data() + ((size_t)(2 * y2 + S2_DY[g]) * Wy + (2 * x2 + S2_DX[g])) * 320 + g * 40;
                std::memcpy(d2 + g * 40, s, 40 * sizeof(float));
                int q = g >> 1;
                if ((y2 & 1) == (q >> 1) && (x2 & 1) == (q & 1))
                    std::memcpy(y_s1_.data() + ((size_t)(y2 >> 1) * W4 + (x2 >> 1)) * 320 + g * 40, s, 40 * sizeof(float));
            }
        }

        ctx_next_.resize((size_t)Hy * Wy * 640); ctx_out_.resize((size_t)Hy * Wy * 640); ctx_new_.resize((size_t)Hy * Wy * 640);
        yhat_s1_.assign((size_t)H4 * W4 * 320, 0.0f); yhat_s2_.resize((size_t)H2 * W2 * 320); yhat_s3_.resize((size_t)Hy * Wy * 320);
        adp_960_.resize((size_t)Hy * Wy * 960);
        extract_s1_ctx(common_buf_.data(), Hy, Wy, ctx_next_.data());
        enc_y_.clear(); enc_y_.reserve((size_t)Hy * Wy * 320);

        for (int step = 0; step < 2; ++step) {
            const float* cur_ctx = ctx_next_.data();
            if (step == 1) {
                run_adaptor_960(ctx_next_.data(), yhat_s1_.data(), H4 * W4, m_.adp_s1[0], adp_960_.data());
                run_spatial_prior(adp_960_.data(), H4, W4, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params, ctx_out_.data());
                run_cross_attn(ctx_out_.data(), ctx_next_.data(), H4, W4, m_.attn_s1, ctx_new_.data());
                ctx_next_.swap(ctx_new_); cur_ctx = ctx_out_.data();
            }
            for (int32_t py = 0; py < H4; ++py) for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ step; size_t pix = (size_t)py * W4 + px;
                const float* sc = cur_ctx + pix * 640 + half * 160, *mn = sc + 320;
                const float* yp = y_s1_.data() + pix * 320 + half * 160; float* yhp = yhat_s1_.data() + pix * 320 + half * 160;
                for (int32_t ch = 0; ch < 160; ++ch) {
                    int32_t yq = round_even_i32(yp[ch] - mn[ch]); yhp[ch] = (float)yq + mn[ch];
                    enc_y_.encode_symbol(yq, m_.scale_lookup.lookup(sc[ch]), m_.cdf_y);
                }
            }
        }
        trans_s1_to_s2(ctx_next_.data(), yhat_s1_.data(), common_buf_.data(), Hy, Wy, ctx_out_.data(), yhat_s2_.data());
        run_qlinear(ctx_out_.data(), H2 * W2, m_.ctx0, ctx_next_.data());
        for (int step = 0; step < 3; ++step) {
            run_adaptor_960(ctx_next_.data(), yhat_s2_.data(), H2 * W2, m_.adp_s2[step], adp_960_.data());
            run_spatial_prior(adp_960_.data(), H2, W2, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + (step + 1) * 960, ctx_out_.data());
            run_cross_attn(ctx_out_.data(), ctx_next_.data(), H2, W2, m_.attn_s2, ctx_new_.data());
            ctx_next_.swap(ctx_new_);
            int xk = 3 - step;
            for (int32_t py = 0; py < H2; ++py) for (int32_t px = 0; px < W2; ++px) {
                int q = (((py & 1) << 1) | (px & 1)) ^ xk; size_t pix = (size_t)py * W2 + px;
                const float* sc = ctx_out_.data() + pix * 640 + q * 80, *mn = sc + 320;
                const float* yp = y_s2_.data() + pix * 320 + q * 80; float* yhp = yhat_s2_.data() + pix * 320 + q * 80;
                for (int32_t ch = 0; ch < 80; ++ch) {
                    int32_t yq = round_even_i32(yp[ch] - mn[ch]); yhp[ch] = (float)yq + mn[ch];
                    enc_y_.encode_symbol(yq, m_.scale_lookup.lookup(sc[ch]), m_.cdf_y);
                }
            }
        }
        trans_s2_to_s3(ctx_next_.data(), yhat_s2_.data(), common_buf_.data(), Hy, Wy, ctx_out_.data(), yhat_s3_.data());
        run_qlinear(ctx_out_.data(), Hy * Wy, m_.ctx1, ctx_next_.data());
        if (!report_progress(430, 525, "Encoding context (1 of 6)...")) { err = "Cancelled by user"; return false; }
        static constexpr const char* kSseEncSteps[6] = {
            "Encoding context (2 of 6)...", "Encoding context (3 of 6)...",
            "Encoding context (4 of 6)...", "Encoding context (5 of 6)...",
            "Encoding context (6 of 6)...", "Finalizing bitstream..."
        };
        static constexpr int32_t kSseEncPm[6]  = { 525, 620, 715, 810, 905, 975 };
        static constexpr int32_t kSseEncCap[6] = { 620, 715, 810, 905, 975, 995 };
        for (int step = 0; step < 6; ++step) {
            run_adaptor_960(ctx_next_.data(), yhat_s3_.data(), Hy * Wy, m_.adp_s3[step], adp_960_.data());
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            run_spatial_prior(adp_960_.data(), Hy, Wy, m_.sp3_b1, m_.sp3_b2, m_.sp3_out, m_.adaptive_params + (step + 4) * 960, ctx_out_.data());
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            if (step < 5) { run_cross_attn(ctx_out_.data(), ctx_next_.data(), Hy, Wy, m_.attn_s3, ctx_new_.data()); ctx_next_.swap(ctx_new_); }
            int k = step + 2;
            for (int32_t py = 0; py < Hy; ++py) for (int32_t px = 0; px < Wy; ++px) {
                int g = INV_CAT[k][PAT_4X4[py & 3][px & 3]]; size_t pix = (size_t)py * Wy + px;
                const float* sc = ctx_out_.data() + pix * 640 + g * 40, *mn = sc + 320;
                const float* yp = y_buf_.data() + pix * 320 + g * 40; float* yhp = yhat_s3_.data() + pix * 320 + g * 40;
                for (int32_t ch = 0; ch < 40; ++ch) {
                    int32_t yq = round_even_i32(yp[ch] - mn[ch]); yhp[ch] = (float)yq + mn[ch];
                    enc_y_.encode_symbol(yq, m_.scale_lookup.lookup(sc[ch]), m_.cdf_y);
                }
            }
            if (!report_progress(kSseEncPm[step], kSseEncCap[step], kSseEncSteps[step])) { err = "Cancelled by user"; return false; }
        }
        out.y_stream = enc_y_.flush(m_.cdf_y);
        if (huge_ram) release_large_scratch();
        return true;
    }

    bool decode(const uint8_t* z_data, size_t z_len, const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h, uint32_t shape_w, uint32_t shape_h,
                bool output_bgra, std::vector<uint8_t>& out_rgba, std::string& err) override {
        int32_t Hz = (int32_t)shape_h, Wz = (int32_t)shape_w;
        int32_t Hy = Hz * 4, Wy = Wz * 4, H2 = Hy / 2, W2 = Wy / 2, H4 = Hz, W4 = Wz;

        if (!report_progress(1, 20, "Decoding hyperprior...")) { err = "Cancelled by user"; return false; }
        dec_z_.set_stream(z_data, z_len);
        z_buf_.resize((size_t)Hz * Wz * 256);
        for (int32_t m = 0; m < Hz * Wz; ++m) for (int32_t c = 0; c < 256; ++c)
            z_buf_[(size_t)m * 256 + c] = (float)dec_z_.decode_symbol(c, m_.cdf_z) + m_.means_hyper[c];

        buf_b_.resize((size_t)H2 * W2 * 256);
        run_deconv2x2_up(z_buf_.data(), Hz, Wz, 256, m_.hs_u0, buf_b_.data());
        run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb0); run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb1); run_pconv_rb(buf_b_.data(), H2, W2, m_.hs_rb2);
        common_buf_.resize((size_t)Hy * Wy * 640);
        run_deconv2x2_up(buf_b_.data(), H2, W2, 640, m_.hs_u1, common_buf_.data());
        run_pconv_rb(common_buf_.data(), Hy, Wy, m_.hs_rb3);
        if (!report_progress(20, 70, "Decoding coarse context...")) { err = "Cancelled by user"; return false; }

        ctx_next_.resize((size_t)Hy * Wy * 640); ctx_out_.resize((size_t)Hy * Wy * 640); ctx_new_.resize((size_t)Hy * Wy * 640);
        yhat_s1_.assign((size_t)H4 * W4 * 320, 0.0f); yhat_s2_.resize((size_t)H2 * W2 * 320); yhat_s3_.resize((size_t)Hy * Wy * 320);
        adp_960_.resize((size_t)Hy * Wy * 960);
        extract_s1_ctx(common_buf_.data(), Hy, Wy, ctx_next_.data());
        dec_y_.set_stream(y_data, y_len);

        for (int step = 0; step < 2; ++step) {
            const float* cur_ctx = ctx_next_.data();
            if (step == 1) {
                run_adaptor_960(ctx_next_.data(), yhat_s1_.data(), H4 * W4, m_.adp_s1[0], adp_960_.data());
                run_spatial_prior(adp_960_.data(), H4, W4, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params, ctx_out_.data());
                run_cross_attn(ctx_out_.data(), ctx_next_.data(), H4, W4, m_.attn_s1, ctx_new_.data());
                ctx_next_.swap(ctx_new_); cur_ctx = ctx_out_.data();
            }
            for (int32_t py = 0; py < H4; ++py) for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ step; size_t pix = (size_t)py * W4 + px;
                const float* sc = cur_ctx + pix * 640 + half * 160, *mn = sc + 320;
                float* yhp = yhat_s1_.data() + pix * 320 + half * 160;
                for (int32_t ch = 0; ch < 160; ++ch)
                    yhp[ch] = (float)dec_y_.decode_symbol(m_.scale_lookup.lookup(sc[ch]), m_.cdf_y) + mn[ch];
            }
        }
        trans_s1_to_s2(ctx_next_.data(), yhat_s1_.data(), common_buf_.data(), Hy, Wy, ctx_out_.data(), yhat_s2_.data());
        run_qlinear(ctx_out_.data(), H2 * W2, m_.ctx0, ctx_next_.data());
        for (int step = 0; step < 3; ++step) {
            run_adaptor_960(ctx_next_.data(), yhat_s2_.data(), H2 * W2, m_.adp_s2[step], adp_960_.data());
            run_spatial_prior(adp_960_.data(), H2, W2, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + (step + 1) * 960, ctx_out_.data());
            run_cross_attn(ctx_out_.data(), ctx_next_.data(), H2, W2, m_.attn_s2, ctx_new_.data());
            ctx_next_.swap(ctx_new_);
            int xk = 3 - step;
            for (int32_t py = 0; py < H2; ++py) for (int32_t px = 0; px < W2; ++px) {
                int q = (((py & 1) << 1) | (px & 1)) ^ xk; size_t pix = (size_t)py * W2 + px;
                const float* sc = ctx_out_.data() + pix * 640 + q * 80, *mn = sc + 320;
                float* yhp = yhat_s2_.data() + pix * 320 + q * 80;
                for (int32_t ch = 0; ch < 80; ++ch)
                    yhp[ch] = (float)dec_y_.decode_symbol(m_.scale_lookup.lookup(sc[ch]), m_.cdf_y) + mn[ch];
            }
        }
        trans_s2_to_s3(ctx_next_.data(), yhat_s2_.data(), common_buf_.data(), Hy, Wy, ctx_out_.data(), yhat_s3_.data());
        run_qlinear(ctx_out_.data(), Hy * Wy, m_.ctx1, ctx_next_.data());
        if (!report_progress(70, 170, "Decoding context (1 of 6)...")) { err = "Cancelled by user"; return false; }
        static constexpr const char* kSseDecSteps[6] = {
            "Decoding context (2 of 6)...", "Decoding context (3 of 6)...",
            "Decoding context (4 of 6)...", "Decoding context (5 of 6)...",
            "Decoding context (6 of 6)...", "Reconstructing image (1 of 4)..."
        };
        static constexpr int32_t kSseDecPm[6]  = { 170, 270, 370, 470, 570, 650 };
        static constexpr int32_t kSseDecCap[6] = { 270, 370, 470, 570, 650, 705 };
        for (int step = 0; step < 6; ++step) {
            run_adaptor_960(ctx_next_.data(), yhat_s3_.data(), Hy * Wy, m_.adp_s3[step], adp_960_.data());
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            run_spatial_prior(adp_960_.data(), Hy, Wy, m_.sp3_b1, m_.sp3_b2, m_.sp3_out, m_.adaptive_params + (step + 4) * 960, ctx_out_.data());
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            if (step < 5) { run_cross_attn(ctx_out_.data(), ctx_next_.data(), Hy, Wy, m_.attn_s3, ctx_new_.data()); ctx_next_.swap(ctx_new_); }
            int k = step + 2;
            for (int32_t py = 0; py < Hy; ++py) for (int32_t px = 0; px < Wy; ++px) {
                int g = INV_CAT[k][PAT_4X4[py & 3][px & 3]]; size_t pix = (size_t)py * Wy + px;
                const float* sc = ctx_out_.data() + pix * 640 + g * 40, *mn = sc + 320;
                float* yhp = yhat_s3_.data() + pix * 320 + g * 40;
                for (int32_t ch = 0; ch < 40; ++ch)
                    yhp[ch] = (float)dec_y_.decode_symbol(m_.scale_lookup.lookup(sc[ch]), m_.cdf_y) + mn[ch];
            }
            if (!report_progress(kSseDecPm[step], kSseDecCap[step], kSseDecSteps[step])) { err = "Cancelled by user"; return false; }
        }

        const bool force_tile = (std::getenv("HPCM_FORCE_TILE_G") != nullptr);
        int32_t Hp = Hy * 16, Wp = Wy * 16;
        const bool huge_ram = ((uint64_t)Hp * (uint64_t)Wp > 16000000ull);
        const bool use_tiled = huge_ram || force_tile;
        if (huge_ram) {
            free_vec(common_buf_); free_vec(ctx_next_); free_vec(ctx_out_); free_vec(ctx_new_);
            free_vec(yhat_s1_); free_vec(yhat_s2_); free_vec(adp_960_);
            free_vec(attn_q_); free_vec(attn_k_); free_vec(attn_v_); free_vec(attn_o_);
            free_vec(q_u8_); free_vec(a_scale_); free_vec(a_center_);
        }
        out_rgba.resize((size_t)orig_w * orig_h * 4u);
        if (!use_tiled) {
            int32_t h3 = Hy * 2, w3 = Wy * 2, h2 = h3 * 2, w2 = w3 * 2, h1 = h2 * 2, w1 = w2 * 2;
            buf_a_.resize((size_t)h3 * w3 * 384);
            run_deconv2x2_up(yhat_s3_.data(), Hy, Wy, 384, m_.gs_u0, buf_a_.data());
            for (size_t k = 0; k < m_.gs_rbm.size(); ++k) {
                if (is_cancelled()) { err = "Cancelled by user"; return false; }
                run_pconv_rb(buf_a_.data(), h3, w3, m_.gs_rbm[k]);
                if (k == 1 && !report_progress(705, 755, "Reconstructing image (2 of 4)...")) { err = "Cancelled by user"; return false; }
            }
            if (!report_progress(755, 860, "Reconstructing image (3 of 4)...")) { err = "Cancelled by user"; return false; }
            buf_b_.resize((size_t)h2 * w2 * 192);
            run_deconv2x2_up(buf_a_.data(), h3, w3, 192, m_.gs_u1, buf_b_.data());
            run_pconv_rb(buf_b_.data(), h2, w2, m_.gs_rb0);
            if (!report_progress(810, 860, "Reconstructing image (3 of 4)...")) { err = "Cancelled by user"; return false; }
            run_pconv_rb(buf_b_.data(), h2, w2, m_.gs_rb1);
            if (!report_progress(860, 980, "Reconstructing image (4 of 4)...")) { err = "Cancelled by user"; return false; }
            buf_a_.resize((size_t)h1 * w1 * 96);
            run_deconv2x2_up(buf_b_.data(), h2, w2, 96, m_.gs_u2, buf_a_.data());
            run_pconv_rb(buf_a_.data(), h1, w1, m_.gs_rb2);
            if (!report_progress(920, 980, "Reconstructing image (4 of 4)...")) { err = "Cancelled by user"; return false; }
            run_pconv_rb(buf_a_.data(), h1, w1, m_.gs_rb3);
            if (is_cancelled()) { err = "Cancelled by user"; return false; }
            run_deconv4x4_up_u8(buf_a_.data(), h1, w1, orig_w, orig_h, output_bgra, out_rgba.data());
        } else {
            int32_t pad_t = (Hp - (int32_t)orig_h) / 2;
            int32_t halo_ly = (int32_t)((m_.gs_rbm.size() + 3) / 2) + 1;
            int32_t band_Hy = calc_band_hy(Hy, Wp, 12000000ull, halo_ly, force_tile);
            int32_t num_bands = (Hy + band_Hy - 1) / band_Hy;
            for (int32_t bi = 0; bi < num_bands; ++bi) {
                int32_t ly0 = bi * band_Hy, ly1 = std::min(Hy, ly0 + band_Hy);
                int32_t out_y0 = std::clamp(ly0 * 16 - pad_t, 0, (int32_t)orig_h);
                int32_t out_y1 = std::clamp(ly1 * 16 - pad_t, out_y0, (int32_t)orig_h);
                uint32_t band_orig_h = (uint32_t)(out_y1 - out_y0);
                if (band_orig_h == 0u) continue;
                char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Reconstructing image (%d of %d)...", bi + 1, num_bands);
                if (!report_progress(650 + (int32_t)((330ll * bi) / num_bands), 650 + (int32_t)((330ll * (bi + 1)) / num_bands), lbl)) {
                    if (huge_ram) release_large_scratch();
                    err = "Cancelled by user"; return false;
                }
                int32_t top_lh = (ly0 > 0) ? std::min(ly0, halo_ly) : 0;
                int32_t bot_lh = (ly1 < Hy) ? std::min(Hy - ly1, halo_ly) : 0;
                int32_t in_ly0 = ly0 - top_lh, bHy = (ly1 + bot_lh) - in_ly0;
                int32_t bh3 = bHy * 2, w3 = Wy * 2, bh2 = bh3 * 2, w2 = w3 * 2, bh1 = bh2 * 2, w1 = w2 * 2;
                buf_a_.resize((size_t)bh3 * w3 * 384);
                run_deconv2x2_up(yhat_s3_.data() + (size_t)in_ly0 * Wy * 320, bHy, Wy, 384, m_.gs_u0, buf_a_.data());
                for (size_t k = 0; k < m_.gs_rbm.size(); ++k) run_pconv_rb(buf_a_.data(), bh3, w3, m_.gs_rbm[k]);
                buf_b_.resize((size_t)bh2 * w2 * 192);
                run_deconv2x2_up(buf_a_.data(), bh3, w3, 192, m_.gs_u1, buf_b_.data());
                run_pconv_rb(buf_b_.data(), bh2, w2, m_.gs_rb0); run_pconv_rb(buf_b_.data(), bh2, w2, m_.gs_rb1);
                buf_a_.resize((size_t)bh1 * w1 * 96);
                run_deconv2x2_up(buf_b_.data(), bh2, w2, 96, m_.gs_u2, buf_a_.data());
                run_pconv_rb(buf_a_.data(), bh1, w1, m_.gs_rb2); run_pconv_rb(buf_a_.data(), bh1, w1, m_.gs_rb3);
                int32_t band_pad_t = pad_t + out_y0 - in_ly0 * 16;
                run_deconv4x4_up_u8(buf_a_.data(), bh1, w1, orig_w, band_orig_h, output_bgra,
                                    out_rgba.data() + (size_t)out_y0 * orig_w * 4u, band_pad_t);
            }
        }
        if (huge_ram) release_large_scratch();
        report_progress(980, 995, "Saving decoded image...");
        return true;
    }

private:
    const HpcmModel& m_;
    SseThreadPool pool_;
    bool use_ssse3_ = false;
    GemmStripFn gemm_ = nullptr;
    std::vector<SseScratch> tls_;
    std::vector<uint8_t> q_u8_;
    std::vector<float> a_scale_, a_center_, tmp1_, buf_a_, buf_b_;
    std::vector<float> attn_q_, attn_k_, attn_v_, attn_o_;
    std::vector<float> y_buf_, z_buf_, common_buf_, y_s1_, y_s2_;
    std::vector<float> ctx_next_, ctx_out_, ctx_new_, yhat_s1_, yhat_s2_, yhat_s3_, adp_960_;
    FastRansEncoder enc_z_, enc_y_;
    FastRansDecoder dec_z_, dec_y_;
};

} // namespace

// Universal top-level CPU backend router (compiled as pure x64 SSE2 — safe on EVERY 64-bit CPU!):
//   - AVX-512 VNNI / AVX-VNNI / AVX2 -> full zero-compromise AVX2/VNNI engine (create_cpu_avx2_backend)
//   - SSSE3 -> 128-bit pmaddubsw SIMD backend
//   - SSE2  -> universal 128-bit baseline backend
std::unique_ptr<HpcmBackend> create_cpu_backend(const HpcmModel& model, int32_t num_threads) {
    CpuIsa isa = detect_cpu_isa();
    if (isa >= CpuIsa::AVX2) {
        return create_cpu_avx2_backend(model, num_threads);
    }
    return std::make_unique<HpcmCpuSseBackend>(model, num_threads, isa == CpuIsa::SSSE3);
}

} // namespace hpcm
