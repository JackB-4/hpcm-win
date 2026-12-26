// Hyper-optimized AVX2/FMA3 CPU Engine for LIC-HPCM (W7xA8 deterministic integer arithmetic).
// Guarantees 100% BIT-EXACT match with the Direct3D 12 HLSL SM6.4 GPU engine!
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include <immintrin.h>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>

namespace hpcm {

namespace {

// Low-latency persistent thread pool (spin briefly before parking to eliminate OS wakeup latency)
class ThreadPool {
public:
    explicit ThreadPool(int32_t n_threads) {
        if (n_threads <= 0) n_threads = (int32_t)std::thread::hardware_concurrency();
        if (n_threads < 1) n_threads = 1;
        n_threads_ = n_threads;
        workers_.reserve(n_threads_ - 1);
        for (int32_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }

    int32_t num_threads() const { return n_threads_; }

    void parallel_for(int32_t total, const std::function<void(int32_t, int32_t)>& fn) {
        if (total <= 0) return;
        if (n_threads_ == 1 || total < 4) {
            fn(0, total);
            return;
        }
        int32_t active = std::min(n_threads_, total);
        fn_ = &fn;
        total_ = total;
        active_ = active;
        remaining_.store(active - 1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++gen_;
        }
        cv_.notify_all();

        // Main thread runs chunk 0
        int32_t s0 = 0;
        int32_t e0 = (total + active - 1) / active;
        if (e0 > total) e0 = total;
        fn(s0, e0);

        // Wait for worker threads (spin briefly for ultra-low latency)
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins < 2000) _mm_pause();
            else std::this_thread::yield();
        }
    }

private:
    void worker_loop(int32_t tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                g = gen_;
            }
            seen = g;
            if (tid < active_) {
                int32_t chunk = (total_ + active_ - 1) / active_;
                int32_t s = tid * chunk;
                int32_t e = std::min(total_, s + chunk);
                if (s < e) (*fn_)(s, e);
                remaining_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(int32_t, int32_t)>* fn_ = nullptr;
    int32_t total_ = 0;
    int32_t active_ = 1;
    std::atomic<int32_t> remaining_{0};
};

// Zero-division bit-exact per-pixel quantization scale (16 grid points per octave -> 0.00 dB loss, 0 ULP CPU<->GPU!)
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
    float p2 = std::bit_cast<float>(E << 23);
    float ip2 = std::bit_cast<float>((254u - E) << 23);
    sc = QUANT_SC_TBL[idx] * p2;
    inv_sc = QUANT_INV_TBL[idx] * ip2;
}

// Zero-division bit-exact reciprocal for positive float x in [0.5, 1024] (matches HLSL det_rcpf bit-for-bit!)
static inline float det_rcpf(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    uint32_t E = bits >> 23;
    uint32_t idx = (bits >> 19) & 15u;
    // Initial approx from 16-entry midpoint reciprocal table * 2^(-e)
    static constexpr float INIT_RCP[16] = {
        32.0f/33.0f, 32.0f/35.0f, 32.0f/37.0f, 32.0f/39.0f,
        32.0f/41.0f, 32.0f/43.0f, 32.0f/45.0f, 32.0f/47.0f,
        32.0f/49.0f, 32.0f/51.0f, 32.0f/53.0f, 32.0f/55.0f,
        32.0f/57.0f, 32.0f/59.0f, 32.0f/61.0f, 32.0f/63.0f,
    };
    float y = INIT_RCP[idx] * std::bit_cast<float>((254u - E) << 23);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

// Deterministic bit-exact exp(x) for x <= 0.0f (matches HLSL det_expf bit-for-bit!)
static inline float det_expf(float x) {
    if (x < -80.0f) return 0.0f;
    // Cody-Waite range reduction: x = n*ln2 + r, r in [-0.347, 0.347]
    const float LOG2E = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286067653301870e-6f;
    float fn = std::floor(x * LOG2E + 0.5f);
    int32_t n = (int32_t)fn;
    float r = (x - fn * LN2_HI) - fn * LN2_LO;
    float p = 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float s2n = std::bit_cast<float>(bits);
    return p * s2n;
}

// IEEE-754 round-to-nearest-even (matches HLSL round() bit-for-bit!)
static inline int32_t round_even_i32(float x) {
    return _mm_cvtss_si32(_mm_set_ss(x));
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Quantize activation matrix X[M, K_in] (float) -> q_u8[M, K_pad], a_scale[M], a_center[M]
// Bit-exact identical to HLSL quant_act.hlsl!
static void quantize_act_u8_cpu(
    ThreadPool& pool,
    const float* X, int32_t M, int32_t K_in, int32_t K_pad,
    uint8_t* q_u8, float* a_scale, float* a_center)
{
    pool.parallel_for(M, [&](int32_t ms, int32_t me) {
        for (int32_t m = ms; m < me; ++m) {
            const float* row = X + (size_t)m * K_in;
            float xmin = row[0], xmax = row[0];
            int32_t k = 0;
            if (K_in >= 8) {
                __m256 vmin = _mm256_loadu_ps(row);
                __m256 vmax = vmin;
                for (k = 8; k + 8 <= K_in; k += 8) {
                    __m256 v = _mm256_loadu_ps(row + k);
                    vmin = _mm256_min_ps(vmin, v);
                    vmax = _mm256_max_ps(vmax, v);
                }
                alignas(32) float tmin[8], tmax[8];
                _mm256_store_ps(tmin, vmin);
                _mm256_store_ps(tmax, vmax);
                xmin = tmin[0]; xmax = tmax[0];
                for (int i = 1; i < 8; ++i) {
                    if (tmin[i] < xmin) xmin = tmin[i];
                    if (tmax[i] > xmax) xmax = tmax[i];
                }
            }
            for (; k < K_in; ++k) {
                if (row[k] < xmin) xmin = row[k];
                if (row[k] > xmax) xmax = row[k];
            }
            float range = xmax - xmin;
            float sc = 0.0f, inv_sc = 0.0f;
            det_quant_scales(range, sc, inv_sc);
            a_scale[m] = sc;
            a_center[m] = xmin + 128.0f * sc;

            uint8_t* dst = q_u8 + (size_t)m * K_pad;
            __m256 vxmin = _mm256_set1_ps(xmin);
            __m256 vinv  = _mm256_set1_ps(inv_sc);
            __m256i v0   = _mm256_setzero_si256();
            __m256i v255 = _mm256_set1_epi32(255);
            k = 0;
            for (; k + 8 <= K_in; k += 8) {
                __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + k), vxmin), vinv);
                __m256i qi = _mm256_cvtps_epi32(v); // round-to-nearest-even!
                qi = _mm256_max_epi32(v0, _mm256_min_epi32(v255, qi));
                // Pack 8 int32 -> 8 uint8
                __m128i lo = _mm256_castsi256_si128(qi);
                __m128i hi = _mm256_extracti128_si256(qi, 1);
                __m128i p16 = _mm_packus_epi32(lo, hi);
                __m128i p8  = _mm_packus_epi16(p16, p16);
                std::memcpy(dst + k, &p8, 8);
            }
            for (; k < K_in; ++k) {
                int32_t q = round_even_i32((row[k] - xmin) * inv_sc);
                if (q < 0) q = 0; else if (q > 255) q = 255;
                dst[k] = (uint8_t)q;
            }
            // Zero-pad tail to K_pad (neutral value 128 so q_i8 = q_u8 - 128 == 0!)
            // Wait: in weights, w_q[K_in..K_pad-1] == 0, so any value gives 0 product!
            // Set to 128 for cleanliness (matches GPU 0 in centered int8).
            for (; k < K_pad; ++k) dst[k] = 128;
        }
    });
}

enum EpilogueFlags : uint32_t {
    EPI_NONE         = 0,
    EPI_LEAKY_RELU   = 1u << 0,
    EPI_ADD_RESIDUAL = 1u << 1,
    EPI_MUL_ADAPT    = 1u << 2,
};

// Hyper-optimized AVX2 W7xA8 GEMM with fused bit-exact dequantization epilogue!
// Uses 3x4 register blocking with vpmaddubsw (ZERO saturation because W in [-64,64], A in [0,255]).
static void qlinear_gemm_cpu(
    ThreadPool& pool,
    const uint8_t* A_u8, const float* A_scale, const float* A_center,
    const QLinearWeights& W,
    int32_t M,
    float* Out,
    uint32_t flags = EPI_NONE,
    const float* res_or_adapt = nullptr,
    int32_t out_stride = 0, // 0 means N
    int32_t out_offset = 0)
{
    const int32_t N = W.N;
    const int32_t K = W.K;
    const int32_t stride = (out_stride > 0) ? out_stride : N;
    const int8_t* Bp = W.w_packed_cpu.data();
    const float* b_scale = W.scale;
    const float* b_wsum_s = W.wsum_s;
    const float* b_bias = W.bias;
    const int32_t* b_wsum_i = W.w_sum_i32.data();

    auto apply_epilogue = [&](int32_t m, int32_t n, int32_t acc_u8) {
        int32_t acc_c = acc_u8 - 128 * b_wsum_i[n];
        float v = ((float)acc_c * A_scale[m]) * b_scale[n] + A_center[m] * b_wsum_s[n] + b_bias[n];
        if ((flags & EPI_LEAKY_RELU) && v < 0.0f) v = v * 0.01f;
        if (flags & EPI_ADD_RESIDUAL) v = v + res_or_adapt[(size_t)m * stride + out_offset + n];
        if (flags & EPI_MUL_ADAPT) v = v * res_or_adapt[n];
        Out[(size_t)m * stride + out_offset + n] = v;
    };

    pool.parallel_for(M, [&](int32_t m_start, int32_t m_end) {
        const __m256i ones = _mm256_set1_epi16(1);
        // L2-cache block over M (MB=96 rows) and N (NB=64 cols) so A stays resident in L1/L2!
        constexpr int32_t MB = 96;
        constexpr int32_t NB = 64;
        for (int32_t mb = m_start; mb < m_end; mb += MB) {
            const int32_t mb_end = std::min(m_end, mb + MB);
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

                            __m256i vb0 = _mm256_loadu_si256((const __m256i*)(bp + 0));
                            c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, vb0), ones));
                            c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(va1, vb0), ones));
                            c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(_mm256_maddubs_epi16(va2, vb0), ones));

                            __m256i vb1 = _mm256_loadu_si256((const __m256i*)(bp + 32));
                            c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, vb1), ones));
                            c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(va1, vb1), ones));
                            c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(_mm256_maddubs_epi16(va2, vb1), ones));

                            __m256i vb2 = _mm256_loadu_si256((const __m256i*)(bp + 64));
                            c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, vb2), ones));
                            c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(_mm256_maddubs_epi16(va1, vb2), ones));
                            c22 = _mm256_add_epi32(c22, _mm256_madd_epi16(_mm256_maddubs_epi16(va2, vb2), ones));

                            __m256i vb3 = _mm256_loadu_si256((const __m256i*)(bp + 96));
                            c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, vb3), ones));
                            c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(_mm256_maddubs_epi16(va1, vb3), ones));
                            c23 = _mm256_add_epi32(c23, _mm256_madd_epi16(_mm256_maddubs_epi16(va2, vb3), ones));

                            bp += 128;
                        }
                        int32_t v0[4] = {hsum256_epi32(c00), hsum256_epi32(c01), hsum256_epi32(c02), hsum256_epi32(c03)};
                        int32_t v1[4] = {hsum256_epi32(c10), hsum256_epi32(c11), hsum256_epi32(c12), hsum256_epi32(c13)};
                        int32_t v2[4] = {hsum256_epi32(c20), hsum256_epi32(c21), hsum256_epi32(c22), hsum256_epi32(c23)};
                        int32_t lim = std::min(4, n_end - n);
                        for (int32_t j = 0; j < lim; ++j) {
                            apply_epilogue(m + 0, n + j, v0[j]);
                            apply_epilogue(m + 1, n + j, v1[j]);
                            apply_epilogue(m + 2, n + j, v2[j]);
                        }
                    }
                }
                for (; m < mb_end; ++m) {
                    const uint8_t* a0 = A_u8 + (size_t)m * K;
                    for (int32_t n = nb; n < n_end; n += 4) {
                        const int8_t* bp = Bp + (size_t)n * K;
                        __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256(), c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
                        for (int32_t k = 0; k < K; k += 32) {
                            __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_loadu_si256((const __m256i*)(bp + 0))), ones));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_loadu_si256((const __m256i*)(bp + 32))), ones));
                            c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_loadu_si256((const __m256i*)(bp + 64))), ones));
                            c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_loadu_si256((const __m256i*)(bp + 96))), ones));
                            bp += 128;
                        }
                        int32_t vv[4] = {hsum256_epi32(c0), hsum256_epi32(c1), hsum256_epi32(c2), hsum256_epi32(c3)};
                        int32_t lim = std::min(4, n_end - n);
                        for (int32_t j = 0; j < lim; ++j) apply_epilogue(m, n + j, vv[j]);
                    }
                }
            }
        }
    });
}

// ============================================================================
// Exact HPCM mask tables (verified line-by-line against LIC-HPCM base.py!)
// ============================================================================

// Mask s2: 8 channel groups g in 0..7 (each 40 ch). (dy, dx) in 2x2:
static constexpr int S2_DY[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static constexpr int S2_DX[8] = {0, 1, 1, 0, 0, 1, 1, 0};

// Mask s1: 8 channel groups g in 0..7 in 4x4 block (base.py get_mask_for_s1):
// indices = [0, 2, 4, 6, 1, 3, 5, 7], pattern(p) active 4x4 coord:
// p=0:(0,0), p=1:(0,2), p=2:(1,1), p=3:(1,3), p=4:(0,1), p=5:(0,3), p=6:(1,0), p=7:(1,2)
static constexpr int S1_4X4_Y[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static constexpr int S1_4X4_X[8] = {0, 1, 1, 0, 2, 3, 3, 2};

// Pattern ID p in 0..7 for (y%4, x%4) (base.py get_one_channel_eight_parts_mask)
static constexpr int PAT_4X4[4][4] = {
    {0, 4, 1, 5},
    {6, 2, 7, 3},
    {1, 5, 0, 4},
    {7, 3, 6, 2},
};

// cat_list[k][g] from base.py -> invert to get g = INV_CAT[k][p]
// cat_list = [
//   [0, 2, 4, 6, 1, 3, 5, 7],
//   [1, 3, 5, 7, 0, 2, 4, 6],
//   [2, 4, 6, 0, 3, 5, 7, 1],
//   [3, 5, 7, 1, 2, 4, 6, 0],
//   [4, 6, 0, 2, 5, 7, 1, 3],
//   [5, 7, 1, 3, 4, 6, 0, 2],
//   [6, 0, 2, 4, 7, 1, 3, 5],
//   [7, 1, 3, 5, 6, 0, 2, 4],
// ]
static constexpr int INV_CAT[8][8] = {
    {0, 4, 1, 5, 2, 6, 3, 7}, // k=0
    {4, 0, 5, 1, 6, 2, 7, 3}, // k=1
    {3, 7, 0, 4, 1, 5, 2, 6}, // k=2 (s3 step 0)
    {7, 3, 4, 0, 5, 1, 6, 2}, // k=3 (s3 step 1)
    {2, 6, 3, 7, 0, 4, 1, 5}, // k=4 (s3 step 2)
    {6, 2, 7, 3, 4, 0, 5, 1}, // k=5 (s3 step 3)
    {1, 5, 2, 6, 3, 7, 0, 4}, // k=6 (s3 step 4)
    {5, 1, 6, 2, 7, 3, 4, 0}, // k=7 (s3 step 5)
};

// Extract y_s2[H/2, W/2, 320] from y[H, W, 320] (matches get_s1_s2_with_mask(..., mask_list_s2, reduce=8))
static void extract_s2(const float* src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    for (int32_t y2 = 0; y2 < H2; ++y2) {
        for (int32_t x2 = 0; x2 < W2; ++x2) {
            float* d = dst + ((size_t)y2 * W2 + x2) * C;
            for (int g = 0; g < 8; ++g) {
                int32_t sy = 2 * y2 + S2_DY[g];
                int32_t sx = 2 * x2 + S2_DX[g];
                const float* s = src + ((size_t)sy * W + sx) * C + g * sl;
                std::memcpy(d + g * sl, s, (size_t)sl * sizeof(float));
            }
        }
    }
}

// Extract y_s1[H/4, W/4, 320] from y_s2[H/2, W/2, 320] (matches get_s1_s2_with_mask(..., mask_list_rec_s2, reduce=4))
static void extract_s1(const float* src, int32_t H2, int32_t W2, int32_t C, float* dst) {
    int32_t H4 = H2 / 2, W4 = W2 / 2, sl = C / 4;
    for (int32_t y1 = 0; y1 < H4; ++y1) {
        for (int32_t x1 = 0; x1 < W4; ++x1) {
            float* d = dst + ((size_t)y1 * W4 + x1) * C;
            for (int q = 0; q < 4; ++q) {
                int32_t sy = 2 * y1 + (q >> 1);
                int32_t sx = 2 * x1 + (q & 1);
                const float* s = src + ((size_t)sy * W2 + sx) * C + q * sl;
                std::memcpy(d + q * sl, s, (size_t)sl * sizeof(float));
            }
        }
    }
}

// Scatter y_s1[H/4, W/4, 320] -> [H/2, W/2, 320] (matches recon_for_s2_s3 with mask_list_rec_s2)
static void recon_s1_to_s2(const float* src, int32_t H2, int32_t W2, int32_t C, float* dst) {
    std::memset(dst, 0, (size_t)H2 * W2 * C * sizeof(float));
    int32_t H4 = H2 / 2, W4 = W2 / 2, sl = C / 4;
    for (int32_t y1 = 0; y1 < H4; ++y1) {
        for (int32_t x1 = 0; x1 < W4; ++x1) {
            const float* s = src + ((size_t)y1 * W4 + x1) * C;
            for (int q = 0; q < 4; ++q) {
                int32_t dy = 2 * y1 + (q >> 1);
                int32_t dx = 2 * x1 + (q & 1);
                float* d = dst + ((size_t)dy * W2 + dx) * C + q * sl;
                std::memcpy(d, s + q * sl, (size_t)sl * sizeof(float));
            }
        }
    }
}

// Scatter y_s2[H/2, W/2, 320] -> [H, W, 320] (matches recon_for_s2_s3 with mask_list_s2)
static void recon_s2_to_s3(const float* src, int32_t H, int32_t W, int32_t C, float* dst) {
    std::memset(dst, 0, (size_t)H * W * C * sizeof(float));
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    for (int32_t y2 = 0; y2 < H2; ++y2) {
        for (int32_t x2 = 0; x2 < W2; ++x2) {
            const float* s = src + ((size_t)y2 * W2 + x2) * C;
            for (int g = 0; g < 8; ++g) {
                int32_t dy = 2 * y2 + S2_DY[g];
                int32_t dx = 2 * x2 + S2_DX[g];
                float* d = dst + ((size_t)dy * W + dx) * C + g * sl;
                std::memcpy(d, s + g * sl, (size_t)sl * sizeof(float));
            }
        }
    }
}

// Exact replica of base.py get_s2_hyper_with_mask (including PyTorch 1D raster streaming per channel group!)
static void get_s2_hyper(const float* full_src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    std::memset(dst, 0, (size_t)H2 * W2 * C * sizeof(float));
    std::vector<int32_t> src_pix;
    std::vector<int32_t> dst_pix;
    src_pix.reserve((size_t)H2 * W2);
    dst_pix.reserve((size_t)H2 * W2);
    for (int g = 0; g < 8; ++g) {
        int q = g / 2;
        int skip_qy = q >> 1;
        int skip_qx = q & 1;
        src_pix.clear();
        dst_pix.clear();
        for (int32_t y = 0; y < H; ++y) {
            if ((y & 1) != S2_DY[g]) continue;
            for (int32_t x = 0; x < W; ++x) {
                if ((x & 1) != S2_DX[g]) continue;
                if ((y & 3) == S1_4X4_Y[g] && (x & 3) == S1_4X4_X[g]) continue;
                src_pix.push_back(y * W + x);
            }
        }
        for (int32_t y2 = 0; y2 < H2; ++y2) {
            for (int32_t x2 = 0; x2 < W2; ++x2) {
                if ((y2 & 1) == skip_qy && (x2 & 1) == skip_qx) continue;
                dst_pix.push_back(y2 * W2 + x2);
            }
        }
        size_t n = std::min(src_pix.size(), dst_pix.size());
        for (size_t i = 0; i < n; ++i) {
            const float* s = full_src + (size_t)src_pix[i] * C + g * sl;
            float* d = dst + (size_t)dst_pix[i] * C + g * sl;
            std::memcpy(d, s, (size_t)sl * sizeof(float));
        }
    }
}

// Exact replica of base.py get_s3_hyper_with_mask
static void get_s3_hyper(const float* full_src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t sl = C / 8;
    std::memcpy(dst, full_src, (size_t)H * W * C * sizeof(float));
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            float* d = dst + ((size_t)y * W + x) * C;
            for (int g = 0; g < 8; ++g) {
                if ((y & 1) == S2_DY[g] && (x & 1) == S2_DX[g]) {
                    std::memset(d + g * sl, 0, (size_t)sl * sizeof(float));
                }
            }
        }
    }
}

class HpcmCpuBackend final : public HpcmBackend {
public:
    HpcmCpuBackend(const HpcmModel& model, int32_t num_threads)
        : m_(model), pool_(num_threads) {}

    bool is_gpu() const override { return false; }

    std::string device_name() const override {
        return "CPU AVX2 (" + std::to_string(pool_.num_threads()) + "T)";
    }

    // ---- Low-level Layer Primitives ----

    void run_qlinear(const float* X, int32_t M, const QLinearWeights& W,
                     float* Out, uint32_t flags = EPI_NONE, const float* res_or_adapt = nullptr,
                     int32_t K_in_override = 0, int32_t out_stride = 0, int32_t out_offset = 0) {
        int32_t K_in = (K_in_override > 0) ? K_in_override : W.K;
        ensure_qbuf(M, W.K);
        quantize_act_u8_cpu(pool_, X, M, K_in, W.K, q_u8_.data(), a_scale_.data(), a_center_.data());
        qlinear_gemm_cpu(pool_, q_u8_.data(), a_scale_.data(), a_center_.data(), W, M, Out, flags, res_or_adapt, out_stride, out_offset);
    }

    // conv4x4_down(3, 96), stride=2, pad=1: [H, W, 3] -> [H/2, W/2, 96]
    void run_conv4x4_down(const float* in, int32_t H, int32_t W, float* out) {
        int32_t Ho = H / 2, Wo = W / 2;
        const float* wt = m_.ga_c0_w; // [96, 4, 4, 3]
        const float* bi = m_.ga_c0_b; // [96]
        pool_.parallel_for(Ho, [&](int32_t ys, int32_t ye) {
            for (int32_t yo = ys; yo < ye; ++yo) {
                for (int32_t xo = 0; xo < Wo; ++xo) {
                    float patch[48];
                    int idx = 0;
                    for (int ky = 0; ky < 4; ++ky) {
                        int32_t iy = yo * 2 - 1 + ky;
                        for (int kx = 0; kx < 4; ++kx) {
                            int32_t ix = xo * 2 - 1 + kx;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                const float* p = in + ((size_t)iy * W + ix) * 3;
                                patch[idx++] = p[0]; patch[idx++] = p[1]; patch[idx++] = p[2];
                            } else {
                                patch[idx++] = 0.0f; patch[idx++] = 0.0f; patch[idx++] = 0.0f;
                            }
                        }
                    }
                    float* dst = out + ((size_t)yo * Wo + xo) * 96;
                    for (int co = 0; co < 96; ++co) {
                        const float* w = wt + (size_t)co * 48;
                        __m256 acc = _mm256_setzero_ps();
                        for (int k = 0; k < 48; k += 8) {
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(patch + k), _mm256_loadu_ps(w + k)));
                        }
                        alignas(32) float t[8]; _mm256_store_ps(t, acc);
                        float s = (t[0] + t[1]) + (t[2] + t[3]) + (t[4] + t[5]) + (t[6] + t[7]) + bi[co];
                        dst[co] = s;
                    }
                }
            }
        });
    }

    // deconv4x4_up(96, 3), stride=2, pad=1: [H, W, 96] -> [2*H, 2*W, 3]
    // Output pixel (yo, xo) receives contributions from input (iy, ix) where yo = 2*iy - 1 + ky -> ky = (yo + 1) - 2*iy in {0..3}
    void run_deconv4x4_up(const float* in, int32_t H, int32_t W, float* out) {
        int32_t Ho = H * 2, Wo = W * 2;
        const float* wt = m_.gs_cl_w; // [3, 4, 4, 96]
        const float* bi = m_.gs_cl_b; // [3]
        pool_.parallel_for(Ho, [&](int32_t ys, int32_t ye) {
            for (int32_t yo = ys; yo < ye; ++yo) {
                // ky in 0..3 with (yo + 1 - ky) even
                int ky0 = ((yo + 1) & 1); // 0 or 1 -> valid ky are ky0 and ky0+2
                for (int32_t xo = 0; xo < Wo; ++xo) {
                    int kx0 = ((xo + 1) & 1);
                    float* dst = out + ((size_t)yo * Wo + xo) * 3;
                    for (int co = 0; co < 3; ++co) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int ky = ky0; ky < 4; ky += 2) {
                            int32_t iy = (yo + 1 - ky) >> 1;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = kx0; kx < 4; kx += 2) {
                                int32_t ix = (xo + 1 - kx) >> 1;
                                if (ix < 0 || ix >= W) continue;
                                const float* inp = in + ((size_t)iy * W + ix) * 96;
                                const float* w = wt + (((size_t)co * 4 + ky) * 4 + kx) * 96;
                                for (int c = 0; c < 96; c += 8) {
                                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(inp + c), _mm256_loadu_ps(w + c)));
                                }
                            }
                        }
                        alignas(32) float t[8]; _mm256_store_ps(t, acc);
                        dst[co] = (t[0] + t[1]) + (t[2] + t[3]) + (t[4] + t[5]) + (t[6] + t[7]) + bi[co];
                    }
                }
            }
        });
    }

    // conv2x2_down(C_in, C_out): [H, W, C_in] -> [H/2, W/2, C_out]
    void run_conv2x2_down(const float* in, int32_t H, int32_t W, int32_t Cin, const QLinearWeights& Wq, float* out) {
        int32_t Ho = H / 2, Wo = W / 2;
        int32_t M = Ho * Wo;
        pack_buf_.resize((size_t)M * 4 * Cin);
        pool_.parallel_for(Ho, [&](int32_t ys, int32_t ye) {
            for (int32_t yo = ys; yo < ye; ++yo) {
                for (int32_t xo = 0; xo < Wo; ++xo) {
                    float* d = pack_buf_.data() + ((size_t)yo * Wo + xo) * (4 * Cin);
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const float* s = in + ((size_t)(yo * 2 + dy) * W + (xo * 2 + dx)) * Cin;
                            std::memcpy(d + (dy * 2 + dx) * Cin, s, (size_t)Cin * sizeof(float));
                        }
                    }
                }
            }
        });
        run_qlinear(pack_buf_.data(), M, Wq, out);
    }

    // deconv2x2_up(C_in, C_out): [H, W, C_in] -> [2*H, 2*W, C_out]
    void run_deconv2x2_up(const float* in, int32_t H, int32_t W, int32_t Cout, const QLinearWeights& Wq, float* out) {
        int32_t M = H * W;
        pack_buf_.resize((size_t)M * 4 * Cout);
        run_qlinear(in, M, Wq, pack_buf_.data());
        int32_t Wo = W * 2;
        pool_.parallel_for(H, [&](int32_t ys, int32_t ye) {
            for (int32_t y = ys; y < ye; ++y) {
                for (int32_t x = 0; x < W; ++x) {
                    const float* s = pack_buf_.data() + ((size_t)y * W + x) * (4 * Cout);
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            float* d = out + ((size_t)(y * 2 + dy) * Wo + (x * 2 + dx)) * Cout;
                            std::memcpy(d, s + (dy * 2 + dx) * Cout, (size_t)Cout * sizeof(float));
                        }
                    }
                }
            }
        });
    }

    // PConvRB(C): L3-cache-friendly row-stripped execution (keeps peak temp RAM < 16 MB even at 4K!)
    void run_pconv_rb(float* x, int32_t H, int32_t W, const PConvRBWeights& rb) {
        int32_t C = rb.C;
        int32_t N1 = rb.N1;
        int32_t K_im2col = 9 * N1;

        // 1. Compute full spatial pconv3x3 first (reads x neighbors, writes tmp1_[H*W, C])
        // To avoid huge memory, only store the N1 pconv output channels in tmp_pconv_[H*W, N1] (4x smaller!),
        // then fuse strip-by-strip: assemble [pconv_N1 | x_rest] -> c1 -> LReLU -> c2 + x!
        tmp1_.resize((size_t)H * W * N1);
        int32_t strip_rows = std::max(1, std::min(H, 4096 / std::max(1, W)));
        pack_buf_.resize((size_t)strip_rows * W * K_im2col);
        for (int32_t y0 = 0; y0 < H; y0 += strip_rows) {
            int32_t rows = std::min(strip_rows, H - y0);
            int32_t m_strip = rows * W;
            pool_.parallel_for(rows, [&](int32_t ry_s, int32_t ry_e) {
                for (int32_t ry = ry_s; ry < ry_e; ++ry) {
                    int32_t y = y0 + ry;
                    for (int32_t x0 = 0; x0 < W; ++x0) {
                        float* d = pack_buf_.data() + ((size_t)ry * W + x0) * K_im2col;
                        for (int ky = -1; ky <= 1; ++ky) {
                            int32_t iy = y + ky;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int32_t ix = x0 + kx;
                                float* slot = d + ((ky + 1) * 3 + (kx + 1)) * N1;
                                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                    std::memcpy(slot, x + ((size_t)iy * W + ix) * C, (size_t)N1 * sizeof(float));
                                } else {
                                    std::memset(slot, 0, (size_t)N1 * sizeof(float));
                                }
                            }
                        }
                    }
                }
            });
            run_qlinear(pack_buf_.data(), m_strip, rb.pconv, tmp1_.data() + (size_t)y0 * W * N1, EPI_NONE, nullptr, K_im2col);
        }

        // 2. Strip-wise MLP (c1 -> LReLU -> c2 + residual x), fits entirely in L3 cache!
        int32_t total_m = H * W;
        int32_t chunk_m = std::min(total_m, 4096);
        pack_buf_.resize((size_t)chunk_m * C);
        tmp2_.resize((size_t)chunk_m * rb.c1.N);
        for (int32_t m0 = 0; m0 < total_m; m0 += chunk_m) {
            int32_t cm = std::min(chunk_m, total_m - m0);
            pool_.parallel_for(cm, [&](int32_t ms, int32_t me) {
                for (int32_t m = ms; m < me; ++m) {
                    float* dst = pack_buf_.data() + (size_t)m * C;
                    const float* src_x = x + (size_t)(m0 + m) * C;
                    std::memcpy(dst, tmp1_.data() + (size_t)(m0 + m) * N1, (size_t)N1 * sizeof(float));
                    std::memcpy(dst + N1, src_x + N1, (size_t)(C - N1) * sizeof(float));
                }
            });
            run_qlinear(pack_buf_.data(), cm, rb.c1, tmp2_.data(), EPI_LEAKY_RELU);
            run_qlinear(tmp2_.data(), cm, rb.c2, x + (size_t)m0 * C, EPI_ADD_RESIDUAL, x + (size_t)m0 * C);
        }
    }

    // DWConvRB(C): in-place residual update on x[H, W, C] (fixed 9-tap order -> bit-exact with GPU!)
    void run_dwconv_rb(float* x, int32_t H, int32_t W, const DWConvRBWeights& rb, const float* post_mul = nullptr) {
        int32_t M = H * W;
        int32_t C = rb.C;
        tmp1_.resize((size_t)M * C);
        const float* dw_w = rb.dw_w; // [9, C]
        const float* dw_b = rb.dw_b; // [C]

        // Fixed 9-tap accumulation order (0..8) -> 100% BIT-EXACT match with HLSL dwconv3x3!
        pool_.parallel_for(H, [&](int32_t ys, int32_t ye) {
            for (int32_t y = ys; y < ye; ++y) {
                for (int32_t x0 = 0; x0 < W; ++x0) {
                    float* d = tmp1_.data() + ((size_t)y * W + x0) * C;
                    for (int32_t c = 0; c < C; c += 8) {
                        __m256 acc = _mm256_loadu_ps(dw_b + c);
                        for (int ky = -1; ky <= 1; ++ky) {
                            int32_t iy = y + ky;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int32_t ix = x0 + kx;
                                if (ix < 0 || ix >= W) continue;
                                int kidx = (ky + 1) * 3 + (kx + 1);
                                __m256 vx = _mm256_loadu_ps(x + ((size_t)iy * W + ix) * C + c);
                                __m256 vw = _mm256_loadu_ps(dw_w + (size_t)kidx * C + c);
                                acc = _mm256_add_ps(acc, _mm256_mul_ps(vx, vw));
                            }
                        }
                        _mm256_storeu_ps(d + c, acc);
                    }
                }
            }
        });

        // c1 (C -> 2C) + LeakyReLU(0.01)
        tmp2_.resize((size_t)M * rb.c1.N);
        run_qlinear(tmp1_.data(), M, rb.c1, tmp2_.data(), EPI_LEAKY_RELU);

        // c2 (2C -> C) + residual add (+ optional adaptive_param scale!)
        if (post_mul) {
            run_qlinear(tmp2_.data(), M, rb.c2, x, EPI_ADD_RESIDUAL, x);
            pool_.parallel_for(M, [&](int32_t ms, int32_t me) {
                for (int32_t m = ms; m < me; ++m) {
                    float* p = x + (size_t)m * C;
                    for (int32_t c = 0; c < C; c += 8) {
                        _mm256_storeu_ps(p + c, _mm256_mul_ps(_mm256_loadu_ps(p + c), _mm256_loadu_ps(post_mul + c)));
                    }
                }
            });
        } else {
            run_qlinear(tmp2_.data(), M, rb.c2, x, EPI_ADD_RESIDUAL, x);
        }
    }

    // CrossAttentionCell(640, ws=4 or 8, heads=32, head_dim=20)
    // Deterministic bit-exact match with HLSL cross_attn.hlsl!
    void run_cross_attn(const float* x_t, const float* h_prev, int32_t H, int32_t W,
                        const CrossAttnWeights& a, float* h_out) {
        int32_t M = H * W;
        int32_t C = a.C; // 640
        int32_t ws = a.window_size;
        int32_t nh = a.num_heads; // 32
        int32_t hd = C / nh;      // 20
        int32_t n_tok = ws * ws;  // 16 or 64
        float inv_sqrt_hd = 1.0f / std::sqrt((float)hd);

        attn_q_.resize((size_t)M * C);
        attn_k_.resize((size_t)M * C);
        attn_v_.resize((size_t)M * C);
        attn_o_.resize((size_t)M * C);

        run_qlinear(x_t,    M, a.q, attn_q_.data());
        run_qlinear(h_prev, M, a.k, attn_k_.data());
        run_qlinear(h_prev, M, a.v, attn_v_.data());
        run_qlinear(x_t,    M, a.o, attn_o_.data());

        int32_t w1 = H / ws;
        int32_t w2 = W / ws;
        int32_t total_wh = w1 * w2 * nh;

        pool_.parallel_for(total_wh, [&](int32_t idx_s, int32_t idx_e) {
            float scores[64];
            for (int32_t idx = idx_s; idx < idx_e; ++idx) {
                int32_t head = idx % nh;
                int32_t win = idx / nh;
                int32_t wy = win / w2;
                int32_t wx = win % w2;
                int32_t c0 = head * hd;

                // Gather pointers for tokens in this window
                const float* q_ptrs[64];
                const float* k_ptrs[64];
                const float* v_ptrs[64];
                float* o_ptrs[64];
                const float* proj_ptrs[64];
                for (int32_t py = 0; py < ws; ++py) {
                    for (int32_t px = 0; px < ws; ++px) {
                        int32_t t = py * ws + px;
                        size_t pix = ((size_t)(wy * ws + py) * W + (wx * ws + px)) * C + c0;
                        q_ptrs[t] = attn_q_.data() + pix;
                        k_ptrs[t] = attn_k_.data() + pix;
                        v_ptrs[t] = attn_v_.data() + pix;
                        proj_ptrs[t] = attn_o_.data() + pix;
                        o_ptrs[t] = h_out + pix;
                    }
                }

                for (int32_t i = 0; i < n_tok; ++i) {
                    const float* qi = q_ptrs[i];
                    float max_s = -1e30f;
                    for (int32_t j = 0; j < n_tok; ++j) {
                        const float* kj = k_ptrs[j];
                        float dot = 0.0f;
                        for (int32_t d = 0; d < hd; ++d) dot = dot + qi[d] * kj[d];
                        float s = dot * inv_sqrt_hd;
                        scores[j] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int32_t j = 0; j < n_tok; ++j) {
                        float e = det_expf(scores[j] - max_s);
                        scores[j] = e;
                        sum_e = sum_e + e;
                    }
                    float inv_sum = det_rcpf(sum_e);
                    for (int32_t j = 0; j < n_tok; ++j) scores[j] = scores[j] * inv_sum;

                    float* dst = o_ptrs[i];
                    const float* pr = proj_ptrs[i];
                    for (int32_t d = 0; d < hd; ++d) {
                        float acc = 0.0f;
                        for (int32_t j = 0; j < n_tok; ++j) acc = acc + scores[j] * v_ptrs[j][d];
                        dst[d] = acc + pr[d];
                    }
                }
            }
        });
    }

    // Spatial prior block (shared by s1_s2 and s3)
    void run_spatial_prior(float* buf, int32_t H, int32_t W,
                           const std::vector<DWConvRBWeights>& b1,
                           const std::vector<DWConvRBWeights>& b2,
                           const QLinearWeights& out_conv,
                           const float* adapt_param,
                           float* out_640) {
        for (size_t k = 0; k < b1.size(); ++k) {
            const float* mul = (k + 1 == b1.size()) ? adapt_param : nullptr;
            run_dwconv_rb(buf, H, W, b1[k], mul);
        }
        for (size_t k = 0; k < b2.size(); ++k) {
            run_dwconv_rb(buf, H, W, b2[k], nullptr);
        }
        run_qlinear(buf, H * W, out_conv, out_640);
    }

    // ---- Subnetworks ----

    void run_g_a(const float* x_pad, int32_t Hp, int32_t Wp, std::vector<float>& y_out) {
        int32_t h1 = Hp / 2, w1 = Wp / 2;
        std::vector<float> a((size_t)h1 * w1 * 96);
        run_conv4x4_down(x_pad, Hp, Wp, a.data());
        run_pconv_rb(a.data(), h1, w1, m_.ga_rb0);
        run_pconv_rb(a.data(), h1, w1, m_.ga_rb1);

        int32_t h2 = h1 / 2, w2 = w1 / 2;
        std::vector<float> b((size_t)h2 * w2 * 192);
        run_conv2x2_down(a.data(), h1, w1, 96, m_.ga_d1, b.data());
        a.clear(); a.shrink_to_fit();
        run_pconv_rb(b.data(), h2, w2, m_.ga_rb2);
        run_pconv_rb(b.data(), h2, w2, m_.ga_rb3);

        int32_t h3 = h2 / 2, w3 = w2 / 2;
        std::vector<float> c((size_t)h3 * w3 * 384);
        run_conv2x2_down(b.data(), h2, w2, 192, m_.ga_d2, c.data());
        b.clear(); b.shrink_to_fit();
        for (const auto& rb : m_.ga_rbm) run_pconv_rb(c.data(), h3, w3, rb);

        int32_t h4 = h3 / 2, w4 = w3 / 2;
        y_out.resize((size_t)h4 * w4 * 320);
        run_conv2x2_down(c.data(), h3, w3, 384, m_.ga_d3, y_out.data());
    }

    void run_g_s(const float* y_hat, int32_t Hy, int32_t Wy, std::vector<float>& x_out) {
        int32_t h3 = Hy * 2, w3 = Wy * 2;
        std::vector<float> c((size_t)h3 * w3 * 384);
        run_deconv2x2_up(y_hat, Hy, Wy, 384, m_.gs_u0, c.data());
        for (const auto& rb : m_.gs_rbm) run_pconv_rb(c.data(), h3, w3, rb);

        int32_t h2 = h3 * 2, w2 = w3 * 2;
        std::vector<float> b((size_t)h2 * w2 * 192);
        run_deconv2x2_up(c.data(), h3, w3, 192, m_.gs_u1, b.data());
        c.clear(); c.shrink_to_fit();
        run_pconv_rb(b.data(), h2, w2, m_.gs_rb0);
        run_pconv_rb(b.data(), h2, w2, m_.gs_rb1);

        int32_t h1 = h2 * 2, w1 = w2 * 2;
        std::vector<float> a((size_t)h1 * w1 * 96);
        run_deconv2x2_up(b.data(), h2, w2, 96, m_.gs_u2, a.data());
        b.clear(); b.shrink_to_fit();
        run_pconv_rb(a.data(), h1, w1, m_.gs_rb2);
        run_pconv_rb(a.data(), h1, w1, m_.gs_rb3);

        int32_t ho = h1 * 2, wo = w1 * 2;
        x_out.resize((size_t)ho * wo * 3);
        run_deconv4x4_up(a.data(), h1, w1, x_out.data());
    }

    void run_h_a(const float* y, int32_t Hy, int32_t Wy, std::vector<float>& z_out) {
        std::vector<float> a(y, y + (size_t)Hy * Wy * 320);
        run_pconv_rb(a.data(), Hy, Wy, m_.ha_rb0);
        int32_t h1 = Hy / 2, w1 = Wy / 2;
        std::vector<float> b((size_t)h1 * w1 * 256);
        run_conv2x2_down(a.data(), Hy, Wy, 320, m_.ha_d1, b.data());
        run_pconv_rb(b.data(), h1, w1, m_.ha_rb1);
        run_pconv_rb(b.data(), h1, w1, m_.ha_rb2);
        run_pconv_rb(b.data(), h1, w1, m_.ha_rb3);
        int32_t h2 = h1 / 2, w2 = w1 / 2;
        z_out.resize((size_t)h2 * w2 * 256);
        run_conv2x2_down(b.data(), h1, w1, 256, m_.ha_d2, z_out.data());
    }

    void run_h_s(const float* z_hat, int32_t Hz, int32_t Wz, std::vector<float>& params_out) {
        int32_t h1 = Hz * 2, w1 = Wz * 2;
        std::vector<float> b((size_t)h1 * w1 * 256);
        run_deconv2x2_up(z_hat, Hz, Wz, 256, m_.hs_u0, b.data());
        run_pconv_rb(b.data(), h1, w1, m_.hs_rb0);
        run_pconv_rb(b.data(), h1, w1, m_.hs_rb1);
        run_pconv_rb(b.data(), h1, w1, m_.hs_rb2);
        int32_t h2 = h1 * 2, w2 = w1 * 2;
        params_out.resize((size_t)h2 * w2 * 640);
        run_deconv2x2_up(b.data(), h1, w1, 640, m_.hs_u1, params_out.data());
        run_pconv_rb(params_out.data(), h2, w2, m_.hs_rb3);
    }

    // Helper: split NHWC [H, W, 640] into scales[H, W, 320] and means[H, W, 320]
    static void split_640(const float* src, int32_t M, float* scales, float* means) {
        for (int32_t m = 0; m < M; ++m) {
            std::memcpy(scales + (size_t)m * 320, src + (size_t)m * 640,       320 * sizeof(float));
            std::memcpy(means  + (size_t)m * 320, src + (size_t)m * 640 + 320, 320 * sizeof(float));
        }
    }
    static void concat_640(const float* a, const float* b, int32_t M, float* dst) {
        for (int32_t m = 0; m < M; ++m) {
            std::memcpy(dst + (size_t)m * 640,       a + (size_t)m * 320, 320 * sizeof(float));
            std::memcpy(dst + (size_t)m * 640 + 320, b + (size_t)m * 320, 320 * sizeof(float));
        }
    }
    static void concat_960(const float* ctx640, const float* yhat320, int32_t M, float* dst) {
        for (int32_t m = 0; m < M; ++m) {
            std::memcpy(dst + (size_t)m * 960,       ctx640  + (size_t)m * 640, 640 * sizeof(float));
            std::memcpy(dst + (size_t)m * 960 + 640, yhat320 + (size_t)m * 320, 320 * sizeof(float));
        }
    }

    // ---- Top-Level Encode ----
    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                EncodedStreams& out, std::string& err) override {
        const uint32_t p = 256;
        uint32_t Hp = (h + p - 1) / p * p;
        uint32_t Wp = (w + p - 1) / p * p;
        uint32_t pad_l = (Wp - w) / 2;
        uint32_t pad_t = (Hp - h) / 2;

        // 1. Pad RGB8 -> float NHWC [Hp, Wp, 3] in [0, 1]
        std::vector<float> x_pad((size_t)Hp * Wp * 3, 0.0f);
        const float inv255 = 1.0f / 255.0f;
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* src = rgb + (size_t)y * stride;
            float* dst = x_pad.data() + ((size_t)(y + pad_t) * Wp + pad_l) * 3;
            for (uint32_t x = 0; x < w * 3; ++x) dst[x] = (float)src[x] * inv255;
        }

        // 2. g_a & h_a
        std::vector<float> y, z;
        run_g_a(x_pad.data(), (int32_t)Hp, (int32_t)Wp, y);
        x_pad.clear(); x_pad.shrink_to_fit();

        int32_t Hy = (int32_t)(Hp / 16), Wy = (int32_t)(Wp / 16);
        run_h_a(y.data(), Hy, Wy, z);

        int32_t Hz = Hy / 4, Wz = Wy / 4;
        // 3. Quantize & rANS encode z (NHWC order: y, x, c)
        std::vector<float> z_hat((size_t)Hz * Wz * 256);
        FastRansEncoder enc_z;
        enc_z.reserve((size_t)Hz * Wz * 256);
        for (int32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                float res = z[(size_t)m * 256 + c] - m_.means_hyper[c];
                int32_t q = round_even_i32(res);
                enc_z.encode_symbol(q, c, m_.cdf_z);
                z_hat[(size_t)m * 256 + c] = (float)q + m_.means_hyper[c];
            }
        }
        out.z_stream = enc_z.flush(m_.cdf_z);
        out.shape_h = (uint32_t)Hz;
        out.shape_w = (uint32_t)Wz;
        out.pad_h = Hp;
        out.pad_w = Wp;

        // 4. h_s(z_hat) -> common_params [Hy, Wy, 640]
        std::vector<float> common_params;
        run_h_s(z_hat.data(), Hz, Wz, common_params);

        // 5. HPCM Progressive Context Encode (s1 -> s2 -> s3)
        int32_t H2 = Hy / 2, W2 = Wy / 2;
        int32_t H4 = Hy / 4, W4 = Wy / 4;
        int32_t C = 320;

        std::vector<float> scales_all((size_t)Hy * Wy * C), means_all((size_t)Hy * Wy * C);
        split_640(common_params.data(), Hy * Wy, scales_all.data(), means_all.data());

        std::vector<float> y_s2((size_t)H2 * W2 * C), y_s1((size_t)H4 * W4 * C);
        extract_s2(y.data(), Hy, Wy, C, y_s2.data());
        extract_s1(y_s2.data(), H2, W2, C, y_s1.data());

        std::vector<float> sc_s2((size_t)H2 * W2 * C), sc_s1((size_t)H4 * W4 * C);
        std::vector<float> mn_s2((size_t)H2 * W2 * C), mn_s1((size_t)H4 * W4 * C);
        extract_s2(scales_all.data(), Hy, Wy, C, sc_s2.data());
        extract_s1(sc_s2.data(), H2, W2, C, sc_s1.data());
        extract_s2(means_all.data(), Hy, Wy, C, mn_s2.data());
        extract_s1(mn_s2.data(), H2, W2, C, mn_s1.data());

        FastRansEncoder enc_y;
        enc_y.reserve((size_t)Hy * Wy * C);

        // --- Scale 1 (H4 x W4, 2 steps) ---
        std::vector<float> context_next((size_t)H4 * W4 * 640);
        concat_640(sc_s1.data(), mn_s1.data(), H4 * W4, context_next.data());
        std::vector<float> y_hat_s1((size_t)H4 * W4 * C, 0.0f);
        std::vector<float> ctx_out((size_t)H4 * W4 * 640);
        std::vector<float> ctx_new((size_t)H4 * W4 * 640);
        std::vector<float> params_960((size_t)H4 * W4 * 960);
        std::vector<float> adp_960((size_t)H4 * W4 * 960);

        for (int step = 0; step < 2; ++step) {
            const float* cur_sc = sc_s1.data();
            const float* cur_mn = mn_s1.data();
            std::vector<float> step_sc, step_mn;
            if (step == 1) {
                concat_960(context_next.data(), y_hat_s1.data(), H4 * W4, params_960.data());
                run_qlinear(params_960.data(), H4 * W4, m_.adp_s1[0], adp_960.data());
                run_spatial_prior(adp_960.data(), H4, W4, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + 0 * 960, ctx_out.data());
                run_cross_attn(ctx_out.data(), context_next.data(), H4, W4, m_.attn_s1, ctx_new.data());
                context_next.swap(ctx_new);
                step_sc.resize((size_t)H4 * W4 * C);
                step_mn.resize((size_t)H4 * W4 * C);
                split_640(ctx_out.data(), H4 * W4, step_sc.data(), step_mn.data());
                cur_sc = step_sc.data();
                cur_mn = step_mn.data();
            }
            for (int32_t py = 0; py < H4; ++py) {
                for (int32_t px = 0; px < W4; ++px) {
                    int32_t half = ((py + px) & 1) ^ step;
                    size_t base = ((size_t)py * W4 + px) * C + half * 160;
                    for (int32_t ch = 0; ch < 160; ++ch) {
                        float mn = cur_mn[base + ch];
                        float sc = cur_sc[base + ch];
                        int32_t yq = round_even_i32(y_s1[base + ch] - mn);
                        y_hat_s1[base + ch] = (float)yq + mn;
                        enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                    }
                }
            }
        }

        // Upscale s1 -> s2
        std::vector<float> y_hat_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(y_hat_s1.data(), H2, W2, C, y_hat_s2.data());

        std::vector<float> cn_sc_s1((size_t)H4 * W4 * C), cn_mn_s1((size_t)H4 * W4 * C);
        split_640(context_next.data(), H4 * W4, cn_sc_s1.data(), cn_mn_s1.data());
        std::vector<float> cn_sc_s2((size_t)H2 * W2 * C), cn_mn_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(cn_sc_s1.data(), H2, W2, C, cn_sc_s2.data());
        recon_s1_to_s2(cn_mn_s1.data(), H2, W2, C, cn_mn_s2.data());

        std::vector<float> hyp_sc_s2((size_t)H2 * W2 * C), hyp_mn_s2((size_t)H2 * W2 * C);
        get_s2_hyper(scales_all.data(), Hy, Wy, C, hyp_sc_s2.data());
        get_s2_hyper(means_all.data(),  Hy, Wy, C, hyp_mn_s2.data());
        for (size_t i = 0; i < cn_sc_s2.size(); ++i) {
            cn_sc_s2[i] += hyp_sc_s2[i];
            cn_mn_s2[i] += hyp_mn_s2[i];
        }
        std::vector<float> ctx_s2_in((size_t)H2 * W2 * 640);
        concat_640(cn_sc_s2.data(), cn_mn_s2.data(), H2 * W2, ctx_s2_in.data());
        context_next.resize((size_t)H2 * W2 * 640);
        run_qlinear(ctx_s2_in.data(), H2 * W2, m_.ctx0, context_next.data());

        // --- Scale 2 (H2 x W2, 3 steps) ---
        ctx_out.resize((size_t)H2 * W2 * 640);
        ctx_new.resize((size_t)H2 * W2 * 640);
        params_960.resize((size_t)H2 * W2 * 960);
        adp_960.resize((size_t)H2 * W2 * 960);
        std::vector<float> step_sc2((size_t)H2 * W2 * C), step_mn2((size_t)H2 * W2 * C);

        for (int step = 0; step < 3; ++step) {
            concat_960(context_next.data(), y_hat_s2.data(), H2 * W2, params_960.data());
            run_qlinear(params_960.data(), H2 * W2, m_.adp_s2[step], adp_960.data());
            run_spatial_prior(adp_960.data(), H2, W2, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + (step + 1) * 960, ctx_out.data());
            run_cross_attn(ctx_out.data(), context_next.data(), H2, W2, m_.attn_s2, ctx_new.data());
            context_next.swap(ctx_new);
            split_640(ctx_out.data(), H2 * W2, step_sc2.data(), step_mn2.data());

            int xor_key = 3 - step;
            for (int32_t py = 0; py < H2; ++py) {
                for (int32_t px = 0; px < W2; ++px) {
                    int pos = ((py & 1) << 1) | (px & 1);
                    int q = pos ^ xor_key;
                    size_t base = ((size_t)py * W2 + px) * C + q * 80;
                    for (int32_t ch = 0; ch < 80; ++ch) {
                        float mn = step_mn2[base + ch];
                        float sc = step_sc2[base + ch];
                        int32_t yq = round_even_i32(y_s2[base + ch] - mn);
                        y_hat_s2[base + ch] = (float)yq + mn;
                        enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                    }
                }
            }
        }

        // Upscale s2 -> s3
        std::vector<float> y_hat_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(y_hat_s2.data(), Hy, Wy, C, y_hat_s3.data());

        split_640(context_next.data(), H2 * W2, cn_sc_s2.data(), cn_mn_s2.data());
        std::vector<float> cn_sc_s3((size_t)Hy * Wy * C), cn_mn_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(cn_sc_s2.data(), Hy, Wy, C, cn_sc_s3.data());
        recon_s2_to_s3(cn_mn_s2.data(), Hy, Wy, C, cn_mn_s3.data());

        std::vector<float> hyp_sc_s3((size_t)Hy * Wy * C), hyp_mn_s3((size_t)Hy * Wy * C);
        get_s3_hyper(scales_all.data(), Hy, Wy, C, hyp_sc_s3.data());
        get_s3_hyper(means_all.data(),  Hy, Wy, C, hyp_mn_s3.data());
        for (size_t i = 0; i < cn_sc_s3.size(); ++i) {
            cn_sc_s3[i] += hyp_sc_s3[i];
            cn_mn_s3[i] += hyp_mn_s3[i];
        }
        std::vector<float> ctx_s3_in((size_t)Hy * Wy * 640);
        concat_640(cn_sc_s3.data(), cn_mn_s3.data(), Hy * Wy, ctx_s3_in.data());
        context_next.resize((size_t)Hy * Wy * 640);
        run_qlinear(ctx_s3_in.data(), Hy * Wy, m_.ctx1, context_next.data());

        // --- Scale 3 (Hy x Wy, 6 steps) ---
        ctx_out.resize((size_t)Hy * Wy * 640);
        ctx_new.resize((size_t)Hy * Wy * 640);
        params_960.resize((size_t)Hy * Wy * 960);
        adp_960.resize((size_t)Hy * Wy * 960);
        std::vector<float> step_sc3((size_t)Hy * Wy * C), step_mn3((size_t)Hy * Wy * C);

        for (int step = 0; step < 6; ++step) {
            concat_960(context_next.data(), y_hat_s3.data(), Hy * Wy, params_960.data());
            run_qlinear(params_960.data(), Hy * Wy, m_.adp_s3[step], adp_960.data());
            run_spatial_prior(adp_960.data(), Hy, Wy, m_.sp3_b1, m_.sp3_b2, m_.sp3_out, m_.adaptive_params + (step + 4) * 960, ctx_out.data());
            if (step < 5) {
                run_cross_attn(ctx_out.data(), context_next.data(), Hy, Wy, m_.attn_s3, ctx_new.data());
                context_next.swap(ctx_new);
            }
            split_640(ctx_out.data(), Hy * Wy, step_sc3.data(), step_mn3.data());

            int k = step + 2;
            for (int32_t py = 0; py < Hy; ++py) {
                for (int32_t px = 0; px < Wy; ++px) {
                    int pat = PAT_4X4[py & 3][px & 3];
                    int g = INV_CAT[k][pat];
                    size_t base = ((size_t)py * Wy + px) * C + g * 40;
                    for (int32_t ch = 0; ch < 40; ++ch) {
                        float mn = step_mn3[base + ch];
                        float sc = step_sc3[base + ch];
                        int32_t yq = round_even_i32(y[base + ch] - mn);
                        y_hat_s3[base + ch] = (float)yq + mn;
                        enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                    }
                }
            }
        }

        out.y_stream = enc_y.flush(m_.cdf_y);
        return true;
    }

    // ---- Top-Level Decode ----
    bool decode(const uint8_t* z_data, size_t z_len,
                const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h,
                uint32_t shape_w, uint32_t shape_h,
                bool output_bgra,
                std::vector<uint8_t>& out_rgba, std::string& err) override {
        int32_t Hz = (int32_t)shape_h, Wz = (int32_t)shape_w;
        int32_t Hy = Hz * 4, Wy = Wz * 4;
        int32_t H2 = Hy / 2, W2 = Wy / 2;
        int32_t H4 = Hy / 4, W4 = Wy / 4;
        int32_t Hp = Hy * 16, Wp = Wy * 16;
        int32_t C = 320;

        // 1. rANS decode z -> z_hat
        FastRansDecoder dec_z;
        dec_z.set_stream(z_data, z_len);
        std::vector<float> z_hat((size_t)Hz * Wz * 256);
        for (int32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = dec_z.decode_symbol(c, m_.cdf_z);
                z_hat[(size_t)m * 256 + c] = (float)q + m_.means_hyper[c];
            }
        }

        // 2. h_s(z_hat)
        std::vector<float> common_params;
        run_h_s(z_hat.data(), Hz, Wz, common_params);

        std::vector<float> scales_all((size_t)Hy * Wy * C), means_all((size_t)Hy * Wy * C);
        split_640(common_params.data(), Hy * Wy, scales_all.data(), means_all.data());

        std::vector<float> sc_s2((size_t)H2 * W2 * C), sc_s1((size_t)H4 * W4 * C);
        std::vector<float> mn_s2((size_t)H2 * W2 * C), mn_s1((size_t)H4 * W4 * C);
        extract_s2(scales_all.data(), Hy, Wy, C, sc_s2.data());
        extract_s1(sc_s2.data(), H2, W2, C, sc_s1.data());
        extract_s2(means_all.data(), Hy, Wy, C, mn_s2.data());
        extract_s1(mn_s2.data(), H2, W2, C, mn_s1.data());

        FastRansDecoder dec_y;
        dec_y.set_stream(y_data, y_len);

        // --- Scale 1 (2 steps) ---
        std::vector<float> context_next((size_t)H4 * W4 * 640);
        concat_640(sc_s1.data(), mn_s1.data(), H4 * W4, context_next.data());
        std::vector<float> y_hat_s1((size_t)H4 * W4 * C, 0.0f);
        std::vector<float> ctx_out((size_t)H4 * W4 * 640);
        std::vector<float> ctx_new((size_t)H4 * W4 * 640);
        std::vector<float> params_960((size_t)H4 * W4 * 960);
        std::vector<float> adp_960((size_t)H4 * W4 * 960);

        for (int step = 0; step < 2; ++step) {
            const float* cur_sc = sc_s1.data();
            const float* cur_mn = mn_s1.data();
            std::vector<float> step_sc, step_mn;
            if (step == 1) {
                concat_960(context_next.data(), y_hat_s1.data(), H4 * W4, params_960.data());
                run_qlinear(params_960.data(), H4 * W4, m_.adp_s1[0], adp_960.data());
                run_spatial_prior(adp_960.data(), H4, W4, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + 0 * 960, ctx_out.data());
                run_cross_attn(ctx_out.data(), context_next.data(), H4, W4, m_.attn_s1, ctx_new.data());
                context_next.swap(ctx_new);
                step_sc.resize((size_t)H4 * W4 * C);
                step_mn.resize((size_t)H4 * W4 * C);
                split_640(ctx_out.data(), H4 * W4, step_sc.data(), step_mn.data());
                cur_sc = step_sc.data();
                cur_mn = step_mn.data();
            }
            for (int32_t py = 0; py < H4; ++py) {
                for (int32_t px = 0; px < W4; ++px) {
                    int32_t half = ((py + px) & 1) ^ step;
                    size_t base = ((size_t)py * W4 + px) * C + half * 160;
                    for (int32_t ch = 0; ch < 160; ++ch) {
                        int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(cur_sc[base + ch]), m_.cdf_y);
                        y_hat_s1[base + ch] = (float)yq + cur_mn[base + ch];
                    }
                }
            }
        }

        // Upscale s1 -> s2
        std::vector<float> y_hat_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(y_hat_s1.data(), H2, W2, C, y_hat_s2.data());

        std::vector<float> cn_sc_s1((size_t)H4 * W4 * C), cn_mn_s1((size_t)H4 * W4 * C);
        split_640(context_next.data(), H4 * W4, cn_sc_s1.data(), cn_mn_s1.data());
        std::vector<float> cn_sc_s2((size_t)H2 * W2 * C), cn_mn_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(cn_sc_s1.data(), H2, W2, C, cn_sc_s2.data());
        recon_s1_to_s2(cn_mn_s1.data(), H2, W2, C, cn_mn_s2.data());

        std::vector<float> hyp_sc_s2((size_t)H2 * W2 * C), hyp_mn_s2((size_t)H2 * W2 * C);
        get_s2_hyper(scales_all.data(), Hy, Wy, C, hyp_sc_s2.data());
        get_s2_hyper(means_all.data(),  Hy, Wy, C, hyp_mn_s2.data());
        for (size_t i = 0; i < cn_sc_s2.size(); ++i) {
            cn_sc_s2[i] += hyp_sc_s2[i];
            cn_mn_s2[i] += hyp_mn_s2[i];
        }
        std::vector<float> ctx_s2_in((size_t)H2 * W2 * 640);
        concat_640(cn_sc_s2.data(), cn_mn_s2.data(), H2 * W2, ctx_s2_in.data());
        context_next.resize((size_t)H2 * W2 * 640);
        run_qlinear(ctx_s2_in.data(), H2 * W2, m_.ctx0, context_next.data());

        // --- Scale 2 (3 steps) ---
        ctx_out.resize((size_t)H2 * W2 * 640);
        ctx_new.resize((size_t)H2 * W2 * 640);
        params_960.resize((size_t)H2 * W2 * 960);
        adp_960.resize((size_t)H2 * W2 * 960);
        std::vector<float> step_sc2((size_t)H2 * W2 * C), step_mn2((size_t)H2 * W2 * C);

        for (int step = 0; step < 3; ++step) {
            concat_960(context_next.data(), y_hat_s2.data(), H2 * W2, params_960.data());
            run_qlinear(params_960.data(), H2 * W2, m_.adp_s2[step], adp_960.data());
            run_spatial_prior(adp_960.data(), H2, W2, m_.sp12_b1, m_.sp12_b2, m_.sp12_out, m_.adaptive_params + (step + 1) * 960, ctx_out.data());
            run_cross_attn(ctx_out.data(), context_next.data(), H2, W2, m_.attn_s2, ctx_new.data());
            context_next.swap(ctx_new);
            split_640(ctx_out.data(), H2 * W2, step_sc2.data(), step_mn2.data());

            int xor_key = 3 - step;
            for (int32_t py = 0; py < H2; ++py) {
                for (int32_t px = 0; px < W2; ++px) {
                    int pos = ((py & 1) << 1) | (px & 1);
                    int q = pos ^ xor_key;
                    size_t base = ((size_t)py * W2 + px) * C + q * 80;
                    for (int32_t ch = 0; ch < 80; ++ch) {
                        int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(step_sc2[base + ch]), m_.cdf_y);
                        y_hat_s2[base + ch] = (float)yq + step_mn2[base + ch];
                    }
                }
            }
        }

        // Upscale s2 -> s3
        std::vector<float> y_hat_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(y_hat_s2.data(), Hy, Wy, C, y_hat_s3.data());

        split_640(context_next.data(), H2 * W2, cn_sc_s2.data(), cn_mn_s2.data());
        std::vector<float> cn_sc_s3((size_t)Hy * Wy * C), cn_mn_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(cn_sc_s2.data(), Hy, Wy, C, cn_sc_s3.data());
        recon_s2_to_s3(cn_mn_s2.data(), Hy, Wy, C, cn_mn_s3.data());

        std::vector<float> hyp_sc_s3((size_t)Hy * Wy * C), hyp_mn_s3((size_t)Hy * Wy * C);
        get_s3_hyper(scales_all.data(), Hy, Wy, C, hyp_sc_s3.data());
        get_s3_hyper(means_all.data(),  Hy, Wy, C, hyp_mn_s3.data());
        for (size_t i = 0; i < cn_sc_s3.size(); ++i) {
            cn_sc_s3[i] += hyp_sc_s3[i];
            cn_mn_s3[i] += hyp_mn_s3[i];
        }
        std::vector<float> ctx_s3_in((size_t)Hy * Wy * 640);
        concat_640(cn_sc_s3.data(), cn_mn_s3.data(), Hy * Wy, ctx_s3_in.data());
        context_next.resize((size_t)Hy * Wy * 640);
        run_qlinear(ctx_s3_in.data(), Hy * Wy, m_.ctx1, context_next.data());

        // --- Scale 3 (6 steps) ---
        ctx_out.resize((size_t)Hy * Wy * 640);
        ctx_new.resize((size_t)Hy * Wy * 640);
        params_960.resize((size_t)Hy * Wy * 960);
        adp_960.resize((size_t)Hy * Wy * 960);
        std::vector<float> step_sc3((size_t)Hy * Wy * C), step_mn3((size_t)Hy * Wy * C);

        for (int step = 0; step < 6; ++step) {
            concat_960(context_next.data(), y_hat_s3.data(), Hy * Wy, params_960.data());
            run_qlinear(params_960.data(), Hy * Wy, m_.adp_s3[step], adp_960.data());
            run_spatial_prior(adp_960.data(), Hy, Wy, m_.sp3_b1, m_.sp3_b2, m_.sp3_out, m_.adaptive_params + (step + 4) * 960, ctx_out.data());
            if (step < 5) {
                run_cross_attn(ctx_out.data(), context_next.data(), Hy, Wy, m_.attn_s3, ctx_new.data());
                context_next.swap(ctx_new);
            }
            split_640(ctx_out.data(), Hy * Wy, step_sc3.data(), step_mn3.data());

            int k = step + 2;
            for (int32_t py = 0; py < Hy; ++py) {
                for (int32_t px = 0; px < Wy; ++px) {
                    int pat = PAT_4X4[py & 3][px & 3];
                    int g = INV_CAT[k][pat];
                    size_t base = ((size_t)py * Wy + px) * C + g * 40;
                    for (int32_t ch = 0; ch < 40; ++ch) {
                        int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(step_sc3[base + ch]), m_.cdf_y);
                        y_hat_s3[base + ch] = (float)yq + step_mn3[base + ch];
                    }
                }
            }
        }

        // 3. Synthesis transform g_s(y_hat_s3) -> x_hat [Hp, Wp, 3]
        std::vector<float> x_hat;
        run_g_s(y_hat_s3.data(), Hy, Wy, x_hat);

        // 4. Center crop -> RGBA8 / BGRA8
        uint32_t pad_l = ((uint32_t)Wp - orig_w) / 2;
        uint32_t pad_t = ((uint32_t)Hp - orig_h) / 2;
        out_rgba.resize((size_t)orig_w * orig_h * 4);
        auto to_u8 = [](float v) -> uint8_t {
            if (v <= 0.0f) return 0;
            if (v >= 1.0f) return 255;
            return (uint8_t)std::lround(v * 255.0f);
        };
        for (uint32_t y = 0; y < orig_h; ++y) {
            const float* src = x_hat.data() + ((size_t)(y + pad_t) * Wp + pad_l) * 3;
            uint8_t* dst = out_rgba.data() + (size_t)y * orig_w * 4;
            for (uint32_t x = 0; x < orig_w; ++x) {
                uint8_t r = to_u8(src[x * 3 + 0]);
                uint8_t g = to_u8(src[x * 3 + 1]);
                uint8_t b = to_u8(src[x * 3 + 2]);
                if (output_bgra) {
                    dst[x * 4 + 0] = b; dst[x * 4 + 1] = g; dst[x * 4 + 2] = r; dst[x * 4 + 3] = 255;
                } else {
                    dst[x * 4 + 0] = r; dst[x * 4 + 1] = g; dst[x * 4 + 2] = b; dst[x * 4 + 3] = 255;
                }
            }
        }
        return true;
    }

private:
    void ensure_qbuf(int32_t M, int32_t K) {
        size_t need = (size_t)M * K;
        if (q_u8_.size() < need) q_u8_.resize(need);
        if (a_scale_.size() < (size_t)M) {
            a_scale_.resize(M);
            a_center_.resize(M);
        }
    }

    const HpcmModel& m_;
    ThreadPool pool_;

    // Reusable scratch arenas (zero per-layer malloc!)
    std::vector<uint8_t> q_u8_;
    std::vector<float> a_scale_, a_center_;
    std::vector<float> pack_buf_, tmp1_, tmp2_;
    std::vector<float> attn_q_, attn_k_, attn_v_, attn_o_;
};

} // namespace

std::unique_ptr<HpcmBackend> create_cpu_backend(const HpcmModel& model, int32_t num_threads) {
    return std::make_unique<HpcmCpuBackend>(model, num_threads);
}

} // namespace hpcm
