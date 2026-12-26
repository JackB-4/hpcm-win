#pragma once
// Fast 64-bit unbounded rANS encoder & decoder (100% compatible with ryg_rans / LIC-HPCM).
// Optimizations over upstream pybind11 implementation:
//   - Zero Python/NumPy overhead, direct flat pointers
//   - O(1) 256-bucket prefix LUT for CDF symbol lookup (replaces O(N) std::find_if!)
//   - Precomputed reciprocal multipliers (Rans64EncSymbol) eliminate 64-bit division during encoding!
//   - O(1) log-scale index lookup with exact boundary verification against scale_table

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace hpcm {

static constexpr uint32_t RANS_PRECISION = 16;
static constexpr uint64_t RANS64_L_VAL   = (1ull << 31);
static constexpr uint16_t BYPASS_BITS    = 4;
static constexpr uint16_t MAX_BYPASS_VAL = (1u << BYPASS_BITS) - 1;

static inline uint64_t rans64_mulhi(uint64_t a, uint64_t b) {
#if defined(_MSC_VER)
    return __umulh(a, b);
#else
    return (uint64_t)(((__uint128_t)a * b) >> 64);
#endif
}

struct RansEncSym {
    uint64_t rcp_freq;
    uint32_t freq;
    uint32_t bias;
    uint32_t cmpl_freq;
    uint32_t rcp_shift;
};

static inline void rans_enc_sym_init(RansEncSym* s, uint32_t start, uint32_t freq) {
    s->freq = freq;
    s->cmpl_freq = (1u << RANS_PRECISION) - freq;
    if (freq < 2) {
        s->rcp_freq = ~0ull;
        s->rcp_shift = 0;
        s->bias = start + (1u << RANS_PRECISION) - 1;
    } else {
        uint32_t shift = 0;
        while (freq > (1u << shift)) shift++;
        uint64_t x0 = freq - 1;
        uint64_t x1 = 1ull << (shift + 31);
        uint64_t t1 = x1 / freq;
        x0 += (x1 % freq) << 32;
        uint64_t t0 = x0 / freq;
        s->rcp_freq = t0 + (t1 << 32);
        s->rcp_shift = shift - 1;
        s->bias = start;
    }
}

// Precomputed fast CDF table (built once at model load time, ~200 KB total)
struct FastCdfTable {
    int32_t num_cdfs = 0;
    int32_t stride = 0;
    std::vector<int32_t> cdfs;        // [num_cdfs * stride]
    std::vector<int32_t> lengths;     // [num_cdfs]
    std::vector<int32_t> offsets;     // [num_cdfs]
    std::vector<RansEncSym> enc_syms; // [num_cdfs * stride]
    // 256-bucket decode acceleration table per CDF:
    // bucket b = cum_freq >> 8 covers [b*256, b*256+255].
    // lut_lo[cdf_idx * 256 + b] = smallest s such that cdf[s+1] > b*256
    std::vector<uint16_t> lut_lo;     // [num_cdfs * 256]

    void init(int32_t n_cdfs, int32_t max_len,
              const int32_t* raw_cdfs, const int32_t* raw_lens, const int32_t* raw_offs) {
        num_cdfs = n_cdfs;
        stride = max_len;
        cdfs.assign(raw_cdfs, raw_cdfs + (size_t)n_cdfs * max_len);
        lengths.assign(raw_lens, raw_lens + n_cdfs);
        offsets.assign(raw_offs, raw_offs + n_cdfs);
        enc_syms.resize((size_t)n_cdfs * max_len);
        lut_lo.resize((size_t)n_cdfs * 256);

        for (int32_t i = 0; i < n_cdfs; ++i) {
            const int32_t* cdf = &cdfs[(size_t)i * stride];
            int32_t len = lengths[i];
            int32_t n_syms = len - 1;
            RansEncSym* es = &enc_syms[(size_t)i * stride];
            for (int32_t s = 0; s < n_syms; ++s) {
                uint32_t start = (uint32_t)cdf[s];
                uint32_t freq  = (uint32_t)(cdf[s + 1] - cdf[s]);
                rans_enc_sym_init(&es[s], start, freq ? freq : 1);
            }
            uint16_t* lut = &lut_lo[(size_t)i * 256];
            int32_t s = 0;
            for (int32_t b = 0; b < 256; ++b) {
                int32_t target = b << 8;
                while (s + 1 < n_syms && cdf[s + 1] <= target) ++s;
                lut[b] = (uint16_t)s;
            }
        }
    }
};

// Fast O(1) log-spaced scale_table lookup (exact match with (scales > scale_table[:-1]).sum())
struct FastScaleLookup {
    float table[60];
    float log_min;
    float inv_step;
    int32_t levels;

    void init(const float* scale_table, int32_t n = 60) {
        levels = n;
        for (int i = 0; i < n; ++i) table[i] = scale_table[i];
        log_min = std::log(table[0]);
        float log_max = std::log(table[n - 1]);
        inv_step = float(n - 1) / (log_max - log_min);
    }

    inline int32_t lookup(float s) const {
        if (s <= table[0]) return 0;
        if (s > table[levels - 2]) return levels - 1;
        // Estimate via log, then exact check (at most 1-2 comparisons!)
        int32_t idx = (int32_t)((std::log(s) - log_min) * inv_step);
        if (idx < 0) idx = 0;
        if (idx > levels - 1) idx = levels - 1;
        while (idx > 0 && !(s > table[idx - 1])) --idx;
        while (idx < levels - 1 && (s > table[idx])) ++idx;
        return idx;
    }
};

struct BufferedSym {
    uint32_t cdf_and_sym; // if bypass=0: (cdf_idx << 16) | sym; if bypass=1: (1u<<31) | val
};

class FastRansEncoder {
public:
    void reserve(size_t n) { syms_.reserve(n); }
    void clear() { syms_.clear(); }

    inline void encode_symbol(int32_t symbol, int32_t cdf_idx, const FastCdfTable& tbl) {
        const int32_t max_value = tbl.lengths[cdf_idx] - 2;
        int32_t value = symbol - tbl.offsets[cdf_idx];
        uint32_t raw_val = 0;
        if (value < 0) {
            raw_val = (uint32_t)(-2 * value - 1);
            value = max_value;
        } else if (value >= max_value) {
            raw_val = (uint32_t)(2 * (value - max_value));
            value = max_value;
        }
        syms_.push_back({((uint32_t)cdf_idx << 16) | (uint32_t)value});

        if (value == max_value) {
            int32_t n_bypass = 0;
            while ((raw_val >> (n_bypass * BYPASS_BITS)) != 0) ++n_bypass;
            int32_t val = n_bypass;
            while (val >= MAX_BYPASS_VAL) {
                syms_.push_back({0x80000000u | MAX_BYPASS_VAL});
                val -= MAX_BYPASS_VAL;
            }
            syms_.push_back({0x80000000u | (uint32_t)val});
            for (int32_t j = 0; j < n_bypass; ++j) {
                uint32_t nibble = (raw_val >> (j * BYPASS_BITS)) & MAX_BYPASS_VAL;
                syms_.push_back({0x80000000u | nibble});
            }
        }
    }

    std::vector<uint8_t> flush(const FastCdfTable& tbl) {
        uint64_t rans = RANS64_L_VAL;
        // Max output is at most syms_.size() + 4 uint32s (usually much less)
        std::vector<uint32_t> out(syms_.size() + 4);
        uint32_t* ptr = out.data() + out.size();

        const RansEncSym* es_base = tbl.enc_syms.data();
        const int32_t stride = tbl.stride;

        for (size_t i = syms_.size(); i > 0; --i) {
            uint32_t code = syms_[i - 1].cdf_and_sym;
            if ((code & 0x80000000u) == 0) {
                uint32_t cdf_idx = code >> 16;
                uint32_t sym = code & 0xFFFFu;
                const RansEncSym& es = es_base[(size_t)cdf_idx * stride + sym];
                uint64_t x_max = ((RANS64_L_VAL >> RANS_PRECISION) << 32) * es.freq;
                if (rans >= x_max) {
                    *--ptr = (uint32_t)rans;
                    rans >>= 32;
                }
                uint64_t q = rans64_mulhi(rans, es.rcp_freq) >> es.rcp_shift;
                rans = rans + es.bias + q * es.cmpl_freq;
            } else {
                uint32_t val = code & 0xFFFFu;
                uint32_t freq = 1u << (16 - BYPASS_BITS);
                uint64_t x_max = ((RANS64_L_VAL >> 16) << 32) * freq;
                if (rans >= x_max) {
                    *--ptr = (uint32_t)rans;
                    rans >>= 32;
                }
                rans = (rans << BYPASS_BITS) | val;
            }
        }
        ptr -= 2;
        ptr[0] = (uint32_t)(rans & 0xFFFFFFFFull);
        ptr[1] = (uint32_t)(rans >> 32);

        size_t nwords = (size_t)((out.data() + out.size()) - ptr);
        std::vector<uint8_t> bytes(nwords * sizeof(uint32_t));
        std::memcpy(bytes.data(), ptr, bytes.size());
        syms_.clear();
        return bytes;
    }

private:
    std::vector<BufferedSym> syms_;
};

class FastRansDecoder {
public:
    void set_stream(const uint8_t* data, size_t nbytes) {
        // Ensure aligned copy for safe uint32 reads + guard words
        size_t nwords = (nbytes + 3) / 4;
        buf_.assign(nwords + 4, 0);
        if (nbytes > 0) std::memcpy(buf_.data(), data, nbytes);
        ptr_ = buf_.data();
        end_ = buf_.data() + nwords;
        uint64_t x = (uint64_t)ptr_[0] | ((uint64_t)ptr_[1] << 32);
        ptr_ += 2;
        rans_ = x;
    }

    inline int32_t decode_symbol(int32_t cdf_idx, const FastCdfTable& tbl) {
        const int32_t* cdf = &tbl.cdfs[(size_t)cdf_idx * tbl.stride];
        const int32_t max_value = tbl.lengths[cdf_idx] - 2;
        const int32_t offset = tbl.offsets[cdf_idx];

        const uint32_t cum_freq = (uint32_t)(rans_ & ((1u << RANS_PRECISION) - 1));
        uint32_t s = tbl.lut_lo[(size_t)cdf_idx * 256 + (cum_freq >> 8)];
        while ((uint32_t)cdf[s + 1] <= cum_freq) ++s;

        const uint32_t start = (uint32_t)cdf[s];
        const uint32_t freq  = (uint32_t)(cdf[s + 1] - cdf[s]);
        uint64_t x = freq * (rans_ >> RANS_PRECISION) + cum_freq - start;
        if (x < RANS64_L_VAL) {
            uint32_t w = (ptr_ < end_) ? (*ptr_++) : 0u;
            x = (x << 32) | w;
        }
        rans_ = x;

        int32_t value = (int32_t)s;
        if (value == max_value) {
            int32_t val = (int32_t)get_bits(BYPASS_BITS);
            int32_t n_bypass = val;
            while (val == MAX_BYPASS_VAL) {
                val = (int32_t)get_bits(BYPASS_BITS);
                n_bypass += val;
            }
            int32_t raw_val = 0;
            for (int32_t j = 0; j < n_bypass; ++j) {
                val = (int32_t)get_bits(BYPASS_BITS);
                raw_val |= (val << (j * BYPASS_BITS));
            }
            value = raw_val >> 1;
            if (raw_val & 1) value = -value - 1;
            else value += max_value;
        }
        return value + offset;
    }

private:
    inline uint32_t get_bits(uint32_t nbits) {
        uint64_t x = rans_;
        uint32_t val = (uint32_t)(x & ((1u << nbits) - 1));
        x >>= nbits;
        if (x < RANS64_L_VAL) {
            uint32_t w = (ptr_ < end_) ? (*ptr_++) : 0u;
            x = (x << 32) | w;
        }
        rans_ = x;
        return val;
    }

    uint64_t rans_ = 0;
    std::vector<uint32_t> buf_;
    const uint32_t* ptr_ = nullptr;
    const uint32_t* end_ = nullptr;
};

} // namespace hpcm
