#pragma once
#include "hpcm_format.h"
#include "hpcm_rans.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace hpcm {

// Packed quantized linear weight (W7 in [-64, 64] stored as int8)
struct QLinearWeights {
    int32_t N = 0;          // out channels
    int32_t K = 0;          // padded in channels (multiple of 32)
    int32_t K_cpu = 0;      // CPU packed K (K for AVX2/AVX-VNNI, 64-aligned for AVX-512 VNNI)
    const int8_t* w_raw = nullptr;    // [N, K] row-major (for GPU upload)
    std::vector<int8_t> w_packed_cpu; // backing storage (+64B for 64B alignment)
    const int8_t* w_packed_ptr = nullptr; // 64-byte aligned packed weights [N/4, K_cpu/step, 4, step]
    const float* scale = nullptr;     // [N]
    const float* wsum_s = nullptr;    // [N] = sum_k(w_q) * scale
    const float* bias = nullptr;      // [N]
    std::vector<int32_t> w_sum_i32;   // [N_pad4] = sum_k(w_q[n, k])
};

struct PConvRBWeights {
    int32_t C = 0;
    int32_t N1 = 0;
    QLinearWeights pconv;
    QLinearWeights c1;
    QLinearWeights c2;
};

struct DWConvRBWeights {
    int32_t C = 0;
    const float* dw_w = nullptr; // [9, C]
    const float* dw_b = nullptr; // [C]
    QLinearWeights c1;
    QLinearWeights c2;
};

struct CrossAttnWeights {
    int32_t C = 0;
    int32_t window_size = 8;
    int32_t num_heads = 32;
    QLinearWeights q, k, v, o;
};

class HpcmModel {
public:
    HpcmModel() = default;
    ~HpcmModel();
    HpcmModel(const HpcmModel&) = delete;
    HpcmModel& operator=(const HpcmModel&) = delete;

    bool load(const std::string& path, bool prepare_cpu_pack, std::string& err);

    HpcmqHeader hdr = {};
    std::string file_path;

    // g_a
    const float* ga_c0_w = nullptr; // [96, 4, 4, 3]
    const float* ga_c0_b = nullptr; // [96]
    PConvRBWeights ga_rb0, ga_rb1, ga_rb2, ga_rb3;
    std::vector<PConvRBWeights> ga_rbm; // 4 or 8
    QLinearWeights ga_d1, ga_d2, ga_d3;

    // g_s
    QLinearWeights gs_u0, gs_u1, gs_u2;
    std::vector<PConvRBWeights> gs_rbm; // 4 or 8
    PConvRBWeights gs_rb0, gs_rb1, gs_rb2, gs_rb3;
    const float* gs_cl_w = nullptr; // [3, 4, 4, 96]
    const float* gs_cl_b = nullptr; // [3]

    // h_a
    PConvRBWeights ha_rb0, ha_rb1, ha_rb2, ha_rb3;
    QLinearWeights ha_d1, ha_d2;

    // h_s
    QLinearWeights hs_u0, hs_u1;
    PConvRBWeights hs_rb0, hs_rb1, hs_rb2, hs_rb3;

    // Spatial priors
    std::vector<DWConvRBWeights> sp12_b1, sp12_b2;
    QLinearWeights sp12_out;
    std::vector<DWConvRBWeights> sp3_b1, sp3_b2;
    QLinearWeights sp3_out;

    // Adaptors (already reordered to execution order!)
    QLinearWeights adp_s1[1];
    QLinearWeights adp_s2[3];
    QLinearWeights adp_s3[6];

    // Adaptive params [10 * 960]
    const float* adaptive_params = nullptr;

    // Cross attention
    CrossAttnWeights attn_s1, attn_s2, attn_s3;

    // Context net
    QLinearWeights ctx0, ctx1;

    // Entropy tables
    const float* means_hyper = nullptr;
    const float* scales_hyper = nullptr;
    const float* scale_table = nullptr;
    FastCdfTable cdf_z;
    FastCdfTable cdf_y;
    FastScaleLookup scale_lookup;

private:
    struct TensorView {
        const uint8_t* ptr;
        uint32_t dtype;
        uint32_t shape[4];
        uint64_t nbytes;
    };
    void* hFile_ = nullptr;
    void* hMap_  = nullptr;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    std::unordered_map<std::string, TensorView> index_;

    const TensorView* find_tensor(const std::string& name, std::string& err) const;
    bool load_qlinear(const std::string& prefix, QLinearWeights& dst, bool pack_cpu, std::string& err);
    bool load_pconv_rb(const std::string& prefix, int32_t C, PConvRBWeights& dst, bool pack_cpu, std::string& err);
    bool load_dwconv_rb(const std::string& prefix, int32_t C, DWConvRBWeights& dst, bool pack_cpu, std::string& err);
};

struct EncodedStreams {
    std::vector<uint8_t> z_stream;
    std::vector<uint8_t> y_stream;
    uint32_t shape_h = 0; // z height
    uint32_t shape_w = 0; // z width
    uint32_t pad_h = 0;
    uint32_t pad_w = 0;
};

class HpcmBackend {
public:
    using ProgressCb = std::function<bool(int32_t permille, int32_t cap_permille, const char* stage)>; // false = cancelled

    virtual ~HpcmBackend() = default;
    virtual bool is_gpu() const = 0;
    virtual std::string device_name() const = 0;
    void set_progress_cb(ProgressCb cb) { progress_cb_ = std::move(cb); }
    bool has_progress_cb() const { return static_cast<bool>(progress_cb_); }
    bool notify_progress(int32_t permille, int32_t cap_permille, const char* stage) const {
        return progress_cb_ ? progress_cb_(permille, cap_permille, stage) : true;
    }
    virtual bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                        EncodedStreams& out, std::string& err) = 0;
    virtual bool decode(const uint8_t* z_data, size_t z_len,
                        const uint8_t* y_data, size_t y_len,
                        uint32_t orig_w, uint32_t orig_h,
                        uint32_t shape_w, uint32_t shape_h,
                        bool output_bgra,
                        std::vector<uint8_t>& out_rgba, std::string& err) = 0;

protected:
    bool report_progress(int32_t permille, int32_t cap_permille, const char* stage) const {
        return progress_cb_ ? progress_cb_(permille, cap_permille, stage) : true;
    }
    // Ultra-fast cancel check (no UI update); returns true if caller requested cancellation
    bool is_cancelled() const {
        return progress_cb_ ? !progress_cb_(-1, -1, nullptr) : false;
    }

private:
    ProgressCb progress_cb_;
};

std::unique_ptr<HpcmBackend> create_cpu_backend(const HpcmModel& model, int32_t num_threads);
std::unique_ptr<HpcmBackend> create_gpu_cuda_backend(const HpcmModel& model, std::string& err);
std::unique_ptr<HpcmBackend> create_gpu_vulkan_backend(const HpcmModel& model, std::string& err);
std::unique_ptr<HpcmBackend> create_gpu_d3d12_backend(const HpcmModel& model, std::string& err);

} // namespace hpcm
