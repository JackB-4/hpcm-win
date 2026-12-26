// Zero-dependency Direct3D 12 HLSL SM 6.4 GPU Engine for LIC-HPCM.
// Works on NVIDIA, AMD, and Intel GPUs using only d3d12.dll + dxgi.dll (built into Windows).
// Produces 100% BIT-EXACT identical bitstreams with hpcm_cpu.cpp for seamless CPU <-> GPU compatibility!
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include "../include/hpcm_wic_io.h"
#include "shaders/hpcm_shaders_dxil.h"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

namespace hpcm {

namespace {

using Microsoft::WRL::ComPtr;

static inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

static inline int32_t round_even_i32(float x) {
    return _mm_cvtss_si32(_mm_set_ss(x));
}

// Same exact HPCM mask tables for the lightweight s1/s2/s3 scale transitions
static constexpr int S2_DY[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static constexpr int S2_DX[8] = {0, 1, 1, 0, 0, 1, 1, 0};
static constexpr int S1_4X4_Y[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static constexpr int S1_4X4_X[8] = {0, 1, 1, 0, 2, 3, 3, 2};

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
static void extract_s2(const float* src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    for (int32_t y2 = 0; y2 < H2; ++y2)
        for (int32_t x2 = 0; x2 < W2; ++x2) {
            float* d = dst + ((size_t)y2 * W2 + x2) * C;
            for (int g = 0; g < 8; ++g)
                std::memcpy(d + g * sl, src + ((size_t)(2 * y2 + S2_DY[g]) * W + (2 * x2 + S2_DX[g])) * C + g * sl, (size_t)sl * sizeof(float));
        }
}
static void extract_s1(const float* src, int32_t H2, int32_t W2, int32_t C, float* dst) {
    int32_t H4 = H2 / 2, W4 = W2 / 2, sl = C / 4;
    for (int32_t y1 = 0; y1 < H4; ++y1)
        for (int32_t x1 = 0; x1 < W4; ++x1) {
            float* d = dst + ((size_t)y1 * W4 + x1) * C;
            for (int q = 0; q < 4; ++q)
                std::memcpy(d + q * sl, src + ((size_t)(2 * y1 + (q >> 1)) * W2 + (2 * x1 + (q & 1))) * C + q * sl, (size_t)sl * sizeof(float));
        }
}
static void recon_s1_to_s2(const float* src, int32_t H2, int32_t W2, int32_t C, float* dst) {
    std::memset(dst, 0, (size_t)H2 * W2 * C * sizeof(float));
    int32_t H4 = H2 / 2, W4 = W2 / 2, sl = C / 4;
    for (int32_t y1 = 0; y1 < H4; ++y1)
        for (int32_t x1 = 0; x1 < W4; ++x1) {
            const float* s = src + ((size_t)y1 * W4 + x1) * C;
            for (int q = 0; q < 4; ++q)
                std::memcpy(dst + ((size_t)(2 * y1 + (q >> 1)) * W2 + (2 * x1 + (q & 1))) * C + q * sl, s + q * sl, (size_t)sl * sizeof(float));
        }
}
static void recon_s2_to_s3(const float* src, int32_t H, int32_t W, int32_t C, float* dst) {
    std::memset(dst, 0, (size_t)H * W * C * sizeof(float));
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    for (int32_t y2 = 0; y2 < H2; ++y2)
        for (int32_t x2 = 0; x2 < W2; ++x2) {
            const float* s = src + ((size_t)y2 * W2 + x2) * C;
            for (int g = 0; g < 8; ++g)
                std::memcpy(dst + ((size_t)(2 * y2 + S2_DY[g]) * W + (2 * x2 + S2_DX[g])) * C + g * sl, s + g * sl, (size_t)sl * sizeof(float));
        }
}
static void get_s2_hyper(const float* full_src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t H2 = H / 2, W2 = W / 2, sl = C / 8;
    std::memset(dst, 0, (size_t)H2 * W2 * C * sizeof(float));
    std::vector<int32_t> src_pix, dst_pix;
    src_pix.reserve((size_t)H2 * W2); dst_pix.reserve((size_t)H2 * W2);
    for (int g = 0; g < 8; ++g) {
        int q = g / 2, skip_qy = q >> 1, skip_qx = q & 1;
        src_pix.clear(); dst_pix.clear();
        for (int32_t y = 0; y < H; ++y) {
            if ((y & 1) != S2_DY[g]) continue;
            for (int32_t x = 0; x < W; ++x) {
                if ((x & 1) != S2_DX[g]) continue;
                if ((y & 3) == S1_4X4_Y[g] && (x & 3) == S1_4X4_X[g]) continue;
                src_pix.push_back(y * W + x);
            }
        }
        for (int32_t y2 = 0; y2 < H2; ++y2)
            for (int32_t x2 = 0; x2 < W2; ++x2)
                if (!((y2 & 1) == skip_qy && (x2 & 1) == skip_qx))
                    dst_pix.push_back(y2 * W2 + x2);
        size_t n = std::min(src_pix.size(), dst_pix.size());
        for (size_t i = 0; i < n; ++i)
            std::memcpy(dst + (size_t)dst_pix[i] * C + g * sl, full_src + (size_t)src_pix[i] * C + g * sl, (size_t)sl * sizeof(float));
    }
}
static void get_s3_hyper(const float* full_src, int32_t H, int32_t W, int32_t C, float* dst) {
    int32_t sl = C / 8;
    std::memcpy(dst, full_src, (size_t)H * W * C * sizeof(float));
    for (int32_t y = 0; y < H; ++y)
        for (int32_t x = 0; x < W; ++x) {
            float* d = dst + ((size_t)y * W + x) * C;
            for (int g = 0; g < 8; ++g)
                if ((y & 1) == S2_DY[g] && (x & 1) == S2_DX[g])
                    std::memset(d + g * sl, 0, (size_t)sl * sizeof(float));
        }
}

struct GpuBuf {
    ComPtr<ID3D12Resource> res;
    uint64_t bytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
};

struct GpuQLinear {
    uint32_t N = 0, K = 0;
    D3D12_GPU_VIRTUAL_ADDRESS w_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS s_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS ws_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS b_va = 0;
};

struct GpuPConvRB {
    uint32_t C = 0, N1 = 0;
    GpuQLinear pconv, c1, c2;
};

struct GpuDWConvRB {
    uint32_t C = 0;
    D3D12_GPU_VIRTUAL_ADDRESS dw_w_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS dw_b_va = 0;
    GpuQLinear c1, c2;
};

struct GpuCrossAttn {
    uint32_t C = 640, ws = 8, heads = 32;
    GpuQLinear q, k, v, o;
};

class HpcmGpuD3D12Backend final : public HpcmBackend {
public:
    explicit HpcmGpuD3D12Backend(const HpcmModel& model) : m_(model) {}
    ~HpcmGpuD3D12Backend() override {
        if (fence_ev_) CloseHandle(fence_ev_);
    }

    bool init(std::string& err) {
        ComPtr<IDXGIFactory6> fac;
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)))) {
            err = "CreateDXGIFactory2 failed"; return false;
        }
        ComPtr<IDXGIAdapter1> ad;
        for (UINT idx = 0; SUCCEEDED(fac->EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))); ++idx) {
            DXGI_ADAPTER_DESC1 desc = {};
            ad->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            if (SUCCEEDED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev_)))) {
                // Verify Shader Model 6.4 (dot4add_i8packed) support!
                D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_4 };
                if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                    sm.HighestShaderModel >= D3D_SHADER_MODEL_6_4) {
                    dev_name_ = wide_to_utf8(desc.Description) + " (D3D12 SM6.4)";
                    break;
                }
                dev_.Reset();
            }
        }
        if (!dev_) { err = "No Direct3D 12 Shader Model 6.4+ hardware GPU found"; return false; }

        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)))) { err = "CreateCommandQueue failed"; return false; }
        if (FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_)))) { err = "CreateCommandAllocator failed"; return false; }
        if (FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr, IID_PPV_ARGS(&cmd_)))) { err = "CreateCommandList failed"; return false; }
        if (FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) { err = "CreateFence failed"; return false; }
        fence_ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        // Single shared root signature for ALL 14 shaders:
        // [0]: 8x 32-bit constants (b0)
        // [1..8]: 8 Root SRVs (t0..t7)
        // [9..11]: 3 Root UAVs (u0..u2)
        D3D12_ROOT_PARAMETER rps[12] = {};
        rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        rps[0].Constants = {0, 0, 8};
        for (UINT i = 0; i < 8; ++i) {
            rps[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            rps[1 + i].Descriptor = {i, 0};
        }
        for (UINT i = 0; i < 3; ++i) {
            rps[9 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            rps[9 + i].Descriptor = {i, 0};
        }
        D3D12_ROOT_SIGNATURE_DESC rsd = {12, rps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob))) {
            err = "SerializeRootSignature failed"; return false;
        }
        if (FAILED(dev_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs_)))) {
            err = "CreateRootSignature failed"; return false;
        }

        auto make_pso = [&](const uint8_t* dxil, size_t sz, ComPtr<ID3D12PipelineState>& pso) -> bool {
            D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
            psd.pRootSignature = rs_.Get();
            psd.CS = {dxil, sz};
            return SUCCEEDED(dev_->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso)));
        };

        using namespace hpcm_shaders;
        if (!make_pso(cs_quant_act_dxil,         cs_quant_act_dxil_size,         pso_quant_)   ||
            !make_pso(cs_gemm_i8_dxil,           cs_gemm_i8_dxil_size,           pso_gemm_)    ||
            !make_pso(cs_dwconv3x3_dxil,         cs_dwconv3x3_dxil_size,         pso_dw_)      ||
            !make_pso(cs_im2col_pconv_dxil,      cs_im2col_pconv_dxil_size,      pso_im2col_)  ||
            !make_pso(cs_pack_2x2_dxil,          cs_pack_2x2_dxil_size,          pso_pack2_)   ||
            !make_pso(cs_unpack_2x2_dxil,        cs_unpack_2x2_dxil_size,        pso_unpack2_) ||
            !make_pso(cs_conv4x4_down_dxil,      cs_conv4x4_down_dxil_size,      pso_conv4_)   ||
            !make_pso(cs_deconv4x4_up_dxil,      cs_deconv4x4_up_dxil_size,      pso_deconv4_) ||
            !make_pso(cs_cross_attn_dxil,        cs_cross_attn_dxil_size,        pso_attn_)    ||
            !make_pso(cs_mul_channel_dxil,       cs_mul_channel_dxil_size,       pso_mulch_)   ||
            !make_pso(cs_concat_960_dxil,        cs_concat_960_dxil_size,        pso_cat960_)  ||
            !make_pso(cs_copy_buf_dxil,          cs_copy_buf_dxil_size,          pso_copy_)    ||
            !make_pso(cs_gather_step_sm_dxil,    cs_gather_step_sm_dxil_size,    pso_gather_)  ||
            !make_pso(cs_scatter_step_yhat_dxil, cs_scatter_step_yhat_dxil_size, pso_scatter_)) {
            err = "CreateComputePipelineState failed (driver may not support SM 6.4)";
            return false;
        }

        // Upload ALL quantized model weights into ONE contiguous GPU buffer (~90 MB VRAM)
        if (!upload_all_weights(err)) return false;
        return true;
    }

    bool is_gpu() const override { return true; }
    std::string device_name() const override { return dev_name_; }

    // ---- Low-level D3D12 Helpers ----

    bool alloc_buf(GpuBuf& b, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        uint64_t sz = align256(std::max<uint64_t>(bytes, 256));
        if (b.res && b.bytes >= sz) return true;
        if (b.res) retired_.push_back(b.res); // Keep alive until GPU fence finishes!
        D3D12_HEAP_PROPERTIES hp = {}; hp.Type = heap;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = sz; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res)))) return false;
        b.res = res; b.bytes = sz; b.va = res->GetGPUVirtualAddress();
        return true;
    }

    bool ensure_gpu_buf(GpuBuf& b, uint64_t bytes) {
        return alloc_buf(b, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    void uav_barrier() {
        D3D12_RESOURCE_BARRIER bar = {};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cmd_->ResourceBarrier(1, &bar);
    }

    void flush_and_wait() {
        cmd_->Close();
        ID3D12CommandList* lists[] = { cmd_.Get() };
        queue_->ExecuteCommandLists(1, lists);
        ++fence_val_;
        queue_->Signal(fence_.Get(), fence_val_);
        if (fence_->GetCompletedValue() < fence_val_) {
            fence_->SetEventOnCompletion(fence_val_, fence_ev_);
            WaitForSingleObject(fence_ev_, INFINITE);
        }
        retired_.clear();
        up_cursor_ = 0;
        alloc_->Reset();
        cmd_->Reset(alloc_.Get(), nullptr);
        cmd_->SetComputeRootSignature(rs_.Get());
    }

    void upload_to_gpu(GpuBuf& dst, const void* data, uint64_t bytes) {
        uint64_t aligned = align256(bytes);
        if (!staging_up_.res || up_cursor_ + aligned > staging_up_.bytes) {
            if (staging_up_.res && up_cursor_ > 0) {
                // Flush pending copies using current upload ring before growing/wrapping
                flush_and_wait();
            }
            uint64_t new_cap = std::max<uint64_t>(aligned, std::max<uint64_t>(staging_up_.bytes * 2, 32ull * 1024 * 1024));
            alloc_buf(staging_up_, new_cap, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            up_cursor_ = 0;
        }
        uint64_t off = up_cursor_;
        up_cursor_ += aligned;

        void* p = nullptr;
        D3D12_RANGE rr = {0, 0};
        staging_up_.res->Map(0, &rr, &p);
        std::memcpy((uint8_t*)p + off, data, (size_t)bytes);
        D3D12_RANGE wr = {(SIZE_T)off, (SIZE_T)(off + bytes)};
        staging_up_.res->Unmap(0, &wr);

        D3D12_RESOURCE_BARRIER b0 = {};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = {dst.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
        cmd_->ResourceBarrier(1, &b0);
        cmd_->CopyBufferRegion(dst.res.Get(), 0, staging_up_.res.Get(), off, bytes);
        b0.Transition = {dst.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(1, &b0);
    }

    void readback_from_gpu(GpuBuf& src, void* out_data, uint64_t bytes) {
        alloc_buf(staging_rb_, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_RESOURCE_BARRIER b0 = {};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = {src.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        cmd_->ResourceBarrier(1, &b0);
        cmd_->CopyBufferRegion(staging_rb_.res.Get(), 0, src.res.Get(), 0, bytes);
        b0.Transition = {src.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(1, &b0);
        flush_and_wait();

        void* p = nullptr;
        D3D12_RANGE rr = {0, (SIZE_T)bytes};
        staging_rb_.res->Map(0, &rr, &p);
        std::memcpy(out_data, p, (size_t)bytes);
        D3D12_RANGE wr = {0, 0};
        staging_rb_.res->Unmap(0, &wr);
    }

    // Readback two buffers in ONE GPU sync!
    void readback_two_from_gpu(GpuBuf& src1, void* out1, uint64_t bytes1, GpuBuf& src2, void* out2, uint64_t bytes2) {
        uint64_t off2 = align256(bytes1);
        uint64_t total = off2 + bytes2;
        alloc_buf(staging_rb_, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_RESOURCE_BARRIER bs[2] = {};
        bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[0].Transition = {src1.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        bs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[1].Transition = {src2.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        cmd_->ResourceBarrier(2, bs);
        cmd_->CopyBufferRegion(staging_rb_.res.Get(), 0,    src1.res.Get(), 0, bytes1);
        cmd_->CopyBufferRegion(staging_rb_.res.Get(), off2, src2.res.Get(), 0, bytes2);
        bs[0].Transition = {src1.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        bs[1].Transition = {src2.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(2, bs);
        flush_and_wait();

        void* p = nullptr;
        D3D12_RANGE rr = {0, (SIZE_T)total};
        staging_rb_.res->Map(0, &rr, &p);
        std::memcpy(out1, (const uint8_t*)p, (size_t)bytes1);
        std::memcpy(out2, (const uint8_t*)p + off2, (size_t)bytes2);
        D3D12_RANGE wr = {0, 0};
        staging_rb_.res->Unmap(0, &wr);
    }

    // ---- Weight Upload (single contiguous GPU heap!) ----

    bool upload_all_weights(std::string& err) {
        std::vector<uint8_t> blob;
        blob.reserve(96 * 1024 * 1024);

        auto push_bytes = [&](const void* ptr, size_t nbytes) -> uint64_t {
            uint64_t off = align256(blob.size());
            blob.resize((size_t)(off + nbytes), 0);
            std::memcpy(blob.data() + off, ptr, nbytes);
            return off;
        };

        struct PendingQL { GpuQLinear* dst; uint64_t w, s, ws, b; };
        struct PendingDW { GpuDWConvRB* dst; uint64_t dw_w, dw_b; };
        std::vector<PendingQL> pqls;
        std::vector<PendingDW> pdws;

        auto stage_ql = [&](const QLinearWeights& src, GpuQLinear& dst) {
            dst.N = (uint32_t)src.N;
            dst.K = (uint32_t)src.K;
            uint64_t ow  = push_bytes(src.w_raw,  (size_t)src.N * src.K);
            uint64_t os  = push_bytes(src.scale,  (size_t)src.N * sizeof(float));
            uint64_t ows = push_bytes(src.wsum_s, (size_t)src.N * sizeof(float));
            uint64_t ob  = push_bytes(src.bias,   (size_t)src.N * sizeof(float));
            pqls.push_back({&dst, ow, os, ows, ob});
        };
        auto stage_pconv = [&](const PConvRBWeights& src, GpuPConvRB& dst) {
            dst.C = (uint32_t)src.C; dst.N1 = (uint32_t)src.N1;
            stage_ql(src.pconv, dst.pconv);
            stage_ql(src.c1,    dst.c1);
            stage_ql(src.c2,    dst.c2);
        };
        auto stage_dw = [&](const DWConvRBWeights& src, GpuDWConvRB& dst) {
            dst.C = (uint32_t)src.C;
            uint64_t ow = push_bytes(src.dw_w, (size_t)9 * src.C * sizeof(float));
            uint64_t ob = push_bytes(src.dw_b, (size_t)src.C * sizeof(float));
            pdws.push_back({&dst, ow, ob});
            stage_ql(src.c1, dst.c1);
            stage_ql(src.c2, dst.c2);
        };

        uint64_t off_ga_c0_w = push_bytes(m_.ga_c0_w, 96 * 48 * sizeof(float));
        uint64_t off_ga_c0_b = push_bytes(m_.ga_c0_b, 96 * sizeof(float));
        stage_pconv(m_.ga_rb0, ga_rb0_); stage_pconv(m_.ga_rb1, ga_rb1_);
        stage_ql(m_.ga_d1, ga_d1_);
        stage_pconv(m_.ga_rb2, ga_rb2_); stage_pconv(m_.ga_rb3, ga_rb3_);
        stage_ql(m_.ga_d2, ga_d2_);
        ga_rbm_.resize(m_.ga_rbm.size());
        for (size_t i = 0; i < m_.ga_rbm.size(); ++i) stage_pconv(m_.ga_rbm[i], ga_rbm_[i]);
        stage_ql(m_.ga_d3, ga_d3_);

        stage_ql(m_.gs_u0, gs_u0_);
        gs_rbm_.resize(m_.gs_rbm.size());
        for (size_t i = 0; i < m_.gs_rbm.size(); ++i) stage_pconv(m_.gs_rbm[i], gs_rbm_[i]);
        stage_ql(m_.gs_u1, gs_u1_);
        stage_pconv(m_.gs_rb0, gs_rb0_); stage_pconv(m_.gs_rb1, gs_rb1_);
        stage_ql(m_.gs_u2, gs_u2_);
        stage_pconv(m_.gs_rb2, gs_rb2_); stage_pconv(m_.gs_rb3, gs_rb3_);
        uint64_t off_gs_cl_w = push_bytes(m_.gs_cl_w, 3 * 16 * 96 * sizeof(float));
        uint64_t off_gs_cl_b = push_bytes(m_.gs_cl_b, 3 * sizeof(float));

        stage_pconv(m_.ha_rb0, ha_rb0_); stage_ql(m_.ha_d1, ha_d1_);
        stage_pconv(m_.ha_rb1, ha_rb1_); stage_pconv(m_.ha_rb2, ha_rb2_); stage_pconv(m_.ha_rb3, ha_rb3_);
        stage_ql(m_.ha_d2, ha_d2_);

        stage_ql(m_.hs_u0, hs_u0_);
        stage_pconv(m_.hs_rb0, hs_rb0_); stage_pconv(m_.hs_rb1, hs_rb1_); stage_pconv(m_.hs_rb2, hs_rb2_);
        stage_ql(m_.hs_u1, hs_u1_);
        stage_pconv(m_.hs_rb3, hs_rb3_);

        sp12_b1_.resize(m_.sp12_b1.size());
        for (size_t i = 0; i < m_.sp12_b1.size(); ++i) stage_dw(m_.sp12_b1[i], sp12_b1_[i]);
        sp12_b2_.resize(m_.sp12_b2.size());
        for (size_t i = 0; i < m_.sp12_b2.size(); ++i) stage_dw(m_.sp12_b2[i], sp12_b2_[i]);
        stage_ql(m_.sp12_out, sp12_out_);

        sp3_b1_.resize(m_.sp3_b1.size());
        for (size_t i = 0; i < m_.sp3_b1.size(); ++i) stage_dw(m_.sp3_b1[i], sp3_b1_[i]);
        sp3_b2_.resize(m_.sp3_b2.size());
        for (size_t i = 0; i < m_.sp3_b2.size(); ++i) stage_dw(m_.sp3_b2[i], sp3_b2_[i]);
        stage_ql(m_.sp3_out, sp3_out_);

        stage_ql(m_.adp_s1[0], adp_s1_[0]);
        for (int i = 0; i < 3; ++i) stage_ql(m_.adp_s2[i], adp_s2_[i]);
        for (int i = 0; i < 6; ++i) stage_ql(m_.adp_s3[i], adp_s3_[i]);

        uint64_t off_adapt[10];
        for (int i = 0; i < 10; ++i) off_adapt[i] = push_bytes(m_.adaptive_params + i * 960, 960 * sizeof(float));

        auto stage_attn = [&](const CrossAttnWeights& s, GpuCrossAttn& d) {
            d.C = (uint32_t)s.C; d.ws = (uint32_t)s.window_size; d.heads = (uint32_t)s.num_heads;
            stage_ql(s.q, d.q); stage_ql(s.k, d.k); stage_ql(s.v, d.v); stage_ql(s.o, d.o);
        };
        stage_attn(m_.attn_s1, attn_s1_);
        stage_attn(m_.attn_s2, attn_s2_);
        stage_attn(m_.attn_s3, attn_s3_);

        stage_ql(m_.ctx0, ctx0_);
        stage_ql(m_.ctx1, ctx1_);

        // Allocate single GPU default buffer + upload in one shot!
        if (!alloc_buf(weight_buf_, blob.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)) {
            err = "Failed to allocate GPU weight buffer"; return false;
        }
        GpuBuf up;
        if (!alloc_buf(up, blob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)) {
            err = "Failed to allocate GPU weight upload buffer"; return false;
        }
        void* p = nullptr; D3D12_RANGE rr = {0, 0};
        up.res->Map(0, &rr, &p);
        std::memcpy(p, blob.data(), blob.size());
        up.res->Unmap(0, nullptr);

        cmd_->CopyBufferRegion(weight_buf_.res.Get(), 0, up.res.Get(), 0, blob.size());
        D3D12_RESOURCE_BARRIER tr = {};
        tr.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tr.Transition = {weight_buf_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        cmd_->ResourceBarrier(1, &tr);
        flush_and_wait();

        D3D12_GPU_VIRTUAL_ADDRESS base = weight_buf_.va;
        for (auto& pq : pqls) {
            pq.dst->w_va  = base + pq.w;
            pq.dst->s_va  = base + pq.s;
            pq.dst->ws_va = base + pq.ws;
            pq.dst->b_va  = base + pq.b;
        }
        for (auto& pd : pdws) {
            pd.dst->dw_w_va = base + pd.dw_w;
            pd.dst->dw_b_va = base + pd.dw_b;
        }
        ga_c0_w_va_ = base + off_ga_c0_w; ga_c0_b_va_ = base + off_ga_c0_b;
        gs_cl_w_va_ = base + off_gs_cl_w; gs_cl_b_va_ = base + off_gs_cl_b;
        for (int i = 0; i < 10; ++i) adapt_va_[i] = base + off_adapt[i];
        return true;
    }

    // ---- GPU Kernel Dispatch Primitives ----

    void dispatch_qlinear(D3D12_GPU_VIRTUAL_ADDRESS x_va, uint32_t M, const GpuQLinear& W,
                          D3D12_GPU_VIRTUAL_ADDRESS out_va, uint32_t flags = 0,
                          D3D12_GPU_VIRTUAL_ADDRESS res_va = 0,
                          uint32_t K_in_override = 0, uint32_t out_stride = 0, uint32_t out_offset = 0) {
        uint32_t K_in = (K_in_override > 0) ? K_in_override : W.K;
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * W.K);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4);

        // 1. Quantize activations per-pixel
        uint32_t qp[8] = {M, K_in, W.K / 4, 0, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_quant_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, qp, 0);
        cmd_->SetComputeRootShaderResourceView(1, x_va);
        cmd_->SetComputeRootUnorderedAccessView(9, q_i8_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(10, q_sc_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(11, q_mn_buf_.va);
        cmd_->Dispatch(M, 1, 1);
        uav_barrier();

        // 2. 128x128 tiled SM6.4 INT8 GEMM + fused epilogue
        uint32_t gp[8] = {M, W.N, W.K / 4, flags, out_stride, out_offset, 0, 0};
        cmd_->SetPipelineState(pso_gemm_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, gp, 0);
        cmd_->SetComputeRootShaderResourceView(1, q_i8_buf_.va);
        cmd_->SetComputeRootShaderResourceView(2, W.w_va);
        cmd_->SetComputeRootShaderResourceView(3, q_sc_buf_.va);
        cmd_->SetComputeRootShaderResourceView(4, q_mn_buf_.va);
        cmd_->SetComputeRootShaderResourceView(5, W.s_va);
        cmd_->SetComputeRootShaderResourceView(6, W.ws_va);
        cmd_->SetComputeRootShaderResourceView(7, W.b_va);
        cmd_->SetComputeRootShaderResourceView(8, res_va ? res_va : W.b_va);
        cmd_->SetComputeRootUnorderedAccessView(9, out_va);
        cmd_->Dispatch((W.N + 127) / 128, (M + 127) / 128, 1);
        uav_barrier();
    }

    void dispatch_conv4x4_down(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, D3D12_GPU_VIRTUAL_ADDRESS out_va) {
        uint32_t p[8] = {H, W, 0, 0, 0, 0, 0, 0};
        uint32_t total = (H / 2) * (W / 2) * 96;
        cmd_->SetPipelineState(pso_conv4_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, in_va);
        cmd_->SetComputeRootShaderResourceView(2, ga_c0_w_va_);
        cmd_->SetComputeRootShaderResourceView(3, ga_c0_b_va_);
        cmd_->SetComputeRootUnorderedAccessView(9, out_va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    void dispatch_deconv4x4_up(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, D3D12_GPU_VIRTUAL_ADDRESS out_va) {
        uint32_t p[8] = {H, W, 0, 0, 0, 0, 0, 0};
        uint32_t total = (H * 2) * (W * 2) * 3;
        cmd_->SetPipelineState(pso_deconv4_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, in_va);
        cmd_->SetComputeRootShaderResourceView(2, gs_cl_w_va_);
        cmd_->SetComputeRootShaderResourceView(3, gs_cl_b_va_);
        cmd_->SetComputeRootUnorderedAccessView(9, out_va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    void dispatch_conv2x2_down(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, uint32_t Cin,
                               const GpuQLinear& Wq, D3D12_GPU_VIRTUAL_ADDRESS out_va) {
        uint32_t M = (H / 2) * (W / 2);
        ensure_gpu_buf(pack_buf_, (uint64_t)M * 4 * Cin * 4);
        uint32_t p[8] = {H, W, Cin, 0, 0, 0, 0, 0};
        uint32_t total = M * 4 * Cin;
        cmd_->SetPipelineState(pso_pack2_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, in_va);
        cmd_->SetComputeRootUnorderedAccessView(9, pack_buf_.va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
        dispatch_qlinear(pack_buf_.va, M, Wq, out_va);
    }

    void dispatch_deconv2x2_up(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, uint32_t Cout,
                               const GpuQLinear& Wq, D3D12_GPU_VIRTUAL_ADDRESS out_va) {
        uint32_t M = H * W;
        ensure_gpu_buf(pack_buf_, (uint64_t)M * 4 * Cout * 4);
        dispatch_qlinear(in_va, M, Wq, pack_buf_.va);
        uint32_t p[8] = {H, W, Cout, 0, 0, 0, 0, 0};
        uint32_t total = M * 4 * Cout;
        cmd_->SetPipelineState(pso_unpack2_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, pack_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(9, out_va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    // Memory-bounded row-stripped PConvRB (stays < 250 MB scratch VRAM even at 4K!)
    void dispatch_pconv_rb(GpuBuf& x_buf, uint32_t H, uint32_t W, const GpuPConvRB& rb) {
        uint32_t C = rb.C, N1 = rb.N1;
        uint32_t M = H * W;
        uint32_t K_im2col = 9 * N1;

        // 1. Copy x -> tmp1_ (full [M, C])
        ensure_gpu_buf(tmp1_buf_, (uint64_t)M * C * 4);
        {
            uint32_t p[8] = {M * C, 0, 0, 0, 0, 0, 0, 0};
            cmd_->SetPipelineState(pso_copy_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
            cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
            cmd_->SetComputeRootUnorderedAccessView(9, tmp1_buf_.va);
            cmd_->Dispatch((M * C + 255) / 256, 1, 1);
            uav_barrier();
        }

        // 2. Stripped im2col + pconv3x3 writing directly into first N1 channels of tmp1_!
        // Choose strip_rows so strip_rows * W <= 65536 AND strip_rows * W * C * 4 is 256-byte aligned!
        uint32_t strip_rows = std::max(1u, std::min(H, 65536u / std::max(1u, W)));
        // Ensure (strip_rows * W * C * 4) % 256 == 0 (C is multiple of 32 -> C*4 multiple of 128, so even strip_rows*W suffices)
        if ((strip_rows * W * C * 4) % 256 != 0 && strip_rows > 1) strip_rows &= ~1u;
        ensure_gpu_buf(pack_buf_, (uint64_t)strip_rows * W * K_im2col * 4);

        for (uint32_t y0 = 0; y0 < H; y0 += strip_rows) {
            uint32_t rows = std::min(strip_rows, H - y0);
            uint32_t ms = rows * W;
            uint32_t p[8] = {H, W, C, N1, y0, rows, 0, 0};
            uint32_t total = ms * K_im2col;
            cmd_->SetPipelineState(pso_im2col_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
            cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
            cmd_->SetComputeRootUnorderedAccessView(9, pack_buf_.va);
            cmd_->Dispatch((total + 255) / 256, 1, 1);
            uav_barrier();

            uint64_t byte_off = (uint64_t)y0 * W * C * 4;
            dispatch_qlinear(pack_buf_.va, ms, rb.pconv, tmp1_buf_.va + byte_off, 0, 0, K_im2col, C, 0);
        }

        // 3. Stripped MLP (c1 -> LReLU -> c2 + residual x) so tmp2_ never exceeds ~100 MB even at 4K!
        uint32_t chunk_m = std::min(M, 65536u);
        ensure_gpu_buf(tmp2_buf_, (uint64_t)chunk_m * rb.c1.N * 4);
        for (uint32_t m0 = 0; m0 < M; m0 += chunk_m) {
            uint32_t cm = std::min(chunk_m, M - m0);
            uint64_t byte_off = (uint64_t)m0 * C * 4;
            dispatch_qlinear(tmp1_buf_.va + byte_off, cm, rb.c1, tmp2_buf_.va, 1u); // LeakyReLU
            dispatch_qlinear(tmp2_buf_.va, cm, rb.c2, x_buf.va + byte_off, 2u, x_buf.va + byte_off); // + residual x
        }
    }

    void dispatch_dwconv_rb(GpuBuf& x_buf, uint32_t H, uint32_t W, const GpuDWConvRB& rb, D3D12_GPU_VIRTUAL_ADDRESS post_mul_va = 0) {
        uint32_t C = rb.C;
        uint32_t M = H * W;
        ensure_gpu_buf(tmp1_buf_, (uint64_t)M * C * 4);
        ensure_gpu_buf(tmp2_buf_, (uint64_t)M * rb.c1.N * 4);

        uint32_t dp[8] = {H, W, C, 0, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_dw_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, dp, 0);
        cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
        cmd_->SetComputeRootShaderResourceView(2, rb.dw_w_va);
        cmd_->SetComputeRootShaderResourceView(3, rb.dw_b_va);
        cmd_->SetComputeRootUnorderedAccessView(9, tmp1_buf_.va);
        cmd_->Dispatch((M * C + 255) / 256, 1, 1);
        uav_barrier();

        dispatch_qlinear(tmp1_buf_.va, M, rb.c1, tmp2_buf_.va, 1u);
        dispatch_qlinear(tmp2_buf_.va, M, rb.c2, x_buf.va, 2u, x_buf.va);

        if (post_mul_va) {
            uint32_t mp[8] = {M * C, C, 0, 0, 0, 0, 0, 0};
            cmd_->SetPipelineState(pso_mulch_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 8, mp, 0);
            cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
            cmd_->SetComputeRootShaderResourceView(2, post_mul_va);
            cmd_->SetComputeRootUnorderedAccessView(9, x_buf.va);
            cmd_->Dispatch((M * C + 255) / 256, 1, 1);
            uav_barrier();
        }
    }

    void dispatch_spatial_prior(GpuBuf& buf, uint32_t H, uint32_t W,
                                const std::vector<GpuDWConvRB>& b1,
                                const std::vector<GpuDWConvRB>& b2,
                                const GpuQLinear& out_conv,
                                D3D12_GPU_VIRTUAL_ADDRESS adapt_va,
                                GpuBuf& out_640) {
        for (size_t k = 0; k < b1.size(); ++k) {
            dispatch_dwconv_rb(buf, H, W, b1[k], (k + 1 == b1.size()) ? adapt_va : 0);
        }
        for (size_t k = 0; k < b2.size(); ++k) {
            dispatch_dwconv_rb(buf, H, W, b2[k], 0);
        }
        dispatch_qlinear(buf.va, H * W, out_conv, out_640.va);
    }

    void dispatch_cross_attn(GpuBuf& x_t, GpuBuf& h_prev, uint32_t H, uint32_t W,
                             const GpuCrossAttn& a, GpuBuf& h_out) {
        uint32_t M = H * W;
        uint64_t bytes = (uint64_t)M * a.C * 4;
        ensure_gpu_buf(attn_q_, bytes);
        ensure_gpu_buf(attn_k_, bytes);
        ensure_gpu_buf(attn_v_, bytes);
        ensure_gpu_buf(attn_o_, bytes);

        dispatch_qlinear(x_t.va,    M, a.q, attn_q_.va);
        dispatch_qlinear(h_prev.va, M, a.k, attn_k_.va);
        dispatch_qlinear(h_prev.va, M, a.v, attn_v_.va);
        dispatch_qlinear(x_t.va,    M, a.o, attn_o_.va);

        float inv_sqrt = 1.0f / std::sqrt(20.0f);
        uint32_t inv_bits = 0;
        std::memcpy(&inv_bits, &inv_sqrt, 4);
        uint32_t ap[8] = {H, W, a.C, a.ws, a.heads, 20, inv_bits, 0};
        uint32_t groups = (H / a.ws) * (W / a.ws) * a.heads;
        cmd_->SetPipelineState(pso_attn_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, ap, 0);
        cmd_->SetComputeRootShaderResourceView(1, attn_q_.va);
        cmd_->SetComputeRootShaderResourceView(2, attn_k_.va);
        cmd_->SetComputeRootShaderResourceView(3, attn_v_.va);
        cmd_->SetComputeRootShaderResourceView(4, attn_o_.va);
        cmd_->SetComputeRootUnorderedAccessView(9, h_out.va);
        cmd_->Dispatch(groups, 1, 1);
        uav_barrier();
    }

    void dispatch_concat_960(GpuBuf& ctx640, GpuBuf& yhat320, uint32_t M, GpuBuf& out960) {
        uint32_t total = M * 960;
        uint32_t p[8] = {total, 0, 0, 0, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_cat960_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, ctx640.va);
        cmd_->SetComputeRootShaderResourceView(2, yhat320.va);
        cmd_->SetComputeRootUnorderedAccessView(9, out960.va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    void dispatch_gather_step_sm(GpuBuf& ctx640, uint32_t H, uint32_t W, uint32_t mode, uint32_t step,
                                 GpuBuf& out_sc, GpuBuf& out_mn) {
        uint32_t activeC = (mode == 0) ? 160u : ((mode == 1) ? 80u : 40u);
        uint32_t total = H * W * activeC;
        ensure_gpu_buf(out_sc, (uint64_t)total * 4);
        ensure_gpu_buf(out_mn, (uint64_t)total * 4);
        uint32_t p[8] = {total, W, mode, step, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_gather_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, ctx640.va);
        cmd_->SetComputeRootUnorderedAccessView(9, out_sc.va);
        cmd_->SetComputeRootUnorderedAccessView(10, out_mn.va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    void dispatch_scatter_step_yhat(GpuBuf& step_yhat, uint32_t H, uint32_t W, uint32_t mode, uint32_t step,
                                    GpuBuf& full_yhat) {
        uint32_t activeC = (mode == 0) ? 160u : ((mode == 1) ? 80u : 40u);
        uint32_t total = H * W * activeC;
        uint32_t p[8] = {total, W, mode, step, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_scatter_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, step_yhat.va);
        cmd_->SetComputeRootUnorderedAccessView(9, full_yhat.va);
        cmd_->Dispatch((total + 255) / 256, 1, 1);
        uav_barrier();
    }

    // ---- Subnetworks on GPU ----

    void gpu_g_a(const std::vector<float>& x_pad, uint32_t Hp, uint32_t Wp, GpuBuf& y_out) {
        ensure_gpu_buf(buf_a_, (uint64_t)Hp * Wp * 3 * 4);
        upload_to_gpu(buf_a_, x_pad.data(), (uint64_t)x_pad.size() * 4);

        uint32_t h1 = Hp / 2, w1 = Wp / 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96 * 4);
        dispatch_conv4x4_down(buf_a_.va, Hp, Wp, buf_b_.va);
        dispatch_pconv_rb(buf_b_, h1, w1, ga_rb0_);
        dispatch_pconv_rb(buf_b_, h1, w1, ga_rb1_);

        uint32_t h2 = h1 / 2, w2 = w1 / 2;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192 * 4);
        dispatch_conv2x2_down(buf_b_.va, h1, w1, 96, ga_d1_, buf_a_.va);
        dispatch_pconv_rb(buf_a_, h2, w2, ga_rb2_);
        dispatch_pconv_rb(buf_a_, h2, w2, ga_rb3_);

        uint32_t h3 = h2 / 2, w3 = w2 / 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384 * 4);
        dispatch_conv2x2_down(buf_a_.va, h2, w2, 192, ga_d2_, buf_b_.va);
        for (const auto& rb : ga_rbm_) dispatch_pconv_rb(buf_b_, h3, w3, rb);

        uint32_t h4 = h3 / 2, w4 = w3 / 2;
        ensure_gpu_buf(y_out, (uint64_t)h4 * w4 * 320 * 4);
        dispatch_conv2x2_down(buf_b_.va, h3, w3, 384, ga_d3_, y_out.va);
    }

    void gpu_h_a(GpuBuf& y_buf, uint32_t Hy, uint32_t Wy, std::vector<float>& z_cpu) {
        ensure_gpu_buf(buf_a_, (uint64_t)Hy * Wy * 320 * 4);
        uint32_t cp[8] = {Hy * Wy * 320, 0, 0, 0, 0, 0, 0, 0};
        cmd_->SetPipelineState(pso_copy_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 8, cp, 0);
        cmd_->SetComputeRootShaderResourceView(1, y_buf.va);
        cmd_->SetComputeRootUnorderedAccessView(9, buf_a_.va);
        cmd_->Dispatch((Hy * Wy * 320 + 255) / 256, 1, 1);
        uav_barrier();

        dispatch_pconv_rb(buf_a_, Hy, Wy, ha_rb0_);
        uint32_t h1 = Hy / 2, w1 = Wy / 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256 * 4);
        dispatch_conv2x2_down(buf_a_.va, Hy, Wy, 320, ha_d1_, buf_b_.va);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb1_);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb2_);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb3_);

        uint32_t h2 = h1 / 2, w2 = w1 / 2;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 256 * 4);
        dispatch_conv2x2_down(buf_b_.va, h1, w1, 256, ha_d2_, buf_a_.va);

        z_cpu.resize((size_t)h2 * w2 * 256);
        readback_from_gpu(buf_a_, z_cpu.data(), (uint64_t)z_cpu.size() * 4);
    }

    void gpu_h_s(const std::vector<float>& z_hat, uint32_t Hz, uint32_t Wz, std::vector<float>& common_params) {
        ensure_gpu_buf(buf_a_, (uint64_t)Hz * Wz * 256 * 4);
        upload_to_gpu(buf_a_, z_hat.data(), (uint64_t)z_hat.size() * 4);

        uint32_t h1 = Hz * 2, w1 = Wz * 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256 * 4);
        dispatch_deconv2x2_up(buf_a_.va, Hz, Wz, 256, hs_u0_, buf_b_.va);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb0_);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb1_);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb2_);

        uint32_t h2 = h1 * 2, w2 = w1 * 2;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 640 * 4);
        dispatch_deconv2x2_up(buf_b_.va, h1, w1, 640, hs_u1_, buf_a_.va);
        dispatch_pconv_rb(buf_a_, h2, w2, hs_rb3_);

        common_params.resize((size_t)h2 * w2 * 640);
        readback_from_gpu(buf_a_, common_params.data(), (uint64_t)common_params.size() * 4);
    }

    void gpu_g_s(GpuBuf& y_hat_buf, uint32_t Hy, uint32_t Wy, std::vector<float>& x_hat_cpu) {
        uint32_t h3 = Hy * 2, w3 = Wy * 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384 * 4);
        dispatch_deconv2x2_up(y_hat_buf.va, Hy, Wy, 384, gs_u0_, buf_b_.va);
        for (const auto& rb : gs_rbm_) dispatch_pconv_rb(buf_b_, h3, w3, rb);

        uint32_t h2 = h3 * 2, w2 = w3 * 2;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192 * 4);
        dispatch_deconv2x2_up(buf_b_.va, h3, w3, 192, gs_u1_, buf_a_.va);
        dispatch_pconv_rb(buf_a_, h2, w2, gs_rb0_);
        dispatch_pconv_rb(buf_a_, h2, w2, gs_rb1_);

        uint32_t h1 = h2 * 2, w1 = w2 * 2;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96 * 4);
        dispatch_deconv2x2_up(buf_a_.va, h2, w2, 96, gs_u2_, buf_b_.va);
        dispatch_pconv_rb(buf_b_, h1, w1, gs_rb2_);
        dispatch_pconv_rb(buf_b_, h1, w1, gs_rb3_);

        uint32_t ho = h1 * 2, wo = w1 * 2;
        ensure_gpu_buf(buf_a_, (uint64_t)ho * wo * 3 * 4);
        dispatch_deconv4x4_up(buf_b_.va, h1, w1, buf_a_.va);

        x_hat_cpu.resize((size_t)ho * wo * 3);
        readback_from_gpu(buf_a_, x_hat_cpu.data(), (uint64_t)x_hat_cpu.size() * 4);
    }

    // ---- Top-Level GPU Encode ----
    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                EncodedStreams& out, std::string& err) override {
        cmd_->SetComputeRootSignature(rs_.Get());

        const uint32_t p = 256;
        uint32_t Hp = (h + p - 1) / p * p;
        uint32_t Wp = (w + p - 1) / p * p;
        uint32_t pad_l = (Wp - w) / 2;
        uint32_t pad_t = (Hp - h) / 2;

        std::vector<float> x_pad((size_t)Hp * Wp * 3, 0.0f);
        const float inv255 = 1.0f / 255.0f;
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* src = rgb + (size_t)y * stride;
            float* dst = x_pad.data() + ((size_t)(y + pad_t) * Wp + pad_l) * 3;
            for (uint32_t x = 0; x < w * 3; ++x) dst[x] = (float)src[x] * inv255;
        }

        // 1. g_a & h_a on GPU
        GpuBuf y_gpu;
        gpu_g_a(x_pad, Hp, Wp, y_gpu);
        uint32_t Hy = Hp / 16, Wy = Wp / 16;
        uint32_t Hz = Hy / 4,  Wz = Wy / 4;

        std::vector<float> y_cpu((size_t)Hy * Wy * 320);
        std::vector<float> z_cpu;
        gpu_h_a(y_gpu, Hy, Wy, z_cpu);
        readback_from_gpu(y_gpu, y_cpu.data(), (uint64_t)y_cpu.size() * 4);

        // 2. rANS encode z
        std::vector<float> z_hat((size_t)Hz * Wz * 256);
        FastRansEncoder enc_z;
        enc_z.reserve((size_t)Hz * Wz * 256);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = round_even_i32(z_cpu[(size_t)m * 256 + c] - m_.means_hyper[c]);
                enc_z.encode_symbol(q, c, m_.cdf_z);
                z_hat[(size_t)m * 256 + c] = (float)q + m_.means_hyper[c];
            }
        }
        out.z_stream = enc_z.flush(m_.cdf_z);
        out.shape_h = Hz; out.shape_w = Wz; out.pad_h = Hp; out.pad_w = Wp;

        // 3. h_s(z_hat) on GPU
        std::vector<float> common_params;
        gpu_h_s(z_hat, Hz, Wz, common_params);

        // 4. HPCM progressive context coding (heavy neural nets on GPU, lightweight mask transitions & rANS on CPU!)
        int32_t H2 = (int32_t)Hy / 2, W2 = (int32_t)Wy / 2;
        int32_t H4 = (int32_t)Hy / 4, W4 = (int32_t)Wy / 4;
        int32_t C = 320;

        std::vector<float> scales_all((size_t)Hy * Wy * C), means_all((size_t)Hy * Wy * C);
        split_640(common_params.data(), (int32_t)(Hy * Wy), scales_all.data(), means_all.data());

        std::vector<float> y_s2((size_t)H2 * W2 * C), y_s1((size_t)H4 * W4 * C);
        extract_s2(y_cpu.data(), (int32_t)Hy, (int32_t)Wy, C, y_s2.data());
        extract_s1(y_s2.data(), H2, W2, C, y_s1.data());

        std::vector<float> sc_s2((size_t)H2 * W2 * C), sc_s1((size_t)H4 * W4 * C);
        std::vector<float> mn_s2((size_t)H2 * W2 * C), mn_s1((size_t)H4 * W4 * C);
        extract_s2(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, sc_s2.data());
        extract_s1(sc_s2.data(), H2, W2, C, sc_s1.data());
        extract_s2(means_all.data(), (int32_t)Hy, (int32_t)Wy, C, mn_s2.data());
        extract_s1(mn_s2.data(), H2, W2, C, mn_s1.data());

        FastRansEncoder enc_y;
        enc_y.reserve((size_t)Hy * Wy * C);

        // --- Scale 1 (H4 x W4, 2 steps) ---
        std::vector<float> ctx_next_cpu((size_t)H4 * W4 * 640);
        concat_640(sc_s1.data(), mn_s1.data(), H4 * W4, ctx_next_cpu.data());
        std::vector<float> y_hat_s1((size_t)H4 * W4 * C, 0.0f);

        ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320 * 4);
        ensure_gpu_buf(p960_g_,     (uint64_t)Hy * Wy * 960 * 4);
        ensure_gpu_buf(adp960_g_,   (uint64_t)Hy * Wy * 960 * 4);

        // Step 0 of s1 (no neural net!)
        for (int32_t py = 0; py < H4; ++py) {
            for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ 0;
                size_t base = ((size_t)py * W4 + px) * C + half * 160;
                for (int32_t ch = 0; ch < 160; ++ch) {
                    float mn = mn_s1[base + ch], sc = sc_s1[base + ch];
                    int32_t yq = round_even_i32(y_s1[base + ch] - mn);
                    y_hat_s1[base + ch] = (float)yq + mn;
                    enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                }
            }
        }
        // Step 1 of s1 on GPU
        upload_to_gpu(ctx_next_g_, ctx_next_cpu.data(), (uint64_t)H4 * W4 * 640 * 4);
        upload_to_gpu(yhat_g_,     y_hat_s1.data(),     (uint64_t)H4 * W4 * C * 4);
        dispatch_concat_960(ctx_next_g_, yhat_g_, (uint32_t)(H4 * W4), p960_g_);
        dispatch_qlinear(p960_g_.va, (uint32_t)(H4 * W4), adp_s1_[0], adp960_g_.va);
        dispatch_spatial_prior(adp960_g_, (uint32_t)H4, (uint32_t)W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[0], ctx_out_g_);
        dispatch_cross_attn(ctx_out_g_, ctx_next_g_, (uint32_t)H4, (uint32_t)W4, attn_s1_, ctx_new_g_);
        dispatch_gather_step_sm(ctx_out_g_, (uint32_t)H4, (uint32_t)W4, 0, 1, step_sc_g_, step_mn_g_);

        std::vector<float> step_sc((size_t)H4 * W4 * 160), step_mn((size_t)H4 * W4 * 160);
        readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                              step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
        readback_from_gpu(ctx_new_g_, ctx_next_cpu.data(), (uint64_t)H4 * W4 * 640 * 4);

        for (int32_t py = 0; py < H4; ++py) {
            for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ 1;
                size_t base = ((size_t)py * W4 + px) * C + half * 160;
                size_t sbase = ((size_t)py * W4 + px) * 160;
                for (int32_t ch = 0; ch < 160; ++ch) {
                    float mn = step_mn[sbase + ch], sc = step_sc[sbase + ch];
                    int32_t yq = round_even_i32(y_s1[base + ch] - mn);
                    y_hat_s1[base + ch] = (float)yq + mn;
                    enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                }
            }
        }

        // --- Transition s1 -> s2 ---
        std::vector<float> y_hat_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(y_hat_s1.data(), H2, W2, C, y_hat_s2.data());

        std::vector<float> cn_sc1((size_t)H4 * W4 * C), cn_mn1((size_t)H4 * W4 * C);
        split_640(ctx_next_cpu.data(), H4 * W4, cn_sc1.data(), cn_mn1.data());
        std::vector<float> cn_sc2((size_t)H2 * W2 * C), cn_mn2((size_t)H2 * W2 * C);
        recon_s1_to_s2(cn_sc1.data(), H2, W2, C, cn_sc2.data());
        recon_s1_to_s2(cn_mn1.data(), H2, W2, C, cn_mn2.data());

        std::vector<float> hyp_sc2((size_t)H2 * W2 * C), hyp_mn2((size_t)H2 * W2 * C);
        get_s2_hyper(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, hyp_sc2.data());
        get_s2_hyper(means_all.data(),  (int32_t)Hy, (int32_t)Wy, C, hyp_mn2.data());
        for (size_t i = 0; i < cn_sc2.size(); ++i) { cn_sc2[i] += hyp_sc2[i]; cn_mn2[i] += hyp_mn2[i]; }
        std::vector<float> ctx_s2_in((size_t)H2 * W2 * 640);
        concat_640(cn_sc2.data(), cn_mn2.data(), H2 * W2, ctx_s2_in.data());

        upload_to_gpu(ctx_out_g_, ctx_s2_in.data(), (uint64_t)H2 * W2 * 640 * 4);
        dispatch_qlinear(ctx_out_g_.va, (uint32_t)(H2 * W2), ctx0_, ctx_next_g_.va);
        upload_to_gpu(yhat_g_, y_hat_s2.data(), (uint64_t)H2 * W2 * C * 4);

        // --- Scale 2 (H2 x W2, 3 steps) ---
        step_sc.resize((size_t)H2 * W2 * 80);
        step_mn.resize((size_t)H2 * W2 * 80);
        std::vector<float> step_yh((size_t)H2 * W2 * 80);
        ensure_gpu_buf(step_yh_g_, (uint64_t)Hy * Wy * 40 * 4); // max(H2*W2*80, Hy*Wy*40) = Hy*Wy*40!

        for (int step = 0; step < 3; ++step) {
            dispatch_concat_960(ctx_next_g_, yhat_g_, (uint32_t)(H2 * W2), p960_g_);
            dispatch_qlinear(p960_g_.va, (uint32_t)(H2 * W2), adp_s2_[step], adp960_g_.va);
            dispatch_spatial_prior(adp960_g_, (uint32_t)H2, (uint32_t)W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[step + 1], ctx_out_g_);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, (uint32_t)H2, (uint32_t)W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            dispatch_gather_step_sm(ctx_out_g_, (uint32_t)H2, (uint32_t)W2, 1, (uint32_t)step, step_sc_g_, step_mn_g_);

            readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                                  step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
            int xor_key = 3 - step;
            for (int32_t py = 0; py < H2; ++py) {
                for (int32_t px = 0; px < W2; ++px) {
                    int q = (((py & 1) << 1) | (px & 1)) ^ xor_key;
                    size_t base = ((size_t)py * W2 + px) * C + q * 80;
                    size_t sbase = ((size_t)py * W2 + px) * 80;
                    for (int32_t ch = 0; ch < 80; ++ch) {
                        float mn = step_mn[sbase + ch], sc = step_sc[sbase + ch];
                        int32_t yq = round_even_i32(y_s2[base + ch] - mn);
                        float yh = (float)yq + mn;
                        y_hat_s2[base + ch] = yh;
                        step_yh[sbase + ch] = yh;
                        enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                    }
                }
            }
            if (step < 2) {
                upload_to_gpu(step_yh_g_, step_yh.data(), (uint64_t)step_yh.size() * 4);
                dispatch_scatter_step_yhat(step_yh_g_, (uint32_t)H2, (uint32_t)W2, 1, (uint32_t)step, yhat_g_);
            }
        }

        // --- Transition s2 -> s3 ---
        ctx_next_cpu.resize((size_t)H2 * W2 * 640);
        readback_from_gpu(ctx_next_g_, ctx_next_cpu.data(), (uint64_t)ctx_next_cpu.size() * 4);

        std::vector<float> y_hat_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(y_hat_s2.data(), (int32_t)Hy, (int32_t)Wy, C, y_hat_s3.data());

        split_640(ctx_next_cpu.data(), H2 * W2, cn_sc2.data(), cn_mn2.data());
        std::vector<float> cn_sc3((size_t)Hy * Wy * C), cn_mn3((size_t)Hy * Wy * C);
        recon_s2_to_s3(cn_sc2.data(), (int32_t)Hy, (int32_t)Wy, C, cn_sc3.data());
        recon_s2_to_s3(cn_mn2.data(), (int32_t)Hy, (int32_t)Wy, C, cn_mn3.data());

        std::vector<float> hyp_sc3((size_t)Hy * Wy * C), hyp_mn3((size_t)Hy * Wy * C);
        get_s3_hyper(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, hyp_sc3.data());
        get_s3_hyper(means_all.data(),  (int32_t)Hy, (int32_t)Wy, C, hyp_mn3.data());
        for (size_t i = 0; i < cn_sc3.size(); ++i) { cn_sc3[i] += hyp_sc3[i]; cn_mn3[i] += hyp_mn3[i]; }
        std::vector<float> ctx_s3_in((size_t)Hy * Wy * 640);
        concat_640(cn_sc3.data(), cn_mn3.data(), (int32_t)(Hy * Wy), ctx_s3_in.data());

        upload_to_gpu(ctx_out_g_, ctx_s3_in.data(), (uint64_t)Hy * Wy * 640 * 4);
        dispatch_qlinear(ctx_out_g_.va, Hy * Wy, ctx1_, ctx_next_g_.va);
        upload_to_gpu(yhat_g_, y_hat_s3.data(), (uint64_t)Hy * Wy * C * 4);

        // --- Scale 3 (Hy x Wy, 6 steps) ---
        static constexpr int PAT4[4][4] = {{0,4,1,5},{6,2,7,3},{1,5,0,4},{7,3,6,2}};
        static constexpr int INVC[8][8] = {
            {0,4,1,5,2,6,3,7},{4,0,5,1,6,2,7,3},{3,7,0,4,1,5,2,6},{7,3,4,0,5,1,6,2},
            {2,6,3,7,0,4,1,5},{6,2,7,3,4,0,5,1},{1,5,2,6,3,7,0,4},{5,1,6,2,7,3,4,0}
        };
        step_sc.resize((size_t)Hy * Wy * 40);
        step_mn.resize((size_t)Hy * Wy * 40);
        step_yh.resize((size_t)Hy * Wy * 40);

        for (int step = 0; step < 6; ++step) {
            dispatch_concat_960(ctx_next_g_, yhat_g_, Hy * Wy, p960_g_);
            dispatch_qlinear(p960_g_.va, Hy * Wy, adp_s3_[step], adp960_g_.va);
            dispatch_spatial_prior(adp960_g_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_va_[step + 4], ctx_out_g_);
            if (step < 5) {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
            }
            dispatch_gather_step_sm(ctx_out_g_, Hy, Wy, 2, (uint32_t)step, step_sc_g_, step_mn_g_);

            readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                                  step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
            int k = step + 2;
            for (uint32_t py = 0; py < Hy; ++py) {
                for (uint32_t px = 0; px < Wy; ++px) {
                    int g = INVC[k][PAT4[py & 3][px & 3]];
                    size_t base = ((size_t)py * Wy + px) * C + g * 40;
                    size_t sbase = ((size_t)py * Wy + px) * 40;
                    for (int32_t ch = 0; ch < 40; ++ch) {
                        float mn = step_mn[sbase + ch], sc = step_sc[sbase + ch];
                        int32_t yq = round_even_i32(y_cpu[base + ch] - mn);
                        float yh = (float)yq + mn;
                        step_yh[sbase + ch] = yh;
                        enc_y.encode_symbol(yq, m_.scale_lookup.lookup(sc), m_.cdf_y);
                    }
                }
            }
            if (step < 5) {
                upload_to_gpu(step_yh_g_, step_yh.data(), (uint64_t)step_yh.size() * 4);
                dispatch_scatter_step_yhat(step_yh_g_, Hy, Wy, 2, (uint32_t)step, yhat_g_);
            }
        }

        out.y_stream = enc_y.flush(m_.cdf_y);
        return true;
    }

    // ---- Top-Level GPU Decode ----
    bool decode(const uint8_t* z_data, size_t z_len,
                const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h,
                uint32_t shape_w, uint32_t shape_h,
                bool output_bgra,
                std::vector<uint8_t>& out_rgba, std::string& err) override {
        cmd_->SetComputeRootSignature(rs_.Get());

        uint32_t Hz = shape_h, Wz = shape_w;
        uint32_t Hy = Hz * 4, Wy = Wz * 4;
        int32_t H2 = (int32_t)Hy / 2, W2 = (int32_t)Wy / 2;
        int32_t H4 = (int32_t)Hy / 4, W4 = (int32_t)Wy / 4;
        uint32_t Hp = Hy * 16, Wp = Wy * 16;
        int32_t C = 320;

        // 1. rANS decode z
        FastRansDecoder dec_z;
        dec_z.set_stream(z_data, z_len);
        std::vector<float> z_hat((size_t)Hz * Wz * 256);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = dec_z.decode_symbol(c, m_.cdf_z);
                z_hat[(size_t)m * 256 + c] = (float)q + m_.means_hyper[c];
            }
        }

        // 2. h_s(z_hat) on GPU
        std::vector<float> common_params;
        gpu_h_s(z_hat, Hz, Wz, common_params);

        std::vector<float> scales_all((size_t)Hy * Wy * C), means_all((size_t)Hy * Wy * C);
        split_640(common_params.data(), (int32_t)(Hy * Wy), scales_all.data(), means_all.data());

        std::vector<float> sc_s2((size_t)H2 * W2 * C), sc_s1((size_t)H4 * W4 * C);
        std::vector<float> mn_s2((size_t)H2 * W2 * C), mn_s1((size_t)H4 * W4 * C);
        extract_s2(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, sc_s2.data());
        extract_s1(sc_s2.data(), H2, W2, C, sc_s1.data());
        extract_s2(means_all.data(), (int32_t)Hy, (int32_t)Wy, C, mn_s2.data());
        extract_s1(mn_s2.data(), H2, W2, C, mn_s1.data());

        FastRansDecoder dec_y;
        dec_y.set_stream(y_data, y_len);

        ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640 * 4);
        ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320 * 4);
        ensure_gpu_buf(p960_g_,     (uint64_t)Hy * Wy * 960 * 4);
        ensure_gpu_buf(adp960_g_,   (uint64_t)Hy * Wy * 960 * 4);
        ensure_gpu_buf(step_yh_g_,  (uint64_t)Hy * Wy * 40 * 4);

        // --- Scale 1 (2 steps) ---
        std::vector<float> ctx_next_cpu((size_t)H4 * W4 * 640);
        concat_640(sc_s1.data(), mn_s1.data(), H4 * W4, ctx_next_cpu.data());
        std::vector<float> y_hat_s1((size_t)H4 * W4 * C, 0.0f);

        for (int32_t py = 0; py < H4; ++py) {
            for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ 0;
                size_t base = ((size_t)py * W4 + px) * C + half * 160;
                for (int32_t ch = 0; ch < 160; ++ch) {
                    int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(sc_s1[base + ch]), m_.cdf_y);
                    y_hat_s1[base + ch] = (float)yq + mn_s1[base + ch];
                }
            }
        }

        upload_to_gpu(ctx_next_g_, ctx_next_cpu.data(), (uint64_t)H4 * W4 * 640 * 4);
        upload_to_gpu(yhat_g_,     y_hat_s1.data(),     (uint64_t)H4 * W4 * C * 4);
        dispatch_concat_960(ctx_next_g_, yhat_g_, (uint32_t)(H4 * W4), p960_g_);
        dispatch_qlinear(p960_g_.va, (uint32_t)(H4 * W4), adp_s1_[0], adp960_g_.va);
        dispatch_spatial_prior(adp960_g_, (uint32_t)H4, (uint32_t)W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[0], ctx_out_g_);
        dispatch_cross_attn(ctx_out_g_, ctx_next_g_, (uint32_t)H4, (uint32_t)W4, attn_s1_, ctx_new_g_);
        dispatch_gather_step_sm(ctx_out_g_, (uint32_t)H4, (uint32_t)W4, 0, 1, step_sc_g_, step_mn_g_);

        std::vector<float> step_sc((size_t)H4 * W4 * 160), step_mn((size_t)H4 * W4 * 160);
        readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                              step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
        readback_from_gpu(ctx_new_g_, ctx_next_cpu.data(), (uint64_t)H4 * W4 * 640 * 4);

        for (int32_t py = 0; py < H4; ++py) {
            for (int32_t px = 0; px < W4; ++px) {
                int32_t half = ((py + px) & 1) ^ 1;
                size_t base = ((size_t)py * W4 + px) * C + half * 160;
                size_t sbase = ((size_t)py * W4 + px) * 160;
                for (int32_t ch = 0; ch < 160; ++ch) {
                    int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(step_sc[sbase + ch]), m_.cdf_y);
                    y_hat_s1[base + ch] = (float)yq + step_mn[sbase + ch];
                }
            }
        }

        // --- Transition s1 -> s2 ---
        std::vector<float> y_hat_s2((size_t)H2 * W2 * C);
        recon_s1_to_s2(y_hat_s1.data(), H2, W2, C, y_hat_s2.data());

        std::vector<float> cn_sc1((size_t)H4 * W4 * C), cn_mn1((size_t)H4 * W4 * C);
        split_640(ctx_next_cpu.data(), H4 * W4, cn_sc1.data(), cn_mn1.data());
        std::vector<float> cn_sc2((size_t)H2 * W2 * C), cn_mn2((size_t)H2 * W2 * C);
        recon_s1_to_s2(cn_sc1.data(), H2, W2, C, cn_sc2.data());
        recon_s1_to_s2(cn_mn1.data(), H2, W2, C, cn_mn2.data());

        std::vector<float> hyp_sc2((size_t)H2 * W2 * C), hyp_mn2((size_t)H2 * W2 * C);
        get_s2_hyper(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, hyp_sc2.data());
        get_s2_hyper(means_all.data(),  (int32_t)Hy, (int32_t)Wy, C, hyp_mn2.data());
        for (size_t i = 0; i < cn_sc2.size(); ++i) { cn_sc2[i] += hyp_sc2[i]; cn_mn2[i] += hyp_mn2[i]; }
        std::vector<float> ctx_s2_in((size_t)H2 * W2 * 640);
        concat_640(cn_sc2.data(), cn_mn2.data(), H2 * W2, ctx_s2_in.data());

        upload_to_gpu(ctx_out_g_, ctx_s2_in.data(), (uint64_t)H2 * W2 * 640 * 4);
        dispatch_qlinear(ctx_out_g_.va, (uint32_t)(H2 * W2), ctx0_, ctx_next_g_.va);
        upload_to_gpu(yhat_g_, y_hat_s2.data(), (uint64_t)H2 * W2 * C * 4);

        // --- Scale 2 (3 steps) ---
        step_sc.resize((size_t)H2 * W2 * 80);
        step_mn.resize((size_t)H2 * W2 * 80);
        std::vector<float> step_yh((size_t)H2 * W2 * 80);

        for (int step = 0; step < 3; ++step) {
            dispatch_concat_960(ctx_next_g_, yhat_g_, (uint32_t)(H2 * W2), p960_g_);
            dispatch_qlinear(p960_g_.va, (uint32_t)(H2 * W2), adp_s2_[step], adp960_g_.va);
            dispatch_spatial_prior(adp960_g_, (uint32_t)H2, (uint32_t)W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[step + 1], ctx_out_g_);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, (uint32_t)H2, (uint32_t)W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            dispatch_gather_step_sm(ctx_out_g_, (uint32_t)H2, (uint32_t)W2, 1, (uint32_t)step, step_sc_g_, step_mn_g_);

            readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                                  step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
            int xor_key = 3 - step;
            for (int32_t py = 0; py < H2; ++py) {
                for (int32_t px = 0; px < W2; ++px) {
                    int q = (((py & 1) << 1) | (px & 1)) ^ xor_key;
                    size_t base = ((size_t)py * W2 + px) * C + q * 80;
                    size_t sbase = ((size_t)py * W2 + px) * 80;
                    for (int32_t ch = 0; ch < 80; ++ch) {
                        int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(step_sc[sbase + ch]), m_.cdf_y);
                        float yh = (float)yq + step_mn[sbase + ch];
                        y_hat_s2[base + ch] = yh;
                        step_yh[sbase + ch] = yh;
                    }
                }
            }
            if (step < 2) {
                upload_to_gpu(step_yh_g_, step_yh.data(), (uint64_t)step_yh.size() * 4);
                dispatch_scatter_step_yhat(step_yh_g_, (uint32_t)H2, (uint32_t)W2, 1, (uint32_t)step, yhat_g_);
            }
        }

        // --- Transition s2 -> s3 ---
        ctx_next_cpu.resize((size_t)H2 * W2 * 640);
        readback_from_gpu(ctx_next_g_, ctx_next_cpu.data(), (uint64_t)ctx_next_cpu.size() * 4);

        std::vector<float> y_hat_s3((size_t)Hy * Wy * C);
        recon_s2_to_s3(y_hat_s2.data(), (int32_t)Hy, (int32_t)Wy, C, y_hat_s3.data());

        split_640(ctx_next_cpu.data(), H2 * W2, cn_sc2.data(), cn_mn2.data());
        std::vector<float> cn_sc3((size_t)Hy * Wy * C), cn_mn3((size_t)Hy * Wy * C);
        recon_s2_to_s3(cn_sc2.data(), (int32_t)Hy, (int32_t)Wy, C, cn_sc3.data());
        recon_s2_to_s3(cn_mn2.data(), (int32_t)Hy, (int32_t)Wy, C, cn_mn3.data());

        std::vector<float> hyp_sc3((size_t)Hy * Wy * C), hyp_mn3((size_t)Hy * Wy * C);
        get_s3_hyper(scales_all.data(), (int32_t)Hy, (int32_t)Wy, C, hyp_sc3.data());
        get_s3_hyper(means_all.data(),  (int32_t)Hy, (int32_t)Wy, C, hyp_mn3.data());
        for (size_t i = 0; i < cn_sc3.size(); ++i) { cn_sc3[i] += hyp_sc3[i]; cn_mn3[i] += hyp_mn3[i]; }
        std::vector<float> ctx_s3_in((size_t)Hy * Wy * 640);
        concat_640(cn_sc3.data(), cn_mn3.data(), (int32_t)(Hy * Wy), ctx_s3_in.data());

        upload_to_gpu(ctx_out_g_, ctx_s3_in.data(), (uint64_t)Hy * Wy * 640 * 4);
        dispatch_qlinear(ctx_out_g_.va, Hy * Wy, ctx1_, ctx_next_g_.va);
        upload_to_gpu(yhat_g_, y_hat_s3.data(), (uint64_t)Hy * Wy * C * 4);

        // --- Scale 3 (6 steps) ---
        step_sc.resize((size_t)Hy * Wy * 40);
        step_mn.resize((size_t)Hy * Wy * 40);
        step_yh.resize((size_t)Hy * Wy * 40);

        for (int step = 0; step < 6; ++step) {
            dispatch_concat_960(ctx_next_g_, yhat_g_, Hy * Wy, p960_g_);
            dispatch_qlinear(p960_g_.va, Hy * Wy, adp_s3_[step], adp960_g_.va);
            dispatch_spatial_prior(adp960_g_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_va_[step + 4], ctx_out_g_);
            if (step < 5) {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
            }
            dispatch_gather_step_sm(ctx_out_g_, Hy, Wy, 2, (uint32_t)step, step_sc_g_, step_mn_g_);

            readback_two_from_gpu(step_sc_g_, step_sc.data(), (uint64_t)step_sc.size() * 4,
                                  step_mn_g_, step_mn.data(), (uint64_t)step_mn.size() * 4);
            for (size_t i = 0; i < step_sc.size(); ++i) {
                int32_t yq = dec_y.decode_symbol(m_.scale_lookup.lookup(step_sc[i]), m_.cdf_y);
                step_yh[i] = (float)yq + step_mn[i];
            }
            upload_to_gpu(step_yh_g_, step_yh.data(), (uint64_t)step_yh.size() * 4);
            dispatch_scatter_step_yhat(step_yh_g_, Hy, Wy, 2, (uint32_t)step, yhat_g_);
        }

        // 3. g_s(yhat_g_) on GPU -> x_hat_cpu
        std::vector<float> x_hat;
        gpu_g_s(yhat_g_, Hy, Wy, x_hat);

        // 4. Center crop -> RGBA8 / BGRA8
        uint32_t pad_l = (Wp - orig_w) / 2;
        uint32_t pad_t = (Hp - orig_h) / 2;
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
    const HpcmModel& m_;
    std::string dev_name_;

    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> cmd_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE fence_ev_ = nullptr;
    uint64_t fence_val_ = 0;

    ComPtr<ID3D12RootSignature> rs_;
    ComPtr<ID3D12PipelineState> pso_quant_, pso_gemm_, pso_dw_, pso_im2col_, pso_pack2_, pso_unpack2_;
    ComPtr<ID3D12PipelineState> pso_conv4_, pso_deconv4_, pso_attn_, pso_mulch_, pso_cat960_, pso_copy_;
    ComPtr<ID3D12PipelineState> pso_gather_, pso_scatter_;

    // Single contiguous GPU weight heap
    GpuBuf weight_buf_;
    D3D12_GPU_VIRTUAL_ADDRESS ga_c0_w_va_ = 0, ga_c0_b_va_ = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gs_cl_w_va_ = 0, gs_cl_b_va_ = 0;
    D3D12_GPU_VIRTUAL_ADDRESS adapt_va_[10] = {};
    GpuPConvRB ga_rb0_, ga_rb1_, ga_rb2_, ga_rb3_;
    std::vector<GpuPConvRB> ga_rbm_;
    GpuQLinear ga_d1_, ga_d2_, ga_d3_;
    GpuQLinear gs_u0_, gs_u1_, gs_u2_;
    std::vector<GpuPConvRB> gs_rbm_;
    GpuPConvRB gs_rb0_, gs_rb1_, gs_rb2_, gs_rb3_;
    GpuPConvRB ha_rb0_, ha_rb1_, ha_rb2_, ha_rb3_;
    GpuQLinear ha_d1_, ha_d2_;
    GpuQLinear hs_u0_, hs_u1_;
    GpuPConvRB hs_rb0_, hs_rb1_, hs_rb2_, hs_rb3_;
    std::vector<GpuDWConvRB> sp12_b1_, sp12_b2_, sp3_b1_, sp3_b2_;
    GpuQLinear sp12_out_, sp3_out_;
    GpuQLinear adp_s1_[1], adp_s2_[3], adp_s3_[6];
    GpuCrossAttn attn_s1_, attn_s2_, attn_s3_;
    GpuQLinear ctx0_, ctx1_;

    // Reusable GPU scratch buffers
    std::vector<ComPtr<ID3D12Resource>> retired_;
    uint64_t up_cursor_ = 0;
    GpuBuf staging_up_, staging_rb_;
    GpuBuf q_i8_buf_, q_sc_buf_, q_mn_buf_;
    GpuBuf pack_buf_, tmp1_buf_, tmp2_buf_;
    GpuBuf buf_a_, buf_b_;
    GpuBuf attn_q_, attn_k_, attn_v_, attn_o_;
    GpuBuf ctx_next_g_, ctx_out_g_, ctx_new_g_, yhat_g_, p960_g_, adp960_g_;
    GpuBuf step_sc_g_, step_mn_g_, step_yh_g_;
};

} // namespace

std::unique_ptr<HpcmBackend> create_gpu_d3d12_backend(const HpcmModel& model, std::string& err) {
    auto b = std::make_unique<HpcmGpuD3D12Backend>(model);
    if (!b->init(err)) return nullptr;
    return b;
}

} // namespace hpcm
